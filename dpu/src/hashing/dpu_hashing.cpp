/*
 * Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES, ALL RIGHTS RESERVED.
 *
 * This software product is a proprietary product of NVIDIA CORPORATION &
 * AFFILIATES (the "Company") and all right, title, and interest in and to the
 * software product, including all associated intellectual property rights, are
 * and shall remain exclusively with the Company.
 *
 * This software product is governed by the End User License Agreement
 * provided with the software product.
 *
 */

#include <string.h>
#include <stdbool.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>
#include <iostream>
#include <iomanip>
#include <chrono>

#include <doca_buf.h>
#include <doca_buf_inventory.h>
#include <doca_ctx.h>
#include <doca_sha.h>
#include <doca_pe.h>
#include <doca_error.h>
#include <doca_log.h>

#include "common.hpp"

#include "dpu_hashing.hpp"
#include "init.hpp"

#include <cstdint>

DOCA_LOG_REGISTER(SHA_CREATE);

struct sha_resources resources;

uint32_t min_dst_sha_buffer_size = 0;
uint64_t max_source_buffer_size = 0;

union doca_data ctx_user_data = {0};

doca_error_t sha_cleanup(struct sha_resources* resources) {
    struct program_core_objects* state = &resources->state;
    doca_error_t result = DOCA_SUCCESS, tmp_result;

    if (state->pe != NULL && state->ctx != NULL) {
        tmp_result = doca_ctx_stop(state->ctx);
        if (tmp_result != DOCA_SUCCESS) {
            DOCA_ERROR_PROPAGATE(result, tmp_result);
            DOCA_LOG_ERR("Failed to destroy DOCA SHA: %s", doca_error_get_descr(tmp_result));
        }

        state->ctx = NULL;
    }

    if (resources->sha_ctx != NULL) {
        tmp_result = doca_sha_destroy(resources->sha_ctx);
        if (tmp_result != DOCA_SUCCESS) {
            DOCA_ERROR_PROPAGATE(result, tmp_result);
            DOCA_LOG_ERR("Failed to destroy DOCA SHA: %s", doca_error_get_descr(tmp_result));
        }
    }

    tmp_result = destroy_core_objects(state);
    if (tmp_result != DOCA_SUCCESS) {
        DOCA_ERROR_PROPAGATE(result, tmp_result);
        DOCA_LOG_ERR("Failed to destroy DOCA SHA: %s", doca_error_get_descr(tmp_result));
    }

    return result;
}

void sha_hash_completed_callback(struct doca_sha_task_hash* sha_hash_task, union doca_data task_user_data,
                                 union doca_data ctx_user_data) {
    struct sha_resources* resources = (struct sha_resources*)ctx_user_data.ptr;
    doca_error_t* result = (doca_error_t*)task_user_data.ptr;

    *result = DOCA_SUCCESS;

    doca_task_free(doca_sha_task_hash_as_task(sha_hash_task));

    --resources->num_remaining_tasks;
    if (resources->num_remaining_tasks == 0)
        resources->run_main_loop = false;
}

void sha_hash_error_callback(struct doca_sha_task_hash* sha_hash_task, union doca_data task_user_data,
                             union doca_data ctx_user_data) {
    struct sha_resources* resources = (struct sha_resources*)ctx_user_data.ptr;
    struct doca_task* task = doca_sha_task_hash_as_task(sha_hash_task);
    doca_error_t* result = (doca_error_t*)task_user_data.ptr;

    *result = doca_task_get_status(task);
    DOCA_LOG_ERR("SHA hash task failed: %s", doca_error_get_descr(*result));

    doca_task_free(task);

    --resources->num_remaining_tasks;

    if (resources->num_remaining_tasks == 0)
        (void)doca_ctx_stop(resources->state.ctx);
}

doca_error_t sha_hash_is_supported(struct doca_devinfo* devinfo) {
    return doca_sha_cap_task_hash_get_supported(devinfo, SHA_SAMPLE_ALGORITHM);
}

void sha_state_changed_callback(const union doca_data user_data, struct doca_ctx* ctx,
                                enum doca_ctx_states prev_state, enum doca_ctx_states next_state) {
    (void)ctx;
    (void)prev_state;

    struct sha_resources* resources = (struct sha_resources*)user_data.ptr;

    switch (next_state) {
    case DOCA_CTX_STATE_IDLE:
        DOCA_LOG_INFO("SHA context has been stopped");

        resources->run_main_loop = false;
        break;
    case DOCA_CTX_STATE_STARTING:

        DOCA_LOG_ERR("SHA context entered into starting state. Unexpected transition");
        break;
    case DOCA_CTX_STATE_RUNNING:
        DOCA_LOG_INFO("SHA context is running");
        break;
    case DOCA_CTX_STATE_STOPPING:

        DOCA_LOG_ERR("SHA context entered into stopping state. All inflight tasks will be flushed");
        break;
    default:
        break;
    }
}

// Execute up to MAX_BATCH hardware SHA-256 tasks in parallel. Each task reads
// directly from either the host shared DMA ring (PI_SLOT_EXPORT_ID) or an
// exported read-only host shard mapping (LESTOR_LEVER_E=1).
// Each outstanding hash task owns a separate digest buffer.
doca_error_t sha_create_batch(const uint64_t* sizes, const uint64_t* offsets, const uint32_t* export_ids,
                              const uint64_t* file_offsets, unsigned char* const* hash_dsts, uint32_t count) {
    struct program_core_objects* state = &resources.state;
    struct doca_sha_task_hash* tasks[MAX_BATCH];
    struct doca_buf* src_bufs[MAX_BATCH];
    struct doca_buf* dst_bufs[MAX_BATCH];
    doca_error_t task_results[MAX_BATCH];
    union doca_data ud[MAX_BATCH];

    doca_error_t result = DOCA_SUCCESS;
    uint32_t allocated = 0;
    uint64_t dst_stride;

    if (count == 0 || count > MAX_BATCH) {
        DOCA_LOG_ERR("Invalid SHA batch count %u (max %d)", count, MAX_BATCH);
        return DOCA_ERROR_INVALID_VALUE;
    }

    dst_stride = (min_dst_sha_buffer_size + 63) & ~((uint64_t)63);
    if (dst_stride == 0)
        dst_stride = 64;
    if ((uint64_t)count * dst_stride > MAX_CHUNK_SIZE) {
        DOCA_LOG_ERR("SHA batch dst slices (%u x %lu) exceed scratch buffer %lu", count, dst_stride,
                     MAX_CHUNK_SIZE);
        return DOCA_ERROR_INVALID_VALUE;
    }

    for (uint32_t i = 0; i < count; i++) {
        if (export_ids[i] != PI_SLOT_EXPORT_ID && export_ids[i] >= num_file_exports) {
            DOCA_LOG_ERR("Invalid file export ID %u", export_ids[i]);
            result = DOCA_ERROR_INVALID_VALUE;
            goto alloc_fail;
        }
        if (sizes[i] > max_source_buffer_size) {
            DOCA_LOG_ERR("SHA batch: src len %lu exceeds max %lu", sizes[i], max_source_buffer_size);
            result = DOCA_ERROR_INVALID_VALUE;
            goto alloc_fail;
        }

        result = doca_buf_inventory_buf_get_by_addr(state->buf_inv, state->local_mmap,
                                                    chunk_data + i * dst_stride, dst_stride, &dst_bufs[i]);
        if (result != DOCA_SUCCESS) {
            DOCA_LOG_ERR("SHA batch: dst buf %u acquire failed: %s", i, doca_error_get_descr(result));
            goto alloc_fail;
        }

        if (export_ids[i] == PI_SLOT_EXPORT_ID) {
            result = doca_buf_inventory_buf_get_by_data(
                state->buf_inv, state->remote_mmap, (char*)(chunk_mem_dma_addr + offsets[i] * MAX_CHUNK_SIZE),
                sizes[i], &src_bufs[i]);
        } else {
            result = doca_buf_inventory_buf_get_by_data(
                state->buf_inv, file_remote_mmap[export_ids[i]],
                (char*)(file_mem_dma_addr[export_ids[i]] + file_offsets[i]), sizes[i], &src_bufs[i]);
        }
        if (result != DOCA_SUCCESS) {
            DOCA_LOG_ERR("SHA batch: src buf %u acquire failed: %s", i, doca_error_get_descr(result));
            doca_buf_dec_refcount(dst_bufs[i], NULL);
            goto alloc_fail;
        }
        task_results[i] = DOCA_SUCCESS;
        ud[i].ptr = &task_results[i];
        result = doca_sha_task_hash_alloc_init(resources.sha_ctx, SHA_SAMPLE_ALGORITHM, src_bufs[i],
                                               dst_bufs[i], ud[i], &tasks[i]);
        if (result != DOCA_SUCCESS) {
            DOCA_LOG_ERR("SHA batch: task %u alloc failed: %s", i, doca_error_get_descr(result));
            doca_buf_dec_refcount(src_bufs[i], NULL);
            doca_buf_dec_refcount(dst_bufs[i], NULL);
            goto alloc_fail;
        }
        allocated++;
    }

    resources.num_remaining_tasks = 0;
    for (uint32_t i = 0; i < count; i++) {
        resources.num_remaining_tasks++;
        result = doca_task_submit(doca_sha_task_hash_as_task(tasks[i]));
        if (result != DOCA_SUCCESS) {
            DOCA_LOG_ERR("SHA batch: submit %u failed: %s", i, doca_error_get_descr(result));
            resources.num_remaining_tasks--;

            for (uint32_t j = i; j < count; j++) {
                doca_task_free(doca_sha_task_hash_as_task(tasks[j]));
                doca_buf_dec_refcount(src_bufs[j], NULL);
                doca_buf_dec_refcount(dst_bufs[j], NULL);
            }

            if (resources.num_remaining_tasks > 0) {
                resources.run_main_loop = true;
                while (resources.run_main_loop)
                    (void)doca_pe_progress(state->pe);
            }

            for (uint32_t j = 0; j < i; j++) {
                doca_buf_dec_refcount(src_bufs[j], NULL);
                doca_buf_dec_refcount(dst_bufs[j], NULL);
            }
            return result;
        }
    }

    resources.run_main_loop = true;
    while (resources.run_main_loop)
        (void)doca_pe_progress(state->pe);

    result = DOCA_SUCCESS;
    for (uint32_t i = 0; i < count; i++) {
        if (task_results[i] != DOCA_SUCCESS) {
            DOCA_LOG_ERR("SHA batch: task %u failed: %s", i, doca_error_get_descr(task_results[i]));
            result = task_results[i];
        } else {
            memcpy(hash_dsts[i], chunk_data + i * dst_stride, SHA256_BYTES);
        }
        doca_buf_dec_refcount(src_bufs[i], NULL);
        doca_buf_dec_refcount(dst_bufs[i], NULL);
    }
    return result;

alloc_fail:

    for (uint32_t j = 0; j < allocated; j++) {
        doca_task_free(doca_sha_task_hash_as_task(tasks[j]));
        doca_buf_dec_refcount(src_bufs[j], NULL);
        doca_buf_dec_refcount(dst_bufs[j], NULL);
    }
    return result;
}

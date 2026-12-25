/*
 * Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES, ALL RIGHTS RESERVED.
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

#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <string.h>
#include <time.h>

#include <doca_log.h>
#include <doca_error.h>
#include <doca_argp.h>
#include <doca_compress.h>

#include "common.hpp"
#include "compress_common.hpp"

#include <cstdint>

DOCA_LOG_REGISTER(COMPRESS::COMMON);

struct compress_result {
    doca_error_t status;
    uint32_t crc_cs;
    uint32_t adler_cs;

    compress_result(doca_error_t status_ = DOCA_SUCCESS) : status(status_) {}
};

static void compress_state_changed_callback(const union doca_data user_data, struct doca_ctx* ctx,
                                            enum doca_ctx_states prev_state, enum doca_ctx_states next_state) {
    (void)ctx;
    (void)prev_state;

    struct compress_resources* resources = (struct compress_resources*)user_data.ptr;

    switch (next_state) {
    case DOCA_CTX_STATE_IDLE:
        DOCA_LOG_INFO("Compress context has been stopped");

        resources->run_main_loop = false;
        break;
    case DOCA_CTX_STATE_STARTING:

        DOCA_LOG_ERR("Compress context entered into starting state. Unexpected transition");
        break;
    case DOCA_CTX_STATE_RUNNING:
        DOCA_LOG_INFO("Compress context is running");
        break;
    case DOCA_CTX_STATE_STOPPING:

        DOCA_LOG_ERR("Compress context entered into stopping state. All inflight tasks will be flushed");
        break;
    default:
        break;
    }
}

doca_error_t allocate_compress_resources(const char* pci_addr, uint32_t max_bufs,
                                         struct compress_resources* resources) {
    struct program_core_objects* state = NULL;
    union doca_data ctx_user_data = {0};
    doca_error_t result, tmp_result;

    resources->state = reinterpret_cast<program_core_objects*>(malloc(sizeof(*resources->state)));
    if (resources->state == NULL) {
        result = DOCA_ERROR_NO_MEMORY;
        DOCA_LOG_ERR("Failed to allocate DOCA program core objects: %s", doca_error_get_descr(result));
        return result;
    }
    resources->num_remaining_tasks = 0;

    state = resources->state;

    if (pci_addr != NULL) {
        if (resources->mode == COMPRESS_MODE_COMPRESS_DEFLATE)
            result = open_doca_device_with_pci(pci_addr, &compress_task_compress_is_supported, &state->dev);
        else
            result = open_doca_device_with_pci(pci_addr, &compress_task_decompress_is_supported, &state->dev);
    } else {
        if (resources->mode == COMPRESS_MODE_COMPRESS_DEFLATE)
            result = open_doca_device_with_capabilities(&compress_task_compress_is_supported, &state->dev);
        else
            result = open_doca_device_with_capabilities(&compress_task_decompress_is_supported, &state->dev);
    }

    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to open DOCA device for DOCA compress: %s", doca_error_get_descr(result));
        goto free_state;
    }

    result = doca_compress_create(state->dev, &resources->compress);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Unable to create compress engine: %s", doca_error_get_descr(result));
        goto close_device;
    }

    state->ctx = doca_compress_as_ctx(resources->compress);

    result = create_core_objects(state, max_bufs);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Unable to create DOCA core objects: %s", doca_error_get_descr(result));
        goto destroy_compress;
    }

    result = doca_pe_connect_ctx(state->pe, state->ctx);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Unable to set progress engine for PE: %s", doca_error_get_descr(result));
        goto destroy_core_objects;
    }

    result = doca_ctx_set_state_changed_cb(state->ctx, compress_state_changed_callback);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Unable to set Compress state change callback: %s", doca_error_get_descr(result));
        goto destroy_core_objects;
    }

    if (resources->mode == COMPRESS_MODE_COMPRESS_DEFLATE)
        result = doca_compress_task_compress_deflate_set_conf(resources->compress, compress_completed_callback,
                                                              compress_error_callback, NUM_COMPRESS_TASKS);
    else
        result = doca_compress_task_decompress_deflate_set_conf(
            resources->compress, decompress_completed_callback, decompress_error_callback, NUM_COMPRESS_TASKS);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Unable to set configurations for compress task: %s", doca_error_get_descr(result));
        goto destroy_core_objects;
    }

    ctx_user_data.ptr = resources;
    doca_ctx_set_user_data(state->ctx, ctx_user_data);

    return result;

destroy_core_objects:
    tmp_result = destroy_core_objects(state);
    if (tmp_result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to destroy DOCA core objects: %s", doca_error_get_descr(tmp_result));
        DOCA_ERROR_PROPAGATE(result, tmp_result);
    }
destroy_compress:
    tmp_result = doca_compress_destroy(resources->compress);
    if (tmp_result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to destroy DOCA compress: %s", doca_error_get_descr(tmp_result));
        DOCA_ERROR_PROPAGATE(result, tmp_result);
    }
close_device:
    tmp_result = doca_dev_close(state->dev);
    if (tmp_result != DOCA_SUCCESS) {
        DOCA_ERROR_PROPAGATE(result, tmp_result);
        DOCA_LOG_ERR("Failed to close device: %s", doca_error_get_descr(tmp_result));
    }

free_state:
    free(resources->state);
    resources->state = NULL;
    return result;
}

doca_error_t destroy_compress_resources(struct compress_resources* resources) {
    struct program_core_objects* state = resources->state;
    doca_error_t result = DOCA_SUCCESS, tmp_result;

    if (resources->compress != NULL) {
        result = doca_ctx_stop(state->ctx);
        if (result != DOCA_SUCCESS)
            DOCA_LOG_ERR("Unable to stop context: %s", doca_error_get_descr(result));
        state->ctx = NULL;

        tmp_result = doca_compress_destroy(resources->compress);
        if (tmp_result != DOCA_SUCCESS) {
            DOCA_LOG_ERR("Failed to destroy DOCA compress: %s", doca_error_get_descr(tmp_result));
            DOCA_ERROR_PROPAGATE(result, tmp_result);
        }
    }

    if (resources->state != NULL) {
        tmp_result = destroy_core_objects(state);
        if (tmp_result != DOCA_SUCCESS) {
            DOCA_LOG_ERR("Failed to destroy DOCA core objects: %s", doca_error_get_descr(tmp_result));
            DOCA_ERROR_PROPAGATE(result, tmp_result);
        }
        free(state);
        resources->state = NULL;
    }

    return result;
}

doca_error_t submit_decompress_deflate_batch(struct compress_resources* resources, struct doca_buf** src_bufs,
                                             struct doca_buf** dst_bufs, int count) {
    struct program_core_objects* state = resources->state;
    struct doca_compress_task_decompress_deflate* tasks[2 * BATCH_DECOMPRESS_N];
    struct compress_result results[2 * BATCH_DECOMPRESS_N];
    union doca_data user_data[2 * BATCH_DECOMPRESS_N];
    struct timespec ts = {
        .tv_sec = 0,
        .tv_nsec = SLEEP_IN_NANOS,
    };
    doca_error_t result;

    if (count <= 0 || count > 2 * BATCH_DECOMPRESS_N) {
        DOCA_LOG_ERR("Invalid decompress batch count %d (max %d)", count, 2 * BATCH_DECOMPRESS_N);
        return DOCA_ERROR_INVALID_VALUE;
    }

    for (int i = 0; i < count; i++) {
        results[i].status = DOCA_SUCCESS;
        user_data[i].ptr = &results[i];
        result = doca_compress_task_decompress_deflate_alloc_init(resources->compress, src_bufs[i], dst_bufs[i],
                                                                  user_data[i], &tasks[i]);
        if (result != DOCA_SUCCESS) {
            DOCA_LOG_ERR("Failed to allocate decompress task %d: %s", i, doca_error_get_descr(result));

            for (int j = 0; j < i; j++)
                doca_task_free(doca_compress_task_decompress_deflate_as_task(tasks[j]));
            return result;
        }
    }

    for (int i = 0; i < count; i++) {
        resources->num_remaining_tasks++;
        result = doca_task_submit(doca_compress_task_decompress_deflate_as_task(tasks[i]));
        if (result != DOCA_SUCCESS) {
            DOCA_LOG_ERR("Failed to submit decompress task %d: %s", i, doca_error_get_descr(result));
            resources->num_remaining_tasks--;

            for (int j = i; j < count; j++)
                doca_task_free(doca_compress_task_decompress_deflate_as_task(tasks[j]));

            if (i > 0) {
                resources->run_main_loop = true;
                while (resources->run_main_loop) {
                    if (doca_pe_progress(state->pe) == 0)
                        nanosleep(&ts, &ts);
                }
            }
            return result;
        }
    }

    resources->run_main_loop = true;

    while (resources->run_main_loop) {
        if (doca_pe_progress(state->pe) == 0)
            nanosleep(&ts, &ts);
    }

    for (int i = 0; i < count; i++) {
        if (results[i].status != DOCA_SUCCESS)
            return results[i].status;
    }

    return DOCA_SUCCESS;
}

doca_error_t submit_compress_deflate_batch(struct compress_resources* resources, struct doca_buf** src_bufs,
                                           struct doca_buf** dst_bufs, int count, uint32_t* out_adlers) {
    struct program_core_objects* state = resources->state;
    struct doca_compress_task_compress_deflate* tasks[2 * BATCH_COMPRESS_N];
    struct compress_result results[2 * BATCH_COMPRESS_N];
    union doca_data user_data[2 * BATCH_COMPRESS_N];
    doca_error_t result;

    if (count <= 0 || count > 2 * BATCH_COMPRESS_N) {
        DOCA_LOG_ERR("Invalid compress batch count %d (max %d)", count, 2 * BATCH_COMPRESS_N);
        return DOCA_ERROR_INVALID_VALUE;
    }

    for (int i = 0; i < count; i++) {
        results[i].status = DOCA_SUCCESS;
        user_data[i].ptr = &results[i];
        result = doca_compress_task_compress_deflate_alloc_init(resources->compress, src_bufs[i], dst_bufs[i],
                                                                user_data[i], &tasks[i]);
        if (result != DOCA_SUCCESS) {
            DOCA_LOG_ERR("Failed to allocate compress task %d: %s", i, doca_error_get_descr(result));

            for (int j = 0; j < i; j++)
                doca_task_free(doca_compress_task_compress_deflate_as_task(tasks[j]));
            return result;
        }
    }

    for (int i = 0; i < count; i++) {
        resources->num_remaining_tasks++;
        result = doca_task_submit(doca_compress_task_compress_deflate_as_task(tasks[i]));
        if (result != DOCA_SUCCESS) {
            DOCA_LOG_ERR("Failed to submit compress task %d: %s", i, doca_error_get_descr(result));
            resources->num_remaining_tasks--;

            for (int j = i + 1; j < count; j++)
                doca_task_free(doca_compress_task_compress_deflate_as_task(tasks[j]));
            doca_task_free(doca_compress_task_compress_deflate_as_task(tasks[i]));

            if (resources->num_remaining_tasks > 0) {
                resources->run_main_loop = true;
                while (resources->run_main_loop)
                    (void)doca_pe_progress(state->pe);
            }
            return result;
        }
    }

    resources->run_main_loop = true;

    while (resources->run_main_loop)
        (void)doca_pe_progress(state->pe);

    for (int i = 0; i < count; i++) {
        if (results[i].status != DOCA_SUCCESS)
            return results[i].status;
    }

    if (out_adlers != NULL)
        for (int i = 0; i < count; i++)
            out_adlers[i] = results[i].adler_cs;

    return DOCA_SUCCESS;
}

doca_error_t compress_task_compress_is_supported(struct doca_devinfo* devinfo) {
    return doca_compress_cap_task_compress_deflate_is_supported(devinfo);
}

doca_error_t compress_task_decompress_is_supported(struct doca_devinfo* devinfo) {
    return doca_compress_cap_task_decompress_deflate_is_supported(devinfo);
}

void compress_completed_callback(struct doca_compress_task_compress_deflate* compress_task,
                                 union doca_data task_user_data, union doca_data ctx_user_data) {
    struct compress_resources* resources = (struct compress_resources*)ctx_user_data.ptr;
    struct compress_result* result = (struct compress_result*)task_user_data.ptr;

    result->crc_cs = doca_compress_task_compress_deflate_get_crc_cs(compress_task);
    result->adler_cs = doca_compress_task_compress_deflate_get_adler_cs(compress_task);
    result->status = DOCA_SUCCESS;

    doca_task_free(doca_compress_task_compress_deflate_as_task(compress_task));

    --resources->num_remaining_tasks;
    if (resources->num_remaining_tasks == 0)
        resources->run_main_loop = false;
}

void compress_error_callback(struct doca_compress_task_compress_deflate* compress_task,
                             union doca_data task_user_data, union doca_data ctx_user_data) {
    struct compress_resources* resources = (struct compress_resources*)ctx_user_data.ptr;
    struct doca_task* task = doca_compress_task_compress_deflate_as_task(compress_task);
    struct compress_result* result = (struct compress_result*)task_user_data.ptr;

    result->status = doca_task_get_status(task);
    DOCA_LOG_ERR("Compress task failed: %s", doca_error_get_descr(result->status));

    doca_task_free(task);

    --resources->num_remaining_tasks;

    if (resources->num_remaining_tasks == 0)
        (void)doca_ctx_stop(resources->state->ctx);
}

void decompress_completed_callback(struct doca_compress_task_decompress_deflate* decompress_task,
                                   union doca_data task_user_data, union doca_data ctx_user_data) {
    struct compress_resources* resources = (struct compress_resources*)ctx_user_data.ptr;
    struct compress_result* result = (struct compress_result*)task_user_data.ptr;

    result->crc_cs = doca_compress_task_decompress_deflate_get_crc_cs(decompress_task);
    result->adler_cs = doca_compress_task_decompress_deflate_get_adler_cs(decompress_task);
    result->status = DOCA_SUCCESS;

    doca_task_free(doca_compress_task_decompress_deflate_as_task(decompress_task));

    --resources->num_remaining_tasks;
    if (resources->num_remaining_tasks == 0)
        resources->run_main_loop = false;
}

void decompress_error_callback(struct doca_compress_task_decompress_deflate* decompress_task,
                               union doca_data task_user_data, union doca_data ctx_user_data) {
    struct compress_resources* resources = (struct compress_resources*)ctx_user_data.ptr;
    struct doca_task* task = doca_compress_task_decompress_deflate_as_task(decompress_task);
    struct compress_result* result = (struct compress_result*)task_user_data.ptr;

    result->status = doca_task_get_status(task);
    DOCA_LOG_ERR("Decompress task failed: %s", doca_error_get_descr(result->status));

    doca_task_free(task);

    --resources->num_remaining_tasks;

    if (resources->num_remaining_tasks == 0)
        (void)doca_ctx_stop(resources->state->ctx);
}

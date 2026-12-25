/*
 * Copyright (c) 2022-2023 NVIDIA CORPORATION & AFFILIATES, ALL RIGHTS RESERVED.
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

#include <iostream>

#include <stdint.h>
#include <string.h>
#include <time.h>
#include <netinet/in.h>
#include <errno.h>
#include <sys/epoll.h>
#include <unistd.h>
#include <cassert>

#include "dpu_dma.hpp"
#include "dma_common.hpp"
#include "init.hpp"

DOCA_LOG_REGISTER(DPU_DMA);

struct dma_resources dresources;

doca_error_t dpu_submit_dma_read_task(struct dma_resources* resources, size_t bytes_to_copy,
                                      struct doca_buf* local_doca_buf, struct doca_buf* remote_doca_buf) {
    struct program_core_objects* state = resources->state;
    struct doca_dma_task_memcpy* dma_task;
    struct doca_task* task;
    union doca_data task_user_data = {0};
    void* data;
    struct doca_buf* src_buf;
    struct doca_buf* dst_buf;

    struct timespec ts;
    ts.tv_sec = 0;
    ts.tv_nsec = SLEEP_IN_NANOS;

    doca_error_t result;
    doca_error_t task_result;

    src_buf = remote_doca_buf;
    dst_buf = local_doca_buf;

    result = doca_buf_get_data(src_buf, &data);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to get data address from DOCA buffer: %s", doca_error_get_descr(result));
        return result;
    }
    result = doca_buf_set_data(src_buf, data, bytes_to_copy);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to set data for DOCA buffer: %s", doca_error_get_descr(result));
        return result;
    }

    task_user_data.ptr = &task_result;

    result = doca_dma_task_memcpy_alloc_init(resources->dma_ctx, src_buf, dst_buf, task_user_data, &dma_task);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to allocate DMA memcpy task: %s", doca_error_get_descr(result));
        return result;
    }

    task = doca_dma_task_memcpy_as_task(dma_task);

    result = doca_task_submit(task);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to submit DMA task: %s", doca_error_get_descr(result));
        goto free_task;
    }

    resources->num_remaining_tasks = 1;
    resources->run_main_loop = true;

    while (resources->run_main_loop) {
        if (doca_pe_progress(state->pe) == 0)
            nanosleep(&ts, &ts);
    }

    if (task_result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("DMA copy failed: %s", doca_error_get_descr(task_result));
        result = task_result;
        goto free_task;
    }

free_task:
    doca_task_free(task);
    return result;
}

// Restore reads one packed record into its own local slot. Compression instead
// gathers a batch of host slots into consecutive local slots below.
doca_error_t dpu_dma_host_mem(uint64_t size, uint64_t offset, uint64_t local_offset) {
    auto* state = dresources.state;
    doca_buf* local = nullptr;
    doca_buf* remote = nullptr;
    auto result = doca_buf_inventory_buf_get_by_addr(state->buf_inv, state->local_mmap,
                                                     compressed_data + local_offset, size, &local);
    if (result != DOCA_SUCCESS)
        return result;
    result = doca_buf_inventory_buf_get_by_addr(
        state->buf_inv, state->remote_mmap,
        reinterpret_cast<char*>(chunk_mem_dma_addr + offset * MAX_CHUNK_SIZE), size, &remote);
    if (result == DOCA_SUCCESS) {
        result = dpu_submit_dma_read_task(&dresources, size, local, remote);
        doca_buf_dec_refcount(remote, nullptr);
    }
    doca_buf_dec_refcount(local, nullptr);
    return result;
}

// Gather a compression batch from arbitrary host chunk_data ring slots into
// consecutive DPU-local staging slots [0 .. count - 1] in parallel.
doca_error_t dpu_dma_read_batch(const uint64_t* sizes, const uint32_t* host_chunk_offsets, int count) {
    struct program_core_objects* state = dresources.state;
    struct doca_buf* local_bufs[MAX_BATCH];
    struct doca_buf* remote_bufs[MAX_BATCH];
    struct doca_dma_task_memcpy* tasks[MAX_BATCH];
    doca_error_t results[MAX_BATCH];
    union doca_data user_data[MAX_BATCH];
    void* data;
    doca_error_t result;

    if (count <= 0 || count > MAX_BATCH) {
        DOCA_LOG_ERR("Invalid DMA read batch count %d (max %d)", count, MAX_BATCH);
        return DOCA_ERROR_INVALID_VALUE;
    }

    for (int i = 0; i < count; i++) {
        result = doca_buf_inventory_buf_get_by_addr(state->buf_inv, state->local_mmap,
                                                    compressed_data + (uint64_t)i * MAX_CHUNK_SIZE, sizes[i],
                                                    &local_bufs[i]);
        if (result != DOCA_SUCCESS) {
            DOCA_LOG_ERR("Unable to acquire DMA local buffer (chunk %d): %s", i, doca_error_get_descr(result));
            exit(-1);
        }

        result = doca_buf_inventory_buf_get_by_addr(
            state->buf_inv, state->remote_mmap,
            (char*)(chunk_mem_dma_addr + (uint64_t)host_chunk_offsets[i] * MAX_CHUNK_SIZE), sizes[i],
            &remote_bufs[i]);
        if (result != DOCA_SUCCESS) {
            DOCA_LOG_ERR("Unable to acquire DMA remote buffer (chunk %d): %s", i, doca_error_get_descr(result));
            exit(-1);
        }

        result = doca_buf_get_data(remote_bufs[i], &data);
        if (result != DOCA_SUCCESS) {
            DOCA_LOG_ERR("Failed to get data address (chunk %d): %s", i, doca_error_get_descr(result));
            exit(-1);
        }
        result = doca_buf_set_data(remote_bufs[i], data, sizes[i]);
        if (result != DOCA_SUCCESS) {
            DOCA_LOG_ERR("Failed to set data for DOCA buffer (chunk %d): %s", i, doca_error_get_descr(result));
            exit(-1);
        }

        results[i] = DOCA_SUCCESS;
        user_data[i].ptr = &results[i];
        result = doca_dma_task_memcpy_alloc_init(dresources.dma_ctx, remote_bufs[i], local_bufs[i],
                                                 user_data[i], &tasks[i]);
        if (result != DOCA_SUCCESS) {
            DOCA_LOG_ERR("Failed to allocate DMA task (chunk %d): %s", i, doca_error_get_descr(result));
            exit(-1);
        }
    }

    dresources.num_remaining_tasks = 0;
    for (int i = 0; i < count; i++) {
        dresources.num_remaining_tasks++;
        result = doca_task_submit(doca_dma_task_memcpy_as_task(tasks[i]));
        if (result != DOCA_SUCCESS) {
            DOCA_LOG_ERR("Failed to submit DMA task (chunk %d): %s", i, doca_error_get_descr(result));
            exit(-1);
        }
    }

    dresources.run_main_loop = true;
    while (dresources.run_main_loop)
        (void)doca_pe_progress(state->pe);

    result = DOCA_SUCCESS;
    for (int i = 0; i < count; i++) {
        if (results[i] != DOCA_SUCCESS) {
            DOCA_LOG_ERR("DMA copy failed (chunk %d): %s", i, doca_error_get_descr(results[i]));
            result = results[i];
        }
    }
    for (int i = 0; i < count; i++) {
        doca_task_free(doca_dma_task_memcpy_as_task(tasks[i]));
        doca_buf_dec_refcount(remote_bufs[i], NULL);
        doca_buf_dec_refcount(local_bufs[i], NULL);
    }
    if (result != DOCA_SUCCESS)
        exit(-1);

    return DOCA_SUCCESS;
}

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

#include <doca_buf.h>
#include <doca_buf_inventory.h>
#include <doca_ctx.h>
#include <doca_sha.h>
#include <doca_pe.h>
#include <doca_error.h>
#include <doca_log.h>
#include <doca_compress.h>

#include "common.hpp"
#include "compress_common.hpp"

#include "init.hpp"

DOCA_LOG_REGISTER(COMPRESS_DEFLATE);

struct compress_resources cresources;
uint64_t max_buf_size = 0, max_output_size = 0;

struct compress_resources dcresources;

// Compress up to BATCH_COMPRESS_N chunks (2 * n parallel raw DEFLATE plane tasks).
// Reads split [exp | sm] planes from DPU-local staging slots and writes compressed
// planes directly into the two 1 MiB halves of each host compressed_data slot.
// Keep both planes in flight for every chunk in the batch.
doca_error_t dpu_compress_batch(int n, const uint64_t* exp_sizes, const uint64_t* sm_sizes,
                                const uint32_t* host_chunk_offsets, uint32_t* out_exp_sizes,
                                uint32_t* out_sm_sizes, uint32_t* out_exp_adlers, uint32_t* out_sm_adlers) {
    struct program_core_objects* state = cresources.state;
    struct doca_buf* src_bufs[2 * BATCH_COMPRESS_N];
    struct doca_buf* dst_bufs[2 * BATCH_COMPRESS_N];
    uint32_t task_adlers[2 * BATCH_COMPRESS_N];

    doca_error_t result;

    assert(compressed_data);

    const uint64_t HALF_SLOT = MAX_CHUNK_SIZE / 2;

    if (n <= 0 || n > BATCH_COMPRESS_N) {
        DOCA_LOG_ERR("Invalid compress batch n=%d (max %d)", n, BATCH_COMPRESS_N);
        exit(-1);
    }

    int t = 0;
    for (int i = 0; i < n; i++) {
        uint64_t local_off = (uint64_t)i * MAX_CHUNK_SIZE;
        uint64_t host_off = (uint64_t)host_chunk_offsets[i] * MAX_CHUNK_SIZE;

        if (exp_sizes[i] == 0 || exp_sizes[i] > max_buf_size || exp_sizes[i] > HALF_SLOT) {
            DOCA_LOG_ERR("Invalid plane0 size %lu (chunk %d)", exp_sizes[i], i);
            exit(-1);
        }

        result = doca_buf_inventory_buf_get_by_data(state->buf_inv, state->local_mmap,
                                                    compressed_data + local_off, exp_sizes[i], &src_bufs[t]);
        if (result != DOCA_SUCCESS) {
            DOCA_LOG_ERR("src buf (chunk %d p0): %s", i, doca_error_get_descr(result));
            exit(-1);
        }
        result = doca_buf_inventory_buf_get_by_addr(state->buf_inv, state->remote_mmap,
                                                    (char*)(compress_mem_dma_addr + host_off), HALF_SLOT,
                                                    &dst_bufs[t]);
        if (result != DOCA_SUCCESS) {
            DOCA_LOG_ERR("dst buf (chunk %d p0): %s", i, doca_error_get_descr(result));
            exit(-1);
        }
        t++;

        if (!sm_sizes[i] || sm_sizes[i] > max_buf_size || sm_sizes[i] > HALF_SLOT) {
            DOCA_LOG_ERR("Invalid plane1 size %lu (chunk %d)", sm_sizes[i], i);
            exit(-1);
        }

        result = doca_buf_inventory_buf_get_by_data(state->buf_inv, state->local_mmap,
                                                    compressed_data + local_off + exp_sizes[i], sm_sizes[i],
                                                    &src_bufs[t]);
        if (result != DOCA_SUCCESS) {
            DOCA_LOG_ERR("src buf (chunk %d p1): %s", i, doca_error_get_descr(result));
            exit(-1);
        }
        result = doca_buf_inventory_buf_get_by_addr(state->buf_inv, state->remote_mmap,
                                                    (char*)(compress_mem_dma_addr + host_off + HALF_SLOT),
                                                    HALF_SLOT, &dst_bufs[t]);
        if (result != DOCA_SUCCESS) {
            DOCA_LOG_ERR("dst buf (chunk %d p1): %s", i, doca_error_get_descr(result));
            exit(-1);
        }
        t++;
    }

    result = submit_compress_deflate_batch(&cresources, src_bufs, dst_bufs, t, task_adlers);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Compress batch task failed: %s", doca_error_get_descr(result));
        exit(-1);
    }

    for (int i = 0; i < n; i++) {
        const int t0 = 2 * i;
        size_t data_len0 = 0, data_len1 = 0;
        result = doca_buf_get_data_len(dst_bufs[t0], &data_len0);
        if (result != DOCA_SUCCESS) {
            DOCA_LOG_ERR("data len (chunk %d p0): %s", i, doca_error_get_descr(result));
            exit(-1);
        }
        out_exp_sizes[i] = data_len0;
        out_exp_adlers[i] = task_adlers[t0];
        assert(data_len0 <= MAX_CHUNK_SIZE / 2);
        result = doca_buf_get_data_len(dst_bufs[t0 + 1], &data_len1);
        if (result != DOCA_SUCCESS) {
            DOCA_LOG_ERR("data len (chunk %d p1): %s", i, doca_error_get_descr(result));
            exit(-1);
        }
        assert(data_len1 <= MAX_CHUNK_SIZE / 2);
        out_sm_sizes[i] = data_len1;
        out_sm_adlers[i] = task_adlers[t0 + 1];
    }

    for (int i = 0; i < t; i++) {
        doca_buf_dec_refcount(dst_bufs[i], NULL);
        doca_buf_dec_refcount(src_bufs[i], NULL);
    }

    return DOCA_SUCCESS;
}

// Decompress up to BATCH_DECOMPRESS_N chunks (2 * n parallel raw DEFLATE inflate tasks).
// Reads packed [exp_comp | sm_comp] records from DPU-local staging slots and writes
// decoded exponent and sign-mantissa planes contiguously into each host slot.
doca_error_t dpu_decompress_batch(int n, const uint32_t* slots, const uint32_t* exp_comp_sizes,
                                  const uint32_t* sm_comp_sizes, const uint64_t* decompressed_exp_sizes,
                                  uint32_t* out_exp_sizes, uint32_t* out_sm_sizes) {
    struct program_core_objects* state = dcresources.state;
    struct doca_buf* src_bufs[2 * BATCH_DECOMPRESS_N];
    struct doca_buf* dst_bufs[2 * BATCH_DECOMPRESS_N];

    doca_error_t result;

    assert(compressed_data);
    if (n <= 0 || n > BATCH_DECOMPRESS_N) {
        DOCA_LOG_ERR("Invalid decompress batch n=%d (max %d)", n, BATCH_DECOMPRESS_N);
        exit(-1);
    }

    int t = 0;
    for (int i = 0; i < n; i++) {
        uint64_t slot_off = (uint64_t)slots[i] * MAX_CHUNK_SIZE;

        if (exp_comp_sizes[i] == 0 || exp_comp_sizes[i] > max_buf_size) {
            DOCA_LOG_ERR("Invalid plane0 size %u (chunk %d)", exp_comp_sizes[i], i);
            exit(-1);
        }

        result = doca_buf_inventory_buf_get_by_data(
            state->buf_inv, state->local_mmap, compressed_data + slot_off, exp_comp_sizes[i], &src_bufs[t]);
        if (result != DOCA_SUCCESS) {
            DOCA_LOG_ERR("Unable to acquire src buffer (chunk %d plane0): %s", i, doca_error_get_descr(result));
            exit(-1);
        }
        result = doca_buf_inventory_buf_get_by_addr(state->buf_inv, state->remote_mmap,
                                                    (char*)(compress_mem_dma_addr + slot_off), max_buf_size,
                                                    &dst_bufs[t]);
        if (result != DOCA_SUCCESS) {
            DOCA_LOG_ERR("Unable to acquire dst buffer (chunk %d plane0): %s", i, doca_error_get_descr(result));
            exit(-1);
        }
        t++;

        if (!sm_comp_sizes[i] || sm_comp_sizes[i] > max_buf_size) {
            DOCA_LOG_ERR("Invalid plane1 size %u (chunk %d)", sm_comp_sizes[i], i);
            exit(-1);
        }

        result = doca_buf_inventory_buf_get_by_data(state->buf_inv, state->local_mmap,
                                                    compressed_data + slot_off + exp_comp_sizes[i],
                                                    sm_comp_sizes[i], &src_bufs[t]);
        if (result != DOCA_SUCCESS) {
            DOCA_LOG_ERR("Unable to acquire src buffer (chunk %d plane1): %s", i, doca_error_get_descr(result));
            exit(-1);
        }
        result = doca_buf_inventory_buf_get_by_addr(
            state->buf_inv, state->remote_mmap,
            (char*)(compress_mem_dma_addr + slot_off + decompressed_exp_sizes[i]), max_buf_size, &dst_bufs[t]);
        if (result != DOCA_SUCCESS) {
            DOCA_LOG_ERR("Unable to acquire dst buffer (chunk %d plane1): %s", i, doca_error_get_descr(result));
            exit(-1);
        }
        t++;
    }

    result = submit_decompress_deflate_batch(&dcresources, src_bufs, dst_bufs, t);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Decompress batch task failed: %s", doca_error_get_descr(result));
        exit(-1);
    }

    for (int i = 0; i < n; i++) {
        const int t0 = 2 * i;
        size_t data_len0 = 0, data_len1 = 0;
        result = doca_buf_get_data_len(dst_bufs[t0], &data_len0);
        if (result != DOCA_SUCCESS) {
            DOCA_LOG_ERR("Unable to get data length (chunk %d plane0): %s", i, doca_error_get_descr(result));
            exit(-1);
        }
        result = doca_buf_get_data_len(dst_bufs[t0 + 1], &data_len1);
        if (result != DOCA_SUCCESS) {
            DOCA_LOG_ERR("Unable to get data length (chunk %d plane1): %s", i, doca_error_get_descr(result));
            exit(-1);
        }
        assert(data_len0 <= MAX_CHUNK_SIZE - 65);
        assert(data_len1 <= MAX_CHUNK_SIZE - 65);
        out_exp_sizes[i] = data_len0;
        out_sm_sizes[i] = data_len1;
    }

    for (int i = 0; i < t; i++) {
        doca_buf_dec_refcount(dst_bufs[i], NULL);
        doca_buf_dec_refcount(src_bufs[i], NULL);
    }

    return DOCA_SUCCESS;
}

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

#ifndef COMPRESS_COMMON_H_
#define COMPRESS_COMMON_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <endian.h>

#include <doca_dev.h>
#include <doca_compress.h>
#include <doca_mmap.h>
#include <doca_error.h>

#define SLEEP_IN_NANOS (10 * 1000)

#define BATCH_DECOMPRESS_N (8)

#define BATCH_COMPRESS_N (8)
#define NUM_COMPRESS_TASKS (2 * BATCH_DECOMPRESS_N)

static_assert(2 * BATCH_COMPRESS_N <= NUM_COMPRESS_TASKS, "The task pool must hold two planes per chunk");

#define DECOMPRESS_SLOT_COUNT (2 * BATCH_DECOMPRESS_N)

enum compress_mode {
    COMPRESS_MODE_COMPRESS_DEFLATE,
    COMPRESS_MODE_DECOMPRESS_DEFLATE,
};

struct compress_resources {
    struct program_core_objects* state;
    struct doca_compress* compress;
    size_t num_remaining_tasks;
    enum compress_mode mode;
    bool run_main_loop;
};

doca_error_t allocate_compress_resources(const char* pci_addr, uint32_t max_bufs,
                                         struct compress_resources* resources);

doca_error_t destroy_compress_resources(struct compress_resources* resources);
doca_error_t submit_decompress_deflate_batch(struct compress_resources* resources, struct doca_buf** src_bufs,
                                             struct doca_buf** dst_bufs, int count);

doca_error_t submit_compress_deflate_batch(struct compress_resources* resources, struct doca_buf** src_bufs,
                                           struct doca_buf** dst_bufs, int count, uint32_t* out_adlers);

doca_error_t compress_task_compress_is_supported(struct doca_devinfo* devinfo);

doca_error_t compress_task_decompress_is_supported(struct doca_devinfo* devinfo);

void compress_completed_callback(struct doca_compress_task_compress_deflate* compress_task,
                                 union doca_data task_user_data, union doca_data ctx_user_data);

void compress_error_callback(struct doca_compress_task_compress_deflate* compress_task,
                             union doca_data task_user_data, union doca_data ctx_user_data);

void decompress_completed_callback(struct doca_compress_task_decompress_deflate* decompress_task,
                                   union doca_data task_user_data, union doca_data ctx_user_data);

void decompress_error_callback(struct doca_compress_task_decompress_deflate* decompress_task,
                               union doca_data task_user_data, union doca_data ctx_user_data);

#endif

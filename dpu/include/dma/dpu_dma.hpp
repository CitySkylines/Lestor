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

#pragma once

#include <stdbool.h>

#include <doca_argp.h>
#include <doca_comm_channel.h>
#include <doca_dev.h>
#include <doca_error.h>
#include <doca_log.h>
#include <doca_pe.h>

#include <doca_buf.h>
#include <doca_buf_inventory.h>
#include <doca_ctx.h>
#include <doca_dma.h>
#include <doca_mmap.h>

#include "common.hpp"
#include "pack.hpp"
#include "utils.hpp"
#include "dpu_structure.hpp"
#include "dma_common.hpp"

extern struct dma_resources dresources;

doca_error_t get_dma_max_buf_size(struct dma_resources* resources, uint64_t* max_buf_size);

doca_error_t allocate_dma_copy_resources(struct dma_resources* resources);

doca_error_t memory_alloc_and_populate(struct doca_mmap* mmap, size_t buffer_len, uint32_t access_flags,
                                       char** buffer);

doca_error_t destroy_dma_copy_resources(struct dma_resources* resources);

doca_error_t dpu_dma_host_mem(uint64_t size, uint64_t offset, uint64_t local_offset);

doca_error_t dpu_dma_read_batch(const uint64_t* sizes, const uint32_t* host_chunk_offsets, int count);

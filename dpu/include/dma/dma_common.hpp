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
#include <doca_dma.h>
#include "common.hpp"

struct dma_resources {
    struct program_core_objects* state; /* Core objects that manage our "state" */
    struct doca_dma* dma_ctx;           /* DOCA DMA context */
    size_t num_remaining_tasks;         /* Number of remaining tasks to process */
    bool run_main_loop;                 /* Should we keep on running the main loop? */
};

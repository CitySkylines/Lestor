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

#include <doca_dev.h>
#include <doca_mmap.h>

doca_error_t open_dma_device(const char* pci, struct doca_dev** dev);
doca_error_t memory_alloc_and_populate(struct doca_mmap* mmap, size_t buffer_len, uint32_t access_flags,
                                       char** buffer);

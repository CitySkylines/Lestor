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

#include <stdint.h>
#include <string.h>
#include <time.h>
#include <netinet/in.h>
#include <errno.h>
#include <sys/epoll.h>
#include <unistd.h>

#include <doca_buf.h>
#include <doca_buf_inventory.h>
#include <doca_ctx.h>
#include <doca_dev.h>
#include <doca_dma.h>
#include <doca_mmap.h>

#include <iostream>
#include "common.hpp"

#include "pack.hpp"
#include "utils.hpp"
#include "host_dma.hpp"
#include "dma_common.hpp"

DOCA_LOG_REGISTER(HOST_DMA);

doca_error_t host_send_to_dpu(struct doca_comm_channel_ep_t* ep, struct doca_comm_channel_addr_t** peer_addr,
                              struct doca_mmap*& mem_mmap, struct doca_dev*& mem_dev, const char* pci,
                              char* mem, size_t mem_size, uint32_t access_flag) {
    doca_error_t result;

    const void* mem_export_desc = nullptr;

    result = open_dma_device(pci, &mem_dev);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to open DOCA DMA device: %s", doca_error_get_descr(result));
        return result;
    }

    result = doca_mmap_create(&mem_mmap);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Unable to create mmap: %s", doca_error_get_descr(result));
        exit(-1);
    }

    result = doca_mmap_add_dev(mem_mmap, mem_dev);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Unable to add device to mmap: %s", doca_error_get_descr(result));
        exit(-1);
    }

    result = memory_alloc_and_populate(mem_mmap, mem_size, access_flag, &mem);
    if (result != DOCA_SUCCESS) {
        exit(-1);
    }

    result = host_export_memory_map_to_dpu(mem_mmap, mem_dev, ep, peer_addr, &mem_export_desc);
    if (result != DOCA_SUCCESS) {
        exit(-1);
    }

    return result;
}

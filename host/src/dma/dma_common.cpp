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

#include <string.h>
#include <unistd.h>

#include <doca_buf_inventory.h>
#include <doca_dev.h>
#include <doca_dma.h>
#include <doca_error.h>
#include <doca_log.h>
#include <doca_mmap.h>
#include <doca_argp.h>

#include "pack.hpp"
#include "utils.hpp"
#include "host_dma.hpp"
#include "dma_common.hpp"

DOCA_LOG_REGISTER(DMA_COMMON);

doca_error_t memory_alloc_and_populate(struct doca_mmap* mmap, size_t buffer_len, uint32_t access_flags,
                                       char** buffer) {
    doca_error_t result;

    result = doca_mmap_set_permissions(mmap, access_flags);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Unable to set access permissions of memory map: %s", doca_error_get_descr(result));
        return result;
    }

    result = doca_mmap_set_memrange(mmap, *buffer, buffer_len);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Unable to set memrange of memory map: %s", doca_error_get_descr(result));
        free(*buffer);
        return result;
    }

    result = doca_mmap_start(mmap);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Unable to populate memory map: %s", doca_error_get_descr(result));
        free(*buffer);
    }

    return result;
}

static doca_error_t check_dev_dma_capable(struct doca_devinfo* devinfo) {
    return doca_dma_cap_task_memcpy_is_supported(devinfo);
}

doca_error_t open_dma_device(const char* pci, struct doca_dev** dev) {
    doca_error_t result;

    result = open_doca_device_with_pci(pci, check_dev_dma_capable, dev);
    if (result != DOCA_SUCCESS)
        DOCA_LOG_ERR("Failed to open DOCA DMA capable device");

    return result;
}

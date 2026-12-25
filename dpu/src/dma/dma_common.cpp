#include <string.h>
#include <unistd.h>

#include <doca_buf_inventory.h>
#include <doca_dev.h>
#include <doca_dma.h>
#include <doca_error.h>
#include <doca_log.h>
#include <doca_mmap.h>
#include <doca_argp.h>

#include "dpu_dma.hpp"
#include "dma_common.hpp"
#include "init.hpp"

DOCA_LOG_REGISTER(DMA_COMMON);

doca_error_t get_dma_max_buf_size(struct dma_resources* resources, uint64_t* max_buf_size) {
    struct doca_devinfo* dma_dev_info = doca_dev_as_devinfo(resources->state->dev);
    doca_error_t result;

    result = doca_dma_cap_task_memcpy_get_max_buf_size(dma_dev_info, max_buf_size);
    if (result != DOCA_SUCCESS)
        DOCA_LOG_ERR("Failed to retrieve maximum buffer size allowed from DOCA DMA device");
    else
        DOCA_LOG_DBG("DOCA DMA device supports maximum buffer size of %" PRIu64 " bytes", *max_buf_size);

    return result;
}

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

doca_error_t check_dev_dma_capable(struct doca_devinfo* devinfo) {
    return doca_dma_cap_task_memcpy_is_supported(devinfo);
}

doca_error_t open_dma_device(const char* pci, struct doca_dev** dev) {
    doca_error_t result;

    result = open_doca_device_with_pci(pci, check_dev_dma_capable, dev);
    if (result != DOCA_SUCCESS)
        DOCA_LOG_ERR("Failed to open DOCA DMA capable device");

    return result;
}

void dma_memcpy_completed_callback(struct doca_dma_task_memcpy*, union doca_data task_user_data,
                                   union doca_data ctx_user_data) {
    struct dma_resources* resources = (struct dma_resources*)ctx_user_data.ptr;
    doca_error_t* result = (doca_error_t*)task_user_data.ptr;

    *result = DOCA_SUCCESS;

    --resources->num_remaining_tasks;
    if (resources->num_remaining_tasks == 0)
        resources->run_main_loop = false;
}

void dma_memcpy_error_callback(struct doca_dma_task_memcpy* dma_task, union doca_data task_user_data,
                               union doca_data ctx_user_data) {
    struct dma_resources* resources = (struct dma_resources*)ctx_user_data.ptr;
    struct doca_task* task = doca_dma_task_memcpy_as_task(dma_task);
    doca_error_t* result = (doca_error_t*)task_user_data.ptr;

    *result = doca_task_get_status(task);

    --resources->num_remaining_tasks;
    if (resources->num_remaining_tasks == 0)
        resources->run_main_loop = false;
}

doca_error_t destroy_dma_copy_resources(struct dma_resources* resources) {
    struct program_core_objects* state = resources->state;
    doca_error_t result = DOCA_SUCCESS, tmp_result;

    if (resources->dma_ctx != NULL) {
        tmp_result = doca_dma_destroy(resources->dma_ctx);
        if (tmp_result != DOCA_SUCCESS) {
            DOCA_ERROR_PROPAGATE(result, tmp_result);
            DOCA_LOG_ERR("Failed to destroy DOCA DMA context: %s", doca_error_get_descr(tmp_result));
        }
    }

    tmp_result = destroy_core_objects(state);
    if (tmp_result != DOCA_SUCCESS) {
        DOCA_ERROR_PROPAGATE(result, tmp_result);
        DOCA_LOG_ERR("Failed to destroy DOCA core objects: %s", doca_error_get_descr(tmp_result));
    }

    free(resources->state);

    return result;
}

doca_error_t allocate_dma_copy_resources(struct dma_resources* resources) {
    struct program_core_objects* state = NULL;
    doca_error_t result, tmp_result;

    uint32_t max_bufs = 2 * MAX_BATCH;

    resources->state = (program_core_objects*)malloc(sizeof(*(resources->state)));
    if (resources->state == NULL) {
        result = DOCA_ERROR_NO_MEMORY;
        DOCA_LOG_ERR("Failed to allocate DOCA program core objects: %s", doca_error_get_descr(result));
        return result;
    }
    state = resources->state;

    result = open_dma_device(dma_cfg.cc_dev_pci_addr, &state->dev);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to open DMA device: %s", doca_error_get_descr(result));
        goto free_state;
    }

    result = create_core_objects(state, max_bufs);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to create core objects: %s", doca_error_get_descr(result));
        goto destroy_core_objects;
    }

    result = doca_dma_create(state->dev, &resources->dma_ctx);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Unable to create DOCA DMA context: %s", doca_error_get_descr(result));
        goto destroy_core_objects;
    }

    state->ctx = doca_dma_as_ctx(resources->dma_ctx);

    result = doca_pe_connect_ctx(state->pe, state->ctx);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Unable to set DOCA progress engine to DOCA DMA: %s", doca_error_get_descr(result));
        goto destroy_dma;
    }

    result = doca_dma_task_memcpy_set_conf(resources->dma_ctx, dma_memcpy_completed_callback,
                                           dma_memcpy_error_callback, NUM_DMA_TASKS);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Unable to set configurations for DMA memcpy task: %s", doca_error_get_descr(result));
        goto destroy_dma;
    }

    return result;

destroy_dma:
    tmp_result = doca_dma_destroy(resources->dma_ctx);
    if (tmp_result != DOCA_SUCCESS) {
        DOCA_ERROR_PROPAGATE(result, tmp_result);
        DOCA_LOG_ERR("Failed to destroy DOCA DMA context: %s", doca_error_get_descr(tmp_result));
    }
destroy_core_objects:
    tmp_result = destroy_core_objects(state);
    if (tmp_result != DOCA_SUCCESS) {
        DOCA_ERROR_PROPAGATE(result, tmp_result);
        DOCA_LOG_ERR("Failed to destroy DOCA core objects: %s", doca_error_get_descr(tmp_result));
    }
free_state:
    free(resources->state);

    return result;
}

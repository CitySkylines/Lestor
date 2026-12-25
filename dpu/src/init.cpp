#include <cstdlib>
#include <cstring>
#include <iostream>
#include <cassert>

#include "init.hpp"
#include "dpu_structure.hpp"
#include "dpu_hashing.hpp"
#include "dpu_compress.hpp"

DOCA_LOG_REGISTER(INIT);

struct dma_copy_cfg dma_cfg;
struct doca_comm_channel_ep_t* ep[CHANNEL_COUNT];
struct doca_comm_channel_addr_t* peer_addr[CHANNEL_COUNT];
struct doca_dev* cc_dev[CHANNEL_COUNT];
struct doca_dev_rep* cc_dev_rep[CHANNEL_COUNT];
struct doca_log_backend* sdk_log;

char chunk_mem_export_desc_buf[CC_MAX_MSG_SIZE];
size_t chunk_mem_export_desc_len;
uint64_t chunk_mem_dma_addr = 0;

char compress_mem_export_desc_buf[CC_MAX_MSG_SIZE];
size_t compress_mem_export_desc_len;
uint64_t compress_mem_dma_addr = 0;

uint32_t num_file_exports = 0;
char file_mem_export_desc_buf[MAX_EXPORT_FILES][CC_MAX_MSG_SIZE];
size_t file_mem_export_desc_len[MAX_EXPORT_FILES];
uint64_t file_mem_dma_addr[MAX_EXPORT_FILES];
struct doca_mmap* file_remote_mmap[MAX_EXPORT_FILES] = {nullptr};

// DPU-local buffers: chunk_data stages SHA-256 digests (up to MAX_BATCH slots),
// while compressed_data stages DMA transfers for compression and decompression.
char* chunk_data = nullptr;
char* compressed_data = nullptr;

void doca_init() {
    doca_error_t result;

    dma_cfg.mode = DMA_COPY_MODE_DPU;

    auto set_pci = [](auto& address, const char* key) {
        const char* pci = std::getenv(key);
        if (!pci || !*pci || std::strlen(pci) >= sizeof(address)) {
            std::cerr << "Set " << key << " to a valid PCI address" << std::endl;
            std::exit(EXIT_FAILURE);
        }
        std::strcpy(address, pci);
    };
    set_pci(dma_cfg.cc_dev_pci_addr, "LESTOR_DPU_PCI");
    set_pci(dma_cfg.cc_dev_rep_pci_addr, "LESTOR_DPU_REP");

    result = doca_log_backend_create_standard();
    if (result != DOCA_SUCCESS) {
        exit(-1);
    }

    result = doca_log_backend_create_with_file_sdk(stderr, &sdk_log);
    if (result != DOCA_SUCCESS) {
        exit(-1);
    }

    result = doca_log_backend_set_sdk_level(sdk_log, DOCA_LOG_LEVEL_WARNING);
    if (result != DOCA_SUCCESS) {
        exit(-1);
    }

    result = doca_argp_init("lestor_dpu", &dma_cfg);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to init ARGP resources: %s", doca_error_get_descr(result));
        exit(-1);
    }

    result = doca_argp_start(0, nullptr);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to parse application input: %s", doca_error_get_descr(result));
        doca_argp_destroy();
        exit(-1);
    }

    for (int i = 0; i < CHANNEL_COUNT; i++) {
        result = init_cc(&dma_cfg, &ep[i], &cc_dev[i], &cc_dev_rep[i]);
        if (result != DOCA_SUCCESS) {
            DOCA_LOG_ERR("Failed to Initiate Comm Channel");
            doca_argp_destroy();
            exit(-1);
        }

        result = doca_comm_channel_ep_listen(ep[i], SERVER_NAMES[i]);
        if (result != DOCA_SUCCESS) {
            DOCA_LOG_ERR("Comm Channel endpoint couldn't start listening: %s", doca_error_get_descr(result));
            exit(-1);
        }
    }
}

void sha_init() {
    struct program_core_objects* state = &resources.state;

    uint32_t max_bufs = 2 * MAX_BATCH;

    memset(&resources, 0, sizeof(resources));

    doca_error_t result =
        open_doca_device_with_pci(dma_cfg.cc_dev_pci_addr, &sha_hash_is_supported, &state->dev);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Unable to open DOCA device for SHA hash task: %s", doca_error_get_descr(result));
        exit(-1);
    }

    result = doca_sha_cap_get_max_src_buf_size(doca_dev_as_devinfo(state->dev), &max_source_buffer_size);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to get maximum source buffer size for DOCA SHA: %s", doca_error_get_descr(result));
        sha_cleanup(&resources);
        exit(-1);
    }

    result = doca_sha_cap_get_min_dst_buf_size(doca_dev_as_devinfo(state->dev), SHA_SAMPLE_ALGORITHM,
                                               &min_dst_sha_buffer_size);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to get minimum destination buffer size for DOCA SHA: %s",
                     doca_error_get_descr(result));
        sha_cleanup(&resources);
        exit(-1);
    }

    result = doca_sha_create(state->dev, &resources.sha_ctx);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Unable to create sha engine: %s", doca_error_get_descr(result));
        sha_cleanup(&resources);
        exit(-1);
    }

    state->ctx = doca_sha_as_ctx(resources.sha_ctx);

    result = create_core_objects(state, max_bufs);
    if (result != DOCA_SUCCESS) {
        sha_cleanup(&resources);
        exit(-1);
    }

    result = doca_pe_connect_ctx(state->pe, state->ctx);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to connect progress engine to context: %s", doca_error_get_descr(result));
        sha_cleanup(&resources);
        exit(-1);
    }

    result = doca_sha_task_hash_set_conf(resources.sha_ctx, sha_hash_completed_callback,
                                         sha_hash_error_callback, LOG_NUM_SHA_TASKS);
    if (result != DOCA_SUCCESS) {
        sha_cleanup(&resources);
        exit(-1);
    }

    result = doca_ctx_set_state_changed_cb(state->ctx, sha_state_changed_callback);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Unable to set SHA state change callback: %s", doca_error_get_descr(result));
        sha_cleanup(&resources);
        exit(-1);
    }

    if (result != DOCA_SUCCESS) {
        sha_cleanup(&resources);
        exit(-1);
    }

    std::cout << "DOCA SHA Init Done!" << std::endl;

    result = doca_mmap_set_memrange(state->local_mmap, chunk_data, MAX_CHUNK_SIZE);
    if (result != DOCA_SUCCESS) {
        sha_cleanup(&resources);
        exit(-1);
    }

    result = doca_mmap_start(state->local_mmap);
    if (result != DOCA_SUCCESS) {
        sha_cleanup(&resources);
        exit(-1);
    }

    std::cout << "Destination Buffer Init Done!" << std::endl;

    result = doca_mmap_create_from_export(NULL, (const void*)chunk_mem_export_desc_buf,
                                          chunk_mem_export_desc_len, state->dev, &(state->remote_mmap));
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to create memory map from export: %s", doca_error_get_descr(result));
        exit(-1);
    }

    std::cout << "Source Buffer Init Done!" << std::endl;

    for (uint32_t i = 0; i < num_file_exports; i++) {
        result = doca_mmap_create_from_export(NULL, (const void*)file_mem_export_desc_buf[i],
                                              file_mem_export_desc_len[i], state->dev, &file_remote_mmap[i]);
        if (result != DOCA_SUCCESS) {
            DOCA_LOG_ERR("failed to map exported file %u from export: %s", i, doca_error_get_descr(result));
            exit(-1);
        }
    }
    if (num_file_exports)
        std::cout << "mapped " << num_file_exports << " exported files into SHA device" << std::endl;

    ctx_user_data.ptr = &resources;
    doca_ctx_set_user_data(state->ctx, ctx_user_data);

    result = doca_ctx_start(state->ctx);
    if (result != DOCA_SUCCESS) {
        sha_cleanup(&resources);
        exit(-1);
    }

    std::cout << "CTX Init Done" << std::endl;
}

void compress_init(struct dma_copy_cfg* cfg) {
    struct program_core_objects* state;

    uint32_t max_bufs = 4 * BATCH_COMPRESS_N;
    doca_error_t result;

    cresources.mode = COMPRESS_MODE_COMPRESS_DEFLATE;
    result = allocate_compress_resources(cfg->cc_dev_pci_addr, max_bufs, &cresources);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to allocate compress resources: %s", doca_error_get_descr(result));
        exit(-1);
    }
    state = cresources.state;

    result = doca_compress_cap_task_decompress_deflate_get_max_buf_size(doca_dev_as_devinfo(state->dev),
                                                                        &max_buf_size);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to query compress max buf size: %s", doca_error_get_descr(result));
        exit(-1);
    }

    max_output_size = max_buf_size;

    result = doca_ctx_start(state->ctx);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to start context: %s", doca_error_get_descr(result));
        exit(-1);
    }

    assert(compressed_data);

    result = doca_mmap_set_memrange(state->local_mmap, compressed_data,
                                    (size_t)DECOMPRESS_SLOT_COUNT * MAX_CHUNK_SIZE);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to set mmap memory range: %s", doca_error_get_descr(result));
        exit(-1);
    }

    result = doca_mmap_start(state->local_mmap);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to start mmap: %s", doca_error_get_descr(result));
        exit(-1);
    }

    std::cout << "Destination Buffer Init Done!" << std::endl;

    result = doca_mmap_create_from_export(NULL, (const void*)compress_mem_export_desc_buf,
                                          compress_mem_export_desc_len, state->dev, &(state->remote_mmap));
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to create memory map from export: %s", doca_error_get_descr(result));
        exit(-1);
    }

    std::cout << "Source Buffer Init Done!" << std::endl;

    std::cout << "DOCA Compress Init Done!" << std::endl;
}

void decompress_init(struct dma_copy_cfg* cfg) {
    struct program_core_objects* state;

    uint32_t max_bufs = 4 * BATCH_DECOMPRESS_N;
    doca_error_t result;

    dcresources.mode = COMPRESS_MODE_DECOMPRESS_DEFLATE;
    result = allocate_compress_resources(cfg->cc_dev_pci_addr, max_bufs, &dcresources);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to allocate compress resources: %s", doca_error_get_descr(result));
        exit(-1);
    }
    state = dcresources.state;

    result = doca_compress_cap_task_decompress_deflate_get_max_buf_size(doca_dev_as_devinfo(state->dev),
                                                                        &max_buf_size);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to query compress max buf size: %s", doca_error_get_descr(result));
        exit(-1);
    }

    max_output_size = max_buf_size;

    result = doca_ctx_start(state->ctx);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to start context: %s", doca_error_get_descr(result));
        exit(-1);
    }

    assert(compressed_data);

    result = doca_mmap_set_memrange(state->local_mmap, compressed_data,
                                    (size_t)DECOMPRESS_SLOT_COUNT * MAX_CHUNK_SIZE);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to set mmap memory range: %s", doca_error_get_descr(result));
        exit(-1);
    }

    result = doca_mmap_start(state->local_mmap);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to start mmap: %s", doca_error_get_descr(result));
        exit(-1);
    }

    std::cout << "Destination Buffer Init Done!" << std::endl;

    result = doca_mmap_create_from_export(NULL, (const void*)compress_mem_export_desc_buf,
                                          compress_mem_export_desc_len, state->dev, &(state->remote_mmap));
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to create memory map from export: %s", doca_error_get_descr(result));
        exit(-1);
    }

    std::cout << "Source Buffer Init Done!" << std::endl;

    std::cout << "DOCA Decompress Init Done!" << std::endl;
}

void dma_init() {
    struct program_core_objects* state = NULL;

    uint32_t access_flags = DOCA_ACCESS_FLAG_LOCAL_READ_WRITE;
    uint64_t max_buf_size;

    union doca_data ctx_user_data = {0};
    doca_error_t result;

    result = allocate_dma_copy_resources(&dresources);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to allocate DMA copy resources: %s", doca_error_get_descr(result));
        exit(-1);
    }
    state = dresources.state;

    dresources.num_remaining_tasks = 1;

    result = get_dma_max_buf_size(&dresources, &max_buf_size);
    if (result != DOCA_SUCCESS || max_buf_size < MAX_CHUNK_SIZE) {
        DOCA_LOG_ERR("The DMA device cannot transfer a full slot");
        exit(-1);
    }

    ctx_user_data.ptr = &dresources;
    doca_ctx_set_user_data(state->ctx, ctx_user_data);

    result = doca_ctx_start(state->ctx);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Unable to start DMA context: %s", doca_error_get_descr(result));
        exit(-1);
    }

    result = memory_alloc_and_populate(state->local_mmap, (size_t)DECOMPRESS_SLOT_COUNT * MAX_CHUNK_SIZE,
                                       access_flags, (char**)&compressed_data);
    if (result != DOCA_SUCCESS) {
        exit(-1);
    }

    result = doca_mmap_create_from_export(NULL, (const void*)chunk_mem_export_desc_buf,
                                          chunk_mem_export_desc_len, state->dev, &(state->remote_mmap));
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to create memory map from export: %s", doca_error_get_descr(result));
        exit(-1);
    }

    std::cout << "DOCA DMA Init Done!" << std::endl;
}

// Start DOCA Comm Channel listeners, receive exported host memory descriptors
// on MAIN_CHANNEL (chunk_data ring, compressed_data ring, and optional shard
// mmaps), initialize SHA/Compress/Decompress/DMA engines, and await host ready
// handshakes on HASH/COMPRESS/STORE channels.
void init() {
    chunk_data = new char[MAX_CHUNK_SIZE];
    assert(chunk_data);

    compressed_data = new char[(size_t)DECOMPRESS_SLOT_COUNT * MAX_CHUNK_SIZE];
    assert(compressed_data);

    doca_init();
    std::cout << "Waiting for Lestor host." << std::endl;

    doca_error_t result = dpu_receive_export_desc(ep[MAIN_CHANNEL], &peer_addr[MAIN_CHANNEL],
                                                  chunk_mem_export_desc_buf, &chunk_mem_export_desc_len);
    if (result != DOCA_SUCCESS) {
        doca_argp_destroy();
        exit(-1);
    }

    result = dpu_receive_addr(ep[MAIN_CHANNEL], &peer_addr[MAIN_CHANNEL], chunk_mem_dma_addr);
    if (result != DOCA_SUCCESS) {
        doca_argp_destroy();
        exit(-1);
    }

    result = dpu_receive_export_desc(ep[MAIN_CHANNEL], &peer_addr[MAIN_CHANNEL], compress_mem_export_desc_buf,
                                     &compress_mem_export_desc_len);
    if (result != DOCA_SUCCESS) {
        doca_argp_destroy();
        exit(-1);
    }

    result = dpu_receive_addr(ep[MAIN_CHANNEL], &peer_addr[MAIN_CHANNEL], compress_mem_dma_addr);

    if (result != DOCA_SUCCESS) {
        doca_argp_destroy();
        exit(-1);
    }

    {
        uint64_t n = 0;
        result = dpu_receive_addr(ep[MAIN_CHANNEL], &peer_addr[MAIN_CHANNEL], n);
        if (result != DOCA_SUCCESS) {
            doca_argp_destroy();
            exit(-1);
        }
        if (n > MAX_EXPORT_FILES) {
            DOCA_LOG_ERR("file export count %lu exceeds MAX_EXPORT_FILES %d", (unsigned long)n,
                         MAX_EXPORT_FILES);
            doca_argp_destroy();
            exit(-1);
        }
        num_file_exports = (uint32_t)n;
        for (uint32_t i = 0; i < num_file_exports; i++) {
            result = dpu_receive_export_desc(ep[MAIN_CHANNEL], &peer_addr[MAIN_CHANNEL],
                                             file_mem_export_desc_buf[i], &file_mem_export_desc_len[i]);
            if (result != DOCA_SUCCESS) {
                doca_argp_destroy();
                exit(-1);
            }
            result = dpu_receive_addr(ep[MAIN_CHANNEL], &peer_addr[MAIN_CHANNEL], file_mem_dma_addr[i]);
            if (result != DOCA_SUCCESS) {
                doca_argp_destroy();
                exit(-1);
            }
        }
        DOCA_LOG_INFO("DPU received %u file exports", num_file_exports);
    }

    sha_init();

    compress_init(&dma_cfg);

    decompress_init(&dma_cfg);

    dma_init();

    for (int channel : {HASH_CHANNEL, COMPRESS_CHANNEL, STORE_CHANNEL}) {
        if (wait_for_successful_status_msg(ep[channel], &peer_addr[channel]) != DOCA_SUCCESS) {
            DOCA_LOG_ERR("Host handshake failed on channel %d", channel);
            std::exit(EXIT_FAILURE);
        }
    }
    std::cout << "Lestor DPU ready." << std::endl;
}

void doca_destroy() {
    doca_error result;

    for (int i = 0; i < CHANNEL_COUNT; i++) {
        result = destroy_cc(ep[i], peer_addr[i], cc_dev[i], cc_dev_rep[i]);
        if (result != DOCA_SUCCESS) {
            DOCA_LOG_ERR("Failed to destroy DOCA Comm Channel");
        }
    }

    doca_argp_destroy();
}

void sha_destroy() {
    sha_cleanup(&resources);
}

void compress_destroy() {
    doca_error result = destroy_compress_resources(&cresources);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to destroy compress resources: %s", doca_error_get_descr(result));
        exit(-1);
    }
}

void decompress_destroy() {
    doca_error result = destroy_compress_resources(&dcresources);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to destroy compress resources: %s", doca_error_get_descr(result));
        exit(-1);
    }
}

void dma_destroy() {
    struct program_core_objects* state = dresources.state;
    doca_error result = request_stop_ctx(state->pe, state->ctx);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Unable to stop context: %s", doca_error_get_descr(result));
    }
    state->ctx = NULL;

    result = destroy_dma_copy_resources(&dresources);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to destroy DMA copy resources: %s", doca_error_get_descr(result));
        exit(-1);
    }
}

void destroy() {
    for (uint32_t i = 0; i < num_file_exports; ++i)
        doca_mmap_destroy(file_remote_mmap[i]);
    sha_destroy();
    compress_destroy();
    decompress_destroy();
    dma_destroy();
    doca_destroy();
    delete[] chunk_data;
    delete[] compressed_data;
}

#include <iostream>
#include <cassert>
#include <algorithm>
#include <filesystem>
#include <sys/stat.h>

#include "init.hpp"
#include "parameters.hpp"
#include "engine.hpp"
#include "tensorcdc_chunking.hpp"

DOCA_LOG_REGISTER(INIT);

struct dma_copy_cfg dma_cfg;

struct doca_comm_channel_ep_t* ep[CHANNEL_COUNT];
struct doca_comm_channel_addr_t* peer_addr[CHANNEL_COUNT];
struct doca_dev* cc_dev[CHANNEL_COUNT];
struct doca_dev_rep* cc_dev_rep[CHANNEL_COUNT];
struct doca_log_backend* sdk_log;
char* chunk_data = nullptr;

rigtorp::MPMCQueue<int> chunk_queue(MAX_QUEUE_SIZE);
packet_t hash_batch[MAX_BATCH];
int hash_batch_count = 0;

void flush_hash_batch() {
    if (hash_batch_count <= 0)
        return;
    doca_error_t result =
        host_send_batch(ep[HASH_CHANNEL], &peer_addr[HASH_CHANNEL], hash_batch, (uint32_t)hash_batch_count);
    hash_batch_count = 0;
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to flush hash batch to DPU: %s", doca_error_get_descr(result));
        exit(-1);
    }
}

char* compressed_data = nullptr;

char* decompressed_data = nullptr;
char* deltaBuffer = nullptr;
std::vector<FileExport> g_file_exports;

static std::pair<std::shared_ptr<uint8_t>, size_t> mmap_file_ro(const std::string& path) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        std::cerr << "failed to open " << path << std::endl;
        exit(-1);
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        std::cerr << "failed to stat " << path << std::endl;
        close(fd);
        exit(-1);
    }
    size_t size = (size_t)st.st_size;
    void* addr = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (addr == MAP_FAILED) {
        std::cerr << "failed to mmap " << path << std::endl;
        exit(-1);
    }
    return {std::shared_ptr<uint8_t>(static_cast<uint8_t*>(addr), [size](uint8_t* p) { munmap(p, size); }),
            size};
}

int file_mapping_index(const std::string& file_path) {
    std::string canon = std::filesystem::weakly_canonical(file_path).string();
    for (size_t i = 0; i < g_file_exports.size(); i++)
        if (g_file_exports[i].canon_path == canon)
            return (int)i;
    return -1;
}

// Keep every local DOCA mapping alive until the DPU has finished its last batch.
struct Export {
    doca_mmap* mapping = nullptr;
    doca_dev* device = nullptr;
};

static std::vector<Export> exports;

static void export_memory(char* data, size_t size, uint32_t access) {
    auto& item = exports.emplace_back();
    auto result = host_send_to_dpu(ep[MAIN_CHANNEL], &peer_addr[MAIN_CHANNEL], item.mapping, item.device,
                                   dma_cfg.cc_dev_pci_addr, data, size, access);
    if (result != DOCA_SUCCESS ||
        host_send_addr(data, ep[MAIN_CHANNEL], &peer_addr[MAIN_CHANNEL]) != DOCA_SUCCESS)
        throw std::runtime_error("Failed to export host memory to the DPU");
}

// Memory-map all model shards read-only and complete the file-export portion of
// the MAIN_CHANNEL handshake (zero exports when LESTOR_LEVER_E=0).
void export_model_files_to_dpu(const std::string& dir_path, const std::vector<std::string>& models) {
    for (const auto& model : models) {
        for (const auto& path : model_files(std::filesystem::path(dir_path) / model)) {
            auto [buf, size] = mmap_file_ro(path);
            g_file_exports.push_back({std::move(buf), size, std::filesystem::weakly_canonical(path).string()});
        }
    }
    // The peer always waits for a count, even when all input uses the shared ring.
    const size_t count = export_source_files ? g_file_exports.size() : 0;
    if (count > MAX_EXPORT_FILES)
        throw std::runtime_error("Too many mapped files. Set LESTOR_LEVER_E=0");
    if (host_send_addr(reinterpret_cast<const char*>(count), ep[MAIN_CHANNEL], &peer_addr[MAIN_CHANNEL]) !=
        DOCA_SUCCESS)
        throw std::runtime_error("Failed to send file count");
    for (size_t i = 0; i < count; ++i) {
        const auto& file = g_file_exports[i];
        export_memory(reinterpret_cast<char*>(file.buf.get()), file.size, DOCA_ACCESS_FLAG_PCI_READ_ONLY);
    }
}

// Initialize DOCA Comm Channel endpoints, connect MAIN_CHANNEL, and export both
// 2 GiB DMA rings (chunk_data and compressed_data) to the DPU.
void doca_init() {
    doca_error_t result;
    dma_cfg.mode = DMA_COPY_MODE_HOST;

    auto pci = std::getenv("LESTOR_HOST_PCI");
    if (!pci || !*pci || strlen(pci) >= sizeof(dma_cfg.cc_dev_pci_addr))
        throw std::runtime_error("Set LESTOR_HOST_PCI to the BlueField PCI address on the host");
    std::strcpy(dma_cfg.cc_dev_pci_addr, pci);

    result = doca_log_backend_create_standard();
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Doca Log Backend Failed to Create Standard");
        exit(-1);
    }

    result = doca_log_backend_create_with_file_sdk(stderr, &sdk_log);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Doca Log Backend Failed to Create With File Sdk");
        exit(-1);
    }

    result = doca_log_backend_set_sdk_level(sdk_log, DOCA_LOG_LEVEL_WARNING);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Doca Log Backend Failed to Set Sdk Level");
        exit(-1);
    }

    result = doca_argp_init("lestor_host", &dma_cfg);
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
    }

    result = host_connect_dpu(ep[MAIN_CHANNEL], &peer_addr[MAIN_CHANNEL], SERVER_NAMES[0]);

    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Host Failed to Connect to DPU");

        doca_argp_destroy();
        exit(-1);
    }

    export_memory(chunk_data, MAP_CHUNK_SIZE, DOCA_ACCESS_FLAG_PCI_READ_WRITE);
    export_memory(compressed_data, MAP_CHUNK_SIZE, DOCA_ACCESS_FLAG_PCI_READ_WRITE);
}

void init() {
    for (int i = 0; i < MAX_QUEUE_SIZE; ++i)
        chunk_queue.emplace(i);
    chunk_data = new char[MAP_CHUNK_SIZE];
    compressed_data = new char[MAP_CHUNK_SIZE];
    decompressed_data = new char[MAX_CHUNK_SIZE];
    deltaBuffer = new char[MAX_CHUNK_SIZE];
}

void doca_destroy() {
    for (int i = 0; i < CHANNEL_COUNT; ++i) {
        if (ep[i])
            destroy_cc(ep[i], peer_addr[i], cc_dev[i], cc_dev_rep[i]);
    }
    for (auto& item : exports) {
        if (item.mapping)
            doca_mmap_destroy(item.mapping);
        if (item.device)
            doca_dev_close(item.device);
    }
    exports.clear();
    doca_argp_destroy();
}

void destroy() {
    doca_destroy();
    g_file_exports.clear();
    delete[] chunk_data;
    delete[] compressed_data;
    delete[] decompressed_data;
    delete[] deltaBuffer;
}

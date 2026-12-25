#pragma once

#include <fstream>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <filesystem>
#include <zlib.h>
#include "parameters.hpp"

#include <doca_buf.h>
#include <doca_buf_inventory.h>
#include <doca_log.h>
#include "host_communication.hpp"
#include "host_dma.hpp"
#include "dma_common.hpp"

#include "rigtorp/MPMCQueue.h"
#include "host_structure.hpp"

extern struct dma_copy_cfg dma_cfg;

extern struct doca_comm_channel_ep_t* ep[CHANNEL_COUNT];
extern struct doca_comm_channel_addr_t* peer_addr[CHANNEL_COUNT];
extern struct doca_dev* cc_dev[CHANNEL_COUNT];
extern struct doca_dev_rep* cc_dev_rep[CHANNEL_COUNT];
extern struct doca_log_backend* sdk_log;
void doca_init();
void doca_destroy();
extern char* chunk_data;

extern rigtorp::MPMCQueue<int> chunk_queue;

#include <vector>
#include <memory>

struct FileExport {
    std::shared_ptr<uint8_t> buf;
    size_t size = 0;
    std::string canon_path;
};

extern std::vector<FileExport> g_file_exports;
void export_model_files_to_dpu(const std::string& dir_path, const std::vector<std::string>& models);
int file_mapping_index(const std::string& file_path);
extern packet_t hash_batch[MAX_BATCH];
extern int hash_batch_count;

void flush_hash_batch();

extern char* compressed_data;

extern char* decompressed_data;
extern char* deltaBuffer;
void init();

void destroy();

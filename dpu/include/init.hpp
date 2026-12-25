#pragma once

#include <fstream>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>

#include <doca_buf.h>
#include <doca_buf_inventory.h>
#include <doca_log.h>
#include "dpu_communication.hpp"
#include "dpu_dma.hpp"

#include "dpu_structure.hpp"

constexpr int MAX_QUEUE_SIZE = 1024;
const uint64_t MAX_CHUNK_SIZE = 2097152;

const int MAIN_CHANNEL = 0;
const int HASH_CHANNEL = 1;
const int COMPRESS_CHANNEL = 2;
const int STORE_CHANNEL = 3;
const int DECOMPRESS_CHANNEL = 4;

extern struct dma_copy_cfg dma_cfg;
extern struct doca_comm_channel_ep_t* ep[CHANNEL_COUNT];
extern struct doca_comm_channel_addr_t* peer_addr[CHANNEL_COUNT];
extern struct doca_dev* cc_dev[CHANNEL_COUNT];
extern struct doca_dev_rep* cc_dev_rep[CHANNEL_COUNT];
extern struct doca_log_backend* sdk_log;

extern char chunk_mem_export_desc_buf[CC_MAX_MSG_SIZE];
extern size_t chunk_mem_export_desc_len;
extern uint64_t chunk_mem_dma_addr;

extern char compress_mem_export_desc_buf[CC_MAX_MSG_SIZE];
extern size_t compress_mem_export_desc_len;
extern uint64_t compress_mem_dma_addr;

extern uint32_t num_file_exports;
extern char file_mem_export_desc_buf[MAX_EXPORT_FILES][CC_MAX_MSG_SIZE];
extern size_t file_mem_export_desc_len[MAX_EXPORT_FILES];
extern uint64_t file_mem_dma_addr[MAX_EXPORT_FILES];
extern struct doca_mmap* file_remote_mmap[MAX_EXPORT_FILES];

extern char* chunk_data;
extern char* compressed_data;

void doca_init();
void init();

void doca_destroy();
void destroy();

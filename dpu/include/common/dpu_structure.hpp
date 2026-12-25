#pragma once

#include <cstdint>
#include <doca_dev.h>

#include <cassert>
#include <limits>
#include <vector>
#include <string>

#define CC_MAX_MSG_SIZE 4080

inline constexpr const char* SERVER_NAMES[5] = {"dpu server 0", "dpu server 1", "dpu server 2", "dpu server 3",
                                                "dpu server 4"};

constexpr int CHANNEL_COUNT = 5;

#define NUM_DMA_TASKS (MAX_BATCH)

#define CC_MAX_QUEUE_SIZE 8192
#define SLEEP_IN_NANOS (10 * 1000)

#define MAX_BATCH 16

#define MAX_EXPORT_FILES 512
#define STATUS_SUCCESS true
#define STATUS_FAILURE false

enum dma_copy_mode { DMA_COPY_MODE_HOST, DMA_COPY_MODE_DPU };

struct cc_msg_dma_status {
    bool is_success;
};

struct dma_copy_cfg {
    enum dma_copy_mode mode;

    char cc_dev_pci_addr[DOCA_DEVINFO_PCI_ADDR_SIZE];
    char cc_dev_rep_pci_addr[DOCA_DEVINFO_REP_PCI_ADDR_SIZE];
};

// Both endpoints use the same little-endian packet layout on x86-64 and AArch64.
// Request types carried on HASH_CHANNEL, COMPRESS_CHANNEL, STORE_CHANNEL, and DECOMPRESS_CHANNEL.
enum request_type_t : uint8_t { DPU_HASHING = 0, DPU_COMPRESS = 1, DPU_DECOMPRESS = 2, HOST_FINISHED = 4 };

// Sentinel export_id selecting the shared host DMA ring (chunk_data) instead of
// a read-only exported shard mapping (used for FWR-reordered data or LESTOR_LEVER_E=0).
constexpr uint32_t PI_SLOT_EXPORT_ID = UINT32_MAX;

constexpr uint32_t SHA256_BYTES = 32;

// 96-byte wire message exchanged between lestor_host and lestor_dpu over DOCA Comm Channel.
// Field roles vary by stage:
//   - DPU_HASHING:    chunk_size = raw bytes, tensor_offset = offset in tensor,
//                     export_id/file_offset select direct shard mmap or shared ring slot.
//   - DPU_COMPRESS:   request sets exponent_size = sign_mant_size = chunk_size / 2;
//                     reply on STORE_CHANNEL returns compressed plane sizes, chunk_size = exp + sm,
//                     and packs (sm_adler << 32) | exp_adler into tensor_offset.
//   - DPU_DECOMPRESS: request sets chunk_size = exp + sm compressed bytes,
//                     tensor_offset = expected uncompressed chunk length;
//                     reply ACK sets chunk_size = decompressed batch count.
struct packet_t {
    request_type_t request_type = DPU_HASHING;
    uint32_t model_id = 0, file_id = 0, tensor_id = 0, chunk_id = 0;
    uint32_t chunk_size = 0;
    int chunk_offset = -1; // Slot number in the shared DMA ring.
    uint64_t tensor_offset = 0;
    unsigned char hash[SHA256_BYTES]{};
    uint32_t exponent_size = 0, sign_mant_size = 0;
    uint64_t file_offset = 0;
    uint32_t export_id = 0;

    packet_t() = default;

    explicit packet_t(request_type_t type) : request_type(type) {}

    packet_t(request_type_t type, uint32_t model, uint32_t file, uint32_t tensor, uint32_t chunk, uint32_t size,
             int slot, uint64_t offset)
        : request_type(type), model_id(model), file_id(file), tensor_id(tensor), chunk_id(chunk),
          chunk_size(size), chunk_offset(slot), tensor_offset(offset) {}

    packet_t(request_type_t type, uint32_t size, int slot, uint32_t exp, uint32_t sm)
        : request_type(type), chunk_size(size), chunk_offset(slot), exponent_size(exp), sign_mant_size(sm) {}
};

static_assert(sizeof(packet_t) == 96, "Host and DPU packets must be 96 bytes");
static_assert(MAX_BATCH * sizeof(packet_t) <= CC_MAX_MSG_SIZE, "A batch must fit in one channel message");

/**
 * @file chunking_common.cpp
 * @author WASL
 * @brief Implementations of functions common across all chunking techniques
 * @version 0.1
 * @date 2023-02-02
 *
 * @copyright Copyright (c) 2023
 *
 */

// Adapted from DedupBench to queue tensor chunks for the DPU.
#include "chunking_common.hpp"
#include "engine.hpp"
#include "init.hpp"

#include <cstring>
#include <stdexcept>

// Cut one HTDC chunk, acquire a free DMA ring slot from chunk_queue, and enqueue
// a DPU_HASHING request (flushed every MAX_BATCH chunks). Reordered chunks (or runs
// with LESTOR_LEVER_E=0) are copied into chunk_data; unpermuted chunks reference
// their exported read-only shard mapping directly.
uint64_t Chunking_Technique::create_chunk(char* data, uint64_t remaining, uint64_t tensor_offset,
                                          int32_t export_id, uint64_t file_offset, bool reordered) {
    const auto size = find_cutpoint(data, remaining);
    if (!size || size > remaining || size > MAX_CHUNK_SIZE || size % 2)
        throw std::runtime_error("Invalid BF16 chunk boundary");
    if (!tensor_offset)
        chunk_id = 0;
    int slot;
    while (!chunk_queue.try_pop(slot)) {
    }
    packet_t request(DPU_HASHING, dedup_index->get_model_id(), dedup_index->get_file_id(),
                     dedup_index->get_tensor_id(), chunk_id++, size, slot, tensor_offset);
    // Reordered weights have a different layout from the original file mapping.
    if (reordered || !export_source_files) {
        std::memcpy(chunk_data + uint64_t(slot) * MAX_CHUNK_SIZE, data, size);
        request.export_id = PI_SLOT_EXPORT_ID;
    } else {
        request.export_id = export_id;
        request.file_offset = file_offset;
    }
    ++dedup_index->chunk_count;
    hash_batch[hash_batch_count++] = request;
    if (hash_batch_count == MAX_BATCH)
        flush_hash_batch();
    return size;
}

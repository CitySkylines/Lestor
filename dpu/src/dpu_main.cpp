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

#include <iostream>
#include <stdlib.h>
#include <string.h>
#include <thread>

#include <doca_buf.h>
#include <doca_buf_inventory.h>
#include <doca_log.h>
#include <doca_ctx.h>
#include "pack.hpp"
#include "dpu_structure.hpp"
#include "dpu_communication.hpp"
#include "dpu_dma.hpp"

#include "init.hpp"
#include "dpu_hashing.hpp"
#include "dpu_compress.hpp"
#include "tools.hpp"

DOCA_LOG_REGISTER(DPU);

// DPU-side worker entry points for Lestor's Selective Pipeline Partitioning (SPP)
// and Asynchronous Pipeline Orchestration (APO):
//   - dpu_hasher      (ARM Core 0): batched hardware SHA-256 on HASH_CHANNEL.
//   - dpu_compresser  (ARM Core 1): batched DMA-in + raw DEFLATE on COMPRESS/STORE_CHANNEL.
//   - dpu_decompresser(ARM Core 2): per-slot DMA-in + raw DEFLATE inflate on DECOMPRESS_CHANNEL.
// The host drains STORE_CHANNEL completely before connecting DECOMPRESS_CHANNEL,
// separating compression and decompression access to the shared DMA staging buffer.

namespace {
void check(doca_error_t result, const char* operation) {
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("%s failed: %s", operation, doca_error_get_descr(result));
        std::exit(EXIT_FAILURE);
    }
}

// Each channel sends its end marker as a separate one-packet message.
uint32_t read_batch(int channel, packet_t* packets, uint32_t limit, request_type_t type) {
    uint32_t n = 0;
    check(dpu_receive_batch(ep[channel], &peer_addr[channel], packets, n), "Receive batch");
    if (n == 1 && packets[0].request_type == HOST_FINISHED)
        return 0;
    if (!n || n > limit) {
        DOCA_LOG_ERR("Invalid batch length %u", n);
        std::exit(EXIT_FAILURE);
    }
    for (uint32_t i = 0; i < n; ++i) {
        auto& p = packets[i];
        if (p.request_type != type || !p.chunk_size || p.chunk_size > MAX_CHUNK_SIZE || p.chunk_offset < 0 ||
            p.chunk_offset >= MAX_QUEUE_SIZE) {
            DOCA_LOG_ERR("Invalid chunk request");
            std::exit(EXIT_FAILURE);
        }
    }
    return n;
}

// Core 0 worker: executes hardware SHA-256 batches directly against exported
// host DMA rings or read-only shard mappings and returns digests on HASH_CHANNEL.
void dpu_hasher() {
    stick_this_thread_to_core(0);
    packet_t packets[MAX_BATCH];
    uint64_t sizes[MAX_BATCH], slots[MAX_BATCH], offsets[MAX_BATCH];
    uint32_t exports[MAX_BATCH];
    unsigned char* hashes[MAX_BATCH];
    while (auto n = read_batch(HASH_CHANNEL, packets, MAX_BATCH, DPU_HASHING)) {
        for (uint32_t i = 0; i < n; ++i) {
            auto& p = packets[i];
            sizes[i] = p.chunk_size;
            slots[i] = p.chunk_offset;
            offsets[i] = p.file_offset;
            exports[i] = p.export_id;
            hashes[i] = p.hash;
        }
        check(sha_create_batch(sizes, slots, exports, offsets, hashes, n), "SHA-256");
        check(dpu_send_batch(ep[HASH_CHANNEL], &peer_addr[HASH_CHANNEL], packets, n), "Send hashes");
    }
    check(dpu_send_result(ep[HASH_CHANNEL], &peer_addr[HASH_CHANNEL], packet_t(HOST_FINISHED)),
          "Finish hashing");
}

// Core 1 worker: stages batches of split BF16 planes via DMA, compresses both
// planes in parallel via DOCA DEFLATE into host half-slots, and emits metadata +
// packed Adler-32 checksums on STORE_CHANNEL.
void dpu_compresser() {
    stick_this_thread_to_core(1);
    packet_t packets[MAX_BATCH];
    constexpr auto limit = BATCH_COMPRESS_N;
    uint64_t sizes[limit], exp[limit], sm[limit];
    uint32_t slots[limit], exp_out[limit], sm_out[limit], exp_adler[limit], sm_adler[limit];
    while (auto n = read_batch(COMPRESS_CHANNEL, packets, limit, DPU_COMPRESS)) {
        for (uint32_t i = 0; i < n; ++i) {
            const auto& p = packets[i];
            assert(p.exponent_size && p.exponent_size == p.sign_mant_size &&
                   p.exponent_size * 2 == p.chunk_size);
            sizes[i] = p.chunk_size;
            slots[i] = p.chunk_offset;
            exp[i] = p.exponent_size;
            sm[i] = p.sign_mant_size;
        }
        // DMA packs the batch into consecutive local slots. DEFLATE writes
        // the two planes to separate halves of each original host slot.
        check(dpu_dma_read_batch(sizes, slots, n), "DMA input");
        check(dpu_compress_batch(n, exp, sm, slots, exp_out, sm_out, exp_adler, sm_adler), "Compress planes");
        for (uint32_t i = 0; i < n; ++i) {
            auto& p = packets[i];
            p.exponent_size = exp_out[i];
            p.sign_mant_size = sm_out[i];
            p.chunk_size = exp_out[i] + sm_out[i];
            p.tensor_offset = (uint64_t(sm_adler[i]) << 32) | exp_adler[i];
            check(dpu_send_result(ep[STORE_CHANNEL], &peer_addr[STORE_CHANNEL], p), "Send compression result");
        }
    }
    check(dpu_send_result(ep[STORE_CHANNEL], &peer_addr[STORE_CHANNEL], packet_t(HOST_FINISHED)),
          "Finish compression");
}

// Core 2 worker: reads packed [exp | sm] records for restore batches via DMA,
// inflates both planes contiguously into host compressed_data, and sends one
// batch acknowledgement on DECOMPRESS_CHANNEL.
void dpu_decompresser() {
    stick_this_thread_to_core(2);
    packet_t packets[MAX_BATCH];
    constexpr auto limit = BATCH_DECOMPRESS_N;
    uint32_t slots[limit], exp[limit], sm[limit], exp_out[limit], sm_out[limit];
    uint64_t decoded[limit];
    while (auto n = read_batch(DECOMPRESS_CHANNEL, packets, limit, DPU_DECOMPRESS)) {
        for (uint32_t i = 0; i < n; ++i) {
            auto& p = packets[i];
            slots[i] = p.chunk_offset;
            assert(slots[i] < DECOMPRESS_SLOT_COUNT);
            exp[i] = p.exponent_size;
            sm[i] = p.sign_mant_size;
            assert(exp[i] && sm[i] && exp[i] + sm[i] == p.chunk_size);
            assert(p.tensor_offset && p.tensor_offset % 2 == 0 && p.tensor_offset <= MAX_CHUNK_SIZE);
            decoded[i] = p.tensor_offset / 2;
            check(dpu_dma_host_mem(p.chunk_size, slots[i], uint64_t(slots[i]) * MAX_CHUNK_SIZE),
                  "Read compressed planes");
        }
        check(dpu_decompress_batch(n, slots, exp, sm, decoded, exp_out, sm_out), "Decompress planes");
        for (uint32_t i = 0; i < n; ++i)
            assert(exp_out[i] == decoded[i] && sm_out[i] == decoded[i]);
        // The host can reuse the whole batch once every plane has been written.
        packet_t ack(DPU_DECOMPRESS);
        ack.chunk_size = n;
        check(dpu_send_result(ep[DECOMPRESS_CHANNEL], &peer_addr[DECOMPRESS_CHANNEL], ack),
              "Acknowledge decompression");
    }
}
} // namespace

int main() {
    init();
    std::thread hasher(dpu_hasher), compressor(dpu_compresser), decompressor(dpu_decompresser);
    hasher.join();
    compressor.join();
    decompressor.join();
    destroy();
    std::cout << "Lestor DPU finished." << std::endl;
    return 0;
}

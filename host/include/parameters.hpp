#pragma once

#include <iostream>
#include <unordered_set>
#include <set>
#include <string>
#include <cstdlib>

// Host-side pipeline sizing and DOCA channel assignments (SPP & APO).
// Two 2 GiB DMA rings (chunk_data and compressed_data) each hold MAX_QUEUE_SIZE
// slots of MAX_CHUNK_SIZE bytes. PLANE_HEADROOM reserves 4 KiB per 1 MiB half-slot
// so incompressible raw DEFLATE streams never overflow their destination plane.
constexpr int CHANNEL_COUNT = 5;
constexpr uint64_t PLANE_HEADROOM = 4096;
constexpr uint64_t MAX_CHUNK_SIZE = 2097152;
const int MAX_QUEUE_SIZE = 1024;
constexpr uint64_t MAP_CHUNK_SIZE = MAX_CHUNK_SIZE * MAX_QUEUE_SIZE;
// Number of chunks dispatched per DPU raw DEFLATE batch (2 planes per chunk).
const int BATCH_DECOMPRESS_N = 8;
const int BATCH_COMPRESS_N = 8;
// DOCA Comm Channel indices shared with lestor_dpu.
const int MAIN_CHANNEL = 0;       // DMA memory export handshake
const int HASH_CHANNEL = 1;       // Host -> DPU SHA-256 batches and digest replies
const int COMPRESS_CHANNEL = 2;   // Host -> DPU raw DEFLATE compression batches
const int STORE_CHANNEL = 3;      // DPU -> Host compressed plane sizes and Adler-32s
const int DECOMPRESS_CHANNEL = 4; // Host -> DPU decompression batches and batch ACKs

inline std::string lestor_env_path(const char* env_name, const char* def) {
    const char* v = std::getenv(env_name);
    std::string s = (v && *v) ? std::string(v) : std::string(def);
    if (!s.empty() && s.back() != '/')
        s += '/';
    return s;
}

inline const std::string DEDUP_PATH = lestor_env_path("LESTOR_DEDUP_PATH", "./deduplicated/");
inline const std::string RESTORE_PATH = lestor_env_path("LESTOR_RESTORE_PATH", "./restored/");

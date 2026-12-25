#pragma once

#include <string>
#include <cstdint>

#include "tensor_index.hpp"

// The manifest maps tensor references to SHA-256 digests and packed plane locations.
namespace lestor_manifest {
constexpr const char* MANIFEST_FILENAME = "manifest.lsm";

constexpr uint32_t PAYLOAD_CODEC_DEFLATE_RAW = 2;

struct ManifestCounts {
    uint64_t models = 0;
    uint64_t files = 0;
    uint64_t tensors = 0;
    uint64_t refs = 0;
    uint64_t unique = 0;
};

uint64_t manifest_write(const TensorIndex& idx, const std::string& dedup_dir);

bool manifest_load(TensorIndex& out, const std::string& dedup_dir, std::string* err);

bool manifest_compare(const TensorIndex& live, const TensorIndex& loaded, ManifestCounts* counts);
} // namespace lestor_manifest

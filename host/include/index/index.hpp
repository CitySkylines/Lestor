#pragma once

#include <cstdint>
#include <string>
#include <unordered_set>

class DedupIndex {
  public:
    uint64_t total_bytes = 0;
    uint64_t deduplication_bytes = 0;
    uint64_t reduction_bytes = 0;
    uint64_t chunk_count = 0;
    uint64_t header_size = 0;

    // Only the hash consumer inserts digests.
    bool add_chunk_hash(const std::string& chunk_hash);
    virtual ~DedupIndex() = default;
    virtual void add_file_metadata(std::string file_path) = 0;

  private:
    std::unordered_set<std::string> chunk_hashes;
};

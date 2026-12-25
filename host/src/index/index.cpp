#include "index.hpp"

bool DedupIndex::add_chunk_hash(const std::string& chunk_hash) {
    return chunk_hashes.insert(chunk_hash).second;
}

/**
 * @file chunking.hpp
 * @author WASL
 * @brief Declarations for all chunking techniques
 * @version 0.1
 * @date 2023-01-31
 * 
 * @copyright Copyright (c) 2023
 * 
 */

// Adapted from DedupBench for tensor-local boundaries and DPU hashing.
#pragma once
#include "tensor_index.hpp"
#include <cstdint>
#include <filesystem>
#include <memory>

class Chunking_Technique {
  protected:
    uint64_t create_chunk(char* data, uint64_t remaining, uint64_t tensor_offset, int32_t export_id,
                          uint64_t file_offset, bool reordered);
    virtual uint64_t find_cutpoint(char* data, uint64_t size) = 0;

  private:
    uint32_t chunk_id = 0;

  public:
    std::unique_ptr<TensorIndex> dedup_index = std::make_unique<TensorIndex>();
    virtual ~Chunking_Technique() = default;
};

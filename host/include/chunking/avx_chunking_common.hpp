// Adapted from DedupBench for BF16 tensors.
#pragma once
#include "chunking_common.hpp"
#include <sys/types.h>

class AVX_Chunking_Technique : public Chunking_Technique {
  protected:
    void find_max_bf16_avx512(char* data, uint64_t start, uint64_t end, uint8_t& exp, uint8_t& sm);
    void range_scan_geq_bf16_avx512(char* data, uint64_t start, uint64_t end, uint8_t exp, uint8_t sm,
                                    ssize_t& primary, ssize_t& fallback);
};

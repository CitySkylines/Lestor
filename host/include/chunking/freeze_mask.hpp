#pragma once
#include <cstdint>
#include <cstddef>
#include <vector>

// Frozen Weight Reordering (FWR) kernels operating on BF16 elements (uint16_t):
// per-element change counting, 8-bit bucket quantization (0..255), stable counting-sort
// permutation generation, materialized gather/scatter, and streaming 256-bucket passes.
void fm_quantize_id255(const std::vector<uint16_t>& cnt, std::vector<uint8_t>& q);
std::vector<uint32_t> fm_perm_argsort_u8(const std::vector<uint8_t>& q);
void fm_bucket_off256(const uint8_t* q, size_t n, size_t off[256]);
void fm_bucket_hist256_range(const uint8_t* q, size_t lo, size_t hi, size_t cnt[256]);
void fm_accumulate_counts_u16(const uint16_t* cur, const uint16_t* base, size_t n, std::vector<uint16_t>& cnt);
void fm_gather_u16(const uint16_t* src, const std::vector<uint32_t>& perm, uint16_t* dst);
void fm_gather_u16_range(const uint16_t* src, const std::vector<uint32_t>& perm, uint16_t* dst, size_t lo,
                         size_t hi);
void fm_scatter_u16(const uint16_t* src, const std::vector<uint32_t>& perm, uint16_t* dst);
void fm_scatter_bucket_u16(const uint16_t* src, const uint8_t* q, size_t n, uint16_t* dst);
void fm_scatter_bucket_u16_range(const uint16_t* src, const uint8_t* q, uint16_t* dst, size_t lo, size_t hi,
                                 size_t cur[256]);
void fm_gather_bucket_u16(const uint16_t* src, const uint8_t* q, size_t n, uint16_t* dst);

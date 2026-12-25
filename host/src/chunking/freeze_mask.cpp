#include "freeze_mask.hpp"
#include <immintrin.h>
#include <cstring>
#include <algorithm>

// Saturate per-weight mismatch counts into 8-bit FWR buckets (0 = frozen across all variants).
void fm_quantize_id255(const std::vector<uint16_t>& cnt, std::vector<uint8_t>& q) {
    q.resize(cnt.size());
    for (size_t i = 0; i < cnt.size(); ++i)
        q[i] = cnt[i] < 255 ? (uint8_t)cnt[i] : (uint8_t)255;
}

// Prefix sums and a forward scan preserve the order of equal change counts.
std::vector<uint32_t> fm_perm_argsort_u8(const std::vector<uint8_t>& q) {
    std::vector<uint32_t> idx(q.size());
    size_t cnt[256] = {0};
    for (uint8_t v : q)
        ++cnt[v];
    size_t off[256];
    size_t acc = 0;
    for (int b = 0; b < 256; ++b) {
        off[b] = acc;
        acc += cnt[b];
    }
    for (size_t i = 0; i < q.size(); ++i)
        idx[off[q[i]]++] = (uint32_t)i;
    return idx;
}

void fm_bucket_off256(const uint8_t* q, size_t n, size_t off[256]) {
    size_t cnt[256] = {0};
    for (size_t i = 0; i < n; ++i)
        ++cnt[q[i]];
    size_t acc = 0;
    for (int b = 0; b < 256; ++b) {
        off[b] = acc;
        acc += cnt[b];
    }
}

void fm_bucket_hist256_range(const uint8_t* q, size_t lo, size_t hi, size_t cnt[256]) {
    for (size_t i = lo; i < hi; ++i)
        ++cnt[q[i]];
}

// Accumulate elementwise BF16 mismatches (cur[i] != base[i]) using AVX-512 when available.
void fm_accumulate_counts_u16(const uint16_t* cur, const uint16_t* base, size_t n, std::vector<uint16_t>& cnt) {
    size_t i = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    for (; i + 32 <= n; i += 32) {
        __m512i c = _mm512_loadu_si512(cur + i);
        __m512i b = _mm512_loadu_si512(base + i);
        __m512i ones = _mm512_maskz_set1_epi16(_mm512_cmpneq_epi16_mask(c, b), 1);
        uint16_t* p = cnt.data() + i;
        _mm512_storeu_si512(p, _mm512_add_epi16(_mm512_loadu_si512(p), ones));
    }
#endif
    for (; i < n; ++i)
        cnt[i] += (uint16_t)(cur[i] != base[i]);
}

// Forward FWR permutation using materialized index table: dst[j] = src[perm[j]].
void fm_gather_u16(const uint16_t* src, const std::vector<uint32_t>& perm, uint16_t* dst) {
    const size_t n = perm.size();
    constexpr size_t D = 32;
    for (size_t j = 0; j < n; ++j) {
        if (j + D < n)
            __builtin_prefetch(src + perm[j + D], 0, 0);
        dst[j] = src[perm[j]];
    }
}

void fm_gather_u16_range(const uint16_t* src, const std::vector<uint32_t>& perm, uint16_t* dst, size_t lo,
                         size_t hi) {
    const size_t n = perm.size();
    constexpr size_t D = 32;
    for (size_t j = lo; j < hi; ++j) {
        if (j + D < n)
            __builtin_prefetch(src + perm[j + D], 0, 0);
        dst[j] = src[perm[j]];
    }
}

// Inverse FWR permutation using materialized index table: dst[perm[j]] = src[j].
void fm_scatter_u16(const uint16_t* src, const std::vector<uint32_t>& perm, uint16_t* dst) {
    const size_t n = perm.size();
    constexpr size_t D = 32;
    for (size_t j = 0; j < n; ++j) {
        if (j + D < n)
            __builtin_prefetch(dst + perm[j + D], 1, 0);
        dst[perm[j]] = src[j];
    }
}

// Streaming forward FWR permutation directly from 8-bit bucket counts (no uint32_t perm table).
void fm_scatter_bucket_u16(const uint16_t* src, const uint8_t* q, size_t n, uint16_t* dst) {
    size_t off[256];
    fm_bucket_off256(q, n, off);
    for (size_t i = 0; i < n; ++i)
        dst[off[q[i]]++] = src[i];
}

void fm_scatter_bucket_u16_range(const uint16_t* src, const uint8_t* q, uint16_t* dst, size_t lo, size_t hi,
                                 size_t cur[256]) {
    for (size_t i = lo; i < hi; ++i)
        dst[cur[q[i]]++] = src[i];
}

// Streaming inverse FWR permutation directly from 8-bit bucket counts.
void fm_gather_bucket_u16(const uint16_t* src, const uint8_t* q, size_t n, uint16_t* dst) {
    size_t cur[256];
    fm_bucket_off256(q, n, cur);
    for (size_t i = 0; i < n; ++i)
        dst[i] = src[cur[q[i]]++];
}

#include <iostream>
#include "host_structure.hpp"
#include <iomanip>
#include <immintrin.h>
#include <stdio.h>
#include <cstring>

#include "tools.hpp"

std::string hash_to_string(const unsigned char* hash) {
    static const char* digits = "0123456789abcdef";
    std::string s((size_t)SHA256_BYTES * 2, '0');
    for (uint32_t i = 0; i < SHA256_BYTES; i++) {
        s[2 * i] = digits[hash[i] >> 4];
        s[2 * i + 1] = digits[hash[i] & 0xF];
    }
    return s;
}

// DDC bitwise XOR delta kernel (AVX-512): delta = new_buffer ^ base_buffer.
// Used identically for forward delta encoding and restore-time delta decoding.
void XOR_avx512(const char* new_buffer, uint64_t new_size, const char* base_buffer, uint64_t base_size,
                char* delta_buffer, uint64_t& delta_size) {
    uint64_t common_len = std::min(new_size, base_size);
    uint64_t i = 0;

    for (; i + 64 <= common_len; i += 64) {
        __m512i va = _mm512_loadu_si512((const void*)(new_buffer + i));
        __m512i vb = _mm512_loadu_si512((const void*)(base_buffer + i));

        __m512i vres = _mm512_xor_si512(va, vb);

        _mm512_storeu_si512((void*)(delta_buffer + i), vres);
    }

    if (i < common_len) {
        uint64_t remaining = common_len - i;

        __mmask64 mask = (1ULL << remaining) - 1;

        __m512i va = _mm512_maskz_loadu_epi8(mask, (const void*)(new_buffer + i));
        __m512i vb = _mm512_maskz_loadu_epi8(mask, (const void*)(base_buffer + i));

        __m512i vres = _mm512_xor_si512(va, vb);

        _mm512_mask_storeu_epi8((void*)(delta_buffer + i), mask, vres);

        i = common_len;
    }

    if (new_size > base_size) {
        uint64_t copy_len = new_size - base_size;

        memcpy(delta_buffer + base_size, new_buffer + base_size, copy_len);
    }

    delta_size = new_size;
}

void split_bf16(uint16_t bf, uint8_t& exponent, uint8_t& sign_mantissa) {
    exponent = static_cast<uint8_t>((bf >> 7) & 0xFFu);
    uint8_t sign = static_cast<uint8_t>((bf >> 15) & 0x1u);
    uint8_t mant = static_cast<uint8_t>(bf & 0x7Fu);
    sign_mantissa = static_cast<uint8_t>((sign << 7) | mant);
}

uint16_t merge_bf16(uint8_t exponent, uint8_t sign_mantissa) {
    uint16_t sign = static_cast<uint16_t>((sign_mantissa >> 7) & 0x1u);
    uint16_t mant = static_cast<uint16_t>(sign_mantissa & 0x7Fu);
    uint16_t bf = static_cast<uint16_t>((sign << 15) | (static_cast<uint16_t>(exponent) << 7) | mant);
    return bf;
}

// DDC field-level decomposition (AVX-512): split `size` BF16 elements into
// separate exponent (bits [14:7]) and combined sign+mantissa ([15]<<7 | [6:0]) planes.
void split_bf16_avx512(const uint16_t* bfs, uint8_t* exponents, uint8_t* sign_mants, size_t size) {
    constexpr size_t VEC = 32;
    size_t i = 0;

    const __m512i mask_mant = _mm512_set1_epi16(0x7F);

    for (; i + VEC <= size; i += VEC) {
        __m512i v = _mm512_loadu_si512(bfs + i);

        __m512i v_exp = _mm512_srli_epi16(v, 7);

        __m512i v_sign = _mm512_slli_epi16(_mm512_srli_epi16(v, 15), 7);

        __m512i v_mant = _mm512_and_si512(v, mask_mant);

        __m512i v_sm = _mm512_or_si512(v_sign, v_mant);

        __m256i exp8 = _mm512_cvtepi16_epi8(v_exp);
        __m256i sm8 = _mm512_cvtepi16_epi8(v_sm);

        _mm256_storeu_si256((__m256i*)(exponents + i), exp8);
        _mm256_storeu_si256((__m256i*)(sign_mants + i), sm8);
    }

    for (; i < size; i++) {
        uint16_t v = bfs[i];
        exponents[i] = (v >> 7) & 0xFF;
        sign_mants[i] = ((v >> 15) << 7) | (v & 0x7F);
    }
}

// Inverse DDC field recombination (AVX-512): merge separate exponent and
// sign+mantissa byte planes back into `size` interleaved BF16 elements.
void merge_bf16_avx512(uint16_t* bfs, const uint8_t* exponents, const uint8_t* sign_mants, size_t size) {
    constexpr size_t VEC = 32;
    size_t i = 0;

    const __m512i mask_mant = _mm512_set1_epi16(0x7F);

    for (; i + VEC <= size; i += VEC) {
        __m256i v_exp8 = _mm256_loadu_si256((const __m256i*)(exponents + i));
        __m256i v_sm8 = _mm256_loadu_si256((const __m256i*)(sign_mants + i));

        __m512i v_exp16 = _mm512_cvtepu8_epi16(v_exp8);
        __m512i v_sm16 = _mm512_cvtepu8_epi16(v_sm8);

        __m512i v_sign = _mm512_slli_epi16(_mm512_srli_epi16(v_sm16, 7), 15);

        __m512i v_mant = _mm512_and_si512(v_sm16, mask_mant);

        __m512i v_exp = _mm512_slli_epi16(v_exp16, 7);

        __m512i v_bf = _mm512_or_si512(_mm512_or_si512(v_sign, v_exp), v_mant);

        _mm512_storeu_si512((__m512i*)(bfs + i), v_bf);
    }

    for (; i < size; i++) {
        uint16_t sign = (sign_mants[i] >> 7) & 1;
        uint16_t mant = sign_mants[i] & 0x7F;
        bfs[i] = (sign << 15) | (uint16_t(exponents[i]) << 7) | mant;
    }
}

bool check_files_equal(const std::filesystem::path& p1, const std::filesystem::path& p2) {
    if (std::filesystem::file_size(p1) != std::filesystem::file_size(p2)) {
        return false;
    }

    std::ifstream f1(p1, std::ios::binary);
    std::ifstream f2(p2, std::ios::binary);

    if (!f1 || !f2) {
        return false;
    }

    static const size_t BUF_SIZE = 1024 * 1024;
    std::vector<char> buf1(BUF_SIZE);
    std::vector<char> buf2(BUF_SIZE);

    auto left = std::filesystem::file_size(p1);
    while (left) {
        auto length = std::min<uintmax_t>(left, BUF_SIZE);
        if (!f1.read(buf1.data(), length) || !f2.read(buf2.data(), length) ||
            std::memcmp(buf1.data(), buf2.data(), length) != 0)
            return false;
        left -= length;
    }
    return true;
}

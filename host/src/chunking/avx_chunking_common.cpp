/**
 * @file avx_chunking_common.cpp
 * @author WASL
 * @brief Implementations of functions common across all AVX chunking techniques
 * @version 0.1
 * @date 2023-02-02
 *
 * @copyright Copyright (c) 2023
 *
 */

// Adapted from DedupBench for BF16 exponent and sign/mantissa scans (HTDC).
// BF16 bit layout: [15] sign (1 bit), [14:7] exponent (8 bits), [6:0] mantissa (7 bits).
// HTDC extracts exp = (v >> 7) & 0xFF and sm = ((v & 0x8000) >> 8) | (v & 0x7F).
#include "avx_chunking_common.hpp"
#include <immintrin.h>

// HTDC Phase 1 (window initialization): compute max(exp) and max(sm) across
// [start_pos, end_pos), processing 32 BF16 weights per AVX-512 vector.
void AVX_Chunking_Technique::find_max_bf16_avx512(char* buff, uint64_t start_pos, uint64_t end_pos,
                                                  uint8_t& max_exponent, uint8_t& max_sign_mantissa) {
    const uint64_t total_elems = (end_pos - start_pos) / 2;

    const uint64_t elems_per_vec = 32;
    uint64_t vec_count = total_elems / elems_per_vec;
    uint64_t tail_count = total_elems % elems_per_vec;

    __m512i v_max_exp = _mm512_set1_epi16(0);
    __m512i v_max_signmant = _mm512_set1_epi16(0);

    const __m512i mask_exp = _mm512_set1_epi16(0x00FF);
    const __m512i mask_sign = _mm512_set1_epi16(0x8000);
    const __m512i mask_mant = _mm512_set1_epi16(0x007F);

    const uint16_t* ptr = reinterpret_cast<uint16_t*>(buff + start_pos);

    for (uint64_t vidx = 0; vidx < vec_count; vidx++) {
        __m512i v = _mm512_loadu_si512((const __m512i*)(ptr + vidx * elems_per_vec));

        __m512i v_exp_shifted = _mm512_srli_epi16(v, 7);
        __m512i v_exp = _mm512_and_si512(v_exp_shifted, mask_exp);

        __m512i v_sign_bit = _mm512_and_si512(v, mask_sign);
        __m512i v_sign_shifted = _mm512_srli_epi16(v_sign_bit, 8);
        __m512i v_mant = _mm512_and_si512(v, mask_mant);
        __m512i v_signmant = _mm512_or_si512(v_sign_shifted, v_mant);

        v_max_exp = _mm512_max_epu16(v_max_exp, v_exp);
        v_max_signmant = _mm512_max_epu16(v_max_signmant, v_signmant);
    }

    uint16_t tmp_exp_arr[elems_per_vec];
    uint16_t tmp_signmant_arr[elems_per_vec];
    _mm512_storeu_si512((__m512i*)tmp_exp_arr, v_max_exp);
    _mm512_storeu_si512((__m512i*)tmp_signmant_arr, v_max_signmant);

    uint16_t cur_max_exp = 0;
    uint16_t cur_max_signmant = 0;
    for (uint64_t idx = 0; idx < elems_per_vec; idx++) {
        if (tmp_exp_arr[idx] > cur_max_exp) {
            cur_max_exp = tmp_exp_arr[idx];
        }
        if (tmp_signmant_arr[idx] > cur_max_signmant) {
            cur_max_signmant = tmp_signmant_arr[idx];
        }
    }

    const uint16_t* tail_ptr = ptr + vec_count * elems_per_vec;
    for (uint64_t idx = 0; idx < tail_count; idx++) {
        uint16_t v = tail_ptr[idx];
        uint16_t exponent = (v >> 7) & 0x00FF;
        uint16_t sign_mant = ((v & 0x8000) >> 8) | (v & 0x007F);

        if (exponent > cur_max_exp) {
            cur_max_exp = exponent;
        }
        if (sign_mant > cur_max_signmant) {
            cur_max_signmant = sign_mant;
        }
    }

    max_exponent = static_cast<uint8_t>(cur_max_exp & 0xFF);
    max_sign_mantissa = static_cast<uint8_t>(cur_max_signmant & 0xFF);
    return;
}

// HTDC Phase 2 (hierarchical extremum scan): find the byte offsets of the first
// weight with exp >= target_exponent (primary) and the first with sm >= target_sign_mantissa
// (fallback) in [start_pos, end_pos), or -1 if no element qualifies.
void AVX_Chunking_Technique::range_scan_geq_bf16_avx512(char* buff, uint64_t start_pos, uint64_t end_pos,
                                                        uint8_t target_exponent, uint8_t target_sign_mantissa,
                                                        ssize_t& pos_exp, ssize_t& pos_signmant) {
    const uint64_t total_elems = (end_pos - start_pos) / 2;

    const uint64_t elems_per_vec = 32;
    uint64_t vec_count = total_elems / elems_per_vec;
    uint64_t tail_count = total_elems % elems_per_vec;

    pos_exp = -1;
    pos_signmant = -1;

    const __m512i mask_exp = _mm512_set1_epi16(0x00FF);
    const __m512i mask_sign = _mm512_set1_epi16(0x8000);
    const __m512i mask_mant = _mm512_set1_epi16(0x007F);

    const __m512i tgt_exp_vec = _mm512_set1_epi16(target_exponent);
    const __m512i tgt_sm_vec = _mm512_set1_epi16(target_sign_mantissa);

    const uint16_t* ptr = reinterpret_cast<uint16_t*>(buff + start_pos);

    for (uint64_t vidx = 0; vidx < vec_count; vidx++) {
        __m512i v = _mm512_loadu_si512((__m512i const*)(ptr + vidx * elems_per_vec));

        __m512i v_exp_shifted = _mm512_srli_epi16(v, 7);
        __m512i v_exp = _mm512_and_si512(v_exp_shifted, mask_exp);

        __m512i v_sign_bit = _mm512_and_si512(v, mask_sign);
        __m512i v_sign_shifted = _mm512_srli_epi16(v_sign_bit, 8);
        __m512i v_mant = _mm512_and_si512(v, mask_mant);
        __m512i v_signmant = _mm512_or_si512(v_sign_shifted, v_mant);

        __mmask32 comp_exp = _mm512_cmpge_epu16_mask(v_exp, tgt_exp_vec);
        __mmask32 comp_sm = _mm512_cmpge_epu16_mask(v_signmant, tgt_sm_vec);

        if (comp_exp and pos_exp == -1) {
            uint32_t offset = __builtin_ctz(comp_exp);
            uint64_t element_pos = vidx * elems_per_vec + offset;
            pos_exp = start_pos + element_pos * 2;
        }

        if (comp_sm and pos_signmant == -1) {
            uint32_t offset = __builtin_ctz(comp_sm);
            uint64_t element_pos = vidx * elems_per_vec + offset;
            pos_signmant = start_pos + element_pos * 2;
        }

        if (pos_exp != -1 and pos_signmant != -1) {
            break;
        }
    }

    const uint16_t* tail_ptr = ptr + vec_count * elems_per_vec;
    for (uint64_t idx = 0; idx < tail_count; idx++) {
        if (pos_exp != -1 and pos_signmant != -1) {
            return;
        }

        uint16_t v = tail_ptr[idx];
        uint16_t exponent = (v >> 7) & 0x00FF;
        uint16_t sign_mant = ((v & 0x8000) >> 8) | (v & 0x007F);

        if (pos_exp == -1 and exponent >= target_exponent) {
            pos_exp = start_pos + (vec_count * elems_per_vec + idx) * 2;
        }

        if (pos_signmant == -1 and sign_mant >= target_sign_mantissa) {
            pos_signmant = start_pos + (vec_count * elems_per_vec + idx) * 2;
        }
    }
}

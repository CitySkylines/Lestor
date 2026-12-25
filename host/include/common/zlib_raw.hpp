#pragma once
// The permutation masks and DPU payloads both use raw DEFLATE streams.
#include <cstddef>

size_t lestor_deflate_raw(unsigned char* dst, size_t dst_cap, const unsigned char* src, size_t src_len,
                          const char* who);
size_t lestor_inflate_raw(unsigned char* dst, size_t dst_cap, const unsigned char* src, size_t src_len,
                          const char* who);

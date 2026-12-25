#include "zlib_raw.hpp"
#include <zlib.h>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>

size_t lestor_deflate_raw(unsigned char* dst, size_t dst_cap, const unsigned char* src, size_t src_len,
                          const char* who) {
    assert(src_len < UINT32_MAX && dst_cap < UINT32_MAX);
    z_stream s{};
    int r = deflateInit2(&s, Z_DEFAULT_COMPRESSION, Z_DEFLATED, -15, 8, Z_DEFAULT_STRATEGY);
    if (r != Z_OK) {
        std::cerr << "[ZLIB] " << who << ": deflateInit2 err " << r << std::endl;
        exit(-1);
    }
    s.next_in = const_cast<unsigned char*>(src);
    s.avail_in = (uInt)src_len;
    s.next_out = dst;
    s.avail_out = (uInt)dst_cap;
    r = deflate(&s, Z_FINISH);
    if (r != Z_STREAM_END) {
        std::cerr << "[ZLIB] " << who << ": deflate err " << r << " (src=" << src_len << " cap=" << dst_cap
                  << ")" << std::endl;
        exit(-1);
    }
    const size_t out = s.total_out;
    deflateEnd(&s);
    return out;
}

size_t lestor_inflate_raw(unsigned char* dst, size_t dst_cap, const unsigned char* src, size_t src_len,
                          const char* who) {
    assert(src_len < UINT32_MAX && dst_cap < UINT32_MAX);
    z_stream s{};
    int r = inflateInit2(&s, -15);
    if (r != Z_OK) {
        std::cerr << "[ZLIB] " << who << ": inflateInit2 err " << r << std::endl;
        exit(-1);
    }
    s.next_in = const_cast<unsigned char*>(src);
    s.avail_in = (uInt)src_len;
    s.next_out = dst;
    s.avail_out = (uInt)dst_cap;
    r = inflate(&s, Z_FINISH);
    if (r != Z_STREAM_END) {
        std::cerr << "[ZLIB] " << who << ": inflate err " << r << " (src=" << src_len << " cap=" << dst_cap
                  << ")" << std::endl;
        exit(-1);
    }
    const size_t out = s.total_out;
    inflateEnd(&s);
    return out;
}

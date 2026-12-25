#pragma once

#include <doca_argp.h>
#include <doca_error.h>
#include <doca_dev.h>
#include <doca_sha.h>
#include <doca_log.h>

#include "compress_common.hpp"

extern struct compress_resources cresources;
extern uint64_t max_buf_size, max_output_size;

extern struct compress_resources dcresources;
doca_error_t dpu_compress_batch(int n, const uint64_t* exp_sizes, const uint64_t* sm_sizes,
                                const uint32_t* host_chunk_offsets, uint32_t* out_exp_sizes,
                                uint32_t* out_sm_sizes, uint32_t* out_exp_adlers, uint32_t* out_sm_adlers);
doca_error_t dpu_decompress_batch(int n, const uint32_t* slots, const uint32_t* exp_comp_sizes,
                                  const uint32_t* sm_comp_sizes, const uint64_t* decompressed_exp_sizes,
                                  uint32_t* out_exp_sizes, uint32_t* out_sm_sizes);

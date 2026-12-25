#pragma once

#include <doca_argp.h>
#include <doca_error.h>
#include <doca_dev.h>
#include <doca_sha.h>
#include <doca_log.h>

#define MAX_USER_DATA_LEN 1024
#define MAX_DATA_LEN (MAX_USER_DATA_LEN + 1)
#define MIN_USER_DATA_LEN 1

#define SLEEP_IN_NANOS (10 * 1000)

#define LOG_NUM_SHA_TASKS (5)
#define SHA_SAMPLE_ALGORITHM (DOCA_SHA_ALGORITHM_SHA256)

struct sha_resources {
    struct program_core_objects state;
    struct doca_sha* sha_ctx;
    size_t num_remaining_tasks;
    bool run_main_loop;
};

extern struct sha_resources resources;

extern uint32_t min_dst_sha_buffer_size;
extern uint64_t max_source_buffer_size;

extern union doca_data ctx_user_data;

doca_error_t sha_hash_is_supported(struct doca_devinfo* devinfo);

doca_error_t sha_cleanup(struct sha_resources* resources);

void sha_hash_completed_callback(struct doca_sha_task_hash* sha_hash_task, union doca_data task_user_data,
                                 union doca_data ctx_user_data);

void sha_hash_error_callback(struct doca_sha_task_hash* sha_hash_task, union doca_data task_user_data,
                             union doca_data ctx_user_data);

void sha_state_changed_callback(const union doca_data user_data, struct doca_ctx* ctx,
                                enum doca_ctx_states prev_state, enum doca_ctx_states next_state);

doca_error_t sha_create_batch(const uint64_t* sizes, const uint64_t* offsets, const uint32_t* export_ids,
                              const uint64_t* file_offsets, unsigned char* const* hash_dsts, uint32_t count);

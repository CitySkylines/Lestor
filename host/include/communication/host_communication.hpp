#pragma once

#include <doca_argp.h>
#include <doca_comm_channel.h>
#include <doca_dev.h>
#include <doca_error.h>
#include <doca_log.h>
#include <doca_pe.h>

#include "common.hpp"
#include "host_structure.hpp"

doca_error_t init_cc(struct dma_copy_cfg* cfg, struct doca_comm_channel_ep_t** ep, struct doca_dev** dev,
                     struct doca_dev_rep** dev_rep);

doca_error_t set_cc_properties(enum dma_copy_mode mode, struct doca_comm_channel_ep_t* ep, struct doca_dev* dev,
                               struct doca_dev_rep* dev_rep);

doca_error_t destroy_cc(struct doca_comm_channel_ep_t* ep, struct doca_comm_channel_addr_t* peer,
                        struct doca_dev* dev, struct doca_dev_rep* dev_rep);

doca_error_t wait_for_successful_status_msg(struct doca_comm_channel_ep_t* ep,
                                            struct doca_comm_channel_addr_t** peer_addr);

doca_error_t host_export_memory_map_to_dpu(struct doca_mmap* mmap, struct doca_dev* dev,
                                           struct doca_comm_channel_ep_t* ep,
                                           struct doca_comm_channel_addr_t** peer_addr,
                                           const void** export_desc);

doca_error_t host_send_addr(const char* src_buffer, struct doca_comm_channel_ep_t* ep,
                            struct doca_comm_channel_addr_t** peer_addr);

doca_error_t host_connect_dpu(struct doca_comm_channel_ep_t* ep, struct doca_comm_channel_addr_t** peer_addr,
                              const char* server_name);

doca_error_t host_send_request(struct doca_comm_channel_ep_t* ep, struct doca_comm_channel_addr_t** peer_addr,
                               const packet_t& request_packet);

doca_error_t host_receive_result(struct doca_comm_channel_ep_t* ep, struct doca_comm_channel_addr_t** peer_addr,
                                 packet_t& result_packet);

doca_error_t host_send_batch(struct doca_comm_channel_ep_t* ep, struct doca_comm_channel_addr_t** peer_addr,
                             const packet_t* packets, uint32_t count);

doca_error_t host_receive_batch(struct doca_comm_channel_ep_t* ep, struct doca_comm_channel_addr_t** peer_addr,
                                packet_t* packets, uint32_t& count);

doca_error_t send_status_msg(struct doca_comm_channel_ep_t* ep, struct doca_comm_channel_addr_t** peer_addr,
                             bool status);

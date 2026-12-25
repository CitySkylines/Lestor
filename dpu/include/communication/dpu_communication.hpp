#pragma once

#include <doca_argp.h>
#include <doca_comm_channel.h>
#include <doca_dev.h>
#include <doca_error.h>
#include <doca_log.h>
#include <doca_pe.h>

#include "common.hpp"
#include "dpu_structure.hpp"

doca_error_t init_cc(struct dma_copy_cfg* cfg, struct doca_comm_channel_ep_t** ep, struct doca_dev** dev,
                     struct doca_dev_rep** dev_rep);

doca_error_t set_cc_properties(enum dma_copy_mode mode, struct doca_comm_channel_ep_t* ep, struct doca_dev* dev,
                               struct doca_dev_rep* dev_rep);

doca_error_t destroy_cc(struct doca_comm_channel_ep_t* ep, struct doca_comm_channel_addr_t* peer,
                        struct doca_dev* dev, struct doca_dev_rep* dev_rep);

doca_error_t send_status_msg(struct doca_comm_channel_ep_t* ep, struct doca_comm_channel_addr_t** peer_addr,
                             bool status);

doca_error_t dpu_receive_export_desc(struct doca_comm_channel_ep_t* ep,
                                     struct doca_comm_channel_addr_t** peer_addr, char* export_desc_buffer,
                                     size_t* export_desc_len);

doca_error_t dpu_receive_addr(struct doca_comm_channel_ep_t* ep, struct doca_comm_channel_addr_t** peer_addr,
                              uint64_t& host_dma_addr_uint64_t);

doca_error_t dpu_send_result(struct doca_comm_channel_ep_t* ep, struct doca_comm_channel_addr_t** peer_addr,
                             const packet_t& result_packet);

doca_error_t dpu_receive_batch(struct doca_comm_channel_ep_t* ep, struct doca_comm_channel_addr_t** peer_addr,
                               packet_t* packets, uint32_t& count);

doca_error_t dpu_send_batch(struct doca_comm_channel_ep_t* ep, struct doca_comm_channel_addr_t** peer_addr,
                            const packet_t* packets, uint32_t count);

doca_error_t wait_for_successful_status_msg(struct doca_comm_channel_ep_t* ep,
                                            struct doca_comm_channel_addr_t** peer_addr);

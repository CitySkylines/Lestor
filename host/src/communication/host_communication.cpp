#include <doca_argp.h>
#include <doca_comm_channel.h>
#include <doca_dev.h>
#include <doca_error.h>
#include <doca_log.h>
#include <doca_pe.h>
#include <doca_mmap.h>

#include <iostream>
#include <cassert>

#include "pack.hpp"
#include "common.hpp"
#include "host_communication.hpp"

DOCA_LOG_REGISTER(HOST_COMMUNICATION);

doca_error_t set_cc_properties(enum dma_copy_mode mode, struct doca_comm_channel_ep_t* ep, struct doca_dev* dev,
                               struct doca_dev_rep* dev_rep) {
    doca_error_t result;

    result = doca_comm_channel_ep_set_device(ep, dev);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to set DOCA device property");
        return result;
    }

    result = doca_comm_channel_ep_set_max_msg_size(ep, CC_MAX_MSG_SIZE);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to set max_msg_size property");
        return result;
    }

    result = doca_comm_channel_ep_set_send_queue_size(ep, CC_MAX_QUEUE_SIZE);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to set snd_queue_size property");
        return result;
    }

    result = doca_comm_channel_ep_set_recv_queue_size(ep, CC_MAX_QUEUE_SIZE);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to set rcv_queue_size property");
        return result;
    }

    if (mode == DMA_COPY_MODE_DPU) {
        result = doca_comm_channel_ep_set_device_rep(ep, dev_rep);
        if (result != DOCA_SUCCESS)
            DOCA_LOG_ERR("Failed to set DOCA device representor property");
    }

    return result;
}

doca_error_t destroy_cc(struct doca_comm_channel_ep_t* ep, struct doca_comm_channel_addr_t* peer,
                        struct doca_dev* dev, struct doca_dev_rep* dev_rep) {
    doca_error_t result = DOCA_SUCCESS, tmp_result;

    if (peer != NULL) {
        tmp_result = doca_comm_channel_ep_disconnect(ep, peer);
        if (tmp_result != DOCA_SUCCESS) {
            DOCA_ERROR_PROPAGATE(result, tmp_result);
            DOCA_LOG_ERR("Failed to disconnect from Comm Channel peer address: %s",
                         doca_error_get_descr(tmp_result));
        }
    }

    tmp_result = doca_comm_channel_ep_destroy(ep);
    if (tmp_result != DOCA_SUCCESS) {
        DOCA_ERROR_PROPAGATE(result, tmp_result);
        DOCA_LOG_ERR("Failed to destroy DOCA Comm Channel endpoint: %s", doca_error_get_descr(tmp_result));
    }

    if (dev_rep != NULL) {
        tmp_result = doca_dev_rep_close(dev_rep);
        if (tmp_result != DOCA_SUCCESS) {
            DOCA_ERROR_PROPAGATE(result, tmp_result);
            DOCA_LOG_ERR("Failed to close Comm Channel DOCA device representor: %s",
                         doca_error_get_descr(tmp_result));
        }
    }

    tmp_result = doca_dev_close(dev);
    if (tmp_result != DOCA_SUCCESS) {
        DOCA_ERROR_PROPAGATE(result, tmp_result);
        DOCA_LOG_ERR("Failed to close Comm Channel DOCA device: %s", doca_error_get_descr(tmp_result));
    }

    return result;
}

doca_error_t init_cc(struct dma_copy_cfg* cfg, struct doca_comm_channel_ep_t** ep, struct doca_dev** dev,
                     struct doca_dev_rep** dev_rep) {
    doca_error_t result, tmp_result;

    result = doca_comm_channel_ep_create(ep);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to create Comm Channel endpoint: %s", doca_error_get_descr(result));
        return result;
    }

    result = open_doca_device_with_pci(cfg->cc_dev_pci_addr, NULL, dev);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to open Comm Channel DOCA device based on PCI address");
        goto destroy_ep;
    }

    if (cfg->mode == DMA_COPY_MODE_DPU) {
        result =
            open_doca_device_rep_with_pci(*dev, DOCA_DEVINFO_REP_FILTER_NET, cfg->cc_dev_rep_pci_addr, dev_rep);
        if (result != DOCA_SUCCESS) {
            DOCA_LOG_ERR("Failed to open Comm Channel DOCA device representor based on PCI address");
            goto close_device;
        }
    }

    result = set_cc_properties(cfg->mode, *ep, *dev, *dev_rep);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to set Comm Channel properties");
        if (cfg->mode == DMA_COPY_MODE_DPU)
            doca_dev_rep_close(*dev_rep);
        goto close_device;
    }

    return result;

close_device:
    tmp_result = doca_dev_close(*dev);
    if (tmp_result != DOCA_SUCCESS) {
        DOCA_ERROR_PROPAGATE(result, tmp_result);
        DOCA_LOG_ERR("Failed to destroy close DOCA device: %s", doca_error_get_descr(tmp_result));
    }
destroy_ep:
    tmp_result = doca_comm_channel_ep_destroy(*ep);
    if (tmp_result != DOCA_SUCCESS) {
        DOCA_ERROR_PROPAGATE(result, tmp_result);
        DOCA_LOG_ERR("Failed to destroy remote DOCA Comm Channel endpoint: %s",
                     doca_error_get_descr(tmp_result));
    }

    return result;
}

doca_error_t wait_for_successful_status_msg(struct doca_comm_channel_ep_t* ep,
                                            struct doca_comm_channel_addr_t** peer_addr) {
    struct cc_msg_dma_status msg_status;
    doca_error_t result;
    size_t msg_len, status_msg_len = sizeof(struct cc_msg_dma_status);

    struct timespec ts;
    ts.tv_nsec = SLEEP_IN_NANOS;
    ts.tv_sec = 0;

    msg_len = status_msg_len;
    while ((result = doca_comm_channel_ep_recvfrom(ep, (void*)&msg_status, &msg_len, DOCA_CC_MSG_FLAG_NONE,
                                                   peer_addr)) == DOCA_ERROR_AGAIN) {
        nanosleep(&ts, &ts);
        msg_len = status_msg_len;
    }
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Status message was not received: %s", doca_error_get_descr(result));
        return result;
    }

    if (!msg_status.is_success) {
        DOCA_LOG_ERR("Failure status received");
        return DOCA_ERROR_INVALID_VALUE;
    }

    return DOCA_SUCCESS;
}

doca_error_t host_connect_dpu(struct doca_comm_channel_ep_t* ep, struct doca_comm_channel_addr_t** peer_addr,
                              const char* server_name) {
    doca_error_t result;

    struct timespec ts;
    ts.tv_nsec = SLEEP_IN_NANOS;
    ts.tv_sec = 0;

    result = doca_comm_channel_ep_connect(ep, server_name, peer_addr);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to establish a connection with the DPU: %s", doca_error_get_descr(result));
        return result;
    }

    DOCA_LOG_INFO("Host doca_comm_channel_ep_connect success!");

    while ((result = doca_comm_channel_peer_addr_update_info(*peer_addr)) == DOCA_ERROR_CONNECTION_INPROGRESS)
        nanosleep(&ts, &ts);

    DOCA_LOG_INFO("Host doca_comm_channel_peer_addr_update_info success!");

    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to validate the connection with the DPU: %s", doca_error_get_descr(result));
        return result;
    }

    DOCA_LOG_INFO("Connection to DPU was established successfully");

    return result;
}

doca_error_t host_export_memory_map_to_dpu(struct doca_mmap* mmap, struct doca_dev* dev,
                                           struct doca_comm_channel_ep_t* ep,
                                           struct doca_comm_channel_addr_t** peer_addr,
                                           const void** export_desc) {
    doca_error_t result;
    size_t export_desc_len;

    struct timespec ts;
    ts.tv_nsec = SLEEP_IN_NANOS;
    ts.tv_sec = 0;

    result = doca_mmap_export_pci(mmap, dev, export_desc, &export_desc_len);
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to export DOCA mmap: %s", doca_error_get_descr(result));
        return result;
    }

    while ((result = doca_comm_channel_ep_sendto(ep, *export_desc, export_desc_len, DOCA_CC_MSG_FLAG_NONE,
                                                 *peer_addr)) == DOCA_ERROR_AGAIN)
        nanosleep(&ts, &ts);

    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to send config files to DPU: %s", doca_error_get_descr(result));
        return result;
    }

    result = wait_for_successful_status_msg(ep, peer_addr);
    if (result != DOCA_SUCCESS)
        return result;

    return DOCA_SUCCESS;
}

doca_error_t host_send_addr(const char* src_buffer, struct doca_comm_channel_ep_t* ep,
                            struct doca_comm_channel_addr_t** peer_addr) {
    doca_error_t result;
    struct timespec ts;
    ts.tv_nsec = SLEEP_IN_NANOS;
    ts.tv_sec = 0;

    uint64_t addr_to_send = htonq((uintptr_t)src_buffer);

    while ((result = doca_comm_channel_ep_sendto(ep, &addr_to_send, sizeof(addr_to_send), DOCA_CC_MSG_FLAG_NONE,
                                                 *peer_addr)) == DOCA_ERROR_AGAIN)
        nanosleep(&ts, &ts);

    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to send address to start DMA from: %s", doca_error_get_descr(result));
        return result;
    }

    result = wait_for_successful_status_msg(ep, peer_addr);
    if (result != DOCA_SUCCESS)
        return result;

    return result;
}

doca_error_t host_send_request(struct doca_comm_channel_ep_t* ep, struct doca_comm_channel_addr_t** peer_addr,
                               const packet_t& request_packet) {
    doca_error_t result;
    struct timespec ts;
    ts.tv_nsec = SLEEP_IN_NANOS;
    ts.tv_sec = 0;

    while ((result = doca_comm_channel_ep_sendto(ep, &request_packet, sizeof(request_packet),
                                                 DOCA_CC_MSG_FLAG_NONE, *peer_addr)) == DOCA_ERROR_AGAIN) {
        nanosleep(&ts, &ts);
    }

    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to send request packet to DPU from: %s", doca_error_get_descr(result));
        return result;
    }

    return result;
}

doca_error_t host_send_batch(struct doca_comm_channel_ep_t* ep, struct doca_comm_channel_addr_t** peer_addr,
                             const packet_t* packets, uint32_t count) {
    doca_error_t result;
    struct timespec ts;
    ts.tv_nsec = SLEEP_IN_NANOS;
    ts.tv_sec = 0;

    while ((result = doca_comm_channel_ep_sendto(ep, packets, count * sizeof(packet_t), DOCA_CC_MSG_FLAG_NONE,
                                                 *peer_addr)) == DOCA_ERROR_AGAIN) {
        nanosleep(&ts, &ts);
    }

    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to send batch to DPU from: %s", doca_error_get_descr(result));
        return result;
    }

    return result;
}

doca_error_t host_receive_batch(struct doca_comm_channel_ep_t* ep, struct doca_comm_channel_addr_t** peer_addr,
                                packet_t* packets, uint32_t& count) {
    doca_error_t result;
    size_t msg_len;
    struct timespec ts;
    ts.tv_nsec = SLEEP_IN_NANOS;
    ts.tv_sec = 0;

    msg_len = MAX_BATCH * sizeof(packet_t);
    while ((result = doca_comm_channel_ep_recvfrom(ep, (void*)packets, &msg_len, DOCA_CC_MSG_FLAG_NONE,
                                                   peer_addr)) == DOCA_ERROR_AGAIN) {
        nanosleep(&ts, &ts);
        msg_len = MAX_BATCH * sizeof(packet_t);
    }
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to receive batch from DPU: %s", doca_error_get_descr(result));
        return result;
    }

    if (!msg_len || msg_len % sizeof(packet_t) != 0 || msg_len > MAX_BATCH * sizeof(packet_t))
        return DOCA_ERROR_INVALID_VALUE;
    count = (uint32_t)(msg_len / sizeof(packet_t));
    return result;
}

doca_error_t host_receive_result(struct doca_comm_channel_ep_t* ep, struct doca_comm_channel_addr_t** peer_addr,
                                 packet_t& result_packet) {
    doca_error_t result;
    size_t msg_len;

    packet_t received_packet;

    struct timespec ts;
    ts.tv_nsec = SLEEP_IN_NANOS;
    ts.tv_sec = 0;

    msg_len = sizeof(packet_t);
    while ((result = doca_comm_channel_ep_recvfrom(ep, (void*)&received_packet, &msg_len, DOCA_CC_MSG_FLAG_NONE,
                                                   peer_addr)) == DOCA_ERROR_AGAIN) {
        nanosleep(&ts, &ts);
        msg_len = sizeof(packet_t);
    }
    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to receive packet from peer: %s", doca_error_get_descr(result));
        return result;
    }

    if (msg_len != sizeof(packet_t))
        return DOCA_ERROR_INVALID_VALUE;
    result_packet = received_packet;

    return result;
}

doca_error_t send_status_msg(struct doca_comm_channel_ep_t* ep, struct doca_comm_channel_addr_t** peer_addr,
                             bool status) {
    struct cc_msg_dma_status status_msg;
    doca_error_t result;

    struct timespec ts;
    ts.tv_nsec = SLEEP_IN_NANOS;
    ts.tv_sec = 0;

    status_msg.is_success = status;

    while ((result = doca_comm_channel_ep_sendto(ep, &status_msg, sizeof(struct cc_msg_dma_status),
                                                 DOCA_CC_MSG_FLAG_NONE, *peer_addr)) == DOCA_ERROR_AGAIN)
        nanosleep(&ts, &ts);

    if (result != DOCA_SUCCESS) {
        DOCA_LOG_ERR("Failed to send status message: %s", doca_error_get_descr(result));
        return result;
    }

    return DOCA_SUCCESS;
}

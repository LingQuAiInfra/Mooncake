// Copyright 2024 KVCache.AI
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Stub implementation of NDS (NPU Data Service) API for testing without
// real NDS hardware/library. All functions return success and simulate
// immediate I/O completion so the async batch flow can be tested end-to-end.
// Note: ACL functions (aclrtGetDevice/aclrtSetDevice) are NOT stubbed here
// since they come from the standard ascendcl library which is always available.

#include "transport/nvmeof_transport/nds.h"

#include <cerrno>
#include <cstddef>
#include <cstring>
#include <ctime>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

// ============================================================================
// NDS internal structures (opaque types declared in nds.h)
// ============================================================================

struct nds_file_ctx_t {
    int fd;
};

// fd -> handle map for deregister lookup
static std::mutex g_fd_map_lock;
static std::unordered_map<int, nds_Handle> g_fd_map;

// ============================================================================
// NDS initialization / deinitialization stubs
// ============================================================================

extern "C" int nds_init(void) {
    return 0;
}

extern "C" void nds_deinit(void) {}

// Real-hardware-only tuning hook (run once with every worker parked after
// warmup). Mock mode has nothing to tune, so it is a no-op success; this
// also keeps the transport's post-nds_init call site linkable in stub mode.
extern "C" int apply_speed_setup(void) {
    return 0;
}

// ============================================================================
// NDS buffer registration stubs
// ============================================================================

extern "C" int nds_buf_register(void *buf, size_t len) {
    (void)buf;
    (void)len;
    return 0;
}

extern "C" int nds_buf_deregister(void *buf) {
    (void)buf;
    return 0;
}

// ============================================================================
// NDS segment info stub
// ============================================================================

extern "C" int nds_get_segment_info(void *buf, nds_segment_infos_t *out) {
    (void)buf;
    if (out) {
        memset(out, 0, sizeof(*out));
    }
    return 0;
}

// ============================================================================
// NDS file registration stubs
// ============================================================================

extern "C" nds_Handle nds_file_register(int fd) {
    auto *ctx = new nds_file_ctx_t();
    ctx->fd = fd;
    {
        std::lock_guard<std::mutex> lock(g_fd_map_lock);
        g_fd_map[fd] = ctx;
    }
    return ctx;
}

extern "C" int nds_file_deregister(int fd) {
    std::lock_guard<std::mutex> lock(g_fd_map_lock);
    auto it = g_fd_map.find(fd);
    if (it != g_fd_map.end()) {
        delete it->second;
        g_fd_map.erase(it);
    }
    return 0;
}

// ============================================================================
// NDS synchronous read/write stubs (return full transfer)
// ============================================================================

extern "C" ssize_t nds_read(nds_Handle nds_handle, void *buf, size_t nbyte,
                            off_t offset) {
    (void)nds_handle;
    (void)buf;
    (void)offset;
    return static_cast<ssize_t>(nbyte);
}

extern "C" ssize_t nds_read_imported(nds_Handle nds_handle,
                                     const nds_segment_info_t *segment,
                                     void *buf, size_t nbyte, off_t offset) {
    (void)nds_handle;
    (void)segment;
    (void)buf;
    (void)offset;
    return static_cast<ssize_t>(nbyte);
}

extern "C" ssize_t nds_write(nds_Handle nds_handle, void *buf, size_t nbyte,
                             off_t offset) {
    (void)nds_handle;
    (void)buf;
    (void)offset;
    return static_cast<ssize_t>(nbyte);
}

extern "C" ssize_t nds_write_imported(nds_Handle nds_handle,
                                      const nds_segment_info_t *segment,
                                      void *buf, size_t nbyte, off_t offset) {
    (void)nds_handle;
    (void)segment;
    (void)buf;
    (void)offset;
    return static_cast<ssize_t>(nbyte);
}

// ============================================================================
// NDS async channel (nds_aio) stubs.
//
// Simulates the sliding-window semantics of the real implementation:
//  - a channel holds at most queue_depth slots, and every submitted logical
//    batch (one nds_aio_submit call, regardless of its item count)
//    consumes ONE slot, so a stream of batch submissions fills the window
//    and further nds_aio_submit calls return -EAGAIN (exercising the
//    reap-and-retry path);
//  - every submitted request completes immediately, so nds_aio_poll /
//    nds_aio_wait always find completions and never block;
//  - unlike the real owner-thread-only channels, the stub is permissive
//    about the calling thread so the flow can be tested anywhere.
// ============================================================================

struct nds_aio_channel {
    nds_Handle target = nullptr;
    unsigned queue_depth = 256;
    // Submitted-but-unreaped requests: (user_data, transferred length)
    std::vector<std::pair<uint64_t, uint64_t>> pending;
    unsigned used_slots = 0;  // one slot per logical batch
    std::mutex lock;
};

extern "C" int nds_aio_channel_create(nds_aio_channel_t *channel,
                                      nds_Handle target,
                                      const nds_aio_config_t *config) {
    if (!channel || !config) return -1;
    auto *ch = new nds_aio_channel();
    ch->target = target;
    ch->queue_depth = config->queue_depth ? config->queue_depth : 256;
    *channel = ch;
    return 0;
}

extern "C" int nds_aio_submit(nds_aio_channel_t channel,
                              const nds_aio_batch_request_t *request) {
    if (!channel || !request) return -1;
    if (channel->target != request->target) return -EXDEV;
    if (!request->items && request->item_count > 0) return -EINVAL;
    std::lock_guard<std::mutex> guard(channel->lock);
    if (channel->used_slots + 1 > channel->queue_depth) {
        // Channel window full: caller must reap completions and retry.
        return -EAGAIN;
    }
    // One logical batch produces exactly one completion event.
    uint64_t total = 0;
    for (uint32_t i = 0; i < request->item_count; ++i) {
        total += request->items[i].length;
    }
    channel->pending.emplace_back(request->user_data, total);
    channel->used_slots += 1;  // one DQ slot per logical batch
    return 0;
}

extern "C" int nds_aio_poll(nds_aio_channel_t channel, nds_aio_event_t *events,
                           unsigned max_events, unsigned *event_count) {
    if (!channel || !events || !event_count) return -1;
    std::lock_guard<std::mutex> guard(channel->lock);
    unsigned count = static_cast<unsigned>(channel->pending.size());
    if (count > max_events) count = max_events;
    for (unsigned i = 0; i < count; ++i) {
        events[i].user_data = channel->pending[i].first;
        events[i].result = static_cast<ssize_t>(channel->pending[i].second);
        events[i].error = 0;
    }
    channel->pending.erase(channel->pending.begin(),
                            channel->pending.begin() + count);
    channel->used_slots -= count;  // one DQ slot per logical batch
    *event_count = count;
    return 0;
}

extern "C" int nds_aio_wait(nds_aio_channel_t channel, unsigned min_complete,
                           nds_aio_event_t *events, unsigned max_events,
                           unsigned *event_count,
                           const struct timespec *timeout) {
    (void)min_complete;
    (void)timeout;  // stub requests complete immediately, never blocks
    return nds_aio_poll(channel, events, max_events, event_count);
}

extern "C" unsigned nds_aio_available(nds_aio_channel_t channel) {
    if (!channel) return 0;
    std::lock_guard<std::mutex> guard(channel->lock);
    return (channel->used_slots >= channel->queue_depth)
               ? 0
               : (channel->queue_depth - channel->used_slots);
}

extern "C" int nds_aio_drain(nds_aio_channel_t channel) {
    if (!channel) return -1;
    std::lock_guard<std::mutex> guard(channel->lock);
    channel->pending.clear();
    channel->used_slots = 0;
    return 0;
}

extern "C" int nds_aio_channel_destroy(nds_aio_channel_t channel) {
    if (channel) {
        delete channel;
    }
    return 0;
}

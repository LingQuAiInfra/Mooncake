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

#include "transport/nvmeof_transport/nds_desc_pool.h"

#ifdef USE_NDS

#include <glog/logging.h>

#include <cerrno>
#include <chrono>
#include <cstddef>
#include <ctime>
#include <iomanip>
#include <mutex>
#include <cstdio>
#include <thread>
#include <utility>

namespace mooncake {

namespace {

// Default nds_aio_config_t requested by the mooncake NVMeoF transport.
constexpr unsigned kNdsQueueDepth = 256;
constexpr unsigned kNdsCqDepth = 512;
constexpr unsigned kNdsMaxSegmentsPerRequest = 1;
constexpr unsigned kNdsMaxItemsPerBatch = 256;
constexpr unsigned kNdsReapBatch = 64;  // min(kNdsQueueDepth, 64)
constexpr unsigned kNdsAioFlags = 0;

// Timeout of one nds_aio_wait call when a full channel must free slots.
constexpr long kWaitTimeoutMs = 100;

// Per-thread timing stats for the sliding-window submit loop. submitBatch()
// is invoked concurrently by the NDS worker thread pool, so the accumulator
// is thread_local: each worker thread records its own avg/max/min in
// isolation, avoiding data races on a shared counter and keeping
// per-thread measurements separated from one another.
struct SubmitBatchTiming {
    void Record(uint64_t ms, uint64_t requests, uint64_t bytes) {
        ++count;
        total_ms += ms;
        max_ms = (ms > max_ms) ? ms : max_ms;
        min_ms = (min_ms == 0) ? ms : ((ms < min_ms) ? ms : min_ms);
        total_requests += requests;
        total_bytes += bytes;
    }
    uint64_t count = 0;
    uint64_t total_ms = 0;
    uint64_t max_ms = 0;
    uint64_t min_ms = 0;
    uint64_t total_requests = 0;
    uint64_t total_bytes = 0;
};

// One accumulator per thread; only ever touched by its owning thread.
static thread_local SubmitBatchTiming g_nds_submit_timing;

// Record a sample (submit duration, request count and payload bytes) and
// log the calling thread's running summary at a power-of-two cadence
// (count = 1, 2, 4, ...) so long-run averages converge without flooding the
// log.
void RecordAndMaybeLogSubmitTiming(uint64_t ms, uint64_t requests,
                                   uint64_t bytes) {
    SubmitBatchTiming &timing = g_nds_submit_timing;
    timing.Record(ms, requests, bytes);
    if ((timing.count & (timing.count - 1)) != 0) {
        return;
    }
    LOG(INFO) << "NdsDescPool::submitBatch nds_aio_submit timing, tid="
              << std::this_thread::get_id() << ": count=" << timing.count
              << ", avg=" << std::fixed << std::setprecision(1)
              << (static_cast<double>(timing.total_ms) / timing.count)
              << "ms, max=" << timing.max_ms << "ms, min=" << timing.min_ms
              << "ms, avg_requests=" << std::setprecision(1)
              << (static_cast<double>(timing.total_requests) / timing.count)
              << ", avg_bytes="
              << (static_cast<double>(timing.total_bytes) / timing.count)
              << " (B)";
}

}  // namespace

// thread_local channel / event scratch owned by each submitting thread.
// A thread owns at most one channel, permanently bound to one target.
thread_local NdsDescPool::ChannelEntry NdsDescPool::t_channel_;
thread_local nds_Handle NdsDescPool::t_channel_target_ = nullptr;
thread_local bool NdsDescPool::t_channel_bound_ = false;
thread_local std::vector<nds_aio_event_t> NdsDescPool::t_event_buf_;
thread_local std::vector<nds_aio_item_t> NdsDescPool::t_item_buf_;

NdsDescPool::NdsDescPool(int npu_id, size_t max_batch_size)
    : max_batch_size_(max_batch_size),
      npu_id_(npu_id),
      fake_submit_(npu_id > 0) {
    LOG(INFO) << "NdsDescPool: npu_id=" << npu_id_
              << ", fake_submit=" << (fake_submit_ ? "true" : "false");
    // Initialize descriptor array
    for (size_t i = 0; i < MAX_NR_DESC; ++i) {
        descs_[i] = nullptr;
    }
}

NdsDescPool::~NdsDescPool() {
    // Delete any descriptor that is still allocated. The channels themselves
    // are thread-local and have already been destroyed by the owning worker
    // threads via destroyChannels() (before nds_deinit).
    for (size_t i = 0; i < MAX_NR_DESC; ++i) {
        if (descs_[i] != nullptr) {
            delete descs_[i];
            descs_[i] = nullptr;
        }
    }
}

int NdsDescPool::allocNdsDesc(size_t batch_size) {
    if (batch_size > max_batch_size_) {
        LOG(ERROR) << "Batch Size " << batch_size
                   << " Exceeds Max NDS Batch Size " << max_batch_size_;
        return -1;
    }

    // Build the descriptor off-lock (independent of the slot table).
    auto *desc = new NdsBatchDesc();
    try {
        desc->items.clear();
        desc->items.reserve(batch_size);
        desc->target = nullptr;  // set by the first pushParams
        desc->opcode = NDS_AIO_READ;
        desc->slices.clear();
        desc->slices.reserve(batch_size);
        desc->events.resize(batch_size);
        desc->batch_submitted.store(false);
        desc->submitted_count = 0;
        desc->inflight.store(0);
        for (size_t i = 0; i < batch_size; ++i) {
            // WAITING sentinel: error == 0 && result < 0
            desc->events[i].user_data = 0;
            desc->events[i].result = -1;
            desc->events[i].error = 0;
        }
    } catch (...) {
        delete desc;
        throw;  // Re-throw to caller
    }

    // Publish into a free slot under the short table lock.
    {
        RWSpinlock::WriteGuard guard(descs_mutex_);
        for (size_t i = 0; i < MAX_NR_DESC; ++i) {
            if (descs_[i] == nullptr) {
                descs_[i] = desc;
                return static_cast<int>(i);
            }
        }
    }

    // Table full: roll back the freshly built descriptor.
    delete desc;
    LOG(ERROR) << "No Batch Descriptor Available";
    return -1;
}

int NdsDescPool::pushParams(int idx, const nds_aio_item_t &item,
                            nds_Handle target, nds_aio_opcode_t opcode,
                            Transport::Slice *slice) {
    std::unique_lock<std::recursive_mutex> dlg;
    auto *desc = GetDescAndLock(idx, dlg);
    if (desc == nullptr) {
        LOG(ERROR) << "Invalid descriptor index: " << idx;
        return -1;
    }
    if (desc->items.size() >= desc->items.capacity()) {
        LOG(ERROR) << "Descriptor " << idx << " is full";
        return -1;
    }
    // All slices of one batch share the same (target, opcode). The first
    // push sets them; a mismatching push would have to be submitted as a
    // separate request, which the batch model does not support.
    // A batch may be appended to by several submitTransferTask calls:
    // submitBatch only submits slices beyond its submitted_count
    // watermark, so pushing after an earlier submitBatch call is legal.
    if (desc->target == nullptr) {
        desc->target = target;
        desc->opcode = opcode;
    } else if (desc->target != target || desc->opcode != opcode) {
        LOG(ERROR) << "Descriptor " << idx
                   << " mixed (target, opcode) within one batch, which is "
                      "not supported";
        return -1;
    }

    desc->items.push_back(item);
    desc->slices.push_back(slice);
    return 0;
}

int NdsDescPool::pushParamsUnlocked(NdsBatchDesc *desc,
                                    const nds_aio_item_t &item,
                                    nds_Handle target,
                                    nds_aio_opcode_t opcode,
                                    Transport::Slice *slice) {
    if (desc == nullptr) {
        LOG(ERROR) << "NdsDescPool: pushParamsUnlocked with null descriptor";
        return -1;
    }
    if (desc->items.size() >= desc->items.capacity()) {
        LOG(ERROR) << "Descriptor is full";
        return -1;
    }
    if (desc->target == nullptr) {
        desc->target = target;
        desc->opcode = opcode;
    } else if (desc->target != target || desc->opcode != opcode) {
        LOG(ERROR) << "Descriptor mixed (target, opcode) within one batch, "
                      "which is not supported";
        return -1;
    }
    desc->items.push_back(item);
    desc->slices.push_back(slice);
    return 0;
}

int NdsDescPool::submitBatch(int idx) {
    // Resolve + hold the per-desc lock (never the global table lock), so
    // workers submitting different descriptors run fully in parallel. The
    // potentially blocking nds_aio_submit / nds_aio_wait calls below stay
    // under this per-desc lock: they can only delay other operations on
    // *this* descriptor (none in the fill -> submit -> poll -> free
    // lifecycle), and freeNdsDesc takes the same lock, so the descriptor /
    // buffers stay valid across the calls. The lock is recursive so the
    // reap path can stash completions (possibly for this same descriptor)
    // while the submission loop is in progress.
    std::unique_lock<std::recursive_mutex> dlg;
    auto *desc = GetDescAndLock(idx, dlg);
    if (desc == nullptr) {
        LOG(ERROR) << "Invalid descriptor index: " << idx;
        return -1;
    }
    // Incremental submission watermark: only the slices appended since the
    // previous submitBatch call (by later submitTransferTask calls reusing
    // the same batch id) are submitted, so no slice is ever sent to NDS
    // twice.
    const uint32_t slice_start = static_cast<uint32_t>(desc->submitted_count);
    const uint32_t slice_end = static_cast<uint32_t>(desc->items.size());
    const uint32_t slice_count = slice_end - slice_start;
    if (slice_count == 0) {
        // Nothing new since the last submission (e.g. the caller enqueues
        // a submitBatch per submitTransferTask call).
        desc->batch_submitted.store(true);
        return 0;
    }

    uint64_t total_bytes = 0;
    auto submit_t0 = std::chrono::steady_clock::now();

    // Sliding window at batch granularity: all slices of the batch share
    // the same (target, opcode), so the pending range is submitted with
    // ONE nds_aio_submit call carrying it as the request's item list and
    // NDS merges items whose target offsets are contiguous. As long as the
    // channel has free slots the call never waits; once it is full
    // (-EAGAIN), reap completed requests with nds_aio_wait (freeing
    // slots) and retry.
    if (slice_count > t_item_buf_.size()) {
        t_item_buf_.resize(slice_count);
    }
    for (uint32_t k = 0; k < slice_count; ++k) {
        const auto &item = desc->items[slice_start + k];
        total_bytes += item.length;
        t_item_buf_[k].buf = item.buf;
        t_item_buf_[k].device_offset = item.device_offset;
        t_item_buf_[k].length = item.length;
    }

    nds_aio_batch_request_t request;
    request.target = desc->target;
    request.opcode = desc->opcode;
    request.items = t_item_buf_.data();
    request.item_count = slice_count;
    // Route the completion event back to this (desc, slice range):
    // desc_idx | slice_start << 16 | slice_count << 32 (each field
    // fits in 16 bits: 512 descriptors, 256 slices max).
    request.user_data = static_cast<uint64_t>(idx & 0xFFFFU) |
                        (static_cast<uint64_t>(slice_start) << 16) |
                        (static_cast<uint64_t>(slice_count) << 32);

    ChannelEntry *entry = getOrCreateChannel(desc->target);
    if (entry == nullptr) {
        // This thread already serves a different target. One thread may own
        // only one channel, and the transport routes each target to its own
        // worker, so a batch reaching the wrong thread cannot be submitted.
        LOG(ERROR) << "NdsDescPool: desc " << idx << " (target=" << desc->target
                   << ") rejected: thread is bound to another target";
        markRangeFailedLocked(desc, slice_start, slice_count, -EXDEV);
    } else if (fake_submit_) {
        // Only NPU 0 drives the real NDS engine. On the other NPUs the
        // request is not submitted to NDS at all; remember its routing
        // user_data so the poll/wait path can fabricate a successful
        // completion, keeping the async state machine identical.
        entry->fake_completions.push_back(request.user_data);
        ++entry->inflight;
        desc->inflight.fetch_add(1, std::memory_order_relaxed);
    } else if (entry->channel == nullptr) {
        LOG(ERROR) << "NdsDescPool: no nds_aio_channel for desc " << idx;
        markRangeFailedLocked(desc, slice_start, slice_count, -ENOMEM);
    } else {
        // {
        //     static std::mutex dump_mu;
        //     static FILE *dump_fp = fopen("/home/h00961096/tmp/nds_aio_dump.log", "a");
        //     std::lock_guard<std::mutex> lk(dump_mu);
        //     if (dump_fp) {
        //         fprintf(dump_fp,
        //                 "idx=%d target=%p op=%d item_count=%u user_data=%llu\n",
        //                 idx, (void *)request.target, (int)request.opcode,
        //                 request.item_count,
        //                 (unsigned long long)request.user_data);
        //         for (uint32_t i = 0; i < request.item_count; ++i) {
        //             fprintf(dump_fp, "  item[%u] buf=%p dev_off=0x%llx len=%u\n",
        //                     i, request.items[i].buf,
        //                     (unsigned long long)request.items[i].device_offset,
        //                     request.items[i].length);
        //         }
        //         fflush(dump_fp);
        //     }
        // }
        int rc = nds_aio_submit(entry->channel, &request);
        unsigned eagain_retries = 0;
        while (rc == -EAGAIN) {
            // Channel full: reap completed requests to free slots, stash
            // their results, then retry the submission.
            reapFromChannel(*entry, /*blocking=*/true);
            rc = nds_aio_submit(entry->channel, &request);
            if (rc == -EAGAIN && ++eagain_retries % 1000 == 0) {
                LOG(WARNING) << "NdsDescPool: desc " << idx
                             << " still waiting for free channel slots "
                             << "after " << eagain_retries << " retries";
            }
        }
        if (rc == 0) {
            ++entry->inflight;
            desc->inflight.fetch_add(1, std::memory_order_relaxed);
        } else {
            // Hard error (-EINVAL/-E2BIG/-ERANGE/-EXDEV/-ENOMEM/...): all
            // slices of the pending range fail.
            LOG(ERROR) << "NdsDescPool: nds_aio_submit failed for desc "
                       << idx << " slices [" << slice_start << ", "
                       << slice_end << ") (" << slice_count
                       << " items), rc=" << rc;
            markRangeFailedLocked(desc, slice_start, slice_count, rc);
        }
    }

    // Advance the watermark: the range has been handed to NDS (accepted)
    // or terminally marked failed — either way it must not be submitted
    // again by a later submitBatch call.
    desc->submitted_count = slice_end;
    desc->batch_submitted.store(true);
    RecordAndMaybeLogSubmitTiming(
        static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - submit_t0).count()),
        /*submit_calls=*/1, total_bytes);
    return 0;
}

void NdsDescPool::markRangeFailedLocked(NdsBatchDesc *desc,
                                        uint32_t slice_start,
                                        uint32_t slice_count, int error) {
    for (uint32_t k = 0; k < slice_count; ++k) {
        auto &ev = desc->events[slice_start + k];
        ev.result = -1;
        ev.error = error;
    }
}

NdsDescPool::ChannelEntry *NdsDescPool::getOrCreateChannel(
    nds_Handle target) {
    // A thread owns exactly one channel, permanently bound to the target it
    // serves. Refuse work for any other target instead of creating a second
    // channel: the transport dispatches every target to its own dedicated
    // worker thread, so this is a routing bug if it ever triggers.
    if (t_channel_bound_) {
        if (t_channel_target_ != target) {
            LOG(ERROR) << "NdsDescPool: thread already owns a channel for "
                          "target="
                       << t_channel_target_
                       << ", refusing to serve another target=" << target;
            return nullptr;
        }
        return &t_channel_;
    }

    // First submission on this thread: bind the thread to `target`.
    // nds_aio_channel_create is owner-thread-only and relatively expensive;
    // it is done lazily here, once per thread, and the channel is then
    // reused for the whole lifetime of the thread.
    LOG(INFO) << "NdsDescPool: binding thread to target=" << target;
    nds_aio_config_t config;
    config.queue_depth = kNdsQueueDepth;
    config.cq_depth = kNdsCqDepth;
    config.max_segments_per_request = kNdsMaxSegmentsPerRequest;
    config.max_items_per_batch = kNdsMaxItemsPerBatch;
    config.reap_batch = kNdsReapBatch;
    config.flags = kNdsAioFlags;

    t_channel_ = ChannelEntry{};
    if (fake_submit_) {
        // Non-zero NPU: no real channel is created; completions are
        // synthesized by reapFromChannel.
        t_channel_.channel = nullptr;
    } else if (nds_aio_channel_create(&t_channel_.channel, target, &config) !=
               0) {
        LOG(ERROR) << "NdsDescPool: nds_aio_channel_create failed for target "
                   << target;
        t_channel_.channel = nullptr;
    }
    t_channel_target_ = target;
    t_channel_bound_ = true;
    return &t_channel_;
}

unsigned NdsDescPool::reapFromChannel(ChannelEntry &entry, bool blocking) {
    if (fake_submit_) {
        // Non-zero NPU: the requests never reached NDS. Fabricate one
        // successful completion per pending request and route it through
        // stashEvent exactly like a real event (reusing the user_data
        // encoding), so getTransferStatus reports the slices as COMPLETED.
        std::vector<uint64_t> pending;
        pending.swap(entry.fake_completions);
        unsigned reaped = 0;
        for (uint64_t user_data : pending) {
            nds_aio_event_t ev{};
            ev.user_data = user_data;
            ev.result = 0;  // success; stashEvent credits per-slice lengths
            ev.error = 0;
            stashEvent(ev);
            ++reaped;
        }
        if (reaped >= entry.inflight) {
            entry.inflight = 0;
        } else {
            entry.inflight -= reaped;
        }
        return reaped;
    }
    if (entry.channel == nullptr) {
        return 0;
    }
    if (t_event_buf_.empty()) {
        t_event_buf_.resize(kNdsCqDepth);
    }

    unsigned reaped = 0;
    while (true) {
        unsigned n = 0;
        int rc = 0;
        if (blocking) {
            // Wait for a batch of completions so the retried submit has
            // free slots. min_complete is amortized (16): a couple of
            // completions still return earlier via the bounded timeout,
            // while the common case harvests several slots per wakeup.
            struct timespec ts;
            ts.tv_sec = kWaitTimeoutMs / 1000;
            ts.tv_nsec = (kWaitTimeoutMs % 1000) * 1000 * 1000;
            rc = nds_aio_wait(entry.channel, /*min_complete=*/2,
                              t_event_buf_.data(),
                              static_cast<unsigned>(t_event_buf_.size()), &n,
                              &ts);
        } else {
            rc = nds_aio_poll(entry.channel, t_event_buf_.data(),
                              static_cast<unsigned>(t_event_buf_.size()), &n);
        }
        if (rc != 0 && rc != -EAGAIN) {
            LOG(ERROR) << "NdsDescPool: nds_aio_"
                       << (blocking ? "wait" : "poll")
                       << " failed, rc=" << rc;
            break;
        }
        for (unsigned k = 0; k < n; ++k) {
            stashEvent(t_event_buf_[k]);
        }
        reaped += n;
        if (n > entry.inflight) {
            LOG(ERROR) << "NdsDescPool: reaped " << n
                       << " events but only " << entry.inflight
                       << " were in flight";
            entry.inflight = 0;
        } else {
            entry.inflight -= n;
        }
        // One blocking wait per invocation is enough (its caller retries the
        // submit); a non-blocking poll drains until nothing is left.
        if (blocking || n < t_event_buf_.size()) {
            break;
        }
    }
    return reaped;
}

void NdsDescPool::stashEvent(const nds_aio_event_t &ev) {
    // Decode the (desc, slice range) routing information packed into
    // user_data by submitBatch: desc_idx | slice_start << 16 |
    // slice_count << 32.
    const int desc_idx = static_cast<int>(ev.user_data & 0xFFFFU);
    const uint32_t slice_start =
        static_cast<uint32_t>((ev.user_data >> 16) & 0xFFFFU);
    const uint32_t slice_count =
        static_cast<uint32_t>((ev.user_data >> 32) & 0xFFFFU);

    std::unique_lock<std::recursive_mutex> dlg;
    auto *desc = GetDescAndLock(desc_idx, dlg);
    if (desc == nullptr) {
        // Only possible if the app freed the batch while requests were
        // still in flight, which violates the freeBatchID contract.
        LOG(WARNING) << "NdsDescPool: completion for unknown descriptor "
                     << desc_idx;
        return;
    }
    if (slice_start + slice_count > desc->events.size()) {
        LOG(ERROR) << "NdsDescPool: invalid slice range [" << slice_start
                   << ", " << slice_start + slice_count
                   << ") in completion for descriptor " << desc_idx;
        return;
    }

    // One completion event covers the whole submitted run: on success each
    // slice is credited with its own length (their sum equals the run's
    // ev.result), on failure every slice of the run is marked failed.
    bool ok = (ev.error == 0 && ev.result >= 0);
    for (uint32_t k = 0; k < slice_count; ++k) {
        auto &e = desc->events[slice_start + k];
        if (ok) {
            e.result =
                static_cast<ssize_t>(desc->items[slice_start + k].length);
            e.error = 0;
        } else {
            e.result = -1;
            e.error = ev.error;
        }
    }
    desc->inflight.fetch_sub(1, std::memory_order_relaxed);
}

void NdsDescPool::pollChannels() {
    if (!t_channel_bound_ || t_channel_.inflight == 0) {
        return;
    }
    reapFromChannel(t_channel_, /*blocking=*/false);
}

void NdsDescPool::harvestAllChannels() {
    if (!t_channel_bound_) {
        return;
    }
    while (t_channel_.inflight > 0) {
        reapFromChannel(t_channel_, /*blocking=*/true);
    }
}

bool NdsDescPool::hasInflight() {
    return t_channel_bound_ && t_channel_.inflight > 0;
}

void NdsDescPool::destroyChannels() {
    if (!t_channel_bound_) {
        return;
    }
    if (fake_submit_) {
        // No real channel to drain: flush fabricated completions so no
        // descriptor is left with a dangling inflight count.
        reapFromChannel(t_channel_, /*blocking=*/true);
    } else if (t_channel_.channel != nullptr) {
        if (t_channel_.inflight > 0) {
            LOG(WARNING) << "NdsDescPool: destroying channel with "
                         << t_channel_.inflight
                         << " in-flight requests, draining first";
            if (nds_aio_drain(t_channel_.channel) != 0) {
                LOG(WARNING) << "NdsDescPool: nds_aio_drain failed, rc"
                               " reported by NDS";
            }
        }
        if (nds_aio_channel_destroy(t_channel_.channel) != 0) {
            LOG(ERROR) << "NdsDescPool: nds_aio_channel_destroy failed for "
                          "target="
                       << t_channel_target_;
        } else {
            LOG(INFO) << "NdsDescPool: destroyed channel for target="
                      << t_channel_target_;
        }
        t_channel_.channel = nullptr;
    }
    t_channel_ = ChannelEntry{};
    t_channel_target_ = nullptr;
    t_channel_bound_ = false;
}

nds_aio_event_t NdsDescPool::getTransferStatus(int idx, int slice_id) {
    // Read the stashed state only: reaping happens on the channel-owning
    // worker thread (submit-time sliding window and periodic polls), so
    // this call never has to touch a channel and never blocks on NDS.
    // Returned event semantics: error != 0 -> FAILED; error == 0 &&
    // result >= 0 -> COMPLETED with `result` bytes; error == 0 &&
    // result < 0 -> WAITING.
    std::unique_lock<std::recursive_mutex> dlg;
    auto *desc = GetDescAndLock(idx, dlg);
    nds_aio_event_t event;
    event.user_data = 0;
    event.result = -1;  // WAITING sentinel
    event.error = 0;
    if (desc == nullptr) {
        LOG(ERROR) << "Invalid descriptor index: " << idx;
        event.error = -EINVAL;
        return event;
    }

    if (slice_id < 0 || slice_id >= (int)desc->items.size()) {
        LOG(ERROR) << "Invalid slice_id " << slice_id << " for descriptor "
                   << idx << " (size: " << desc->items.size() << ")";
        event.error = -EINVAL;
        return event;
    }

    // If batch has not been submitted yet (async submit in progress),
    // report WAITING to caller.
    if (!desc->batch_submitted.load()) {
        return event;
    }

    return desc->events[slice_id];
}

int NdsDescPool::getSliceNum(int idx) {
    std::unique_lock<std::recursive_mutex> dlg;
    auto *desc = GetDescAndLock(idx, dlg);
    if (desc == nullptr) {
        LOG(ERROR) << "Invalid descriptor index: " << idx;
        return -1;
    }

    return static_cast<int>(desc->items.size());
}

int NdsDescPool::freeNdsDesc(int idx) {
    // Detach the descriptor from the table first, under a short table write
    // lock. From here no new submitBatch/getTransferStatus/getSliceNum can
    // resolve this idx, and any caller already inside one holds the per-desc
    // lock below.
    NdsBatchDesc *desc;
    {
        RWSpinlock::WriteGuard guard(descs_mutex_);
        if (idx < 0 || idx >= (int)MAX_NR_DESC || descs_[idx] == nullptr) {
            LOG(ERROR) << "Invalid descriptor index: " << idx;
            return -1;
        }
        desc = descs_[idx];
        descs_[idx] = nullptr;
    }

    // Wait for any in-flight submit on this descriptor to finish (it holds
    // desc->lock).
    std::lock_guard<std::recursive_mutex> dlg(desc->lock);

    // IMPORTANT: Caller must ensure all requests of this batch have been
    // reaped (via getTransferStatus) before calling freeNdsDesc. Requests
    // that are still queued inside a channel would otherwise complete into
    // a descriptor that no longer exists.
    if (desc->inflight.load() != 0) {
        LOG(WARNING) << "NdsDescPool: freeing descriptor " << idx << " with "
                     << desc->inflight.load()
                     << " requests still in flight; wait for completion "
                        "before freeBatchID";
    }

    // Delete the descriptor (each allocation gets a fresh one). There is no
    // per-batch NDS handle to reset anymore: the sliding-window channels are
    // owned by the worker threads and reused across batches.
    delete desc;

    return 0;
}

NdsBatchDesc *NdsDescPool::getDesc(int idx) {
    if (idx < 0 || idx >= (int)MAX_NR_DESC) {
        return nullptr;
    }
    RWSpinlock::ReadGuard guard(descs_mutex_);
    return descs_[idx];
}

NdsBatchDesc *NdsDescPool::GetDescAndLock(
    int idx, std::unique_lock<std::recursive_mutex> &out) {
    if (idx < 0 || idx >= (int)MAX_NR_DESC) {
        return nullptr;
    }
    // Hold the table read lock while acquiring the per-desc lock so a
    // concurrent freeNdsDesc (which needs the table write lock to detach)
    // cannot destroy the descriptor in between.
    RWSpinlock::ReadGuard guard(descs_mutex_);
    auto *desc = descs_[idx];
    if (desc == nullptr) {
        return nullptr;
    }
    out = std::unique_lock<std::recursive_mutex>(desc->lock);
    return desc;
}

}  // namespace mooncake

#endif  // USE_NDS

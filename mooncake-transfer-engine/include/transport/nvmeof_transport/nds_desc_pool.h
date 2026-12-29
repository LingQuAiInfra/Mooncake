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

#ifndef NDS_DESC_POOL_H_
#define NDS_DESC_POOL_H_

#ifdef USE_NDS

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "transfer_engine.h"
#include "transport/nvmeof_transport/nds.h"

namespace mooncake {

struct NdsBatchDesc {
    // Per-slice submit parameters (one nds_aio_item_t per slice:
    // buf / device_offset / length).
    std::vector<nds_aio_item_t> items;
    // Target and opcode of the whole batch. target == nullptr marks an
    // empty descriptor; the first pushParams sets both and any mismatching
    // push is rejected.
    nds_Handle target = nullptr;
    nds_aio_opcode_t opcode = NDS_AIO_READ;
    std::vector<Transport::Slice *> slices;
    // Per-slice stashed completion state (nds_aio_event_t), filled by the
    // reaping worker as soon as events arrive:
    //   WAITING   <=> error == 0 && result < 0   (initial sentinel)
    //   COMPLETED <=> error == 0 && result >= 0  (result = slice bytes)
    //   FAILED    <=> error != 0
    std::vector<nds_aio_event_t> events;
    // Submit status (atomic for lock-free polling in getTransferStatus):
    // set once the first submitBatch call has been processed.
    std::atomic<bool> batch_submitted{false};
    // Submission watermark: number of slices already handed to NDS
    // (successfully or marked failed). submitBatch only submits the range
    // [submitted_count, items.size()), so slices appended by later
    // submitTransferTask calls on the same batch are never re-submitted.
    // Guarded by `lock` (read/advanced only inside submitBatch).
    size_t submitted_count = 0;
    // Number of submitted-but-unreaped requests. Maintained by the owning
    // (submitting) thread; read at free time to warn about premature
    // frees.
    std::atomic<size_t> inflight{0};
    // Guards this descriptor's contents (items/events/slices) and its
    // in-flight use. Recursive so the sliding-window submit path can
    // reap and stash completions (possibly for this same descriptor)
    // while it holds the lock across the whole submission loop. Held
    // across the potentially blocking nds_aio_submit / nds_aio_wait
    // calls, so those block only other operations on *this* descriptor,
    // never on other descriptors. freeNdsDesc takes this lock before
    // recycling the descriptor, so an in-flight submit is never left
    // with a dangling buffer.
    std::recursive_mutex lock;
};

class NdsDescPool {
   public:
    // npu_id: ACL device index of this process. Only device 0 really drives
    // the NDS engine (nds_aio_submit); on every other device submitBatch
    // short-circuits and the poll/wait path fabricates successful
    // completions for the fake-submitted requests.
    explicit NdsDescPool(int npu_id = -1, size_t max_batch_size = 256);
    ~NdsDescPool();

    NdsDescPool(const NdsDescPool &) = delete;
    NdsDescPool &operator=(const NdsDescPool &) = delete;
    NdsDescPool(NdsDescPool &&) = delete;

    // Allocate a new batch descriptor with independent params/events/slices.
    // Returns descriptor index, or -1 on failure
    int allocNdsDesc(size_t batch_size);

    // Add one slice's item ({buf, device_offset, length}), target and
    // opcode, plus the associated Slice, to the descriptor. The first push
    // sets the batch's (target, opcode); later pushes must match (all
    // slices of one batch share them). A batch may be appended to by
    // several submitTransferTask calls before it is freed; submitBatch
    // submits only the slices appended since its previous invocation.
    int pushParams(int idx, const nds_aio_item_t &item, nds_Handle target,
                   nds_aio_opcode_t opcode, Transport::Slice *slice);

    // Lock-free variant of pushParams() used on the fill phase fast path:
    // it appends directly to `desc` without taking any lock. The caller must
    // guarantee exclusive access to `desc`, i.e. the batch has not been
    // submitted yet (batch_submitted == false) so no worker can concurrently
    // submit or reap it. Appending to an already-submitted batch must go
    // through the locked pushParams(idx, ...) overload instead. Same
    // (target, opcode) consistency rules as pushParams() apply.
    int pushParamsUnlocked(NdsBatchDesc *desc, const nds_aio_item_t &item,
                           nds_Handle target, nds_aio_opcode_t opcode,
                           Transport::Slice *slice);

    // Submit the not-yet-submitted slice range [submitted_count,
    // items.size()) of the batch into the calling thread's nds_aio_channel
    // (bound to the batch's target) with a single nds_aio_submit call (all
    // slices share the batch's target and opcode), so NDS can merge items
    // with contiguous target offsets and earlier transfers' slices are never
    // re-submitted. If the calling thread is already bound to a different
    // target, the range's slices are marked failed instead.
    // Sliding window: as long as the channel is not full the call is
    // accepted without waiting; when nds_aio_submit returns -EAGAIN the
    // already-completed requests are reaped with nds_aio_wait (which
    // removes them from the channel and frees slots), stashed into their
    // descriptors, and the submission is retried. A hard submit error
    // marks the affected range's slices as failed. Must be called from a
    // thread that stays available for reaping (an NDS worker thread, or
    // the synchronous fallback path which harvests inline).
    int submitBatch(int idx);

    // Non-blocking harvest of completions from the calling thread's channel
    // (nds_aio_poll). Called by the NDS worker threads between queued tasks
    // so that mooncake's poll-style getTransferStatus observes progress.
    // Since mooncake only queries status after all keys are submitted, the
    // status of every already-reaped request has been stashed in advance;
    // the remaining in-flight ones are filled in by these periodic polls.
    void pollChannels();

    // Block until every request in the calling thread's channel completes
    // and is stashed. Used only by the synchronous fallback path.
    void harvestAllChannels();

    // True if the calling thread still has submitted-but-unreaped requests.
    bool hasInflight();

    // Drain (nds_aio_drain) and destroy (nds_aio_channel_destroy) the
    // calling thread's channel (if any) and release its target binding.
    // Channels are owner-thread-only, so this must be called by the owning
    // thread before it exits, and always before nds_deinit().
    void destroyChannels();

    // Get the stashed transfer status of a specific slice. Reads only the
    // stored state and never touches any channel: error != 0 -> failed;
    // error == 0 && result >= 0 -> completed with `result` bytes;
    // error == 0 && result < 0 -> waiting. The caller (not this function)
    // updates the corresponding Slice via markSuccess / markFailed.
    nds_aio_event_t getTransferStatus(int idx, int slice_id);

    // Get current number of slices in the descriptor
    int getSliceNum(int idx);

    // Free the descriptor. The caller must ensure all requests of this
    // batch have completed (inflight == 0), as required by the NDS channel
    // lifetime rules.
    int freeNdsDesc(int idx);

    // Get descriptor by index
    NdsBatchDesc *getDesc(int idx);

   private:
    static const size_t MAX_NR_DESC = 4096;  // Max number of descriptors
    size_t max_batch_size_;
    const int npu_id_;
    // True on non-zero NPUs: submissions are not handed to NDS, and the
    // poll/wait path reports their completions as successful.
    const bool fake_submit_;

    // One channel per thread, permanently bound to a single target
    // (nds_Handle). nds_aio channels are owner-thread-only, and each thread
    // serves exactly one target (block device): a thread that is already
    // bound to one target rejects work for any other target instead of
    // creating a second channel. The transport guarantees this by dispatching
    // every target to its own dedicated worker thread.
    struct ChannelEntry {
        nds_aio_channel_t channel = nullptr;
        // Submitted-but-unreaped logical requests on this channel
        size_t inflight = 0;
        // Routing user_data of fake-submitted requests (fake_submit_ only),
        // completed with a synthesized success event on poll/wait.
        std::vector<uint64_t> fake_completions;
    };
    static thread_local ChannelEntry t_channel_;
    static thread_local nds_Handle t_channel_target_;
    static thread_local bool t_channel_bound_;
    // Scratch buffer for nds_aio_wait / nds_aio_poll, sized to cq_depth.
    static thread_local std::vector<nds_aio_event_t> t_event_buf_;
    // Scratch buffer that holds the item list of the request group being
    // submitted (at most max_batch_size items).
    static thread_local std::vector<nds_aio_item_t> t_item_buf_;

    // Array of descriptors (nullptr = free slot). Only guards the slot table
    // itself (alloc/free/get), with short, non-blocking critical sections.
    // Per-descriptor contents are guarded by NdsBatchDesc::lock instead, so
    // concurrent workers submitting different descriptors never contend here.
    NdsBatchDesc *descs_[MAX_NR_DESC];
    RWSpinlock descs_mutex_;

    // Get (or lazily create with nds_aio_channel_create) the calling
    // thread's single channel for `target`. Returns nullptr if this thread is
    // already bound to a different target (one thread serves exactly one
    // target); the caller then fails the affected slices. When creation
    // fails, the returned entry's channel stays nullptr and submit marks the
    // slices failed.
    ChannelEntry *getOrCreateChannel(nds_Handle target);

    // Reap completions from one channel with nds_aio_wait (blocking=true,
    // waits for at least one completion) or nds_aio_poll (blocking=false,
    // drains everything already complete). Stashes every reaped event into
    // its descriptor. Returns the number of reaped requests.
    unsigned reapFromChannel(ChannelEntry &entry, bool blocking);

    // Route one reaped nds_aio_event_t back to the slice range it covers
    // via the user_data encoding (see submitBatch: desc_idx in the low 16
    // bits, then slice_start and slice_count, 16 bits each) and store the
    // result for every covered slice under the descriptor lock. On
    // success each slice is credited with its own length (their sum
    // equals the event's result); on failure every covered slice is
    // marked failed with the event's error.
    void stashEvent(const nds_aio_event_t &ev);

    // Mark every slice of the covered range as failed (submit-time hard
    // error). The caller must hold the descriptor lock.
    void markRangeFailedLocked(NdsBatchDesc *desc, uint32_t slice_start,
                               uint32_t slice_count, int error);

    // Look up descs_[idx] under the table read lock and acquire the
    // descriptor's per-desc lock before releasing the table read lock, so a
    // concurrent freeNdsDesc cannot detach/destroy the descriptor in the
    // window between the lookup and the lock. Returns nullptr on invalid or
    // unallocated index; on success *out holds the acquired lock.
    NdsBatchDesc *GetDescAndLock(int idx,
                                 std::unique_lock<std::recursive_mutex> &out);
};

}  // namespace mooncake

#endif  // USE_NDS

#endif  // NDS_DESC_POOL_H_

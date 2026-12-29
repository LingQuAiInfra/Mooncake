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

#ifndef NVMEOF_TRANSPORT_H_
#define NVMEOF_TRANSPORT_H_

#include <bits/stdint-uintn.h>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "transfer_metadata.h"
#include "transport/transport.h"

#ifndef USE_NDS
#include "cufile_context.h"
#include "cufile_desc_pool.h"
#endif

#ifdef USE_NDS
#include "nds_context.h"
#include "nds_desc_pool.h"
#endif

namespace mooncake {

struct NVMeoFBatchDesc {
    int desc_idx_;
#ifndef USE_NDS
    std::vector<TransferStatus> transfer_status;
    std::vector<std::tuple<size_t, uint64_t>> task_to_slices;
#else
    std::vector<std::tuple<size_t, uint64_t>> task_to_slices;
#endif
};

class NVMeoFTransport : public Transport {
    friend class NVMeoFTransportTestPeer;

   public:
    NVMeoFTransport();

    ~NVMeoFTransport();

    BatchID allocateBatchID(size_t batch_size) override;

    Status submitTransferTask(
        const std::vector<TransferTask *> &task_list) override;

    Status submitTransfer(BatchID batch_id,
                          const std::vector<TransferRequest> &entries) override;

    Status getTransferStatus(BatchID batch_id, size_t task_id,
                             TransferStatus &status) override;

    Status freeBatchID(BatchID batch_id) override;

    // NVMeoF 提交各阶段耗时：由 SubmitTransfers 取走，拼进 BatchPut timing 行
    static void ResetSubmitProfile();
    static std::string TakeSubmitProfile();

    void addSliceToTask(void *source_addr, uint64_t slice_len,
                        uint64_t target_start, TransferRequest::OpCode op,
                        TransferTask &task, const char *file_path);

#ifndef USE_NDS
    void addSliceToCUFileBatch(void *source_addr, uint64_t file_offset,
                               uint64_t slice_len, uint64_t desc_id,
                               TransferRequest::OpCode op, CUfileHandle_t fh);
#else
    void addSliceToNdsBatch(void *source_addr, uint64_t file_offset,
                            uint64_t slice_len, int desc_id,
                            NdsBatchDesc *nds_desc,
                            TransferRequest::OpCode op, nds_Handle nds_handle,
                            Slice *slice);
#endif

   private:
    static TransferStatus aggregateTransferStatus(
        const std::vector<TransferStatus> &slice_statuses, bool &is_finished);

    void collectSliceStatuses(int desc_idx, size_t slice_id, size_t slice_num,
                              std::vector<TransferStatus> &slice_statuses);

    static bool isTerminalFailure(TransferStatusEnum status);

    void startTransfer(Slice *slice);

   private:
    struct pair_hash {
        template <class T1, class T2>
        std::size_t operator()(const std::pair<T1, T2> &pair) const {
            auto hash1 = std::hash<T1>{}(pair.first);
            auto hash2 = std::hash<T2>{}(pair.second);
            return hash1 ^ hash2;
        }
    };

    int install(std::string &local_server_name,
                std::shared_ptr<TransferMetadata> meta,
                std::shared_ptr<Topology> topo) override;

    int registerLocalMemory(void *addr, size_t length,
                            const std::string &location, bool remote_accessible,
                            bool update_metadata) override;

    int unregisterLocalMemory(void *addr,
                              bool update_metadata = false) override;

    int registerLocalMemoryBatch(
        const std::vector<Transport::BufferEntry> &buffer_list,
        const std::string &location) override {
        return 0;
    }

    int unregisterLocalMemoryBatch(
        const std::vector<void *> &addr_list) override {
        return 0;
    }

    void addSliceToCUFileBatch(void *source_addr, uint64_t file_offset,
                               uint64_t slice_len, uint64_t desc_id,
                               TransferRequest::OpCode op, CUfileHandle_t fh);

    const char *getName() const override { return "nvmeof"; }

#ifndef USE_NDS
    std::unordered_map<BatchID, int> batch_to_cufile_desc_;
    std::unordered_map<std::pair<SegmentHandle, uint64_t>,
                       std::shared_ptr<CuFileContext>, pair_hash>
        segment_to_context_;
    std::vector<std::thread> workers_;

    std::shared_ptr<CUFileDescPool> desc_pool_;
    RWSpinlock context_lock_;
#endif

#ifdef USE_NDS
    std::unordered_map<std::pair<SegmentHandle, uint64_t>,
                       std::shared_ptr<NdsFileContext>, pair_hash>
        nds_segment_to_context_;
    RWSpinlock nds_context_lock_;

    std::shared_ptr<NdsDescPool> nds_desc_pool_;

    // NPU device id used only for the ACL device context (aclrtSetDevice
    // before nds_init and in worker threads). NDS APIs no longer take a
    // device_id: they detect the device from the buffer attributes.
    int32_t nds_device_id_ = -1;
    bool nds_initialized_ = false;

    // NDS submit workers: a thread may own only ONE nds_aio channel, and a
    // channel is bound to one target (block device), so every worker serves
    // exactly one target for its whole lifetime. Each target gets its own
    // worker group with nds_workers_per_target_ threads (from
    // MC_NDS_THREAD_POOL_SIZE); groups are pre-created at initialization for
    // nds_num_targets_ targets (MC_NDS_NUM_TARGETS, default 2) and bound to
    // the actual targets in first-seen order. Workers of one target share
    // that target's task queue; each submits through its thread-local channel
    // (sliding window: nds_aio_submit / nds_aio_wait on -EAGAIN) without
    // waiting for getTransferStatus, then moves to the next batch. While a
    // worker has in-flight requests it keeps harvesting completions
    // (nds_aio_poll) between tasks, so the poll-style getTransferStatus only
    // reads the status stashed in the descriptors.
    struct NdsTargetGroup {
        // Target bound to this group; set when the first batch for a target
        // is enqueued (targets are not known at initialization time).
        nds_Handle target = nullptr;
        bool bound = false;
        // Descriptor indices pending submission for this target, shared by
        // all workers of the target. Guarded by nds_queue_mutex_.
        std::queue<int> tasks;
        // Dedicated wakeup for this group's workers. Enqueue notifies only
        // this group (and only one worker), so a new batch never wakes
        // workers serving other targets or the whole pool (thundering herd).
        // Uses nds_queue_mutex_ as its mutex, like tasks above.
        std::condition_variable cv;
        std::vector<std::thread> workers;
    };

    void initializeNdsThreadPool();
    void stopNdsThreadPool();
    void ndsWorkerThread(NdsTargetGroup *group);
    // Caller must hold nds_queue_mutex_. Queues the descriptor on the
    // target's group and returns that group (as a shared_ptr so it stays
    // alive while the caller wakes one worker after releasing the mutex).
    std::shared_ptr<NdsTargetGroup> enqueueNdsBatch(int desc_idx,
                                                    nds_Handle target);
    // Caller must hold nds_queue_mutex_. Starts nds_workers_per_target_
    // worker threads for the group.
    void spawnTargetWorkersLocked(NdsTargetGroup &group);

    std::vector<std::shared_ptr<NdsTargetGroup>> nds_groups_;
    std::unordered_map<nds_Handle, std::shared_ptr<NdsTargetGroup>>
        nds_target_to_group_;
    std::mutex nds_queue_mutex_;
    std::atomic<bool> nds_running_{false};
    // Submit threads per target (MC_NDS_THREAD_POOL_SIZE).
    size_t nds_workers_per_target_ = kDefaultNdsThreadPoolSize;
    static constexpr size_t kDefaultNdsThreadPoolSize = 1;
    // Number of block devices / targets (MC_NDS_NUM_TARGETS, default 2).
    size_t nds_num_targets_ = kDefaultNdsNumTargets;
    static constexpr size_t kDefaultNdsNumTargets = 2;
#endif
};
}  // namespace mooncake

#endif

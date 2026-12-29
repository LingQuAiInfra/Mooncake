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

#include "transport/nvmeof_transport/nvmeof_transport.h"

#include <bits/stdint-uintn.h>
#include <glog/logging.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <memory>
#include <thread>
#include <tuple>
#include <sstream>

#include "common.h"
#include "transfer_engine.h"
#include "transfer_metadata.h"
#ifndef USE_NDS
#include "transport/nvmeof_transport/cufile_context.h"
#include "transport/nvmeof_transport/cufile_desc_pool.h"
#endif
#include "transport/transport.h"

#ifdef USE_NDS
#include "transport/nvmeof_transport/nds.h"
#include "transport/nvmeof_transport/nds_desc_pool.h"
#include "acl/acl.h"
#endif

namespace mooncake {
namespace {

// 提交各阶段耗时累计：按线程隔离。一次 BatchPut 的多次 submitTransferTask
// 在同一线程内累加，由 Client::SubmitTransfers 取走后拼进已有 timing 日志。
struct SubmitProfile {
    uint64_t seg_desc_ns = 0;
    uint64_t slice_calc_ns = 0;
    uint64_t add_task_ns = 0;
    uint64_t handle_ns = 0;
    uint64_t push_desc_ns = 0;
    uint64_t total_ns = 0;
    uint64_t alloc_ns = 0;
    uint64_t calls = 0;
    uint64_t alloc_calls = 0;
    uint64_t slices = 0;
    uint64_t slice_new = 0;  // Slice 缓存未命中（真正 new Slice）的次数
};

thread_local SubmitProfile g_submit_profile;

// 分段计时开关：默认关闭，只有 MC_NDS_PROFILE=1 时才做时钟读取。
// 开启后每个 slice 会有多次 steady_clock::now()，本身会抬高被测耗时，
// 因此只在需要拆阶段定位时临时打开。
bool SubmitProfileEnabled() {
    static const bool enabled = [] {
        const char *v = getenv("MC_NDS_PROFILE");
        return v && v[0] != '\0' && v[0] != '0';
    }();
    return enabled;
}

#ifdef USE_NDS
// 跨 key 复用 nds_Handle：同一 (target_id, buffer_id) 在一次 SubmitTransfers
// 内会随每个 key 重复出现，缓存后可跳过每 slice 的加锁 + 查表。每次
// SubmitTransfers 开始时（ResetSubmitProfile）清空。句柄归当前
// NVMeoFTransport 的 nds_segment_to_context_ 所有，因此该 transport 构造和
// 析构时也会清空本线程缓存：否则缓存会跨 transport 实例存活（例如测试里每个
// test case 都新建 TransferEngine），复用上一个实例已 deregister 的悬垂句柄。
thread_local std::unordered_map<uint64_t, std::vector<nds_Handle>>
    g_nds_handle_cache;

void ClearNdsHandleCache() { g_nds_handle_cache.clear(); }
#endif

}  // namespace

void NVMeoFTransport::ResetSubmitProfile() {
    g_submit_profile = SubmitProfile{};
#ifdef USE_NDS
    ClearNdsHandleCache();
#endif
}

std::string NVMeoFTransport::TakeSubmitProfile() {
    if (!SubmitProfileEnabled()) return {};
    auto &p = g_submit_profile;
    if (p.calls == 0 && p.alloc_calls == 0) return {};
    constexpr double kNsToMs = 1.0 / 1e6;
    std::ostringstream os;
    os << std::fixed << std::setprecision(3)
       << "nvmeof_submit(ms): total=" << p.total_ns * kNsToMs
       << " seg_desc=" << p.seg_desc_ns * kNsToMs
       << " slice_calc=" << p.slice_calc_ns * kNsToMs
       << " add_slice=" << p.add_task_ns * kNsToMs
       << " handle=" << p.handle_ns * kNsToMs
       << " push_desc=" << p.push_desc_ns * kNsToMs
       << " desc_alloc=" << p.alloc_ns * kNsToMs
       << " calls=" << p.calls << " alloc_calls=" << p.alloc_calls
       << " slices=" << p.slices << " slice_new=" << p.slice_new;
    p = SubmitProfile{};
    return os.str();
}

NVMeoFTransport::NVMeoFTransport() {
#ifdef USE_NDS
    // The thread-local handle memo outlives a transport instance (e.g. when
    // tests create/destroy one TransferEngine per test case on the same
    // thread). Handles cached by a previous, now destroyed transport are
    // dangling (NdsFileContext already deregistered them), so drop them
    // before this instance starts using the cache.
    ClearNdsHandleCache();
    // Submit worker threads PER TARGET. Every target gets this many threads.
    nds_workers_per_target_ = kDefaultNdsThreadPoolSize;
    const char *nds_pool_size_env = getenv("MC_NDS_THREAD_POOL_SIZE");
    if (nds_pool_size_env) {
        auto opt = parseFromString<int32_t>(nds_pool_size_env);
        if (opt.has_value() && opt.value() > 0 && opt.value() <= 64) {
            nds_workers_per_target_ = static_cast<size_t>(opt.value());
            LOG(INFO) << "NVMeoFTransport: NDS worker threads per target set "
                         "to "
                      << nds_workers_per_target_
                      << " from MC_NDS_THREAD_POOL_SIZE";
        } else {
            LOG(WARNING) << "NVMeoFTransport: Invalid MC_NDS_THREAD_POOL_SIZE "
                         << nds_pool_size_env << ", using default "
                         << nds_workers_per_target_;
        }
    }
    // Number of block devices (targets). Worker groups are pre-created for
    // this many targets at initialization time.
    nds_num_targets_ = kDefaultNdsNumTargets;
    const char *nds_num_targets_env = getenv("MC_NDS_NUM_TARGETS");
    if (nds_num_targets_env) {
        auto opt = parseFromString<int32_t>(nds_num_targets_env);
        if (opt.has_value() && opt.value() > 0 && opt.value() <= 64) {
            nds_num_targets_ = static_cast<size_t>(opt.value());
            LOG(INFO) << "NVMeoFTransport: NDS target count set to "
                      << nds_num_targets_ << " from MC_NDS_NUM_TARGETS";
        } else {
            LOG(WARNING) << "NVMeoFTransport: Invalid MC_NDS_NUM_TARGETS "
                         << nds_num_targets_env << ", using default "
                         << nds_num_targets_;
        }
    }

    // NDS APIs no longer take a device_id; nds_device_id_ is only kept for
    // the ACL device context (aclrtSetDevice before nds_init / in workers).
    int32_t dev_id = -1;
    if (aclrtGetDevice(&dev_id) == ACL_SUCCESS && dev_id >= 0) {
        nds_device_id_ = dev_id;
        LOG(INFO) << "NVMeoFTransport: NDS device_id=" << nds_device_id_
                  << " obtained from aclrtGetDevice";
    } else {
        const char *nds_device_env = getenv("MC_NDS_DEVICE_ID");
        if (nds_device_env) {
            auto opt = parseFromString<int32_t>(nds_device_env);
            if (opt.has_value() && opt.value() >= 0) {
                nds_device_id_ = opt.value();
                LOG(INFO) << "NVMeoFTransport: NDS device_id set to "
                          << nds_device_id_
                          << " from MC_NDS_DEVICE_ID (fallback)";
            }
        }
    }
    nds_desc_pool_ = std::make_shared<NdsDescPool>(nds_device_id_);
#else
    CUFILE_CHECK(cuFileDriverOpen());
    desc_pool_ = std::make_shared<CUFileDescPool>();
#endif
}

NVMeoFTransport::~NVMeoFTransport() {
#ifdef USE_NDS
    // The cached handles refer to NdsFileContexts owned by this transport
    // (they die with it), so the thread-local memo must not outlive them.
    ClearNdsHandleCache();
    // Stop the per-target workers FIRST: each worker drains and destroys its
    // thread-owned nds_aio channel (destroyChannels) while the NDS device is
    // still initialized. nds_deinit() must only run afterwards.
    stopNdsThreadPool();
    if (nds_initialized_) {
        nds_deinit();
        nds_initialized_ = false;
    }
#endif
}

#ifndef USE_NDS
Transport::TransferStatusEnum from_cufile_transfer_status(
    CUfileStatus_t status) {
    switch (status) {
        case CUFILE_WAITING:
            return Transport::WAITING;
        case CUFILE_PENDING:
            return Transport::PENDING;
        case CUFILE_INVALID:
            return Transport::INVALID;
        case CUFILE_CANCELED:
            return Transport::CANCELED;
        case CUFILE_COMPLETE:
            return Transport::COMPLETED;
        case CUFILE_TIMEOUT:
            return Transport::TIMEOUT;
        case CUFILE_FAILED:
            return Transport::FAILED;
        default:
            return Transport::FAILED;
    }
}
#endif

NVMeoFTransport::BatchID NVMeoFTransport::allocateBatchID(size_t batch_size) {
    const bool prof_on = SubmitProfileEnabled();
    auto t_alloc = prof_on ? std::chrono::steady_clock::now()
                           : std::chrono::steady_clock::time_point{};
    auto nvmeof_desc = new NVMeoFBatchDesc();
    auto batch_id = Transport::allocateBatchID(batch_size);
    auto &batch_desc = *((BatchDesc *)(batch_id));
#ifdef USE_NDS
    nvmeof_desc->desc_idx_ = nds_desc_pool_->allocNdsDesc(batch_size);
    nvmeof_desc->task_to_slices.reserve(batch_size);
#else
    nvmeof_desc->desc_idx_ = desc_pool_->allocCUfileDesc(batch_size);
    nvmeof_desc->transfer_status.reserve(batch_size);
    nvmeof_desc->task_to_slices.reserve(batch_size);
#endif
    batch_desc.context = nvmeof_desc;
    if (prof_on) {
        g_submit_profile.alloc_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t_alloc)
                .count());
        ++g_submit_profile.alloc_calls;
    }
    return batch_id;
}

Status NVMeoFTransport::getTransferStatus(BatchID batch_id, size_t task_id,
                                          TransferStatus &status) {
    if (batch_id == 0) {
        return Status::InvalidArgument("NVMeoFTransport: Invalid batch ID");
    }
    auto &batch_desc = *((BatchDesc *)(batch_id));
    if (task_id >= batch_desc.task_list.size()) {
        return Status::InvalidArgument("NVMeoFTransport: Task ID out of range");
    }
    if (batch_desc.context == nullptr) {
        return Status::InvalidArgument(
            "NVMeoFTransport: Batch was not allocated by this transport");
    }
    auto &task = batch_desc.task_list[task_id];

#ifdef USE_NDS
    auto &nvmeof_desc = *((NVMeoFBatchDesc *)(batch_desc.context));

    TransferStatus transfer_status = {.s = Transport::PENDING,
                                      .transferred_bytes = 0};
    auto [slice_id, slice_num] = nvmeof_desc.task_to_slices[task_id];
    for (size_t i = slice_id; i < slice_id + slice_num; ++i) {
        auto event = nds_desc_pool_->getTransferStatus(
            nvmeof_desc.desc_idx_, static_cast<int>(i));
        auto *slice =
            nds_desc_pool_->getDesc(nvmeof_desc.desc_idx_)->slices[i];
        // Stashed nds_aio_event_t semantics: error != 0 -> FAILED;
        // error == 0 && result >= 0 -> COMPLETED with `result` bytes;
        // error == 0 && result < 0 -> WAITING.
        if (slice && slice->status != Slice::SUCCESS &&
            slice->status != Slice::FAILED) {
            if (event.error == 0 && event.result >= 0) {
                slice->markSuccess();
            } else if (event.error != 0) {
                LOG(ERROR) << "NVMeoFTransport: NDS slice " << i
                           << " failed, task_id=" << task_id
                           << ", error=" << event.error
                           << ", result=" << event.result;
                slice->markFailed();
            }
        }

        if (event.error != 0) {
            transfer_status.s = Transport::FAILED;
            break;
        }
        if (event.result >= 0) {
            transfer_status.s = Transport::COMPLETED;
            transfer_status.transferred_bytes += event.result;
        } else {
            transfer_status.s = Transport::WAITING;
            break;
        }
    }
    if (transfer_status.s == COMPLETED || transfer_status.s == FAILED) {
        task.is_finished = true;
    }
    status = transfer_status;
    return Status::OK();
#else
    auto &nvmeof_desc = *((NVMeoFBatchDesc *)(batch_desc.context));
    if (task_id >= nvmeof_desc.task_to_slices.size()) {
        return Status::InvalidArgument(
            "NVMeoFTransport: Task has no submitted slices");
    }

    if (task.is_finished && task_id < nvmeof_desc.transfer_status.size()) {
        status = nvmeof_desc.transfer_status[task_id];
        return Status::OK();
    }

    auto [slice_id, slice_num] = nvmeof_desc.task_to_slices[task_id];
    thread_local std::vector<TransferStatus> slice_statuses;
    collectSliceStatuses(nvmeof_desc.desc_idx_, slice_id, slice_num,
                         slice_statuses);

    bool is_finished = false;
    status = aggregateTransferStatus(slice_statuses, is_finished);
    if (!is_finished && isTerminalFailure(status.s)) {
        desc_pool_->cancelBatch(nvmeof_desc.desc_idx_);
        collectSliceStatuses(nvmeof_desc.desc_idx_, slice_id, slice_num,
                             slice_statuses);
        status = aggregateTransferStatus(slice_statuses, is_finished);
        if (!is_finished && isTerminalFailure(status.s)) {
            desc_pool_->markUnreusable(nvmeof_desc.desc_idx_);
            is_finished = true;
        }
    }
    if (is_finished) {
        if (task_id < nvmeof_desc.transfer_status.size()) {
            nvmeof_desc.transfer_status[task_id] = status;
        }
        task.is_finished = true;
    }
    return Status::OK();
#endif
}

Status NVMeoFTransport::submitTransferTask(
    const std::vector<TransferTask *> &task_list) {
    // MultiTransport owns these generic BatchDesc objects, so this transport
    // cannot attach or reclaim the NVMe-specific descriptor required by
    // cuFile. No asynchronous work was started; make the tasks releasable.
    for (auto *task : task_list) {
        if (task != nullptr) task->is_finished = true;
    }

    auto &batch_desc = toBatchDesc(task_list[0]->batch_id);

#ifdef USE_NDS
    using Clock = std::chrono::steady_clock;
    auto to_ns = [](Clock::duration d) {
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(d).count());
    };
    const bool prof_on = SubmitProfileEnabled();
    auto stamp = [prof_on]() {
        return prof_on ? Clock::now() : Clock::time_point{};
    };
    auto t_call = stamp();

    auto &nvmeof_desc = *((NVMeoFBatchDesc *)(batch_desc.context));

    size_t slice_id = nds_desc_pool_->getSliceNum(nvmeof_desc.desc_idx_);
    size_t slice_begin = slice_id;
    // 解析一次描述符裸指针，供填充路径无锁 push 使用。填充阶段该 batch
    // 尚未入队 submitBatch，只有本线程访问它，因此无需每次 push 加锁。
    NdsBatchDesc *nds_desc = nds_desc_pool_->getDesc(nvmeof_desc.desc_idx_);

    std::unordered_map<SegmentID, std::shared_ptr<SegmentDesc>>
        segment_desc_map;

    for (size_t index = 0; index < task_list.size(); ++index) {
        auto &task = *task_list[index];
        auto &request = *task.request;
        auto target_id = request.target_id;

        auto t_seg = stamp();
        if (!segment_desc_map.count(target_id)) {
            segment_desc_map[target_id] =
                metadata_->getSegmentDescByID(target_id);
            if (!segment_desc_map[target_id]) {
                LOG(ERROR)
                    << "NVMeoFTransport: Cannot find segment desc for "
                       "target_id="
                    << target_id;
                return Status::InvalidArgument(
                    "NVMeoFTransport: Cannot find segment desc for "
                    "target_id: " +
                    std::to_string(target_id));
            }
        }
        g_submit_profile.seg_desc_ns += to_ns(stamp() - t_seg);

        auto &desc = segment_desc_map.at(target_id);
        if (desc->protocol != "nvmeof") {
            LOG(ERROR) << "NVMeoFTransport: Segment protocol mismatch, "
                          "expected nvmeof, got "
                       << desc->protocol;
            return Status::InvalidArgument(
                "NVMeoFTransport: Segment protocol mismatch");
        }

        uint32_t buffer_id = 0;
        uint64_t segment_start = request.target_offset;
        uint64_t segment_end = request.target_offset + request.length;
        uint64_t current_offset = 0;
        for (auto &buffer_desc : desc->nvmeof_buffers) {
            auto t_buf = stamp();
            bool is_overlap = overlap(
                (void *)segment_start, request.length,
                (void *)current_offset, buffer_desc.length);
            if (is_overlap) {
                uint64_t slice_start =
                    std::max(segment_start, current_offset);
                uint64_t slice_end =
                    std::min(segment_end,
                             current_offset + buffer_desc.length);
                const char *file_path =
                    buffer_desc.local_path_map[local_server_name_].c_str();
                void *source_addr =
                    (char *)request.source + slice_start - segment_start;
                uint64_t file_offset = slice_start - current_offset;
                uint64_t slice_len = slice_end - slice_start;
                g_submit_profile.slice_calc_ns += to_ns(stamp() - t_buf);

                auto t_add = stamp();
                addSliceToTask(source_addr, slice_len, file_offset,
                               request.opcode, task, file_path);
                g_submit_profile.add_task_ns += to_ns(stamp() - t_add);

                auto t_hdl = stamp();
                auto buf_key = std::make_pair(target_id, buffer_id);
                // 快路径：同一 (target_id, buffer_id) 在本次 SubmitTransfers
                // 内已被前一个 key 解析过，直接命中 thread_local 缓存，跳过
                // 加锁和哈希查表。未命中时才进入加锁路径并写回缓存。
                auto &handle_cache = g_nds_handle_cache[target_id];
                if (buffer_id >= handle_cache.size()) {
                    handle_cache.resize(buffer_id + 1, nullptr);
                }
                nds_Handle nds_handle = handle_cache[buffer_id];
                if (!nds_handle) {
                    RWSpinlock::WriteGuard guard(nds_context_lock_);
                    auto it = nds_segment_to_context_.find(buf_key);
                    if (it == nds_segment_to_context_.end()) {
                        it = nds_segment_to_context_
                                 .emplace(buf_key,
                                          std::make_shared<NdsFileContext>(
                                              file_path))
                                 .first;
                    }
                    nds_handle = it->second->getHandle();
                    if (nds_handle) {
                        handle_cache[buffer_id] = nds_handle;
                    }
                }
                g_submit_profile.handle_ns += to_ns(stamp() - t_hdl);

                Slice *slice = task.slice_list.back();
                if (!nds_handle) {
                    LOG(ERROR)
                        << "NVMeoFTransport: Invalid nds_handle for buf_key";
                    slice->markFailed();
                    continue;
                }

                auto t_push = stamp();
                addSliceToNdsBatch(source_addr, file_offset, slice_len,
                                   nvmeof_desc.desc_idx_, nds_desc,
                                   request.opcode, nds_handle, slice);
                g_submit_profile.push_desc_ns += to_ns(stamp() - t_push);
            } else {
                g_submit_profile.slice_calc_ns += to_ns(stamp() - t_buf);
            }
            ++buffer_id;
            current_offset += buffer_desc.length;
        }

        nvmeof_desc.task_to_slices.push_back({slice_id, task.slice_count});
        slice_id += task.slice_count;
    }

    // Asynchronously submit the batch to the worker group of its target.
    // Each group's workers share a channel per thread; a thread serves
    // exactly one block device. The worker submits through its thread-local
    // channel (sliding window) and moves on to the next batch without waiting
    // for getTransferStatus; completions are reaped and stashed by the worker
    // itself.
    {
        int desc_idx = nvmeof_desc.desc_idx_;
        std::shared_ptr<NdsTargetGroup> notify_group;
        {
            std::unique_lock<std::mutex> lock(nds_queue_mutex_);
            if (!nds_running_) {
                // Fallback: submit synchronously if the workers are not
                // running. nds_aio channels are owner-thread-only, so the
                // submitting thread must also harvest the completions inline
                // and then destroy the channel it created (no worker polls
                // it).
                nds_desc_pool_->submitBatch(desc_idx);
                nds_desc_pool_->harvestAllChannels();
                nds_desc_pool_->destroyChannels();
            } else if (nds_desc == nullptr || nds_desc->target == nullptr) {
                // No slice was accepted for submission (so no target was
                // ever bound). submitBatch only advances the watermark in
                // this case and never touches a channel, so it is safe to
                // run inline.
                lock.unlock();
                nds_desc_pool_->submitBatch(desc_idx);
            } else {
                notify_group = enqueueNdsBatch(desc_idx, nds_desc->target);
            }
        }
        // Wake exactly one worker of the target group, outside the lock so
        // the woken thread does not immediately contend with this producer.
        // The shared_ptr keeps the group alive even if stop runs meanwhile.
        if (notify_group) {
            notify_group->cv.notify_one();
        }
    }

    g_submit_profile.total_ns += to_ns(stamp() - t_call);
    g_submit_profile.slices += slice_id - slice_begin;
    ++g_submit_profile.calls;
    return Status::OK();
#else
    auto &nvmeof_desc = *((NVMeoFBatchDesc *)(batch_desc.context));

    size_t slice_id = desc_pool_->getSliceNum(nvmeof_desc.desc_idx_);

    std::unordered_map<SegmentID, std::shared_ptr<SegmentDesc>>
        segment_desc_map;

    for (size_t index = 0; index < task_list.size(); ++index) {
        assert(task_list[index]);
        auto &task = *task_list[index];
        assert(task.request);
        auto &request = *task.request;
        auto target_id = request.target_id;

        if (!segment_desc_map.count(target_id)) {
            segment_desc_map[target_id] =
                metadata_->getSegmentDescByID(target_id);
            if (!segment_desc_map[target_id]) {
                LOG(ERROR) << "NVMeoFTransport: Cannot find segment desc for "
                              "target_id="
                           << target_id;
                return Status::InvalidArgument(
                    "NVMeoFTransport: Cannot find segment desc for target_id: "
                    + std::to_string(target_id));
            }
        }

        auto &desc = segment_desc_map.at(target_id);
        if (desc->protocol != "nvmeof") {
            LOG(ERROR) << "NVMeoFTransport: Segment protocol mismatch, "
                          "expected nvmeof, got "
                       << desc->protocol;
            return Status::InvalidArgument(
                "NVMeoFTransport: Segment protocol mismatch");
        }

        uint32_t buffer_id = 0;
        uint64_t segment_start = request.target_offset;
        uint64_t segment_end = request.target_offset + request.length;
        uint64_t current_offset = 0;
        for (auto &buffer_desc : desc->nvmeof_buffers) {
            bool is_overlap = overlap(
                (void *)segment_start, request.length, (void *)current_offset,
                buffer_desc.length);
            if (is_overlap) {
                uint64_t slice_start = std::max(segment_start, current_offset);
                uint64_t slice_end =
                    std::min(segment_end, current_offset + buffer_desc.length);
                const char *file_path =
                    buffer_desc.local_path_map[local_server_name_].c_str();
                void *source_addr =
                    (char *)request.source + slice_start - segment_start;
                uint64_t file_offset = slice_start - current_offset;
                uint64_t slice_len = slice_end - slice_start;
                addSliceToTask(source_addr, slice_len, file_offset,
                               request.opcode, task, file_path);
                auto buf_key = std::make_pair(target_id, buffer_id);
                CUfileHandle_t fh;
                {
                    RWSpinlock::WriteGuard guard(context_lock_);
                    if (!segment_to_context_.count(buf_key)) {
                        segment_to_context_[buf_key] =
                            std::make_shared<CuFileContext>(file_path);
                    }
                    fh = segment_to_context_.at(buf_key)->getHandle();
                }
                addSliceToCUFileBatch(source_addr, file_offset, slice_len,
                                      nvmeof_desc.desc_idx_, request.opcode,
                                      fh);
            }
            ++buffer_id;
            current_offset += buffer_desc.length;
        }

        nvmeof_desc.transfer_status.push_back(
            TransferStatus{.s = PENDING, .transferred_bytes = 0});
        nvmeof_desc.task_to_slices.push_back({slice_id, task.slice_count});
        slice_id += task.slice_count;
    }

    desc_pool_->submitBatch(nvmeof_desc.desc_idx_);
    return Status::OK();
#endif
}

Transport::TransferStatus NVMeoFTransport::aggregateTransferStatus(
    const std::vector<TransferStatus> &slice_statuses, bool &is_finished) {
    TransferStatus result = {.s = COMPLETED, .transferred_bytes = 0};
    is_finished = true;
    bool has_pending = false;

    // Terminal failures use a fixed precedence so the result does not depend
    // on the order in which cuFile reports completions.
    int failure_priority = 0;
    for (const auto &slice_status : slice_statuses) {
        switch (slice_status.s) {
            case COMPLETED:
                result.transferred_bytes += slice_status.transferred_bytes;
                break;
            case WAITING:
                is_finished = false;
                break;
            case PENDING:
                has_pending = true;
                is_finished = false;
                break;
            case INVALID:
                if (failure_priority < 1) {
                    result.s = INVALID;
                    failure_priority = 1;
                }
                break;
            case CANCELED:
                if (failure_priority < 2) {
                    result.s = CANCELED;
                    failure_priority = 2;
                }
                break;
            case TIMEOUT:
                if (failure_priority < 3) {
                    result.s = TIMEOUT;
                    failure_priority = 3;
                }
                break;
            case FAILED:
                result.s = FAILED;
                failure_priority = 4;
                break;
        }
    }

    if (slice_statuses.empty()) {
        result.s = INVALID;
    } else if (!is_finished && failure_priority == 0) {
        result.s = has_pending ? PENDING : WAITING;
    }
    return result;
}

void NVMeoFTransport::collectSliceStatuses(
    int desc_idx, size_t slice_id, size_t slice_num,
    std::vector<TransferStatus> &slice_statuses) {
    slice_statuses.clear();
    slice_statuses.reserve(slice_num);
    desc_pool_->updateBatchStatus(desc_idx);
    for (size_t i = slice_id; i < slice_id + slice_num; ++i) {
        auto event = desc_pool_->getCachedTransferStatus(desc_idx, i);
        auto slice_status = from_cufile_transfer_status(event.status);
        slice_statuses.push_back(TransferStatus{
            .s = slice_status,
            .transferred_bytes = slice_status == COMPLETED ? event.ret : 0});
    }
}

bool NVMeoFTransport::isTerminalFailure(TransferStatusEnum status) {
    return status == INVALID || status == CANCELED || status == TIMEOUT ||
           status == FAILED;
}

Status NVMeoFTransport::submitTransfer(
    BatchID batch_id, const std::vector<TransferRequest> &entries) {
    auto &batch_desc = *((BatchDesc *)(batch_id));

    if (batch_desc.task_list.size() + entries.size() > batch_desc.batch_size) {
        LOG(ERROR)
            << "NVMeoFTransport: Exceed the limitation of current batch's "
               "capacity";
        return Status::InvalidArgument(
            "NVMeoFTransport: Exceed the limitation of capacity, batch id: " +
            std::to_string(batch_id));
    }

    size_t task_id = batch_desc.task_list.size();
    batch_desc.task_list.resize(task_id + entries.size());
    std::vector<TransferTask *> task_list;
    for (size_t i = 0; i < entries.size(); ++i) {
        auto &task = batch_desc.task_list[task_id + i];
        task.request = &entries[i];
        task.batch_id = batch_id;
        task_list.push_back(&task);
    }
    return submitTransferTask(task_list);
}

Status NVMeoFTransport::freeBatchID(BatchID batch_id) {
    auto &batch_desc = *((BatchDesc *)(batch_id));
    auto &nvmeof_desc = *((NVMeoFBatchDesc *)(batch_desc.context));
    int desc_idx = nvmeof_desc.desc_idx_;
    Status rc = Transport::freeBatchID(batch_id);
    if (rc != Status::OK()) {
        return rc;
    }
#ifdef USE_NDS
    nds_desc_pool_->freeNdsDesc(desc_idx);
#else
    desc_pool_->freeCUfileDesc(desc_idx);
#endif
    return Status::OK();
}

int NVMeoFTransport::install(std::string &local_server_name,
                             std::shared_ptr<TransferMetadata> meta,
                             std::shared_ptr<Topology> topo) {
    return Transport::install(local_server_name, meta, topo);
}

int NVMeoFTransport::registerLocalMemory(void *addr, size_t length,
                                         const std::string &location,
                                         bool remote_accessible,
                                         bool update_metadata) {
    (void)remote_accessible;
    (void)update_metadata;
#ifdef USE_NDS
    // NDS APIs no longer take a device_id: the NPU device is selected via
    // aclrtSetDevice before nds_init, and the memory type / device ID are
    // detected from the buffer attributes inside NDS.
    if (!nds_initialized_) {
        if (nds_device_id_ >= 0) {
            int ret = aclrtSetDevice(nds_device_id_);
            if (ret != ACL_SUCCESS) {
                LOG(ERROR) << "NVMeoFTransport: aclrtSetDevice failed for "
                              "device_id="
                           << nds_device_id_ << ", ret=" << ret;
                return -1;
            }
        }
        if (nds_init() != 0) {
            LOG(ERROR) << "NVMeoFTransport: nds_init failed";
            return -1;
        }
        nds_initialized_ = true;
        initializeNdsThreadPool();
// #ifndef NDS_USE_STUB
//         // nds_init has succeeded: give the device/driver 20s to settle, then
//         // run apply_speed_setup once. A failure here is not fatal, since the
//         // transport is already usable after nds_init. Mock mode (NDS_USE_STUB)
//         // has no real device to settle, so the wait is skipped there.
//         LOG(INFO) << "NVMeoFTransport: nds_init succeeded, waiting 20s before "
//                      "apply_speed_setup";
//         std::this_thread::sleep_for(std::chrono::seconds(20));
// #endif
//         if (apply_speed_setup() != 0) {
//             LOG(ERROR) << "NVMeoFTransport: apply_speed_setup failed";
//         } else {
//             LOG(INFO) << "NVMeoFTransport: apply_speed_setup succeeded";
//         }
        // nds_aio_channel_create is relatively expensive, so each thread's
        // single channel is created lazily on its first submit (and each
        // target's dedicated worker thread is spawned on first enqueue)
        // instead of being pre-allocated here.
    }
    if (nds_buf_register(addr, length) != 0) {
        LOG(ERROR) << "NVMeoFTransport: nds_buf_register failed for addr="
                   << addr << " length=" << length;
        return -1;
    }
    LOG(INFO) << "NVMeoFTransport: nds_buf_register success for addr="
              << addr << " length=" << length;
#else
    CUFILE_CHECK(cuFileBufRegister(addr, length, 0));
#endif
    return 0;
}

int NVMeoFTransport::unregisterLocalMemory(void *addr, bool update_metadata) {
    (void)update_metadata;
#ifdef USE_NDS
    if (nds_initialized_) {
        if (nds_buf_deregister(addr) != 0) {
            LOG(ERROR)
                << "NVMeoFTransport: nds_buf_deregister failed for addr="
                << addr;
            return -1;
        }
    }
#else
    CUFILE_CHECK(cuFileBufDeregister(addr));
#endif
    return 0;
}

void NVMeoFTransport::addSliceToTask(void *source_addr, uint64_t slice_len,
                                     uint64_t target_start,
                                     TransferRequest::OpCode op,
                                     TransferTask &task,
                                     const char *file_path) {
    if (!source_addr || !file_path) {
        LOG(ERROR) << "Invalid source_addr or file_path";
        return;
    }
    Slice *slice = getSliceCache().allocate();
    if (!slice->from_cache) ++g_submit_profile.slice_new;
    slice->source_addr = (char *)source_addr;
    slice->length = slice_len;
    slice->opcode = op;
    slice->nvmeof.file_path = file_path;
    slice->nvmeof.start = target_start;
    slice->task = &task;
    slice->status = Slice::PENDING;
    slice->ts = 0;
    task.slice_list.push_back(slice);
    task.total_bytes += slice->length;
    __sync_fetch_and_add(&task.slice_count, 1);
}

#ifndef USE_NDS
void NVMeoFTransport::addSliceToCUFileBatch(
    void *source_addr, uint64_t file_offset, uint64_t slice_len,
    uint64_t desc_id, TransferRequest::OpCode op, CUfileHandle_t fh) {
    CUfileIOParams_t params;
    params.mode = CUFILE_BATCH;
    params.opcode =
        op == Transport::TransferRequest::READ ? CUFILE_READ : CUFILE_WRITE;
    params.cookie = (void *)0;
    params.u.batch.devPtr_base = source_addr;
    params.u.batch.devPtr_offset = 0;
    params.u.batch.file_offset = file_offset;
    params.u.batch.size = slice_len;
    params.fh = fh;
    desc_pool_->pushParams(desc_id, params);
}
#else
void NVMeoFTransport::addSliceToNdsBatch(
    void *source_addr, uint64_t file_offset, uint64_t slice_len,
    int desc_id, NdsBatchDesc *nds_desc, TransferRequest::OpCode op,
    nds_Handle nds_handle, Slice *slice) {
    nds_aio_item_t item;
    item.buf = source_addr;
    item.device_offset = file_offset;
    item.length = static_cast<uint32_t>(slice_len);
    const auto opcode = (op == Transport::TransferRequest::READ)
                            ? NDS_AIO_READ
                            : NDS_AIO_WRITE;
    // 填充阶段（首次提交前）走无锁快路径；若该 batch 已经提交过一次，
    // 后续追加可能和 worker 的 submitBatch 并发，回退到加锁版本以保证安全。
    if (nds_desc && !nds_desc->batch_submitted.load()) {
        nds_desc_pool_->pushParamsUnlocked(nds_desc, item, nds_handle, opcode,
                                           slice);
    } else {
        nds_desc_pool_->pushParams(desc_id, item, nds_handle, opcode, slice);
    }
}
#endif

#ifdef USE_NDS
void NVMeoFTransport::initializeNdsThreadPool() {
    nds_running_ = true;
    {
        std::lock_guard<std::mutex> lock(nds_queue_mutex_);
        nds_groups_.clear();
        nds_target_to_group_.clear();
        // Pre-create all worker groups: nds_num_targets_ groups, each with
        // nds_workers_per_target_ threads. Groups are bound to the actual
        // targets (first-seen order) as batches are enqueued.
        for (size_t i = 0; i < nds_num_targets_; ++i) {
            auto group = std::make_shared<NdsTargetGroup>();
            spawnTargetWorkersLocked(*group);
            nds_groups_.push_back(group);
        }
    }
    LOG(INFO) << "NVMeoFTransport: NDS submit workers initialized: "
              << nds_num_targets_ << " target group(s) x "
              << nds_workers_per_target_ << " thread(s) = "
              << nds_num_targets_ * nds_workers_per_target_ << " thread(s)";
}

void NVMeoFTransport::stopNdsThreadPool() {
    bool expected = true;
    if (!nds_running_.compare_exchange_strong(expected, false)) {
        return;
    }
    // Move the groups out under the lock so no in-flight enqueue can mutate
    // them afterwards. The groups are shared_ptr-owned, so a producer that
    // still holds a reference for its post-unlock notify keeps the object
    // alive; workers' raw pointers stay valid until they are joined below
    // (must not hold the mutex while joining: the workers need it to notice
    // the shutdown).
    std::vector<std::shared_ptr<NdsTargetGroup>> groups;
    {
        std::lock_guard<std::mutex> lock(nds_queue_mutex_);
        groups = std::move(nds_groups_);
        nds_target_to_group_.clear();
    }
    // Wake every group after having held/released the queue mutex above, so
    // no worker can be between its predicate check and waiting.
    for (auto &group : groups) {
        group->cv.notify_all();
    }
    for (auto &group : groups) {
        for (auto &worker : group->workers) {
            if (worker.joinable()) {
                worker.join();
            }
        }
    }
    LOG(INFO) << "NVMeoFTransport: NDS submit workers stopped";
}

std::shared_ptr<NVMeoFTransport::NdsTargetGroup>
NVMeoFTransport::enqueueNdsBatch(int desc_idx, nds_Handle target) {
    // Caller must hold nds_queue_mutex_. Bind the target to a pre-created
    // worker group on first use, then queue the batch on that group's shared
    // queue (any of its workers may pick it up; each worker serves exactly
    // one target). The caller wakes one worker of the returned group after
    // releasing the mutex.
    auto it = nds_target_to_group_.find(target);
    if (it == nds_target_to_group_.end()) {
        std::shared_ptr<NdsTargetGroup> group;
        for (auto &candidate : nds_groups_) {
            if (!candidate->bound) {
                group = candidate;
                break;
            }
        }
        if (!group) {
            // More targets than MC_NDS_NUM_TARGETS: add a group on demand so
            // the extra target is still served by nds_workers_per_target_
            // threads.
            LOG(WARNING) << "NVMeoFTransport: more NDS targets than "
                            "MC_NDS_NUM_TARGETS="
                         << nds_num_targets_
                         << ", adding a worker group on demand for target="
                         << target;
            group = std::make_shared<NdsTargetGroup>();
            spawnTargetWorkersLocked(*group);
            nds_groups_.push_back(group);
        }
        group->target = target;
        group->bound = true;
        it = nds_target_to_group_.emplace(target, group).first;
        LOG(INFO) << "NVMeoFTransport: NDS target=" << target
                  << " bound to worker group with "
                  << nds_workers_per_target_ << " thread(s)";
    }
    it->second->tasks.push(desc_idx);
    return it->second;
}

void NVMeoFTransport::spawnTargetWorkersLocked(NdsTargetGroup &group) {
    group.workers.reserve(nds_workers_per_target_);
    for (size_t i = 0; i < nds_workers_per_target_; ++i) {
        group.workers.emplace_back(&NVMeoFTransport::ndsWorkerThread, this,
                                   &group);
    }
}

void NVMeoFTransport::ndsWorkerThread(NdsTargetGroup *group) {
    // Each worker thread must set the NPU device context for NDS API calls.
    // NDS itself no longer takes a device_id; this is only for ACL context.
    if (nds_device_id_ >= 0) {
        int ret = aclrtSetDevice(nds_device_id_);
        if (ret != ACL_SUCCESS) {
            LOG(ERROR) << "NDS worker: aclrtSetDevice failed for device_id="
                       << nds_device_id_ << ", ret=" << ret;
        }
    }
    // Timed-wait interval: a worker that still owns in-flight requests keeps
    // harvesting them with nds_aio_poll on this cadence, so the poll-style
    // getTransferStatus observes progress even when no task is queued.
    constexpr auto kWorkerPollInterval = std::chrono::milliseconds(1);
    while (true) {
        int desc_idx = -1;
        {
            std::unique_lock<std::mutex> lock(nds_queue_mutex_);
            if (nds_desc_pool_->hasInflight()) {
                // Keep harvesting completions on a short timer even when the
                // queue is empty.
                group->cv.wait_for(lock, kWorkerPollInterval,
                                   [this, group] {
                                       return !nds_running_ ||
                                              !group->tasks.empty();
                                   });
            } else {
                group->cv.wait(lock, [this, group] {
                    return !nds_running_ || !group->tasks.empty();
                });
            }

            if (!nds_running_ && group->tasks.empty()) {
                break;
            }

            if (!group->tasks.empty()) {
                desc_idx = group->tasks.front();
                group->tasks.pop();
            }
        }

        if (desc_idx >= 0) {
            try {
                // Submit the batch through this thread's channel, then
                // immediately loop back to process the next batch without
                // waiting for getTransferStatus.
                nds_desc_pool_->submitBatch(desc_idx);
            } catch (...) {
                LOG(ERROR) << "NVMeoFTransport: NDS worker thread caught "
                              "unknown exception";
            }
        }

        // Harvest completions from this thread's channel and stash them into
        // their descriptors. Mooncake queries status only after all keys are
        // submitted, so the stashed state is what its (repeated)
        // getTransferStatus calls observe; the remaining in-flight requests
        // are filled in by these periodic polls.
        nds_desc_pool_->pollChannels();
    }
    // Thread exit: drain and destroy the nds_aio channel owned by this
    // thread. Must happen before the transport calls nds_deinit().
    nds_desc_pool_->destroyChannels();
}
#endif

}  // namespace mooncake

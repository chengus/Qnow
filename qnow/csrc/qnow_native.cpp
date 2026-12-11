// Qnow Native C++ Zero-Copy Slot Bank Extension (Option 2)
//
// Eliminates Python/MLX staging copies and 9x LayerSlotBank.scatter_batch()
// Metal kernels by issuing parallel POSIX preadv() syscalls directly into
// MLX's 4 KB page-aligned unified-memory MTLBuffer slots.
//
// Build:
//   clang++ -O3 -shared -fPIC -std=c++20 -pthread qnow/csrc/qnow_native.cpp -o qnow/_native.dylib

#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <errno.h>
#include <limits>
#include <mutex>
#include <sys/uio.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

constexpr int kMaxTensors = 16;

struct PreadvJob {
    int fd = -1;
    int num_tensors = 0;
    const uint64_t* base_ptrs = nullptr;
    const uint64_t* tensor_bytes = nullptr;
    uint64_t expert_bytes = 0;
    int count = 0;
    const int32_t* expert_ids = nullptr;
    const int32_t* slot_indices = nullptr;
};

int do_preadv_one(const PreadvJob& job, int idx) {
    struct iovec iov[kMaxTensors];
    const int32_t slot = job.slot_indices[idx];
    const int32_t eid = job.expert_ids[idx];
    const int n = job.num_tensors;

    for (int j = 0; j < n; ++j) {
        iov[j].iov_base = reinterpret_cast<void*>(
            job.base_ptrs[j] + static_cast<uint64_t>(slot) * job.tensor_bytes[j]
        );
        iov[j].iov_len = static_cast<size_t>(job.tensor_bytes[j]);
    }

    off_t offset = static_cast<off_t>(eid) * static_cast<off_t>(job.expert_bytes);
    size_t remaining = static_cast<size_t>(job.expert_bytes);
    int cur_iov = 0;

    while (remaining > 0) {
        ssize_t r = preadv(job.fd, &iov[cur_iov], n - cur_iov, offset);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (r == 0) {
            return -EIO;
        }
        offset += r;
        remaining -= static_cast<size_t>(r);
        size_t adv = static_cast<size_t>(r);
        while (adv > 0 && cur_iov < n) {
            if (adv >= iov[cur_iov].iov_len) {
                adv -= iov[cur_iov].iov_len;
                ++cur_iov;
            } else {
                iov[cur_iov].iov_base = static_cast<char*>(iov[cur_iov].iov_base) + adv;
                iov[cur_iov].iov_len -= adv;
                adv = 0;
            }
        }
    }
    return 0;
}

class PreadvPool {
public:
    explicit PreadvPool(int num_threads)
        : num_workers_(num_threads > 1 ? num_threads - 1 : 0) {
        workers_.reserve(static_cast<size_t>(num_workers_));
        for (int i = 0; i < num_workers_; ++i) {
            workers_.emplace_back([this]() { worker_loop(); });
        }
    }

    ~PreadvPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++epoch_;
        }
        cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    int run_batch(const PreadvJob& job) {
        if (job.count <= 0) return 0;
        if (job.count == 1 || num_workers_ == 0) {
            for (int i = 0; i < job.count; ++i) {
                int rc = do_preadv_one(job, i);
                if (rc != 0) return rc;
            }
            return 0;
        }

        // Dispatch across persistent workers + calling thread participates as worker #0
        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_job_ = &job;
            next_idx_.store(0, std::memory_order_relaxed);
            done_count_.store(0, std::memory_order_relaxed);
            first_err_.store(0, std::memory_order_relaxed);
            ++epoch_;
        }
        cv_.notify_all();

        // Calling thread executes items too (zero wasted thread!)
        process_items(job);

        // Wait for all items in this batch to finish
        if (done_count_.load(std::memory_order_acquire) < job.count) {
            std::unique_lock<std::mutex> lk(done_mu_);
            done_cv_.wait(lk, [&]() {
                return done_count_.load(std::memory_order_acquire) >= job.count;
            });
        }
        return first_err_.load(std::memory_order_relaxed);
    }

private:
    void process_items(const PreadvJob& job) {
        while (true) {
            int idx = next_idx_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= job.count) break;
            int rc = do_preadv_one(job, idx);
            if (rc != 0) {
                int expected = 0;
                first_err_.compare_exchange_strong(expected, rc, std::memory_order_relaxed);
            }
            int finished = done_count_.fetch_add(1, std::memory_order_acq_rel) + 1;
            if (finished >= job.count) {
                std::lock_guard<std::mutex> lk(done_mu_);
                done_cv_.notify_one();
            }
        }
    }

    void worker_loop() {
        uint64_t seen_epoch = 0;
        while (true) {
            const PreadvJob* job = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return epoch_ != seen_epoch; });
                if (stop_) return;
                seen_epoch = epoch_;
                job = cur_job_;
            }
            if (job != nullptr) {
                process_items(*job);
            }
        }
    }

    int num_workers_;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool stop_ = false;
    uint64_t epoch_ = 0;
    const PreadvJob* cur_job_ = nullptr;

    std::atomic<int> next_idx_{0};
    std::atomic<int> done_count_{0};
    std::atomic<int> first_err_{0};
    std::mutex done_mu_;
    std::condition_variable done_cv_;
};

}  // namespace

extern "C" {

void* qnow_pool_create(int num_threads) {
    return new PreadvPool(num_threads);
}

void qnow_pool_destroy(void* pool_ptr) {
    delete static_cast<PreadvPool*>(pool_ptr);
}

int qnow_preadv_batch(
    void* pool_ptr,
    int fd,
    int num_tensors,
    const uint64_t* base_ptrs,
    const uint64_t* tensor_bytes,
    uint64_t expert_bytes,
    int count,
    const int32_t* expert_ids,
    const int32_t* slot_indices
) {
    if (num_tensors <= 0 || num_tensors > kMaxTensors) return -EINVAL;
    PreadvJob job{
        fd,
        num_tensors,
        base_ptrs,
        tensor_bytes,
        expert_bytes,
        count,
        expert_ids,
        slot_indices,
    };
    if (pool_ptr == nullptr) {
        for (int i = 0; i < count; ++i) {
            int rc = do_preadv_one(job, i);
            if (rc != 0) return rc;
        }
        return 0;
    }
    return static_cast<PreadvPool*>(pool_ptr)->run_batch(job);
}

// Copy an already-read raw expert blob directly into 9 MTLBuffer slot addresses
// (used by AsyncExpertPrefetcher.consume_for_layer -> 0 MLX transfer, 0 scatter kernels).
int qnow_copy_blob_to_slot(
    const uint8_t* blob_ptr,
    int num_tensors,
    const uint64_t* base_ptrs,
    const uint64_t* tensor_offsets,
    const uint64_t* tensor_bytes,
    int32_t slot_idx
) {
    if (num_tensors <= 0 || num_tensors > kMaxTensors) return -EINVAL;
    for (int j = 0; j < num_tensors; ++j) {
        void* dst = reinterpret_cast<void*>(
            base_ptrs[j] + static_cast<uint64_t>(slot_idx) * tensor_bytes[j]
        );
        std::memcpy(dst, blob_ptr + tensor_offsets[j], static_cast<size_t>(tensor_bytes[j]));
    }
    return 0;
}

// Fast C++ victim selection for LRFU and LearnedEvictionPolicy (0 NumPy allocs, ~0.3 us).
int qnow_select_victim_learned(
    int num_experts,
    const uint8_t* resident,
    const double* scores,
    const int64_t* last_t,
    const double* p_ctx,  // nullable: if NULL, pure LRFU
    const uint8_t* pinned_mask,
    int64_t clock_val,
    double decay_lambda,
    double w_ctx
) {
    const double w_crf = 1.0 - w_ctx;
    int best_eid = -1;
    double min_keep = std::numeric_limits<double>::infinity();

    for (int eid = 0; eid < num_experts; ++eid) {
        if (!resident[eid] || pinned_mask[eid]) continue;
        const int64_t dt = clock_val - last_t[eid];
        const double crf = (dt <= 0)
            ? scores[eid]
            : scores[eid] * std::exp2(-decay_lambda * static_cast<double>(dt));
        const double keep = (p_ctx != nullptr)
            ? (w_crf * (crf / (1.0 + crf)) + w_ctx * p_ctx[eid])
            : crf;
        if (keep < min_keep) {
            min_keep = keep;
            best_eid = eid;
        }
    }
    return best_eid;
}

}  // extern "C"

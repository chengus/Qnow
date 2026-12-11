#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cerrno>
#include <memory>
#include <vector>

extern "C" int qnow_preadv_batch(void*, int, int, const uint64_t*, const uint64_t*,
                                 uint64_t, int, const int32_t*, const int32_t*);
extern "C" int qnow_select_victim_learned(int, const uint8_t*, const double*,
    const int64_t*, const double*, const uint8_t*, int64_t, double, double);

// One decoder layer, owned by the CPU stream between target evaluations.
struct Route : std::enable_shared_from_this<Route> {
    static constexpr int n = 256;
    uintptr_t pool = 0;
    int fd = -1, error = 0;
    uint64_t bytes = 0;
    std::vector<uint64_t> bases, sizes;
    std::vector<int> slots, free_slots;
    std::vector<double> scores, context;
    std::vector<int64_t> last;
    int64_t clock = 0, hits = 0, misses = 0;
    double decay = 0, weight = 0, seconds = 0;
    int since = 0, interval = 1;

    void touch(int e) {
        ++clock;
        scores[e] = scores[e] * std::exp2(-decay * (clock - last[e])) + 1;
        last[e] = clock;
    }

    int resolve(const uint32_t* ids, int count, const float* prediction, uint32_t* out) {
        std::array<uint8_t, n> pinned{}, resident{};
        std::array<int32_t, n> reads{}, dest{};
        int m = 0;
        for (int e = 0; e < n; ++e) resident[e] = slots[e] >= 0;
        for (int i = 0; i < count; ++i) {
            if (ids[i] >= n) return -EINVAL;
            int e = ids[i];
            if (pinned[e]) continue;
            pinned[e] = 1;
            if (resident[e]) {
                touch(e);
                ++hits;
            } else reads[m++] = e;
        }
        if (m > static_cast<int>(free_slots.size()) && ++since >= interval && prediction) {
            context.assign(prediction, prediction + n);
            since = 0;
        }
        for (int i = 0; i < m; ++i) {
            int e = reads[i];
            if (!free_slots.empty()) {
                slots[e] = free_slots.back();
                free_slots.pop_back();
            } else {
                int v = qnow_select_victim_learned(n, resident.data(), scores.data(),
                    last.data(), context.empty() ? nullptr : context.data(),
                    pinned.data(), clock, decay, weight);
                if (v < 0) return -ENOSPC;
                slots[e] = slots[v];
                slots[v] = -1;
                scores[v] = last[v] = resident[v] = 0;
            }
            resident[e] = 1;
            touch(e);
            dest[i] = slots[e];
        }
        if (m) {
            auto start = std::chrono::steady_clock::now();
            int rc = qnow_preadv_batch(reinterpret_cast<void*>(pool), fd, bases.size(),
                bases.data(), sizes.data(), bytes, m, reads.data(), dest.data());
            seconds += std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            if (rc) return rc;
            misses += m;
        }
        for (int i = 0; i < count; ++i) out[i] = slots[ids[i]];
        return 0;
    }
};

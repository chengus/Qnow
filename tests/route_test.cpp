// Feed one whitespace-separated expert batch per line, one layer at a time.
#include "../qnow/csrc/route.h"
#include <cassert>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <unistd.h>

extern "C" void* qnow_pool_create(int threads);
extern "C" void qnow_pool_destroy(void*);

int main() {
    FILE* file = tmpfile();
    assert(file);
    for (uint32_t e = 0; e < 256; ++e) {
        uint32_t row[] = {e, e + 256};
        assert(fwrite(row, sizeof(row), 1, file) == 1);
    }
    fflush(file);
    Route r;
    r.fd = fileno(file);
    r.pool = uintptr_t(qnow_pool_create(8));
    r.slots.assign(256, -1);
    r.scores.resize(256);
    r.last.resize(256);
    r.weight = 0.6;
    r.decay = 0.01;
    r.interval = r.since = 8;
    uint32_t a[32]{}, b[32]{}, out[256]{};
    r.bases = {uintptr_t(a), uintptr_t(b)};
    r.sizes = {4, 4};
    r.bytes = 8;
    for (int i = 31; i >= 0; --i) r.free_slots.push_back(i);
    float context[256];
    int step = 0;
    for (std::string line; std::getline(std::cin, line); ++step) {
        std::istringstream in(line);
        std::vector<uint32_t> ids;
        for (uint32_t e; in >> e;) ids.push_back(e);
        for (int i = 0; i < 256; ++i) context[i] = ((i + step) % 256) / 256.f;
        assert(r.resolve(ids.data(), ids.size(), r.since >= 7 ? context : nullptr, out) == 0);
        for (size_t i = 0; i < ids.size(); ++i) {
            assert(out[i] < 32 && a[out[i]] == ids[i] && b[out[i]] == ids[i]+256);
            std::cout << out[i] << ' ';
        }
        std::cout << r.hits << ' ' << r.misses << '\n';
    }
    uint32_t bad = 256;
    assert(r.resolve(&bad, 1, nullptr, out) == -EINVAL);
    fclose(file);
    r.fd = -1;
    for (uint32_t i = 0; i < 256; ++i) {
        if (r.slots[i] < 0) {
            assert(r.resolve(&i, 1, context, out) == -EBADF);
            break;
        }
    }
    qnow_pool_destroy(reinterpret_cast<void*>(r.pool));
}

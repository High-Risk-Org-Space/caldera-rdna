// src/core/host_plan.cpp - see include/basalt/core/host_plan.hpp.
#include "basalt/core/host_plan.hpp"

#include "basalt/platform/memory.hpp"

#include <cstring>
#include <mutex>
#include <utility>
#include <vector>

namespace basalt::core {

namespace {
std::mutex g_mu;
std::vector<std::pair<void*, size_t>> g_held;
}  // namespace

bool host_plan(size_t bytes) {
    if (bytes == 0) return true;
    void* p = platform::alloc_aligned(bytes, 4096);
    if (p == nullptr) return false;
    std::memset(p, 0, bytes);
    const std::lock_guard<std::mutex> lk(g_mu);
    try {
        g_held.emplace_back(p, bytes);
    } catch (...) {
        platform::free_aligned(p);   // a throwing emplace must not leak the held block
        return false;
    }
    return true;
}

cudaError_t host_alloc(void** p, size_t bytes, unsigned flags) {
    if (p == nullptr) return cudaErrorInvalidValue;
    *p = nullptr;
    size_t held_bytes = 0;
    {
        const std::lock_guard<std::mutex> lk(g_mu);
        size_t pick = g_held.size();
        for (size_t i = 0; i < g_held.size(); ++i) {
            const size_t b = g_held[i].second;
            if (pick == g_held.size()) { pick = i; continue; }
            const size_t c = g_held[pick].second;
            if ((b >= bytes && (c < bytes || b < c)) || (c < bytes && b > c)) pick = i;
        }
        if (pick < g_held.size()) {
            held_bytes = g_held[pick].second;
            platform::free_aligned(g_held[pick].first);
            g_held.erase(g_held.begin() + (std::ptrdiff_t) pick);
        }
    }
    const cudaError_t e = cudaHostAlloc(p, bytes, flags);
    if (e != cudaSuccess) {
        *p = nullptr;
        // The held block was freed so this allocation could reuse its RAM;
        // when the allocation is refused the plan's reservation is restored,
        // so a later sizing decision still sees the bytes it counted on.
        if (held_bytes != 0) (void) host_plan(held_bytes);
    }
    return e;
}

uint64_t host_plan_bytes() {
    const std::lock_guard<std::mutex> lk(g_mu);
    uint64_t n = 0;
    for (const auto& h : g_held) n = h.second > ~uint64_t(0) - n ? ~uint64_t(0) : n + h.second;
    return n;
}

uint64_t host_plan_release() {
    const std::lock_guard<std::mutex> lk(g_mu);
    uint64_t n = 0;
    for (const auto& h : g_held) {
        platform::free_aligned(h.first);
        n = h.second > ~uint64_t(0) - n ? ~uint64_t(0) : n + h.second;
    }
    g_held.clear();
    return n;
}

}  // namespace basalt::core

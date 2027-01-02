// include/basalt/core/alloc_granule.hpp - the device memory one allocation
// takes, for the dry run's sums.
#pragma once

#include <cstdint>
#include <limits>

namespace basalt::core {

/// Saturating byte arithmetic for dry-run sums over pack-declared sizes: a
/// wrapped sum reads as a small need and the plan then hands out room the
/// card does not have, so overflow pins at the maximum and every comparison
/// against a real room refuses (engine-core 38).
constexpr uint64_t sat_add_bytes(uint64_t a, uint64_t b) {
    return a > std::numeric_limits<uint64_t>::max() - b ? std::numeric_limits<uint64_t>::max() : a + b;
}
constexpr uint64_t sat_mul_bytes(uint64_t a, uint64_t b) {
    return a != 0 && b > std::numeric_limits<uint64_t>::max() / a ? std::numeric_limits<uint64_t>::max() : a * b;
}

namespace detail {
constexpr uint64_t round_up_sat(uint64_t bytes, uint64_t granule) {
    const uint64_t units = bytes / granule + (bytes % granule != 0 ? 1 : 0);
    return sat_mul_bytes(units, granule);
}
}  // namespace detail

/// The device memory a cudaMalloc of `bytes` maps: an allocation past 1 MiB
/// takes whole 2 MiB pages, a smaller one shares pages with others in
/// 512-byte steps (the CUDA driver's allocator: the addresses of the starts'
/// allocations, traced on sm_120 cards). Saturates instead of wrapping.
constexpr uint64_t cuda_malloc_bytes(uint64_t bytes) {
    constexpr uint64_t kPage = 2ull << 20, kSmall = 512;
    return bytes > (1ull << 20) ? detail::round_up_sat(bytes, kPage) : detail::round_up_sat(bytes, kSmall);
}

/// The HIP allocation model: ROCm's allocator granule is not traced here, so
/// this is the CUDA model used as a conservative upper bound for dry-run
/// sums, not a measurement. It can over-count (a plan refused that would
/// have fit); it must not under-count into an out-of-memory load. Replace
/// with traced figures from an allocation sweep on AMD hardware
/// (docs/testing-amd.md) when they exist.
constexpr uint64_t hip_malloc_bytes_upper_bound(uint64_t bytes) { return cuda_malloc_bytes(bytes); }

/// The allocation model for this build's backend, for dry-run sums.
constexpr uint64_t device_malloc_bytes(uint64_t bytes) {
#if defined(BASALT_BACKEND_HIP)
    return hip_malloc_bytes_upper_bound(bytes);
#else
    return cuda_malloc_bytes(bytes);
#endif
}

}  // namespace basalt::core

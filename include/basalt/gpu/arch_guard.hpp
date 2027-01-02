// include/basalt/gpu/arch_guard.hpp - the wave32 / device-index contract, in one place.
//
// Every kernel in this tree assumes a 32-lane warp/wave: full-mask
// __shfl_*_sync(0xffffffffu, ...), lane = tid & 31, warp = tid >> 5, and
// __match_any_sync over 32 lanes (inventory: docs/review/wave32-inventory.md).
// That is true on CUDA and on RDNA wave32 (gfx103x/11xx/115x/12xx as built
// here) and false on CDNA wave64, where the same code would silently compute
// wrong results. So the contract is enforced at three points, never assumed:
//   1. compile time - CMake rejects a HIP arch outside the wave32 list below,
//      and runtime.hpp static-asserts the device wavefront size;
//   2. device acceptance - device_info()/cudaInitDevice() refuse a device
//      whose reported warpSize is not 32, loudly, before any kernel runs;
//   3. these predicates, unit-tested on CPU with injected values (wave64,
//      device 64/-1, mixed-arch devices) in tests/core/arch_guard_test.cpp.
//
// This header is host-only and GPU-header-free so the CPU test can include it.
#pragma once

#include <atomic>
#include <climits>
#include <cstdint>
#include <cstring>

namespace basalt::gpu {

inline constexpr int kWaveSize = 32;
inline constexpr int kMaxCachedDevices = 64;

/// The one wave-size question every acceptance path asks. 64 (CDNA) and any
/// other value are refused; there is no degraded wave64 mode.
inline constexpr bool wave_size_supported(int warp_size) { return warp_size == kWaveSize; }

/// Whether a HIP target name is a wave32 RDNA arch this build supports.
/// Exact list (the CMakePresets arches); a new arch is added here only after
/// its wave size and WMMA paths are audited, so an unknown/wave64 target
/// fails at configure time instead of producing silent wrong results.
inline constexpr bool hip_arch_wave32(const char* arch) {
    if (arch == nullptr) return false;
    // Strip an optional ":xnack+"/":sramecc+" feature suffix.
    char base[16]{};
    size_t n = 0;
    for (; arch[n] != '\0' && arch[n] != ':' && n < sizeof(base) - 1; ++n) base[n] = arch[n];
    if (arch[n] != '\0' && arch[n] != ':') return false;
    base[n] = '\0';
    constexpr const char* kWave32[] = {"gfx1030", "gfx1031", "gfx1032", "gfx1100", "gfx1101", "gfx1102",
                                       "gfx1103", "gfx1150", "gfx1151", "gfx1200", "gfx1201"};
    for (const char* a : kWave32)
        if (std::strcmp(base, a) == 0) return true;
    return false;
}

/// Whether `dev` may index a fixed [kMaxCachedDevices] per-device cache.
/// Out-of-range devices are not an error: callers fall back to querying /
/// setting the attribute on every call, uncached.
inline constexpr bool device_index_cacheable(int dev) { return dev >= 0 && dev < kMaxCachedDevices; }

/// Per-device integer cache for architecture dispatch (is-gfx11/gfx12/WMMA).
/// Keyed by device, so a mixed gfx11+gfx12 pair dispatches each card by its
/// own arch; the previous process-wide single cache let the first card
/// queried decide for every card (kernels-b F01). Atomic, so concurrent
/// first calls from two threads are not a data race. A device outside
/// [0, kMaxCachedDevices) is computed fresh on every call, never indexed.
class PerDeviceIntCache {
public:
    template <class Compute>
    int get(int dev, Compute&& compute) {
        if (!device_index_cacheable(dev)) return compute(dev);
        int v = values_[dev].load(std::memory_order_acquire);
        if (v != kUnknown) return v;
        v = compute(dev);
        values_[dev].store(v, std::memory_order_release);
        return v;
    }

private:
    static constexpr int kUnknown = INT_MIN;
    std::atomic<int> values_[kMaxCachedDevices] = {};
    // std::atomic value-initializes to 0, not kUnknown; seed on first use is
    // not possible without a constructor, so the constructor does it.
public:
    PerDeviceIntCache() {
        for (auto& v : values_) v.store(kUnknown, std::memory_order_relaxed);
    }
};

/// expert_plan entry contract (kernels-a F5): an id is usable only inside
/// [0, n_expert), and the plan shape needs k >= 1 (tok = i / k) and a
/// positive expert count. Out-of-range ids are dropped (-1), never indexed.
inline constexpr bool expert_id_ok(int32_t x, int n_expert) {
    return n_expert > 0 && static_cast<uint32_t>(x) < static_cast<uint32_t>(n_expert);
}
inline constexpr bool expert_plan_shape_ok(int k, int n_expert) { return k >= 1 && n_expert >= 1; }

/// The cuBLAS math modes the HIP shim honours: only the default (0). A
/// TF32/tensor-op request returns not-supported instead of success while
/// changing nothing (engine-core 35).
inline constexpr bool cublas_math_mode_supported(int mode) { return mode == 0; }

/// NVDEC is a CUDA-only path: on HIP there is no CUDA context to hand
/// FFmpeg, so video decode must stay on the CPU with a stated reason
/// (engine-misc F-VIS-1), never receive a fabricated context pointer.
inline constexpr bool nvdec_allowed_on_backend(bool is_hip) { return !is_hip; }

}  // namespace basalt::gpu

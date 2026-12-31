// tests/core/arch_guard_test.cpp - falsifiers for phase 4 theme 2
// (wave32/HIP arch divergence, docs/review/HIGHS-LEDGER.md): injected
// wave64/arch/device values must be refused or handled uncached, while the
// legitimate wave32 / mixed gfx11+gfx12 paths stay unchanged. CPU only.
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/gpu/arch_guard.hpp"

#include <cstdio>
#include <vector>

namespace {
int g_fail = 0;
void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}
}  // namespace

int main() {
    using namespace basalt::gpu;

    // Wave size: 32 accepted, 64 (CDNA) and anything else refused.
    check(wave_size_supported(32), "wave32 accepted");
    check(!wave_size_supported(64), "wave64 refused");
    check(!wave_size_supported(0), "warpSize 0 refused");
    check(!wave_size_supported(-32), "negative warpSize refused");

    // HIP arch list: presets accepted (incl. feature suffix), wave64/unknown refused.
    for (const char* a : {"gfx1030", "gfx1031", "gfx1032", "gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150",
                          "gfx1151", "gfx1200", "gfx1201", "gfx1200:xnack-", "gfx1101:sramecc+"})
        check(hip_arch_wave32(a), a);
    for (const char* a : {"gfx900", "gfx906", "gfx908", "gfx90a", "gfx940", "gfx942", "gfx950", "gfx1010",
                          "gfx1202", "gfx11", "gfx120", "", "sm_120"})
        check(!hip_arch_wave32(a), a);
    check(!hip_arch_wave32(nullptr), "null arch refused");

    // Device-index cacheability: [0,64) only.
    check(device_index_cacheable(0) && device_index_cacheable(63), "dev 0/63 cacheable");
    check(!device_index_cacheable(64) && !device_index_cacheable(-1) && !device_index_cacheable(1000),
          "dev 64/-1/1000 not cacheable");

    // Per-device dispatch (kernels-b F01): mixed gfx11 (dev 0) + gfx12 (dev 1)
    // each keep their own answer regardless of query order; a process-wide
    // cache would return the first card's arch for both.
    {
        PerDeviceIntCache cache;
        int computes = 0;
        const auto arch_of = [&](int dev) {
            ++computes;
            return dev == 0 ? 11 : 12;
        };
        check(cache.get(1, arch_of) == 12, "gfx12 card first");
        check(cache.get(0, arch_of) == 11, "gfx11 card still gfx11 after gfx12 query");
        check(cache.get(1, arch_of) == 12 && cache.get(0, arch_of) == 11, "cached per device");
        check(computes == 2, "one compute per device");
        // Out-of-range devices: computed fresh, never indexed (F02).
        check(cache.get(64, arch_of) == 12, "dev 64 uncached fallback");
        check(cache.get(-1, arch_of) == 12, "dev -1 uncached fallback");
        check(computes == 4, "out-of-range recomputes every call");
    }

    // expert_plan contract (kernels-a F5).
    check(expert_id_ok(0, 128) && expert_id_ok(127, 128), "expert id in range");
    check(!expert_id_ok(128, 128) && !expert_id_ok(-1, 128) && !expert_id_ok(0, 0), "expert id out of range");
    // kernels-b F04: the shared-memory histogram shapes - id == n_expert and id == 512 (the
    // moe_ffn cnt/cur array size) are dropped by sort_count/sort_scatter/group, never indexed.
    check(!expert_id_ok(512, 512) && !expert_id_ok(512, 128) && expert_id_ok(511, 512),
          "expert id at/past the shared histogram bound refused");
    check(expert_plan_shape_ok(8, 128), "plan shape ok");
    check(!expert_plan_shape_ok(0, 128) && !expert_plan_shape_ok(-1, 128) && !expert_plan_shape_ok(8, 0),
          "k==0 / n_expert==0 refused");

    // NVDEC is CUDA-only (F-VIS-1).
    check(nvdec_allowed_on_backend(false), "NVDEC allowed on CUDA");
    check(!nvdec_allowed_on_backend(true), "NVDEC refused on HIP");

    // memcpy_batch_async shape contract (engine-core 11): mismatched lists
    // queue nothing and return false; empty is a successful no-op. Neither
    // touches the GPU, so this runs CPU-only. The HIP per-copy queueing and
    // peer_copy_verified need a real card (docs/testing-amd.md).
    {
        std::vector<void*> dsts{nullptr};
        std::vector<const void*> srcs;
        std::vector<size_t> lens{16};
        check(!basalt::core::memcpy_batch_async(dsts, srcs, lens, nullptr), "mismatched batch refused");
        check(basalt::core::memcpy_batch_async({}, {}, {}, nullptr), "empty batch is a no-op success");
    }

    if (g_fail == 0) std::printf("arch_guard_test: all checks passed\n");
    return g_fail == 0 ? 0 : 1;
}

// tests/kernels/cpu/kernels_highs_test.cpp - phase 5 group 3, the kernels theme-6 highs
// (docs/review/batch4/kernels-a-findings.md F1/F4/F6), each crafted case beside its
// legitimate counterpart. CPU only; the FP8 kernel itself is CUDA PTX, so F1 is proven
// here at the pipeline-arithmetic level it shares with the kernel, and on hardware by
// fp8_a8_gemm_test's small-K calls (docs/testing-amd.md).
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/fp8_prefetch.hpp"

#include <cstdio>
#include <string>

namespace cpu = basalt::kernels::cpu;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-88s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

// ---- F1: the cp.async prefetch never stages a tile past K, and the wait allowance
// never lets a tile compute before its group completed.
void fp8_prefetch() {
    using basalt::kernels::fp8_cpasync_prefetch_stages;
    using basalt::kernels::fp8_cpasync_wait_allowance;
    bool ok = true;
    for (int stages = 2; stages <= 8; ++stages) {
        for (int tiles = 0; tiles <= 24; ++tiles) {
            const int prefetch = fp8_cpasync_prefetch_stages(stages, tiles);
            ok = ok && prefetch >= 0 && prefetch <= stages && prefetch <= tiles;
            // Simulate the kernel: prefetch groups, then per tile wait, compute, refill.
            int issued = prefetch;
            for (int k = 0; k < tiles; ++k) {
                const int allowance = fp8_cpasync_wait_allowance(stages, tiles, k);
                // After wait_group allowance, at least issued-allowance groups are
                // complete; tile k's group is number k, so it must be among them.
                ok = ok && allowance >= 0 && allowance < stages && issued - allowance > k;
                // No stage is refilled while its previous tile is still the one
                // computing: the refill target tile k+stages reuses stage k%stages.
                if (k + stages < tiles) ++issued;
            }
            ok = ok && issued == tiles;   // every tile staged exactly once, none past K
        }
    }
    check(ok, "F1: prefetch/wait arithmetic exact for stages 2..8 x tiles 0..24");
    check(fp8_cpasync_prefetch_stages(2, 1) == 1 && fp8_cpasync_wait_allowance(2, 1, 0) == 0,
          "F1: K = one block, stages = 2 prefetches one tile and waits for it");
    check(fp8_cpasync_prefetch_stages(3, 64) == 3 && fp8_cpasync_wait_allowance(3, 64, 0) == 2 &&
              fp8_cpasync_wait_allowance(3, 64, 63) == 0,
          "F1: a deep K keeps the full pipeline and drains it at the tail");
}

// ---- F4: the expert-layout header cannot move after, duplicate, or overflow.
bool load(const std::string& text, int64_t layers, int64_t experts, std::string& err) {
    err.clear();
    try {
        return cpu::expert_layout_load_text(text, layers, experts, err, 2560, 640);
    } catch (...) {
        err = "threw instead of returning an error";
        return false;
    }
}

void expert_layout_headers() {
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(12, 7, 2560, 640, f, err)) {
        check(false, "F4: native format for the fixture: " + err);
        return;
    }
    const std::string blob = std::to_string(f.bytes);
    const std::string header = "# experts v5: layer gu_type d_type offset blob_bytes (n_expert 2, total " +
                               std::to_string(4 * f.bytes) + ")\n";
    const std::string layer0 = "0 12 7 0 " + blob + "\n";
    const std::string layer1 = "1 12 7 " + std::to_string(2 * f.bytes) + " " + blob + "\n";
    const std::string good = header + layer0 + layer1;
    check(load(good, 2, 512, err) && cpu::expert_layout().n_expert == 2,
          "F4: the legitimate layout loads, header n_expert wins");
    check(load(good + "# a trailing note\n", 2, 512, err), "F4: a plain comment after data still loads");
    check(!load(good + "# experts v5: x (n_expert 1, total 0)\n", 2, 512, err),
          "F4: a header after the data lines is refused");
    check(!load(header + layer0 + "# note (n_expert 1)\n" + layer1, 2, 512, err),
          "F4: n_expert shrinking between data lines is refused");
    check(!load(header + header + layer0 + layer1, 2, 512, err), "F4: a duplicate header is refused");
    check(!load("# experts v5: x\n# experts v5: y (n_expert 2)\n" + layer0 + layer1, 2, 512, err),
          "F4: a duplicate version header is refused");
    check(!load("# experts v5: x (n_expert 2, n_expert 1)\n" + layer0 + layer1, 2, 512, err),
          "F4: n_expert twice on one line is refused");
    for (const char* bad : {"# experts v99999999999999999999: x (n_expert 2)\n",
                            "# experts v0: x (n_expert 2)\n", "# experts v-1: x (n_expert 2)\n",
                            "# experts v5x: x (n_expert 2)\n",
                            "# experts v5: x (n_expert 99999999999999999999)\n",
                            "# experts v5: x (n_expert 0)\n", "# experts v5: x (n_expert -2)\n",
                            "# experts v5: x (n_expert 2x)\n", "# experts v5: x (n_expert 65537)\n"}) {
        check(!load(std::string(bad) + layer0 + layer1, 2, 512, err),
              std::string("F4: refused header ") + bad);
    }
    check(!load(good, 4097, 2, err) && !load(good, 1000000000000LL, 2, err) && !load(good, 2, 65537, err) &&
              err.find("threw") == std::string::npos,
          "F4: over-cap layer/expert counts return an error, never throw");

    // The exact F4 shape: v8 per-expert lines validated against n_expert 3, then a
    // header shrinking it to 1, which used to index the per-expert vectors OOB.
    std::string v8 = "# experts v8: layer gu_type d_type offset max_blob_bytes up_type (n_expert 3, total " +
                     std::to_string(3 * f.bytes) + ")\n0 12 7 0 " + blob + " 12\n";
    for (int e = 0; e < 3; ++e) v8 += "e 0 " + std::to_string(e) + " 12 7 12 " + blob + "\n";
    check(load(v8, 1, 3, err) && cpu::expert_layout().has_per_expert(0),
          "F4: the legitimate v8 per-expert layout loads");
    check(!load(v8 + "# experts v8: x (n_expert 1, total 0)\n", 1, 3, err),
          "F4: n_expert shrinking after per-expert lines is refused");
}

// ---- F6: one ISA selector gates every dispatch; no fall-through to an absent ISA.
void isa_dispatch() {
    using cpu::CpuKernelIsa;
    bool ok = true;
    for (int bits = 0; bits < 16; ++bits) {
        const bool arm = bits & 1, neon = bits & 2, avx512 = bits & 4, avx2 = bits & 8;
        const CpuKernelIsa want = arm ? (neon ? CpuKernelIsa::neon : CpuKernelIsa::none)
                                  : avx512 ? CpuKernelIsa::avx512
                                  : avx2   ? CpuKernelIsa::avx2
                                           : CpuKernelIsa::none;
        ok = ok && cpu::cpu_kernel_isa_for(arm, neon, avx512, avx2) == want;
    }
    check(ok, "F6: the selector picks neon/avx512/avx2/none exactly, all 16 combinations");
    const CpuKernelIsa isa = cpu::cpu_kernel_isa();
    check((isa == CpuKernelIsa::none) == !cpu::cpu_kernels_ok(),
          "F6: this CPU's selector agrees with cpu_kernels_ok");
    check(!cpu::cpu_avx512_ok() || cpu::cpu_avx2_ok(),
          "F6: AVX-512 ok implies AVX2 ok (FMA/F16C/AVX2 are in the AVX-512 probe)");
    // The ggml traits table is the dispatch that can report unsupported: it must be
    // present exactly when the selector found an ISA (for a type that has a dot).
    const bool traits = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0) != nullptr;
    check(traits == (isa != CpuKernelIsa::none), "F6: ggml traits present exactly when an ISA was selected");
    // cpu_features().usable() must include FMA/AVX/OS vector state, not CPUID bits alone.
    cpu::CpuFeatures feat;
    feat.avx512f = feat.avx512bw = feat.avx512vl = feat.avx512_vnni = feat.avx512_vbmi = true;
    check(!feat.usable(), "F6: AVX-512 CPUID bits alone are not usable");
    feat.fma = feat.avx = true;
    check(!feat.usable(), "F6: without OS vector state it is still not usable");
    feat.os_vector_state = true;
    check(feat.usable() && std::string(feat.reason()) == "ok", "F6: with FMA/AVX/OS state it is usable");
    const cpu::CpuFeatures host = cpu::cpu_features();
    check(!host.usable() || (host.fma && host.avx && host.os_vector_state),
          "F6: this CPU's features never claim usable without FMA/AVX/OS state");
}
}  // namespace

int main() {
    std::printf("kernels_highs_test\n");
    fp8_prefetch();
    expert_layout_headers();
    isa_dispatch();
    std::printf(g_fail ? "kernels_highs_test: %d FAILED\n" : "kernels_highs_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}

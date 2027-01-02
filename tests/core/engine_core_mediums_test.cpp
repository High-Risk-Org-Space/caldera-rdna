// tests/core/engine_core_mediums_test.cpp - falsifiers for phase-6 lane L06
// (engine-core 33-45): each crafted input the finding named, plus the
// legitimate input beside it. CPU only; no GPU is touched. HIP/Windows
// runtime paths are compile/skip in CI and proven on hardware with
// docs/testing-amd.md, never claimed here.
#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/conversation_store.hpp"
#include "basalt/core/cuda_cc.hpp"
#include "basalt/gpu/arch_guard.hpp"
#include "basalt/gpu/directed_rounding.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;
static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s: %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

static std::string scratch_dir(const char* tag) {
    // Under the working directory, not temp_dir(): the store refuses to
    // write when the volume has under 4 GiB free, and /tmp is a small
    // tmpfs on some machines.
    const std::string d = (fs::current_path() / ("basalt-engine-core-mediums-" + std::string(tag) + "-" +
                                                 std::to_string(basalt::platform::process_id())))
                              .string();
    std::error_code ec;
    fs::remove_all(d, ec);
    fs::create_directories(d);
    return d;
}

// 33: directed rounding rounds outward, checked against the host FPU's
// own directed modes over random bit patterns (subnormals and overflow
// included), not just the cases that happen to be exact.
static void directed_cases() {
    using namespace basalt::gpu::directed;
    check(fadd_ru(1.0f, 0x1p-25f) == next_up(1.0f), "33: fadd_ru steps up past an inexact sum");
    check(fadd_ru(1.0f, -0x1p-25f) == 1.0f, "33: fadd_ru keeps an exact-side sum");
    check(fsub_rd(1.0f, 0x1p-25f) == next_down(1.0f), "33: fsub_rd steps down");
    check(fadd_ru(1e30f, 1e-30f) == next_up(1e30f), "33: tiny residual beside a huge addend still rounds up");
    check(dsqrt_ru(4.0) == 2.0 && dsqrt_ru(2.0) >= std::sqrt(2.0), "33: dsqrt_ru exact and inexact");
    check(double2float_ru(-1e300) == -std::numeric_limits<float>::max(), "33: double2float_ru negative overflow");
    std::mt19937_64 rng(42);
    bool ok = true;
    for (int i = 0; i < 100000 && ok; ++i) {
        auto rf = [&] {
            const uint32_t u = (uint32_t) rng();
            float x;
            std::memcpy(&x, &u, 4);
            return std::isfinite(x) ? x : 1.0f;
        };
        const float a = rf(), b = rf(), c = rf();
        std::fesetround(FE_UPWARD);
        volatile float ref_add = a + b;
        volatile float ref_fma = std::fma(a, b, c);
        std::fesetround(FE_DOWNWARD);
        volatile float ref_sub = a - b;
        std::fesetround(FE_TONEAREST);
        ok = fadd_ru(a, b) == ref_add && fsub_rd(a, b) == ref_sub && fmaf_ru(a, b, c) == ref_fma;
    }
    check(ok, "33: float directed ops match fesetround over random patterns");
    ok = true;
    for (int i = 0; i < 100000 && ok; ++i) {
        auto rd = [&] {
            const uint64_t u = rng();
            double x;
            std::memcpy(&x, &u, 8);
            return std::isfinite(x) ? x : 1.0;
        };
        const double a = rd(), b = rd();
        std::fesetround(FE_UPWARD);
        volatile double ref_add = a + b;
        volatile double ref_mul = a * b;
        volatile double ref_sqrt = a >= 0 ? std::sqrt(a) : 0;
        volatile float ref_cvt = (float) a;
        std::fesetround(FE_TONEAREST);
        ok = dadd_ru(a, b) == ref_add && dmul_ru(a, b) == ref_mul && double2float_ru(a) == ref_cvt &&
             (a < 0 || dsqrt_ru(a) == ref_sqrt);
    }
    check(ok, "33: double directed ops match fesetround over random patterns");
}

// 35: only the default cuBLAS math mode is honoured.
static void cublas_cases() {
    check(basalt::gpu::cublas_math_mode_supported(0), "35: default math mode supported");
    check(!basalt::gpu::cublas_math_mode_supported(1), "35: TF32 math mode refused, not silently ignored");
    check(!basalt::gpu::cublas_math_mode_supported(-1), "35: negative math mode refused");
}

// 37: exact-arch acceptance against an injected compiled list.
static void arch_cases() {
    using namespace basalt::core;
    check(!hip_arch_in_list("gfx1200", "gfx1201;gfx1101"), "37: gfx1200 refused by a gfx1201 build");
    check(hip_arch_in_list("gfx1201", "gfx1201;gfx1101"), "37: gfx1201 accepted by its build");
    check(hip_arch_in_list("gfx1101:sramecc+", "gfx1201,gfx1101"), "37: feature suffix stripped, comma list parsed");
    check(!hip_arch_in_list("gfx1100", "gfx1201;gfx1101"), "37: gfx1100 refused by a gfx1101 build");
    check(!hip_arch_in_list(nullptr, "gfx1201") && !hip_arch_in_list("gfx1201", nullptr), "37: null arch/list refused");
    check(hip_family_in_list(12, 0, "gfx1201;gfx1101"), "37: 12.0 family covered by gfx1201");
    check(hip_family_in_list(11, 0, "gfx1201;gfx1101"), "37: 11.0 family covered by gfx1101");
    check(!hip_family_in_list(11, 5, "gfx1201;gfx1101"), "37: 11.5 family not covered");
    check(!hip_family_in_list(10, 3, "gfx1201;gfx1101"), "37: RDNA2 family not covered by an RDNA3/4 build");
    int ma = 0, mi = 0;
    check(hip_arch_family("gfx1151", ma, mi) && ma == 11 && mi == 5, "37: gfx1151 family is 11.5");
    check(!hip_arch_family("sm_120", ma, mi), "37: non-gfx name has no family");
}

// 38: allocator model saturates and is backend-parameterized.
static void granule_cases() {
    using namespace basalt::core;
    check(cuda_malloc_bytes(16) == 512, "38: small allocation rounds to 512");
    check(cuda_malloc_bytes(1ull << 20) == (1ull << 20), "38: 1 MiB boundary");
    check(cuda_malloc_bytes((1ull << 20) + 1) == (2ull << 20), "38: past 1 MiB takes a 2 MiB page");
    check(cuda_malloc_bytes(UINT64_MAX) == UINT64_MAX, "38: huge allocation saturates, never wraps small");
    check(sat_mul_bytes(UINT64_MAX, 2) == UINT64_MAX, "38: doubled pack size saturates");
    check(hip_malloc_bytes_upper_bound(16) >= 16, "38: HIP model is an upper bound, named as one");
    check(device_malloc_bytes(16) == 512, "38: device model for this backend");
}

static basalt::core::SavedConversation small_image() {
    using namespace basalt::core;
    SavedConversation s;
    s.geometry.fill(1);
    s.layer_hi = 1;
    s.live.ids = {10, 11, 12, 13, 14, 15, 16, 17};
    s.live.state_a.assign(4096, 0x5a);
    ConversationCheckpoint root;
    root.source = ConversationCheckpoint::kRoot;
    root.ids = {10, 11, 12, 13};
    root.state_a.assign(2048, 0x33);
    s.checkpoints.push_back(root);
    return s;
}

static size_t count_state_parts(const std::string& dir) {
    std::vector<basalt::platform::DirFile> files;
    size_t n = 0;
    if (basalt::platform::list_files(dir, files))
        for (const auto& f : files)
            if (f.name.size() == 38 && f.name[17] == 's') ++n;   // <identity>-s<key>.bcs
    return n;
}

// 39/40: full-file identity, filename/header binding, cross-process GC.
static void conversation_cases() {
    using namespace basalt::core;
    const std::string dir = scratch_dir("conv");
    // Two files that differ only outside the old identity's 16 samples.
    const size_t bytes = 4u << 20;
    std::vector<char> data(bytes, 0x41);
    const std::string pa = dir + "/model-a.bin", pb = dir + "/model-b.bin";
    { std::ofstream(pa, std::ios::binary).write(data.data(), (std::streamsize) data.size()); }
    data[200 * 1024] = 0x42;
    { std::ofstream(pb, std::ios::binary).write(data.data(), (std::streamsize) data.size()); }
    check(conversation_store_hash_file(pa, 7) == conversation_store_hash_file(pa, 7),
          "39: same file, same identity");
    check(conversation_store_hash_file(pa, 7) != conversation_store_hash_file(pb, 7),
          "39: a byte outside the old samples changes the identity");

    const std::string store_dir = dir + "/store";
    const uint64_t identity = conversation_store_hash_file(pa, 7);
    std::string err;
    {
        ConversationStore a;
        check(a.open(store_dir, identity, 64ull << 20, err), "39/40: store A opens");
        check(a.put(small_image(), 64ull << 20), "39/40: store A queues a conversation");
        a.flush();
        check(a.stats().files == 1, "39/40: conversation written");
        check(count_state_parts(store_dir) == 1, "39/40: root state part written");

        // A second store (another process's view) with a tiny budget evicts
        // the conversation, but the young part file must survive its GC:
        // A may still be publishing/reading it.
        ConversationStore b;
        check(b.open(store_dir, identity, 1, err), "40: store B opens the same directory");
        check(count_state_parts(store_dir) == 1, "40: young part survives another store's eviction GC");
    }
    // Renamed conversation file: filename/header binding refuses it.
    {
        ConversationStore f;
        check(f.open(store_dir, identity, 64ull << 20, err), "39: store F opens");
        check(f.put(small_image(), 64ull << 20), "39: store F rewrites the conversation");
        f.flush();
    }
    {
        std::vector<basalt::platform::DirFile> files;
        basalt::platform::list_files(store_dir, files);
        std::string conv;
        for (const auto& f : files)
            if (f.name.size() == 37 && f.name.compare(f.name.size() - 4, 4, ".bcs") == 0)
                conv = f.name;
        check(!conv.empty(), "39: conversation file present to rename");
        if (!conv.empty()) {
            std::string renamed = conv;
            renamed[renamed.size() - 5] = renamed[renamed.size() - 5] == '0' ? '1' : '0';
            std::error_code ec;
            fs::rename(store_dir + "/" + conv, store_dir + "/" + renamed, ec);
            ConversationStore c;
            check(c.open(store_dir, identity, 64ull << 20, err), "39: store C opens");
            const int32_t prompt[] = {10, 11, 12, 13, 14};
            check(c.best(prompt, 5, {}, true).tokens == 0,
                  "39: renamed conversation is not indexed (filename/header binding)");
        }
    }
    // An old orphan part is collected; a young one is not.
    {
        char orphan_name[64];
        std::snprintf(orphan_name, sizeof orphan_name, "%016llx-s0123456789abcdef.bcs",
                      (unsigned long long) identity);
        const std::string orphan = store_dir + "/" + orphan_name;
        { std::ofstream(orphan, std::ios::binary) << "orphan"; }
        ConversationStore d;
        check(d.open(store_dir, identity, 64ull << 20, err), "40: store D opens");
        check(fs::exists(orphan), "40: young orphan part kept");
    }
    {
        char orphan_name[64];
        std::snprintf(orphan_name, sizeof orphan_name, "%016llx-s0123456789abcdef.bcs",
                      (unsigned long long) identity);
        const std::string orphan = store_dir + "/" + orphan_name;
        std::error_code ec;
        fs::last_write_time(orphan, fs::file_time_type::clock::now() - std::chrono::hours(2), ec);
        ConversationStore e;
        check(e.open(store_dir, identity, 64ull << 20, err), "40: store E opens");
        check(!fs::exists(orphan), "40: old orphan part collected");
    }
}

int main() {
    directed_cases();
    cublas_cases();
    arch_cases();
    granule_cases();
    conversation_cases();
    std::printf(failures ? "engine_core_mediums_test: %d FAILURES\n" : "engine_core_mediums_test: ok\n", failures);
    return failures ? 1 : 0;
}

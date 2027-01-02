// tests/core/engine_core_mediums_test.cpp - falsifiers for phase-6 lanes
// L06 (engine-core 33-45) and L07 (46-58): each crafted input the finding named, plus the
// legitimate input beside it. CPU only; no GPU is touched. HIP/Windows
// runtime paths are compile/skip in CI and proven on hardware with
// docs/testing-amd.md, never claimed here.
#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/draft_cum.hpp"
#include "basalt/core/expert_map.hpp"
#include "basalt/core/expert_source.hpp"
#include "basalt/core/file_reads.hpp"
#include "basalt/core/host_plan.hpp"
#include "basalt/core/kv_floor.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/core/trace_ring.hpp"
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
static void blas_cases() {
    check(basalt::gpu::math_mode_supported(0), "35: default math mode supported");
    check(!basalt::gpu::math_mode_supported(1), "35: TF32 math mode refused, not silently ignored");
    check(!basalt::gpu::math_mode_supported(-1), "35: negative math mode refused");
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

// ---- L07 (engine-core 46-58) ----

static size_t g_fake_locked = 0, g_fake_unlocked = 0;
static size_t fake_range_lock(const void*, size_t bytes) { g_fake_locked += bytes; return bytes; }
static void fake_range_unlock(const void*, size_t bytes) { g_fake_unlocked += bytes; }

static void l07_cases() {
    using namespace basalt::core;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    // 46: KV floor arithmetic saturates, never wraps to a small admission.
    {
        const auto bytes = [](int64_t p) { return (uint64_t) p * 10; };
        check(kv_floor_size(kKvFloorFull, INT32_MAX, INT64_MAX / 2, bytes) == ~uint64_t(0),
              "46: full floor of a crafted geometry saturates");
        check(kv_floor_size(-7, 4, 100, bytes) == 0, "46: a negative floor that is not full holds nothing");
        check(kv_floor_size(100, 2, 50, bytes) == 1000, "46: an ordinary floor still sizes exactly");
        check(kv_pages(~uint64_t(0) - 10, 4096) == ~uint64_t(0) / 4096 * 4096, "46: kv_pages saturates");
        KvFloorPlan plan;
        plan.slots = INT32_MAX;
        plan.context = INT64_MAX / 2;
        plan.conv = [](int64_t p) { return (uint64_t) p; };
        check(plan.fit(1000) == 1000, "46: fit over a crafted geometry does not overflow its bound");
        KvFloorPlan swap;
        swap.slots = 1;
        swap.context = 10;
        int calls = 0;
        swap.conv = [&calls](int64_t) { return (uint64_t) (++calls == 1 ? 10 : 1000); };
        swap.first = [](int64_t) { return uint64_t(7); };
        check(swap.bytes(10) == 7, "46: first-conversation swap saturates instead of underflowing");
    }
    // 47: draft helpers guard NaN/negative/zero-cost inputs.
    {
        check(draft_cum_acc(DraftCumTable::Mtp, (float) nan) == draft_cum_acc(DraftCumTable::Mtp, 0.0f),
              "47: NaN probability takes the lowest acceptance bin");
        const float probs[2] = {0.99f, 0.99f};
        check(!draft_keep(DraftCumTable::Mtp, nullptr, 0, 0.1f) && !draft_keep(DraftCumTable::Mtp, probs, -1, 0.1f),
              "47: draft_keep refuses null/negative");
        check(draft_keep(DraftCumTable::Mtp, probs, 1, 0.1f), "47: draft_keep still keeps a strong pair");
        const float c0 = draft_rule_chance(0.0f, 0.5f), c1 = draft_rule_chance(1.0f, (float) nan);
        check(c0 > 0.0f && c0 < 1.0f && c1 > 0.0f && c1 < 1.0f, "47: log-odds chance stays finite at hist 0/1 and NaN p");
        DraftRule r;
        r.hist[0] = 0.9f;
        check(!draft_rule_keep(probs, 0, r), "47: zero costs keep no draft");
        r.cost[1] = 1.0f;
        r.cost[2] = 1.1f;
        check(draft_rule_keep(probs, 0, r) && !draft_rule_keep(probs, -1, r), "47: measured costs still keep, negative j refuses");
        DraftRuleAdapt adapt;
        adapt.observe(-5, -1);
        adapt.observe_ms(1, std::numeric_limits<double>::infinity());
        check(std::isfinite(adapt.cost(2)) && adapt.cost(2) > 0.0, "47: adapt state survives negative/inf observations");
        DraftRule zero;
        check(DraftRuleAdapt::window(zero, probs, 2, 4) == 1 && DraftRuleAdapt::skip_drafts(zero, 4),
              "47: zero-cost window/skip fall back conservatively");
        DraftCumAdapt cum(DraftCumTable::Mtp);
        const float before = cum.th();
        cum.observe_expected(nan, 5);
        cum.observe(nullptr, 3, 3);
        check(cum.th() == before, "47: NaN expectation does not adapt the threshold");
    }
    // 48: weight map zero-byte parts and tally bounds.
    {
        std::vector<uint8_t> homes;
        std::vector<uint32_t> routed;
        weight_map_build({1000, 0, 0}, {2, 3, 3}, homes, routed);
        check(homes.size() == 576 && homes.front() == 2 && homes.back() == 2,
              "48: zero-byte trailing parts neither stall nor claim cells");
        weight_map_build({0, 0}, {1, 1}, homes, routed);
        check(homes.empty(), "48: an all-zero weight map has no cells");
        check(expert_map_begin(INT64_MAX, 576) == INT64_MAX && expert_map_begin(100, -1) == 0,
              "48: cell begin clamps instead of overflowing");
        const uint64_t look[4] = {0, 0, 0, ~uint64_t(0)}, held[4] = {0, 0, 0, 0};
        check(expert_map_home(look, held) == 3, "48: home quarter test does not overflow");
        ExpertMapTally tally;
        tally.open(2, 3);
        tally.note(-1, 0);
        tally.note(0, 99);
        tally.note(1, 2);
        std::vector<uint32_t> counts;
        tally.take(counts);
        check(counts.size() == 6 && counts[5] == 1, "48: tally note is bounds-checked");
    }
    // 49: FileReads reopen/start lifecycle.
    {
        const std::string dir = scratch_dir("filereads");
        const std::string path = dir + "/pack.bin";
        {
            std::ofstream out(path, std::ios::binary);
            for (int i = 0; i < 8192; ++i) out.put((char) (i % 251));
        }
        const int fd = basalt::platform::open_fd_utf8(path);
        check(fd >= 0, "49: pack opens");
        FileReads reads;
        std::string err;
        check(reads.open(path, fd, err), "49: reader opens");
        check(!reads.open(path, fd, err), "49: reopening a live reader is refused, not terminate");
        std::vector<uint8_t> a(4096, 0), b(4096, 0);
        reads.start({{0, 4096, a.data()}});
        reads.start({{4096, 4096, b.data()}});   // waits for the first batch instead of overwriting it
        check(reads.wait(err), "49: back-to-back batches both land");
        check(a[100] == (uint8_t) (100 % 251) && b[100] == (uint8_t) (4196 % 251), "49: batch contents are their own");
        reads.start({{0, 16, nullptr}});
        check(!reads.wait(err), "49: a null destination fails the batch");
        basalt::platform::close_fd(fd);
    }
    // 50: host_alloc restores the held reservation when refused.
    {
        host_plan_release();
        check(host_plan(1u << 20) && host_plan_bytes() == (1u << 20), "50: hold is counted");
        void* p = (void*) 1;
        const cudaError_t e = host_alloc(&p, size_t(1) << 62, 0);
        check(e != cudaSuccess && p == nullptr, "50: an absurd pinned allocation is refused");
        (void) cudaGetLastError();
        check(host_plan_bytes() == (1u << 20), "50: the held reservation is restored after the refusal");
        check(host_alloc(nullptr, 16, 0) == cudaErrorInvalidValue, "50: null out-pointer refused");
        (void) cudaGetLastError();
        host_plan_release();
    }
    // 51: trace rings enable once; a second enable replaces nothing.
    {
        using namespace basalt::core::trace;
        disable_rings();
        enable_rings(16);
        bind_lane(0);
        push_event(1, 100, 100, 0, 42);
        Ring* const first = lane_ring(0);
        enable_rings(16);
        check(lane_ring(0) == first, "51: re-enable keeps the live ring");
        Event out[4];
        check(first != nullptr && first->drain(out, 4) == 1 && out[0].payload == 42,
              "51: the event pushed before re-enable is still there");
        disable_rings();
        check(lane_ring(0) == nullptr, "51: disable clears the table");
        enable_rings(16);
        check(lane_ring(0) != nullptr && lane_ring(0)->drain(out, 4) == 0, "51: a fresh enable starts empty");
        disable_rings();
        bind_lane(-1);
    }
    // 52: RAM pin accounting and failure reporting.
    {
        check(ram_padded(~uint64_t(0) - 10) == ~uint64_t(0) / (2ull << 20) * (2ull << 20), "52: ram_padded saturates");
        const RamPin none = pin_ram(nullptr, 100, 100, {}, false);
        check(none.registered_bytes == 0 && !none.refused.empty(), "52: pinning a null base is refused with a reason");
        std::string note;
        check(!hold_ram(nullptr, 4096, note), "52: holding a null base is refused");
        std::vector<uint8_t> buf(8192, 1);
        const RamPin pin = pin_ram(buf.data(), 0, 4096, {}, false);
        check(pin.locked_bytes <= 4096 && pin.lock_off + pin.locked_bytes <= 4096,
              "52: locked accounting stays inside the asked span");
        unpin_ram(buf.data(), pin);
    }
    // 53: device probe failures report, never fabricate a figure.
    {
        check(device_h2d_gbps(-1) == 0.0 && device_h2d_gbps(100000) == 0.0,
              "53: benchmark of no such device measures nothing");
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        check(!device_memory(100000, free_b, total_b, why) && !why.empty(),
              "53: device_memory of no such device fails with a reason");
        check(!devices_allocate({100000}, why) && !why.empty(), "53: devices_allocate fails with a reason");
        (void) cudaGetLastError();
    }
    // 54: cache budget/lock accounting.
    {
        g_fake_locked = g_fake_unlocked = 0;
        static const HostRangeLock fake = {fake_range_lock, fake_range_unlock};
        ConversationCache cache(1u << 20, 4);
        cache.set_lock(&fake, size_t(1) << 20);
        SavedConversation a;
        a.live.ids = {1};
        ConversationKv layer;
        layer.k.resize(4096, 3);
        a.kv.push_back(layer);
        SavedConversation b = a;   // shares the K/V segments: the same range locks twice
        b.live.ids = {2};
        check(cache.put(std::move(a)) && cache.put(std::move(b)), "54: both shared-range images park");
        check(cache.locked_bytes() == g_fake_locked && g_fake_locked > 0, "54: locked bytes count both locks");
        cache.clear();
        check(g_fake_unlocked == g_fake_locked && cache.locked_bytes() == 0,
              "54: every lock of a shared range is handed back");
        check(cache.refresh_park(99, {}, {}, {}, true) == 0, "54: refresh_park bounds-checks its index");
        check(!cache.make_room(2u << 20), "54: make_room refuses what cannot fit the budget");
    }
    // 55: arena close leaves no derived state.
    {
        ArenaExpertSource arena;
        arena.close();
        check(!arena.pinned(0, 0) && arena.device_alias(0, 0) == nullptr && arena.blobs() == 0 &&
                  arena.note().empty(),
              "55: a closed arena reports nothing pinned, aliased or noted");
        std::string err;
        check(!arena.open(ExpertFiles{}, 1, 1, 1, err) && !arena.pinned(0, 0),
              "55: a failed open leaves the arena closed");
    }
    // 56: peer close/wake on a never-opened tier is safe and repeatable.
    {
        PeerExperts peer;
        peer.close();
        peer.close();
        std::string err;
        check(peer.wake(err) && peer.wake_wait(err), "56: wake with nothing asleep is a no-op");
    }
    // 57: LoadPlan file indices, self-append and to_host straddles.
    {
        uint8_t buf[128] = {};
        LoadPlan other;
        LoadItem bad;
        bad.file = 99;
        bad.bytes = 16;
        bad.host = buf;
        other.add(bad);
        LoadPlan plan;
        plan.append(other);
        check(plan.items().empty(), "57: append drops an item naming no file instead of indexing past the table");
        LoadPlan self;
        LoadItem it;
        it.file = self.file("pack.bin");
        it.bytes = 16;
        it.host = buf;
        self.add(it);
        self.append(self);
        check(self.items().size() == 2 && self.counted() == 32, "57: self-append snapshots instead of iterating growth");
        LoadPlan dev_plan;
        LoadItem dev_it;
        dev_it.from = buf;
        dev_it.bytes = 64;
        dev_it.dev = (void*) (uintptr_t) 0x10000;
        dev_plan.add(dev_it);
        dev_plan.to_host((void*) (uintptr_t) 0x10000, 32, buf);
        check(dev_plan.items()[0].dev != nullptr, "57: to_host leaves a straddling item on the device");
        dev_plan.to_host((void*) (uintptr_t) 0x10000, 128, buf);
        check(dev_plan.items()[0].dev == nullptr && dev_plan.items()[0].host == buf,
              "57: to_host moves an item wholly inside the region");
        LoadPlan counted;
        for (int i = 0; i < 2; ++i) {
            LoadItem big;
            big.from = buf;
            big.bytes = 16;
            big.host = buf + i * 16;
            big.count = ~uint64_t(0) / 2 + 1;
            counted.add(big);
        }
        check(counted.counted() == ~uint64_t(0), "57: counted bytes saturate");
    }
    // 58: hc tables are snapshots; a held copy survives replacement.
    {
        Hc8Copy copy;
        copy.name = "a";
        copy.rows = 2;
        copy.cols = 32;
        copy.data.assign(100, 7);
        hc8_set_table({{"a", copy}});
        const auto held = hc8_find("a", 2, 32);
        check(held != nullptr && held->data.size() == 100, "58: hc8 find returns the copy");
        hc8_set_table({});
        check(held->data.size() == 100 && held->data[0] == 7, "58: a held copy survives table replacement");
        check(hc8_find("a", 2, 32) == nullptr, "58: the replaced table no longer finds it");
        check(hc_fp8_all() != nullptr && hc_fp8_find("a", 2, 32) == nullptr, "58: hc_fp8 snapshot reads safely");
    }
}

int main() {
    directed_cases();
    blas_cases();
    arch_cases();
    granule_cases();
    conversation_cases();
    l07_cases();
    std::printf(failures ? "engine_core_mediums_test: %d FAILURES\n" : "engine_core_mediums_test: ok\n", failures);
    return failures ? 1 : 0;
}

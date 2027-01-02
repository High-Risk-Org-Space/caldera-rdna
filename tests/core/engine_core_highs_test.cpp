// tests/core/engine_core_highs_test.cpp - falsifiers for the phase-5
// engine-core theme-6 highs (10, 20, 22, 25, 27, 32). Each case is the
// crafted input the finding named, plus the legitimate input beside it:
// the crafted one must be refused with a named error, the legitimate one
// must keep working. CPU only; no GPU is touched (HeadDraws cases are all
// refused at entry validation, before any device work).
#include "basalt/core/expert_source.hpp"
#include "basalt/core/head_draws.hpp"
#include "basalt/core/sha256.hpp"
#include "basalt/core/weights.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/platform/dynlib.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#if !defined(_WIN32)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;
static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s: %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

static std::string scratch_dir() {
    const std::string d = basalt::platform::temp_dir() + "/basalt-engine-core-highs-" +
                          std::to_string(basalt::platform::process_id());
    fs::create_directories(d);
    return d;
}
static void write_file(const std::string& path, const std::string& data) {
    std::ofstream(path, std::ios::binary) << data;
}

// 10: the shared-arena identity covers every byte, not three samples.
static void identity_cases(const std::string& dir) {
    // SHA-256 itself, against the published "abc" vector.
    basalt::core::Sha256 h;
    h.update("abc", 3);
    const auto digest = h.finish();
    check(digest[0] == 0xba && digest[1] == 0x78 && digest[2] == 0x16 && digest[3] == 0xbf &&
              digest[31] == 0xad,
          "sha256: known vector");

    const uint64_t bytes = 1u << 20;
    std::vector<char> experts(bytes, 0x5a);
    const std::string path_a = dir + "/experts-a.bin", path_b = dir + "/experts-b.bin";
    write_file(path_a, std::string(experts.data(), experts.size()));
    // Differ only at 200 KiB: outside the old identity's three 64 KiB
    // samples (start, middle, end), so the sampled hash collided by
    // construction and the second pack could attach to the first's arena.
    experts[200 * 1024] = 0x11;
    write_file(path_b, std::string(experts.data(), experts.size()));

    basalt::kernels::cpu::ExpertLayout lay;
    lay.n_layers = 1;
    lay.n_expert = 1;
    lay.total = bytes;
    lay.max_blob = bytes;
    auto identity = [&](const std::string& path, basalt::platform::SharedArenaId& out) {
        basalt::core::ExpertFiles files;
        files.experts = basalt::core::FileRange(path);
        std::string err;
        const bool ok = basalt::core::shared_arena_identity(files, lay, out, err);
        if (!ok) std::printf("identity error: %s\n", err.c_str());
        return ok;
    };
    basalt::platform::SharedArenaId a{}, a2{}, b{};
    check(identity(path_a, a) && identity(path_a, a2) && a == a2, "identity: same contents, same identity");
    check(identity(path_b, b) && a != b, "identity: a byte outside the old samples changes the identity");
}

// 20: sizing and loading share one strict index parser.
static void weights_cases(const std::string& dir) {
    const std::string row_a = "blk.0.a.weight 0 0 0 256 0 256 16 16 0 0 0 0 0 0 0 0 0 0\n";
    const std::string row_b = "blk.0.b.weight 0 0 256 256 256 256 16 16 0 0 0 0 0 0 0 0 0 0\n";
    auto pack_of = [&](const std::string& index_text) {
        write_file(dir + "/index.txt", index_text);
        write_file(dir + "/dense.bin", std::string(512, 1));
        basalt::core::PackFiles p;
        p.index = basalt::core::FileRange(dir + "/index.txt");
        p.files[0] = basalt::core::FileRange(dir + "/dense.bin");
        return p;
    };
    auto refused_everywhere = [&](const std::string& index_text, const char* what) {
        const auto pack = pack_of(index_text);
        uint64_t pool = 0;
        std::string err;
        const bool sized = basalt::core::WeightTable::pool_bytes(pack, pool, err);
        std::vector<uint64_t> per_layer;
        uint64_t shared = 0;
        const bool by_layer = basalt::core::WeightTable::pool_bytes_by_layer(pack, 1, per_layer, shared, err);
        int bits = 0;
        const bool code_bits = basalt::core::WeightTable::index_code_bits(pack, "blk.0.a.weight", bits, err);
        basalt::core::WeightTable wt;
        const bool loaded = wt.load(pack, nullptr, 1u << 20, err);
        check(!sized && !by_layer && !code_bits && !loaded && !err.empty(), what);
    };
    const std::string head = "# dense index v3\n# align 256 pool 512 tensors 2\n";
    {
        const auto pack = pack_of(head + row_a + row_b);
        uint64_t pool = 0;
        std::string err;
        check(basalt::core::WeightTable::pool_bytes(pack, pool, err) && pool == 512,
              "weights: a legitimate index sizes");
        const std::set<std::string> skip{"blk.0.b.weight"};
        check(basalt::core::WeightTable::pool_bytes(pack, pool, err, &skip) && pool == 256,
              "weights: a legitimate index sizes compacted");
    }
    refused_everywhere(head + row_a + "blk.0.b.weight 0 0 256 256 256 256 16 16 0 0 0 0 0 0 0 0 0\n",
                       "weights: an 18-field row is refused by sizing and loading alike");
    refused_everywhere(head + row_a + row_a, "weights: a duplicate tensor name is refused everywhere");
    refused_everywhere(head + row_a +
                           "blk.0.b.weight 0 0 256 256 0 256 16 16 0 0 0 0 0 0 0 0 0 0\n",
                       "weights: overlapping destinations are refused everywhere");
    refused_everywhere(head + row_a +
                           "blk.0.b.weight 0 9 256 256 256 256 16 16 0 0 0 0 0 0 0 0 0 0\n",
                       "weights: an out-of-range kind is refused everywhere");
    refused_everywhere("# align 100 pool 512 tensors 2\n" + row_a + row_b,
                       "weights: a non-power-of-two align is refused everywhere");
    refused_everywhere(head + row_a +
                           "blk.0.b.weight 0 0 -256 256 256 256 16 16 0 0 0 0 0 0 0 0 0 0\n",
                       "weights: a negative unsigned offset is refused everywhere (no %llu wrap)");
    refused_everywhere("# align 256 pool 512 tensors 3\n" + row_a + row_b,
                       "weights: a header tensor count that disagrees with the rows is refused everywhere");
    refused_everywhere("# align 256 pool 256 tensors 2\n" + row_a + row_b,
                       "weights: a destination past the declared pool is refused everywhere");
    refused_everywhere(head + row_a +
                           "blk.0.b.weight 0 0 256 128 384 128 16 8 0 0 0 0 0 0 0 0 0 0\n",
                       "weights: a destination off the declared alignment is refused everywhere");
}

// 25: open_app containment.
static void dynlib_cases() {
    using basalt::platform::DynLib;
    check(!DynLib::open_app("../libc.so.6"), "dynlib: a traversal name loads nothing");
    check(!DynLib::open_app("sub/libc.so.6"), "dynlib: a name with a separator loads nothing");
    check(!DynLib::open_app("..\\ucrtbase.dll"), "dynlib: a backslash traversal loads nothing");
    check(!DynLib::open_app("C:ucrtbase.dll"), "dynlib: a drive-colon name loads nothing");
    check(!DynLib::open_app(""), "dynlib: an empty name loads nothing");
#if defined(_WIN32)
    check(!DynLib::open_app("ucrtbase.dll", "relative\\dir"), "dynlib: a relative prefer_dir loads nothing");
    check(!DynLib::open_app("ucrtbase.dll", "C:\\Windows\\..\\Windows"),
          "dynlib: a traversal prefer_dir loads nothing");
    check((bool) DynLib::open_app("ucrtbase.dll"), "dynlib: a bare name still loads");
#else
    check(!DynLib::open_app("libc.so.6", "relative/dir"), "dynlib: a relative prefer_dir loads nothing");
    check(!DynLib::open_app("libc.so.6", "/usr/../usr/lib"), "dynlib: a traversal prefer_dir loads nothing");
    check((bool) DynLib::open_app("libc.so.6"), "dynlib: a bare name still loads");
#endif
}

// 27: page-lock ownership. Overlapping unaligned ranges share a page; one
// unlock must not release it, and a double unlock must not release a
// neighbour's page.
#if !defined(_WIN32)
// Locked KiB summed over every VMA overlapping [p, p + bytes): munlock
// splits the mapping, so the first VMA alone no longer tells the story.
static uint64_t locked_kib(const void* p, size_t bytes) {
    const uintptr_t lo = (uintptr_t) p, hi = lo + bytes;
    std::ifstream in("/proc/self/smaps");
    std::string line;
    bool in_vma = false;
    uint64_t total = 0;
    while (std::getline(in, line)) {
        unsigned long start = 0, end = 0;
        if (std::sscanf(line.c_str(), "%lx-%lx", &start, &end) == 2 && line.find(" kB") == std::string::npos) {
            in_vma = start < hi && lo < end;
            continue;
        }
        if (in_vma && line.rfind("Locked:", 0) == 0) total += std::strtoull(line.c_str() + 7, nullptr, 10);
    }
    return total;
}
static void page_lock_cases() {
    const long ps = sysconf(_SC_PAGESIZE);
    if (ps <= 0) {
        check(false, "page lock: page size known");
        return;
    }
    const size_t page = (size_t) ps;
    uint8_t* base = (uint8_t*) mmap(nullptr, page * 4, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (base == MAP_FAILED) {
        check(false, "page lock: scratch mapping");
        return;
    }
    std::memset(base, 1, page * 4);
    using basalt::platform::lock_resident;
    using basalt::platform::unlock_resident;
    // Two unaligned ranges sharing page 1, plus a neighbour on page 3.
    const auto a = lock_resident(base + 100, page);              // pages 0-1
    const auto b = lock_resident(base + page + 100, page);       // pages 1-2
    const auto c = lock_resident(base + 3 * page, page);         // page 3
    if (!a.ok || !b.ok || !c.ok) {
        std::printf("page lock: SKIPPED, lock refused (%s / %s / %s)\n", a.note.c_str(), b.note.c_str(),
                    c.note.c_str());
        unlock_resident(base + 100, page);
        unlock_resident(base + page + 100, page);
        unlock_resident(base + 3 * page, page);
        munmap(base, page * 4);
        return;
    }
    check(locked_kib(base, page * 4) >= 4 * (page / 1024), "page lock: all four pages locked");
    unlock_resident(base + 100, page);   // releases page 0; page 1 is still held by b
    check(locked_kib(base, page * 4) >= 3 * (page / 1024), "page lock: shared page stays locked after one unlock");
    unlock_resident(base + 100, page);   // double unlock: must not touch b or c
    check(locked_kib(base, page * 4) >= 3 * (page / 1024), "page lock: a double unlock releases nothing more");
    unlock_resident(base + page + 100, page);
    check(locked_kib(base, page * 4) >= page / 1024, "page lock: the neighbour's page survives both unlocks");
    unlock_resident(base + 3 * page, page);
    check(locked_kib(base, page * 4) == 0, "page lock: everything released at the end");
    munmap(base, page * 4);
}
#endif

// 32: HeadDraws entry validation.
static void head_draws_cases() {
    basalt::core::HeadDraws draws;
    std::string err;
    float bias[4] = {0, 0, 0, 0};
    draws.init(-5, [](size_t) -> void* { return nullptr; });
    check(!draws.set_bias(bias, nullptr, err) && err.find("n_vocab") != std::string::npos,
          "head draws: a negative vocab is refused by name");
    draws.init(128, [](size_t) -> void* { return nullptr; });
    basalt::core::HeadRows h;
    float logits[128] = {};
    h.logits = logits;
    int32_t pick = 0, h_pick = 0;
    basalt::kernels::SamplerParams sp;
    check(!draws.redraw(h, -1, sp, nullptr, nullptr, false, &pick, &h_pick, err) &&
              err.find("row") != std::string::npos,
          "head draws: a negative redraw row is refused by name");
    int row_of[1] = {-2};
    h.row_of = row_of;
    check(!draws.redraw(h, 0, sp, nullptr, nullptr, false, &pick, &h_pick, err),
          "head draws: a row mapping to a negative head row is refused");
    h.row_of = nullptr;
    float out[256] = {};
    float scratch[16] = {};
    int32_t picks[2] = {0, 1};
    int32_t d_picks[2] = {};
    using Logprobs = basalt::core::HeadDraws::Logprobs;
    check(draws.logprobs(h, 0, -1, picks, 1, scratch, out, d_picks, out) == Logprobs::rows,
          "head draws: a negative logprobs count is refused");
    check(draws.logprobs(h, -1, 1, picks, 1, scratch, out, d_picks, out) == Logprobs::rows,
          "head draws: a negative logprobs row0 is refused");
    check(draws.logprobs(h, 0, 1, picks, 65, scratch, out, d_picks, out) == Logprobs::rows,
          "head draws: a top past the stride is refused");
    check(draws.logprobs(h, 0, 1, nullptr, 1, scratch, out, d_picks, out) == Logprobs::picks,
          "head draws: null picks are refused");
    check(draws.logprobs(h, 0, 0, nullptr, 1, nullptr, nullptr, nullptr, nullptr) == Logprobs::ok,
          "head draws: zero rows is a no-op, not a dereference");
    check(draws.set_bias(nullptr, nullptr, err) && !draws.bias_on(), "head draws: clearing the bias still works");
}

int main() {
    const std::string dir = scratch_dir();
    identity_cases(dir);
    weights_cases(dir);
    dynlib_cases();
#if !defined(_WIN32)
    page_lock_cases();
#endif
    head_draws_cases();
    std::error_code ec;
    fs::remove_all(dir, ec);
    std::printf("engine_core_highs_test: %s (%d failures)\n", failures ? "FAILED" : "OK", failures);
    return failures ? 1 : 0;
}

// tests/common/malformed_pack.hpp - synthetic malformed .basalt pack builders and the bounded runner that feeds
// them to a family's pack reader (batch 7 native-tests-A F9: the glm5next/museglimmer/qwen35/inkling2 readers had
// no truncated/overflow/duplicate/bad-count cases, so a pack-bounds fix had no falsifier to flip).
//
// What it does: a family test states one legitimate minimal pack (sections + meta JSON) and a table of
// malformations of it - truncate the file, overflow a tensor offset, duplicate a section or a layout line, state
// a count no file could hold, wrap a size past 2^64. Each case is written to a temp file and opened by the real
// reader in a child process of the same test binary, under a wall-clock timeout and (POSIX) address-space / CPU /
// file-size rlimits, so a reader that crashes, hangs or tries to allocate the pack's claimed geometry is recorded
// as evidence instead of taking the test runner down with it.
//
// Characterization, not yet the fix: every case carries `expected_now` (what the reader does today: accept,
// cleanly reject, crash, or time out) and `desired` (clean rejection for a malformation, acceptance for the
// legitimate pack). The test fails when the observed outcome differs from `expected_now`, so behaviour cannot
// drift silently in either direction; the step that adds pack bounds flips `expected_now` to `desired` case by
// case and this same table becomes the regression proof. A case whose expected_now is accept/crash/timeout is a
// documented, reproduced defect - printed as such, never counted as a pass for the reader.
#pragma once

#include "basalt/core/model_format.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/process.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace malformed_pack {

/// One section of a synthetic pack. `offset_override`/`bytes_override` lie in the section table while `data`
/// is what is actually written at the section's natural aligned offset: that split is how overlap and
/// past-EOF cases are stated without writing gigabytes.
struct Section {
    std::string name;
    std::string data;
    int64_t offset_override = -1;
    int64_t bytes_override = -1;
};

/// A whole synthetic pack: its sections plus the header fields a malformation may lie about.
struct PackSpec {
    std::vector<Section> sections;
    uint32_t version = basalt::core::kModelVersion;
    bool bad_magic = false;
    int64_t n_sections_override = -1;   ///< header claims this many section entries
    int64_t file_bytes_override = -1;   ///< header claims this file size
    int64_t truncate_to = -1;           ///< the file on disk ends here (bytes), whatever the header claims

    Section* find(const std::string& name) {
        for (Section& s : sections)
            if (s.name == name) return &s;
        return nullptr;
    }
};

/// Writes `spec` to `path` in the .basalt layout (header in the first 64 KiB, sections 2 MiB aligned, sparse
/// gaps). False when the file cannot be written; a builder failure is a test failure, never a skip.
inline bool write_pack(const std::string& path, const PackSpec& spec) {
    using namespace basalt::core;
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    uint64_t cursor = kHeaderBytes;
    std::vector<SectionEntry> entries;
    for (const Section& s : spec.sections) {
        const uint64_t off = (cursor + kSectionAlign - 1) / kSectionAlign * kSectionAlign;
        out.seekp((std::streamoff) off);
        out.write(s.data.data(), (std::streamsize) s.data.size());
        if (!out) return false;
        SectionEntry e{};
        std::memcpy(e.name, s.name.data(), std::min(s.name.size(), sizeof e.name - 1));
        e.offset = s.offset_override >= 0 ? (uint64_t) s.offset_override : off;
        e.bytes = s.bytes_override >= 0 ? (uint64_t) s.bytes_override : (uint64_t) s.data.size();
        entries.push_back(e);
        cursor = off + s.data.size();
    }
    const uint64_t file_bytes =
        spec.file_bytes_override >= 0 ? (uint64_t) spec.file_bytes_override : cursor;
    FileHeader h{};
    std::memcpy(h.magic, kModelMagic, sizeof h.magic);
    if (spec.bad_magic) h.magic[0] = 'X';
    h.version = spec.version;
    h.n_sections = spec.n_sections_override >= 0 ? (uint32_t) spec.n_sections_override
                                                 : (uint32_t) entries.size();
    h.file_bytes = file_bytes;
    out.seekp(0);
    out.write((const char*) &h, sizeof h);
    for (const SectionEntry& e : entries) out.write((const char*) &e, sizeof e);
    out.close();
    if (!out) return false;
    // Materialise the layout's end so the on-disk size is the layout's, not the last written byte's
    // (resize extends sparsely and never touches a section's last byte).
    {
        std::error_code ec;
        std::filesystem::resize_file(path, (uintmax_t) cursor, ec);
        if (ec) return false;
    }
    if (spec.truncate_to >= 0) {
        std::error_code ec;
        std::filesystem::resize_file(path, (uintmax_t) spec.truncate_to, ec);
        if (ec) return false;
    }
    return true;
}

/// Replaces the first `from` in the named section's data. False (a builder bug, reported as a test failure)
/// when the needle is absent, so a renamed meta key cannot silently turn a malformation into the legit pack.
inline bool mutate_section(PackSpec& spec, const std::string& section, const std::string& from,
                           const std::string& to) {
    Section* s = spec.find(section);
    if (!s) return false;
    const size_t at = s->data.find(from);
    if (at == std::string::npos) return false;
    s->data.replace(at, from.size(), to);
    return true;
}

enum class Outcome { Accept, Reject, Crash, Timeout };

inline const char* outcome_name(Outcome o) {
    switch (o) {
        case Outcome::Accept: return "accept";
        case Outcome::Reject: return "reject";
        case Outcome::Crash: return "crash";
        case Outcome::Timeout: return "timeout";
    }
    return "?";
}

/// One malformation (or the legitimate pack) and what the reader does with it today vs what it should do.
struct Case {
    const char* name;
    Outcome expected_now;
    Outcome desired = Outcome::Reject;
    const char* note = "";   ///< why this case exists / what step 2 flips, in plain words
    std::function<bool(PackSpec&)> mutate;   ///< applied to a copy of the legit spec; false = builder bug
};

/// The container-level malformations every family shares, stated against its legitimate spec. `meta` is the
/// meta section's name (always "meta" today) and the second section is overlapped onto the first.
inline std::vector<Case> container_cases() {
    using O = Outcome;
    return {
        {"legitimate_minimal_pack", O::Accept, O::Accept, "the fixture itself must load",
         [](PackSpec&) { return true; }},
        {"truncated_file", O::Reject, O::Reject, "file ends inside the last section",
         [](PackSpec& s) { s.truncate_to = (int64_t) basalt::core::kSectionAlign + 16; return true; }},
        {"truncated_header", O::Reject, O::Reject, "file shorter than the 64 KiB header",
         [](PackSpec& s) { s.truncate_to = 1024; return true; }},
        {"bad_magic", O::Reject, O::Reject, "",
         [](PackSpec& s) { s.bad_magic = true; return true; }},
        {"bad_version", O::Reject, O::Reject, "",
         [](PackSpec& s) { s.version = basalt::core::kModelVersion + 1; return true; }},
        {"section_count_huge", O::Reject, O::Reject, "header claims more sections than the table holds",
         [](PackSpec& s) { s.n_sections_override = 0xFFFFFFFFll; return true; }},
        {"file_bytes_huge", O::Reject, O::Reject, "header claims a file far larger than the one on disk",
         [](PackSpec& s) { s.file_bytes_override = (int64_t) 1 << 62; return true; }},
        {"section_bytes_past_eof", O::Reject, O::Reject, "meta section runs past the end of the file",
         [](PackSpec& s) {
             Section* m = s.find("meta");
             if (!m) return false;
             m->bytes_override = (int64_t) 1 << 40;
             return true;
         }},
        {"section_offset_misaligned", O::Reject, O::Reject, "meta section not 2 MiB aligned",
         [](PackSpec& s) {
             Section* m = s.find("meta");
             if (!m) return false;
             m->offset_override = (int64_t) basalt::core::kSectionAlign + 4096;
             return true;
         }},
        {"duplicate_section", O::Accept, O::Reject,
         "two meta sections: find() takes the first, the second is silently ignored",
         [](PackSpec& s) {
             Section* m = s.find("meta");
             if (!m) return false;
             Section dup = *m;
             dup.data = "{\"arch\":\"duplicate\"}";
             s.sections.push_back(std::move(dup));
             return true;
         }},
        {"overlapping_sections", O::Accept, O::Reject,
         "second section's table entry points into the meta section's bytes",
         [](PackSpec& s) {
             if (s.sections.size() < 2) return false;
             // The meta section is written first at the first aligned offset; point section 2 at the same bytes.
             s.sections[1].offset_override = (int64_t) basalt::core::kSectionAlign;
             return true;
         }},
        {"meta_not_json", O::Reject, O::Reject, "",
         [](PackSpec& s) {
             Section* m = s.find("meta");
             if (!m) return false;
             m->data = "this is not json {{{";
             return true;
         }},
        {"meta_truncated_json", O::Reject, O::Reject, "meta JSON cut mid-object",
         [](PackSpec& s) {
             Section* m = s.find("meta");
             if (!m || m->data.size() < 8) return false;
             m->data.resize(m->data.size() / 2);
             return true;
         }},
    };
}

// ---- the bounded child -----------------------------------------------------

/// Caps this (child) process before it opens the pack: a reader that trusts a claimed count and allocates for
/// it dies against the address-space cap and is recorded as a crash, instead of OOMing the runner. POSIX only;
/// on Windows the parent's timeout is the bound (no rlimit equivalent is wired here).
inline void apply_child_limits() {
#if !defined(_WIN32)
    auto cap = [](int resource, uint64_t bytes) {
        rlimit rl{};
        rl.rlim_cur = (rlim_t) bytes;
        rl.rlim_max = (rlim_t) bytes;
        setrlimit(resource, &rl);
    };
    cap(RLIMIT_AS, 512ull << 20);
    cap(RLIMIT_CPU, 5);
    cap(RLIMIT_FSIZE, 16ull << 20);
    cap(RLIMIT_CORE, 0);
#endif
}

/// The reader under test: true when it accepts the pack at `path`, false with `err` on a clean rejection.
/// An exception escaping it is a crash outcome, not a rejection - the bool+err API is the contract.
using Reader = std::function<bool(const std::string& path, std::string& err)>;

/// Child mode: `--malformed-child <pack>`. Prints one verdict line and hard-exits (0 accept, 2 reject,
/// 3 exception) so static destructors in a half-loaded reader cannot hang the case.
inline int child_main(const char* pack_path, const Reader& reader) {
    apply_child_limits();
    std::string err;
    int code = 3;
    try {
        const bool ok = reader(pack_path, err);
        std::printf("%s %s\n", ok ? "ACCEPT" : "REJECT", err.c_str());
        code = ok ? 0 : 2;
    } catch (const std::exception& e) {
        std::printf("EXCEPTION %s\n", e.what());
    } catch (...) {
        std::printf("EXCEPTION unknown\n");
    }
    std::fflush(stdout);
    std::fflush(stderr);
#if defined(_WIN32)
    std::_Exit(code);
#else
    _exit(code);
#endif
}

struct ChildResult {
    Outcome outcome = Outcome::Crash;
    int exit_code = -1;
    std::string verdict;   ///< the child's one line, or why there is none
};

/// Runs this binary in child mode on `pack_path`, bounded by `timeout_ms`. The child's stdout is one line;
/// its stderr goes to `stderr_path` so a crash dump cannot fill a pipe nobody drains.
inline ChildResult run_child(const std::string& pack_path, const std::string& stderr_path, int timeout_ms = 5000) {
    ChildResult r;
    const std::string self = basalt::platform::module_path();
    if (self.empty()) {
        r.verdict = "cannot name this executable (platform::module_path empty)";
        return r;
    }
    basalt::platform::PipedChild child;
    std::string err;
    if (!basalt::platform::spawn_piped({self, "--malformed-child", pack_path}, stderr_path, child, err)) {
        r.verdict = "spawn failed: " + err;
        return r;
    }
    basalt::platform::pipe_write_all(child.in_fd, "", 0);
    basalt::platform::close_fd(child.in_fd);
    child.in_fd = -1;
    int code = basalt::platform::child_wait(child.child, timeout_ms);
    if (code == -1) {
        basalt::platform::child_terminate(child.child);
        code = basalt::platform::child_wait(child.child, 2000);
        r.outcome = Outcome::Timeout;
        r.exit_code = code;
        r.verdict = "still running after " + std::to_string(timeout_ms) + " ms; terminated";
    } else {
        r.exit_code = code;
        // Drain the verdict line (bounded: the child prints one line, a crashing reader at most a fault line).
        std::string out;
        char buf[1024];
        while (out.size() < 8192 && basalt::platform::pipe_wait_readable(child.out_fd, 100)) {
            const int64_t n = basalt::platform::pipe_read(child.out_fd, buf, sizeof buf);
            if (n <= 0) break;
            out.append(buf, (size_t) n);
        }
        const size_t nl = out.find('\n');
        r.verdict = nl == std::string::npos ? out : out.substr(0, nl);
        if (code == 0 && r.verdict.rfind("ACCEPT", 0) == 0) r.outcome = Outcome::Accept;
        else if (code == 2 && r.verdict.rfind("REJECT", 0) == 0) r.outcome = Outcome::Reject;
        else r.outcome = Outcome::Crash;   // signal, exception exit, or no verdict at all
    }
    if (child.out_fd >= 0) basalt::platform::close_fd(child.out_fd);
    basalt::platform::child_close(child.child);
    return r;
}

/// Runs `cases` against copies of `legit`, printing the matrix and the counts. Returns the number of cases
/// whose observed outcome differs from `expected_now` (plus builder failures). The legitimate case is just a
/// case whose expected/desired are both Accept, and it must be present: a fixture that does not load makes
/// every rejection below meaningless.
inline int run_cases(const char* family, const PackSpec& legit, const std::vector<Case>& cases) {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() /
                         ("basalt-malformed-" + std::string(family) + "-" +
                          std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) {
        std::printf("FAIL %s: cannot create %s\n", family, dir.string().c_str());
        return 1;
    }
    struct Cleanup {
        fs::path dir;
        ~Cleanup() { std::error_code e; fs::remove_all(dir, e); }
    } cleanup{dir};

    int failures = 0;
    int counts[4] = {0, 0, 0, 0};
    int defects = 0;   // cases not yet at their desired outcome (the step-2 flip list)
    std::printf("%s malformed-pack characterization (%zu cases)\n", family, cases.size());
    for (const Case& c : cases) {
        PackSpec spec = legit;
        const std::string pack = (dir / "case.basalt").string();
        const std::string stderr_path = (dir / "child.err").string();
        if (!c.mutate(spec) || !write_pack(pack, spec)) {
            std::printf("  %-36s BUILDER-FAIL\n", c.name);
            ++failures;
            continue;
        }
        const ChildResult r = run_child(pack, stderr_path);
        counts[(int) r.outcome]++;
        const bool matches = r.outcome == c.expected_now;
        if (!matches) ++failures;
        if (r.outcome != c.desired) ++defects;
        std::printf("  %-36s now=%-7s desired=%-7s %s%s%s\n", c.name, outcome_name(r.outcome),
                    outcome_name(c.desired), matches ? "ok" : "MISMATCH",
                    r.verdict.empty() ? "" : "  -- ", r.verdict.c_str());
        if (c.note && *c.note && r.outcome != c.desired) std::printf("      note: %s\n", c.note);
    }
    std::printf("%s: %zu cases, accept=%d reject=%d crash=%d timeout=%d; %d not yet at desired outcome; %d mismatches\n",
                family, cases.size(), counts[0], counts[1], counts[2], counts[3], defects, failures);
    return failures;
}

/// Entry point shared by the family tests: child mode when asked, otherwise the matrix.
inline int test_main(int argc, char** argv, const char* family, const PackSpec& legit,
                     const std::vector<Case>& cases, const Reader& reader) {
    if (argc >= 3 && std::strcmp(argv[1], "--malformed-child") == 0) return child_main(argv[2], reader);
    const int failures = run_cases(family, legit, cases);
    std::printf("%s malformed-pack: %s\n", family, failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}

}  // namespace malformed_pack

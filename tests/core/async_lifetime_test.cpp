// tests/core/async_lifetime_test.cpp - falsifiers for phase 4 theme 3
// (async lifetime, docs/review/HIGHS-LEDGER.md): the host-side halves that a
// GPU-less runner can prove. GPU paths (graph capture, staged copies, glm5next
// uploads) are compile-proven here and runtime-unproven; see
// docs/testing-amd.md. Windows-only halves (host alias, overlapped fd
// registry) likewise compile only on Windows.
//
// TSan (not run in CI): build this target with
//   -DCMAKE_CXX_FLAGS=-fsanitize=thread -DCMAKE_EXE_LINKER_FLAGS=-fsanitize=thread
// and run it; the DirectFile concurrent submit/wait/close stress and the
// stop-child set/clear loop are the races it checks.
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/core/staged_copy.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/process.hpp"
#include "program/serve/batch_plan.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <csignal>
#include <unistd.h>
#endif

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
    using namespace basalt::core;

    // engine-core 17: PooledAlloc failure paths must not terminate or corrupt.
    {
        bool threw = false;
        try {
            (void) PooledAlloc<uint8_t>().allocate(~size_t(0) / 2);
        } catch (const std::bad_alloc&) {
            threw = true;
        }
        check(threw, "pooled allocate overflow throws bad_alloc");
        check(!PooledAlloc<uint8_t>::reserve(size_t(2) << 20, ~size_t(0) / 16),
              "pooled reserve of an impossible count fails cleanly");
        check(PooledAlloc<uint8_t>::reserve(size_t(2) << 20, 2), "pooled reserve legitimate blocks");
        const size_t reserved = PooledAlloc<uint8_t>::reserved_bytes();
        check(reserved >= (size_t(4) << 20), "reserved bytes counted");
        {
            CheckpointBytes a(size_t(1) << 20);   // a piece of a reserved block
            CheckpointBytes b(size_t(3) << 20);   // bigger than a piece: fresh allocation
            std::memset(a.data(), 0x5a, a.size());
            check(a[0] == 0x5a && a[a.size() - 1] == 0x5a, "piece allocation usable");
        }   // deallocate (noexcept) merges/frees without terminating
        {
            CheckpointBytes c(size_t(2) << 20);   // a whole reserved block again
            std::memset(c.data(), 0xa5, c.size());
            check(c[c.size() - 1] == 0xa5, "reserved block handed out again after merge");
        }
        check(PooledAlloc<uint8_t>::reserved_bytes() == reserved, "reserved accounting stable");
    }

    std::fprintf(stderr, "section: %s\n", "// engine-core 18:");
    // engine-core 18: PooledKv / cells_copy validation before arithmetic.
    {
        PooledKv kv;
        std::string err;
        check(kv.add(0, 16, err) == nullptr && !err.empty(), "add per_cell 0 refused");
        check(kv.add(16, -1, err) == nullptr, "add negative cells refused");
        check(kv.add(16, 0, err) == nullptr, "add zero cells refused");
        check(kv.add(~uint64_t(0) / 2, 4, err) == nullptr, "add overflowing size refused");
        check(kv.add_fixed(0, err) == nullptr, "add_fixed 0 refused");
        std::vector<void*> at;
        check(kv.add_cells({~uint64_t(0) - 8}, 16, at, err) == 0, "add_cells overflowing cell refused");
        check(kv.add_cells({16, ~uint64_t(0) / 2}, 16, at, err) == 0, "add_cells overflowing stride refused");
        check(kv.empty(), "refused adds record nothing");
        uint8_t host[64] = {};
        uint8_t dev[64] = {};
        check(cells_copy(host, dev, 0, 0, 0, 0, true), "cells_copy zero bytes is a no-op");
        check(!cells_copy(host, dev, 0, 16, 0, 32, true), "cells_copy row 0 refused");
        check(!cells_copy(host, dev, 0, 16, 16, -32, true), "cells_copy negative stride refused");
        check(!cells_copy(host, dev, 0, 16, 32, 16, true), "cells_copy stride below row refused");
        check(!cells_copy(nullptr, dev, 0, 16, 16, 0, true), "cells_copy null host refused");
        check(!cells_copy(host, dev, ~size_t(0) - 4, 16, 16, 0, true), "cells_copy overflowing range refused");
        SharedKvPool shared;
        kv.trim(-5, shared);   // clamped, and nothing backed: no pool credit invented
        bool refused = false;
        check(kv.back(4, shared, nullptr, refused, err), "back with no caches is a no-op");
    }

    std::fprintf(stderr, "section: %s\n", "// engine-core 31:");
    // engine-core 31: StagedCopy before init fails fast, never loops or syncs the default stream.
    {
        StagedCopy sc;
        std::string err;
        uint8_t buf[16] = {};
        check(sc.copy(buf, buf, 0, err), "staged copy of zero bytes is a no-op");
        check(!sc.copy(buf, buf, 16, err) && !err.empty(), "staged copy before init refused");
        check(!sc.copy_rows(buf, buf, 16, 2, 16, err), "staged copy_rows before init refused");
        check(!sc.copy_2d(buf, 16, buf, 16, 16, 2, err), "staged copy_2d before init refused");
        check(!sc.wait(err) && !err.empty(), "staged wait before init refused");
        check(!sc.init(-1, 0, 4096, err), "staged init negative device refused");
        check(!sc.init(0, 1, 0, err), "staged init zero piece refused");
        check(!sc.ready(), "failed staged init leaves it unready");
    }

    std::fprintf(stderr, "section: %s\n", "// native-parsing F-14");
    // native-parsing F-14 (RoundArms half): a retry pending when the round drops to one slot
    // must not index class -1 on the next multi-slot round.
    {
        basalt::program::serve::RoundArms arms;
        for (int cycle = 0; cycle < 40; ++cycle) {
            for (int i = 0; i < 37; ++i) {   // past kRefreshRuns: a retry gets armed in here
                (void) arms.first(2);
                arms.observe(10, 1.0);
            }
            check(arms.first(1), "lone slot takes arm 0");
            (void) arms.first(2);   // the F-14 crash site when retry_ was left set
            arms.observe(10, 1.0);
        }
        check(!arms.describe().empty(), "round arms measured both arms");
    }

    std::fprintf(stderr, "section: %s\n", "// engine-core 21:");
    // engine-core 21: concurrent submit/wait/close on one DirectFile.
    {
        std::string path = std::string(
#if defined(BASALT_TEST_TMPDIR)
            BASALT_TEST_TMPDIR
#else
            "/tmp"
#endif
        ) + "/async_lifetime_direct.bin";
        basalt::platform::DirectFile f;
        std::string err;
        check(f.create_rw(path, err), "direct file create");
        void* buf = basalt::platform::DirectFile::alloc_aligned(4096);
        check(buf != nullptr, "aligned buffer");
        std::memset(buf, 0x3c, 4096);
        check(f.write_all(0, buf, 4096, err), "direct file write");
        std::atomic<bool> stop{false};
        std::atomic<uint64_t> submitted{0}, completed{0};
        std::thread submitter([&] {
            std::vector<void*> bufs;
            for (int i = 0; i < 8; ++i) bufs.push_back(basalt::platform::DirectFile::alloc_aligned(4096));
            uint64_t tag = 1;
            while (!stop.load()) {
                // Bound in-flight reads: an unbounded flood starves the waiter's ring lock and
                // grows the overflow queue without limit (seen as a CI timeout), which tests
                // queue growth, not the close race this falsifier is for.
                if (submitted.load() - completed.load() > 512) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    continue;
                }
                std::string e;
                if (f.submit(0, bufs[tag % bufs.size()], 4096, tag, e)) submitted.fetch_add(1);
                ++tag;
            }
            // Buffers are only freed after close() below has quiesced the ring/pool.
            for (void* b : bufs) basalt::platform::DirectFile::free_aligned(b);
        });
        std::thread waiter([&] {
            basalt::platform::Completion out[16];
            while (!stop.load()) {
                const int n = f.wait(out, 16, 50);
                if (n > 0) completed.fetch_add((uint64_t) n);
            }
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        f.close();   // races submitter and waiter on purpose
        stop.store(true);
        f.wake();
        submitter.join();
        waiter.join();
        check(submitted.load() > 0, "concurrent submits were accepted before close");
        std::string e2;
        check(!f.submit(0, buf, 4096, 999, e2), "submit after close refused");
        check(f.wait(nullptr, 1, 0) == 0, "wait with null out refused");
        check(f.open(path, err), "direct file reopens after concurrent close");
        std::memset(buf, 0, 4096);
        check(f.read_all(0, buf, 4096, err), "direct file read after reopen");
        check(static_cast<uint8_t*>(buf)[0] == 0x3c, "direct file contents intact");
        f.close();
        basalt::platform::DirectFile::free_aligned(buf);
        std::remove(path.c_str());
    }

#if !defined(_WIN32)
    std::fprintf(stderr, "section: %s\n", "// engine-core 24:");
    // engine-core 24: terminate reaches grandchildren (own process group), and the stop-child
    // state is atomic under concurrent set/clear.
    {
        basalt::platform::PipedChild child;
        std::string err;
        const bool ok = basalt::platform::spawn_piped(
            {"/bin/sh", "-c", "sleep 30 & echo $!; wait"}, "", child, err);
        check(ok, "spawn piped shell");
        if (ok) {
            char line[64] = {};
            size_t got = 0;
            while (got + 1 < sizeof line) {
                const int64_t r = basalt::platform::pipe_read(child.out_fd, line + got, 1);
                if (r <= 0 || line[got] == '\n') break;
                ++got;
            }
            const long grandchild = std::atol(line);
            check(grandchild > 1, "grandchild pid reported");
            std::atomic<bool> churn{true};
            std::thread toggler([&] {
                while (churn.load()) {
                    basalt::platform::set_stop_child(child.child);
                    basalt::platform::clear_stop_child();
                }
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            churn.store(false);
            toggler.join();
            basalt::platform::clear_stop_child();
            basalt::platform::child_terminate(child.child);
            check(basalt::platform::child_wait(child.child, 5000) >= 0, "child terminated");
            bool dead = false;
            for (int i = 0; i < 100 && grandchild > 1; ++i) {
                if (::kill((pid_t) grandchild, 0) != 0) { dead = true; break; }
                // A zombie is dead: in a container pid 1 may not reap the reparented grandchild,
                // and kill(pid, 0) still succeeds for it.
                char proc_path[64];
                std::snprintf(proc_path, sizeof proc_path, "/proc/%ld/stat", grandchild);
                if (std::FILE* pf = std::fopen(proc_path, "r")) {
                    char buf[256] = {};
                    const size_t n = std::fread(buf, 1, sizeof buf - 1, pf);
                    std::fclose(pf);
                    const char* rp = n > 0 ? std::strrchr(buf, ')') : nullptr;
                    if (rp != nullptr && rp[1] == ' ' && rp[2] == 'Z') { dead = true; break; }
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            check(dead, "grandchild terminated with the group");
            basalt::platform::close_fd(child.in_fd);
            basalt::platform::close_fd(child.out_fd);
            basalt::platform::child_close(child.child);
        }
    }
#endif

    if (g_fail == 0) std::printf("PASS: async lifetime falsifiers\n");
    return g_fail == 0 ? 0 : 1;
}

// Selftest for the optional MAP_SHARED backing of PinnedArena: identity
// check, owner/permission/symlink refusals, and two processes racing first
// creation (phase-5 engine-core highs 10 and 22).
#include "basalt/core/pinned.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#if !defined(_WIN32)
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

int main() {
    // the arena file is made by the arena itself: a path that does not exist yet is the fresh case
    const std::string path_str = basalt::platform::temp_dir() + "/basalt-shared-arena-" +
                                 std::to_string(basalt::platform::process_id());
    const char* path = path_str.c_str();
    std::remove(path);

    int fail = 0;
    const uint64_t bytes = 64u << 10;
    basalt::platform::SharedArenaId arena_id{};
    for (size_t i = 0; i < arena_id.size(); ++i) arena_id[i] = (uint8_t) (0x10 + i);
    const std::vector<uint64_t> no_bounds;
    {
        basalt::core::PinnedArena first(bytes, no_bounds, path, arena_id);
        if (!first.valid()) {
            std::fprintf(stderr, "first shared arena failed: %s\n", first.note.c_str());
            fail = 1;
        } else {
            first.data()[123] = 0x5a;

            basalt::core::PinnedArena second(bytes, no_bounds, path, arena_id);
            if (!second.valid()) {
                std::fprintf(stderr, "second shared arena failed: %s\n", second.note.c_str());
                fail = 1;
            } else if (second.data()[123] != 0x5a) {
                std::fprintf(stderr, "shared mapping did not expose the same bytes\n");
                fail = 1;
            }

            auto wrong_id = arena_id;
            wrong_id[31] ^= 1;   // differs only in the last identity byte
            basalt::core::PinnedArena wrong(bytes, no_bounds, path, wrong_id);
            if (wrong.valid() || wrong.note.find("model identity") == std::string::npos) {
                std::fprintf(stderr, "identity mismatch was not refused: %s\n", wrong.note.c_str());
                fail = 1;
            }

            basalt::core::PinnedArena wrong_size(bytes * 2, no_bounds, path, arena_id);
            if (wrong_size.valid() || wrong_size.note.find("expected") == std::string::npos) {
                std::fprintf(stderr, "size mismatch was not refused: %s\n", wrong_size.note.c_str());
                fail = 1;
            }

            basalt::core::PinnedArena no_id(bytes, no_bounds, path, basalt::platform::SharedArenaId{});
            if (no_id.valid() || no_id.note.find("identity") == std::string::npos) {
                std::fprintf(stderr, "an all-zero identity was not refused: %s\n", no_id.note.c_str());
                fail = 1;
            }
        }
    }

#if !defined(_WIN32)
    // A world-readable arena file is refused: anyone who can write it can
    // corrupt the experts.
    if (chmod(path, 0644) != 0) {
        std::perror("chmod");
        fail = 1;
    } else {
        basalt::core::PinnedArena wide(bytes, no_bounds, path, arena_id);
        if (wide.valid() || wide.note.find("owner-only") == std::string::npos) {
            std::fprintf(stderr, "a 0644 arena was not refused: %s\n", wide.note.c_str());
            fail = 1;
        }
        if (chmod(path, 0600) != 0) fail = 1;
    }
    // A symlink to the arena is refused, never followed.
    const std::string link_str = path_str + "-link";
    std::remove(link_str.c_str());
    if (symlink(path, link_str.c_str()) != 0) {
        std::perror("symlink");
        fail = 1;
    } else {
        basalt::core::PinnedArena via_link(bytes, no_bounds, link_str, arena_id);
        if (via_link.valid() || via_link.note.find("symlink") == std::string::npos) {
            std::fprintf(stderr, "a symlinked arena was not refused: %s\n", via_link.note.c_str());
            fail = 1;
        }
        std::remove(link_str.c_str());
    }
    // Two processes racing first creation: one creates under the lock, the
    // other waits and validates the finished header. Both must succeed and
    // see the same bytes.
    std::remove(path);
    {
        pid_t kids[2];
        for (int i = 0; i < 2; ++i) {
            kids[i] = fork();
            if (kids[i] == 0) {
                basalt::core::PinnedArena arena(bytes, no_bounds, path, arena_id);
                if (!arena.valid()) _exit(2);
                arena.data()[7] = 0x42;
                _exit(0);
            }
        }
        for (int i = 0; i < 2; ++i) {
            int st = 0;
            waitpid(kids[i], &st, 0);
            if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) {
                std::fprintf(stderr, "racing creator %d failed (status %d)\n", i, st);
                fail = 1;
            }
        }
        basalt::core::PinnedArena after(bytes, no_bounds, path, arena_id);
        if (!after.valid() || after.data()[7] != 0x42) {
            std::fprintf(stderr, "arena after the creation race is wrong: %s\n", after.note.c_str());
            fail = 1;
        }
    }
#endif

    if (std::remove(path) != 0) {
        std::perror("remove");
        fail = 1;
    }
    std::printf("pinned_shared_test: %s\n", fail ? "FAILED" : "OK");
    return fail;
}

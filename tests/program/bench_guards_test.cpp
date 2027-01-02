// tests/program/bench_guards_test.cpp - F-18: crafted KL headers, plan-flag injection, temp-dir exclusivity.
#include "basalt/program/bench_guards.hpp"

#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

using namespace basalt::program;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } } while (0)

int main() {
    // a tiny file claiming n_ctx=0xffffffff refuses; a file that holds the tokens reads
    CHECK(kld_chunks_to_read(20, 0xffffffffu, 7, 1, 1) == -1);
    CHECK(kld_chunks_to_read(20 + 3 * 8 * 4, 8, 7, 3, 2) == 2);
    CHECK(kld_chunks_to_read(20 + 3 * 8 * 4, 8, 7, 3, 99) == 3);
    CHECK(kld_chunks_to_read(1000, 8, 0, 3, 1) == -1);        // no vocabulary
    CHECK(kld_chunks_to_read(1000, 8, 7, 3, -1) == -1);       // negative want
    CHECK(kld_chunks_to_read(20 + 8 * 4 - 1, 8, 7, 1, 1) == -1);   // one byte short

    // plan-answer flags: the known quality flags pass, an injected --model and its value are dropped
    const std::vector<std::string> got = filter_quality_flags(
        {"--spec", "5", "--model", "/tmp/evil", "--resident-experts", "--ppl-out", "/tmp/x", "--adapt-swaps", "0"});
    CHECK(got == std::vector<std::string>({"--spec", "5", "--resident-experts", "--adapt-swaps", "0"}));
    CHECK(filter_quality_flags({}).empty());
    CHECK(filter_quality_flags({"--model"}).empty());

    // scratch dirs: created, distinct, and a pre-existing path is never handed back
    const std::string base = std::filesystem::temp_directory_path().string();
    const std::string a = make_unique_temp_dir(base, "basalt-bench-guards-test-");
    const std::string b = make_unique_temp_dir(base, "basalt-bench-guards-test-");
    CHECK(!a.empty() && !b.empty() && a != b);
    CHECK(std::filesystem::is_directory(a) && !std::filesystem::is_symlink(a));
    std::error_code ec;
    std::filesystem::remove_all(a, ec);
    std::filesystem::remove_all(b, ec);
    if (!g_fail) std::printf("bench_guards_test OK\n");
    return g_fail ? 1 : 0;
}

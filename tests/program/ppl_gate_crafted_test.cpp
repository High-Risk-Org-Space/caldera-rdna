// tests/program/ppl_gate_crafted_test.cpp - a crafted KL base header in a tiny file must be refused before it sizes
// any allocation (F-17). Separate binary: the gate is a singleton configured once per process.
#include "basalt/platform/system.hpp"
#include "basalt/program/ppl_gate.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

using basalt::program::PplGate;

int main() {
    const auto dir = std::filesystem::temp_directory_path() /
                     ("basalt-ppl-crafted-" + std::to_string((long long) basalt::platform::process_id()));
    std::filesystem::create_directories(dir);
    const std::string base = (dir / "base.kld").string(), out = (dir / "rows.tsv").string();
    {
        std::ofstream f(base, std::ios::binary);
        f.write("_logits_", 8);
        const uint32_t ctx = 0xffffffffu;   // claims ~16 GB of chunk tokens in a 20-byte file
        const int32_t v = 2000000000, c = 1000000;
        f.write((const char*) &ctx, 4);
        f.write((const char*) &v, 4);
        f.write((const char*) &c, 4);
    }
    PplGate::configure(base, out);
    PplGate& g = PplGate::get();
    int fail = 0;
    if (g.available()) {
        std::printf("FAIL crafted header accepted\n");
        ++fail;
    }
    std::string err;
    const int64_t ids[2] = {1, 2};
    if (g.begin(0, ids, 2, 7, err)) {
        std::printf("FAIL begin on crafted base\n");
        ++fail;
    }
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    if (!fail) std::printf("ppl_gate_crafted_test OK\n");
    return fail ? 1 : 0;
}

// include/basalt/program/bench_guards.hpp - the bench's guards against crafted inputs (F-18): a KL base header is
// proven against the file before it sizes an allocation, plan-answer quality flags are allowlisted before they
// become engine arguments, and scratch directories are created exclusively under an unpredictable name so a
// pre-created symlink at a predictable PID path is never followed or removed.
#pragma once

#include <cstdint>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace basalt::program {

/// Chunks of a KL base that may be read: `want` (<=0: none) bounded by the header's chunk count, or -1 when the
/// header is invalid or claims token bytes the file does not hold. Pure, so a test can drive crafted headers.
inline int64_t kld_chunks_to_read(uint64_t file_bytes, uint32_t n_ctx, int32_t n_vocab, int32_t n_chunk, int64_t want) {
    if (n_ctx < 4 || n_vocab <= 0 || n_chunk < 1 || want < 0) return -1;
    const __int128 tokens = (__int128) 20 + (__int128) n_chunk * n_ctx * 4;
    if (tokens > file_bytes) return -1;
    return want < n_chunk ? want : n_chunk;
}

/// One plan-answer quality flag the bench may apply. The plan answer is engine output influenced by the pack, so
/// only the flags a model's quality gate is known to need pass; anything else (e.g. a replacement --model) is
/// dropped with its value.
inline bool quality_flag_allowed(const std::string& flag) {
    return flag == "--spec" || flag == "--adapt-swaps" || flag == "--peer-adapt-swaps" || flag == "--resident-experts";
}
inline std::vector<std::string> filter_quality_flags(const std::vector<std::string>& flags) {
    std::vector<std::string> out;
    for (size_t i = 0; i < flags.size(); ++i) {
        const std::string& f = flags[i];
        if (f.empty()) continue;
        const bool has_value = i + 1 < flags.size() && flags[i + 1].rfind("--", 0) != 0;
        if (!quality_flag_allowed(f)) {
            if (has_value) ++i;   // drop the unknown flag's value with it
            continue;
        }
        out.push_back(f);
        if (has_value && f != "--resident-experts") out.push_back(flags[++i]);
    }
    return out;
}

/// A fresh scratch directory under `base`: unpredictable suffix, created exclusively (an existing path - a
/// pre-created symlink included - is never reused). Empty on failure. The caller removes only what this returned.
inline std::string make_unique_temp_dir(const std::string& base, const std::string& prefix) {
    std::random_device rd;
    for (int attempt = 0; attempt < 64; ++attempt) {
        const uint64_t r = ((uint64_t) rd() << 32) | rd();
        const std::filesystem::path dir = std::filesystem::path(base) / (prefix + std::to_string(r));
        std::error_code ec;
        if (std::filesystem::create_directory(dir, ec)) return dir.string();
    }
    return {};
}

}  // namespace basalt::program

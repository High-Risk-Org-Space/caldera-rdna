// include/basalt/program/request_limits.hpp - safety caps and strict parsing for request- and pack-controlled sizes.
//
// Every cap here is a safety cap, not a measured product limit: each sits far above the largest legitimate value
// in the tree (named beside it) and exists so a crafted pack or request is refused before it can force an
// allocation, a search, or a queue far larger than any real one. Nothing here knows a GPU or an OS.
#pragma once

#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace basalt::program {

// A pack's vocabulary: the pack-geometry bounds already refuse n_vocab past this in every model family, and the
// largest vocabulary in the tree is 248320 entries (the draft head scores 262144 rows), so this is over 16x
// headroom. It bounds the per-id tables (vector<string> and friends) a tiny crafted vocab.json can force.
inline constexpr size_t kMaxVocabEntries = 4194304;
// Token types are the GGML kinds: 1 normal, 2 unknown, 3 control, 4 user-defined, 5 unused, 6 byte. A value
// past 6 (259 wraps through int8_t to 3, control) manufactures special tokens, so it is refused, not truncated.
inline constexpr int64_t kMaxTokenType = 6;

// One GENT/PROMPT text payload. The HTTP layer already refuses a JSON body past 256 MiB (serve max_payload),
// and a prompt for the largest context in the tree (262144 tokens) is a few MiB of text, so a payload past the
// body cap cannot have come from a legitimate request.
inline constexpr size_t kMaxRequestPayloadBytes = size_t{256} << 20;
// One engine protocol line (a GEN line with every id of a 262144-token context is under 2 MiB; a grammar or
// logit_bias key a few MiB more).
inline constexpr size_t kMaxRequestLineBytes = size_t{64} << 20;
// The reader queue between the input thread and the main loop: backpressure past this, never unbounded growth.
// Legitimate pipelining is a handful of request lines.
inline constexpr size_t kMaxQueuedLineBytes = size_t{256} << 20;
inline constexpr size_t kMaxQueuedLines = 4096;
// Token ids held for later requests (held prompts and unclaimed GENT results together are each capped by count
// already; this caps their bytes: 64 held prompts of a full 262144-token context are 64 MiB of ids).
inline constexpr size_t kMaxHeldPromptIdBytes = size_t{256} << 20;
// Token ids in one request or held prompt (the largest context in the tree is 262144).
inline constexpr size_t kMaxRequestTokens = size_t{4} << 20;
// max_new in one request (bounded by the context in practice, 262144 at most in the tree).
inline constexpr int64_t kMaxRequestNewTokens = int64_t{16} << 20;

/// Whole-string integer parse: no partial values ("20x"), no overflow wrap, no leading '+' or spaces.
/// False leaves `out` untouched.
template <typename Int>
bool parse_int_strict(std::string_view text, Int& out) {
    if (text.empty()) return false;
    Int value{};
    const auto res = std::from_chars(text.data(), text.data() + text.size(), value);
    if (res.ec != std::errc{} || res.ptr != text.data() + text.size()) return false;
    out = value;
    return true;
}

/// Whole-string float parse for a sampling value: decimal notation only (no "nan", "inf", or hex float, which
/// strtof would otherwise accept), no partial values ("1x"). Range and finiteness are the caller's checks.
inline bool parse_float_strict(std::string_view text, float& out) {
    if (text.empty()) return false;
    for (const char c : text) {
        const bool ok = (c >= '0' && c <= '9') || c == '.' || c == 'e' || c == 'E' || c == '-' || c == '+';
        if (!ok) return false;
    }
    const std::string buf(text);
    errno = 0;
    char* end = nullptr;
    const float value = std::strtof(buf.c_str(), &end);
    if (errno == ERANGE || end != buf.c_str() + buf.size()) return false;
    out = value;
    return true;
}

/// `think_close_seq=a,b,c`: at most four non-negative token ids, comma-separated, nothing else.
inline bool parse_think_close_seq(std::string_view text, int32_t (&out)[4], int32_t& count) {
    count = 0;
    if (text.empty()) return false;
    size_t pos = 0;
    for (;;) {
        if (count >= 4) return false;
        const size_t comma = text.find(',', pos);
        const std::string_view part = text.substr(pos, comma == std::string_view::npos ? comma : comma - pos);
        int32_t id = -1;
        if (!parse_int_strict(part, id) || id < 0) return false;
        out[count++] = id;
        if (comma == std::string_view::npos) return true;
        pos = comma + 1;
        if (pos >= text.size()) return false;   // a trailing comma names no id
    }
}

/// The sampling values one request line carries, for range validation apart from the request machinery.
struct SamplingValues {
    float temperature = 0.0f;
    float think_temperature = -1.0f;
    int32_t think_close = -1;
    float top_p = 1.0f;
    int32_t top_k = 0;
    float min_p = 0.0f;
    int32_t penalty_last_n = 0;
    float penalty_repeat = 1.0f;
    float penalty_freq = 0.0f;
    float penalty_present = 0.0f;
    float tfs = 0.0f;
    float typical = 0.0f;
    float top_a = 0.0f;
    float xtc_prob = 0.0f;
    float xtc_thresh = 0.1f;
    float dyna_low = 0.0f;
    float dyna_high = 0.0f;
    float dyna_exp = 1.0f;
    float smooth_factor = 0.0f;
    float smooth_curve = 1.0f;
    float relax = 0.0f;
    int32_t logprobs = -1;
};

/// The first out-of-range sampling value, or nullptr when all are in range. Every check is independent: taking
/// the list-filter or dynamic-temperature branch must not skip the relax/logprobs checks (a request with
/// tfs set, relax=nan and logprobs=999 was once accepted whole). `penalty_window_cap`, `narrow_max` (the
/// sampler list length the filters run on) and `logprobs_max` are the engine's own limits.
inline const char* sampling_range_error(const SamplingValues& v, bool more_samplers, int32_t penalty_window_cap,
                                        int32_t narrow_max, int32_t logprobs_max) {
    if (!std::isfinite(v.temperature) || v.temperature < 0.0f) return "temperature: a number >= 0";
    if (!std::isfinite(v.think_temperature) || v.think_temperature < -1.0f) return "think_temp: a number >= -1";
    if (v.think_close < -1) return "think_close: an integer >= -1";
    if (!(v.top_p > 0.0f && v.top_p <= 1.0f)) return "top_p: 0 < top_p <= 1";
    if (v.top_k < -1) return "top_k: an integer >= 0 (0 or -1 = off)";
    if (!(v.min_p >= 0.0f && v.min_p <= 1.0f)) return "min_p: 0 <= min_p <= 1";
    if (v.penalty_last_n < 0 || v.penalty_last_n > penalty_window_cap)
        return "penalty_last_n: 0 to the engine's penalty window (4096)";
    if (!std::isfinite(v.penalty_repeat) || v.penalty_repeat <= 0.0f) return "penalty_repeat: a number > 0";
    if (!std::isfinite(v.penalty_freq) || !std::isfinite(v.penalty_present))
        return "penalty_freq, penalty_present: numbers";
    if (!std::isfinite(v.tfs) || v.tfs < 0.0f || v.tfs > 1.0f) return "tfs: 0 <= tfs <= 1 (0 or 1 = off)";
    if (!std::isfinite(v.typical) || v.typical < 0.0f || v.typical > 1.0f) return "typ: 0 <= typical <= 1 (0 or 1 = off)";
    if (!std::isfinite(v.top_a) || v.top_a < 0.0f || v.top_a > 1.0f) return "top_a: 0 <= top_a <= 1";
    if (!std::isfinite(v.xtc_prob) || v.xtc_prob < 0.0f || v.xtc_prob > 1.0f) return "xtc_p: 0 <= xtc_p <= 1";
    if (!std::isfinite(v.xtc_thresh) || v.xtc_thresh < 0.0f || v.xtc_thresh > 0.5f) return "xtc_t: 0 <= xtc_t <= 0.5";
    if (!std::isfinite(v.dyna_low) || !std::isfinite(v.dyna_high) || v.dyna_low < 0.0f || v.dyna_high < 0.0f)
        return "dyna_lo, dyna_hi: numbers >= 0";
    if (!std::isfinite(v.dyna_exp) || v.dyna_exp < 0.0f) return "dyna_exp: a number >= 0";
    if (!std::isfinite(v.smooth_factor) || v.smooth_factor < 0.0f) return "sm_f: a number >= 0";
    if (!std::isfinite(v.smooth_curve)) return "sm_c: a number";
    const bool list_filter = (v.tfs > 0.0f && v.tfs < 1.0f) || (v.typical > 0.0f && v.typical < 1.0f) ||
                             v.top_a > 0.0f || v.xtc_prob > 0.0f;
    const bool dynamic_temp = v.dyna_low != v.dyna_high || v.smooth_factor > 0.0f;
    if (!more_samplers && (list_filter || dynamic_temp))
        return "tfs, typ, top_a, xtc_p, dyna_*, sm_f: start the engine with --more-samplers on";
    // the list filters and the dynamic temperature run on the top_k survivors; the wide path (top_k off or
    // over the narrow maximum) does not carry them
    if (list_filter && (v.top_k <= 0 || v.top_k > narrow_max)) return "tfs, typ, top_a, xtc_p: the list filters need top_k 1..64";
    if (dynamic_temp && (v.top_k <= 0 || v.top_k > narrow_max))
        return "dyna_lo/dyna_hi, sm_f: the dynamic temperature needs top_k 1..64";
    if (!(v.relax >= 0.0f && v.relax <= 1.0f)) return "relax: 0..1";
    if (v.logprobs < -1 || v.logprobs > logprobs_max) return "logprobs: 0 to 20 alternatives";
    return nullptr;
}

}  // namespace basalt::program

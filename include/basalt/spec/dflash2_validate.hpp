// include/basalt/spec/dflash2_validate.hpp - entry validation for the DFlash 2 block
// drafter's launch sequences (dflash2_block.hpp), kept free of GPU headers so the
// checks run in cpu-labelled tests. The launch functions abort on a reason here:
// their fixed stack arrays (gs[kWindowSegsMax], WindowSegs::row0) cannot hold
// more segments, and a shape product that overflows int would size launches wrong.
#pragma once

#include "basalt/kernels/window_segs.hpp"

#include <cstdint>

namespace basalt::spec::dflash2 {

/// The shape fields validation needs (mirrors dflash2::Shape).
struct ShapeView {
    int H = 0;
    int n_head = 0, n_kv = 0, head_dim = 0;
    int conv_group = 0;
    int64_t ld_dyn = 0;
    int window = 0;
};

/// One segment's scalar fields plus whether its per-layer cache arrays exist
/// (mirrors dflash2::Seg; the per-layer pointers are checked by the caller).
struct SegView {
    int B = 0;
    int64_t pos = 0;
    int64_t cap = 0;
    int64_t min_pos = 0;
    bool has_k = false, has_v = false;
};

inline const char* validate_shape(const ShapeView& sh) {
    if (sh.H <= 0 || sh.n_head <= 0 || sh.n_kv <= 0 || sh.head_dim <= 0) return "non-positive shape";
    if (static_cast<int64_t>(sh.n_head) * sh.head_dim > INT32_MAX ||
        static_cast<int64_t>(sh.n_kv) * sh.head_dim > INT32_MAX)
        return "attention width overflows int";
    if (sh.conv_group < 0 || (sh.conv_group > 0 && sh.H % sh.conv_group != 0))
        return "conv_group does not divide H";
    if (sh.conv_group > 0 && sh.ld_dyn != 4 * static_cast<int64_t>(sh.H) / sh.conv_group)
        return "ld_dyn is not 4H/conv_group";
    if (sh.window < 0) return "negative window";
    return nullptr;
}

/// nullptr when block_layers may run: S segments fit the fixed arrays, the
/// row offsets partition R rows exactly as the segments' B values say, and
/// every segment's positions/caches are sane.
inline const char* validate_block_layers(int n_layers, const ShapeView& sh, int S,
                                         const SegView* segs, const int* r0, int R,
                                         int64_t cells) {
    if (const char* why = validate_shape(sh)) return why;
    if (n_layers < 0) return "negative n_layers";
    if (S <= 0 || S > kernels::kWindowSegsMax) return "segment count outside [1, kWindowSegsMax]";
    if (!segs || !r0) return "null segments or row offsets";
    if (R <= 0 || cells < 0) return "non-positive rows or negative cells";
    if (r0[0] < 0 || r0[S] != R) return "row offsets do not end at R";
    for (int k = 0; k < S; ++k) {
        const SegView& g = segs[k];
        if (g.B <= 0 || r0[k + 1] - r0[k] != g.B) return "segment rows disagree with row offsets";
        if (g.pos < 0 || g.cap <= 0 || g.min_pos < 0 || g.min_pos > g.pos + g.B)
            return "segment position/capacity out of range";
        if (!g.has_k || !g.has_v) return "segment cache arrays missing";
    }
    return nullptr;
}

inline const char* validate_context_layers(int n_layers, const ShapeView& sh, int n,
                                           bool has_k, bool has_v, int64_t pos, int64_t cap) {
    if (const char* why = validate_shape(sh)) return why;
    if (n_layers < 0 || n <= 0) return "negative layers or non-positive rows";
    if (!has_k || !has_v) return "cache arrays missing";
    if (pos < 0 || cap <= 0) return "position/capacity out of range";
    return nullptr;
}

inline const char* validate_draft_path(int nv, int B, int top_k, int rank, bool pointers_present) {
    if (nv <= 0 || B <= 0 || top_k <= 0 || rank <= 0) return "non-positive draft shape";
    if (!pointers_present) return "null draft buffer";
    return nullptr;
}

}  // namespace basalt::spec::dflash2

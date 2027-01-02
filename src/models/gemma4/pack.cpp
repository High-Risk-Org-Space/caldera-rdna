// src/models/gemma4/pack.cpp - reads the Gemma 4 pack's meta section.
#include "models/gemma4/pack.hpp"

#include "basalt/model/pack_json.hpp"

#include <cmath>
#include <limits>
#include <sstream>

namespace basalt::models::gemma4 {
namespace {

using core::Json;
namespace pack_json = basalt::model::pack_json;

std::vector<bool> bools(const Json* j, bool& ok) {
    std::vector<bool> v;
    if (!j || !j->is_array() || j->count != j->items.size()) {
        ok = false;
        return v;
    }
    for (const Json& x : j->items) {
        if (x.is_number()) v.push_back(x.num() != 0);
        else if (x.type == Json::Type::Bool) v.push_back(x.b);
        else ok = false;
    }
    return v;
}

}  // namespace

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    if (!p.file.open(path, err) || !p.file.load_meta(err)) return false;
    p.tensors.clear();
    p.experts.clear();
    const Json& meta = p.file.meta();
    const Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != "gemma4") {
        err = path + ": not a gemma4 pack";
        return false;
    }
    const Json* kv = meta.get("gguf_kv");
    const Json* tj = meta.get("tensors");
    if (!kv || !kv->is_object() || !tj || !tj->is_object()) {
        err = path + ": meta has no gguf_kv / tensors";
        return false;
    }
    std::string missing;
    auto k = [&](const std::string& s) {
        const Json* j = kv->get("gemma4." + s);
        if (!j && missing.empty()) missing = "gemma4." + s;
        return j;
    };
    auto opt = [&](const std::string& s) { return kv->get("gemma4." + s); };
    // Geometry fields are pack-controlled JSON numbers: every one is read through a checked cast (a number,
    // finite, integral for counts, inside the destination type) so a huge, fractional, negative-wrapping or
    // non-number value is refused here instead of truncating or invoking UB in a bare (int) cast.
    std::string bad;
    auto inum = [&](const std::string& s, int& dst) {
        const Json* j = k(s);
        if (!j) return;
        const double v = j->is_number() ? j->num() : 0.0;
        if (!j->is_number() || !std::isfinite(v) || v != std::floor(v) ||
            v < (double) std::numeric_limits<int>::min() || v > (double) std::numeric_limits<int>::max()) {
            if (bad.empty()) bad = "gemma4." + s;
            return;
        }
        dst = (int) v;
    };
    auto fnum = [&](const std::string& s, float& dst) {
        const Json* j = k(s);
        if (!j) return;
        const double v = j->is_number() ? j->num() : 0.0;
        if (!j->is_number() || !std::isfinite(v) || v < -(double) std::numeric_limits<float>::max() ||
            v > (double) std::numeric_limits<float>::max()) {
            if (bad.empty()) bad = "gemma4." + s;
            return;
        }
        dst = (float) v;
    };
    Geometry& g = p.geo;
    inum("block_count", g.n_layers);
    inum("embedding_length", g.n_embd);
    inum("feed_forward_length", g.n_ff);
    inum("attention.head_count", g.n_head);
    inum("attention.head_count_kv", g.n_kv_swa);
    inum("attention.head_count_kv_full", g.n_kv_full);
    inum("attention.key_length", g.hd_swa);
    inum("attention.key_length_full", g.hd_full);
    inum("attention.sliding_window", g.window);
    if (const Json* j = k("attention.k_eq_v")) {
        if (j->type == Json::Type::Bool) g.k_eq_v = j->b;
        else if (bad.empty()) bad = "gemma4.attention.k_eq_v";
    }
    bool pattern_ok = true;
    g.swa = bools(k("attention.sliding_window_pattern"), pattern_ok);
    if (!pattern_ok && bad.empty()) bad = "gemma4.attention.sliding_window_pattern";
    fnum("attention.layer_norm_rms_epsilon", g.rms_eps);
    fnum("rope.freq_base", g.rope_base);
    fnum("rope.freq_base_swa", g.rope_base_swa);
    fnum("rope.partial_rotary_factor", g.partial_rotary);
    fnum("final_logit_softcapping", g.softcap);
    fnum("embedding_scale", g.embed_scale);
    inum("image_token_id", g.image_token);
    if (const Json* j = k("context_length")) {
        const double v = j->is_number() ? j->num() : 0.0;
        if (!j->is_number() || !std::isfinite(v) || v != std::floor(v) || v < 0 ||
            v > (double) std::numeric_limits<int64_t>::max())
            bad = bad.empty() ? "gemma4.context_length" : bad;
        else
            g.context_length = (int64_t) v;
    }
    if (opt("expert_count")) {
        inum("expert_count", g.n_expert);
        inum("expert_used_count", g.n_used);
        inum("expert_feed_forward_length", g.n_ff_exp);
    }
    if (opt("assistant.block_count")) {
        DrafterGeometry& d = g.drafter;
        d.present = true;
        inum("assistant.block_count", d.n_layers);
        inum("assistant.embedding_length", d.n_embd);
        inum("assistant.feed_forward_length", d.n_ff);
        inum("assistant.attention.head_count", d.n_head);
        inum("assistant.draft_tokens", d.draft_tokens);
        bool dpattern_ok = true;
        d.swa = bools(k("assistant.attention.sliding_window_pattern"), dpattern_ok);
        if (!dpattern_ok && bad.empty()) bad = "gemma4.assistant.attention.sliding_window_pattern";
    }
    if (const Json* t = kv->get("tokenizer.ggml.tokens"))
        g.n_vocab = t->count <= 4194304 ? (int) t->count : 0;
    if (!missing.empty()) {
        err = path + ": meta.gguf_kv lacks " + missing;
        return false;
    }
    if (!bad.empty()) {
        err = path + ": meta.gguf_kv's " + bad + " is not a finite number in range";
        return false;
    }
    if (g.n_layers <= 0 || g.n_layers > 1024 || (int) g.swa.size() != g.n_layers || g.n_vocab <= 0 || g.n_embd <= 0 ||
        g.n_embd > 65536 || g.n_embd % 128 || g.n_ff <= 0 || g.n_ff > 262144 || g.n_head < 1 || g.window <= 0 ||
        g.window > 1048576 || g.n_kv_swa < 0 || g.n_kv_full < 0 || g.hd_swa < 0 || g.hd_full < 0 ||
        g.rms_eps <= 0.f || g.rms_eps > 1.f || g.rope_base <= 0.f || g.rope_base_swa <= 0.f ||
        g.partial_rotary < 0.f || g.partial_rotary > 1.f || g.softcap <= 0.f || g.embed_scale <= 0.f ||
        g.image_token < 0 || g.image_token >= g.n_vocab) {
        err = path + ": meta.gguf_kv's gemma4 geometry is incomplete";
        return false;
    }
    for (int l = 0; l < g.n_layers; ++l) {
        const LayerShape s = g.shape(l);
        if ((s.hd != 256 && s.hd != 512) || s.n_kv < 1 || g.n_head % s.n_kv || g.n_head > kMaxHeads ||
            g.n_head / s.n_kv > kMaxGroup || (g.n_head / s.n_kv & (g.n_head / s.n_kv - 1))) {
            err = path + ": a Gemma 4 attention layout this engine does not run (heads of 256 or 512, at most " +
                  std::to_string(kMaxHeads) + " query heads, a power of two up to " + std::to_string(kMaxGroup) +
                  " per key head)";
            return false;
        }
    }
    if (opt("expert_count") && (g.n_expert < 1 || g.n_expert > 256 || g.n_used < 1 || g.n_used > 16 ||
                                g.n_used > g.n_expert || g.n_ff_exp <= 0 || g.n_ff_exp > 262144 || g.n_ff_exp % 64)) {
        err = path + ": a Gemma 4 expert layout this engine does not run (up to 256 experts, 16 a token, widths of 64s)";
        return false;
    }
    if (g.drafter.present && (g.drafter.n_layers < 1 || g.drafter.n_layers > 1024 ||
                              (int) g.drafter.swa.size() != g.drafter.n_layers || g.drafter.n_embd <= 0 ||
                              g.drafter.n_embd > 65536 || g.drafter.n_embd % 128 || g.drafter.n_ff <= 0 ||
                              g.drafter.n_ff > 262144 || g.drafter.n_head < 1 || g.drafter.n_head > kMaxHeads ||
                              g.drafter.draft_tokens < 1 || g.drafter.draft_tokens > 1024)) {
        err = path + ": the assistant drafter's geometry is incomplete";
        return false;
    }

    p.vision = p.file.range("vision/mmproj");
    if (const Json* hf = meta.get("hf_config"); hf && hf->get("vision_config")) {
        const Json* n = hf->get("vision_config")->get("default_output_length");
        if (n) {
            const double v = n->is_number() ? n->num() : -1.0;
            if (!n->is_number() || !std::isfinite(v) || v != std::floor(v) || v < 0 || v > 65536) {
                err = path + ": hf_config vision default_output_length is not a count in range";
                return false;
            }
            g.image_cells = (int) v;
        }
    }
    for (const auto& [name, t] : tj->members) {
        pack_json::TensorRange tr;
        if (!pack_json::tensor_range(p.file, path, name, t, "gguf", tr, err)) return false;
        TensorRef r;
        r.name = name;
        r.type = tr.type;
        r.shape = std::move(tr.shape);
        r.offset = tr.offset;
        r.bytes = tr.bytes;
        p.tensors.emplace(name, std::move(r));
    }

    if (!g.moe()) return true;
    p.experts_range = p.file.range("experts");
    std::vector<uint8_t> text;
    if (!p.file.read("experts.layout", text, err)) return false;
    std::istringstream in(std::string(text.begin(), text.end()));
    std::string line;
    p.experts.assign((size_t) g.n_layers, ExpertLayer{});
    std::vector<bool> seen((size_t) g.n_layers, false);
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        long long l, gu, dt;
        unsigned long long off, by;
        if (!(ls >> l >> gu >> dt >> off >> by) || l < 0 || l >= g.n_layers || seen[(size_t) l] ||
            !pack_json::expert_region_in_section(off, by, (uint64_t) g.n_expert, p.experts_range.bytes)) {
            err = "experts.layout: bad line '" + line + "' (or its experts run past the experts section)";
            return false;
        }
        p.experts[(size_t) l] = {(int) gu, (int) dt, off, by};
        seen[(size_t) l] = true;
    }
    for (int l = 0; l < g.n_layers; ++l)
        if (!seen[(size_t) l]) {
            err = "experts.layout lists no experts for layer " + std::to_string(l);
            return false;
        }
    return true;
}

}  // namespace basalt::models::gemma4

// src/program/serve/request_parse.cpp - request parse operations.
#include "request.hpp"
#include "basalt/core/progress.hpp"
#include "../cli/tokens.hpp"
#include "logprobs.hpp"
#include "basalt/program/request_limits.hpp"

#include <algorithm>

namespace basalt::program::serve {

Flow Request::parse() {
    runtime_.stop_req.store(false);   // a STOP that arrived between requests is stale
    runtime_.ram_stop.store(false);
    runtime_.err.clear();
    if (!parse_begin()) { std::printf("ERR %s\n", runtime_.err.c_str()); return Flow::error; }   // (batch windows swap the draft K/V)
    geni = runtime_.line.rfind("GENI ", 0) == 0;
    if (!geni && runtime_.line.rfind("GEN ", 0) != 0) {
        std::printf("ERR expected: GEN <max_new> <id,id,...>, GENI <max_new> <file> <id,id,...> or GENT <max_new> <nbytes> + text\n");
        return Flow::next;
    }
    endp = nullptr;
    {
        // Strict, whole-token, safety-capped: an overflowing or partial max_new is refused, never wrapped.
        const char* at = runtime_.line.c_str() + (geni ? 5 : 4);
        const char* gap = std::strchr(at, ' ');
        const std::string_view tok(at, gap ? (size_t) (gap - at) : std::strlen(at));
        int64_t parsed = 0;
        if (!parse_int_strict(tok, parsed) || parsed < 1 || parsed > kMaxRequestNewTokens) {
            std::printf("ERR bad request: max_new\n");
            return Flow::next;
        }
        max_new = parsed;
        endp = const_cast<char*>(at + tok.size());
    }
    // optional sampling keys between max_new and the ids: temperature=F, top_p=F, top_k=N, min_p=F,
    // penalty_last_n=N, penalty_repeat=F, penalty_freq=F, penalty_present=F, seed=N (text requests
    // only).  Absent keys keep today's behavior: greedy, no penalties.
    req_temperature = 0.0f;
    req_think_temperature = -1.0f;
    req_think_close = -1;
    req_think_close_seq[0] = req_think_close_seq[1] = req_think_close_seq[2] = req_think_close_seq[3] = -1;
    req_think_close_seq_n = 0;
    req_top_p = 1.0f;
    req_top_k = 0;    // absent: no top-k limit (the whole vocabulary)
    req_seed = 0;
    req_seed_given = false;   // absent: a seed from the clock
    req_min_p = 0.0f;
    req_penalty_repeat = 1.0f;
    req_penalty_freq = 0.0f;
    req_penalty_present = 0.0f;
    req_penalty_last_n = 0;
    // the horde/koboldcpp filters (tfs/typical/top_a/xtc) and the temperature stage (dynatemp + smoothing):
    // every one off by default; dynatemp is off while dyna_low == dyna_high
    req_tfs = 0.0f;
    req_typical = 0.0f;
    req_top_a = 0.0f;
    req_xtc_prob = 0.0f;
    req_xtc_thresh = 0.1f;
    req_dyna_low = 0.0f;
    req_dyna_high = 0.0f;
    req_dyna_exp = 1.0f;
    req_smooth_factor = 0.0f;
    req_smooth_curve = 1.0f;
    req_bias_present = false;
    req_reply = -1;         // reply=N: the ids past the first N are the reply this request continues, the server's close tokens included
    req_gprompt = -1;       // gprompt=N: the first N ids are the prompt, the rest tokens the request has already generated
    req_cvec = 1;   // cvec=0|1: a loaded control vector for this request (on when absent)
    req_relax = default_relax();   // relax=P: this request's --relaxed-drafting (0 = exact)
    // ppl=K [ppl_t=T]: quality gate (basalt/program/ppl_gate.hpp) - chunk K of --ppl-base, the rest of
    // the chunk teacher-forced through verify windows of T tokens, every token committed
    req_ppl = -1;
    req_ppl_t = 3;
    // score=N [score_top=K]: the ids are a token stream scored from position N on (basalt/program/ppl_gate.hpp)
    req_score = -1;
    req_score_top = 20;
    req_logprobs = -1;   // logprobs=K (0..20): each sent pick's log probability and the row's K likeliest tokens
    req_clip = 0;   // clip=1 (GENT): max_new is a cap, cut to the room the context leaves after the prompt
    auto req_script_filter = runtime_.o.script_filter;
    // Every known key's value is parsed strictly and whole: atoi/atoll overflow was undefined behaviour, a
    // partial value ("temperature=1x") was accepted, and seed wrapped. A bad value refuses the request.
    // Unknown keys stay ignored on purpose: the protocol tolerates keys a newer server sends an older engine
    // (cvec= is the standing example), and an unknown key cannot size anything.
    const char* bad_key = nullptr;
    if (endp != nullptr) {   // GENI takes the same keys (image requests were always greedy); its
                             // embedding file path is the first token without an =
        for (;;) {
            while (*endp == ' ') ++endp;
            const char* start = endp;
            while (*endp != '\0' && *endp != ' ') ++endp;
            if (endp == start) break;
            const std::string tok(start, (size_t) (endp - start));
            const size_t eq = tok.find('=');
            if (eq == std::string::npos) { endp = const_cast<char*>(start); break; }
            const std::string key = tok.substr(0, eq);
            const std::string_view val(tok.data() + eq + 1, tok.size() - eq - 1);
            float fv = 0.0f;
            auto need_float = [&]() { return parse_float_strict(val, fv); };
            if (key == "logit_bias") { req_bias_text = tok.substr(eq + 1); req_bias_present = true; }
            else if (key == "grammar") req_grammar_text = tok.substr(eq + 1);
            else if (key == "script_filter") {
                if (val == "off") req_script_filter = basalt::program::CommonOptions::ScriptFilter::off;
                else if (val == "auto") req_script_filter = basalt::program::CommonOptions::ScriptFilter::auto_mode;
                else if (val == "ban-cjk") req_script_filter = basalt::program::CommonOptions::ScriptFilter::ban_cjk;
                else { std::printf("ERR script_filter: expected off, auto, or ban-cjk\n"); return Flow::next; }
            }
            else if (key == "reply") { if (!parse_int_strict(val, req_reply) || req_reply < -1) bad_key = "reply"; }
            else if (key == "gprompt") { if (!parse_int_strict(val, req_gprompt) || req_gprompt < -1) bad_key = "gprompt"; }
            else if (key == "cvec") { if (!parse_int_strict(val, req_cvec) || (req_cvec != 0 && req_cvec != 1)) bad_key = "cvec"; }
            else if (key == "temperature") { if (!need_float()) bad_key = "temperature"; else req_temperature = fv; }
            else if (key == "think_temp") { if (!need_float()) bad_key = "think_temp"; else req_think_temperature = fv; }
            else if (key == "think_close") { if (!parse_int_strict(val, req_think_close)) bad_key = "think_close"; }
            else if (key == "think_close_seq") {
                if (!parse_think_close_seq(val, req_think_close_seq, req_think_close_seq_n)) bad_key = "think_close_seq";
            }
            else if (key == "top_p") { if (!need_float()) bad_key = "top_p"; else req_top_p = fv; }
            else if (key == "top_k") { if (!parse_int_strict(val, req_top_k)) bad_key = "top_k"; }
            else if (key == "min_p") { if (!need_float()) bad_key = "min_p"; else req_min_p = fv; }
            else if (key == "penalty_last_n") { if (!parse_int_strict(val, req_penalty_last_n)) bad_key = "penalty_last_n"; }
            else if (key == "penalty_repeat") { if (!need_float()) bad_key = "penalty_repeat"; else req_penalty_repeat = fv; }
            else if (key == "penalty_freq") { if (!need_float()) bad_key = "penalty_freq"; else req_penalty_freq = fv; }
            else if (key == "penalty_present") { if (!need_float()) bad_key = "penalty_present"; else req_penalty_present = fv; }
            else if (key == "tfs") { if (!need_float()) bad_key = "tfs"; else req_tfs = fv; }
            else if (key == "typ") { if (!need_float()) bad_key = "typ"; else req_typical = fv; }
            else if (key == "top_a") { if (!need_float()) bad_key = "top_a"; else req_top_a = fv; }
            else if (key == "xtc_p") { if (!need_float()) bad_key = "xtc_p"; else req_xtc_prob = fv; }
            else if (key == "xtc_t") { if (!need_float()) bad_key = "xtc_t"; else req_xtc_thresh = fv; }
            else if (key == "dyna_lo") { if (!need_float()) bad_key = "dyna_lo"; else req_dyna_low = fv; }
            else if (key == "dyna_hi") { if (!need_float()) bad_key = "dyna_hi"; else req_dyna_high = fv; }
            else if (key == "dyna_exp") { if (!need_float()) bad_key = "dyna_exp"; else req_dyna_exp = fv; }
            else if (key == "sm_f") { if (!need_float()) bad_key = "sm_f"; else req_smooth_factor = fv; }
            else if (key == "sm_c") { if (!need_float()) bad_key = "sm_c"; else req_smooth_curve = fv; }
            else if (key == "seed") {
                uint64_t seed = 0;
                if (!parse_int_strict(val, seed)) bad_key = "seed";
                else { req_seed = seed; req_seed_given = true; }
            }
            else if (key == "relax") { if (!need_float()) bad_key = "relax"; else req_relax = fv; }
            else if (key == "logprobs") { if (!parse_int_strict(val, req_logprobs)) bad_key = "logprobs"; }
            else if (key == "clip") { if (!parse_int_strict(val, req_clip) || (req_clip != 0 && req_clip != 1)) bad_key = "clip"; }
            else if (key == "ppl") { if (!parse_int_strict(val, req_ppl) || req_ppl < -1) bad_key = "ppl"; }
            else if (key == "ppl_t") { if (!parse_int_strict(val, req_ppl_t) || req_ppl_t < 1) bad_key = "ppl_t"; }
            else if (key == "score") { if (!parse_int_strict(val, req_score) || req_score < -1) bad_key = "score"; }
            else if (key == "score_top") { if (!parse_int_strict(val, req_score_top) || req_score_top < 1) bad_key = "score_top"; }
            if (bad_key != nullptr) {
                std::printf("ERR bad request: %s value\n", bad_key);
                return Flow::next;
            }
        }
    }

    // a sampling value out of range is refused, never changed (the server refuses it first: config.checked_sampling);
    // every check is independent, so the list-filter branch cannot skip relax/logprobs
    const SamplingValues sampling{req_temperature, req_think_temperature, req_think_close, req_top_p, req_top_k,
                                  req_min_p, req_penalty_last_n, req_penalty_repeat, req_penalty_freq,
                                  req_penalty_present, req_tfs, req_typical, req_top_a, req_xtc_prob, req_xtc_thresh,
                                  req_dyna_low, req_dyna_high, req_dyna_exp, req_smooth_factor, req_smooth_curve,
                                  req_relax, req_logprobs};
    if (const char* bad = sampling_range_error(sampling, runtime_.o.more_samplers, runtime_.kPenaltyWindowCap,
                                               basalt::kernels::kSamplerNarrowMax, kMaxTopLogprobs)) {
        std::printf("ERR sampling %s\n", bad);
        return Flow::next;
    }

    if (req_bias_present) {
        std::string bias_error;
        const bool slots_ok = runtime_.o.batch <= 0 || runtime_.slot_logit_bias();
        if (!slots_ok) bias_error = "continuous batching is not supported";
        const bool ok = slots_ok && basalt::core::parse_logit_bias(req_bias_text, (int) runtime_.n_vocab, req_bias, bias_error);
        if (!ok) { std::printf("ERR logit_bias: %s\n", bias_error.c_str()); return Flow::next; }
    }

    if (geni && endp != nullptr) {
        while (*endp == ' ') ++endp;
        char* gap = std::strchr(endp, ' ');
        if (gap != nullptr) { emb_path.assign(endp, (size_t) (gap - endp)); endp = gap; }
    }

    ids_ok = false;
    from_text = false;   // the ids came from a GENT request's text
    if (endp != nullptr) {
        while (*endp == ' ') ++endp;
        if (*endp == '@') {
            uint64_t seq = 0;
            std::lock_guard<std::mutex> lk(runtime_.gent_mu);
            const auto it = parse_int_strict(std::string_view(endp + 1), seq) ? runtime_.gent_ids.find(seq)
                                                                              : runtime_.gent_ids.end();
            if (it != runtime_.gent_ids.end()) {
                ids.assign(it->second.begin(), it->second.end());
                runtime_.gent_ids.erase(runtime_.gent_ids.begin(), std::next(it));
                ids_ok = from_text = true;
            } else {
                pe = "the tokenized prompt is gone";
            }
        } else if (*endp == '#') {   // a prompt held by handle, then the ids this request adds after it
            const char* plus = std::strchr(endp + 1, '+');
            uint64_t handle = 0;
            const bool handle_ok = parse_int_strict(
                std::string_view(endp + 1, plus ? (size_t) (plus - (endp + 1)) : std::strlen(endp + 1)), handle);
            char* after = const_cast<char*>(plus ? plus : endp + std::strlen(endp));
            std::lock_guard<std::mutex> lk(runtime_.gent_mu);
            const auto it = handle_ok ? runtime_.prompts.find(handle) : runtime_.prompts.end();
            if (it == runtime_.prompts.end()) {
                pe = "the held prompt is gone";
            } else {
                ids.assign(it->second.ids.begin(), it->second.ids.end());
                std::vector<int64_t> more;
                ids_ok = *after != '+' || cli::parse_i64_list(after + 1, more, pe);
                // what follows the held prompt is the reply so far, unless reply=N says it began earlier (the held
                // prompt of a pass after a thinking budget holds the reply before the pass)
                if (!more.empty() && req_reply < 0) req_reply = (int64_t) it->second.ids.size();
                ids.insert(ids.end(), more.begin(), more.end());
            }
        } else {
            ids_ok = cli::parse_i64_list(endp, ids, pe);
        }
    }
    if (ids_ok && ids.size() > kMaxRequestTokens) { ids_ok = false; pe = "prompt has too many tokens"; }
    if (max_new < 1 || endp == nullptr || (geni && emb_path.empty()) || !ids_ok || ids.empty()) {
        const char* why = !pe.empty() ? pe.c_str() : (max_new >= 1 && ids_ok && ids.empty() ? "prompt is empty" : "max_new");
        std::printf("ERR bad request: %s\n", why);
        return Flow::next;
    }
    n = (int64_t) ids.size();

    if (!req_grammar_text.empty() && runtime_.grammar_vocab) {
        std::string gerr;
        gguard = std::make_unique<basalt::program::grammar::Guard>(*runtime_.grammar_vocab);
        const size_t gp = req_gprompt > 0 && (size_t) req_gprompt < ids.size() ? (size_t) req_gprompt : ids.size();
        if (!gguard->begin(req_grammar_text, ids.data(), gp, gerr)) gguard.reset();
        else if (gp < ids.size() && gguard->on()) {
            const std::vector<int32_t> done(ids.begin() + (std::ptrdiff_t) gp, ids.end());
            constexpr int kScanChunk = 4096;
            bool bad = false;
            for (int off = 0; off < (int) done.size(); off += kScanChunk) {
                const int n_chunk = (std::min)(kScanChunk, (int) done.size() - off);
                if (gguard->scan(done.data() + off, n_chunk, 0) >= 0) {
                    bad = true;
                    break;
                }
                basalt::core::progress_beat();
            }
            if (bad) {
                gerr = "the tokens already generated do not satisfy the grammar";
                gguard.reset();
            }
        }
        else if (!gguard->on()) gguard.reset();
        if (!gerr.empty()) { std::printf("ERR grammar: %s\n", gerr.c_str()); return Flow::next; }
    } else if (!req_grammar_text.empty()) {
        basalt::log::warn("basalt grammar", "the request has a grammar but this engine runs with --grammar off; ignored");
    }
    size_t sg_start = ids.size() > 512 ? ids.size() - 512 : 0;
    uint16_t sys_scripts = 0;
    if (runtime_.o.turn_token >= 0) {
        for (size_t i = ids.size(); i-- > 0;) {
            if (ids[i] != runtime_.o.turn_token) continue;
            const int64_t next = (i + 1 < ids.size()) ? ids[i + 1] : -1;
            if ((runtime_.o.reply_role_token >= 0 && next == runtime_.o.reply_role_token) ||
                (runtime_.o.system_role_token >= 0 && next == runtime_.o.system_role_token))
                continue;
            sg_start = i;
            break;
        }
        if (runtime_.o.system_role_token >= 0 && runtime_.script_vocab) {
            for (size_t i = 0; i + 1 < ids.size(); ++i) {
                if (ids[i] != runtime_.o.turn_token || ids[i + 1] != runtime_.o.system_role_token) continue;
                size_t sys_end = ids.size();
                for (size_t j = i + 2; j < ids.size(); ++j) {
                    if (ids[j] == runtime_.o.turn_token) { sys_end = j; break; }
                }
                sys_scripts |= runtime_.script_vocab->prompt_scripts(ids.data() + i, sys_end - i);
            }
        }
    }
    script_guard.begin(req_script_filter, runtime_.script_vocab.get(), ids.data() + sg_start, ids.size() - sg_start,
                       sys_scripts);

    grammar_resamples = 0;
    grammar_dead = false;
    runtime_.req_imgs.clear();
    if (geni && !runtime_.o.vision) { std::printf("ERR this engine was started without --vision or --vision-external\n"); return Flow::next; }

    return Flow::proceed;
}

}  // namespace basalt::program::serve

// include/basalt/models/qwen4exp/decode/draft_step_checks.hpp - host-only decisions the qwen4exp draft paths
// must get right before any device work: a cooperative grid is never launched ordinarily, a draft step that
// never wrote its token is never returned as that token, and a dflash2 draft's anchor/position are inside
// the vocabulary and the int32 position range the kernels index with.
#pragma once

#include <cstdint>

namespace basalt::core {

/// Whether a grid whose blocks wait on each other may launch: only cooperatively, and only when the
/// cooperative-launch attribute query succeeded and reported support. Anything else refuses; launching
/// the same grid ordinarily can leave non-resident blocks unrun while resident blocks spin on them.
enum class CoopLaunch { Cooperative, Refuse };
inline CoopLaunch coop_launch_decision(bool query_ok, int cooperative) {
    return query_ok && cooperative != 0 ? CoopLaunch::Cooperative : CoopLaunch::Refuse;
}

/// What a finished MTP draft step means. A written token (>= 0) is accepted. The -1 sentinel after the
/// stream ended means the step never arrived: step 0 has no draft to return and a non-conditional step
/// was launched explicitly, so both fail; a conditional step past the first may legitimately be skipped
/// by the device-side cutoff, so the chain truncates there instead.
enum class MtpStep { Accept, Truncate, Fail };
inline MtpStep mtp_step_outcome(int step, bool conditional, int32_t token) {
    if (token >= 0) return MtpStep::Accept;
    return conditional && step >= 1 ? MtpStep::Truncate : MtpStep::Fail;
}

/// Whether a dflash2 draft may run at all (graph or eager): the anchor is a vocabulary id the embedding
/// gather can read, and every position pos .. pos+block (the window's hi) fits the int32 cells the
/// kernels index rings with. A position behind the committed window is not refused here; it only keeps
/// the draft off the unclamped graph path, which the caller gates separately.
inline bool dflash2_draft_args_ok(int32_t anchor, int64_t pos, int64_t block, int64_t n_vocab) {
    return block >= 1 && n_vocab >= 1 && anchor >= 0 && (int64_t) anchor < n_vocab && pos >= 0 &&
           pos <= (int64_t) INT32_MAX - block;
}

}  // namespace basalt::core

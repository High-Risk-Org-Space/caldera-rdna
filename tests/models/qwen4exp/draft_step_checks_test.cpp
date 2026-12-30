// tests/models/qwen4exp/draft_step_checks_test.cpp - the qwen4exp HIP trio's host decisions: a cooperative
// grid refuses instead of launching ordinarily when support is absent or unproven, an MTP step that never
// wrote its token fails (or truncates only a skipped conditional step), and a dflash2 draft refuses a
// negative/overflowing position or an out-of-vocabulary anchor before any device work (host only).
#include "basalt/models/qwen4exp/decode/draft_step_checks.hpp"

#include <cstdio>

using namespace basalt::core;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

int main() {
    // cooperative launch: only a successful query reporting support may launch, and only cooperatively
    check(coop_launch_decision(true, 1) == CoopLaunch::Cooperative, "cooperative support reported: launch cooperatively");
    check(coop_launch_decision(true, 0) == CoopLaunch::Refuse, "no cooperative support: refuse, never launch ordinarily");
    check(coop_launch_decision(false, 0) == CoopLaunch::Refuse, "attribute query failed: refuse");
    check(coop_launch_decision(false, 1) == CoopLaunch::Refuse, "attribute query failed with a stale value: refuse");

    // MTP sentinel: -1 is "never arrived", never a draft token
    check(mtp_step_outcome(0, false, 42) == MtpStep::Accept, "step 0 wrote a token: accept");
    check(mtp_step_outcome(0, false, -1) == MtpStep::Fail, "step 0 never arrived (non-conditional): fail, not draft -1");
    check(mtp_step_outcome(0, true, -1) == MtpStep::Fail, "step 0 never arrived (conditional): fail, not draft -1");
    check(mtp_step_outcome(2, false, -1) == MtpStep::Fail, "launched step 2 never arrived: fail");
    check(mtp_step_outcome(2, true, -1) == MtpStep::Truncate, "conditional step 2 skipped by the cutoff: truncate");
    check(mtp_step_outcome(2, true, 7) == MtpStep::Accept, "conditional step 2 wrote a token: accept");

    // dflash2 anchor/position: refused before the eager path can index with them
    const int64_t block = 16, vocab = 248320;
    check(dflash2_draft_args_ok(0, 0, block, vocab), "anchor 0 at position 0");
    check(dflash2_draft_args_ok((int32_t) vocab - 1, 100000, block, vocab), "last anchor id at a large position");
    check(!dflash2_draft_args_ok(-1, 0, block, vocab), "anchor -1 refused");
    check(!dflash2_draft_args_ok((int32_t) vocab, 0, block, vocab), "anchor at the vocabulary size refused");
    check(!dflash2_draft_args_ok(0, -8, block, vocab), "position -8 refused");
    check(!dflash2_draft_args_ok(0, INT32_MAX, block, vocab), "position INT32_MAX refused (pos+block wraps)");
    check(dflash2_draft_args_ok(0, (int64_t) INT32_MAX - block, block, vocab), "largest position whose window fits int32");
    check(!dflash2_draft_args_ok(0, (int64_t) INT32_MAX - block + 1, block, vocab), "one past that position refused");
    check(!dflash2_draft_args_ok(0, 0, 0, vocab) && !dflash2_draft_args_ok(0, 0, block, 0), "no block or no vocabulary refused");
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}

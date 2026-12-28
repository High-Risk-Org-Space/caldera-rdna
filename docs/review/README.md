# Line-by-line review — caldera-rdna

Static review of every inventoried function in `docs/codegraph/functions.jsonl`
(25,154 functions), subsystem by subsystem, riskiest first. Nothing was built,
run, or executed; no model packs were downloaded. Every finding quotes exact
source lines with `file:line`; anything needing runtime proof is marked
unverified with the exact test that would settle it. Prior findings in
`SECURITY-REVIEW.md` are cross-referenced, not repeated.

Note on checkout: reviewers read the tree as checked out
(`bot/muse/codegraph-security-review` @ e1ce410, the codegraph branch merged
to `dev` via PR #1); line numbers refer to that tree.

## Coverage ledger

| Batch | Scope | Reviewed / total |
|---|---|---|
| 1 | serve, serve/api, serve/util, serve/engine, serve/models | 1,358 / 1,358 |
| 2 | tools/convert, engine/program, engine/artifact, engine/model | 2,755 / 2,755 |
| 3 | engine/core, platform, gpu, vision, dense, diffusion, spec, audio, ngram, log/protocol | 2,610 / 2,610 |
| 4 | engine/kernels, engine/prefill | 2,898 / 2,898 (3 boundary functions read by both halves) |
| 5 | engine/models/* (all families) | 8,297 / 8,297 |
| 6 | tools, scripts, cmake, root, serve/web | 1,055 / 1,087 (32 vendored `marked.js` functions excluded by design) |
| 7 | all tests | 6,149 / 6,149 |
| **Total** | | **25,122 / 25,154 reviewed; 32 excluded (vendored)** |

Reviewed + excluded = 25,154 = inventory total. Extra uninventoried code was
also read where found (e.g. test `main`s and registered test files with zero
inventoried functions, declaration-only headers, non-function build files);
those are noted in the batch files and do not change the denominator.

Honest method limits, stated per batch: Python reviewed function-by-function;
large C++/CUDA areas were read with machine extraction of every function body
plus pattern scans and manual reading of host/runtime paths and kernel guards —
deep kernel math was checked for bounds/guards/divergence, not re-proven
numerically. The codegraph inventory itself misses some template/macro
definitions; issues found in uninventoried definitions are labelled as such.

## How to read

- Per-subsystem files: every function accounted for by name with a one-line
  verdict; trivial functions grouped per file.
- `FINDINGS.md`: consolidated register, severity-ordered themes, top items.
- Severity: critical = memory corruption / silent wrong results on plausible
  paths; high = crash, OOB, deadlock, or security boundary failure; medium =
  correctness/robustness under narrower conditions; low/info = hygiene.

## Files

- [FINDINGS.md](FINDINGS.md) — consolidated register
- [batch1/serve-core-findings.md](batch1/serve-core-findings.md)
- [batch1/serve-core.md](batch1/serve-core.md)
- [batch1/serve-engine-models-findings.md](batch1/serve-engine-models-findings.md)
- [batch1/serve-engine-models.md](batch1/serve-engine-models.md)
- [batch2/convert-a-findings.md](batch2/convert-a-findings.md)
- [batch2/convert-a.md](batch2/convert-a.md)
- [batch2/convert-b-findings.md](batch2/convert-b-findings.md)
- [batch2/convert-b.md](batch2/convert-b.md)
- [batch2/native-parsing-findings.md](batch2/native-parsing-findings.md)
- [batch2/native-parsing.md](batch2/native-parsing.md)
- [batch3/engine-core-findings.md](batch3/engine-core-findings.md)
- [batch3/engine-core.md](batch3/engine-core.md)
- [batch3/engine-misc-findings.md](batch3/engine-misc-findings.md)
- [batch3/engine-misc.md](batch3/engine-misc.md)
- [batch4/kernels-a-findings.md](batch4/kernels-a-findings.md)
- [batch4/kernels-a.md](batch4/kernels-a.md)
- [batch4/kernels-b-prefill-findings.md](batch4/kernels-b-prefill-findings.md)
- [batch4/kernels-b-prefill.md](batch4/kernels-b-prefill.md)
- [batch5/models-a.md](batch5/models-a.md)
- [batch5/models-b.md](batch5/models-b.md)
- [batch5/qwen4exp-a.md](batch5/qwen4exp-a.md)
- [batch5/qwen4exp-b.md](batch5/qwen4exp-b.md)
- [batch6/tools-ui-build.md](batch6/tools-ui-build.md)
- [batch7/tests-native-a.md](batch7/tests-native-a.md)
- [batch7/tests-native-b.md](batch7/tests-native-b.md)
- [batch7/tests-serve.md](batch7/tests-serve.md)

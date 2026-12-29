# Consolidated findings register — caldera-rdna line-by-line review

Per-batch detail (quoted evidence, impact, fix, exact unverified test) lives in
the batch files. Counts below are as reported per batch; cross-batch themes are
deduped here. `SECURITY-REVIEW.md` items are not repeated.

## Findings by batch

| Batch | Findings | Critical | High | Medium | Low/Info |
|---|---|---|---|---|---|
| 1a serve core | 62 | 0 | 1 | 10 | 51 |
| 1b serve engine/models | 46 | 0 | 0 | 14 | 32 |
| 2a convert A | 17 | 0 | 2 | 7 | 8 |
| 2b convert B | 18 | 0 | 1 | 10 | 7 |
| 2c native parsing | 35 | 0 | 7 | 16 | 12 |
| 3a engine core | 63 | 9 | 23 | 26 | 5 |
| 3b engine misc | 35 | 0 | 9 | 17 | 9 |
| 4a kernels A | 32* | 0 | 7 | 15 | 10 |
| 4b kernels B + prefill | 33 | 0 | 7 | 13 | 13 |
| 5a qwen4exp A | 28 | 0 | 3 | 20 | 5 |
| 5b qwen4exp B | 16 | 0 | 3 | 9 | 4 |
| 5c models A | 15 | 0 | 3 | 10 | 2 |
| 5d models B | (in-file) | 0 | several | — | — |
| 6 tools/UI/build | 27 | 0 | 3 | ~12 | rest |
| 7a serve tests | 16 | 0 | 2 | 8 | 6 |
| 7b native tests A | 12 | 0 | 3 | 7 | 2 |
| 7c native tests B | 13 | 0 | 3 | 7 | 3 |

*Batch 4a reported "30 total — 7 High, 15 Medium, 10 Low" (sums to 32);
the severity split is used here and the discrepancy is flagged, not hidden.

## Cross-cutting themes (deduped)

1. **Pack-file trust.** Tensor/expert offsets+bytes accepted without section
   bounds in inkling2, hy4flash, mistral5, museglimmer, glm5next (deepseek41
   already validates — the fix exists in one family, missing in others);
   GGUF element-count overflow; pack-controlled vocab sizes driving multi-GB
   allocations; geometry parsed via double→int casts.
2. **Unchecked GPU API results.** Bare cuda/hip statements throughout kernels,
   models, prefill and tests (1,499 in tests alone): failed launches/copies
   leave stale buffers that then pass A/B tests or get served as results.
   HIP branches are systematically less checked than CUDA twins.
3. **Silent fallbacks.** Unsupported shapes/types/arches no-op or truncate
   instead of erroring (kernels, dense, diffusion, converters dropping
   unmapped tensors, unknown GGUF arch converted as qwen4exp).
4. **HIP/RDNA divergence.** Wave32 assumed everywhere without compile-time
   assert; cooperative-launch fallback can deadlock; fake CUDART_VERSION
   disables batched memcpy and breaks peer-copy verification on HIP;
   37% of native tests never build on AMD; sm_120 numeric gate misfires on
   gfx parts.
5. **Async lifetime.** Pageable host buffers passed to async copies then
   freed; deferred checkpoint copies invisible to finish() (host UAF);
   staging slots reused after failed event sync; static scratch realloc UAF.
6. **Request-surface DoS.** Embeddings `dimensions` unbounded (~8 GB from one
   request); GBNF recursion + repetition expansion; monitor dumps whole
   256 MiB request before truncating; unbounded queues/threads.
7. **Converter integrity.** weight_map path traversal (one path deletes the
   traversed file), trust_remote_code=True in qwen4_expert_stats, mtp_fetch
   hash verification dropped on pinned-revision 404 fallback, duplicate-alias
   offset shifting silently corrupting whole packs.
8. **Test execution gaps.** Assertion quality is high where tests run; the
   risk is tests not running: dead web suites, silent-skip-as-pass, orphan
   files, CUDA-only registration, real-pack gating, golden fixtures with no
   generator.

## Top 10 to fix first

1. Engine core criticals (batch 3a): deferred-save UAF, ExpertCache admit into
   shrunk tail, PeerExperts raise on failed plan, staging-slot reuse after
   failed sync — memory corruption / wrong experts on plausible paths.
2. `serve/api/embeddings.py:50` unbounded dimensions — one-request OOM. Status 2026-12-29: fixed in PR #9 (https://github.com/High-Risk-Org-Space/caldera-rdna/pull/9) — dimensions capped at 8192, inputs at 1024, total values at 1,048,576, hook output checked; regression test `serve/tests/test_embeddings_bounds.py`.
3. Pack offset/bytes section bounds across model families (theme 1).
4. qwen4exp HIP cooperative-launch silent fallback → deadlock
   (`dec_moe_vram.cu:13`); MTP sentinel draft token; dflash2 negative-pos OOB.
5. PLE size-check integer wrap + modulo by unvalidated vocab (qwen4exp B).
6. GBNF parser recursion/expansion DoS from request grammar. Status 2026-12-29: fixed in PR #10 (https://github.com/High-Risk-Org-Space/caldera-rdna/pull/10) — request GBNF capped at 64 KiB, 256 nested groups, 4096 rules and an estimated 1,048,576 expanded rule elements (`serve/api/grammar.py` `check_gbnf`, regression test `serve/tests/test_gbnf_bounds.py`); native parser backstop caps (256 depth, 100,000 rules, 16,777,216 elements, repetition charged the elements copied) with cases in `tests/program/grammar_test.cpp`, native compile/run proof pending test wiring (item 10).
7. weight_map traversal + delete; trust_remote_code in converters.
8. deepseek41 KV restore OOB device write from oversized parked conversation.
9. Kernel arch-dispatch caching across mixed gfx11+gfx12 devices; unguarded
   device index into [64] arrays; expert ids as unchecked smem atomic indices.
10. Test wiring: make HIP actually build/run the portable suite, kill
    skip-as-pass, register orphan suites — otherwise fixes above can't be
    proven on AMD.

## Recommended fix order

Request-surface and pack-parsing bounds first (externally reachable), then
engine-core lifetime/cache criticals, then HIP divergence + unchecked-result
sweep (one shared checked-launch helper), then converter integrity, then
test-wiring so each fix lands with a running AMD test. Dedupe copied family
code where a validated pattern already exists in one family (deepseek41 pack
validation, exl3_checkpoint extents, inkling2 launch checking).

# Remaining-Highs ledger — phase 5

Every High finding from the batch files (`docs/review/batch*/`), enumerated
2026-12-31 against `dev` 7772b17, with its disposition. Later theme workers
update the Status column and the counts; the total must always reconcile:
open = theme 1 + 2 + 3 + 4 + 5 + 6 (27 listed = 4 + 23 after theme 4; theme 6
lists 23 with kernels-a F3 already closed, so 26 distinct open then, and 22
distinct open after theme 5: theme 6 only).

Denominator note: the batch files contain **89** Highs. The FINDINGS.md
batch table sums to 88 because it records batch 5c (models A) as 3 Highs;
`batch5/models-a.md` actually lists four (F1, F2, F4, F5). The 89 here is
the enumerated count, not the table sum.

## Counts

| | Count |
|---|---|
| Highs enumerated | 89 |
| Closed before phase 4 | 29 |
| Open at phase 4 start | 60 |
| Open after theme 1 | 47 |
| Open after theme 2 | 41 |
| Open after theme 3 | 31 |
| Open after theme 4 | 27 listed (26 distinct) |
| Open after theme 5 | 23 listed (22 distinct, all theme 6) |
| Open after phase 5 group 1 (engine-core) | 17 listed (16 distinct, all theme 6) |
| Open after phase 5 group 2 (audio/spec) | 12 listed (11 distinct, all theme 6) |
| Open after phase 5 group 3 (kernels) | 9 listed (8 distinct, all theme 6) |
| Open after phase 5 group 4 (models) | 5 listed (4 distinct, all theme 6) |
| Open after phase 5 group 5 (tools/tests, final) | 0 (theme 6 22/22; all 89 enumerated Highs dispositioned) |
| Theme 1 — silent no-op / truncate fallbacks | 13 (closed) |
| Theme 2 — wave32 / HIP arch divergence | 6 (closed) |
| Theme 3 — async lifetime | 10 (closed) |
| Theme 4 — request-surface DoS leftovers | 4 (closed) |
| Theme 5 — F-03 / named leftovers | 4 (closed) |
| Theme 6 — fits no theme (listed individually below) | 23 (0 open; kernels-a F3 closed with theme 1, the other 22 in phase 5 groups 1-5) |
| Check: 13 + 6 + 10 + 4 + 4 + 23 | 60 at start; 47 open after theme 1 |

Closed before phase 4 (29), by the work that closed them: embeddings bounds
(serve-core 1); converter integrity (convert-a F-01/F-09, convert-b B-01);
GBNF bounds (native-parsing F-01/F-02); pack bounds (models-a F1/F2,
models-b gemma4-bounds / glm5next-pack / mistral5-pack / museglimmer-pack,
engine-core 19 duplicate sections); checked GPU calls (engine-core 28/29,
kernels-b F06, models-b ernie55 ring-copy); qwen4exp HIP trio
(qwen4exp-a F1/F2/F3); PLE bounds (qwen4exp-b F1/F2/F3); test wiring
(tests-serve F-01, tests-native-a F1/F2/F3, tests-native-b F2/F3).

## Theme 1 — silent no-op / truncate fallbacks (13)

| ID | Finding | Status |
|---|---|---|
| engine-core 13 | OnDevice silently proceeds on wrong device | closed (phase 4 theme 1) |
| engine-core 14 | VMM current_device defaults to 0; unmap reports success after release failure | closed (phase 4 theme 1) |
| engine-core 15 | ElasticArray flat fallback removes grow/trim silently | closed (phase 4 theme 1) |
| engine-misc F-DIFF-1 | ZImage pack: missing/short tensors silently accepted, later OOB; div-by-zero before validation | closed (phase 4 theme 1) |
| engine-misc F-DENSE-3 | batch_attn drops q/k/v biases; std batch path runs GDN layers as attention | closed (phase 4 theme 1) |
| engine-misc F-DENSE-4 | layer-split peer segments drop the draft tree | closed (phase 4 theme 1) |
| kernels-a F2 | FP8 launchers silently truncate rows and K; signed grid overflow | closed (phase 4 theme 1) |
| kernels-a F7 | EXL3 CPU entry points: incomplete validation, fixed-array overflow, silent tail truncation | closed (phase 4 theme 1) |
| kernels-b F03 | moe_tile LDS opt-in cached per config type, not per kernel (second kernel never opted in) | closed (phase 4 theme 1) |
| kernels-b F05 | PeerShare entry points validate almost nothing | closed (phase 4 theme 1) |
| kernels-b F07 | moe_fp4 run_experts/run_batch/run do not enforce their header contract | closed (phase 4 theme 1) |
| models-a F5 | copy_logits divergence: unbounded row (deepseek41), discarded copy result (hy4flash), no null check | closed (phase 4 theme 1) |
| models-b nemotron_h | plan() succeeds while attach() always returns NotImplemented (advertised but unrunnable) | closed (phase 4 theme 1) |

## Theme 2 — wave32 / HIP arch divergence (6)

| ID | Finding | Status |
|---|---|---|
| engine-core 11 | Fake CUDART_VERSION disables batched copy and peer verification on HIP | closed (phase 4 theme 2) |
| engine-core 12 | cudaInitDevice shim does not select/create device context | closed (phase 4 theme 2) |
| engine-misc F-VIS-1 | HIP current_context fabricates a pointer handed toward FFmpeg NVDEC | closed (phase 4 theme 2) |
| kernels-a F5 | expert_plan indexes by unvalidated expert id; k==0 divides by zero; 32-lane match_any assumption | closed (phase 4 theme 2) |
| kernels-b F01 | architecture dispatch cached once for all devices (mixed gfx11+gfx12 silent no-op) | closed (phase 4 theme 2) |
| kernels-b F02 | unguarded device index into fixed [64] static arrays | closed (phase 4 theme 2) |

## Theme 3 — async lifetime (10, closed)

| ID | Finding | Status |
|---|---|---|
| engine-core 16 | Host alias re-registration leaks reservations, corrupts accounting | closed (phase 4 theme 3) |
| engine-core 17 | ConversationCache pooled allocator can terminate/corrupt on allocation failure | closed (phase 4 theme 3) |
| engine-core 18 | PooledKv arithmetic and partial backing can desynchronize state | closed (phase 4 theme 3) |
| engine-core 21 | POSIX DirectFile io_uring submit/wait/close not internally synchronized | closed (phase 4 theme 3) |
| engine-core 24 | Stop-child global is racy; signal handler copies Child | closed (phase 4 theme 3) |
| engine-core 26 | Windows overlapped fd registry has fd-reuse races | closed (phase 4 theme 3) |
| engine-core 30 | Graph capture exception leaves stream capturing; shared done event races launches | closed (phase 4 theme 3) |
| engine-core 31 | StagedCopy before init can loop forever or sync default stream | closed (phase 4 theme 3) |
| native-parsing F-14 | Batch serve: stale tree_accepted pointer after SlotWin move; RoundArms key -1; decode_batch n<=0 | closed (phase 4 theme 3) |
| models-b glm5next | async pageable-host copy from a local vector destroyed on return | closed (phase 4 theme 3) |

## Theme 4 — request-surface DoS leftovers (4, closed)

| ID | Finding | Status |
|---|---|---|
| native-parsing F-05 | Pack-controlled vocabulary size drives multi-GB allocations (tokenizer + guard) | closed (phase 4 theme 4) |
| native-parsing F-11 | Grammar trigger regex: recursive pattern parse, unbounded tail, std::regex per token | closed (phase 4 theme 4) |
| native-parsing F-31 | Serve request surface: atoi/atoll overflow UB, skipped validation, 2 GiB payloads | closed (phase 4 theme 4) |
| engine-core 23 | capture_output has no timeout/output cap, ignores exit status | closed (phase 4 theme 4) |

## Theme 5 — F-03 / named leftovers (4, closed)

| ID | Finding | Status |
|---|---|---|
| native-parsing F-03 | GGUF elements() overflow fixed by pack bounds; tensor_data() still forms an unchecked pointer from a pack offset | closed (phase 4 theme 5) |
| models-a F4 | deepseek41 save/restore KV cells unvalidated (FINDINGS top-10 #8) | closed (phase 4 theme 5) |
| kernels-b F04 | expert ids used as shared-memory indices without an upper bound (FINDINGS top-10 #9) | closed (phase 4 theme 5) |
| tests-serve F-03 | /v1/images/generations has zero tests | closed (phase 4 theme 5) |

## Theme 6 — fits no theme (23 listed, 0 open), with recommended disposition

Dispositions re-confirmed current at theme 5 close (2026-12-31): none of the
theme 1-5 sweeps closed or changed these sites except kernels-a F3 (closed
with theme 1, noted in its row). Phase 5 takes theme 6 item by item in
groups: group 1 (engine-core 10/20/22/25/27/32) closed 2027-01-02; group 2
(audio/spec F-AUDIO-3/F-AUDIO-4/F-AUDIO-1/F-SPEC-1/F-SPEC-3) closed
2027-01-02; group 3 (kernels-a F1/F4/F6) closed 2027-01-02; group 4 (models-b
gemma4/qwen3_moe/glm5next/ernie55) closed 2027-01-02; group 5 (tools
F1-F3, tests-native-b F1) closed 2027-01-02. None remain: theme 6 is
22/22 and every enumerated High is dispositioned.

| ID | Finding | Recommended disposition |
|---|---|---|
| engine-core 10 | Shared expert arena identity uses sampled non-cryptographic hash | closed (phase 5 group 1): SHA-256 over geometry + index/layout/experts in full, 32-byte identity in header v2 |
| engine-core 20 | Weight index sizing and loading validate differently | closed (phase 5 group 1): one strict parser for pool_bytes/pool_bytes_by_layer/index_code_bits/load; duplicates, overlapping destinations, kind/align/flag ranges, header count, negative unsigned tokens refused |
| engine-core 22 | Linux shared arena has no lock or ownership check | closed (phase 5 group 1): O_NOFOLLOW, regular-file/owner/owner-only-mode checks, flock across create+header validation, owner uid + creator pid in header, fsync file+dir |
| engine-core 25 | open_app searches PATH/prefer_dir, accepts traversal in file name | closed (phase 5 group 1): bare file name only (no separator/drive colon/traversal), prefer_dir absolute with no `..` component; Windows PATH entries already absolute-only, current directory never searched |
| engine-core 27 | Page lock/unlock affects shared pages and process-global quota | closed (phase 5 group 1): per-page interval refcounts inside lock/unlock_resident; OS lock and Windows working-set quota taken only for newly held pages, released only at refcount zero |
| engine-core 32 | HeadDraws negative vocab/row/count can become huge sizes | closed (phase 5 group 1): vocab/row/row-map/count/top/pointer validation at every entry before sizing or copying |
| engine-misc F-AUDIO-3 | SNAC GGUF conv tensor shape not validated against in/out/groups | closed (phase 5 group 2): exact ne vs in/out/groups and up-kernel vs rate at load; rates/dilations/decoder_dim range-checked in one config validator |
| engine-misc F-AUDIO-4 | Qwen3-TTS upsample decode: no weight-size validation; >16 codebooks zero-filled | closed (phase 5 group 2): every weight/bias/alpha size validated against the channel walk before the first conv; num_codebooks > 16 and negative dims rejected |
| engine-misc F-AUDIO-1 | encode_wav_f32 heap OOB write past ~1G samples | closed (phase 5 group 2): f32 and pcm16 encoders return empty past the 32-bit RIFF limit, before allocating or reading samples |
| engine-misc F-SPEC-1 | Controller::observe / mtp_accept OOB on k or position > K_MAX | closed (phase 5 group 2): observe clamps k to K_MAX; mtp_accept outside [0,K_MAX) reads 0 |
| engine-misc F-SPEC-3 | dflash2 block_layers segment count unchecked vs fixed stack arrays | closed (phase 5 group 2): pure validator (S, shape products, row partition, caches) checked at block_layers/context_layers/draft_path entry, aborting loudly on a reason |
| kernels-a F1 | FP8 cp.async kernel prefetches stages beyond K | closed (phase 5 group 3): prefetch bounded by tiles present, wait allowance min(S-1, tiles-k-1) from one pure helper (fp8_prefetch.hpp); small-K shapes stay accepted |
| kernels-a F3 | Split-K FP8 path does not validate the partials buffer | Closed with theme 1 (same launcher site): split-K plan with null partials aborts |
| kernels-a F4 | Expert-layout text parser: header can shrink n_expert after per-expert validation | closed (phase 5 group 3): headers only before data lines, duplicates refused, range-checked header numbers, layer/expert caps before allocation |
| kernels-a F6 | GGML/expert dispatch calls AVX2/NEON code without checking that ISA | closed (phase 5 group 3): one cpu_kernel_isa selector gates q2/act-quant/ggml-mxfp8/traits (none = nullptr/abort); AVX-512 probe adds AVX/AVX2/FMA/F16C/DQ, cpu_features usable() adds FMA/AVX/OSXSAVE+XCR0 |
| models-b gemma4 | geometry cast from JSON doubles, relationship checks incomplete | closed (phase 5 group 4): every geometry field through a checked cast (number, finite, integral, in range); eps/rope/partial-rotary/softcap relationships, image token inside vocab, stated expert_count >= 1, window/drafter caps |
| models-b qwen3_moe | shared-expert requirement rejects packs without shexp tensors | closed (phase 5 group 4): shared expert optional in the dense stack (n_ff == 0 beside routed experts; router E rows, combine's gated term absent); qwen3_moe and qwen35moe adapters load shexp-less packs and refuse width/tensor disagreement |
| models-b glm5next | copy_row_logits guards logit_rows_ but row_rows_ may be null | closed (phase 5 group 4): logit_rows_ is 0 until a window's head lands (1 = session buffer); copy_row_logits requires a multi-row buffer sized for the claimed rows (row_logits_copyable) |
| models-b ernie55 | embedding tensor rows/bytes not validated; token_embd may be missing | closed (phase 5 group 4): plan requires token_embd via embedding_tensor_ok (BF16 [n_embd][rows >= vocab], bytes covering the shape) before mapping; embedding_row refuses a null embedding |
| tools F1 | install scripts: download-and-execute advice, unpinned; false CMake uv claim | closed (phase 5 group 5): no pipe-to-shell advice, false claim deleted, uv documented optional with vendor verified-install docs |
| tools F2 | container runs as root, bound to all interfaces, API key optional | closed (phase 5 group 5): non-root USER uid/gid 10001 (video/render), loopback entrypoint, explicit documented --host 0.0.0.0 + --api-key-file exposure, HEALTHCHECK on /health |
| tools F3 | API key in sessionStorage, no CSP, no clear-key path | closed (phase 5 group 5): CSP header on every response + identical meta (script-src 'self'), nosniff, Forget API key clears memory+sessionStorage and reconnects keyless; HttpOnly session not adopted (bearer API shared with non-browser clients, reason in FINDINGS 6g) |
| tests-native-b F1 | codegraph functions.jsonl vs five files (inventory drift) | closed (phase 5 group 5): macro-continuation blanking fixed (the cause), protocol_test.py wrapped in main(), inventory regenerated (25,598 functions), --verify fails on any CMake-registered tests/** source with zero inventoried functions and runs in CI |

## Mediums/lows

Not enumerated here; they stay in the batch files. Phase 4 works the Highs
theme by theme and touches a medium/low only when the same site is already
being changed (noted in that theme's report).

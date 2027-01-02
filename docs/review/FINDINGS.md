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
   Status 2026-12-31 (phase 3 stage 2): shared helper landed
   (`include/basalt/gpu/check.hpp`: BASALT_GPU_CHECK / BASALT_GPU_CHECK_LAUNCH /
   non-throwing BASALT_GPU_CHECK_QUIET for cleanup / BASALT_GPU_IGNORE with
   mandatory reason), inventory + CI lint enforcement
   (`scripts/check_gpu_calls.py`, per-file baseline allowlist), and the served
   production path outside the model families swept to zero: 712 sites
   converted/exempted (366 bare + 346 launches across include, src/core,
   src/dense, src/kernels, src/prefill, src/vision, src/diffusion,
   src/program). Status update 2026-12-31 (phase 3 stage 2b): src/models
   swept to zero in four family batches, including .inc kernel bodies the
   lint previously missed (+94 sites found) and 1,048 discarded
   statement-position calls the line-start lint does not count; BLAS status
   codes got their own BASALT_BLAS_CHECK variant. Exact remaining
   denominators: tests 3,295, tools 3 (3,298 total) — next subsystem
   batches, not claimed done. Status update 2026-12-31 (phase 3 stage 2c):
   tests+tools swept to zero in four batches (3,298 -> 3,041 -> 1,545 ->
   345 -> 0; baseline file now empty, so the CI lint fails on any new
   unchecked site anywhere), plus 172 discarded statement-position calls
   beyond the lint denominator. Theme 2 is closed as a code sweep: every
   subsystem counts 0 bare statements and 0 unchecked launches. Detail
   and reconciliation: `docs/review/checked-launch-inventory.md`. No AMD
   GPU in CI: compile + cpu-labelled helper falsifier only, so that the
   checks fire on real hardware without false positives (capture,
   teardown, benign-error sites) remains runtime-unproven; 9060 XT
   commands in docs/testing-amd.md.
3. **Silent fallbacks.** Unsupported shapes/types/arches no-op or truncate
   instead of erroring (kernels, dense, diffusion, converters dropping
   unmapped tensors, unknown GGUF arch converted as qwen4exp).
   Status 2026-12-31 (phase 4 theme 1): the 13 Highs in this theme are
   closed (ledger: `docs/review/HIGHS-LEDGER.md`, which enumerates all 89
   Highs: 29 closed before phase 4, 60 open at its start, 47 after theme 1).
   OnDevice throws instead of proceeding on the wrong device; VMM unmap
   reports release failure and current_device no longer defaults to 0;
   ElasticArray's flat fallback is documented and visible via plain()
   (ensure past capacity already errored); ZImage packs require every
   forward tensor at its exact size (optional tensors exact when present)
   and n_heads=0 is rejected instead of dividing by zero; dense batch
   attention adds q/k/v biases, the std batch path dispatches GDN layers to
   the GDN path, and tree-verify windows on a layer split are refused
   instead of dropping the tree on peer cards; FP8 launchers refuse shapes
   their tiles do not divide (dispatch routes rows%128 to 64-row schedules;
   split-K with null partials aborts, closing kernels-a F3 with it); EXL3/STQ
   CPU entries share shape predicates and abort on negative/oversized/
   tail shapes and out-of-matrix wrapper ranges (block rounding stays the
   documented contract); moe_tile's smem opt-in/occupancy cache is keyed by
   (kernel, device); PeerShare validates dims/devices/experts/token ids and
   open-state; moe_fp4 run_experts/run_batch enforce their header contracts
   in both backend twins; copy_logits bounds/null/copy-result agree across
   deepseek41/hy4flash/inkling2; nemotron_h plan() refuses until its forward
   is wired. Proof: cpu-labelled `silent_fallback_test` (shape predicates,
   EXL3 abort in a child, PeerShare/OnDevice refusal, synthetic ZImage packs
   legitimate/missing/truncated/n_heads=0) executing in HIP CI. No AMD GPU
   in CI: the dense/FP8/moe_tile/moe_fp4/PeerShare device paths are
   compile-proven only; 9060 XT commands in docs/testing-amd.md.
4. **HIP/RDNA divergence.** Wave32 assumed everywhere without compile-time
   assert; cooperative-launch fallback can deadlock; fake CUDART_VERSION
   disables batched memcpy and breaks peer-copy verification on HIP;
   37% of native tests never build on AMD; sm_120 numeric gate misfires on
   gfx parts.
   Status 2026-12-31 (phase 4 theme 2): the 6 wave32/arch Highs are closed
   (ledger: 47 open after theme 1, 41 after theme 2; inventory with
   denominators in `docs/review/wave32-inventory.md`). Wave32 is now
   compile-time asserted (CMake arch allowlist + device-compile
   static_assert) and runtime-refused in device_info/cudaInitDevice;
   HIP batched copy is implemented per-copy so peer verification runs;
   cudaInitDevice selects/creates the context; no fabricated HIP context
   reaches NVDEC (CPU decode with reason); expert_plan bounds ids and
   shape; arch dispatch is per-device (13 caches); named [64] device
   caches are index-guarded with uncached fallback. Proof: cpu-labelled
   `arch_guard_test` (injected wave64/dev-64/mixed-arch). No AMD GPU in
   CI: device paths compile/skip only; 9060 XT commands in
   docs/testing-amd.md.
5. **Async lifetime.** Pageable host buffers passed to async copies then
   freed; deferred checkpoint copies invisible to finish() (host UAF);
   staging slots reused after failed event sync; static scratch realloc UAF.
   Status 2026-12-31 (phase 4 theme 3): the 10 async-lifetime Highs are
   closed (ledger: 41 open after theme 2, 31 after theme 3). Host-alias
   re-registration releases the old range/accounting first and saturates
   wrapping ranges; PooledAlloc stages every throwing step before mutating
   and its noexcept deallocate leaks rather than terminates; PooledKv and
   cells_copy validate/checked-arithmetic before forming pointers, reserve
   parallel vectors before recording, and roll partial maps back on failure;
   POSIX DirectFile submit/wait/close are serialized by a lifecycle state
   machine + ring mutex (poll outside the lock, close quiesces and wakes
   waiters); the stop-child is lock-free atomics, signal handling is
   async-signal-safe, and spawned children lead their own process group so
   terminate reaches grandchildren; the Windows overlapped-fd registry
   stores the handle per fd and reads/writes duplicate it under the registry
   mutex; graph capture abandons cleanly on a throwing body and launch/wait
   are serialized over the shared done event; StagedCopy refuses use before
   init; SlotWin moves rebind self-pointers (tree_accepted included),
   RoundArms settles a pending retry before forgetting its class, and
   decode_batch rejects n<1; glm5next pageable uploads land before the host
   buffer dies (device_upload_pageable, pinned bounds staging). Proof:
   cpu-labelled `async_lifetime_test` (pooled allocator failure paths,
   PooledKv/cells_copy validation, staged-copy refusal, RoundArms retry
   sequence, concurrent DirectFile submit/wait/close, process-group
   terminate) in HIP CI. No AMD GPU in CI and no Windows runner: graph,
   staged-copy and glm5next device paths and the two Windows halves are
   compile/skip only, runtime-unproven; 9060 XT and Windows commands in
   docs/testing-amd.md. TSan command for the concurrency stress is in the
   test header (the CI container/VM mapping blocks TSan locally).
6. **Request-surface DoS.** Embeddings `dimensions` unbounded (~8 GB from one
   request); GBNF recursion + repetition expansion; monitor dumps whole
   256 MiB request before truncating; unbounded queues/threads.
   Status 2026-12-31 (phase 4 theme 4): the four remaining Highs closed
   (embeddings and GBNF were closed earlier). One shared header
   (`include/basalt/program/request_limits.hpp`) carries the safety caps and
   strict parsers. F-05: pack-controlled vocab ids/n_vocab capped at
   4194304 entries (largest vocabulary in the tree is 248320) before any
   per-id allocation in the tokenizer and the grammar guard, sparse id
   spaces and token types past the GGML kinds (1..6) refused, and the JSON
   scanner's integer overflow (same-site medium F-06) refused instead of
   wrapping. F-11: trigger patterns capped (16 patterns/words, 4096 bytes,
   64 nested groups), quantified-group/backreference/lookaround shapes
   refused before std::regex, unbounded patterns search and retain only
   the last 65536 tail bytes, and the inactive mask fill has a work budget
   past which it allows every token (accept() still refuses a triggering
   token that fails the grammar; an anchored pattern longer than the
   retained tail no longer fires). F-31: every known request key parsed
   strictly (whole-string, no atoi overflow or partial values), sampling
   validation checks each range independently (relax/logprobs no longer
   skipped), GENT/PROMPT payloads capped at 256 MiB before reading (the
   HTTP layer's own default body cap), request lines at 64 MiB, the input
   queue at 4096 lines / 256 MiB with backpressure, held prompts and
   unclaimed results capped by held id bytes, prompt token counts capped;
   unknown request keys stay ignored for protocol forward compatibility
   (they cannot size anything). engine-core 23: capture_output has a
   30 s deadline and a 4 MiB output cap (largest legitimate capture is the
   engine --help, tens of KiB) and refuses a non-zero exit. Proof:
   tokenizer_test, grammar_tests, protocol_lines_test and
   platform_process_pipe_test in HIP CI, each with crafted-input rejection
   and legitimate-request acceptance. Runtime-unproven: the Windows
   capture_output half (no Windows runner) and a live engine under a
   crafted request stream (no AMD GPU in CI); the caps and parsers are
   CPU paths proven by the suites above.
6b. **F-03 / named leftovers.** The four Highs that fit no earlier theme.
   Status 2026-12-31 (phase 4 theme 5, final theme): the 4 named leftovers
   are closed (ledger: 27 listed / 26 distinct open after theme 4, 23 listed /
   22 distinct after theme 5, all theme 6; phase 4 total 60 open at start,
   themes 1-5 closed 13+6+10+4+4=37, plus kernels-a F3 closed inside theme 1
   and counted in theme 6's list). native-parsing F-03 residual:
   `GgufFile::tensor_data()` now bounds offset+payload itself (caller-built
   TensorInfo included) and a registered virtual view is bound at open like a
   parsed GGUF. models-a F4: deepseek41 save refuses positions past the valid
   KV cells; restore refuses negative/past-context positions, a wrong entry
   count (trailing entries included), and any entry whose format/page/cells/
   buffer sizes are not exactly what save wrote for those positions, all
   validated before any copy on either card. kernels-b F04: moe_sort
   count/scatter and moe_ffn group drop expert ids outside [0, n_expert)
   (id == n_expert and id == 512 included) instead of indexing shared
   histograms with them; group/top_k refuse non-positive shapes.
   tests-serve F-03: `serve/tests/test_images_api.py` pins
   /v1/images/generations happy path (mocked engine), every validation
   refusal, GET 405, no-engine 400, key-set 401 and foreign-Origin 403.
   Same-mechanism extra: tools/quality_suite gen/extract no longer
   auto-enable trust_remote_code for qwen4 checkpoints; both need the
   explicit `--trust-remote-code` flag (converter-integrity scan extended).
   Proof: gguf_reader_test, context_policy_test and arch_guard_test in HIP
   CI, the images suite in the serve job. No AMD GPU in CI: the deepseek41
   device copies and the expert kernels are compile/skip-proven only,
   runtime-unproven; 9060 XT commands in docs/testing-amd.md.
6c. **Theme 6, group 1: engine-core (6).** Status 2027-01-02 (phase 5
   group 1): engine-core 10/20/22/25/27/32 closed (ledger: 22 distinct open
   after theme 5, 16 distinct after this group). 10: the shared-arena
   identity is SHA-256 over the geometry and the index, layout and experts
   ranges in full (streamed), stored as a 32-byte identity in header v2; a
   pack differing only outside the old three 64 KiB samples no longer
   collides. 22: the Linux shared arena opens O_NOFOLLOW, must be a regular
   file owned by this user with owner-only permissions, and creation plus
   header validation run under flock (owner uid and creator pid recorded,
   header and directory fsynced); a version-1 file is refused as
   incompatible. 20: one strict dense-index parser now serves pool_bytes,
   pool_bytes_by_layer, index_code_bits and load, refusing malformed rows,
   duplicate names, overlapping or unaligned destinations, destinations
   past the declared pool, out-of-range kind/file/flag fields, a header
   tensor count that disagrees with the rows, and negative unsigned tokens
   (the old sizing paths skipped malformed rows the loader refused).
   25: DynLib::open_app takes a bare file name only and an absolute,
   traversal-free prefer_dir. 27: lock/unlock_resident reference-count
   locked pages as intervals; the OS lock and the Windows working-set quota
   are taken only for newly held pages and released only when a page's
   count reaches zero, so overlapping/unaligned ranges and double unlocks
   cannot release a neighbour's pages. 32: HeadDraws validates
   vocab/row/row-map/count/top/pointers at entry with named errors.
   Proof: cpu-labelled `engine_core_highs_test` and `pinned_shared_test`
   (plus platform_memory/system/region) executing in HIP CI, each crafted
   input beside its legitimate counterpart. Runtime-unproven: the Windows
   halves of 25/27 (no Windows runner) and a live shared-arena engine pair
   plus HeadDraws draws on AMD hardware; 9060 XT commands in
   docs/testing-amd.md.
6d. **Theme 6, group 2: audio/spec (5).** Status 2027-01-02 (phase 5
   group 2): engine-misc F-AUDIO-3/F-AUDIO-4/F-AUDIO-1/F-SPEC-1/F-SPEC-3
   closed (ledger: 16 distinct open after group 1, 11 distinct after this
   group). F-AUDIO-3: SNAC GGUF conv tensors must match in/out/groups
   exactly (transpose variant likewise, up-kernel tied to its rate), and
   rates/dilations/decoder_dim pass one range validator shared with
   synthetic init. F-AUDIO-4: Qwen3-TTS decode validates every
   weight/bias/alpha size against the channel walk before the first conv;
   num_codebooks > 16 is rejected instead of zero-filled. F-AUDIO-1: the
   WAV f32/pcm16 encoders refuse counts past the 32-bit RIFF limit before
   allocating. F-SPEC-1: Controller::observe clamps k to K_MAX and
   mtp_accept reads 0 outside [0,K_MAX). F-SPEC-3: a GPU-header-free
   validator checks segment count, shape products, row partition and
   caches at block_layers/context_layers/draft_path entry (abort on a
   reason). Proof: cpu-labelled snac_test, qwen3_tts_test and spec_tests
   executing in HIP CI, each crafted input beside its legitimate
   counterpart. Runtime-unproven: dflash2 launches on AMD hardware (the
   validator is cpu-proven, the kernels compile/skip only); 9060 XT
   commands in docs/testing-amd.md.
6e. **Theme 6, group 3: kernels (3).** Status 2027-01-02 (phase 5
   group 3): kernels-a F1/F4/F6 closed (ledger: 11 distinct open after
   group 2, 8 distinct after this group). F1: the FP8 cp.async kernel
   prefetches only the K tiles present (K = one block with 2 stages is an
   accepted shape and used to read past both operands); the wait allowance
   is min(stages-1, tiles-k-1), both from the pure fp8_prefetch.hpp helpers.
   F4: expert-layout headers are refused after data lines and when
   duplicated, header numbers are range-checked (no atoi/atoll overflow),
   and layer/expert counts are capped before allocation. F6: one
   cpu_kernel_isa selector gates the Q2 rows, activation quantizer, ggml
   MXFP8 prep/rows and the ggml traits table (none = nullptr or a loud
   abort, never an unchecked AVX2/NEON branch); the AVX-512 probe now
   requires AVX/AVX2/FMA/F16C/DQ beside OSXSAVE/XCR0, and
   CpuFeatures::usable() requires FMA/AVX/OS vector state. Proof:
   cpu-labelled kernels_highs_test executing in HIP CI (pipeline arithmetic
   simulated for stages 2..8 x tiles 0..24, crafted layouts beside
   legitimate ones, selector over all 16 feature combinations).
   Runtime-unproven: the cp.async kernel is CUDA PTX (small-K calls added
   to fp8_a8_gemm_test, exact-sized allocations for compute-sanitizer; the
   HIP build stubs that test), and no CI host lacks AVX2/NEON dot product,
   so the abort branch is selector-proven only; 9060 XT commands in
   docs/testing-amd.md.
6f. **Theme 6, group 4: models (4).** Status 2027-01-02 (phase 5
   group 4): models-b gemma4/qwen3_moe/glm5next/ernie55 closed (ledger:
   8 distinct open after group 3, 4 distinct after this group). gemma4:
   every geometry field is read through a checked cast (a JSON number,
   finite, integral for counts, inside the destination type) instead of a
   bare (int)/(float) cast, and the relationships are checked -- rms eps
   in (0,1], rope bases positive, partial_rotary in [0,1] (rot never past
   hd/2), image token inside the vocab, a stated expert_count below 1 is
   not a dense model, window and drafter widths capped. qwen3_moe: the
   shared expert is optional in the dense stack (Geometry n_ff == 0 beside
   routed experts; the router carries E rows and combine's gated term is
   absent), so Qwen3-MoE/Mixtral/GPT-OSS-shaped packs without shexp
   tensors load; width/tensor disagreement is refused, and qwen35moe
   takes the same path. glm5next: logit_rows_ starts at 0 and is set only
   when a window's head lands, and copy_row_logits requires a multi-row
   buffer sized for the claimed rows. ernie55: plan requires token_embd
   (BF16 [n_embd][rows >= vocab], bytes covering the shape) before
   mapping it. Proof: cpu-labelled models_highs_test, gemma4 and ernie55
   malformed-pack tests and qwen3_moe_config_test executing in HIP CI,
   crafted inputs beside legitimate ones; combine without a shared
   expert added to the gpu-labelled moe_ffn_parity. Runtime-unproven:
   the no-shared-expert forward/combine and the glm5next/ernie55 load
   paths on AMD hardware (compile/skip in CI, no GPU); 9060 XT commands
   in docs/testing-amd.md.
6g. **Theme 6, group 5 (final): tools/tests (4).** Status 2027-01-02
   (phase 5 group 5): tools F1/F2/F3 and tests-native-b F1 closed
   (ledger: 4 distinct open after group 4, 0 after this group; theme 6
   22/22, all 89 enumerated Highs dispositioned). F1: the install
   scripts no longer advise an unpinned download-and-execute for uv and
   no longer claim CMake fetches it (the build fetches nothing); uv is
   documented as optional, with a pointer to the vendor's verified
   install docs. F2: the container runs as a fixed non-root user
   (uid/gid 10001, video/render groups), the entrypoint binds loopback
   by default, exposure is the explicit documented --host 0.0.0.0 plus
   --api-key-file form, and a HEALTHCHECK polls /health. F3: every
   response carries a Content-Security-Policy (script-src 'self', no
   inline/eval; style-src keeps 'unsafe-inline' for generated style
   attributes) mirrored as a meta tag in the shell, plus nosniff; the
   topbar menu gains Forget API key, which clears the key from memory
   and sessionStorage and reconnects without it (a keyed server then
   answers 401 and the lock panel returns). HttpOnly cookie sessions
   were not adopted: the API is bearer-key based for non-browser
   clients too, and the CSP plus clear path address the finding's
   XSS-reads-the-key and no-logout halves without a second auth scheme.
   tests-native-b F1: the codegraph preprocessor blanking ate a macro
   continuation's trailing backslash, so multiline CHECK bodies stayed
   in the scanned text and swallowed the following main() (four
   registered test files inventoried zero functions); blanking now
   matches continuation lines first, protocol_test.py is wrapped in
   main(), the inventory is regenerated (25,598 functions), and
   --verify -- now run in CI -- fails if any CMake-registered tests/**
   source has no inventoried function. Proof: serve/tests/
   test_tools_highs.py (9 cases, red on the base tree, green after)
   plus the lock forget case in test_web_i18n.cjs, in the serve CI job;
   codegraph --verify in CI. Runtime-unproven: container GPU device
   access as the non-root user and the web UI under the CSP on a real
   deployment (no GPU/browser in CI); 9060 XT commands in
   docs/testing-amd.md.
7. **Converter integrity.** weight_map path traversal (one path deletes the
   traversed file), trust_remote_code=True in qwen4_expert_stats, mtp_fetch
   hash verification dropped on pinned-revision 404 fallback, duplicate-alias
   offset shifting silently corrupting whole packs.
   Status 2026-12-31 (phase 3 stage 3): fixed, 9/9 in-scope findings
   (batch2 convert-a F-01/F-02/F-04/F-05/F-06/F-07/F-09, convert-b
   B-01/B-03). One shared containment helper
   (`tools/convert/path_guard.py`: rejects absolute/Windows-drive/UNC/
   backslash/`..` names and symlink escapes, re-validated before unlink)
   applied at every converter entry point that joins checkpoint-controlled
   names -- weight_map loaders (deepseek41 incl. stream-delete, glm5next,
   flux, kokoro, qwen3_tts, llama_qwen3, qwen3_moe, zimage,
   verify_museglimmer_stq, qwen4_expert_stats), MTP manifest files/names,
   dspark undo deletion, and glob-discovered shards (symlink escape).
   trust_remote_code is off by default behind `--trust-remote-code` with a
   warning; mtp_fetch fails closed on pinned-revision 404 (fallback only
   via `--allow-unpinned`, https endpoint required off localhost), bounds
   response reads, validates remote tensor/shard names and shape-vs-bytes,
   and verify hashes unconditionally with a distinct nothing-checked exit;
   duplicate mapped tensor names refuse in zimage/llama_qwen3/qwen3_moe
   instead of shifting offsets. Related audits: no pickle/torch.load or
   archive extraction in tools/convert (0 sites); the one np.load now
   passes allow_pickle=False explicitly. Proof:
   `tools/convert/test_converter_integrity.py` + `test_mtp_fetch.py` in CI
   (crafted `../victim` rejected and not deleted, legitimate fixtures
   convert). Exempt/residual: operator-supplied `--out` paths (operator's
   own choice), symlink-swap TOCTOU between check and use,
   tools/quality_suite trust_remote_code (closed in phase 4 theme 5: explicit
   `--trust-remote-code` opt-in in gen/extract, same as the converter).
8. **Test execution gaps.** Assertion quality is high where tests run; the
   risk is tests not running: dead web suites, silent-skip-as-pass, orphan
   files, CUDA-only registration, real-pack gating, golden fixtures with no
   generator.

## Top 10 to fix first

1. Engine core criticals (batch 3a): deferred-save UAF, ExpertCache admit into
   shrunk tail, PeerExperts raise on failed plan, staging-slot reuse after
   failed sync — memory corruption / wrong experts on plausible paths.
   Status 2026-12-29 (phase 2 step 4, group A): #1 deferred-save, #5 staging-slot
   reuse, #7 advise-worker close/open and #8 complement-ready-before-landed
   fixed in PR #17 (https://github.com/High-Risk-Org-Space/caldera-rdna/pull/17)
   with cpu-labelled falsifiers executing in HIP CI (`checkpoint_deferral_test`,
   `loader_staging_test`, `file_expert_landed_test`; registration 373 total
   200 cpu/173 gpu before, 376 total 203 cpu/173 gpu after, CI run 52496530111).
   Status 2026-12-29 (phase 2 step 4, group B): #2 admit into shrunk tail, #3
   fill clamped to max slot size and #9 spare double-land/return fixed in
   PR #18 (https://github.com/High-Risk-Org-Space/caldera-rdna/pull/18) with
   cpu-labelled falsifiers executing in HIP CI (`expert_cache_accounting_test`,
   spare-ownership cases in `file_expert_landed_test`; red on unfixed code run
   52503330369, green run 52505619548; registration 376 total 203 cpu/173 gpu before,
   377 total 204 cpu/173 gpu after). #4/#6 remain (group C). Status 2026-12-30 (phase 2 step 4,
   group C, final): #4 PeerExperts raise releasing an armed kernel after plan failure and #6 ExpertTier
   residency after a failed land sync fixed in PR #19
   (https://github.com/High-Risk-Org-Space/caldera-rdna/pull/19) with the cpu-labelled falsifier
   `land_failure_test` executing in HIP CI (red on unfixed code run 52524014062, 7 failures across both
   criticals; green run 52527956476; registration 377 total 204 cpu/173 gpu before, 378 total
   205 cpu/173 gpu after; codegraph 25,383). Final sweep: all 9 engine-core criticals now carry a
   status in batch3/engine-core-findings.md — #1/#5/#7/#8 fixed PR #17, #2/#3/#9 fixed PR #18,
   #4/#6 fixed PR #19 — each cpu/compile-proven with AMD runtime unproven (exact 9060 XT commands in
   docs/testing-amd.md; #7's race additionally needs its TSan run). No engine-core critical remains
   open or blocked. Proof limits: no AMD GPU in CI, so these
   are cpu/compile-proven only; AMD runtime commands in docs/testing-amd.md, and
   #7's race proof needs the TSan run recorded there.
2. `serve/api/embeddings.py:50` unbounded dimensions — one-request OOM. Status 2026-12-29: fixed in PR #9 (https://github.com/High-Risk-Org-Space/caldera-rdna/pull/9) — dimensions capped at 8192, inputs at 1024, total values at 1,048,576, hook output checked; regression test `serve/tests/test_embeddings_bounds.py`.
3. Pack offset/bytes section bounds across model families (theme 1). Status 2026-12-29: falsifier
   infrastructure landed first in PR #12 (https://github.com/High-Risk-Org-Space/caldera-rdna/pull/12) (batch 7 native-tests-A F9) - synthetic malformed-pack builders
   (`tests/common/malformed_pack.hpp`) and characterization suites for the glm5next / museglimmer /
   qwen35 / inkling2 readers (`tests/models/<family>/malformed_pack_test.cpp`, cpu-labelled, built and
   run in HIP CI), 135 cases total pinning today's accept/reject/crash per malformation beside the
   desired clean rejection, each case in a bounded child process (timeout + memory/CPU caps) so a
   crashing reader is evidence, not a hung runner. Current behaviour: glm5next 36 cases
   (17 accept / 18 reject / 1 crash), museglimmer 34 (12/21/1), inkling2 34 (12/21/1), qwen35 31
   (8/23/0); 47 of 135 are not yet at the desired outcome (tensor/expert offsets and bytes past their
   section accepted in glm5next/museglimmer/inkling2, a missing tensor offset crashing glm5next and
   museglimmer, inkling2 loop.count sizing a ~2.4 GB vector, duplicate sections/tensors silently
   overwritten everywhere; qwen35's GGUF-view registration already bounds tensor offsets/bytes).
   The bounds themselves are the next step: flip each case's expected outcome to clean rejection as
   its family is fixed. Legitimate minimal packs load in all four suites. Proof limits: cpu-labelled
   execution in HIP CI only; no AMD GPU runtime proof. Status update 2026-12-29 (pack-bounds step 2,
   first group): the shared validation landed - duplicate JSON keys and duplicate/overlapping sections
   refused in the container reader, tensor offset/bytes/shape bound against their section by one helper
   (`include/basalt/model/pack_json.hpp` `tensor_range`, the deepseek41 pattern), expert-layout regions
   bound without wrap, and the geometry counts the cases named capped (glm5next vocab/experts/kinds,
   museglimmer heads/embedding, inkling2 loop.count and dspark/dflash2 completeness, qwen35 meta counts).
   All 135 cases in the four suites are now at the desired outcome (0 not yet desired; legitimate and
   STQ packs still load). Remaining families (hy4flash, mistral5, gemma4, nemotron_h, ernie55, deepseek41
   verification, qwen4exp PLE) follow in the same step. Status update 2026-12-29 (pack-bounds step 2,
   second group): hy4flash, mistral5, gemma4, nemotron_h and ernie55 moved onto the same shared helper
   (ernie55 keeps its reader, with the same checks), deepseek41 verified onto it, geometry counts capped,
   nemotron_h's MoE experts_layout now required and bound, hy4flash Engram rows/token-map bound; six new
   malformed-pack suites (164 cases, 0 not yet desired, legitimate packs load) join the four above.
   Status update 2026-12-29 (pack-bounds step 2, third group): the GGUF reader refuses tensors whose
   stated extent leaves the data section, duplicate metadata keys and non-power-of-two alignment, and
   `elements()` returns 0 on a wrapping shape; llama_qwen3/qwen3_moe meta counts capped like qwen35.
4. qwen4exp HIP cooperative-launch silent fallback → deadlock
   (`dec_moe_vram.cu:13`); MTP sentinel draft token; dflash2 negative-pos OOB.
   Status 2026-12-31 (phase 3 stage 1): all three fixed in PR #20
   (https://github.com/High-Risk-Org-Space/caldera-rdna/pull/20) — checked
   cooperative-launch query with loud refusal instead of the ordinary-launch
   fallback, MTP step 0 / launched steps fail instead of returning the -1
   sentinel (conditional skipped steps still truncate), dflash2
   anchor/position refused before any device work in solo and batch drafts
   (behind-committed-window stays eager-only). Proof: cpu-labelled
   `qwen4exp_draft_step_checks_test` (19 checks) executing in HIP CI run
   52849971088, cpu run 24/24 passed; registration 378 total 205 cpu/173 gpu
   before, 379 total 206 cpu/173 gpu after. No AMD GPU in CI: gpu-labelled
   tests compile/skip only, runtime-unproven; exact RX 9060 XT commands in
   `docs/testing-amd.md`.
5. PLE size-check integer wrap + modulo by unvalidated vocab (qwen4exp B). Status 2026-12-29
   (pack-bounds step 2): `PleTable::open`'s need/offset arithmetic is checked, pack-stated hash constants
   are validated (`ple_consts_error`: zero head vocab and offset+vocab wrapping uint32 refused at meta
   read, table open and device-gather setup, which also refuses an unknown fmt / EXL3 rate), and
   `ngram_rows` no longer divides by a zero vocab. Proof limits: cpu tests only; no AMD GPU runtime proof.
6. GBNF parser recursion/expansion DoS from request grammar. Status 2026-12-29: fixed in PR #10 (https://github.com/High-Risk-Org-Space/caldera-rdna/pull/10) — request GBNF capped at 64 KiB, 256 nested groups, 4096 rules and an estimated 1,048,576 expanded rule elements (`serve/api/grammar.py` `check_gbnf`, regression test `serve/tests/test_gbnf_bounds.py`); native parser backstop caps (256 depth, 100,000 rules, 16,777,216 elements, repetition charged the elements copied) with cases in `tests/program/grammar_test.cpp`; native compile/run proof landed with test wiring (item 10, PR #11: `grammar_tests` built and passed in the HIP CI job).
7. weight_map traversal + delete; trust_remote_code in converters.
   Status 2026-12-31 (phase 3 stage 3): fixed -- see theme 7 above for the
   9/9 denominator, proof tests, and exempt/residual items.
8. deepseek41 KV restore OOB device write from oversized parked conversation.
9. Kernel arch-dispatch caching across mixed gfx11+gfx12 devices; unguarded
   device index into [64] arrays; expert ids as unchecked smem atomic indices.
10. Test wiring: make HIP actually build/run the portable suite, kill
    skip-as-pass, register orphan suites — otherwise fixes above can't be
    proven on AMD. Status 2026-12-29: fixed in PR #11 (https://github.com/High-Risk-Org-Space/caldera-rdna/pull/11) — `SKIP_RETURN_CODE 77` set unconditionally by the registration helpers and whole-test skip paths return 77 instead of 0; portable/cpu-labelled tests re-registered for HIP (registration in a gfx1200/all-models HIP configure: 296 total, 168 cpu / 128 gpu before, 358 total, 189 cpu / 169 gpu after); orphan suites registered (`qwen4exp_dflash2_vocab_test`, pack-gated prompt cancel/yield/cache-resume + DeepSeek admission, opt-in DMTP parity, web `.cjs` + `tests/serve` via `scripts/ci_serve_tests.py`); one read-only SHA-pinned CI workflow (serve suites + HIP compile/registration in AMD's ROCm container, cpu-labelled subset run, gpu tests verified Skipped on a GPU-less runner). Remaining CUDA-only tests are listed with reasons in `docs/testing-amd.md` (including `narrow_bf16_parity` PTX asm and `hc_fp8_mix_ref_parity` HIP-excluded internal symbols, both found by CI). Proof limits: CI has no AMD GPU, so gpu-labelled tests are compile/registration-proven only, not run on AMD; serve suite has one known pre-existing failure (`test_salty_api.RealDocs.test_ranking`) named in the runner and still reported. Update 2026-12-29 (phase 2 step 3, PR #16 https://github.com/High-Risk-Org-Space/caldera-rdna/pull/16): the cache/transfer tests are ported — `conversation_transfer_test` cpu-labelled on HIP and executing in CI (GNU `--wrap` of the `hipMemcpy` symbols the shim's inline `cuda*` wrappers call), `expert_cache_per_layer_test`/`expert_cache_segmented_test`/`expert_cache_seg_start_test`/`kv_arena_test` gpu-labelled on HIP (compile/registration-proven, verified Skipped on the GPU-less runner, not AMD-runtime-proven). Registration in the same gfx1200/all-models HIP configure: 368 total, 199 cpu / 169 gpu before, 373 total, 200 cpu / 173 gpu after (CI run 52478878156, base-vs-head counts in one log). `hc_fp8_mix_ref_parity` remains CUDA-only, now documented with quoted evidence and exact unblocks in `docs/testing-amd.md`: it forces CUDA stream/encoded routes (PDL, CUDA graphs, sm_120 gate) through `hc_fp8_mix_internal::read_on`/`stream_kernel`, defined only in the `!BASALT_BACKEND_HIP` half of `hc_fp8_mix.cu`; the HIP dispatch is monolithic with no separable stream down/up, so aliasing would make cross-route comparisons vacuous.

## Recommended fix order

Request-surface and pack-parsing bounds first (externally reachable), then
engine-core lifetime/cache criticals, then HIP divergence + unchecked-result
sweep (one shared checked-launch helper), then converter integrity, then
test-wiring so each fix lands with a running AMD test. Dedupe copied family
code where a validated pattern already exists in one family (deepseek41 pack
validation, exl3_checkpoint extents, inkling2 launch checking).

## Phase 6 mediums sweep

Lane L01 (serve-core, 10/10 fixed; ledger `MEDIUMS-LEDGER.md` rows serve-core
2-11): per-peer API-key failure throttle (30/60 s, then 429) with x-api-key
fallback; own-page control routes no longer pass a rebound Host under
`--allowed-host *` without a key; monitor request dump bounded while encoding;
router worker exception-guarded and restartable, queue bounded at 128 with
grants capped at slots + 32 admission allowance; handler threads bounded at
128 with a capped refusal drain; PDF cache byte-budgeted (128 MiB) and
single-flight; tokenizer routes semaphore- and size-bounded; media
waiting-bytes reserved as each item is read; run accounting guarded with
cleanup in `finally` and the totals disk write moved out of `status_lock`.
Proof: `serve/tests/test_phase6_l01.py` (17 tests) in the serve CI suite.
No AMD GPU here or in CI: cpu tests execute, gpu tests compile/skip only,
nothing here is AMD-runtime-proven; commands in `docs/testing-amd.md`.
Ledger after L01: 238 open of 261 (13 already-fixed, 10 fixed).

Lane L02 (serve-engine-models, 14/14 fixed; ledger rows
serve-engine-models F01-F14): ENCV video options allowlisted/typed and
protocol paths refused with whitespace; `_send` refuses a second line and
GENT/GEN/STOP/QUIT write under `wlock`; vision encode moved off the cache
lock onto `encode_lock`; repeated image sources counted per occurrence;
malformed INFO/READY and out-of-range `batch_slots` are failed starts that
kill/wait the child and close pumps/log instead of leaking; pump queues
bounded (4096) and engine/vision lines capped at 1 MiB; VRAM/ENC replies
routed by the pump to `reply_q` so control commands no longer eat request
lines; post-SLEEP failure attempts WAKE and wake retires on EngineDied;
image reads bounded by a 32-place semaphore held by timed-out threads;
tool/parameter names validated centrally against call-markup structural
characters (dotted/namespaced names still pass) with structural close tags
escaped in text; Gemma4 argument values depth-capped with non-finite
numbers refused; `parse_xslot`/`parse_l3`/`parse_cards` validate arity,
ranges and expansion; start-log hint/error reads bounded to a 1 MiB tail
and the narrator is chunk-capped and truncation-safe.
Proof: `serve/tests/test_phase6_l02.py` (23 tests) in the serve CI suite.
No AMD GPU here or in CI: cpu tests execute, gpu tests compile/skip only,
nothing here is AMD-runtime-proven; commands in `docs/testing-amd.md`.
Ledger after L02: 224 open of 261 (13 already-fixed, 24 fixed).

Lane L03 (convert remaining, 12/12 fixed; ledger rows convert-a
F-03/F-08/F-13 and convert-b B-02/B-04-B-11): safetensors headers
validated centrally (known dtype, non-negative shape, exact byte
extent, non-overlap, in-file) and used by the flux/kokoro/qwen3-tts/
glm5next readers; fp4q dimensions/scale validated before ctypes with
CUDA-side overflow/grid/alloc-failure hardening; llama/qwen3-moe/
nemotron/zimage refuse unmapped tensors (explicit allowlists only),
duplicate mapped names, and incomplete mapped sets, with nemotron
staged-then-published and F16 preserved; stq_pack verifies the staged
pack before publishing, SHA-checks copied base sections, validates
the engram tensor entry, requires a router-match margin and bias
presence, and bounds/non-overlaps STQ slices with geometry checks;
verify_pack bounds-checks every placement and parses layout/index
defensively (v8 per-expert rows parsed and reported); qwen4moe_spec
typed/positive/finite validation; stq rate/window validation.
Proof: `tools/convert/test_converter_integrity.py` (28 tests, 3
safetensors-gated) in CI. No AMD GPU here or in CI and no CUDA
runtime: cpu tests execute, gpu tests compile/skip only, fp4q CUDA
path is not runtime-proven; commands in `docs/testing-amd.md`.
Ledger after L03: 212 open of 261 (13 already-fixed, 36 fixed).

Lane L04 (native-parsing pack/tokenizer/grammar, 8/8 fixed; ledger rows
native-parsing F-04/F-07/F-08/F-09/F-10/F-12/F-13/F-15): virtual GGUF
registry mutex-guarded, keyed by canonical path, stamped with file
size/mtime so a changed file's stale view is refused at open; pack_json
double-to-int casts replaced by checked int_value/int_saturating (model
copies routed through them), int_array anchored to a real object member
outside string literals with errno checked and output cleared on
failure, tensor_layer capped in int64 in pack_json and its three model
copies; tokenizer token_bytes bounds-checked, failed load clears all
state including literals, duplicate vocab keys/ids and negative token
types refused, merge/pretokenizer guards; grammar arena hard budget
(262144 stack nodes / 65536 sets) disables the grammar with one log
line instead of unbounded growth, Vocab refuses oversized tokens;
JSON-schema build depth/node caps, variant collection capped,
pattern rollback journaled instead of map snapshots, optional-property
rules built iteratively, generated-rule budget; GPU trace read proves
exact file length before allocating and leaves the caller untouched on
failure. Proof: gguf_reader_test, tokenizer_test, grammar_tests,
gpu_check_test (newly wired into CI) cpu tests. No AMD GPU here or in
CI: cpu tests execute, gpu tests compile/skip only, nothing here is
AMD-runtime-proven; commands in `docs/testing-amd.md`.
Ledger after L04: 204 open of 261 (13 already-fixed, 44 fixed).

Lane L05 (native-parsing planner/bench/guard/serve, 8/8 fixed; ledger
rows native-parsing F-16/F-17/F-18/F-19/F-20/F-26/F-32/F-33): planner
arithmetic saturates instead of wrapping (tier_policy sat helpers across
memory/peer/split planning), shares must be finite/positive, quadratic
layer DPs capped, per-peer reserves honoured; PPL and bench KLD headers
proven against file size before allocating, stream ids range-checked
before narrowing, base vocab survives a stream; bench plan-answer
quality flags allowlisted and scratch dirs exclusively created; model/
arch strings sanitized or validated to one path component with atomic
community writes; quality safetensors depth-capped with checked shape
products and duplicate/trailing refusal; guard/script form globals are
mutex snapshots, scan/refine/script contracts validated, bias cache
cleared on rebuild and hard bans win over +inf/NaN; serve phase
boundaries validate counts/pointers (prefix anchor, tail scan,
checkpoint eviction, complete, checkpoint_at, decode window/accepted),
slot checkpoint reacquired by index after make_room/park; suffix-sync
task owns its ids, session indices guarded, ENC input capped and
symlink outputs refused. Proof: multi_gpu_test, ppl_gate_test,
ppl_gate_crafted_test, bench_guards_test, community_row_test,
quality_suite_test, script_guard_test, program_header_tests (newly
wired into CI) and grammar_tests cpu tests. No AMD GPU here or in CI:
cpu tests execute, gpu tests compile/skip only, nothing here is
AMD-runtime-proven; commands in `docs/testing-amd.md`.
Ledger after L05: 196 open of 261 (13 already-fixed, 52 fixed).

Lane L06 (engine-core 33-45, 13/13 fixed): directed rounding is real
(residual-step method in directed_rounding.hpp, checked against fesetround
over random patterns), cache hints use nontemporal/volatile loads instead
of plain ones, nanosleep scales with its argument, and the high-priority
stream downgrade is documented as a deliberate divergence; warp reductions
are mask-correct with validated shuffle widths; cuBLAS math mode refuses
non-default modes; the HIP peer tile path logs its q8_1 fallback once;
device acceptance checks the exact gfx arch against the compiled list
(gfx1200 refused by a gfx1201 build, both names in the message); the
allocator model is backend-parameterized with the HIP figure named an
upper bound and all dry-run sums saturate; conversation identity is a
full-file SHA-256 (no sampling), keys/header/table hashes are SHA-256
truncated at format 3 with filename/header binding at open, and GC/drop/
publish/index run under a cross-process directory lock with the orphan-age
grace on every GC path; trace JSON escapes its strings and dumps go
through a random exclusively-created tmp synced before rename; Linux CPU
pinning validates its set; Windows DirectFile drain failure quarantines
instead of freeing in-flight IO; Windows MappedFile maps the requested
window with real prefetch/release; tier policy helpers clamp/saturate
negative, NaN and overflow inputs. Proof: engine_core_mediums_test,
tier_policy_test, trace_recorder_test, platform_cpu_test,
platform_file_write_test, mapped_file_test, gpu_select_test (newly wired
into CI) cpu tests. No AMD GPU here or in CI and no Windows runtime: cpu
tests execute, gpu/Windows paths compile/skip only, nothing here is
AMD- or Windows-runtime-proven; commands in `docs/testing-amd.md`.
Ledger after L06: 183 open of 261 (13 already-fixed, 65 fixed).

Lane L07 (engine-core 46-58, 13/13 fixed): KV floor size/fit/page
arithmetic saturates instead of wrapping; draft cumulative/rule helpers
guard NaN, negative and zero-cost inputs with defined fallbacks; the
weight map skips zero-byte trailing parts and the expert tally is
bounds-checked; FileReads refuses reopen, waits out a live batch before
starting the next, and the worker owns its batch copy; host_alloc
restores the held RAM reservation when the pinned allocation is refused;
trace rings publish through an atomic table and enable only once; RAM
pin accounting clamps to the asked span and unregister failures are
logged; the device bandwidth probe returns unmeasured (0) on any
copy/sync failure with cleanup and device restore always run; the
conversation cache returns the room actually made and records every
lock of a shared range; arena close clears all derived state; peer
close raises before joining the wake thread and wake_failed is atomic;
LoadPlan append snapshots (self-append safe), drops bad file indices
and to_host moves only wholly-inside items; the hc8/hc_fp8 tables are
immutable shared snapshots. Proof: engine_core_mediums_test cpu cases
46-58. No AMD GPU here or in CI: cpu tests execute, gpu tests
compile/skip only, nothing here is AMD-runtime-proven; commands in
`docs/testing-amd.md`.
Ledger after L07: 170 open of 261 (13 already-fixed, 78 fixed).

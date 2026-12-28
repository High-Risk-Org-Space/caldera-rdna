# Batch 7b — native tests A: tests/models + tests/kernels + tests/program

Static review only; nothing built or run. No names.

## Coverage

- **2107/2107 inventory functions accounted for** (tests/models 1097, tests/kernels 668, tests/program 342),
  275 files with inventoried functions, 92,854 lines. Every function is listed by name in the appendix,
  grouped per file with its registration/backend category and assertion verdict.
- Method: every function body extracted from `docs/codegraph/functions.jsonl` line ranges and classified
  (assertion idiom, skip/exit behaviour, oracle type, tolerance, fixture/pack dependence); every file's
  claim header and `main` tail read against that classification; CMake registration (all `*.cmake` +
  `CMakeLists.txt`) cross-checked for backend gating, labels and `SKIP_RETURN_CODE`. Suspicious files
  (no-assert, return-0, skip paths) read in full.
- Inventory gaps found (not in the 2107): `main` in `tests/models/qwen4exp/prefill/prefill_tap_slot_test.cpp:24`,
  `tests/program/image_loan_test.cpp:17`, `tests/program/pipe_gate_test.cpp:21` is missing from
  functions.jsonl; `ple_oracle_vectors.inc` / `qsa_oracle_vectors.inc` hold data, no functions. Those three
  mains were read anyway (all CHECK-macro, return failures ? 1 : 0 — sound).

## Headline assessment

Assertion quality where tests actually run is unusually high: double-precision CPU oracles, bitwise
comparisons, exhaustive sweeps (`bf16_bits_test` every f32 pattern, `silu_parity` all 2^32 patterns,
`narrow_bf16_parity` every E4M3 pair), negative controls / vacuity guards in 39 files (e.g.
`route_tail_skip_parity.cpp:147` `return bad == 0 && dropped > 0 ? 0 : 1;`, mmvq_multi "FAILED (no power)"),
grammar tests `#undef NDEBUG` before `assert`, and a sanitizer red-control. The weaknesses are not in the
assertions — they are in **whether the test runs at all**: backend gating, silent skips, orphaned files,
pack gating, and hosted CI running only the `cpu` label
(`CMakeLists.txt:100` "`ctest -L cpu` is what the hosted CI runs").

## Findings

### F1 HIGH / HIP coverage / CMakeLists.txt:1790,3454
QUOTED: `if(BASALT_BACKEND STREQUAL "CUDA")` (1790, and similar blocks at 476/735/2003/3086/3124/3185/3216/3315)
vs the HIP re-registration block `if(BASALT_BACKEND STREQUAL "HIP" AND BASALT_MODEL_QWEN4EXP)` (3454).
Impact: of 280 scope files, 147 are registered unconditionally (compile on HIP via the `cuda*` shim in
`include/basalt/gpu/runtime.hpp`), 39 are explicitly re-added for HIP (356 functions), 1 is HIP-only
(`flash_next_i8_parity`, 6 fn) — but **81 files / 772 functions (37%) are CUDA-only and never build on AMD**,
and 12 files / 54 functions are registered nowhere (F3). Many CUDA-only tests are portable in principle
(synthetic, CPU-oracle): `route_tail_skip_parity`, `route_prior_parity`, `sampler_parity`, `logprobs_parity`,
`gqa_attn/far/window_parity`, `iq_parity`, `ple_q5/q5_1/bf16_parity`, `kv_q4/kv_nvfp4/kv_hybrid/kv_stream_parity`,
`qsa_parity`, `prefill_route_count/layout_test`, `model_registry_test`, all of `qwen35` split/checkpoint.
Genuinely NVIDIA-bound ones (TMA/FP4/clusters/PDL: `fp4_dense_tma`, `moe_fp4_tma`, `decode_cluster`,
`dense_tc` partially, `doorbell_abort`, `red_control`) are the minority. So AMD kernel paths for sampler,
GQA attention, KV cache formats, PLE, routing and QSA selection have no parity test in a HIP build.
Fix: move the portable synthetic tests out of the CUDA blocks (the shim already provides the API);
keep an explicit allowlist of NVIDIA-only tests with the reason per file.

### F2 HIGH / cannot-fail (silent skip = pass) / multiple
QUOTED: `tests/models/glm5next/pack_test.cpp:66-69`
`std::printf("SKIP: no tiny pack ...\n"); return 0;` — same pattern in glm5next `cache_test.cpp:49`,
`cache_buf_test.cpp:63`, `forward_test.cpp:94`, `model_load_test.cpp:63`, `place_test.cpp:71` (fixture
generation via `std::system("python3 .../glm5next_tiny_pack.py")` failing, or no python, turns six tests
green with zero assertions); `tests/kernels/logprobs_parity.cpp:148`
`{ std::printf("logprobs_parity: no GPU, skipped\n"); return 0; }`;
`tests/models/qwen4exp/kernels/qsa_two_pass_parity.cpp:336` `printf("SKIP: no CUDA device\n"); return 0;`;
`tests/models/glm5next/prompt_moe_parity.cpp:580-581` "MMQ not built, skipping" `return 0;`;
`decode_cluster_parity.cpp:14` documents "skipped (exit 0) without cluster support".
Impact: ctest reports PASS, indistinguishable from a real pass; on a HIP box (F1/F7) several of these are
exactly the paths that would silently never run. The repo's own convention elsewhere is exit 77.
Fix: return 77 in all of these and register `SKIP_RETURN_CODE 77` (F6).

### F3 HIGH / orphaned tests never run / registration
QUOTED: no reference in any `*.cmake`/`CMakeLists.txt` (verified by search) for
`tests/models/qwen4exp/dflash2_vocab_test.cpp`, `tests/models/qwen4exp/dmtp_parity_test.py`,
`tests/program/deepseek_prefill_admission_test.py`, `tests/program/prompt_cache_resume_drift_test.py`,
`tests/program/prompt_cancel_test.py`, `tests/program/prompt_yield_test.py`
(plus 6 header/data files that are legitimately includes: `exl3_reference.hpp`, `redzone.hpp`,
`nvfp4_oracle.hpp`, `tool_form_fixture.hpp`, 2 `.inc`).
Impact: 54 inventoried functions never execute in any build. Worst case is `dflash2_vocab_test.cpp` — it is
precisely the malformed-list refusal coverage ("a repeated base id", "a negative id", "an id at n_vocab",
lines 82-87) whose absence is noted in F9; it exists but is dead. The four program Python tests cover
prompt cancel/yield/cache-resume behaviour with no other test in scope.
Fix: register them (cpu/gpu label as appropriate) or delete with a stated reason.

### F4 MEDIUM-HIGH / invariance-only oracle, and HIP gets the weaker twin / hc_fp8_mix
QUOTED: `tests/models/qwen4exp/kernels/hc_fp8_mix_parity.cpp:3-4` "Prints a checksum of all outputs, so
two builds compare by it" and `:144-146` prints the checksum, `return bad == 0 ? 0 : 1;` on window-width
mismatches only. The checksum is never asserted against a stored value, and there is no CPU oracle in this
file: a kernel returning constant zeros at every width passes. The oracle version
`hc_fp8_mix_ref_parity.cu` is CUDA-only (F1), while the invariance-only version is the one re-registered
for HIP (CMakeLists.txt:3455). Same shape, lesser degree: `q8_wide_window_test.cpp` (invariance only),
`bf16_chunk_test.cpp` / `e4m3_producers_test.cpp` (A/B vs sibling kernels), and pure replaced-path A/B in
`route_plan_parity`, `dec_commit_parity`, `s2_expert_grouped_parity`, `gdn_seg_split_parity`,
`ple_win_parity`, `qsa_topk_parity` (vs `qsa_block_topk_ref`) — these prove "same as before", not "right";
a bug shared by both paths, or present in the reference kernel, is invisible.
Fix: assert the printed checksum against a frozen value (as `iq_avx512_test`/`gqa_attn_parity` already do
with frozen hashes), and register the ref-oracle twin for HIP.

### F5 MEDIUM / assertion hole / tests/program/grammar_llama_parser_test.cpp:163-176
QUOTED: `for (auto rule : parsed_grammar.rules) { for (uint32_t i = 0; i < rule.size(); i++) { ... llama_grammar_element expected_element = expected_rules[index];`
Impact: `verify_parsing` checks `symbol_ids.size()` (line 133) but never `rules`/element count. A parser
that emits too few rules/elements passes (loop simply ends); too many reads `expected_rules[index]` out of
bounds (UB in the test itself). The claim header promises "the same rule names, rule ids and element lists".
Fix: assert total element count equals `expected_rules.size()` before the loop.

### F6 MEDIUM / skip-code inconsistency / registration
QUOTED: `CMakeLists.txt:803` `basalt_gpu_test(NAME kda_parity COMMAND kda_parity)` with no
`SKIP_RETURN_CODE`, while the binary returns 77 on no/wrong device.
Impact: 98 scope files return 77; 35 of them (all glm5next kernel/model tests, museglimmer pack tests,
`nemotron_h/mamba2_parity_test.cu`, `head_topk_parity`, `i8p_head_parity`, `flash_next_i8_parity`, several
Python tests with no ctest registration found) have no `SKIP_RETURN_CODE 77`, so ctest counts them FAIL —
not skip — on a box without the right GPU/pack. Fail-closed is defensible, but it is inconsistent with the
93 registrations that do declare it, and it trains readers to ignore red gpu runs, which then hides real
failures. Combined with F2 (return 0) the suite has all three behaviours for the same situation.
Fix: pick one convention (77 + SKIP_RETURN_CODE) and apply it uniformly.

### F7 MEDIUM / arch gate excludes supported AMD / glm5next + others
QUOTED: `tests/models/glm5next/kernels/kda_parity.cpp:79` `if (prop.major == 12) {` … `:86`
`std::printf("SKIP: no sm_120 device\n"); return 77;` — repeated in 15 glm5next files
(cache_buf, forward, model_load, place, bench, cell_expand, expert_sum, head_transpose, idx_score,
idx_select, kda_front, kda_norm, kpool, mla_sparse). On HIP `cudaDeviceProp` is `hipDeviceProp_t`
(`include/basalt/gpu/runtime.hpp:79`), whose major encodes the gfx generation: gfx1201 passes by
coincidence of numbering, **gfx1101 (a supported RDNA3 target, BASALT_HIP_ARCHES default
`gfx1201;gfx1101`, CMakeLists.txt:17) always skips**. Related: `q8_gemm_test.cpp:770` `prop.major < 12`
skips gfx1101; `dec_gdn_parity.cpp:1005` `if (p.major < 9)` "needs thread-block clusters" passes on both
AMD generations although HIP has no clusters — the gate measures the wrong thing on HIP either way.
Fix: gate on backend/arch explicitly (`BASALT_BACKEND_HIP` + gcnArchName, as `moe_mxfp4_wmma_parity.cpp:296-298`
already does correctly), not on compute-capability major.

### F8 MEDIUM / golden-fixture and real-pack dependence / multiple
QUOTED: `tests/models/museglimmer/forward_test.cpp:41` `skip: no Muse Glimmer pack (argument or
BASALT_MUSEGLIMMER_PACK) or no GPU` (exit 77); same for museglimmer attn_w4a4/batch_draft/draft/kv_state/
stq_pack/vision_pack, qwen35 checkpoint/prompt_split/split (`BASALT_QWEN35_PACK`), inkling2
checkpoint_round_trip (`BASALT_INKLING2_PACK`), and argv-pack tests `dec_moe_parity <shard1.gguf>`,
`native_expert_parity <shard.gguf>`, `dequant_bf16_test SHARD1.gguf`, `ple_q5_parity`, `q5_projection_parity`,
`ple_dev_parity PACK`. None of these can run in hosted CI (cpu label only) or on a fresh checkout; they
only run where a human supplies the pack. Golden data: `ple_oracle_vectors.inc` / `qsa_oracle_vectors.inc`
are generated files with provenance comments ("Sources, none of them this project's own code") but no
generator for them was found under `tools/`/`scripts/` by search, so they cannot be regenerated or audited
in-repo; frozen output hashes in `iq_avx2_test.cpp:155` (`h == fz.hash || h == kFrozenAlt[...]`),
`iq_avx512_test`, `gqa_attn_parity.cpp:1247-1249`, `stq_pair1_parity` fixture checksums and
`exl3_cpu_parity.cpp:105` (`sum != 0x9f37aa70u`) pin current behaviour — they catch change, not correctness,
and the alt-hash acceptance in iq_avx2 widens that further. `iq_parity` depends on generated fixtures
(`tools/iq_fixture.py`, CTest fixture ordering) — that one is at least regenerable.
Fix: ship tiny synthetic packs for the pack-gated tests (glm5next already proves the pattern), check in
the `.inc` generators, and keep frozen hashes only beside an independent oracle (mostly already true).

### F9 MEDIUM / missing bounds & malformed-pack cases / pack readers
QUOTED: `tests/models/glm5next/pack_test.cpp:44` "The two refusal cases in main() rewrite the pack" —
the entire malformed coverage for that reader is two cases (fp32 experts, renamed geometry key), and both
are skipped when the pack is a real one (`:162` `SKIP: %s is not a fixture, so its layout cannot be patched`).
`museglimmer/stq_pack_test.cpp:3` claims "rejects malformed STQ entries" but needs a real STQ pack to run
at all (F8). Good synthetic coverage exists in `qwen4exp/meta_test.cpp` (shape refusals),
`dflash2_checks_test.cpp` (span wrapping/negative/odd/outside), `linear_types_test.cpp`,
`llama_qwen3/config_test.cpp` / `qwen3_moe/config_test.cpp` (synthetic GGUF in temp dir) — and in the
orphaned `dflash2_vocab_test.cpp` (F3). Absent in scope: truncated file/section, tensor offset+size
overflow or overlap, duplicate tensor names, zero/huge geometry values (block_count 0, negative dims),
meta JSON with wrong types, for the glm5next/museglimmer/qwen35/inkling2 pack readers. Kernel-side bounds
are much better (out-of-range ids in `prefill_route_count_test`, masked/-1 cells in QSA/MLA tests, tails
and non-tile multiples throughout).
Fix: synthetic malformed-pack builder per reader (truncate, overflow offset, overlap, duplicate, bad
type) run as cpu tests; register dflash2_vocab_test.

### F10 MEDIUM / unchecked device calls / 104 files
QUOTED: `tests/models/qwen4exp/kernels/hc_fp8_mix_parity.cpp:24-26`
`cudaMalloc(&d, v.size() * sizeof(V)); cudaMemcpy(d, v.data(), ...); return d;`
Impact: 1,499 bare `cudaMalloc/Memcpy/Memset/Free/Synchronize` statements with discarded status across
104 scope files (worst: `hc_fused_parity` 156, `native_expert_parity` 131, `dense_ops_parity` 97,
`window_gemm_parity` 70). Where the subsequent comparison is A/B or invariance (F4), a failed launch or
copy on both sides compares two stale/zero buffers and passes; where a CPU oracle exists it usually still
fails, but with a misleading numeric diff instead of the real error. Only 63 `cudaGetLastError` mentions
in scope.
Fix: route through the existing `ck/CK/check` helpers; at minimum check every synchronize.

### F11 LOW / loose tolerances / several
QUOTED: `tests/models/museglimmer/attn_w4a4_test.cpp:136` `check(rel < 0.12, ... "within NVFP4's rounding")`;
`tests/models/qwen35/moe_parity_test.cpp` tail `return r_pair < 0.05 && r_mmq < 0.05 ? 0 : 1;`;
`tests/models/qwen4exp/prefill/prefill_fp4_test.cpp:821` `fe.rms <= 0.2 && fm.rms <= 0.2`;
`tests/models/qwen4exp/kernels/q80_proxy_parity.cpp:285` `max_rel > 0.5` fails.
Impact: quantization-justified in context, but a 5-20% RMS band will not catch a wrong scale, dropped
expert, or transposed block that a tighter per-element bound would. Most other tests are bitwise or
<=1e-3, so these stand out.
Fix: add a structural check beside the loose band (argmax/top-k agreement, per-row max bound).

### F12 LOW / benches registered as tests / q4_attn_bench, glm5next bench
QUOTED: `CMakeLists.txt:2420` `basalt_gpu_test(NAME q4_attn_bench COMMAND q4_attn_bench)`; the binary
prints timings and `return 0;` (`q4_attn_bench.cpp:118`). Same for `glm5next_kernel_bench`
(CMakeLists.txt:854). Both are gated by `BASALT_BUILD_BENCH` (default OFF), so impact is limited to
bench builds reporting two always-green "tests".
Fix: register benches without the test label, or give them a checksum assertion.

## What is genuinely strong (verified, not assumed)

- Oracles: independent double-precision CPU references are the norm in kernels/models; several headers
  explicitly separate "against the spec" from "against the replaced kernel" (router_top10, gr_parity,
  gdn_parity, ple_parity three-oracle split).
- Vacuity guards: dropped>0 / swapped>0 / "no power" / negative controls (shared_expert trap check
  `rel_wrong > 0.5`, mmvq_multi, flash_next_i8, red_control sanitizer plant).
- Edge shapes: tails, non-tile multiples, window-width invariance 1..8/16, ties, masked/-1 ids, NaN/inf
  codes, subnormals — consistently present in kernel tests.
- Program tests: synthetic, CPU-only, exact-text assertions (protocol_lines, grammar suite, gpu_select
  error texts, batch_plan); Python tests use raise/fails-list with real exit codes, not bare asserts
  (only deepseek_prefill_admission relies on assert, and it is orphaned per F3).
- `moe_mxfp4_wmma_dispatch_test` + `moe_mxfp4_wmma_parity` are the model for AMD coverage: host-side arch
  contract checks for gfx1101/gfx120x plus on-device parity that refuses scalar fallback
  (`require(try_wmma(p, nullptr), "expected a WMMA launch, not scalar fallback")`).

## Appendix — every function by name, grouped per file

Tags: backend registration (`both` = unconditional, `both*` = explicitly CUDA+HIP, `CUDA-only`,
`HIP-only`, `ORPHAN` = no CMake reference), `skip77`, `pack-gated`, `SILENT-SKIP-0` (F2),
invariance/A-B notes (F4), `BENCH`. Assertion verdict from body classification + main-tail read.

- `tests/kernels/bf16_bits_test.cpp` [4 fn; both; check-via-return/bad-count (verified in digest)]: ggml_bf16@23, previous_bf16@29, is_nan_bits@34, run_bf16_bits_test@38
- `tests/kernels/bf16_chunk_test.cpp` [14 fn; both; A/B vs FP32 kernels; skip77; asserts-ok]: ck@29, dev@35, dev_n@41, host@47, to_bf@53, from_bf@59, pair@66, round_rows@76, row_amax@87, all_finite_f32@100, all_finite_bf16@108, close@117, report@130, main@136
- `tests/kernels/bf16_gemv_parity.cpp` [4 fn; both*; asserts-ok]: check@31, rel_l1@38, reference@48, main@61
- `tests/kernels/cpu/avx_bench.cpp` [4 fn; both; BENCH; check-via-return/bad-count (verified in digest)]: fill@51, run_mt@66, run_1t@88, main@98
- `tests/kernels/cpu/cpu_quota_test.cpp` [2 fn; both; asserts-ok]: require@16, main@23
- `tests/kernels/cpu/iq1_avx2_test.cpp` [7 fn; both; skip77; asserts-ok]: fill_iq1_rows@24, quantize_q8k@61, dequant_q8k@75, test_rows@90, test_native_dispatch@198, run_bench@272, main@340
- `tests/kernels/cpu/iq_avx2_test.cpp` [10 fn; both; asserts-ok]: fill@45, add@60, dequant_q8_K@68, fnv@90, frozen_rows@100, now_ms@165, check_q8_1_finite@171, check_q8_k_edge@274, check_multitoken_bounds@336, main@496
- `tests/kernels/cpu/iq_avx512_test.cpp` [5 fn; both; asserts-ok]: fill@52, dequant_q8_K@66, fnv@74, now_ms@79, main@85
- `tests/kernels/cpu/kq_cpu_rows_test.cpp` [8 fn; both; skip77; asserts-ok]: quantize_rows@26, quantize_acts@40, dequant_act@54, test_rows_type@86, test_kq256_gu@198, test_native_dispatch@247, run_bench@322, main@374
- `tests/kernels/cpu/mxfp4_cpu_rows_test.cpp` [7 fn; both; skip77; asserts-ok]: mode_name@29, run_mode@39, swiglu_d@58, check@72, check_dispatch@172, run_bench@231, main@312
- `tests/kernels/cpu/mxfp8_cpu_rows_test.cpp` [11 fn; both; skip77; asserts-ok]: fill@40, same@63, ref_dot@68, check@90, check_codes@148, check_ranges@196, ns_per@231, run_rows@245, bench@250, check_native@342, main@403
- `tests/kernels/cpu/nvfp4_cpu_rows_test.cpp` [8 fn; both; skip77; asserts-ok]: mode_name@20, run_mode@31, card_softcap@55, card_softcap@56, check@60, check_extremes@177, check_native_softcap@235, main@290
- `tests/kernels/cpu/pool_native_test.cpp` [6 fn; both; asserts-ok]: fill_nvfp4_blob@38, fill_blob@60, serial_expert@94, wide_gateless_mxfp4@126, now_ms@172, main@178
- `tests/kernels/cpu/pool_shared_test.cpp` [1 fn; both; asserts-ok]: main@33
- `tests/kernels/cpu/pool_stress.cpp` [1 fn; both; check-via-return/bad-count (verified in digest)]: main@38
- `tests/kernels/cpu/router_dot_parity.cpp` [1 fn; both; asserts-ok]: main@21
- `tests/kernels/dense_kv_k8v5_parity.cpp` [6 fn; CUDA-only; asserts-ok]: ck@23, dalloc@26, fwht@32, deq_k@42, deq_v@43, main@51
- `tests/kernels/dense_ops_parity.cpp` [7 fn; both*; skip77; asserts-ok]: up@28, down@34, randn@40, report@45, bf@55, fb@61, main@70
- `tests/kernels/dense_window_bench.cpp` [1 fn; CUDA-only; skip77; BENCH; check-via-return/bad-count (verified in digest)]: main@18
- `tests/kernels/dequant_bf16_test.cpp` [3 fn; CUDA-only; pack-gated; asserts-ok]: cpu_block@23, bf16_to_f32@41, main@50
- `tests/kernels/dequant_f16_parity.cpp` [5 fn; CUDA-only; asserts-ok]: cpu_q8_0@27, cpu_iq4_xs@28, cpu_q5_k@29, cpu_q6_k@30, main@34
- `tests/kernels/doorbell_abort_test.cu` [14 fn; CUDA-only; skip77; asserts-ok]: consume@27, read_payload@34, poll_stream@38, release_waiters@48, set_bell@74, set_case@79, reset_bell@84, fail@99, check@109, drain@113, wait_for_consumer@119, passed@128, publish@134, main@141
- `tests/kernels/ds41_peer_parity.cpp` [9 fn; CUDA-only; asserts-ok]: check@34, ck@40, f16_bits@47, random_rows@54, nvfp4_rows@76, dalloc@88, nm@95, one_pair@100, main@337
- `tests/kernels/e4m3_producers_test.cpp` [4 fn; both; A/B vs quantize; skip77; check-via-return/bad-count (verified in digest)]: dev@21, host@27, randn@32, main@40
- `tests/kernels/elementwise_parity.cpp` [3 fn; both*; asserts-ok]: check@31, rel_l1@38, main@49
- `tests/kernels/exl3_cpu_parity.cpp` [11 fn; both; asserts-ok]: err_of@45, cpu_expert@67, decoder_checks@86, parity@114, tiny_block_checks@200, wide_group_checks@289, fmt_checks@327, row_bound_check@355, extreme_checks@372, bench@455, main@477
- `tests/kernels/exl3_gpu_parity.cpp` [19 fn; both; asserts-ok]: err_of@48, err_ok@64, weight_d@67, fmt_of@81, pair_type@92, pair_lab@93, fmt_pair_of@98, plan@142, run@158, reference_checks@177, pair_reference_checks@221, gpu_parity@271, gpu_bench_fmt@443, gpu_bench@517, gpu_bench_pair@523, pair_clamped_gpu_check@530, pair_v8_grouped_check@592, gpu_bench_pair_v8_dev@752, main@870
- `tests/kernels/exl3_ngram_parity.cpp` [23 fn; CUDA-only; check-via-return/bad-count (verified in digest)]: fail@38, bits_of@43, half_value@50, half_from_double@57, mul1_table@71, pack@89, oracle@102, pick_scale@115, random_row@120, pattern_row@127, same_bits@147, check_geometry@167, check_decoder@183, put@214, put_name@220, TempFile@228, io_requests@238, tiny_consts@249, head_of@260, check_table@266, check_bias_range@444, check_checksums@477, main@502
- `tests/kernels/exl3_reference.hpp` [9 fn; ORPHAN; check-via-return/bad-count (verified in digest)]: put_f16@27, get_f16@31, random_blob@38, hadamard_d@48, matrix_d@62, decode@79, run@94, inputs@104, bpw@112
- `tests/kernels/expert_plan_width_test.cpp` [6 fn; both; asserts-ok]: check@9, Buffer@15, set@17, get@18, test@25, main@62
- `tests/kernels/flash_next_i8_parity.cpp` [6 fn; HIP-only; skip77; check-via-return/bad-count (verified in digest)]: h2f@20, make_i8row_weights@26, cpu_i8row_ref@38, check_rms@63, test_i8row_shape@79, main@192
- `tests/kernels/fp4_dense_tma_test.cpp` [14 fn; CUDA-only; skip77; asserts-ok]: ck@25, code_value@33, ue4m3@34, make_planes@44, decode_act@64, dev_copy@77, from_bf16@84, host_copy@93, reference@102, main@126, rnd@276, time_ms@281, bench_planes@296, bench@304
- `tests/kernels/fp8_a8_gemm_test.cu` [13 fn; both; skip77; asserts-ok]: main@19, e4m3f@60, bf16f@65, bf16_of@71, fnv@78, parallel@84, make_inputs@98, check_ref@126, store@160, time_us@166, run@185, stress_count@217, main@226
- `tests/kernels/fp8_gemm_test.cpp` [5 fn; both; skip77; asserts-ok]: ck@20, e4m3@26, fill_w@33, fill_x@44, main@55
- `tests/kernels/gdn_seg_split_parity.cpp` [7 fn; CUDA-only; A/B bitwise; skip77; asserts-ok]: up@24, randn@30, randbf@35, zeros@45, same@51, run@66, main@165
- `tests/kernels/gqa_attn_parity.cpp` [17 fn; CUDA-only; skip77; asserts-ok]: ck@29, dev@36, h2f@42, ref_attn@45, add@73, e4m3_value@81, e4m3_code@87, e2m1_code@103, e2m1_value@109, quant4@113, code_at@131, alloc4@134, free4@144, hadamard256@152, bf16_from_f32@164, f32_from_bf16@171, main@180
- `tests/kernels/gqa_far_parity.cpp` [9 fn; CUDA-only; skip77; asserts-ok]: ck@30, dev_bytes@37, host_bytes@42, bytes@58, fill@91, same@119, down@134, report@141, main@148
- `tests/kernels/gqa_window_parity.cpp` [8 fn; CUDA-only; skip77; asserts-ok]: ck@46, dev@53, h2f@59, draw@62, quantize@81, make_cache@98, ref_row@113, main@142
- `tests/kernels/i8_gemm_epilogue_test.cpp` [14 fn; both; skip77; pack-gated; asserts-ok]: bf16_rne@31, stress_count@38, get@61, fill_plane@71, time_us@87, read_shapes@108, random_codes@120, route_name@131, cpu_parity@154, find_route@260, cpu_parity_all@273, per_cta@333, run_bench@342, main@407
- `tests/kernels/iq1s_parity.cpp` [24 fn; CUDA-only; asserts-ok]: add@46, rms@53, rel_max@55, check@58, f16_bits@65, random_rows@72, dequant@93, silu@101, ref_expert@104, nm@126, nvfp4_rows@137, make_expert@149, cpu_pair@181, cpu_dot@287, ck@337, dalloc@343, up@349, down@350, q81_deq@357, gpu_mmvq@370, gpu_pair@429, cpu_exact_dots@610, cpu_bench@671, main@728
- `tests/kernels/iq_multi_parity.cpp` [22 fn; both*; asserts-ok]: ck@51, dalloc@58, name_of@66, block_values@86, nvfp4_scale_byte@90, nvfp4_tail_scale@104, append_nvfp4_tail@111, random_rows@120, random_x@151, mxfp4_dequant_host@160, check_mxfp4_edge_scales@170, dequant_q8_1@198, check_mmvq@210, check_mmvq_mma@276, run@404, result@410, check_grouped@421, check_grouped_ref@449, time_ms@550, bench@566, check_q8_1_finite@656, main@720
- `tests/kernels/iq_parity.cpp` [1 fn; CUDA-only; asserts-ok]: main@27
- `tests/kernels/kernels_header_suite_main.cpp` [1 fn; both; check-via-return/bad-count (verified in digest)]: main@6
- `tests/kernels/logprobs_parity.cpp` [6 fn; CUDA-only; SILENT-SKIP-0; asserts-ok]: next_u64@37, unit@43, normal@44, reference@48, run_width@64, main@146
- `tests/kernels/mmvq_multi_parity.cpp` [17 fn; both*; asserts-ok]: sane_half@81, ck@90, compare@98, sweep@189, fill@249, count_diff@278, compare_mma@292, mma_section@334, bench@351, half_to_double@400, compare_q80@406, q80_section@475, q80_segments_section@485, q80_heads_section@549, q80_mma_edges_section@630, bench_q80@693, main@737
- `tests/kernels/mmvq_wide_parity.cpp` [9 fn; CUDA-only; asserts-ok]: sane_half@43, ck@48, fill_weights@54, compare_case@84, test_graph_capture@152, test_width_invariance_and_control@227, test_invalid_args@301, run_bench@326, main@429
- `tests/kernels/moe_ffn_parity.cpp` [12 fn; both*; asserts-ok]: up@34, down_@40, ue4m3@46, at@58, random_mat@65, add@77, finish@83, report@86, u2f@95, f2u@100, bf16_to_f@105, main@109
- `tests/kernels/moe_fp4_tma_test.cpp` [32 fn; CUDA-only; skip77; asserts-ok]: ck@47, Dev@56, as@60, up@62, down@65, parallel@71, fail@81, bf16@86, to_bf16@92, same_bits@97, e4m3_value@99, e2m1_value@103, e4m3_code@108, e2m1_code@126, round_row@146, make_blobs@187, rows@215, from_lists@217, make_tokens@231, edge_lists@249, moved@272, read_routing@281, run_layer@306, fnv@396, check_plan@402, planes_equal@418, check_tokens@424, check_products@441, check_zero_and_guard@535, check_moved@550, print_hash@568, main@576
- `tests/kernels/moe_mxfp4_wmma_dispatch_test.cpp` [1 fn; both; asserts-ok]: main@10
- `tests/kernels/moe_mxfp4_wmma_parity.cpp` [16 fn; both; skip77; asserts-ok]: require@23, ck@26, Device@31, Device@32, get@38, poison@43, scale_offset@46, fp8@48, fp4@54, add@61, l2@69, report@70, dot@129, read_mx@147, exercise@153, main@286
- `tests/kernels/moe_mxfp8_test.cpp` [6 fn; both; skip77; asserts-ok]: ck@21, e4m3_d@27, ue8m0_d@33, h2d@37, fill_blocks@40, main@59
- `tests/kernels/moe_mxfp8_tile_parity.cpp` [9 fn; CUDA-only; skip77; asserts-ok]: up@39, down_@45, e4m3@51, at@61, random_mat@66, add@78, report@86, bf@94, main@103
- `tests/kernels/narrow_bf16_parity.cu` [9 fn; CUDA-only; skip77; asserts-ok]: e4m3@23, e2m1_word@31, e2m1@37, e4m3f@52, e2m1f@58, bf16_nan@62, bf16_of@64, check@72, main@82
- `tests/kernels/native_expert_bench.cpp` [1 fn; CUDA-only; pack-gated; BENCH; asserts-ok]: main@29
- `tests/kernels/native_expert_parity.cpp` [25 fn; both*; pack-gated; asserts-ok]: rel@48, maxabs@54, check_blob@66, type_of@462, synthetic_blob@480, synthetic_nvfp4_blob@518, x86_table@551, x86_nvfp4_table@560, check_nvfp4_multi@562, check_nvfp4_cpu@658, gpu_nvfp4@802, find@950, read_pack_expert_layout@958, read_pack_expert@997, check_q5_1_min@1045, check_bf16_embd@1105, isa_tables@1166, check_cpu_pair@1176, check_q6k_embd@1294, check_q8_embd_hot@1352, check_q8k_one@1465, check_q8k_quant@1517, check_mxfp4@1536, check_gemma4@1898, main@2046
- `tests/kernels/nvfp4_planes_test.cpp` [1 fn; CUDA-only; skip77; asserts-ok]: main@15
- `tests/kernels/peer_tile_parity.cpp` [6 fn; CUDA-only; skip77; asserts-ok]: up@33, fill@42, make@59, run@101, check@140, main@147
- `tests/kernels/ple_bf16_parity.cpp` [7 fn; CUDA-only; asserts-ok]: put@27, row_bits@33, bf16_value@42, same@50, write_gguf@52, check_rows@74, main@93
- `tests/kernels/ple_gather_pool_test.cpp` [6 fn; CUDA-only; skip77; asserts-ok]: put@39, row_byte@47, write_gguf@57, same_bits@79, worker@93, main@127
- `tests/kernels/ple_q5_1_parity.cpp` [9 fn; CUDA-only; asserts-ok]: put@27, half_value@34, row_spec@48, put_row@91, want_value@107, write_gguf@111, same@134, check_rows@139, main@159
- `tests/kernels/ple_q5_parity.cpp` [1 fn; CUDA-only; check-via-return/bad-count (verified in digest)]: main@12
- `tests/kernels/q5_projection_parity.cpp` [1 fn; CUDA-only; pack-gated; check-via-return/bad-count (verified in digest)]: main@14
- `tests/kernels/q6k_vhead_parity.cpp` [7 fn; CUDA-only; asserts-ok]: ck@32, dequant_row@39, level@63, fit_group@66, lvl@95, scale@102, main@110
- `tests/kernels/q80_screen_parity.cpp` [8 fn; both*; asserts-ok]: ck@33, dequant@40, dequant_x@51, make_head@70, free_head@92, run_both@107, plant@120, main@135
- `tests/kernels/q8_gemm_test.cpp` [15 fn; both; skip77; asserts-ok]: ck@26, make_q8_0@33, ref_q8_double@57, init@97, codes@112, destroy@114, test_case@122, test_invariance_and_segmented@195, test_i8row_window_invariance@284, test_q8_planes_mmvq_parity@332, run_bench@459, run_bench_planes@589, test_native_entry@643, test_store_bf16@723, main@768
- `tests/kernels/q8_wide_window_test.cpp` [4 fn; CUDA-only; INVARIANCE-ONLY; asserts-ok]: need@23, make_planes@43, run@61, main@134
- `tests/kernels/quantize_act_parity.cpp` [9 fn; both*; asserts-ok]: check@30, f32_to_f16_bits@43, f16_bits_to_f32@44, reference_q8_0@46, run_case@70, nearest_int_host@138, reference_q8_K@145, run_case_k@177, main@235
- `tests/kernels/qwen4_mx8_prefill_parity.cpp` [10 fn; both; skip77; asserts-ok]: ck@33, e4m3@39, ue8m0@44, quant_block@47, fill_blob@77, dot@91, soff@109, products@117, bench@133, main@180
- `tests/kernels/red_control.cu` [4 fn; CUDA-only; skip77; check-via-return/bad-count (verified in digest)]: red_control_planted@32, red_control_clean@38, plant_and_check@45, main@56
- `tests/kernels/redzone.hpp` [2 fn; ORPHAN; check-via-return/bad-count (verified in digest)]: exact_alloc@36, exact_poisoned@49
- `tests/kernels/route_lossy_test.cpp` [3 fn; both; asserts-ok]: check@16, skip@24, run_route_lossy_test@45
- `tests/kernels/route_tail_skip_parity.cpp` [2 fn; CUDA-only; skip77; asserts-ok]: weight_rank@38, main@46
- `tests/kernels/row_norm_parity.cpp` [6 fn; both*; asserts-ok]: check@28, bits@35, ulps@42, layernorm_reference@50, layernorm_section@68, main@117
- `tests/kernels/sampler_parity.cpp` [30 fn; CUDA-only; asserts-ok]: check@27, reference_pick@36, reference_cut@72, run@104, step@139, host_philox_uniform@152, sampled_reference@166, kept_reference@229, sampled_cut@284, mirror_select@336, mirror_pick@365, sampled_k@402, mirror_sorted@407, mirror_prob@439, wide_sums@484, wide_first@515, wide_tail@529, mirror_pick_wide@553, mirror_prob_wide@564, wide_reference@573, mirror_pick_any@581, mirror_prob_any@584, probe_parity@590, sample@704, window_of@715, bench_sampled@723, split_parity@789, dist_loop@992, drawn_parity@1051, main@1248
- `tests/kernels/silu_parity.cu` [2 fn; CUDA-only; skip77; check-via-return/bad-count (verified in digest)]: compare@17, main@31
- `tests/kernels/stq_pair1_parity.cpp` [10 fn; both; asserts-ok]: err_of@305, cpu_expert@327, fixture_checks@346, dequant_checks@382, fmt_checks@414, parity@447, clamp_checks@525, vnni_bit_exact_check@581, codebook_bound_check@624, main@680
- `tests/kernels/window_gemm_parity.cpp` [22 fn; both*; skip77; asserts-ok]: e4m3@46, e2m1@51, bf16f@55, bf16_of@61, up@72, down@78, bf16_rows@85, value@97, make_mat@105, need@142, make_x@159, check_ref@169, parity@188, parity_swiglu@260, parity_q8@330, parity_multi@387, parity_packs@421, parity_row_scales@461, parity_drafter_rounding@547, parity_drafter_ffn@648, bench_call@743, main@812
- `tests/kernels/window_gemm_two_gpu.cpp` [6 fn; CUDA-only; skip77; asserts-ok]: fnv@39, up@55, alloc@62, run@75, setup@106, main@138
- `tests/models/glm5next/adapter_test.cpp` [4 fn; both; asserts-ok]: check@33, pack_vocab@51, test_grammar@66, main@87
- `tests/models/glm5next/cache_buf_test.cpp` [5 fn; both; SILENT-SKIP-0; skip77; pack-gated; asserts-ok]: check@20, file_exists@27, fixture@36, have_sm120@46, main@59
- `tests/models/glm5next/cache_test.cpp` [4 fn; both; SILENT-SKIP-0; pack-gated; asserts-ok]: check@17, file_exists@24, fixture@33, main@45
- `tests/models/glm5next/forward_test.cpp` [7 fn; both; SILENT-SKIP-0; skip77; pack-gated; asserts-ok]: check@39, file_exists@46, fixture@56, have_sm120@66, all_finite@77, argmax@82, main@90
- `tests/models/glm5next/kernels/bench.cpp` [4 fn; both; skip77; BENCH; check-via-return/bad-count (verified in digest)]: d_alloc@29, microseconds_per_call@42, report@71, main@78
- `tests/models/glm5next/kernels/cell_expand_parity.cpp` [6 fn; both; skip77; asserts-ok]: check@17, next@21, d_alloc@24, run_case@30, run_overlap_case@138, main@165
- `tests/models/glm5next/kernels/expert_sum_parity.cpp` [4 fn; both; skip77; asserts-ok]: check@20, operator@29, d_alloc@36, main@47
- `tests/models/glm5next/kernels/head_transpose_parity.cpp` [4 fn; both; skip77; asserts-ok]: check@18, operator@27, d_alloc@34, main@45
- `tests/models/glm5next/kernels/idx_score_parity.cpp` [4 fn; both; skip77; asserts-ok]: check@22, operator@31, d_alloc@38, main@49
- `tests/models/glm5next/kernels/idx_select_parity.cpp` [7 fn; both; skip77; asserts-ok]: check@21, next@30, unit@34, d_alloc@37, oracle_row@47, run_case@65, main@119
- `tests/models/glm5next/kernels/kda_front_parity.cpp` [6 fn; both; skip77; asserts-ok]: check@18, operator@27, butterfly_fold@35, d_alloc@43, copy_h2d@52, main@56
- `tests/models/glm5next/kernels/kda_norm_parity.cpp` [5 fn; both; skip77; asserts-ok]: check@18, operator@27, butterfly_fold@35, d_alloc@41, main@52
- `tests/models/glm5next/kernels/kda_parity.cpp` [5 fn; both; skip77; asserts-ok]: check@19, operator@28, oracle_step@36, d_alloc@56, main@67
- `tests/models/glm5next/kernels/kpool_parity.cpp` [4 fn; both; skip77; asserts-ok]: check@18, operator@27, d_alloc@34, main@45
- `tests/models/glm5next/kernels/mla_sparse_parity.cpp` [7 fn; both; skip77; asserts-ok]: check@19, next@23, unit@24, d_alloc@27, ref_head@34, run_case@60, main@141
- `tests/models/glm5next/model_load_test.cpp` [5 fn; both; SILENT-SKIP-0; skip77; pack-gated; asserts-ok]: check@20, file_exists@27, fixture@36, have_sm120@46, main@59
- `tests/models/glm5next/pack_test.cpp` [5 fn; both; SILENT-SKIP-0; pack-gated; asserts-ok]: check@18, file_exists@25, fixture@34, pack_too_big_to_patch@47, main@64
- `tests/models/glm5next/place_test.cpp` [5 fn; both; SILENT-SKIP-0; skip77; pack-gated; asserts-ok]: check@24, file_exists@31, fixture@40, have_sm120@50, main@63
- `tests/models/glm5next/prompt_moe_parity.cpp` [13 fn; both; SILENT-SKIP-0; asserts-ok]: ck@35, expect@42, DevBuf@53, alloc@57, upload@63, download@66, sane_half@71, quant_rows@76, dequant_rows@101, align_stride@110, test_quant_pair@117, bench_prompt_moe@429, main@575
- `tests/models/hy4flash/prompt_steps_test.py` [4 fn; both; skip77; check-via-return/bad-count (verified in digest)]: tokens@16, last_row@25, log_softmax@32, main@38
- `tests/models/inkling2/checkpoint_round_trip.cpp` [12 fn; both; skip77; pack-gated; asserts-ok]: check@34, kv_equal@39, greedy@51, fold_turn@70, same_bits@87, draft_at@93, save_running@112, restore_running@129, clobber_with_short_conversation@137, exercise_length@155, round_trip@245, main@267
- `tests/models/inkling2/native_expert_cpu_parity.cpp` [9 fn; both; skip77; asserts-ok]: fill@38, rows_f32@56, swiglu_ref@62, q8_k_values@67, q8_0_values@77, actq_values@88, add@96, matvec@107, main@119
- `tests/models/llama_qwen3/config_test.cpp` [13 fn; both; check-via-return/bad-count (verified in digest)]: push_u32@25, push_u64@28, push_f32@31, push_str@36, add_str@41, add_u32@46, add_f32@51, add_bool@56, add_vocab@60, write_temp@68, check_model@108, check_nemotron_super_49b_block_configs@158, main@258
- `tests/models/mistral5/nemochonk_flash_test.cpp` [10 fn; both; asserts-ok]: expect@29, bf16_round@36, softplus_ref@45, sigmoid_ref@47, test_sdsa_32_heads@49, test_stream_step_5632@168, test_gdp_decay_lower_bound@229, test_router_bias_space@279, test_latent_combine_1536@340, main@382
- `tests/models/museglimmer/adapter_test.cpp` [2 fn; both; pack-gated; asserts-ok]: check@24, main@33
- `tests/models/museglimmer/attn_parity.cpp` [5 fn; both; skip77; asserts-ok]: check@23, ck@28, fp16@35, run@38, main@142
- `tests/models/museglimmer/attn_w4a4_test.cpp` [10 fn; both; skip77; pack-gated; asserts-ok]: check@33, ck@38, host_copy@45, dev_alloc@50, code_value@57, ue4m3@58, weight_rows@65, decode_act@77, product_case@90, main@143
- `tests/models/museglimmer/batch_draft_test.cpp` [3 fn; both; skip77; pack-gated; asserts-ok]: check@26, need@31, main@42
- `tests/models/museglimmer/draft_test.cpp` [3 fn; both; skip77; pack-gated; asserts-ok]: check@29, need@34, main@43
- `tests/models/museglimmer/forward_test.cpp` [2 fn; both; skip77; pack-gated; asserts-ok]: check@29, main@36
- `tests/models/museglimmer/glue_parity.cu` [12 fn; both; skip77; asserts-ok]: ref_block_sum@24, ref_inv_rms@42, ref_add_norm@48, ref_ffn_end@54, ref_merge@77, ok@112, up@123, zeros@130, rnd@137, glue@144, merge@190, main@242
- `tests/models/museglimmer/kv_nvfp4_parity.cu` [13 fn; both; skip77; asserts-ok]: check@31, ck@35, up@41, down@48, e4m3@57, e4m3_nearest@59, e2m1_nearest@67, quantize_cell@77, dequantize_cell@93, write_format@103, decode@167, prompt@231, main@296
- `tests/models/museglimmer/kv_state_test.cpp` [8 fn; both; skip77; pack-gated; asserts-ok]: check@27, need@32, greedy@39, save@52, restore@65, token_at@73, run@75, main@146
- `tests/models/museglimmer/stq_dense_parity.cu` [15 fn; both; skip77; asserts-ok]: check@38, need_cuda@43, fill_random@58, upload@82, dev@91, compare_vecs@106, make_inputs@120, to_bf16@128, test_all_rates@139, test_geometries_and_t_identity@175, test_swiglu_mlp_and_graph@253, test_mixed_rate_mlp@345, test_attn_merge_stq_fusion@418, run_bench@511, main@611
- `tests/models/museglimmer/stq_pack_test.cpp` [2 fn; both; skip77; pack-gated; asserts-ok]: check@17, main@25
- `tests/models/museglimmer/stq_prompt_parity.cu` [12 fn; both; skip77; asserts-ok]: check@31, need_cuda@36, fill_random@51, upload@71, dev@80, agg_rel_err@89, make_inputs@99, test_all_rates@107, test_row_and_chunk_invariance@134, test_prompt_mlp@212, run_bench@283, main@341
- `tests/models/museglimmer/vision_kernels_test.cpp` [9 fn; both; skip77; asserts-ok]: check@25, download@46, bf16_to_float@53, taps@61, layernorm@70, position@83, embed_case@100, pool_case@142, main@194
- `tests/models/museglimmer/vision_pack_test.cpp` [5 fn; both; skip77; pack-gated; asserts-ok]: check@31, pattern@37, bf16@52, group_case@60, main@117
- `tests/models/nemotron_h/mamba2_parity_test.cu` [11 fn; both; skip77; check-via-return/bad-count (verified in digest)]: silu_cpu@19, softplus_cpu@20, lcg@22, randf@26, dev_alloc@31, dev_read@42, max_abs_err@49, test_conv_prep_and_scan@55, test_gated_group_rmsnorm_and_relu2@192, test_pattern_parsing@251, main@299
- `tests/models/qwen35/checkpoint_round_trip.cpp` [6 fn; CUDA-only; skip77; pack-gated; asserts-ok]: check@23, greedy@29, save@48, restore@64, round_trip@72, main@124
- `tests/models/qwen35/linear_types_test.cpp` [3 fn; both; asserts-ok]: check@10, has@14, main@17
- `tests/models/qwen35/moe_parity_test.cpp` [1 fn; CUDA-only; skip77; pack-gated; asserts-ok]: main@30
- `tests/models/qwen35/prompt_split_test.cpp` [8 fn; CUDA-only; skip77; pack-gated; asserts-ok]: check@23, die@27, greedy@32, save@48, two_cards@66, run@82, compare@125, main@139
- `tests/models/qwen35/split_plan_test.cpp` [6 fn; both; asserts-ok]: check@19, cards@33, spec@50, expect@61, expect_error@68, main@75
- `tests/models/qwen35/split_test.cpp` [15 fn; CUDA-only; skip77; pack-gated; asserts-ok]: check@30, die@35, fnv@39, save@64, restore@73, canonical@81, window@93, n_cards@109, two_cards@123, run@137, vision_run@236, compare@268, compare_three@285, has_tensor@301, main@309
- `tests/models/qwen3_moe/config_test.cpp` [12 fn; both; check-via-return/bad-count (verified in digest)]: push_u32@24, push_u64@27, push_f32@30, push_str@35, add_str@40, add_u32@45, add_f32@50, add_bool@55, add_vocab@59, write_temp@67, check_model@111, main@173
- `tests/models/qwen4exp/cli/kv_batch_test.cpp` [2 fn; both; asserts-ok]: check@7, main@12
- `tests/models/qwen4exp/dense_i8_test.cpp` [2 fn; both; asserts-ok]: check@15, main@20
- `tests/models/qwen4exp/dflash2_checks_test.cpp` [3 fn; both; asserts-ok]: check@12, entry@17, main@24
- `tests/models/qwen4exp/dflash2_vocab_test.cpp` [10 fn; ORPHAN; asserts-ok]: check@14, fixture@19, fixture@32, resolve@42, lists@55, copy@107, same@113, consistent@120, rows@132, main@228
- `tests/models/qwen4exp/dmtp_forward_test.cpp` [4 fn; CUDA-only; pack-gated; check-via-return/bad-count (verified in digest)]: fail@35, read_all@40, read_case@58, main@83
- `tests/models/qwen4exp/dmtp_ops_test.cpp` [9 fn; CUDA-only; asserts-ok]: ck@29, up@36, down@44, to_bf16@51, from_bf16@56, randn@63, report@71, norm_ref@85, main@99
- `tests/models/qwen4exp/dmtp_parity_test.py` [11 fn; ORPHAN; check-via-return/bad-count (verified in digest)]: die@52, run@56, write_safetensors@66, synthetic_config@87, build_pack@108, check_record@149, read_case_bin@168, write_case_bin@185, read_out@197, diff@208, main@222
- `tests/models/qwen4exp/kernels/cvec_parity.cpp` [6 fn; CUDA-only; asserts-ok]: ck@26, dalloc@33, up@40, down@42, check@49, main@56
- `tests/models/qwen4exp/kernels/dec_commit_parity.cpp` [34 fn; CUDA-only; A/B vs replaced path; asserts-ok]: host@72, make_gdn@82, gdn_ref@96, gdn_new@104, make_qsa@118, qsa_ref@136, qsa_snapshot@148, qsa_restore@158, set_commit@170, parity@177, bench@245, bench_seg@298, contention@372, fin_blocks@412, mapped@421, rig_args@447, rig_begin@456, rig_rest@462, rig_commit@467, wait_begun@469, rig_finish@475, rig_snapshot@477, rig_init@494, finisher_tests@523, chain_us@651, finisher_bench@672, gdn_cpu@753, lazy_args@799, lazy_init@806, lazy_begin@817, lazy_pass@823, lazy_tests@830, lazy_bench@1067, main@1124
- `tests/models/qwen4exp/kernels/dec_gdn_parity.cpp` [25 fn; both*; skip77; asserts-ok]: fmt@64, sane_half@71, mat_bytes@76, rand_mat@78, upload@96, randn@104, bf16@110, make_layer@124, make_bufs@153, clear@166, run_ref@177, run_gdnf@201, down@237, cmp_f@245, cmp_b@259, parity_gdnf@267, cpu_seg@314, cpu_commit@371, max_err@403, parity_seg@409, parity_wide@568, parity_ple_hist@808, bench@862, bench_seg@922, main@1001
- `tests/models/qwen4exp/kernels/dec_moe_parity.cpp` [17 fn; both*; pack-gated; asserts-ok]: ck@58, dmal@64, hmap@71, down@77, report@82, ndiff_rows@86, nvfp4_scale_byte@96, nvfp4_tail_scale@110, nvfp4_blobs@116, mxfp8_blobs@133, kq_fix_scales@155, kq_blobs@171, upload@188, check_iq_q5_reference@204, time_us@255, stress@284, main@585
- `tests/models/qwen4exp/kernels/dec_moe_peer_tile_parity.cpp` [8 fn; CUDA-only; skip77; asserts-ok]: ck@43, dmal@49, hmap@55, dev_ptr@61, down@66, report@72, nvfp4_blobs@78, main@102
- `tests/models/qwen4exp/kernels/decode_cluster_parity.cpp` [15 fn; CUDA-only; SILENT-SKIP-0; asserts-ok]: ck@38, greedy_one_block@47, Dev@67, put@69, get@75, pattern_name@87, fill_row@94, run_topk_case@129, am_name@177, fill_logits@183, run_argmax_case@214, run_graph_case@246, time_us@309, bench@325, main@380
- `tests/models/qwen4exp/kernels/dense_tc_parity.cpp` [15 fn; both*; skip77; asserts-ok]: sane_half@98, ck@103, make_weights@109, h2f@131, cpu_q8_0@138, cpu_dequant_dot@161, parity@188, pair_parity@355, time_graph@423, match_cases@456, bench@469, bench_pair@521, swiglu_down_identity@575, i8_wide_identity@628, main@677
- `tests/models/qwen4exp/kernels/dm_table_put_parity.cpp` [6 fn; CUDA-only; skip77; asserts-ok]: ck@35, put_list@42, put_span@58, differ@66, us_since@79, main@85
- `tests/models/qwen4exp/kernels/gdn_head_split_parity.cpp` [26 fn; CUDA-only; skip77; asserts-ok]: fmt@73, row_bytes@79, sane_half@81, rand_mat@85, randn@98, bf16@104, make_layer@117, slice_layer@139, upload@164, down@172, make_card@188, free_card@209, run_card@219, clear_card@230, diff_slice@241, check_slice@254, pack_rows@282, check_mapped@294, hmap@349, run_peer_item@359, cpu_out@424, check_state_roundtrip@453, parity@464, time_layers@593, bench@618, main@646
- `tests/models/qwen4exp/kernels/gdn_parity.cpp` [6 fn; both*; asserts-ok]: check@35, sigmoid_f@42, ref_step@48, ref_conv@73, rel_l1@86, main@97
- `tests/models/qwen4exp/kernels/gr_parity.cpp` [9 fn; both*; asserts-ok]: check@37, to_bf16@45, bf16_bits@54, reference@69, rel_diff@136, rel_terms@152, scalar_activation_contract@160, fused_multi_lds_parity@255, main@408
- `tests/models/qwen4exp/kernels/hc8_parity.cpp` [8 fn; both*; asserts-ok]: bf16@37, f32@42, f16f@48, get@53, add@60, rel@61, expect@64, main@70
- `tests/models/qwen4exp/kernels/hc_fp8_mix_parity.cpp` [3 fn; both*; INVARIANCE-ONLY (checksum printed, not asserted); asserts-ok]: upload@22, bf16@30, main@41
- `tests/models/qwen4exp/kernels/hc_fp8_mix_ref_parity.cu` [28 fn; CUDA-only; skip77; asserts-ok]: bf16_bits@65, bf16_val@71, bf16_round@77, e4m3_init@85, e4m3_code@92, e4m3_val@102, sigm@103, quantize_rows@116, reference@135, upload@201, args@228, run@253, same@273, err@276, mode_name@290, empty_kernel@294, graph_us@297, read_route@329, fetch@340, test_stream@355, clear_outputs@365, run_route@376, run_chain@386, differ@417, dispatch_xq@432, bench@453, main_@512, main@705
- `tests/models/qwen4exp/kernels/hc_fused_parity.cpp` [2 fn; both*; asserts-ok]: bf16@43, main@49
- `tests/models/qwen4exp/kernels/head_topk_parity.cpp` [2 fn; both*; skip77; asserts-ok]: prepare_head@39, main@45
- `tests/models/qwen4exp/kernels/i8p_head_parity.cpp` [9 fn; both*; skip77; asserts-ok]: make_head@48, reference@76, down@81, differ@87, order@94, fail@102, check_head@107, graph_us@178, main@208
- `tests/models/qwen4exp/kernels/kv_hybrid_parity.cpp` [5 fn; CUDA-only; asserts-ok]: ck@32, dalloc@35, fwht256_host_reference@43, quantize_block_q4_0_host@58, main@77
- `tests/models/qwen4exp/kernels/kv_k8v5_parity.cpp` [6 fn; CUDA-only; asserts-ok]: ck@33, dalloc@36, fwht256_host_reference@44, quantize_q8_0_host@59, quantize_q5_1_host@74, main@95
- `tests/models/qwen4exp/kernels/kv_nvfp4_parity.cpp` [6 fn; CUDA-only; asserts-ok]: ck@33, dalloc@40, up@48, down@53, row_of@61, main@68
- `tests/models/qwen4exp/kernels/kv_q4_parity.cpp` [5 fn; CUDA-only; asserts-ok]: ck@29, dalloc@36, fwht256_host_reference@46, quantize_block_q4_0_host@65, main@92
- `tests/models/qwen4exp/kernels/kv_q8_parity.cpp` [5 fn; both*; asserts-ok]: ck@32, dalloc@35, group_quant_ref@42, finite_ref@51, main@54
- `tests/models/qwen4exp/kernels/kv_stream_parity.cpp` [12 fn; CUDA-only; asserts-ok]: ck@38, dalloc@41, halloc@47, alloc@58, attn@74, append@82, selection@90, host_of@111, host_arrays@119, run@134, run_segments@286, main@566
- `tests/models/qwen4exp/kernels/mid_chain_parity.cpp` [12 fn; CUDA-only; skip77; asserts-ok]: bf16@56, sane_half@57, half_to_float@58, upload@63, randn@69, sb_bytes@75, rand_type_host@77, deq_q80@90, deq_q6k@98, a3b_bench@136, a3b_parity@285, main@426
- `tests/models/qwen4exp/kernels/mixed_gu_parity.cpp` [13 fn; CUDA-only; asserts-ok]: ck@47, check@53, dalloc@57, down@63, random_rows@70, cat@81, deq@86, silu@93, reference@95, add_err@122, gpu_part@132, cpu_part@278, main@367
- `tests/models/qwen4exp/kernels/mmvf_multi_parity.cpp` [6 fn; CUDA-only; asserts-ok]: ck@18, dalloc@21, f2bf16@27, down@28, ndiff@34, main@41
- `tests/models/qwen4exp/kernels/native_grouped_parity.cpp` [22 fn; both*; asserts-ok]: ck@43, dalloc@50, name_of@58, block_values@83, append_nvfp4_tail@85, random_rows@94, plan@196, plan_sizes@210, plan_exact@234, call@251, result@255, max_rel@269, check@281, diff_over_rms@314, check_invariant@330, make_graph@433, launch_us@449, median@459, bench@476, bench_wide@527, glue_bench@615, main@743
- `tests/models/qwen4exp/kernels/nvfp4_oracle.hpp` [7 fn; ORPHAN; check-via-return/bad-count (verified in digest)]: e4m3_value@19, e4m3_magnitude_code@34, e4m3_magnitude_code_by_search@52, e2m1_value14@65, e2m1_code@71, block_from_values@86, value_of@101
- `tests/models/qwen4exp/kernels/pair_snapshot_parity.cpp` [5 fn; CUDA-only; skip77; asserts-ok]: ck@37, us_since@43, test_list@48, test_signal@115, main@165
- `tests/models/qwen4exp/kernels/pk_moe_bench.cpp` [9 fn; CUDA-only; BENCH; asserts-ok]: ck@37, dalloc@43, bf16@50, block_values@55, random_rows@58, upload@70, upload_bf16@75, median@94, main@101
- `tests/models/qwen4exp/kernels/ple_dev_parity.cpp` [1 fn; CUDA-only; asserts-ok]: main@16
- `tests/models/qwen4exp/kernels/ple_key_rows_parity.cpp` [10 fn; CUDA-only; asserts-ok]: ck@28, dalloc@31, up@38, down@42, ndiff@48, bf16f@53, f2bf16@54, half_f@55, f_half@56, main@59
- `tests/models/qwen4exp/kernels/ple_parity.cpp` [11 fn; both*; asserts-ok]: ck@35, le@49, gt@50, nonfinite@53, rel_l1@65, file_size@85, read_at@95, deq_interleaved@109, load_capture@130, history_advance_regression@172, main@234
- `tests/models/qwen4exp/kernels/ple_win_parity.cpp` [6 fn; both*; A/B bitwise; asserts-ok]: ck@23, dalloc@26, up@33, down@37, ndiff@42, main@49
- `tests/models/qwen4exp/kernels/q4_attn_bench.cpp` [3 fn; CUDA-only; BENCH; asserts-ok]: ck@24, dalloc@31, main@41
- `tests/models/qwen4exp/kernels/q5k_head_parity.cpp` [2 fn; CUDA-only; asserts-ok]: ck@22, main@27
- `tests/models/qwen4exp/kernels/q6k_head_parity.cpp` [2 fn; CUDA-only; asserts-ok]: ck@27, main@32
- `tests/models/qwen4exp/kernels/q80_proxy_parity.cpp` [4 fn; CUDA-only; asserts-ok]: ck@32, dequant@39, dequant_x@50, main@62
- `tests/models/qwen4exp/kernels/q80_vhead_parity.cpp` [9 fn; both*; asserts-ok]: ck@41, quantize_row@48, dot_ref@58, top_ids@71, chain_ref@81, chain_table@103, same_bits@117, wide_check@121, main@243
- `tests/models/qwen4exp/kernels/qsa_dec_attn_parity.cpp` [7 fn; both*; asserts-ok]: ck@27, dalloc@30, up@36, down@37, f16@42, f16_to_f32@43, main@52
- `tests/models/qwen4exp/kernels/qsa_dec_fused_parity.cpp` [7 fn; both*; asserts-ok]: ck@34, dalloc@37, up@43, down@44, ndiff@49, cpy@54, main@66
- `tests/models/qwen4exp/kernels/qsa_mid_parity.cpp` [5 fn; both*; skip77; asserts-ok]: sane_half@44, ck@48, h2d@51, run_case@57, main@206
- `tests/models/qwen4exp/kernels/qsa_parity.cpp` [25 fn; CUDA-only; asserts-ok]: check@73, Dev@86, alloc@90, put@94, get@98, as_d@105, as_f@106, rel_terms@113, rel_l1@117, pct@127, verdict@132, report@136, require@139, mul_add_plain@167, ref_rms_norm@173, ref_rope_neox@184, size@210, append@211, ref_pooled_raw@220, ref_pooled@231, ref_indexer_scores@272, ref_select@298, ref_attend@315, ref_gate@347, main@370
- `tests/models/qwen4exp/kernels/qsa_prompt_attn_parity.cpp` [7 fn; both*; skip77; pack-gated; asserts-ok]: ck@48, up@51, h2f@57, f2h@58, fnv1a@61, run@71, main@449
- `tests/models/qwen4exp/kernels/qsa_scores_parity.cpp` [6 fn; both*; asserts-ok]: ck@25, dalloc@28, up@34, down@35, time_us@45, main@64
- `tests/models/qwen4exp/kernels/qsa_seg_parity.cpp` [13 fn; CUDA-only; asserts-ok]: ck@34, dalloc@37, up@43, down@44, cpy@49, bad@50, f16@56, make_slot@75, clone@124, host_of@139, seg_slot@144, pools_of@152, main@169
- `tests/models/qwen4exp/kernels/qsa_topk_active_parity.cpp` [3 fn; CUDA-only; skip77; asserts-ok]: ck@14, check@21, main@74
- `tests/models/qwen4exp/kernels/qsa_topk_parity.cpp` [4 fn; both*; A/B vs ref kernel; asserts-ok]: ck@35, cpu_cells@40, run_case@63, main@254
- `tests/models/qwen4exp/kernels/qsa_two_pass_parity.cpp` [11 fn; CUDA-only; SILENT-SKIP-0; asserts-ok]: ck@34, make_chunk@56, upload@136, release@154, nbid_of@159, two_pass_call@162, cpu_score@176, row_error@194, run@210, bench_one@289, main@331
- `tests/models/qwen4exp/kernels/qsa_two_pass_test.cpp` [16 fn; both; asserts-ok]: down@47, fsum@54, test_tf32@73, split@91, mma_rn@97, trunc_to@102, mma_trunc@106, scores@129, eps_of@167, test_bound@178, key@241, kth@244, topk@255, band@283, test_rule@339, main@432
- `tests/models/qwen4exp/kernels/qsa_verify_attn_parity.cpp` [6 fn; both*; asserts-ok]: ck@36, dalloc@39, up@45, down@46, f16@51, main@54
- `tests/models/qwen4exp/kernels/rope_parity.cpp` [2 fn; both*; asserts-ok]: check@42, main@51
- `tests/models/qwen4exp/kernels/route_plan_parity.cpp` [1 fn; CUDA-only; A/B vs replaced path; skip77; asserts-ok]: main@23
- `tests/models/qwen4exp/kernels/route_prior_parity.cpp` [1 fn; CUDA-only; skip77; asserts-ok]: main@30
- `tests/models/qwen4exp/kernels/route_window_parity.cpp` [3 fn; both*; asserts-ok]: ck@19, bf16@22, main@25
- `tests/models/qwen4exp/kernels/router_top10_parity.cpp` [4 fn; both*; asserts-ok]: check@26, reference@36, run_case@62, main@112
- `tests/models/qwen4exp/kernels/s2_expert_grouped_parity.cpp` [20 fn; CUDA-only; A/B vs previous kernels; asserts-ok]: ck@57, dalloc@65, up@71, down@74, f16f@80, put16@81, fill_blob@88, fill_x@96, row_ref@114, close_to@134, gu_bytes@142, q8_bytes@143, twice@153, reference@204, hb@245, make_blobs@248, make_scratch@258, check_all@267, bench@589, main@727
- `tests/models/qwen4exp/kernels/s2_gemv_q8_parity.cpp` [2 fn; both*; asserts-ok]: check@27, main@36
- `tests/models/qwen4exp/kernels/s_gemv_parity.cpp` [12 fn; both*; asserts-ok]: check@37, q2_0_to_raw@62, q2_0_deq@75, q4_0_to_raw@82, q4_0_deq@89, iq4_to_raw@95, iq4_deq@98, q8_0_to_raw@106, q8_0_deq@118, test_q4k@130, bench_s2_gemv@301, main@408
- `tests/models/qwen4exp/kernels/s_gemv_q8k_parity.cpp` [5 fn; CUDA-only; asserts-ok]: check@30, weight_at@41, q8k_at@57, ragged_rows@80, main@178
- `tests/models/qwen4exp/kernels/shared_expert_parity.cpp` [7 fn; both*; asserts-ok]: check@34, f32_to_f16@48, f16_to_f32@49, rel_l1@55, q8_0_host@66, s2_weight@74, main@82
- `tests/models/qwen4exp/load/peer_deal_test.cpp` [8 fn; both; asserts-ok]: main_holds@39, unit_bytes@41, own_lead_and_copies_follow_coldest_first@43, no_copies_when_exclusive@51, copies_alone_when_the_main_card_holds_every_expert@57, copies_take_only_the_room_left@72, each_card_counts_its_own_copies@93, main@107
- `tests/models/qwen4exp/load/split_budget_test.cpp` [2 fn; both; asserts-ok]: check@12, main@17
- `tests/models/qwen4exp/load/window_rows_test.cpp` [2 fn; both; asserts-ok]: check@7, main@12
- `tests/models/qwen4exp/meta_test.cpp` [9 fn; both; asserts-ok]: check@14, get@21, u@25, str@31, arr@38, flash@51, moe@59, a3b@69, main@79
- `tests/models/qwen4exp/mtp_plan_bytes_test.cpp` [2 fn; both; asserts-ok]: check@13, main@22
- `tests/models/qwen4exp/mtp_store_span_test.cpp` [2 fn; both; asserts-ok]: check@10, main@16
- `tests/models/qwen4exp/phase_sampler_test.cpp` [2 fn; both; asserts-ok]: check@9, main@14
- `tests/models/qwen4exp/pin_plan_test.cpp` [2 fn; both; asserts-ok]: check@11, main@16
- `tests/models/qwen4exp/prefill/gdn_chunk_parity.cu` [29 fn; CUDA-only; asserts-ok]: ck@32, warp_sum@38, gdn_cp4@45, gdn_cp16@48, gdn_cp_commit@51, gdn_cp_wait_prev@52, gdn_rec_wl_kernel@55, gdn_l2_kernel@155, sigm@167, gdn_conv_ref_kernel@169, gdn_out_norm_kernel@181, mix@198, uni@202, gauss@203, fill_gauss@207, fill_gates@214, dalloc@224, down@229, down_bf16@267, Bufs@281, run_old@291, run_new@296, compare@306, compare_f@318, cpu_head@324, check@362, median@429, bench@433, main@474
- `tests/models/qwen4exp/prefill/prefill_fp4_test.cpp` [27 fn; CUDA-only; skip77; asserts-ok]: ck@49, Dev@56, as@60, parallel@63, make_blob@73, q8_round@97, f16@105, e4m3_round@109, e2m1_round@129, a4_round@139, compare@155, route@181, scales@221, run_mmq@225, download@274, fnv@280, run_fp4@294, token_planes_match@329, run_fused_h@370, guard_clear@398, enqueue_fp4_group@405, run_fp4_group@428, split_equivalence@442, edge_activations@478, parity@603, bench@828, main@952
- `tests/models/qwen4exp/prefill/prefill_fused_iq_test.cpp` [21 fn; CUDA-only; skip77; asserts-ok]: ck@46, Dev@52, as@56, up@63, mixed@64, Geo@69, native@77, fill_matrix@88, make_blob@100, dequant@109, make_x@122, make_ids@132, sort_rows@153, run_mmq@182, run_fused@248, compare@269, download@292, download_i@297, reference_part@304, timing_part@429, main@610
- `tests/models/qwen4exp/prefill/prefill_fused_moe_test.cpp` [16 fn; CUDA-only; skip77; asserts-ok]: ck@39, Dev@45, as@49, make_blob@53, dequant@66, make_x@82, make_ids@92, sort_rows@113, run_mmq@140, run_fused@192, compare@212, download@235, download_i@240, reference_part@247, timing_part@336, main@403
- `tests/models/qwen4exp/prefill/prefill_hc_up_mix_test.cpp` [9 fn; CUDA-only; skip77; asserts-ok]: bf16@34, f32@39, expect@46, fnv@49, alloc@59, clear@65, diff_rows@73, hash_out@90, main@104
- `tests/models/qwen4exp/prefill/prefill_layout_test.cpp` [2 fn; CUDA-only; skip77; asserts-ok]: load_layout@32, main@50
- `tests/models/qwen4exp/prefill/prefill_mmq_kq_test.cpp` [22 fn; CUDA-only; skip77; asserts-ok]: ck@42, Dev@48, as@52, Geo@62, fill_matrix@74, make_blob@120, dequant@127, make_x@136, make_ids@146, sort_rows@167, run_mmq@195, F16Bufs@251, run_f16@255, upload_xs@272, compare@284, download@309, print_err@315, has_f16@321, run_pair@324, time_ms@470, bench_pair@492, main@551
- `tests/models/qwen4exp/prefill/prefill_pinned_copy_test.cpp` [2 fn; both; asserts-ok]: skip@22, main@43
- `tests/models/qwen4exp/prefill/prefill_ple_warm_race_test.cpp` [1 fn; CUDA-only; skip77; asserts-ok]: main@19
- `tests/models/qwen4exp/prefill/prefill_ple_warm_test.cpp` [1 fn; both; asserts-ok]: main@16
- `tests/models/qwen4exp/prefill/prefill_route_count_test.cpp` [1 fn; CUDA-only; skip77; asserts-ok]: main@15
- `tests/models/qwen4exp/serve/kv_line_test.cpp` [2 fn; both; asserts-ok]: check@10, main@16
- `tests/models/qwen4exp/serve/reading_claims_test.cpp` [9 fn; both; asserts-ok]: check@16, test_read_overlaps_round@23, test_finish_overlaps_round@46, test_failure_rolls_back@71, test_repeated_cycles@91, test_duplicate_admission@123, test_reclaim_gated_by_claim@140, test_reclaim_before_claim_resets_region@161, main@174
- `tests/models/qwen4exp/serve/slot_read_test.cpp` [1 fn; both; asserts-ok]: main@9
- `tests/models/qwen4exp/serve/tier_rank_test.cpp` [10 fn; both; asserts-ok]: input@27, legacy_global@33, legacy_layer@74, legacy_rank@110, same@121, check@131, snapshot_checks@152, randomize@180, benchmark@193, main@227
- `tests/models/qwen4exp/verify_table_puts_test.cpp` [11 fn; both; asserts-ok]: addr@17, Device@26, launch@30, entries@35, holds@40, copy_all@47, publish@64, start_table@70, change@76, expect@83, main@89
- `tests/models/vram_reserve_test.cpp` [1 fn; both; asserts-ok]: main@15
- `tests/program/admission_floor_test.cpp` [1 fn; both; asserts-ok]: main@18
- `tests/program/auto_plan_test.cpp` [2 fn; both; asserts-ok]: base@24, main@38
- `tests/program/batch_plan_test.cpp` [6 fn; both; asserts-ok]: check@16, now@24, prompt_windows@27, prompt_yield@125, sound@215, run_batch_plan_test@231
- `tests/program/batch_spec_identity_test.py` [9 fn; both; asserts-ok]: default_fixtures@25, fixture_ids@33, __init__@39, send@49, read@54, stop@61, run_slots@71, handle@75, main@103
- `tests/program/batch_stop_test.py` [7 fn; both; asserts-ok]: default_fixtures@27, __init__@36, send@46, read@50, stop@59, admit@69, main@86
- `tests/program/community_row_fix_test.py` [9 fn; both; asserts-ok]: report@24, row@33, read@51, put@56, fresh@64, check@72, edit@106, gpu@109, drop@112
- `tests/program/community_row_test.cpp` [5 fn; both; asserts-ok]: check@24, plain_row@30, odd_row@44, read_all@55, main@66
- `tests/program/console_stats_test.cpp` [6 fn; both; asserts-ok]: slot_counts@21, timing@59, map_line@70, clusters@75, weight_slices@146, main@169
- `tests/program/conv_cache_test.cpp` [2 fn; both; asserts-ok]: check@31, run_conv_cache_test@37
- `tests/program/conversation_restore_test.py` [8 fn; both; check-via-return/bad-count (verified in digest)]: default_fixtures@23, fixture@31, __init__@36, send@46, read@50, stop@59, turn@69, main@88
- `tests/program/copy_eviction_test.py` [10 fn; both; skip77; check-via-return/bad-count (verified in digest)]: fixture_ids@33, __init__@40, send@51, read@56, misses@63, stop@71, run_slots@81, handle@86, main@114, run@131
- `tests/program/decode_gaps_test.cpp` [12 fn; both; asserts-ok]: tp@24, rec@27, pick_causes@38, batch_rounds@99, counted_or_not@165, lines_and_limits@183, all_and_cap@233, request_summaries@261, parts_difference@285, xgap_text@308, due_rule@344, main@365
- `tests/program/deepseek_prefill_admission_test.py` [2 fn; ORPHAN; check-via-return/bad-count (verified in digest)]: resume_beside_short@14, main@53
- `tests/program/engine_session_test.cpp` [4 fn; both; asserts-ok]: check@18, stand_in@26, read_all@48, main@54
- `tests/program/gap_warnings_flag_test.py` [2 fn; both; asserts-ok]: run@36, main@41
- `tests/program/generate_prompt_test.py` [4 fn; both; skip77; check-via-return/bad-count (verified in digest)]: main@11, read@32, line@40, send@46
- `tests/program/gpu_select_test.cpp` [4 fn; both; asserts-ok]: card@32, pick@44, cards@57, main@63
- `tests/program/grammar_batch_test.py` [16 fn; both; asserts-ok]: __init__@40, wait_ready@52, alive@64, post@67, stop@73, tool_request@91, json_request@99, calls_of@104, legal_weather@108, legal_note@116, legal_object@124, forced_ok@128, main@133, check@139, forced@170, _try@187
- `tests/program/grammar_engine_test.py` [4 fn; both; check-via-return/bad-count (verified in digest)]: load_tokenizer@28, text_of@39, request@44, main@58
- `tests/program/grammar_guard_test.cpp` [9 fn; both; asserts-ok]: load_blocks@36, load@50, draw@63, allows@70, read@73, load_chars@80, char_ids@97, scan_text@108, run_grammar_guard_test@113
- `tests/program/grammar_llama_accept_test.cpp` [22 fn; both; asserts-ok]: build_grammar_with_root@25, build_grammar@32, test_build_grammar_fails@36, token@48, cpt_to_utf8@58, cpt_from_utf8@68, parse_tokens@83, match_string@114, test@125, test_grammar@146, test_schema@149, test_simple_grammar@156, test_complex_grammar@473, test_special_chars@562, test_quantifiers@589, test_failure_missing_root@772, test_failure_missing_reference@790, test_failure_left_recursion@805, test_failure_missing_root_symbol@835, test_custom_root_symbol_check@847, test_json_schema@862, run_grammar_llama_accept_test@1428
- `tests/program/grammar_llama_parser_test.cpp` [5 fn; both; asserts-ok]: parse@42, type_str@61, verify_parsing@74, verify_failure@185, run_grammar_llama_parser_test@193
- `tests/program/grammar_llama_schema_test.cpp` [7 fn; both; asserts-ok]: trim@23, _print_failure_header@41, verify@44, verify_expectation_parseable@51, verify_status@60, test_all@70, run_grammar_llama_schema_test@1548
- `tests/program/grammar_llama_state_test.cpp` [1 fn; both; asserts-ok]: run_grammar_llama_state_test@37
- `tests/program/grammar_schema_test.cpp` [23 fn; both; asserts-ok]: ok@26, pre@31, test_scalars@37, test_enum_const@56, test_object@67, test_array_nested@85, test_ref@96, call_ok@118, test_tools@120, test_text_unions@188, test_union_parameters@259, test_request@292, test_control_escapes@334, test_multibyte_text_end@368, test_boolean_schemas@390, test_json_args@464, test_schema_regressions@526, test_ernie55_tool_form@876, test_shared_block_tool_form@913, test_open_parameters@946, test_unordered_nested_objects@1004, test_mixed_union_and_param_close_exclusion@1069, run_grammar_schema_test@1289
- `tests/program/grammar_suite_main.cpp` [1 fn; both; check-via-return/bad-count (verified in digest)]: main@11
- `tests/program/grammar_test.cpp` [25 fn; both; pack-gated; asserts-ok]: full@30, prefix@36, test_parse@52, test_left_recursion_and_utf8@64, test_basic@171, test_json@188, test_utf8_tokens@205, test_clone_rewind@230, test_vocab@249, unpack_bits@262, unpack_mask@272, test_mask@277, test_mask_view_and_wide_uniform@314, test_lazy@397, test_token_refs@459, test_patterns@509, test_partial_utf8@582, test_utf8_walk_parity@639, test_lazy_word_bitmask_parity@727, now_us@959, bench_vocab@966, load_vocab@1000, bench@1013, test_forced_prefix_and_longest_match@1067, run_grammar_test@1149
- `tests/program/load_summary_test.cpp` [5 fn; both; asserts-ok]: check@11, is@16, ld@19, gb@23, main@26
- `tests/program/loan_moves_test.cpp` [11 fn; both; asserts-ok]: next_u64@23, below@29, lend_from@42, refill@53, table_true@61, failed@73, query@74, join@81, relend@98, random_cache@137, main@163
- `tests/program/logprobs_test.cpp` [2 fn; both; asserts-ok]: row@22, main@34
- `tests/program/media_cache_test.cpp` [2 fn; both; asserts-ok]: make@12, run_media_cache_test@15
- `tests/program/mistral5_cli_flags_test.py` [1 fn; both; asserts-ok]: main@13
- `tests/program/mistral5_prefill_policy_test.cpp` [1 fn; both; check-via-return/bad-count (verified in digest)]: main@16
- `tests/program/model_registry_test.cpp` [5 fn; CUDA-only; asserts-ok]: check@16, parse@22, meta_text@31, identify@40, main@47
- `tests/program/ppl_gate_test.cpp` [3 fn; both; asserts-ok]: base_lp@22, write_base@28, main@53
- `tests/program/prefix_anchor_test.cpp` [5 fn; both; asserts-ok]: check@23, bytes@30, meet@34, cover@37, run_prefix_anchor_test@44
- `tests/program/program_header_suite_main.cpp` [1 fn; both; check-via-return/bad-count (verified in digest)]: main@9
- `tests/program/program_import_test.py` [2 fn; both; asserts-ok]: top_level_names@19, main@34
- `tests/program/prompt_cache_resume_drift_test.py` [5 fn; ORPHAN; check-via-return/bad-count (verified in digest)]: build_prefix@26, __init__@60, run_text@70, stop@99, main@110
- `tests/program/prompt_cancel_test.py` [2 fn; ORPHAN; check-via-return/bad-count (verified in digest)]: generate@21, main@45
- `tests/program/prompt_parts_test.cpp` [3 fn; both; asserts-ok]: check@15, turn@21, run_prompt_parts_test@28
- `tests/program/prompt_yield_test.py` [5 fn; ORPHAN; check-via-return/bad-count (verified in digest)]: send@21, solo@30, park@45, resume_beside_short@78, main@126
- `tests/program/protocol_lines_test.cpp` [2 fn; both; asserts-ok]: expect@9, main@17
- `tests/program/quality_suite_test.cpp` [11 fn; both; asserts-ok]: check_impl@27, check_near_impl@34, make_blob@51, f32_to_f16@62, write_safetensors@73, exact_kld@103, test_fixture_and_scoring@107, test_smoke_and_max_context@247, test_score_nonzero_offset@264, test_role_filters@310, main@335
- `tests/program/reply_checkpoint_test.py` [5 fn; both; check-via-return/bad-count (verified in digest)]: default_fixtures@23, __init__@32, run@42, stop@59, main@70
- `tests/program/reply_rows_test.cpp` [5 fn; both; asserts-ok]: next_u64@24, below@30, fixed_cases@32, random_request@54, main@103
- `tests/program/reply_seed_test.py` [4 fn; both; asserts-ok]: hold@27, solo@35, slot@46, main@61
- `tests/program/script_guard_test.cpp` [6 fn; both; asserts-ok]: check@15, test_defaults@24, test_classify@29, test_decode_pack_bytes@58, test_vocab_and_guard@71, main@221
- `tests/program/sleep_order_test.cpp` [7 fn; both; asserts-ok]: decoding@25, write_conversations@26, model@27, pause_ram_guard@32, send_facts@33, answer@34, main@41
- `tests/program/sleep_wake_test.py` [10 fn; both; asserts-ok]: default_fixtures@36, fixture@44, __init__@49, send@60, read@64, vram@73, stop@81, turn@92, stored_bytes@111, main@115
- `tests/program/split_vision_test.py` [14 fn; both; skip77; check-via-return/bad-count (verified in digest)]: png_solid@38, chunk@43, __init__@51, send@70, read@74, enc@83, gent@91, geni@107, text@118, stop@121, gpu_count@131, cmd@140, self_pad@146, main@151
- `tests/program/stdin_stop_test.py` [1 fn; both; check-via-return/bad-count (verified in digest)]: main@17
- `tests/program/tokenizer_bench.cpp` [3 fn; both; BENCH; check-via-return/bad-count (verified in digest)]: read_all@15, ms_since@20, main@26
- `tests/program/tokenizer_parity.py` [4 fn; both; skip77; check-via-return/bad-count (verified in digest)]: load_reference@21, corpus@33, add@36, main@87
- `tests/program/tokenizer_test.cpp` [7 fn; both; asserts-ok]: read_all@41, spell@47, synthetic@63, sentencepiece@195, glm4_pieces@364, parity@540, main@634
- `tests/program/tool_form_fixture.hpp` [1 fn; ORPHAN; check-via-return/bad-count (verified in digest)]: set_test_tool_form@6
- `tests/program/trace_reply_test.cpp` [1 fn; both; asserts-ok]: main@18
- `tests/program/trace_ring_flag_test.py` [2 fn; both; asserts-ok]: run@43, main@48

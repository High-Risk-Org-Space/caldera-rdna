# Batch 4a — kernels first half: findings

Scope: `engine/kernels`, 2,267 inventoried functions / 127 files; alphabetical first half (ceil) = 64 files, 605 functions.
Boundary: last in scope `src/kernels/cpu/kq_avx1.cpp`; first excluded `src/kernels/cpu/kq_avx2.cpp`.
This half contains no `src/kernels/cuda/*.cu` files. Static review only; nothing built or run.
Severity: High = memory-unsafe or silently wrong result on a plausible call; Medium = wrong result/hang/illegal instruction
under a narrower condition; Low = precondition, divergence, or diagnostic weakness. "Unverified" = needs the stated test.

## Summary

| Severity | Count |
|---|---|
| High | 7 |
| Medium | 15 |
| Low | 10 |

## High

### F1. FP8 cp.async kernel prefetches stages beyond K
- Status 2027-01-02 (phase 5 group 3): closed. Prefetch bounded by tiles present and the wait allowance derived in include/basalt/kernels/fp8_prefetch.hpp; kernels_highs_test simulates stages 2..8 x tiles 0..24, fp8_a8_gemm_test adds K=128/256 cp.async calls with exact-sized allocations. CUDA runtime unproven in HIP CI.
- Category: bounds / OOB read. `include/basalt/kernels/fp8_tma/fp8_gemm.cuh:711-714` (kernel itself uninventoried; template)
- Quoted: `for (int stage = 0; stage < S; ++stage) { stage_inputs(stage, stage); cp_commit(); }`
- Impact: when `K < S*BK` (incl. `K < BK`), prefetch issues cp.async reads at `k_begin = stage*BK` past both operands before the main loop sees fewer/no K tiles; finish then writes zero accumulators. OOB device reads / fault.
- Fix: bound prefetch by `min(S, TILES_K)` and zero-fill stages beyond K, or reject `K < S*BK` in the launcher.
- Unverified test: smallest schedule, `K = BK`, Stages > 1, under compute-sanitizer with guard allocations; also `K = 0` if the API claims to allow it.

### F2. FP8 launchers silently truncate rows and K; signed grid overflow
- Category: silent truncation / overflow. `include/basalt/kernels/fp8_tma/fp8_gemm.cuh:608` and `:743`
- Quoted: `const int blocks = p.rows / Schedule::kBlockRows * div_up(count, Schedule::kBlockTokens);`
- Impact: rows not divisible by `kBlockRows` are dropped; kernels use `k / kBlockK`, dropping a K tail; zero/negative tokens launch nothing with no error; `blocks` multiplication is signed `int` and can overflow before launch. Static-K schedules also never check `Schedule::kStaticK == p.k`, while TMA descriptors are built from `p.k`.
- Fix: validate divisibility, positivity, static-K equality; compute grid in 64-bit and range-check; fail loudly instead of truncating.

### F3. Split-K FP8 path does not validate the partials buffer
- Category: null/undersized buffer write. `include/basalt/kernels/fp8_tma/fp8_gemm.cuh:601-620`
- Quoted: `float* partials = nullptr` (default parameter); split path passes `partials` to kernel and reducer unchecked.
- Impact: if the split-K plan activates with null or undersized partials, kernel writes and reducer reads through it.
- Fix: require non-null partials sized to the plan whenever `plan.split_ctas != 0`; assert/abort otherwise.
- Unverified test: force a split-K schedule/plan with `partials=nullptr` in a debug harness; confirm whether any caller contract forbids it.

### F4. Expert-layout text parser: header can shrink n_expert after per-expert validation
- Status 2027-01-02 (phase 5 group 3): closed. Headers after data lines and duplicate headers refused, header numbers range-checked, layer/expert caps before allocation; kernels_highs_test covers the shrink-after-per-expert-lines shape beside legitimate v5/v8 layouts.
- Category: OOB indexing from parsed input. `src/kernels/cpu/expert_layout.cpp` (header handling in `expert_layout_load_text`)
- Quoted: header comment assigns `L.n_expert` with no ordering check relative to `e` (per-expert) lines.
- Impact: shrinking `n_expert` after `e` lines were validated against the old value makes later `seen[x.expert]`/`size[x.expert]` indexing out of bounds; growing it yields inconsistent layout. Duplicate/conflicting headers and version headers after data lines are not rejected; `atoi/atoll` overflow on huge values; huge `n_layers` throws instead of returning `err`.
- Fix: reject headers after the first data line and duplicate headers; parse with range-checked conversion; cap layer/expert counts before allocating.

### F5. expert_plan indexes by unvalidated expert id; k==0 divides by zero
- Category: bounds. `include/basalt/kernels/expert_plan.cuh` (`plan_entries`)
- Quoted: `blob[x]`, `wcnt[... + x]`, `first[x]` indexed by expert id `x` with no `x < n_expert` check; `tok[p] = i / k`.
- Impact: a corrupt/out-of-range route id reads/writes outside blob/count/first arrays; `k == 0` is a device divide-by-zero. Also assumes block size == NT, NT multiple of 32, full-mask `__match_any_sync(0xffffffffu, x)` participation — 32-lane-warp assumption on RDNA wave64 is unverified.
- Fix: clamp/reject `x >= n_expert` and `k == 0` before indexing.
- Unverified test: run on gfx1200 wave64 with NT=64/128 and compare counts/first against CUDA 32-lane result for identical routes.

### F6. GGML/expert dispatch calls AVX2/NEON code without checking that ISA
- Status 2027-01-02 (phase 5 group 3): closed. One cpu_kernel_isa selector gates every branch (none = nullptr/abort); AVX-512 probe adds AVX/AVX2/FMA/F16C/DQ, CpuFeatures::usable() adds FMA/AVX/OSXSAVE+XCR0; kernels_highs_test covers all 16 selector combinations.
- Category: illegal instruction / silent fallback failure. `src/kernels/cpu/ggml/ggml_cpu_dispatch.cpp` (`ggml_mxfp8_q8_0_prep/rows`); `src/kernels/cpu/expert_layout.cpp` (`q2_rows_any`, `act_quant_any`)
- Quoted: ARM branch calls NEON implementation with no `cpu_neon_ok()` check; x86 branch falls through to AVX2 with no `cpu_avx2_ok()` check.
- Impact: on a CPU lacking AVX2 (or NEON dotprod), dispatch executes unsupported instructions instead of returning an unsupported result. Related: `cpu_avx512_ok` omits FMA though AVX-512 kernels use FMA intrinsics; `cpu_features()` in `expert.cpp` checks CPUID bits but not OSXSAVE/XCR0, so `usable()` can be true where AVX-512 state is not OS-enabled.
- Fix: gate every branch on its ISA predicate and return/report unsupported; add FMA + OSXSAVE/XCR0 checks.

### F7. EXL3 CPU entry points: incomplete validation, fixed-array overflow, silent tail truncation
- Category: bounds / silent wrong result. `src/kernels/cpu/exl3_cpu.cpp` (`exl3_rows`, `exl3_prep`, `stq_prep`, `exl3_finish`, GU/down wrappers)
- Quoted: validation rejects `nt > 8`, `n_in > 8192`, `n_in % 128`, but not negative `nt`, zero/negative `n_in` divisible by 128, or negative aligned row ranges.
- Impact: negative aligned rows index before buffers; `n > kExl3MaxN` in prep overflows fixed `Exl3Act` arrays; non-multiple-of-128 prep/finish truncates tail, leaves stale activations, or processes a full Hadamard block past `r1`; any non-scalar ISA calls AVX2 prep/finish without a CPU check; wrappers round `r0` up (`up128`), silently skipping rows the caller asked for; row ranges past `n_ff/n_embd` overflow scratch `v[2][8][kExl3MaxN]`.
- Fix: validate sign/range/ISA at every public entry (not only `exl3_rows`); reject or handle tails explicitly; document or remove row rounding.

## Medium

### F8. PDL CUDA launch failure: no fallback launch
- Category: unchecked launch error. `include/basalt/kernels/pdl.hpp:188-189`
- Quoted: `if (cudaLaunchKernelEx(&cfg, kernel, args...) == cudaSuccess) ++pdl_count(); return;`
- Impact: on failure the kernel simply does not run; comment says the error stays for the caller's launch check, so correctness depends on every caller checking immediately — a missed check means stale outputs and a misattributed later error. `pdl_kernel_ok` caches false permanently; `pdl_launch_wanted` consumes the plain token before the hand launch succeeds; `PdlScope` is thread_local so other threads silently take the plain path; HIP `launch_pdl` does no launch check in the helper.
- Fix: fall back to a plain launch on `cudaLaunchKernelEx` failure after clearing the error, or return the error as `[[nodiscard]]`.

### F9. Non-x86 MXFP4 row stubs silently do nothing
- Category: silent fallback. `include/basalt/kernels/cpu/mxfp4_avx2.hpp:37-46`
- Quoted: `inline void mxfp4_256_gu_rows(const uint8_t*, size_t, size_t, int, const SwiGlu&, const void* const*, int, float* const*, int, int) {}`
- Impact: `mxfp4_256_fits` returns false on non-x86, but any direct caller of the row functions gets untouched outputs and no error. Same silent-no-op shape: unsupported `type`/`mode` defaults in `iq1_avx2_rows.inc:255`, `iq_avx2_rows.inc:748/770/787`, `iq_avx512.cpp:597/609` (`default: break;`), and `ResidentTabs::add` dropping tables after 4 in `route_lossy.hpp`.
- Fix: abort/log on unsupported dispatch instead of empty bodies/defaults, or delete the stubs so misuse fails to link.

### F10. MappedSegs::add writes past fixed arrays
- Category: bounds. `include/basalt/kernels/elementwise.hpp:138-140`
- Quoted: `add` appends to `dst[6]/src[6]/n[6]` arrays with no capacity check and truncates `int64_t k` to `int`.
- Impact: a seventh segment corrupts adjacent state.
- Fix: capacity check with loud failure; keep `k` 64-bit or range-check.

### F11. Q80P row_dot reduces uninitialized accumulators for NB < 32
- Category: uninitialized read. `include/basalt/kernels/q80p_dot.cuh` (`row_dot`)
- Quoted: `acc[NC]` filled only for blocks the lane processes; `chain_warp_sum(acc[j])` runs regardless.
- Impact: lanes with no block (NB<32, lane>=NB, or NB==0) contribute garbage to the dot.
- Fix: zero-initialize `acc`, or skip reduction when NB==0 and mask idle lanes.

### F12. Doorbell spin may never check abort
- Category: hang. `include/basalt/kernels/doorbell.cuh` (`doorbell_spin`, HIP and CUDA)
- Quoted: abort check gated on `--until_abort == 0` countdown from `abort_every`.
- Impact: `abort_every <= 0` can make the equality unreachable, so a stuck producer hangs the consumer forever with no abort path. HIP acquire-loads every iteration vs CUDA relaxed load + acquire fence (performance/ordering divergence); abort flag itself is relaxed.
- Fix: validate `abort_every > 0` or check `<= 0` in the countdown.

### F13. for_each_token_slice hangs on non-positive block columns; block_reduce_sum repeat-call race
- Category: hang / race. `include/basalt/kernels/fp8_tma/common.cuh:440-450`, `:299-313`
- Quoted: `offset += count` with `count` derived from `columns_per_block`; `block_reduce_sum` has no final `__syncthreads()` after warp 0 reads `sums`.
- Impact: `columns_per_block <= 0` makes no progress (host hang); repeated `block_reduce_sum` calls can race non-warp-0 threads overwriting `sums[warp]` while warp 0 still reads. Only warp 0 gets the result (no broadcast) — caller trap. `div_up`/`round_up` in the same file overflow near max and divide by zero on `b==0`.
- Fix: validate slice parameters; add trailing barrier or document single-call contract.

### F14. Head-proxy helpers assume exact block sizes and pre-zeroed state
- Category: shared-memory bounds / stale state. `include/basalt/kernels/head_proxy.cuh` (`score_tile`, `kth_key`, `collect`, `pick_block`)
- Quoted: `red[warp][lane]` sized for 4 warps; `f.wmax[warp]` for 16 warps; `collect` does not reset `f.cnt` on the non-overflow path.
- Impact: larger blocks overflow shared arrays, smaller blocks leave stale histogram/wmax entries; reusing `Final` without zeroing `cnt` loses candidates; duplicate candidate rows overwrite each other leaving holes; `n > kMaxCand` reads `f.ex/f.list` OOB; all-zero weights can make scale underflow to fp16 zero then divide by it in `level`.
- Fix: static-assert/validate block size at launch, reset state in `collect`, validate `n <= kMaxCand`.

### F15. GDN commit: CUDA truncates n>MAXT, HIP does not; negative c unchecked
- Category: HIP/CUDA divergence / bounds. `include/basalt/kernels/gdn_commit.cuh:19-32`, `:42-66`, `:107-183`
- Quoted: `if (c >= C)` checked, `c < 0` not; CUDA pre-load caps tokens at `MAXT`, HIP body loops all `n`.
- Impact: negative `c` indexes before `hist`; for `n > MAXT` the two backends compute different token sets (silent truncation on CUDA). Division/modulo by `per_layer`/`a.h_k` unchecked; `per_state/per_layer/total` signed-int products can overflow; 32x4 block shape assumed for shared `red[2][RG][32]`.
- Fix: one token-cap policy on both backends with a loud check; validate `c`, divisors, block shape.

### F16. i8p packed layout is architecture-dependent with no tag
- Category: gfx1200 layout divergence. `include/basalt/kernels/i8p.cuh` (`hi4_at`/`lo4_at`)
- Quoted: gfx1200/gfx1201: `hi4_at(b)=16*b`, `lo4_at(b)=1024+16*b`; other targets use the tiled `kTile` layout; host compilation takes the non-gfx1200 branch.
- Impact: a row packed under one layout and consumed under another (host pack, fat binary, multi-GPU) is silently misread. No host-side use found by grep; device uses are in second-half files.
- Fix: tag packed buffers with layout/arch or static-assert pack and consume arches match.
- Unverified test: pack on gfx1100/host layout, consume on gfx1200 and vice versa; compare against scalar dequant.

### F17. GGML assert-only contracts: release builds truncate and ignore multi-row work
- Category: silent partial result. `src/kernels/cpu/ggml/ggml_cpu_dots.c`, `ggml_cpu_dots_neon.c`, `ggml_quants.c` (pattern throughout)
- Quoted: `assert(nrc == 1); UNUSED(nrc); UNUSED(bx); UNUSED(by); UNUSED(bs);` and `assert(n % QK_K == 0);`
- Impact: with `NDEBUG`, non-multiple lengths silently drop the tail, `nrc != 1` computes one row and ignores strides, negative lengths write zero/nothing, quantize `int nb = k / block` truncates huge `k`. MXFP8 rows: `nt > 8` is assert-only — AVX2 path writes uninitialized `sumf`, AVX-512/NEON paths write `sumf[t]` out of bounds (`ggml_mxfp8_neon.inc:135-151`).
- Fix: return/abort on contract violation in release for the row/entry functions, or document and enforce at the single dispatch layer.

### F18. ggml_quantize_chunk / ggml_row_size argument handling
- Category: bounds / overflow. `src/kernels/cpu/ggml/ggml_quants.c:1727-1748`
- Quoted: `t->from_float_ref(src + start, (char*) dst + (size_t) (start / n_per_row) * row_size, nrows * n_per_row);`
- Impact: only `GGML_ASSERT` guards `start % n_per_row`; `n_per_row == 0` divides by zero; negative `start/nrows/ne` cast to huge `size_t`; `nrows * n_per_row` and `type_size * ne` can overflow. Misaligned `start` writes into the wrong row.
- Fix: validate sign, alignment, and overflow with a real error return.

### F19. Quantizer float-to-int casts overflow on inf/NaN; nearest_int range assert-only
- Category: UB / numerical. `src/kernels/cpu/ggml/ggml_quants.c:89-90` (`(int8_t)(x0 + 16.5f)`), `:133-134`, `:168`, `:322-327` (`nearest_int`), `:1457` (mxfp4 exponent cast), `:1656`
- Quoted: `const uint8_t xi0 = MIN(31, (int8_t)(x0 + 16.5f));`
- Impact: inf/NaN activations make these casts UB (x86 indefinite value, saturating packs elsewhere) while q8_1/q8_K paths explicitly handle NaN — inconsistent masking. `quantize_row_q8_0` (AVX2/NEON) lacks q8_1's NaN/inf handling: inf gives inf scale and zero codes, NaN can be masked by max. AVX2/AVX512 `quantize_q8_K` truncates non-multiple `k` and mishandles inf similarly.
- Fix: clamp before casting (as q8_1 does) or reject non-finite input at quantize entry.

### F20. act_quant_q8_1 is unconditionally AVX-512; fixed-width overflow
- Category: illegal instruction / bounds. `src/kernels/cpu/expert.cpp` (`act_quant_q8_1`)
- Quoted: AVX-512 block runs unconditionally; scalar code after it is unreachable.
- Impact: any caller that forgets the AVX-512 gate faults; `n > kActMaxWidth` overflows `ActQ`, non-multiple-of-32 truncates, negative `n` silently does nothing. Row-dot helpers assume `nblocks` fits `ActQ` arrays and that caller allocation preserves 512-bit alignment.
- Fix: internal ISA check with scalar fallback actually reachable; validate `n`.

### F21. CPU table/dispatch helpers index unchecked and return zero tables
- Category: silent wrong result. `src/kernels/cpu/exl3_avx2_tables.hpp`, `exl3_avx512_tables.hpp` (`tables(k2)`, `pair_tables(n)`)
- Quoted: `all.t[k2]` indexed with no range check; unsupported `k2` returns zero-initialized tables with `share == 0`.
- Impact: bad k2/parity silently produces zero/garbage dots instead of an error; `states32` assumes tile >= 16 or valid `boff` (`boff == -1` reads before the tile). `make_tables` aborts if no window fits (loud, acceptable).
- Fix: validate k2/n and abort on unsupported, matching `make_tables`.

### F22. Shared-memory sizing assumes CUDA limits (99 KiB) in code with HIP paths
- Category: shared-memory sizing / RDNA. `include/basalt/kernels/fp8_tma/common.cuh:85-95`; schedule asserts in `fp8_gemm.cuh`
- Quoted: `static_assert(Bytes > 0 && Bytes <= 99 * 1024);`
- Impact: RDNA LDS per workgroup is below 99 KiB on relevant parts, so a HIP instantiation at CUDA sizes fails launch or must be re-tuned; dynamic `shared_storage` aliases one extern array, so two distinct `Bytes` instantiations in one kernel would share a base. Epilogue shared bytes vs schedule bytes must match on every launch path; `SharedF32Output` index `token * rows + row` is signed-int and overflows for large shapes; paired-row policy assumes even `rows` and a readable `scales[parent+1]`.
- Fix: per-backend shared cap static-assert; 64-bit epilogue indexing; validate even rows / padded scales.
- Unverified test: instantiate the largest schedule under HIP for gfx1200 and check launch/shared-memory error; run paired-row epilogue with odd row count under compute-sanitizer.

## Low

### F23. gfx1200 DPP shuffle semantics unverified
- Category: RDNA divergence. `include/basalt/kernels/fp8_tma/common.cuh:227-242` (`warp_dpp_xor`)
- Quoted: DPP control built from `Offset` with fixed row masks `0xf, 0xf`; no static-assert that Offset is 1/2/4/8/16.
- Impact: non-power-of-two offset is not an xor shuffle; sub-warp `Width < 32` boundary behaviour may differ from CUDA `__shfl_xor_sync`. `warp_reduce_sum` butterfly gives every lane the total (stronger than CUDA lane-0 guarantee; changes NaN/order behaviour).
- Unverified test: on gfx1200/gfx1201 compare `warp_sum/warp_reduce_sum/warp_max` at widths 2/4/8/16/32 against scalar semantics with distinct lane values.

### F24. Inventory incompleteness
- Category: coverage integrity. `docs/codegraph/functions.jsonl`
- Quoted: n/a — absence. Textual definitions not inventoried include e.g. `cp_async`, `warp_sum`, `prepare_shared`, `launch_dependent`, `fp8_a8_tma_mma_kernel`, `launch_fp8_a8_tma_mma`.
- Impact: 605/605 is inventoried coverage, not proof every textual definition in the 64 files was listed.
- Fix: improve extraction for templates/macros or state the denominator definition wherever coverage is quoted.
- Unverified test: diff an AST/compiler-derived definition list for the 64 files against `functions.jsonl`.

### F25. NaN/zero-scale masking in FP4/FP8 decoders is inconsistent
- Category: numerical / silent masking. `ggml_mxfp8_neon.inc:48` (`if (u == 0xFFu) return 0.0f;`), E4M3 NaN codes map to signed zero in scalar table and SIMD; `ggml_nvfp4_neon.inc:7-9` masks scale sign bit and maps 0x7F to 0; `mxfp4_scale.hpp` maps e=255 to a huge finite scale instead.
- Impact: corrupt weights/scales silently become zero (or huge) rather than propagating NaN; backends disagree on which.
- Fix: pick one policy, document it at the format definition, apply everywhere.

### F26. Small-helper precondition cluster (device headers)
- Category: bounds preconditions. `packed_byte.hpp` (shift by `8*index` unchecked), `kv_k8v5.cuh` (lane/shift unchecked, size truncation), `kv_fp4.cuh` (scale division unchecked, 256-thread assumption), `kv_cells.cuh` (offset overflow), `logprobs.hpp`/`mhc.hpp`/`nvfp4_planes.hpp`/`gqa_attn.hpp` (size truncation/overflow, negative-to-huge casts), `window_segs.hpp` (n cap/sorted assumption), `sampler.hpp` (negative dims), `route_lossy.hpp` (`k` div/mod unchecked), `rope_scaling.hpp` (validation not enforced by consumers), `elementwise` covered in F10.
- Impact: each is safe only under caller contracts that are not asserted in the helper.
- Fix: debug asserts in helpers; validate once at public entries.

### F27. mma_f16 shared-memory readiness cache
- Category: launch state. `include/basalt/kernels/mma_f16.cuh` (`mma_smem_ready`)
- Quoted: cache keyed by device only, not kernel or `smem_bytes`; failure cached permanently.
- Impact: reuse with a larger shared request can wrongly return ready; transient errors poison the process; `cudaGetDevice` failure leaves the CUDA error uncleared for the next checker; HIP branch does not compare requested bytes to device max directly; `smem_bytes` cast to `int` unchecked. One e4m3-to-f16 path lacks the scale clamp the other has (inf vs clamped divergence).
- Fix: key cache by (device, kernel, bytes), do not cache failures, clear errors.

### F28. mqa_chunk / q8_1 / silu backend divergences
- Category: HIP vs CUDA divergence. `mqa_chunk.cuh` (HIP kScoreKeys=1/kPvBatch=8 vs CUDA 4/16; row id not capacity-checked; sinks[0] unchecked; all -inf gives inf/NaN), `q8_1_fm.cuh` + `q8_1_finite.hpp` (NaN passes clamp; HIP float ops vs CUDA FTZ/approx-div), `silu.cuh` (HIP `g/(1+expf(-g))` vs CUDA overflow-safe form), `narrow_bf16.cuh` (macro-order PTX-on-HIP risk, unverified), `dp4a.hpp` (macro multi-evaluation; sudot4 signedness unverified on gfx1200).
- Impact: same model can produce different bits, or NaN vs finite, per backend; mostly rounding-level except silu/q8_1 extremes.
- Unverified test: cross-backend bit-compare on extreme inputs (very negative gate, subnormal scales, NaN activations); check preprocessor state of `__CUDACC_VER_MAJOR__` under HIP compile.

### F29. CPU misc: quota, pool, layout accessors, kq_avx1
- Category: diagnostics / preconditions. `src/kernels/cpu/cpu_quota.cpp` (textual prefix match, symlink escape, unreadable quota = 0 = unlimited, v1 preferred over v2), `include/basalt/kernels/cpu/pool.hpp` (`group_rows` div-by-zero, `pauses()` always 0), `cpu/expert_layout.hpp` + `cpu/exl3_cpu.hpp` (unchecked indexing/size arithmetic), `src/kernels/cpu/kq_avx1.cpp:44-45` (`cols <= 0` writes zero outputs silently), `iq_avx2_rows.inc:795-798` (bad n calls `std::exit(1)` from library code), `iq_avx512.cpp:625-627` (`iq_exact_512_supported` excludes type 19 that the exact switch handles at :413/:433), NEON traits table lacks MXFP4 while x86 has it (`ggml_cpu_dots_neon.c:1681-1704`).
- Impact: quota can be over-read as unlimited; diagnostics lie; gate/implementation mismatches route work to silent no-ops or exits.
- Fix: component-wise path check, error-distinct quota result, align supported predicates with switch tables.

### F30. Atomics/races: abort word and global layout
- Category: races. `include/basalt/kernels/wait_abort.hpp` (multiple blocks race the abort code, last writer wins, no CAS to keep first cause; CUDA volatile+fence vs HIP system atomics), `src/kernels/cpu/expert_layout.cpp` (global `g_layout` assignment races concurrent `expert_layout()` readers), `src/kernels/cpu/expert.cpp` (`reason()` static buffer), FP8 TMA producer/consumer barrier parity not fully resolvable statically.
- Impact: lost first-cause diagnostics; torn layout reads if reload overlaps inference.
- Unverified test: TMA kernel with `tiles_k=1` and multiple tiles under compute-sanitizer racecheck/synccheck; TSan run of layout reload concurrent with readers.

---
Coverage: reviewed 605 / 605 inventoried functions in batch 4a (64 / 127 files); subsystem coverage 605 / 2,267 inventoried `engine/kernels` functions. Static only, no build/run.

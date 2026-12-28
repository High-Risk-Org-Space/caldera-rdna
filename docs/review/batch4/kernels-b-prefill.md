# Batch 4b — line-by-line review: kernels (second half) + prefill

Static review only; no build, no run. Repository read-only. No person is named.

## Scope boundary and counts

- Inventory: `docs/codegraph/functions.jsonl` (25,154 rows). Subsystem `engine/kernels`: 127 files, 2,267 functions, sorted alphabetically by file.
- Strict second half taken as files 65–127 of 127 (0-based indices 64–126), first file `src/kernels/cpu/kq_avx2.cpp`, last file `src/kernels/cuda/window_gemm_sliced.cuh`: 63 files, 1,662 functions.
- The median file (index 63, `src/kernels/cpu/kq_avx1.cpp`, 3 functions) is also reviewed and marked *(boundary)* so the two halves cannot leave a gap whichever way the odd file is assigned; batch 4a took the ceil half (64 files, 605 functions, ending at that same file), so the overlap is exactly those 3 functions and 605 + 1,662 = 2,267 with no gap. Kernels reviewed here: 64 files, 1,665 functions.
- Subsystem `engine/prefill`: all 26 files, 631 functions (first `include/basalt/prefill/chunk_plan.hpp`, last `src/prefill/q8_gemm.cu`).
- Total reviewed: 90 files, 2,296 inventory functions. Function-body lines per inventory: 29,410 (kernels incl. boundary) + 18,386 (prefill) = 47,796. Physical lines in scope files: 41,506 + 21,413 = 62,919.
- Caveat: several `.cu` files carry two whole implementations under `#if HIP / #else CUDA`; the inventory counts both branches (e.g. duplicate names in `src/prefill/moe_fp4.cu`), and both are listed. A few inventory rows are parser artefacts (e.g. `__cluster_dims__`, a 1,519-line row overlapping the next row in `moe_fp4.cu`); they are listed as inventoried and flagged where relevant.
- Method: every inventoried function read in place; focus on bounds/indexing, launch-config overflow, shared memory (LDS), unchecked errors, atomics, HIP/CUDA divergence, gfx1200/gfx1201 paths, and prefill chunking. Trivial functions (≤3 lines, no launch/atomic/LDS/API) are grouped on one line; every function is named.
- Findings with quoted evidence, impact and fix: `kernels-b-prefill-findings.md` in the same directory. Issue references below (F##) point there.

## engine/kernels

### `src/kernels/cpu/kq_avx1.cpp` *(boundary)* — 3 functions, 74 lines

- `basalt::kernels::cpu::hsum_float_8_avx1` (:23–30) — 8 floats -> one float, the same reduction order the AVX2 kernel's hsum_float_8 uses.
- `basalt::kernels::cpu::bf16x8_to_f32x8_avx1` (:34–40) — 8 bf16 -> 8 f32: a bf16 is the top half of its f32, so widen in 128-bit halves (AVX1 has no 256-bit integer ops) and shift each 32-bit lane into the high half.
- `basalt::kernels::cpu::bf16_rows_dot_multi_avx1` (:44–72) — bf16 rows dot multi avx1 calls bf16x8_to_f32x8_avx1, hsum_float_8_avx1, std::memcpy

### `src/kernels/cpu/kq_avx2.cpp` — 28 functions, 579 lines

- `basalt::kernels::cpu::h2f` (:25–29) — h2f calls std::memcpy
- `basalt::kernels::cpu::half_at` (:30–34) — half at calls h2f, std::memcpy
- `basalt::kernels::cpu::hsum_float_8` (:37–43) — ggml's helpers (ggml-cpu/arch/x86/quants.c, the AVX2 / non-VNNI forms), verbatim
- `basalt::kernels::cpu::bytes_from_bits_32` (:44–53) — bytes from bits 32 calls std::memcpy
- `basalt::kernels::cpu::bytes_from_nibbles_32` (:54–59) — bytes from nibbles 32
- `basalt::kernels::cpu::sum_i16_pairs_float` (:60–63) — sum i16 pairs float
- Trivial group: `basalt::kernels::cpu::mul_sum_us8_pairs_float` (:64) mul sum us8 pairs float calls sum_i16_pairs_float; `basalt::kernels::cpu::get_scale_shuffle_k4` (:77) get scale shuffle k4; `basalt::kernels::cpu::get_scale_shuffle_q3k` (:84) get scale shuffle q3k; `basalt::kernels::cpu::get_scale_shuffle_q6k` (:95) get scale shuffle q6k.
- `basalt::kernels::cpu::q2k_step` (:98–109) — Q2_K x Q8_K (ggml_vec_dot_q2_K_q8_K)
- `basalt::kernels::cpu::q2k_dot` (:111–156) — q2k dot calls half_at, hsum_float_8, q2k_step
- `basalt::kernels::cpu::q3k_quarter` (:159–174) — Q3_K x Q8_K (ggml_vec_dot_q3_K_q8_K)
- `basalt::kernels::cpu::q3k_dot` (:176–220) — q3k dot calls h2f, hsum_float_8, q3k_quarter, std::memcpy
- `basalt::kernels::cpu::q4k_dot` (:223–284) — Q4_K x Q8_K (ggml_vec_dot_q4_K_q8_K)
- `basalt::kernels::cpu::q5k_step` (:287–300) — Q5_K x Q8_K (ggml_vec_dot_q5_K_q8_K)
- `basalt::kernels::cpu::q5k_dot` (:302–354) — q5k dot calls half_at, hsum_float_8, q5k_step, std::memcpy
- `basalt::kernels::cpu::q6k_step` (:357–373) — Q6_K x Q8_K (ggml_vec_dot_q6_K_q8_K)
- `basalt::kernels::cpu::q6k_dot` (:375–404) — q6k dot calls h2f, hsum_float_8, q6k_step
- `basalt::kernels::cpu::q5_0_dot` (:407–428) — Q5_0 x Q8_0 (ggml_vec_dot_q5_0_q8_0, __AVX2__)
- `basalt::kernels::cpu::q5_1_dot` (:431–453) — Q5_1 x Q8_1 (ggml_vec_dot_q5_1_q8_1, __AVX2__)
- `basalt::kernels::cpu::q8_0_dot` (:456–474) — Q8_0 x Q8_0 (ggml_vec_dot_q8_0_q8_0, __AVX2__; mul_sum_i8_pairs_float without AVX-VNNI-INT8)
- `basalt::kernels::cpu::rows_loop` (:476–484) — rows loop calls dot
- `basalt::kernels::cpu::rows_nt` (:486–500) — rows nt calls q2k_dot, q3k_dot, q4k_dot, q5_0_dot, q5_1_dot
- `basalt::kernels::cpu::kq256_supported` (:504–507) — kq256 supported
- `basalt::kernels::cpu::bf16_rows_dot_multi` (:509–536) — bf16 rows dot multi calls hsum_float_8, std::fma, std::memcpy
- `basalt::kernels::cpu::kq256_gu_rows` (:538–558) — kq256 gu rows calls kq256_rows, std::exp
- `basalt::kernels::cpu::kq256_rows` (:560–577) — kq256 rows calls rows_nt

### `src/kernels/cpu/mxfp4_avx2.cpp` — 3 functions, 40 lines

- ⚠ F28 `src/kernels/cpu/mxfp4_avx2.cpp:22` — fits() accepts negative sizes
- ⚠ F29 `src/kernels/cpu/mxfp4_avx2.cpp:1` — tok_buf relies on dispatch checks

- `basalt::kernels::cpu::mxfp4_256_fits` (:22–24) — mxfp4 256 fits
- `basalt::kernels::cpu::mxfp4_256_gu_rows` (:26–31) — mxfp4 256 gu rows calls cpu_avxvnni_ok, mxfp4_256_gu_rows_base, mxfp4_256_gu_rows_vnni
- `basalt::kernels::cpu::mxfp4_256_down_rows` (:33–38) — mxfp4 256 down rows calls cpu_avxvnni_ok, mxfp4_256_down_rows_base, mxfp4_256_down_rows_vnni

### `src/kernels/cpu/mxfp4_avx2_rows.inc` — 11 functions, 210 lines

- `basalt::kernels::cpu::E8M0HalfLut` (:13–13) — E8M0HalfLut
- `basalt::kernels::cpu::tok_buf` (:31–34) — tok buf
- `basalt::kernels::cpu::h2f` (:36–36) — h2f
- `basalt::kernels::cpu::hsum8` (:38–44) — hsum8
- `basalt::kernels::cpu::decode_pair` (:52–67) — decode pair
- `basalt::kernels::cpu::prep_tokens` (:69–80) — prep tokens calls h2f
- `basalt::kernels::cpu::rows_dot` (:82–119) — rows dot calls decode_pair, hsum8
- `basalt::kernels::cpu::gu_rows` (:121–141) — gu rows calls constexpr, prep_tokens, rows_dot, swiglu, tok_buf
- `basalt::kernels::cpu::down_rows` (:143–168) — down rows calls constexpr, prep_tokens, rows_dot, tok_buf
- `basalt::kernels::cpu::BASALT_MXFP4_EXPORT` (:172–189) — BASALT MXFP4 EXPORT calls gu_rows
- `basalt::kernels::cpu::BASALT_MXFP4_EXPORT` (:191–208) — BASALT MXFP4 EXPORT calls down_rows

### `src/kernels/cpu/mxfp4_avx512.cpp` — 12 functions, 215 lines

- `basalt::kernels::cpu::E8M0HalfLut` (:30–30) — E8M0HalfLut
- `basalt::kernels::cpu::tok_buf` (:48–51) — tok buf
- `basalt::kernels::cpu::h2f` (:53–53) — h2f
- `basalt::kernels::cpu::hsum8` (:55–61) — hsum8
- `basalt::kernels::cpu::decode_pair` (:64–79) — One decoded pair of block_mxfp4 (64 values): signed weights (for sign mask), \|w\| bytes in [0..12], and 16-lane E8M0 half-scales.
- `basalt::kernels::cpu::prep_tokens` (:81–94) — prep tokens calls h2f
- `basalt::kernels::cpu::rows_dot` (:97–124) — R rows against NT tokens: res[k][t]. Two rows x up to 8 tokens keep all 16 accumulators in ZMM registers.
- `basalt::kernels::cpu::gu_rows` (:126–141) — gu rows calls prep_tokens, rows_dot, swiglu, tok_buf
- `basalt::kernels::cpu::down_rows` (:143–166) — down rows calls prep_tokens, rows_dot, tok_buf
- `basalt::kernels::cpu::mxfp4_512_fits` (:170–173) — mxfp4 512 fits
- `basalt::kernels::cpu::mxfp4_512_gu_rows` (:175–193) — mxfp4 512 gu rows calls gu_rows
- `basalt::kernels::cpu::mxfp4_512_down_rows` (:195–213) — mxfp4 512 down rows calls down_rows

### `src/kernels/cpu/native_expert.cpp` — 20 functions, 591 lines

- Trivial group: `basalt::kernels::cpu::traits` (:31) traits calls ggml_get_type_traits_cpu; `basalt::kernels::cpu::glu_of` (:33) glu of.
- `basalt::kernels::cpu::gu_rows_ggml` (:36–55) — The gate/up rows through ggml's single-token dot, then the layer's SwiGLU.
- `basalt::kernels::cpu::gu_rows_mixed` (:59–79) — A layer whose gate and up types differ: each half through a multi-token row kernel (`rows`: iq512_rows or iq256_rows), then native_gu_rows' SwiGLU expression. A token's dots are the…
- `basalt::kernels::cpu::kq256_kquant` (:81–84) — kq256 kquant
- `basalt::kernels::cpu::kq256_use_type` (:86–92) — kq256 use type calls kq256_kquant
- `basalt::kernels::cpu::gu_rows_kq` (:94–113) — gu rows kq calls glu_of, kq256_rows, swiglu
- `basalt::kernels::cpu::iq_any_exact_256_supported` (:115–117) — iq any exact 256 supported calls iq1_256_supported, iq256_supported
- `basalt::kernels::cpu::iq_any_exact_256_rows` (:119–126) — iq any exact 256 rows calls iq1_256_rows, iq1_256_supported, iq_exact_256_rows
- `basalt::kernels::cpu::gu_rows_iq_exact_256` (:129–150) — Bit-exact AVX2 multi-token gate/up for IQ1/IQ2/IQ3/IQ4_XS layers (including mixed pairs and clamped/softcapped/GELU).
- `basalt::kernels::cpu::mx8_gu_rows` (:168–183) — mx8 gu rows calls a, data, ggml_mxfp8_q8_0_rows, glu_of, swiglu
- `basalt::kernels::cpu::mx8_down_rows` (:185–193) — mx8 down rows calls a, ggml_mxfp8_q8_0_rows
- `basalt::kernels::cpu::native_fmt` (:197–323) — native fmt calls constexpr, exl3_matrix_bytes, exl3_supported, exl3_vec_bytes, ggml_blck_size
- `basalt::kernels::cpu::native_fmt_gateless` (:325–330) — native fmt gateless
- `basalt::kernels::cpu::native_act_stride` (:332–336) — native act stride calls expert_layout, std::max
- `basalt::kernels::cpu::quantize_act` (:340–355) — quantize act calls constexpr, cpu_avx512_ok, from_float, quantize_q8_K_avx2, quantize_q8_K_avx512
- `basalt::kernels::cpu::native_quant_act` (:359–365) — native quant act calls quantize_act, std::memcpy
- `basalt::kernels::cpu::native_quant_h` (:367–380) — native quant h calls assign, data, quantize_act, std::memcpy
- `basalt::kernels::cpu::native_gu_rows` (:382–515) — native gu rows calls basalt::log::error, cpu_avx2_ok, cpu_avx512_ok, cpu_avxvnni_ok, exl3_gu_rows
- `basalt::kernels::cpu::native_down_rows` (:517–589) — native down rows calls cpu_avx2_ok, cpu_avx512_ok, cpu_avxvnni_ok, dot, exl3_down_rows

### `src/kernels/cpu/nvfp4_avx2.cpp` — 3 functions, 46 lines

- ⚠ F28 `src/kernels/cpu/nvfp4_avx2.cpp:24` — fits() accepts negative sizes
- ⚠ F29 `src/kernels/cpu/nvfp4_avx2.cpp:1` — tok_buf relies on dispatch checks

- `basalt::kernels::cpu::nvfp4_256_fits` (:24–26) — nvfp4 256 fits
- `basalt::kernels::cpu::nvfp4_256_gu_rows` (:28–35) — nvfp4 256 gu rows calls cpu_avxvnni_int8_ok, cpu_avxvnni_ok, nvfp4_256_gu_rows_base, nvfp4_256_gu_rows_dpbusd, nvfp4_256_gu_rows_vnni
- `basalt::kernels::cpu::nvfp4_256_down_rows` (:37–44) — nvfp4 256 down rows calls cpu_avxvnni_int8_ok, cpu_avxvnni_ok, nvfp4_256_down_rows_base, nvfp4_256_down_rows_dpbusd, nvfp4_256_down_rows_vnni

### `src/kernels/cpu/nvfp4_avx2_rows.inc` — 11 functions, 239 lines

- `basalt::kernels::cpu::ScaleLut` (:21–21) — ScaleLut
- `basalt::kernels::cpu::tok_buf` (:44–47) — tok buf
- `basalt::kernels::cpu::h2f` (:49–49) — h2f
- `basalt::kernels::cpu::hsum8` (:52–58) — the same reduction order as ggml's hsum_float_8
- `basalt::kernels::cpu::decode` (:69–88) — decode
- `basalt::kernels::cpu::prep_tokens` (:90–103) — prep tokens calls h2f
- `basalt::kernels::cpu::rows_dot` (:106–143) — R rows (each its own block pointer) against NT tokens: res[k][t].
- `basalt::kernels::cpu::gu_rows` (:145–167) — gu rows calls constexpr, prep_tokens, rows_dot, swiglu, tok_buf
- `basalt::kernels::cpu::down_rows` (:169–195) — down rows calls constexpr, prep_tokens, rows_dot, tok_buf
- `basalt::kernels::cpu::BASALT_NVFP4_EXPORT` (:199–217) — BASALT NVFP4 EXPORT calls gu_rows
- `basalt::kernels::cpu::BASALT_NVFP4_EXPORT` (:219–236) — BASALT NVFP4 EXPORT calls down_rows

### `src/kernels/cpu/nvfp4_avx512.cpp` — 11 functions, 200 lines

- `basalt::kernels::cpu::ScaleLut` (:28–28) — ScaleLut
- `basalt::kernels::cpu::scale_buf` (:44–47) — The tokens' expanded Q8_0 scales, one buffer per worker thread.
- `basalt::kernels::cpu::h2f` (:49–49) — h2f
- `basalt::kernels::cpu::decode` (:52–68) — One decoded weight block: the signed weight bytes, \|w\| bytes, the 16-lane fp32 scale (sub-block s on lanes 4s..4s+3).
- `basalt::kernels::cpu::token_scales` (:72–80) — Per token: the activation's Q8_0 scales as fp32, d0 on lanes 0..7 and d1 on lanes 8..15 for each NVFP4 block. Packed per token: dv + t * 16 * nb.
- `basalt::kernels::cpu::rows_dot` (:83–109) — R rows (each its own block pointer) against NT tokens: res[k][t].
- `basalt::kernels::cpu::gu_rows` (:111–128) — gu rows calls rows_dot, scale_buf, swiglu, token_scales
- `basalt::kernels::cpu::down_rows` (:130–154) — down rows calls rows_dot, scale_buf, token_scales
- `basalt::kernels::cpu::nvfp4_512_fits` (:158–160) — nvfp4 512 fits
- `basalt::kernels::cpu::nvfp4_512_gu_rows` (:162–179) — nvfp4 512 gu rows calls gu_rows
- `basalt::kernels::cpu::nvfp4_512_down_rows` (:181–198) — nvfp4 512 down rows calls down_rows

### `src/kernels/cpu/pool.cpp` — 50 functions, 960 lines

- ⚠ F12 `src/kernels/cpu/pool.cpp:556` — prefetch reads past span end
- ⚠ F13 `src/kernels/cpu/pool.cpp:331` — negative cpu id; partial pin state
- ⚠ F14 `src/kernels/cpu/pool.cpp:1` — group division-by-zero paths (see F14)

- Trivial group: `basalt::kernels::cpu::pack_head` (:31) pack head; `basalt::kernels::cpu::physical_cores` (:36) physical cores calls detect_cpu_topology.
- `basalt::kernels::cpu::auto_pool_workers` (:40–54) — auto pool workers calls std::max, std::min
- `basalt::kernels::cpu::auto_pool_low_workers` (:56–59) — auto pool low workers calls auto_pool_workers
- `basalt::kernels::cpu::start_pool_workers` (:61–72) — start pool workers calls auto_pool_low_workers, auto_pool_workers, cgroup_cpu_quota, detect_cpu_topology, size
- `basalt::kernels::cpu::expired` (:79–90) — expired calls std::chrono::steady_clock::now
- `basalt::kernels::cpu::diag_active_pool` (:99–101) — diag active pool calls diag, load
- `basalt::kernels::cpu::now_ms` (:102–105) — now ms calls count, std::chrono::duration_cast, std::chrono::steady_clock::now, time_since_epoch
- `ExpertPool::diag` (:108–128) — diag calls load, now_ms, std::fprintf
- `ExpertPool::ExpertPool` (:130–146) — ExpertPool calls basalt::core::diag_pool_fn, emplace_back, now_ms, reserve, reset
- `ExpertPool::ExpertPool` (:148–150) — ExpertPool
- `ExpertPool::publish` (:165–176) — publish [atomic] calls fetch_add, lk, load, notify_all
- `ExpertPool::worker` (:178–243) — worker [atomic] calls basalt::platform::cpu_relax, drain, fetch_add, fetch_sub, lk
- `ExpertPool::claim` (:245–254) — claim [atomic] calls compare_exchange_weak, load
- `ExpertPool::begin_batch` (:256–268) — begin batch calls basalt::log::error, load, pack_head, publish, std::abort
- `ExpertPool::stalled` (:270–274) — stalled calls basalt::core::end_engine
- `ExpertPool::wait_parked` (:276–289) — wait parked calls basalt::log::error, basalt::platform::cpu_relax, expired, load, now_ms
- `ExpertPool::wait_done` (:291–306) — wait done calls basalt::log::error, basalt::platform::cpu_relax, expired, load, now_ms
- `ExpertPool::wait_ready` (:308–320) — wait ready calls basalt::log::error, basalt::platform::cpu_relax, expired, load, stalled
- `ExpertPool::claim_from` (:322–330) — claim from [atomic] calls compare_exchange_weak, load
- `ExpertPool::split_by_groups` (:332–357) — split by groups calls basalt::log::warn, basalt::platform::pin_thread_to_cpus, cg, empty, idle_stop
- `ExpertPool::group_here` (:359–362) — group here calls basalt::platform::current_cpu, size
- `ExpertPool::warm_clear` (:364–370) — warm clear calls clear, idle_stop, store
- `ExpertPool::warm_expert` (:372–385) — warm expert calls add, group_rows, push_back
- `ExpertPool::warm_start` (:387–389) — warm start calls idle_start
- `ExpertPool::warm_work` (:393–413) — A parked worker's warm work: its group's spans, a claim at a time, one load a cache line, until they run out or the pool stops the work (checked every 4 KiB). — [atomic]
- `ExpertPool::part_row_tail` (:415–419) — part row tail
- `ExpertPool::drain_groups` (:421–435) — drain groups [atomic] calls claim_from, fetch_add, group_here, now_ms, run_group_task
- `ExpertPool::run_group_task` (:437–461) — run group task [atomic] calls fetch_sub, group_rows, help_until_ready, load, native_down_range
- `ExpertPool::help_until_ready` (:463–488) — help until ready [atomic] calls basalt::log::error, basalt::platform::cpu_relax, claim_from, expired, fetch_add
- `ExpertPool::drain` (:490–532) — drain [atomic] calls claim, drain_groups, fetch_add, fetch_sub, idle_fn_
- `ExpertPool::part_row` (:534–540) — part row
- `ExpertPool::part_row_gran` (:542–552) — part row gran calls part_row
- `ExpertPool::prefetch_until_ready` (:554–563) — prefetch until ready [atomic] calls fetch_add, load
- `ExpertPool::native_gu_range` (:565–648) — native gu range [atomic] calls basalt::platform::cpu_relax, compare_exchange_strong, exl3_gu_rows_prepped, exl3_isa, exl3_prep
- `ExpertPool::native_down_range` (:650–674) — native down range calls exl3_down_rows_prepped, exl3_isa, exl3_supported, native_down_rows, q2_native_kernels
- `ExpertPool::native_quantize` (:676–702) — native quantize calls act_quant_any, exl3_gu_finish_swiglu, exl3_isa, exl3_prep, exl3_supported
- `ExpertPool::set_active_workers` (:704–712) — set active workers calls acquire, release, set_active_locked
- `ExpertPool::set_active_locked` (:714–719) — set active locked calls idle_stop, notify_all, store, wait_parked
- `ExpertPool::tune_count` (:721–726) — tune count
- `ExpertPool::tune_pick` (:728–730) — tune pick
- `ExpertPool::tune_step` (:732–749) — tune step calls basalt::log::info, set_active_locked, tune_count, tune_pick
- `ExpertPool::idle_start` (:751–769) — idle start calls acquire, begin_batch, idle_stop, load, release
- `ExpertPool::idle_stop` (:771–788) — idle stop [atomic] calls compare_exchange_weak, load, store, wait_done
- `ExpertPool::run_phase` (:790–799) — run phase calls begin_batch, drain, idle_stop, now_ms, store
- `ExpertPool::split_multi_batch` (:801–860) — split multi batch [barrier] calls cpu_avx512_ok, exl3_supported, load, reset, resize
- `ExpertPool::start_split_multi_native` (:862–908) — start split multi native calls acquire, begin_batch, idle_stop, load, pack_head
- `ExpertPool::finish_split_multi_native` (:910–930) — finish split multi native calls count, drain, exchange, load, now_ms
- `ExpertPool::run_split_multi_native` (:932–941) — run split multi native calls acquire, count, release, run_split_multi_native_locked, std::chrono::duration
- `ExpertPool::run_split_multi_native_locked` (:943–958) — run split multi native locked calls count, run_phase, split_multi_batch, std::chrono::duration, std::chrono::steady_clock::now

### `src/kernels/cpu/q2_avx2.cpp` — 2 functions, 68 lines

- `basalt::kernels::cpu::q2_0_gguf_rows_multi_avx2` (:21–26) — q2 0 gguf rows multi avx2 calls cpu_avxvnni_ok, q2_0_gguf_rows_multi_avx2_base, q2_0_gguf_rows_multi_avx2_vnni
- `basalt::kernels::cpu::act_quant_q8_1_avx2` (:28–66) — act quant q8 1 avx2

### `src/kernels/cpu/q2_avx2_rows.inc` — 6 functions, 98 lines

- `basalt::kernels::cpu::h2f` (:12–16) — h2f calls std::memcpy
- `basalt::kernels::cpu::unpack64` (:19–30) — 16 bytes of 2-bit codes (value i in byte i/4, bits 2*(i%4)) -> 64 codes in value order, two 32-byte vectors
- `basalt::kernels::cpu::q2_dot4` (:33–39) — Four-wise sums of u8 x s8 products into int32 lanes.
- `basalt::kernels::cpu::row_multi` (:42–66) — hxs[t * MAXC / 2 + b]: the block's two chunk corrections summed, once per call instead of once per row
- `basalt::kernels::cpu::rows` (:69–79) — an ActQ holds at most MAXC chunks, so nblocks <= MAXC / 2
- `basalt::kernels::cpu::BASALT_Q2_EXPORT` (:83–96) — BASALT Q2 EXPORT calls rows

### `src/kernels/cpu/q2_neon.cpp` — 7 functions, 157 lines

- `basalt::kernels::cpu::h2f` (:19–23) — h2f calls std::memcpy, vcvt_f32_f16, vdup_n_u16, vgetq_lane_f32, vreinterpret_f16_u16
- `basalt::kernels::cpu::unpack64` (:33–39) — 16 bytes of 2-bit codes (value i in byte i/4, bits 2*(i%4)) -> 64 codes in value order, 16 per vector
- `basalt::kernels::cpu::row_multi` (:42–66) — hxs[t * MAXC / 2 + b]: the block's two chunk corrections summed, once per call instead of once per row
- `basalt::kernels::cpu::rows` (:69–79) — an ActQ holds at most MAXC chunks, so nblocks <= MAXC / 2
- `basalt::kernels::cpu::q2_0_gguf_rows_multi_neon` (:83–96) — q2 0 gguf rows multi neon calls rows
- `basalt::kernels::cpu::act_quant_q8_1_neon` (:98–134) — act quant q8 1 neon calls vabsq_f32, vaddq_f32, vaddq_s32, vaddvq_s32, vbslq_f32
- `basalt::kernels::cpu::router_q4_dot_neon` (:136–155) — router q4 dot neon calls h2f, vaddvq_f32, vandq_u8, vcvtq_f32_s32, vdotq_s32

### `src/kernels/cpu/stq_pair_avx2.cpp` — 17 functions, 481 lines

- `make_odd_tables` (:50–104) — make odd tables calls basalt::log::error, place, std::abort, step_end
- `odd_tables` (:106–115) — odd tables calls All, make_odd_tables
- Trivial group: `bcast16` (:117) bcast16; `extract8` (:119) extract8.
- `half_signed_from_raw` (:130–135) — Every PAIR1 mask (n = 24..64) has sign bit 15 = 1 and exponent bits 14..12 = 0 in both halves, so `x = raw & mask_abs` equals 1024*e + m (e in 0..3, m in 0..1023) in a single vpand, and…
- `decode8_int_i16` (:140–148) — Pure-integer decode of 8 PAIR1 codewords into 8 packed `(int16_t w0, int16_t w1)` pairs scaled by 4096 (exact, \|w_q\| <= 15464). All 21 PAIR1 rates have rot in {3, 19}; since rotl32(x,…
- `decode8_split_s01` (:152–157) — Low-NT (NT <= 2) split-half dot product: feeds `s0` and `s1` directly to `vpdpwssd` against duplicated even/odd activations (`s0_lo*q + s0_hi*q == (s0_lo+s0_hi)*q`), skipping the 5-op…
- `reduce8_f32` (:161–173) — Horizontally sum 8 groups' 4-lane float accumulators: low 128-bit lane of acc[g] -> output g, high 128-bit lane -> output g + 8.
- `stq_dpwssd` (:175–181) — stq dpwssd
- `accum_band_block` (:183–262) — accum band block calls bcast16, decode8_int_i16, extract8, reduce8_f32, stq_dpwssd
- `accum_band_block_split` (:264–375) — accum band block split calls bcast16, constexpr, decode8_split_s01, extract8, reduce8_f32
- `prep_block_q` (:377–389) — prep block q
- `prep_block_q_split` (:391–408) — prep block q split
- `stq_rows_nt` (:410–451) — stq rows nt calls accum_band_block, accum_band_block_split, constexpr, odd_tables, prep_block_q
- `stq_rows_sh` (:453–465) — stq rows sh calls stq_rows_nt
- `stq_rows_avx2_vnni` (:470–481) — stq rows avx2 vnni calls odd_tables, stq_rows_avx2, stq_rows_sh
- `stq_rows_avx2` (:473–479) — stq rows avx2 calls odd_tables, stq_rows_sh

### `src/kernels/cpu/stq_pair_avx512.cpp` — 16 functions, 497 lines

- `basalt::kernels::cpu::exl3_detail::make_odd_tables512` (:46–110) — make odd tables512 calls basalt::log::error, place, std::abort, std::memcpy, step_end
- `basalt::kernels::cpu::exl3_detail::odd_tables512` (:112–121) — odd tables512 calls All, make_odd_tables512
- `basalt::kernels::cpu::exl3_detail::extract16_512` (:125–127) — extract16 512
- `basalt::kernels::cpu::exl3_detail::half_signed_from_raw_512` (:134–140) — Every PAIR1 mask (n = 24..64) has sign bit 15 = 1 and exponent bits 14..12 = 0 in both halves, so `x = raw & mask_abs` equals 1024*e + m (e in 0..3, m in 0..1023) in a single vpandd, and…
- `basalt::kernels::cpu::exl3_detail::decode16_int_i16_512` (:145–153) — Pure-integer decode of 16 PAIR1 codewords into 16 packed `(int16_t w0, int16_t w1)` pairs scaled by 4096 (exact). All 21 PAIR1 rates have rot in {3, 19}; pre-swapping `mask1`'s 16-bit…
- `basalt::kernels::cpu::exl3_detail::decode16_split_s01_512` (:157–163) — Low-NT (NT <= 3) split-half decode: feeds `s0` and `s1` directly to `vpdpwssd` against duplicated even/odd activations (`s0_lo*q + s0_hi*q == (s0_lo+s0_hi)*q`), skipping the 5-op…
- `basalt::kernels::cpu::exl3_detail::stq_dpwssd_512` (:165–171) — stq dpwssd 512
- `basalt::kernels::cpu::exl3_detail::reduce8_f32_512` (:173–185) — reduce8 f32 512
- `basalt::kernels::cpu::exl3_detail::load_pair_v512` (:187–212) — load pair v512 calls constexpr
- `basalt::kernels::cpu::exl3_detail::accum_band_block512` (:214–290) — accum band block512 calls decode16_int_i16_512, extract16_512, load_pair_v512, reduce8_f32_512, stq_dpwssd_512
- `basalt::kernels::cpu::exl3_detail::accum_band_block512_split` (:292–392) — accum band block512 split calls constexpr, decode16_split_s01_512, extract16_512, load_pair_v512, reduce8_f32_512
- `basalt::kernels::cpu::exl3_detail::prep_block_q512` (:394–407) — prep block q512
- `basalt::kernels::cpu::exl3_detail::prep_block_q512_split` (:409–428) — prep block q512 split
- `basalt::kernels::cpu::exl3_detail::stq_rows_nt512` (:430–471) — stq rows nt512 calls accum_band_block512, accum_band_block512_split, constexpr, odd_tables512, prep_block_q512
- `basalt::kernels::cpu::exl3_detail::stq_rows_sh512` (:473–486) — stq rows sh512 calls stq_rows_nt512
- `basalt::kernels::cpu::exl3_detail::stq_rows_avx512` (:490–495) — stq rows avx512 calls odd_tables512, stq_rows_sh512

### `src/kernels/cpu/stq_pair_cpu.cpp` — 28 functions, 472 lines

- `basalt::kernels::cpu::rotl32` (:54–54) — rotl32
- `basalt::kernels::cpu::half_sum_scaled` (:58–63) — halfSumScaled: the two halves of h as fp16, their fp16 sum, then the scale (an exact power of two) and one more fp16 rounding. The scalar path rounds through f16_bits'…
- `basalt::kernels::cpu::window16` (:66–74) — the 16-bit window ending at bit e of a tail-biting tile of n/2 uint32 words
- `basalt::kernels::cpu::decode_tile` (:78–89) — One tile's 256 weights, w[input * 16 + output]. Pair j's codeword decodes to inputs in and in + 1 at output out (tensorCorePerm): in = 2 ((j / 4) % 4) + 8 (j % 2), out = j / 16 + 8 ((j %…
- `basalt::kernels::cpu::tile_at` (:92–95) — pair-major tile (kt, nt) of a matrix: [OT/2][IT][2][n] u16, so a tile is 2 n bytes
- `basalt::kernels::cpu::int_half_signed` (:98–103) — Pure-integer exact FP16 half decode scaled by 2^24 (matches half_signed_from_raw in AVX2 / AVX-512 bit-for-bit).
- `basalt::kernels::cpu::decode_tile_i32` (:105–121) — decode tile i32 calls int_half_signed, rotl32, stq_tile_codewords
- `basalt::kernels::cpu::rows_scalar` (:123–168) — rows scalar calls decode_tile_i32, std::fma, stq_pair_row, tile_at
- `basalt::kernels::cpu::stq_pair_row` (:172–178) — stq pair row calls basalt::log::error, std::abort
- `basalt::kernels::cpu::stq_decode_pair` (:180–184) — stq decode pair calls half_sum_scaled, rotl32
- `basalt::kernels::cpu::stq_tile_codewords` (:186–188) — stq tile codewords calls window16
- `basalt::kernels::cpu::stq_dequant_inner` (:190–199) — stq dequant inner calls decode_tile, stq_pair_n, stq_pair_row, tile_at
- `basalt::kernels::cpu::stq_rows` (:201–216) — stq rows calls basalt::log::error, cpu_avxvnni_ok, exl3_detail::stq_rows_avx2, exl3_detail::stq_rows_avx2_vnni, exl3_detail::stq_rows_avx512
- `basalt::kernels::cpu::scratch` (:224–227) — scratch calls s
- Trivial group: `basalt::kernels::cpu::up16` (:228) up16; `basalt::kernels::cpu::up32` (:229) up32; `basalt::kernels::cpu::up128` (:230) up128.
- `basalt::kernels::cpu::gu_group` (:233–254) — one group of at most kExl3MaxTokens tokens, rows [r0, r1) already rounded
- `basalt::kernels::cpu::down_group` (:256–268) — down group calls exl3_finish, scratch, stq_prep, stq_rows
- `basalt::kernels::cpu::stq_gu_rows` (:272–279) — stq gu rows calls gu_group, std::min, up128
- `basalt::kernels::cpu::stq_gu_rows_raw` (:281–301) — stq gu rows raw calls scratch, std::min, stq_prep, stq_rows, up16
- `basalt::kernels::cpu::stq_gu_rows_prepped` (:303–321) — stq gu rows prepped calls std::min, stq_rows, up16, up32
- `basalt::kernels::cpu::stq_down_rows_prepped` (:323–335) — stq down rows prepped calls exl3_finish, std::min, stq_rows, up128
- `basalt::kernels::cpu::stq_gu_finish_swiglu` (:337–349) — stq gu finish swiglu calls exl3_finish, swiglu
- `basalt::kernels::cpu::stq_down_rows` (:351–358) — stq down rows calls down_group, std::min, up128
- `basalt::kernels::cpu::hadamard128_f64` (:361–374) — hadamard128 f64 calls std::sqrt
- `basalt::kernels::cpu::stq_dense_ref_f64` (:377–414) — stq dense ref f64 calls ax, basalt::log::error, data, decode_tile, f32_from_f16
- `basalt::kernels::cpu::stq_dense_rows_cpu` (:416–470) — stq dense rows cpu calls acts, basalt::log::error, begin, data, exl3_finish

### `src/kernels/cpu/x86_absent.cpp` — 47 functions, 135 lines

- `basalt::kernels::cpu::absent` (:23–26) — absent calls basalt::log::error, std::abort
- Trivial group: `basalt::kernels::cpu::iq512_supported` (:31) ---- the questions: nothing x86 is supported ----; `basalt::kernels::cpu::iq256_supported` (:32) iq256 supported; `basalt::kernels::cpu::iq_exact_512_supported` (:33) iq exact 512 supported; `basalt::kernels::cpu::iq1s_512_fits` (:34) iq1s 512 fits; `basalt::kernels::cpu::iq1_256_supported` (:35) iq1 256 supported; `basalt::kernels::cpu::iq1_256_fits` (:36) iq1 256 fits; `basalt::kernels::cpu::iq4nl256_fits` (:37) iq4nl256 fits; `basalt::kernels::cpu::nvfp4_512_fits` (:38) nvfp4 512 fits; `basalt::kernels::cpu::nvfp4_256_fits` (:39) nvfp4 256 fits; `basalt::kernels::cpu::mxfp4_512_fits` (:40) mxfp4 512 fits; `basalt::kernels::cpu::kq256_supported` (:41) kq256 supported; `basalt::kernels::cpu::quantize_q8_K_avx512` (:44) ---- the kernels: never reached ----; `basalt::kernels::cpu::quantize_q8_K_avx2` (:45) quantize q8 K avx2 calls absent; `basalt::kernels::cpu::iq512_gu_rows` (:47) iq512 gu rows calls absent; `basalt::kernels::cpu::iq512_rows` (:50) iq512 rows calls absent; `basalt::kernels::cpu::iq256_gu_rows` (:51) iq256 gu rows calls absent; `basalt::kernels::cpu::iq256_rows` (:54) iq256 rows calls absent; `basalt::kernels::cpu::iq_exact_256_rows` (:55) iq exact 256 rows calls absent.
- `basalt::kernels::cpu::iq1s_512_gu_rows` (:58–61) — iq1s 512 gu rows calls absent
- `basalt::kernels::cpu::iq1s_512_rows` (:62–62) — iq1s 512 rows calls absent
- `basalt::kernels::cpu::iq_exact_512_gu_rows` (:63–66) — iq exact 512 gu rows calls absent
- Trivial group: `basalt::kernels::cpu::iq_exact_512_rows` (:67) iq exact 512 rows calls absent; `basalt::kernels::cpu::iq4nl256_down_rows` (:70) iq4nl256 down rows calls absent; `basalt::kernels::cpu::iq1_256_rows` (:73) iq1 256 rows calls absent; `basalt::kernels::cpu::iq1_256_rows_base` (:76) iq1 256 rows base calls absent; `basalt::kernels::cpu::iq1_256_rows_vnni` (:79) iq1 256 rows vnni calls absent.
- `basalt::kernels::cpu::nvfp4_512_gu_rows` (:82–85) — nvfp4 512 gu rows calls absent
- `basalt::kernels::cpu::nvfp4_512_down_rows` (:86–88) — nvfp4 512 down rows calls absent
- `basalt::kernels::cpu::nvfp4_256_gu_rows` (:89–92) — nvfp4 256 gu rows calls absent
- `basalt::kernels::cpu::nvfp4_256_down_rows` (:93–95) — nvfp4 256 down rows calls absent
- `basalt::kernels::cpu::mxfp4_512_gu_rows` (:96–99) — mxfp4 512 gu rows calls absent
- Trivial group: `basalt::kernels::cpu::mxfp4_512_down_rows` (:100) mxfp4 512 down rows calls absent; `basalt::kernels::cpu::kq256_gu_rows` (:104) kq256 gu rows calls absent; `basalt::kernels::cpu::kq256_rows` (:107) kq256 rows calls absent; `basalt::kernels::cpu::exl3_detail::rows_avx2` (:110) rows avx2 calls absent; `basalt::kernels::cpu::exl3_detail::rows_avx512` (:111) rows avx512 calls absent; `basalt::kernels::cpu::exl3_detail::prep_avx2` (:112) prep avx2 calls absent; `basalt::kernels::cpu::exl3_detail::prep_stq_avx2` (:113) prep stq avx2 calls absent; `basalt::kernels::cpu::exl3_detail::finish_avx2` (:114) finish avx2 calls absent; `basalt::kernels::cpu::exl3_detail::stq_rows_avx2` (:115) stq rows avx2 calls absent; `basalt::kernels::cpu::exl3_detail::stq_rows_avx2_vnni` (:118) stq rows avx2 vnni calls absent; `basalt::kernels::cpu::exl3_detail::stq_rows_avx512` (:121) stq rows avx512 calls absent; `basalt::kernels::cpu::q2_0_gguf_rows_multi` (:126) q2 0 gguf rows multi calls absent; `basalt::kernels::cpu::q2_0_gguf_rows_multi_avx2` (:129) q2 0 gguf rows multi avx2 calls absent; `basalt::kernels::cpu::act_quant_q8_1` (:132) act quant q8 1 calls absent; `basalt::kernels::cpu::act_quant_q8_1_avx2` (:133) act quant q8 1 avx2 calls absent.

### `src/kernels/cuda/bf16_gemv.cu` — 6 functions, 135 lines

- `basalt::kernels::bf16_gemv_naive_kernel` (:19–28) — One thread per output row, walking it contiguously. Kept as the naive reference the split version is checked against, and used directly for the shapes where the output width is already…
- `basalt::kernels::bf16_gemv_warp_kernel` (:33–45) — One WARP per output row, lanes striding the reduction axis. For a fixed `i` consecutive lanes touch consecutive addresses in this layout, so the load is coalesced - the property that…
- `basalt::kernels::bf16_gemv_split_kernel` (:49–67) — TPR lanes cooperate on ONE row's reduction: `threads_per_row` threads each take a strided slice and the block reduces through shared memory. Used when the output width is too small to… — [LDS, barrier]
- `basalt::kernels::finish` (:69–81) — finish [API] calls basalt::log::error, cudaDeviceSynchronize, cudaGetErrorString, cudaGetLastError, std::exit
- `basalt::kernels::bf16_gemv` (:85–109) — bf16 gemv [launch] calls bf16_gemv_naive_kernel, bf16_gemv_warp_kernel, finish
- `basalt::kernels::bf16_gemv_split` (:111–133) — bf16 gemv split [launch] calls basalt::log::error, bf16_gemv_split_kernel, bf16_gemv_warp_kernel, finish, std::exit

### `src/kernels/cuda/dense_ops.cu` — 76 functions, 2010 lines

- ⚠ F11 `src/kernels/cuda/dense_ops.cu:1222` — row counts as grid dims
- ⚠ F33 `src/kernels/cuda/dense_ops.cu:440` — inventory misnames __cluster_dims__ kernel

- `basalt::kernels::check` (:33–36) — check [API] calls basalt::log::error, cudaGetErrorString, cudaGetLastError, std::exit
- `basalt::kernels::blocks_for` (:38–38) — blocks for
- `basalt::kernels::warp_sum` (:40–44) — device helper warp sum calls __shfl_xor_sync
- `basalt::kernels::block_sum` (:47–56) — sum over the block (blockDim.x a multiple of 32, at most 1024); every thread gets the total — [barrier]
- `basalt::kernels::rms_norm_rows_kernel` (:58–67) — kernel rms norm rows kernel [LDS] calls block_sum, fmaf, rsqrtf
- `basalt::kernels::add_scaled_kernel` (:71–76) — (the elementwise kernels below go through launch_pdl: they read earlier kernels' outputs after pdl_wait, so those pointers are not __restrict__) — [launch]
- `basalt::kernels::rms_norm_rows_bf16_kernel` (:78–90) — kernel rms norm rows bf16 kernel [LDS] calls __bfloat162float, block_sum, fmaf, rsqrtf
- `basalt::kernels::add_scaled_bf16_kernel` (:91–96) — kernel add scaled bf16 kernel [launch] calls __bfloat162float, __float2bfloat16_rn, pdl_launch_dependents, pdl_wait
- `basalt::kernels::to_bf16_kernel` (:97–100) — kernel to bf16 kernel calls __float2bfloat16_rn
- `basalt::kernels::to_f32_kernel` (:101–104) — kernel to f32 kernel calls __bfloat162float
- `basalt::kernels::scale_values_kernel` (:106–109) — kernel scale values kernel
- `basalt::kernels::swiglu_scaled_kernel` (:111–120) — kernel swiglu scaled kernel [launch] calls expf, pdl_launch_dependents, pdl_wait
- `basalt::kernels::swiglu_bf16_kernel` (:123–131) — swiglu_scaled_kernel without scales, its rows as bf16 (bitwise swiglu_scaled then window_gemm's pack) — [launch]
- `basalt::kernels::swiglu_clamped_kernel` (:133–142) — kernel swiglu clamped kernel [launch] calls expf, fmaxf, fminf, pdl_launch_dependents, pdl_wait
- `basalt::kernels::tf32_of` (:148–157) — device helper tf32 of [gfx] calls __float_as_uint, asm
- `basalt::kernels::bf16_rows_dot_kernel` (:158–199) — kernel bf16 rows dot kernel [gfx] calls __uint_as_float, basalt::gpu::mma_m16n8k8_f32_tf32, min, reinterpret_cast, tf32_of
- `basalt::kernels::rt_cp16` (:206–212) — device helper rt cp16 [gfx] calls __cvta_generic_to_shared, basalt::gpu::cp_sync_16, volatile
- `basalt::kernels::bf16_rows_dot_tiles_kernel` (:213–285) — kernel bf16 rows dot tiles kernel [LDS, barrier, gfx] calls __syncthreads, __uint_as_float, basalt::gpu::mma_m16n8k8_f32_tf32, load, min
- `basalt::kernels::f32_rows_dot_cpasync_kernel` (:292–378) — memory (both tiles k-major), each thread 4 rows x 4 outputs. Every output sums its products in k order, so a row's result does not depend on the rows beside it. Bitwise-identical 3-stage… — [LDS, barrier, gfx]
- `basalt::kernels::f32_rows_dot_kernel` (:381–426) — kernel f32 rows dot kernel [LDS, barrier] calls __syncthreads, fmaf, min, reinterpret_cast
- `basalt::kernels::__cluster_dims__` (:440–743) — In: FP32 x (two BF16 terms) or BF16 x (exact: one term); GP_HV the value heads (48 or 32) — [LDS, barrier, gfx]
- Trivial group: `basalt::kernels::ldf` (:746) Block (row t, head j): j < n_head a query head, else a key/value head; one thread per head dim.; `basalt::kernels::ldf` (:747) device helper ldf calls __bfloat162float; `basalt::kernels::stf` (:748) device helper stf; `basalt::kernels::stf` (:749) device helper stf calls __float2bfloat16_rn.
- `basalt::kernels::dyn_conv2_kernel` (:906–921) — Mode 0: out = the convolution; 1: out += it (bitwise add_scaled after mode 0); 2: its bf16 rows into out16 (bitwise window_gemm's pack after mode 0) — [launch]
- `basalt::kernels::candidate_score` (:924–930) — candidate k's score at position p: its log probability plus the selector's dot v (0 without a predecessor)
- `basalt::kernels::selector_row` (:933–938) — token id's selector row: its shortlisted row, else the whole table's (SelectorRows)
- `basalt::kernels::candidate_dot` (:942–954) — the selector's dot of candidate `cand` after `prev` at position p, on one warp: lane L adds its ranks L, L + 32, .. in order (ph = pred * h rounded, then one FMA), then the warp's xor tree
- `basalt::kernels::candidate_pick` (:960–1014) — One thread's pick at position p from the scores: the best score (temperature <= 0), or a draw from softmax(score / temperature) on Philox's draft stream at (seed, pos0 + p). q gets that…
- `basalt::kernels::candidate_path_kernel` (:1018–1051) — One block of `rank` threads walks the positions: each warp scores its candidates after the pick before (a warp sum over the rank), then one thread picks. Two barriers a position. — [LDS, barrier]
- `basalt::kernels::candidate_pairs_kernel` (:1056–1072) — The walk's selector dots for every predecessor it could take, all at once: block (k', p) takes the predecessor row p - 1's candidate k' (the anchor at p = 0), warp k candidate k of row…
- `basalt::kernels::walk_pick` (:1079–1091) — device helper walk pick calls __float_as_int, candidate_pick, candidate_score
- `basalt::kernels::candidate_walk_kernel` (:1093–1130) — kernel candidate walk kernel [LDS, barrier] calls __syncthreads, min, pdl_wait, walk_pick
- `basalt::kernels::attn_gate_kernel` (:1132–1139) — kernel attn gate kernel calls expf
- `basalt::kernels::rms_norm_rows` (:1219–1224) — rms norm rows [launch] calls check, rms_norm_rows_kernel
- `basalt::kernels::add_scaled` (:1226–1230) — add scaled [launch] calls blocks_for, check, dim3, launch_pdl
- `basalt::kernels::rms_norm_rows` (:1232–1237) — rms norm rows [launch] calls check, reinterpret_cast, rms_norm_rows_bf16_kernel
- `basalt::kernels::add_scaled` (:1238–1243) — add scaled [launch] calls blocks_for, check, dim3, launch_pdl, reinterpret_cast
- `basalt::kernels::to_bf16` (:1244–1248) — to bf16 [launch] calls blocks_for, check, reinterpret_cast, to_bf16_kernel
- `basalt::kernels::to_f32` (:1249–1253) — to f32 [launch] calls blocks_for, check, reinterpret_cast, to_f32_kernel
- `basalt::kernels::scale_values` (:1255–1259) — scale values [launch] calls blocks_for, check, scale_values_kernel
- `basalt::kernels::swiglu_scaled` (:1261–1267) — swiglu scaled [launch] calls blocks_for, check, dim3, launch_pdl
- `basalt::kernels::swiglu_bf16` (:1269–1274) — swiglu bf16 [launch] calls blocks_for, check, dim3, launch_pdl
- `basalt::kernels::swiglu_clamped` (:1276–1282) — swiglu clamped [launch] calls blocks_for, check, dim3, launch_pdl
- `basalt::kernels::bf16_rows_dot` (:1284–1296) — bf16 rows dot [launch] calls basalt::log::error, bf16_rows_dot_kernel, bf16_rows_dot_tiles_kernel, check, dim3
- `basalt::kernels::f32_rows_dot` (:1298–1317) — f32 rows dot [launch] calls basalt::log::error, check, dim3, f32_rows_dot_kernel, std::exit
- `basalt::kernels::gdn_gating_proj` (:1319–1334) — gdn gating proj [launch] calls basalt::log::error, check, grid, std::exit
- `basalt::kernels::gdn_gating_proj` (:1335–1351) — gdn gating proj [launch] calls basalt::log::error, check, grid, reinterpret_cast, std::exit
- `basalt::kernels::rope_tables` (:1358–1375) — Each pair's inverse frequency and the magnitude correction, once on the host in double. Unscaled: theta^(-2i/rot). Scaled: ggml's rope_yarn on the frequency instead of the angle (the…
- `basalt::kernels::attn_qk_prepare` (:1378–1399) — attn qk prepare [launch] calls basalt::log::error, check, dim3, grid, launch_pdl
- `basalt::kernels::attn_qk_prepare_segs_dev` (:1401–1415) — attn qk prepare segs dev [launch] calls basalt::log::error, check, dim3, grid, launch_pdl
- `basalt::kernels::attn_qk_prepare_segs` (:1417–1437) — attn qk prepare segs [launch] calls basalt::log::error, check, dim3, grid, launch_pdl
- `basalt::kernels::attn_qk_prepare_bf16` (:1439–1463) — attn qk prepare bf16 [launch] calls basalt::log::error, check, dim3, grid, launch_pdl
- `basalt::kernels::dyn_conv2` (:1465–1471) — dyn conv2 [launch] calls blocks_for, check, dim3, launch_pdl
- `basalt::kernels::dyn_conv2_add` (:1473–1479) — dyn conv2 add [launch] calls blocks_for, check, dim3, launch_pdl
- `basalt::kernels::dyn_conv2_bf16` (:1481–1487) — dyn conv2 bf16 [launch] calls blocks_for, check, dim3, launch_pdl
- `basalt::kernels::candidate_path` (:1489–1508) — candidate path [launch] calls basalt::log::error, candidate_path_kernel, check, dim3, launch_pdl
- `basalt::kernels::candidate_path_pair_floats` (:1510–1510) — candidate path pair floats
- `basalt::kernels::candidate_path_slots` (:1512–1525) — candidate path slots [launch] calls basalt::log::error, candidate_path_kernel, check, std::exit
- `basalt::kernels::candidate_tree_kernel` (:1527–1679) — kernel candidate tree kernel [LDS, barrier] calls __float_as_int, __shfl_xor_sync, __syncthreads, __uint_as_float, expand_node
- `basalt::kernels::candidate_tree` (:1681–1691) — candidate tree [launch] calls basalt::log::error, candidate_tree_kernel, check, std::exit
- `basalt::kernels::compact_tree_rec_kernel` (:1693–1726) — kernel compact tree rec kernel [barrier] calls __syncthreads
- `basalt::kernels::compact_tree_rec` (:1728–1734) — compact tree rec [launch] calls check, compact_tree_rec_kernel
- `basalt::kernels::compact_tree_kv_kernel` (:1736–1759) — kernel compact tree kv kernel [barrier] calls __syncthreads, reinterpret_cast
- `basalt::kernels::compact_tree_kv` (:1761–1765) — compact tree kv [launch] calls check, compact_tree_kv_kernel
- `basalt::kernels::tree_verify_sample_kernel` (:1767–1919) — kernel tree verify sample kernel [LDS, barrier] calls __shfl_xor_sync, __syncthreads, expf, fmaxf, philox_uniform
- `basalt::kernels::tree_verify_sample` (:1921–1927) — tree verify sample [launch] calls check, tree_verify_sample_kernel
- `basalt::kernels::attn_gate` (:1929–1934) — attn gate [launch] calls attn_gate_kernel, blocks_for, check
- `basalt::kernels::attn_gate_e4m3` (:1936–1944) — attn gate e4m3 [launch] calls basalt::log::error, check, std::abort
- `basalt::kernels::attn_gate_e4m3` (:1945–1955) — attn gate e4m3 [launch] calls basalt::log::error, check, reinterpret_cast, std::abort
- `basalt::kernels::attn_gate_e4m3` (:1956–1965) — attn gate e4m3 [launch] calls basalt::log::error, check, reinterpret_cast, std::abort
- `basalt::kernels::attn_gate_bf16` (:1966–1977) — attn gate bf16 [launch] calls basalt::log::error, check, reinterpret_cast, std::abort
- `basalt::kernels::attn_gate_bf16` (:1978–1989) — attn gate bf16 [launch] calls basalt::log::error, check, reinterpret_cast, std::abort
- `basalt::kernels::dequant_q8_1_rows_kernel` (:1995–2000) — q8_1 activations back to fp32 ------------------------------------------------------------------------------ A projection that multiplies fp32 activations by BF16 rows needs the…
- `basalt::kernels::dequant_q8_1_rows` (:2002–2008) — dequant q8 1 rows [launch] calls check, dequant_q8_1_rows_kernel, reinterpret_cast

### `src/kernels/cuda/dequant_bf16.cu` — 15 functions, 282 lines

- `basalt::kernels::h2f` (:22–24) — device helper h2f calls __half2float, __ushort_as_half
- `basalt::kernels::f2bf` (:25–32) — device helper f2bf calls __float_as_uint
- Trivial group: `basalt::kernels::put` (:33) device helper put calls f2bf; `basalt::kernels::put` (:35) device helper put calls __float2half_rn, __half_as_ushort; `basalt::kernels::put` (:36) device helper put.
- `basalt::kernels::scale_min_k4` (:40–43) — device helper scale min k4
- `basalt::kernels::group32` (:46–170) — One 32-element group `g` (row-major over the whole slice); `out` points at that group's 32 outputs.
- `basalt::kernels::dequant_kernel` (:174–192) — One thread per 32-value group. VEC: the group's outputs are collected in registers and written as 16-byte stores (the destination is 16-byte aligned and a group is 32 values), instead of…
- `basalt::kernels::geometry` (:194–209) — geometry
- `basalt::kernels::launch` (:211–244) — launch [launch, API] calls DEQUANT_CASE, basalt::log::error, core::end_engine, cudaGetErrorString, cudaGetLastError
- `basalt::kernels::dequant_bf16_supported` (:248–251) — dequant bf16 supported calls geometry
- `basalt::kernels::iq_only` (:255–255) — the i-quant formats (llama.cpp's dequantizers, iq_kernels.cu)
- `basalt::kernels::dequant_bf16` (:258–261) — dequant bf16 calls launch
- `basalt::kernels::dequant_f16` (:263–271) — dequant f16 calls iq_dequant_f16, iq_only, iq_row_bytes, launch, reinterpret_cast
- `basalt::kernels::dequant_f32` (:273–280) — dequant f32 calls iq_dequant_f32, iq_only, iq_row_bytes, launch

### `src/kernels/cuda/elementwise.cu` — 53 functions, 480 lines

- ⚠ F23 `src/kernels/cuda/elementwise.cu:187` — doorbell spins no timeout; gather/scatter id bounds
- ⚠ F10 `src/kernels/cuda/elementwise.cu:297` — unchecked gather/scatter launches

- `basalt::kernels::embedding_gather_kernel` (:22–35) — kernel embedding gather kernel calls __fadd_rn, __fmul_rn
- `basalt::kernels::softplus_dev` (:41–41) — `ggml_compute_softplus_f32`: `log1p(exp(x))`, with the large-x branch that avoids overflow. The branch is not cosmetic. `exp(89)` overflows f32 and `exp(20)` is already 4.85e8 where…
- `basalt::kernels::gdn_gate_kernel` (:43–49) — kernel gdn gate kernel calls softplus_dev
- `basalt::kernels::scale_kernel` (:51–54) — kernel scale kernel
- `basalt::kernels::add_kernel` (:58–61) — `dst[i] += src[i]`. See the header: this is what lets R4's GPU half and CPU half run at the same time and still add up to one `parts` buffer.
- `basalt::kernels::to_f16_kernel` (:63–66) — kernel to f16 kernel calls f16_from_f32
- `basalt::kernels::to_bf16_kernel` (:68–71) — kernel to bf16 kernel calls bf16_from_f32
- `basalt::kernels::silu_kernel` (:73–81) — kernel silu kernel calls exp
- `basalt::kernels::grid_for` (:84–84) — A bounded launch: a zero-length grid is illegal, and `n == 0` is a real call (an empty selection).
- `basalt::kernels::rms_norm_weighted_kernel` (:89–112) — One WARP per row, reduced through shuffles. The rows here are short and few - (24, 256), (2, 256), (4, 128) - so a block-per-row tree would spend its time in `__syncthreads` for 8 warps…
- `basalt::kernels::sync_if_needed` (:114–121) — sync if needed [API] calls basalt::log::error, cudaDeviceSynchronize, cudaGetErrorString, std::exit
- `basalt::kernels::check_launch` (:123–130) — check launch [API] calls basalt::log::error, cudaGetErrorString, cudaGetLastError, std::exit
- `basalt::kernels::embedding_gather` (:134–141) — embedding gather [launch] calls check_launch, embedding_gather_kernel, grid_for
- `basalt::kernels::gdn_gate` (:143–150) — gdn gate [launch] calls check_launch, gdn_gate_kernel, grid_for, sync_if_needed
- `basalt::kernels::scale_inplace` (:152–157) — scale inplace [launch] calls check_launch, grid_for, scale_kernel, sync_if_needed
- `basalt::kernels::add_inplace` (:159–164) — add inplace [launch] calls add_kernel, check_launch, grid_for, sync_if_needed
- `basalt::kernels::f32_to_f16_bulk` (:166–171) — f32 to f16 bulk [launch] calls check_launch, grid_for, sync_if_needed, to_f16_kernel
- `basalt::kernels::f32_to_bf16_bulk` (:173–178) — f32 to bf16 bulk [launch] calls check_launch, grid_for, sync_if_needed, to_bf16_kernel
- `basalt::kernels::silu_inplace` (:180–185) — silu inplace [launch] calls check_launch, grid_for, silu_kernel, sync_if_needed
- `basalt::kernels::doorbell_wait_kernel` (:187–191) — kernel doorbell wait kernel calls __threadfence_system, doorbell_load_acquire, spin_pause
- `basalt::kernels::doorbell_wait` (:193–197) — doorbell wait [launch] calls check_launch, doorbell_wait_kernel
- `basalt::kernels::doorbell_abort_wait_kernel` (:199–201) — kernel doorbell abort wait kernel calls doorbell_spin
- `basalt::kernels::doorbell_wait` (:203–207) — doorbell wait [launch] calls check_launch, doorbell_abort_wait_kernel
- `basalt::kernels::wait_word_kernel` (:209–212) — kernel wait word kernel calls __threadfence_system, doorbell_load_acquire, spin_pause
- `basalt::kernels::wait_word` (:214–217) — wait word [launch] calls check_launch, wait_word_kernel
- `basalt::kernels::wait_flag_ge_kernel` (:219–222) — kernel wait flag ge kernel calls __threadfence_system, doorbell_load_acquire, spin_pause
- `basalt::kernels::wait_flag_ge` (:224–227) — wait flag ge [launch] calls check_launch, wait_flag_ge_kernel
- `basalt::kernels::signal_flag_kernel` (:229–233) — kernel signal flag kernel calls __threadfence_system
- `basalt::kernels::signal_flag` (:235–238) — signal flag [launch] calls check_launch, signal_flag_kernel
- `basalt::kernels::copy_from_mapped_kernel` (:240–245) — kernel copy from mapped kernel calls const_cast
- `basalt::kernels::copy_rows_from_mapped_kernel` (:249–267) — the CPU rows of a verify window, skipping the rows the GPU plan computes itself (the pool writes +0.0 into those, so this writes +0.0 too): block = row, the plan's hit rows `dst[0, *count)`. — [LDS, barrier]
- `basalt::kernels::scatter_rows_kernel` (:269–276) — kernel scatter rows kernel
- `basalt::kernels::gather_rows_kernel` (:277–285) — kernel gather rows kernel
- `basalt::kernels::scatter_rows_f32` (:287–296) — scatter rows f32 [launch] calls basalt::log::error, scatter_rows_kernel, std::exit
- `basalt::kernels::gather_rows` (:297–306) — gather rows [launch] calls gather_rows_kernel
- `basalt::kernels::copy_rows_from_mapped` (:307–316) — copy rows from mapped [launch] calls basalt::log::error, copy_rows_from_mapped_kernel, std::exit
- `basalt::kernels::copy_from_mapped` (:317–327) — copy from mapped [launch] calls basalt::log::error, check_launch, copy_from_mapped_kernel, std::exit
- `basalt::kernels::doorbell_publish_kernel` (:329–342) — kernel doorbell publish kernel [barrier] calls __syncthreads, __threadfence_system
- `basalt::kernels::doorbell_publish_res_kernel` (:344–363) — kernel doorbell publish res kernel [barrier] calls __syncthreads, __syncthreads_or, __threadfence_system
- `basalt::kernels::doorbell_publish_value_kernel` (:367–379) — The same publish, but the ring is STORED (the step's own number, known at capture) instead of read-modify-written over PCIe - one store, no read of host memory from the GPU. — [barrier]
- `basalt::kernels::doorbell_publish` (:381–386) — doorbell publish [launch] calls check_launch, doorbell_publish_kernel
- `basalt::kernels::doorbell_publish_res` (:388–393) — doorbell publish res [launch] calls check_launch, doorbell_publish_res_kernel
- `basalt::kernels::copy_i32_from_mapped_kernel` (:395–397) — kernel copy i32 from mapped kernel
- `basalt::kernels::copy_i32_from_mapped` (:399–403) — copy i32 from mapped [launch] calls check_launch, copy_i32_from_mapped_kernel
- `basalt::kernels::copy_i32x3_from_mapped_kernel` (:406–413) — a thread per value, so the reads over the link overlap instead of following each other
- `basalt::kernels::copy_i32x3_from_mapped` (:415–423) — copy i32x3 from mapped [launch] calls check_launch, copy_i32x3_from_mapped_kernel
- `basalt::kernels::copy_i32_segs_from_mapped_kernel` (:425–434) — kernel copy i32 segs from mapped kernel
- `basalt::kernels::copy_i32_segs_from_mapped` (:436–443) — copy i32 segs from mapped [launch] calls check_launch, copy_i32_segs_from_mapped_kernel, std::invalid_argument
- `basalt::kernels::rms_norm_weighted` (:445–454) — rms norm weighted [launch] calls check_launch, rms_norm_weighted_kernel, sync_if_needed
- `basalt::kernels::add_row_bias_kernel` (:456–459) — kernel add row bias kernel
- `basalt::kernels::add_row_bias_bf16_kernel` (:461–464) — kernel add row bias bf16 kernel calls bf16_from_f32, f32_from_bf16
- `basalt::kernels::add_row_bias` (:466–471) — add row bias [launch] calls add_row_bias_kernel, check_launch
- `basalt::kernels::add_row_bias_bf16` (:473–478) — add row bias bf16 [launch] calls add_row_bias_bf16_kernel, check_launch

### `src/kernels/cuda/exl3_kernels.cu` — 68 functions, 2997 lines

- ⚠ F31 `src/kernels/cuda/exl3_kernels.cu:1692` — device counter slot protocol unasserted

- `check` (:24–27) — check [API] calls basalt::log::error, cudaGetErrorString, cudaGetLastError, std::exit
- `pair_bits_rot3` (:35–45) — The two fp16 weights of a PAIR1 codeword, low half first, scaled by 4096.0h (0x6c00) into normal fp16 range so HMMA never hits FP16 subnormal inputs (e == 0 happens on ~25% of halves…
- `pair_bits` (:47–50) — device helper pair bits calls pair_bits_rot3
- Trivial group: `pair_row` (:79) device helper pair row; `pair_mask1_rot3` (:80) device helper pair mask1 rot3; `step_end` (:85) the bit just past step t's last bit (cpu::exl3_step_end); `pair_step_end` (:92) STQ-Trellis (PAIR1): the same trellis with a pair codebook. Step t ends at ((t + 1) n) >> 4 and a tile is n / 2 words (2 n bytes); N is the rate, 0 for the mul1 codebook. Everything…; `step_end_of` (:93) device helper step end of calls pair_step_end, step_end; `tile_words` (:94) device helper tile words; `tile_stride` (:96) words from one input tile of a band to the next: mul1 stores [OT][IT][tile], PAIR1 [OT/2][IT][2][tile].
- `mul1` (:100–104) — The codebook value of a state: fp16(fma(1024 + S, k_inv, k_bias)), S the byte sum of state * 0x83DCD12D; 0x6400 is 1024 as fp16 and its mantissa step there is 1.
- `LaneWin` (:180–196) — device helper LaneWin calls constexpr, step_end_of
- `field16` (:199–201) — the 16 bits at offset o of v, zero-extended: a byte permute after a shift by o % 8 (states that share the residue share the shift)
- `states` (:202–236) — device helper states calls __funnelshift_r, constexpr, field16, step_end_of
- `fwht128` (:242–257) — In place over a block of 128 threads: the normalized Sylvester-Hadamard transform of the block's values, the butterflies of the scalar hadamard128. Stages 1..16 stay within a 32-thread… — [barrier]
- `exl3_copy_kernel` (:259–262) — kernel exl3 copy kernel
- `exl3_copy_f4_kernel` (:264–267) — kernel exl3 copy f4 kernel
- `group_of` (:270–279) — The group whose entries [grp_start[g], grp_start[g + 1]) hold e, or -1.
- `frag_pos` (:290–297) — device helper frag pos [gfx]
- `split128` (:300–319) — Over a block of 128 threads: thread i's value v of block `blk` of row `row` (n values a row) into the split form. — [barrier]
- `exl3_in_stage` (:323–346) — x[m][e] = H (suh_m * x[tok[e]]) for the gate (m = 0) and the up (m = 1) matrix of entry e's expert, split. Grid (2 n_embd / 128, cap), 128 threads. — [launch]
- `exl3_in_kernel` (:348–359) — kernel exl3 in kernel [LDS] calls exl3_in_stage
- `exl3_in_v8_dev_kernel` (:361–374) — kernel exl3 in v8 dev kernel [LDS] calls exl3_in_stage
- `exl3_mid_stage` (:378–407) — h[e] = H (suh_d * silu(g) * u), split, g = H (gate inner) * svh_g, u = H (up inner) * svh_u. Grid (n_ff / 128, cap). When swiglu_limit > 0: g capped at limit, u clamped to [-limit, limit]. — [launch]
- `exl3_mid_kernel` (:409–419) — kernel exl3 mid kernel [LDS] calls exl3_mid_stage
- `exl3_mid_v8_dev_kernel` (:421–433) — kernel exl3 mid v8 dev kernel [LDS] calls exl3_mid_stage
- `exl3_out_stage` (:436–457) — out[dst[e]] = H (down inner) * svh_d. Grid (n_embd / 128, cap).
- `exl3_out_kernel` (:459–468) — kernel exl3 out kernel [LDS] calls exl3_out_stage
- `exl3_out_v8_dev_kernel` (:470–481) — kernel exl3 out v8 dev kernel [LDS] calls exl3_out_stage
- `mma16816` (:499–507) — d += A B on the tensor cores: A 16 x 16 fp16 (four registers of the A fragment), B 16 x 8 fp16, d 16 x 8 fp32. — [gfx]
- `mma16816_pair_gfx103` (:509–557) — device helper mma16816 pair gfx103 [gfx] calls __builtin_amdgcn_fdot2, __builtin_memcpy, __lane_id, __shfl, dot2
- `band_rows` (:597–843) — one mma, columns 0..3 their hi parts and 4..7 their lo parts; five to eight take an mma for the hi parts and one for the lo parts, with the same sums in the same order, so an entry's… — [gfx]
- `band_entries` (:847–863) — Up to 8 entries of one expert on one band: each of the block's NWARP warps takes a run of the band's 128-input blocks, and their sums are added in warp order. — [barrier]
- `band_words` (:867–871) — The tile words of output band `band` of a matrix of kt_n input tiles: mul1 stores [OT][IT][tile]; PAIR1 stores [OT/2][IT][2][tile], so a band is half of an output tile pair.
- `exl3_rows_stage` (:875–908) — Grid (bands of every matrix, groups side by side), 32 NWARP threads: a block per band; a block row strides over the groups past the grid's. — [launch, gfx]
- `exl3_rows_kernel` (:910–914) — kernel exl3 rows kernel [LDS] calls exl3_rows_stage
- `bfe16` (:947–947) — device helper bfe16
- `PairLaneWin` (:955–981) — device helper PairLaneWin calls constexpr, pair_step_end
- `frag` (:982–998) — device helper frag calls __funnelshift_r, bfe16, constexpr, pair_bits_rot3
- `band_rows_pair_dyn` (:1001–1372) — device helper band rows pair dyn [gfx] calls __builtin_amdgcn_wave_barrier, __builtin_amdgcn_wmma_f32_16x16x16_f16_w32, __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12, __builtin_memcpy, __builtin_nontemporal_load
- `band_entries_pair_dyn` (:1380–1401) — device helper band entries pair dyn [barrier] calls __syncthreads, band_rows_pair_dyn
- `exl3_is_gfx11_device` (:1467–1478) — exl3 is gfx11 device [API, gfx] calls cudaGetDevice, hipGetDeviceProperties, std::strstr
- `exl3_is_gfx12_device` (:1480–1491) — exl3 is gfx12 device [API, gfx] calls cudaGetDevice, hipGetDeviceProperties, std::strstr
- `exl3_is_gfx1151_device` (:1493–1504) — exl3 is gfx1151 device [API, gfx] calls cudaGetDevice, hipGetDeviceProperties, std::strstr
- `band_rows_pair_t1_gfx11` (:1506–1629) — device helper band rows pair t1 gfx11 [gfx] calls __builtin_amdgcn_fdot2, __builtin_amdgcn_update_dpp, __builtin_memcpy, __builtin_nontemporal_load, __float_as_uint
- `dq_bfly` (:1938–1949) — the butterflies of stages 1 .. n / 2 over v[0], v[step], .. (n values)
- `dq_sm_idx` (:1951–1959) — device helper dq sm idx [gfx]
- `lds_barrier_exl3_gfx11` (:1961–1973) — device helper lds barrier exl3 gfx11 [barrier, gfx] calls __builtin_amdgcn_s_barrier, __builtin_amdgcn_s_barrier_signal, __builtin_amdgcn_s_barrier_wait, __syncthreads, volatile
- `exl3_dequant_kernel` (:2432–2439) — kernel exl3 dequant kernel calls exl3_dequant_stage
- `launch_pair_rows_w` (:2471–2479) — launch pair rows w [launch] calls STQ_PAIR_RATES, basalt::log::error, std::exit
- `launch_rows` (:2481–2485) — launch rows calls launch_rows_w
- `launch_pair_rows` (:2487–2492) — launch pair rows calls launch_pair_rows_w
- `try_launch_pair_v8` (:2494–2533) — try launch pair v8 [launch] calls cpu::stq_pair_n, cpu::stq_pair_supported, dim3, grid, launch_pdl
- `al256` (:2535–2535) — al256
- `exl3_expert_supported` (:2585–2590) — exl3 expert supported calls cpu::exl3_supported, cpu::stq_pair_supported
- `exl3_expert_layout` (:2592–2607) — exl3 expert layout calls cpu::exl3_matrix_bytes, cpu::exl3_vec_bytes, cpu::stq_pair_matrix_bytes, cpu::stq_pair_supported
- `exl3_expert_scratch_bytes` (:2611–2615) — [2 cap][n_embd] of split gate and up inputs, [2 cap][n_ff] of their inner products, [cap][n_ff] of split down inputs, [cap][n_embd] of its inner products
- `exl3_copy_rows` (:2617–2627) — exl3 copy rows [launch] calls check, exl3_copy_f4_kernel, exl3_copy_kernel
- `exl3_expert_grouped` (:2629–2681) — exl3 expert grouped [launch] calls al256, basalt::log::error, check, cpu::exl3_k2, cpu::exl3_vec_bytes
- `exl3_expert_grouped_v8` (:2683–2749) — exl3 expert grouped v8 [launch] calls al256, basalt::log::error, check, cpu::exl3_k2, cpu::stq_pair_n
- `exl3_expert_desc_pair1` (:2751–2776) — exl3 expert desc pair1 calls basalt::log::error, cpu::exl3_vec_bytes, cpu::stq_pair_n, cpu::stq_pair_supported, exl3_expert_layout
- `exl3_expert_grouped_v8_dev` (:2778–2906) — exl3 expert grouped v8 dev [launch, gfx] calls al256, basalt::log::error, check, dim3, exl3_in_v8_dev_kernel
- `exl3_dequant_gu_f16` (:2908–2910) — exl3 dequant gu f16 calls exl3_dequant_gu_f16_multi
- `exl3_dequant_gu_f16_multi` (:2912–2931) — exl3 dequant gu f16 multi calls cpu::exl3_vec_bytes, dequant_matrices, std::min
- `exl3_dequant_down_f16` (:2933–2935) — exl3 dequant down f16 calls exl3_dequant_down_f16_multi
- `exl3_dequant_down_f16_multi` (:2937–2953) — exl3 dequant down f16 multi calls cpu::exl3_vec_bytes, dequant_matrices, std::min
- `exl3_dequant_gu_fp8_multi` (:2955–2975) — exl3 dequant gu fp8 multi calls cpu::exl3_vec_bytes, dequant_matrices, reinterpret_cast, std::min
- `exl3_dequant_down_fp8_multi` (:2977–2995) — exl3 dequant down fp8 multi calls cpu::exl3_vec_bytes, dequant_matrices, reinterpret_cast, std::min

### `src/kernels/cuda/expert_plan.cu` — 9 functions, 228 lines

- ⚠ F04 `src/kernels/cuda/expert_plan.cu:112` — expert id unbounded in shared histogram atomics

- `basalt::kernels::check` (:15–18) — check [API] calls cudaGetErrorString, cudaGetLastError, std::runtime_error, std::string
- `basalt::kernels::moe_plan_kernel` (:24–97) — One block of 256 or 512 threads, one thread per expert: the (row, slot) pairs counted by expert; every warp scans its experts' counts at once and adds the warps' before it, giving each… — [launch, LDS, atomic, barrier]
- `basalt::kernels::sort_blocks` (:102–102) — sort blocks
- `basalt::kernels::sort_count_kernel` (:105–115) — Block b counts the experts of pairs [b kSortPairs, (b + 1) kSortPairs). — [LDS, atomic, barrier]
- `basalt::kernels::sort_scan_kernel` (:118–147) — One block: each expert's first entry (bounds) and each counting block's first entry of each expert (counts, in place). — [LDS, barrier]
- `basalt::kernels::sort_scatter_kernel` (:151–174) — One warp a counting block: its pairs in order, 32 at a time; a pair's place is its expert's next entry plus the lanes before it with the same expert, so the entries of an expert keep the… — [LDS]
- `basalt::kernels::moe_plan` (:178–208) — moe plan [launch, API] calls check, cudaFuncSetAttribute, cudaGetDevice, dim3, fetch_or
- `basalt::kernels::moe_sort_scratch` (:210–210) — moe sort scratch calls sort_blocks
- `basalt::kernels::moe_sort` (:212–226) — moe sort [launch] calls check, sort_blocks, sort_count_kernel, sort_scan_kernel, sort_scatter_kernel

### `src/kernels/cuda/expert_tile.cuh` — 29 functions, 923 lines

- ⚠ F26 `src/kernels/cuda/expert_tile.cuh:63` — HIP LDS budget vs 100 KiB bound
- ⚠ F31 `src/kernels/cuda/expert_tile.cuh:875` — finish-ticket same-stream assumption

- `basalt::kernels::xt::evict_first_policy` (:69–69) — device helper evict first policy
- `basalt::kernels::xt::cp_async8` (:70–73) — device helper cp async8 calls basalt::gpu::cp_sync_8
- Trivial group: `basalt::kernels::xt::cp_async16` (:74) device helper cp async16 calls basalt::gpu::cp_sync_16; `basalt::kernels::xt::cp_commit` (:75) device helper cp commit; `basalt::kernels::xt::cp_wait` (:76) device helper cp wait.
- `basalt::kernels::xt::mma16816` (:79–85) — device helper mma16816 calls basalt::gpu::mma_m16n8k16_f32_bf16, basalt::gpu::mma_m16n8k16_f32_f16, constexpr
- `basalt::kernels::xt::smem_u32` (:87–87) — device helper smem u32 calls __cvta_generic_to_shared
- `basalt::kernels::xt::evict_first_policy` (:89–93) — device helper evict first policy calls volatile
- `basalt::kernels::xt::cp_async8` (:95–98) — (the 8-byte copy takes no L2 cache hint: the hinted form traps on sm_120)
- Trivial group: `basalt::kernels::xt::cp_async16` (:99) device helper cp async16 calls smem_u32, volatile; `basalt::kernels::xt::cp_commit` (:102) device helper cp commit calls volatile; `basalt::kernels::xt::cp_wait` (:103) device helper cp wait calls volatile.
- `basalt::kernels::xt::mma16816` (:106–116) — device helper mma16816 calls asm, constexpr
- `basalt::kernels::xt::ue4m3_f16x2` (:124–143) — NVFP4's UE4M3 sub-block scale, whole, in both halves of an f16 pair (bit 7 ignored, 0x7F as 0): the value the other NVFP4 kernels use (ggml halves it and doubles the codes) Branch free:… — [gfx]
- `basalt::kernels::xt::ue8m0_f32` (:145–147) — MXFP8's UE8M0 block scale (0xFF as 0, 0 as 2^-127)
- `basalt::kernels::xt::hmul2_u` (:148–151) — device helper hmul2 u calls __hmul2, reinterpret_cast
- `basalt::kernels::xt::f16x2_scaled_bf16x2` (:153–157) — an f16 pair (exact E4M3 values) times a power of two, as a bf16 pair (exact)
- `basalt::kernels::xt::decode_row` (:161–191) — A thread's 8 pairs of one staged weight row for 64-value step h of the chunk: pair j as a register (f16 NVFP4, bf16 MXFP8). `row` is the staged row (WSZ bytes), `o` the chunk's offset in…
- `basalt::kernels::xt::expert_scale` (:194–198) — The NVFP4 expert's FP32 scales {gate, up, down} at the blob's end; MXFP8: 1.
- `basalt::kernels::xt::swiglu` (:201–212) — The layout's SwiGLU (softcapped, limited or plain), the other expert kernels' arithmetic.
- `basalt::kernels::xt::find_tile` (:225–252) — Work item `item` of a grid of tiles x nblk: its group, first entry and entries (group -1: past the call's tiles).
- `basalt::kernels::xt::item_loop` (:257–715) — The work of one item: the staged chunks' products, kept in acc. GU: smem rows [0, ROWS / 2) are gate rows i0.., the rest the same up rows; the thread's A rows g and g + 8 are gate and up… — [LDS, barrier, gfx]
- `basalt::kernels::xt::chains` (:717–719) — device helper chains calls __fadd_rn
- `basalt::kernels::xt::gate_up_item` (:726–776) — or a persistent grid's loop over them); writes h [entry][n_ff] in the down's activation layout (f16 for an NVFP4 down, bf16 for MXFP8). X: the rows of the entries' tokens [row][n_embd].… — [launch, LDS, barrier]
- `basalt::kernels::xt::gate_up_kernel` (:779–791) — Gate/up with the SwiGLU: work item blockIdx.x = tile * (2 n_ff / ROWS) + row block. — [LDS, gfx]
- `basalt::kernels::xt::run_finishes` (:801–805) — int* tickets; [segments][n_embd / kTicketCh], zero between calls A ticket counts a segment's pairs done for kTicketCh channels; the block that completes it runs the finish, reading the… — [barrier]
- `basalt::kernels::xt::down_item` (:812–903) — grid's loop over them) writes rows dst[e] [n_embd] (fp32) of its entries; with `fin`, then counts them on its segments' tickets and runs the finishes it completes. With PDL a… — [launch, LDS, atomic, barrier, gfx]
- `basalt::kernels::xt::down_kernel` (:906–918) — Down: work item blockIdx.x = tile * (n_embd / ROWS) + row block. — [LDS, gfx]
- `basalt::kernels::xt::max_tiles` (:921–921) — Tiles a call of `pairs` entries over at most `groups` groups can have.

### `src/kernels/cuda/expert_tma.cuh` — 17 functions, 341 lines

- Trivial group: `basalt::kernels::xt::tma::bar_init` (:46) device helper bar init calls basalt::gpu::mbar_init; `basalt::kernels::xt::tma::bar_wait` (:47) device helper bar wait calls basalt::gpu::mbar_wait; `basalt::kernels::xt::tma::bar_arrive` (:48) device helper bar arrive calls basalt::gpu::mbar_arrive; `basalt::kernels::xt::tma::cp_arrive` (:49) device helper cp arrive calls basalt::gpu::mbar_arrive; `basalt::kernels::xt::tma::fence_reads` (:50) device helper fence reads calls __threadfence_block; `basalt::kernels::xt::tma::bar_init` (:52) device helper bar init [barrier] calls smem_u32, volatile.
- `basalt::kernels::xt::tma::bar_wait` (:55–60) — device helper bar wait [barrier] calls smem_u32, volatile
- Trivial group: `basalt::kernels::xt::tma::bar_arrive` (:61) device helper bar arrive [barrier] calls smem_u32, volatile; `basalt::kernels::xt::tma::cp_arrive` (:65) the barrier's arrival once every cp.async this thread issued has landed (counted in the barrier's arrivals) — [barrier]; `basalt::kernels::xt::tma::fence_reads` (:69) a stage's generic-proxy reads ordered before its async-proxy refill.
- `basalt::kernels::xt::tma::consume` (:75–130) — One consumer warp's products of one item: acc over the item's KC stages (from stage s), freeing each stage. GU: smem rows [0, ROWS / 2) are gate rows, the rest the same up rows; A rows g…
- `basalt::kernels::xt::tma::produce_item` (:136–202) — The producer warp's stages of one item (tile `tile`, row block `rblk`): GU: rows [0, ROWS / 2) are gate rows rblk * ROWS / 2.., the rest the same up rows, the activations the entries'…
- `basalt::kernels::xt::tma::produce` (:206–223) — The producer warps: every item of this block (item = tile * nblk + row block), stage after stage, then the end mark. `pre`: the first item's first weights are issued before the wait for… — [LDS]
- `basalt::kernels::xt::tma::consume_item` (:227–266) — The consumer warps' side of one item from stage s: its header, then the products and the stores. GU: h rows (f16, xh_pos) of the entries; down: out rows dst[e] [n_embd] (fp32). Returns…
- `basalt::kernels::xt::tma::init_bars` (:268–279) — device helper init bars [gfx] calls bar_init, volatile
- `basalt::kernels::xt::gate_up_tma` (:286–310) — Gate/up with the SwiGLU on the pipeline: writes h [entry][n_ff] (f16, xh_pos) as gate_up_kernel. X: the token rows, f16 at xh_pos (expert_rows) or, C::F32, the FP32 rows. A grid of at… — [launch, LDS, barrier]
- `basalt::kernels::xt::down_tma` (:314–339) — Down on the pipeline: writes rows dst[e] [n_embd] (fp32) of the entries as down_kernel (no finish). A programmatic dependent of gate/up: the plan and the first item's weights before its… — [launch, LDS, barrier]

### `src/kernels/cuda/fp4_cvt.cuh` — 3 functions, 52 lines

- `basalt::kernels::e2m1x8_f16x2` (:19–28) — the four bytes of a word as four f16 pairs of E2M1 codes, exactly: byte j (first code in its low nibble) as d[j] (the conversions read the bytes in place, no shifts) — [gfx]
- `basalt::kernels::e4m3x4_f16x2` (:30–38) — the two halves of a word as two f16 pairs of E4M3 codes, exactly (read in place) — [gfx]
- `basalt::kernels::nv4_scale_pair` (:42–50) — The two E4M3 scale bytes of one raw NVFP4 block (db = the 16-bit pair, low byte = group 2b) as the FP16 pair {s_2b, s_2b + 1}. E4M3 -> FP16 is exact, subnormals included. — [gfx]

### `src/kernels/cuda/fp8_gemm.cu` — 36 functions, 1476 lines

- ⚠ F01 `src/kernels/cuda/fp8_gemm.cu:473` — arch dispatch cached once for all devices
- ⚠ F30 `src/kernels/cuda/fp8_gemm.cu:1984` — unchecked API calls

- `basalt::kernels::fp8_warp_max` (:18–22) — device helper fp8 warp max calls __shfl_xor_sync, fmaxf
- `basalt::kernels::fp8_load_pair` (:24–33) — device helper fp8 load pair calls constexpr, f32_from_bf16, make_float2, reinterpret_cast, static_cast
- `basalt::kernels::fp8_load_quad` (:35–46) — device helper fp8 load quad calls constexpr, f32_from_bf16, make_float4, reinterpret_cast, static_cast
- `basalt::kernels::fp8_pack_quad` (:48–61) — device helper fp8 pack quad [gfx] calls __builtin_amdgcn_cvt_pk_fp8_f32, __nv_cvt_float2_to_fp8x2, fmaxf, fminf, make_float2
- `basalt::kernels::fp8_a8_quantize_hip_kernel` (:63–119) — kernel fp8 a8 quantize hip kernel [LDS, barrier] calls __nv_cvt_float2_to_fp8x2, __syncthreads, fabsf, fmaxf, fp8_load_pair
- `basalt::kernels::e4m3_to_f32` (:121–132) — device helper e4m3 to f32 calls __uint_as_float, static_cast, uint32_t
- `basalt::kernels::fp8_a8_gemm_hip_kernel` (:135–191) — Tiled Wave32 FP8 GEMM: each block computes 16 tokens x 16 rows (or 16x16 gate+up for SwiGLU) — [LDS, barrier]
- `basalt::kernels::fp8_e4m3_to_f16_bits` (:198–206) — device helper fp8 e4m3 to f16 bits calls static_cast, uint32_t
- `basalt::kernels::fp8_e4m3x16_to_f16x16` (:207–222) — device helper fp8 e4m3x16 to f16x16 calls fp8_e4m3_to_f16_bits, make_uint4, reinterpret_cast, static_cast, uint32_t
- `basalt::kernels::lds_barrier_fp8_gfx11` (:225–232) — device helper lds barrier fp8 gfx11 [barrier, gfx] calls __builtin_amdgcn_s_barrier, __syncthreads, volatile
- `basalt::kernels::lds_sync_fp8_gfx12` (:235–240) — device helper lds sync fp8 gfx12 [gfx] calls __builtin_amdgcn_s_barrier_signal, __builtin_amdgcn_s_barrier_wait, volatile
- `basalt::kernels::fp8_a8_gemm_wmma_gfx12_kernel` (:246–471) — Native RDNA4 (gfx12) 128x128x64 (Mode 0/1/3) and 128x64-pair x 64 (Mode 2 SwiGLU) double-buffered FP8 WMMA kernel: 256 threads (4x2 warps), 16 KiB XOR-swizzled LDS (4 WGs/CU, zero bank… — [LDS, gfx]
- `basalt::kernels::fp8_is_gfx12` (:473–482) — fp8 is gfx12 [API, gfx] calls cudaGetDevice, cudaGetDeviceProperties
- `basalt::kernels::fp8_is_gfx11` (:484–493) — fp8 is gfx11 [API, gfx] calls cudaGetDevice, cudaGetDeviceProperties
- `basalt::kernels::fp8_has_wmma` (:495–503) — fp8 has wmma [API] calls cudaGetDevice, cudaGetDeviceProperties
- `basalt::kernels::fp8_a8_gemm_wmma_gfx11_128_kernel` (:1001–1155) — kernel fp8 a8 gemm wmma gfx11 128 kernel [LDS, gfx] calls __builtin_amdgcn_s_setprio, __builtin_amdgcn_wmma_f32_16x16x16_f16_w32, __builtin_memcpy, bf16_from_f32, constexpr
- `basalt::kernels::check_hip` (:1157–1163) — check hip calls basalt::log::error, std::abort
- `basalt::kernels::fp8_a8_quantize_bf16` (:1167–1171) — fp8 a8 quantize bf16 [launch, API] calls basalt::log::error, cudaGetLastError, reinterpret_cast, std::abort
- `basalt::kernels::fp8_a8_quantize_f32` (:1173–1176) — fp8 a8 quantize f32 [launch, API] calls basalt::log::error, cudaGetLastError, std::abort
- `basalt::kernels::fp8_a8_gemm_bf16` (:1178–1199) — fp8 a8 gemm bf16 [launch, API, gfx] calls basalt::log::error, check_hip, cudaGetLastError, dim3, fp8_has_wmma
- `basalt::kernels::fp8_a8_gemm_f32` (:1201–1222) — fp8 a8 gemm f32 [launch, API, gfx] calls basalt::log::error, check_hip, cudaGetLastError, dim3, fp8_has_wmma
- `basalt::kernels::fp8_a8_swiglu_bf16` (:1224–1241) — fp8 a8 swiglu bf16 [launch, API, gfx] calls basalt::log::error, check_hip, cudaGetLastError, dim3, fp8_has_wmma
- `basalt::kernels::fp8_a8_shared_down_f32` (:1243–1264) — fp8 a8 shared down f32 [launch, API, gfx] calls basalt::log::error, check_hip, cudaGetLastError, dim3, fp8_has_wmma
- `basalt::kernels::fp8_tma::encode_fn` (:1281–1293) — encode fn [API] calls cudaGetDriverEntryPointByVersion, cudaGetLastError, reinterpret_cast
- `basalt::kernels::fp8_tma::fp8_tma_map` (:1296–1315) — fp8 tma map calls basalt::log::error, const_cast, encode_fn, f, static_cast
- `basalt::kernels::load_pair` (:1322–1331) — device helper load pair calls basalt::kernels::f32_from_bf16, constexpr, make_float2, reinterpret_cast, static_cast
- `basalt::kernels::fp8_a8_quantize_kernel` (:1334–1369) — ninfer fp8_a8_quantize_kernel: one CTA a token, amax / 448 as the token's scale, E4M3 codes saturated. — [LDS, barrier]
- `basalt::kernels::store` (:1374–1376) — device helper store calls static_cast
- `basalt::kernels::gemm` (:1388–1402) — gemm calls constexpr, launch_fp8_a8_tma_mma, reinterpret_cast
- `basalt::kernels::check` (:1404–1410) — check calls basalt::log::error, std::abort
- `basalt::kernels::fp8_a8_quantize_bf16` (:1413–1417) — fp8 a8 quantize bf16 [launch, API] calls FP8_TMA_CUDA_CHECK, cudaGetLastError, reinterpret_cast
- `basalt::kernels::fp8_a8_quantize_f32` (:1419–1422) — fp8 a8 quantize f32 [launch, API] calls FP8_TMA_CUDA_CHECK, cudaGetLastError
- `basalt::kernels::fp8_a8_gemm_bf16` (:1424–1427) — fp8 a8 gemm bf16 calls check, gemm, reinterpret_cast
- `basalt::kernels::fp8_a8_gemm_f32` (:1429–1432) — fp8 a8 gemm f32 calls check, gemm
- `basalt::kernels::fp8_a8_swiglu_bf16` (:1434–1456) — fp8 a8 swiglu bf16 calls Fp8A8TmaMmaSchedule, check, launch_fp8_a8_mma, launch_fp8_a8_tma_mma, operator
- `basalt::kernels::fp8_a8_shared_down_f32` (:1458–1473) — fp8 a8 shared down f32 calls check, launch_fp8_a8_mma, launch_fp8_a8_tma_mma, reinterpret_cast

### `src/kernels/cuda/gdn_commit.cu` — 5 functions, 49 lines

- `basalt::kernels::check` (:14–17) — check [API] calls basalt::log::error, cudaGetErrorString, cudaGetLastError, std::exit
- `basalt::kernels::gdn_conv_commit_kernel` (:19–22) — kernel gdn conv commit kernel calls gdn_conv_commit_n
- `basalt::kernels::gdn_commit_layers_pipe_kernel` (:24–29) — kernel gdn commit layers pipe kernel calls commit_layers_body, min
- `basalt::kernels::gdn_commit_layers` (:33–41) — gdn commit layers [launch] calls block, check, grid
- `basalt::kernels::gdn_conv_commit` (:43–47) — gdn conv commit [launch] calls check, gdn_conv_commit_kernel

### `src/kernels/cuda/gdn_prompt.cu` — 65 functions, 2261 lines

- ⚠ F21 `src/kernels/cuda/gdn_prompt.cu:2135` — dead g12==1 branch; unchecked attribute calls

- Trivial group: `basalt::kernels::conv_channels` (:32) the value-head counts this file runs, and the qkv channels they give; `basalt::kernels::vector_index` (:53) device helper vector index; `basalt::kernels::square_index` (:54) device helper square index; `basalt::kernels::fragment_index` (:57) a 16 x 16 matrix in TF32 MMA A-fragment order: lane (row % 8, col % 8 / 2) holds, per 8 columns, (row, even col), (row + 8, even col), (row, odd col), (row + 8, odd col) as one 16-byte…; `basalt::kernels::ex2` (:62) device helper ex2 calls exp2f; `basalt::kernels::pack_bf16x2` (:63) device helper pack bf16x2 calls basalt::gpu::f32x2_to_bf16x2_bits; `basalt::kernels::ldsm_x2` (:66) device helper ldsm x2 calls basalt::gpu::ldmatrix_x2; `basalt::kernels::ldsm_x4` (:69) device helper ldsm x4 calls basalt::gpu::ldmatrix_x4; `basalt::kernels::ldsm_x4_t` (:72) device helper ldsm x4 t calls basalt::gpu::ldmatrix_x4_trans.
- `basalt::kernels::mma_bf16` (:75–78) — device helper mma bf16 calls basalt::gpu::mma_m16n8k16_f32_bf16
- `basalt::kernels::mma_tf32` (:79–82) — device helper mma tf32 calls basalt::gpu::mma_m16n8k8_f32_tf32
- Trivial group: `basalt::kernels::cp16` (:83) device helper cp16 calls basalt::gpu::cp_sync_masked_16; `basalt::kernels::smem_addr` (:87) device helper smem addr calls __cvta_generic_to_shared.
- `basalt::kernels::ex2` (:88–92) — device helper ex2 calls asm
- `basalt::kernels::pack_bf16x2` (:93–97) — device helper pack bf16x2 calls __float_as_uint, asm
- `basalt::kernels::ldsm_x2` (:98–100) — device helper ldsm x2 calls smem_addr, volatile
- `basalt::kernels::ldsm_x4` (:101–104) — device helper ldsm x4 calls smem_addr, volatile
- `basalt::kernels::ldsm_x4_t` (:105–108) — device helper ldsm x4 t calls smem_addr, volatile
- `basalt::kernels::mma_bf16` (:109–115) — device helper mma bf16 calls volatile
- `basalt::kernels::mma_tf32` (:116–122) — device helper mma tf32 calls volatile
- Trivial group: `basalt::kernels::cp16` (:123) device helper cp16 calls smem_addr, volatile; `basalt::kernels::ld1` (:128) FP32 or BF16 activations (a dense prompt chunk passes BF16 rows, a caller on the FP32 path FP32); `basalt::kernels::ld1` (:129) device helper ld1 calls __bfloat162float; `basalt::kernels::round_as` (:133) The 4-tap causal conv + SiLU of one channel at token t from its inputs t-3 .. t (the history before the call's first token), rounded as the activations are stored: the conv runs inside…; `basalt::kernels::round_as` (:134) device helper round as calls __bfloat162float, __float2bfloat16_rn.
- `basalt::kernels::conv_silu` (:135–139) — device helper conv silu calls __expf, __fmaf_rn, __fmul_rn, round_as
- `basalt::kernels::gdn_prepare_kernel` (:154–349) — Block (chunk, key head): a thread per q/k channel of the head for the conv and norm. The q/k conv, norm and Gram products once per key head, then the control of each of its value heads… — [LDS, barrier, gfx]
- `basalt::kernels::value_index` (:386–390) — a warp's float2 reads of 8 rows x its 8 columns spread over the banks
- Trivial group: `basalt::kernels::mbar_init` (:393) device helper mbar init; `basalt::kernels::mbar_wait` (:394) device helper mbar wait; `basalt::kernels::mbar_arrive` (:395) device helper mbar arrive; `basalt::kernels::mbar_arrive_cp_async` (:396) device helper mbar arrive cp async calls basalt::gpu::mbar_arrive; `basalt::kernels::movmatrix_t` (:397) device helper movmatrix t calls basalt::gpu::movmatrix_m8n8_trans_b16; `basalt::kernels::mbar_init` (:401) device helper mbar init [barrier] calls smem_addr, volatile.
- `basalt::kernels::mbar_wait` (:404–413) — device helper mbar wait [barrier] calls smem_addr, volatile
- Trivial group: `basalt::kernels::mbar_arrive` (:414) device helper mbar arrive [barrier] calls smem_addr, volatile; `basalt::kernels::mbar_arrive_cp_async` (:417) device helper mbar arrive cp async [barrier] calls smem_addr, volatile.
- `basalt::kernels::movmatrix_t` (:420–424) — device helper movmatrix t calls asm
- `basalt::kernels::transpose_fp32` (:428–433) — The 8 x 8 transpose of an accumulator pair, FP32 kept: the two 16-bit halves move separately. Lane (g, t) holding X[g][2t], X[g][2t+1] gets X[2t][g] (lo) and X[2t+1][g] (hi).
- Trivial group: `basalt::kernels::load_bf16_a` (:435) device helper load bf16 a calls ldsm_x4, vector_index; `basalt::kernels::load_bf16_at` (:438) device helper load bf16 at calls ldsm_x4_t, vector_index.
- `basalt::kernels::matrix_x` (:444–451) — acc += M[16 x 16] x X[16 x 8], X in accumulator layout (lane (g, t): rows g and g + 8, columns 2t and 2t + 1), M in TF32 A-fragment order (fragment_index). The B operand is X transposed…
- `basalt::kernels::produce` (:454–481) — The producer only copies: the q/k and control packets and the stripe's raw value rows (zero past T).
- Trivial group: `basalt::kernels::ld2` (:483) device helper ld2 calls reinterpret_cast; `basalt::kernels::ld2` (:484) device helper ld2 calls __bfloat1622float2, reinterpret_cast.
- `basalt::kernels::consume` (:489–583) — The consumers convolve their own values: lane (g, t) the rows g and g + 8 of its columns 2t, 2t + 1, from the rows g - 3 .. g and g + 5 .. g + 8; the rows before the chunk are the…
- `basalt::kernels::consume_gfx12` (:586–1099) — device helper consume gfx12 [LDS, gfx] calls __bfloat16_as_ushort, __builtin_amdgcn_sched_barrier, __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32, __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12, __builtin_memcpy
- `basalt::kernels::gdn_chunk_gfx12_kernel` (:1101–1123) — kernel gdn chunk gfx12 kernel [LDS, barrier, gfx] calls __syncthreads, consume_gfx12, mbar_init, produce, reinterpret_cast
- `basalt::kernels::gdn_chunk_coop_gfx12_kernel` (:1125–1888) — kernel gdn chunk coop gfx12 kernel [LDS, gfx] calls __bfloat16_as_ushort, __builtin_amdgcn_s_barrier, __builtin_amdgcn_s_barrier_signal, __builtin_amdgcn_s_barrier_wait, __builtin_amdgcn_sched_barrier
- `basalt::kernels::gdn_chunk_kernel` (:1891–1917) — kernel gdn chunk kernel [LDS, barrier, gfx] calls __syncthreads, consume, mbar_init, produce, reinterpret_cast
- `basalt::kernels::sigm` (:1919–1919) — device helper sigm calls __expf
- `basalt::kernels::gdn_out_norm_token_kernel` (:1930–2033) — kernel gdn out norm token kernel [LDS, barrier, gfx] calls __bfloat162float, __builtin_amdgcn_permlanex16, __builtin_amdgcn_update_dpp, __float2bfloat16_rn, __float2half_rn
- `basalt::kernels::gdn_gates_kernel` (:2036–2046) — gates and conv
- `basalt::kernels::gdn_conv_hist_kernel` (:2048–2059) — the history after the chunk: its last three inputs (the older history where the chunk is shorter than 3)
- `basalt::kernels::check` (:2061–2067) — check [API] calls basalt::log::error, cudaGetErrorString, cudaGetLastError, std::abort
- `basalt::kernels::pick_stripe` (:2077–2105) — pick stripe [API, gfx] calls cudaDeviceGetAttribute, cudaGetDevice
- `basalt::kernels::launch_chunk` (:2108–2159) — the shared-memory opt-in is per device (a layer split runs this on several, from different threads) — [launch, API, gfx]
- `basalt::kernels::gdn_prompt_supported` (:2163–2165) — gdn prompt supported
- `basalt::kernels::gates_impl` (:2167–2170) — gates impl [launch] calls check
- `basalt::kernels::gdn_gates` (:2171–2174) — gdn gates calls gates_impl
- `basalt::kernels::gdn_work_bytes` (:2176–2179) — gdn work bytes
- `basalt::kernels::recurrence_impl` (:2182–2227) — recurrence impl [launch, API] calls basalt::log::error, check, conv_channels, cudaDeviceGetAttribute, cudaGetDevice
- `basalt::kernels::gdn_recurrence` (:2231–2241) — gdn recurrence calls recurrence_impl, static_cast
- `basalt::kernels::gdn_recurrence_bf16` (:2242–2254) — gdn recurrence bf16 calls recurrence_impl, reinterpret_cast, static_cast
- `basalt::kernels::gdn_prompt_warm` (:2256–2260) — gdn prompt warm [API] calls cudaFuncGetAttributes, cudaGetLastError

### `src/kernels/cuda/gdn_window.cu` — 35 functions, 1221 lines

- ⚠ F08 `src/kernels/cuda/gdn_window.cu:1119` — unchecked FuncSetAttribute, flag set anyway
- ⚠ F20 `src/kernels/cuda/gdn_window.cu:253` — reads before pdl_wait
- ⚠ F27 `src/kernels/cuda/gdn_window.cu:1044` — static scratch realloc frees possibly in-use buffer

- `basalt::kernels::div_approx_ftz` (:47–55) — device helper div approx ftz [gfx] calls asm
- `basalt::kernels::q8_1_quant_fm` (:58–62) — q8_1_quant with native_mmvq.cu's division
- `basalt::kernels::conv_silu` (:66–77) — conv1d over [hist(3) \| x_0 .. x_t] of one channel (xv[t] = its raw projection of token t), then SiLU: gdn_conv_l2_multi_kernel's expression
- `basalt::kernels::conv_silu_tree` (:79–90) — device helper conv silu tree calls __expf
- `basalt::kernels::stamp` (:93–102) — per-phase %globaltimer of each block's thread 0 (a bench hook; null in the engine) — [gfx]
- `basalt::kernels::rec_rows` (:105–105) — the rows a kernel of MAXT rows keeps in shared memory: 8 up to 8 rows (one layout for every narrow window), else MAXT
- `basalt::kernels::ab_pair` (:140–171) — alpha and beta of `head` for token t: gdn_ab_multi_unrolled_kernel's two sums, one warp, side by side over one read of the token's activations (80 per lane). The rows' weights are in… — [gfx]
- `basalt::kernels::head_map` (:178–188) — device helper head map
- `basalt::kernels::norm_q8` (:192–210) — The gated RMS norm of one lane's value (ss: the head's sum of squares) and the q8_1 of its 32-value block; head and nvl are the card's (packed) value head and value-head count.
- `basalt::kernels::sq32` (:213–217) — sum of squares over the warp's 32 values, the recurrence's butterfly
- `basalt::kernels::rec_sync` (:220–228) — The block's barrier. SUB: only threads [0, S) of a larger block run the head (named barrier 1). — [barrier, gfx]
- `basalt::kernels::__cluster_dims__` (:666–671) — kernel   cluster dims [LDS] calls cg::this_cluster, rec_block, rec_rows
- `basalt::kernels::__cluster_dims__` (:672–678) — kernel   cluster dims [LDS] calls cg::this_cluster, rec_block, reinterpret_cast
- `basalt::kernels::rec_split_kernel` (:681–685) — kernel rec split kernel [LDS] calls rec_block, rec_rows
- `basalt::kernels::seg_args` (:688–710) — A segment's arguments: its state, its window rows and, with `dst`, its own sequence's rows
- `basalt::kernels::__cluster_dims__` (:715–724) — kernel   cluster dims [LDS] calls cg::this_cluster, rec_block, rec_rows, seg_args
- `basalt::kernels::cp_async4` (:728–734) — a 4-byte cp.async into shared memory (the segment kernels gather their rows with these, all in flight together) — [gfx]
- `basalt::kernels::cp_async_wait` (:735–740) — device helper cp async wait [gfx] calls volatile
- `basalt::kernels::seg_conv_kernel` (:752–838) — kernel seg conv kernel [LDS, barrier] calls __expf, __shfl_xor_sync, __syncthreads, conv, cp_async4
- `basalt::kernels::gates_kernel` (:969–984) — alpha and beta of every (row, value head) of a window, ab_pair's sums: a block a head, a warp a row — [LDS, barrier]
- `basalt::kernels::rec_norm_kernel` (:987–1004) — one warp per (token, value head): the head's four 32-value sums of squares in rank order, then norm_q8 per rank — [launch]
- `basalt::kernels::mapped_heads` (:1010–1014) — the launch's value heads under the head map; -1 when the map is out of range
- `basalt::kernels::dec_gdn_rec_supported` (:1016–1016) — dec gdn rec supported
- `basalt::kernels::by_rows` (:1019–1023) — the kernel for a block width: NJ = n_embd / 256
- `basalt::kernels::by_width` (:1024–1029) — by width calls by_rows
- `basalt::kernels::rec_split_tree32_kernel` (:1037–1042) — kernel rec split tree32 kernel [LDS] calls rec_block, reinterpret_cast
- `basalt::kernels::gdn_rec_scratch_o` (:1044–1058) — gdn rec scratch o [API, alloc] calls basalt::log::error, cudaFree, cudaMalloc, std::exit
- `basalt::kernels::gdn_rec_scratch_gates` (:1060–1074) — gdn rec scratch gates [API, alloc] calls basalt::log::error, cudaFree, cudaMalloc, std::exit
- `basalt::kernels::dec_gdn_rec_prepare` (:1077–1087) — dec gdn rec prepare calls gdn_rec_scratch_gates, gdn_rec_scratch_o
- `basalt::kernels::dec_gdn_rec` (:1088–1139) — dec gdn rec [launch, API] calls basalt::log::error, block, by_width, cudaFuncSetAttribute, cudaGetErrorString
- `basalt::kernels::dec_gdn_rec_seg` (:1141–1161) — dec gdn rec seg [launch, API] calls basalt::log::error, block, by_width, cudaGetErrorString, cudaGetLastError
- `basalt::kernels::dec_gdn_gates` (:1163–1175) — dec gdn gates [launch, API] calls basalt::log::error, cudaGetErrorString, cudaGetLastError, dec_gdn_rec_supported, dim3
- `basalt::kernels::dec_gdn_rec_seg_split` (:1177–1198) — dec gdn rec seg split [launch, API] calls basalt::log::error, cudaGetErrorString, cudaGetLastError, dec_gdn_rec_norm, dec_gdn_rec_supported
- `basalt::kernels::dec_gdn_rec_split` (:1200–1211) — dec gdn rec split [launch, API] calls basalt::log::error, block, by_width, cudaGetErrorString, cudaGetLastError
- `basalt::kernels::dec_gdn_rec_norm` (:1213–1218) — dec gdn rec norm [launch, API] calls basalt::log::error, cudaGetErrorString, cudaGetLastError, dim3, launch_pdl

### `src/kernels/cuda/gqa_attn.cu` — 95 functions, 2452 lines

- ⚠ F11 `src/kernels/cuda/gqa_attn.cu:2038` — dim3(T, n_head) grid
- ⚠ F30 `src/kernels/cuda/gqa_attn.cu:2011` — unchecked device attribute queries

- `basalt::kernels::check` (:32–35) — check [API] calls basalt::log::error, cudaGetErrorString, cudaGetLastError, std::exit
- `basalt::kernels::warp_sum` (:37–41) — device helper warp sum calls __shfl_xor_sync
- `basalt::kernels::row_vis` (:55–59) — device helper row vis
- `basalt::kernels::row_pos0` (:60–60) — device helper row pos0
- `basalt::kernels::kv_far` (:62–66) — A split cache (KvFar): true when cell c lives in the far buffers, `c` then its row there
- `basalt::kernels::seg_of` (:89–93) — device helper seg of
- Trivial group: `basalt::kernels::seg_n` (:94) device helper seg n; `basalt::kernels::seg_n` (:95) device helper seg n; `basalt::kernels::seg_row0` (:96) device helper seg row0; `basalt::kernels::seg_row0` (:97) device helper seg row0; `basalt::kernels::seg_tile0` (:98) device helper seg tile0; `basalt::kernels::seg_tile0` (:99) device helper seg tile0; `basalt::kernels::seg_range` (:100) device helper seg range.
- `basalt::kernels::seg_range` (:101–107) — device helper seg range
- Trivial group: `basalt::kernels::seg_kc` (:108) device helper seg kc; `basalt::kernels::seg_kc` (:109) device helper seg kc; `basalt::kernels::seg_vc` (:110) device helper seg vc; `basalt::kernels::seg_vc` (:111) device helper seg vc; `basalt::kernels::seg_q8` (:112) device helper seg q8; `basalt::kernels::seg_q8` (:113) device helper seg q8; `basalt::kernels::seg_far` (:114) device helper seg far; `basalt::kernels::seg_far` (:115) device helper seg far; `basalt::kernels::row_hi` (:116) device helper row hi calls row_pos0; `basalt::kernels::row_lo` (:119) device helper row lo calls max, row_pos0.
- `basalt::kernels::row_base_from` (:124–127) — Chunk base a launch's splits start from: the host-baked base, or - for a captured sliding window (`pos_dev`) - row 0's window start derived on the device, matching the direct launch's…
- `basalt::kernels::decode_splits` (:164–164) — the splits a row's chunks go to: from the capacity's chunks alone
- `basalt::kernels::shfl_lds_w32` (:168–174) — device helper shfl lds w32 calls __shfl, address_space, reinterpret_cast, static_cast
- `basalt::kernels::ldsm_x2` (:175–180) — device helper ldsm x2 calls __lane_id, shfl_lds_w32, static_cast
- `basalt::kernels::ldsm_x4` (:181–188) — device helper ldsm x4 calls __lane_id, shfl_lds_w32, static_cast
- `basalt::kernels::ldsm_x4_t` (:189–204) — device helper ldsm x4 t calls __lane_id, shfl_lds_w32, static_cast, uint32_t
- `basalt::kernels::mma16816` (:205–208) — device helper mma16816 calls basalt::gpu::mma_m16n8k16_f32_f16
- `basalt::kernels::mma161616` (:209–213) — device helper mma161616 calls basalt::gpu::mma_m16n16k16_f32_f16
- `basalt::kernels::mma16816_h` (:214–217) — device helper mma16816 h calls basalt::gpu::mma_m16n8k16_f16_f16
- `basalt::kernels::mma16832_s8` (:218–221) — device helper mma16832 s8 calls basalt::gpu::mma_m16n8k32_s32_s8
- `basalt::kernels::ldsm_x2_t` (:222–231) — device helper ldsm x2 t calls __lane_id, shfl_lds_w32, static_cast, uint32_t
- Trivial group: `basalt::kernels::smem_u32` (:233) device helper smem u32 calls __cvta_generic_to_shared; `basalt::kernels::ldsm_x2` (:234) device helper ldsm x2 calls smem_u32, volatile.
- `basalt::kernels::ldsm_x4` (:237–240) — device helper ldsm x4 calls smem_u32, volatile
- `basalt::kernels::ldsm_x4_t` (:241–244) — device helper ldsm x4 t calls smem_u32, volatile
- `basalt::kernels::mma16816` (:245–251) — device helper mma16816 calls volatile
- `basalt::kernels::mma16816_h` (:252–257) — device helper mma16816 h calls volatile
- `basalt::kernels::mma16832_s8` (:258–264) — device helper mma16832 s8 calls volatile
- `basalt::kernels::ldsm_x2_t` (:266–268) — device helper ldsm x2 t calls smem_u32, volatile
- `basalt::kernels::decode_mma_dyn_smem` (:286–290) — decode mma dyn smem calls constexpr
- `basalt::kernels::decode_smem_col` (:292–296) — device helper decode smem col calls constexpr
- `basalt::kernels::launch_segs` (:912–956) — so two blocks fit per SM and wider decode windows share one KV pass. `wide` (a drafter's call, whose rows need not match gqa_window_attn's bits): a split takes four chunks at least and a… — [launch]
- `basalt::kernels::launch_window` (:958–970) — launch window calls launch_segs
- `basalt::kernels::mma16832_u8s8` (:973–976) — device helper mma16832 u8s8 calls basalt::gpu::mma_m16n8k32_s32_u8_s8
- `basalt::kernels::pack_h2` (:977–980) — device helper pack h2 calls __floats2half2_rn, reinterpret_cast
- Trivial group: `basalt::kernels::cp16` (:981) device helper cp16 calls basalt::gpu::cp_sync_masked_16; `basalt::kernels::cp8` (:984) device helper cp8 calls basalt::gpu::cp_sync_masked_8; `basalt::kernels::h2f` (:987) device helper h2f calls __half2float, __ushort_as_half; `basalt::kernels::ex2` (:988) device helper ex2 calls exp2f.
- `basalt::kernels::mma16832_u8s8` (:990–995) — device helper mma16832 u8s8 calls volatile
- `basalt::kernels::pack_h2` (:996–999) — device helper pack h2 calls __floats2half2_rn, reinterpret_cast
- Trivial group: `basalt::kernels::cp16` (:1000) device helper cp16 calls smem_u32, volatile; `basalt::kernels::cp8` (:1003) device helper cp8 calls smem_u32, volatile; `basalt::kernels::h2f` (:1006) device helper h2f calls __half2float, __ushort_as_half.
- `basalt::kernels::ex2` (:1007–1011) — device helper ex2 calls asm
- `basalt::kernels::warp_max` (:1013–1017) — device helper warp max calls __shfl_xor_sync, fmaxf
- `basalt::kernels::quad_max` (:1018–1021) — device helper quad max calls __shfl_xor_sync, fmaxf
- `basalt::kernels::quad_sum` (:1022–1025) — device helper quad sum calls __shfl_xor_sync
- `basalt::kernels::prompt_f16_kernel` (:1045–1187) — kernel prompt f16 kernel [LDS, barrier, gfx] calls __floats2half2_rn, __half22float2, __syncthreads, cp16, exp2f
- Trivial group: `basalt::kernels::i8_smem` (:1214) i8 smem; `basalt::kernels::io_ld` (:1217) IO: the queries and the output rows in FP32 or BF16 (the prompt chunk's); `basalt::kernels::io_ld` (:1218) device helper io ld calls __bfloat162float; `basalt::kernels::io_st4` (:1219) device helper io st4 calls reinterpret_cast.
- `basalt::kernels::io_st4` (:1220–1223) — device helper io st4 calls __floats2bfloat162_rn, make_uint2, reinterpret_cast
- Trivial group: `basalt::kernels::io_st1` (:1224) device helper io st1; `basalt::kernels::io_st1` (:1225) device helper io st1 calls __float2bfloat16_rn; `basalt::kernels::io_st2` (:1226) device helper io st2 calls reinterpret_cast.
- `basalt::kernels::io_st2` (:1227–1230) — device helper io st2 calls __floats2bfloat162_rn, reinterpret_cast
- `basalt::kernels::prompt_k8v5_kernel` (:1232–1409) — kernel prompt k8v5 kernel [LDS, barrier] calls __floats2half2_rn, __half22float2, __high2float, __low2float, __syncthreads
- `basalt::kernels::prompt_i8_merge_kernel` (:1985–2006) — Block (row, query head), one thread per dim: the splits' rows weighted by sum_s 2^((m_s - M) scale).
- `basalt::kernels::opt_in_device` (:2009–2017) — the current device, for a per-device shared-memory opt-in — [API]
- `basalt::kernels::launch_prompt_k8v5` (:2042–2058) — launch prompt k8v5 [launch, API] calls basalt::log::error, check, cudaFuncSetAttribute, grid, load
- `basalt::kernels::kv8_rotate_rows_kernel` (:2062–2093) — The normalized 256-point Hadamard transform of each row: K8V5's attention output is a mix of rotated values, so it is turned once here (orthonormal, its own inverse). One warp per row, 8…
- `basalt::kernels::rotate_rows` (:2095–2103) — rotate rows [launch] calls block, check, grid, kv8_rotate_rows_kernel
- `basalt::kernels::plan_prompt_i8` (:2113–2138) — plan prompt i8 [API, gfx] calls cudaDeviceGetAttribute, cudaGetDevice, gqa_prompt_split_floats, load, std::max
- `basalt::kernels::kv4_to_int8_kernel` (:2142–2180) — A thread per 16-value NVFP4 group, four threads per int8 group of 64: the decoded values (code x scale, exact in fp32) rounded by the int8 cache's write rule. K and V alike.
- `basalt::kernels::kv4_to_int8` (:2184–2189) — kv4 to int8 [launch] calls check, kv4_to_int8_kernel
- `basalt::kernels::gqa_decode_scratch_floats` (:2191–2194) — gqa decode scratch floats calls decode_splits
- `basalt::kernels::gqa_decode_attn` (:2196–2212) — gqa decode attn calls basalt::log::error, launch_window, std::exit
- `basalt::kernels::gqa_decode_attn_segs` (:2214–2240) — gqa decode attn segs calls basalt::log::error, launch_segs, std::exit
- `basalt::kernels::gqa_decode_segs_dev_ntl` (:2242–2255) — gqa decode segs dev ntl calls decode_mma_dyn_smem, decode_splits, ensure_decode_dyn_smem
- `basalt::kernels::gqa_decode_attn_segs_dev` (:2257–2298) — gqa decode attn segs dev [launch] calls basalt::log::error, check, decode_mma_dyn_smem, decode_splits, dim3
- `basalt::kernels::gqa_window_attn` (:2300–2327) — gqa window attn calls basalt::log::error, launch_window, std::exit, std::max
- `basalt::kernels::gqa_window_attn_segs` (:2329–2371) — gqa window attn segs calls basalt::log::error, launch_segs, std::exit, std::max
- `basalt::kernels::gqa_prompt_plan_device` (:2373–2373) — gqa prompt plan device calls store
- `basalt::kernels::gqa_warmup` (:2375–2383) — gqa warmup calls decode_mma_dyn_smem, ensure_decode_dyn_smem
- `basalt::kernels::gqa_prompt_split_floats` (:2385–2387) — gqa prompt split floats
- `basalt::kernels::gqa_prompt_attn_bf16` (:2389–2408) — gqa prompt attn bf16 calls basalt::log::error, check, launch_prompt_i8, launch_prompt_k8v5, plan_prompt_i8
- `basalt::kernels::gqa_prompt_attn` (:2410–2443) — gqa prompt attn [launch, API] calls basalt::log::error, check, cudaFuncSetAttribute, grid, launch_prompt_i8
- `basalt::kernels::kv8_rotate_rows` (:2445–2447) — kv8 rotate rows calls rotate_rows
- `basalt::kernels::kv8_rotate_rows` (:2448–2450) — kv8 rotate rows calls reinterpret_cast, rotate_rows

### `src/kernels/cuda/gu2.cuh` — 32 functions, 527 lines

- `gu2::ldw` (:17–17) — device helper ldw calls __ldg
- `gu2::int_at` (:20–23) — the 32-bit value at the 2-byte aligned p
- `gu2::int2_at` (:25–31) — the two 32-bit values at the 2-byte aligned p
- `gu2::prmt_sign` (:34–47) — each byte's top bit over the whole byte (__byte_perm takes 3-bit selectors only) — [gfx]
- `gu2::masks` (:49–52) — sign byte s (bit j: value j negative): byte j of m0 all ones for bits 0..3, of m1 for bits 4..7
- Trivial group: `gu2::kmasks` (:54) 7 sign bits and their parity as the eighth (ksigns); `gu2::neg` (:58) the bytes of g negated where m is all ones; grid bytes are nonzero, so no byte carries into the next.
- `gu2::dp8` (:60–65) — device helper dp8 calls get_int_b4, ggml_cuda_dp4a
- `gu2::dp8_ls2` (:66–73) — device helper dp8 ls2 calls get_int_b4, ggml_cuda_dp4a
- `gu2::load` (:82–98) — device helper load calls __half2float, __ldg, int_at
- `gu2::apply` (:100–110) — Split<19>::apply's d1q * ds * (sumi + delta * sumy): the two products, then the sum as one fused add
- `gu2::load` (:116–133) — device helper load calls __half2float, int2_at, kmasks, neg
- `gu2::apply` (:134–138) — device helper apply calls __low2float, dp8
- `gu2::load` (:144–165) — device helper load calls __half2float, int2_at, kmasks, neg
- `gu2::apply` (:166–170) — device helper apply calls __low2float, dp8_ls2
- `gu2::load` (:176–195) — device helper load calls __half2float, int_at, masks, neg
- `gu2::apply` (:196–200) — device helper apply calls __low2float, dp8_ls2
- `gu2::load` (:206–227) — device helper load calls __half2float, int2_at, int_at, kmasks, neg
- `gu2::apply` (:228–233) — device helper apply calls __low2float, dp8
- `gu2::load` (:239–259) — device helper load calls __half2float, int2_at, int_at, masks, neg
- `gu2::apply` (:260–264) — device helper apply calls __low2float, dp8
- `gu2::load` (:271–271) — device helper load
- `gu2::apply` (:272–282) — device helper apply calls __low2float, get_int_b4, ggml_cuda_dp4a
- `gu2::load` (:288–288) — device helper load
- `gu2::apply` (:289–298) — device helper apply calls __low2float, get_int_b4, ggml_cuda_dp4a
- `gu2::stage_grid` (:301–312) — device helper stage grid [barrier] calls __syncthreads, constexpr, stage_iq_grid
- `gu2::table_grid` (:316–324) — a format's grid as stage_grid lays it out, read from the device table instead: a mixed layer's up rows, whose grid the block does not stage (the same words, so the same bits)
- `gu2::rows2` (:328–382) — rows r0, r0 + 1 (gate or up rows r of `dst`; row A at rowA, row B row_bytes after it) for the n <= NC entries from e: entry e + c's activation is xq + ent_tok[e + c] * KC (KC calls a…
- Trivial group: `gu2_usable` (:465) whether native_gu2_kernel<.., KC> takes L's gate/up rows: KC calls a row (32 KC values), an even n_ff, 4-byte aligned rows; `pdl_trigger` (:478) The SwiGLU pass and the down kernel launched as programmatic dependents (gate/up -> SwiGLU -> down), each grid letting the next one launch as soon as all its blocks have started: a down… — [launch].
- `prefetch_l2` (:480–486) — device helper prefetch l2 [gfx] calls volatile
- `swiglu_q8_1_entries_pdl_kernel` (:489–503) — swiglu_q8_1_entries_kernel's body after the wait

### `src/kernels/cuda/head_topk.cu` — 33 functions, 698 lines

- ⚠ F08 `src/kernels/cuda/head_topk.cu:644` — unchecked FuncSetAttribute

- Trivial group: `basalt::kernels::head_topk::swizzle_xor_64` (:38) device helper swizzle xor 64; `basalt::kernels::head_topk::cp_async_ca` (:40) device helper cp async ca calls basalt::gpu::cp_sync_masked_16; `basalt::kernels::head_topk::cp_async_cg` (:43) device helper cp async cg calls basalt::gpu::cp_sync_16; `basalt::kernels::head_topk::cp_commit` (:46) device helper cp commit; `basalt::kernels::head_topk::cp_wait_all` (:47) device helper cp wait all; `basalt::kernels::head_topk::ldmatrix_x4` (:48) device helper ldmatrix x4; `basalt::kernels::head_topk::ldmatrix_x2` (:51) device helper ldmatrix x2.
- `basalt::kernels::head_topk::mma_bf16` (:54–57) — device helper mma bf16 calls basalt::gpu::mma_m16n8k16_f32_bf16
- Trivial group: `basalt::kernels::head_topk::smem_addr` (:59) device helper smem addr calls __cvta_generic_to_shared; `basalt::kernels::head_topk::cp_async_ca` (:60) device helper cp async ca calls smem_addr, volatile; `basalt::kernels::head_topk::cp_async_cg` (:63) device helper cp async cg calls smem_addr, volatile; `basalt::kernels::head_topk::cp_commit` (:66) device helper cp commit calls volatile; `basalt::kernels::head_topk::cp_wait_all` (:67) device helper cp wait all calls volatile.
- `basalt::kernels::head_topk::ldmatrix_x4` (:68–72) — device helper ldmatrix x4 calls smem_addr, volatile
- `basalt::kernels::head_topk::ldmatrix_x2` (:73–75) — device helper ldmatrix x2 calls smem_addr, volatile
- `basalt::kernels::head_topk::mma_bf16` (:76–82) — device helper mma bf16 calls volatile
- `basalt::kernels::head_topk::operator` (:87–87) — device helper operator
- `basalt::kernels::head_topk::ordered_score_bits` (:89–93) — device helper ordered score bits calls __float_as_uint
- `basalt::kernels::head_topk::order_key` (:94–96) — device helper order key calls ordered_score_bits
- `basalt::kernels::head_topk::score_of` (:97–100) — device helper score of calls __uint_as_float
- `basalt::kernels::head_topk::id_of` (:101–101) — device helper id of
- `basalt::kernels::head_topk::i8x2_to_bf16x2` (:104–107) — two int8 codes as a BF16 pair (exact)
- `basalt::kernels::head_topk::row` (:111–114) — device helper row
- `basalt::kernels::head_topk::head_row` (:118–118) — a list's entry is the head row of its position (a negative one: no row); without a list the position is the row
- `basalt::kernels::head_topk::topk_mma_kernel` (:146–327) — kernel topk mma kernel [LDS, barrier] calls Sort, WarpSort, __syncthreads, constexpr, cp_async_ca
- `basalt::kernels::head_topk::reduce_kernel` (:331–354) — kernel reduce kernel [LDS] calls MergeSort, Sort, pdl_wait
- `basalt::kernels::head_topk::final_merge_kernel` (:356–379) — kernel final merge kernel [LDS] calls MergeSort, Sort, __int_as_float, id_of, pdl_wait
- `basalt::kernels::head_topk::launch_sliced` (:615–621) — launch sliced [launch] calls dim3, launch_pdl, reinterpret_cast
- `basalt::kernels::head_topk::sliced` (:628–628) — sliced
- `basalt::kernels::head_topk::groups_for` (:629–636) — groups for calls sliced
- `basalt::kernels::head_topk::launch_mma` (:638–651) — launch mma [launch, API] calls cudaFuncSetAttribute, grid, reinterpret_cast, topk_mma_kernel
- `basalt::kernels::head_topk::scratch_bytes` (:655–659) — scratch bytes calls groups_for
- `basalt::kernels::head_topk::run` (:661–696) — run [launch] calls dim3, groups_for, launch_mma, launch_pdl, launch_sliced

### `src/kernels/cuda/iq_kernels.cu` — 200 functions, 4158 lines

- ⚠ F02 `src/kernels/cuda/iq_kernels.cu:3584` — unguarded device index into [64] arrays

- `basalt::kernels::check` (:40–43) — check [API] calls basalt::log::error, cudaGetErrorString, cudaGetLastError, std::exit
- `basalt::kernels::get_int_b2` (:46–51) — llama.cpp helpers (vecdotq.cuh)
- `basalt::kernels::get_int_b4` (:52–52) — device helper get int b4
- `basalt::kernels::get_int_b1` (:54–61) — A word from bytes: MXFP4's blocks are 17 bytes, so its qs is not word-aligned
- `basalt::kernels::unpack_ksigns` (:62–66) — device helper unpack ksigns calls __popc
- `basalt::kernels::get_int_from_table_16` (:67–94) — device helper get int from table 16 [gfx] calls __builtin_amdgcn_perm, __byte_perm, make_int2
- `basalt::kernels::vec_dot_q2_0_q8_1` (:98–119) — the dot products (vecdotq.cuh)
- `basalt::kernels::vec_dot_iq2_xxs_q8_1` (:121–144) — device helper vec dot iq2 xxs q8 1 calls __half2float, __low2float, __vcmpne4, __vsub4, get_int_b2
- `basalt::kernels::vec_dot_iq2_xs_q8_1` (:146–175) — device helper vec dot iq2 xs q8 1 calls __half2float, __low2float, __vcmpne4, __vsub4, get_int_b2
- `basalt::kernels::vec_dot_iq2_s_q8_1` (:177–207) — device helper vec dot iq2 s q8 1 calls __half2float, __low2float, __vcmpne4, __vsub4, get_int_b2
- `basalt::kernels::vec_dot_iq3_xxs_q8_1` (:209–232) — device helper vec dot iq3 xxs q8 1 calls __half2float, __low2float, __vcmpne4, __vsub4, get_int_b2
- `basalt::kernels::vec_dot_iq3_s_q8_1` (:234–258) — device helper vec dot iq3 s q8 1 calls __half2float, __low2float, __vcmpne4, __vsub4, get_int_b2
- `basalt::kernels::vec_dot_iq1_m_q8_1` (:260–290) — device helper vec dot iq1 m q8 1 calls __half2float, __low2float, get_int_b4, ggml_cuda_dp4a, packed_byte
- `basalt::kernels::vec_dot_iq1_s_q8_1` (:294–316) — IQ1_S: 32 values per call (one q8_1 block), one 3-bit scale and one grid shift per 32. The shift term uses the activation's integer sum (as IQ1_M above), so it is exact.
- `basalt::kernels::vec_dot_iq4_nl_q8_1` (:318–332) — device helper vec dot iq4 nl q8 1 calls __half2float, __low2float, get_int_b2, get_int_from_table_16, ggml_cuda_dp4a
- `basalt::kernels::vec_dot_mxfp4_q8_1` (:337–351) — MXFP4: 32 values with one E8M0 scale, one call per block (llama.cpp's vec_dot_mxfp4_q8_1, VDR 2). Byte j of qs holds value j (low nibble) and value j + 16 (high nibble) like IQ4_NL, but…
- `basalt::kernels::vec_dot_iq4_xs_q8_1` (:356–373) — IQ4_XS: 256 values as 8 sub-blocks of 32 (6-bit scale each); one call covers one sub-block (iqs = 4 * sub-block), and `bq8_1` is the super-block's first q8_1 block, so the call's…
- `basalt::kernels::vec_dot_q4_K_q8_1_impl_vmmq` (:380–396) — device helper vec dot q4 K q8 1 impl vmmq calls __half22float2, ggml_cuda_dp4a, packed_byte
- `basalt::kernels::vec_dot_q5_K_q8_1_impl_vmmq` (:397–418) — device helper vec dot q5 K q8 1 impl vmmq calls __half22float2, ggml_cuda_dp4a, packed_byte
- `basalt::kernels::k_scale_min` (:420–430) — the 6-bit scales and mins of the 32-value group pair bq8_offset / 2, branchless (llama.cpp; shared by Q4_K, Q5_K)
- `basalt::kernels::vec_dot_q4_K_q8_1` (:431–453) — device helper vec dot q4 K q8 1 calls __low2float, k_scale_min, pack_scale_min, vec_dot_q4_K_q8_1_impl_vmmq
- `basalt::kernels::vec_dot_q5_K_q8_1` (:454–480) — device helper vec dot q5 K q8 1 calls __low2float, k_scale_min, pack_scale_min, vec_dot_q5_K_q8_1_impl_vmmq
- `basalt::kernels::vec_dot_q5_0_q8_1` (:489–516) — expert. Result: sumi * (d5 * d8) + sumu * (m5 * d8). Q5_0: llama.cpp's integer chain (vecdotq.cuh vec_dot_q5_0_q8_1_impl) -- symmetric (one delta, no learned min). The constant -16…
- `basalt::kernels::vec_dot_q5_1_q8_1` (:517–543) — device helper vec dot q5 1 q8 1 calls __fmaf_rn, __fmul_rn, __half22float2, __low2float, get_int_b4
- `basalt::kernels::vec_dot_q8_0_q8_1` (:544–553) — device helper vec dot q8 0 q8 1 calls __half2float, __low2float, get_int_b2, get_int_b4, ggml_cuda_dp4a
- `basalt::kernels::q2_K_dot` (:559–574) — Q2_K / Q3_K (vecdotq.cuh's vec_dot_q2_K_q8_1 / vec_dot_q3_K_q8_1, VDR 1). The arithmetic after the weight loads is one function each, shared with Split<10> / Split<11>, so both run the…
- `basalt::kernels::q2_K_scales` (:575–579) — device helper q2 K scales
- `basalt::kernels::q3_K_dot` (:581–592) — Q3_K: sc[i] is group i's signed 6-bit scale
- `basalt::kernels::q3_K_scales` (:593–606) — device helper q3 K scales
- `basalt::kernels::kq23_act` (:608–616) — the activation words and scales of the four q8_1 blocks a Q2_K / Q3_K call meets
- `basalt::kernels::vec_dot_q2_K_q8_1` (:617–627) — device helper vec dot q2 K q8 1 calls get_int_b4, kq23_act, q2_K_dot, q2_K_scales
- `basalt::kernels::vec_dot_q3_K_q8_1` (:628–640) — device helper vec dot q3 K q8 1 calls __half2float, get_int_b2, kq23_act, q3_K_dot, q3_K_scales
- `basalt::kernels::nvfp4_scale_dev` (:644–649) — NVFP4's UE4M3 sub-block scale as ggml decodes it (half the value, kvalues_fp4 being doubled; 0 and 0x7F as 0, bit 7 ignored), built from its bits: exact, and the same float as the CPU…
- `basalt::kernels::vec_dot_nvfp4_q8_1` (:654–667) — NVFP4: one call per 16-value sub-block (iqs 0..3). Sub-block s meets q8_1 block s/2, half s&1; its byte j holds value j (low nibble) and value j + 8 (high nibble), so the low nibbles of…
- `basalt::kernels::ue8m0_scale_dev` (:669–672) — device helper ue8m0 scale dev calls __uint_as_float
- `basalt::kernels::vec_dot_mxfp8_q8_1` (:675–701) — MXFP8: 16 quarters of 8 E4M3 codes per 128-value block (iqs in 0..15: sub-block iqs>>2, quarter iqs&3).
- `basalt::kernels::vec_dot_q6_K_q8_1` (:704–725) — Q6_K (vecdotq.cuh's vec_dot_q6_K_q8_1, VDR 1)
- Trivial group: `basalt::kernels::dot` (:731) ---------------------------------------------------------------- the formats qk = values per block, ipb = dot calls per block (qi / vdr), step = the iqs stride between calls.; `basalt::kernels::dot` (:733) device helper dot calls vec_dot_iq2_xs_q8_1; `basalt::kernels::dot` (:735) device helper dot calls vec_dot_iq3_xxs_q8_1; `basalt::kernels::dot` (:737) device helper dot calls vec_dot_iq4_nl_q8_1; `basalt::kernels::dot` (:739) device helper dot calls vec_dot_mxfp4_q8_1; `basalt::kernels::dot` (:741) device helper dot calls vec_dot_iq3_s_q8_1; `basalt::kernels::dot` (:743) device helper dot calls vec_dot_iq4_xs_q8_1; `basalt::kernels::dot` (:745) device helper dot calls vec_dot_iq2_s_q8_1; `basalt::kernels::dot` (:747) device helper dot calls vec_dot_iq1_m_q8_1; `basalt::kernels::dot` (:749) device helper dot calls vec_dot_iq1_s_q8_1; `basalt::kernels::dot` (:751) device helper dot calls vec_dot_q2_0_q8_1; `basalt::kernels::dot` (:753) device helper dot calls vec_dot_q4_K_q8_1; `basalt::kernels::dot` (:755) device helper dot calls vec_dot_q5_K_q8_1; `basalt::kernels::dot` (:757) device helper dot calls vec_dot_q2_K_q8_1; `basalt::kernels::dot` (:759) device helper dot calls vec_dot_q3_K_q8_1; `basalt::kernels::dot` (:761) device helper dot calls vec_dot_q6_K_q8_1; `basalt::kernels::dot` (:763) device helper dot calls vec_dot_q5_1_q8_1; `basalt::kernels::dot` (:765) device helper dot calls vec_dot_q5_0_q8_1; `basalt::kernels::dot` (:767) device helper dot calls vec_dot_q8_0_q8_1; `basalt::kernels::dot` (:769) device helper dot calls vec_dot_nvfp4_q8_1; `basalt::kernels::dot` (:771) device helper dot calls vec_dot_mxfp8_q8_1; `basalt::kernels::down_k` (:778) The width a down row's blocks cover: an MXFP8 down row holds whole 128-value blocks (the columns past n_ff are zero in the pack), so its activation entry is padded with zero q8_1 blocks…; `basalt::kernels::nvfp4_tail` (:779) device helper nvfp4 tail.
- `basalt::kernels::expert_out_scale` (:784–788) — The output scale of an expert's matrix m (0 gate, 1 up, 2 down): NVFP4's tail, 1 for the other formats. The decode-once kernels apply it as the per-entry ones do, one multiply of each…
- `basalt::kernels::tail_scale` (:789–795) — device helper tail scale calls constexpr
- `basalt::kernels::warp_sum` (:803–807) — device helper warp sum calls __shfl_xor_sync
- `basalt::kernels::row_dot` (:810–819) — One row against one q8_1 activation, the whole warp: call k = (block, part) is lane-strided.
- `basalt::kernels::mmvq_kernel` (:821–835) — kernel mmvq kernel calls pdl_wait, row_dot
- `basalt::kernels::apply` (:877–884) — device helper apply calls __low2float, get_int_b4, ggml_cuda_dp4a
- `basalt::kernels::apply` (:889–898) — device helper apply calls __low2float, get_int_b4, ggml_cuda_dp4a
- `basalt::kernels::apply` (:978–985) — device helper apply calls __low2float, get_int_b4, ggml_cuda_dp4a
- `basalt::kernels::apply` (:1014–1021) — device helper apply calls __low2float, get_int_b4, ggml_cuda_dp4a
- `basalt::kernels::apply` (:1051–1067) — device helper apply calls __low2float, get_int_b4, ggml_cuda_dp4a
- `basalt::kernels::apply` (:1093–1106) — device helper apply calls __low2float, get_int_b4, ggml_cuda_dp4a
- `basalt::kernels::apply` (:1120–1130) — device helper apply calls __low2float, ggml_cuda_dp4a
- `basalt::kernels::apply` (:1160–1170) — device helper apply calls __low2float, ggml_cuda_dp4a
- `basalt::kernels::apply` (:1185–1197) — device helper apply calls __low2float, get_int_b4, ggml_cuda_dp4a
- `basalt::kernels::apply` (:1218–1230) — device helper apply calls __low2float, get_int_b4, ggml_cuda_dp4a
- `basalt::kernels::apply` (:1251–1264) — device helper apply calls __low2float, pack_scale_min, vec_dot_q4_K_q8_1_impl_vmmq
- `basalt::kernels::apply` (:1284–1297) — device helper apply calls __low2float, pack_scale_min, vec_dot_q5_K_q8_1_impl_vmmq
- `basalt::kernels::apply` (:1311–1316) — device helper apply calls kq23_act, q2_K_dot
- `basalt::kernels::apply` (:1331–1336) — device helper apply calls kq23_act, q3_K_dot
- `basalt::kernels::apply` (:1355–1368) — device helper apply calls __low2float, __vsubss4, get_int_b4, ggml_cuda_dp4a
- `basalt::kernels::apply` (:1397–1408) — device helper apply calls __fmaf_rn, __fmul_rn, __low2float, get_int_b4, ggml_cuda_dp4a
- `basalt::kernels::apply` (:1437–1448) — device helper apply calls __low2float, get_int_b4, ggml_cuda_dp4a
- `basalt::kernels::apply` (:1462–1468) — device helper apply calls __low2float, get_int_b4, ggml_cuda_dp4a
- `basalt::kernels::apply` (:1496–1506) — device helper apply calls __low2float, get_int_b4, ggml_cuda_dp4a
- `basalt::kernels::apply` (:1541–1556) — device helper apply calls __low2float, fmaf, get_int_b4
- `basalt::kernels::kDown40Type` (:1562–1562) — Down formats whose row is K = 40 calls (n_ff 640): IQ4_NL, Q5_1 and Q5_0 (32-value blocks, two calls) and NVFP4 (64-value blocks, four): eight lanes a row. MXFP4 takes the generic down path.
- `basalt::kernels::native_gu_kernel` (:1804–1830) — device, and a verify window's PCIe call usually has no group at all: with one block row per possible group every unused one was cap x (2 n_ff / 8 + n_embd / 8) blocks that started only…
- `basalt::kernels::gu_rows2_on` (:1896–1899) — --exp gu_rows2=1: two rows a warp for the small windows (native_gu_rows2_kernel)
- `basalt::kernels::native_gu_rows2_kernel` (:1906–1958) — window) issues both rows' weight loads before the first dot, half the blocks, so the launch is about one wave instead of two. Each row is row_dot_multi's: the same calls, lane-strided… — [launch]
- `basalt::kernels::gu_mma_smem` (:2053–2056) — shared memory: the ring, the grid, then kGmCols entries of 9 * n_embd / 32 words each + 4 (no bank conflicts on the B fragment loads: the entries' strides fall 4 banks apart)
- Trivial group: `basalt::kernels::gm_cp4` (:2060) device helper gm cp4 calls basalt::gpu::cp_sync_4; `basalt::kernels::gm_commit` (:2061) device helper gm commit; `basalt::kernels::gm_wait` (:2062) device helper gm wait.
- `basalt::kernels::gm_mma` (:2063–2066) — device helper gm mma calls basalt::gpu::mma_m16n8k32_s32_s8
- `basalt::kernels::gm_cp4` (:2068–2071) — device helper gm cp4 calls __cvta_generic_to_shared, volatile
- Trivial group: `basalt::kernels::gm_commit` (:2072) device helper gm commit calls volatile; `basalt::kernels::gm_wait` (:2073) device helper gm wait calls volatile.
- `basalt::kernels::gm_mma` (:2077–2081) — d = A (16 x 32 s8, row) * B (32 x 8 s8, col), C = 0: the exact int32 dots
- `basalt::kernels::gm_sign_nib` (:2085–2089) — the 4 sign bits of grid word w (0..7) of a sub-block: group w / 2's 7 bits with their parity as bit 7 (unpack_ksigns), bits 4 (w & 1) .. 4 (w & 1) + 3
- `basalt::kernels::gm_signed` (:2092–2096) — a grid word with byte j negated where bit j of `nib` is set: (g ^ 0xff) + 1 per byte, no carry out of a byte as every grid value is >= 1 - the bytes __vsub4(g ^ m, m) gives
- `basalt::kernels::gm_decode` (:2099–2107) — Row `bp` (an IQ3_XXS block in shared memory, 2-byte aligned), sub-block ib: grid words t and 4 + t (values 4t..4t+3 and 16+4t..16+4t+3, the A fragment's), the 4-bit scale and the block scale
- `basalt::kernels::gm_chunk` (:2110–2143) — Chunk c (ring slot `ring`) for warp w: sub-blocks k = 16c + w and 16c + 8 + w, i.e. the reference lanes L = k % 32 = w + 8 ((2c + s) % 4), held in acc[.][IIB + s] (IIB = 2 (c & 1)).
- `basalt::kernels::native_gu_mma_kernel` (:2146–2251) — kernel native gu mma kernel [LDS, barrier, gfx] calls __float_as_uint, __half2float, __syncthreads, __trap, __ushort_as_half
- `basalt::kernels::gm_cp16` (:2281–2288) — device helper gm cp16 [gfx] calls __cvta_generic_to_shared, basalt::gpu::cp_sync_16, volatile
- `basalt::kernels::m3_decode` (:2292–2301) — Row `bp` (an IQ3_S block in shared memory, 2-byte aligned), sub-block ib: the signed grid words t and 4 + t (values 4t..4t+3 and 16+4t..16+4t+3, the A fragment's; sign bit v of the…
- `basalt::kernels::m3_slot` (:2304–2339) — One slot for warp w: blocks 2c and 2c + 1, sub-block w of each, i.e. the lanes L = w + 8 (kbx % 4) held in acc[.][IIB + s] (IIB = 2 (c & 1)). C fragment q: row 16 mt + g (q < 2) or + 8,…
- `basalt::kernels::mmvq_iq3s_mma_kernel` (:2342–2444) — kernel mmvq iq3s mma kernel [LDS, barrier, gfx] calls __syncthreads, __trap, gm_commit, gm_cp16, gm_cp4
- `basalt::kernels::swiglu_entries_kernel` (:2446–2452) — kernel swiglu entries kernel calls __expf
- `basalt::kernels::native_down_kernel` (:2454–2478) — kernel native down kernel calls constexpr, down_k, nvfp4_tail, row_dot
- `basalt::kernels::q8_1_store` (:2850–2862) — q8_1 (quantize.cu) value i of a q8_1 row set (the warp holds block i / 32, lane = i % 32)
- `basalt::kernels::quantize_q8_1_kernel` (:2864–2868) — kernel quantize q8 1 kernel calls q8_1_store
- `basalt::kernels::quantize_q8_1_copy_kernel` (:2871–2882) — quantize_q8_1_kernel whose blocks past `qblocks` copy `n_words` words from src to dst instead
- `basalt::kernels::swiglu_q8_1_entries_kernel` (:2891–2903) — n_ff is a multiple of 32, so a warp is one q8_1 block and the bounds are warp-uniform. The values are the two kernels': the SwiGLU product is rounded on its own - it must not contract…
- `basalt::kernels::dq_iq2_xxs` (:2910–2922) — device helper dq iq2 xxs calls cvt
- `basalt::kernels::dq_iq2_xs` (:2923–2933) — device helper dq iq2 xs calls cvt
- `basalt::kernels::dq_iq2_s` (:2934–2943) — device helper dq iq2 s calls cvt
- `basalt::kernels::dq_iq3_xxs` (:2944–2960) — device helper dq iq3 xxs calls cvt
- `basalt::kernels::dq_iq3_s` (:2961–2975) — device helper dq iq3 s calls cvt
- `basalt::kernels::dq_iq1_m` (:2976–2992) — device helper dq iq1 m calls cvt, packed_s8
- `basalt::kernels::dq_iq1_s` (:2993–3007) — device helper dq iq1 s calls cvt
- `basalt::kernels::dq_iq4_nl` (:3008–3019) — device helper dq iq4 nl calls cvt
- `basalt::kernels::dq_mxfp4` (:3021–3032) — MXFP4: superblock ibs is eight 32-value blocks, one E8M0 scale each (llama.cpp's dequantize_mxfp4)
- `basalt::kernels::dq_q2_k` (:3034–3048) — Q2_K: llama.cpp's dequantize_q2_K (64 threads folded onto 32)
- `basalt::kernels::dq_q3_k` (:3050–3070) — Q3_K (the Q2_0 file's token_embd): llama.cpp's dequantize_block_q3_K, its 64 threads folded onto 32
- `basalt::kernels::dq_iq4_xs` (:3071–3082) — device helper dq iq4 xs calls cvt
- `basalt::kernels::dq_q2_0` (:3083–3094) — device helper dq q2 0 calls cvt
- `basalt::kernels::get_scale_min_k4` (:3098–3105) — llama.cpp's dequantize_q4_K / dequantize_q5_K (dequantize.cuh; q5_K's 64 threads folded onto 32) and the 32-value blocks of Q5_1 / Q8_0, 8 of them per 256-value "superblock" (thread tid…
- `basalt::kernels::dq_q4_k` (:3106–3124) — device helper dq q4 k calls __high2half, __low2half, cvt, get_scale_min_k4
- `basalt::kernels::dq_q5_k` (:3125–3147) — device helper dq q5 k calls __high2half, __low2half, cvt, get_scale_min_k4
- `basalt::kernels::dq_q6_k` (:3149–3164) — llama.cpp's dequantize_block_q6_K (64 threads folded onto 32): each value is d * scale * (6-bit code - 32).
- `basalt::kernels::dq_q5_0` (:3165–3181) — device helper dq q5 0 calls __half2float, cvt, memcpy
- `basalt::kernels::dq_q5_1` (:3182–3197) — device helper dq q5 1 calls __half22float2, cvt, memcpy
- `basalt::kernels::dq_q8_0` (:3198–3205) — device helper dq q8 0 calls __half2float, cvt
- `basalt::kernels::dq_bf16` (:3208–3212) — BF16 (the token embedding as the checkpoint ships it): 8 values per thread.
- `basalt::kernels::dq_nvfp4` (:3216–3224) — NVFP4: superblock ibs is four 64-value blocks; thread tid writes 8 values of block tid/8, sub-block (tid%8)/2, the low (even tid) or high nibbles. `s` is the matrix's FP32 scale (1…
- `basalt::kernels::dq_mxfp8` (:3227–3241) — MXFP8: superblock ibs is two 128-value blocks; thread tid writes 8 values of block tid/16, sub-block (tid%16)/4.
- `basalt::kernels::dq_dispatch` (:3245–3272) — Every type below must also be in is_iq() (BF16 and Q6_K: embed_type_supported): the host entry points refuse the others, so the default is unreachable.
- `basalt::kernels::dequant_flat_kernel` (:3275–3280) — flat: superblock i -> y + 256 i
- `basalt::kernels::dequant_gu_kernel` (:3282–3289) — gate/up: superblock i of a role matrix (n_embd/256 per row) -> interleaved row 2r + parity
- `basalt::kernels::is_iq` (:3293–3296) — the types dq_dispatch dequantizes; every host entry point accepts them for every role, and a down-only format (e.g. IQ4_NL, Q5_1) is refused as gate/up by native_expert_supported's…
- `basalt::kernels::gu_qk` (:3298–3305) — values per block of the types the grouped expert kernels take (0 = none)
- `basalt::kernels::d_qk` (:3306–3313) — d qk calls D_FMTS
- `basalt::kernels::gu_mma_usable` (:3337–3354) — Whether native_gu_mma_kernel runs on the current device at L's shapes: int8 MMA with device code for it in this build, n_embd in whole chunks (rows 4-byte aligned), the shared memory… — [API]
- `basalt::kernels::mmvq_mma_sms` (:3363–3381) — The current device's SM count if it runs mmvq_iq3s_mma_kernel (int8 MMA with device code for it in this build), else 0; per device — [API]
- `basalt::kernels::launch_mmvq` (:3386–3429) — launch mmvq [launch, atomic] calls block, constexpr, dim3, fetch_add, go
- `basalt::kernels::launch_gu` (:3433–3496) — launch gu [launch] calls constexpr, g2, gm, gu2_usable, gu_mma_smem
- `basalt::kernels::down_sub8` (:3500–3506) — The rows native_down_sub8_kernel takes: kDownSub8Calls calls of a split format that native_down_multi_kernel runs through its generic path (not the n_ff 640 paths): n_ff 2304 of…
- `basalt::kernels::launch_down` (:3508–3542) — launch down [launch] calls constexpr, down_sub8, g8, launch_dependent, native_down_kernel
- `basalt::kernels::native_down_stream_kernel` (:3570–3581) — kernel native down stream kernel [LDS] calls expert_stream_stage
- `basalt::kernels::sm_count` (:3584–3590) — The SMs of the current device: the persistent grids take as many blocks as fit on every one. — [API]
- `basalt::kernels::stream_smem_one` (:3593–3601) — The shared memory the stream grids take beyond 48 KB, set once a device for every instantiation. — [API]
- `basalt::kernels::stream_smem` (:3602–3608) — stream smem [API] calls cudaGetDevice, stream_smem_one
- `basalt::kernels::launch_gu_stream` (:3610–3616) — launch gu stream [launch] calls kNvSmemBytes, sm_count, stream_smem
- `basalt::kernels::launch_down_stream` (:3617–3626) — launch down stream [launch] calls gm, launch_dependent_smem, native_down_stream_kernel, sm_count, stream_smem
- `basalt::kernels::gu_stream` (:3627–3633) — gu stream calls launch_gu_stream
- `basalt::kernels::down_stream` (:3634–3639) — down stream calls launch_down_stream
- Trivial group: `basalt::kernels::iq_set_old_kernels` (:3642) iq set old kernels; `basalt::kernels::native_grouped_gu2` (:3643) native grouped gu2; `basalt::kernels::native_grouped_set_gu2` (:3644) native grouped set gu2; `basalt::kernels::iq_old_kernels` (:3645) iq old kernels; `basalt::kernels::iq_set_mmvq_mma` (:3646) iq set mmvq mma; `basalt::kernels::iq_mmvq_mma` (:3647) iq mmvq mma; `basalt::kernels::iq_mmvq_mma_available` (:3648) iq mmvq mma available calls mmvq_mma_sms; `basalt::kernels::iq_mmvq_mma_launches` (:3649) iq mmvq mma launches calls load; `basalt::kernels::iq_supported` (:3651) iq supported calls is_iq; `basalt::kernels::embed_type_supported` (:3652) embed type supported calls is_iq.
- `basalt::kernels::iq_row_bytes` (:3654–3680) — iq row bytes
- `basalt::kernels::quantize_q8_1_rows` (:3682–3687) — quantize q8 1 rows [launch] calls check, quantize_q8_1_kernel
- `basalt::kernels::quantize_q8_1_rows_copy` (:3689–3697) — quantize q8 1 rows copy [launch] calls check, quantize_q8_1_copy_kernel
- `basalt::kernels::iq_mmvq` (:3699–3711) — iq mmvq calls MMVQ_FMTS, basalt::log::error, check, iq_row_bytes, std::exit
- `basalt::kernels::iq_dequant_f16` (:3713–3717) — iq dequant f16 [launch] calls basalt::log::error, check, is_iq, std::exit
- `basalt::kernels::embed_rows_kernel` (:3721–3730) — a block per token, four warps taking its 256-value blocks in turn (a warp a block, as the lane layout of dq_dispatch wants)
- `basalt::kernels::iq_embed_rows` (:3733–3742) — iq embed rows [launch] calls basalt::log::error, check, embed_rows_kernel, embed_type_supported, std::exit
- `basalt::kernels::iq_dequant_f32` (:3744–3748) — iq dequant f32 [launch] calls basalt::log::error, check, embed_type_supported, std::exit
- `basalt::kernels::iq_dequant_gu_f16` (:3750–3759) — iq dequant gu f16 [launch] calls basalt::log::error, check, dequant_gu_kernel, dim3, is_iq
- `basalt::kernels::native_expert_act_bytes` (:3761–3764) — native expert act bytes
- `basalt::kernels::native_expert_act_rows` (:3766–3769) — native expert act rows calls exl3_copy_rows, quantize_q8_1_rows
- `basalt::kernels::native_expert_supported` (:3771–3782) — native expert supported calls GU_MIX, d_qk, gu_qk, is_iq
- `basalt::kernels::exl3_family` (:3785–3785) — the EXL3 / STQ-Trellis types: their own kernels, one trellis codebook per layer
- `basalt::kernels::native_expert_layout` (:3787–3808) — native expert layout calls down_k, exl3_expert_layout, exl3_family, iq_row_bytes
- `basalt::kernels::native_expert_gateless` (:3810–3815) — native expert gateless
- `basalt::kernels::native_expert_stride` (:3817–3827) — native expert stride
- `basalt::kernels::native_expert_scratch_bytes` (:3829–3833) — native expert scratch bytes calls down_k
- `basalt::kernels::native_expert_scratch_bytes` (:3835–3838) — native expert scratch bytes calls exl3_expert_scratch_bytes, exl3_family
- `basalt::kernels::native_expert_set_mode` (:3842–3845) — native expert set mode
- Trivial group: `basalt::kernels::native_grouped_set_v1` (:3847) native grouped set v1; `basalt::kernels::native_grouped_v1` (:3848) native grouped v1; `basalt::kernels::native_expert_phase` (:3849) native expert phase; `basalt::kernels::native_grouped_set_mma_hint` (:3850) native grouped set mma hint.
- `basalt::kernels::swiglu_clamp_q8_1_entries_kernel` (:3858–3874) — SwiGLU with a limit, then the q8_1 blocks (the same pass as swiglu_q8_1_entries_kernel): gate is capped above at `limit`, up is clamped to [-limit, limit], silu is expf-exact.
- `basalt::kernels::swiglu_softcap_q8_1_entries_kernel` (:3878–3895) — The softcapped SwiGLU, then the q8_1 blocks (the same pass as swiglu_q8_1_entries_kernel): h = cg tanh(g / cg) sigmoid(g) cu tanh(u / cu), in fp32.
- `basalt::kernels::gelu_q8_1_entries_kernel` (:3898–3922) — GELU (tanh form) gating, then the q8_1 blocks (the same pass as swiglu_q8_1_entries_kernel): h = gelu_tanh(g) u, in fp32.
- `basalt::kernels::relu2_q8_1_entries_kernel` (:3924–3941) — kernel relu2 q8 1 entries kernel calls constexpr, fmaxf, pdl_trigger, pdl_wait, q8_1_store
- `basalt::kernels::grouped_impl` (:3947–4072) — native_expert_grouped's body; ACT selects the activation at compile time, so the plain instantiation is the original launch sequence. — [launch]
- `basalt::kernels::native_expert_grouped` (:4076–4105) — native expert grouped calls basalt::log::error, exl3_expert_grouped, exl3_family, grouped_impl, std::exit
- `basalt::kernels::native_expert_grouped_clamped` (:4107–4118) — native expert grouped clamped calls exl3_expert_grouped, exl3_family, grouped_impl
- `basalt::kernels::gated_mlp_plan_kernel` (:4121–4133) — kernel gated mlp plan kernel
- Trivial group: `basalt::kernels::plan_offset` (:4134) plan offset calls native_expert_scratch_bytes; `basalt::kernels::gated_mlp_scratch_bytes` (:4137) gated mlp scratch bytes calls plan_offset.
- `basalt::kernels::gated_mlp_clamped` (:4141–4154) — gated mlp clamped [launch] calls check, gated_mlp_plan_kernel, grouped_impl, plan_offset

### `src/kernels/cuda/logprobs.cu` — 8 functions, 191 lines

- ⚠ F10 `src/kernels/cuda/logprobs.cu:180` — unchecked launches
- ⚠ F11 `src/kernels/cuda/logprobs.cu:186` — n_rows in grid.y

- Trivial group: `basalt::kernels::better` (:17) the better of two (value, id) entries: the larger value, ties to the lower id; `basalt::kernels::after` (:19) ranked after (pv, pi): what the next argmax round may take.
- `basalt::kernels::block_best` (:23–36) — The block's best (value, id) of every thread's own `bv`/`bi`: within each warp, then across the warps through shared memory. Every thread gets the result. — [barrier]
- `basalt::kernels::chunk_stage` (:39–85) — chunk `chunk` of row `row`: its max, the sum of exp(x - max) and its `top` likeliest entries (raw logits) — [LDS, barrier]
- `basalt::kernels::merge_stage` (:88–165) — row `row`: the chunks merged in order, then the top entries among their candidates — [LDS, barrier]
- `basalt::kernels::chunk_kernel` (:167–170) — kernel chunk kernel calls chunk_stage
- `basalt::kernels::merge_kernel` (:172–176) — kernel merge kernel calls merge_stage
- `basalt::kernels::row_logprobs` (:180–189) — row logprobs [launch] calls chunk_kernel, dim3, merge_kernel, row_logprobs_chunks

### `src/kernels/cuda/mhc.cu` — 20 functions, 574 lines

- ⚠ F11 `src/kernels/cuda/mhc.cu:559` — n_tokens in grid.y, unchecked

- `basalt::kernels::warp_sum` (:39–43) — device helper warp sum calls __shfl_xor_sync
- `basalt::kernels::block_sum` (:46–55) — Block sum in a fixed order; every thread gets the result. — [barrier]
- `basalt::kernels::hc_partial` (:58–76) — Stage: partial dot of one hc_fn row slice with one token's flattened streams (and, for mix 0, the sum of squares).
- `basalt::kernels::hc_partial_kernel` (:78–83) — kernel hc partial kernel [LDS] calls hc_partial
- `basalt::kernels::hc_partial_tok_kernel` (:91–145) — kernel hc partial tok kernel [LDS, barrier] calls __syncthreads, fmaf, reinterpret_cast, warp_sum
- `basalt::kernels::hc_partial_decode_1mix_kernel` (:150–204) — kernel hc partial decode 1mix kernel [LDS, barrier] calls __syncthreads, fmaf, reinterpret_cast, warp_sum
- `basalt::kernels::hc_partial_decode_3mix_kernel` (:210–275) — kernel hc partial decode 3mix kernel [LDS, barrier] calls __syncthreads, fmaf, min, reinterpret_cast, warp_sum
- `basalt::kernels::hc_cp16` (:277–283) — device helper hc cp16 [gfx] calls __cvta_generic_to_shared, basalt::gpu::cp_sync_16, volatile
- `basalt::kernels::hc_partial_tiled_kernel` (:288–392) — Prompt-chunk mHC partials: 3-stage cp.async 2D-tiled FP32 GEMM (BT x 24) + fused sum-of-squares per split. Every (token, split, mix) sums k in exact sequential order and ss reduces… — [LDS, barrier, gfx]
- `basalt::kernels::sigmoidf` (:394–394) — device helper sigmoidf calls expf
- `basalt::kernels::hc_coef_token` (:397–434) — Stage: one token, one warp. Lanes 0..23 own a mix each; lanes 0..15 (mirrored on 16..31) run the Sinkhorn on comb.
- `basalt::kernels::hc_coef_kernel` (:436–445) — kernel hc coef kernel [LDS] calls hc_coef_token
- `basalt::kernels::hc_pre_col` (:448–461) — Stage: one float4 column of one token.
- `basalt::kernels::hc_pre_kernel` (:463–472) — kernel hc pre kernel calls hc_pre_col
- `basalt::kernels::hc_post_col` (:475–495) — Stage: one float4 column of one token, all four destination streams.
- `basalt::kernels::hc_post_kernel` (:497–504) — kernel hc post kernel calls hc_post_col
- `basalt::kernels::hc_mixes` (:508–535) — hc mixes [launch, API] calls cudaStreamSynchronize, dim3, hc_coef_kernel, hc_partial_decode_1mix_kernel, hc_partial_decode_3mix_kernel
- `basalt::kernels::hc_mixes_prompt` (:537–557) — hc mixes prompt [launch, API] calls cudaStreamSynchronize, dim3, hc_coef_kernel, hc_mixes, std::invalid_argument
- `basalt::kernels::hc_pre` (:559–564) — hc pre [launch, API] calls cudaStreamSynchronize, dim3, hc_pre_kernel
- `basalt::kernels::hc_post` (:566–572) — hc post [launch, API] calls cudaStreamSynchronize, dim3, hc_post_kernel

### `src/kernels/cuda/mhc_plain.cu` — 5 functions, 102 lines

- `basalt::kernels::warp_sum` (:14–18) — device helper warp sum calls __shfl_xor_sync
- `basalt::kernels::plain_partial_kernel` (:22–60) — Stage: partial dot of all kMix hc_fn row slices and sum of squares for one token's flattened streams in a single pass over x (preserving the exact per-mix fmaf + warp_sum + warp-order… — [LDS, barrier]
- `basalt::kernels::sigmoidf` (:62–62) — device helper sigmoidf calls expf
- `basalt::kernels::plain_coef_kernel` (:65–86) — One token, one warp: lane m owns mix m.
- `basalt::kernels::hc_mixes_plain` (:90–100) — hc mixes plain [launch, API] calls cudaStreamSynchronize, dim3, hc_plain_coef_stride, plain_coef_kernel, std::invalid_argument

### `src/kernels/cuda/moe_ffn.cu` — 15 functions, 230 lines

- ⚠ F04 `src/kernels/cuda/moe_ffn.cu:96` — expert id unbounded in shared cnt/cur atomics

- `basalt::kernels::moe::warp_sum` (:22–26) — device helper warp sum calls __shfl_xor_sync
- `basalt::kernels::moe::top_k_kernel` (:29–87) — softmax and the n_used largest of a token's logits (a block of 256 threads per token) — [launch, LDS, barrier]
- `basalt::kernels::moe::group_kernel` (:90–114) — the pairs grouped by expert (one block: a prompt chunk's pairs are few) — [LDS, atomic, barrier]
- `basalt::kernels::moe::router_kernel` (:117–149) — logits[t][r] = x_t . w_r for the router's rows: a warp a row, its weights in registers while it walks the tokens — [launch]
- Trivial group: `basalt::kernels::moe::load_y` (:151) device helper load y; `basalt::kernels::moe::load_y` (:152) device helper load y calls __half2float.
- `basalt::kernels::moe::combine_kernel` (:154–166) — kernel combine kernel calls __bfloat16_as_ushort, __expf, __float2bfloat16_rn, __uint_as_float, load_y
- `basalt::kernels::moe::check` (:168–174) — check [API] calls basalt::log::error, cudaGetErrorString, cudaGetLastError, std::abort
- Trivial group: `basalt::kernels::moe::tail_offset` (:178) tail offset; `basalt::kernels::moe::blob_bytes` (:182) blob bytes calls tail_offset.
- `basalt::kernels::moe::router` (:184–194) — router [launch] calls basalt::log::error, check, dim3, launch_pdl, std::abort
- `basalt::kernels::moe::top_k` (:196–204) — top k [launch] calls basalt::log::error, check, dim3, launch_pdl, std::abort
- `basalt::kernels::moe::group` (:206–214) — group [launch] calls basalt::log::error, check, group_kernel, std::abort
- `basalt::kernels::moe::combine` (:216–221) — combine [launch] calls check
- `basalt::kernels::moe::combine_f16` (:223–228) — combine f16 [launch] calls check, reinterpret_cast

### `src/kernels/cuda/moe_tile.cu` — 30 functions, 396 lines

- ⚠ F03 `src/kernels/cuda/moe_tile.cu:124` — LDS opt-in cached per config, not per kernel; unchecked

- `basalt::kernels::moe::check` (:28–34) — check [API] calls basalt::log::error, cudaGetErrorString, cudaGetLastError, std::abort
- `basalt::kernels::moe::rows_kernel` (:37–45) — a thread a pair of one 16-value group: values j and j + 8 as one f16 word at the group's word j — [launch]
- `basalt::kernels::moe::rows_bf16_kernel` (:48–56) — the same pairs as one bf16 word (the MXFP8 products' activations) — [launch]
- Trivial group: `basalt::kernels::moe::seg` (:94) device helper seg; `basalt::kernels::moe::target` (:95) device helper target; `basalt::kernels::moe::finish` (:96) device helper finish.
- `basalt::kernels::moe::plan_of` (:99–107) — plan of
- `basalt::kernels::moe::layout_of` (:109–122) — layout of
- `basalt::kernels::moe::set_smem` (:125–136) — the kernel's shared memory set, once per device (grids of the call's work items: blocks past its tiles return) — [API]
- `basalt::kernels::moe::mx_gate_up_one` (:138–144) — mx gate up one [launch] calls dim3, launch_pdl, layout_of, plan_of, set_smem
- `basalt::kernels::moe::mx_down_one` (:146–153) — mx down one [launch] calls dim3, launch_pdl, layout_of, plan_of, set_smem
- `basalt::kernels::moe::grid_of` (:156–172) — the kernel's shared memory set and its persistent grid (resident blocks on every SM), once per device — [API]
- `basalt::kernels::moe::gate_up_items` (:174–175) — gate up items calls xt::max_tiles
- `basalt::kernels::moe::gate_up_one` (:177–182) — gate up one [launch] calls dim3, gate_up_items, grid_of, launch_pdl, layout_of
- `basalt::kernels::moe::check_shape` (:184–191) — check shape calls basalt::log::error, std::abort
- `basalt::kernels::moe::gate_up_tile` (:195–219) — gate up tile [launch] calls check, check_shape, dim3, gate_up_one, launch_pdl
- `basalt::kernels::moe::down_one` (:222–228) — down one [launch] calls dim3, grid_of, launch_pdl, layout_of, plan_of
- `basalt::kernels::moe::down_tile` (:231–246) — down tile calls check, check_shape, down_one, mx_down_one
- `basalt::kernels::moe::layout_gate_up_one` (:263–270) — layout gate up one [launch] calls dim3, launch_pdl, plan_of, set_smem, xt::max_tiles
- `basalt::kernels::moe::layout_down_one` (:272–278) — layout down one [launch] calls dim3, launch_pdl, plan_of, set_smem, xt::max_tiles
- `basalt::kernels::moe::layout_gate_up_by_pairs` (:280–287) — layout gate up by pairs calls layout_gate_up_one
- `basalt::kernels::moe::layout_down_by_pairs` (:289–302) — layout down by pairs calls layout_down_one
- `basalt::kernels::moe::rows_xh_copy_kernel` (:305–325) — rows_kernel / rows_bf16_kernel whose blocks past `rblocks` copy `n_words` words from src to dst instead
- `basalt::kernels::moe::layout_dims_ok` (:327–329) — layout dims ok
- `basalt::kernels::moe::tile_layout_ok` (:333–340) — tile layout ok calls layout_dims_ok
- `basalt::kernels::moe::tile_row_bytes` (:342–342) — tile row bytes
- `basalt::kernels::moe::rows_xh` (:344–357) — rows xh [launch] calls check, reinterpret_cast, rows_xh_copy_kernel
- `basalt::kernels::moe::gate_up_layout` (:359–371) — gate up layout calls check, layout_gate_up_by_pairs
- `basalt::kernels::moe::down_layout` (:373–385) — down layout calls check, layout_down_by_pairs
- `basalt::kernels::moe::warm_layout` (:387–394) — warm layout calls down_layout, gate_up_layout

### `src/kernels/cuda/mx_mma.cuh` — 9 functions, 96 lines

- `basalt::kernels::mxmma::ue8m0_f32` (:20–25) — MXFP8's UE8M0 block scale: 2^(u - 127), 0xFF (NaN) as 0, 0 as 2^-127.
- `basalt::kernels::mxmma::s8x2_half2` (:30–36) — Two int8 (the low 16 bits, the lower byte the lower half) as an f16 pair, exactly. Biasing each byte by +128 into [0, 255], inserting into the low mantissa bits of f16 1024.0 (0x6400,…
- `basalt::kernels::mxmma::s8x4_half2` (:39–48) — Four int8 packed in `w` as two exact f16 pairs (`lo`: bytes 0, 1; `hi`: bytes 2, 3), sharing one sign-bias XOR.
- `basalt::kernels::mxmma::s8x2_bf16x2` (:51–58) — Two int8 (the low 16 bits, the lower byte the lower half) as a bf16 pair, exactly (\|v\| <= 128 has 8 bits). — [gfx]
- `basalt::kernels::mxmma::e4m3x2_half2` (:61–68) — Two E4M3 codes (the low 16 bits) as an f16 pair, exactly. — [gfx]
- `basalt::kernels::mxmma::mma_f16_k16` (:72–75) — d = a b + c on mma.m16n8k16 with f16 operands and fp32 accumulation.
- `basalt::kernels::mxmma::mma_bf16_k16` (:77–80) — d = a b + c on mma.m16n8k16 with bf16 operands and fp32 accumulation.
- `basalt::kernels::mxmma::mma_f16_k16` (:83–87) — d = a b + c on mma.m16n8k16 with f16 operands and fp32 accumulation.
- `basalt::kernels::mxmma::mma_bf16_k16` (:89–93) — d = a b + c on mma.m16n8k16 with bf16 operands and fp32 accumulation.

### `src/kernels/cuda/mx_screen.cu` — 15 functions, 189 lines

- `basalt::kernels::mx_screen_pack_kernel` (:21–40) — One thread per 32-weight group: the group's MXFP8 values fitted into the copy.
- `basalt::kernels::mx_screen_score_kernel` (:42–49) — kernel mx screen score kernel [LDS] calls px::score_tile
- `basalt::kernels::mx_screen_collect_kernel` (:61–76) — The rows near the best approximate score, padded with the first listed row to a multiple of 16. — [launch, LDS]
- `basalt::kernels::mx_screen_pick_kernel` (:78–97) — kernel mx screen pick kernel [launch, LDS] calls __syncwarp, logf, pdl_launch_dependents, pdl_wait, px::pick
- `basalt::kernels::check_width` (:99–104) — check width calls basalt::log::error, mx_screen_supported, std::exit
- `basalt::kernels::check` (:106–112) — check [API] calls basalt::log::error, cudaGetErrorString, cudaGetLastError, std::exit
- Trivial group: `basalt::kernels::picked_at` (:114) picked at calls px::scratch_bytes; `basalt::kernels::mx_screen_supported` (:118) mx screen supported; `basalt::kernels::mx_screen_bytes` (:120) mx screen bytes calls px::bytes; `basalt::kernels::mx_screen_scratch_bytes` (:122) mx screen scratch bytes calls picked_at.
- `basalt::kernels::pack` (:125–132) — pack [launch] calls mx_screen_pack_kernel, px::scales
- `basalt::kernels::mx_screen_pack` (:135–141) — mx screen pack [API] calls check, check_width, cudaMemsetAsync, pack, px::bytes
- `basalt::kernels::mx_screen_pack_rows` (:143–149) — mx screen pack rows calls check, check_width, pack
- `basalt::kernels::launch_top1` (:152–163) — launch top1 [launch] calls dim3, launch_pdl, native_mxfp8_mmvq_rows, px::tiles
- `basalt::kernels::mx_screen_top1` (:166–187) — mx screen top1 calls MX_TOP1, check, check_width, const_cast, picked_at

### `src/kernels/cuda/native_bf16.cu` — 13 functions, 597 lines

- `basalt::kernels::mmvf_warp_sum` (:38–43) — AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE…
- `basalt::kernels::mmvf_warp_scatter` (:50–68) — P (a power of two, at most 32) items a lane, each summed over the warp by mmvf_warp_sum's xor tree: the tree's first steps run per item while the items outnumber the lanes' halves, then…
- `basalt::kernels::bf16_f32_mmvf_kernel` (:70–99) — kernel bf16 f32 mmvf kernel [LDS, barrier] calls __fmaf_rn, __syncthreads, constexpr, f32_from_bf16, mmvf_warp_sum
- `basalt::kernels::bf16_f32_mmvf_multi_kernel` (:105–172) — the same kernel for up to 8 activation rows a token tile (blockIdx.y: tile, tokens 8 y ..) and R weight rows a block (blockIdx.x: rows R x ..): each weight row is read once per tile and… — [LDS, barrier, gfx]
- `basalt::kernels::mmvf_reduce_scatter` (:177–195) — A warp's P values summed over its 32 lanes as a reduce-scatter: lane l ends with the total of value index (l >> (5 - log2 P)), each total the same tree as the full butterfly of…
- `basalt::kernels::bf16_f32_mmvf_x2048_kernel` (:202–257) — eight activation rows in registers and walks RB weight rows four at a time (each activation row is read once for RB rows, not once for four), and a group's 32 (row, token) sums leave the… — [LDS, barrier]
- `basalt::kernels::bf16_f32_mmvf_pair_kernel` (:262–435) — bf16_f32_mmvf_multi_kernel over two matrices of the same input width as one: rows [0, n0) are w0's into y0, rows [n0, n0 + n1) w1's into y1, R rows a block. Each (row, token) keeps the… — [LDS, barrier, gfx]
- `basalt::kernels::sm_count` (:437–448) — sm count [API] calls cudaDeviceGetAttribute, cudaGetDevice
- `basalt::kernels::is_gfx11` (:450–465) — is gfx11 [API, gfx] calls hipGetDevice, hipGetDeviceProperties, std::strncmp
- `basalt::kernels::bf16_gemv_fp32_mmvf_multi` (:469–512) — bf16 gemv fp32 mmvf multi [launch, API] calls MMVF_M, bf16_gemv_fp32_mmvf, cudaGetErrorString, cudaGetLastError, dim3
- `basalt::kernels::bf16_gemv_fp32_mmvf` (:514–541) — bf16 gemv fp32 mmvf [launch, API] calls MMVF_CASE, cudaGetErrorString, cudaGetLastError, dim3, launch_pdl
- `basalt::kernels::bf16_gemv_fp32_mmvf_cols` (:545–555) — bf16 gemv fp32 mmvf cols calls bf16_gemv_fp32_mmvf, bf16_gemv_fp32_mmvf_multi
- `basalt::kernels::bf16_gemv_fp32_mmvf_pair` (:557–595) — bf16 gemv fp32 mmvf pair [launch, API, gfx] calls MMVF_P, MMVF_PC, MMVF_PR, cudaGetErrorString, cudaGetLastError

### `src/kernels/cuda/native_mmvq.cu` — 160 functions, 3609 lines

- ⚠ F02 `src/kernels/cuda/native_mmvq.cu:3216` — unguarded device index into [64] arrays

- `warp_sum` (:137–143) — device helper warp sum calls __shfl_xor_sync
- `warp_max` (:145–151) — device helper warp max calls __shfl_xor_sync, fmaxf
- `native_quantize_q8_1_kernel` (:153–167) — kernel native quantize q8 1 kernel [launch] calls fabsf, int, pdl_launch_dependents, pdl_wait, q8_1_ds
- `native_swiglu_quantize_q8_1_kernel` (:169–185) — kernel native swiglu quantize q8 1 kernel [launch] calls __expf, __fadd_rn, __fdividef, __fmul_rn, fabsf
- `q5_q8_dot_impl` (:188–209) — Exact pinned vec_dot_q5_K_q8_1_impl_vmmq expression and integer dot order.
- `q5_q8_dot` (:211–247) — device helper q5 q8 dot calls __low2float, int32_t, pack_scale_min, q5_q8_dot_impl, reinterpret_cast
- `native_q5_k_mmvq_kernel` (:251–290) — The generic ncols=1 oracle uses 4 warps and 1 row (or 4 rows for small K), eight weight blocks per K iteration, warp-ascending shared sum, then XOR tree. — [LDS, barrier]
- `q2_q8_dot` (:295–316) — Exact pinned vec_dot_q2_0_q8_1: each thread handles one 32-element chunk. The weight block is only 2-byte aligned, so qs is intentionally loaded as int16_t, unlike the naturally 4-byte…
- `native_q2_0_mmvq_kernel` (:320–356) — Q2_0 generic MMVQ: QK=64, QI=2, VDR=1, 64 blocks per iteration. Preserve the same outer accumulation and cross-warp reduction as the oracle. — [LDS, barrier]
- `load_int_b2` (:360–365) — Q3_K's 110-byte stride gives alternate blocks only two-byte alignment. Preserve the pinned helper's pair of 16-bit loads and little-endian combine.
- `q3_q8_dot_impl` (:367–388) — device helper q3 q8 dot impl calls DP4A, __vsubss4
- `q3_q8_dot` (:390–405) — device helper q3 q8 dot calls __low2float, load_int_b2, q3_q8_dot_impl, reinterpret_cast
- `native_q3_k_mmvq_kernel` (:408–444) — Q3_K generic MMVQ: QK=256, QI=16, VDR=1, eight blocks per iteration. — [LDS, barrier]
- `iq4_table_lookup` (:452–464) — device helper iq4 table lookup calls __byte_perm, make_int2, reinterpret_cast
- `iq4_xs_q8_dot` (:469–486) — Exact pinned vec_dot_iq4_xs_q8_1: a lane consumes one 32-element subblock, computes integer dot products, applies signed scale in the integer domain, then multiplies the two half scales…
- `native_iq4_xs_mmvq_kernel` (:489–526) — IQ4_XS generic MMVQ: QK=256, QI=32, VDR=4,16 blocks per iteration. — [LDS, barrier]
- `q4_q8_dot_impl` (:529–546) — Exact pinned vec_dot_q4_K_q8_1_impl_vmmq expression and integer dot order.
- `q4_q8_dot` (:548–580) — device helper q4 q8 dot calls __low2float, int32_t, pack_scale_min, q4_q8_dot_impl, reinterpret_cast
- `native_q4_k_mmvq_kernel` (:584–623) — The generic ncols=1 oracle uses 4 warps and 1 row (or 4 rows for small K), eight weight blocks per K iteration, warp-ascending shared sum, then XOR tree. — [LDS, barrier]
- `q6_q8_dot_sc` (:628–639) — Exact pinned vec_dot_q6_K_q8_1: keep signed per-16-element scales, signed-byte subtraction, DP4A order, and the float accumulation sequence. sc[i] is the block's scales[4 * i] at the…
- `q6_q8_dot_impl` (:641–646) — device helper q6 q8 dot impl calls q6_q8_dot_sc
- `q6_q8_dot` (:648–663) — device helper q6 q8 dot calls __low2float, load_int_b2, q6_q8_dot_impl, reinterpret_cast
- `q6_k_mmvq_body` (:666–708) — Q6_K generic MMVQ: QK=256, QI=32, VDR=1, four blocks per iteration. Mapped: output row r is weight row rows[r]. — [LDS, barrier]
- `native_q6_k_mmvq_kernel` (:709–715) — kernel native q6 k mmvq kernel calls q6_k_mmvq_body
- `native_q6_k_mmvq_rows_kernel` (:716–722) — kernel native q6 k mmvq rows kernel calls q6_k_mmvq_body
- `q8_1_block_store` (:728–734) — The shared expert of one token on Q6_K projections in three launches, every value the bits of the unfused chain (native_quantize_q8_1, gate and up MMVQ, native_swiglu_quantize_q8_1, down…
- `shexp_q6k_gu_kernel` (:738–782) — blockIdx.y 0: gate rows, 1: up rows (one row a block, the Q6_K MMVQ's large-K body on xq); 2: block 0 dots x with the scalar gate's BF16 row, bf16_f32_mmvf_kernel<GBS>'s pairs and… — [LDS, barrier]
- `shexp_q6k_down_kernel` (:786–801) — The down projection: every block makes the whole SwiGLU q8_1 row in shared memory (native_swiglu_quantize_q8_1's arithmetic), then the Q6_K MMVQ body, the scalar gate applied as each row… — [LDS, barrier]
- `small_q8_dot` (:806–820) — The four 32-element formats use native two-byte loads and VDR=2. The affine Q4_0/Q5_0 correction consumes the original-input sum stored in Q8_1, exactly as the pinned CUDA dot does; a…
- `small_q8_dot` (:822–845) — device helper small q8 dot calls DP4A, __half22float2, load_int_b2, reinterpret_cast
- `small_q8_dot` (:847–859) — device helper small q8 dot calls DP4A, __low2float, float, load_int_b2, reinterpret_cast
- `q80_word` (:862–871) — Q8_0 weight words and scales, plain or (Stream) cache-streaming; the same values either way.
- `q80_scale` (:872–875) — device helper q80 scale calls __half2float, __ldcs, constexpr
- `small_q8_dot_s` (:876–888) — device helper small q8 dot s calls DP4A, __low2float, float, q80_scale, q80_word
- `small_q8_dot` (:890–902) — device helper small q8 dot calls DP4A, __half2float, __low2float, iq4_table_lookup, load_int_b2
- `native_small_mmvq_kernel` (:906–941) — QI=4 for Q4_0/Q5_0/IQ4_NL and QI=8 for Q8_0. With VDR=2 this preserves the pinned 64/32-block iteration and 2048/1024-element small-K thresholds. — [LDS, barrier]
- `small_q80_body` (:951–1046) — NCOLS > 1 (not SmallK): columns j read x + j * (n_in / 32) and write y + j * n_out, each weight block loaded once for all of them; each column's sums are the one-column kernel's in the… — [launch, LDS, barrier]
- `seg_pick` (:1070–1075) — device helper seg pick
- `native_small_q80_seg_kernel` (:1077–1082) — kernel native small q80 seg kernel calls int, seg_pick, small_q80_body, std::size_t
- `native_small_q80_heads_kernel` (:1087–1095) — n_heads block-diagonal products in one launch: head h multiplies its own n_out rows by its own activation row. Each head's blocks run as its own native_small_q80_kernel launch would…
- `kqs` (:1115–1115) — device helper kqs
- `load` (:1117–1137) — device helper load calls int32_t, reinterpret_cast, uint16_t, uint32_t
- `apply` (:1138–1150) — device helper apply calls __low2float, pack_scale_min, q5_q8_dot_impl, reinterpret_cast
- `kqs` (:1155–1155) — device helper kqs
- `load` (:1157–1174) — device helper load calls int32_t, reinterpret_cast, uint16_t, uint32_t
- `apply` (:1175–1187) — device helper apply calls __low2float, pack_scale_min, q4_q8_dot_impl, reinterpret_cast
- `kqs` (:1192–1192) — device helper kqs
- `load` (:1194–1207) — device helper load calls __byte_perm, reinterpret_cast
- `apply` (:1208–1219) — device helper apply calls DP4A, __low2float, reinterpret_cast
- `kqs` (:1224–1224) — device helper kqs
- `load` (:1226–1235) — device helper load calls load_int_b2
- `apply` (:1236–1245) — device helper apply calls __low2float, q3_q8_dot_impl, reinterpret_cast
- `kqs` (:1250–1250) — device helper kqs
- `load` (:1252–1262) — device helper load calls load_int_b2
- `apply` (:1263–1272) — device helper apply calls __low2float, q6_q8_dot_impl, reinterpret_cast
- `kqs` (:1277–1277) — device helper kqs
- `load` (:1279–1286) — device helper load calls __half2float, iq4_table_lookup, reinterpret_cast
- `apply` (:1287–1299) — device helper apply calls DP4A, __low2float, reinterpret_cast
- Trivial group: `kqs` (:1307) device helper kqs; `load` (:1309) device helper load; `apply` (:1310) device helper apply calls small_q8_dot.
- `mmvq_multi_body` (:1319–1362) — device helper mmvq multi body [LDS, barrier] calls F::apply, F::kqs, F::load, __syncthreads, int
- `native_mmvq_multi_seg_kernel` (:1383–1388) — kernel native mmvq multi seg kernel calls int, mmvq_multi_body, seg_pick, std::size_t
- `q6_words` (:1406–1409) — device helper q6 words calls Q6KTraits::load
- `q6_k_staged_rows` (:1414–1466) — Stage: block `block` of `n_blocks` stages the columns in `xs` and its warps take rows block * kStagedWarps + warp, then n_blocks * kStagedWarps further on, kStagedRowsPerWarp of them at… — [barrier]
- `native_q6_k_staged_kernel` (:1468–1475) — kernel native q6 k staged kernel [LDS] calls int, pdl_wait, q6_k_staged_rows
- `device_sms` (:1478–1497) — The device's SM count, per device. — [API]
- `launch_q6_k_staged` (:1502–1520) — Rows shorter than kStagedMaxBlocks blocks, at least kStagedRowsPerSm per SM. Each warp takes kStagedRowsPerWarp rows: the staging is shared by enough rows, and the blocks still end often… — [launch]
- `launch_multi_n` (:1524–1558) — launch multi n [launch] calls constexpr, dim3, launch_pdl, launch_q6_k_staged, launch_q80_mma
- `launch_multi` (:1560–1574) — launch multi calls launch_multi_n, static_cast, std::invalid_argument
- `mv_cp` (:1607–1611) — device helper mv cp calls basalt::gpu::cp_sync_16, basalt::gpu::cp_sync_4, basalt::gpu::cp_sync_8, constexpr
- Trivial group: `mv_commit` (:1612) device helper mv commit; `mv_wait` (:1613) device helper mv wait.
- `mv_mma` (:1614–1617) — device helper mv mma calls basalt::gpu::mma_m16n8k32_s32_s8
- `mv_cp` (:1619–1622) — device helper mv cp calls __cvta_generic_to_shared, volatile
- Trivial group: `mv_commit` (:1623) device helper mv commit calls volatile; `mv_wait` (:1624) device helper mv wait calls volatile.
- `mv_mma` (:1628–1632) — d = A (16 x 32 s8, row) * B (32 x 8 s8, col), C = 0: the exact int32 dots
- `mv_iq4_lookup` (:1635–1640) — iq4_table_lookup's CUDA lookup with the codebook words in registers: the same int8 values
- `mv_next` (:1642–1642) — The next block in chain order: kbx + 16 in the same chain, else the next chain's first.
- `mv_slot` (:1646–1687) — One slot for warp w (sub-block w): MT mma tiles, each term added to acc[mt][q] as IQ4XSTraits::apply computes it. C fragment q: row 16 mt + g (q < 2) or + 8, column 2 t + (q & 1).
- `native_iq4_xs_mma_kernel` (:1690–1821) — kernel native iq4 xs mma kernel [LDS, barrier, gfx] calls __syncthreads, __trap, chain, float, issue_w
- `mmvq_mma_sms` (:1831–1852) — The current device's SM count if it runs native_iq4_xs_mma_kernel (int8 MMA, with device code for it in this build), else 0; per device — [API]
- `launch_iq4_xs_mma` (:1854–1865) — 32 rows per block while that still gives every SM a block, else 16 — [launch, atomic]
- `qm_mma` (:1879–1883) — device helper qm mma calls basalt::gpu::mma_m16n8k32_s32_s8
- Trivial group: `qm_copy16` (:1884) device helper qm copy16 calls basalt::gpu::cp_sync_16; `qm_commit` (:1885) device helper qm commit; `qm_wait` (:1886) device helper qm wait.
- `qm_mma` (:1888–1893) — device helper qm mma calls asm
- `qm_copy16` (:1894–1897) — device helper qm copy16 calls __cvta_generic_to_shared, volatile
- Trivial group: `qm_commit` (:1898) device helper qm commit calls volatile; `qm_wait` (:1899) device helper qm wait calls volatile.
- `q80_mma_body` (:1906–2037) — device helper q80 mma body [launch, LDS, barrier, gfx] calls __half2float, __low2float, __syncthreads, __trap, block
- `native_q80_mma_kernel` (:2039–2043) — kernel native q80 mma kernel calls int, q80_mma_body
- `native_q80_mma_seg_kernel` (:2045–2049) — kernel native q80 mma seg kernel calls int, q80_mma_body, seg_pick, std::size_t
- `launch_q80_mma` (:2051–2058) — launch q80 mma [launch] calls dim3, launch_pdl, mmvq_mma_sms, static_cast, unsigned
- `validate_shape` (:2063–2068) — validate shape calls std::invalid_argument, std::to_string
- `validate_planes_shape` (:2069–2076) — validate planes shape calls std::invalid_argument, std::to_string
- `validate_quant_shape` (:2077–2084) — validate quant shape calls std::invalid_argument, std::to_string
- `validate_pointer` (:2085–2089) — validate pointer calls reinterpret_cast, std::invalid_argument
- `validate_stream` (:2090–2092) — validate stream calls std::invalid_argument
- `launch_check` (:2093–2098) — launch check [API] calls cudaGetErrorString, cudaGetLastError, std::runtime_error, std::string
- `small_mmvq` (:2101–2132) — small mmvq [launch] calls constexpr, dim3, launch_check, launch_multi, launch_pdl
- `small_f32` (:2134–2146) — small f32 calls native_quantize_q8_1, small_mmvq, std::invalid_argument, validate_pointer, validate_shape
- Trivial group: `native_mmvq_set_multi_exact` (:2150) native mmvq set multi exact; `native_mmvq_multi_exact` (:2151) native mmvq multi exact; `native_mmvq_set_mma` (:2153) native mmvq set mma; `native_mmvq_mma` (:2154) native mmvq mma; `native_mmvq_mma_available` (:2155) native mmvq mma available calls mmvq_mma_sms; `native_mmvq_mma_launches` (:2156) native mmvq mma launches calls load.
- `native_q8_1_bytes` (:2158–2161) — native q8 1 bytes calls std::size_t, validate_quant_shape
- `native_quantize_q8_1` (:2163–2175) — native quantize q8 1 [launch] calls dim3, launch_check, launch_pdl, static_cast, std::size_t
- `native_swiglu_quantize_q8_1` (:2177–2189) — native swiglu quantize q8 1 [launch] calls dim3, launch_check, launch_pdl, static_cast, std::size_t
- `native_q5_k_mmvq` (:2191–2215) — native q5 k mmvq [launch] calls launch_check, launch_multi, native_q5_k_mmvq_kernel, static_cast, std::invalid_argument
- `native_q5_k_f32` (:2217–2229) — native q5 k f32 calls native_q5_k_mmvq, native_quantize_q8_1, std::invalid_argument, validate_pointer, validate_shape
- `native_q2_0_mmvq` (:2231–2255) — native q2 0 mmvq [launch] calls launch_check, launch_multi, native_q2_0_mmvq_kernel, static_cast, std::invalid_argument
- `native_q2_0_f32` (:2257–2268) — native q2 0 f32 calls native_q2_0_mmvq, native_quantize_q8_1, std::invalid_argument, validate_pointer, validate_shape
- `native_q3_k_mmvq` (:2270–2294) — native q3 k mmvq [launch] calls launch_check, launch_multi, native_q3_k_mmvq_kernel, static_cast, std::invalid_argument
- `native_iq4_xs_mmvq` (:2296–2327) — native iq4 xs mmvq [launch] calls launch_check, launch_iq4_xs_mma, launch_multi, mmvq_mma_sms, native_iq4_xs_mmvq_kernel
- `native_q4_k_mmvq` (:2329–2353) — native q4 k mmvq [launch] calls launch_check, launch_multi, native_q4_k_mmvq_kernel, static_cast, std::invalid_argument
- `native_q6_k_mmvq` (:2355–2379) — native q6 k mmvq [launch] calls launch_check, launch_multi, native_q6_k_mmvq_kernel, static_cast, std::invalid_argument
- `native_q6_k_mmvq_rows` (:2381–2401) — native q6 k mmvq rows [launch] calls launch_check, native_q6_k_mmvq_rows_kernel, static_cast, std::invalid_argument, std::size_t
- `native_shexp_q6k_ok` (:2403–2407) — native shexp q6k ok
- `native_shexp_q6k` (:2409–2442) — native shexp q6k [launch] calls SHEXP_GU, grid, launch_check, mmvf_block_size, native_quantize_q8_1_kernel
- `native_q4_0_mmvq` (:2444–2447) — native q4 0 mmvq calls small_mmvq
- `native_q5_0_mmvq` (:2449–2452) — native q5 0 mmvq calls small_mmvq
- `native_q8_0_mmvq` (:2454–2457) — native q8 0 mmvq calls small_mmvq
- `native_q8_0_mmvq_heads` (:2459–2481) — native q8 0 mmvq heads [launch] calls dim3, launch_check, launch_pdl, static_cast, std::invalid_argument
- `native_q8_0_mmvq_segments` (:2483–2538) — native q8 0 mmvq segments [launch] calls dim3, launch_check, launch_pdl, mmvq_mma_sms, native_q8_0_mmvq
- `qc_mma` (:2560–2563) — device helper qc mma calls basalt::gpu::mma_m16n8k32_s32_s8
- Trivial group: `qc_copy16` (:2564) device helper qc copy16 calls basalt::gpu::cp_sync_16; `qc_copy8` (:2565) device helper qc copy8 calls basalt::gpu::cp_sync_8; `qc_ldsm_x4` (:2566) device helper qc ldsm x4 calls basalt::gpu::ldmatrix_x4; `qc_commit` (:2569) device helper qc commit; `qc_wait` (:2570) device helper qc wait.
- `qc_mma` (:2572–2576) — device helper qc mma calls asm
- Trivial group: `qc_copy16` (:2577) device helper qc copy16 calls __cvta_generic_to_shared, volatile; `qc_copy8` (:2580) device helper qc copy8 calls __cvta_generic_to_shared, volatile.
- `qc_ldsm_x4` (:2584–2588) — four 8 x 16-byte matrices of shared memory, lane L naming row L % 8 of matrix L / 8: an m16n8k32 int8 A fragment
- Trivial group: `qc_commit` (:2589) device helper qc commit calls volatile; `qc_wait` (:2590) device helper qc wait calls volatile; `qc_out` (:2593) device helper qc out calls tanhf.
- `native_q8p_chain_kernel` (:2610–2897) — kernel native q8p chain kernel [launch, LDS, barrier, gfx] calls __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32, __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12, __fadd_rn, __fmul_rn, __half2float
- `native_q8p_chain_gfx11_small_kernel` (:2905–2987) — Register-direct 1-warp (16 rows x up to 8 cols) gfx11 INT8 WMMA kernel: zero LDS weight staging, zero __syncthreads(), half-wave split 16B nontemporal weight loads + __shfl_xor(16) exchange. — [launch, LDS, gfx]
- `native_q8p_chain_gemv_kernel` (:2990–3072) — kernel native q8p chain gemv kernel [launch, gfx] calls DP4A, __builtin_nontemporal_load, __fadd_rn, __fmul_rn, __half2float
- `i8_stream16` (:3085–3100) — device helper i8 stream16 [gfx] calls __builtin_nontemporal_load, ext_vector_type, make_uint4, reinterpret_cast, volatile
- `launch_q8p_chain_as` (:3214–3227) — launch q8p chain as [launch, API] calls cudaFuncSetAttribute, cudaGetDevice, dim3, launch_pdl, load
- `sm_count` (:3230–3240) — The card's SMs, once per device — [API]
- `launch_q8p_chain` (:3246–3316) — The segments' (up to 3) rows for ncols columns, in the order above: 4 rows a block up to 3 columns, 32 x 8 up to 8, 32 x 16 up to 16, else the widest of 128 x 64, 64 x 64 and 64 x 32… — [launch, API, gfx]
- `native_q8_planes_mmvq` (:3320–3334) — native q8 planes mmvq calls launch_check, launch_q8p_chain, reinterpret_cast, static_cast, std::invalid_argument
- `native_q8_planes_mmvq_segments` (:3336–3354) — native q8 planes mmvq segments calls launch_check, launch_q8p_chain, reinterpret_cast, static_cast, std::invalid_argument
- `native_i8row_swiglu_down_supported` (:3405–3412) — native i8row swiglu down supported calls std::size_t
- `native_i8row_swiglu_down` (:3414–3448) — native i8row swiglu down [launch] calls dim3, launch_check, launch_pdl, native_i8row_swiglu_down_supported, reinterpret_cast
- `native_i8row_mmvq` (:3450–3609) — native i8row mmvq [launch] calls dim3, grid, iq_mmvq, iq_row_bytes, launch_check
- `native_i8row_mmvq_segments` (:3474–3491) — native i8row mmvq segments calls launch_check, launch_q8p_chain, reinterpret_cast, static_cast, std::invalid_argument
- `native_q8_0_mmvq_stream` (:3493–3510) — native q8 0 mmvq stream [launch] calls dim3, launch_check, launch_pdl, static_cast, std::invalid_argument
- `native_iq4_nl_mmvq` (:3512–3515) — native iq4 nl mmvq calls small_mmvq
- `native_mmvq_supported` (:3517–3522) — native mmvq supported
- `native_mmvq_weight_bytes` (:3524–3554) — native mmvq weight bytes calls iq_row_bytes, max, std::invalid_argument, std::length_error, std::size_t
- `native_mmvq` (:3556–3606) — native mmvq [launch] calls grid, iq_mmvq, launch_check, launch_pdl, native_i8row_mmvq

### `src/kernels/cuda/native_mmvq_mx.cu` — 15 functions, 549 lines

- `basalt::kernels::row_bytes` (:29–32) — device helper row bytes
- `basalt::kernels::device_sms` (:34–72) — device sms [API, gfx] calls cudaDeviceGetAttribute, cudaGetDevice, cudaGetLastError, cudaStreamGetDevice, cudaStreamIsCapturing
- `basalt::kernels::ld_cs_u4` (:75–77) — device helper ld cs u4 calls reinterpret_cast
- `basalt::kernels::ld_mx_u32` (:79–82) — device helper ld mx u32 calls __ldg, reinterpret_cast
- `basalt::kernels::ld_cs_u4` (:84–89) — device helper ld cs u4 calls volatile
- `basalt::kernels::ld_mx_u32` (:94–103) — Read-only weight load for MXFP8: wide blocks (16 or 32 warps, >= 4 superblocks per step) add a 256B L2 prefetch hint on the read-only path (without evict_first, so resident L2 data for…
- `basalt::kernels::mx_mmvq_rows_kernel` (:349–360) — Listed rows: column blockIdx.y's rows list[c * cap + i] for i < count[c] (16 a block), their logits into y[c * cap + i]. The list is padded with valid rows to a multiple of 16. — [launch, LDS]
- `basalt::kernels::launch` (:362–445) — launch [launch, API] calls constexpr, cudaGetErrorString, cudaGetLastError, device_sms, dim3
- `basalt::kernels::launch_pair` (:447–492) — launch pair [launch, API] calls cudaGetErrorString, cudaGetLastError, device_sms, dim3, grid
- `basalt::kernels::launch_grouped` (:494–519) — launch grouped [launch, API] calls cudaGetErrorString, cudaGetLastError, grid, launch_pdl, reinterpret_cast
- `basalt::kernels::native_mxfp8_mmvq` (:523–525) — native mxfp8 mmvq calls launch
- `basalt::kernels::native_mxfp8_mmvq_pair` (:527–530) — native mxfp8 mmvq pair calls launch_pair
- `basalt::kernels::native_mxfp8_mmvq_grouped` (:532–535) — native mxfp8 mmvq grouped calls launch_grouped
- `basalt::kernels::native_mxfp8_mmvq_rows` (:537–543) — native mxfp8 mmvq rows [launch] calls dim3, launch_pdl, std::invalid_argument
- `basalt::kernels::native_bf16_mmvq` (:545–547) — native bf16 mmvq calls launch

### `src/kernels/cuda/native_mmvq_wide_common.cuh` — 6 functions, 137 lines

- `basalt::kernels::detail::wide_load_int_b2` (:57–61) — device helper wide load int b2 calls int, static_cast, uint32_t
- `basalt::kernels::detail::wide_mma_s8` (:64–74) — device helper wide mma s8 [gfx] calls asm, basalt::gpu::mma_m16n8k32_s32_s8
- `basalt::kernels::detail::wide_part_smem_bytes` (:79–82) — Shared-memory partial buffer: [32 reference lanes][128 * NT_TOT slots], 0 padding, 0 bank conflicts on both warp writes (slot = (tt * 4 + f) * 32 + lane) and epilogue reads (slot = tid,…
- `basalt::kernels::detail::wide_reduce_epilogue` (:85–107) — Replays native_mmvq's exact warp_sum XOR butterfly (16, 8, 4, 2, 1) as lane 0 sees it.
- `basalt::kernels::detail::wide_device_sms` (:109–128) — wide device sms [API] calls cudaDeviceGetAttribute, cudaGetDevice, cudaGetLastError, load, store
- `basalt::kernels::detail::wide_launch_check` (:130–135) — wide launch check [API] calls cudaGetErrorString, cudaGetLastError, std::runtime_error, std::string

### `src/kernels/cuda/native_mmvq_wide_kquant.cu` — 6 functions, 464 lines

- `basalt::kernels::native_q6k_mma_wide_kernel` (:41–172) — kernel native q6k mma wide kernel [launch, LDS, barrier, gfx] calls __half2float, __low2float, __syncthreads, __trap, __vsubss4
- `basalt::kernels::decode_q45_scales` (:176–190) — device helper decode q45 scales calls int, int32_t, reinterpret_cast, uint16_t, uint32_t
- `basalt::kernels::kquant_wide_mutex` (:351–354) — kquant wide mutex
- `basalt::kernels::kquant_wide_mma_ready` (:356–401) — kquant wide mma ready [API] calls cudaDeviceGetAttribute, cudaFuncGetAttributes, cudaFuncSetAttribute, cudaGetDevice, cudaGetLastError
- `basalt::kernels::launch_q45k` (:403–432) — launch q45k [launch] calls dim3, launch_pdl, static_cast, std::size_t, unsigned
- `basalt::kernels::detail::launch_kquant_wide` (:438–461) — launch kquant wide [launch] calls dim3, kquant_wide_mma_ready, launch_pdl, launch_q45k, static_cast

### `src/kernels/cuda/native_mmvq_wide_q80.cu` — 4 functions, 222 lines

- `basalt::kernels::q80_wide_mutex` (:132–135) — q80 wide mutex
- `basalt::kernels::q80_wide_mma_ready` (:137–171) — q80 wide mma ready [API] calls cudaDeviceGetAttribute, cudaFuncGetAttributes, cudaFuncSetAttribute, cudaGetDevice, cudaGetLastError
- `basalt::kernels::detail::launch_q80_wide` (:177–208) — launch q80 wide [launch] calls dim3, launch_pdl, q80_wide_mma_ready, static_cast, std::size_t
- `basalt::kernels::native_mmvq_wide` (:212–220) — native mmvq wide calls detail::launch_kquant_wide, detail::launch_q80_wide

### `src/kernels/cuda/nvfp4_grouped_mma.cuh` — 19 functions, 494 lines

- `nvfp4_frag_s8` (:15–22) — device helper nvfp4 frag s8 calls __byte_perm, get_int_b4
- `mma_s8_k16` (:24–33) — device helper mma s8 k16 [gfx] calls asm, basalt::gpu::mma_m16n8k16_s32_s8
- `gu_mb_wait` (:61–63) — device helper gu mb wait calls basalt::gpu::mbar_wait, reinterpret_cast
- `tile_load` (:64–70) — device helper tile load calls basalt::gpu::mbar_arrive, reinterpret_cast
- Trivial group: `tile_prefetch` (:71) device helper tile prefetch; `gu_su` (:73) device helper gu su calls __cvta_generic_to_shared.
- `gu_mb_wait` (:74–77) — device helper gu mb wait [barrier] calls gu_su, volatile
- `tile_load` (:79–83) — thread 0: `bytes` from `src` into `dst`, completing on `bar` — [barrier]
- `tile_prefetch` (:85–87) — thread 0: `bytes` from `src` into L2
- `nv_cols_load` (:101–127) — device helper nv cols load [gfx] calls __float2half, __halves2half2, __ldg, __low2float, __low2half
- `nv_tile_mma` (:131–161) — A warp's sums of a tile's rows g and g + 8 (wra, wrb) against the first CU column tiles of x: step j is k = wp + 8 j, summed in acc[.][j % 4] (the per-tile stage's k = wp + 8 s + 32 m). — [gfx]
- `s8x2_half2` (:178–181) — device helper s8x2 half2 calls __halves2half2, __short2half_rn, reinterpret_cast
- `mx_cols_load` (:182–219) — device helper mx cols load [gfx] calls __float2half, __halves2half2, __ldg, __low2float, __low2half
- `mma_f16_k16` (:222–231) — device helper mma f16 k16 [gfx] calls asm, basalt::gpu::mma_m16n8k16_f32_f16
- `e4m3x2_half2` (:233–236) — two E4M3 codes (the low 16 bits) as an f16 pair, exactly
- `e2m1x2_half2` (:239–242) — two E2M1 codes (the low byte, the first in its low nibble) as an f16 pair, exactly (an f16 E2M1 value has a zero low byte: the high byte of magnitude m comes from a table, the sign from…
- `ue4m3_half2` (:245–249) — NVFP4's UE4M3 sub-block scale as nvfp4_scale_dev reads it, but whole (ggml halves it and doubles the codes), in both halves of an f16 pair: bit 7 ignored, 0x7F as 0
- `mx_tile_mma` (:256–319) — A warp's sums of a tile's rows g and g + 8 (wra, wrb) against the first CU column tiles of x: block u = wp + 8 j is two k16 MMAs from zero, then acc[.][j % 4] += (d_x * d_w) * that.… — [gfx]
- `expert_stream_stage` (:329–492) — n_ff 1152, rows n_embd, entries' destinations `ent`, out0 [dest][n_embd]). DEP: a programmatic dependent, its weights requested before the wait (they and the plan are ready before the… — [launch, LDS, barrier, gfx]

### `src/kernels/cuda/nvfp4_planes.cu` — 15 functions, 233 lines

- `basalt::kernels::nvfp4p::from_blocks_kernel` (:19–49) — One thread per (row, 64-value block): 32 code bytes re-paired, 4 scale bytes to their tile slots.
- `basalt::kernels::nvfp4p::to_blocks_kernel` (:52–67) — The inverse: one thread per (row, 64-value block).
- `basalt::kernels::nvfp4p::operator` (:74–78) — device helper operator calls __half2float, reinterpret_cast
- `basalt::kernels::nvfp4p::operator` (:83–86) — device helper operator calls __half, __half2float, __nv_cvt_fp8_to_halfraw
- `basalt::kernels::nvfp4p::amax_kernel` (:88–95) — kernel amax kernel [atomic] calls __float_as_uint, __shfl_xor_sync, atomicMax, fabsf, fmaxf
- `basalt::kernels::nvfp4p::gs_kernel` (:96–99) — kernel gs kernel calls __uint_as_float
- `basalt::kernels::nvfp4p::to_planes_kernel` (:100–130) — kernel to planes kernel calls __half, __half2float, __nv_cvt_float_to_fp8, __nv_cvt_fp8_to_halfraw, e2m1
- `basalt::kernels::nvfp4p::round_planes` (:131–139) — round planes [launch, API] calls amax_kernel, cudaMemsetAsync, gs_kernel, reinterpret_cast, to_planes_kernel
- `basalt::kernels::nvfp4p::ue4m3_f32` (:141–148) — device helper ue4m3 f32 calls __uint_as_float, static_cast, uint32_t
- `basalt::kernels::nvfp4p::to_bf16_kernel` (:150–170) — kernel to bf16 kernel calls bf16_from_f32, make_uint4, reinterpret_cast, scale_index, scale_offset
- `basalt::kernels::nvfp4p::to_bf16` (:173–185) — to bf16 [launch, API] calls basalt::log::error, cudaGetErrorString, cudaGetLastError, fits, std::exit
- `basalt::kernels::nvfp4p::to_blocks` (:187–200) — to blocks [launch, API] calls basalt::log::error, cudaGetErrorString, cudaGetLastError, fits, std::exit
- `basalt::kernels::nvfp4p::from_blocks` (:202–215) — from blocks [launch, API] calls basalt::log::error, cudaGetErrorString, cudaGetLastError, fits, from_blocks_kernel
- `basalt::kernels::nvfp4p::from_q8` (:217–223) — from q8 calls basalt::log::error, fits, round_planes, std::exit
- `basalt::kernels::nvfp4p::from_f8` (:225–231) — from f8 calls basalt::log::error, fits, round_planes, std::exit

### `src/kernels/cuda/philox.cuh` — 2 functions, 45 lines

- `basalt::kernels::philox4x32_round` (:21–32) — device helper philox4x32 round calls __umulhi
- `basalt::kernels::philox_uniform` (:35–43) — A uniform in [0, 1) from (seed, counter) on the stream `purpose`.

### `src/kernels/cuda/q6k_vhead.cu` — 32 functions, 781 lines

- ⚠ F18 `src/kernels/cuda/q6k_vhead.cu:211` — per-thread volatile read before barrier

- Trivial group: `basalt::kernels::v_xblk` (:53) device helper v xblk; `basalt::kernels::v_quads` (:54) device helper v quads; `basalt::kernels::v_warps` (:55) device helper v warps calls v_quads; `basalt::kernels::vtiles` (:56) device helper vtiles; `basalt::kernels::vlevels_bytes` (:57) device helper vlevels bytes calls v_quads, vtiles.
- `basalt::kernels::warp_sum` (:59–63) — device helper warp sum calls __shfl_xor_sync
- `basalt::kernels::load_b2` (:66–69) — the 16-bit loads of native_mmvq's load_int_b2: blocks are only two-byte aligned
- `basalt::kernels::q6_load` (:77–86) — device helper q6 load calls __half2float, load_b2
- `basalt::kernels::q6_apply` (:89–102) — a column in shared memory: per q8_1 block b and position p (0..7), {q[p], the block's scale as float}
- `basalt::kernels::q6k_row_one` (:105–118) — One row's logit by one warp in native_mmvq's exact 4-warp order (warp v owns kbx = v, v + 4, ...).
- `basalt::kernels::mma_s8` (:120–129) — device helper mma s8 [gfx] calls asm, basalt::gpu::mma_m16n8k32_s32_s8
- `basalt::kernels::q6k_vproxy_pack_kernel` (:135–166) — Copy layout, per tile of 16 rows and quad q of 32-weight groups (groups 4q..4q+3): one uint4 of levels per lane of an m16n8k32 A fragment (word k: group 4q+k), then per row pair (g, g +… — [atomic]
- `basalt::kernels::emit_vscore_max` (:169–178) — Flush one disjoint chunk of tiles' column maxima (16 lanes per column) into the histogram and reset vmax. — [atomic]
- `basalt::kernels::q6k_vscore_kernel` (:184–337) — Approximate logits of every row into y, persistent blocks of WARPS warps (4 for BPR=10, 8 for BPR=20); warp w holds groups 20w..20w+19 of every tile (its column fragments stay in… — [LDS, atomic, barrier]
- `basalt::kernels::emit_vscore_wide_max` (:340–353) — Flush one disjoint chunk of tiles' column maxima across all 8-column slabs into the histogram and reset vmax_s. — [atomic]
- `basalt::kernels::q6k_vscore_wide_kernel` (:358–518) — Approximate logits for 9..kQ6kVheadMaxCols columns: reads the 2-bit proxy tiles once per block (keeping cw[5]/cs[5] in registers) and sweeps 8-column slabs over L2-resident x_q8_1, using… — [LDS, atomic, barrier]
- `basalt::kernels::q6k_vrescore_kernel` (:525–602) — 4 rows and lists its rows in shared memory in slabs of up to 8 columns (keeping shared memory within 96 KiB for any ncols <= kQ6kVheadMaxCols); whenever another scan step could overflow… — [LDS, atomic, barrier]
- `basalt::kernels::vscore_wide_smem` (:604–607) — vscore wide smem calls v_xblk
- `basalt::kernels::vrescore_smem` (:613–616) — vrescore smem calls v_xblk
- `basalt::kernels::cur_device` (:619–627) — cur device [API] calls basalt::log::error, cudaGetDevice, std::abort
- `basalt::kernels::vhead_mutex` (:629–632) — vhead mutex
- `basalt::kernels::vscore_grid` (:636–650) — One grid size for every column count: the blocks' rows, so their maxima and the thresholds, and with them which rows are exact, do not depend on the window's width. — [API]
- `basalt::kernels::vscore_launch` (:652–660) — vscore launch [launch] calls dim3, launch_pdl, v_warps, vlevels_bytes, vscore_grid
- `basalt::kernels::vscore_wide_launch` (:662–670) — vscore wide launch [launch] calls dim3, launch_pdl, v_warps, vlevels_bytes, vscore_grid
- `basalt::kernels::vhead_dispatch` (:672–716) — vhead dispatch [launch, API] calls basalt::log::error, constexpr, cudaDeviceGetAttribute, cudaFuncSetAttribute, cudaGetErrorString
- `basalt::kernels::vproxy_pack_dispatch` (:718–724) — vproxy pack dispatch [launch, API] calls cudaMemsetAsync, v_xblk, vlevels_bytes
- `basalt::kernels::vhead_bpr` (:726–730) — vhead bpr
- `basalt::kernels::q6k_vproxy_bytes` (:734–738) — q6k vproxy bytes calls v_quads, vhead_bpr, vlevels_bytes, vtiles
- `basalt::kernels::q6k_vproxy_pack` (:740–754) — q6k vproxy pack [API] calls basalt::log::error, cudaGetErrorString, cudaGetLastError, std::exit, vhead_bpr
- `basalt::kernels::q6k_vhead_scratch_bytes` (:756–756) — q6k vhead scratch bytes
- `basalt::kernels::q6k_vhead_supported` (:758–761) — q6k vhead supported calls vhead_bpr
- `basalt::kernels::q6k_vhead` (:763–779) — q6k vhead [API] calls basalt::log::error, cudaGetErrorString, cudaGetLastError, q6k_vhead_supported, std::exit

### `src/kernels/cuda/q80_screen.cu` — 25 functions, 656 lines

- `basalt::kernels::warp_sum` (:38–42) — device helper warp sum calls __shfl_xor_sync
- `basalt::kernels::q80_word` (:45–48) — A Q8_0 word of a block's codes (the blocks are 2-byte aligned).
- `basalt::kernels::q80_screen_pack_kernel` (:52–72) — One thread per 32-weight group: the group's Q8_0 values fitted into the copy. PL: the head's rows are in bit planes (q80p.cuh), read back to the same codes.
- `basalt::kernels::q80_screen_score_kernel` (:74–81) — kernel q80 screen score kernel [LDS] calls px::score_tile
- `basalt::kernels::q80_row_load` (:95–116) — device helper q80 row load calls __half2float, constexpr, q80_word, q80p::codes, q80p::load_quarter
- `basalt::kernels::q80_row_dot` (:119–141) — xe: per q8_1 block b and word pair p (0..3), {q[2p], q[2p + 1], the block's scale as float}
- Trivial group: `basalt::kernels::load` (:149) device helper load calls q80_row_load; `basalt::kernels::dot` (:152) device helper dot calls q80_row_dot; `basalt::kernels::load` (:157) device helper load calls q80p::row_bytes, q80p::row_load, reinterpret_cast.
- `basalt::kernels::dot` (:160–164) — device helper dot calls q80p::row_dot
- `basalt::kernels::q80_screen_final_kernel` (:169–212) — One block: the rows near the best approximate score are scored exactly (a warp per row, two rows in flight), the exact best is the pick. — [LDS, barrier]
- `basalt::kernels::q80_screen_score_cols_kernel` (:228–388) — P (the 2-bit codes against the column's int8 values) is an int8 MMA, exact; the float chain per (row, column) takes the groups in order, as the DP4A form did. A fragments: row = lane / 4… — [LDS, barrier, gfx]
- `basalt::kernels::q80_screen_topk_kernel` (:403–519) — Column blockIdx.x: the candidates within kTopWide of its best approximate score (the kTopCand best of them when more qualify, by px::cand_key), each scored exactly with native_mmvq's… — [LDS, atomic, barrier]
- `basalt::kernels::check` (:521–527) — check [API] calls basalt::log::error, cudaGetErrorString, cudaGetLastError, std::exit
- `basalt::kernels::check_planes` (:529–534) — check planes calls basalt::log::error, std::exit
- `basalt::kernels::check_width` (:536–541) — check width calls basalt::log::error, q80_screen_supported, std::exit
- Trivial group: `basalt::kernels::q80_screen_supported` (:545) q80 screen supported; `basalt::kernels::q80_screen_bytes` (:547) q80 screen bytes calls px::bytes; `basalt::kernels::q80_screen_scratch_bytes` (:549) q80 screen scratch bytes calls px::scratch_bytes.
- `basalt::kernels::q80_screen_pack` (:551–567) — q80 screen pack [launch, API] calls check, check_planes, check_width, cudaMemsetAsync, px::bytes
- `basalt::kernels::launch_top1` (:570–585) — launch top1 [launch] calls const_cast, dim3, launch_pdl, px::scales, px::tiles
- `basalt::kernels::q80_screen_top1` (:589–601) — q80 screen top1 calls check, check_planes, check_width, launch_top1
- `basalt::kernels::q80_screen_topk_scratch_bytes` (:603–605) — q80 screen topk scratch bytes calls px::tiles
- `basalt::kernels::score_grid` (:608–616) — The grid of a score launch: as many blocks as the card holds at once (each walks tiles), or one a tile when fewer. — [API]
- `basalt::kernels::q80_screen_topk` (:618–654) — q80 screen topk [launch] calls basalt::log::error, check, check_planes, check_width, const_cast

### `src/kernels/cuda/q8_mma.cu` — 43 functions, 1067 lines

- ⚠ F08 `src/kernels/cuda/q8_mma.cu:662` — unchecked FuncSetAttribute

- Trivial group: `basalt::kernels::q8mma::bf16_lo_f32` (:31) device helper bf16 lo f32 calls __uint_as_float; `basalt::kernels::q8mma::bf16_hi_f32` (:32) device helper bf16 hi f32 calls __uint_as_float.
- `basalt::kernels::q8mma::f32_to_bf16_rn_bits` (:33–36) — device helper f32 to bf16 rn bits calls __float_as_uint, static_cast
- `basalt::kernels::q8mma::pack_bf16_pair` (:37–40) — device helper pack bf16 pair calls f32_to_bf16_rn_bits, static_cast
- `basalt::kernels::q8mma::q8_gemv_gfx12_kernel` (:43–166) — Fast Wave32 vectorized GEMV for small token counts (T <= 8): 4 waves/block, 1 wave per output row. Coalesced 256B int8 loads (8 codes/lane) + coalesced 512B BF16 activation loads (8… — [gfx]
- `basalt::kernels::q8mma::q8_wmma_gfx12_kernel` (:170–310) — Native gfx1201 BF16 WMMA v2 kernel for T > 8: BM = 64 weight rows, BN_TILE in {16, 32, 64} tokens, BK = 64, 4 warps (128 threads). Passes A = sb (tokens), B = sa (weights) so output… — [LDS, barrier, gfx]
- `basalt::kernels::q8mma::pack_segs` (:319–324) — pack segs
- `basalt::kernels::q8mma::is_gfx12_device` (:325–335) — is gfx12 device [API, gfx] calls cudaGetDevice, hipGetDeviceProperties, std::strncmp
- `basalt::kernels::q8mma::launch_gemv` (:336–343) — launch gemv [launch, gfx] calls grid, pack_segs, q8_gemv_gfx12_kernel
- `basalt::kernels::q8mma::launch_gemv_tiles` (:344–359) — launch gemv tiles [launch, gfx] calls grid, pack_segs, q8_gemv_gfx12_kernel
- `basalt::kernels::q8mma::launch_wmma` (:360–367) — launch wmma [launch, gfx] calls grid, pack_segs, q8_wmma_gfx12_kernel
- `basalt::kernels::q8mma::takes` (:369–371) — takes
- `basalt::kernels::q8mma::run` (:372–382) — run [gfx] calls is_gfx12_device, launch_gemv, launch_gemv_tiles, launch_wmma
- Trivial group: `basalt::kernels::q8mma::swizzle_xor_64` (:388) device helper swizzle xor 64; `basalt::kernels::q8mma::cp_async_cg` (:390) device helper cp async cg calls basalt::gpu::cp_sync_masked_16; `basalt::kernels::q8mma::cp_commit` (:393) device helper cp commit; `basalt::kernels::q8mma::cp_wait_all` (:394) device helper cp wait all; `basalt::kernels::q8mma::ldmatrix_x4` (:395) device helper ldmatrix x4; `basalt::kernels::q8mma::ldmatrix_x2` (:398) device helper ldmatrix x2; `basalt::kernels::q8mma::mma_bf16` (:401) device helper mma bf16 calls basalt::gpu::mma_m16n8k16_f32_bf16; `basalt::kernels::q8mma::smem_addr` (:405) device helper smem addr calls __cvta_generic_to_shared; `basalt::kernels::q8mma::cp_async_cg` (:406) device helper cp async cg calls smem_addr, volatile; `basalt::kernels::q8mma::cp_commit` (:409) device helper cp commit calls volatile; `basalt::kernels::q8mma::cp_wait_all` (:410) device helper cp wait all calls volatile.
- `basalt::kernels::q8mma::ldmatrix_x4` (:411–415) — device helper ldmatrix x4 calls smem_addr, volatile
- `basalt::kernels::q8mma::ldmatrix_x2` (:416–418) — device helper ldmatrix x2 calls smem_addr, volatile
- `basalt::kernels::q8mma::mma_bf16` (:419–424) — device helper mma bf16 calls volatile
- `basalt::kernels::q8mma::q8_a16_mma_kernel` (:456–649) — kernel q8 a16 mma kernel [LDS, barrier] calls __floats2bfloat162_rn, __half2float, __syncthreads, __ushort_as_half, constexpr
- `basalt::kernels::q8mma::launch` (:658–676) — launch [launch, API] calls cudaFuncSetAttribute, dim3, grid, launch_pdl, reinterpret_cast
- `basalt::kernels::q8mma::cp_async_ca16` (:716–722) — device helper cp async ca16 [gfx] calls basalt::gpu::cp_sync_masked_16, smem_addr, volatile
- `basalt::kernels::q8mma::i8x2_bf16x2` (:723–726) — device helper i8x2 bf16x2 calls __floats2bfloat162_rn, reinterpret_cast
- `basalt::kernels::q8mma::q8_sliced_kernel` (:728–909) — kernel q8 sliced kernel [LDS, barrier, gfx] calls __half2float, __ldg, __shfl_sync, __syncthreads, __ushort_as_half
- `basalt::kernels::q8mma::launch_sliced` (:911–931) — launch sliced [launch, API] calls cudaFuncSetAttribute, dim3, grid, launch_pdl, reinterpret_cast
- `basalt::kernels::q8mma::whole_tiles` (:934–938) — ninfer's tables for few tokens (Sliced<capacity, k warps, min blocks, staged scales>)
- `basalt::kernels::q8mma::split_small` (:940–948) — linear_split/q8/shapes/n2560_k2048.cu
- `basalt::kernels::q8mma::swiglu_small` (:950–959) — linear_split/q8/shapes/n12288_k2048.cu (gate and up)
- `basalt::kernels::q8mma::add_small` (:961–983) — linear_add/q8/shapes/n2048_k4096.cu (o) and n2048_k6144.cu (down)
- `basalt::kernels::q8mma::fc_small` (:985–996) — linear_projection/q8/shapes/n2048_k10240.cu (the taps' fc)
- `basalt::kernels::q8mma::split` (:999–1008) — linear_split/q8/shapes/n6144_k2048.cu above 96 tokens
- `basalt::kernels::q8mma::swiglu` (:1011–1029) — linear_swiglu/q8/shapes/n12288_k2048.cu above 48 tokens
- `basalt::kernels::q8mma::takes` (:1033–1043) — takes
- `basalt::kernels::q8mma::dispatch` (:1046–1058) — dispatch calls add_small, fc_small, launch, split, split_small
- `basalt::kernels::q8mma::run` (:1061–1063) — run calls dispatch

### `src/kernels/cuda/quantize_act.cu` — 11 functions, 287 lines

- `basalt::kernels::quantize_q8_0_kernel` (:43–73) — kernel quantize q8 0 kernel calls f16_from_f32, fabsf, fmaxf, rint
- `basalt::kernels::quantize_q8_0_scaled_warp_kernel` (:79–102) — The hit path's quantizer, a warp per block (a lane per value). It writes the same 34-byte block_q8_0 layout as quantize_q8_0 plus a parallel fp32 scale array carrying the scale…
- `basalt::kernels::dequant_q8_0_kernel` (:104–113) — kernel dequant q8 0 kernel calls f32_from_f16
- `basalt::kernels::nearest_int_dev` (:129–134) — The magic number is 1.5 * 2^23: adding it forces the mantissa's integer part into the low bits, and the mask/subtract recover it. The reason it is transcribed and not written as `rintf`…
- `basalt::kernels::quantize_q8_K_kernel` (:136–183) — kernel quantize q8 K kernel calls __fmul_rn, fabsf, min, nearest_int_dev
- `basalt::kernels::dequant_q8_K_kernel` (:185–195) — kernel dequant q8 K kernel calls memcpy
- `basalt::kernels::quantize_q8_0` (:199–215) — quantize q8 0 [launch, API] calls basalt::log::error, cudaDeviceSynchronize, cudaGetErrorString, cudaGetLastError, quantize_q8_0_kernel
- `basalt::kernels::quantize_q8_0_scaled` (:220–239) — Writes the same 34-byte `block_q8_0` layout as `quantize_q8_0`, plus `scales[n/32]` carrying the fp32 `s` the CPU path used - so a hit can be computed with the CPU's multiplier instead… — [launch, API]
- `basalt::kernels::dequant_q8_0` (:241–253) — dequant q8 0 [launch, API] calls basalt::log::error, cudaDeviceSynchronize, cudaGetErrorString, cudaGetLastError, dequant_q8_0_kernel
- `basalt::kernels::quantize_q8_K` (:255–271) — quantize q8 K [launch, API] calls basalt::log::error, cudaDeviceSynchronize, cudaGetErrorString, cudaGetLastError, quantize_q8_K_kernel
- `basalt::kernels::dequant_q8_K` (:273–285) — dequant q8 K [launch, API] calls basalt::log::error, cudaDeviceSynchronize, cudaGetErrorString, cudaGetLastError, dequant_q8_K_kernel

### `src/kernels/cuda/route_tail_skip.cu` — 2 functions, 55 lines

- `basalt::kernels::route_tail_skip_kernel` (:14–39) — One block, one thread per window entry. — [LDS, atomic, barrier]
- `basalt::kernels::route_tail_skip` (:43–53) — route tail skip [launch, API] calls basalt::log::error, cudaGetErrorString, cudaGetLastError, route_tail_skip_kernel, std::exit

### `src/kernels/cuda/router.cu` — 19 functions, 539 lines

- ⚠ F31 `src/kernels/cuda/router.cu:245` — shared candidate-list capacity unasserted

- `basalt::kernels::warp_sum` (:43–47) — device helper warp sum calls __shfl_xor_sync
- `basalt::kernels::load_w4` (:49–51) — device helper load w4 calls reinterpret_cast
- `basalt::kernels::load_w4` (:52–56) — device helper load w4 calls __uint_as_float, make_float4, reinterpret_cast
- `basalt::kernels::router_logits_row` (:60–100) — Stage: one gate row against up to kMaxTok token vectors. The row is loaded once into registers, each thread owns fixed columns, and the warp and block sums run in a fixed order for every… — [launch, barrier]
- `basalt::kernels::router_logits_kernel` (:102–112) — kernel router logits kernel [LDS] calls min, router_logits_row
- `basalt::kernels::router_logits_xreg_stage` (:117–177) — The same logits, MT token vectors held in registers per thread while sweeping e_per_block gate rows from L2: x is read once (or a few times for smaller T) instead of once per small… — [barrier]
- `basalt::kernels::router_logits_xreg_kernel` (:179–186) — kernel router logits xreg kernel [LDS] calls router_logits_xreg_stage
- `basalt::kernels::sqrt_softplus` (:188–191) — device helper sqrt softplus calls expf, logf, sqrtf
- `basalt::kernels::score` (:193–195) — device helper score calls expf, sqrt_softplus
- `basalt::kernels::router_select_token` (:212–283) — equal and a lower index); ranks below k are the selection, in rank order. The k-th largest warp maximum bounds the k-th score from below (k distinct experts reach it), so only experts at… — [atomic, barrier]
- `basalt::kernels::router_select_kernel` (:285–295) — kernel router select kernel [launch, LDS] calls pdl_launch_dependents, pdl_wait, router_select_token
- `basalt::kernels::router_logits_2304_kernel` (:300–359) — G gate rows per block for n_embd == 2304 (576 float4s = 2 * 256 + 64) with PDL overlap: a block reads its tokens' activations once for G rows (2 for a decode window, 8 for a batch… — [launch, LDS, barrier]
- `basalt::kernels::router_select_warp_kernel` (:363–448) — Warp-register Top-k router selection for NE in {128, 256} (4 warps = 4 tokens per block, zero barriers): bitwise identical to router_select_kernel, with or without a bias, the softmax… — [launch]
- `basalt::kernels::router_logits_impl` (:450–494) — router logits impl [launch] calls constexpr, dim3, grid, launch_pdl, router_logits_xreg_kernel
- `basalt::kernels::router_logits` (:498–500) — router logits calls router_logits_impl
- `basalt::kernels::router` (:502–506) — router calls router_logits, router_select
- `basalt::kernels::router_logits_bf16` (:508–510) — router logits bf16 calls router_logits_impl
- `basalt::kernels::router_bf16` (:512–516) — router bf16 calls router_logits_bf16, router_select
- `basalt::kernels::router_select` (:518–537) — router select [launch, API] calls cudaStreamSynchronize, dim3, launch_pdl, std::invalid_argument

### `src/kernels/cuda/row_norm.cu` — 12 functions, 211 lines

- ⚠ F10 `src/kernels/cuda/row_norm.cu:182` — unchecked launches, missing n_tokens guard

- `basalt::kernels::warp_sum` (:18–22) — device helper warp sum calls __shfl_xor_sync
- `basalt::kernels::rms_scale_store` (:26–56) — Stage: normalise the row held in v (this thread's float4 columns threadIdx.x + c*kThreads) and write it. The sum of squares runs warp then block in a fixed order. — [barrier]
- `basalt::kernels::rms_norm_rows_kernel` (:58–71) — kernel rms norm rows kernel [LDS] calls reinterpret_cast, rms_scale_store
- `basalt::kernels::hc_pre_rms_norm_kernel` (:75–103) — Stage: collapse the four hyper-connection streams of one token with pre[0..3] (the arithmetic of hc_pre), store the collapsed row, and normalise it. — [LDS]
- `basalt::kernels::layernorm_affine_rows_kernel` (:106–124) — One thread a row, in double and in index order: the arithmetic of the host loop this replaced, term for term.
- `basalt::kernels::block_total` (:126–135) — device helper block total [barrier] calls __syncthreads, warp_sum
- `basalt::kernels::layernorm_rows_kernel` (:137–174) — kernel layernorm rows kernel [LDS] calls block_total, fmaf, make_float4, reinterpret_cast, rsqrtf
- `basalt::kernels::check_geometry` (:176–178) — check geometry calls std::invalid_argument
- `basalt::kernels::rms_norm_rows` (:182–186) — rms norm rows [launch, API] calls check_geometry, cudaStreamSynchronize, rms_norm_rows_kernel
- `basalt::kernels::hc_pre_rms_norm` (:188–193) — hc pre rms norm [launch, API] calls check_geometry, cudaStreamSynchronize, hc_pre_rms_norm_kernel
- `basalt::kernels::layernorm_rows` (:195–201) — layernorm rows [launch, API] calls check_geometry, cudaStreamSynchronize, layernorm_rows_kernel
- `basalt::kernels::layernorm_affine_rows` (:203–209) — layernorm affine rows [launch, API] calls cudaStreamSynchronize, layernorm_affine_rows_kernel, std::invalid_argument

### `src/kernels/cuda/sampler.cu` — 61 functions, 2223 lines

- ⚠ F22 `src/kernels/cuda/sampler.cu:688` — __trap on k > kSelMax; scratch alloc in token path

- `basalt::kernels::row_counter` (:56–58) — device helper row counter
- `basalt::kernels::history_count` (:64–68) — `count_in_history` and the penalty application, transcribed from `llama_sampler_penalties_apply`. The repeat penalty MULTIPLIES for non-positive logits and DIVIDES for positive ones -…
- `basalt::kernels::apply_penalties` (:70–76) — device helper apply penalties
- `basalt::kernels::token_allowed` (:78–80) — device helper token allowed
- `basalt::kernels::masked_logit` (:82–85) — device helper masked logit calls __int_as_float, token_allowed
- `basalt::kernels::sampler_greedy_kernel` (:99–166) — /// /// **THE TIE RULE IS THE WHOLE CORRECTNESS ARGUMENT.** A serial scan walks `v` ascending with `if (s > bv)`, so /// the LOWEST index wins a tie. Each thread keeps that rule over its… — [LDS, atomic, barrier]
- Trivial group: `basalt::kernels::am_take` (:189) device helper am take; `basalt::kernels::am_merge` (:192) device helper am merge.
- `basalt::kernels::sampler_greedy_cluster_kernel` (:197–253) — grid (kAmCtas, n_tokens), cluster (kAmCtas, 1, 1), kAmThreads threads — [LDS, barrier]
- `basalt::kernels::sampler_greedy_top_prob_cluster_kernel` (:258–334) — The cluster argmax above, then on CTA 0 the pick's probability with row_top_prob_kernel's arithmetic in its order (kAmThreads threads, the same strided sums, warp tree and serial… — [LDS, barrier]
- Trivial group: `basalt::kernels::sampled_k` (:348) the list length: top_k as given, 0 (off) the whole vocabulary, never more than the vocabulary; `basalt::kernels::take_first` (:353) (bv, bi) <- the first of (bv, bi) and (ov, oi) in the selection order.
- `basalt::kernels::warp_first` (:360–367) — The first of the warp's 32 candidates, left in EVERY lane. An XOR butterfly is exact here: "the first of two" is associative and commutative in a strict total order (two lanes never hold…
- `basalt::kernels::drawn_pick` (:373–403) — Row t's token under a drawn draft (one thread, after the row's final distribution: prob(i) for ids[0 .. n), n > 0): the draft kept with probability min(1, p(d) / q(d)) on the keep…
- `basalt::kernels::tail_list_filters` (:415–490) — exceeds z - koboldcpp compares against z, llama.cpp against 1 - z (sample_tail_free); typical re-orders by \|shifted score\| and keeps the smallest set holding typical_p of the original…
- `basalt::kernels::tail_xtc` (:496–523) — XTC (llama_sample_xtc_apply): with chance xtc_prob, drop the top tokens at or above xtc_thresh and keep the tail below it (an anti-repetition cut; the survivors stay in the list's…
- `basalt::kernels::tail_temp_stage` (:531–565) — koboldcpp's dynamic temperature replacing that scale when its range is set (temp' = low + (high - low) * (the survivors' normalized softmax entropy)^exp, sample_entropy), then the…
- `basalt::kernels::sampler_one_block_kernel` (:656–730) — kernel sampler one block kernel [LDS, atomic, barrier] calls __int_as_float, __shfl_down_sync, __syncthreads, __trap, apply_penalties
- `basalt::kernels::warp_merge_lists` (:747–786) — Merge `nl` (<= 64) lists of `k` candidates - list L at `lists[L * stride]`, each in the selection order and padded with sentinels - into their first `k`: `sink(i, value, id)` runs in…
- `basalt::kernels::sampler_split_part_kernel` (:793–872) — loads its 1,024 penalised logits once into registers (lane + 32 j: every load is one coalesced 128-byte line) and runs `k` warp-argmax rounds over them with the threshold of… — [LDS, atomic, barrier]
- `basalt::kernels::sampler_split_merge_kernel` (:876–893) — **SPLIT STAGE 2: ONE WARP PER ROW MERGES THE BLOCK LISTS, THEN RUNS THE TAIL.** The row's lists (at most 64 x 64 entries, 32 KB) are copied to shared memory, merged into the row's top_k… — [LDS]
- `basalt::kernels::sampler_fused_kernel` (:901–1003) — order is a strict total order, so a block's list does not depend on how its logits are cut among warps), writes it to `cand`, and counts itself done in `done[t]`. The row's last block to… — [LDS, atomic, barrier]
- Trivial group: `basalt::kernels::cand_first` (:1020) branch-free: a short-circuit `\|\|` compiles to a divergent branch around every compare-exchange; `basalt::kernels::cand_shfl_xor` (:1024) device helper cand shfl xor calls __shfl_xor_sync.
- `basalt::kernels::cand_exchange` (:1029–1032) — one compare-exchange step against the lane `stride` away: the lane keeps the first of the pair when `keep_first`
- `basalt::kernels::warp_sort32` (:1035–1047) — the warp's 32 pairs (one per lane) sorted in the selection order: lane i holds the i-th
- `basalt::kernels::warp_merge32` (:1051–1058) — the first 32 of two sorted lists, sorted: the first of a[i] and b[31 - i] keeps the union's first 32 as a bitonic sequence, which the half-cleaners then sort
- `basalt::kernels::warp_merge_tree` (:1061–1069) — the first 32 of `n` (a power of two, <= 16) sorted lists, by a tree of merges
- `basalt::kernels::tail_pair_sync` (:1080–1080) — device helper tail pair sync [barrier] calls __syncthreads
- `basalt::kernels::tail_pair_sync` (:1082–1082) — device helper tail pair sync [barrier] calls volatile
- `basalt::kernels::warp_sort32_values` (:1095–1107) — the warp's 32 values sorted, largest first (values only: no NaN reaches here)
- `basalt::kernels::cand_live` (:1109–1111) — device helper cand live calls __int_as_float
- `basalt::kernels::warp_first_k` (:1118–1161) — leave pairs out, which no caller reads (the first k of a union are within the first k of each part). With the lane maxima sorted, the smallest j whose maximum has at least k live pairs…
- `basalt::kernels::ordered_scan` (:1166–1184) — The ordered running sum acc_i = (..((0 + a[0]) + a[1]) ..) + a[i] over i < n (n <= 32), each term added in turn: `at(i, acc_i)` sees every value, and a true return stops the scan after…
- `basalt::kernels::sampled_tail_pair` (:1193–1273) — cumulative scan in the same order (on lane 0 of warp 0), the same correctly rounded quotients. Only where the work waits changes: warp 0 alone runs the list filters, top_p, min_p, the… — [gfx]
- `basalt::kernels::sampler_sort_kernel` (:1280–1381) — 256 penalised logits (`warp_first_k`), warp 0 merges the 16 warp lists into the block's and writes it to `cand` (32 entries per block). The row's last block (counted in `done[t]`, reset… — [LDS, atomic, barrier, gfx]
- `basalt::kernels::stream_capturing` (:1385–1393) — A stream being captured into a graph must not reach `split_scratch` (cudaMalloc): it gets the one-block kernel, which needs no memory of its own. The legacy stream cannot be captured. — [API]
- `basalt::kernels::split_scratch` (:1403–1459) — and freeing it would need a sync that proves nothing about that thread. Doubling keeps a slot's retired buffers smaller than its live one, so a slot holds twice the cap at most. nullptr… — [API, alloc]
- `basalt::kernels::wide_key` (:1489–1495) — device helper wide key calls __float_as_uint, __int_as_float
- `basalt::kernels::wide_value` (:1497–1500) — device helper wide value calls __uint_as_float
- `basalt::kernels::sampler_wide_keys_kernel` (:1504–1550) — Each row's penalised logits as sort keys, and their ids: grid (blocks of 4,096 logits, rows), the penalties and the bias as the split kernels apply them. Block 0 of a row also clears its… — [LDS, atomic, barrier]
- `basalt::kernels::wide_kept` (:1552–1556) — device helper wide kept
- `basalt::kernels::sampler_wide_terms_kernel` (:1562–1586) — One pass's terms and chunk sums: grid (kWideChunks / kWideTermChunks, rows) x kWideTermThreads, block b the chunks b * kWideTermChunks.. of the pass's length (pass 1: the list, k; pass… — [barrier]
- `basalt::kernels::sampler_wide_scan_kernel` (:1590–1620) — The chunk sums' fixed tree: grid (rows) x 1024 threads; each chunk's prefix (the chunk sums before it) into `pre`, the total into the row's state. — [LDS, barrier]
- `basalt::kernels::sampler_wide_search_kernel` (:1625–1676) — One pass's search: grid (32, rows) x 32 threads over the same chunks as its terms. Pass 1: the first entry whose cumulative value reaches top_p S, and (min_p) the first entry under the… — [atomic]
- `basalt::kernels::sampler_wide_out_kernel` (:1679–1752) — The picks and the query probabilities: one thread per row.
- `basalt::kernels::wide_set_bytes` (:1779–1791) — A set's bytes for `n_vocab` entries; `temp`: one sort's storage (256-byte rounded). 0 when the sort cannot size itself. — [API]
- `basalt::kernels::wide_buffers` (:1793–1875) — wide buffers [API, alloc] calls back, cudaEventCreateWithFlags, cudaGetDevice, cudaGetLastError, cudaMalloc
- `basalt::kernels::sample_wide` (:1877–1946) — sample wide [launch, API] calls basalt::log::error, cub::DeviceRadixSort::SortPairs, cudaEventRecord, cudaEventRecordWithFlags, cudaGetErrorString
- `basalt::kernels::sampler_wide_bytes` (:1950–1953) — sampler wide bytes calls wide_set_bytes
- `basalt::kernels::sampler_wide_reserve` (:1955–1958) — sampler wide reserve calls wide_buffers
- `basalt::kernels::sample_greedy_cluster` (:1960–2006) — sample greedy cluster [API] calls basalt::log::error, cudaDeviceGetAttribute, cudaFuncGetAttributes, cudaGetDevice, cudaGetErrorString
- `basalt::kernels::sample_greedy_top_prob` (:2008–2055) — sample greedy top prob [API] calls basalt::log::error, cudaDeviceGetAttribute, cudaFuncGetAttributes, cudaGetDevice, cudaGetErrorString
- `basalt::kernels::sample_tokens` (:2057–2060) — sample tokens calls sample_tokens_probe
- `basalt::kernels::ensure_dynamic_smem` (:2070–2085) — ensure dynamic smem [API] calls cudaFuncSetAttribute, cudaGetDevice, cudaGetLastError, lock
- `basalt::kernels::sample_tokens_impl` (:2087–2148) — sample tokens impl [launch, API] calls basalt::log::error, cudaDeviceSynchronize, cudaGetErrorString, cudaGetLastError, ensure_dynamic_smem
- `basalt::kernels::sample_rows_supported` (:2152–2161) — sample rows supported calls sampled_k, stream_capturing
- `basalt::kernels::rows_params_device` (:2165–2181) — the params' device copy, one per (device, stream) like the split's scratch; never freed — [API, alloc]
- `basalt::kernels::sample_rows_sorted` (:2184–2209) — sample rows sorted [launch, API] calls basalt::log::error, cudaGetErrorString, cudaGetLastError, cudaMemcpyAsync, dim3
- `basalt::kernels::sample_tokens_probe` (:2211–2215) — sample tokens probe calls sample_tokens_impl
- `basalt::kernels::sample_tokens_split` (:2217–2221) — sample tokens split calls sample_tokens_impl

### `src/kernels/cuda/wait_abort.cu` — 7 functions, 145 lines

- ⚠ F24 `src/kernels/cuda/wait_abort.cu:1` — clear/release race; 16-device cap

- `basalt::kernels::wait_abort_try_init` (:22–95) — wait abort try init [API] calls basalt::log::error, basalt::log::warn, cudaFreeHost, cudaGetDevice, cudaGetDeviceCount
- `basalt::kernels::wait_abort_init` (:97–97) — wait abort init calls wait_abort_try_init
- `basalt::kernels::wait_abort_device_word` (:99–108) — wait abort device word [API] calls cudaGetDevice, cudaGetLastError, load, wait_abort_try_init
- `basalt::kernels::wait_abort_code` (:110–118) — wait abort code calls load
- `basalt::kernels::wait_abort_text` (:120–128) — wait abort text calls std::snprintf
- `basalt::kernels::wait_abort_release` (:130–136) — wait abort release calls load
- `basalt::kernels::wait_abort_clear` (:138–143) — wait abort clear calls load

### `src/kernels/cuda/window_gemm.cu` — 27 functions, 473 lines

- `basalt::kernels::wgemm::check` (:26–32) — check [API] calls basalt::log::error, cudaGetErrorString, cudaGetLastError, std::exit
- `basalt::kernels::wgemm::refuse` (:33–36) — refuse calls basalt::log::error, std::exit
- `basalt::kernels::wgemm::warp_sum` (:42–46) — device helper warp sum calls __shfl_xor_sync
- `basalt::kernels::wgemm::block_sum` (:48–57) — as dense_ops' block_sum (the same order, so norm_pack matches rms_norm_rows bit for bit) — [barrier]
- `basalt::kernels::wgemm::bf16_bits` (:58–58) — device helper bf16 bits calls __bfloat16_as_ushort, __float2bfloat16_rn
- `basalt::kernels::wgemm::pack_kernel` (:61–68) — The pack kernels start their dependents at once (the products stage weights meanwhile) and wait for their inputs. — [launch]
- `basalt::kernels::wgemm::pack_vec4_kernel` (:70–82) — kernel pack vec4 kernel [launch] calls __floats2bfloat162_rn, pdl_launch_dependents, pdl_wait, reinterpret_cast
- Trivial group: `basalt::kernels::wgemm::widen` (:84) device helper widen; `basalt::kernels::wgemm::widen` (:85) device helper widen calls __bfloat162float, __ushort_as_bfloat16.
- `basalt::kernels::wgemm::norm_pack_bf16_vec8_kernel` (:92–165) — kernel norm pack bf16 vec8 kernel [launch, LDS, barrier] calls __bfloat1622float2, __floats2bfloat162_rn, __syncthreads, block_sum, fmaf
- `basalt::kernels::wgemm::norm_pack_kernel` (:170–211) — kernel norm pack kernel [launch, LDS] calls bf16_bits, block_sum, fmaf, pdl_launch_dependents, pdl_wait
- `basalt::kernels::wgemm::sm_count` (:223–234) — the SM count of the device that plans (plan_device's, else the current one) — [API]
- `basalt::kernels::wgemm::resident` (:238–259) — blocks of k that fit on the planning device at once: its blocks per SM (the same on every card of the architecture, read on the current one after raising the kernel's smem allowance… — [API]
- `basalt::kernels::wgemm::f8_warps` (:262–267) — An F8 call's warps per block (its K slices), from its shapes alone: more slices when its 16-row tiles are few
- `basalt::kernels::wgemm::kernel_for` (:269–276) — kernel for calls detail::bf16, detail::f8, detail::nvfp4, detail::nvfp4_swiglu, detail::q8
- `basalt::kernels::wgemm::k_chunk` (:280–285) — k chunk calls detail::f8, kernel_for
- `basalt::kernels::wgemm::plan_for` (:292–332) — The slice count from the call's shapes and the device alone (the T = 1..8 kernel's residency for every T and one group of rows): the fewest rounds of items over the resident blocks times…
- `basalt::kernels::wgemm::part_rows` (:334–339) — part rows
- `basalt::kernels::wgemm::q8_planes_kernel` (:342–352) — one thread per (row, 32-value block): the fp16 scale to the scale plane, the 32 codes to the code plane
- `basalt::kernels::wgemm::q8_planes` (:356–361) — q8 planes [launch] calls check, q8_planes_kernel, refuse
- `basalt::kernels::wgemm::act_bytes` (:363–363) — act bytes
- `basalt::kernels::wgemm::pack` (:365–377) — pack [launch] calls check, dim3, launch_pdl, reinterpret_cast
- `basalt::kernels::wgemm::norm_pack` (:379–383) — norm pack [launch] calls check, dim3, launch_pdl
- `basalt::kernels::wgemm::norm_pack` (:385–397) — norm pack [launch] calls check, dim3, launch_pdl, reinterpret_cast
- `basalt::kernels::wgemm::plan_device` (:399–399) — plan device calls store
- `basalt::kernels::wgemm::workspace_need` (:401–405) — workspace need calls part_rows, plan_for
- `basalt::kernels::wgemm::gemm` (:407–471) — gemm [launch] calls check, dim3, kernel_for, launch_pdl, part_rows

### `src/kernels/cuda/window_gemm.cuh` — 21 functions, 897 lines

- ⚠ F31 `src/kernels/cuda/window_gemm.cuh:535` — split-K ticket reset same-stream assumption

- `basalt::kernels::wgemm::detail::swz` (:69–75) — the piece a row's 16-byte piece q lands on in shared memory (bank spread for the reads below)
- `basalt::kernels::wgemm::detail::cp_async` (:78–82) — device helper cp async calls basalt::gpu::cp_sync_16, basalt::gpu::cp_sync_4, basalt::gpu::cp_sync_8, constexpr
- Trivial group: `basalt::kernels::wgemm::detail::cp_commit` (:83) device helper cp commit; `basalt::kernels::wgemm::detail::cp_wait` (:84) device helper cp wait.
- `basalt::kernels::wgemm::detail::mma` (:86–89) — device helper mma calls basalt::gpu::mma_m16n8k16_f32_bf16
- `basalt::kernels::wgemm::detail::wgemm_wmma_m_row` (:93–99) — device helper wgemm wmma m row [gfx]
- `basalt::kernels::wgemm::detail::wgemm_e4m3_to_f32` (:101–109) — device helper wgemm e4m3 to f32 [gfx] calls __half, __half22float2, __half2float, __hip_cvt_fp8_to_halfraw, basalt::gpu::e4m3x2_to_f16x2_bits
- `basalt::kernels::wgemm::detail::wgemm_e2m1_to_f32` (:111–115) — device helper wgemm e2m1 to f32 calls __uint_as_float
- `basalt::kernels::wgemm::detail::wgemm_nvfp4_8_to_bf16x4_h2` (:118–129) — device helper wgemm nvfp4 8 to bf16x4 h2 [gfx] calls __builtin_amdgcn_perm, __float_as_uint, __half22float2, __hmul2, reinterpret_cast
- `basalt::kernels::wgemm::detail::wgemm_nvfp4_8_to_bf16x4` (:132–146) — device helper wgemm nvfp4 8 to bf16x4 [gfx] calls __builtin_amdgcn_perm, __float2half_rn, __float_as_uint, __half2, wgemm_e2m1_to_f32
- `basalt::kernels::wgemm::detail::wgemm_s8_8_to_bf16x4` (:148–161) — device helper wgemm s8 8 to bf16x4 calls __floats2bfloat162_rn, reinterpret_cast, static_cast
- `basalt::kernels::wgemm::detail::s8x2_bf16` (:163–168) — device helper s8x2 bf16 calls __floats2bfloat162_rn, __int_as_float, reinterpret_cast
- `basalt::kernels::wgemm::detail::bf16x2_mul` (:169–174) — device helper bf16x2 mul calls __hmul2, reinterpret_cast
- `basalt::kernels::wgemm::detail::ld_nc16` (:175–177) — device helper ld nc16 calls reinterpret_cast
- `basalt::kernels::wgemm::detail::cp_async` (:179–183) — device helper cp async calls __cvta_generic_to_shared, constexpr, volatile
- Trivial group: `basalt::kernels::wgemm::detail::cp_commit` (:184) device helper cp commit calls volatile; `basalt::kernels::wgemm::detail::cp_wait` (:185) device helper cp wait calls volatile.
- `basalt::kernels::wgemm::detail::mma` (:187–193) — device helper mma calls volatile
- `basalt::kernels::wgemm::detail::s8x2_bf16` (:195–201) — two int8 (the low 16 bits of x, the low byte the lower half) as bf16x2, exact
- `basalt::kernels::wgemm::detail::bf16x2_mul` (:202–206) — device helper bf16x2 mul calls asm
- `basalt::kernels::wgemm::detail::ld_nc16` (:207–211) — device helper ld nc16 calls volatile

### `src/kernels/cuda/window_gemm_f8.cu` — 4 functions, 54 lines

- `basalt::kernels::wgemm::detail::make_sliced` (:16–31) — make sliced
- `basalt::kernels::wgemm::detail::f8` (:33–38) — f8 calls make_sliced
- `basalt::kernels::wgemm::detail::bf16` (:40–45) — bf16 calls make_kernel
- `basalt::kernels::wgemm::detail::q8` (:47–52) — q8 calls make_kernel

### `src/kernels/cuda/window_gemm_nvfp4.cu` — 2 functions, 27 lines

- `basalt::kernels::wgemm::detail::nvfp4` (:15–19) — nvfp4 calls make_kernel
- `basalt::kernels::wgemm::detail::nvfp4_swiglu` (:21–25) — nvfp4 swiglu calls make_kernel

### `src/kernels/cuda/window_gemm_sliced.cuh` — 5 functions, 611 lines

- `basalt::kernels::wgemm::detail::e4m3_to_bf16_exact` (:43–55) — device helper e4m3 to bf16 exact calls __float_as_uint, static_cast
- `basalt::kernels::wgemm::detail::f32_to_bf16_rn_bits` (:57–62) — device helper f32 to bf16 rn bits calls __float_as_uint, static_cast
- `basalt::kernels::wgemm::detail::cp_async_ca` (:65–74) — device helper cp async ca [gfx] calls __cvta_generic_to_shared, basalt::gpu::cp_sync_16, basalt::gpu::cp_sync_4, basalt::gpu::cp_sync_8, constexpr
- `basalt::kernels::wgemm::detail::sliced_stage` (:77–603) — One block's 16 rows: tile `tile` of the call's tiles. — [launch, LDS, barrier, gfx]
- `basalt::kernels::wgemm::detail::wgemm_sliced_kernel` (:605–609) — kernel wgemm sliced kernel [LDS] calls sliced_stage

## engine/prefill

### `include/basalt/prefill/chunk_plan.hpp` — 5 functions, 67 lines

- ⚠ F17 `include/basalt/prefill/chunk_plan.hpp:26` — chunk arithmetic edge cases

- `basalt::prefill::split_hand_rows` (:13–15) — Rows per hand-off buffer to retain a finite draft window across two buffers; zero means no finite window.
- `basalt::prefill::split_draft_room` (:20–24) — The rows of the last card's output a split read can hold for the draft layer before the kept last chunk: the last two chunks handed on stay in the two hand-off buffers they came in, and…
- `basalt::prefill::grid_chunk` (:27–30) — `tokens` up on the 256-token grid, at most `cap`.
- `basalt::prefill::one_card_chunks` (:35–52) — How one card reads a part of `tokens` in chunks of at most `cap`: equal chunks on the 256-token grid for the fewest chunks, and with `head_ok` a long part starts with a chunk of…
- `basalt::prefill::chunk_list` (:56–65) — The sizes of the chunks the prompt path reads a part of `tokens` in, for a chunk and head chunk: a first chunk of min(head, chunk) when the part is longer than one chunk, then chunks of…

### `include/basalt/prefill/cpu_split.hpp` — 1 functions, 38 lines

- `basalt::prefill::cpu_take` (:21–36) — Of `n` RAM experts of `blob` bytes each, how many the CPU takes: it takes candidates in the order of `cand_rows` (their rows, the fewest first), as many as make the longer of its time…

### `include/basalt/prefill/i8_rows.cuh` — 8 functions, 73 lines

- Trivial group: `basalt::prefill::i8::round_f16` (:24) device helper round f16 calls basalt::kernels::f16_from_f32, basalt::kernels::f32_from_f16; `basalt::prefill::i8::row_scale` (:27) The row's scale and the factor its values are multiplied by before rounding.; `basalt::prefill::i8::row_inv` (:28) device helper row inv; `basalt::prefill::i8::code` (:29) device helper code calls __float2int_rn, max, min; `basalt::prefill::i8::codes4` (:33) Four consecutive values' codes, stored with one 4-byte write at `dst` (4-byte aligned)..
- `basalt::prefill::i8::warp_amax` (:37–41) — device helper warp amax calls __shfl_xor_sync, fmaxf
- `basalt::prefill::i8::block_amax` (:44–55) — The amax of a block of NT threads (each passing its own values' amax), on every thread. `red`: NT / 32 floats of shared memory; the block's threads all call it (it synchronizes). — [barrier]
- `basalt::prefill::i8::emit_row` (:60–71) — One row from a block of NT threads, thread i holding the V values at columns col[i] .. col[i] + V - 1 (V a multiple of 4, col 4-aligned; a thread with no values passes v all zero and any…

### `include/basalt/prefill/moe_fp4.hpp` — 1 functions, 164 lines

- `basalt::prefill::fp4::max_blocks` (:44–44) — The most GEMM blocks plan_blocks can give for `rows` rows over n experts.

### `include/basalt/prefill/moe_mxfp8.hpp` — 2 functions, 79 lines

- Trivial group: `basalt::prefill::mxfp8::max_blocks` (:21) max blocks; `basalt::prefill::mxfp8::max_blocks_w4` (:25) max blocks w4.

### `include/basalt/prefill/peer_share.hpp` — 3 functions, 169 lines

- `basalt::prefill::share_rates` (:114–123) — One layer's rates from two cards' links and clocks and the geometry: `link0`/`link1` and the main card's `sm_hz0` pass through; each card's products run `sm_hz * kMmqMacsPerSmCycle /…
- `basalt::prefill::peer_plan` (:134–161) — peer plan calls size, std::max
- `basalt::prefill::peer_take` (:164–167) — The winning `k` of `peer_plan` - the second card's share of the layer's RAM experts, from the front.

### `include/basalt/prefill/q8_gemm.hpp` — 2 functions, 70 lines

- Trivial group: `basalt::prefill::q8::act_scale_ld` (:15) Row stride (in elements) of coalesced activation scales [cols / 32][act_scale_ld(rows)].; `basalt::prefill::q8::scale_plane_ld` (:18) Row stride (in elements) of coalesced weight scales [cols / 32][scale_plane_ld(rows)]..

### `src/prefill/fp4_dense.cu` — 62 functions, 1551 lines

- ⚠ F06 `src/prefill/fp4_dense.cu:708` — HIP branch unchecked alloc used anyway
- ⚠ F10 `src/prefill/fp4_dense.cu:603` — unchecked HIP launch entries

- `basalt::prefill::fp4_dense::e2m1_lut` (:29–35) — device helper e2m1 lut
- `basalt::prefill::fp4_dense::f32_to_e2m1` (:36–49) — device helper f32 to e2m1 calls fabsf
- `basalt::prefill::fp4_dense::ue4m3_to_f32` (:50–57) — device helper ue4m3 to f32 calls __uint_as_float, static_cast, uint32_t
- `basalt::prefill::fp4_dense::f32_to_ue4m3` (:58–60) — device helper f32 to ue4m3 calls __nv_cvt_float_to_fp8, fmaxf
- `basalt::prefill::fp4_dense::warp_max` (:61–65) — device helper warp max calls __shfl_xor_sync, fmaxf
- `basalt::prefill::fp4_dense::warp_sum` (:66–70) — device helper warp sum calls __shfl_xor_sync
- Trivial group: `basalt::prefill::fp4_dense::act_scale_off` (:71) device helper act scale off calls size_t; `basalt::prefill::fp4_dense::act_scale_idx` (:74) device helper act scale idx.
- `basalt::prefill::fp4_dense::load_wmma_frag` (:178–186) — device helper load wmma frag calls __builtin_memcpy
- `basalt::prefill::fp4_dense::wmma_f16_16x16x16` (:188–194) — device helper wmma f16 16x16x16 [gfx] calls __builtin_amdgcn_wmma_f32_16x16x16_f16_w32, __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12
- `basalt::prefill::fp4_dense::wmma_m_row` (:196–202) — device helper wmma m row
- `basalt::prefill::fp4_dense::e2m1_pair_f16x2` (:204–212) — device helper e2m1 pair f16x2 [gfx] calls __builtin_amdgcn_perm, __builtin_memcpy
- `basalt::prefill::fp4_dense::ue4m3_to_f16x2_2m8` (:214–223) — device helper ue4m3 to f16x2 2m8 calls __builtin_memcpy
- `basalt::prefill::fp4_dense::unpack_fp4_16_to_f16_swz` (:225–243) — device helper unpack fp4 16 to f16 swz calls __builtin_memcpy, e2m1_pair_f16x2, static_cast, ue4m3_to_f16x2_2m8
- `basalt::prefill::fp4_dense::zero_16_f16_swz` (:245–250) — device helper zero 16 f16 swz calls make_uint4
- `basalt::prefill::fp4_dense::load_wmma_frag_swz` (:252–265) — device helper load wmma frag swz calls __builtin_memcpy
- `basalt::prefill::fp4_dense::fp4_product_hip_kernel` (:272–410) — Every E2M1 x UE4M3 product is an exact normal FP16 value (max 2688, min nonzero 2^-10, <=5 mantissa bits). 256 threads (8 warps = 4x2), 128 tokens (BM) x 128 weight rows (BN), BK = 64 (4… — [LDS, barrier, gfx]
- `basalt::prefill::fp4_dense::row_amax_bf16_kernel` (:560–595) — kernel row amax bf16 kernel [LDS, barrier] calls __syncthreads, basalt::kernels::f32_from_bf16, fabsf, fmaxf, max
- `basalt::prefill::fp4_dense::act_bytes` (:599–602) — act bytes calls act_scale_off
- `basalt::prefill::fp4_dense::quantize` (:603–609) — quantize [launch] calls act_scale_off, static_cast
- `basalt::prefill::fp4_dense::quantize_static` (:610–617) — quantize static [launch] calls act_scale_off, static_cast
- `basalt::prefill::fp4_dense::rms_norm_quantize_static` (:618–625) — rms norm quantize static [launch] calls act_scale_off, static_cast
- `basalt::prefill::fp4_dense::quantize_amax` (:626–633) — quantize amax [launch] calls act_scale_off, static_cast
- `basalt::prefill::fp4_dense::rms_norm_quantize` (:634–641) — rms norm quantize [launch] calls act_scale_off, static_cast
- `basalt::prefill::fp4_dense::rms_norm_quantize` (:642–649) — rms norm quantize [launch] calls act_scale_off, static_cast
- `basalt::prefill::fp4_dense::product` (:650–660) — product [launch] calls act_scale_off, basalt::kernels::nvfp4p::scale_offset, grid, static_cast
- `basalt::prefill::fp4_dense::product_bf16` (:661–670) — product bf16 [launch] calls act_scale_off, basalt::kernels::nvfp4p::scale_offset, grid, static_cast
- `basalt::prefill::fp4_dense::product_add_bf16` (:671–680) — product add bf16 [launch] calls act_scale_off, basalt::kernels::nvfp4p::scale_offset, grid, static_cast
- `basalt::prefill::fp4_dense::swiglu` (:681–694) — swiglu [launch] calls act_scale_off, basalt::kernels::nvfp4p::scale_offset, grid, row_amax_bf16_kernel, static_cast
- `basalt::prefill::fp4_dense::swiglu_f32` (:695–707) — swiglu f32 [launch] calls act_scale_off, basalt::kernels::nvfp4p::scale_offset, grid, static_cast
- `basalt::prefill::fp4_dense::swiglu_quantize_static` (:708–718) — swiglu quantize static [API, alloc] calls hipFreeAsync, hipMallocAsync, quantize_static, swiglu_f32
- `basalt::prefill::fp4_dense::ck` (:752–757) — ck [API] calls basalt::log::error, cudaGetErrorString, std::exit
- Trivial group: `basalt::prefill::fp4_dense::smem_addr` (:761) device helper smem addr calls __cvta_generic_to_shared; `basalt::prefill::fp4_dense::mbar_init` (:763) device helper mbar init [barrier] calls smem_addr, volatile.
- `basalt::prefill::fp4_dense::mbar_wait` (:766–773) — device helper mbar wait [barrier] calls smem_addr, volatile
- Trivial group: `basalt::prefill::fp4_dense::mbar_arrive` (:774) device helper mbar arrive [barrier] calls smem_addr, volatile; `basalt::prefill::fp4_dense::mbar_expect_tx` (:777) device helper mbar expect tx [barrier] calls smem_addr, volatile; `basalt::prefill::fp4_dense::fence_reads_before_refill` (:782) Each thread that read a stage with generic-proxy loads orders them before the async-proxy refill (the empty arrive alone orders them only against generic writes)..
- `basalt::prefill::fp4_dense::tma_load_2d` (:784–789) — device helper tma load 2d calls smem_addr, volatile
- `basalt::prefill::fp4_dense::tma_store_2d` (:793–798) — The tile at `src` out to the map at (c0, c1); stores_read waits until every store issued has read its tile (the block may then end).
- `basalt::prefill::fp4_dense::stores_read` (:799–802) — device helper stores read calls volatile
- `basalt::prefill::fp4_dense::cp16z` (:805–807) — 16 bytes to shared memory, the first `n` of them from src and zeros after
- `basalt::prefill::fp4_dense::ldmatrix_x4` (:809–813) — device helper ldmatrix x4 calls volatile
- `basalt::prefill::fp4_dense::ldmatrix_x2` (:814–816) — device helper ldmatrix x2 calls volatile
- `basalt::prefill::fp4_dense::mma_fp4` (:819–827) — c += A (16 tokens x 64 values, E2M1 with a UE4M3 scale per 16) * B (64 x 8 weight rows, same format)
- `basalt::prefill::fp4_dense::with_live` (:872–875) — device helper with live calls constexpr, f
- `basalt::prefill::fp4_dense::encode_fn` (:1298–1310) — encode fn [API] calls cudaGetDriverEntryPointByVersion, cudaGetLastError, reinterpret_cast
- `basalt::prefill::fp4_dense::map_2d` (:1313–1332) — A byte matrix [rows][cols] (row stride `stride` bytes), box [box_r][box_c], into a kernel argument.
- `basalt::prefill::fp4_dense::padded` (:1334–1334) — padded
- `basalt::prefill::fp4_dense::check` (:1373–1382) — `bf16`: the output rows are BF16, written by tensor stores (16-byte aligned, a multiple of 16 bytes apart).
- `basalt::prefill::fp4_dense::act_bytes` (:1386–1388) — act bytes calls padded
- `basalt::prefill::fp4_dense::quantize` (:1390–1401) — quantize [launch, API] calls basalt::log::error, ck, cudaGetLastError, padded, reinterpret_cast
- `basalt::prefill::fp4_dense::quantize_static` (:1403–1416) — quantize static [launch, API] calls basalt::log::error, ck, cudaGetLastError, padded, reinterpret_cast
- `basalt::prefill::fp4_dense::quantize_amax` (:1418–1431) — quantize amax [launch, API] calls basalt::log::error, ck, cudaGetLastError, padded, reinterpret_cast
- `basalt::prefill::fp4_dense::rms_norm_quantize` (:1433–1445) — rms norm quantize [launch, API] calls basalt::log::error, ck, cudaGetLastError, padded, reinterpret_cast
- `basalt::prefill::fp4_dense::rms_norm_quantize_static` (:1447–1460) — rms norm quantize static [launch, API] calls basalt::log::error, ck, cudaGetLastError, padded, reinterpret_cast
- `basalt::prefill::fp4_dense::product` (:1462–1472) — product calls check, launch
- `basalt::prefill::fp4_dense::product_bf16` (:1474–1483) — product bf16 calls check, launch, reinterpret_cast
- `basalt::prefill::fp4_dense::product_add_bf16` (:1485–1494) — product add bf16 calls check, launch, reinterpret_cast
- `basalt::prefill::fp4_dense::rms_norm_quantize` (:1496–1511) — rms norm quantize [launch, API] calls basalt::log::error, ck, cudaGetLastError, padded, reinterpret_cast
- `basalt::prefill::fp4_dense::swiglu` (:1513–1526) — swiglu [API] calls check, ck, cudaGetLastError, cudaMemsetAsync, launch
- `basalt::prefill::fp4_dense::swiglu_quantize_static` (:1528–1548) — swiglu quantize static [launch, API, alloc] calls basalt::log::error, ck, cudaFreeAsync, cudaGetLastError, cudaMallocAsync

### `src/prefill/fp8_gemm.cu` — 58 functions, 2032 lines

- ⚠ F01 `src/prefill/fp8_gemm.cu:456` — arch dispatch cached once
- ⚠ F09 `src/prefill/fp8_gemm.cu:1316` — 61 KiB dynamic LDS, no opt-in, no launch check
- ⚠ F10 `src/prefill/fp8_gemm.cu:1307` — unchecked launch entries

- `basalt::prefill::fp8::pad16` (:35–35) — pad16
- `basalt::prefill::fp8::warp_max` (:37–41) — device helper warp max calls __shfl_xor_sync, fmaxf
- `basalt::prefill::fp8::warp_sum` (:42–46) — device helper warp sum calls __shfl_xor_sync
- `basalt::prefill::fp8::f32_to_e4m3` (:47–64) — device helper f32 to e4m3 [gfx] calls __float2int_rn, __float_as_uint, __nv_cvt_float_to_fp8, __uint_as_float
- `basalt::prefill::fp8::f32x4_to_e4m3x4` (:65–80) — device helper f32x4 to e4m3x4 [gfx] calls __builtin_amdgcn_cvt_pk_fp8_f32, f32_to_e4m3, fmaxf, fminf
- `basalt::prefill::fp8::fp8_gelu_tanh` (:81–83) — device helper fp8 gelu tanh calls tanhf
- `basalt::prefill::fp8::e4m3_to_f32` (:84–95) — device helper e4m3 to f32 calls __uint_as_float, static_cast, uint32_t
- `basalt::prefill::fp8::fp8_quantize_kernel` (:97–142) — kernel fp8 quantize kernel [LDS, barrier] calls __syncthreads, f32_to_e4m3, f32x4_to_e4m3x4, fabsf, fmaxf
- `basalt::prefill::fp8::fp8_gelu_mul_quantize_kernel` (:144–261) — kernel fp8 gelu mul quantize kernel [LDS, barrier] calls __syncthreads, constexpr, f32_to_e4m3, f32x4_to_e4m3x4, fabsf
- `basalt::prefill::fp8::fp8_gelu_mul_quantize_reg_gfx12_kernel` (:266–334) — Register-cached 512-thread GELU*mul+FP8 quantize for gfx12 (cols <= 16384 -> <= 8 float4/thread, 0 dynamic LDS). Avoids the 61 KiB LDS occupancy cliff (1 WG/CU) on wide FFN layers such… — [LDS, gfx]
- `basalt::prefill::fp8::store_epi` (:434–442) — device helper store epi calls basalt::kernels::bf16_from_f32, basalt::kernels::f32_from_bf16, reinterpret_cast
- `basalt::prefill::fp8::fp8_e4m3_to_f16_bits` (:445–453) — device helper fp8 e4m3 to f16 bits calls static_cast, uint32_t
- `basalt::prefill::fp8::fp8_prefill_wmma_arch` (:456–470) — fp8 prefill wmma arch [API] calls cudaGetDevice, cudaGetDeviceProperties
- `basalt::prefill::fp8::fp8_gemm_wmma_gfx12_kernel` (:477–688) — - 256 threads (8 warps = 4 M-warps x 2 N-warps; each warp computes 32x64 via 2x4 16x16x16 FP8 WMMAs) - Bank-conflict-free 80-byte-strided LDS (20 KiB -> 3 WGs/WGP) with half-K… — [LDS, gfx]
- `basalt::prefill::fp8::fp8_gemm_wmma_kernel` (:690–853) — kernel fp8 gemm wmma kernel [LDS, barrier, gfx] calls __builtin_amdgcn_perm, __builtin_amdgcn_wmma_f32_16x16x16_f16_w32, __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12, __syncthreads, alu_unpack
- `basalt::prefill::fp8::fp8_gemm_vdot2_128_gfx103_kernel` (:1061–1267) — - 256 threads (2x4 warps; 8x8 FP32 accumulator tile per thread -> 64 v_dot2_f32_f16 per 4 ds_read_b128) - Zero __shfl / ds_bpermute (eliminates emulated WMMA overhead completely) -… — [LDS, barrier, gfx]
- `basalt::prefill::fp8::fp8_gemm_hip_kernel` (:1269–1297) — kernel fp8 gemm hip kernel [LDS, barrier] calls __syncthreads, e4m3_to_f32, fmaf, store_epi
- Trivial group: `basalt::prefill::fp8::act_bytes` (:1301) act bytes calls pad16; `basalt::prefill::fp8::act_scales` (:1304) act scales calls pad16, reinterpret_cast, static_cast.
- `basalt::prefill::fp8::quantize` (:1307–1311) — quantize [launch] calls act_scales, fp8_quantize_kernel, static_cast
- `basalt::prefill::fp8::rms_norm_quantize` (:1312–1329) — rms norm quantize [launch] calls act_scales, reinterpret_cast, static_cast
- `basalt::prefill::fp8::rms_norm_quantize` (:1330–1334) — rms norm quantize [launch] calls act_scales, static_cast
- `basalt::prefill::fp8::gelu_mul_quantize` (:1335–1355) — gelu mul quantize [launch, gfx] calls act_scales, fp8_gelu_mul_quantize_reg_gfx12_kernel, fp8_prefill_wmma_arch, reinterpret_cast, static_cast
- `basalt::prefill::fp8::gemm` (:1356–1392) — gemm [launch, gfx] calls dim3, fp8_gemm_hip_kernel, fp8_gemm_vdot2_128_gfx103_kernel, fp8_gemm_wmma_gfx12_kernel, fp8_gemm_wmma_kernel
- `basalt::prefill::fp8::gemm_segmented` (:1393–1422) — gemm segmented [launch, gfx] calls dim3, fp8_prefill_wmma_arch, gemm, pad16, reinterpret_cast
- `basalt::prefill::fp8::ck` (:1456–1462) — ck [API] calls basalt::log::error, cudaGetErrorString, cudaGetLastError, std::exit
- Trivial group: `basalt::prefill::fp8::su` (:1489) device helper su calls __cvta_generic_to_shared; `basalt::prefill::fp8::ldsm4` (:1490) device helper ldsm4 calls volatile; `basalt::prefill::fp8::ldsm2` (:1493) device helper ldsm2 calls volatile.
- `basalt::prefill::fp8::mma_e4m3` (:1497–1504) — m16n8k32 e4m3 x e4m3 -> f32, block-scaled with both scales 0x7f (2^0): the raw dot product at full accumulate rate
- `basalt::prefill::fp8::mb_init` (:1505–1507) — device helper mb init [barrier] calls su, volatile
- `basalt::prefill::fp8::mb_wait` (:1508–1511) — device helper mb wait [barrier] calls su, volatile
- Trivial group: `basalt::prefill::fp8::mb_arrive` (:1512) device helper mb arrive [barrier] calls su, volatile; `basalt::prefill::fp8::mb_expect` (:1515) device helper mb expect [barrier] calls su, volatile.
- `basalt::prefill::fp8::tma2d` (:1518–1521) — device helper tma2d calls su, volatile
- `basalt::prefill::fp8::tma_store2d` (:1524–1527) — The tile at `src` out to the map at (c0, c1); stores_read waits until every store issued has read its tile (the block may then end, or reuse the memory).
- `basalt::prefill::fp8::stores_read` (:1528–1531) — device helper stores read calls volatile
- Trivial group: `basalt::prefill::fp8::cp16z` (:1533) 16 bytes to shared memory, the first `n` of them from src and zeros after; `basalt::prefill::fp8::sw` (:1537) byte offset of (row, logical byte) in a 128-byte-row tile the TMA wrote with the 128-byte swizzle.
- `basalt::prefill::fp8::gemm_kernel` (:1540–1742) — BF16: the outputs are BF16 (Store rounds the product, Add widens the BF16 residual, adds in fp32 and rounds once) — [LDS, barrier]
- Trivial group: `basalt::prefill::fp8::scale_off` (:1744) scale off; `basalt::prefill::fp8::load4` (:1749) One block per row: amax over the row, then E4M3 codes of x * 448 / amax (saturating, round to nearest even). NORM: the row is RMSNorm'd first (x * rsqrt(mean(x^2) + eps) * nw), the….
- `basalt::prefill::fp8::load4` (:1750–1755) — device helper load4 calls __bfloat1622float2, make_float4, reinterpret_cast
- `basalt::prefill::fp8::store4` (:1756–1756) — device helper store4 calls reinterpret_cast
- `basalt::prefill::fp8::store4` (:1757–1760) — device helper store4 calls __floats2bfloat162_rn, make_uint2, reinterpret_cast
- Trivial group: `basalt::prefill::fp8::act_bytes` (:1826) act bytes calls scale_off; `basalt::prefill::fp8::act_scales` (:1827) act scales calls scale_off.
- `basalt::prefill::fp8::quantize` (:1829–1839) — quantize [launch] calls basalt::log::error, ck, scale_off, std::exit
- `basalt::prefill::fp8::rms_norm_quantize` (:1841–1851) — rms norm quantize [launch] calls basalt::log::error, ck, scale_off, std::exit
- `basalt::prefill::fp8::rms_norm_quantize` (:1853–1865) — rms norm quantize [launch] calls basalt::log::error, ck, reinterpret_cast, scale_off, std::exit
- `basalt::prefill::fp8::cuda_gelu_tanh` (:1868–1870) — device helper cuda gelu tanh calls tanhf
- `basalt::prefill::fp8::gelu_mul_quantize_kernel` (:1871–1913) — kernel gelu mul quantize kernel [LDS, barrier] calls __nv_cvt_float2_to_fp8x2, __shfl_xor_sync, __syncthreads, cuda_gelu_tanh, fabsf
- `basalt::prefill::fp8::gelu_mul_quantize` (:1916–1927) — gelu mul quantize [launch] calls basalt::log::error, ck, gelu_mul_quantize_kernel, scale_off, std::exit
- `basalt::prefill::fp8::encode_fn` (:1933–1945) — encode fn [API] calls cudaGetDriverEntryPointByVersion, cudaGetLastError, reinterpret_cast
- `basalt::prefill::fp8::tmap` (:1947–1959) — A row-major [rows][cols] byte matrix as a 128-byte-swizzled map with boxes of 128 bytes x box_rows.
- `basalt::prefill::fp8::tmap_out` (:1962–1973) — BF16 output rows [tokens][ld] of `rows` values as a 128-byte-swizzled map with boxes of one slab of a block's tile.
- `basalt::prefill::fp8::gemm_segmented` (:1976–2023) — gemm segmented [launch, API] calls basalt::log::error, ck, cudaFuncSetAttribute, cudaGetDevice, load
- `basalt::prefill::fp8::gemm` (:2025–2029) — gemm calls gemm_segmented

### `src/prefill/i8_gemm.cu` — 69 functions, 2309 lines

- ⚠ F01 `src/prefill/i8_gemm.cu:1364` — device tier cached once
- ⚠ F25 `src/prefill/i8_gemm.cu:1841` — split-K float atomicAdd nondeterminism
- ⚠ F10 `src/prefill/i8_gemm.cu:1392` — unchecked launch entries

- `basalt::prefill::i8::pad16` (:31–31) — pad16 calls size_t
- `basalt::prefill::i8::warp_max` (:33–37) — device helper warp max calls __shfl_xor_sync, fmaxf
- `basalt::prefill::i8::i8_quantize_kernel` (:39–74) — kernel i8 quantize kernel [LDS, barrier] calls __syncthreads, basalt::kernels::f32_from_bf16, basalt::kernels::f32_from_f16, code, constexpr
- `basalt::prefill::i8::load_i8_tile_64` (:76–102) — device helper load i8 tile 64 calls make_uint4, reinterpret_cast
- `basalt::prefill::i8::load_i8_tile_16` (:104–128) — device helper load i8 tile 16 calls make_uint4, reinterpret_cast
- `basalt::prefill::i8::load_planes_tile_64` (:130–153) — device helper load planes tile 64 calls basalt::kernels::i8p::codes, basalt::kernels::i8p::hi4_at, basalt::kernels::i8p::lo4_at, reinterpret_cast
- `basalt::prefill::i8::store_epilogue` (:155–161) — device helper store epilogue calls basalt::kernels::bf16_from_f32, reinterpret_cast
- `basalt::prefill::i8::i8_gemm_wmma_64x64_kernel` (:164–428) — Native gfx1201 Wave32 INT8 WMMA v2 GEMM: BM=64, BN=64, BK=64, 4 warps (2x2), each warp computes 32x32. — [LDS, barrier, gfx]
- `basalt::prefill::i8::prefetch_i8_tile_128` (:430–457) — device helper prefetch i8 tile 128 calls load_one, make_uint4, reinterpret_cast
- Trivial group: `basalt::prefill::i8::swz16_gfx11` (:460) device helper swz16 gfx11 [gfx]; `basalt::prefill::i8::lds_barrier_gfx11` (:464) device helper lds barrier gfx11 [gfx] calls volatile.
- `basalt::prefill::i8::prefetch_i8_tile_128_fast` (:468–475) — device helper prefetch i8 tile 128 fast calls reinterpret_cast
- `basalt::prefill::i8::store_i8_tile_128_swz` (:477–483) — device helper store i8 tile 128 swz [gfx] calls reinterpret_cast, swz16_gfx11
- `basalt::prefill::i8::prefetch_planes_tile_128` (:485–501) — device helper prefetch planes tile 128 calls basalt::kernels::i8p::hi4_at, basalt::kernels::i8p::lo4_at, make_uint4, reinterpret_cast
- `basalt::prefill::i8::store_planes_tile_128_swz` (:503–524) — device helper store planes tile 128 swz [gfx] calls basalt::kernels::i8p::codes, make_uint4, reinterpret_cast, swz16_gfx11
- `basalt::prefill::i8::store_i8_tile_128` (:527–533) — device helper store i8 tile 128 calls reinterpret_cast
- `basalt::prefill::i8::load_planes_tile_128` (:535–559) — device helper load planes tile 128 calls basalt::kernels::i8p::codes, basalt::kernels::i8p::hi4_at, basalt::kernels::i8p::lo4_at, reinterpret_cast
- `basalt::prefill::i8::i8_gemm_wmma_128x128_kernel` (:563–989) — High-throughput RDNA4/RDNA3 Wave32 INT8 WMMA GEMM: BM=128, BN=128, BK=64, 8 warps (4x2), each warp computes 32x64 (2x4 WMMA). Register-prefetches the next K tile while computing the… — [LDS, barrier, gfx]
- `basalt::prefill::i8::i8_gemm_wmma_128x128_gfx12_kernel` (:995–1207) — Native gfx1201 Wave32 INT8 WMMA v3 GEMM (non-planes): - 16-byte XOR-swizzled [128][64] LDS (16 KiB -> 4 WG/WGP, 0 bank conflicts on ds_load_b128) - Pipelined ds_load_b128 (fetches 2… — [LDS, gfx]
- `basalt::prefill::i8::i8_gemm_wmma_16x64_kernel` (:1210–1306) — Native gfx1201 Wave32 INT8 WMMA v2 GEMM for small M (tokens <= 16): BM=16, BN=64, BK=64, 4 warps (1x4). — [LDS, barrier, gfx]
- `basalt::prefill::i8::i8_gemm_hip_fallback_kernel` (:1308–1362) — kernel i8 gemm hip fallback kernel [LDS, barrier] calls DP4A, __syncthreads, basalt::kernels::i8p::codes, basalt::kernels::i8p::hi4_at, basalt::kernels::i8p::lo4_at
- `basalt::prefill::i8::rdna_i8_device_tier` (:1364–1382) — rdna i8 device tier [API] calls cudaGetDevice, cudaGetDeviceProperties
- Trivial group: `basalt::prefill::i8::plane_bytes` (:1386) plane bytes calls pad16; `basalt::prefill::i8::plane_scales` (:1389) plane scales calls pad16, reinterpret_cast, static_cast.
- `basalt::prefill::i8::quantize_into` (:1392–1397) — quantize into [launch]
- Trivial group: `basalt::prefill::i8::quantize` (:1398) quantize calls plane_scales, quantize_into, static_cast; `basalt::prefill::i8::route` (:1401) route.
- `basalt::prefill::i8::gemm_segmented` (:1404–1454) — gemm segmented [launch, gfx] calls dim3, grid, i8_gemm_hip_fallback_kernel, i8_gemm_wmma_128x128_gfx12_kernel, pad16
- `basalt::prefill::i8::gemv_segmented` (:1455–1457) — gemv segmented calls gemm_segmented
- `basalt::prefill::i8::gemm` (:1458–1462) — gemm calls gemm_segmented
- `basalt::prefill::i8::ck` (:1485–1491) — ck [API] calls basalt::log::error, cudaGetErrorString, cudaGetLastError, std::exit
- `basalt::prefill::i8::i8_value` (:1525–1525) — the stored value of a sum: (float) sum * s_token * s_row, then added to the output (Add)
- `basalt::prefill::i8::i8_store2` (:1527–1538) — two neighbouring outputs (r even) of token tk as the epilogue stores them
- `basalt::prefill::i8::quad_transpose` (:1540–1551) — a quad's 4 x 4 words transposed: lane q's word j becomes lane j's word q
- Trivial group: `basalt::prefill::i8::su` (:1570) device helper su calls __cvta_generic_to_shared; `basalt::prefill::i8::ldsm4` (:1571) device helper ldsm4 calls volatile.
- `basalt::prefill::i8::mma_s8` (:1574–1578) — device helper mma s8 calls volatile
- `basalt::prefill::i8::mb_init` (:1579–1581) — device helper mb init [barrier] calls su, volatile
- `basalt::prefill::i8::mb_wait` (:1582–1585) — device helper mb wait [barrier] calls su, volatile
- Trivial group: `basalt::prefill::i8::mb_arrive` (:1586) device helper mb arrive [barrier] calls su, volatile; `basalt::prefill::i8::mb_expect` (:1589) device helper mb expect [barrier] calls su, volatile.
- `basalt::prefill::i8::tma2d` (:1592–1595) — device helper tma2d calls su, volatile
- Trivial group: `basalt::prefill::i8::cp_async4` (:1596) device helper cp async4 calls su, volatile; `basalt::prefill::i8::cp_async_arrive` (:1600) the barrier's arrival once every cp.async this thread issued has landed — [barrier]; `basalt::prefill::i8::consumers_sync` (:1604) the consumer warps alone (the producer warp has its own loop): named barrier 1; `basalt::prefill::i8::sw` (:1608) the TMA 128-byte swizzle of a [rows][128] tile.
- `basalt::prefill::i8::decode_planes` (:1612–1626) — A stage's [BR][128] weight tile of the int8 head's bit planes (a 128-value tile of a row keeps its 128 bytes) decoded in place into the int8 codes: four adjacent lanes a row, each its…
- `basalt::prefill::i8::gemm_kernel` (:1628–1868) — kernel gemm kernel [LDS, atomic, barrier] calls __floats2bfloat162_rn, __shfl_xor_sync, __syncthreads, __syncwarp, atomicAdd
- `basalt::prefill::i8::finish_kernel` (:1872–1887) — The splits' sums of a split-K product added (exact in int32, so in any order) and stored as the GEMM's epilogue would: the same bits as one CTA over the whole K. Two rows a thread.
- `basalt::prefill::i8::gemv_kernel` (:1892–1934) — kernel gemv kernel calls __dp4a, __fadd_rn, __float2bfloat16_rn, __ldg, __shfl_xor_sync
- `basalt::prefill::i8::quantize_kernel` (:1951–1969) — kernel quantize kernel [LDS] calls block_amax, codes4, fabsf, fmaxf, load4
- `basalt::prefill::i8::scale_off` (:1971–1971) — scale off
- `basalt::prefill::i8::encode_fn` (:1976–1988) — encode fn [API] calls cudaGetDriverEntryPointByVersion, cudaGetLastError, reinterpret_cast
- `basalt::prefill::i8::tmap` (:1989–2001) — tmap calls basalt::log::error, const_cast, encode_fn, f, std::exit
- `basalt::prefill::i8::sm_count` (:2003–2014) — sm count [API] calls cudaDeviceGetAttribute, cudaGetDevice, load, store
- `basalt::prefill::i8::check` (:2016–2032) — check calls basalt::log::error, std::exit
- `basalt::prefill::i8::raster_group` (:2036–2054) — The raster's group (token tiles): BASALT_I8_RASTER (0: tokens fastest, else that many token tiles a group), else by the card's L2: tokens fastest below 64 MB (the weights would not stay… — [API]
- `basalt::prefill::i8::tiles_of` (:2056–2061) — tiles of
- `basalt::prefill::i8::wide_stores` (:2063–2066) — the tile epilogue stores 16-byte runs: a Store or StoreBF16 output whose rows start 16-byte aligned
- `basalt::prefill::i8::launch` (:2072–2134) — launch [launch, API] calls basalt::log::error, ck, const_cast, cudaFuncSetAttribute, cudaGetDevice
- Trivial group: `basalt::prefill::i8::plane_bytes` (:2138) plane bytes calls scale_off; `basalt::prefill::i8::plane_scales` (:2139) plane scales calls reinterpret_cast, scale_off, static_cast.
- `basalt::prefill::i8::quantize_into` (:2143–2158) — quantize into [launch] calls basalt::log::error, ck, quantize_kernel, static_cast, std::exit
- `basalt::prefill::i8::quantize` (:2160–2162) — quantize calls plane_scales, quantize_into, static_cast
- `basalt::prefill::i8::plan_of` (:2172–2231) — plan of calls sm_count, split_of, std::ceil, std::min, tiles_of
- `basalt::prefill::i8::route` (:2234–2247) — route calls check, plan_of, wide_stores
- `basalt::prefill::i8::gemm_segmented` (:2249–2266) — gemm segmented calls check, gemv_segmented, launch, plan_of, static_cast
- `basalt::prefill::i8::gemv_segmented` (:2268–2300) — gemv segmented [launch] calls basalt::log::error, ck, const_cast, gemv_kernel, plane_scales
- `basalt::prefill::i8::gemm` (:2302–2306) — gemm calls gemm_segmented

### `src/prefill/mmq/mma.cuh` — 8 functions, 129 lines

- `ggml_cuda_mma::get_i` (:23–34) — device helper get i calls constexpr
- `ggml_cuda_mma::get_j` (:36–47) — device helper get j calls constexpr
- `ggml_cuda_mma::load_generic` (:50–56) — device helper load generic calls get_i, get_j
- `ggml_cuda_mma::load_ldmatrix` (:58–72) — device helper load ldmatrix [gfx] calls basalt::gpu::ldmatrix_x2, volatile
- `ggml_cuda_mma::load_ldmatrix` (:74–88) — device helper load ldmatrix [gfx] calls basalt::gpu::ldmatrix_x2, volatile
- `ggml_cuda_mma::load_ldmatrix` (:90–104) — device helper load ldmatrix [gfx] calls basalt::gpu::ldmatrix_x4, volatile
- `ggml_cuda_mma::mma` (:106–115) — device helper mma [gfx] calls asm, basalt::gpu::mma_m16n8k16_s32_s8
- `ggml_cuda_mma::mma` (:117–128) — device helper mma [gfx] calls asm, basalt::gpu::mma_m16n8k32_s32_s8

### `src/prefill/mmq/mmq.cuh` — 25 functions, 1195 lines

- `mmq_get_q8_1_ds_layout` (:57–90) — mmq get q8 1 ds layout calls GGML_ABORT
- `ggml_cuda_mmq_get_sram_stride` (:117–130) — device helper ggml cuda mmq get sram stride
- Trivial group: `ggml_cuda_mmq_config` (:150) device helper ggml cuda mmq config; `rows_per_warp` (:154) device helper rows per warp.
- `name` (:167–176) — device helper name calls ggml_cuda_mmq_get_config
- Trivial group: `ggml_cuda_mmq_get_rows_per_warp` (:194) device helper ggml cuda mmq get rows per warp calls ggml_cuda_mmq_get_config, rows_per_warp; `ggml_cuda_mmq_get_nbytes_shared_x` (:198) ggml cuda mmq get nbytes shared x calls ggml_cuda_mmq_get_sram_stride.
- `ggml_cuda_mmq_write_back_wmma` (:206–241) — device helper ggml cuda mmq write back wmma calls ggml_cuda_mmq_get_rows_per_warp
- `ggml_cuda_mmq_write_back_mma` (:244–278) — device helper ggml cuda mmq write back mma calls ggml_cuda_mmq_get_rows_per_warp, tile_C::get_i, tile_C::get_j
- `ggml_cuda_mmq_util_funcs` (:286–288) — device helper ggml cuda mmq util funcs
- `ggml_cuda_mmq_get_util_funcs` (:291–485) — device helper ggml cuda mmq get util funcs calls constexpr, ggml_cuda_mmq_get_rows_per_warp, ggml_cuda_mmq_util_funcs
- `ggml_cuda_mmq_get_load_tiles` (:487–490) — device helper ggml cuda mmq get load tiles calls ggml_cuda_mmq_get_util_funcs
- `ggml_cuda_mmq_get_vec_dot` (:492–495) — device helper ggml cuda mmq get vec dot calls ggml_cuda_mmq_get_util_funcs
- `ggml_cuda_mmq_get_write_back` (:497–500) — device helper ggml cuda mmq get write back calls ggml_cuda_mmq_get_util_funcs
- `mul_mat_q_process_tile` (:506–571) — `fixup`: the tile's sums go whole to this block's slot of the fixup buffer, not to dst. y and dst come as a base and the tile's offset: these kernels use every register a thread can… — [LDS, barrier]
- `mmq_x_of` (:580–586) — stride_channel_x apart. One kernel serves both: it adds the channel's and the sample's strides to the row offset, and the launch passes them as zero with pointers. A pointer loaded from…
- `mul_mat_q_stream_k_fixup` (:790–932) — kernel mul mat q stream k fixup [LDS, barrier] calls __syncthreads, fast_div_modulo, fastdiv, fastmodulo, ggml_cuda_get_physical_warp_size
- `mmq_get_nbytes_shared` (:944–949) — mmq get nbytes shared calls GGML_PAD, ggml_cuda_mmq_get_nbytes_shared_x
- `mul_mat_q_raise_smem` (:952–955) — Raises the tile's dynamic shared memory limit once per device (the launches and `mul_mat_q_load` share the flags).
- `launch_mul_mat_q_impl` (:957–1039) — launch mul mat q impl [launch, API] calls CUDA_CHECK, GGML_ASSERT, alloc, block_dims, block_dims_fixup
- `launch_mul_mat_q` (:1041–1049) — launch mul mat q calls GGML_ABORT, constexpr, ggml_cuda_mmq_get_config, launch_mul_mat_q_impl
- `mul_mat_q_switch_J` (:1051–1131) — mul mat q switch J calls GGML_ABORT, basalt::log::error, ggml_cuda_get_device, ggml_cuda_info, ggml_cuda_mmq_get_config
- `mul_mat_q_case` (:1133–1142) — mul mat q case calls mul_mat_q_switch_J
- `mul_mat_q_load_J` (:1147–1161) — Readies every tile mul_mat_q_case may launch for weights of `nrows_x` rows on the current device: loads its kernels and raises their shared memory limit. Done at a tile's first launch…
- `mul_mat_q_load` (:1163–1168) — mul mat q load calls ggml_cuda_get_device, ggml_cuda_info, mul_mat_q_load_J

### `src/prefill/mmq/mmq_common.cuh` — 15 functions, 312 lines

- ⚠ F16 `src/prefill/mmq/mmq_common.cuh:61` — shared-memory macro [16] index unchecked; HIP no-op
- ⚠ F32 `src/prefill/mmq/mmq_common.cuh:37` — WARP_SIZE 32 hard-coded

- Trivial group: `ggml_cuda_get_max_cpy_bytes` (:80) Maximum number of bytes that can be copied in a single instruction.; `ggml_cuda_dp4a` (:85) device helper ggml cuda dp4a calls DP4A.
- `ggml_cuda_pdl_sync` (:92–96) — Programmatic dependent launch: a kernel waits for its predecessor, or signals that the next may start. Below sm_90 (an Ada peer tier) the intrinsics lower to griddepcontrol, which does… — [API]
- `ggml_cuda_pdl_lc` (:98–102) — device helper ggml cuda pdl lc [API] calls cudaTriggerProgrammaticLaunchCompletion
- `init_fastdiv_values` (:113–128) — can be computed using a multiply (high 32b of 64b result) and a shift: n/d = (mulhi(n, mp) + n) >> L;
- `fastdiv` (:130–137) — device helper fastdiv calls __umulhi
- `fastmodulo` (:139–142) — device helper fastmodulo calls fastdiv
- `fast_div_modulo` (:145–150) — Calculate both division and modulo at once, returns <n/divisor, n%divisor>
- `ggml_cuda_pool_alloc` (:259–260) — ggml cuda pool alloc
- `alloc` (:273–278) — size is in number of elements
- `alloc` (:280–283) — alloc
- Trivial group: `get` (:285) get; `ggml_backend_cuda_context` (:300) ggml backend cuda context.
- `pool` (:305–310) — pool calls new_pool_for_device
- `pool` (:311–311) — pool

### `src/prefill/mmq/mmq_config.cuh` — 1 functions, 351 lines

- `ggml_cuda_mmq_get_config` (:9–351) — device helper ggml cuda mmq get config calls CASE, ggml_cuda_mmq_config

### `src/prefill/mmq/mmq_host.cu` — 8 functions, 113 lines

- ⚠ F15 `src/prefill/mmq/mmq_host.cu:96` — pool frees async-in-use buffers for reuse

- `ggml_cuda_error` (:17–20) — ggml cuda error calls basalt::log::error, std::abort
- `ggml_cuda_get_device` (:22–26) — ggml cuda get device [API] calls CUDA_CHECK, cudaGetDevice
- `ggml_cuda_func_load` (:28–48) — ggml cuda func load [API] calls CUDA_CHECK, CUresult, GGML_ABORT, cudaGetDriverEntryPointByVersion, cudaGetFuncBySymbol
- `ggml_cuda_info` (:50–76) — ggml cuda info [API] calls CUDA_CHECK, attr, basalt::core::plan_sms, cudaDeviceGetAttribute, cudaGetDeviceCount
- `CachingPool` (:82–82) — CachingPool
- `alloc` (:86–96) — alloc [API, alloc] calls CUDA_CHECK, cudaMalloc, lk, od, push_back
- `free` (:97–101) — free calls lk
- `ggml_backend_cuda_context::new_pool_for_device` (:109–111) — new pool for device calls CachingPool, std::unique_ptr

### `src/prefill/mmq/mmq_load_tiles.cuh` — 22 functions, 1114 lines

- `ggml_cuda_mmq_load_tiles_q2_0` (:13–77) — device helper ggml cuda mmq load tiles q2 0 calls __byte_perm, ggml_cuda_get_physical_warp_size, ggml_cuda_mmq_get_I, ggml_cuda_mmq_get_nthreads, ggml_cuda_mmq_get_sram_stride
- `ggml_cuda_mmq_load_tiles_q8_0` (:79–126) — device helper ggml cuda mmq load tiles q8 0 calls get_int_b2, ggml_cuda_get_physical_warp_size, ggml_cuda_mmq_get_I, ggml_cuda_mmq_get_nthreads, ggml_cuda_mmq_get_sram_stride
- `ggml_cuda_mmq_load_tiles_iq1_s` (:130–175) — IQ1_S: eight grid values per call from the 11-bit index, one 3-bit scale and one grid shift per 32 values; the shift term rides in the half2 (scale, scale*delta) the q8_1 x q8_1 dot reads.
- `ggml_cuda_mmq_load_tiles_iq1_m` (:179–225) — IQ1_M: eight grid values per 11-bit index, a grid shift of +-1/8 per eight values and a 3-bit scale per 16 values. The int8 weight is 8 * (code - 1) +- 1, exact; the scale per 16 values…
- `ggml_cuda_mmq_load_tiles_iq2_xxs` (:227–273) — device helper ggml cuda mmq load tiles iq2 xxs calls __vcmpne4, __vsub4, get_int_b2, ggml_cuda_get_physical_warp_size, ggml_cuda_mmq_get_I
- `ggml_cuda_mmq_load_tiles_iq2_xs` (:275–322) — device helper ggml cuda mmq load tiles iq2 xs calls __vcmpne4, __vsub4, get_int_b2, ggml_cuda_get_physical_warp_size, ggml_cuda_mmq_get_I
- `ggml_cuda_mmq_load_tiles_iq2_s` (:324–373) — device helper ggml cuda mmq load tiles iq2 s calls __vcmpne4, __vsub4, get_int_b2, ggml_cuda_get_physical_warp_size, ggml_cuda_mmq_get_I
- `ggml_cuda_mmq_load_tiles_iq3_xxs` (:375–421) — device helper ggml cuda mmq load tiles iq3 xxs calls __vcmpne4, __vsub4, get_int_b2, ggml_cuda_get_physical_warp_size, ggml_cuda_mmq_get_I
- `ggml_cuda_mmq_load_tiles_iq3_s` (:423–474) — device helper ggml cuda mmq load tiles iq3 s calls __vcmpne4, __vsub4, get_int_b2, ggml_cuda_get_physical_warp_size, ggml_cuda_mmq_get_I
- `ggml_cuda_mmq_load_tiles_iq4_xs` (:476–526) — device helper ggml cuda mmq load tiles iq4 xs calls __half2float, get_int_b4, get_int_from_table_16, ggml_cuda_get_physical_warp_size, ggml_cuda_mmq_get_I
- `ggml_cuda_mmq_load_tiles_iq4_nl` (:528–578) — device helper ggml cuda mmq load tiles iq4 nl calls __half2float, get_int_b2, get_int_from_table_16, ggml_cuda_get_physical_warp_size, ggml_cuda_mmq_get_I
- `ggml_cuda_mmq_load_tiles_mxfp4` (:582–632) — MXFP4 (Basalt): the IQ4_NL tile layout and dot (one float scale per 32-value block) - same traits (QK 32, QI 4), same nibble layout. The blocks are 17 bytes, so their qs is unaligned and…
- `ggml_cuda_mmq_nvfp4_scale` (:636–642) — NVFP4 (Basalt): the UE4M3 sub-block scale as ggml decodes it (half the value, kvalues_fp4 being doubled; 0 and 0x7F as 0, bit 7 ignored), built from its bits: the same float as the…
- `ggml_cuda_mmq_load_tiles_nvfp4` (:648–685) — NVFP4 (Basalt): one thread per 16-value sub-block. Its 8 code bytes hold value j in the low nibble of byte j and value j + 8 in the high one, so the tile gets 4 ints in value order and…
- `ggml_cuda_mmq_load_tiles_q5_0` (:687–750) — device helper ggml cuda mmq load tiles q5 0 calls __vsubss4, get_int_b2, ggml_cuda_get_physical_warp_size, ggml_cuda_mmq_get_I, ggml_cuda_mmq_get_nthreads
- `ggml_cuda_mmq_load_tiles_q5_1` (:752–813) — device helper ggml cuda mmq load tiles q5 1 calls get_int_b4, ggml_cuda_get_physical_warp_size, ggml_cuda_mmq_get_I, ggml_cuda_mmq_get_nthreads, ggml_cuda_mmq_get_sram_stride
- `ggml_cuda_mmq_load_tiles_q2_K` (:815–855) — device helper ggml cuda mmq load tiles q2 K calls __hmul2, get_int_b2, ggml_cuda_get_physical_warp_size, ggml_cuda_mmq_get_I, ggml_cuda_mmq_get_nthreads
- `ggml_cuda_mmq_load_tiles_q3_K` (:857–928) — device helper ggml cuda mmq load tiles q3 K calls __vsubss4, get_int_b2, ggml_cuda_get_physical_warp_size, ggml_cuda_mmq_get_I, ggml_cuda_mmq_get_nthreads
- `unpack_scales_q45_K` (:930–938) — device helper unpack scales q45 K
- `ggml_cuda_mmq_load_tiles_q4_K` (:940–993) — device helper ggml cuda mmq load tiles q4 K calls get_int_b4, ggml_cuda_get_physical_warp_size, ggml_cuda_mmq_get_I, ggml_cuda_mmq_get_nthreads, ggml_cuda_mmq_get_sram_stride
- `ggml_cuda_mmq_load_tiles_q5_K` (:995–1059) — device helper ggml cuda mmq load tiles q5 K calls get_int_b4, ggml_cuda_get_physical_warp_size, ggml_cuda_mmq_get_I, ggml_cuda_mmq_get_nthreads, ggml_cuda_mmq_get_sram_stride
- `ggml_cuda_mmq_load_tiles_q6_K` (:1063–1114) — Q6_K: the 6-bit codes (minus 32) as signed int8 in value order, and one float scale (d times the int8 sub-scale) per 16 values, in the layout ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_mma reads.

### `src/prefill/mmq/mmq_vec_dot.cuh` — 7 functions, 679 lines

- `ggml_cuda_mmq_vec_dot_q8_0_q8_1_wmma` (:24–102) — device helper ggml cuda mmq vec dot q8 0 q8 1 wmma [gfx] calls __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32, __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12, __low2float, ggml_cuda_mmq_get_rows_per_warp,…
- `ggml_cuda_mmq_vec_dot_q8_1_q8_1_wmma` (:104–186) — device helper ggml cuda mmq vec dot q8 1 q8 1 wmma [gfx] calls __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32, __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12, __half22float2, ggml_cuda_mmq_get_rows_per_warp,…
- `ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_wmma` (:188–270) — device helper ggml cuda mmq vec dot q8 0 16 q8 1 wmma [gfx] calls __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32, __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12, ggml_cuda_mmq_get_rows_per_warp, ggml_cuda_mmq_get_sram_stride
- `ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma` (:273–351) — device helper ggml cuda mmq vec dot q8 0 q8 1 mma calls __low2float, ggml_cuda_mmq_get_rows_per_warp, ggml_cuda_mmq_get_sram_stride, load_generic, load_ldmatrix
- `ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma` (:354–427) — Formats with a per-block scale and minimum (Q5_1, Q4_K, Q5_K) against DS4 activations: d_x*d_y*dot + m_x*s_y.
- `ggml_cuda_mmq_vec_dot_q2_K_q8_1_mma` (:430–550) — Q2_K: a scale and a minimum per 16 values, against D2S6 activations
- `ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_mma` (:553–679) — Used for Q3_K, IQ2_S, and IQ2_XS: — [gfx]

### `src/prefill/mmq/quantize.cu` — 6 functions, 279 lines

- `mmq_q8_clamp` (:10–13) — device helper mmq q8 clamp calls isnan, roundf
- `quantize_mmq_q8_1` (:18–109) — One thread quantizes 4 consecutive floats; the 8 threads of a 32-value block share one scale (and, for DS4, the sum of its rounded values times the scale); for D2S6 the 16 threads of 64…
- `quantize_mmq_q8_1_cuda` (:111–136) — quantize mmq q8 1 cuda [launch] calls GGML_ASSERT, block_size, mmq_get_q8_1_ds_layout, num_blocks, quantize_mmq_q8_1
- `clamped_swiglu_val` (:138–147) — device helper clamped swiglu val calls __expf, __fdiv_rn, fmaxf, fminf
- `swiglu_clamped_quantize_mmq_q8_1` (:149–250) — kernel swiglu clamped quantize mmq q8 1 calls __float2half, __shfl_xor_sync, basalt::kernels::q8_1_ds, basalt::kernels::q8_1_finite, clamped_swiglu_val
- `swiglu_clamped_quantize_mmq_q8_1_cuda` (:252–279) — swiglu clamped quantize mmq q8 1 cuda [launch] calls GGML_ASSERT, block_size, launch, mmq_get_q8_1_ds_layout, num_blocks

### `src/prefill/mmq/quantize_swiglu.cu` — 4 functions, 163 lines

- `mmq_q8_clamp_exact` (:11–14) — device helper mmq q8 clamp exact calls isnan, roundf
- `exact_swiglu_val` (:16–28) — device helper exact swiglu val calls expf, fmaxf, fminf
- `swiglu_clamped_quantize_exact_mmq_q8_1` (:30–131) — kernel swiglu clamped quantize exact mmq q8 1 calls __fdividef, __float2half, __shfl_xor_sync, basalt::kernels::q8_1_ds, basalt::kernels::q8_1_finite
- `swiglu_clamped_quantize_exact_mmq_q8_1_cuda` (:135–163) — swiglu clamped quantize exact mmq q8 1 cuda [launch] calls GGML_ASSERT, block_size, launch, mmq_get_q8_1_ds_layout, num_blocks

### `src/prefill/mmq/vecdotq.cuh` — 5 functions, 74 lines

- `get_int_b2` (:12–19) — device helper get int b2
- `get_int_b1` (:21–30) — device helper get int b1
- `get_int_b4` (:32–34) — device helper get int b4
- `get_int_from_table_16` (:39–63) — q4 contains 8 indices with 4 bit each. This function selects those bytes from table that are at those indices and returns them as int2. The first int contains the bytes with even indices…
- `unpack_ksigns` (:65–72) — device helper unpack ksigns calls __popc

### `src/prefill/moe_fp4.cu` — 147 functions, 6083 lines

- ⚠ F01 `src/prefill/moe_fp4.cu:476` — arch dispatch cached once for all devices
- ⚠ F06 `src/prefill/moe_fp4.cu:4154` — unchecked static blk_off alloc, shared across streams
- ⚠ F07 `src/prefill/moe_fp4.cu:4142` — run_experts/run bounds and grid dims unenforced
- ⚠ F19 `src/prefill/moe_fp4.cu:1478` — warp-uniform early exit before barrier

- `e2m1_lut` (:20–26) — device helper e2m1 lut
- `f32_to_e2m1` (:27–40) — device helper f32 to e2m1 calls fabsf
- `ue4m3_to_f32` (:41–48) — device helper ue4m3 to f32 calls __uint_as_float, static_cast, uint32_t
- `f32_to_ue4m3` (:49–51) — device helper f32 to ue4m3 calls __nv_cvt_float_to_fp8, fmaxf
- `warp_max` (:52–56) — device helper warp max calls __shfl_xor_sync, fmaxf
- `gelu_tanh` (:57–59) — device helper gelu tanh calls tanhf
- `eval_act` (:60–79) — device helper eval act calls expf, fmaxf, fminf, gelu_tanh, tanhf
- Trivial group: `tok_scale_off` (:82) Flat row-major token planes: codes [rows][cols/2], then UE4M3 scales [rows][cols/16].; `tile_stride_bytes` (:87) Tile planes: each tile is 64 rows x cols values -> codes [64 * cols / 2] + scales [64 * cols / 16]..
- `plan_kernel` (:91–100) — kernel plan kernel
- `plan_blocks_kernel` (:102–119) — kernel plan blocks kernel
- `rebase_kernel` (:121–124) — kernel rebase kernel
- `quantize_tokens_kernel` (:126–203) — kernel quantize tokens kernel [LDS, barrier] calls __syncthreads, basalt::kernels::f32_from_bf16, basalt::kernels::f32_from_f16, constexpr, e2m1_lut
- `quantize_tiled_kernel` (:205–314) — kernel quantize tiled kernel [LDS, barrier] calls __syncthreads, basalt::kernels::f32_from_bf16, basalt::kernels::f32_from_f16, constexpr, e2m1_lut
- `dot_nvfp4_row` (:316–361) — device helper dot nvfp4 row calls e2m1_lut, fmaf, ue4m3_to_f32
- `moe_fp4_run_kernel` (:363–412) — kernel moe fp4 run kernel calls basalt::kernels::f16_from_f32, dot_nvfp4_row, eval_act, reinterpret_cast, static_cast
- `gather_tails_kernel` (:414–421) — kernel gather tails kernel calls reinterpret_cast
- `batch_gate_up_kernel` (:423–446) — kernel batch gate up kernel calls basalt::kernels::bf16_from_f32, dot_nvfp4_row, eval_act, reinterpret_cast, static_cast
- `batch_down_kernel` (:448–469) — kernel batch down kernel calls basalt::kernels::bf16_from_f32, dot_nvfp4_row, static_cast, tile_stride_bytes
- `is_wmma_device` (:476–485) — is wmma device [API] calls cudaGetDevice, cudaGetDeviceProperties
- `find_expert_for_tile` (:487–495) — device helper find expert for tile
- `e2m1_pair_to_f16x2` (:497–501) — device helper e2m1 pair to f16x2 [gfx] calls __builtin_amdgcn_perm
- `ue4m3_to_f16` (:503–512) — device helper ue4m3 to f16 [gfx] calls __builtin_amdgcn_perm, __builtin_memcpy, static_cast, uint32_t
- `load_act_raw_64` (:517–542) — device helper load act raw 64 calls reinterpret_cast, tile_stride_bytes
- `moe_lds_barrier_gfx11` (:545–547) — device helper moe lds barrier gfx11 [gfx] calls volatile
- `store_act_tile_64` (:550–596) — device helper store act tile 64 [gfx] calls __builtin_memcpy, e2m1_pair_to_f16x2, reinterpret_cast, ue4m3_to_f16
- `load_w_raw_64` (:598–627) — device helper load w raw 64 calls reinterpret_cast
- `store_w_tile_64` (:629–663) — device helper store w tile 64 calls __builtin_memcpy, e2m1_pair_to_f16x2, reinterpret_cast, ue4m3_to_f16
- `load_w_raw_128` (:667–691) — device helper load w raw 128 calls reinterpret_cast
- `store_w_tile_128` (:693–739) — device helper store w tile 128 [gfx] calls __builtin_memcpy, e2m1_pair_to_f16x2, reinterpret_cast, ue4m3_to_f16
- `ue4m3_to_f32_fp8` (:744–746) — device helper ue4m3 to f32 fp8 [gfx] calls __builtin_amdgcn_cvt_f32_fp8, uint32_t
- `lds_sync_gfx12` (:747–752) — device helper lds sync gfx12 [gfx] calls __builtin_amdgcn_s_barrier_signal, __builtin_amdgcn_s_barrier_wait, volatile
- `e2m1_bytes_to_fp8x4` (:754–758) — device helper e2m1 bytes to fp8x4 [gfx] calls __builtin_amdgcn_perm
- `e2m1_seq8_to_fp8x8` (:760–766) — device helper e2m1 seq8 to fp8x8 [gfx] calls __builtin_amdgcn_perm, e2m1_bytes_to_fp8x4, make_uint2
- `store_act_tile_64_fp8` (:768–788) — device helper store act tile 64 fp8 calls e2m1_seq8_to_fp8x8, make_uint2, reinterpret_cast, ue4m3_to_f32_fp8
- `store_w_tile_128_fp8` (:790–815) — device helper store w tile 128 fp8 calls e2m1_bytes_to_fp8x4, make_uint2, reinterpret_cast, ue4m3_to_f32_fp8
- `batch_gate_up_wmma_kernel` (:820–1102) — Native gfx1201 FP16 WMMA v3 fused gate+up+SwiGLU: BM=64, BN_feat=64 (128 w_rows), BK=64, 4 warps (2x2). Halves global activation reads and boosts WMMA/LDS-load ratio from 0.80 to 1.33… — [LDS, barrier, gfx]
- `load_w_raw_128_single` (:1104–1130) — device helper load w raw 128 single calls __builtin_nontemporal_load, aligned, ext_vector_type, reinterpret_cast
- `batch_down_wmma_kernel` (:1134–1347) — Native gfx1201 FP16 WMMA v3 down projection: BM=64, BN=128, BK=64, 4 warps (2x2), each warp computes 32x64. Halves a4h global reads and dequant work while fitting 2 WGs/CU (27 KiB LDS). — [LDS, barrier, gfx]
- `store_act_tile_128_fp8` (:1352–1373) — device helper store act tile 128 fp8 calls e2m1_seq8_to_fp8x8, make_uint2, reinterpret_cast, ue4m3_to_f32_fp8
- `store_w_tile_128_256t_fp8` (:1375–1401) — device helper store w tile 128 256t fp8 calls e2m1_bytes_to_fp8x4, make_uint2, reinterpret_cast, ue4m3_to_f32_fp8
- `batch_gate_up_wmma_128_gfx12_kernel` (:1407–1672) — Native gfx12 BM=128, BN_feat=64 (128 w_rows), BK=64 FP8 WMMA fused gate+up+SwiGLU (256 threads = 4x2 warps, 20 KiB LDS -> 3 WGs/CU). Doubles weight reuse across M, halves per-thread… — [LDS, barrier, gfx]
- `batch_down_wmma_128_gfx12_kernel` (:1675–1933) — Native gfx12 BM=128, BN=128, BK=64 FP8 WMMA down projection (256 threads = 4x2 warps, 20 KiB LDS -> 3 WGs/CU). — [LDS, barrier, gfx]
- `quantize_tiled_batch_bf16_kernel` (:1936–2040) — Compact tile-indexed quantization for run_batch (eliminates millions of empty blocks).
- `is_gfx12_device` (:2042–2050) — is gfx12 device [API, gfx] calls cudaGetDevice, cudaGetDeviceProperties
- `a4_bytes` (:2054–2057) — a4 bytes calls tile_stride_bytes
- `scale_count` (:2058–2061) — scale count
- `plan` (:2062–2064) — plan [launch] calls plan_kernel
- `rebase` (:2065–2067) — rebase [launch] calls rebase_kernel
- `plan_blocks` (:2068–2070) — plan blocks [launch] calls plan_blocks_kernel
- `token_bytes` (:2071–2073) — token bytes calls tok_scale_off
- `quantize_tokens` (:2074–2078) — quantize tokens [launch] calls static_cast
- `quantize_tokens_f16` (:2079–2083) — quantize tokens f16 [launch] calls static_cast
- `quantize_tiled_compact_kernel` (:2084–2309) — kernel quantize tiled compact kernel [LDS, barrier] calls __builtin_memcpy, __syncthreads, basalt::kernels::f32_from_bf16, basalt::kernels::f32_from_f16, constexpr
- `quantize` (:2311–2322) — quantize [launch] calls static_cast
- `quantize_f16` (:2323–2329) — quantize f16 [launch] calls static_cast
- `load_act_raw_256` (:2346–2378) — device helper load act raw 256 calls constexpr, reinterpret_cast, tile_stride_bytes
- `dequant_e2m1_16` (:2380–2401) — device helper dequant e2m1 16 calls __builtin_memcpy, e2m1_pair_to_f16x2, ue4m3_to_f16
- `store_act_tile_256` (:2403–2424) — device helper store act tile 256 calls constexpr, dequant_e2m1_16, reinterpret_cast
- `load_w_raw_128_256` (:2426–2455) — device helper load w raw 128 256 calls reinterpret_cast
- `store_w_tile_128_256` (:2457–2491) — device helper store w tile 128 256 calls __builtin_memcpy, e2m1_pair_to_f16x2, reinterpret_cast, ue4m3_to_f16
- `moe_fp4_run_wmma_kernel` (:2494–2702) — 8-warp FP16 WMMA NVFP4 MoE GEMM: BM=64, BN=64(swiglu)/128(down), BK=64, 2x A-reuse, zero scratch spill on gfx11. — [LDS, barrier, gfx]
- `dequant_w_e2m1_16` (:2712–2732) — device helper dequant w e2m1 16 calls __builtin_memcpy, e2m1_pair_to_f16x2, ue4m3_to_f16
- `moe_fp4_run_wmma_128_kernel` (:2734–4252) — kernel moe fp4 run wmma 128 kernel [launch, LDS, barrier, API, gfx, alloc] calls _Float16, __builtin_amdgcn_fdot2, __builtin_amdgcn_s_barrier_signal, __builtin_amdgcn_s_barrier_wait, __builtin_amdgcn_s_setprio
- `moe_fp4_run_wmma_128_kernel` (:2738–3399) — kernel moe fp4 run wmma 128 kernel [LDS, barrier, gfx] calls __builtin_amdgcn_fdot2, __builtin_amdgcn_s_setprio, __builtin_amdgcn_sched_barrier, __builtin_amdgcn_wmma_f32_16x16x16_f16_w32,…
- `load_act_raw_64_ex` (:3410–3445) — device helper load act raw 64 ex calls reinterpret_cast, tile_stride_bytes
- `store_act_tile_64_ex` (:3447–3471) — device helper store act tile 64 ex calls dequant_e2m1_16, reinterpret_cast
- `load_act_raw_64_ex_256` (:3481–3512) — device helper load act raw 64 ex 256 calls reinterpret_cast, tile_stride_bytes
- `store_act_tile_64_ex_256` (:3514–3534) — device helper store act tile 64 ex 256 calls dequant_e2m1_16, reinterpret_cast
- `load_w_raw_128_256` (:3541–3559) — device helper load w raw 128 256 calls reinterpret_cast
- `load_w_raw_128_single_256` (:3561–3579) — device helper load w raw 128 single 256 calls reinterpret_cast
- `store_w_tile_128_256` (:3581–3615) — device helper store w tile 128 256 calls __builtin_memcpy, e2m1_pair_to_f16x2, reinterpret_cast, ue4m3_to_f16
- `moe_fp4_run_wmma_wide_kernel` (:3620–3781) — kernel moe fp4 run wmma wide kernel [LDS, barrier, gfx] calls __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12, __syncthreads, address_space, basalt::kernels::f16_from_f32, constexpr
- `moe_fp4_run_wmma_128_gfx12_kernel` (:3786–4064) — Native gfx12 BM=128, BN=128, BK=32 FP16 WMMA kernel (256 threads = 4x2 warps, 16 KiB XOR-swizzled LDS). Doubles weight reuse (128 tokens/WG via blk_off), halves weight loads & dequant,… — [LDS, gfx]
- `run` (:4067–4136) — run [launch, gfx] calls grid, is_gfx12_device, is_wmma_device, moe_fp4_run_kernel
- `gather_tails` (:4137–4140) — gather tails [launch] calls gather_tails_kernel
- `run_experts` (:4141–4200) — run experts [API, alloc] calls cudaGetDevice, cudaMalloc, plan, plan_blocks, quantize
- `run_length` (:4201–4206) — run length
- `run_group` (:4207–4216) — run group calls run_experts, run_length
- `tma_fits` (:4217–4217) — tma fits calls is_wmma_device
- `run_batch` (:4218–4249) — run batch [launch, gfx] calls batch_down_kernel, batch_down_wmma_128_gfx12_kernel, batch_down_wmma_kernel, batch_gate_up_kernel, batch_gate_up_wmma_128_gfx12_kernel
- Trivial group: `warm` (:4250) warm; `basalt::prefill::fp4::stages` (:4282) TWO: a stage holds both activation terms of its 128 columns and the weights once, three stages (99 KB a block at most); `basalt::prefill::fp4::smem_bytes` (:4283) TWO: a stage holds both activation terms of its 128 columns and the weights once, three stages (99 KB a block at most).
- `basalt::prefill::fp4::ck` (:4286–4291) — ck [API] calls basalt::log::error, core::end_engine, cudaGetErrorString
- `basalt::prefill::fp4::smem_addr` (:4293–4293) — device helper smem addr calls __cvta_generic_to_shared
- `basalt::prefill::fp4::ldmatrix_x4` (:4295–4298) — device helper ldmatrix x4 calls volatile
- `basalt::prefill::fp4::mma_fp4` (:4301–4309) — c += A (16 tokens x 64 values, E2M1 with a UE4M3 scale per 16) * B (64 x 8 weight rows, same format)
- Trivial group: `basalt::prefill::fp4::cp_async8` (:4311) device helper cp async8 calls smem_addr, volatile; `basalt::prefill::fp4::cp_async16` (:4314) device helper cp async16 calls smem_addr, volatile; `basalt::prefill::fp4::cp_commit` (:4317) device helper cp commit calls volatile; `basalt::prefill::fp4::cp_wait` (:4318) device helper cp wait calls volatile; `basalt::prefill::fp4::swz` (:4322) the byte of a 64-byte tile row holding logical byte lb of row rr: the four 16-byte chunks rotate with the row so that eight rows of an ldmatrix read different banks.
- `basalt::prefill::fp4::plan_kernel` (:4326–4334) — kernel plan kernel
- `basalt::prefill::fp4::plan_blocks_kernel` (:4337–4364) — tile_off and blk_off of n experts (n <= 1024): one block, a scan of each expert's tiles and blocks — [LDS, barrier]
- `basalt::prefill::fp4::rebase_kernel` (:4366–4369) — kernel rebase kernel
- `basalt::prefill::fp4::e2m1_mag` (:4380–4384) — round to nearest even on x / (scale * g). A sub-block's 8 bytes hold value j in the low nibble of byte j and value j + 8 in the high one (the layout of an NVFP4 weight sub-block).…
- `basalt::prefill::fp4::e2m1_block` (:4387–4396) — 16 values times inv into E2M1 codes (the sub-block layout below)
- `basalt::prefill::fp4::e2m1_residual` (:4399–4409) — A sub-block's 16 dequantized values (codes w, scale sd_g) subtracted from x: the residual the second term rounds
- `basalt::prefill::fp4::ld16` (:4415–4421) — TWO: each row as two terms, its FP4 rounding and the FP4 rounding of what that leaves (one token scale): the planes hold 2 * cols values a row, the k-tiles alternating first term /…
- `basalt::prefill::fp4::ld16` (:4422–4430) — device helper ld16 calls __half22float2, reinterpret_cast
- `basalt::prefill::fp4::quantize_f16_kernel` (:4545–4619) — Single-pass fp16 -> two-term FP4 quantizer for small NBL (e.g. cols = 1152 -> NBL = 3): loads each 16-value sub-block once as two uint4s (32 B) into registers, finds row amax, then…
- `basalt::prefill::fp4::b_row` (:4648–4651) — The weight row behind B tile row sr of block rb: 128 consecutive rows, or (SWIGLU) the block's 64 gate rows and the 64 up rows of the same outputs
- `basalt::prefill::fp4::b_tile_row` (:4653–4656) — The first B tile row of a warp's n-tile r: with SWIGLU, tiles 0-1 are gate rows and 2-3 the up rows of the same outputs
- `basalt::prefill::fp4::swiglu_cap` (:4664–4686) — mmq::swiglu's softcapped form: (cg tanh(g / cg)) sigmoid(g) (cu tanh(u / cu)) s_down, g and u tail-scaled (either softcap <= 0 leaves that branch uncapped; both 0: the plain tail-scaled…
- `basalt::prefill::fp4::gelu_gate` (:4689–4692) — The tail-scaled GELU gate (tanh form): gelu_tanh(g s_gate) (u s_up) s_down
- `basalt::prefill::fp4::flat_gate` (:4694–4704) — The FLAT gate/up product's activation: the GELU gate, clamped SwiGLU, or the softcapped SwiGLU
- `basalt::prefill::fp4::swiglu_tail` (:4706–4718) — device helper swiglu tail calls asm
- `basalt::prefill::fp4::b_row256` (:4944–4947) — device helper b row256
- `basalt::prefill::fp4::b_tile_row256` (:4948–4951) — device helper b tile row256
- `basalt::prefill::fp4::load_stage256` (:4953–4984) — device helper load stage256 calls b_row256, cp_async16, cp_async8
- `basalt::prefill::fp4::gemm_kernel_256` (:4986–5145) — kernel gemm kernel 256 [LDS, barrier] calls __floats2half2_rn, __syncthreads, __vcmpeq4, b_row256, b_tile_row256
- `basalt::prefill::fp4::tails_kernel` (:5147–5150) — kernel tails kernel
- `basalt::prefill::fp4::batch_gemm_kernel` (:5171–5305) — kernel batch gemm kernel [LDS, barrier] calls __floats2bfloat162_rn, __fmul_rn, __syncthreads, __vcmpeq4, b_row
- `basalt::prefill::fp4::quantize_bf16_kernel` (:5309–5372) — Single-pass BF16 -> FP4 quantizer for cols = 640 or 512 (NBL = 2 or 1): reads each row once into registers (half the traffic of FP32 and no second global load), placing tiles directly at…
- `basalt::prefill::fp4::launch_batch` (:5374–5386) — launch batch [launch, API] calls batch_gemm_kernel, ck, cudaFuncSetAttribute, cudaGetDevice, cudaGetLastError
- `basalt::prefill::fp4::tma::mbar_init` (:5456–5458) — device helper mbar init [barrier] calls smem_addr, volatile
- `basalt::prefill::fp4::tma::mbar_wait` (:5459–5466) — device helper mbar wait [barrier] calls smem_addr, volatile
- Trivial group: `basalt::prefill::fp4::tma::mbar_arrive` (:5467) device helper mbar arrive [barrier] calls smem_addr, volatile; `basalt::prefill::fp4::tma::mbar_expect_tx` (:5470) device helper mbar expect tx [barrier] calls smem_addr, volatile; `basalt::prefill::fp4::tma::cp_arrive` (:5474) the barrier's arrival once every cp.async this thread issued has landed — [barrier].
- `basalt::prefill::fp4::tma::tma_load_2d` (:5477–5482) — device helper tma load 2d calls smem_addr, volatile
- `basalt::prefill::fp4::tma::fence_reads` (:5485–5485) — A stage's generic-proxy reads ordered before its async-proxy refill
- `basalt::prefill::fp4::tma::kernel` (:5487–5714) — kernel kernel [LDS, barrier] calls __floats2bfloat162_rn, __fmul_rn, __syncthreads, __syncwarp, __vcmpeq4
- `basalt::prefill::fp4::tma::encode_fn` (:5719–5731) — encode fn [API] calls cudaGetDriverEntryPointByVersion, cudaGetLastError, reinterpret_cast
- `basalt::prefill::fp4::tma::error_name_fn` (:5736–5748) — error name fn [API] calls cudaGetDriverEntryPointByVersion, cudaGetLastError, reinterpret_cast
- `basalt::prefill::fp4::tma::fits` (:5751–5751) — widths the TMA kernels take: whole stages, 16-byte weight rows
- `basalt::prefill::fp4::tma::launch` (:5754–5798) — One product of the batch: the weight matrix at blob + w_off of map_rows rows of k values — [launch, API]
- Trivial group: `basalt::prefill::fp4::tma_fits` (:5804) tma fits calls tma::fits; `basalt::prefill::fp4::a4_bytes` (:5806) a4 bytes; `basalt::prefill::fp4::scale_count` (:5809) scale count.
- `basalt::prefill::fp4::plan` (:5813–5816) — plan [launch, API] calls ck, cudaGetLastError, plan_kernel
- `basalt::prefill::fp4::plan_blocks` (:5818–5822) — plan blocks [launch, API] calls basalt::log::error, ck, cudaGetLastError, plan_blocks_kernel, std::exit
- `basalt::prefill::fp4::rebase` (:5824–5827) — rebase [launch, API] calls ck, cudaGetLastError, rebase_kernel
- `basalt::prefill::fp4::quantize` (:5829–5846) — quantize [launch, API] calls basalt::log::error, ck, cudaGetLastError, quantize_kernel, std::exit
- `basalt::prefill::fp4::quantize_f16` (:5848–5857) — quantize f16 [launch, API] calls basalt::log::error, ck, cudaGetLastError, quantize_f16_kernel, std::exit
- `basalt::prefill::fp4::quantize_tokens_f16` (:5859–5867) — quantize tokens f16 [launch, API] calls basalt::log::error, ck, cudaGetLastError, quantize_kernel, std::exit
- `basalt::prefill::fp4::token_bytes` (:5869–5869) — token bytes
- `basalt::prefill::fp4::quantize_tokens` (:5871–5888) — quantize tokens [launch, API] calls basalt::log::error, ck, cudaGetLastError, quantize_kernel, std::exit
- `basalt::prefill::fp4::gather_tails` (:5890–5895) — gather tails [launch, API] calls ck, cudaGetLastError, tails_kernel
- `basalt::prefill::fp4::launch256` (:5911–5922) — launch256 [launch, API] calls ck, cudaFuncSetAttribute, cudaGetDevice, cudaGetLastError, gemm_kernel_256
- `basalt::prefill::fp4::run` (:5924–5974) — run calls basalt::log::error, grid, grid256, launch, launch256
- `basalt::prefill::fp4::run_length` (:5976–5984) — run length
- `basalt::prefill::fp4::run_experts` (:5986–6009) — run experts calls basalt::log::error, plan, quantize, rebase, run
- `basalt::prefill::fp4::run_group` (:6011–6020) — run group calls run_experts, run_length
- `basalt::prefill::fp4::run_batch` (:6022–6075) — run batch [launch, API] calls basalt::log::error, ck, cudaGetLastError, dim3, launch_batch
- `basalt::prefill::fp4::warm` (:6077–6081) — warm [API] calls cudaFuncGetAttributes, cudaGetLastError

### `src/prefill/moe_mmq.cu` — 33 functions, 413 lines

- `basalt::prefill::mmq::ck` (:16–21) — ck [API] calls basalt::log::error, cudaGetErrorString, std::exit
- `basalt::prefill::mmq::pad512` (:23–23) — pad512
- `basalt::prefill::mmq::copy16_kernel` (:26–34) — `t` (optional): 16 more bytes (an NVFP4 expert's scale tail) to t_dst
- `basalt::prefill::mmq::copy16_group_kernel` (:42–53) — kernel copy16 group kernel
- `basalt::prefill::mmq::copy1_kernel` (:54–62) — kernel copy1 kernel
- `basalt::prefill::mmq::q2_kernel` (:67–93) — Pack blob: gate/up codes [1280][640 B], down codes [2560][160 B], gate/up scales [1280][40] f16, down scales [2560][10] f16 (the layout of prefill/kernels.cu's blob_dequant_kernel). A…
- `basalt::prefill::mmq::swiglu_kernel` (:95–129) — kernel swiglu kernel calls __expf, __fmul_rn, constexpr, expf, tanhf
- `basalt::prefill::mmq::iota_kernel` (:131–134) — kernel iota kernel
- `basalt::prefill::mmq::gather_q8_stage` (:138–143) — Word `w` (16 bytes) of row `r` of a gathered q8_1 buffer: the activation blocks lie block-column by block-column, each column holding one block of every row, so row r of `dst` takes the…
- `basalt::prefill::mmq::gather_q8_kernel` (:145–149) — kernel gather q8 kernel calls gather_q8_stage
- `basalt::prefill::mmq::blocks` (:151–151) — blocks
- `basalt::prefill::mmq::with_type` (:154–181) — f(std::integral_constant<ggml_type, t>) for a type `supported` names.
- `basalt::prefill::mmq::built` (:185–185) — built
- `basalt::prefill::mmq::supported` (:187–204) — supported
- `basalt::prefill::mmq::fits` (:206–230) — fits calls basalt::log::warn, ggml_cuda_info, ggml_cuda_mmq_get_config, ggml_type_name, mmq_get_nbytes_shared
- `basalt::prefill::mmq::matrix_bytes` (:232–234) — matrix bytes calls ggml_blck_size, ggml_type_size
- `basalt::prefill::mmq::read_past_bytes` (:236–239) — read past bytes calls ggml_blck_size, ggml_type_size
- `basalt::prefill::mmq::gu_slot_bytes` (:241–250) — gu slot bytes calls ggml_type_size, matrix_bytes
- Trivial group: `basalt::prefill::mmq::q8_bytes` (:252) q8 bytes calls pad512; `basalt::prefill::mmq::q8_blocks` (:256) q8 blocks calls pad512.
- `basalt::prefill::mmq::quantize` (:258–263) — quantize [API] calls ck, cudaGetLastError, pad512, quantize_mmq_q8_1_cuda
- `Context::Context` (:265–269) — Context [API] calls cudaGetDevice, ggml_backend_cuda_context
- `Context::run` (:272–287) — run [API] calls ck, cudaGetLastError, ggml_blck_size, ggml_type_size, with_type
- `basalt::prefill::mmq::swiglu_clamped_quantize` (:289–301) — swiglu clamped quantize [API] calls ck, cudaGetLastError, pad512, swiglu_clamped_quantize_exact_mmq_q8_1_cuda, swiglu_clamped_quantize_mmq_q8_1_cuda
- `basalt::prefill::mmq::load` (:303–305) — load calls with_type
- `basalt::prefill::mmq::gather_native` (:307–326) — gather native [launch, API] calls blocks, ck, copy16_kernel, copy1_kernel, cudaGetLastError
- `basalt::prefill::mmq::gather_native_group` (:328–350) — gather native group [launch, API] calls blocks, ck, copy16_group_kernel, cudaGetLastError, dim3
- `basalt::prefill::mmq::point_group_kernel` (:355–365) — kernel point group kernel
- `basalt::prefill::mmq::point_group` (:367–375) — point group [launch, API] calls ck, cudaGetLastError, point_group_kernel
- `basalt::prefill::mmq::gather_q2` (:377–381) — gather q2 [launch, API] calls blocks, ck, cudaGetLastError, q2_kernel
- `basalt::prefill::mmq::swiglu` (:383–396) — swiglu [launch, API] calls blocks, ck, cudaGetLastError
- `basalt::prefill::mmq::gather_q8` (:398–405) — gather q8 [launch, API] calls ck, cudaGetLastError, dim3, gather_q8_kernel, pad512
- `basalt::prefill::mmq::iota` (:407–411) — iota [launch, API] calls blocks, ck, cudaGetLastError, iota_kernel

### `src/prefill/moe_mxfp8.cu` — 66 functions, 2015 lines

- ⚠ F02 `src/prefill/moe_mxfp8.cu:1969` — unguarded device index into raised[64]
- ⚠ F10 `src/prefill/moe_mxfp8.cu:1` — unchecked plan/quantize/run entries (see F10)

- `basalt::prefill::mxfp8::scale_off` (:16–18) — device helper scale off calls size_t
- `basalt::prefill::mxfp8::ue8m0_to_f32` (:19–22) — device helper ue8m0 to f32 calls __uint_as_float
- `basalt::prefill::mxfp8::ue8m0_to_f32_x256` (:23–27) — device helper ue8m0 to f32 x256 calls __uint_as_float, min
- `basalt::prefill::mxfp8::f32_to_ue8m0` (:28–39) — device helper f32 to ue8m0 calls frexpf
- `basalt::prefill::mxfp8::f32_to_e4m3` (:40–47) — device helper f32 to e4m3 [gfx] calls __builtin_amdgcn_cvt_pk_fp8_f32, __nv_cvt_float_to_fp8, fmaxf, fminf
- `basalt::prefill::mxfp8::e4m3_to_f32` (:48–59) — device helper e4m3 to f32 calls __uint_as_float, static_cast, uint32_t
- `basalt::prefill::mxfp8::gelu_tanh` (:60–62) — device helper gelu tanh calls tanhf
- `basalt::prefill::mxfp8::plan_blocks_kernel` (:64–74) — kernel plan blocks kernel
- `basalt::prefill::mxfp8::quantize_mxfp8_kernel` (:76–95) — kernel quantize mxfp8 kernel calls __shfl_xor_sync, basalt::kernels::f32_from_f16, f32_to_e4m3, f32_to_ue8m0, fabsf
- `basalt::prefill::mxfp8::quantize_range_mxfp8_kernel` (:97–115) — kernel quantize range mxfp8 kernel calls __shfl_xor_sync, f32_to_e4m3, f32_to_ue8m0, fabsf, fmaxf
- `basalt::prefill::mxfp8::write_table_kernel` (:117–120) — kernel write table kernel calls reinterpret_cast
- `basalt::prefill::mxfp8::dot_mxfp8_row` (:122–141) — device helper dot mxfp8 row calls e4m3_to_f32, fmaf, ue8m0_to_f32
- `basalt::prefill::mxfp8::dot_mxfp4_row` (:143–164) — device helper dot mxfp4 row calls e4m3_to_f32, fmaf, ue8m0_to_f32
- `basalt::prefill::mxfp8::eval_mxfp8_swiglu` (:170–178) — device helper eval mxfp8 swiglu calls expf, gelu_tanh, tanhf
- `basalt::prefill::mxfp8::e4m3x2_to_f16x2_2m8` (:183–186) — Bit-exact 3-op E4M3 -> 2^-8 * FP16 for both normal (e>=1) and subnormal (e==0) values: placing each E4M3 byte in bits [15:8] / [31:24], (p & 0x80008000) \| ((p >> 1) & 0x3F803F80) yields… — [gfx]
- `basalt::prefill::mxfp8::pack_2x_e4m3_scaled_bf16` (:188–196) — device helper pack 2x e4m3 scaled bf16 [gfx] calls __builtin_amdgcn_perm, __builtin_memcpy, __float_as_uint, e4m3x2_to_f16x2_2m8, ext_vector_type
- `basalt::prefill::mxfp8::store_mx_tile_64_swz` (:203–232) — device helper store mx tile 64 swz calls make_uint4, pack_2x_e4m3_scaled_bf16
- `basalt::prefill::mxfp8::moe_mxfp8_run_wmma_kernel` (:234–514) — kernel moe mxfp8 run wmma kernel [LDS, barrier, gfx] calls __builtin_amdgcn_sched_barrier, __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32, __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12, __builtin_memcpy, __syncthreads
- `basalt::prefill::mxfp8::moe_mxfp8_run_wmma_gfx12_kernel` (:530–764) — kernel moe mxfp8 run wmma gfx12 kernel [LDS, barrier, gfx] calls __builtin_amdgcn_sched_barrier, __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12, __syncthreads, basalt::kernels::f16_from_f32, constexpr
- `basalt::prefill::mxfp8::moe_mxfp8_run_wmma_gfx12_128_kernel` (:772–1001) — - 256 threads = 8 warps (4x2 over M x N: 32 tokens/warp, 32 SwiGLU ch or 64 Down ch per warp) - BM=128 tokens (1 full plan_blocks block -> halves expert weight VRAM reads vs BM=64!),… — [LDS, barrier, gfx]
- `basalt::prefill::mxfp8::e2m1x4_to_e4m3x4` (:1014–1016) — device helper e2m1x4 to e4m3x4 [gfx] calls __builtin_amdgcn_perm
- `basalt::prefill::mxfp8::moe_mx_run_wmma_gfx12_kernel` (:1018–1169) — kernel moe mx run wmma gfx12 kernel [LDS, barrier, gfx] calls __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12, __shfl_xor_sync, __syncthreads, constexpr, e2m1x4_to_e4m3x4
- `basalt::prefill::mxfp8::is_gfx12_device` (:1171–1179) — is gfx12 device [API, gfx] calls hipGetDevice, hipGetDeviceProperties, std::strstr
- `basalt::prefill::mxfp8::w4_wmma_gfx1101` (:1184–1274) — Two wave32 fragments cover 16 rows by one 32-column MX output scaling group. — [barrier, gfx]
- `basalt::prefill::mxfp8::w4_wmma_gfx1101_kernel` (:1277–1287) — kernel w4 wmma gfx1101 kernel [LDS, gfx] calls __builtin_trap, w4_wmma_gfx1101
- `basalt::prefill::mxfp8::current_wmma_target` (:1293–1309) — current wmma target [API, gfx] calls cudaGetDevice, cudaGetDeviceProperties, detail::is_gfx1101_arch, detail::is_gfx120x_arch
- `basalt::prefill::mxfp8::launch_gfx12` (:1311–1316) — launch gfx12 [launch, gfx] calls grid
- `basalt::prefill::mxfp8::moe_mxfp8_run_kernel` (:1318–1392) — kernel moe mxfp8 run kernel calls __shfl_xor_sync, basalt::kernels::f16_from_f32, dot_mxfp4_row, dot_mxfp8_row, expf
- `basalt::prefill::mxfp8::act_bytes` (:1396–1398) — act bytes calls scale_off, size_t
- `basalt::prefill::mxfp8::plan_blocks` (:1399–1401) — plan blocks [launch]
- `basalt::prefill::mxfp8::plan_blocks_w4` (:1402–1404) — plan blocks w4 [launch]
- `basalt::prefill::mxfp8::quantize_tokens` (:1405–1411) — quantize tokens [launch] calls grid, scale_off, static_cast
- `basalt::prefill::mxfp8::quantize_f16` (:1412–1418) — quantize f16 [launch] calls grid, scale_off, static_cast
- `basalt::prefill::mxfp8::quantize_range` (:1419–1426) — quantize range [launch] calls grid, quantize_range_mxfp8_kernel, scale_off, static_cast
- `basalt::prefill::mxfp8::write_table` (:1427–1430) — write table [launch] calls write_table_kernel
- `detail::try_run_w4_wmma` (:1431–1447) — try run w4 wmma [launch, gfx] calls current_wmma_target, grid, launch_gfx12, w4_wmma_eligible, w4_wmma_gfx1101_kernel
- `detail::try_run_relu2_mx8_wmma` (:1448–1452) — try run relu2 mx8 wmma [gfx] calls current_wmma_target, launch_gfx12, relu2_mx8_wmma_eligible
- `detail::run_scalar` (:1453–1457) — run scalar [launch] calls grid, moe_mxfp8_run_kernel
- `basalt::prefill::mxfp8::run` (:1458–1493) — run [launch, gfx] calls detail::run_scalar, detail::try_run_relu2_mx8_wmma, detail::try_run_w4_wmma, grid, is_gfx12_device
- `basalt::prefill::mxfp8::ck` (:1524–1530) — ck [API] calls basalt::log::error, cudaGetErrorString, cudaGetLastError, std::exit
- Trivial group: `basalt::prefill::mxfp8::scale_off` (:1532) scale off; `basalt::prefill::mxfp8::smem_addr` (:1534) device helper smem addr calls __cvta_generic_to_shared.
- `basalt::prefill::mxfp8::ldsm4` (:1535–1538) — device helper ldsm4 calls volatile
- Trivial group: `basalt::prefill::mxfp8::cp_async4` (:1539) device helper cp async4 calls smem_addr, volatile; `basalt::prefill::mxfp8::cp_async16` (:1542) device helper cp async16 calls smem_addr, volatile; `basalt::prefill::mxfp8::cp_commit` (:1545) device helper cp commit calls volatile; `basalt::prefill::mxfp8::cp_wait` (:1546) device helper cp wait calls volatile; `basalt::prefill::mxfp8::swa` (:1547) device helper swa.
- `basalt::prefill::mxfp8::mma_mxfp8` (:1549–1559) — device helper mma mxfp8 calls volatile
- `basalt::prefill::mxfp8::fast_tanh` (:1580–1584) — device helper fast tanh calls asm
- `basalt::prefill::mxfp8::fast_sigmoid` (:1586–1593) — device helper fast sigmoid calls asm
- `basalt::prefill::mxfp8::gelu_tanh` (:1596–1598) — GELU in its tanh form, as the decode path's grouped experts
- `basalt::prefill::mxfp8::quantize_mxfp8_kernel` (:1603–1652) — One warp processes 128 contiguous elements (4 MXFP8 32-element blocks): 4 elements per thread via vectorized float4 / uint2 loads, packed uint32_t (4x E4M3) stores, and 1 coalesced…
- `basalt::prefill::mxfp8::b_row` (:1671–1674) — device helper b row
- `basalt::prefill::mxfp8::b_tile_row` (:1675–1678) — device helper b tile row
- `basalt::prefill::mxfp8::load_stage` (:1680–1704) — device helper load stage calls b_row, cp_async16, cp_async4, reinterpret_cast, swa
- `basalt::prefill::mxfp8::gemm_kernel` (:1706–1872) — kernel gemm kernel [LDS, barrier] calls __floats2half2_rn, __fmul_rn, __syncthreads, __vcmpeq4, b_row
- `basalt::prefill::mxfp8::act_bytes` (:1876–1876) — act bytes calls scale_off
- `basalt::prefill::mxfp8::plan_blocks` (:1878–1887) — plan blocks [launch] calls basalt::log::error, ck, std::exit
- `basalt::prefill::mxfp8::plan_blocks_w4` (:1889–1898) — plan blocks w4 [launch] calls basalt::log::error, ck, std::exit
- `basalt::prefill::mxfp8::quantize_tokens` (:1900–1913) — quantize tokens [launch] calls basalt::log::error, ck, grid, scale_off, static_cast
- `basalt::prefill::mxfp8::quantize_f16` (:1915–1928) — quantize f16 [launch] calls basalt::log::error, ck, grid, scale_off, static_cast
- `basalt::prefill::mxfp8::quantize_range` (:1930–1944) — quantize range [launch] calls basalt::log::error, ck, grid, scale_off, static_cast
- `basalt::prefill::mxfp8::write_table_kernel` (:1947–1949) — kernel write table kernel
- `basalt::prefill::mxfp8::write_table` (:1952–1960) — write table [launch] calls basalt::log::error, ck, std::exit, write_table_kernel
- `basalt::prefill::mxfp8::run` (:1962–2012) — run [launch, API] calls basalt::log::error, ck, cudaFuncSetAttribute, cudaGetDevice, gemm_kernel

### `src/prefill/moe_mxfp8_w4_dispatch.hpp` — 5 functions, 68 lines

- `basalt::prefill::mxfp8::detail::is_gfx1101_arch` (:29–31) — is gfx1101 arch [gfx] calls starts_with
- `basalt::prefill::mxfp8::detail::is_gfx120x_arch` (:32–35) — is gfx120x arch [gfx] calls find, substr
- `basalt::prefill::mxfp8::detail::wmma_eligible` (:39–54) — The kernels use whole output tiles and whole K steps. These are host-visible checks only: as in the scalar path, the caller supplies valid device-side bounds, gather and scatter.
- Trivial group: `basalt::prefill::mxfp8::detail::w4_wmma_eligible` (:55) w4 wmma eligible calls wmma_eligible; `basalt::prefill::mxfp8::detail::relu2_mx8_wmma_eligible` (:58) relu2 mx8 wmma eligible calls wmma_eligible.

### `src/prefill/peer_share.cpp` — 16 functions, 576 lines

- ⚠ F05 `src/prefill/peer_share.cpp:40` — entry-point validation gaps (dims, ids, null impl)

- `basalt::prefill::max_launches` (:39–42) — max launches
- `basalt::prefill::cut_groups` (:45–51) — The groups of `experts`: [first, end) runs of at most `per` experts, a new one also at an expert that starts one.
- `basalt::prefill::post` (:92–98) — post calls lk, notify_all, push_back, std::move
- `basalt::prefill::drain` (:99–102) — drain calls empty, lk, wait
- `basalt::prefill::work` (:103–122) — work [API] calls cudaSetDevice, empty, f, front, lk
- `basalt::prefill::note_err` (:124–126) — note err
- `basalt::prefill::flush_stream` (:127–130) — flush stream [API] calls cudaStreamQuery, note_err
- `basalt::prefill::stage_group` (:133–147) — Queues the copies of `blobs` into the staging buffer of group number `gi`, once the last group there is done. — [API]
- `basalt::prefill::products` (:150–187) — The MMQ products of one launch, its rows gathered out of the layer's q8_1 activations. — [API]
- `basalt::prefill::layout` (:244–264) — The buffers in one place, so that the sizes `open` takes and the ones the plans count are the same.
- `PeerShare::peer_bytes` (:266–270) — peer bytes calls layout
- `PeerShare::host_bytes` (:272–276) — host bytes calls layout
- `PeerShare::open` (:278–357) — open [API, alloc] calls cudaDeviceGetStreamPriorityRange, cudaEventCreateWithFlags, cudaGetLastError, cudaHostAlloc, cudaMalloc
- `PeerShare::prepare` (:359–376) — prepare calls clear, cut_groups, emplace_back, post, push_back
- `PeerShare::run` (:378–557) — run [API] calls blobs, cudaEventRecord, cudaGetErrorString, cudaGetLastError, cudaMemcpy2DAsync
- `PeerShare::join` (:559–574) — join [API] calls cudaGetErrorString, cudaStreamWaitEvent, drain, od, std::string

### `src/prefill/q8_gemm.cu` — 52 functions, 1297 lines

- ⚠ F01 `src/prefill/q8_gemm.cu:498` — arch cached once
- ⚠ F08 `src/prefill/q8_gemm.cu:1237` — unchecked FuncSetAttribute, flag set anyway
- ⚠ F10 `src/prefill/q8_gemm.cu:513` — unchecked launch entries

- `basalt::prefill::q8::pad16` (:21–21) — pad16 calls size_t
- `basalt::prefill::q8::transpose_scales_kernel` (:23–29) — kernel transpose scales kernel
- `basalt::prefill::q8::q8_quantize_kernel` (:31–52) — kernel q8 quantize kernel calls __float2int_rn, __shfl_xor_sync, basalt::kernels::f32_from_bf16, basalt::kernels::f32_from_f16, constexpr
- `basalt::prefill::q8::from_q8_0_kernel` (:54–68) — kernel from q8 0 kernel calls reinterpret_cast
- `basalt::prefill::q8::load_i8_16` (:74–85) — device helper load i8 16 calls make_uint4, reinterpret_cast
- `basalt::prefill::q8::store_q8_epi` (:87–93) — device helper store q8 epi calls basalt::kernels::bf16_from_f32, reinterpret_cast
- `basalt::prefill::q8::q8_gemm_wmma_gfx12_kernel` (:356–490) — Native gfx12 128x128x64 2-stage double-buffered INT8 WMMA kernel with kGroupN=8 MALL swizzle. 256 threads (4x2 warps -> 32x64 per warp), ~38 KiB LDS, 1 __syncthreads() per K=64 step. — [LDS, barrier, gfx]
- `basalt::prefill::q8::is_gfx12_device` (:492–500) — is gfx12 device [API, gfx] calls cudaGetDevice, cudaGetDeviceProperties
- Trivial group: `basalt::prefill::q8::act_bytes` (:504) act bytes calls act_scale_ld, pad16; `basalt::prefill::q8::act_scales` (:507) act scales calls pad16, reinterpret_cast, static_cast; `basalt::prefill::q8::scale_plane_bytes` (:510) scale plane bytes calls scale_plane_ld.
- `basalt::prefill::q8::transpose_scales` (:513–518) — transpose scales [launch] calls grid, scale_plane_ld, transpose_scales_kernel
- `basalt::prefill::q8::quantize` (:519–525) — quantize [launch] calls act_scale_ld, act_scales, grid, static_cast
- `basalt::prefill::q8::quantize_h` (:526–536) — quantize h [launch] calls act_scale_ld, act_scales, grid, static_cast
- `basalt::prefill::q8::from_q8_0` (:537–543) — from q8 0 [launch] calls from_q8_0_kernel, grid, scale_plane_ld, static_cast
- `basalt::prefill::q8::gemm` (:544–569) — gemm [launch, gfx] calls act_scale_ld, grid, is_gfx12_device, pad16, q8_gemm_wmma_gfx12_kernel
- `basalt::prefill::q8::gemm_segmented` (:570–573) — gemm segmented calls gemm
- `basalt::prefill::q8::smem_bytes` (:594–597) — smem bytes
- `basalt::prefill::q8::ck` (:599–605) — ck [API] calls basalt::log::error, cudaGetErrorString, cudaGetLastError, std::exit
- Trivial group: `basalt::prefill::q8::su` (:629) device helper su calls __cvta_generic_to_shared; `basalt::prefill::q8::ldsm2` (:630) device helper ldsm2 calls volatile.
- `basalt::prefill::q8::ldsm4` (:633–636) — device helper ldsm4 calls volatile
- `basalt::prefill::q8::mma_s8` (:637–644) — device helper mma s8 calls asm
- `basalt::prefill::q8::mb_init` (:645–647) — device helper mb init [barrier] calls su, volatile
- `basalt::prefill::q8::mb_wait` (:648–651) — device helper mb wait [barrier] calls su, volatile
- Trivial group: `basalt::prefill::q8::mb_arrive` (:652) device helper mb arrive [barrier] calls su, volatile; `basalt::prefill::q8::mb_expect` (:655) device helper mb expect [barrier] calls su, volatile; `basalt::prefill::q8::cp_mb_arrive` (:658) device helper cp mb arrive [barrier] calls su, volatile; `basalt::prefill::q8::cp16` (:661) device helper cp16 calls su, volatile.
- `basalt::prefill::q8::tma2d` (:664–667) — device helper tma2d calls su, volatile
- `basalt::prefill::q8::sw` (:668–668) — device helper sw
- `basalt::prefill::q8::gemm_64x64_ws_kernel` (:670–839) — kernel gemm 64x64 ws kernel [LDS, barrier] calls __floats2bfloat162_rn, __half22float2, __syncthreads, __syncwarp, constexpr
- `basalt::prefill::q8::gemm_128x128_u16_kernel` (:841–999) — kernel gemm 128x128 u16 kernel [LDS, barrier] calls __floats2bfloat162_rn, __half22float2, __syncthreads, constexpr, cp16
- `basalt::prefill::q8::quantize_q8_planes_vec4_kernel` (:1001–1020) — kernel quantize q8 planes vec4 kernel calls __float2int_rn, __shfl_xor_sync, fabsf, fmaxf, reinterpret_cast
- `basalt::prefill::q8::quantize_q8_planes_scalar_kernel` (:1022–1036) — kernel quantize q8 planes scalar kernel calls __float2int_rn, __shfl_xor_sync, fabsf, fmaxf
- `basalt::prefill::q8::quantize_q8_planes_h4_kernel` (:1039–1063) — quantize_q8_planes_vec4_kernel over 16-bit rows: a warp takes four blocks of 32, a lane four values (8 bytes)
- `basalt::prefill::q8::quantize_q8_planes_h_kernel` (:1066–1082) — quantize_q8_planes_scalar_kernel over 16-bit rows (one warp a block of 32)
- `basalt::prefill::q8::from_q8_0_kernel` (:1086–1095) — one Q8_0 block a warp: lane l moves code l; lane 0 the scale, into the transposed plane (row r's block k at k * sc_ld + r)
- `basalt::prefill::q8::zero_scale_tail_kernel` (:1097–1102) — kernel zero scale tail kernel
- `basalt::prefill::q8::transpose_scales_kernel` (:1104–1110) — kernel transpose scales kernel
- `basalt::prefill::q8::scale_off` (:1112–1112) — scale off calls size_t
- `basalt::prefill::q8::encode_fn` (:1117–1128) — encode fn [API] calls cudaGetDriverEntryPointByVersion, reinterpret_cast
- `basalt::prefill::q8::tmap` (:1130–1146) — tmap calls basalt::log::error, const_cast, encode_fn, f, std::exit
- Trivial group: `basalt::prefill::q8::act_bytes` (:1150) act bytes calls act_scale_ld, scale_off; `basalt::prefill::q8::act_scales` (:1154) act scales calls reinterpret_cast, scale_off, static_cast; `basalt::prefill::q8::scale_plane_bytes` (:1158) scale plane bytes calls scale_plane_ld.
- `basalt::prefill::q8::transpose_scales` (:1162–1174) — transpose scales [launch] calls basalt::log::error, blk, ck, grd, scale_plane_ld
- `basalt::prefill::q8::quantize` (:1176–1193) — quantize [launch] calls act_scale_ld, act_scales, basalt::log::error, ck, quantize_q8_planes_scalar_kernel
- `basalt::prefill::q8::quantize_h` (:1195–1210) — quantize h [launch] calls act_scale_ld, act_scales, basalt::log::error, ck, quantize_q8_planes_h4_kernel
- `basalt::prefill::q8::from_q8_0` (:1212–1228) — from q8 0 [launch] calls basalt::log::error, ck, from_q8_0_kernel, scale_plane_ld, static_cast
- `basalt::prefill::q8::gemm_segmented` (:1230–1288) — gemm segmented [launch, API] calls act_scale_ld, basalt::log::error, ck, cudaFuncSetAttribute, cudaGetDevice
- `basalt::prefill::q8::gemm` (:1290–1294) — gemm calls gemm_segmented

## Coverage footer

- Kernels strict second half: 63 files / 1,662 functions; plus boundary file 1 / 3; kernels total here 64 / 1,665.
- Prefill: 26 files / 631 functions. Grand total: 90 files / 2,296 functions, every inventoried function named above.
- Static only: nothing built or run; runtime-dependent claims in the findings file carry an exact test to run.

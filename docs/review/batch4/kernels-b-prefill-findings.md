# Batch 4b findings — kernels (second half) + prefill

Static review only; nothing built or run. Scope and per-function inventory: `kernels-b-prefill.md` (90 files, 2,296 functions). Severity = impact if the stated precondition occurs; several preconditions are caller contracts today, which is stated per finding. "Unverified" findings carry the exact test that would settle them. No person is named.

## F01 — High — HIP/CUDA divergence, gfx paths — architecture dispatch cached once for all devices
- Where: `src/prefill/moe_fp4.cu:476`, `src/prefill/moe_fp4.cu:2042`, `src/kernels/cuda/fp8_gemm.cu:473`, `src/prefill/fp8_gemm.cu:456`, `src/prefill/i8_gemm.cu:1364`, `src/prefill/q8_gemm.cu:498`.
- Quoted (`moe_fp4.cu:476-483`):
  ```cpp
  static bool is_wmma_device() {
      static int cached = -1;
      if (cached >= 0) return cached != 0;
      int dev = 0;
      (void) cudaGetDevice(&dev);
  ```
  and `moe_fp4.cu:2048`: `cached = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess && prop.major == 12) ? 1 : 0;`
- Impact: the first device queried decides WMMA/gfx12 dispatch for every device for the life of the process. In a mixed gfx11+gfx12 pair (the peer-share / layer-split paths exist for exactly that), a gfx12-guarded kernel can be launched on gfx11 where its body is compiled out by `#if defined(__gfx1200__) || defined(__gfx1201__)`, giving a silent no-op and stale output; the reverse picks the wrong LDS swizzle/tile. The plain `static int` is also a data race on concurrent first call from two threads. Correct per-device caches already exist in the same scope (`exl3_kernels.cu:1467`, `native_bf16.cu:450`, `moe_mxfp8.cu:1301`), so this is inconsistency, not a house style.
- Fix: cache per device (`static std::atomic<int> cached[64]`, bounds-checked device index, as in `exl3_kernels.cu`), or key on the stream's device.
- Unverified test: on a gfx11+gfx12 pair, call an `is_gfx12_device()`-gated prefill entry on the gfx12 card first, then on the gfx11 card with a known input; compare against the gfx11-only reference. Reverse order in a second process.

## F02 — High — bounds/indexing — unguarded device index into fixed `[64]` static arrays
- Where: `src/kernels/cuda/iq_kernels.cu:3584`, `src/kernels/cuda/iq_kernels.cu:3602`, `src/kernels/cuda/native_mmvq.cu:3216`, `src/kernels/cuda/native_mmvq.cu:3230`, `src/kernels/cuda/native_mmvq.cu:3249`, `src/prefill/moe_mxfp8.cu:1969`.
- Quoted (`iq_kernels.cu:3584-3589`):
  ```cpp
  int sm_count() {
      static int sms[64] = {};
      int dev = 0;
      cudaGetDevice(&dev);
      if (sms[dev] == 0) cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev);
  ```
  and `native_mmvq.cu:3216-3219`: `static std::atomic<bool> raised[64]; int dev = 0; cudaGetDevice(&dev); if (!raised[dev].load(...))`.
- Impact: device index ≥64 (or negative after a failed `cudaGetDevice`, whose result is ignored) is an out-of-bounds read/write on a static array — memory corruption in the host process, not a clean error. Sibling sites in scope do guard (`dev < 0 || dev >= 64`), proving the intended pattern. The non-atomic caches (`sms`/`set` in `iq_kernels.cu`, `ok[64]` in `sampler.cu:1969`) additionally race under multi-thread first use.
- Fix: bounds-check `dev` and check the `cudaGetDevice` result everywhere; fall back to setting the attribute / querying every call when out of range (the pattern `expert_plan.cu` already uses).
- Unverified test: unit-test the helpers with a stubbed device index of 64 and -1 under ASan; expect no OOB access and a defined fallback.

## F03 — High — shared memory, unchecked errors — `moe_tile` LDS opt-in cached per config type, not per kernel
- Where: `src/kernels/cuda/moe_tile.cu:124-136`, callers `:139-151`, `grid_of` `:155-167`.
- Quoted:
  ```cpp
  template<class C>
  void set_smem(const void* kern) {
      static thread_local int set_dev = -1;
      int dev = 0;
      cudaGetDevice(&dev);
      if (set_dev != dev) {
  #if !defined(BASALT_BACKEND_HIP)
          cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
  #endif
          set_dev = dev;
      }
  }
  ```
- Impact: `set_smem<C>` is one instantiation per config `C`, but it is called with two different kernels for the same `C` (`gate_up_kernel` at `:140`, `down_kernel` at `:148`). Whichever runs first on a thread/device gets the dynamic-shared-memory opt-in; the second kernel never does, so on the CUDA branch its launch fails (dynamic LDS above the 48 KiB default) — and the launch result is not checked there either, so the failure is silent stale output. The `cudaFuncSetAttribute` result itself is ignored, and `set_dev` is set regardless. `grid_of` has the same shape plus unchecked `cudaGetDevice`/`cudaDeviceGetAttribute`/`cudaOccupancyMaxActiveBlocksPerMultiprocessor`; if `sms` stays 0, `resident` can be 0 and the persistent grid is 0.
- Fix: key the cache on (kernel, device), check the attribute call, and check the launch.
- Unverified test: CUDA build, fresh process, run gate/up then down for one config on one thread; `cudaGetLastError()` after the down launch. Expect `cudaErrorInvalidValue` today.

## F04 — High — atomics, bounds — expert ids used as shared-memory indices without an upper bound
- Where: `src/kernels/cuda/expert_plan.cu:112`, `src/kernels/cuda/expert_plan.cu:165`, `src/kernels/cuda/moe_ffn.cu:96`, `src/kernels/cuda/moe_ffn.cu:109`.
- Quoted (`expert_plan.cu:112`): `if (ids[i] >= 0) atomicAdd(&hist[ids[i]], 1);` and (`moe_ffn.cu:96`): `for (int i = threadIdx.x; i < pairs; i += blockDim.x) atomicAdd(&cnt[idx[i]], 1);` with `__shared__ int32_t cnt[kMaxExperts], cur[kMaxExperts];` (`kMaxExperts` = 512).
- Impact: a router id ≥ `n_expert` (or ≥512 in `moe_ffn`) writes outside the shared histogram/cursor arrays — LDS corruption, wrong bounds, then out-of-bounds scatter writes to `tok`/`dst`/`exp`. Host checks in `moe_ffn.cu:198,208` validate counts, not id values. The sibling kernel in the same file does it right: `expert_plan.cu:51` `const int x = (unsigned) id < (unsigned) n_expert ? id : -1;`. `moe_sort` also only checks `n_expert > kMaxExpert`: `n_expert <= 0` indexes `bounds[n_expert]` out of range, `k <= 0` divides by `k` at `expert_plan.cu:166` (`tok[at] = i / k;`), and `rows * k` can overflow `int` before any check (also `moe_plan`).
- Fix: bound ids exactly as `moe_plan_kernel` does; validate `0 < n_expert <= kMaxExpert`, `k > 0`, and widen `rows * k` to `int64_t` before checking.
- Unverified test: feed one pair with id = `n_expert` (and id = 512) through `moe_sort`/`moe_ffn` group path under compute-sanitizer; expect an LDS out-of-bounds report today, clean after the fix.

## F05 — High — bounds/indexing, prefill chunking — `PeerShare` entry points validate almost nothing
- Where: `src/prefill/peer_share.cpp` (whole file read; key lines `:40`, `:104`, `open`/`prepare`/`run`/`join`/`products`).
- Quoted (`peer_share.cpp:40`): `return (d.max_rows + d.launch_rows - 1) / d.launch_rows + d.n_expert + 1;` and (`:104`): `cudaSetDevice(peer);` (result ignored, worker thread).
- Impact, by entry point: `prepare`/`run`/`join` dereference `*m_` with no open check (null deref if called before `open`). `open` validates only the buffer pointers: `launch_rows <= 0` divides by zero in `max_launches`; `main == peer` is not rejected; re-`open` silently replaces the impl. `run`: negative `Expert::n` makes `take` negative and `std::copy_n(e.tok + k0, take, tok + r)` copies a huge count; negative `n_tokens` passes the `> d.max_tokens` check; token ids in `tok` are never validated against `n_tokens` before `mmq::gather_q8` reads `act[tok]`; an empty `Layer::act` `std::function` throws `bad_function_call` inside the worker thread and terminates the process; `cudaStreamWaitEvent` in `products()` is unchecked. `layout()` size products (`R * n_embd * 4` etc.) and the `peer_bytes`/`host_bytes` sums are unchecked for overflow, and an `act_bytes` smaller than what quantize writes overflows mapped host memory (contract-only today).
- Fix: validate dims and ids at `open`/`run`, check `m_` and `act`, check the worker's `cudaSetDevice` and the event waits, and overflow-check `layout()`.
- Unverified test: call `run` before `open`; `open` with `launch_rows = 0`; `run` with one expert `n = -1` and with a token id `= n_tokens`, under ASan + compute-sanitizer. Each should fail cleanly after the fix.

## F06 — High — HIP/CUDA divergence, unchecked errors — HIP branch allocates unchecked and uses the pointer anyway
- Where: `src/prefill/fp4_dense.cu:708-717` (HIP branch); checked CUDA equivalent at `fp4_dense.cu:1538`.
- Quoted:
  ```cpp
  (void) hipMallocAsync(&tmp, bytes, (hipStream_t) stream);
  swiglu_f32(w_gate, w_up, s_gate, s_up, rows, K, act, gs, tokens, tmp, rows, stream);
  quantize_static(tmp, tokens, rows, rows, input_scale, out, out_gs, stream);
  ```
- Impact: on allocation failure `tmp` stays null and is passed as the output/input of two kernels — device null deref or silent corruption, where the CUDA branch aborts with a named error via `ck(...)`. The allocation also happens inside a possibly-capturing stream. Same shape at `src/prefill/moe_fp4.cu:4154`: `(void) cudaMalloc(&s_blk_off[dev], 1024 * sizeof(int32_t));` — unchecked, never freed, allocated in the launch path (graph capture hazard), and the buffer is shared by every stream on that device, so concurrent streams race on its contents.
- Fix: check both allocations like the CUDA branch; allocate `s_blk_off` per stream or at init, outside capture.

## F07 — High — prefill chunking, bounds — `moe_fp4::run_experts` / `run_batch` / `run` do not enforce their header contract
- Where: `src/prefill/moe_fp4.cu:4142` (`run_experts`), `:4218` (`run_batch`), `run` grid setup; contract in `include/basalt/prefill/moe_fp4.hpp` (group "up to kMaxExperts" = 16, batch n 1..128).
- Quoted (`moe_fp4.cu:4142-4145`):
  ```cpp
  const int64_t row0 = g.bounds_host[i0];
  const int64_t rows = g.bounds_host[i0 + n] - row0;
  if (rows <= 0) return;
  ```
- Impact: `n > kMaxExperts` overflows the fixed `gu.blob[i]` array in the copy loop; `i0`/`i0+n` are not checked against `g.n` or the `bounds_host` size; negative or non-monotonic bounds give negative `max_r`, which becomes a grid dimension. `run`/`run_batch` put `max_tiles`/`max_blks`/`max_r` in `grid.y` and `p.n` in `grid.z` with no 65,535 check. `gather_tails` launches 4-thread blocks (correct but a full wave wasted per block; worth a comment or a pack).
- Fix: enforce `0 <= i0`, `0 < n <= kMaxExperts`, `i0 + n <= g.n`, monotonic bounds, and grid-dimension limits at entry; fail loudly like neighbouring `ck` paths.
- Unverified test: `run_experts` with `n = 17` and with `i0 + n = g.n + 1` under ASan/compute-sanitizer.

## F08 — Medium — unchecked errors, shared memory — `cudaFuncSetAttribute` result ignored, "done" flag set anyway (family)
- Where: `src/kernels/cuda/gdn_window.cu:1119-1132`, `src/kernels/cuda/head_topk.cu:644`, `src/kernels/cuda/q8_mma.cu:662`, `src/kernels/cuda/q8_mma.cu:925`, `src/kernels/cuda/gdn_prompt.cu:2127-2132`, `src/prefill/q8_gemm.cu:1237-1244`.
- Quoted (`gdn_window.cu:1120-1123`):
  ```cpp
  if (!attr_set) {
      cudaFuncSetAttribute(rec_tree32_kernel<20>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
      attr_set = true;
  }
  ```
  and (`q8_gemm.cu:1240-1243`): both attribute calls unchecked, then `configured[dev].store(true, ...)`; if `dev` is outside `[0,64)` the opt-in is skipped entirely but the kernel is still launched with `smem_bytes<128,128>()`.
- Impact: if the opt-in fails (LDS request above the device limit is the realistic case), every later launch of that kernel fails or no-ops, the error is attributed to whatever checks next, and the flag prevents retry. Correct examples exist in scope (`q6k_vhead.cu:682`, `moe_mxfp8.cu:1973`, `expert_plan.cu:196`) — copy those.
- Fix: check the result; only set the flag on success; abort with the kernel name and byte count on failure.

## F09 — Medium — shared memory — 61 KiB dynamic LDS launched with no opt-in and no launch check
- Where: `src/prefill/fp8_gemm.cu:1316-1323`, `src/prefill/fp8_gemm.cu:1340-1349`.
- Quoted: `const size_t smem = (size_t) cols * sizeof(float);` with `can_lds` allowing `cols <= 15360`, then `fp8_rmsnorm_quantize_kernel<float, true><<<(unsigned) rows, 256, smem, ...>>>` and no error check in the host function. 15,360 floats = 61,440 B dynamic LDS plus static `sm_red[8]`.
- Impact: on the CUDA branch, dynamic shared above 48 KiB without `cudaFuncAttributeMaxDynamicSharedMemorySize` fails the launch — silently here. On HIP/gfx1200 this sits just under the 64 KiB workgroup LDS ceiling; whether HIP needs an equivalent opt-in at this size is exactly what must be verified, because the comment at `fp8_gemm.cu:265` already notes the 61 KiB occupancy cliff.
- Fix: set the attribute once per device (checked), check the launch, or cap `can_lds` at the no-opt-in limit.
- Unverified test: HIP/gfx1201 and CUDA builds, `cols = 15360`, one row; check `cudaGetLastError()` / `hipGetLastError()` immediately after the call and compare output to the non-LDS path.

## F10 — Medium — unchecked errors — public launch entries with no error check anywhere in the function (family)
- Where (representative, not exhaustive): `src/kernels/cuda/row_norm.cu:182-201`, `src/kernels/cuda/logprobs.cu:186-189`, `src/kernels/cuda/elementwise.cu:297-310` (`gather_rows`, `scatter_rows_f32`), `src/kernels/cuda/mhc.cu:559-572`, HIP branch of `src/prefill/fp4_dense.cu:603-707`, `src/prefill/fp8_gemm.cu:1307-1423`, `src/prefill/i8_gemm.cu:1392`+, `src/prefill/q8_gemm.cu:513-570`, `moe_fp4` plan/rebase/quantize/run entries, `moe_mxfp8` plan/quantize/run entries.
- Quoted (`row_norm.cu:182-185`):
  ```cpp
  void rms_norm_rows(const float* x, const float* w, int n_tokens, int n, float eps, float* out, void* stream) {
      check_geometry(n);
      rms_norm_rows_kernel<<<n_tokens, kThreads, 0, (cudaStream_t) stream>>>(x, w, n, eps, out);
      if (!stream) cudaStreamSynchronize(nullptr);
  ```
  `rms_norm_rows`/`hc_pre_rms_norm` also lack the `n_tokens <= 0` guard that `layernorm_rows` right below them has, `check_geometry` allows `n = 0`/negative multiples of 4, and the synchronize result is ignored.
- Impact: an invalid grid (0, negative cast to huge unsigned, >65,535 in y/z — see F11) or an LDS-too-large launch becomes a silent no-op plus a sticky error that the next checked call misattributes. This is systemic, not 50 separate bugs: many neighbouring entries do check (`ck`/`check_launch`/`finish`), so the unchecked set is the exception.
- Fix: one checked-launch helper used by every public entry; add the missing `<= 0` guards.

## F11 — Medium — launch config overflow — token/row counts in `grid.y`/`grid.z`, int64 counts cast to grid.x
- Where: `src/kernels/cuda/dense_ops.cu:1222`, `:1234`, `:1942`; `src/kernels/cuda/elementwise.cu:294`, `:314`; `src/kernels/cuda/gqa_attn.cu:2038` (`dim3(T, n_head)`); `src/kernels/cuda/logprobs.cu:186`; `src/kernels/cuda/mhc.cu:516-569` (`dim3((n4 + 127) / 128, n_tokens)`); `src/prefill/moe_fp4.cu` run/run_batch; `src/prefill/fp4_dense.cu` quantize `<<<(unsigned) rows>>>`; `src/prefill/i8_gemm.cu:2117-2129`.
- Impact: `grid.y`/`grid.z` cap at 65,535 on both CUDA and HIP; a prefill chunk above that (or `n_head`/`p.n` above it) fails the launch, silently where F10 applies. Casts like `(unsigned) rows` turn a negative or >2^32 count into a huge grid. Prefill chunk caps presumably keep these in range today — that is a contract, not a check, and chunking correctness was an explicit focus.
- Fix: assert/clamp at entry (`n_tokens <= 65535` where it lands in y/z, or move the count to grid.x with a grid-stride loop).
- Unverified test: call `hc_pre` and `row_logprobs` with `n_tokens = 65536` on a scratch buffer; check the launch error and output.

## F12 — Medium — bounds/indexing (CPU) — warm/prefetch reads up to 7 bytes past the span
- Where: `src/kernels/cpu/pool.cpp:556-562` (`prefetch_until_ready`), `src/kernels/cpu/pool.cpp:390` (`warm_work`).
- Quoted: `for (size_t o = 0; o < bytes; o += 64) { acc += *(const volatile uint64_t*) ((const char*) p + o); ... }`
- Impact: the last 8-byte volatile load starts at the final cache line and can cross the allocation end by up to 7 bytes. If a span ends exactly at a page boundary with an unmapped next page, that is a segfault in a background warm thread — intermittent and load-dependent.
- Fix: stop the 8-byte loads at `bytes - 8` (or use a prefetch intrinsic for the tail line).
- Unverified test: mmap a span ending at a `PROT_NONE` page, call `prefetch_until_ready` with `bytes` not a multiple of 64; expect SIGSEGV today.

## F13 — Medium — bounds/indexing (CPU) — `split_by_groups` negative cpu id; partial pin failure leaves inconsistent state
- Where: `src/kernels/cpu/pool.cpp:331-340`+.
- Quoted: `for (int c : g) max_cpu = (std::max)(max_cpu, c);` then `std::vector<int> cg((size_t) max_cpu + 1, -1);` — a negative `c` is later used as `cg[(size_t) c]`, a huge index.
- Impact: heap corruption from a malformed group list. Separately, if pinning fails partway, the function returns false with some workers already pinned and `n_groups_` unchanged — the pool is neither in the old nor the new configuration.
- Fix: reject `c < 0` up front; make pin failure roll back or commit fully.

## F14 — Low — bounds/indexing (CPU) — pool group arithmetic can divide by zero
- Where: `src/kernels/cpu/pool.cpp` group mode (`group_gu_parts_ = min(f.n_ff / G, ...)` can be 0 when `n_ff < G`, then `run_group_task` divides by it), `split_multi_batch` (divides by `nb` and by `f.down_off + f.d_row * f.n_embd`), `part_row`/`part_row_tail` (divide by `4*big + small`, 0 when parts = 0), `tune_step` (divides by `tune_bytes_`, can be 0). `native_gu_range`/`native_down_range`/`native_quantize` loop `t < j.nt` into `[MAXT]` stack arrays with no local `nt <= MAXT` check.
- Impact: integer division by zero (SIGFPE) or stack overwrite if format validation upstream ever lets these through; today they rely on `native_fmt` validation and caller contract. `finish_split_multi_native` also cannot prove the caller owns the batch — a stray finish from another thread drains and releases the gate mid-batch.
- Fix: local guards at each division and at `nt`; document or enforce batch ownership.
- Credit where due: `begin_batch` bounds n to 0xffff, the claim CAS protocol, the stall clock with progress reset, and `wait_done` using `>=` all read correct.

## F15 — Medium — atomics/synchronisation — MMQ caching pool frees buffers that async kernels may still use
- Where: `src/prefill/mmq/mmq_host.cu:85-105` (`CachingPool::alloc`/`free`), used for the stream-k fixup buffer at `src/prefill/mmq/mmq.cuh:1015`.
- Quoted (`mmq_host.cu:96-101`):
  ```cpp
  void free(void * ptr, size_t) override {
      std::lock_guard<std::mutex> lk(mu);
      for (auto & b : bufs)
          if (b.p == ptr) { b.used = false; return; }
  }
  ```
- Impact: `free` marks the buffer reusable immediately after the launch is queued. The next launch — possibly on a different stream — can be handed the same fixup buffer while the previous kernel is still writing it. Same-stream reuse is ordered and safe; cross-stream is a data race on partial sums. The destructor also `cudaFree`s without synchronising.
- Fix: record the stream/event with the buffer and only reuse after it completes, or restrict the pool to one stream and say so.
- Unverified test: two streams, alternating MMQ launches with stream-k fixup on both, compare against single-stream reference over many iterations.

## F16 — Medium — bounds, HIP divergence — MMQ shared-memory-limit macro indexes `[16]` unchecked; HIP version is a no-op
- Where: `src/prefill/mmq/mmq_common.cuh:58-72`.
- Quoted: `static bool shared_memory_limit_raised[GGML_CUDA_MAX_DEVICES] = { false }; const int id = ggml_cuda_get_device(); if (!shared_memory_limit_raised[id]) { ... }` (`GGML_CUDA_MAX_DEVICES` = 16), and under HIP: `#define CUDA_SET_SHARED_MEMORY_LIMIT(kernel, nbytes) do { (void)(kernel); (void)(nbytes); } while (0)`.
- Impact: device id ≥16 is an out-of-bounds static write (the info table caps `device_count` at 16, but `ggml_cuda_get_device()` returns the real id). On HIP the macro silently does nothing, so any MMQ config needing >48 KiB dynamic LDS depends entirely on HIP's default limit — combined with F09, the HIP LDS ceiling needs one explicit verification pass.
- Fix: bounds-check `id`; on HIP, assert `nbytes` against the queried per-block LDS limit instead of discarding it.

## F17 — Low — prefill chunking — chunk-plan / split / pricing arithmetic edge cases
- Where: `include/basalt/prefill/chunk_plan.hpp:24-60`, `cpu_split.hpp`, `peer_share.hpp` pricing, `src/prefill/i8_rows.cuh`, `include/basalt/prefill/q8_gemm.hpp`.
- Quoted (`chunk_plan.hpp:26-28`): `if (tokens <= 0 || cap <= 0) return 0; return std::min(cap, (tokens + 255) / 256 * 256);` — `tokens + 255` overflows near `INT64_MAX`.
- Impact (all low, contract-level): `one_card_chunks` with negative cap returns nonsense-but-mostly-0; `chunk_list` with head ≤ 0 / chunk ≤ 0 returns an empty or single-chunk list the caller must check; `cpu_take` accepts negative blob/candidate rows; `share_rates` divides by `3.0 * n_embd * n_ff` (0 → inf/NaN rates that then pass `> 0` checks in `peer_plan`); `peer_plan` accepts negative `ram_rows`; `i8::code` maps NaN to -127 through the `__float2int_rn` clamp path; `block_amax<NT>` assumes the real blockDim equals NT. None is reachable with sane model dims; all are one bad config away.
- Fix: saturating add in `grid_chunk`, reject non-positive dims in `share_rates`/`peer_plan`/`cpu_take`, document the `chunk_list` empty case at the call sites.

## F18 — Medium — synchronisation — `q6k_vhead` early return reads a volatile word per thread before a barrier
- Where: `src/kernels/cuda/q6k_vhead.cu:211`, `:386`, `:539-540`.
- Quoted: `pdl_wait(); if (col_from != nullptr && *(volatile const int*) col_from >= NC) return;`
- Impact: every thread reads `*col_from` independently and returns before later `__syncthreads`. Safe only if the value is stable before launch (the header contract says device-readable, columns below it discarded). If another stream or the host updates it concurrently, threads in one block can disagree and the survivors hang at the barrier.
- Fix: read once into shared memory, `__syncthreads`, then branch uniformly — or state the stability contract at the launch site.
- Unverified test: update `*col_from` from a second stream while the kernel runs, many iterations, watch for a hang (with a watchdog).

## F19 — Low — synchronisation — warp-uniform early exits before block barriers rely on exited-wave semantics
- Where: `src/prefill/moe_fp4.cu:1478-1481`, `:1751` (`warp_active` return inside the compute lambda) and similar sites; conditional `__syncthreads` at `exl3_kernels.cu:1400`, `expert_tile.cuh:414`, `:504`, `router.cu:175`, `fp4_dense.cu:381`, `moe_fp4.cu:5096`, `moe_mxfp8.cu:956`, `q8_gemm.cu:473` read as uniform-condition and probably fine.
- Impact: on RDNA, a barrier reached by only some waves is legal only under specific exited-wave conditions; if a future edit makes the exit non-uniform within a wave, it hangs rather than errors.
- Fix: none required today; add a comment at each site naming the uniformity argument.
- Unverified test: run the moe_fp4 paths with a wave64 build (if ever enabled) and under compute-sanitizer racecheck.

## F20 — Medium — PDL contract — reads before `pdl_wait()` that are not constant weights
- Where: `head_proxy.cuh:125-126` (`score_tile`, first-half file but called from in-scope `mx_screen`/`q80_screen` score kernels), `src/kernels/cuda/gdn_window.cu:253-319` (`rec_block`).
- Impact: the PDL contract (`include/basalt/kernels/pdl.hpp`) allows only constant data (weights) to be read before `pdl_wait()`. `score_tile` reads `map` first; `rec_block` reads state/history and conv/alpha/beta weights first, with an in-code justification that the predecessor already waited. If a predecessor kernel ever writes `map`/state, these read stale data with no error. The other 26 textually-waitless `launch_pdl` sites delegate to a helper that waits and read correct.
- Fix: move the `map` read after the wait, or document at both launch sites which predecessor guarantees freshness.
- Unverified test: PDL chain where the predecessor writes `map`, score kernel launched dependent; compare against a serialised run.

## F21 — Low — gfx paths, dead code — `gdn_prompt` `g12 == 1` branch is unreachable
- Where: `src/kernels/cuda/gdn_prompt.cu:2114-2145`.
- Quoted: `g12 = (maj == 12) ? 3 : ((maj == 11 || (maj == 10 && min >= 3)) ? 2 : -1);` … `if (g12 >= 2) { ... return; } if (g12 == 1) { ... gdn_chunk_gfx12_kernel ... }`
- Impact: `g12` is only ever 3, 2 or -1, so the non-cooperative gfx12 kernel path never runs — either dead code to delete, or a dispatch bug where some arch was meant to land on 1. The attribute calls in both branches are `(void)`-cast unchecked (see F08). `launch_chunk` also indexes `[64]` arrays by its `dev` parameter without a local bounds check (caller `recurrence_impl` checks at `:2198` — credited, but fragile).
- Fix: delete the branch or fix the encoding; check the attribute calls.

## F22 — Low — bounds — sampler scratch allocation in the token path; `__trap` on long lists
- Where: `src/kernels/cuda/sampler.cu:688` (`if (k > kSelMax) __trap();`), scratch at `:1383-1455`, `:1838`, `:2175-2189`.
- Impact: `cudaMalloc` in the token path has a capture guard and failure caching (read as intentional), but a trap is a whole-context failure if a caller ever passes `k > kSelMax` to the narrow path instead of the wide one. The penalty-bitmap bounds themselves are correct (`sampler.cu:126-127`, `:678-679`).
- Fix: route or clamp on the host before launch; keep the trap as a last resort only.

## F23 — Medium — bounds, synchronisation — doorbell spins have no timeout; gather/scatter ids unbounded; `row_bytes = 0` divides by zero
- Where: `src/kernels/cuda/elementwise.cu:187-232` (spin kernels), `:292-310` (scatter/gather), `:314` (copy rows).
- Quoted: `while (doorbell_load_acquire((const uint32_t*) flag) != want) spin_pause();` and `gather_rows_kernel<<<48 * 8, 256, 0, s>>>((const uint4*) src, row_bytes / 16, ids, n, (uint4*) dst);` with the kernel computing `r = i / row_e`.
- Impact: `doorbell_wait`/`wait_word`/`wait_flag_ge` spin forever if the producer dies — no abort word check (the abort-aware variant exists but these entries don't take one), so a crashed producer hangs the GPU stream. `gather_rows` with `row_bytes = 0` divides by zero in-kernel; negative `ids[r]` / `rows[r]` read/write before the buffer; `copy_rows_from_mapped` trusts `*count` and `hit_rows` (null with count > 0 dereferences). `doorbell_publish` casts `n`/`k` int64 → int, truncating above 2^31.
- Fix: take the abort word in all wait entries (or document why not), reject `row_bytes <= 0`, bound ids on the host or in-kernel.

## F24 — Low — synchronisation — `wait_abort` clear/release races; 16-device cap
- Where: `src/kernels/cuda/wait_abort.cu` (whole file).
- Impact: `wait_abort_clear()` writes 0 to every device word while a device wait may be writing its abort code — a lost abort is possible if clear races a fresh abort. Devices ≥16 get no abort word (`kAbortDevs = 16`) and waits on them presumably fall back silently. The init path itself is careful (mutex, double-checked, mapped/portable fallback with warnings — credited).
- Fix: document the clear protocol (only when no wait is armed); log once when a device exceeds the cap.

## F25 — Low — atomics, determinism — i8 split-K accumulates with float `atomicAdd`
- Where: `src/prefill/i8_gemm.cu:1841-1842`.
- Impact: summation order varies run to run, so results are not bit-reproducible — worth stating explicitly next to the `q8_gemm.hpp` claim that "a row's bits do not depend on chunk length", which a reader may generalise to all prefill GEMMs.
- Fix: comment the nondeterminism at the entry point, or use the deterministic reduction the q8 path uses.

## F26 — Medium — shared memory, gfx paths — expert-tile HIP LDS budget vs the 100 KiB static bound; `__trap` fallbacks
- Where: `src/kernels/cuda/expert_tile.cuh:47` (HIP `NS` clamp), `:63` (`SMEM <= 100 * 1024` static_assert), `:789`, `:916` (`__trap()`), `src/kernels/cuda/expert_tma.cuh:308`, `:337`.
- Impact: the static bound allows 100 KiB of LDS, far above gfx1200's per-workgroup ceiling; HIP safety rests entirely on the `NS = NS_ > 2 ? 2 : NS_` clamp under HIPCC. Worst-case HIP `SMEM` across all instantiated configs was not provable statically here — if any config exceeds the device LDS, the HIP branch (which skips `cudaFuncSetAttribute`, F03) fails the launch silently. The `__trap()` else-branches (also `iq_kernels.cu:2249`, `native_mmvq.cu:1819`, `sampler.cu:251`, `mmq.cuh:600`) turn a dispatch mistake into a context-killing trap instead of an error.
- Fix: static_assert the HIP-clamped SMEM against 64 KiB (or the queried limit) per config.
- Unverified test: enumerate instantiated configs in a HIP build, print `C::SMEM` for each, compare with `hipDeviceAttributeMaxSharedMemoryPerBlock` on gfx1201; launch each once and check the error.

## F27 — Medium — unchecked errors, synchronisation — static scratch realloc frees a possibly in-use buffer
- Where: `src/kernels/cuda/gdn_window.cu:1044-1078`.
- Impact: a static `buf`/`cap` pair is grown with `cudaFree` + realloc in the launch path, with no stream synchronisation and no thread safety: a second stream (or thread) still running a kernel on the old buffer gets a use-after-free, and allocation during graph capture is illegal. Same pattern should be grepped for elsewhere before fixing only here.
- Fix: allocate once at max size at init, or stream-order the free (`cudaFreeAsync` on the owning stream) under a mutex.

## F28 — Low — bounds (CPU) — AVX `fits()` accepts negative sizes
- Where: `src/kernels/cpu/mxfp4_avx2.cpp:22` (`mxfp4_256_fits`), `src/kernels/cpu/nvfp4_avx2.cpp:24` (`nvfp4_256_fits`); the AVX-512 mxfp4 version at `mxfp4_avx512.cpp:170` has the `> 0` checks.
- Impact: a negative multiple of the block size passes `fits()`; consequence today is untouched output rather than overflow, because the row loops don't run. Still, `fits()` is the contract other code trusts.
- Fix: add the same `> 0` checks as the AVX-512 version.

## F29 — Low — bounds (CPU) — thread-local token buffers rely entirely on dispatch checks
- Where: `tok_buf()` in the mxfp4/nvfp4 AVX2/AVX-512 files (sized `kMaxT * kMaxN / 64`, `kMaxN` = 16384); dispatch in `src/kernels/cpu/native_expert.cpp:496-573`.
- Impact: exported row functions do not re-check `fits()`; safety rests on the dispatch layer never calling them out of range. Verified the dispatch does check today; a future caller bypassing it overflows a thread-local buffer silently.
- Fix: debug assert in the row entries, or document the dispatch-only contract in the header. (`x86_absent.cpp` stubs read correct: supported/fits return false, kernels abort by name.)

## F30 — Low — unchecked errors — remaining statement-level unchecked API calls
- Where: `cudaMemsetAsync` at `src/kernels/cuda/nvfp4_planes.cu:134`, `src/kernels/cuda/q6k_vhead.cu:720`, `src/kernels/cuda/mx_screen.cu:138`, `src/kernels/cuda/q80_screen.cu:555`, `src/prefill/i8_gemm.cu:2113` (the last is caught by a following `ck("gemm")` but misattributed); unchecked `cudaGetDevice`/`cudaDeviceGetAttribute`/`cudaOccupancy...` at `gdn_prompt.cu:2197`, `gqa_attn.cu:2011`, `:2121`, `native_bf16.cu:440-444`, `q80_screen.cu:611-613`, `window_gemm.cu:232-253`, `fp8_gemm.cu:1984`, `i8_gemm.cu:1368`, `:2008`, `:2039`, `:2077`, `moe_mmq.cu:267`, `q8_gemm.cu:1239`; discarded `cudaGetLastError();` at `fp8_gemm.cu:1287`, `:1939`, `sampler.cu:1994`, `:2042`, `fp4_dense.cu:1304`, `i8_gemm.cu:1982`, `moe_fp4.cu:5725`, `:5742` (some are deliberate error-clearing — each needs its comment to say so).
- Impact: individually small; collectively they are why a failure surfaces far from its cause. 67 statement-level unchecked calls were counted in scope.
- Fix: route through the existing `ck`/`check_launch` helpers; comment deliberate discards.

## F31 — Low — atomics — ticket/counter protocols that are correct only under a same-stream assumption
- Where: `src/kernels/cuda/expert_tile.cuh:875-902` (finish ticket: `__threadfence` before `atomicAdd`, winner resets to 0), `src/kernels/cuda/window_gemm.cuh:535-564` (split-K ticket, last block resets `gtick[tile] = 0` non-atomically after reading partials), `src/kernels/cuda/router.cu:245` (shared `atomicAdd(&sh.n, 1)` candidate list), `src/kernels/cuda/exl3_kernels.cu:1692`, `:1723`, `:1838`, `:1875` (device counters `g_exl3_mid_cnt`/`out_cnt`).
- Impact: the fencing reads correct; the resets are safe only if no next launch overlaps on another stream, and the router/exl3 capacities depend on candidate/slot counts staying within scratch sizing that is not asserted at the site. `nvfp4_planes.cu:94` and `fp4_dense.cu:1145` amax-via-`atomicMax` on the unsigned bit pattern are correct for non-negative floats (credited). `q6k_vhead` list capacity proof holds (`VLIST` = 4096, reset logic at `:579-601`, 18-bit row packing guarded by `n_out <= 1<<18`).
- Fix: assert capacities at launch; comment the same-stream assumption at each reset.
- Unverified test: two streams launching window_gemm split-K on the same tile back-to-back; compare against serial.

## F32 — Low — gfx paths — `WARP_SIZE 32` hard-coded for the MMQ kernels
- Where: `src/prefill/mmq/mmq_common.cuh:37` (`#define WARP_SIZE 32`), `ggml_cuda_get_physical_warp_size()` returning 32.
- Impact: correct for RDNA wave32 and all current CUDA targets; silently wrong if a wave64 HIP build is ever enabled, because shuffle masks and lane arithmetic assume 32.
- Fix: static_assert against the compiler's wavefront size macro where available.

## F33 — Info — inventory artefacts worth fixing in the codegraph
- `src/prefill/moe_fp4.cu:2734` `moe_fp4_run_wmma_128_kernel` is inventoried as 1,519 lines overlapping the same-named function at `:2738` (662 lines) — the HIP/CUDA duplicate branches confuse the parser.
- `src/kernels/cuda/dense_ops.cu:440` `basalt::kernels::__cluster_dims__` (304 lines) and other `__launch_bounds__` kernels are misnamed; real names are in source (e.g. `attn_qk_prepare_kernel` at `dense_ops.cu:760`, `exl3_pair_rows_v8_kernel` at `exl3_kernels.cu:1404`).
- Impact: any coverage claim built on the inventory inherits these rows; this review lists them as inventoried and read the real bodies.

## Checked and found sound (for the record)
- `moe_plan` kernel id bounding (`expert_plan.cu:51`), its LDS sizing (256 experts: 30,720 B; 512: 61,440 B + small static) and per-device opt-in with benign double-set; device ≥64 falls back to setting the attribute every call.
- `q6k_vhead` device guard (aborts out of range), LDS static_asserts vs 99 KiB, list capacity.
- CPU pool claim/epoch protocol and stall detection; sampler history-bitmap bounds; per-device arch caches in exl3/native_bf16/moe_mxfp8; `x86_absent.cpp` stubs.
- 26 of 28 textually-waitless `launch_pdl` sites delegate to a helper that waits (F20 covers the rest).
- `cuda*` names in scope are the HIP shim layer (`include/basalt/gpu/runtime.hpp`), not by themselves a bug.

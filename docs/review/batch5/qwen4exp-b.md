# Batch 5b — qwen4exp second half (line-by-line, static only)

## Scope / boundary / coverage

- Inventory: `docs/codegraph/functions.jsonl`, subsystem `engine/models/qwen4exp`: 284 files, 3237 functions. Sorted by file path; **second half = files[142:] = 142 files, 1668 functions**, from `src/models/qwen4exp/kernels/native_ple_postops.cu` through `src/models/qwen4exp/serve/vision.cpp`. First half (not reviewed here) ends at `src/models/qwen4exp/kernels/native_moe.cu`.
- Disk lines in scope: 51526. Every inventoried function is named below (trivial ≤3-line/accessor functions grouped on one line, still by name); bodies were read/scanned in full for MoE routing, PLE bounds, attention/KV, MTP, HIP/CUDA divergence, unchecked errors, overflow/OOB, fallbacks, duplication. Flags per function are mechanical hints, not verdicts.
- Static only: no build, no GPU run, no test execution. All tests named in findings are **unverified** proposals. Repo read-only; branch in checkout was not `dev` (see final report) — findings are against the tree as read.
- Note: `cuda*` names are the HIP shim on HIP builds (`include/basalt/gpu/runtime.hpp` aliases), so unchecked-`cuda*` = unchecked HIP/CUDA both.

## Findings

Severity: H=likely crash/corruption on plausible input, M=wrong result / masked failure / race, L=robustness/duplication. Every test is unverified (static only).

### F1 H overflow/OOB — PLE table size check wraps
- `src/models/qwen4exp/kernels/ngram.cpp:361` QUOTED `const uint64_t need = impl_->n_rows * (uint64_t) impl_->rb;` and `:364` `if (alone ? need != have : t->offset + need > have) {`
- Impact: crafted/corrupt GGUF with huge `shape[1]` wraps `need` (and `t->offset+need`) so the fit check passes; later row reads go past mapping/reader. `table_bytes` in same file does check `shape[1] > UINT64_MAX / rb`, `open` does not — inconsistent.
- Fix: checked mul/add in `open`, reject on overflow. Unverified test: GGUF header with `n_rows` near 2^64/rb, expect clean `err`, no read.

### F2 H PLE bounds — modulo by unvalidated vocab, offset addition wraps
- `src/models/qwen4exp/kernels/ple_dev.cu:46` QUOTED `s_row = (uint32_t) (mixed % d.consts.vocab[h] + d.consts.offset[h]);` twin `ngram.cpp:105`.
- Impact: `vocab[h]==0` = device/host div-by-zero; `offset` near 2^32 wraps into a valid-looking wrong row (zero-row guard `row>=n_rows` then misses). Consts come from model/config, not revalidated at gather.
- Fix: validate all `vocab>0`, `offset+vocab<=n_rows` (64-bit) at table/consts setup. Unverified test: zero/huge vocab consts rejected before launch.

### F3 H PLE format fallthrough — unknown fmt decoded as EXL3
- `src/models/qwen4exp/kernels/ple_dev.cu:60` QUOTED `if (d.fmt == 0) {   // IQ4_NL` … `:68` `if (d.fmt == 2) {   // Q8_0` then unconditional EXL3 tail with `const int k = d.exl3_k`.
- Impact: any fmt other than 0/2 (incl. future/corrupt, or EXL3 with `exl3_k==0`) runs ring decode: `words=0`, `symbol` indexes `st[hi]`, shift/mask degenerate → OOB shared read / garbage, no error. Host `ple_dev_get` checks hd/row_bytes/alignment but not fmt/k range.
- Fix: explicit fmt==1 && 1<=k<=8 check host+device, else refuse. Unverified test: fmt=3 / k=0 gather refused.

### F4 M PLE device cache keyed only by base pointer; sticky failure; leak on partial alloc
- `src/models/qwen4exp/kernels/ple_dev.cu:114` QUOTED `if (g_base == v.data && g_dev.rows != nullptr) return &g_dev;` `:115` `if (g_failed) { why = "the table's registration failed earlier"; return nullptr; }`
- Impact: same mapping reused for a different table/shape/consts returns stale hd/fmt/n_rows/consts; one transient registration failure permanently disables device PLE for process; bias/mul1 allocations leak if a later step fails (no free in error path) and on any re-registration.
- Fix: key on (data,n_rows,row_bytes,hd,fmt,exl3_k,consts), clear `g_failed` on new table, free partial allocs. Unverified test: two tables same base different hd; fail-then-retry.

### F5 M MoE routing — `k > n_expert` duplicates expert 0; NaN logits silently route to low indices
- `src/models/qwen4exp/kernels/router_top10.cu:193` QUOTED `if (k > 64) {` (no `k<=n_expert` check); kernel fallback `:160` `ix = 0;`
- Impact: k>n_expert re-emits expert 0 with weight 0 (double-counted downstream if weight renormalised/ignored); all-NaN/−inf logits: `pe > bv` never true, fallback picks first untaken with v=0 — plausible-looking routing instead of error. Prefill host check (`routing.cpp` group: id range) catches OOB ids but not duplicates/NaN.
- Fix: host `k<=n_expert`; decide NaN policy (reject or documented). Unverified test: k=n_expert+1, NaN logits.

### F6 M unchecked GPU errors — routing/KV/statistics copies and syncs (pattern, many sites)
- `src/models/qwen4exp/prefill/routing.cpp:75` QUOTED `else cudaMemcpyAsync(m.ids_host.data(), m.ids, (size_t) T * K * 4, cudaMemcpyDeviceToHost, m.cs);` `:83` `cudaStreamSynchronize(m.cs);` `:139-140` slot/src uploads unchecked. Same shape: `prefill/draft_kv.cpp:151`, `prefill/statistics.cpp:28,43` (+`cudaMemset` :29), `serve/serve.cpp:116,146,172,246`, `serve/kv.cpp:318`, `kernels/shared_expert.cu:863-864` event record/wait, `prefill/ahead.cpp:47-57`, `prefill/expert_*.cpp` event chains, `serve/tiers.cpp:263,269+`.
- Impact: failed D2H routing copy → host groups experts from stale ids (only range-checked); failed event wait → stream race / buffer reuse while in flight (peer.hpp comment itself warns this corrupts weights); failed sync → statistics/KV read as if landed. Error surfaces later misattributed or never.
- Fix: check every copy/event/sync in routing+KV paths, propagate `err`; at minimum check sync return before consuming host data. Unverified test: fault-inject copy failure (invalid stream) in group(), expect error not stale grouping.

### F7 M attention/KV — step values truncated to int32, `idx_block` divided unchecked
- `src/models/qwen4exp/kernels/qsa.cu:712` QUOTED `host_step[kStepPos] = (int32_t) pos;` `:714` `host_step[kStepNBid] = (int32_t) (n_kv / s.idx_block);`
- Impact: `qsa_step_fill` does not call `validate` — `idx_block==0` div-by-zero; pos ≥2^31 wraps negative → KV append/gather page index OOB. Same truncation in `step_upload_width`. Long-context is the product direction, so cap must be explicit.
- Fix: validate shapes + `pos<=INT32_MAX-1` in fill/upload, fail loudly. Unverified test: pos=2^31, idx_block=0.

### F8 M attention — shared-memory opt-in cache is a plain static array (race)
- `src/models/qwen4exp/kernels/qsa.cu:672` QUOTED `static size_t s_configured_dev[64] = {};` (read/write unsynchronised, device fallback folds ≥64 onto slot 0).
- Impact: layer-split threads on several cards race; a thread can launch with smem above the opt-in actually applied → launch failure or, worse, another device's value trusted. Neighbouring code (`smem_opt_in.cuh`, router_top10, qsa_select) uses atomic+mutex — this one diverged. Same plain-static pattern: `pk_moe.cu:247`, `q6k_head.cu:270`, `q80_vhead.cu:451,490,878`, `shared_expert.cu:483,732`, `native_router.cu:1016`, `prefill/kernels_body.inc:1956`.
- Fix: reuse `opt_in_device/opt_in_check` + atomic/mutex everywhere. Unverified test: concurrent first-launch on 2 devices under TSan/stress.

### F9 M MTP — device row/j unchecked; conditional-graph result unchecked
- `src/models/qwen4exp/kernels/verify_kernels.cu:1012` QUOTED `const float p = probs[*row];` `:1014` `cudaGraphSetConditional((cudaGraphConditionalHandle) hs.h[0], keep ? 1u : 0u);`
- Impact: `*row`/`j` are device/host values with no bounds vs probs/ids/hist/out sizes — corrupt row = OOB read/write in graph; `cudaGraphSetConditional` return ignored in kernel (device-side, so failure = draft chain continues/stops wrongly, silently). Host checks only `n` (1..16 / ≤16; negative n in `mtp_step_end` slips to kernel early-return after writes). HIP/old-CUDA fallback returns false — caller must honour it; divergence is intentional but easy to miss.
- Fix: clamp/validate row,j on host where possible + assert in kernel; document conditional failure mode. Unverified test: row=-1/huge, j=kDraftRuleMax.

### F10 M fallback — PLE entry points silently no-op on null
- `src/models/qwen4exp/kernels/ple.cu:92` QUOTED `if (emb == nullptr || hidden == nullptr || hist_rows == nullptr || out.result == nullptr) return;` `:188` same in `ple_block_projected`.
- Impact: caller bug / failed alloc upstream produces stale `out.result` consumed as current token — wrong output, no log. Inconsistent: native-key branch and `ple_history_advance`/`ple_key_rows` throw; `ple_block_projected` also skips the overlap/alignment checks `ple_block` does.
- Fix: throw on null in both, share validation. Unverified test: null emb → exception, result untouched-and-flagged.

### F11 M error policy — `exit(1)`/`abort` as library error handling (161 sites in scope)
- `src/models/qwen4exp/kernels/ple.cu:52-55` QUOTED `void ck(cudaError_t e, const char* what) {` … `std::exit(1);` Concentrated: s_gemv 21, qsa 16, qsa_select 15, gemm 12, verify_kernels 11.
- Impact: serve process dies on a recoverable per-request/geometry error; no cleanup of other sessions/KV; exit inside possibly-captured/host code bypasses destructors. Some are genuine invariants, many are launch/opt-in failures.
- Fix: propagate errors to serve layer; reserve abort for proven invariants. Unverified test: bad geometry via API returns error, process alive.

### F12 M HIP/CUDA divergence — HIP-only router definitions, unguarded header; arch caches
- `src/models/qwen4exp/kernels/native_router.cu:655` `#if defined(BASALT_BACKEND_HIP)` … definitions of `native_router_bf16_pair_plan_t1/multi` at :1262/:1285 inside it, ending :1306; header declares them unguarded, sole caller guards with HIP. CUDA build: any new caller links-fails late, not compile-fails. Gfx11/12 fast paths (`router_is_gfx11_or_12`, qsa_prompt_union/gemm gfx branches) have no CUDA equivalent — numerics/perf must be re-proven per backend, and `cached[16]` arch cache is unsynchronised (F8).
- Fix: guard declarations or provide CUDA stubs that throw; note backend-specific numerics in tests. Unverified test: CUDA build + link a caller; HIP vs CUDA router output diff on same logits.

### F13 L unchecked device-attribute/occupancy → silently tiny grids
- `src/models/qwen4exp/kernels/q5k_head.cu:371`, `q6k_head.cu:280-282`, `q80_vhead.cu:461,884`, `qsa_select.cu:1375`, `prefill/moe_fused.cu:385-387`, `moe_fused_iq.cu:1018-1019`: bare `cudaDeviceGetAttribute(&sms, ...)` / occupancy, then `(sms > 0 ? sms : 1) * (per > 0 ? per : 1)`. `pk_moe.cu:252-254` checks but returns 0 → caller `max(1,min(items,0))` = 1 block.
- Impact: driver/device error becomes 1-SM execution (correct but orders slower) and poisons the static cache for process life; leftover error state can fail the next checked call misattributed.
- Fix: check + clear error, don't cache failure. Unverified test: invalid device ordinal.

### F14 L env-var surface in inference path
- `qsa_prompt_union.cu:2725` `std::getenv("BASALT_QSA_UNION_CAP")` with `atoi` (clamped 1..ULIMIT — ok, but `atoi` overflow is UB for huge strings); `prefill/qsa.cpp:273` `BASALT_QSA_DUMP` appends selection ids to arbitrary path, unchecked `fwrite/fclose`, sync+copy in hot path; `prefill/run.cpp:96` checkpoint env.
- Impact: env inherited by serve changes attention cap / writes files; dump path is a data-exfil/disk-fill lever if env is attacker-influenced.
- Fix: parse with strtol+range, gate dump behind explicit option not env in serve builds. Unverified test: cap=99999999999999999999, dump to /dev/full.

### F15 L duplication — parallel implementations to keep in sync
- PLE decode exists 3× (host `ngram.cpp`, device `ple_dev.cu`, postops body ×2 widths 2560/2048 in `native_ple_postops.cu`); router 3× (`router_top10`, `native_router` generic, HIP bf16-pair); QSA attention in ≥6 bodies (`qsa.cu`, dec_attn, dec_fused, decode_attn, prompt_attn, prompt_union, select); `warp_sum` ×13, `check/ck` ×10, cp_async helpers ×6 in scope. `.inc` bodies instantiated per shape/arch multiply this.
- Impact: bound fixes (F2/F3/F5) must land in every copy; history in comments shows copies already diverge in validation (host checks, device doesn't).
- Fix: single validation header shared host/device; table-driven fmt dispatch. Unverified test: cross-implementation parity fuzz (host vs device PLE, routers).

### F16 L serve slot head — save path trusts image count
- `src/models/qwen4exp/serve/slots.cpp:278` QUOTED `if (n > 0) std::memcpy(s.head.data() + 3 * sizeof(int32_t), imgs.data(), (size_t) n * sizeof(VisImg));`
- Impact: restore clamps `n` to `kVisMaxImages`, save does not clamp `imgs.size()` — if `vis_head_imgs` ever returns >max (its cap is in vision.cpp, separate file), heap overflow of `s.head`. Defence should be at the memcpy.
- Fix: clamp/assert at save. Unverified test: force imgs>max in a unit harness.

### Positive patterns observed
- Prefill routing host-validates routed ids before grouping; native_router validates alignment/overlap/stream and throws; qsa `validate` refuses bad geometry; ple_block overlap checks; router_top10 smem opt-in atomic+mutex; many launches check `cudaGetLastError`. Findings above are where those patterns were not followed.



## Per-file function inventory (every function by name)


### `src/models/qwen4exp/kernels/native_ple_postops.cu` — 5 functions, 73 lines

- Trivial/grouped: `ple_wide`:58 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `ple_widths_built`:52-56 — `constexpr bool ple_widths_built()`
- `native_ple_postops`:59-63 — `void native_ple_postops(const float* projected_key, const float* hidden, const float* value, const float* history, const PleWeights& w, const NativePl`
- `native_ple_window`:64-67 — `void native_ple_window(const PleWindowArgs& a, const PleWeights& w, void* stream)`
- `native_ple_postops_batch`:68-72 — `void native_ple_postops_batch(const float* key, float* hidden, const float* value, float* history, const PleWeights& w, float* query_norm, float* gate`

### `src/models/qwen4exp/kernels/native_ple_postops_body.inc` — 23 functions, 410 lines

- Trivial/grouped: `post_sigmoid`:177, `ple_win_rows_kernel`:282 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `warp_sum`:7-10 — `__device__ float warp_sum(float x)`
- `gate_kernel`:11-37 — `__global__ void gate_kernel(const float* key, const float* query, float* gate, float scale)`
- `broadcast_kernel`:38-41 — `__global__ void broadcast_kernel(const float* value, const float* gate, float* gated)`
- `conv_residual_kernel`:42-59 — `__global__ void conv_residual_kernel(const float* history, const float* normalized, const uint16_t* weights, const float* hidden, const float* gated, `
- `norm_warp_sum`:62-66 — `__device__ float norm_warp_sum(float value)`
- `rms_scale`:69-86 — `template <class F> __device__ float rms_scale(F&& at, float* sums)`
- `gate_norm_kernel`:89-130 — `__global__ void __launch_bounds__(1024) gate_norm_kernel(const float* __restrict__ key, const float* __restrict__ hidden, const float* __restrict__ ga`
- `rms_gated_kernel`:132-141 — `__global__ void __launch_bounds__(1024) rms_gated_kernel(const float* __restrict__ value, const float* __restrict__ gate, const float* __restrict__ ga`
- `conv_residual_batch_kernel`:143-160 — `__global__ void conv_residual_batch_kernel(const float* history, const float* normalized, const uint16_t* weights, float* hidden, const float* value, `
- `history_batch_kernel`:162-173 — `__global__ void history_batch_kernel(float* history, const float* normalized, int T)`
- `win_rms_scale`:179-200 — `__device__ __forceinline__ float win_rms_scale(const float (&x)[3], int n_cols, float epsilon, float* sums)`
- `ple_win_rows_dev`:208-281 — `__device__ __forceinline__ void ple_win_rows_dev(const PleWinRows& a, int h, int t)`
- `ple_win_conv_dev`:284-314 — `__device__ __forceinline__ void ple_win_conv_dev(float* R, const float* gated, const float* normalized, const uint16_t* weights, float* history, float`
- `ple_win_conv_kernel`:315-318 — `__global__ void __launch_bounds__(128) ple_win_conv_kernel(float* R, const float* gated, const float* normalized, const uint16_t* weights, float* hist`
- `ple_win_conv_seg_kernel`:322-330 — `__global__ void __launch_bounds__(128) ple_win_conv_seg_kernel(float* R, const float* gated, const float* normalized, const uint16_t* weights, float* `
- `overlaps`:333-336 — `bool overlaps(Span a, Span b)`
- `validate`:337-341 — `void validate(Span span)`
- `launch_check`:342-345 — `void launch_check()`
- `native_ple_postops`:348-376 — `void native_ple_postops(const float* projected_key, const float* hidden, const float* value, const float* history, const PleWeights& w, const NativePl` [launch]
- `native_ple_window`:378-395 — `void native_ple_window(const PleWindowArgs& a, const PleWeights& w, void* stream)` [launch]
- `native_ple_postops_batch`:397-409 — `void native_ple_postops_batch(const float* key, float* hidden, const float* value, float* history, const PleWeights& w, float* query_norm, float* gate` [launch]

### `src/models/qwen4exp/kernels/native_qsa.cu` — 10 functions, 123 lines

- `warp_sum`:36-41 — `__device__ __forceinline__ float warp_sum(float value)`
- `norm`:42-66 — `template<int BlockSize> __global__ void norm(const float* input, const float* __restrict__ gamma, float* output, int n_cols, float epsilon)`
- `gate`:67-75 — `__global__ void gate(const float* attn, const float* __restrict__ q_full, float* output, int n_head, int head_dim)`
- `elements`:76-80 — `std::size_t elements(int cols, int rows)`
- `valid`:81-84 — `bool valid(const void* ptr, std::size_t bytes)`
- `overlap`:85-88 — `bool overlap(const void* a, std::size_t an, const void* b, std::size_t bn)`
- `buffers`:89-95 — `void buffers(const float* input, std::size_t in_bytes, const float* weight, std::size_t weight_bytes, float* output, void* stream)`
- `check_launch`:96-100 — `void check_launch()`
- `native_qsa_rms_norm_weighted`:104-115 — `void native_qsa_rms_norm_weighted(const float* input, const float* gamma, float* output, int n_cols, int n_rows, float epsilon, void* stream)` [launch]
- `native_qsa_gate_apply`:116-122 — `void native_qsa_gate_apply(const float* attn, const float* q_full, float* output, int n_head, int head_dim, void* stream)` [launch]

### `src/models/qwen4exp/kernels/native_qsa_indexer.cu` — 5 functions, 92 lines

- Trivial/grouped: `native_qsa_indexer_warm`:62 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `native_qsa_indexer_append`:63-69 — `void native_qsa_indexer_append(const float* raw, const int32_t* relative_pos_device, int32_t pos_base, const float* gamma, float epsilon, const QsaInd`
- `native_qsa_indexer_commit_layers`:70-76 — `void native_qsa_indexer_commit_layers(const QsaCommitLayers& a, const QsaShapes& s, const RopeScaling& scaling, void* stream)`
- `native_qsa_indexer_commit_seg`:77-83 — `void native_qsa_indexer_commit_seg(const QsaSegCommit& a, const QsaShapes& s, const RopeScaling& scaling, void* stream)`
- `native_qsa_indexer_append_batch`:84-90 — `void native_qsa_indexer_append_batch(const float* raw, int64_t n, int64_t p0, int32_t pos_base, const float* gamma, float epsilon, const QsaIndexerBuf`

### `src/models/qwen4exp/kernels/native_qsa_indexer_body.inc` — 18 functions, 380 lines

- `warp_sum`:6-11 — `__device__ float warp_sum(float x)`
- `append_one`:15-76 — `template <bool TAB> __device__ __forceinline__ void append_one(const float* __restrict__ raw, const int32_t* __restrict__ pos_dev, int pos_base, const`
- `append`:77-88 — `template <bool TAB> __global__ void append(const float* __restrict__ raw, const int32_t* __restrict__ pos_dev, int pos_base, const float* __restrict__`
- `commit_layers`:90-104 — `template <bool TAB> __global__ void __launch_bounds__(THREADS) commit_layers(QsaCommitLayers a, float theta_scale, float freq_scale, float corr_low, f`
- `commit_seg`:107-125 — `template <bool TAB> __global__ void __launch_bounds__(THREADS) commit_seg(QsaSegCommit a, float theta_scale, float freq_scale, float corr_low, float c`
- `pooled_value`:131-151 — `template <bool TAB> __device__ __forceinline__ float pooled_value(const float* values, int d, int rope_pos, float theta_scale, float freq_scale, float`
- `norm_scale`:152-161 — `__device__ __forceinline__ float norm_scale(float mean, float* partials, int d)`
- `append_first`:163-188 — `template <bool TAB> __global__ void append_first(const float* __restrict__ raw, const float* __restrict__ gamma, float epsilon, float* __restrict__ de`
- `append_blocks`:189-223 — `template <bool TAB> __global__ void append_blocks(const float* __restrict__ raw, int64_t n, int64_t p0, int pos_base, const float* __restrict__ gamma,`
- `append_tail`:225-232 — `__global__ void append_tail(const float* __restrict__ raw, int64_t n, int64_t p0, float* __restrict__ tail)`
- `validate`:234-238 — `void validate(Span s)`
- `overlaps`:239-242 — `bool overlaps(Span a, Span b)`
- `batch_reject`:248-271 — `std::string batch_reject(int64_t n, int64_t p0, int32_t pos_base, float epsilon, const QsaShapes& s, int64_t pooled_stride, int64_t max_cells, const R`
- `native_qsa_indexer_append`:274-301 — `void native_qsa_indexer_append(const float* raw, const int32_t* relative_pos_device, int32_t pos_base, const float* gamma, float epsilon, const QsaInd` [discarded-last-error?,launch]
- `native_qsa_indexer_commit_layers`:302-322 — `void native_qsa_indexer_commit_layers(const QsaCommitLayers& a, const QsaShapes& s, const RopeScaling& scaling, void* stream)` [discarded-last-error?,launch]
- `native_qsa_indexer_commit_seg`:323-341 — `void native_qsa_indexer_commit_seg(const QsaSegCommit& a, const QsaShapes& s, const RopeScaling& scaling, void* stream)` [discarded-last-error?,launch]
- `native_qsa_indexer_append_batch`:342-374 — `void native_qsa_indexer_append_batch(const float* raw, int64_t n, int64_t p0, int32_t pos_base, const float* gamma, float epsilon, const QsaIndexerBuf` [discarded-last-error?,launch]
- `warm`:375-379 — `void warm()` [discarded-last-error?]

### `src/models/qwen4exp/kernels/native_rope.cu` — 9 functions, 128 lines

- Trivial/grouped: `mrope_table_set`:79, `mrope_table`:80, `rope_table_set`:89, `rope_table_for`:98 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `overlaps`:37-40 — `bool overlaps(const void* a, size_t an, const void* b, size_t bn)`
- `apply`:44-67 — `template <bool TAB> __global__ void apply(const float* x, float* out, int rows, int width, int n_rot, float theta_scale, float freq_scale, float corr_`
- `mrope_dev`:73-77 — `int mrope_dev()`
- `rope_table_release`:92-96 — `void rope_table_release(const float* cos_tab)`
- `native_rope_apply`:99-127 — `void native_rope_apply(const float* x, float* out, int rows, int head_dim, int n_rot, const RopeScaling& scaling, const int* positions, void* stream)` [discarded-last-error?,launch]

### `src/models/qwen4exp/kernels/native_router.cu` — 34 functions, 1318 lines

- Trivial/grouped: `ordered_float`:53, `native_router_supported`:602, `router_f32_from_bf16`:659 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `warp_sum`:37-41 — `__device__ __forceinline__ float warp_sum(float value)`
- `warp_max`:42-46 — `__device__ __forceinline__ float warp_max(float value)`
- `ordered_bits`:48-51 — `__device__ __forceinline__ uint32_t ordered_bits(float v)`
- `route`:126-136 — `template <int REG, int KT, bool NORM> __launch_bounds__(256, 1) __global__ void route(const float* __restrict__ logits, int32_t* __restrict__ ids, flo`
- `quantize_q8_1_warps`:143-165 — `__device__ __forceinline__ void quantize_q8_1_warps(const float* __restrict__ x, void* __restrict__ out, int total_blocks, int warp_id, int n_warps, i`
- `route_plan`:169-180 — `template <int REG, int KT, bool NORM> __launch_bounds__(kResidentPlanMax, 1) __global__ void route_plan(const float* __restrict__ logits, int32_t* __r`
- `route_plan1`:184-224 — `template <int REG, int KT, bool NORM> __launch_bounds__(32, 1) __global__ void route_plan1(const float* __restrict__ logits, int32_t* __restrict__ ids`
- `route_plan1_q8`:225-267 — `template <int REG, int KT, bool NORM> __launch_bounds__(256, 1) __global__ void route_plan1_q8(const float* __restrict__ logits, int32_t* __restrict__`
- `route_plan_few`:271-332 — `template <int REG, int KT, bool NORM> __launch_bounds__(128, 1) __global__ void route_plan_few(const float* __restrict__ logits, int32_t* __restrict__`
- `route_plan_mid`:336-454 — `template <int REG, int KT, bool NORM> __launch_bounds__(256, 1) __global__ void route_plan_mid(const float* __restrict__ logits, int32_t* __restrict__`
- `route_prior`:458-546 — `__launch_bounds__(32, 1) __global__ void route_prior(const float* logits, ResidentTabs held, float boost, int32_t* __restrict__ ids, float* __restrict`
- `valid`:547-550 — `bool valid(const void* p, size_t bytes)`
- `overlap`:551-554 — `bool overlap(const void* a, size_t an, const void* b, size_t bn)`
- `route_fn`:557-563 — `RouteFn route_fn(int n_expert, int k, bool norm)`
- `route_plan_fn`:565-571 — `RoutePlanFn route_plan_fn(int n_expert, int k, bool norm)`
- `route_plan_few_fn`:572-578 — `RoutePlanFn route_plan_few_fn(int n_expert, int k, bool norm)`
- `route_plan_mid_fn`:579-585 — `RoutePlanFn route_plan_mid_fn(int n_expert, int k, bool norm)`
- `route_plan1_fn`:587-593 — `RoutePlan1Fn route_plan1_fn(int n_expert, int k, bool norm)`
- `route_plan1_q8_fn`:594-600 — `RoutePlan1Fn route_plan1_q8_fn(int n_expert, int k, bool norm)`
- `native_router`:603-614 — `void native_router(const float* logits, int32_t* ids, float* weights, int n_expert, int k, void* stream)` [discarded-last-error?,launch]
- `native_router_multi`:615-624 — `void native_router_multi(const float* logits, int32_t* ids, float* weights, int n_tok, int n_expert, int k, void* stream, bool norm)` [discarded-last-error?]
- `native_router_plan`:625-654 — `void native_router_plan(const float* logits, int32_t* ids, float* weights, int n_tok, int n_expert, int k, bool norm, const ResidentPlanArgs& plan, vo` [discarded-last-error?]
- `router_mmvf_warp_scatter4`:663-681 — `__device__ __forceinline__ float router_mmvf_warp_scatter4(float (&a)[4])`
- `hip_router_bf16_pair_plan_t1_kernel`:683-823 — `template <int REG, int KT, bool NORM> __launch_bounds__(256, 2) __global__ void hip_router_bf16_pair_plan_t1_kernel(const float* __restrict__ x, const` [HIP/CUDA-branch]
- `hip_router_bf16_pair_plan_multi_kernel`:826-1012 — `template <int REG, int KT, bool NORM, int NT> __launch_bounds__(256, 4) __global__ void hip_router_bf16_pair_plan_multi_kernel(const float* __restrict` [HIP/CUDA-branch]
- `router_is_gfx11_or_12`:1015-1025 — `static inline bool router_is_gfx11_or_12()`
- `hip_router_bf16_pair_plan_multi_gfx11_kernel`:1035-1227 — `template <int REG, int KT, bool NORM, int NT> __launch_bounds__(256, 2) __global__ void hip_router_bf16_pair_plan_multi_gfx11_kernel(const float* __re`
- `launch_hip_router_pair_plan_multi`:1230-1261 — `template <int REG, int KT, bool NORM> void launch_hip_router_pair_plan_multi(const float* x, const uint16_t* w0, float* y0, int n0, const uint16_t* w1` [launch,HIP/CUDA-branch]
- `native_router_bf16_pair_plan_t1`:1262-1283 — `void native_router_bf16_pair_plan_t1(const float* x, const uint16_t* w_router, float* logits, int n_expert, const uint16_t* w_gate, float* gate_out, i` [launch]
- `native_router_bf16_pair_plan_multi`:1285-1305 — `void native_router_bf16_pair_plan_multi(const float* x, const uint16_t* w_router, float* logits, int n_expert, const uint16_t* w_gate, float* gate_out` [discarded-last-error?]
- `route_prior_top10`:1308-1317 — `void route_prior_top10(const float* logits, const ResidentTabs& held, float lambda, int32_t* ids, float* weights, int n_tok, unsigned long long* count` [discarded-last-error?]

### `src/models/qwen4exp/kernels/ngram.cpp` — 42 functions, 807 lines

- Trivial/grouped: `iq4nl_code`:115, `PleTable`:245, `open`:290, `is_open`:491, `locked`:492, `ram_staged`:493, `mode`:500, `rows`:517, `head_dim`:518, `bytes_read`:519, `gather_pool`:657, `ple_gather_set_capture_delay_us`:661, `cache_rows`:720, `set_injected_delay_us`:758, `rearm_keepalive`:759 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `ple_artifact_consts`:34-53 — `PleConsts ple_artifact_consts()`
- `ple_consts_from_meta`:55-72 — `std::string ple_consts_from_meta(const GgufFile& g, PleConsts& out)`
- `ngram_mixed`:74-81 — `uint64_t ngram_mixed(const int64_t* ctx, const uint64_t* mult, int n)`
- `ngram_rows`:83-109 — `void ngram_rows(const int32_t* tokens, const int32_t* prev, int n_tokens, const PleConsts& c, uint32_t* out)`
- `iq4nl_dequant_row`:117-130 — `void iq4nl_dequant_row(const uint8_t* row, float* out160, int hd)`
- `exl3_ring_dequant_row`:142-163 — `void exl3_ring_dequant_row(const uint8_t* row, int k, const float* bias160, float* out160, int hd)`
- `ring_issue`:197-202 — `void ring_issue(const uint32_t* rows, size_t n)`
- `bias_of`:209-213 — `const float* bias_of(uint32_t row)`
- `decode`:214-242 — `void decode(uint32_t index, const uint8_t* row, float* out160)`
- `parse_ple_format`:249-269 — `bool parse_ple_format(const TensorInfo& t, int hd, PleFormat& fmt, int& exl3_k, uint32_t& rb)`
- `table_bytes`:272-288 — `uint64_t PleTable::table_bytes(const std::string& gguf_path)`
- `open`:294-420 — `bool PleTable::open(const std::string& gguf_path, std::string& err, const PleIoOptions& io)`
- `wait_prefetches`:422-434 — `void PleTable::wait_prefetches()`
- `prefetch_rows`:436-455 — `void PleTable::prefetch_rows(const uint32_t* rows16)`
- `prefetch_batch`:457-471 — `void PleTable::prefetch_batch(const uint32_t* rows, size_t n_tokens)`
- `close`:473-489 — `void PleTable::close()`
- `format`:494-499 — `const char* PleTable::format()`
- `host_view`:502-516 — `bool PleTable::host_view(PleHostView& v)`
- `read_row`:521-540 — `void PleTable::read_row(uint32_t row, float* out160)`
- `issue`:542-559 — `bool PleTable::issue(const uint32_t* rows16)`
- `collect`:561-578 — `bool PleTable::collect(float* out2560, std::string& err)`
- `run`:636-655 — `void run(void (*f)(const void*, size_t), const void* ctx, size_t n)`
- `gather_rows`:664-712 — `bool PleTable::gather_rows(const uint32_t* rows, size_t n_tokens, float* out, std::string& err)`
- `warm_rows`:714-718 — `bool PleTable::warm_rows(const uint32_t* rows, size_t n_tokens, std::string& err)`
- `gather_batch`:724-756 — `bool PleTable::gather_batch(const uint32_t* rows, size_t n_tokens, float* out, std::string& err)`
- `io_report`:761-776 — `std::string PleTable::io_report()`
- `gather`:778-805 — `void PleTable::gather(const uint32_t* rows16, float* out2560)`

### `src/models/qwen4exp/kernels/pk_moe.cu` — 16 functions, 317 lines

- Trivial/grouped: `pk_tmin`:35, `pk_tmax`:36, `pk_shared_done_kernel`:262, `pk_moe_scratch_bytes`:279 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `pk_now`:26-34 — `__device__ __forceinline__ unsigned long long pk_now()` [HIP/CUDA-branch]
- `ld_acquire_gpu`:38-46 — `__device__ __forceinline__ unsigned int ld_acquire_gpu(const unsigned int* p)` [HIP/CUDA-branch]
- `st_release_gpu`:47-53 — `__device__ __forceinline__ void st_release_gpu(unsigned int* p, unsigned int v)` [HIP/CUDA-branch]
- `red_release_add_gpu`:54-60 — `__device__ __forceinline__ void red_release_add_gpu(unsigned int* p, unsigned int v)` [HIP/CUDA-branch]
- `pk_arrive`:62-70 — `__device__ __forceinline__ unsigned int pk_arrive(unsigned int* p)` [HIP/CUDA-branch]
- `pk_plan`:73-100 — `__device__ __forceinline__ void pk_plan(PkShared& sm, const PkMoeArgs& a, int tid)`
- `pk_combine_span`:104-130 — `__device__ __forceinline__ void pk_combine_span(const PkMoeArgs& a, const NativeExpertLayout& L, int sp, int tid)`
- `pk_moe_kernel`:132-243 — `template<int TG, int TD> __global__ void __launch_bounds__(256, 2) pk_moe_kernel(PkMoeArgs a, NativeExpertLayout L, float* __restrict__ gate, float* _` [HIP/CUDA-branch]
- `pk_moe_blocks`:245-260 — `template<int TG, int TD> int pk_moe_blocks()` [discarded-last-error?]
- `pk_moe_ok`:269-277 — `bool pk_moe_ok(const NativeExpertLayout& L)`
- `pk_moe_experts`:281-310 — `void pk_moe_experts(const NativeExpertLayout& L, const PkMoeArgs& a, void* scratch, void* stream)` [exit/abort-on-error]
- `pk_moe_shared_done`:312-315 — `void pk_moe_shared_done(unsigned int* sync, void* stream)` [launch]

### `src/models/qwen4exp/kernels/ple.cu` — 9 functions, 223 lines

- `overlap`:38-42 — `bool overlap(const void* a, size_t a_bytes, const void* b, size_t b_bytes)`
- `history_advance_kernel`:44-50 — `__global__ void history_advance_kernel(float* __restrict__ history, const float* __restrict__ normalized, int hc_dim)`
- `ck`:52-57 — `void ck(cudaError_t e, const char* what)` [exit/abort-on-error]
- `ple_history_advance`:61-69 — `void ple_history_advance(float* hist, const float* normalized, void* stream)` [launch]
- `ple_block_available`:71-74 — `bool ple_block_available()`
- `ple_block_scratch_bytes`:76-82 — `uint64_t ple_block_scratch_bytes()`
- `ple_block`:84-184 — `void ple_block(const float* emb, const float* hidden, const float* hist_rows, const PleWeights& w, PleOut& out, void* scratch, void* stream)` [exit/abort-on-error]
- `ple_block_projected`:186-201 — `void ple_block_projected(const float* projected_key, const float* projected_value, const float* hidden, const float* hist_rows, const PleWeights& w, P`
- `ple_key_rows`:203-221 — `void ple_key_rows(const float* emb, int T, const PleWeights& w, float* key, void* q8_1, void* stream)`

### `src/models/qwen4exp/kernels/ple_dev.cu` — 4 functions, 165 lines

- `exl3_bytesum_dev`:16-19 — `__device__ __forceinline__ int exl3_bytesum_dev(uint32_t state)`
- `ple_dev_gather_kernel`:22-92 — `__global__ void __launch_bounds__(PLE_HEAD_DIM) ple_dev_gather_kernel(PleDev d, const int32_t* __restrict__ tokens, const int32_t* __restrict__ prev2,`
- `ple_dev_get`:101-156 — `const PleDev* ple_dev_get(const PleTable& table, const PleConsts& consts, std::string& why)` [discarded-last-error?]
- `ple_dev_gather`:158-163 — `void ple_dev_gather(const PleDev& d, const int32_t* tokens, const int32_t* prev2, int T, float* out, void* stream)` [discarded-last-error?,launch]

### `src/models/qwen4exp/kernels/q5k_head.cu` — 26 functions, 580 lines

- Trivial/grouped: `xslot`:93, `q5k_head_top1_scratch_bytes`:397, `q5k_proxy_bytes`:541, `q5k_proxy_supported`:543, `q5k_proxy_scratch_bytes`:545 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `warp_sum`:41-45 — `__device__ __forceinline__ float warp_sum(float x)`
- `q5_load`:54-88 — `__device__ __forceinline__ W5 q5_load(const Q5KBlock* __restrict__ bq5, int iqs)`
- `q5_apply`:98-112 — `__device__ __forceinline__ float q5_apply(const W5& r, const XCol& x, int kby, int iqs)`
- `q5k_row_dev`:116-147 — `template <int NC, int BPR> __device__ __forceinline__ void q5k_row_dev(const Q5KBlock* __restrict__ w, const XCol* xc, float* __restrict__ y, int n_ou`
- `init`:156-160 — `__device__ __forceinline__ void init()`
- `take`:161-176 — `__device__ __forceinline__ void take(float l, int row)`
- `merge`:177-193 — `__device__ __forceinline__ void merge(const Top& o)`
- `q5k_head_kernel`:243-270 — `template <int NC, int BPR> __global__ void __launch_bounds__(WPB * WARP) q5k_head_kernel(const Q5KBlock* __restrict__ w, const Q81Block* __restrict__ `
- `q5k_head_top1_kernel`:276-358 — `__global__ void __launch_bounds__(WPB * WARP) q5k_head_top1_kernel(const Q5KBlock* __restrict__ w, const Q81Block* __restrict__ x, float* __restrict__` [HIP/CUDA-branch]
- `launch_bpr`:360-383 — `template <int NC, int BPR> void launch_bpr(const void* w, const void* x, float* y, int n_in, int n_out, cudaStream_t s)` [launch]
- `launch_nc`:384-388 — `template <int NC> void launch_nc(const void* w, const void* x, float* y, int n_in, int n_out, cudaStream_t s)`
- `q5k_head_supported`:392-395 — `bool q5k_head_supported(int n_in, int ncols)`
- `q5k_head_top1`:399-426 — `bool q5k_head_top1(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, const int32_t* map, int* out_id, float* out_prob, void* scr` [exit/abort-on-error,discarded-last-error?]
- `mask_unmapped_kernel`:429-432 — `__global__ void mask_unmapped_kernel(float* __restrict__ y, const int32_t* __restrict__ map, int n)`
- `q5k_head_mask_unmapped`:435-438 — `void q5k_head_mask_unmapped(float* y, const int32_t* map, int n, void* stream)` [launch]
- `q5k_head_mmvq`:440-461 — `void q5k_head_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream)` [exit/abort-on-error,discarded-last-error?]
- `proxy_score_kernel`:470-476 — `__global__ void __launch_bounds__(128) proxy_score_kernel(const uint4* __restrict__ wq, const uint32_t* __restrict__ sc, const px::X81* __restrict__ x`
- `q5k_proxy_pack_kernel`:479-502 — `__global__ void q5k_proxy_pack_kernel(const uint8_t* __restrict__ q5, int64_t row0, int64_t n, uint4* __restrict__ wq, uint16_t* __restrict__ sc)`
- `q5k_proxy_final_kernel`:505-537 — `__global__ void __launch_bounds__(512) q5k_proxy_final_kernel(const Q5KBlock* __restrict__ w, const Q81Block* __restrict__ x, int n_tiles, const int32`
- `q5k_proxy_pack`:547-557 — `void q5k_proxy_pack(const void* q5k_rows, int64_t row0, int64_t n, void* proxy, int64_t n_cap, void* stream)` [exit/abort-on-error,launch]
- `q5k_proxy_top1`:559-578 — `bool q5k_proxy_top1(const void* proxy, const void* q5k_rows, const void* x_q8_1, int n_rows, int64_t n_cap, const int32_t* map, int* out_id, float* ou` [exit/abort-on-error,discarded-last-error?]

### `src/models/qwen4exp/kernels/q6k_head.cu` — 20 functions, 465 lines

- Trivial/grouped: `q6k_head_supported`:373, `q6k_head_top1_scratch_bytes`:375 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `warp_sum`:41-45 — `__device__ __forceinline__ float warp_sum(float x)`
- `load_b2`:48-51 — `__device__ __forceinline__ int load_b2(const void* ptr, int i32)`
- `q6_load`:59-68 — `__device__ __forceinline__ W6 q6_load(const Q6KBlock* __restrict__ b, int iqs)`
- `q6_apply`:70-83 — `__device__ __forceinline__ float q6_apply(const W6& r, const int2* __restrict__ x, int kby, int iqs)`
- `init`:90-94 — `__device__ __forceinline__ void init()`
- `take`:95-110 — `__device__ __forceinline__ void take(float l, int row)`
- `merge`:111-127 — `__device__ __forceinline__ void merge(const Top& o)`
- `q6k_head_kernel`:180-198 — `template <int NC> __global__ void __launch_bounds__(WPB * WARP) q6k_head_kernel(const Q6KBlock* __restrict__ w, const Q81Block* __restrict__ x, float*`
- `q6k_head_top1_kernel`:202-265 — `__global__ void __launch_bounds__(WPB * WARP) q6k_head_top1_kernel(const Q6KBlock* __restrict__ w, const Q81Block* __restrict__ x, float* __restrict__`
- `launch_nc`:267-289 — `template <int NC> void launch_nc(const void* w, const void* x, float* y, int n_out, cudaStream_t s)` [launch]
- `proxy_score_kernel`:296-302 — `__global__ void __launch_bounds__(128) proxy_score_kernel(const uint4* __restrict__ wq, const uint32_t* __restrict__ sc, const px::X81* __restrict__ x`
- `q6k_row_one`:305-315 — `__device__ __forceinline__ float q6k_row_one(const Q6KBlock* __restrict__ w, const int2* __restrict__ x, int lane)`
- `q6k_proxy_pack_kernel`:319-337 — `__global__ void q6k_proxy_pack_kernel(const Q6KBlock* __restrict__ q6, int64_t row0, int64_t n, uint4* __restrict__ wq, uint16_t* __restrict__ sc, con`
- `q6k_proxy_final_kernel`:341-369 — `__global__ void __launch_bounds__(512) q6k_proxy_final_kernel(const Q6KBlock* __restrict__ w, const Q81Block* __restrict__ x, int n_tiles, const int32`
- `q6k_head_top1`:377-405 — `bool q6k_head_top1(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, const int32_t* map, int* out_id, float* out_prob, void* scr` [exit/abort-on-error,discarded-last-error?,launch]
- `q6k_head_mmvq`:407-428 — `void q6k_head_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream)` [exit/abort-on-error,discarded-last-error?]
- `q6k_proxy_pack`:430-441 — `void q6k_proxy_pack(const void* q6k_rows, int64_t row0, int64_t n, void* proxy, int64_t n_cap, void* stream, const int32_t* rows)` [exit/abort-on-error,launch]
- `q6k_proxy_top1`:443-463 — `bool q6k_proxy_top1(const void* proxy, const void* q6k_rows, const void* x_q8_1, int n_rows, int64_t n_cap, const int32_t* map, int* out_id, float* ou` [exit/abort-on-error,discarded-last-error?]

### `src/models/qwen4exp/kernels/q80_proxy.cu` — 15 functions, 244 lines

- `warp_sum`:31-35 — `__device__ __forceinline__ float warp_sum(float x)`
- `proxy_score_kernel`:42-48 — `__global__ void __launch_bounds__(128) proxy_score_kernel(const uint4* __restrict__ wq, const uint32_t* __restrict__ sc, const px::X81* __restrict__ x`
- `q80_proxy_pack_kernel`:51-66 — `__global__ void q80_proxy_pack_kernel(const uint8_t* __restrict__ q8, int64_t row0, int64_t n, uint4* __restrict__ wq, uint16_t* __restrict__ sc, cons`
- `q80_kb`:75-78 — `__device__ __forceinline__ int q80_kb(int lane, int c)`
- `q80_row_load`:79-82 — `__device__ __forceinline__ void q80_row_load(const uint8_t* __restrict__ w, int lane, q80p::Quarter (&r)[kNch])`
- `q80_row_dot`:84-102 — `__device__ __forceinline__ float q80_row_dot(const q80p::Quarter (&r)[kNch], const int4* __restrict__ xe, int lane)`
- `load_xe`:105-112 — `__device__ __forceinline__ void load_xe(const Q81Block* __restrict__ x, int4* __restrict__ xe)`
- `q80_proxy_final_kernel`:116-143 — `__global__ void __launch_bounds__(512) q80_proxy_final_kernel(const uint8_t* __restrict__ w, const Q81Block* __restrict__ x, int n_tiles, const int32_`
- `q80_rows_kernel`:149-164 — `__global__ void __launch_bounds__(kRowWarps * WARP) q80_rows_kernel(const uint8_t* __restrict__ w, const int32_t* __restrict__ rows, const Q81Block* _`
- `check`:166-172 — `void check(const char* what)` [exit/abort-on-error]
- `q80_proxy_pack`:176-183 — `void q80_proxy_pack(const void* q80_rows, int64_t row0, int64_t n, void* proxy, int64_t n_cap, void* stream, const int32_t* rows)` [launch]
- `q80_proxy_top1`:185-201 — `bool q80_proxy_top1(const void* proxy, const void* q80_rows, const void* x_q8_1, int n_rows, int64_t n_cap, const int32_t* map, int* out_id, float* ou`
- `q80_mmvq_rows`:203-212 — `void q80_mmvq_rows(const void* weights, const int32_t* rows, const void* x_q8_1, float* y, int n_in, int n_out, void* stream)` [exit/abort-on-error]
- `q80_to_q40_kernel`:215-235 — `__global__ void q80_to_q40_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, long long n_blocks)`
- `q80_to_q40`:238-242 — `void q80_to_q40(const void* q80, void* q40, int64_t n_blocks, void* stream)` [launch]

### `src/models/qwen4exp/kernels/q80_vhead.cu` — 43 functions, 1096 lines

- Trivial/grouped: `list_bytes`:74, `input_k_offset`:737, `q80p_supported`:959, `q80p_vhead_scratch_bytes`:991, `q80p_vhead_list_bytes`:1003, `q80p_vhead_link_bytes`:1004, `q80p_vhead_input_bytes`:1005 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `dm_now_ns`:62-70 — `__device__ __forceinline__ unsigned long long dm_now_ns()` [HIP/CUDA-branch]
- `sum_scatter`:78-94 — `template <int M> __device__ __forceinline__ float sum_scatter(float (&v)[M], int lane)`
- `q80p_pack_kernel`:99-136 — `template <int NB> __global__ void __launch_bounds__(NB) q80p_pack_kernel(uint8_t* __restrict__ w)`
- `q80p_unpack_kernel`:138-151 — `template <int NB> __global__ void __launch_bounds__(NB) q80p_unpack_kernel(uint8_t* __restrict__ w)`
- `load_xe`:153-161 — `template <int NB> __device__ __forceinline__ void load_xe(const Q81Block* __restrict__ x, int ncols, int4* __restrict__ xe)`
- `q80p_rows_kernel`:166-227 — `template <int NB, int NC> __global__ void __launch_bounds__(WPB * WARP) q80p_rows_kernel(const uint8_t* __restrict__ w, const Q81Block* __restrict__ x`
- `mma_s8`:247-257 — `__device__ __forceinline__ void mma_s8(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)` [HIP/CUDA-branch]
- `q80p_wide_kernel`:260-348 — `template <int NB> __global__ void __launch_bounds__(kWideWarps * WARP) q80p_wide_kernel(const uint8_t* __restrict__ w, const Q81Block* x, float* __res`
- `q80p_wide_wmma_gfx11_kernel`:354-446 — `template <int NB> __global__ void __launch_bounds__(kWideWarps * WARP) q80p_wide_wmma_gfx11_kernel(const uint8_t* __restrict__ w, const Q81Block* x, f`
- `launch_wide_gfx11`:448-471 — `template <int NB> void launch_wide_gfx11(const void* w, const void* x, float* y, int n_out, int ncols, cudaStream_t s)`
- `launch_wide`:474-508 — `template <int NB> void launch_wide(const void* w, const void* x, float* y, int n_out, int ncols, cudaStream_t s)` [HIP/CUDA-branch]
- `screen_load`:520-531 — `template <int NB> __device__ __forceinline__ void screen_load(const uint8_t* __restrict__ row, int lane, ScreenRow<NB>& r)`
- `emit_screen_max`:534-548 — `template <int NC> __device__ __forceinline__ void emit_screen_max(float (&lmax)[NC], const int* bad, int lane, VScratch* vs)`
- `q80p_screen_kernel`:558-732 — `template <int NB, int NC> __global__ void __launch_bounds__(WPB * WARP) q80p_screen_kernel(const uint8_t* __restrict__ w, const Q81Block* __restrict__`
- `q80p_post_kernel`:742-753 — `__global__ void __launch_bounds__(256) q80p_post_kernel(const uint4* __restrict__ x, int n16, const int* __restrict__ k, uint4* in, int ko, unsigned* `
- `q80p_fetch_kernel`:757-783 — `__global__ void __launch_bounds__(256) q80p_fetch_kernel(const uint4* in, int n16, int ko, const unsigned* link, uint4* __restrict__ x, int* __restric`
- `q80p_list_kernel`:787-828 — `template <int NC> __global__ void __launch_bounds__(256) q80p_list_kernel(const float* __restrict__ y, int n_out, const int* __restrict__ k, VScratch*`
- `q80p_merge_kernel`:833-869 — `__global__ void __launch_bounds__(256) q80p_merge_kernel(float* __restrict__ y, int n_out, int first, int ncols, int list_rows, const int* __restrict_`
- `grids`:875-895 — `template <int NB, int NC> void grids(int& screen, int& rows)`
- `launch`:897-910 — `template <int NB, int NC> void launch(const void* w, const void* x, float* y, int n_out, int n_scr, const int* k, VScratch* vs, cudaStream_t s, unsign`
- `launch_list`:912-918 — `template <int NC> void launch_list(const float* y, int n_out, const int* k, VScratch* vs, unsigned* list, unsigned* link, cudaStream_t s)` [launch]
- `check`:920-926 — `void check(const char* what)` [exit/abort-on-error]
- `launch_cols`:928-941 — `template <int NB> void launch_cols(const void* w, const void* x, float* y, int n_out, int n_scr, int ncols, const int* k, VScratch* vs, cudaStream_t s`
- `dispatch`:943-955 — `void dispatch(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, const int* k, void* scratch, void* stream, const char* who, int ` [exit/abort-on-error]
- `q80p_pack`:961-966 — `void q80p_pack(void* rows, int n_in, int64_t n, void* stream)` [launch]
- `q80p_unpack`:968-973 — `void q80p_unpack(void* rows, int n_in, int64_t n, void* stream)` [launch]
- `q80p_mmvq`:975-989 — `void q80p_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream)` [exit/abort-on-error]
- `q80p_vhead`:993-1001 — `void q80p_vhead(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, const int* k, void* scratch, void* stream, int n_sc` [exit/abort-on-error]
- `q80p_vhead_post`:1007-1016 — `void q80p_vhead_post(const void* x_q8_1, int n_in, int ncols, const int* k, void* input, void* link, void* stream)` [exit/abort-on-error,launch]
- `q80p_vhead_fetch`:1018-1029 — `void q80p_vhead_fetch(const void* input, const void* link, void* x_q8_1, int* k, int n_in, int ncols, void* scratch, void* stream)` [exit/abort-on-error,launch]
- `prepare_cols`:1031-1039 — `template <int NB, int NC> static void prepare_cols()`
- `prepare_width`:1041-1045 — `template <int NB> static void prepare_width()`
- `q80p_vhead_prepare`:1047-1055 — `void q80p_vhead_prepare()`
- `q80p_vhead_link_failed`:1057-1060 — `bool q80p_vhead_link_failed(const void* link)`
- `q80p_vhead_list`:1062-1082 — `void q80p_vhead_list(const float* y, int n_out, int ncols, const int* k, void* scratch, void* list, void* link, void* stream)` [exit/abort-on-error]
- `q80p_vhead_merge`:1084-1094 — `void q80p_vhead_merge(float* y, int n_out, int first, int ncols, int list_rows, const int* k, const void* list, void* link, void* stream)` [exit/abort-on-error,launch]

### `src/models/qwen4exp/kernels/qsa.cu` — 33 functions, 803 lines

- Trivial/grouped: `h2f`:120, `grid_for`:526 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `fail`:66-69 — `void fail(const char* what)` [exit/abort-on-error]
- `check_launch`:71-77 — `void check_launch(const char* what)` [exit/abort-on-error]
- `check_sync`:82-88 — `void check_sync(const char* what)` [exit/abort-on-error]
- `validate`:92-118 — `void validate(const QsaShapes& s, const char* who)` [exit/abort-on-error]
- `kv_append_kernel`:124-146 — `__global__ void kv_append_kernel(uint16_t* __restrict__ k_pool, uint16_t* __restrict__ v_pool, const int32_t* __restrict__ table, const int32_t* __res`
- `indexer_key_append_kernel`:158-246 — `__global__ void indexer_key_append_kernel(const float* __restrict__ raw, const int32_t* __restrict__ pos_dev, int pos_base, const float* __restrict__ `
- `qsa_index_kernel`:252-292 — `__global__ void qsa_index_kernel(const float* __restrict__ pooled, const float* __restrict__ q_idx, const float* __restrict__ bias, int idx_n_head, in`
- `order_key`:300-306 — `__device__ __forceinline__ uint32_t order_key(float s)`
- `topk_kernel`:310-405 — `__global__ void topk_kernel(const float* __restrict__ scores, const int32_t* __restrict__ step, int* __restrict__ out_ids)`
- `kv_gather_kernel`:409-427 — `__global__ void kv_gather_kernel(const uint16_t* __restrict__ k_pool, const uint16_t* __restrict__ v_pool, const int32_t* __restrict__ table, const in`
- `warp_max`:431-434 — `__device__ __forceinline__ float warp_max(float v)`
- `warp_sum`:436-439 — `__device__ __forceinline__ float warp_sum(float v)`
- `qsa_attend_kernel`:442-512 — `__global__ void qsa_attend_kernel(const float* __restrict__ q, const uint16_t* __restrict__ k_scratch, const uint16_t* __restrict__ v_scratch, const i`
- `qsa_gate_apply_kernel`:516-524 — `__global__ void qsa_gate_apply_kernel(const float* __restrict__ attn, const float* __restrict__ q_full, int n_head, int head_dim, uint16_t* __restrict`
- `step_scratch`:542-551 — `int32_t* step_scratch()` [exit/abort-on-error]
- `step_upload_raw`:553-559 — `void step_upload_raw(const int32_t* h_step)` [exit/abort-on-error]
- `step_upload`:563-576 — `const int32_t* step_upload(int64_t pos, int64_t n_kv_hint, const QsaShapes& s)` [exit/abort-on-error]
- `step_upload_width`:581-588 — `const int32_t* step_upload_width(int64_t width, const QsaShapes& s)`
- `kv_append_step`:598-609 — `void kv_append_step(uint16_t* k_pool, uint16_t* v_pool, const int32_t* page_table, const int32_t* step, const float* kcur, const float* vcur, const Qs` [launch]
- `qsa_index_step`:611-623 — `void qsa_index_step(const float* pooled, const float* q_idx, const float* bias, const QsaShapes& s, const int32_t* step, int64_t max_blocks, float* ce` [launch]
- `topk_512_step`:625-642 — `void topk_512_step(const float* cell_scores, const QsaShapes& s, int64_t cap, const int32_t* step, int32_t* ids, void* stream)` [exit/abort-on-error,launch]
- `kv_gather_step`:644-658 — `void kv_gather_step(const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* page_table, const int32_t* ids, const int32_t* step, int64_t max_id` [launch]
- `qsa_attend_step`:660-697 — `void qsa_attend_step(const float* q, const uint16_t* k_scratch, const uint16_t* v_scratch, const int32_t* step, int64_t max_ids, const QsaShapes& s, f` [exit/abort-on-error,launch]
- `qsa_step_fill`:701-716 — `void qsa_step_fill(int32_t* host_step, int64_t pos, const QsaShapes& s)`
- `kv_append`:718-722 — `void kv_append(uint16_t* k_pool, uint16_t* v_pool, const int32_t* page_table, int64_t pos, const float* kcur, const float* vcur, const QsaShapes& s, v`
- `indexer_key_append`:724-742 — `void indexer_key_append(const float* raw, const int32_t* pos_dev, int32_t pos_base, const float* w_k_norm, float eps, const QsaIndexerBuffers& b, cons` [launch]
- `qsa_index`:744-758 — `void qsa_index(const float* pooled, int64_t n_bid, const float* q_idx, const float* bias, const QsaShapes& s, int64_t n_kv, float* cell_scores, void* ` [exit/abort-on-error]
- `topk_512`:760-770 — `void topk_512(const float* cell_scores, int64_t n_kv, const QsaShapes& s, int64_t cap, int32_t* ids, void* stream)` [exit/abort-on-error]
- `kv_gather`:772-778 — `void kv_gather(const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* page_table, const int32_t* ids, int64_t n_ids, const QsaShapes& s, uint1`
- `qsa_attend`:780-792 — `void qsa_attend(const float* q, const uint16_t* k_scratch, const uint16_t* v_scratch, int64_t n_ids, const QsaShapes& s, float* attn, float* weights, `
- `qsa_gate_apply`:794-801 — `void qsa_gate_apply(const float* attn, const float* q_full, const QsaShapes& s, uint16_t* out, void* stream)` [launch]

### `src/models/qwen4exp/kernels/qsa_dec_attn.cu` — 3 functions, 79 lines

- `qsa_dec_attn_supported`:57-63 — `bool qsa_dec_attn_supported(const QsaAttnPools& pools, const QsaShapes& s)`
- `qsa_dec_attn`:64-70 — `void qsa_dec_attn(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s, float* scratch`
- `qsa_dec_attn_seg`:71-77 — `void qsa_dec_attn_seg(const float* q, const QsaSegTable& t, int mode, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s, float`

### `src/models/qwen4exp/kernels/qsa_dec_attn_body.inc` — 37 functions, 1551 lines

- Trivial/grouped: `head_of_lane`:66, `cp_async_commit`:537, `cp_async_wait`:538, `cp_async_commit`:540, `cp_async_wait`:541, `v_spans`:832, `a16`:1315 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `draft_tpc`:15-18 — `__device__ __forceinline__ int draft_tpc(int n_ids)`
- `max_draft_chunks`:19-27 — `int max_draft_chunks(int64_t cap)`
- `warp_sum`:29-33 — `__device__ __forceinline__ float warp_sum(float v)`
- `warp_max`:34-38 — `__device__ __forceinline__ float warp_max(float v)`
- `reduce12`:43-65 — `__device__ __forceinline__ float reduce12(const float (&part)[16], int lane)`
- `cp_async16`:70-77 — `__device__ __forceinline__ void cp_async16(void* smem, const void* gmem)` [HIP/CUDA-branch]
- `cp_async8`:78-85 — `__device__ __forceinline__ void cp_async8(void* smem, const void* gmem)` [HIP/CUDA-branch]
- `cp_async_wait_all`:86-90 — `__device__ __forceinline__ void cp_async_wait_all()` [HIP/CUDA-branch]
- `k8_from`:131-170 — `template <int KV_MODE> __device__ __forceinline__ void k8_from(const ChunkSmem<KV_MODE>& sm, int c, int d0, float* out)`
- `attn_chunk_dev`:173-389 — `template <int KV_MODE, bool SEG> __device__ __forceinline__ void attn_chunk_dev(const AttnArgs& a, int chunk, int kvh, int qi, ChunkSmem<KV_MODE>& sm)`
- `gate_fast`:392-406 — `__device__ __forceinline__ float gate_fast(float x, float raw)` [HIP/CUDA-branch]
- `attn_merge_dev`:410-497 — `__device__ __forceinline__ void attn_merge_dev(const AttnArgs& a, int h, int qi, float* s_w, float* s_l, float* s_red)`
- `pack_h2`:523-526 — `__device__ __forceinline__ uint32_t pack_h2(float a, float b)`
- `mma_16816`:527-535 — `__device__ __forceinline__ void mma_16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1)` [HIP/CUDA-branch]
- `draft_attn_chunk`:544-734 — `__global__ void __launch_bounds__(DTHREADS) draft_attn_chunk(AttnArgs a)` [HIP/CUDA-branch]
- `draft_merge`:739-802 — `__global__ void __launch_bounds__(THREADS) draft_merge(AttnArgs a)`
- `attn_merge_v2`:814-819 — `__global__ void __launch_bounds__(THREADS) attn_merge_v2(AttnArgs a)`
- `nv4_expand_block`:842-870 — `__device__ __forceinline__ void nv4_expand_block(const unsigned char* row, int b, __half* out)`
- `v_wait`:890-901 — `__device__ __forceinline__ void v_wait(int pending)`
- `ldsm_x4`:903-911 — `__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p)` [HIP/CUDA-branch]
- `ldsm_x4_t`:912-920 — `__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], const void* p)` [HIP/CUDA-branch]
- `v_ex2`:921-929 — `__device__ __forceinline__ float v_ex2(float x)` [HIP/CUDA-branch]
- `v_expand8`:932-945 — `__device__ __forceinline__ uint4 v_expand8(uint2 packed, __half scale)`
- `verify_attn_merge`:1240-1312 — `__global__ void __launch_bounds__(THREADS) verify_attn_merge(AttnArgs a)`
- `kv_mode_of`:1316-1324 — `int kv_mode_of(const QsaAttnPools& p)`
- `opt_in`:1326-1338 — `template <int MODE> void opt_in(void (*kernel)(AttnArgs), size_t bytes)` [HIP/CUDA-branch]
- `opt_in_merge`:1339-1355 — `template <int KIND> void opt_in_merge(void (*kernel)(AttnArgs), size_t bytes)` [HIP/CUDA-branch]
- `qsa_dec_attn_supported`:1387-1390 — `bool qsa_dec_attn_supported(const QsaAttnPools& pools, const QsaShapes& s)`
- `qsa_dec_attn`:1392-1478 — `void qsa_dec_attn(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s, float* scratch` [exit/abort-on-error,HIP/CUDA-branch]
- `qsa_dec_attn_seg`:1480-1549 — `void qsa_dec_attn_seg(const float* q, const QsaSegTable& t, int mode, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s, float` [exit/abort-on-error,discarded-last-error?]

### `src/models/qwen4exp/kernels/qsa_dec_fused.cu` — 4 functions, 82 lines

- `qsa_dec_fused_supported`:53-59 — `bool qsa_dec_fused_supported(const QsaShapes& s)`
- `qsa_dec_kv_post`:60-66 — `void qsa_dec_kv_post(const QsaDecKvPost& a, int n, const QsaShapes& s, const RopeScaling& scaling, void* stream)`
- `qsa_dec_kv_post_seg`:67-73 — `void qsa_dec_kv_post_seg(const QsaDecKvPost& a, const QsaSegTable& t, int n, const QsaShapes& s, const RopeScaling& scaling, bool int8, void* stream)`
- `qsa_dec_q_post`:74-80 — `void qsa_dec_q_post(const QsaDecQPost& a, int n, const QsaShapes& s, const RopeScaling& scaling, void* stream)`

### `src/models/qwen4exp/kernels/qsa_dec_fused_body.inc` — 25 functions, 495 lines

- Trivial/grouped: `abs_ieee`:15, `max_ieee`:16, `div_ieee`:17, `abs_ieee`:19, `max_ieee`:20, `div_ieee`:21 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `warp_sum`:8-12 — `__device__ __forceinline__ float warp_sum(float value)`
- `norm_scale256`:25-36 — `__device__ __forceinline__ float norm_scale256(float x, int d, int n_cols, float epsilon, float* sums)`
- `rope_row`:45-65 — `template <bool TAB> __device__ __forceinline__ void rope_row(float* row, int pos, int d, const RopeArgs& ra)`
- `append_q8_row`:70-99 — `__device__ __forceinline__ void append_q8_row(float x, int d, long long pos, int h, int n_kv_heads, int page_size, const int32_t* table, int8_t* codes`
- `indexer_append_row`:104-165 — `template <bool TAB> __device__ __forceinline__ void indexer_append_row(const float* raw, int pos, const float* gamma, float epsilon, float* tail, floa`
- `fwht_row`:169-203 — `template <int N> __device__ __forceinline__ void fwht_row(float (&value)[N], float* scratch, int d)`
- `append_q4_row`:208-253 — `__device__ __forceinline__ void append_q4_row(float x, int d, long long pos, int h, int n_kv_heads, int page_size, const int32_t* table, uint8_t* pool`
- `kv_post_dev`:256-332 — `template <bool TAB, bool KV8> __device__ __forceinline__ void kv_post_dev(const QsaDecKvPost& a, int n, int n_kv, int page_size, const RopeArgs& ra, i`
- `q_post_dev`:335-361 — `template <bool TAB> __device__ __forceinline__ void q_post_dev(const QsaDecQPost& a, int n, int n_head, int idx_heads, const RopeArgs& ra, int b)`
- `kv_post_kernel`:363-366 — `template <bool TAB, bool KV8> __global__ void __launch_bounds__(THREADS) kv_post_kernel(QsaDecKvPost a, int n, int n_kv, int page_size, RopeArgs ra)`
- `take_slot`:368-375 — `__device__ __forceinline__ void take_slot(QsaDecKvPost& a, const QsaSegSlot& sl)`
- `kv_post_seg_kernel`:379-400 — `template <bool TAB, bool KV8> __global__ void __launch_bounds__(THREADS) kv_post_seg_kernel(QsaDecKvPost a, QsaSegTable t, int n, int n_kv, int page_s`
- `q_post_kernel`:402-405 — `template <bool TAB> __global__ void __launch_bounds__(THREADS) q_post_kernel(QsaDecQPost a, int n, int n_head, int idx_heads, RopeArgs ra)`
- `rope_args`:407-416 — `RopeArgs rope_args(const RopeScaling& scaling)`
- `check`:417-423 — `void check(const char* what)` [exit/abort-on-error]
- `qsa_dec_fused_supported`:427-430 — `bool qsa_dec_fused_supported(const QsaShapes& s)`
- `qsa_dec_kv_post`:432-452 — `void qsa_dec_kv_post(const QsaDecKvPost& a, int n, const QsaShapes& s, const RopeScaling& scaling, void* stream)` [exit/abort-on-error,launch]
- `qsa_dec_kv_post_seg`:454-477 — `void qsa_dec_kv_post_seg(const QsaDecKvPost& a, const QsaSegTable& t, int n, const QsaShapes& s, const RopeScaling& scaling, bool int8, void* stream)` [exit/abort-on-error,launch]
- `qsa_dec_q_post`:479-493 — `void qsa_dec_q_post(const QsaDecQPost& a, int n, const QsaShapes& s, const RopeScaling& scaling, void* stream)` [exit/abort-on-error,launch]

### `src/models/qwen4exp/kernels/qsa_decode_attn.cu` — 4 functions, 77 lines

- `qsa_decode_attn_batch`:48-54 — `void qsa_decode_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s, float`
- `qsa_decode_attn_seg_k8v5`:55-61 — `void qsa_decode_attn_seg_k8v5(const float* q, const QsaSegTable& t, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s, float* `
- `qsa_decode_attn_scratch_floats`:62-68 — `uint64_t qsa_decode_attn_scratch_floats(int64_t cap, const QsaShapes& s)`
- `qsa_decode_attn_step`:69-75 — `void qsa_decode_attn_step(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step, int64_t cap, const QsaShapes& s, float* `

### `src/models/qwen4exp/kernels/qsa_decode_attn_body.inc` — 14 functions, 424 lines

- `warp_sum`:12-16 — `__device__ __forceinline__ float warp_sum(float v)`
- `warp_max`:17-21 — `__device__ __forceinline__ float warp_max(float v)`
- `load8_f16`:25-35 — `__device__ __forceinline__ void load8_f16(const QsaAttnPools& p, bool value, long long row, int d0, float* out)`
- `load8_q8`:36-44 — `__device__ __forceinline__ void load8_q8(const QsaAttnPools& p, bool value, long long row, int d0, float* out)`
- `load8_q4`:45-60 — `__device__ __forceinline__ void load8_q4(const QsaAttnPools& p, bool value, long long row, int d0, float* out)`
- `load8_fp4`:61-76 — `__device__ __forceinline__ void load8_fp4(const QsaAttnPools& p, bool value, long long row, int d0, float* out)`
- `load8_q80`:77-84 — `__device__ __forceinline__ void load8_q80(const QsaAttnPools& p, long long row, int d0, float* out)`
- `load8_q51`:85-100 — `__device__ __forceinline__ void load8_q51(const QsaAttnPools& p, long long row, int d0, float* out)`
- `load8`:101-116 — `template <int KV_MODE> __device__ __forceinline__ void load8(const QsaAttnPools& p, bool value, long long row, int d0, float* out)`
- `attn_merge_kernel`:249-286 — `__global__ void __launch_bounds__(HD) attn_merge_kernel(const float* __restrict__ part_acc, const float* __restrict__ part_m, const float* __restrict_`
- `qsa_decode_attn_batch`:292-338 — `void qsa_decode_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s, float` [exit/abort-on-error,discarded-last-error?,launch]
- `qsa_decode_attn_seg_k8v5`:340-365 — `void qsa_decode_attn_seg_k8v5(const float* q, const QsaSegTable& t, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s, float* ` [exit/abort-on-error,discarded-last-error?,launch]
- `qsa_decode_attn_scratch_floats`:367-372 — `uint64_t qsa_decode_attn_scratch_floats(int64_t cap, const QsaShapes& s)`
- `qsa_decode_attn_step`:374-422 — `void qsa_decode_attn_step(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step, int64_t cap, const QsaShapes& s, float* ` [exit/abort-on-error,discarded-last-error?,launch]

### `src/models/qwen4exp/kernels/qsa_mid.cu` — 7 functions, 227 lines

- `qproj_half_block`:20-132 — `template<int TYPE> __device__ __forceinline__ void qproj_half_block(int blk, int nblk, int half, bool early, uint8_t* smem, const uint8_t* __restrict_`
- `qproj_half_kernel`:135-144 — `template<int TYPE> __global__ void __launch_bounds__(256) qproj_half_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ x, float* __res`
- `sb_of`:146-159 — `int sb_of(int type)`
- `sms_now`:161-166 — `int sms_now()`
- `launch_half`:168-186 — `template<int TYPE> void launch_half(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, int half, int blocks, cudaStream_t s)`
- `qsa_qproj_half_supported`:190-198 — `bool qsa_qproj_half_supported(int type, const void* w, int n_in, int n_out)`
- `qsa_qproj_half`:200-225 — `void qsa_qproj_half(int type, const void* w, const void* x, float* y, int n_in, int n_out, int ncols, int half, int blocks, void* stream)` [exit/abort-on-error,discarded-last-error?]

### `src/models/qwen4exp/kernels/qsa_prompt_attn.cu` — 2 functions, 69 lines

- `qsa_prompt_attn_batch`:52-58 — `bool qsa_prompt_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s, float`
- `qsa_prompt_attn_gated`:59-67 — `bool qsa_prompt_attn_gated(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s, const`

### `src/models/qwen4exp/kernels/qsa_prompt_attn_body.inc` — 38 functions, 1564 lines

- Trivial/grouped: `q4_win_code`:68, `swz16`:568, `smem_addr`:572, `ldsm_x4`:573, `ldsm_x2`:576, `ldsm_x4_t`:579, `cp_async_commit`:592, `cp_async_wait1`:593, `cp_async_wait0`:594, `smem_addr`:596, `ldsm_x2`:604, `cp_async_commit`:621, `cp_async_wait1`:624, `cp_async_wait0`:627, `gate_out`:715 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `mma16816`:16-25 — `__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b)` [HIP/CUDA-branch]
- `mma161616`:27-38 — `__device__ __forceinline__ void mma161616(float* c0, float* c1, const uint32_t* a, const uint32_t* b0, const uint32_t* b1)` [HIP/CUDA-branch]
- `i8x2_to_h2`:41-47 — `__device__ __forceinline__ uint32_t i8x2_to_h2(uint32_t x)`
- `pack_h2`:49-52 — `__device__ __forceinline__ uint32_t pack_h2(float lo_k, float hi_k)`
- `q4_win32`:61-64 — `template <int I> __device__ __forceinline__ uint32_t q4_win32(const uint4 (&w)[5])`
- `q4_prefetch`:77-94 — `__device__ __forceinline__ void q4_prefetch(uint4 (&w)[5], const QsaAttnPools& p, const int32_t* ids, int c0, int n, int c, int kv, int half, int kvh,`
- `q4_block_win`:100-123 — `template <int H, int J> __device__ __forceinline__ void q4_block_win(const uint4 (&w)[5], int8_t* dst, float* sc, bool ok)`
- `q4_row_half`:126-131 — `template <int H> __device__ __forceinline__ void q4_row_half(const uint4 (&w)[5], int8_t* dst, float* sc, bool ok)`
- `prompt_attn_kernel`:168-511 — `template <int KV_MODE> __global__ void __launch_bounds__(THREADS) prompt_attn_kernel(const float* __restrict__ q, QsaAttnPools p, const int32_t* __res` [HIP/CUDA-branch]
- `cp_async_zfill`:582-591 — `template <int BYTES> __device__ __forceinline__ void cp_async_zfill(void* smem, const void* gmem, bool valid)`
- `ldsm_x4`:599-603 — `__device__ __forceinline__ void ldsm_x4(uint32_t* r, unsigned a)`
- `ldsm_x4_t`:607-611 — `__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, unsigned a)`
- `cp_async_zfill`:612-620 — `template <int BYTES> __device__ __forceinline__ void cp_async_zfill(void* smem, const void* gmem, bool valid)`
- `ex2`:631-639 — `__device__ __forceinline__ float ex2(float x)` [HIP/CUDA-branch]
- `q_position`:643-646 — `__device__ __forceinline__ int q_position(int d)`
- `widen_codes`:649-658 — `__device__ __forceinline__ void widen_codes(uint32_t codes, uint32_t& lo, uint32_t& hi)`
- `decode_v_pair`:663-672 — `__device__ __forceinline__ void decode_v_pair(uint32_t codes, __half2 scales, uint32_t& even, uint32_t& odd)`
- `nv4_k_frag`:680-691 — `__device__ __forceinline__ void nv4_k_frag(uint32_t w, int h, __half2 scale, uint32_t& b0, uint32_t& b1)`
- `nv4_v_frag`:698-710 — `__device__ __forceinline__ void nv4_v_frag(uint32_t w0, uint32_t w1, int h, __half2 scale, uint32_t& even, uint32_t& odd)`
- `launch_warp`:1447-1478 — `template <int KIND, bool GATE> bool launch_warp(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap, cons` [exit/abort-on-error,discarded-last-error?,launch]
- `launch`:1480-1509 — `template <int KV_MODE> bool launch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& ` [exit/abort-on-error,discarded-last-error?,launch]
- `qsa_prompt_attn_batch`:1514-1540 — `bool qsa_prompt_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s, float`
- `qsa_prompt_attn_gated`:1542-1562 — `bool qsa_prompt_attn_gated(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s, const`

### `src/models/qwen4exp/kernels/qsa_prompt_union.cu` — 46 functions, 2778 lines

- Trivial/grouped: `swz`:88, `saddr`:90, `cp16`:91, `cp8`:94, `cp4`:97, `cp_commit`:100, `cp_wait0`:101, `ldsm_x2`:102, `ldsm_x4`:105, `ldsm_x4_t`:108, `mma`:111, `ex2`:114, `saddr`:116, `cp16`:117, `cp8`:120, `cp4`:123, `cp_commit`:126, `cp_wait0`:127, `ldsm_x2`:128, `bf_lo`:158, `bf_hi`:159, `qsa_union_is_gfx12`:2613 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `rowq_last`:58-66 — `__device__ __forceinline__ bool rowq_last(const RowQ& rq, int key, int n_kv_heads)`
- `rowq_emit`:69-86 — `__device__ __forceinline__ void rowq_emit(const RowQ& rq, const uint16_t* o16, int qi, int n_kv_heads, int i, int nt)`
- `ldsm_x4`:131-135 — `__device__ __forceinline__ void ldsm_x4(unsigned* r, unsigned addr)`
- `ldsm_x4_t`:136-140 — `__device__ __forceinline__ void ldsm_x4_t(unsigned* r, unsigned addr)`
- `mma`:141-146 — `__device__ __forceinline__ void mma(float* c, const unsigned* a, unsigned b0, unsigned b1)`
- `ex2`:147-151 — `__device__ __forceinline__ float ex2(float x)`
- `pack_h2`:153-156 — `__device__ __forceinline__ unsigned pack_h2(float lo, float hi)`
- `union_kernel`:162-254 — `__global__ void __launch_bounds__(256) union_kernel(const int32_t* __restrict__ ids, const int32_t* __restrict__ steps, int n_q, int cap, int limit, U`
- `union_attn_kernel`:274-946 — `template <bool Q8, bool GATE, bool BF> __global__ void __launch_bounds__(256, 1) union_attn_kernel(const void* __restrict__ q, QsaAttnPools p, const U` [HIP/CUDA-branch]
- `union_attn_gfx103_kernel`:949-1384 — `template <bool Q8, bool GATE, bool BF> __global__ void __launch_bounds__(256, 1) union_attn_gfx103_kernel(const void* __restrict__ q, QsaAttnPools p, ` [HIP/CUDA-branch]
- `union_attn_gfx12_kernel`:1431-2196 — `template <bool Q8, bool GATE, bool BF> __global__ void __launch_bounds__(UTHREADS_GFX12, UMIN_BLOCKS_GFX12) __global__ void __launch_bounds__(UTHREADS` [HIP/CUDA-branch]
- `split_d_kernel`:2245-2584 — `template <bool Q8, bool GATE, bool BF> __global__ void __launch_bounds__(256, 2) split_d_kernel(const void* __restrict__ q, QsaAttnPools p, const int3` [HIP/CUDA-branch]
- `split_d_ready`:2588-2603 — `template <bool Q8, bool GATE, bool BF> bool split_d_ready()` [discarded-last-error?]
- `qsa_union_arch`:2604-2612 — `static int qsa_union_arch()`
- `qsa_union_is_gfx103`:2615-2623 — `static bool qsa_union_is_gfx103()`
- `union_smem_gfx12_bytes`:2625-2635 — `template <bool Q8> static int union_smem_gfx12_bytes()` [HIP/CUDA-branch]
- `union_attn_ready`:2636-2668 — `template <bool Q8, bool GATE, bool BF> bool union_attn_ready()` [discarded-last-error?,HIP/CUDA-branch]
- `launch_split_d`:2670-2680 — `template <bool Q8, bool GATE, bool BF> bool launch_split_d(const void* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t` [launch]
- `launch_attn`:2682-2702 — `template <bool Q8, bool GATE, bool BF> bool launch_attn(const void* q, const QsaAttnPools& pools, const UnionTile* tiles, int groups, int64_t n_q, con` [launch,HIP/CUDA-branch]
- `union_impl`:2704-2747 — `template <bool BF> bool union_impl(const void* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s` [exit/abort-on-error,discarded-last-error?,launch]
- `qsa_prompt_union_warm`:2751-2758 — `void qsa_prompt_union_warm()` [discarded-last-error?]
- `qsa_prompt_union_scratch_bytes`:2759-2762 — `uint64_t qsa_prompt_union_scratch_bytes(int64_t n_q)`
- `qsa_prompt_attn_union`:2764-2770 — `bool qsa_prompt_attn_union(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s, float`
- `qsa_prompt_attn_union_bf16`:2771-2776 — `bool qsa_prompt_attn_union_bf16(const uint16_t* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& `

### `src/models/qwen4exp/kernels/qsa_select.cu` — 69 functions, 2381 lines

- Trivial/grouped: `run`:928, `cp_async16`:932, `cp_async_commit`:935, `cp_async_wait`:936, `cp_async16`:939, `cp_async_commit`:942, `cp_async_wait`:943, `cl_arrive`:1087, `cl_wait`:1088, `smem_u32`:1124, `mbar_init`:1125, `mbar_expect`:1128, `tp_inf`:1636, `tp_key_float`:1637, `qsa_two_pass_scratch_bytes`:2292 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `order_key`:28-33 — `__device__ __forceinline__ uint32_t order_key(float s)`
- `block_scores_kernel`:35-62 — `__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_kernel(const float* __restrict__ pooled, int64_t ps, const float* __restrict__ dead, `
- `block_topk_kernel`:64-160 — `__global__ void __launch_bounds__(TOPK_T) block_topk_kernel(const float* __restrict__ scores, const int32_t* __restrict__ steps, int64_t max_blocks, i`
- `tf32_hi`:174-185 — `__device__ __forceinline__ uint32_t tf32_hi(float x)` [HIP/CUDA-branch]
- `mma_tf32`:186-195 — `__device__ __forceinline__ void mma_tf32(float* c, const uint32_t* a, const uint32_t* b)` [HIP/CUDA-branch]
- `block_scores_tc_kernel`:197-287 — `__global__ void __launch_bounds__(128) block_scores_tc_kernel(const float* __restrict__ pooled, int64_t ps, const float* __restrict__ q_idx, const int` [HIP/CUDA-branch]
- `block_scores_tail_kernel`:291-315 — `__global__ void __launch_bounds__(32) block_scores_tail_kernel(const float* __restrict__ dead, const float* __restrict__ q_idx, const int32_t* __restr`
- `bf2`:327-336 — `__device__ __forceinline__ uint32_t bf2(float lo, float hi)` [HIP/CUDA-branch]
- `mma_bf16`:337-346 — `__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1)` [HIP/CUDA-branch]
- `block_scores_bf16_kernel`:353-559 — `__global__ void BASALT_BF_LB block_scores_bf16_kernel(const float* __restrict__ pooled, int64_t ps, const float* __restrict__ q_idx, const int32_t* __` [HIP/CUDA-branch]
- `block_excl_scan`:568-594 — `__device__ __forceinline__ int block_excl_scan(int v, int* s_warp, int& total)`
- `choose_topk_digit`:597-628 — `__device__ __forceinline__ void choose_topk_digit(const int* bins, int64_t width, int above, int& digit, int& above_digit)`
- `block_topk_reg_kernel`:630-714 — `template <int PER> __global__ void __launch_bounds__(TK_T) block_topk_reg_kernel(const float* __restrict__ scores, const int32_t* __restrict__ steps, `
- `block_topk_wide_kernel`:722-823 — `__global__ void __launch_bounds__(TK_T) block_topk_wide_kernel(const float* __restrict__ scores, const int32_t* __restrict__ steps, int64_t max_blocks`
- `block_scores_seg_kernel`:832-904 — `__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_seg_kernel(QsaSegTable tab, const float* __restrict__ q_idx, const int32_t* __restric`
- `run`:912-924 — `static __device__ __forceinline__ void run(float* x, int lane)`
- `block_scores_rg_kernel`:953-1054 — `template <int NQ, int D> __global__ void __launch_bounds__(SCORE_WARPS * 32, 2) block_scores_rg_kernel(const float* __restrict__ pooled, int64_t ps, c`
- `cl_rank`:1089-1093 — `__device__ __forceinline__ unsigned cl_rank()`
- `cl_excl_scan64`:1095-1120 — `__device__ __forceinline__ unsigned long long cl_excl_scan64(unsigned long long v, unsigned long long* s_warp, unsigned long long& total)`
- `mbar_wait`:1131-1135 — `__device__ __forceinline__ void mbar_wait(uint32_t a)`
- `cl_map32`:1136-1140 — `__device__ __forceinline__ uint32_t cl_map32(uint32_t a, unsigned rank)`
- `st_async4`:1142-1146 — `__device__ __forceinline__ void st_async4(uint32_t dst, int4 v, uint32_t dst_bar)`
- `st_async1`:1147-1150 — `__device__ __forceinline__ void st_async1(uint32_t dst, int v, uint32_t dst_bar)`
- `st_async2`:1151-1155 — `__device__ __forceinline__ void st_async2(uint32_t dst, unsigned long long v, uint32_t dst_bar)`
- `block_topk_cluster_kernel`:1166-1352 — `__global__ void __launch_bounds__(CL_T) block_topk_cluster_kernel(const float* __restrict__ scores, const int32_t* __restrict__ steps, int64_t max_blo`
- `qsa_block_scores`:1355-1402 — `void qsa_block_scores(const float* pooled, int64_t pooled_stride, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq, int64_t max` [exit/abort-on-error,discarded-last-error?,launch]
- `qsa_block_scores_seg`:1404-1419 — `void qsa_block_scores_seg(const QsaSegTable& t, const float* q_idx, const int32_t* steps, int64_t nq, int64_t max_blocks, const QsaShapes& s, float* s` [exit/abort-on-error,discarded-last-error?]
- `tc_device_ok`:1424-1451 — `bool tc_device_ok()` [discarded-last-error?]
- `qsa_block_scores_tc`:1454-1469 — `bool qsa_block_scores_tc(const float* pooled, int64_t pooled_stride, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq, int64_t ` [exit/abort-on-error,discarded-last-error?,launch]
- `qsa_block_scores_bf16_ready`:1471-1485 — `bool qsa_block_scores_bf16_ready(const QsaShapes& s)` [discarded-last-error?]
- `qsa_block_scores_bf16`:1487-1518 — `bool qsa_block_scores_bf16(const float* pooled, int64_t pooled_stride, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq, int64_` [exit/abort-on-error,discarded-last-error?,launch]
- `qsa_block_topk_ref`:1520-1530 — `void qsa_block_topk_ref(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap, const QsaShapes& s, int32_t* ids, void` [exit/abort-on-error,discarded-last-error?,launch]
- `topk_cluster_launch`:1533-1582 — `bool topk_cluster_launch(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap, const QsaShapes& s, int32_t* ids, voi` [exit/abort-on-error,discarded-last-error?,HIP/CUDA-branch]
- `qsa_block_topk_cluster`:1585-1588 — `bool qsa_block_topk_cluster(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap, const QsaShapes& s, int32_t* ids, `
- `qsa_block_topk`:1590-1617 — `void qsa_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap, const QsaShapes& s, int32_t* ids, void* st` [exit/abort-on-error,discarded-last-error?,launch]
- `tp_interval`:1643-1649 — `__device__ __forceinline__ bool tp_interval(float s, float2 kn, float P, float Q, float& lo, float& hi, float& e)`
- `tp_keys_stage`:1654-1680 — `__device__ __forceinline__ void tp_keys_stage(int64_t cta, const float* __restrict__ pooled, int64_t ps, int64_t n_blocks, float2* __restrict__ kn)`
- `tp_keys_kernel`:1681-1684 — `__global__ void __launch_bounds__(256) tp_keys_kernel(const float* __restrict__ pooled, int64_t ps, int64_t n_blocks, float2* __restrict__ kn)`
- `tp_score1_stage`:1690-1760 — `__device__ __forceinline__ void tp_score1_stage(int64_t qt, int64_t br, const float* __restrict__ pooled, int64_t ps, const float* __restrict__ q_idx,`
- `tp_score1_kernel`:1761-1767 — `__global__ void __launch_bounds__(128) tp_score1_kernel(const float* __restrict__ pooled, int64_t ps, const float* __restrict__ q_idx, const int32_t* `
- `tp_select`:1773-1826 — `__device__ uint32_t tp_select(const uint32_t* __restrict__ key, const int32_t* __restrict__ blk, int n, int width, bool unit, int64_t n_bid, int w_tai`
- `tp_band_stage`:1836-1991 — `__device__ __forceinline__ void tp_band_stage(int64_t qi, const float* __restrict__ scores, const float* __restrict__ q_idx, const int32_t* __restrict`
- `tp_band_kernel`:1992-1999 — `__global__ void __launch_bounds__(TPB_T) tp_band_kernel(const float* __restrict__ scores, const float* __restrict__ q_idx, const int32_t* __restrict__`
- `tp_rescore_stage`:2007-2078 — `__device__ __forceinline__ void tp_rescore_stage(int64_t qi, const float* __restrict__ pooled, int64_t ps, const float* __restrict__ q_idx, int64_t ma` [HIP/CUDA-branch]
- `tp_rescore_kernel`:2079-2085 — `__global__ void __launch_bounds__(128) tp_rescore_kernel(const float* __restrict__ pooled, int64_t ps, const float* __restrict__ q_idx, int64_t max_bl`
- `tp_full_stage`:2091-2177 — `__device__ __forceinline__ void tp_full_stage(int64_t x0, int64_t xs, int64_t qt, const float* __restrict__ pooled, int64_t ps, const float* __restric`
- `tp_full_kernel`:2178-2184 — `__global__ void __launch_bounds__(128) tp_full_kernel(const float* __restrict__ pooled, int64_t ps, const float* __restrict__ q_idx, const int32_t* __`
- `tp_check_stage`:2188-2259 — `__device__ __forceinline__ void tp_check_stage(int64_t qi, const float* __restrict__ scores, const int32_t* __restrict__ ids, const float* __restrict_`
- `tp_check_kernel`:2260-2268 — `__global__ void __launch_bounds__(256) tp_check_kernel(const float* __restrict__ scores, const int32_t* __restrict__ ids, const float* __restrict__ re`
- `tp_device_ok`:2272-2289 — `bool tp_device_ok()` [discarded-last-error?]
- `qsa_two_pass_keys`:2294-2305 — `bool qsa_two_pass_keys(const float* pooled, int64_t pooled_stride, int64_t n_blocks, int64_t nq_cap, int64_t max_blocks, void* scratch, uint64_t scrat` [exit/abort-on-error,discarded-last-error?,launch]
- `qsa_block_scores_two_pass`:2307-2344 — `bool qsa_block_scores_two_pass(const float* pooled, int64_t pooled_stride, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq, in` [exit/abort-on-error,discarded-last-error?,launch]
- `qsa_two_pass_check`:2346-2362 — `bool qsa_two_pass_check(const float* scores, const int32_t* ids, const float* ref_scores, const int32_t* ref_ids, const int32_t* steps, int64_t nq, in` [exit/abort-on-error,launch]
- `qsa_two_pass_stats`:2364-2379 — `bool qsa_two_pass_stats(unsigned long long* out, bool reset, void* stream)` [discarded-last-error?,HIP/CUDA-branch]

### `src/models/qwen4exp/kernels/qsa_select_wide.cu` — 5 functions, 109 lines

- `score_block`:21-36 — `__device__ __forceinline__ float score_block(const float* key, const float* q, int lane)`
- `block_scores_wide_kernel`:38-54 — `__global__ void __launch_bounds__(WARPS * 32) block_scores_wide_kernel(const float* __restrict__ pooled, int64_t ps, const float* __restrict__ dead, c`
- `block_scores_seg_wide_kernel`:57-77 — `__global__ void __launch_bounds__(WARPS * 32) block_scores_seg_wide_kernel(QsaSegTable tab, const float* __restrict__ q_idx, const int32_t* __restrict`
- `qsa_block_scores_wide`:81-93 — `void qsa_block_scores_wide(const float* pooled, int64_t pooled_stride, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq, int64_` [exit/abort-on-error,discarded-last-error?,launch]
- `qsa_block_scores_seg_wide`:95-107 — `void qsa_block_scores_seg_wide(const QsaSegTable& t, const float* q_idx, const int32_t* steps, int64_t nq, int64_t max_blocks, const QsaShapes& s, flo` [exit/abort-on-error,discarded-last-error?,launch]

### `src/models/qwen4exp/kernels/qsa_topk_part.cu` — 11 functions, 460 lines

- Trivial/grouped: `block_key`:47, `key_id`:50 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `order_bits`:40-45 — `__device__ __forceinline__ uint32_t order_bits(float s)`
- `select_topk`:65-160 — `template <int Items, class Store> __device__ void select_topk(uint64_t (&keys)[Items], int count, int K, Storage& s, Store store)`
- `select_topk_fast`:165-242 — `template <int Items, class Store> __device__ void select_topk_fast(uint64_t (&keys)[Items], int count, int K, Storage& s, Store store)`
- `query_of`:247-259 — `__device__ __forceinline__ Query query_of(const int32_t* steps, int64_t qi)`
- `emit_cells`:264-322 — `__device__ void emit_cells(const uint64_t* sel, const Query& q, unsigned* bits, unsigned long long& low, Storage& s, int32_t* out)` [HIP/CUDA-branch]
- `partition_kernel`:332-366 — `__global__ void __launch_bounds__(PT) partition_kernel(const float* __restrict__ scores, const int32_t* __restrict__ steps, int64_t max_blocks, int64_`
- `merge_kernel`:376-408 — `template <int Items, bool Last> __global__ void __launch_bounds__(PT) merge_kernel(const int32_t* __restrict__ steps, int64_t cap, int parts, int stri`
- `qsa_block_topk_part_scratch_bytes`:414-417 — `uint64_t qsa_block_topk_part_scratch_bytes(int64_t nq, int64_t max_blocks)`
- `qsa_block_topk_part`:419-458 — `bool qsa_block_topk_part(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap, const QsaShapes& s, int32_t* ids, voi` [exit/abort-on-error,discarded-last-error?,launch]

### `src/models/qwen4exp/kernels/resident_plan.cuh` — 1 functions, 160 lines

- `resident_plan_block`:20-158 — `__device__ __forceinline__ void resident_plan_block(int tid, const int32_t* __restrict__ ids, int n, int k, const int32_t* __restrict__ res, int n_exp`

### `src/models/qwen4exp/kernels/rope.cu` — 6 functions, 136 lines

- Trivial/grouped: `rope_scaling_set`:45, `rope_scaling`:46 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `build_rope_table`:48-59 — `void build_rope_table(int n_rot, double theta, int max_pos, float* cos_tab, float* sin_tab)`
- `build_rope_table`:61-86 — `void build_rope_table(int n_rot, const RopeScaling& sc, int max_pos, float* cos_tab, float* sin_tab)`
- `rope_neox_kernel`:97-113 — `__global__ void rope_neox_kernel(const float* __restrict__ x, float* __restrict__ out, long long rows, int head_dim, int n_rot, const float* __restric`
- `rope_neox_apply`:117-134 — `void rope_neox_apply(const float* x, float* out, int64_t rows, int head_dim, int n_rot, const float* cos_tab, const float* sin_tab, const int* pos, vo` [exit/abort-on-error,discarded-last-error?,launch]

### `src/models/qwen4exp/kernels/router_top10.cu` — 2 functions, 238 lines

- `router_top10_kernel`:59-183 — `__global__ void router_top10_kernel(const float* __restrict__ logits, int n_tokens, int n_expert, int k, int* __restrict__ ids, float* __restrict__ we`
- `router_top10`:190-236 — `void router_top10(const float* logits, int n_tokens, int n_expert, int k, int* ids, float* weights, void* stream, bool renorm)` [exit/abort-on-error,launch]

### `src/models/qwen4exp/kernels/s2_expert_grouped.cu` — 11 functions, 97 lines

- Trivial/grouped: `s2_wide`:57, `moe_hit_grouped_scratch_bytes`:60, `moe_grouped_last_path`:94 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `s2_widths_built`:51-55 — `constexpr bool s2_widths_built()`
- `moe_hit_grouped_s2`:63-66 — `void moe_hit_grouped_s2(const uint8_t* blob_base, const int32_t* slot_index, const int32_t* dst_index, int64_t n_hits, int64_t blob_bytes, const uint8`
- `moe_hit_select`:67-70 — `void moe_hit_select(const int32_t* ids, const int32_t* res_row, int k, int n_expert, int32_t* slot, int32_t* dst, int32_t* count, void* stream)`
- `moe_hit_grouped_s2_dev`:71-75 — `void moe_hit_grouped_s2_dev(const uint8_t* blob_base, const int32_t* slot_index, const int32_t* dst_index, const int32_t* d_count, int64_t cap, int64_`
- `moe_hit_add`:76-79 — `void moe_hit_add(float* parts, const float* hit_out, const int32_t* dst, const int32_t* count, int64_t cap, int64_t n_embd, void* stream)`
- `moe_grouped_s2`:80-84 — `void moe_grouped_s2(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_t`
- `moe_group_resident`:85-89 — `void moe_group_resident(const int32_t* ids, int n, int k_per_tok, const uint8_t* base, int64_t blob, unsigned long long* grp_ptr, int32_t* grp_start, `
- `moe_grouped_select_old`:90-93 — `void moe_grouped_select_old(int old)`

### `src/models/qwen4exp/kernels/s2_expert_grouped_body.inc` — 37 functions, 936 lines

- Trivial/grouped: `f16_at`:20, `f16_ld`:187, `pair_min_hits`:366, `moe_grouped_select_old`:418, `moe_grouped_last_path`:420 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `row_dot_s2_q8`:35-74 — `__device__ __forceinline__ float row_dot_s2_q8(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales, const uint8_t* __restrict__ x_q8`
- `warp_sum`:76-80 — `__device__ __forceinline__ float warp_sum(float v)`
- `gu_kernel`:92-130 — `__global__ void gu_kernel(const uint8_t* __restrict__ blob_base, const int32_t* __restrict__ slot_index, long long blob_bytes, const uint8_t* __restri`
- `swiglu_kernel`:137-143 — `__global__ void swiglu_kernel(float* __restrict__ gate_up, long long n_pairs)`
- `down_kernel`:149-169 — `__global__ void down_kernel(const uint8_t* __restrict__ blob_base, const int32_t* __restrict__ slot_index, const int32_t* __restrict__ dst_index, long`
- `expand_codes`:193-203 — `__device__ __forceinline__ void expand_codes(uint2 cb, int m[8])`
- `load_x_chunk`:212-242 — `__device__ __forceinline__ int load_x_chunk(const uint8_t* __restrict__ xb, int X[8])`
- `chunk_s`:245-250 — `__device__ __forceinline__ int chunk_s(const int m[8], const int X[8])`
- `gu_pair_kernel`:255-295 — `__global__ void gu_pair_kernel(const uint8_t* __restrict__ blob_base, const int32_t* __restrict__ slot_index, long long blob_bytes, const uint8_t* __r`
- `down_pair_kernel`:298-335 — `__global__ void down_pair_kernel(const uint8_t* __restrict__ blob_base, const int32_t* __restrict__ slot_index, const int32_t* __restrict__ dst_index,`
- `check`:339-349 — `void check(const char* who, void* stream)` [exit/abort-on-error]
- `old_kernels`:358-362 — `bool old_kernels()`
- `new_grouped`:372-376 — `bool new_grouped(const void* x_q8_0, const void* scratch)`
- `new_hit`:378-383 — `bool new_hit(const void* blob_base, long long blob_bytes, const void* x_q8_0, const void* scratch, long long cap)`
- `launch_hit_gu`:386-399 — `void launch_hit_gu(bool fast, const uint8_t* blob_base, const int32_t* slot_index, long long blob_bytes, const uint8_t* x_q8_0, const float* x_scales,` [launch]
- `launch_hit_down`:401-414 — `void launch_hit_down(bool fast, const uint8_t* blob_base, const int32_t* slot_index, const int32_t* dst_index, long long blob_bytes, const uint8_t* h_` [launch]
- `moe_hit_grouped_scratch_bytes`:422-431 — `uint64_t moe_hit_grouped_scratch_bytes(int64_t n_hits, int64_t n_embd, int64_t n_ff)`
- `moe_hit_grouped_s2`:433-472 — `void moe_hit_grouped_s2(const uint8_t* blob_base, const int32_t* slot_index, const int32_t* dst_index, int64_t n_hits, int64_t blob_bytes, const uint8` [launch]
- `hit_select_kernel`:477-493 — `__global__ void hit_select_kernel(const int32_t* __restrict__ ids, const int32_t* __restrict__ res_row, int k, int n_expert, int32_t* __restrict__ slo`
- `add_hits_kernel`:495-502 — `__global__ void add_hits_kernel(float* __restrict__ parts, const float* __restrict__ hit_out, const int32_t* __restrict__ dst, const int32_t* __restri`
- `moe_hit_select`:505-510 — `void moe_hit_select(const int32_t* ids, const int32_t* res_row, int k, int n_expert, int32_t* slot, int32_t* dst, int32_t* count, void* stream)` [exit/abort-on-error,launch]
- `moe_hit_grouped_s2_dev`:512-540 — `void moe_hit_grouped_s2_dev(const uint8_t* blob_base, const int32_t* slot_index, const int32_t* dst_index, const int32_t* d_count, int64_t cap, int64_` [launch]
- `chunk_dot`:556-568 — `__device__ __forceinline__ float chunk_dot(uint2 cb, const int* xw, float dw, float dx)`
- `gu_grouped_kernel`:573-631 — `__global__ void __launch_bounds__(256) gu_grouped_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start, const `
- `down_grouped_kernel`:635-681 — `__global__ void __launch_bounds__(256) down_grouped_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start, cons`
- `stage_chunk`:699-706 — `template <int STRIDE> __device__ __forceinline__ void stage_chunk(const uint8_t* __restrict__ xb, float dx, int* xs_w, int2* xs_dh, int i)`
- `gu_grouped_t_kernel`:708-772 — `__global__ void __launch_bounds__(256) gu_grouped_t_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start, cons`
- `down_grouped_t_kernel`:774-831 — `__global__ void __launch_bounds__(256) down_grouped_t_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start, co`
- `group_resident_kernel`:837-877 — `__global__ void group_resident_kernel(const int32_t* __restrict__ ids, int n, int k_per_tok, const uint8_t* base, long long blob, unsigned long long* `
- `moe_group_resident`:880-887 — `void moe_group_resident(const int32_t* ids, int n, int k_per_tok, const uint8_t* base, int64_t blob, unsigned long long* grp_ptr, int32_t* grp_start, ` [exit/abort-on-error,launch]
- `moe_grouped_s2`:889-926 — `void moe_grouped_s2(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_t` [launch]
- `moe_hit_add`:928-934 — `void moe_hit_add(float* parts, const float* hit_out, const int32_t* dst, const int32_t* count, int64_t cap, int64_t n_embd, void* stream)` [launch]

### `src/models/qwen4exp/kernels/s2_gemv_q8.cu` — 2 functions, 97 lines

- `s2_gemv_q8_kernel`:34-74 — `__global__ void s2_gemv_q8_kernel(const uint8_t* __restrict__ act, const uint8_t* __restrict__ codes, const float* __restrict__ scales, float* __restr`
- `s2_gemv_q8`:78-95 — `void s2_gemv_q8(const uint8_t* act, const uint8_t* codes, const float* scales, float* y, int64_t n_in, int64_t n_out, int threads_per_row, void* strea` [exit/abort-on-error,discarded-last-error?,launch]

### `src/models/qwen4exp/kernels/s_gemv.cu` — 16 functions, 681 lines

- `decode`:35-39 — `template <int CODE_BITS> __device__ __forceinline__ float decode(int code, int bias, int codebook)`
- `decode_tbl`:43-47 — `template <int CODE_BITS> __device__ __forceinline__ float decode_tbl(int code, int bias, int codebook, const signed char* tbl)`
- `q8k_at`:60-65 — `__device__ __forceinline__ float q8k_at(const uint8_t* __restrict__ x, long long i)`
- `q8_0_at`:77-83 — `__device__ __forceinline__ float q8_0_at(const uint8_t* __restrict__ x, long long i)`
- `s_gemv_q8k_kernel`:89-126 — `template <int CODE_BITS> __global__ void s_gemv_q8k_kernel(const uint8_t* __restrict__ x, const uint8_t* __restrict__ codes, const float* __restrict__`
- `s_gemv_q8_split_kernel`:141-295 — `template <int CODE_BITS, bool Q8K> __global__ void s_gemv_q8_split_kernel(const uint8_t* __restrict__ x, const uint8_t* __restrict__ codes, const floa`
- `s_gemv_kernel`:297-336 — `template <int CODE_BITS> __global__ void s_gemv_kernel(const uint16_t* __restrict__ x, const uint8_t* __restrict__ codes, const float* __restrict__ sc`
- `s_gemv`:340-380 — `void s_gemv(const uint16_t* x, const uint8_t* codes, const float* scales, const float* offset, float* y, int64_t n_in, int64_t n_out, const SForm& for` [exit/abort-on-error,launch]
- `s_gemv_split_kernel`:396-470 — `template <int CODE_BITS> __global__ void s_gemv_split_kernel(const uint16_t* __restrict__ x, const uint8_t* __restrict__ codes, const float* __restric`
- `s_gemv_split_impl`:474-525 — `static void s_gemv_split_impl(const uint16_t* x, const uint8_t* codes, const float* scales, const float* offset, float* y, int64_t n_in, int64_t n_out` [exit/abort-on-error,launch]
- `s_gemv_split`:527-530 — `void s_gemv_split(const uint16_t* x, const uint8_t* codes, const float* scales, const float* offset, float* y, int64_t n_in, int64_t n_out, const SFor`
- `q8k_form_ok`:536-549 — `bool q8k_form_ok(const SForm& form, int64_t n_in, const char* who)`
- `finish`:551-563 — `void finish(const char* who, void* stream)` [exit/abort-on-error,discarded-last-error?]
- `s_gemv_q8k`:567-592 — `void s_gemv_q8k(const uint8_t* x_q8k, const uint8_t* codes, const float* scales, const float* offset, float* y, int64_t n_in, int64_t n_out, const SFo` [exit/abort-on-error,launch]
- `s_gemv_q8k_split`:594-632 — `void s_gemv_q8k_split(const uint8_t* x_q8k, const uint8_t* codes, const float* scales, const float* offset, float* y, int64_t n_in, int64_t n_out, con` [exit/abort-on-error,launch]
- `s_gemv_q8_0_split`:634-679 — `void s_gemv_q8_0_split(const uint8_t* x_q8_0, const uint8_t* codes, const float* scales, const float* offset, float* y, int64_t n_in, int64_t n_out, c` [exit/abort-on-error,launch]

### `src/models/qwen4exp/kernels/shared_expert.cu` — 20 functions, 1012 lines

- Trivial/grouped: `fused_swiglu_q81_enabled`:763 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `swiglu_kernel`:59-65 — `__global__ void swiglu_kernel(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ out, int n)`
- `native_swiglu_kernel`:67-74 — `__global__ void native_swiglu_kernel(const float* gate, const float* up, float* out, int n)`
- `moe_combine_kernel`:77-89 — `__global__ void moe_combine_kernel(const float* __restrict__ parts, const float* __restrict__ weights, const float* __restrict__ shared, float* __rest`
- `sigmoid_scale_rows_kernel`:94-103 — `__global__ void sigmoid_scale_rows_kernel(float* __restrict__ out, const float* __restrict__ g, int n)`
- `hip_i8row_swiglu_down_scale_kernel`:112-283 — `template<int NC> __global__ void __launch_bounds__(128) hip_i8row_swiglu_down_scale_kernel( const int8_t* __restrict__ w, const float* __restrict__ sc` [HIP/CUDA-branch]
- `hip_i8row_swiglu_down_scale_ok`:285-290 — `bool hip_i8row_swiglu_down_scale_ok(const NativeSharedWeights& nw, int n_ff, int n_tok)`
- `hip_swiglu_q8_kernel`:294-323 — `template<int NC> __global__ void __launch_bounds__(128) hip_swiglu_q8_kernel( const float* __restrict__ gate, const float* __restrict__ up, int n_in)`
- `hip_i8row_down_q8_scale_kernel`:325-425 — `template<int NC> __global__ void __launch_bounds__(128, 8) hip_i8row_down_q8_scale_kernel( const int8_t* __restrict__ w, const float* __restrict__ sca` [HIP/CUDA-branch]
- `launch_hip_i8row_swiglu_down_scale`:427-477 — `void launch_hip_i8row_swiglu_down_scale(const NativeSharedWeights& nw, const float* gate, const float* up, const float* g, float* out, int n_ff, int n`
- `hip_shexp_is_gfx11`:482-495 — `static bool hip_shexp_is_gfx11()`
- `hip_shexp_load16`:497-505 — `__device__ __forceinline__ uint4 hip_shexp_load16(const uint8_t* p)` [HIP/CUDA-branch]
- `hip_i8row_shexp_t1_kernel`:509-722 — `__global__ void __launch_bounds__(128) hip_i8row_shexp_t1_kernel( const HipShQ81Block* __restrict__ x_q8, const int8_t* __restrict__ w_gate, const flo`
- `try_launch_hip_i8row_shexp_t1`:724-760 — `bool try_launch_hip_i8row_shexp_t1(const NativeSharedWeights& nw, const void* x_q8_1, float* gate, float* up, const float* g, float* out, int n_embd, ` [launch]
- `swiglu_down`:769-777 — `void swiglu_down(const NativeSharedWeights& nw, const float* gate, const float* up, float* out, int64_t n_ff, int64_t n_embd, int n_tok, void* stream)`
- `shared_expert_multi`:780-839 — `void shared_expert_multi(int n_tok, const float* x, const NativeSharedWeights& nw, const uint16_t* gate_inp_bf16, float* gate, float* up, float* g, fl` [discarded-last-error?,launch,HIP/CUDA-branch]
- `shared_expert_multi_rows`:841-872 — `void shared_expert_multi_rows(int n_tok, const NativeSharedWeights& nw, float* gate, float* up, float* out, int64_t n_embd, int64_t n_ff, void* stream` [unchecked-GPU-call,discarded-last-error?]
- `shared_expert_scratch_bytes`:874-880 — `uint64_t shared_expert_scratch_bytes(int64_t n_ff)`
- `shared_expert`:882-989 — `void shared_expert(const uint8_t* x_q8_0, const uint8_t* x_q8k, const SForm& gate_form, const uint8_t* gate_codes, const float* gate_scales, const flo` [exit/abort-on-error,launch]
- `moe_combine`:991-1010 — `void moe_combine(const float* parts, const float* weights, const float* shared, float* y, int64_t n_embd, int64_t k, void* stream)` [exit/abort-on-error,launch]

### `src/models/qwen4exp/kernels/smem_opt_in.cuh` — 3 functions, 36 lines

- `opt_in_device`:14-22 — `inline int opt_in_device(const char* who)` [exit/abort-on-error]
- `opt_in_check`:24-29 — `inline void opt_in_check(cudaError_t e, const char* who)` [exit/abort-on-error]
- `opt_in_mutex`:31-34 — `inline std::mutex& opt_in_mutex()`

### `src/models/qwen4exp/kernels/verify_kernels.cu` — 85 functions, 1387 lines

- Trivial/grouped: `ctl_word`:259, `in_place_item`:312, `commit_total`:315, `mtp_draft_cond`:1029, `gpu_stamp`:1383 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `check`:35-38 — `void check(const char* what)` [exit/abort-on-error]
- `gdn_conv_l2_multi_kernel`:40-67 — `__global__ void __launch_bounds__(S) gdn_conv_l2_multi_kernel(const float* __restrict__ hist, const float* __restrict__ qkv, const float* __restrict__`
- `gdn_conv_l2_seg_kernel`:70-98 — `__global__ void __launch_bounds__(S) gdn_conv_l2_seg_kernel(const SegRow* __restrict__ rows, size_t hist_off, const float* __restrict__ qkv, const flo`
- `gdn_ab_multi_unrolled_kernel`:151-202 — `template <int MAX_T, int NJ> __global__ void __launch_bounds__(64) gdn_ab_multi_unrolled_kernel(const float* __restrict__ x, const uint16_t* __restric`
- `gdn_step_commit_block`:206-243 — `__device__ __forceinline__ void gdn_step_commit_block(float* __restrict__ state, const float* __restrict__ hbuf, int C, const float* __restrict__ gate`
- `gdn_step_commit_kernel`:245-252 — `__global__ void __launch_bounds__(32 * RG) gdn_step_commit_kernel(float* __restrict__ state, const float* __restrict__ hbuf, int C, const float* __res`
- `ld_acquire`:262-270 — `__device__ __forceinline__ uint32_t ld_acquire(const uint32_t* p)` [HIP/CUDA-branch]
- `st_release`:271-277 — `__device__ __forceinline__ void st_release(uint32_t* p, uint32_t v)` [HIP/CUDA-branch]
- `globaltimer`:278-286 — `__device__ __forceinline__ unsigned long long globaltimer()` [HIP/CUDA-branch]
- `spin_until_eq`:290-302 — `__device__ __forceinline__ void spin_until_eq(const uint32_t* p, uint32_t want, unsigned long long* abort, int what)`
- `all_in_place`:306-311 — `__device__ __forceinline__ bool all_in_place(const GdnCommitLayers& a)`
- `commit_drain`:322-482 — `__device__ __forceinline__ void commit_drain(const GdnCommitLayers& a, int n, int conv_blocks, uint32_t* claim, uint32_t* done)` [HIP/CUDA-branch]
- `gdn_commit_begin_kernel`:486-496 — `__global__ void gdn_commit_begin_kernel(CommitCtl* ctl, const int32_t* __restrict__ epoch_src, volatile uint32_t* begun)`
- `gdn_commit_layers_dyn_kernel`:498-504 — `__global__ void __launch_bounds__(32 * RG) gdn_commit_layers_dyn_kernel(GdnCommitLayers a, int conv_blocks, CommitCtl* ctl)`
- `gdn_commit_finish_kernel`:509-530 — `__global__ void __launch_bounds__(32 * RG) gdn_commit_finish_kernel(GdnCommitLayers a, int conv_blocks, CommitCtl* ctl, unsigned long long* abort)`
- `gdn_commit_lazy_kernel`:539-630 — `__global__ void __launch_bounds__(32 * RG) gdn_commit_lazy_kernel(GdnCommitLayers a, int conv_blocks, CommitCtl* ctl, int must_layers, const uint32_t*` [HIP/CUDA-branch]
- `seg_commit_args`:643-652 — `__device__ __forceinline__ GdnCommitLayers seg_commit_args(const GdnCommitSeg& s, const SegRow& r)`
- `seg_commit_settle`:656-665 — `__device__ __forceinline__ void seg_commit_settle(const GdnCommitSeg& s, int per_state, int per_layer, int per_row, int& r, int& i)`
- `seg_commit_load`:667-673 — `__device__ __forceinline__ void seg_commit_load(const GdnCommitSeg& s, int per_layer, int per_state, SegCommitItem& it)`
- `gdn_commit_layers_seg_kernel`:675-697 — `__global__ void __launch_bounds__(32 * RG) gdn_commit_layers_seg_kernel(GdnCommitSeg s, int conv_blocks)`
- `gdn_step_norm_body`:700-771 — `template <bool SILU> __device__ __forceinline__ void gdn_step_norm_body(float* __restrict__ state, const float* __restrict__ hbuf, int C, const float*`
- `gdn_step_norm_multi_kernel`:773-785 — `template <bool SILU> __global__ void __launch_bounds__(S * RG) gdn_step_norm_multi_kernel(float* __restrict__ state, const float* __restrict__ hbuf, i`
- `gdn_step_norm_seg_kernel`:788-802 — `template <bool SILU> __global__ void __launch_bounds__(S * RG) gdn_step_norm_seg_kernel(const SegRow* __restrict__ rows, size_t state_off, const float`
- `embedding_gather_dev_kernel`:804-822 — `__global__ void embedding_gather_dev_kernel(const uint8_t* __restrict__ codes, const float* __restrict__ scales, const float* __restrict__ offsets, co`
- `broadcast_streams_kernel`:824-829 — `__global__ void broadcast_streams_kernel(const float* __restrict__ x, float* __restrict__ R, int64_t n, int hc)`
- `copy_indexed_kernel`:831-837 — `__global__ void copy_indexed_kernel(float* __restrict__ dst, const float* __restrict__ src, int64_t stride, const int32_t* __restrict__ index, int64_t`
- `ple_hist_seg_kernel`:840-858 — `__global__ void ple_hist_seg_kernel(float* __restrict__ work, float* const* __restrict__ slots, const SegRow* __restrict__ rows, int64_t n, int dir)`
- `fetch_blobs_kernel`:860-868 — `__global__ void fetch_blobs_kernel(const unsigned long long* __restrict__ src, const int32_t* __restrict__ n, uint4* __restrict__ dst, long long per)`
- `rebase_ptrs_kernel`:870-874 — `__global__ void rebase_ptrs_kernel(unsigned long long* ptr, const int32_t* n, unsigned long long base, long long bytes)`
- `add_streams_broadcast_kernel`:876-882 — `__global__ void add_streams_broadcast_kernel(const float* __restrict__ h, const float* __restrict__ e, float* __restrict__ R, int64_t n, int hc)`
- `ident_hits_kernel`:884-889 — `__global__ void ident_hits_kernel(const int32_t* __restrict__ ids, int n, int32_t* __restrict__ slot, int32_t* __restrict__ dst, int32_t* __restrict__`
- `map_ids_kernel`:892-895 — `__global__ void map_ids_kernel(int32_t* ids, const int32_t* __restrict__ table, int n)`
- `row_top_prob_kernel`:897-913 — `__global__ void row_top_prob_kernel(const float* __restrict__ logits, int n_vocab, const int32_t* __restrict__ ids, float* __restrict__ probs)`
- `dense_steps_kernel`:915-923 — `__global__ void dense_steps_kernel(const int32_t* __restrict__ cells, int n, int32_t* __restrict__ steps)`
- `fetch_blobs`:927-932 — `void fetch_blobs(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap, void* stream)` [exit/abort-on-error,launch]
- `rebase_ptrs`:934-937 — `void rebase_ptrs(unsigned long long* ptr, const int32_t* n, uint8_t* base, int64_t blob_bytes, void* stream)` [launch]
- `add_streams_broadcast`:939-943 — `void add_streams_broadcast(const float* h, const float* e, float* R, int64_t n_embd, int hc, int n_tok, void* stream)` [launch]
- `ident_hits`:945-949 — `void ident_hits(const int32_t* ids, int n, int32_t* slot, int32_t* dst, int32_t* count, void* stream)` [exit/abort-on-error,launch]
- `map_ids`:952-956 — `void map_ids(int32_t* ids, const int32_t* table, int n, void* stream)` [launch]
- `row_top_prob`:958-961 — `void row_top_prob(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void* stream)` [launch]
- `mtp_take_row_kernel`:964-974 — `__global__ void mtp_take_row_kernel(float* R, long long rs, float* inj, long long is, float* mixed, long long ms, const int32_t* __restrict__ row_dev)`
- `mtp_take_row`:977-984 — `void mtp_take_row(float* R, int64_t R_stride, float* inj, int64_t inj_stride, float* mixed, int64_t mixed_stride, const int32_t* row_dev, void* stream` [launch]
- `mtp_chain_keep`:989-1003 — `__device__ bool mtp_chain_keep(const float* hist, float p, int j, const int32_t* th_bits)`
- `mtp_draft_cond_kernel`:1009-1016 — `__global__ void mtp_draft_cond_kernel(CondHandles hs, int n, const float* __restrict__ probs, const int32_t* __restrict__ row, const int32_t* __restri`
- `mtp_draft_cond`:1019-1027 — `bool mtp_draft_cond(const unsigned long long* h, int n, const float* probs, const int32_t* row, const int32_t* th_bits, void* stream, const float* his` [exit/abort-on-error,launch]
- `mtp_stage_kernel`:1041-1053 — `__global__ void mtp_stage_kernel(MtpStageArgs a)`
- `mtp_stage`:1056-1070 — `void mtp_stage(const MtpStageSeg* segs, int n_segs, float* f_dst, const float* f_src, int64_t n_f, void* stream)` [exit/abort-on-error,launch]
- `mtp_step_end_kernel`:1074-1091 — `__global__ void mtp_step_end_kernel(const int32_t* __restrict__ ids, const int32_t* __restrict__ row_dev, int32_t* __restrict__ tok_dst, int32_t* out,` [HIP/CUDA-branch]
- `mtp_step_end`:1094-1107 — `bool mtp_step_end(const int32_t* ids, const int32_t* row_dev, int32_t* tok_dst, int32_t* out, int j, const float* probs, float* out_p, const unsigned ` [exit/abort-on-error,launch,HIP/CUDA-branch]
- `window_ids_kernel`:1110-1120 — `__global__ void window_ids_kernel(int32_t* steps, int window, int32_t* ids, long long stride)`
- `window_ids`:1123-1126 — `void window_ids(int32_t* steps, int n, int window, int32_t* ids, int64_t ids_stride, void* stream)` [launch]
- `dense_steps`:1128-1132 — `void dense_steps(const int32_t* cells, int n, int32_t* steps, void* stream)` [launch]
- `gdn_conv_l2_multi`:1134-1143 — `void gdn_conv_l2_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels, int qk_heads, float eps, int n_tok, void* ` [exit/abort-on-error]
- `gdn_conv_l2_seg`:1145-1154 — `void gdn_conv_l2_seg(const SegRow* rows, size_t hist_off, const float* qkv, const float* conv_w, float* h, int channels, int qk_heads, float eps, int ` [exit/abort-on-error]
- `gdn_step_norm_seg`:1156-1170 — `void gdn_step_norm_seg(const SegRow* rows, size_t state_off, const float* h, int conv_channels, const float* gate, const float* beta, const float* z, ` [exit/abort-on-error]
- `gdn_commit_layers_seg`:1172-1177 — `void gdn_commit_layers_seg(const GdnCommitSeg& a, void* stream, int blocks)` [launch]
- `gdn_commit_begin`:1179-1182 — `void gdn_commit_begin(CommitCtl* ctl, const int32_t* epoch, uint32_t* begun, void* stream)` [launch]
- `gdn_commit_layers_dyn`:1184-1190 — `void gdn_commit_layers_dyn(const GdnCommitLayers& a, CommitCtl* ctl, void* stream, int blocks)` [launch]
- `gdn_commit_finish`:1192-1198 — `void gdn_commit_finish(const GdnCommitLayers& a, CommitCtl* ctl, void* stream, int blocks)` [launch]
- `gdn_commit_lazy`:1201-1208 — `void gdn_commit_lazy(const GdnCommitLayers& a, CommitCtl* ctl, int must_layers, const uint32_t* stop, uint32_t stop_value, void* stream, int blocks, c` [launch]
- `gdn_commit_lazy_none`:1210-1213 — `bool gdn_commit_lazy_none(CommitCtl* ctl)`
- `gdn_ab_multi_tile`:1216-1237 — `static void gdn_ab_multi_tile(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a, float* gate, float`
- `gdn_ab_multi`:1241-1250 — `void gdn_ab_multi(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a, float* gate, float* beta, int ` [exit/abort-on-error]
- `gdn_step_norm_multi`:1252-1272 — `void gdn_step_norm_multi(float* state, const float* h, int conv_channels, const float* gate, const float* beta, const float* z, const float* gamma, fl` [exit/abort-on-error,launch]
- `resident_plan_kernel`:1275-1281 — `__global__ void __launch_bounds__(kResidentPlanMax) resident_plan_kernel(const int32_t* __restrict__ ids, int n, int k, const int32_t* __restrict__ re`
- `wait_flag_ge_or_kernel`:1282-1286 — `__global__ void wait_flag_ge_or_kernel(const volatile uint32_t* flag, uint32_t value, const volatile uint32_t* skip)`
- `copy_i32_unless_kernel`:1287-1291 — `__global__ void copy_i32_unless_kernel(int32_t* __restrict__ dst, const volatile int32_t* src, int n, const uint32_t* skip, uint32_t value)`
- `copy_or_zero_kernel`:1292-1297 — `__global__ void copy_or_zero_kernel(float4* __restrict__ dst, const volatile float4* src, long long n4, const uint32_t* skip, uint32_t value)`
- `resident_plan`:1300-1306 — `void resident_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert, const uint8_t* cache_base, const unsigned long lo` [launch]
- `wait_flag_ge_or`:1307-1310 — `void wait_flag_ge_or(const uint32_t* flag, uint32_t value, const uint32_t* skip, void* stream)` [launch]
- `copy_i32_from_mapped_unless`:1311-1316 — `void copy_i32_from_mapped_unless(int32_t* dst, const int32_t* src, long long n, const uint32_t* skip, uint32_t value, void* stream)` [launch]
- `copy_or_zero_from_mapped`:1317-1325 — `void copy_or_zero_from_mapped(float* dst, const float* src, long long n, const uint32_t* skip, uint32_t value, void* stream)` [launch]
- `word_copy_list_kernel`:1328-1331 — `__global__ void word_copy_list_kernel(WordCopyList l)`
- `word_copy_list`:1334-1338 — `void word_copy_list(const WordCopyList& l, void* stream)` [launch]
- `embedding_gather_dev`:1340-1347 — `void embedding_gather_dev(const uint8_t* codes, const float* scales, const float* offsets, const int32_t* tokens, int n_tok, int64_t n, int code_bits,` [launch]
- `broadcast_streams`:1349-1353 — `void broadcast_streams(const float* x, float* R, int64_t n_embd, int hc, int n_tok, void* stream)` [launch]
- `copy_indexed`:1355-1359 — `void copy_indexed(float* dst, const float* src, int64_t stride, const int32_t* index, int64_t n, void* stream)` [launch]
- `ple_hist_gather`:1361-1365 — `void ple_hist_gather(float* work, float* const* slots, const SegRow* rows, int64_t n, int n_rows, void* stream)` [launch]
- `ple_hist_scatter`:1367-1371 — `void ple_hist_scatter(float* const* slots, const float* work, const SegRow* rows, int64_t n, int n_rows, void* stream)` [launch]
- `gpu_stamp_kernel`:1374-1382 — `__global__ void gpu_stamp_kernel(unsigned long long* buf, int i)` [HIP/CUDA-branch]

### `src/models/qwen4exp/load/cache_fill.cpp` — 1 functions, 418 lines

- `cache_fill`:14-416 — `int cache_fill(Context& context)` [unchecked-GPU-call]

### `src/models/qwen4exp/load/cache_size.cpp` — 2 functions, 564 lines

- `chain_b_off`:21-26 — `void chain_b_off(Context& context, int dev)`
- `cache_size`:28-562 — `int cache_size(Context& context)` [unchecked-GPU-call]

### `src/models/qwen4exp/load/decode.cpp` — 1 functions, 398 lines

- `decode`:6-396 — `int decode(Context& context)` [unchecked-GPU-call]

### `src/models/qwen4exp/load/dense_i8.cpp` — 1 functions, 56 lines

- `place`:11-54 — `bool DenseI8::place(const basalt::core::ModelFile& mf, basalt::core::WeightTable& wt, uint8_t* block, int64_t lb, int64_t le, bool outside, int dev, v`

### `src/models/qwen4exp/load/dense_i8.hpp` — 12 functions, 125 lines

- Trivial/grouped: `codes_bytes`:29, `scales_bytes`:30, `bytes`:31, `empty`:79, `section`:80, `tensors`:81, `holds`:84 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `layer_of`:40-45 — `static int64_t layer_of(const std::string& name)`
- `open`:49-77 — `bool open(const basalt::core::Json* di, const std::set<std::string>& index_names, std::string& err)`
- `place_plan`:88-97 — `std::vector<Placed> place_plan(int64_t lb, int64_t le, bool outside)`
- `bytes`:98-103 — `uint64_t bytes(int64_t lb, int64_t le, bool outside)`
- `bytes_by_layer`:105-112 — `void bytes_by_layer(int64_t n_layers, std::vector<uint64_t>& per, uint64_t& outside)`

### `src/models/qwen4exp/load/dispatch.cpp` — 1 functions, 236 lines

- `dispatch`:7-234 — `int dispatch(Context& context)`

### `src/models/qwen4exp/load/engine_local.cpp` — 4 functions, 98 lines

- `drive_pool`:13-33 — `void drive_pool(void* user, const float* x_f, const int32_t* ids, const float* weights, int64_t n_embd, int64_t k, float* out)`
- `drive_pool_multi`:36-57 — `void drive_pool_multi(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out, int64_t layer)`
- `drive_pool_split`:59-70 — `void drive_pool_split(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out, int64_t layer)`
- `peer_hot_share_order`:76-96 — `size_t peer_hot_share_order(std::vector<std::pair<int32_t, int32_t>>& profile, double f, size_t& at, size_t& fill)`

### `src/models/qwen4exp/load/engine_local.hpp` — 7 functions, 219 lines

- Trivial/grouped: `joinable`:88, `finished`:89 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `biggest_chunk`:51-60 — `template <class Ok> int64_t biggest_chunk(int64_t ceiling, Ok&& ok)`
- `run`:77-87 — `void run(std::function<void()> fn)`
- `join`:90-96 — `void join()`
- `loop`:97-110 — `private: void loop()`
- `operator`:144-153 — `void operator()`

### `src/models/qwen4exp/load/engine_run.cpp` — 1 functions, 534 lines

- `run_engine`:28-532 — `int run_engine(Options& o, std::vector<program::GpuCard>& chosen_cards)`

### `src/models/qwen4exp/load/helpers.cpp` — 10 functions, 124 lines

- Trivial/grouped: `pcie_frac_for_gbps`:78 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `gib_text`:8-12 — `std::string gib_text(uint64_t bytes)`
- `fatal_start_error`:15-18 — `int fatal_start_error(const std::string& text)`
- `checkpoint_parts`:19-32 — `void checkpoint_parts(const basalt::core::ModelGeometry& g, const basalt::core::SessionState& ss, const std::vector<std::unique_ptr<GpuStage>>& stages`
- `vram_free_note`:35-46 — `std::string vram_free_note()` [discarded-last-error?]
- `for_each_index_name`:49-65 — `bool for_each_index_name(const basalt::core::FileRange& index, const std::function<void(const std::string&)>& f)`
- `argmax`:68-73 — `int argmax(const std::vector<float>& v)`
- `adapt_swaps_for_gbps`:86-89 — `int adapt_swaps_for_gbps(double gbps, int base, int floor)`
- `stream_all_min_for_gbps`:96-100 — `int64_t stream_all_min_for_gbps(double gbps, int64_t base, int64_t cap)`
- `link_gbps`:105-121 — `double link_gbps(bool reproducible, std::string* how)` [discarded-last-error?]

### `src/models/qwen4exp/load/helpers.hpp` — 1 functions, 85 lines

- `resident_stage_swaps`:55-82 — `template <class Swap, class CopyBack, class Wait> bool resident_stage_swaps(basalt::core::FileExpertSource& src, const std::vector<int32_t>& host_res,`

### `src/models/qwen4exp/load/layer_plan.cpp` — 1 functions, 125 lines

- `layer_plan`:7-123 — `int layer_plan(Context& context)`

### `src/models/qwen4exp/load/model.cpp` — 1 functions, 162 lines

- `model`:9-160 — `int model(Context& context)`

### `src/models/qwen4exp/load/peer_deal.hpp` — 2 functions, 52 lines

- `peer_deal_list`:23-33 — `template <class OnMain> PeerDealList peer_deal_list(const std::vector<LayerExpert>& profile, OnMain&& on_main, bool copies)`
- `peer_pick`:42-50 — `inline PeerPick peer_pick(const PeerDealList& d, const std::vector<int>& owner, int card)`

### `src/models/qwen4exp/load/peers.cpp` — 6 functions, 70 lines

- `set_open`:11-17 — `void TierPeers::set_open(const Open& in)`
- `peer_card`:19-22 — `bool TierPeers::peer_card(size_t card, int device, std::string& err)`
- `peer_room`:24-27 — `uint64_t TierPeers::peer_room(size_t card)`
- `peer_spec`:29-39 — `basalt::model::PeerSpec TierPeers::peer_spec()`
- `peer_place`:41-62 — `bool TierPeers::peer_place(const basalt::model::PeerPlacement& p, std::string& err)`
- `peer_main`:64-68 — `std::string TierPeers::peer_main()`

### `src/models/qwen4exp/load/peers.hpp` — 1 functions, 69 lines

- Trivial/grouped: `tier`:53 — short accessor/forward/constant bodies; no issue beyond any flag in findings.

### `src/models/qwen4exp/load/pin_plan.hpp` — 10 functions, 171 lines

- Trivial/grouped: `lend_slots_most`:20, `total`:78 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `checkpoint_blocks`:32-40 — `inline CheckpointBlocks checkpoint_blocks(uint64_t checkpoint_bytes, const std::vector<uint64_t>& parts, uint64_t limit, int64_t prompt_cache, int64_t`
- `checkpoint_topup`:45-51 — `inline uint64_t checkpoint_topup(uint64_t held, uint64_t serve_bytes, uint64_t limit, int64_t prompt_cache, int64_t slots)`
- `ranked_fill`:82-85 — `inline size_t ranked_fill(const std::vector<int64_t>& blobs, size_t from, uint64_t room)`
- `blob_sum`:86-90 — `inline uint64_t blob_sum(const std::vector<int64_t>& blobs, size_t from, size_t to)`
- `pinned_after_cache`:97-119 — `inline PinBytes pinned_after_cache(const PinFacts& f)`
- `late_pin_charge`:124-129 — `inline uint64_t late_pin_charge(const PinFacts& f, const PinBytes& b, uint64_t probe_drop, uint64_t probe_bytes)`
- `max_auto_prefill_chunk`:132-136 — `inline int64_t max_auto_prefill_chunk(size_t card_count, bool experts_in_vram, bool stq_dequant, uint64_t max_blob)`
- `auto_ple_in_ram`:154-169 — `inline bool auto_ple_in_ram(const AutoPleInputs& in)`

### `src/models/qwen4exp/load/prefill.cpp` — 1 functions, 136 lines

- `prefill`:6-134 — `int prefill(Context& context)`

### `src/models/qwen4exp/load/prompt_split.cpp` — 3 functions, 400 lines

- `split_plan`:14-96 — `int split_plan(Context& context)`
- `hc8_widen_into`:102-123 — `bool hc8_widen_into(PromptStage& st, const uint8_t* w_at, const std::set<std::string>& hc8_names, std::string& e)`
- `prompt_split`:126-398 — `int prompt_split(Context& context)`

### `src/models/qwen4exp/load/resident_load.cpp` — 1 functions, 178 lines

- `resident_load`:7-176 — `int resident_load(Context& context)`

### `src/models/qwen4exp/load/resident_plan.cpp` — 1 functions, 351 lines

- `resident_plan`:11-349 — `int resident_plan(Context& context)`

### `src/models/qwen4exp/load/sessions.cpp` — 4 functions, 729 lines

- Trivial/grouped: `reset`:260 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `stage_preflight`:17-37 — `bool stage_preflight(int device, std::string& err)` [discarded-last-error?]
- `elastic_kv_floor`:42-58 — `int64_t elastic_kv_floor(Context& context)` [HIP/CUDA-branch]
- `sessions`:60-727 — `int sessions(Context& context)` [unchecked-GPU-call]

### `src/models/qwen4exp/load/sources.cpp` — 1 functions, 90 lines

- `sources`:6-88 — `int sources(Context& context)` [HIP/CUDA-branch]

### `src/models/qwen4exp/load/split.cpp` — 2 functions, 52 lines

- `split_spec`:16-43 — `basalt::model::SplitSpec LayerSplit::split_spec(const basalt::model::GpuCards& c)`
- `split_place`:45-50 — `bool LayerSplit::split_place(const basalt::model::SplitCut& cut, const std::vector<int>& devices, std::string& err)`

### `src/models/qwen4exp/load/split.hpp` — 2 functions, 48 lines

- Trivial/grouped: `set_open`:35, `split_part`:42 — short accessor/forward/constant bodies; no issue beyond any flag in findings.

### `src/models/qwen4exp/load/split_budget.hpp` — 7 functions, 121 lines

- Trivial/grouped: `slot_fits_vram`:75, `explicit_loan_floor`:92 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `stage_post_cache_bytes`:35-40 — `inline uint64_t stage_post_cache_bytes(const StagePostCache& f)`
- `min_working_cache`:51-72 — `inline MinCache min_working_cache(const std::vector<int64_t>& blobs, uint64_t min_pf_bytes, bool prefill_auto, int64_t lend_pct = kMinLendPct)`
- `stage_cache_shrink_bytes`:81-89 — `inline int64_t stage_cache_shrink_bytes(int64_t cache_bytes, int64_t free_bytes, int64_t want_free_bytes, int& zero_reads)`
- `split_own_prompt_keep`:98-101 — `inline uint64_t split_own_prompt_keep(int vram_reserve_mib)`
- `prompt_oom_advice`:104-119 — `inline std::string prompt_oom_advice(int64_t failed_chunk, bool layer_split, int batch_slots, bool vision_in_engine)`

### `src/models/qwen4exp/load/token_path.cpp` — 1 functions, 342 lines

- `token_path`:8-340 — `int token_path(Context& context)`

### `src/models/qwen4exp/load/vision.cpp` — 1 functions, 237 lines

- `vision`:10-235 — `int vision(Context& context)` [unchecked-GPU-call]

### `src/models/qwen4exp/load/weights.cpp` — 1 functions, 272 lines

- `weights`:14-270 — `int weights(Context& context)`

### `src/models/qwen4exp/load/window_rows.hpp` — 1 functions, 34 lines

- `auto_window_rows`:13-32 — `template<class WindowBytes> inline int auto_window_rows(int batch, int spec, int64_t k_routed, bool batch_windows, bool multi_gpu, int64_t avail_bytes`

### `src/models/qwen4exp/measure/dump_set.cpp` — 1 functions, 74 lines

- `write_host_dumps`:19-72 — `int write_host_dumps(const HostDumpContext& c, std::string& err)`

### `src/models/qwen4exp/measure/gpu_modes.cpp` — 3 functions, 306 lines

- `fail`:24-27 — `int fail(const std::string& text)`
- `arm_stage_timing`:31-62 — `int arm_stage_timing(const Options& o)`
- `run_gpu_modes`:64-304 — `int run_gpu_modes(const GpuModeContext& c)`

### `src/models/qwen4exp/meta.hpp` — 5 functions, 176 lines

- Trivial/grouped: `select_shape`:28 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `shape_of`:16-25 — `inline int shape_of(const core::ModelGeometry& g)`
- `geometry_from_meta`:37-149 — `template <class Meta> inline std::string geometry_from_meta(const Meta& g, core::ModelGeometry& out)`
- `validate_meta`:151-160 — `inline std::string validate_meta(const GgufFile& g)`
- `describe_meta`:162-174 — `inline model::ModelDesc describe_meta(const GgufFile& g)`

### `src/models/qwen4exp/plan/device_main.cpp` — 2 functions, 113 lines

- `human`:15-20 — `static std::string human(uint64_t b)`
- `main`:22-113 — `int main(int argc, char** argv)`

### `src/models/qwen4exp/plan/load_main.cpp` — 1 functions, 152 lines

- `main`:20-152 — `int main(int argc, char** argv)` [exit/abort-on-error]

### `src/models/qwen4exp/plan/plan_main.cpp` — 1 functions, 73 lines

- `main`:14-73 — `int main(int argc, char** argv)` [exit/abort-on-error]

### `src/models/qwen4exp/prefill/ahead.cpp` — 1 functions, 65 lines

- `copy_ahead`:21-63 — `void Prefill::Run::Chunk::copy_ahead(int64_t L)` [unchecked-GPU-call]

### `src/models/qwen4exp/prefill/combine.cpp` — 1 functions, 37 lines

- `finish`:10-35 — `bool Prefill::Run::Chunk::Experts::finish()` [unchecked-GPU-call]

### `src/models/qwen4exp/prefill/common.hpp` — 7 functions, 102 lines

- Trivial/grouped: `Dims`:24, `MAXBLOB`:41, `ahead_slots`:48, `stream_all_min`:56, `ms_since`:77 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `sync_dims`:29-35 — `inline void sync_dims(const core::ModelGeometry& g)`
- `ring_slots`:68-72 — `inline int ring_slots(size_t T)`

### `src/models/qwen4exp/prefill/cpu_experts.cpp` — 3 functions, 168 lines

- `cpu_download`:24-58 — `bool Prefill::Run::Chunk::Experts::Group::cpu_download()` [unchecked-GPU-call]
- `cpu_select`:60-90 — `void Prefill::Run::Chunk::Experts::Group::cpu_select()`
- `cpu_start`:92-166 — `bool Prefill::Run::Chunk::Experts::Group::cpu_start()` [unchecked-GPU-call]

### `src/models/qwen4exp/prefill/draft_kv.cpp` — 1 functions, 208 lines

- `draft_kv`:27-206 — `bool Prefill::draft_kv(core::MtpDrafter& mtp, const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err)` [unchecked-GPU-call]

### `src/models/qwen4exp/prefill/expert_fp16.cpp` — 4 functions, 289 lines

- `prefill_is_gfx12`:16-32 — `bool prefill_is_gfx12()` [HIP/CUDA-branch]
- `prefill_is_gfx11`:34-50 — `bool prefill_is_gfx11()` [HIP/CUDA-branch]
- `resident_blob`:55-59 — `const uint8_t* Prefill::Run::Chunk::Experts::Group::resident_blob(size_t j)`
- `compute_fp16`:61-287 — `bool Prefill::Run::Chunk::Experts::Group::compute_fp16(size_t j, const uint8_t* blob_dev, int slot)` [unchecked-GPU-call]

### `src/models/qwen4exp/prefill/expert_fp4.cpp` — 3 functions, 128 lines

- `fp4_fused`:15-86 — `bool Prefill::Run::Chunk::Experts::fp4_fused()` [unchecked-GPU-call]
- `fp4_flush`:88-113 — `void Prefill::Run::Chunk::Experts::Group::fp4_flush()` [unchecked-GPU-call]
- `compute_fp4`:115-126 — `bool Prefill::Run::Chunk::Experts::Group::compute_fp4(size_t j, const uint8_t* blob_dev, int slot)`

### `src/models/qwen4exp/prefill/expert_fused.cpp` — 1 functions, 70 lines

- `fused`:13-68 — `bool Prefill::Run::Chunk::Experts::fused()` [unchecked-GPU-call]

### `src/models/qwen4exp/prefill/expert_mmq.cpp` — 3 functions, 189 lines

- `prepare_products`:19-86 — `void Prefill::Run::Chunk::Experts::Group::prepare_products()` [unchecked-GPU-call,HIP/CUDA-branch]
- `flush`:88-113 — `void Prefill::Run::Chunk::Experts::Group::flush()` [unchecked-GPU-call]
- `compute_mmq`:115-187 — `bool Prefill::Run::Chunk::Experts::Group::compute_mmq(size_t j, const uint8_t* blob_dev, int slot)` [unchecked-GPU-call]

### `src/models/qwen4exp/prefill/expert_mx8.cpp` — 4 functions, 144 lines

- `mx8_products`:20-56 — `void mx8_products(const Mx8Ptrs& p, const mxfp8::BlobTable& t, const int32_t* bounds, int64_t max_rows, const int32_t* src, int64_t tokens, int64_t ro`
- `mx8_flat`:60-112 — `bool Prefill::Run::Chunk::Experts::mx8_flat()` [unchecked-GPU-call]
- `mx8_flush`:114-131 — `void Prefill::Run::Chunk::Experts::Group::mx8_flush()` [unchecked-GPU-call]
- `compute_mx8`:133-142 — `bool Prefill::Run::Chunk::Experts::Group::compute_mx8(size_t j, const uint8_t* blob_dev, int slot)`

### `src/models/qwen4exp/prefill/expert_stream.cpp` — 5 functions, 179 lines

- `remote_blob`:17-21 — `const uint8_t* Prefill::Run::remote_blob(int64_t l, int32_t e)`
- `other_card`:23-31 — `const uint8_t* Prefill::Run::Chunk::Experts::Group::other_card(int32_t e)`
- `start_staging`:34-67 — `bool Prefill::Run::Chunk::Experts::Group::start_staging()`
- `stage_one`:69-108 — `bool Prefill::Run::Chunk::Experts::Group::stage_one(size_t j)` [unchecked-GPU-call]
- `walk`:110-177 — `bool Prefill::Run::Chunk::Experts::Group::walk()` [unchecked-GPU-call]

### `src/models/qwen4exp/prefill/experts.cpp` — 3 functions, 57 lines

- `execute`:12-32 — `bool Prefill::Run::Chunk::Experts::execute()`
- `execute`:34-41 — `bool Prefill::Run::Chunk::Experts::Group::execute()`
- `compute`:45-55 — `bool Prefill::Run::Chunk::Experts::Group::compute(size_t j, const uint8_t* blob_dev, int slot)`

### `src/models/qwen4exp/prefill/experts.hpp` — 7 functions, 257 lines

- Trivial/grouped: `wait_issued`:32, `give_back`:33, `copy_ahead`:34, `remote_blob`:35, `wait_issued`:144, `give_back`:145, `remote_blob`:146 — short accessor/forward/constant bodies; no issue beyond any flag in findings.

### `src/models/qwen4exp/prefill/gdn.cpp` — 1 functions, 58 lines

- `gdn`:11-56 — `bool Prefill::Run::Chunk::gdn(const core::LayerView& v)`

### `src/models/qwen4exp/prefill/gemm.cu` — 64 functions, 3705 lines

- Trivial/grouped: `note`:51, `th_at`:70, `th_cp_commit`:76, `th_cp_wait`:77, `th_ldsm4`:78, `th_cp_commit`:93, `th_cp_wait`:94, `blocks_of`:3665, `swiglu_pair_f16`:3701 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `ck`:43-48 — `void ck(cublasStatus_t s, const char* what)` [exit/abort-on-error]
- `th_cp16`:72-75 — `__device__ __forceinline__ void th_cp16(void* smem, const void* gmem, bool valid)`
- `th_mma`:81-87 — `template <bool F16> __device__ __forceinline__ void th_mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)`
- `th_cp16`:89-92 — `__device__ __forceinline__ void th_cp16(void* smem, const void* gmem, bool valid)`
- `th_ldsm4`:95-100 — `__device__ __forceinline__ void th_ldsm4(uint32_t (&r)[4], const void* smem)`
- `th_mma`:101-113 — `template <bool F16> __device__ __forceinline__ void th_mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)`
- `thin_kernel`:123-407 — `template <bool F16> __global__ void __launch_bounds__(128) thin_kernel(const uint16_t* __restrict__ X, const __grid_constant__ ThinSegs sg, int T, int` [HIP/CUDA-branch]
- `thin_fits`:410-413 — `bool thin_fits(const uint16_t* X, const uint16_t* W, int64_t N, int64_t K, float beta)`
- `thin`:415-420 — `void thin(bool f16, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, float beta, cudaStream_t s)`
- `thin_launch`:421-433 — `void thin_launch(bool f16, const uint16_t* X, ThinSegs& sg, int64_t T, int64_t K, float beta, cudaStream_t s)` [exit/abort-on-error,discarded-last-error?,launch]
- `lds_barrier_gfx11`:436-443 — `static __device__ __forceinline__ void lds_barrier_gfx11()` [HIP/CUDA-branch]
- `wmma_splitk_reduce_kernel`:1093-1129 — `template <int SK> __global__ void __launch_bounds__(256) wmma_splitk_reduce_kernel(const float* __restrict__ part, float* __restrict__ Y, int T, int N`
- `hip_cu_count`:1134-1147 — `static int hip_cu_count(int dev)`
- `launch_wmma_gfx11`:1149-1215 — `template <bool IsBF16> static void launch_wmma_gfx11(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, flo` [launch]
- `hip_is_gfx11`:1217-1228 — `bool hip_is_gfx11(int dev)`
- `hip_is_gfx12`:1230-1241 — `bool hip_is_gfx12(int dev)`
- `hip_is_gfx103`:1243-1255 — `bool hip_is_gfx103(int dev)`
- `gfx103_load4`:1257-1296 — `template <bool IsBF16> __device__ __forceinline__ void gfx103_load4(const uint16_t* p, int64_t rem_k, bool aligned8, float out[4])`
- `launch_f16_tiled_gfx103`:1896-1924 — `template <bool IsBF16> void launch_f16_tiled_gfx103(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, floa` [launch]
- `f16_fallback_gfx103_kernel`:1926-1950 — `template <bool IsBF16> __global__ void f16_fallback_gfx103_kernel(const uint16_t* __restrict__ X, const uint16_t* __restrict__ W, float* __restrict__ `
- `hip_lt_t_bucket`:1969-1974 — `static int hip_lt_t_bucket(int64_t T)`
- `hip_lt_gemm`:1976-2048 — `void hip_lt_gemm(cublasLtHandle_t lt, cudaDataType_t dt, int64_t N, int64_t T, int64_t K, const void* W, const void* X, float* Y, int64_t ldy, float b` [exit/abort-on-error]
- `pinned`:2087-2151 — `Pinned& pinned(int type, int64_t N, int64_t K, int64_t ldy, size_t ws)`
- `pinned_layouts`:2154-2170 — `PinnedWidth pinned_layouts(Pinned& p, cublasLtHandle_t lt, int device, int type, int64_t N, int64_t K, int64_t T, int64_t ldy)`
- `warn_width_fallback`:2174-2181 — `void warn_width_fallback(Pinned& p, int64_t T, int64_t N, int64_t K)`
- `ple_warm_gate`:2184-2187 — `detail::PleWarmGate& ple_warm_gate()`
- `prepare_handle`:2191-2282 — `bool Gemm::prepare_handle(std::string& err)` [unchecked-GPU-call,HIP/CUDA-branch]
- `warm_ple_products`:2284-2338 — `void Gemm::warm_ple_products(int64_t rows)` [unchecked-GPU-call,discarded-last-error?,HIP/CUDA-branch]
- `init_external`:2352-2384 — `bool Gemm::init_external(void* stream, uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes, std::string& err)` [HIP/CUDA-branch]
- `rebind`:2386-2394 — `void Gemm::rebind(uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes)` [HIP/CUDA-branch]
- `init`:2396-2432 — `bool Gemm::init(void* stream, int64_t scratch_elems, std::string& err)` [HIP/CUDA-branch]
- `bf16`:2434-2439 — `void Gemm::bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, float beta)`
- `product`:2441-2494 — `void Gemm::product(int type, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, float beta, const char* wha` [HIP/CUDA-branch]
- `i8_multi`:2496-2509 — `void Gemm::i8_multi(const uint16_t* X, int x_type, int64_t T, int64_t K, const I8Out* outs, int n, prefill::i8::Epilogue epi)` [exit/abort-on-error]
- `bind_i8`:2511-2514 — `void Gemm::bind_i8(void* plane, size_t bytes)`
- `i8`:2516-2520 — `void Gemm::i8(const uint16_t* X, int x_type, const void* codes, const void* scales, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, float beta`
- `bf16_w`:2522-2544 — `void Gemm::bf16_w(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy)` [exit/abort-on-error]
- `bf16_multi`:2546-2568 — `void Gemm::bf16_multi(const uint16_t* X, const BF16Seg* segs, int n, int64_t T, int64_t K)` [exit/abort-on-error,discarded-last-error?]
- `bf16_rows`:2570-2576 — `const uint16_t* Gemm::bf16_rows(const uint16_t* W, int64_t N, int64_t K)`
- `f16`:2578-2583 — `void Gemm::f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, float beta)`
- `pack4_fp8_e4m3_f32`:2604-2607 — `__device__ __forceinline__ uint32_t pack4_fp8_e4m3_f32(float a0, float a1, float a2, float a3)`
- `quant16_f16_to_fp8`:2609-2621 — `__device__ __forceinline__ uint4 quant16_f16_to_fp8(uint4 r0, uint4 r1, float inv)`
- `amax8_f16`:2623-2629 — `__device__ __forceinline__ float amax8_f16(uint4 r)`
- `fp8_wmma_gfx12_grouped_kernel`:2634-2930 — `template<int BM, int BN, int WM, int WN> __global__ void __launch_bounds__(WM * WN * 32) fp8_wmma_gfx12_grouped_kernel(Fp8W128GroupDevArgs args, int N` [HIP/CUDA-branch]
- `f16_grouped`:3275-3475 — `void Gemm::f16_grouped(const F16GroupItem* items, int n, int64_t N, int64_t K)` [launch,HIP/CUDA-branch]
- `fp8_w128_grouped`:3477-3508 — `void Gemm::fp8_w128_grouped(const Fp8W128GroupItem* items, int n, int64_t N, int64_t K)` [launch,HIP/CUDA-branch]
- `fp8_q_w128_grouped`:3510-3543 — `void Gemm::fp8_q_w128_grouped(const Fp8Q128GroupItem* items, int n, int64_t N, int64_t K)` [launch,HIP/CUDA-branch]
- `native`:3545-3566 — `void Gemm::native(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, float beta)` [exit/abort-on-error]
- `q8_act`:3568-3574 — `void Gemm::q8_act(const uint16_t* X, int64_t T, int64_t K)` [exit/abort-on-error]
- `q8_rows`:3576-3590 — `int64_t Gemm::q8_rows(int64_t N, int64_t K)` [exit/abort-on-error]
- `q8_planes`:3592-3598 — `prefill::q8::Segment Gemm::q8_planes(const void* W_blocks, int64_t r0, int64_t n, int64_t K, float* Y, int64_t ldy)`
- `q8_multi`:3600-3637 — `void Gemm::q8_multi(const uint16_t* X, int64_t T, int64_t K, const Q8Out* outs, int n, prefill::q8::Epilogue epi)`
- `narrow_bf16_kernel`:3640-3656 — `template <int Pack> __global__ void narrow_bf16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, int64_t rows, int64_t width, int64_t`
- `swiglu_pair_f16_kernel`:3657-3664 — `__global__ void swiglu_pair_f16_kernel(const uint16_t* __restrict__ g, const uint16_t* __restrict__ u, uint16_t* __restrict__ out, int64_t n)`
- `native_bf16`:3668-3699 — `void Gemm::native_bf16(const uint16_t* X, int ggml_type, const void* W_blocks, uint16_t* Y, int64_t T, int64_t N, int64_t K, int64_t ldy)` [exit/abort-on-error,launch]

### `src/models/qwen4exp/prefill/handoff.cpp` — 1 functions, 63 lines

- `finish`:13-61 — `int Prefill::Run::Chunk::finish()` [unchecked-GPU-call]

### `src/models/qwen4exp/prefill/inputs.cpp` — 1 functions, 123 lines

- `inputs`:18-121 — `bool Prefill::Run::Chunk::inputs()` [unchecked-GPU-call]

### `src/models/qwen4exp/prefill/kernels.cu` — 44 functions, 377 lines

- Trivial/grouped: `gr_up_mix_f8`:137, `hc_read_f8`:140 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `kv_append`:59-65 — `void kv_append(const float* K, const float* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size, uint16_t* k_pool, uint16_t* v_po`
- `kv_append`:66-72 — `void kv_append(const uint16_t* K, const uint16_t* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size, uint16_t* k_pool, uint16_t`
- `to_f16`:73-79 — `void to_f16(const float* x, uint16_t* y, int64_t n, void* stream)`
- `round_f16`:80-86 — `void round_f16(const float* x, float* y, int64_t n, void* stream)`
- `to_bf16`:87-93 — `void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream, uint16_t* ylo)`
- `gr_norm`:94-100 — `void gr_norm(const float* R, const float* w_norm, float eps, float* xn, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo)`
- `gr_norm_rs`:101-107 — `void gr_norm_rs(const float* R, const float* w_norm, float eps, float* rs, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo)`
- `gr_mix_r`:108-114 — `void gr_mix_r(const float* R, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream, uint`
- `gr_up_mix`:115-121 — `bool gr_up_mix(const uint16_t* lo16, const uint16_t* w_up, const float* R, const float* rs, const float* w_norm, float* mixed, uint16_t* mixed16, int6`
- `gr_up_mix_q`:122-128 — `void gr_up_mix_q(const float* lo, int8_t* lq, float* ls, const int8_t* wq, const float* ws, const uint16_t* R, const float* rs, const float* w_norm, f`
- `hc_read`:129-135 — `void hc_read(uint16_t* R, const uint16_t* bo, float* inj, const float* w_norm, const uint16_t* w_inj, float eps, float* rs, uint16_t* xn16, int8_t* xq`
- `r_widen`:143-149 — `void r_widen(uint16_t* R, int64_t n, void* stream)`
- `r_narrow`:150-156 — `void r_narrow(uint16_t* R, int64_t n, void* stream)`
- `gr_mix_r`:157-163 — `void gr_mix_r(const uint16_t* R, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream, u`
- `gr_up_mix`:164-170 — `bool gr_up_mix(const uint16_t* lo16, const uint16_t* w_up, const uint16_t* R, const float* rs, const float* w_norm, float* mixed, uint16_t* mixed16, i`
- `h_to_f_kernel`:172-188 — `__global__ void h_to_f_kernel(const uint16_t* __restrict__ x, float* __restrict__ y, int64_t n)`
- `h_to_f`:190-193 — `void h_to_f(const uint16_t* x, float* y, int64_t n, void* stream)` [launch]
- `warm_prompt_kernels`:194-203 — `void warm_prompt_kernels()` [discarded-last-error?]
- `gr_silu`:204-210 — `void gr_silu(const float* lo, uint16_t* lo16, int64_t T, void* stream, uint16_t* lo16_lo)`
- `gr_mix`:211-217 — `void gr_mix(const float* xn, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo)`
- `gr_write`:218-224 — `void gr_write(uint16_t* R, const uint16_t* bo, const float* inj, int64_t T, void* stream)`
- `gr_broadcast`:225-231 — `void gr_broadcast(const float* e, uint16_t* R, int64_t T, void* stream)`
- `route`:232-238 — `void route(const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert, int64_t k, void* stream, bool norm)`
- `route_count`:239-245 — `void route_count(const int32_t* ids, int64_t n, uint32_t* hist, int n_expert, void* stream)`
- `blob_dequant`:246-252 — `void blob_dequant(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream)`
- `blob_dequant_f16`:253-259 — `void blob_dequant_f16(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream)`
- `swiglu_interleaved`:260-266 — `void swiglu_interleaved(const float* gu, uint16_t* h16, int64_t n, void* stream)`
- `swiglu_interleaved_fp8_grouped`:267-273 — `void swiglu_interleaved_fp8_grouped(const SwigluFp8GroupItem* items, int count, void* stream)`
- `swiglu_interleaved_grouped`:274-280 — `void swiglu_interleaved_grouped(const SwigluGroupItem* items, int count, void* stream)`
- `swiglu_pair_i8`:281-287 — `void swiglu_pair_i8(const uint16_t* g, const uint16_t* u, void* plane, int64_t n, void* stream, int64_t width)`
- `copy_f32_wide`:288-294 — `void copy_f32_wide(float* dst, const float* src, int64_t n, void* stream)`
- `copy_i32`:295-301 — `void copy_i32(int32_t* dst, const int32_t* src, int64_t n, void* stream)`
- `gather_rows16_fp8`:302-308 — `void gather_rows16_fp8(const uint16_t* x16, const int32_t* src, uint8_t* dst_q, float* dst_s, int64_t n, int64_t width, void* stream)`
- `gather_rows16`:309-315 — `void gather_rows16(const uint16_t* x16, const int32_t* src, uint16_t* dst16, int64_t n, int64_t width, void* stream)`
- `moe_combine`:316-322 — `void moe_combine(const float* Dm, const int32_t* slot, const float* w, const uint16_t* shared, const float* sg, uint16_t* bo, int64_t T, int64_t k, vo`
- `moe_combine16`:323-329 — `void moe_combine16(const uint16_t* Dm, const int32_t* slot, const float* w, const uint16_t* shared, const float* sg, uint16_t* bo, int64_t T, int64_t `
- `rms_rows`:330-336 — `void rms_rows(float* x, const float* w, int64_t rows, int64_t cols, int64_t ld, float eps, void* stream)`
- `rope`:337-343 — `void rope(float* x, int64_t T, int64_t heads, int64_t dim, int64_t ld, int64_t pos0, const basalt::kernels::RopeScaling& scaling, void* stream)`
- `norm_rope`:344-352 — `void norm_rope(const float* src, int64_t s_ld, int64_t s_hs, float* dst, int64_t d_ld, int64_t d_hs, const float* w, int64_t T, int64_t heads, int64_t`
- `norm_rope`:353-361 — `void norm_rope(const uint16_t* src, int64_t s_ld, int64_t s_hs, uint16_t* dst, int64_t d_ld, int64_t d_hs, const float* w, int64_t T, int64_t heads, i`
- `split_q`:362-368 — `void split_q(const float* q_full, float* q, int64_t T, void* stream)`
- `gate_attn`:369-375 — `void gate_attn(const float* attn, const float* q_full, uint16_t* out16, int64_t T, void* stream)`

### `src/models/qwen4exp/prefill/kernels_body.inc` — 114 functions, 2066 lines

- Trivial/grouped: `bf_lo`:25, `bfv`:27, `rv`:28, `rv`:29, `rv2`:30, `sigm`:35, `hf`:36, `hf_sat`:40, `blocks_for`:59, `um_at`:165, `ld_el`:1521, `ld_el`:1522, `st_el`:1523, `st_el`:1524 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `warp_sum`:8-12 — `__device__ __forceinline__ float warp_sum(float v)`
- `warp_max`:13-17 — `__device__ __forceinline__ float warp_max(float v)`
- `bf`:18-22 — `__device__ __forceinline__ uint16_t bf(float f)`
- `rv2`:31-34 — `__device__ __forceinline__ float2 rv2(const uint16_t* p)`
- `block_sum`:42-54 — `__device__ float block_sum(float v, float* sh)`
- `check`:55-58 — `void check(const char* what)` [exit/abort-on-error]
- `gr_norm_kernel`:62-78 — `__global__ void gr_norm_kernel(const float* __restrict__ R, const float* __restrict__ w, float eps, float* __restrict__ xn, uint16_t* __restrict__ xn1`
- `gr_norm_rs_kernel`:81-98 — `__global__ void gr_norm_rs_kernel(const float* __restrict__ R, const float* __restrict__ w, float eps, float* __restrict__ rs_out, uint16_t* __restric`
- `gr_mix_r_kernel`:99-121 — `template <class RT> __global__ void gr_mix_r_kernel(const RT* __restrict__ R, const float* __restrict__ rs, const float* __restrict__ w, const float* `
- `um_cp16`:129-137 — `__device__ __forceinline__ void um_cp16(void* smem, const void* gmem, bool valid)` [HIP/CUDA-branch]
- `um_commit`:138-142 — `__device__ __forceinline__ void um_commit()` [HIP/CUDA-branch]
- `um_ldsm4`:143-152 — `__device__ __forceinline__ void um_ldsm4(uint32_t (&r)[4], const void* smem)` [HIP/CUDA-branch]
- `um_mma`:153-162 — `__device__ __forceinline__ void um_mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)` [HIP/CUDA-branch]
- `gr_up_mix_block`:167-442 — `template <class RT> __device__ void gr_up_mix_block(const uint16_t* __restrict__ lo16, const uint16_t* __restrict__ w_up, const RT* __restrict__ R, co` [HIP/CUDA-branch]
- `gr_up_mix_kernel`:443-453 — `template <class RT> __global__ void __launch_bounds__(256, 2) gr_up_mix_kernel(const uint16_t* __restrict__ lo16, const uint16_t* __restrict__ w_up, c`
- `uq_mma`:460-469 — `__device__ __forceinline__ void uq_mma(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)` [HIP/CUDA-branch]
- `uq_mma`:470-479 — `__device__ __forceinline__ void uq_mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)` [HIP/CUDA-branch]
- `um_e4m3_to_f16_bits`:481-489 — `__device__ __forceinline__ uint16_t um_e4m3_to_f16_bits(uint8_t b)`
- `um_e4m3x16_to_f16x16`:490-505 — `__device__ __forceinline__ void um_e4m3x16_to_f16x16(uint4 v, uint16_t* dst)`
- `gr_up_mix_q_kernel`:508-915 — `template <bool F8> __global__ void __launch_bounds__(256, 2) gr_up_mix_q_kernel(const int8_t* __restrict__ lq, const float* __restrict__ ls, const int` [HIP/CUDA-branch]
- `gr_silu_q_kernel`:919-947 — `template <bool F8> __global__ void gr_silu_q_kernel(const float* __restrict__ lo, int8_t* __restrict__ lq, float* __restrict__ ls, int64_t T)`
- `hc_read_kernel`:959-1119 — `template <bool WRITE, bool COMB, bool F8> __global__ void __launch_bounds__(256 * HC) hc_read_kernel(uint16_t* __restrict__ R, const uint16_t* __restr`
- `gr_silu_kernel`:1120-1129 — `__global__ void gr_silu_kernel(const float* __restrict__ lo, uint16_t* __restrict__ lo16, uint16_t* __restrict__ lo16_lo, int64_t n)`
- `gr_mix_kernel`:1130-1150 — `__global__ void gr_mix_kernel(const float* __restrict__ xn, const float* __restrict__ g, float* __restrict__ mixed, uint16_t* __restrict__ mixed16, in`
- `gr_write_kernel`:1152-1158 — `__global__ void gr_write_kernel(uint16_t* __restrict__ R, const uint16_t* __restrict__ bo, const float* __restrict__ inj, int64_t T)`
- `gr_broadcast_kernel`:1159-1164 — `__global__ void gr_broadcast_kernel(const float* __restrict__ e, uint16_t* __restrict__ R, int64_t T)`
- `r_widen_kernel`:1167-1172 — `__global__ void r_widen_kernel(uint16_t* R, int64_t a, int64_t b)`
- `r_narrow_kernel`:1173-1178 — `__global__ void r_narrow_kernel(uint16_t* R, int64_t a, int64_t b)`
- `route_kernel`:1181-1219 — `template <int REG, int KT, bool NORM> __global__ void route_kernel(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ wo`
- `blob_dequant_kernel`:1221-1245 — `template <bool HALF> __global__ void blob_dequant_kernel(const uint8_t* __restrict__ blob, uint16_t* __restrict__ gu16, uint16_t* __restrict__ d16)`
- `swiglu_il_kernel`:1246-1253 — `__global__ void swiglu_il_kernel(const float* __restrict__ gu, uint16_t* __restrict__ h16, int64_t n)`
- `swiglu_il_fp8_grouped_kernel`:1266-1295 — `__global__ void swiglu_il_fp8_grouped_kernel(SwigluIlFp8Batch b, int nkb)` [HIP/CUDA-branch]
- `gather_rows16_fp8_kernel`:1296-1325 — `__global__ void gather_rows16_fp8_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ src, uint8_t* __restrict__ dst_q, float* __restri` [HIP/CUDA-branch]
- `swiglu_il_grouped_kernel`:1327-1347 — `__global__ void swiglu_il_grouped_kernel(SwigluIlBatch b)`
- `swiglu_pair_i8_kernel`:1350-1378 — `__global__ void __launch_bounds__(128) swiglu_pair_i8_kernel(const uint16_t* __restrict__ g, const uint16_t* __restrict__ u, int8_t* __restrict__ code`
- `gather_rows16_kernel`:1379-1386 — `__global__ void gather_rows16_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ src, uint16_t* __restrict__ dst, int64_t n, int64_t w`
- `moe_combine_kernel`:1387-1426 — `template <int KT> __global__ void moe_combine_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot, const float* __restrict__ w, cons` [HIP/CUDA-branch]
- `moe_combine_dyn_kernel`:1428-1437 — `__global__ void moe_combine_dyn_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot, const float* __restrict__ w, const uint16_t* __`
- `moe_combine16_kernel`:1440-1480 — `template <int KT> __global__ void moe_combine16_kernel(const uint16_t* __restrict__ Dm, const int32_t* __restrict__ slot, const float* __restrict__ w,` [HIP/CUDA-branch]
- `rms_rows_kernel`:1483-1491 — `__global__ void rms_rows_kernel(float* __restrict__ x, const float* __restrict__ w, int64_t cols, int64_t ld, float eps)`
- `rope_kernel`:1495-1515 — `template <bool TAB> __global__ void rope_kernel(float* __restrict__ x, int64_t heads, int64_t dim, int64_t ld, int64_t pos0, float theta_scale, float `
- `norm_rope_kernel`:1525-1569 — `template <bool TAB, class ST, class DT> __global__ void norm_rope_kernel(const ST* src, int64_t s_ld, int64_t s_hs, DT* dst, int64_t d_ld, int64_t d_h`
- `split_q_kernel`:1570-1575 — `__global__ void split_q_kernel(const float* __restrict__ qf, float* __restrict__ q, int64_t T)`
- `gate_attn_kernel`:1576-1582 — `__global__ void gate_attn_kernel(const float* __restrict__ a, const float* __restrict__ qf, uint16_t* __restrict__ o16, int64_t T)`
- `kv_append_kernel`:1586-1631 — `template <class KT> __global__ void kv_append_kernel(const KT* __restrict__ K, const KT* __restrict__ V, int64_t pos0, const int32_t* __restrict__ tab`
- `to_f16_kernel`:1632-1635 — `__global__ void to_f16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n)`
- `round_f16_kernel`:1636-1639 — `__global__ void round_f16_kernel(const float* __restrict__ x, float* __restrict__ y, int64_t n)`
- `to_bf16_kernel`:1640-1647 — `__global__ void to_bf16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, uint16_t* __restrict__ ylo, int64_t n)`
- `kv_append_t`:1651-1660 — `template <class KT> void kv_append_t(const KT* K, const KT* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size, uint16_t* k_pool` [launch]
- `kv_append`:1661-1665 — `void kv_append(const float* K, const float* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size, uint16_t* k_pool, uint16_t* v_po`
- `kv_append`:1666-1670 — `void kv_append(const uint16_t* K, const uint16_t* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size, uint16_t* k_pool, uint16_t`
- `to_f16`:1671-1675 — `void to_f16(const float* x, uint16_t* y, int64_t n, void* stream)` [launch]
- `round_f16`:1676-1680 — `void round_f16(const float* x, float* y, int64_t n, void* stream)` [launch]
- `to_bf16`:1681-1685 — `void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream, uint16_t* ylo)` [launch]
- `gr_norm`:1687-1691 — `void gr_norm(const float* R, const float* w_norm, float eps, float* xn, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo)` [launch]
- `gr_norm_rs`:1692-1696 — `void gr_norm_rs(const float* R, const float* w_norm, float eps, float* rs, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo)` [launch]
- `gr_mix_r_t`:1697-1703 — `template <class RT> void gr_mix_r_t(const RT* R, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16, int64_t T,` [launch]
- `gr_mix_r`:1704-1707 — `void gr_mix_r(const float* R, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream, uint`
- `gr_mix_r`:1708-1711 — `void gr_mix_r(const uint16_t* R, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream, u`
- `gr_up_mix_t`:1712-1732 — `template <class RT> bool gr_up_mix_t(const uint16_t* lo16, const uint16_t* w_up, const RT* R, const float* rs, const float* w_norm, float* mixed, uint` [launch,HIP/CUDA-branch]
- `gr_up_mix`:1733-1736 — `bool gr_up_mix(const uint16_t* lo16, const uint16_t* w_up, const float* R, const float* rs, const float* w_norm, float* mixed, uint16_t* mixed16, int6`
- `gr_up_mix`:1737-1740 — `bool gr_up_mix(const uint16_t* lo16, const uint16_t* w_up, const uint16_t* R, const float* rs, const float* w_norm, float* mixed, uint16_t* mixed16, i`
- `gr_up_mix_q_t`:1741-1760 — `template <bool F8> void gr_up_mix_q_t(const float* lo, int8_t* lq, float* ls, const int8_t* wq, const void* ws, const uint16_t* R, const float* rs, co` [launch,HIP/CUDA-branch]
- `gr_up_mix_q`:1761-1764 — `void gr_up_mix_q(const float* lo, int8_t* lq, float* ls, const int8_t* wq, const float* ws, const uint16_t* R, const float* rs, const float* w_norm, f`
- `gr_up_mix_f8`:1765-1769 — `void gr_up_mix_f8(const float* lo, uint8_t* lq, float* ls, const uint8_t* wq, const uint16_t* ws, const uint16_t* R, const float* rs, const float* w_n`
- `hc_read_t`:1770-1782 — `template <bool F8> void hc_read_t(uint16_t* R, const uint16_t* bo, float* inj, const float* w_norm, const uint16_t* w_inj, float eps, float* rs, uint1` [launch]
- `hc_read`:1783-1786 — `void hc_read(uint16_t* R, const uint16_t* bo, float* inj, const float* w_norm, const uint16_t* w_inj, float eps, float* rs, uint16_t* xn16, int8_t* xq`
- `hc_read_f8`:1787-1790 — `void hc_read_f8(uint16_t* R, const uint16_t* bo, float* inj, const float* w_norm, const uint16_t* w_inj, float eps, float* rs, uint8_t* xq, float* xs,`
- `gr_silu`:1791-1794 — `void gr_silu(const float* lo, uint16_t* lo16, int64_t T, void* stream, uint16_t* lo16_lo)` [launch]
- `gr_mix`:1795-1799 — `void gr_mix(const float* xn, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo)` [launch]
- `gr_write`:1800-1803 — `void gr_write(uint16_t* R, const uint16_t* bo, const float* inj, int64_t T, void* stream)` [launch]
- `gr_broadcast`:1804-1807 — `void gr_broadcast(const float* e, uint16_t* R, int64_t T, void* stream)` [launch]
- `r_widen`:1808-1814 — `void r_widen(uint16_t* R, int64_t n, void* stream)` [launch]
- `r_narrow`:1815-1823 — `void r_narrow(uint16_t* R, int64_t n, void* stream)` [launch]
- `route_k`:1824-1833 — `template <int KT> static bool route_k(const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert, void* stream, bool norm)` [launch]
- `route`:1834-1840 — `void route(const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert, int64_t k, void* stream, bool norm)`
- `route_count_kernel`:1841-1846 — `__global__ void route_count_kernel(const int32_t* __restrict__ ids, int64_t n, uint32_t* __restrict__ hist, int n_expert)`
- `route_count`:1847-1850 — `void route_count(const int32_t* ids, int64_t n, uint32_t* hist, int n_expert, void* stream)` [launch]
- `blob_dequant`:1851-1854 — `void blob_dequant(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream)` [launch]
- `blob_dequant_f16`:1855-1858 — `void blob_dequant_f16(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream)` [launch]
- `swiglu_interleaved`:1859-1863 — `void swiglu_interleaved(const float* gu, uint16_t* h16, int64_t n, void* stream)` [launch]
- `swiglu_interleaved_grouped`:1864-1880 — `void swiglu_interleaved_grouped(const SwigluGroupItem* items, int count, void* stream)` [launch]
- `swiglu_pair_i8`:1881-1887 — `void swiglu_pair_i8(const uint16_t* g, const uint16_t* u, void* plane, int64_t n, void* stream, int64_t width)` [launch]
- `copy_i32_kernel`:1889-1892 — `__global__ void copy_i32_kernel(int32_t* __restrict__ dst, const int32_t* __restrict__ src, int64_t n)`
- `copy_f4_kernel`:1895-1898 — `__global__ void copy_f4_kernel(float4* __restrict__ dst, const float4* __restrict__ src, int64_t n4)`
- `copy_f32_wide`:1900-1906 — `void copy_f32_wide(float* dst, const float* src, int64_t n, void* stream)` [launch]
- `copy_i32`:1907-1912 — `void copy_i32(int32_t* dst, const int32_t* src, int64_t n, void* stream)` [launch]
- `gather_rows16`:1913-1917 — `void gather_rows16(const uint16_t* x16, const int32_t* src, uint16_t* dst16, int64_t n, int64_t width, void* stream)` [launch]
- `swiglu_interleaved_fp8_grouped`:1918-1940 — `void swiglu_interleaved_fp8_grouped(const SwigluFp8GroupItem* items, int count, void* stream)` [launch,HIP/CUDA-branch]
- `gather_rows16_fp8`:1941-1951 — `void gather_rows16_fp8(const uint16_t* x16, const int32_t* src, uint8_t* dst_q, float* dst_s, int64_t n, int64_t width, void* stream)` [launch,HIP/CUDA-branch]
- `is_gfx11_or_gfx12_host`:1953-1964 — `static bool is_gfx11_or_gfx12_host()`
- `moe_combine`:1966-1979 — `void moe_combine(const float* Dm, const int32_t* slot, const float* w, const uint16_t* shared, const float* sg, uint16_t* bo, int64_t T, int64_t k, vo` [launch,HIP/CUDA-branch]
- `moe_combine16`:1980-1993 — `void moe_combine16(const uint16_t* Dm, const int32_t* slot, const float* w, const uint16_t* shared, const float* sg, uint16_t* bo, int64_t T, int64_t ` [exit/abort-on-error,launch,HIP/CUDA-branch]
- `rms_rows`:1994-1998 — `void rms_rows(float* x, const float* w, int64_t rows, int64_t cols, int64_t ld, float eps, void* stream)` [launch]
- `rope`:1999-2019 — `void rope(float* x, int64_t T, int64_t heads, int64_t dim, int64_t ld, int64_t pos0, const basalt::kernels::RopeScaling& scaling, void* stream)` [exit/abort-on-error,launch]
- `norm_rope_t`:2020-2046 — `template <class ST, class DT> void norm_rope_t(const ST* src, int64_t s_ld, int64_t s_hs, DT* dst, int64_t d_ld, int64_t d_hs, const float* w, int64_t` [exit/abort-on-error,launch]
- `norm_rope`:2047-2051 — `void norm_rope(const float* src, int64_t s_ld, int64_t s_hs, float* dst, int64_t d_ld, int64_t d_hs, const float* w, int64_t T, int64_t heads, int64_t`
- `norm_rope`:2052-2056 — `void norm_rope(const uint16_t* src, int64_t s_ld, int64_t s_hs, uint16_t* dst, int64_t d_ld, int64_t d_hs, const float* w, int64_t T, int64_t heads, i`
- `split_q`:2057-2060 — `void split_q(const float* q_full, float* q, int64_t T, void* stream)` [launch]
- `gate_attn`:2061-2064 — `void gate_attn(const float* attn, const float* q_full, uint16_t* out16, int64_t T, void* stream)` [launch]

### `src/models/qwen4exp/prefill/layer.cpp` — 3 functions, 247 lines

- `hc_read_ok`:17-23 — `static bool hc_read_ok(const core::WeightRef* wn, const core::WeightRef* wi, const std::string& name, std::string& err)`
- `qsa_reads_fp16_only`:26-33 — `static bool qsa_reads_fp16_only(const core::LayerView& v)`
- `layer`:35-245 — `bool Prefill::Run::Chunk::layer(int64_t l)`

### `src/models/qwen4exp/prefill/layout.cpp` — 42 functions, 655 lines

- Trivial/grouped: `native_floats`:103, `grp_scales`:211, `fused_layout`:217, `fp4_x_bytes`:235, `chunk`:554, `set_pinned_share`:556, `set_stream_all_min`:565, `set_cpu_pool`:566, `set_cpu_share`:567, `set_ring_depth`:568, `ring_depth`:569, `pinned_share`:570, `ring_slots_for`:653 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `fused_ring`:45-58 — `bool fused_ring()`
- `take_stage`:61-81 — `void take_stage(Alloc& o, const core::SessionState& ss, const basalt::kernels::QsaShapes& s, basalt::kernels::KvHostPools& st, bool& ok)`
- `pools_of`:82-88 — `basalt::kernels::QsaAttnPools pools_of(const basalt::kernels::KvHostPools& h, const int32_t* table)`
- `act_plane_bytes`:99-102 — `size_t act_plane_bytes(size_t T, bool native_dense)`
- `gdn_set_bytes`:104-110 — `uint64_t gdn_set_bytes(size_t T, bool native_dense)`
- `hc_set_bytes`:115-124 — `uint64_t hc_set_bytes(size_t T, bool hc_bf16, uint64_t moe_bytes)`
- `qsa_bf16_layout`:128-132 — `bool qsa_bf16_layout(const core::SessionState& ss, const basalt::kernels::QsaShapes& s, int64_t cap)`
- `qsa_attn_bytes`:138-144 — `uint64_t qsa_attn_bytes(size_t T, int64_t max_blocks, bool bf)`
- `qsa_set_bytes`:145-163 — `uint64_t qsa_set_bytes(size_t T, int64_t cap, int64_t max_blocks, int64_t sel_batch, int64_t attn_batch, const basalt::kernels::QsaShapes& s, bool bf)`
- `mmq_plan`:164-209 — `const MmqPlan& mmq_plan()` [exit/abort-on-error]
- `fp4_pack`:225-234 — `bool fp4_pack()`
- `fp4_h_bytes`:238-241 — `size_t fp4_h_bytes(size_t rows)`
- `fp4_every_layer`:243-255 — `bool fp4_every_layer()`
- `fp4_fused_layout`:258-261 — `bool fp4_fused_layout(size_t T, bool src)`
- `group_rows_cap`:265-268 — `size_t group_rows_cap(size_t T)`
- `dm_floats`:271-276 — `size_t dm_floats(size_t T, bool fp4_fused)`
- `moe_bufs_mmq`:277-306 — `MoeBufs moe_bufs_mmq(size_t T, int64_t n_expert, bool fused, bool fp4_fused)`
- `mx8_bufs`:308-313 — `MoeBufs mx8_bufs(size_t T, int64_t n_expert)`
- `mx8_ptrs`:314-324 — `Mx8Ptrs mx8_ptrs(void* xq, float* h, void* hq, void* gu, int64_t T)`
- `moe_bufs`:325-332 — `MoeBufs moe_bufs(size_t T, int64_t n_expert, bool fused, bool fp4_fused)`
- `fp4_ptrs`:333-345 — `Fp4Ptrs fp4_ptrs(void* xq, void* hq, int64_t T, int64_t )`
- `fp4_fused_ptrs`:346-360 — `Fp4FusedPtrs fp4_fused_ptrs(void* xq, void* hq, void* gu, int64_t T, int64_t n_expert)`
- `moe_set_bytes`:361-380 — `uint64_t moe_set_bytes(size_t T, int64_t n_expert, bool fused, bool fp4_fused)`
- `default_dq_slots`:384-393 — `int default_dq_slots()`
- `carve`:395-527 — `bool Prefill::carve(size_t T, void* alloc)`
- `relayout`:529-552 — `bool Prefill::relayout(int64_t chunk, void* borrow, uint64_t borrow_bytes, std::string& err)`
- `mixed32`:557-563 — `float* Prefill::Impl::mixed32(int64_t T, void* stream)`
- `bytes_needed`:574-615 — `uint64_t Prefill::bytes_needed(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk)`
- `layout_fits`:617-651 — `bool Prefill::layout_fits(const core::ModelGeometry& g, core::SessionState& ss, int64_t chunk, bool with_source, uint64_t* used, uint64_t* capacity)`

### `src/models/qwen4exp/prefill/layout.hpp` — 2 functions, 120 lines

- Trivial/grouped: `al256`:73 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `take`:23-37 — `template <typename T> T* take(size_t n, bool& ok)`

### `src/models/qwen4exp/prefill/lifecycle.cpp` — 5 functions, 212 lines

- Trivial/grouped: `Prefill`:23 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `reset`:26-30 — `void Prefill::reset()`
- `release`:32-70 — `void Prefill::release()`
- `set_session`:72-78 — `void Prefill::set_session(core::SessionState& ss)`
- `init`:80-207 — `bool Prefill::init(const core::WeightTable& wt, const core::ModelGeometry& g, core::SessionState& ss, core::ExpertSource* src, const core::ExpertCache`

### `src/models/qwen4exp/prefill/moe_fused.cu` — 32 functions, 462 lines

- Trivial/grouped: `smem_bytes`:56, `perm32`:61, `tiles_at`:67, `cp16`:174, `cp4`:177, `cp_commit`:180, `cp_wait`:181, `cp_commit`:195, `cp_wait`:196, `blocks`:368, `built`:410, `available`:411, `enabled`:413, `requested`:414, `act_bytes`:416, `group_bytes`:417 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `ck`:37-42 — `void ck(cudaError_t e, const char* what)` [exit/abort-on-error]
- `tables`:68-72 — `Tables tables(void* scratch, int n_expert)`
- `quant_act_kernel`:75-99 — `__global__ void quant_act_kernel(const float* __restrict__ x, int64_t nblk, uint8_t* __restrict__ xa)`
- `count_kernel`:102-113 — `__global__ void count_kernel(const int32_t* __restrict__ ids, int64_t n, int E, int32_t* __restrict__ cnt)`
- `block_excl_sum`:116-140 — `__device__ int block_excl_sum(int v, int* total, int* sh)`
- `scan_kernel`:143-159 — `__global__ void scan_kernel(Tables tb, int E)`
- `place_kernel`:161-170 — `__global__ void place_kernel(const int32_t* __restrict__ ids, int64_t n, int k, int E, Tables tb, int32_t* __restrict__ slot, int32_t* __restrict__ sr`
- `mma_s8`:182-185 — `__device__ __forceinline__ void mma_s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)`
- `cp16`:187-190 — `__device__ __forceinline__ void cp16(void* dst, const void* src)`
- `cp4`:191-194 — `__device__ __forceinline__ void cp4(void* dst, const void* src)`
- `mma_s8`:198-202 — `__device__ __forceinline__ void mma_s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)`
- `expert_kernel`:211-366 — `template <bool GU> __global__ void __launch_bounds__(THREADS, 1) expert_kernel(const Batch b, const Tables tb, const uint8_t* __restrict__ act, const ` [HIP/CUDA-branch]
- `dev_info`:377-406 — `const DevInfo& dev_info()`
- `quantize_act`:421-426 — `void quantize_act(const float* x, int64_t rows, int64_t cols, void* xa, void* stream)` [launch]
- `group`:428-444 — `void group(const int32_t* ids, int64_t n, int k, int n_expert, void* scratch, int32_t* slot, int32_t* src, void* stream)` [exit/abort-on-error,launch]
- `experts`:446-460 — `void experts(const Batch& b, int n_expert, int64_t n, const void* scratch, const void* xa, const int32_t* src, void* ha, float* dm, void* stream)` [launch]

### `src/models/qwen4exp/prefill/moe_fused_iq.cu` — 62 functions, 1200 lines

- Trivial/grouped: `tile_rows`:76, `weight_rows`:77, `per16`:94, `tiles_at`:109, `cp16`:136, `cp_commit`:139, `pf_l2`:140, `cp_wait`:141, `dotf`:150, `ldsm4`:151, `cp_commit`:159, `pf_l2`:160, `cp_wait`:161, `dotf`:172, `ld16`:182, `ld32`:183, `half_at`:184, `lds16`:334, `ksign_nib`:342, `v2_dsf`:660, `blocks`:962, `gu_covered`:1071, `d_covered`:1074, `v2_gu_covered`:1100, `v2_d_covered`:1103, `native_v2_override`:1120, `native_v2_ready`:1121, `native_v2_covers`:1122 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `ck`:61-66 — `void ck(cudaError_t e, const char* what)` [exit/abort-on-error]
- `block_bytes`:90-93 — `__host__ __device__ constexpr int block_bytes(int t)`
- `grid_bytes`:95-98 — `__host__ __device__ constexpr int grid_bytes(int t)`
- `smem_bytes`:99-102 — `__host__ __device__ constexpr size_t smem_bytes(int t, int ww, int tu = -1)`
- `tables`:110-114 — `Tables tables(void* scratch, int n_expert)`
- `quant_act_nat_kernel`:117-132 — `__global__ void quant_act_nat_kernel(const float* __restrict__ x, int64_t nblk, uint8_t* __restrict__ xa)`
- `mma32`:142-145 — `__device__ __forceinline__ void mma32(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)`
- `mma16`:146-149 — `__device__ __forceinline__ void mma16(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0)`
- `cp16`:155-158 — `__device__ __forceinline__ void cp16(void* dst, const void* src)`
- `mma32`:162-166 — `__device__ __forceinline__ void mma32(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)`
- `mma16`:167-171 — `__device__ __forceinline__ void mma16(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0)`
- `ldsm4`:173-178 — `__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p)`
- `unpack_ksigns`:186-190 — `__device__ __forceinline__ uint32_t unpack_ksigns(uint32_t v)`
- `signed8`:192-196 — `__device__ __forceinline__ void signed8(uint32_t gx, uint32_t gy, uint32_t s, uint32_t& qx, uint32_t& qy)`
- `table16`:198-209 — `__device__ __forceinline__ void table16(uint32_t q4, const uint32_t (&t)[4], uint32_t& lo, uint32_t& hi)`
- `load_unit`:213-238 — `template <int T> __device__ __forceinline__ void load_unit(const uint8_t* bp, int ib, uint32_t (&w)[5])`
- `convert`:241-309 — `template <int T> __device__ __forceinline__ void convert(const uint32_t (&w)[5], const uint8_t* grid, const uint32_t (&kv)[4], uint32_t (&q)[8], float`
- `grid_src`:311-318 — `template <int T> __device__ __forceinline__ const void* grid_src()`
- `cp4`:321-328 — `__device__ __forceinline__ void cp4(void* dst, const void* src)` [HIP/CUDA-branch]
- `lds32_2a`:330-333 — `__device__ __forceinline__ uint32_t lds32_2a(const uint8_t* sm, uint32_t off)`
- `signed4`:337-340 — `__device__ __forceinline__ uint32_t signed4(uint32_t gw, uint32_t nib)`
- `v2_dec`:349-404 — `template <int WT> __device__ __forceinline__ void v2_dec(const uint8_t* sm, uint32_t ro, int ib, uint32_t t, const uint32_t* grid, const uint32_t (&kv`
- `v2_kernel`:692-960 — `template <int WT, bool GU> __global__ void __launch_bounds__(V2_THREADS, 1) v2_kernel(const Batch b, const NativeGeom geo, const Tables tb, const uint` [HIP/CUDA-branch]
- `setup_v2`:994-1008 — `template <int WT, bool GU> bool setup_v2(int& occ)`
- `dev_info`:1010-1034 — `const DevInfo& dev_info()` [discarded-last-error?]
- `v2_wanted`:1038-1041 — `bool v2_wanted()`
- `v2_occ`:1043-1063 — `int v2_occ()` [discarded-last-error?]
- `v2_counters`:1065-1069 — `int* v2_counters(const void* scratch, int64_t n, int n_expert)`
- `mix_covered`:1085-1092 — `bool mix_covered(int tg, int tu)`
- `launch_v2`:1094-1099 — `template <int WT, bool GU> void launch_v2(unsigned grid, const Batch& b, const NativeGeom& g, const Tables& tb, const void* act, const int32_t* src, v` [launch]
- `pick_ww`:1107-1110 — `int pick_ww(int64_t n, int n_expert)`
- `native_supported`:1114-1118 — `bool native_supported(int gu_type, int d_type, int up_type)`
- `quantize_act_native`:1126-1131 — `void quantize_act_native(const float* x, int64_t rows, int64_t cols, void* xa, void* stream)` [launch]
- `experts_native`:1133-1198 — `void experts_native(const Batch& b, const NativeGeom& g_in, int n_expert, int64_t n, const void* scratch, const void* xa, const int32_t* src, void* ha` [exit/abort-on-error]

### `src/models/qwen4exp/prefill/peer.cpp` — 9 functions, 120 lines

- Trivial/grouped: `set_ring_peer`:22, `set_peer_share`:33, `peer_routed_rows_max`:34 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `set_ring_remote`:26-31 — `void Prefill::set_ring_remote(const int32_t* res, const core::ExpertCache* cache, int device)`
- `set_stage`:36-45 — `void Prefill::set_stage(int64_t layer_begin, int64_t layer_end, Prefill* next)`
- `share_dims`:49-64 — `static PeerShare::Dims share_dims(int64_t Tp, int64_t G, const MmqPlan& mp)`
- `peer_tokens`:68-73 — `static int64_t peer_tokens(int64_t chunk, int dev)`
- `peer_bytes`:75-79 — `uint64_t Prefill::peer_bytes(int64_t chunk, int peer_dev)`
- `set_peer`:81-118 — `bool Prefill::set_peer(core::PeerExperts* peer, std::string& err)` [discarded-last-error?]

### `src/models/qwen4exp/prefill/peer.hpp` — 5 functions, 123 lines

- Trivial/grouped: `peer_down_at`:42 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `must`:49-54 — `static void must(cudaError_t e, const char* what)` [exit/abort-on-error]
- `setup`:62-79 — `bool setup(int peer_dev, size_t blob_bytes)` [discarded-last-error?]
- `copy`:81-92 — `void copy(void* dst, const void* src, size_t nbytes, cudaStream_t copy_stream)`
- `release`:93-119 — `void release()` [unchecked-GPU-call]

### `src/models/qwen4exp/prefill/peer_experts.cpp` — 1 functions, 74 lines

- `peer_experts`:16-72 — `bool Prefill::Run::Chunk::Experts::Group::peer_experts()` [unchecked-GPU-call]

### `src/models/qwen4exp/prefill/pipeline.cpp` — 5 functions, 76 lines

- Trivial/grouped: `hand_buffer`:12, `hand_rows`:14 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `reserve_hand_off`:16-32 — `bool Prefill::reserve_hand_off(int64_t rows, std::string& err)` [discarded-last-error?]
- `drain_pipeline`:34-53 — `bool Prefill::drain_pipeline(std::string& err)`
- `run`:55-74 — `bool Prefill::run(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err)`

### `src/models/qwen4exp/prefill/ple.cpp` — 4 functions, 163 lines

- `ple_gather`:21-35 — `bool Prefill::Run::ple_gather(int64_t c0, int buf, std::string& e)`
- `ple_land`:38-102 — `bool Prefill::Run::Chunk::ple_land(bool side)` [unchecked-GPU-call]
- `ple_layer`:104-111 — `bool Prefill::Run::Chunk::ple_layer(int64_t l)`
- `ple_rows`:113-161 — `bool Prefill::Run::Chunk::ple_rows()`

### `src/models/qwen4exp/prefill/ple_warm.hpp` — 5 functions, 101 lines

- `mul_size`:28-32 — `inline bool mul_size(uint64_t a, uint64_t b, size_t& out)`
- `add_size`:34-38 — `inline bool add_size(size_t a, size_t b, size_t& out)`
- `ple_warm_plan`:41-65 — `inline bool ple_warm_plan(int64_t rows, int64_t embd, int64_t hc_dim, PleWarmPlan& out)`
- `ple_warm_fits`:68-71 — `inline bool ple_warm_fits(size_t free_bytes, size_t need_bytes, size_t headroom_bytes = kPleWarmHeadroomBytes)`
- `try_schedule`:75-94 — `public: template <class QueryFree, class Launch> bool try_schedule(int dev, int64_t rows, int64_t embd, int64_t hc_dim, QueryFree query_free, Launch l`

### `src/models/qwen4exp/prefill/projection.cpp` — 4 functions, 99 lines

- `up_mix`:16-23 — `template <class RT> void up_mix(Gemm& gm, const uint16_t* w_up, const uint16_t* lo16, float* gated, const RT* R, const float* rs, const float* w_norm,`
- `need`:29-33 — `const core::WeightRef* need(const core::LayerView& v, const char* suffix, std::string& err)`
- `dense_proj`:34-84 — `bool dense_proj(Gemm& gm, bool native, const core::LayerView& v, const uint16_t* X, int64_t T, std::initializer_list<DenseOut> outs, std::string& err,`
- `bf16_proj`:85-95 — `bool bf16_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name, std::string& err, int64_t ldy)`

### `src/models/qwen4exp/prefill/qsa.cpp` — 2 functions, 360 lines

- `qsa`:32-335 — `bool Prefill::Run::Chunk::qsa(const core::LayerView& v)` [unchecked-GPU-call]
- `log_two_pass_counts`:337-358 — `void log_two_pass_counts(cudaStream_t cs)`

### `src/models/qwen4exp/prefill/routing.cpp` — 2 functions, 150 lines

- `moe`:18-68 — `bool Prefill::Run::Chunk::moe(int64_t l, const core::LayerView& v)`
- `group`:70-148 — `bool Prefill::Run::Chunk::Experts::Group::group()` [unchecked-GPU-call]

### `src/models/qwen4exp/prefill/run.cpp` — 4 functions, 114 lines

- `run_impl`:17-21 — `bool Prefill::run_impl(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err)`
- `execute`:23-62 — `bool Prefill::Run::execute()`
- `finish`:64-83 — `bool Prefill::Run::finish()`
- `execute`:85-112 — `bool Prefill::Run::Chunk::execute()`

### `src/models/qwen4exp/prefill/run.hpp` — 4 functions, 183 lines

- Trivial/grouped: `chunk_len`:37, `remote_blob`:93, `wait_issued`:96 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `give_back`:99-103 — `void give_back(size_t upto)`

### `src/models/qwen4exp/prefill/shared_expert.cpp` — 1 functions, 33 lines

- `shared_expert`:10-31 — `bool Prefill::Run::Chunk::shared_expert(const core::LayerView& v, const core::WeightRef* wgi, const core::WeightRef* wsg, const core::WeightRef* wsu, `

### `src/models/qwen4exp/prefill/staging.hpp` — 9 functions, 202 lines

- `init`:64-81 — `bool init(size_t blob_bytes, int nthreads)`
- `work`:93-132 — `void work()` [unchecked-GPU-call]
- `read_file`:133-143 — `static bool read_file(const Job& jb, uint8_t* dst)`
- `claim`:144-152 — `int claim(uint32_t g)`
- `start`:154-174 — `void start(std::vector<Job>&& js)`
- `wait`:176-179 — `const uint8_t* wait(int j)`
- `issued_one`:181-184 — `void issued_one(int j, cudaStream_t copy)` [unchecked-GPU-call]
- `finish`:186-190 — `void finish()`
- `make_job`:193-199 — `inline Stager::Job make_job(core::ExpertSource& src, int64_t l, int32_t e, const uint8_t* b, size_t bytes)`

### `src/models/qwen4exp/prefill/statistics.cpp` — 3 functions, 70 lines

- `route_hist_reset`:17-35 — `void Prefill::route_hist_reset()` [unchecked-GPU-call]
- `route_hist_take`:37-52 — `bool Prefill::route_hist_take(std::vector<uint32_t>& out, int64_t& tokens)` [unchecked-GPU-call]
- `set_ple_warm`:54-68 — `void Prefill::set_ple_warm(const int64_t* tokens, int64_t run_pos0, int64_t from, int64_t to)`

### `src/models/qwen4exp/prefill/stream.cpp` — 2 functions, 155 lines

- `publish_route`:20-35 — `bool Prefill::Run::Chunk::publish_route(int64_t layer)` [unchecked-GPU-call]
- `start_stream`:37-153 — `bool Prefill::Run::Chunk::start_stream()` [unchecked-GPU-call]

### `src/models/qwen4exp/prefill/stream_copy.hpp` — 1 functions, 36 lines

- `skip`:15-29 — `public: template<class WaitForSlot, class RecordedLayer, class ReadyCounts> bool skip(const StreamEntry& entry, bool has_snapshot, bool slot_live, Wai`

### `src/models/qwen4exp/prefill/tap.hpp` — 2 functions, 26 lines

- Trivial/grouped: `output_hc_bf16_scratch`:22 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `last_layer_tap_slot`:13-18 — `inline int last_layer_tap_slot(int64_t l, int64_t n_layers, const std::vector<int>& df_layers)`

### `src/models/qwen4exp/serve/admission.hpp` — 1 functions, 24 lines

- Trivial/grouped: `admission_floor_slots`:20 — short accessor/forward/constant bodies; no issue beyond any flag in findings.

### `src/models/qwen4exp/serve/batch.cpp` — 9 functions, 397 lines

- Trivial/grouped: `commit_settle`:356 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `row_hash`:12-19 — `uint64_t Engine::row_hash(int c, int t)`
- `round_begin`:24-195 — `bool Engine::round_begin(int running, std::string& e)`
- `slot_windows`:200-203 — `bool Engine::slot_windows(Session* const* ss, const basalt::model::DecodeRequest* reqs, int n, std::string& e)`
- `slot_windows_s0`:205-306 — `bool Engine::slot_windows_s0(Session* const* ss, const basalt::model::DecodeRequest* reqs, int n, int c, WinArgs& w, std::string& e)`
- `slot_windows_s1`:309-333 — `bool Engine::slot_windows_s1(WinArgs& w, std::string& e)`
- `measure_link`:335-353 — `void Engine::measure_link(int c)`
- `commit_settle`:360-368 — `bool Engine::commit_settle(int c, std::string& e)`
- `window_parts`:370-395 — `bool Engine::window_parts(basalt::core::WindowParts& p)`

### `src/models/qwen4exp/serve/commands.cpp` — 10 functions, 251 lines

- `gpu_slots`:14-21 — `int64_t Engine::gpu_slots()`
- `cards_experts`:24-33 — `std::vector<basalt::model::ModelSession::CardExperts> Engine::cards_experts()`
- `lookup_counts`:35-38 — `basalt::program::serve::LookupCounts Engine::lookup_counts()`
- `expert_map`:41-71 — `bool Engine::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed)`
- `sleep_cache`:73-132 — `bool Engine::sleep_cache(bool down, int64_t& slots_now, std::string& verr)`
- `vram_reserve`:134-138 — `bool Engine::vram_reserve(int64_t mib, int64_t& slots_now, std::string& e)`
- `at_exit`:186-195 — `void Engine::at_exit()`
- `info_words`:198-231 — `std::string Engine::info_words()`
- `init`:235-243 — `int Engine::init()`
- `run`:245-249 — `int run(Context& context)`

### `src/models/qwen4exp/serve/engine.hpp` — 15 functions, 752 lines

- Trivial/grouped: `Engine`:157, `draft_table`:161, `reserves`:227, `grid`:354, `mrope_cells`:372, `vis_rope_offset`:374, `home_dev`:399, `chain`:450, `stage_chain`:454, `bool`:531, `pool_headroom`:645, `solo`:647, `draft_cells`:648, `lookup_counts_now`:731 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `ba_join`:515-518 — `void ba_join()`

### `src/models/qwen4exp/serve/kv.cpp` — 36 functions, 889 lines

- Trivial/grouped: `min_loan_chunk`:81, `kv_ceiling`:183, `cache_regrow`:332, `kv_fit`:523, `resident_peers`:752, `graph_room`:756, `kv_release`:857 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `repro_budget`:14-17 — `std::optional<int64_t> Engine::repro_budget(int side)`
- `repro_prompt_note`:20-27 — `void Engine::repro_prompt_note(const basalt::core::ExpertCache* cache, uint64_t bytes)`
- `tracked_kv_vram`:29-54 — `int64_t Engine::tracked_kv_vram(int side)`
- `kv_vram_room`:56-66 — `int64_t Engine::kv_vram_room(int side, int64_t live_free, int64_t reserve)`
- `read_kv_vram_room`:68-78 — `int64_t Engine::read_kv_vram_room(int side, int64_t reserve)` [discarded-last-error?]
- `cache_floor_slots`:87-90 — `int64_t Engine::cache_floor_slots()`
- `lend_floor_slots`:94-99 — `int64_t Engine::lend_floor_slots(const PfPart& p, int64_t chunk, const basalt::core::ExpertCache& cache)`
- `split_floor_slots`:104-107 — `int64_t Engine::split_floor_slots()`
- `cache_floor_slots_side`:111-119 — `int64_t Engine::cache_floor_slots_side(const KvSide& sd)`
- `kv_side`:124-133 — `Engine::KvSide Engine::kv_side(int k)`
- `kv_ceiling_side`:140-167 — `basalt::program::KvCeiling Engine::kv_ceiling_side(const KvSide& sd, int64_t cap)`
- `kv_ceiling_fit`:170-181 — `basalt::program::KvCeiling Engine::kv_ceiling_fit()`
- `kv_ceiling_note`:186-192 — `void Engine::kv_ceiling_note()`
- `move_routed_below`:199-259 — `bool Engine::move_routed_below(int64_t first, const char* why, std::string& e, const std::vector<serve_loans::LentEntry>* lent_out)`
- `pipe_land`:261-272 — `bool Engine::pipe_land(std::string& e)`
- `kv_drain`:274-297 — `bool Engine::kv_drain(std::string& e)`
- `pipe_give_back`:300-327 — `bool Engine::pipe_give_back(std::string& e)` [unchecked-GPU-call]
- `cache_regrow_side`:334-405 — `bool Engine::cache_regrow_side(const KvSide& sd, std::string& e)`
- `peer_take`:411-477 — `bool Engine::peer_take(const std::vector<int32_t>& off, std::string& e)`
- `peer_due_lent`:481-497 — `void Engine::peer_due_lent(std::vector<std::pair<int32_t, int32_t>>& lent)`
- `peer_due_apply`:500-518 — `bool Engine::peer_due_apply(std::string& e)`
- `kv_fit_side`:527-721 — `bool Engine::kv_fit_side(const KvSide& sd, basalt::core::SessionState& s, int64_t cells, std::string& e, bool shrink, int64_t min_cells)`
- `side_all_resident`:724-727 — `bool Engine::side_all_resident(const KvSide& sd)`
- `pipe_experts_home`:730-736 — `bool Engine::pipe_experts_home()`
- `peers_with_cells`:738-745 — `int Engine::peers_with_cells(const KvSide& sd, const basalt::core::SessionState& self)`
- `resident_peers_side`:747-750 — `int Engine::resident_peers_side(const KvSide& sd, const basalt::core::SessionState& self)`
- `graph_room_side`:760-844 — `bool Engine::graph_room_side(const KvSide& sd, uint64_t bytes, std::string& e, const char* what, const basalt::core::SessionState* self)`
- `df_rings`:846-855 — `bool Engine::df_rings(int b, std::string& e)`
- `kv_release_side`:861-887 — `bool Engine::kv_release_side(const KvSide& sd, basalt::core::SessionState& s, int64_t cells, std::string& e, bool regrow, bool to_zero)`

### `src/models/qwen4exp/serve/loan_moves.cpp` — 8 functions, 79 lines

- Trivial/grouped: `loan_return_batch_end`:15, `own_buffers_fit`:75 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `split_loan`:9-13 — `LoanSplit split_loan(const std::vector<LentEntry>& lent, int64_t first)`
- `order_loan_return`:19-29 — `void order_loan_return(std::vector<LentEntry>& entries, const std::vector<uint32_t>& hist, const std::vector<int32_t>& profile)`
- `begin`:31-36 — `void LoanReturnState::begin(std::vector<LentEntry> lent, size_t n_experts)`
- `clear`:38-42 — `void LoanReturnState::clear()`
- `publish_loan_return`:44-50 — `void publish_loan_return(const std::vector<LentEntry>& entries, size_t published, size_t landed, std::vector<int32_t>& residency)`
- `plan_routed_trades`:52-73 — `int64_t plan_routed_trades(const float* use, const int32_t* slot, const uint8_t* in_ram, const uint8_t* lent_out, int32_t n, int64_t first, std::vecto`

### `src/models/qwen4exp/serve/loan_moves.hpp` — 3 functions, 103 lines

- Trivial/grouped: `active`:44, `reserves`:45 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `finish`:50-78 — `template <class Events, class Upload> std::optional<size_t> finish(bool wait, Events& events, std::vector<int32_t>& residency, Upload upload)`

### `src/models/qwen4exp/serve/loans.cpp` — 6 functions, 81 lines

- Trivial/grouped: `chunk_list`:51 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `cache_slots_for`:19-31 — `int64_t cache_slots_for(const basalt::core::ExpertCache& xc, uint64_t need)`
- `lend_slots`:33-36 — `int64_t lend_slots(const basalt::core::ExpertCache& xc, const basalt::core::ModelGeometry& g, const basalt::core::SessionState& ss, int64_t cells)`
- `request_chunk`:38-44 — `int64_t request_chunk(int64_t tokens, int64_t max_chunk)`
- `one_card_chunks`:46-49 — `std::pair<int64_t, int64_t> one_card_chunks(int64_t tokens, int64_t cap, bool head_ok, bool auto_fit)`
- `plan_lend`:55-79 — `int64_t plan_lend(int64_t& chunk, const basalt::core::ExpertCache& xc, const basalt::core::ModelGeometry& g, const basalt::core::SessionState& ss, boo`

### `src/models/qwen4exp/serve/memory.cpp` — 5 functions, 300 lines

- `loan_plan`:12-27 — `int32_t Engine::loan_plan(const PfPart& p, int64_t live, int64_t& chunk)`
- `relend`:29-49 — `void Engine::relend()`
- `home_given_up`:54-95 — `bool Engine::home_given_up(int64_t live, std::string& e)`
- `vram_command`:100-271 — `bool Engine::vram_command(const std::string& cmd, std::string& e, bool for_sleep, std::string* reply)`
- `init_memory`:273-298 — `int Engine::init_memory()`

### `src/models/qwen4exp/serve/pipe_gate.hpp` — 6 functions, 72 lines

- `open`:17-22 — `public: void open()`
- `enter`:24-28 — `void enter()`
- `close`:30-37 — `void close()`
- `entered_here`:39-42 — `bool entered_here()`
- `land`:45-52 — `bool land(std::chrono::milliseconds limit)`
- `experts_home`:65-70 — `inline bool experts_home(const std::vector<int32_t>& res, int64_t lo, int64_t hi)`

### `src/models/qwen4exp/serve/prompt.cpp` — 5 functions, 379 lines

- Trivial/grouped: `part_slots`:15 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `part_bytes`:19-24 — `uint64_t Engine::part_bytes(const PfPart& p, int32_t first)`
- `init_prompt_paths`:29-52 — `int Engine::init_prompt_paths()`
- `split_region`:57-67 — `bool Engine::split_region(PromptStage& st, int64_t cells, int64_t chunk, int64_t l0, int64_t l1, uint8_t*& w_at, uint8_t*& s_at, uint8_t*& b_at)`
- `init_prompt`:69-377 — `int Engine::init_prompt()`

### `src/models/qwen4exp/serve/prompt_read.cpp` — 19 functions, 709 lines

- Trivial/grouped: `LoanEvents`:25, `failed`:28 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `remember`:29-33 — `void remember(cudaError_t status)` [discarded-last-error?]
- `query`:35-48 — `serve_loans::LoanEvent query(size_t batch)`
- `join`:50-65 — `void join()`
- `refill_issue`:75-85 — `bool PromptRead::refill_issue(PfPart& p, std::string& e, bool assign)`
- `refill_wait`:87-93 — `bool PromptRead::refill_wait(PfPart& p, std::string& e)`
- `refill_one`:95-161 — `bool PromptRead::refill_one(PfPart& p, std::string& e)`
- `free_own`:166-176 — `void PromptRead::free_own(PfPart& p)`
- `refill`:180-196 — `bool PromptRead::refill(std::string& e)`
- `begin_loan_return`:198-255 — `bool Engine::begin_loan_return(PfPart& p, const std::vector<uint32_t>& hist)`
- `copy_loan_batches`:257-294 — `void Engine::copy_loan_batches(const std::vector<const uint8_t*>& blobs)` [discarded-last-error?]
- `finish_loan_return`:296-334 — `bool Engine::finish_loan_return(bool wait, std::string& e)` [discarded-last-error?]
- `read_room_wanted`:338-356 — `uint64_t Engine::read_room_wanted(int64_t tokens)` [discarded-last-error?]
- `lend`:362-561 — `bool PromptRead::lend(int64_t tokens, std::string& e, int64_t chunk, int64_t head)`
- `read`:564-664 — `bool PromptRead::read(int64_t a0, int64_t b0, const std::function<void(int64_t)>& progress, std::string& e)`
- `read_part`:667-674 — `bool PromptRead::read_part(int64_t a0, int64_t b0, std::string& e)`
- `release_kept_own`:676-698 — `void Engine::release_kept_own()`
- `finish`:700-707 — `bool PromptRead::finish(const std::vector<uint32_t>& hist, std::string& e, bool release_own)`

### `src/models/qwen4exp/serve/prompt_split.cpp` — 2 functions, 403 lines

- `split_plan`:9-55 — `PromptRead::SplitPlan PromptRead::split_plan(int64_t a0, int64_t b0, const char* no_split)`
- `read_split`:62-401 — `bool PromptRead::read_split(int64_t a0, int64_t b0, const SplitPlan& plan, bool& ran, std::string& e)`

### `src/models/qwen4exp/serve/reading_claims.hpp` — 5 functions, 68 lines

- Trivial/grouped: `set_keep`:56 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `claim`:17-24 — `public: bool claim(int slot)`
- `finish`:26-29 — `void finish(int slot)`
- `empty`:31-34 — `bool empty()`
- `reclaim_if_no_read`:39-45 — `template<typename Take> bool reclaim_if_no_read(Take&& take)`

### `src/models/qwen4exp/serve/serve.cpp` — 14 functions, 377 lines

- Trivial/grouped: `desc`:26, `attach`:31 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `plan`:27-30 — `basalt::model::Result plan(const basalt::model::LoadRequest&, basalt::core::LoadPlan&, std::vector<std::unique_ptr<basalt::model::ModelSession>>&)`
- `init_slots`:41-76 — `int Engine::init_slots()`
- `warm_host_planned_graphs`:80-99 — `void Engine::warm_host_planned_graphs()`
- `warm_pipe_graphs`:101-162 — `void Engine::warm_pipe_graphs()` [unchecked-GPU-call]
- `warm_batch_graphs`:164-203 — `void Engine::warm_batch_graphs()` [unchecked-GPU-call]
- `warm_prompt_path`:205-252 — `void Engine::warm_prompt_path(Session& s)` [unchecked-GPU-call]
- `state_kv_ceiling`:257-271 — `void Engine::state_kv_ceiling()`
- `init_repro_stage_budgets`:274-294 — `void Engine::init_repro_stage_budgets()` [discarded-last-error?]
- `init_repro_kv_budget`:296-311 — `void Engine::init_repro_kv_budget()` [discarded-last-error?]
- `prepare`:313-321 — `basalt::model::Result Session::prepare()`
- `serve`:323-352 — `int Engine::serve()`
- `batch_check`:355-375 — `int Engine::batch_check(basalt::model::Started& started)`

### `src/models/qwen4exp/serve/session.cpp` — 72 functions, 727 lines

- Trivial/grouped: `routed_experts`:63, `batch_context`:92, `batch_shared`:93, `batch_stream`:94, `split_pipeline_overlap_check`:131, `batch_stream_stage0`:134, `batch_stream_stage1`:135, `batch_reserve_stage1`:141, `batch_draw`:182, `kv_back`:504, `kv_trim`:506, `kv_pool_line`:508, `kv_bytes`:510, `kv_room_wanted`:512, `prompt_room_wanted`:514, `kv_room_take`:516, `kv_ceiling`:518, `take_vram_line`:519, `running_bytes`:521, `cells_bytes`:535, `save_cells`:559, `copies_cells`:594, `streams_cells`:613, `prefill_window_rows`:642, `experts_by_card`:719, `expert_map`:721, `info_words`:725 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `sort_small`:16-24 — `template <class Less> void sort_small(int* v, int n, Less less)`
- `reset`:27-36 — `void Session::reset()`
- `round_rows`:44-51 — `int Session::round_rows(int slots)`
- `window_rows_class`:56-61 — `int Session::window_rows_class(int rows)`
- `batch_rows`:68-71 — `int Session::batch_rows()`
- `batch_capacity`:74-77 — `int Session::batch_capacity()`
- `max_window`:78-84 — `int Session::max_window()`
- `prompt_fold_window`:87-91 — `int Session::prompt_fold_window()`
- `batch_reserve`:97-100 — `bool Session::batch_reserve(const basalt::model::DecodeRequest& r, std::string& err)`
- `batch_forward`:102-110 — `bool Session::batch_forward(const basalt::model::BatchView& v, std::string& err)`
- `batch_take`:112-115 — `void Session::batch_take(const basalt::model::BatchView& v, int i)`
- `batch_stage0_capable`:123-129 — `bool Session::batch_stage0_capable()`
- `batch_reserve_stage0`:136-140 — `bool Session::batch_reserve_stage0(const basalt::model::DecodeRequest& r, std::string& err)`
- `batch_forward_stage0`:144-167 — `bool Session::batch_forward_stage0(const basalt::model::BatchView& v, std::string& err)`
- `batch_forward_stage1`:168-179 — `bool Session::batch_forward_stage1(const basalt::model::BatchView&, std::string& err)`
- `decode_window`:186-200 — `Result Session::decode_window(const basalt::model::DecodeRequest& r)`
- `decode_kept`:204-257 — `Result Session::decode_kept(basalt::model::ModelSession* const* sessions, const int* kept, int n)`
- `draft_begin`:259-263 — `Result Session::draft_begin(int32_t anchor, int64_t pos, int n)`
- `draft_batch`:268-436 — `Result Session::draft_batch(basalt::model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int*, int count)`
- `draft_end`:439-451 — `Result Session::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&)`
- `own_window`:454-464 — `int Session::own_window(const float* chance, int n)`
- `row_logprobs`:466-471 — `Result Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out)`
- `copy_logits`:473-477 — `Result Session::copy_logits(int row, float* out)`
- `resample_row`:479-491 — `Result Session::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token)`
- `set_logit_bias`:494-500 — `Result Session::set_logit_bias(const float* bias)`
- `running_state`:523-527 — `Result Session::running_state(int64_t pos, bool save, basalt::core::RunningState& s)`
- `running_restored`:529-533 — `Result Session::running_restored(int64_t pos, const uint8_t* head)`
- `cells_capture_bytes`:537-557 — `size_t Session::cells_capture_bytes(int64_t positions, const basalt::core::ConversationKvReuse* reuse)`
- `park_cells_bytes`:563-566 — `size_t Session::park_cells_bytes(int64_t positions, size_t& full_segments)`
- `park_prefault_sizes`:568-572 — `std::vector<size_t> Session::park_prefault_sizes(int64_t positions)`
- `save_park_cells`:574-579 — `Result Session::save_park_cells(std::vector<basalt::core::ConversationKv>& kv, int64_t positions, basalt::core::ConversationSegmentPool* pool)`
- `save_reusing_cells`:581-586 — `Result Session::save_reusing_cells(std::vector<basalt::core::ConversationKv>& kv, int64_t positions, basalt::core::ConversationKvReuse& reuse, size_t*`
- `restore_cells`:588-592 — `Result Session::restore_cells(const std::vector<basalt::core::ConversationKv>& kv, int64_t positions)`
- `can_copy_cells_from`:598-602 — `bool Session::can_copy_cells_from(const basalt::model::ModelSession& from, int64_t positions)`
- `copy_cells_from`:604-610 — `Result Session::copy_cells_from(basalt::model::ModelSession& from, int64_t positions)`
- `cells_source`:615-620 — `Result Session::cells_source(std::vector<basalt::core::ConversationKvSource>& kv, int64_t positions)`
- `restore_cells_read`:622-628 — `Result Session::restore_cells_read(const std::vector<basalt::core::ConversationKv>& shapes, basalt::core::ConversationKvRead& kv, int64_t positions)`
- `set_history`:630-633 — `Result Session::set_history(const int32_t* tokens, int64_t n)`
- `prefill_chunk`:648-665 — `Result Session::prefill_chunk(const basalt::model::PrefillRequest& r)`
- `end_prompt`:667-681 — `void Session::end_prompt()`
- `round_begin`:683-688 — `Result Session::round_begin(int running)`
- `decode_adapt_stats`:690-693 — `basalt::core::DecodeHostTiming::AdaptStats Session::decode_adapt_stats()`
- `set_low_memory`:697-701 — `Result Session::set_low_memory(bool low, int64_t& expert_slots)`
- `set_vram_reserve`:703-707 — `Result Session::set_vram_reserve(int64_t mib, int64_t& expert_slots)`
- `expert_counts`:709-717 — `Session::ExpertCounts Session::expert_counts()`

### `src/models/qwen4exp/serve/session.hpp` — 21 functions, 159 lines

- Trivial/grouped: `slot`:14, `admissions_follow`:19, `prefill_alone_rows`:21, `prefill_beside_rows`:22, `prefill_between_min_rows`:23, `prefill_mixed_images`:24, `prefill_mixed_chunk_rows`:25, `timed_windows`:31, `measured_rounds`:32, `full_draft_windows`:33, `copy_drafts`:40, `set_draft_launch_hook`:42, `set_control_vector`:51, `window_parts`:52, `slot_logit_bias`:53, `reuses_restored_cells`:70, `disk_row_cells`:87, `batch_name`:109, `batch_stage`:115, `batch_captured`:119, `solo_now`:154 — short accessor/forward/constant bodies; no issue beyond any flag in findings.

### `src/models/qwen4exp/serve/slot_read.hpp` — 2 functions, 34 lines

- `slot_read_with_mrope`:9-20 — `template <class SetSlotTable, class WindowRead, class PromptReader> bool slot_read_with_mrope(bool window, bool own_table, SetSlotTable set_slot_table`
- `drafter_prefill_at_base`:26-32 — `template <class SetTable, class Prefill> bool drafter_prefill_at_base(int32_t slot_off, SetTable set_table, Prefill prefill)`

### `src/models/qwen4exp/serve/slots.cpp` — 31 functions, 766 lines

- Trivial/grouped: `slot_state`:23, `room_above_reserve`:194 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `stage_state`:18-21 — `basalt::core::SessionState& Engine::stage_state(size_t k, int b)`
- `make_view`:26-42 — `void Engine::make_view(basalt::core::SessionState& v, int b, size_t stage)`
- `zero_slot`:45-68 — `bool Engine::zero_slot(int b, std::string& e)`
- `cells_needed`:73-76 — `static int64_t cells_needed(const basalt::core::SessionState& u, int64_t positions)`
- `slot_cells`:82-87 — `int64_t Engine::slot_cells(const basalt::core::SessionState& u, int64_t positions)`
- `slot_kv_back`:89-141 — `Result Engine::slot_kv_back(int b, int64_t positions)`
- `slot_kv_trim`:143-155 — `void Engine::slot_kv_trim(int b, int64_t positions)`
- `room_take`:158-174 — `void Engine::room_take()`
- `slot_room_wanted`:177-192 — `uint64_t Engine::slot_room_wanted(int b, int64_t positions)`
- `slot_kv_bytes`:198-202 — `int64_t Engine::slot_kv_bytes(int b)`
- `kv_line`:204-215 — `std::string Engine::kv_line(int b)`
- `stage_regions`:225-239 — `bool Engine::stage_regions(size_t k, int b, std::vector<basalt::core::DeviceRegion>& out, std::string& e)`
- `running_bytes`:241-250 — `size_t Engine::running_bytes(int b)`
- `cards_idle`:253-262 — `bool Engine::cards_idle(const char* what, std::string& e)`
- `slot_running_state`:265-298 — `bool Engine::slot_running_state(int b, int64_t pos, bool save, basalt::core::RunningState& s, std::string& e)`
- `slot_running_restored`:300-330 — `bool Engine::slot_running_restored(int b, int64_t pos, const uint8_t* head, std::string& e)`
- `slot_cells_bytes`:333-343 — `size_t Engine::slot_cells_bytes(int b, int64_t positions, size_t* full_segments, std::vector<size_t>* segments)`
- `slot_save_cells`:345-386 — `bool Engine::slot_save_cells(int b, std::vector<basalt::core::ConversationKv>& kv, int64_t positions, std::string& e, basalt::core::ConversationSegmen`
- `slot_restore_cells`:388-415 — `bool Engine::slot_restore_cells(int b, const std::vector<basalt::core::ConversationKv>& kv, int64_t positions, std::string& e)` [unchecked-GPU-call]
- `slot_copy_cells`:421-448 — `bool Engine::slot_copy_cells(int from, int to, int64_t positions, std::string& e)`
- `slot_cells_source`:451-471 — `bool Engine::slot_cells_source(int b, std::vector<basalt::core::ConversationKvSource>& kv, int64_t positions, std::string& e)`
- `slot_restore_cells_read`:474-512 — `bool Engine::slot_restore_cells_read(int b, const std::vector<basalt::core::ConversationKv>& shapes, basalt::core::ConversationKvRead& kv, int64_t pos`
- `slot_set_history`:514-519 — `void Engine::slot_set_history(int b, const int32_t* tokens, int64_t n)`
- `slot_read`:525-688 — `int64_t Engine::slot_read(int b, const basalt::model::PrefillRequest& r, std::string& e, Session* self)`
- `read_windows_ok`:690-695 — `bool Engine::read_windows_ok(int64_t a, int64_t b)`
- `read_windows`:700-740 — `bool Engine::read_windows(Session& self, const int64_t* ids, int64_t a, int64_t b, const basalt::model::PrefillRequest& r, std::string& e)`
- `read_finish`:742-747 — `bool Engine::read_finish(int b, std::vector<uint32_t>& hist, int64_t& hist_tokens, std::string& e)`
- `read_pause`:752-755 — `bool Engine::read_pause(std::string& e)`
- `read_release`:757-764 — `bool Engine::read_release(const std::vector<uint32_t>& hist, bool release_own, std::string& e)`

### `src/models/qwen4exp/serve/solo.cpp` — 12 functions, 408 lines

- `solo_enter`:19-62 — `bool Engine::solo_enter(int b, int64_t pos)`
- `warm_solo_graphs`:66-70 — `void Engine::warm_solo_graphs()`
- `warm_dflash2_commit`:83-90 — `void Engine::warm_dflash2_commit()`
- `solo_leave`:93-110 — `void Engine::solo_leave(std::string& e)`
- `solo_window`:112-215 — `Result Engine::solo_window(int b, const basalt::model::DecodeRequest& r)`
- `solo_kept`:219-234 — `Result Engine::solo_kept(int keep)`
- `solo_draft`:237-294 — `Result Engine::solo_draft(int32_t anchor, int64_t pos, int n)`
- `solo_draft_block`:297-327 — `Result Engine::solo_draft_block(int32_t anchor, int64_t pos)`
- `solo_draft_dmtp`:332-371 — `Result Engine::solo_draft_dmtp(int32_t anchor, int64_t pos)`
- `solo_draft_end`:373-378 — `Result Engine::solo_draft_end(int32_t* ids, float* conf, int max_n, int& n)`
- `slot_bias`:380-394 — `Result Engine::slot_bias(int b, const float* bias)`
- `solo_bias`:396-406 — `Result Engine::solo_bias(const float* bias)`

### `src/models/qwen4exp/serve/tier_profile.cpp` — 1 functions, 27 lines

- `save_profile`:11-25 — `void Engine::save_profile(const char* why)`

### `src/models/qwen4exp/serve/tier_rank.hpp` — 11 functions, 182 lines

- Trivial/grouped: `on_peer`:25, `reserved`:26, `key`:166, `better`:167, `worse`:170 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `take`:31-40 — `public: void take(const SwapRankInput& input)`
- `matches`:42-46 — `bool matches(const SwapRankInput& input)`
- `same`:54-57 — `template <class T> static bool same(const std::vector<T>& a, std::span<const T> b)`
- `across`:61-113 — `public: bool across(const SwapRankInput& input, size_t base, size_t cap, size_t saturation, std::vector<Swap>& swaps)`
- `by_layer`:115-159 — `bool by_layer(const SwapRankInput& input, float promote_load, size_t cap, size_t saturation, std::vector<Swap>& swaps)`
- `sort_prefix`:173-179 — `template <class Compare> static void sort_prefix(std::vector<Entry>& entries, size_t n, Compare compare)`

### `src/models/qwen4exp/serve/tiers.cpp` — 15 functions, 689 lines

- `sync_event`:9-16 — `bool sync_event(cudaEvent_t ev, const char* what)`
- `seed_usage_from_prompt`:24-46 — `void seed_usage_from_prompt(std::vector<float>& usage, const std::vector<uint32_t>& hist, int64_t tokens, const std::vector<int32_t>& host_res, const `
- `resident_spare_swaps`:52-103 — `template <class Swap, class CopyBack, class Wait> bool resident_spare_swaps(basalt::core::FileExpertSource& src, const std::vector<int32_t>& host_res,`
- `res_upload`:106-113 — `void Engine::res_upload()`
- `adapt_peers`:117-136 — `bool Engine::adapt_peers(const std::vector<int32_t>& r0, std::string& perr)`
- `apply_pending`:138-179 — `void Engine::apply_pending(bool wait, bool exchanges)`
- `rank_input`:181-184 — `SwapRankInput Engine::rank_input()`
- `rank_swaps`:186-190 — `bool Engine::rank_swaps(const SwapRankInput& input, bool across, size_t base, size_t cap, size_t saturation, std::vector<Swap>& swaps)`
- `rank_ahead`:194-206 — `void Engine::rank_ahead()`
- `adapt`:208-307 — `bool Engine::adapt()` [unchecked-GPU-call]
- `xq_settle`:309-318 — `void Engine::xq_settle()`
- `xq_round`:320-437 — `bool Engine::xq_round()` [unchecked-GPU-call]
- `xq_advance`:440-595 — `bool Engine::xq_advance(bool wait)` [unchecked-GPU-call]
- `xq_drain`:597-602 — `bool Engine::xq_drain()`
- `init_tiers`:604-687 — `int Engine::init_tiers()` [discarded-last-error?]

### `src/models/qwen4exp/serve/verify.cpp` — 6 functions, 316 lines

- Trivial/grouped: `stage_ver`:10, `pcie_num_of`:14, `stage_verb`:36 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `fixed_experts`:17-34 — `bool Engine::fixed_experts(basalt::core::VerifyHits& h, int dev)`
- `init_verify`:38-250 — `int Engine::init_verify()`
- `capture_windows`:252-314 — `int Engine::capture_windows()`

### `src/models/qwen4exp/serve/vision.cpp` — 15 functions, 378 lines

- Trivial/grouped: `reads_patches`:347, `images_done`:371 — short accessor/forward/constant bodies; no issue beyond any flag in findings.
- `vis_set`:27-80 — `bool Engine::vis_set(int b, std::vector<VisImg> imgs, bool rows, std::string& e)`
- `vis_ensure`:82-161 — `bool Engine::vis_ensure(int b, int64_t need_end, bool sync_upload, std::string& e)`
- `vis_table_shift`:166-176 — `void Engine::vis_table_shift(int32_t off)`
- `vis_select`:178-182 — `void Engine::vis_select(int b)`
- `vis_unselect`:184-187 — `void Engine::vis_unselect()`
- `vis_head_imgs`:190-196 — `std::vector<Engine::VisImg> Engine::vis_head_imgs(int b, int64_t pos)`
- `slot_embeddings`:200-236 — `Result Engine::slot_embeddings(int b, const float* rows, int n_rows, int64_t pos, basalt::model::ImageGrid grid)`
- `vis_attach`:242-306 — `bool Engine::vis_attach(int64_t tokens, std::string& e)`
- `vis_detach`:309-334 — `void Engine::vis_detach()`
- `vis_encode`:336-343 — `bool Engine::vis_encode(const std::vector<float>& patches, basalt::vision::Size sz, std::vector<float>& rows, std::string& e)`
- `encode_image`:349-363 — `Result Session::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, basalt::model::ImageGrid& grid)`
- `encode_patches`:365-369 — `Result Session::encode_patches(const std::vector<float>& patches, int w, int h, std::vector<float>& rows)`
- `prefill_embeddings`:373-376 — `Result Session::prefill_embeddings(const float* rows, int n_rows, int64_t pos, basalt::model::ImageGrid grid)`

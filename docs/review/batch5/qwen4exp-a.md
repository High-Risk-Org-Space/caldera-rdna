# Batch 5a — qwen4exp first half: line-by-line review

## Boundary and method

- Inventory: `docs/codegraph/functions.jsonl`, subsystem `engine/models/qwen4exp`: **3,237 functions in 284 files**.
- Files sorted alphabetically by repo-relative path; **first half = first 142 files**, from
  `include/basalt/models/qwen4exp/decode/dflash2.hpp` through `src/models/qwen4exp/kernels/native_moe.cu`
  inclusive. Next file (second half, out of scope): `src/models/qwen4exp/kernels/native_ple_postops.cu`.
- In scope: **1,569 functions** (911 C++, 658 CUDA), 45,406 file lines, 32,251 function lines.
  Second half: 142 files / 1,668 functions (not reviewed here).
- Static only; repo read-only; no build, no run. Every in-scope function is named in the inventory below.
  Focus areas traced across files: MoE routing/expert loading, PLE/n-gram bounds (note: `ngram.cpp`/`ple*.cu`
  implementations fall in the second half; here only `ngram.hpp` declarations and the host staging callers),
  KV/attention, MTP/speculative, HIP vs CUDA divergence, unchecked errors, overflow/OOB, silent fallbacks,
  duplication within the family.
- Severity: High = plausible crash/deadlock/wrong-token on a reachable path; Medium = reachable with
  malformed pack/flags/API misuse or a device error; Low = robustness/maintainability. "Unverified" = the
  exact test that would settle it; none were run (static only).

## Findings

### F1 High — HIP/CUDA divergence, silent fallback: cooperative MoE kernel launched non-cooperatively when the attribute query fails
`src/models/qwen4exp/kernels/dec_moe_vram.cu:13`
> `(void) cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev);` … `: cudaLaunchKernel((const void*) kernel, …)`
Impact: the kernel's down items wait on other blocks' gate/up items (file comment: "the grid is resident at
once"). On HIP, if cooperative launch is unsupported or the query itself fails (`coop` stays 0, error
discarded), the same grid is launched ordinarily; blocks that are not resident never run while resident
blocks spin on them — deadlock, not an error. CUDA path always sets the cooperative attribute.
Fix: if `!coop`, refuse (log + exit/err like the launch-error branch below) or shrink the grid to a
provably resident size; check the attribute call's return.
Unverified: HIP build on a device/driver reporting `cudaDevAttrCooperativeLaunch=0`, run one VRAM-expert
window, confirm hang vs clean refusal.

### F2 High — MTP/speculative: a draft step that never arrived is returned as draft token -1 with success
`src/models/qwen4exp/decode/mtp/draft.cpp:118`
> `if ((++spins & (spin.yielding() ? 63u : 1023u)) == 0 && cudaStreamQuery(cs_) != cudaErrorNotReady) break;`
then `:125 drafts[0] = ((volatile int32_t*) h_out_)[0];` … `n = 1;` (the `h_out_ < 0` re-check at :147 is
guarded by `cond` only).
Impact: non-conditional path, graph ends (error or early exit) without writing step 0/j: `wait_step`
breaks, the -1 sentinel is copied into `drafts[]`, counted in `n`, and `draft_rows` returns true after a
successful sync. Downstream either embeds token -1 (OOB gather) or silently wastes a verify row; the
probability read beside it is stale. Same shape for steps j≥1 (:151-155).
Fix: after each `wait_step`, if `h_out_[j] < 0`, sync, set `err` from the stream error, return false
(or truncate `n` at j for j≥1).
Unverified: fault-inject a step graph that exits without writing `h_out_`; assert `draft()` fails instead
of returning `drafts[0]==-1, n_drafts==1`.

### F3 High — MTP/speculative, OOB: dflash2 `pos_ok` gates only the graph; eager draft still runs at a bad position/anchor
`src/models/qwen4exp/decode/dflash2.cpp:923`
> `bool pos_ok = (pos >= 0 && pos + B <= INT_MAX);` … `:993 if (!launched_graph) emit_solo_draft(sess, pos, false, s);`
Impact: negative `pos`, `pos+B > INT_MAX` (positions already truncated into `h_meta_` as `int32_t` at
:914), or `pos` behind the committed window (`from_` check) all fall through to the eager emit with the
same bad values — ring index arithmetic on a negative/wrapped cell. `anchor` is never range-checked
against the vocabulary before the embedding gather. The batch path has the same structure.
Fix: return an error when `!pos_ok` or `anchor` is outside `[0, n_vocab)`; keep the graph check as a
second, narrower gate.
Unverified: call `draft(sess, anchor=-1, pos=-8)` and `pos=INT_MAX` under compute-sanitizer; expect a
clean error, observe OOB accesses today.

### F4 Medium — unchecked errors: dflash2 `take`/`take_batch` ignore sync failure and index bounds, return stale drafts
`src/models/qwen4exp/decode/dflash2.cpp:1273`
> `cudaStreamSynchronize(s); batch_synced_ = true;` … `std::copy(h_ids_ + (size_t) i * D1, h_ids_ + (size_t) i * D1 + n, ids);`
Impact: a failed sync (device error in the draft graph) still marks the batch synced and copies whatever
`h_ids_` held — stale draft ids/confidences presented as fresh. `i` is unchecked (negative/huge reads
outside `h_ids_`), and `max_n < 0` makes `n` negative so `std::copy` gets a reversed range (UB). `take`
(:1284) repeats both.
Fix: check the sync, return -1/error on failure; validate `0 <= i < slots`, `max_n >= 0`.
Unverified: unit-call `take_batch(-1, …)`, `take_batch(0, …, max_n=-1)` under ASan; poison the stream
with an invalid launch and check `take` reports it.

### F5 Medium — unchecked errors, silent state advance: mask rows marked set before the async copy/gather is known good
`src/models/qwen4exp/decode/dflash2.cpp:917`
> `cudaMemcpyAsync(tok_ + 1, mk.data(), (size_t) D1 * 4, cudaMemcpyHostToDevice, s);` …
> `native_embed()->gather_dev(tok_ + 1, D1, mask_x_, s); mask_x_set_ = true;`
Impact: if the copy or gather launch fails, the error is only seen (if at all) by the later
`cudaGetLastError` in the same call; `mask_x_set_` stays true, so every later draft reuses unwritten
`mask_x_` rows — plausible, wrong drafts for the process lifetime. Same pattern class in dmtp.
Fix: check both calls (or `cudaGetLastError`) before setting the flag; clear it on failure.
Unverified: inject a failing stream (destroyed/invalid) on first draft, then draft on a good stream and
compare mask rows against a fresh drafter.

### F6 Medium — KV/attention, overflow/OOB: `KvArena::open` accepts zero `page_bytes`; `recount` then divides by it
`src/models/qwen4exp/decode/kv_arena.cpp:20`
> `if (pages <= 0 || page_cells <= 0 || page_bytes.empty()) {` (no per-element check) …
> `:82 pages = std::min<int64_t>(pages, (int64_t) ((…) / a.page_bytes));`
Impact: a zero entry (a geometry product that underflowed to 0 upstream) reaches integer division by
zero in `recount()` — crash during `map`/`unmap`. Also unchecked: `pb * (uint64_t) pages + a.tail_bytes
+ gran_ - 1` (:33) wraps for huge geometry, reserving a small range that later mappings overrun;
`need()` computes `cells + margin_` in `int64_t` (ring `cells_` is `INT64_MAX/4`, :83) and
`max_cells()` is `pages_ * page_cells_` unchecked.
Fix: reject any `page_bytes[i]==0`; checked multiply/add for `reserved`, `need`, `max_cells`.
Unverified: `open({0}, 4, 128, err)` then `map(128, err)` — expect clean refusal, observe SIGFPE today.

### F7 Medium — overflow/OOB: geometry predicates divide/modulo by pack-controlled `qsa_interval` without a guard
`include/basalt/models/qwen4exp/decode/layout.hpp:77`
> `int64_t n_qsa_layers() const { return n_layers / qsa_interval; }` …
> `:84 return layer % g.qsa_interval == g.qsa_interval - 1;`
Impact: `qsa_interval` comes from pack metadata (geometry fill is outside this half); 0 or negative gives
division by zero / nonsense layer typing before `check_all` can refuse the pack. Same class:
`hc_dim() = hc * n_embd`, `2 * g.n_head * g.head_dim` in `layout.cpp` want-tables — signed overflow on
absurd metadata, turning shape checks into comparisons against wrapped values.
Fix: validate geometry once at fill (all fields > 0, products checked) and assert in the predicates.
Unverified: pack metadata with `full_attention_interval=0`; load should refuse with a message, not crash.
(If the second-half meta validation already guarantees this, downgrade to Low — not visible from here.)

### F8 Medium — KV/attention, OOB: verify window accepts negative `pos0`; `pos0 + T` can overflow
`src/models/qwen4exp/decode/verify/execution.cpp:120`
> `if (pos0 + T > ss.qsa_states[ss.qsa_primary()].max_cells) { err = "verify: the window runs past the context"; return false; }`
Impact: no `pos0 >= 0` check and the sum is unchecked `int64_t`; a negative or near-`INT64_MAX` `pos0`
passes and flows into `stage_inputs`, PLE row hashing, KV page math and `sp_early.counter = (uint64_t)
pos0`. Also `g_`/`ss_` are dereferenced (:118-119) before any null check — only the kv_disk branch
guards `ss_`.
Fix: `if (pos0 < 0 || pos0 > max_cells - T)`; null-check `g_`/`ss_` at entry.
Unverified: `run_begin(T=4, tokens, pos0=-4)` under sanitizer; expect refusal.

### F9 Medium — OOB: `resample_row`/`row_logprobs` have no upper row bound
`src/models/qwen4exp/decode/verify/sampling.cpp:122`
> `if (head_logits_ == nullptr || t < 0 || (allow_mask != nullptr && n_words != want_words)) {`
then `:165 sample_tokens(head_logits_ + (size_t) t * (size_t) n_vocab_, …)`. `row_logprobs` (:170)
checks `t0 < 0 || n <= 0` but not `t0 + n` against the recorded rows, and `top` is unchecked.
Impact: a caller bug (or a slot/row mix-up in batch serving) reads logits rows past the buffer — device
OOB read, garbage token/logprobs, possible fault. `last_rows_[t]` is also indexed when `t < last_t_`
without checking `last_rows_` size.
Fix: bound `t`, `t0+n` by `last_t_` (or the logits capacity) and `top` by the stride.
Unverified: `resample_row(last_t_+100, …)` / `row_logprobs(0, last_t_+100, …)` under compute-sanitizer.

### F10 Medium — unchecked error + silent fallback: `set_head_keep` advances host state when the device write fails
`src/models/qwen4exp/decode/verify/sampling.cpp:65`
> `cudaMemsetAsync(head_keep_d_, keep, 1, cs_);` … `head_keep_set_ = keep;`
Impact: if the memset fails to enqueue, host believes the screened head keeps `keep` rows while the
device word holds the old value; `head_screened_` is also set from the intended value. Result: screened
head silently keeps the wrong number of candidates (wrong sampling distribution, no error). `keep`
itself is trusted to be 0..64 — a larger value truncates into the low byte.
Fix: check the memset, only then update `head_keep_set_`; clamp/validate `keep`.
Unverified: break `cs_` (invalid stream) between windows with a top_k change; compare kept-row count.

### F11 Medium — MoE, duplication divergence: `native_moe_combine_multi`/`dec_moe_combine` skip the validation the single form has
`src/models/qwen4exp/kernels/native_moe.cu:79`
> `if (!stream || n_embd <= 0 || k < 1 || k > 15 || n_tok < 1)` — vs `native_moe_combine` (:63-75) which
> also checks `n_embd <= INT_MAX`, `valid_span` alignment/overflow and output overlap, and throws.
Impact: the multi/dec forms launch with null/misaligned/overlapping spans and `n_tok` cast straight into
`dim3` grid.y (>65535 wraps/truncates at launch). `dec_moe_combine` never null-checks `plan`, yet
`dm_combine_kernel` dereferences `plan->counts[2]` (:111) and `plan->kind[…]` (:114); `peer_rows_m`/
`cpu_rows_m` are dereferenced by kind with no null check. The careful validation exists in exactly one
of three sibling entry points — a duplication drift.
Fix: share one validation helper across the three; check `plan` and the row pointers the kinds require.
Unverified: `dec_moe_combine(…, plan=nullptr, …)` and `native_moe_combine_multi(n_tok=70000)` under
sanitizer.

### F12 Medium — MoE routing, OOB: `dm_warm` predictor guards are incomplete (k, ne, pt, expert index)
`src/models/qwen4exp/kernels/dec_moe.cuh:1334`
> `const bool on = n_tok > 0 && ne <= kDmPredExperts && a.k <= 32 && n_tok * a.k <= kDmCap;`
Impact: `a.k <= 0`, `ne <= 0`, `a.n_embd <= 0` all pass `on`; `pt = min(…, kSx / (a.n_embd + nblk*4))`
(:1348) divides by zero at `n_embd=0`, and `pt` can be 0 while later code indexes token rows. In the
top-k, experts `e >= ne` get `-INFINITY` (:1423) but if all logits are `-INFINITY`/NaN (dead router row),
the winner `ex` can be `>= ne`; `first[ex]` is in-bounds only because `ex < kDmPredExperts`, but
`a.ptr[(size_t) l1 * ne + e]` (:1448) then reads the next layer's pointer row and the warm-up touches
whatever it points at. `l1 = layer + 1` is trusted to be a real layer.
Fix: require `0 < a.k`, `0 < ne`, `a.n_embd > 0`, `pt > 0`; skip winners with `ex >= ne` or non-finite best.
Unverified: synthetic `DmPeerArgs` with `n_expert=8, k=10` and all `-inf` logits; sanitizer-check the
`a.ptr` read.

### F13 Medium — MoE expert loading, OOB: dispatch indexes per-layer tables by an unchecked, self-incrementing layer counter
`src/models/qwen4exp/decode/expert_dispatch.cpp:124`
> `const int64_t H = (int64_t) lay.fmt[(size_t) d.layers].n_embd;` …
> `:133 d.usage[(size_t) d.layers * (size_t) d.n_expert + (size_t) ids[i]] += 1.0f;` … `:384 ++d.layers;`
Impact: `d.layers` is both the layer index and a call counter; nothing bounds it against
`lay.fmt.size()`, `d.usage` size (`n_layers*n_expert`), or `d.host_res` size. One extra dispatch call
(retry after failure, layer-count mismatch between stages) reads/writes past all three. `d.failed`
early-return (:92) is the only guard, and it is not set on the success path.
Fix: at entry, `if (d.layers < 0 || d.layers >= lay.n_layers) fail`; size-check `usage`/`host_res`.
Unverified: call dispatch `n_layers+1` times on a stub layout under ASan.

### F14 Medium — MoE routing, silent fallback: device-planned `ext_kind` values are trusted; an unknown kind drops the expert silently
`src/models/qwen4exp/decode/expert_dispatch.cpp:140`
> `for (int64_t i = 0; i < n; ++i) kind[i] = d.plan->ext_kind[i];`
then any `kind[i] >= 0` is counted as GPU/PCIe/peer and skipped for CPU work (:321-334); only
`kind==2` is peer, `0/1` may be zeroed by the GPU.
Impact: a kind of 3+ (plan corruption, version skew between planner kernel and host, HIP/CUDA plan-format
drift) produces a row nobody computes and nobody zeroes — stale `out` row enters the combine as a
plausible expert contribution. Negative kinds other than -1 are treated as CPU. No validation either way.
Fix: validate `kind[i] ∈ {-1,0,1,2}` when copying `ext_kind`; fail the window otherwise. Same for
`dm_combine_kernel`'s `s_kind` (kind>=2 reads peer rows).
Unverified: stub plan with `ext_kind[0]=7`; check the window fails instead of combining a stale row.

### F15 Medium — MoE expert loading, OOB risk: `expert_hit_run` writes `h_slot`/`h_dst` sized only by setup convention
`src/models/qwen4exp/decode/expert_dispatch.cpp:466`
> `d.h_slot[(size_t) d.n_hits] = slot; d.h_dst[(size_t) d.n_hits] = (int32_t) i; ++d.n_hits;`
Impact: `is_hit` is resized to `k` (:443) but `h_slot`/`h_dst` are not — the header says "sized at
session setup" (`expert_dispatch.hpp:65`). If `k` (routed experts per token) exceeds the setup size
(shape change, dense→MoE, larger `n_expert_used` from metadata), this is a host heap overflow on the
token path. `d.cache`, `d.src`, `d.mixed`, `d.hit_out` are dereferenced with only `hits_ready()` as guard.
Fix: resize/check `h_slot`/`h_dst` beside `is_hit`; fail the layer if undersized.
Unverified: dispatch with `k` larger than the setup staging under ASan.

### F16 Medium — HIP/CUDA divergence, silent fallback: HIP scratch silently aliases device 0 for dev >= 64
`src/models/qwen4exp/kernels/hc_fp8_mix.cu:74`
> `(void) cudaGetDevice(&dev); if (dev < 0 || dev >= 64) dev = 0;`
Impact: on a >64-device HIP host (or a failed `cudaGetDevice` leaving a stale value), the hyper-connection
scratch is allocated/used on device 0 while kernels launch on the real device — invalid peer access or
silently shared scratch across devices (data race between stages). The CUDA sibling (`dense_tc.cu:1358`)
aborts on the same condition; the two backends disagree on whether this is fatal.
Fix: match the CUDA behaviour (fail loudly) or key the cache by device in a map (as `g_scratch` already
does at :2592).
Unverified: mock `cudaGetDevice` returning 64 in a unit harness; check allocation device.

### F17 Medium — unchecked error, silent fallback: shared-memory opt-in failure is discarded and cached as done
`src/models/qwen4exp/kernels/dense_sk.cu:747`
> `(void) cudaFuncSetAttribute(dense_sk_mma_kernel<CH, BM, BN, WM, WN, ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);`
> `if (dev >= 0 && dev < kMaxDevices) done[dev].store(true, …);`
Impact: if the opt-in fails (bytes over the device limit — e.g. the HIP LDS case the comments worry
about), `done` is still set, so it is never retried, and every later launch with >48 KiB dynamic shared
memory fails as invalid configuration — surfacing far from the cause, or not at all where launch errors
are only peeked. Same shape in `dense_sk_q8.cu:561`.
Fix: check the return; only mark done on success; log/abort like `dense_tc.cu`'s `opt_in_check`.
Unverified: force `bytes` above the device opt-in limit on a small-LDS part; check the first launch error
names the opt-in.

### F18 Medium — silent fallback / wrong results: dense launch grids truncate non-multiple row counts
`src/models/qwen4exp/kernels/dense_sk.cu:1372`
> `launch_pdl(dense_sk_kernel<T, CH>, dim3((unsigned) ((n0 + n1) / kRowsPerCta), (unsigned) tiles), …)`
Impact: integer division drops the tail rows when `n0+n1` is not a multiple of `kRowsPerCta` (likewise
`launch_mma`'s `(n0+n1)/BM`, :750, and the HIP WMMA branches' `/16`, `/32`). Callers currently pass
shape-conforming widths, so this is latent: a new shape or a split projection that breaks the multiple
silently leaves output rows unwritten (stale logits) instead of failing.
Fix: assert/validate the multiple at the launcher boundary, or ceil-divide with a row guard in-kernel.
Unverified: call the launcher with `n0+n1 = kRowsPerCta+1` and check the last row.

### F19 Medium — KV/attention, silent fallback: `prepare_decode_pos` reports success when uninitialized or given a bad position
`src/models/qwen4exp/kernels/kv_disk.cpp:475`
> `if (!initialized_.load(std::memory_order_acquire) || pos < 0 || page_size <= 0) return true;`
Impact: caller (`run_begin`, execution.cpp:123) proceeds believing the disk KV was rewound to `pos`;
attention then reads blocks for the wrong position — fluent, wrong output. `rewound` is left false, so
the stream map is not reset either. Inside, `blk % ring_blocks_` (:490) divides by `ring_blocks_`
without a zero check, and `file_offset(layer, block_id)` (:248) never bounds `block_id < max_blocks_`,
so an over-range flush/read lands in the next layer's file region.
Fix: return an error (or a distinct "not applicable" the caller must handle); guard `ring_blocks_ > 0`
and `block_id` range in `file_offset` callers.
Unverified: `prepare_decode_pos` before `init`, and with `pos` past `max_blocks_*page_size`, checking
file offsets touched.

### F20 Medium — unchecked errors: bare async copies/syncs on the token path (252 bare cuda/hip statements in scope)
Representative: `src/models/qwen4exp/decode/session.cpp:884`
> `cudaMemcpyAsync(gr.parts_dev, y_miss, parts_bytes, cudaMemcpyHostToDevice, cs);`
then `post[l]` graph launch; a failed copy (bad pointer/size) still launches the combine over stale
`parts_dev`, and the failure only surfaces at the final sync after all layers ran on wrong expert rows.
Same class: dflash2/dmtp position/token uploads (`dflash2.cpp:684,758,795,1041`), MTP context uploads
(`mtp/context.cpp:55-67`), `cudaGraphUpload` unchecked (`mtp/graphs.cpp:22`, `mtp/conditional.cpp:97`),
`cudaEventRecord` unchecked in `MtpDrafter::done_event` (`mtp/draft.cpp:201`, returns a possibly
unrecorded event the caller waits on), `cudaGetDevice` unchecked before device-indexed tables
(`native_head.cpp:281,299,325,333`).
Fix: check the copies that feed a graph launch (or peek `cudaGetLastError` before launching `post[l]`);
check `done_event`'s record and return nullptr on failure.
Unverified: invalid `y_miss` pointer in a session-loop harness; check the error is reported at that layer.

### F21 Medium — hang risk: session doorbell spin has no timeout (verify path has one)
`src/models/qwen4exp/decode/session.cpp:924`
> `for (;;) { const cudaError_t q = cudaEventQuery(probe); … if (rang) break; basalt::platform::cpu_relax(); }`
Impact: if the graph neither rings nor ends (device-side wait on a flag the host was supposed to raise,
lost hand-off), the host spins forever at 100% CPU; there is no deadline, unlike `serve_poll`'s 20 s
timeout with `release_gpu_waits` (execution.cpp:381-387). `probe`'s record is itself unchecked (:909),
so a failed record makes `cudaEventQuery` report on a stale event.
Fix: add a deadline mirroring `serve_poll`, releasing device waits before returning the error.
Unverified: capture a `pre[l]` graph with the ring kernel removed; check the loop errors out.

### F22 Medium — process-global KV format toggles: drafter/main state creation races on `g_kv_*` globals
`src/models/qwen4exp/decode/layer.cpp:450`
> `int64_t g_kv_resident = 0; … bool g_kv_lazy = false; QsaKvGroup* g_kv_group = nullptr;`
with comments (:570, :580) stating the drafter's state is created "with the globals toggled" to another
format. Impact: any concurrent state creation (batch slots, split stages, a second session) during the
toggle window builds KV pools in the wrong format (INT8 vs hybrid/K8V5) with matching byte counts —
silent misinterpretation of every cached cell. No lock or RAII restore is visible in this half.
Fix: pass the format explicitly through `qsa_state_init`/`kv_plan` instead of globals; or guard the
toggle with a mutex + RAII.
Unverified: grep the toggle sites (second half) for locking; create main+drafter states concurrently
under TSan.

### F23 Medium — overflow: arena `Cursor::take` and identity page table wrap silently
`src/models/qwen4exp/decode/layer.cpp:444`
> `T* take(uint64_t count) { T* r = (T*) (p + used); used = align_up16(used + count * sizeof(T)); return r; }`
Impact: `count * sizeof(T)`, `used + …` and `align_up16`'s `n + 15` are unchecked; a huge `max_cells`
wraps `used` small, so `qsa_state_bytes` under-reports, the arena is undersized, and `qsa_state_init`
carves overlapping regions. `identity_page_table` (:495) casts `i * mul` to `int32_t` unchecked and
ignores `device_copy`'s result — a failed upload leaves an uninitialized page table that attention
trusts. `kv_plan` (:464) divides by `s.page_size`/`s.idx_block` with no zero guard (cf. F7).
Fix: checked arithmetic in `Cursor`/`align_up16` (saturate + fail), bound `pages*mul <= INT32_MAX`,
check the copy.
Unverified: `qsa_state_bytes` with `max_cells` near `2^62`; compare against a checked computation.

### F24 Low — silent fallback: numeric CLI flags parsed with `atoi/atoll/atof` and mostly unvalidated
`src/models/qwen4exp/flags.cpp:61`
> `else if (a == "--spec") { o.spec = std::atoi(args.next("--spec")); o.spec_given = true; }`
Impact: `--spec abc` silently becomes 0 (speculation off), `--spec 99999999999999999999` is UB in
`atoi`, `--adapt-swaps -3`, `--prefill 0`/negative chunk, `--mtp-window -1` flow onward; only some are
caught later (`cli/options.cpp:79` validates PLE flags, :137 kv-resident). The strict parsers used for
`--relaxed-drafting`/`--control-vector-scaled` in the same file show the intended standard.
Fix: one strict integer parser (full-string, range-checked) for all numeric flags.
Unverified: `--spec abc`, `--prefill -5`, `--adapt-swaps 99999999999999999999` — expect exit code 2.

### F25 Low — error handling: pack-driven unsupported types `exit(1)`/`abort()` instead of refusing the pack
`src/models/qwen4exp/kernels/dec_moe_host.cuh:69`
> `default: basalt::log::error("basalt", "dec_moe_glue: gate %d / up %d", L.gu_type, L.up_type); std::exit(1);`
Impact: ~25 such sites in scope (`dec_moe_host.cuh`, `dense_tc.cu`, `dense_sk*.cu`, `fused_gdn.cu`,
`hc_fp8_mix.cu` abort on OOM/invalid read, `dmtp_ops.cu:151` abort on shape). A malformed or newer pack
kills the process mid-request with no cleanup (pinned memory, disk KV doorbell, peer rings left raised)
instead of a load-time refusal. Type validation belongs at load, where `err` exists.
Fix: validate expert/head types during load against the dispatch tables; keep exit only for true
invariant breaks.
Unverified: pack with an unknown `gu_type`; expect a load error naming the tensor.

### F26 Low — duplication within family: parallel drafter/graph-capture and solo/batch implementations drift
`src/models/qwen4exp/decode/dflash2.cpp` (1,292 lines) vs `dmtp.cpp` (1,134): ~25% identical lines
after name normalisation, including load/span checks, ring commit, graph capture with eager fallback —
and the capture-fallback block is itself duplicated inside dflash2 for solo (:939-993) and batch
(:1192-1241) drafts. `dense_sk.cu`/`dense_sk_q8.cu`, `hc_fp8_mix.cu` CUDA vs HIP `prepare_read`
(:1682 vs :2774, same validation + abort), and verify solo (`execution.cpp`) vs batch
(`batch_execution.cpp`) repeat the same ring/plan logic. Impact already visible: F11 (validation in one
sibling only), F16 (HIP/CUDA disagree on fatality), F2 vs the conditional path's `h_out_` re-check.
Fix: extract the shared capture/fallback and validation helpers; keep per-drafter deltas as parameters.
Unverified: n/a (maintainability); measure by re-running the normalised diff after extraction.

### F27 Low — PLE/n-gram bounds are only as strong as the second-half table; host staging trusts token ids
`include/basalt/models/qwen4exp/kernels/ngram.hpp:104`
> `void ngram_rows(const int32_t* tokens, const int32_t* prev, int n_tokens, const PleConsts& c, uint32_t* out);`
Impact: in this half, callers pass token ids unchecked (`layer.cpp:1649` `ngram_rows(p.token, p.prev, …)`,
`execution.cpp:155`, `mtp/draft.cpp` prefetch skips only `tok < 0`). Row indices are bounded by
`offset[h] + mixed % vocab[h]` only if `PleConsts` from pack metadata are sane (vocab/offset sums vs
actual table rows) — that validation and the gather bounds live in `ngram.cpp` (second half), so from
this half the PLE table access bound is **unproven**. `ple_exl3_row_bytes` (:63) `2 + hd * k / 8` also
truncates for `hd` not a multiple of 8.
Fix: validate consts against table rows at open (second-half check); note the dependency in the header.
Unverified: pack with `head_offsets` past the table row count; gather must refuse, not read past EOF.

### F28 Low — HIP/CUDA divergence: wave-size assumptions are implicit (32-lane everywhere, no `warpSize` check)
Scope-wide: 116 `__shfl_*_sync(0xffffffffu, …)`, `lane = tid & 31`, `warp = tid >> 5` in HIP-named
kernels (`gdn_dec_hip.cu:58`, `dense_sk_q8.cu:56`, `hc_fp8_mix.cu` passim); `warpSize` appears nowhere.
Impact: correct on RDNA wave32 (the apparent target) and CUDA, silently wrong reductions/ballots on a
wave64 HIP device (CDNA) — no compile-time or runtime guard states the requirement, so a port would
produce wrong numbers, not a build error.
Fix: `static_assert`/runtime check on wave size at HIP init, or derive masks from `warpSize`.
Unverified: build for a wave64 target and run the GDN/HC parity tests.

## Checked and found sound (sampled)

- Expert dispatch window bounds: `n_tok`/`n_tok*k` capped before stack arrays (`expert_dispatch.cpp:93-105`);
  PCIe fetch queue bounded by `min(staging_cap,64)` groups via `bus_by_rows` parts accounting (:184-205).
- Routed id range checked before CPU job creation, with layer/expert in the failure (:311-318); usage
  counting bounds-checks ids (:133).
- Verify serve loop: 20 s ring timeout, device waits released before error return (execution.cpp:381-387);
  HIP async launch error is stored and read back (:250, :497).
- Conversation snapshot layout: explicit overflow checks on KV byte counts
  (`conversation_snapshot.cpp:68,76,83`), extent/backing validation before copies.
- Dflash2 load: tensor spans checked against section bytes, selector codebook overlap refused
  (`dflash2.cpp:253-340`); vocab list validated sorted/in-range (`dflash2_vocab.hpp:28-33`).
- `native_moe_combine` (single) span/overlap validation (:63-75) — the model F11 asks the siblings to share.


## Per-file inventory (every function by name)

One line per function: what (preceding doc comment where present, else name-derived), inputs, return, detected effects, first callees. Trivial functions (<=3 lines, no device/copy/sync/exit effect) are grouped, names and lines preserved. `L` = inventory line count.


### `include/basalt/models/qwen4exp/decode/dflash2.hpp` (14 functions, 256 lines)

- Trivial group: `basalt::core::has_rings` (L79), `basalt::core::on` (L95), `basalt::core::config` (L96), `basalt::core::drafts` (L97), `basalt::core::taps` (L103), `basalt::core::tap_rows` (L104), `basalt::core::tap_ld` (L105), `basalt::core::last_ids_dev` (L127): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- Trivial group: `basalt::core::last_q_ids_dev` (L128), `basalt::core::last_q_p_dev` (L129), `basalt::core::batch_ids_dev` (L130), `basalt::core::batch_q_ids_dev` (L131), `basalt::core::batch_q_p_dev` (L132), `basalt::core::pass_slots` (L142): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.

### `include/basalt/models/qwen4exp/decode/dflash2_checks.hpp` (4 functions, 69 lines)

- `basalt::core::dflash2_span` (L14, 10L): A tensor entry of meta.dflash2.tensors holding `bytes`: its offset when offset and bytes are non-negative integers, bytes matches, the offset is even and the span ends in; in: const Json* t, uint64_t bytes, uint64_t section_bytes, uint64_t& off; out: bool; effects: pure/local; calls: get, u64, whole.
- Trivial group: `basalt::core::dflash2_target_ok` (L27): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::dflash2_shapes_bounded` (L41, 9L): Whether the drafter's shapes are inside the planner's and the window gemm's limits, whatever its section holds: every dimension positive, q's, k's and v's rows, ff, the c; in: int64_t n_embd, int64_t n_head, int64_t n_kv, int64_t head_dim, int64_t ff, int64_t conv_group, int64_t n_t...; out: bool; effects: pure/local.
- `basalt::core::dflash2_shapes_fit` (L54, 14L): Whether the drafter's projections fit in its section of `section_bytes` at the narrowest type a pack stores them in (NVFP4 planes, 36 bytes per 64 values): every dimensio; in: int64_t n_embd, int64_t layers, int64_t n_head, int64_t n_kv, int64_t head_dim, int64_t ff, int64_t conv_gr...; out: bool; effects: pure/local; calls: add, mul.

### `include/basalt/models/qwen4exp/decode/dflash2_vocab.hpp` (14 functions, 152 lines)

- Trivial group: `basalt::core::dflash2_head_mode` (L19): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::dflash2_list_base` (L24, 13L): The base tier of a draft vocabulary of `n` int32 ids (its ids up to the first descent; an added tier may follow) the head scores: its length, when the list holds 1 ; in: const int32_t* ids, int64_t n, int64_t n_vocab, int top_k, std::string& why; out: int64_t; effects: pure/local.
- `basalt::core::dflash2_read_list` (L39, 16L): Bind's read of the draft vocabulary at `r`: its base tier (dflash2_list_base), or false with `err`; in: const FileRange& r, int64_t n_vocab, int top_k, std::vector<int32_t>& base, std::string& err, const char* t...; out: bool; effects: alloc,file-io; calls: data, dflash2_list_base, ids, read_range_at.
- `basalt::core::reset` (L73, 7L): A vocabulary of `n_vocab` with the listed `base` ids; every row unused (-1); in: int64_t n_vocab, const int32_t* base, int64_t n_base; out: void; effects: alloc; calls: assign.
- `basalt::core::note` (L82, 8L): A token the scored rows lack takes the next row, in place of the oldest; in: int32_t t; out: void; effects: pure/local; calls: size.
- `basalt::core::note_prompt` (L93, 17L): A prompt: its latest kPromptRows tokens the rows lack at entry (marked 3 while counted), noted in prompt order; no other token takes a row, so a prompt takes at most kPro; in: const int32_t* ids, int64_t n; out: void; effects: pure/local; calls: note, size.
- `basalt::core::stage` (L113, 18L): The rows noted since the last upload, copied into `stage` (kRows ids, each at its ring position); nothing while the staging is in use; in: int32_t* stage; out: Upload; effects: pure/local; calls: begin, std::copy, std::min.
- Trivial group: `basalt::core::sent` (L132), `basalt::core::released` (L134), `basalt::core::busy` (L135), `basalt::core::row` (L137), `basalt::core::scored` (L139), `basalt::core::noted` (L140), `basalt::core::dflash2_listed_rows` (L150): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.

### `include/basalt/models/qwen4exp/decode/dflash2_vocab_map.hpp` (8 functions, 151 lines)

- `basalt::core::plan_bytes` (L29, 10L): The device bytes an int8 top-k head allocates for `vocab` and up to `max_columns` scored columns (top-k scratch, plus the row-id map when `vocab` is listed); in: const FileRange& vocab, int64_t n_vocab, int top_k, int max_columns; out: uint64_t; effects: file-io; calls: dflash2_head_mode, dflash2_listed_rows, dflash2_read_list, empty.
- `basalt::core::init` (L41, 35L): Initializes the map from `vocab` when non-empty (leaving the map off when empty); refuses a malformed list; in: const FileRange& vocab, int64_t n_vocab, int top_k, const char* tag, std::string& err; out: bool; effects: alloc,copy,memset,log,file-io,event; calls: basalt::log::info, c_str, cudaEventCreateWithFlags, cudaGetLastError.
- `basalt::core::reset` (L78, 9L): Releases device and host resources; drains any in-flight staging copy first; in: void; out: void; effects: sync/wait,free/destroy,event; calls: cudaEventDestroy, cudaEventSynchronize, cudaFree, cudaFreeHost.
- `basalt::core::note_prompt` (L89, 5L): Notes a prompt's latest unlisted tokens into the context ring (safe beside concurrent `send` calls); in: const int32_t* ids, int64_t n; out: void; effects: pure/local; calls: lock.
- `basalt::core::send` (L96, 40L): Notes `anchors` (n >= 0) and uploads any newly noted context rows into `map_` on `s`, ahead of the draft; in: const int32_t* anchors, int n, cudaStream_t s, const char* tag, std::string& err; out: bool; effects: copy,sync/wait,event,stream; calls: busy, cudaEventRecord, cudaEventSynchronize, cudaGetLastError.
- Trivial group: `basalt::core::on` (L137), `basalt::core::map` (L138), `basalt::core::rows` (L139): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.

### `include/basalt/models/qwen4exp/decode/dmtp.hpp` (8 functions, 246 lines)

- Trivial group: `basalt::core::dmtp_weights_of` (L41), `basalt::core::on` (L82), `basalt::core::config` (L83), `basalt::core::drafts` (L84), `basalt::core::taps` (L89), `basalt::core::tap_ld` (L90), `basalt::core::debug_hidden` (L124), `basalt::core::debug_delta` (L125): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.

### `include/basalt/models/qwen4exp/decode/dmtp_checks.hpp` (3 functions, 56 lines)

- Trivial group: `basalt::core::dmtp_roundable` (L14): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::dmtp_shapes_bounded` (L24, 11L): Whether the drafter's shapes are inside the planner's and the window gemm's limits: every dimension positive, the hyper-connection products' rows and K (hc * n_embd both ; in: int64_t n_embd, int64_t layers, int64_t n_head, int64_t n_kv, int64_t head_dim, int64_t ff, int64_t conv_gr...; out: bool; effects: pure/local.
- `basalt::core::dmtp_shapes_fit` (L38, 17L): Whether the drafter's larger tensors, in BF16 as the pack stores them, fit in its section of `section_bytes` (the norm weights, under a few hundred KB, are not counted); in: int64_t n_embd, int64_t layers, int64_t n_head, int64_t n_kv, int64_t head_dim, int64_t ff, int64_t conv_gr...; out: bool; effects: pure/local; calls: add, mul.

### `include/basalt/models/qwen4exp/decode/expert_dispatch.hpp` (1 functions, 158 lines)

- `basalt::core::hits_ready` (L94, 5L): Whether the hit path is wired up; in: void; out: bool; effects: pure/local.

### `include/basalt/models/qwen4exp/decode/gdn_head_split.hpp` (13 functions, 115 lines)

- Trivial group: `basalt::core::rep` (L20), `basalt::core::nv` (L21), `basalt::core::c` (L22), `basalt::core::zv` (L23): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::gdn_qkv_runs` (L31, 6L): channel runs of the full qkv axis [q / k / v], in packed order; in: const GdnHeadSlice& g; out: std::vector<GdnRun>; effects: pure/local; calls: push_back, rep.
- `basalt::core::gdn_vhead_runs` (L39, 5L): runs over the value-head axis, `per` elements per head (1: gates, dt, ssm_a; s: z rows, out columns, state rows); in: const GdnHeadSlice& g, int64_t per; out: std::vector<GdnRun>; effects: pure/local; calls: push_back, rep.
- `basalt::core::gdn_runs_len` (L45, 5L): gdn runs len; in: const std::vector<GdnRun>& runs; out: int64_t; effects: pure/local.
- `basalt::core::gdn_slice_aligned` (L52, 5L): true when every value-head run of the out projection starts and ends on a `block_cols` boundary; in: const GdnHeadSlice& g, int64_t block_cols; out: bool; effects: pure/local; calls: gdn_vhead_runs.
- `basalt::core::gdn_gather_rows` (L59, 8L): rows `runs` of a row-major matrix of `row_bytes` per row, packed into dst; in: const void* src, size_t row_bytes, const std::vector<GdnRun>& runs, void* dst; out: void; effects: copy; calls: static_cast, std::memcpy.
- `basalt::core::gdn_gather_cols` (L70, 12L): columns `runs` of each of n_rows rows of a blocked row-major matrix (block_cols values in block_bytes), packed into dst; every run lies on whole blocks; in: const void* src, int64_t n_rows, int64_t n_cols, int64_t block_cols, size_t block_bytes, const std::vector<...; out: void; effects: copy; calls: static_cast, std::memcpy.
- Trivial group: `basalt::core::gdn_slice_state_floats` (L84): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::gdn_slice_state` (L89, 7L): the full layer state ([s][h_v][s], then the conv history [C][hist]) to the slice's layout; in: const GdnHeadSlice& g, int hist, const float* full, float* out; out: void; effects: pure/local; calls: gdn_gather_rows, gdn_qkv_runs, gdn_vhead_runs, nv.
- `basalt::core::gdn_unslice_state` (L98, 16L): the slice's state back into the full layer state (the inverse of gdn_slice_state on the slice's heads); in: const GdnHeadSlice& g, int hist, const float* sliced, float* full; out: void; effects: copy; calls: gdn_qkv_runs, gdn_vhead_runs, nv, std::memcpy.

### `include/basalt/models/qwen4exp/decode/kv_arena.hpp` (9 functions, 93 lines)

- Trivial group: `basalt::core::set_extent_cells` (L38), `basalt::core::set_ring` (L42), `basalt::core::valid` (L44), `basalt::core::flat` (L46), `basalt::core::array` (L48), `basalt::core::page_cells` (L49), `basalt::core::max_cells` (L50), `basalt::core::cells` (L52): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- Trivial group: `basalt::core::mapped` (L78): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.

### `include/basalt/models/qwen4exp/decode/layer.hpp` (3 functions, 678 lines)

- `basalt::core::qsa_kv_mode_code` (L290, 5L): The state's K/V format as the `kv_mode` codes of the attention kernels (`kernels/qsa_dec_attn_body.inc`'s `kv_mode_of`): 0 FP16, 1 INT8, 5 Q4_0, 6 NVFP4, 7 K8V5; in: const QsaState& st; out: int; effects: pure/local.
- `basalt::core::qsa_kv_format` (L357, 12L): The state's KV format for the block-moving functions of kv_stream.hpp (kKvF16 / kKvInt8 / kKvQ4 / kKvK8V5); in: const QsaState& st; out: int; effects: exit/abort,log; calls: basalt::log::error, std::exit.
- `basalt::core::ready` (L607, 9L): ready; in: void; out: bool; effects: pure/local; calls: is_open.

### `include/basalt/models/qwen4exp/decode/layout.hpp` (8 functions, 117 lines)

Issues: F7 (qsa_interval division).

- Trivial group: `basalt::core::dense` (L64), `basalt::core::ffn_width` (L65), `basalt::core::hc_dim` (L75), `basalt::core::n_qsa_layers` (L77), `basalt::core::n_gdn_layers` (L78), `basalt::core::is_qsa_layer` (L83), `basalt::core::layer` (L96), `basalt::core::get` (L98): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.

### `include/basalt/models/qwen4exp/decode/mtp.hpp` (43 functions, 505 lines)

- `basalt::core::from` (L53, 8L): from; in: const ModelSources& s; out: MtpFiles; effects: pure/local.
- `basalt::core::split_bounce_first_row` (L65, 4L): The first row of a chunk (its rows start at cell p0, T of them) that a bounce must copy: the drafter reads from its window's first row on, so the rows before it are skipp; in: int64_t first_needed, int64_t p0, int64_t T, int64_t G; out: int64_t; effects: pure/local; calls: std::max, std::min.
- Trivial group: `basalt::core::set_prompt_len` (L88), `basalt::core::set_max_drafts` (L96), `basalt::core::set_capture_hidden` (L99), `basalt::core::draft_hidden` (L101), `basalt::core::set_cum_th` (L107), `basalt::core::set_host_th` (L110), `basalt::core::set_rule` (L112), `basalt::core::set_async` (L116): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- Trivial group: `basalt::core::draft_tok_dev` (L119), `basalt::core::draft_prob_dev` (L121), `basalt::core::vram_bytes` (L128), `basalt::core::kv_state` (L130), `basalt::core::set_ple_session` (L165), `basalt::core::set_stores` (L176), `basalt::core::store_arena` (L177), `basalt::core::main_store` (L178): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::set_rope_offset` (L182, 4L): Store `id`'s (a slot's) rotary position offset: the rows of the image position table its conversation reads (range * cells, as Verifier::set_slot_rope_offset); every draf; in: int id, int32_t offset; out: void; effects: alloc; calls: resize, size.
- Trivial group: `basalt::core::use_main` (L186): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::store_span` (L198, 11L): store span; in: int64_t cells, int64_t low, int64_t ps, int64_t window, int64_t keep; out: StoreSpan; effects: pure/local; calls: std::max.
- `basalt::core::held_from` (L213, 6L): The first cell a sequence holds as its own after a write of cells [lo, hi), when it held them from `low` before; in: int64_t low, int64_t lo, int64_t hi, int64_t ring, int64_t pages, int64_t ps; out: int64_t; effects: pure/local; calls: std::max, std::min.
- Trivial group: `basalt::core::image_held_from` (L221), `basalt::core::restored_held_from` (L226), `basalt::core::snapshot_main` (L243), `basalt::core::can_defer` (L259): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::kept_end` (L261, 4L): The cell after store `id`'s kept rows (-1: none kept); `drop_rows` forgets them; in: int id; out: int64_t; effects: pure/local; calls: empty, size.
- Trivial group: `basalt::core::drop_rows` (L265), `basalt::core::set_launch_hook` (L270), `basalt::core::tensor_f32` (L278), `basalt::core::tensor_bf16` (L279), `basalt::core::tensor_q8` (L280), `basalt::core::tensor_hc` (L281), `basalt::core::wrote` (L283), `basalt::core::first_needed` (L284): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- Trivial group: `basalt::core::prefill_group` (L286), `basalt::core::device` (L287): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::idle` (L288, 6L): idle; in: std::string& err; out: bool; effects: sync/wait,stream; calls: cudaStreamSynchronize, on_device.
- Trivial group: `basalt::core::run_launch_hook` (L330): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::fork` (L355, 1L): fork; in: cudaStream_t cs; out: void; effects: event,stream; calls: cudaEventRecord, cudaStreamWaitEvent.
- `basalt::core::join` (L356, 1L): join; in: cudaStream_t cs; out: void; effects: event,stream; calls: cudaEventRecord, cudaStreamWaitEvent.
- Trivial group: `basalt::core::store_at` (L387), `basalt::core::rope_off` (L395): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.

### `include/basalt/models/qwen4exp/decode/native_dense.hpp` (2 functions, 65 lines)

- Trivial group: `basalt::core::weight_bytes` (L56), `basalt::core::tensor_count` (L57): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.

### `include/basalt/models/qwen4exp/decode/native_head.hpp` (13 functions, 106 lines)

- Trivial group: `basalt::core::weight_bytes` (L35), `basalt::core::loaded` (L36), `basalt::core::weights` (L38), `basalt::core::type` (L39), `basalt::core::row_bytes` (L41), `basalt::core::vproxy` (L44), `basalt::core::planes` (L46), `basalt::core::i8p` (L52): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- Trivial group: `basalt::core::screened` (L54), `basalt::core::bytes` (L85), `basalt::core::type` (L86), `basalt::core::hot_rows` (L88), `basalt::core::hot_bytes` (L89): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.

### `include/basalt/models/qwen4exp/decode/phase_sampler.hpp` (4 functions, 59 lines)

- `basalt::models::qwen4exp::reset` (L25, 9L): A request's phase settings; a negative temperature or no closing tag disables the phase; in: float think, int32_t id, const int32_t* sequence = nullptr, int n = 0; out: void; effects: pure/local.
- Trivial group: `basalt::models::qwen4exp::active` (L35), `basalt::models::qwen4exp::effective` (L37): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::models::qwen4exp::observe` (L39, 18L): Feed the window's picks in order; true when this call ended the thinking block; in: const int32_t* tokens, int n; out: bool; effects: pure/local; calls: active.

### `include/basalt/models/qwen4exp/decode/session.hpp` (2 functions, 454 lines)

- Trivial group: `basalt::core::qsa_primary` (L67), `basalt::core::on` (L444): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.

### `include/basalt/models/qwen4exp/decode/verify.hpp` (61 functions, 973 lines)

- `basalt::core::mark` (L83, 7L): mark; in: int i; out: void; effects: pure/local; calls: count, std::chrono::duration, std::chrono::steady_clock::now.
- Trivial group: `basalt::core::tag` (L104): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::stamp` (L106, 4L): stamp; in: int i; out: void; effects: pure/local; calls: count, size, std::chrono::duration, std::chrono::steady_clock::now.
- Trivial group: `basalt::core::next_window` (L111): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::batch_graph_bucket` (L130, 6L): Bucketed graph row count for an R-row zero-doorbell batch window: exact up to 32, step 8 up to 64, step 16 past 64; in: int R, int max_t; out: int; effects: pure/local.
- `basalt::core::batch_graph_count` (L137, 9L): Number of distinct bucketed batch graph row counts in [1, max_t]; in: int max_t; out: int; effects: pure/local; calls: batch_graph_bucket.
- Trivial group: `basalt::core::batch_graph_rows` (L148), `basalt::core::set_peer` (L164), `basalt::core::add_peer` (L167), `basalt::core::set_cpu_warm` (L171), `basalt::core::stop_cpu_warm` (L173), `basalt::core::set_route_tail_skip` (L176), `basalt::core::set_route_prior` (L178), `basalt::core::max_t` (L210): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- Trivial group: `basalt::core::arena_held` (L212): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::solo_max_t` (L215, 4L): The rows of one solo window (a single sequence's): the graphs of those are captured for 1..solo_max_t(); in: void; out: int; effects: pure/local.
- Trivial group: `basalt::core::dm_rows` (L221): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::loan_cpu_misses` (L224, 4L): Without a peer, this path sends nonresident experts to the CPU; in: int segmented_rows = 0; out: bool; effects: pure/local; calls: tail_on.
- Trivial group: `basalt::core::zero_doorbell` (L228): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::batch_rows_held` (L230, 6L): The R-row batch window's graphs (this doorbell variant) and its commit's are captured: such a window captures nothing; in: int R; out: bool; effects: pure/local; calls: batch_graph_rows, bkey, end, find.
- Trivial group: `basalt::core::batch_streamed` (L237), `basalt::core::capture_batch_rows` (L239): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::stream` (L243, 1L): The stream its windows and commits run on; in: void; out: cudaStream_t; effects: stream.
- Trivial group: `basalt::core::vocab` (L255): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::set_sampling` (L259, 6L): The sampling the verify window's head applies (temperature / top_p / top_k / seed); in: const basalt::kernels::SamplerParams& sp; out: void; effects: pure/local; calls: empty, reset.
- `basalt::core::set_history` (L289, 5L): The penalty histories for `sampling_.penalty_last_n`: ONE ROW PER WINDOW ROW, T rows of `history_len` int32 slots at that stride (`basalt::kernels::penalty_rows` builds t; in: const int32_t* history, int history_len; out: void; effects: pure/local.
- Trivial group: `basalt::core::set_head_sampling` (L297), `basalt::core::set_head_from` (L299), `basalt::core::set_draft_probe` (L302): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::draft_prob` (L304, 1L): Valid after a sampled run() with the probe on; in: int t; out: float; effects: pure/local.
- Trivial group: `basalt::core::top_ids` (L308), `basalt::core::set_stage` (L317), `basalt::core::set_next` (L322), `basalt::core::handoff_floats` (L324), `basalt::core::dm_presync` (L359), `basalt::core::set_post_launch` (L372): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::void` (L374, 5L): hands it over (empty if none) to run elsewhere: the next `run` no longer sees it; in: void; out: std::function<; effects: pure/local; calls: std::move.
- Trivial group: `basalt::core::flush_post_launch` (L380), `basalt::core::set_served_hook` (L383), `basalt::core::n_slots` (L400): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::set_slot_rope_offset` (L424, 7L): A slot's sampling (temperature / top_p / top_k / min_p / seed / penalties, the histories by set_batch_history): its row is drawn again on the last stage with Philox(seed,; in: int slot, int32_t offset; out: void; effects: alloc; calls: resize, size.
- `basalt::core::set_solo_rope_offset` (L432, 4L): The solo windows' offset into the same table (the bound slot's): their rows rotate by table rows `offset + cell`; in: int32_t offset; out: void; effects: pure/local.
- `basalt::core::set_slot_sampling` (L436, 6L): set slot sampling; in: int slot, const basalt::kernels::SamplerParams& sp; out: void; effects: pure/local; calls: reset, size.
- `basalt::core::set_batch_history` (L444, 5L): The next batch window's penalty histories: one row of `len` int32 per window row (penalty_rows), on the last stage's device; a row of a slot with a penalty window is draw; in: const int32_t* rows, int len; out: void; effects: pure/local.
- Trivial group: `basalt::core::last_stage` (L449), `basalt::core::has_solo_set` (L468): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::set_wait_event` (L479, 1L): The next window's graph on this verifier waits for `e` (then it forgets it): work on the same card it must not overlap, such as the drafter's chain; in: cudaEvent_t e; out: void; effects: event.
- `basalt::core::set_dflash2_taps` (L483, 6L): The block drafter's taps: once the attention read of layer l + 1 has completed layer l (one of `layers`, slot k), the mean of each window row's streams goes to taps + r *; in: float* taps, int64_t ld, std::vector<int> layers; out: void; effects: event; calls: cudaEventCreateWithFlags, std::move.
- `basalt::core::df_taps_event` (L492, 1L): A solo window's graph records this once its layers (so its taps) are done (a one-card chain of one stage, its windows without the device-planned MoE tail), else null: the; in: void; out: cudaEvent_t; effects: event; calls: tail_on.
- Trivial group: `basalt::core::set_taps_hook` (L495), `basalt::core::set_dmtp_taps` (L497), `basalt::core::next_stage` (L499), `basalt::core::continues` (L501), `basalt::core::next_user` (L503), `basalt::core::final_R_all` (L506), `basalt::core::plan_sink` (L510), `basalt::core::tail_on` (L535): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- Trivial group: `basalt::core::bkey` (L611), `basalt::core::ar_on` (L687), `basalt::core::ple_stage` (L701), `basalt::core::tile_layer` (L881): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.

### `include/basalt/models/qwen4exp/geometry.hpp` (1 functions, 23 lines)

- Trivial group: `basalt::kernels::cpu::q2_blob_bytes` (L17): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.

### `include/basalt/models/qwen4exp/kernels/cvec.hpp` (2 functions, 62 lines)

- Trivial group: `basalt::kernels::loaded` (L32), `basalt::kernels::covers` (L35): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.

### `include/basalt/models/qwen4exp/kernels/dec_moe.hpp` (2 functions, 283 lines)

- Trivial group: `basalt::kernels::dec_moe_mix_type_ok` (L131), `basalt::kernels::dec_moe_tag_word` (L275): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.

### `include/basalt/models/qwen4exp/kernels/gr.hpp` (1 functions, 85 lines)

- Trivial group: `basalt::kernels::gr_workspace_bytes` (L56): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.

### `include/basalt/models/qwen4exp/kernels/kv_disk.hpp` (6 functions, 252 lines)

- `basalt::kernels::kv_disk_bytes` (L59, 13L): kv disk bytes; in: const QsaShapes& s, int n_layers, int64_t max_blocks, int64_t staging_blocks; out: KvDiskBytes; effects: pure/local.
- Trivial group: `basalt::kernels::ring_blocks` (L149), `basalt::kernels::staging_blocks` (L150), `basalt::kernels::max_blocks` (L151), `basalt::kernels::bypasses_cache` (L153), `basalt::kernels::file_path` (L154): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.

### `include/basalt/models/qwen4exp/kernels/kv_k8v5.hpp` (3 functions, 51 lines)

- Trivial group: `basalt::kernels::kv_k8v5_key_bytes_per_head` (L25), `basalt::kernels::kv_k8v5_value_bytes_per_head` (L26), `basalt::kernels::kv_k8v5_bytes_per_head` (L28): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.

### `include/basalt/models/qwen4exp/kernels/kv_q4.hpp` (3 functions, 60 lines)

- Trivial group: `basalt::kernels::kv_q4_bytes_per_head` (L32), `basalt::kernels::kv_q4_bytes_per_cell` (L35): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::fwht256_inplace_cuda` (L41, 1L): fwht256 inplace cuda; in: float* data, int64_t n_rows, void* stream; out: void; effects: pure/local; calls: fwht256_cuda.

### `include/basalt/models/qwen4exp/kernels/kv_q8.hpp` (1 functions, 40 lines)

- Trivial group: `basalt::kernels::kv_q8_bytes_per_cell` (L24): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.

### `include/basalt/models/qwen4exp/kernels/kv_stream.hpp` (2 functions, 109 lines)

- Trivial group: `basalt::kernels::present` (L45), `basalt::kernels::kv_stream_map_bytes` (L69): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.

### `include/basalt/models/qwen4exp/kernels/mrope.hpp` (2 functions, 66 lines)

- Trivial group: `basalt::kernels::mrope_pos` (L53): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::rope_tab_cs` (L58, 6L): cos and sin of rotary position p, pair `pair` (0..31) from the table (scaling and magnitude included); false when there is no table or p lies past it - then the caller co; in: const RopeTab& t, int p, int pair, float& c, float& s; out: bool; effects: pure/local; calls: __ldg.

### `include/basalt/models/qwen4exp/kernels/ngram.hpp` (3 functions, 271 lines)

Issues: F27 (bounds live in second half).

- Trivial group: `basalt::kernels::ple_n_embd` (L49), `basalt::kernels::ple_hc_dim` (L50), `basalt::kernels::ple_exl3_row_bytes` (L66): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.

### `include/basalt/models/qwen4exp/kernels/qsa.hpp` (5 functions, 354 lines)

- `basalt::kernels::qsa_real_shapes` (L106, 9L): The real artifact's geometry, so no caller transcribes it by hand; in: void; out: QsaShapes; effects: pure/local.
- Trivial group: `basalt::kernels::qsa_rms_eps` (L117), `basalt::kernels::qsa_freq_base` (L122): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::qsa_selection_width` (L130, 4L): The selection width: `min(n_kv, idx_top_k + idx_block - 1)`; in: int64_t n_kv, const QsaShapes& s; out: int64_t; effects: pure/local.
- Trivial group: `basalt::kernels::qsa_step_bytes` (L165): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.

### `include/basalt/models/qwen4exp/kernels/qsa_seg.hpp` (1 functions, 135 lines)

- `basalt::kernels::pools` (L55, 8L): pools; in: void; out: QSA_SEG_HD QsaAttnPools; effects: pure/local.

### `include/basalt/models/qwen4exp/kernels/qsa_two_pass.hpp` (5 functions, 141 lines)

- `basalt::kernels::two_pass::coefficients` (L65, 4L): The per-query coefficients of eps_b = kl_b * P + kh_b * Q (+ kAbs), from the head norm sums a and c; in: double a, double c, double& P, double& Q; out: BASALT_TP_HD inline void; effects: pure/local.
- `basalt::kernels::two_pass::order_key_host` (L71, 7L): qsa_select.cu's order_key: the float's order as an unsigned key (NaN lowest, -0 as +0); in: float s; out: BASALT_TP_HD inline uint32_t; effects: copy; calls: std::memcpy.
- `basalt::kernels::two_pass::key_float_host` (L79, 6L): The float of a key order_key produced (the inverse, for keys of non-NaN values); in: uint32_t k; out: BASALT_TP_HD inline float; effects: copy; calls: std::memcpy.
- `basalt::kernels::two_pass::tf32_rna_host` (L87, 9L): cvt.rna.tf32.f32 on the host: round to nearest, ties away from zero, 10 explicit mantissa bits (low 13 bits 0); in: float x; out: float; effects: copy; calls: std::memcpy.
- `basalt::kernels::two_pass::layout` (L103, 13L): layout; in: int64_t nq_cap, int64_t max_blocks; out: Layout; effects: pure/local; calls: uint64_t, up.

### `include/basalt/models/qwen4exp/kernels/rope.hpp` (1 functions, 64 lines)

- `basalt::kernels::rope_neox_pair` (L42, 4L): It is `__host__ __device__` (the `f16_bits.hpp` pattern) rather than device-only so a host-side reference in a test can call THE SAME function instead of transcribing it; in: float a, float b, float c, float s, float& oa, float& ob; out: ROPE_HD inline void; effects: pure/local.

### `include/basalt/models/qwen4exp/kernels/verify_kernels.hpp` (1 functions, 226 lines)

- `basalt::kernels::verify_window_rows` (L54, 4L): The rows a verifier's windows take for `slots` slots: the shared batch-window rows of a whole draft window a slot, up to kVerifyMaxT (no slots: a solo verifier, `spec` ro; in: int slots, int spec; out: int; effects: pure/local; calls: basalt::model::batch_window_rows.

### `include/basalt/models/qwen4exp/options.hpp` (2 functions, 157 lines)

- Trivial group: `basalt::models::qwen4exp::prompt_split_finite_draft_rows` (L105), `basalt::models::qwen4exp::window_rows` (L153): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.

### `include/basalt/models/qwen4exp/plan/plan.hpp` (7 functions, 167 lines)

- Trivial group: `basalt::plan::n_gdn_layers` (L58): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::plan::state_bytes` (L82, 6L): recurrence (S, h_v, S) fp32 = 128 * 48 * 128 * 4 = 3,145,728 B per layer conv history (d_conv-1, C) fp32 = 3 * 10240 * 4 = 122,880 B per layer It is a FIXED cost and not ; in: const Geometry& g; out: uint64_t; effects: pure/local; calls: n_gdn_layers.
- `basalt::plan::kv_bytes_per_token` (L90, 10L): INT8 KV + indexer keys, bytes per token; in: const Geometry& g; out: uint64_t; effects: pure/local.
- Trivial group: `basalt::plan::DoesNotClose` (L118), `basalt::plan::vram_pool_bytes` (L124): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::plan::make_plan` (L128, 24L): make plan; in: uint64_t max_context, const Geometry& g, const Costs& c, uint64_t pool = vram_pool_bytes(); out: Plan; effects: throw; calls: DoesNotClose, kv_bytes_per_token, std::to_string.
- `basalt::plan::to_string` (L153, 13L): to string; in: const Plan& p; out: std::string; effects: pure/local; calls: gb.

### `include/basalt/models/qwen4exp/prefill/gemm.hpp` (5 functions, 187 lines)

- Trivial group: `basalt::prefill::bind_native` (L107), `basalt::prefill::i8_plane` (L141), `basalt::prefill::scratch` (L150), `basalt::prefill::scratch_elems` (L151), `basalt::prefill::stream` (L152): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.

### `include/basalt/models/qwen4exp/prefill/prefill.hpp` (8 functions, 259 lines)

- Trivial group: `basalt::prefill::set_head_chunk` (L81): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::prefill::set_dflash2_taps` (L84, 6L): The block drafter's taps: when a chunk completes layer l (one of `layers`, slot k), the mean of the streams of its last min(T, rows) rows goes to taps + r * ld + k * n_em; in: float* taps, int64_t ld, int64_t rows, std::vector<int> layers; out: void; effects: pure/local; calls: std::move.
- Trivial group: `basalt::prefill::set_dmtp_taps` (L91), `basalt::prefill::dflash2_tap_rows` (L95), `basalt::prefill::stats` (L144), `basalt::prefill::set_keep_last` (L218), `basalt::prefill::continue_in_place` (L220), `basalt::prefill::hand_in` (L222): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.

### `include/basalt/models/qwen4exp/serve/kv_line.hpp` (1 functions, 32 lines)

- `basalt::models::qwen4exp::serve::kv_line_text` (L19, 12L): The elastic KV line of slot `b`: the cells it backs, then the main card's expert cache, then one part per later card; in: int64_t cells, int b, int64_t slots, int64_t full, const std::vector<KvLineStage>& stages; out: std::string; effects: log; calls: std::snprintf.

### `include/basalt/models/qwen4exp/serve/usage_counts.hpp` (1 functions, 14 lines)

- Trivial group: `basalt::models::qwen4exp::serve::usage_counts_wanted` (L10): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.

### `include/basalt/models/qwen4exp/shape.hpp` (7 functions, 48 lines)

- Trivial group: `basalt::models::qwen4exp::conv` (L21), `basalt::models::qwen4exp::value` (L22), `basalt::models::qwen4exp::idx_q` (L23): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::models::qwen4exp::active_shape_index_ref` (L39, 4L): The shape the loaded pack runs on (Flash-Next's until a load selects another); one model per process; in: void; out: int&; effects: pure/local.
- Trivial group: `basalt::models::qwen4exp::shape_index` (L43), `basalt::models::qwen4exp::active_shape` (L44), `basalt::models::qwen4exp::shape_is_flash` (L46): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.

### `include/basalt/models/qwen4exp/vision_geometry.hpp` (1 functions, 18 lines)

- `basalt::models::qwen4exp::vision_geometry` (L12, 5L): Qwen4-35B-A3B takes its processor's own limit (preprocessor_config.json's longest_edge, 16,777,216 pixels: 16,384 merged tokens); the other shapes keep the shared default; in: void; out: basalt::vision::Geometry; effects: pure/local; calls: shape_index.

### `src/models/qwen4exp/adapter.cpp` (23 functions, 105 lines)

- Trivial group: `basalt::models::qwen4exp::arch` (L27), `basalt::models::qwen4exp::validate` (L30), `basalt::models::qwen4exp::describe` (L32), `basalt::models::qwen4exp::run` (L34), `basalt::models::qwen4exp::max_slots` (L38): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::models::qwen4exp::pooled_slots` (L43, 7L): The slots are state slots while the K/V backs from the elastic KV (the expert cache's tail gives way to cells as a conversation grows): every slot costs its recurrent sta; in: const program::CommonOptions& o; out: bool; effects: pure/local; calls: compare, find_first_not_of, find_last_not_of, static_cast.
- Trivial group: `basalt::models::qwen4exp::reads_beside` (L51), `basalt::models::qwen4exp::blas_own_workspaces` (L53), `basalt::models::qwen4exp::kernel_stack_limit_bytes` (L55), `basalt::models::qwen4exp::gpu_modes` (L59), `basalt::models::qwen4exp::quality_flags` (L62), `basalt::models::qwen4exp::quality_window` (L63), `basalt::models::qwen4exp::side_tables` (L66), `basalt::models::qwen4exp::tokenizer_spec` (L70): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- Trivial group: `basalt::models::qwen4exp::pretokenizer` (L72), `basalt::models::qwen4exp::pretokenizers` (L74), `basalt::models::qwen4exp::token_names` (L78), `basalt::models::qwen4exp::tool_form` (L80), `basalt::models::qwen4exp::make_options` (L82), `basalt::models::qwen4exp::parse_flag` (L83): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::models::qwen4exp::planned_spec` (L87, 9L): the pack's drafter runs in windows of 8 unless --spec says otherwise (resolve_model_options); in: const program::CommonOptions& o; out: int; effects: pure/local; calls: core::model_sources, empty, open.
- Trivial group: `basalt::models::qwen4exp::finish_flags` (L96), `basalt::models::qwen4exp::make_adapter` (L103): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.

### `src/models/qwen4exp/cli/control_vectors.cpp` (1 functions, 91 lines)

- `basalt::models::qwen4exp::cli::load_control_vectors` (L20, 70L): --control-vector-scaled: llama.cpp's `common_control_vector_load` (every file's `direction.<l>` times its scale, summed; layer 0 has none) and `llama_adapter_cvec::apply`; in: const Options& o, const basalt::core::ModelGeometry& g, std::string& summary, std::string& err; out: bool; effects: log; calls: basalt::kernels::cvec_upload, basalt::log::info, basalt::log::warn, begin.

### `src/models/qwen4exp/cli/kv_batch.hpp` (1 functions, 15 lines)

- Trivial group: `basalt::models::qwen4exp::cli::kv_has_batch_kernels` (L11): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.

### `src/models/qwen4exp/cli/options.cpp` (10 functions, 219 lines)

- `basalt::models::qwen4exp::cli::profile_key` (L17, 10L): profile key; in: const basalt::core::Json& meta; out: std::string; effects: pure/local; calls: empty, get, is_string, std::to_string.
- `basalt::models::qwen4exp::cli::shipped_profiles` (L28, 4L): shipped profiles; in: const std::string& key; out: std::vector<std::string>; effects: pure/local.
- `basalt::models::qwen4exp::cli::resolve_model_options` (L33, 26L): resolve model options; in: Options& o, bool multi_gpu; out: std::optional<int>; effects: log; calls: basalt::log::error, empty.
- `basalt::models::qwen4exp::cli::prepare_input_options` (L60, 32L): prepare input options; in: Options& o; out: std::optional<int>; effects: alloc,log; calls: basalt::log::error, empty, usage.
- `basalt::models::qwen4exp::cli::validate_generation_options` (L93, 42L): validate generation options; in: const Options& o, bool multi_gpu; out: std::optional<int>; effects: alloc,log; calls: basalt::log::error, basalt::model::check_rope_flags, size, std::isfinite.
- `basalt::models::qwen4exp::cli::validate_kv_streaming` (L136, 11L): validate kv streaming; in: const Options& o; out: std::optional<int>; effects: log; calls: basalt::log::error, c_str.
- `basalt::models::qwen4exp::cli::kv_disk_error` (L148, 17L): kv disk error; in: const Options& o, bool split_mode; out: const char*; effects: pure/local; calls: basalt::core::qsa_kv_resident_min, empty, size, std::max.
- `basalt::models::qwen4exp::cli::validate_kv_disk` (L166, 7L): validate kv disk; in: const Options& o, bool split_mode; out: std::optional<int>; effects: log; calls: basalt::log::error, kv_disk_error.
- `basalt::models::qwen4exp::cli::normalize_speculation_options` (L174, 22L): normalize speculation options; in: Options& o; out: bool; effects: pure/local; calls: clear, empty, std::min.
- `basalt::models::qwen4exp::cli::sampling_options` (L197, 21L): sampling options; in: const Options& o; out: basalt::kernels::SamplerParams; effects: log; calls: basalt::log::info.

### `src/models/qwen4exp/cli/report.cpp` (4 functions, 170 lines)

- `basalt::models::qwen4exp::cli::print_routing_dump` (L15, 4L): print routing dump; in: const std::string& path, int64_t records; out: void; effects: log; calls: c_str, std::printf.
- `basalt::models::qwen4exp::cli::print_stats` (L20, 74L): print stats; in: const StatsReport& report; out: void; effects: log; calls: c_str, empty, io_report, reads.
- `basalt::models::qwen4exp::cli::print_speculation` (L95, 56L): print speculation; in: const SpeculationReport& report; out: void; effects: log,file-io; calls: complement_ready, empty, exchanges, file_read_bytes.
- `basalt::models::qwen4exp::cli::print_generation` (L152, 17L): print generation; in: const Options& o, const std::vector<int64_t>& produced, int64_t n_prompt, double total_ms, double prefill_m...; out: double; effects: log; calls: size, std::printf.

### `src/models/qwen4exp/conversation/conversation_checked.hpp` (2 functions, 24 lines)

- `basalt::core::conversation_detail::add` (L9, 5L): add; in: size_t& total, size_t n; out: bool; effects: pure/local; calls: max.
- `basalt::core::conversation_detail::product` (L14, 10L): product; in: size_t& out, std::initializer_list<uint64_t> factors; out: bool; effects: pure/local; calls: max.

### `src/models/qwen4exp/conversation/conversation_snapshot.cpp` (21 functions, 518 lines)

- `basalt::core::valid_extent` (L22, 8L): valid extent; in: const QsaState& st, int64_t upto, std::string& error; out: bool; effects: pure/local; calls: basalt::kernels::qsa_real_shapes, max.
- `basalt::core::layout` (L31, 59L): layout; in: const QsaState& st, const ModelGeometry& g, int64_t upto, bool index, Layout& l, std::string& error; out: bool; effects: pure/local; calls: basalt::kernels::kv_k8v5_key_bytes_per_head, basalt::kernels::kv_k8v5_value_bytes_per_head, basalt::kernels::kv_q4_bytes_per_head, basalt::kernels::qsa_real_shapes.
- `basalt::core::pools` (L91, 12L): pools; in: const QsaState& st, bool resident = false; out: std::array<void*, 5>; effects: pure/local.
- `basalt::core::valid` (L104, 29L): valid; in: const QsaState& st, const Layout& l, int64_t upto, std::string& error; out: bool; effects: pure/local; calls: present.
- `basalt::core::backed` (L135, 8L): An elastic state backs only a prefix of its cells; a copy past it would fault inside the driver; in: const QsaState& st, const Layout& l, std::string& error; out: bool; effects: pure/local; calls: cells, std::min, std::to_string.
- `basalt::core::transfer` (L144, 9L): transfer; in: void* dst, const void* src, size_t n, std::string& error; out: bool; effects: copy; calls: basalt::core::device_copy, cudaGetErrorString, std::string.
- `basalt::core::paged_transfer` (L156, 29L): An array of a session's shared range (QsaState::page_mul > 1) has its pages `stride` bytes apart; the image holds them end to end; in: bool to_dev, void* dev, size_t page, size_t stride, void* image, size_t n, size_t at, std::string& error; out: bool; effects: copy; calls: copy2d, cudaGetErrorString, cudaMemcpy2D, static_cast.
- `basalt::core::page_span` (L188, 9L): The pool array i (K, V, their scales: 0..3; 4 the pooled indexer keys) of `st` holding `bytes` of image: its page bytes (a pooled row for 4) and its pages' stride; in: const QsaState& st, const Layout& l, size_t bytes, size_t i, size_t& page, size_t& stride; out: void; effects: pure/local.
- `basalt::core::capture_bytes` (L199, 26L): capture bytes; in: const ConversationKv& image, const QsaState& st, const ModelGeometry& g, int64_t upto, bool index, size_t& ...; out: bool; effects: pure/local; calls: allocation_peak, conversation_detail::add, layout, push_back.
- `basalt::core::conversation_kv_capture_bytes` (L226, 4L): conversation kv capture bytes; in: const ConversationKv& image, const QsaState& st, const ModelGeometry& g, int64_t upto, bool index, size_t& ...; out: bool; effects: pure/local; calls: capture_bytes.
- `basalt::core::conversation_kv_bytes` (L231, 5L): conversation kv bytes; in: const QsaState& st, const ModelGeometry& g, int64_t upto, bool index, size_t* full_segments, std::vector<si...; out: size_t; effects: pure/local; calls: capture_bytes.
- `basalt::core::conversation_kv_save` (L237, 38L): conversation kv save; in: ConversationKv& image, const QsaState& st, const ModelGeometry& g, int64_t upto, bool index, std::string& e...; out: bool; effects: alloc; calls: backed, basalt::kernels::qsa_real_shapes, layout, page_span.
- `basalt::core::conversation_kv_validate` (L276, 5L): conversation kv validate; in: const ConversationKv& image, const QsaState& st, const ModelGeometry& g, int64_t upto, bool index, std::str...; out: bool; effects: pure/local; calls: size.
- `basalt::core::conversation_kv_validate` (L282, 19L): conversation kv validate; in: const ConversationKv& image, const std::array<uint64_t, 5>& payload, const QsaState& st, const ModelGeometr...; out: bool; effects: pure/local; calls: layout, pools, size, valid.
- `basalt::core::conversation_kv_source` (L302, 28L): conversation kv source; in: ConversationKvSource& out, const QsaState& st, const ModelGeometry& g, int64_t upto, bool index, std::strin...; out: bool; effects: pure/local; calls: backed, layout, page_span, paged_transfer.
- `basalt::core::conversation_bytes_over_ring` (L331, 20L): conversation bytes over ring; in: ConversationBytes base, const void* ring, uint64_t page_bytes, uint64_t pitch, int64_t ring_pages, int64_t ...; out: ConversationBytes; effects: copy; calls: device_copy, read, static_cast, std::max.
- `basalt::core::settle_resident` (L354, 16L): After the authoritative pools are written: the resident copies refill from them before any attention reads; in: const QsaState& st, const ModelGeometry& g, int64_t upto, std::string& error; out: bool; effects: pure/local; calls: basalt::kernels::kv_ring_restore, basalt::kernels::kv_stream_reset, basalt::kernels::qsa_real_shapes, cudaGetErrorString.
- `basalt::core::conversation_kv_restore` (L372, 16L): conversation kv restore; in: const ConversationKv& image, const QsaState& st, const ModelGeometry& g, int64_t upto, bool index, std::str...; out: bool; effects: pure/local; calls: backed, const_cast, conversation_kv_validate, layout.
- `basalt::core::conversation_kv_restore` (L389, 49L): conversation kv restore; in: ConversationKvRead& kv, const std::vector<ConversationKvTarget>& targets, const ModelGeometry& g, int64_t u...; out: bool; effects: sync/wait; calls: backed, bytes, const_cast, cudaDeviceSynchronize.
- `basalt::core::conversation_kv_copy` (L439, 29L): conversation kv copy; in: const QsaState& from, const QsaState& to, const ModelGeometry& g, int64_t upto, bool index, std::string& error; out: bool; effects: copy; calls: backed, cudaGetErrorString, cudaMemcpy2D, layout.
- `basalt::core::conversation_kv_verify` (L469, 48L): conversation kv verify; in: const ConversationKv& image, const QsaState& st, const ModelGeometry& g, int64_t upto, bool index, uint64_t...; out: bool; effects: pure/local; calls: compare, const_cast, conversation_kv_validate, data.

### `src/models/qwen4exp/conversation/conversation_state.cpp` (33 functions, 463 lines)

- `basalt::core::geometry_key` (L14, 6L): geometry key; in: const ModelGeometry& g; out: std::array<int64_t, 18>; effects: pure/local.
- `basalt::core::fail` (L21, 4L): fail; in: std::string& error, const char* message; out: bool; effects: pure/local; calls: std::string.
- `basalt::core::sync` (L26, 6L): sync; in: std::string& error; out: bool; effects: sync/wait; calls: cudaDeviceSynchronize, cudaGetErrorString, std::string.
- `basalt::core::copy` (L33, 8L): copy; in: void* dst, const void* src, size_t bytes, std::string& error; out: bool; effects: copy; calls: basalt::core::device_copy, cudaGetErrorString, fail, std::string.
- `basalt::core::owned_qsa` (L44, 1L): The session's carve: `qsa_states` keeps global ordinals and holds the owned ones [qsa_ord0, qsa_ord0 + qsa_alloc); `gdn_state` holds `gdn_alloc` rows; in: const SessionState& ss; out: size_t; effects: pure/local; calls: std::max.
- Trivial group: `basalt::core::owned` (L45): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::image_keys` (L47, 8L): image keys; in: const std::vector<ConversationImageKey>& images, size_t tokens; out: bool; effects: pure/local.
- `basalt::core::checkpoint_targets` (L56, 17L): checkpoint targets; in: const SessionState& ss, const ModelGeometry& g, size_t tokens, ConversationStateSizes& z, std::string& error; out: bool; effects: pure/local; calls: basalt::kernels::qsa_real_shapes, conversation_session_sizes, fail, max_cells.
- `basalt::core::view_validate` (L74, 22L): view validate; in: const ConversationView& view, const SessionState& ss, const ModelGeometry& g, std::string& error; out: bool; effects: pure/local; calls: begin, checkpoint_targets, conversation_checkpoint_validate, empty.
- `basalt::core::metadata_bytes` (L97, 8L): metadata bytes; in: const ConversationCheckpoint& c, size_t& total; out: bool; effects: pure/local; calls: add, product, size.
- `basalt::core::conversation_state_sizes` (L107, 23L): conversation state sizes; in: const ModelGeometry& g, ConversationStateSizes& z, std::string& error; out: bool; effects: pure/local; calls: add, basalt::kernels::ple_hc_dim, basalt::kernels::qsa_real_shapes, fail.
- `basalt::core::conversation_session_sizes` (L131, 11L): conversation session sizes; in: const ModelGeometry& g, const SessionState& ss, ConversationStateSizes& z, std::string& error; out: bool; effects: pure/local; calls: conversation_state_sizes, fail, n_gdn_layers, n_qsa_layers.
- `basalt::core::conversation_checkpoint_validate` (L143, 11L): conversation checkpoint validate; in: const ConversationCheckpoint& c, const SessionState& ss, const ModelGeometry& g, std::string& error; out: bool; effects: pure/local; calls: checkpoint_targets, fail, image_keys, owned_qsa.
- `basalt::core::state_regions` (L157, 12L): The running state's five parts, each a packed list of this session's device regions; in: const SessionState& ss, const ConversationStateSizes& z; out: std::array<std::vector<DeviceRegion>, 5>; effects: pure/local; calls: owned, owned_qsa, push_back.
- `basalt::core::state_segments` (L171, 8L): The same as the checkpoint's five byte parts; in: C& c, const SessionState& ss, const ConversationStateSizes& z; out: std::vector<Segment<P>>; effects: pure/local; calls: data, size, state_regions, std::move.
- `basalt::core::region_bytes` (L181, 18L): packed device regions as a reader: copied out on the caller's thread; in: std::vector<DeviceRegion> regions; out: ConversationBytes; effects: copy; calls: cudaMemcpy, static_cast, std::min, std::move.
- `basalt::core::size_parts` (L200, 5L): size parts; in: ConversationCheckpoint& c, const SessionState& ss, const ConversationStateSizes& z; out: void; effects: alloc; calls: owned_qsa, resize.
- `basalt::core::conversation_checkpoint_bytes` (L207, 7L): conversation checkpoint bytes; in: const SessionState& ss, const ModelGeometry& g; out: size_t; effects: pure/local; calls: conversation_session_sizes, owned_qsa.
- `basalt::core::conversation_checkpoint_save` (L215, 7L): conversation checkpoint save; in: ConversationCheckpoint& c, const SessionState& ss, const ModelGeometry& g, std::string& error; out: bool; effects: pure/local; calls: checkpoint_copy_out, checkpoint_targets, size, size_parts.
- `basalt::core::conversation_checkpoint_save_deferred` (L223, 7L): conversation checkpoint save deferred; in: CheckpointDeferral& deferral, ConversationCheckpoint& c, const SessionState& ss, const ModelGeometry& g, st...; out: bool; effects: pure/local; calls: checkpoint_targets, data, save, size.
- `basalt::core::conversation_checkpoint_save_layers` (L231, 27L): conversation checkpoint save layers; in: ConversationCheckpoint& c, const SessionState& part, const ModelGeometry& g, int64_t layer_lo, int64_t laye...; out: bool; effects: pure/local; calls: conversation_state_sizes, copy, data, fail.
- `basalt::core::conversation_checkpoint_restore` (L259, 23L): conversation checkpoint restore; in: const ConversationCheckpoint& c, SessionState& ss, const ModelGeometry& g, std::string& error; out: bool; effects: copy; calls: basalt::kernels::qsa_real_shapes, checkpoint_copy_in, conversation_checkpoint_validate, conversation_session_sizes.
- `basalt::core::conversation_snapshot_bytes` (L283, 26L): conversation snapshot bytes; in: const ConversationView& view, const SessionState& ss, const ModelGeometry& g, const QsaState* draft, size_t...; out: bool; effects: pure/local; calls: add, conversation_kv_bytes, conversation_session_sizes, fail.
- `basalt::core::conversation_snapshot_capture_bytes` (L310, 24L): conversation snapshot capture bytes; in: const ConversationKvReuse& reuse, const ConversationView& view, const SessionState& ss, const ModelGeometry...; out: bool; effects: pure/local; calls: add, capacity, conversation_kv_bytes, conversation_kv_capture_bytes.
- `basalt::core::conversation_snapshot_save` (L335, 28L): conversation snapshot save; in: SavedConversation& image, const ConversationView& view, const SessionState& ss, const ModelGeometry& g, con...; out: bool; effects: alloc; calls: back, conversation_checkpoint_save, conversation_kv_save, conversation_snapshot_capture_bytes.
- `basalt::core::conversation_snapshot_source` (L364, 24L): conversation snapshot source; in: ConversationSource& out, const ConversationView& view, const SessionState& ss, const ModelGeometry& g, cons...; out: bool; effects: alloc; calls: back, checkpoint_targets, conversation_kv_source, geometry_key.
- `basalt::core::conversation_snapshot_validate` (L389, 25L): conversation snapshot validate; in: const SavedConversation& image, const SessionState& ss, const ModelGeometry& g, const QsaState* draft, std:...; out: bool; effects: pure/local; calls: bytes, conversation_checkpoint_validate, conversation_kv_validate, empty.
- `basalt::core::conversation_snapshot_restore` (L415, 22L): conversation snapshot restore; in: const SavedConversation& image, SessionState& ss, const ModelGeometry& g, const QsaState* draft, std::strin...; out: ConversationRestore; effects: pure/local; calls: back, conversation_checkpoint_restore, conversation_kv_restore, conversation_snapshot_validate.
- `basalt::core::conversation_snapshot_bytes` (L439, 4L): the draft layer's K/V included (the stage that owns the draft head, or no layer split); in: const ConversationView& view, const SessionState& ss, const ModelGeometry& g, const QsaState& draft, size_t...; out: bool; effects: pure/local.
- `basalt::core::conversation_snapshot_capture_bytes` (L443, 5L): conversation snapshot capture bytes; in: const ConversationKvReuse& reuse, const ConversationView& view, const SessionState& ss, const ModelGeometry...; out: bool; effects: pure/local.
- `basalt::core::conversation_snapshot_save` (L448, 5L): conversation snapshot save; in: SavedConversation& image, const ConversationView& view, const SessionState& ss, const ModelGeometry& g, con...; out: bool; effects: pure/local; calls: std::move.
- `basalt::core::conversation_snapshot_validate` (L453, 6L): conversation snapshot validate; in: const SavedConversation& image, const SessionState& ss, const ModelGeometry& g, const QsaState& draft, std:...; out: bool; effects: pure/local; calls: empty, fail.
- `basalt::core::conversation_snapshot_restore` (L459, 4L): conversation snapshot restore; in: const SavedConversation& image, SessionState& ss, const ModelGeometry& g, const QsaState& draft, std::strin...; out: ConversationRestore; effects: pure/local.

### `src/models/qwen4exp/decode/dflash2.cpp` (33 functions, 1292 lines)

Issues: F3 (pos/anchor), F4 (take bounds/sync), F5 (mask flag), F20, F26.

- `basalt::core::lane_size` (L41, 8L): lane size; in: const Dflash2Config& c, int64_t n_embd, int64_t rows, int64_t draft_rows; out: LaneSize; effects: pure/local; calls: size, std::max, std::min.
- `basalt::core::lane_bytes` (L49, 4L): lane bytes; in: const Dflash2Config& c, int64_t n_embd, const LaneSize& z; out: uint64_t; effects: pure/local; calls: size.
- `basalt::core::num` (L55, 6L): An integer setting in int's range (a value outside it is refused, not truncated); in: const Json& m, const char* k, bool& ok; out: int; effects: pure/local; calls: get.
- `basalt::core::bf16_to_f32` (L62, 6L): bf16 to f32; in: uint16_t h; out: float; effects: copy; calls: std::memcpy.
- `Dflash2Config::from_meta` (L71, 51L): from meta; in: const Json& meta, const ModelGeometry& g, uint64_t section_bytes, Dflash2Config& c, std::string& err; out: bool Dflash2Config::; effects: pure/local; calls: clear, dflash2_shapes_bounded, dflash2_shapes_fit, dflash2_target_ok.
- `Dflash2Drafter::destroy_batch_graphs` (L123, 6L): destroy batch graphs; in: void; out: void Dflash2Drafter::; effects: free/destroy,graph; calls: clear, cudaGraphExecDestroy.
- `Dflash2Drafter::dev` (L146, 10L): dev; in: size_t bytes, bool& ok; out: void* Dflash2Drafter::; effects: alloc; calls: cudaGetLastError, cudaMalloc, push_back, std::max.
- `Dflash2Drafter::plan_bytes` (L157, 17L): plan bytes; in: const Dflash2Config& c, const ModelGeometry& g, int sessions, int window_rows, uint64_t section_bytes, uint...; out: uint64_t Dflash2Drafter::; effects: pure/local; calls: kernels::candidate_path_pair_floats, kernels::gqa_decode_scratch_floats, kernels::head_topk::scratch_bytes, lane_bytes.
- `Dflash2Drafter::tap_slot` (L175, 5L): tap slot; in: int64_t l; out: int Dflash2Drafter::; effects: pure/local; calls: size.
- `Dflash2Drafter::map_selector_codebooks` (L181, 25L): map selector codebooks; in: const uint16_t* pred, const uint16_t* succ, size_t bytes; out: bool Dflash2Drafter::; effects: alloc,copy,free/destroy; calls: cudaFreeHost, cudaGetLastError, cudaHostAlloc, cudaHostGetDevicePointer.
- `Dflash2Drafter::shortlist_selector` (L207, 24L): shortlist selector; in: const uint16_t* pred, const uint16_t* succ, const std::vector<int32_t>& listed, std::string& err; out: bool Dflash2Drafter::; effects: copy,log; calls: basalt::log::info, col, cudaMemcpy, data.
- `Dflash2Drafter::load` (L232, 296L): load; in: const FileRange& section, const FileRange& vocab, const Json& meta, const ModelGeometry& g, int sessions, i...; out: bool Dflash2Drafter::; effects: alloc,copy,memset,sync/wait,free/destroy,log,file-io,event,stream; calls: Dflash2Config::from_meta, assign, at, basalt::core::exp_flag.
- `Dflash2Drafter::head_logits` (L530, 6L): the native head's logits for `rows` quantized rows: a Q8_0 head held as bit planes is read by its own kernel; in: const void* x_q8_1, int rows, cudaStream_t s; out: void Dflash2Drafter::; effects: stream; calls: kernels::native_mmvq, kernels::q80p_mmvq, planes, type.
- `Dflash2Drafter::bind_bytes` (L537, 5L): bind bytes; in: const NativeHead& head, int64_t n_vocab; out: uint64_t Dflash2Drafter::; effects: pure/local; calls: Dflash2VocabMap::plan_bytes, i8p, kernels::row_logprobs_scratch_floats.
- `Dflash2Drafter::bind` (L543, 30L): bind; in: const NativeHead* head, int64_t n_vocab, std::string& err; out: bool Dflash2Drafter::; effects: pure/local; calls: destroy_batch_graphs, dev, i8p, init.
- Trivial group: `Dflash2Drafter::note_prompt` (L574): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `Dflash2Drafter::gemm` (L578, 21L): gemm; in: const Mat* const* w, const int64_t* rows, float* const* y, int n, int64_t K, const void* act, int T, const ...; out: void Dflash2Drafter::; effects: stream; calls: kernels::q8mma::run, kernels::q8mma::takes, static_cast, std::min.
- `Dflash2Drafter::kv_layers` (L602, 4L): kv layers; in: const Lane& ln, int T; out: int Dflash2Drafter::; effects: pure/local; calls: std::max, std::min.
- `Dflash2Drafter::kv_project` (L606, 15L): kv project; in: Lane& ln, int T, int l0, int l1, cudaStream_t s; out: void Dflash2Drafter::; effects: stream; calls: data, gemm, r, w.
- Trivial group: `Dflash2Drafter::ring_set_bytes` (L622): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `Dflash2Drafter::forget_before` (L626, 4L): forget before; in: int sess, int64_t pos; out: void Dflash2Drafter::; effects: pure/local; calls: guard, size, std::max.
- `Dflash2Drafter::skip_prompt_gap` (L631, 5L): skip prompt gap; in: int sess, int64_t tail; out: void Dflash2Drafter::; effects: pure/local; calls: guard, size, std::max.
- `Dflash2Drafter::rings_for` (L637, 29L): rings for; in: int sess, std::string& err; out: bool Dflash2Drafter::; effects: alloc,memset,sync/wait,free/destroy,log,stream; calls: basalt::log::info, cudaFree, cudaGetErrorString, cudaGetLastError.
- `Dflash2Drafter::commit` (L667, 47L): commit; in: int lane, int sess, int row0, int n, int64_t pos, cudaStream_t s, std::string& err; out: bool Dflash2Drafter::; effects: copy,sync/wait,stream; calls: cudaGetLastError, cudaMemcpyAsync, cudaStreamSynchronize, gemm.
- `Dflash2Drafter::commit_after` (L715, 14L): commit after; in: cudaEvent_t after, int sess, int n, int64_t pos, cudaStream_t s, std::string& err; out: bool Dflash2Drafter::; effects: event,stream; calls: commit, cudaEventRecord, cudaStreamWaitEvent.
- `Dflash2Drafter::commit_window` (L730, 59L): commit window; in: const int* sess, const int* row0, const int* n, const int64_t* pos, int count, cudaStream_t s, std::string&...; out: bool Dflash2Drafter::; effects: copy,stream; calls: cudaGetLastError, cudaMemcpyAsync, gemm, guard.
- `Dflash2Drafter::emit_solo_draft` (L790, 113L): emit solo draft; in: int sess, int64_t pos, bool use_pos_dev, cudaStream_t s; out: void Dflash2Drafter::; effects: copy,stream; calls: cudaMemcpyAsync, gather_dev, gemm, guard.
- `Dflash2Drafter::draft` (L904, 104L): draft; in: int sess, int32_t anchor, int64_t pos, cudaStream_t s, std::string& err, const kernels::CandidateDraw* draw_in; out: bool Dflash2Drafter::; effects: copy,sync/wait,free/destroy,log,graph,stream; calls: back, basalt::core::exp_flag, basalt::core::gpu_mem_info, basalt::log::info.
- `Dflash2Drafter::draft_batch` (L1009, 23L): draft batch; in: const int* sess, const int32_t* anchor, const int64_t* pos, int count, cudaStream_t s, std::string& err, co...; out: bool Dflash2Drafter::; effects: stream; calls: count, draft_pass, has_rings, on.
- `Dflash2Drafter::emit_draft_pass` (L1035, 115L): Static-shaped body of draft_pass up through sel_h + head_topk: captured per active slot-set key `[out0, sess[0..count-1]]` when use_pos_dev is true (reading each slot's p; in: const int* sess, const int64_t* pos, int count, int out0, bool use_pos_dev, cudaStream_t s; out: void Dflash2Drafter::; effects: copy,stream; calls: cudaMemcpyAsync, gather_dev, gemm, guard.
- `Dflash2Drafter::draft_pass` (L1154, 118L): One pass of draft_batch: the blocks of slots out0 ; in: const int* sess, const int32_t* anchor, const int64_t* pos, int count, int out0, cudaStream_t s, std::strin...; out: bool Dflash2Drafter::; effects: alloc,copy,sync/wait,free/destroy,log,graph,stream; calls: back, basalt::core::exp_flag, basalt::core::gpu_mem_info, basalt::log::info.
- `Dflash2Drafter::take_batch` (L1273, 10L): take batch; in: int i, cudaStream_t s, int32_t* ids, float* conf, int max_n; out: int Dflash2Drafter::; effects: sync/wait,stream; calls: cudaStreamSynchronize, drafts, std::copy, std::min.
- `Dflash2Drafter::take` (L1284, 7L): take; in: cudaStream_t s, int32_t* ids, float* conf, int max_n; out: int Dflash2Drafter::; effects: sync/wait,stream; calls: cudaStreamSynchronize, drafts, std::copy, std::min.

### `src/models/qwen4exp/decode/dmtp.cpp` (36 functions, 1134 lines)

Issues: F5/F20/F26 pattern class (parallel drafter).

- `basalt::core::num` (L39, 6L): An integer setting in int's range (a value outside it is refused, not truncated); in: const Json& m, const char* k, bool& ok; out: int; effects: pure/local; calls: get.
- `basalt::core::flag` (L46, 6L): flag; in: const Json& m, const char* k, bool& v; out: bool; effects: pure/local; calls: get.
- `basalt::core::real` (L53, 6L): real; in: const Json& m, const char* k, float& v; out: bool; effects: pure/local; calls: get, is_number, num.
- `basalt::core::text` (L60, 4L): text; in: const Json& m, const char* k, const char* want; out: bool; effects: pure/local; calls: get, is_string.
- `basalt::core::layer_list` (L66, 11L): An array's items as ints, each below `n` (a layer id): duplicates refused; in: const Json& a, int64_t n, std::vector<int>& out, std::string& err, const char* what; out: bool; effects: pure/local; calls: clear, push_back, size, std::string.
- Trivial group: `basalt::core::q8_bytes` (L78): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::layer_shapes` (L82, 6L): layer shapes; in: const DmtpConfig& c, int64_t N; out: std::vector<Shape>; effects: pure/local.
- `basalt::core::mat_bytes` (L91, 4L): The device bytes of a matrix in format f; in: wg::Format f, int64_t rows, int64_t K; out: uint64_t; effects: pure/local; calls: kernels::nvfp4p::bytes, q8_bytes.
- `basalt::core::lane_workspace` (L97, 36L): The window gemm's workspace a lane holds: every call shape of the drafter, for the most rows a call takes; in: int64_t N, int64_t lr, int64_t cr, int64_t wide, int64_t NT, int64_t KV, int64_t AQ, int64_t ff, int64_t gr...; out: void; effects: pure/local; calls: need, std::max, wg::workspace_need.
- `basalt::core::bf16_to_f32` (L134, 6L): bf16 to f32; in: uint16_t h; out: float; effects: copy; calls: std::memcpy.
- `basalt::core::pack_model` (L146, 10L): The pack's model, read from the GGUF metadata's general.name; a trailing parenthesized part (the projector's tag) is not the model's name, and an unnamed pack reads as em; in: const Json& meta; out: std::string; effects: alloc; calls: empty, find, get, is_string.
- `DmtpConfig::from_meta` (L159, 64L): from meta; in: const Json& meta, const ModelGeometry& g, uint64_t section_bytes, DmtpConfig& c, std::string& err; out: bool DmtpConfig::; effects: pure/local; calls: dmtp_shapes_bounded, dmtp_shapes_fit, empty, flag.
- `DmtpDrafter::dev` (L242, 10L): dev; in: size_t bytes, bool& ok; out: void* DmtpDrafter::; effects: alloc; calls: cudaGetLastError, cudaMalloc, push_back, std::max.
- `DmtpDrafter::plan_bytes` (L253, 52L): plan bytes; in: const DmtpConfig& c, const ModelGeometry& g, int sessions, uint64_t section_bytes, uint64_t head_bytes, int...; out: uint64_t DmtpDrafter::; effects: pure/local; calls: kernels::gqa_decode_scratch_floats, kernels::q80_screen_bytes, kernels::q80_screen_supported, kernels::q80_screen_topk_scratch_bytes.
- `DmtpDrafter::tap_slot` (L306, 5L): tap slot; in: int64_t l; out: int DmtpDrafter::; effects: pure/local; calls: size.
- `DmtpDrafter::set_case_dump` (L314, 14L): set case dump; in: std::string path; out: void DmtpDrafter::; effects: alloc,memset,log; calls: basalt::log::warn, clear, cudaHostAlloc, std::memset.
- `DmtpDrafter::case_note` (L330, 9L): A commit's tap rows to the host history, with their positions (the taps are overwritten by the next window); in: int lane, int row0, int n, int64_t pos, cudaStream_t s; out: void DmtpDrafter::; effects: copy,stream; calls: cudaMemcpyAsync, empty, push_back, tap_ld.
- `DmtpDrafter::case_write` (L341, 25L): The trigger round's case: the header, the block's tokens and rows, h_mtp, the context's taps and positions; in: int64_t pos; out: void DmtpDrafter::; effects: free/destroy,log,file-io; calls: basalt::log::error, basalt::log::info, c_str, clear.
- `DmtpDrafter::load` (L367, 279L): load; in: const FileRange& section, const FileRange& vocab, const Json& meta, const ModelGeometry& g, int sessions, i...; out: bool DmtpDrafter::; effects: alloc,copy,memset,sync/wait,free/destroy,log,file-io,event,stream; calls: DmtpConfig::from_meta, Free, assign, basalt::log::info.
- `DmtpDrafter::bind_bytes` (L647, 8L): bind bytes; in: const NativeHead& head, int64_t n_vocab; out: uint64_t DmtpDrafter::; effects: pure/local; calls: Dflash2VocabMap::plan_bytes, i8p, kernels::q80_screen_bytes, kernels::q80_screen_supported.
- `DmtpDrafter::bind` (L656, 35L): bind; in: const NativeHead* head, int64_t n_vocab, std::string& err; out: bool DmtpDrafter::; effects: sync/wait; calls: cudaDeviceSynchronize, dev, i8p, init.
- Trivial group: `DmtpDrafter::note_prompt` (L692): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `DmtpDrafter::gemm` (L696, 4L): gemm; in: const Mat* w, const int64_t* rows, float* const* y, int n, int64_t K, const void* act, int T, const kernels...; out: void DmtpDrafter::; effects: stream.
- `DmtpDrafter::gemm` (L701, 9L): gemm; in: wg::Format fmt, const Mat* w, const int64_t* rows, float* const* y, int n, int64_t K, const void* act, int ...; out: void DmtpDrafter::; effects: stream.
- `DmtpDrafter::mix` (L711, 30L): mix; in: const Mixer& m, const Mat& inject, int T, cudaStream_t s, float* out, int row0; out: void DmtpDrafter::; effects: stream; calls: dk::dmtp_gate_pre, dk::dmtp_hc_norm, dk::dmtp_mix_mean, gemm.
- `DmtpDrafter::commit` (L742, 43L): commit; in: int lane, int sess, int row0, int n, int64_t pos, cudaStream_t s, std::string& err; out: bool DmtpDrafter::; effects: copy,sync/wait,stream; calls: case_note, cudaGetLastError, cudaMemcpyAsync, cudaStreamSynchronize.
- `DmtpDrafter::commit_after` (L786, 9L): commit after; in: cudaEvent_t after, int sess, int n, int64_t pos, cudaStream_t s, std::string& err; out: bool DmtpDrafter::; effects: event,stream; calls: commit, cudaEventRecord, cudaStreamWaitEvent.
- `DmtpDrafter::commit_window` (L796, 53L): commit window; in: const int* sess, const int* row0, const int* n, const int64_t* pos, int count, cudaStream_t s, std::string&...; out: bool DmtpDrafter::; effects: copy,stream; calls: case_note, cudaGetLastError, cudaMemcpyAsync, gemm.
- `DmtpDrafter::draft` (L850, 25L): draft; in: int sess, int32_t anchor, int64_t pos, cudaStream_t s, std::string& err; out: bool DmtpDrafter::; effects: copy,stream; calls: back, cudaMemcpyAsync, draft_launch, empty.
- `DmtpDrafter::block_seq` (L878, 141L): The block: the T1 conditioner (delta = up (down (RMSNorm (h_mtp)))), then the layers, then the head and the selector over the scored rows (the walk starts from T1, read o; in: int sess, const float* emb, const float* h_mtp, cudaStream_t s; out: void DmtpDrafter::; effects: stream; calls: conv, debug_hidden, dk::dmtp_block_init, dk::dmtp_conditioner_norm.
- `DmtpDrafter::capture` (L1023, 47L): The session's draft graph, captured on the drafter's own stream (the rings' pointers and the MTP's outputs bake in; a graph launches on any stream); in: int sess, bool staged, const float* emb, const float* h_mtp, std::string& err; out: bool DmtpDrafter::; effects: copy,sync/wait,free/destroy,graph,stream; calls: block_seq, cudaGetErrorString, cudaGraphDestroy, cudaGraphInstantiate.
- `DmtpDrafter::draft_launch` (L1071, 23L): draft launch; in: int sess, const float* emb, const float* h_mtp, int64_t pos, cudaStream_t s, bool staged, std::string& err; out: bool DmtpDrafter::; effects: graph,stream; calls: capture, count, cudaGetErrorString, cudaGetLastError.
- `DmtpDrafter::draft_core` (L1095, 4L): draft core; in: int sess, const float* emb, const float* h_mtp, int64_t pos, cudaStream_t s, std::string& err; out: bool DmtpDrafter::; effects: stream; calls: draft_launch, on, send.
- `DmtpDrafter::take` (L1100, 11L): take; in: cudaStream_t s, int32_t* ids, float* conf, int max_n; out: int DmtpDrafter::; effects: sync/wait,stream; calls: case_write, cudaStreamSynchronize, drafts, std::copy.
- `DmtpDrafter::set_draft_sources` (L1112, 5L): set draft sources; in: const int32_t* t1_tok, const float* t1_prob, const float* h_mtp; out: void DmtpDrafter::; effects: pure/local.
- `DmtpDrafter::prewarm` (L1118, 15L): prewarm; in: std::string& err; out: bool DmtpDrafter::; effects: log; calls: basalt::core::gpu_mem_info, basalt::log::info, capture, size.

### `src/models/qwen4exp/decode/expert_dispatch.cpp` (4 functions, 507 lines)

Issues: F13 (layer counter), F14 (ext_kind), F15 (h_slot sizing).

- `basalt::core::advise_routed` (L43, 14L): Read-ahead for what the CPU tier may read from the file: every routed id that no GPU holds; in: ExpertDispatch& d, const int32_t* ids, int64_t n; out: void; effects: pure/local; calls: advise_cpu, has.
- `basalt::core::expert_pool_dispatch` (L58, 19L): expert pool dispatch; in: void* user, const float*, const int32_t*, const float*, int64_t n_embd, int64_t, float*; out: void; effects: pure/local.
- `basalt::core::expert_pool_dispatch_multi` (L89, 310L): expert pool dispatch multi; in: ExpertDispatch& d, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out; out: void; effects: alloc,memset,sync/wait,log,file-io; calls: ExpertTier::bus_by_rows, JobOfReset, act_quant_any, advise_routed.
- `basalt::core::expert_hit_run` (L400, 104L): expert hit run; in: void* user, void* stream, HitPhase phase, const int32_t* ids, int64_t k; out: void; effects: alloc,copy,memset,event,stream; calls: admit, basalt::kernels::add_inplace, basalt::kernels::cpu::expert_layout, basalt::kernels::moe_hit_grouped_s2.

### `src/models/qwen4exp/decode/kv_arena.cpp` (11 functions, 181 lines)

Issues: F6 (zero page_bytes, overflow).

- `KvArena::open` (L17, 35L): open; in: const std::vector<uint64_t>& page_bytes, int64_t pages, int64_t page_cells, std::string& err, const std::ve...; out: bool KvArena::; effects: alloc,free/destroy; calls: close, cudaGetLastError, cudaMalloc, empty.
- Trivial group: `KvArena::set_contents` (L53): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `KvArena::close` (L57, 14L): close; in: void; out: void KvArena::; effects: sync/wait,free/destroy; calls: clear, cudaDeviceSynchronize, cudaFree, empty.
- `KvArena::need` (L72, 6L): need; in: const Array& a, int64_t cells; out: uint64_t KvArena::; effects: pure/local; calls: std::min.
- `KvArena::recount` (L79, 6L): recount; in: void; out: void KvArena::; effects: pure/local; calls: mapped, std::max, std::min.
- `KvArena::mapped_bytes` (L86, 5L): mapped bytes; in: void; out: uint64_t KvArena::; effects: pure/local; calls: mapped.
- `KvArena::bytes_for` (L92, 5L): bytes for; in: int64_t cells; out: uint64_t KvArena::; effects: pure/local; calls: need.
- `KvArena::grow_bytes` (L98, 6L): grow bytes; in: int64_t cells; out: uint64_t KvArena::; effects: pure/local; calls: mapped, need, std::max.
- `KvArena::map` (L105, 39L): map; in: int64_t cells, std::string& err; out: bool KvArena::; effects: alloc,copy,memset,sync/wait; calls: basalt::core::device_copy, basalt::core::gpu_mem_info, cudaDeviceSynchronize, cudaGetErrorString.
- `KvArena::unmap` (L145, 25L): unmap; in: int64_t cells, std::string& err; out: bool KvArena::; effects: sync/wait; calls: back, cudaDeviceSynchronize, cudaGetErrorString, cudaGetLastError.
- `KvArena::unmap_bytes` (L171, 9L): unmap bytes; in: int64_t cells; out: uint64_t KvArena::; effects: pure/local; calls: need, rbegin, rend.

### `src/models/qwen4exp/decode/layer.cpp` (83 functions, 1706 lines)

Issues: F22 (KV globals), F23 (Cursor overflow), F27.

- Trivial group: `basalt::core::q8k_bytes` (L56), `basalt::core::sform_of` (L60): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::plane_ptrs` (L80, 6L): plane ptrs; in: const WeightRef& r, const std::string& name, Planes& out, std::string& err; out: bool; effects: log; calls: c_str, std::snprintf, std::to_string.
- Trivial group: `basalt::core::project_bf16` (L88): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::gemv_quantized` (L105, 32L): anything else quantized -> Q8_K, via `quantize_q8_K` + `s_gemv_q8k_split` Getting it wrong is worth a percent on the GEMV - a plausible vector, not a broken one; in: const WeightRef& w, const Planes& p, const basalt::kernels::SForm& f, const uint8_t* x80, const uint8_t* xq...; out: bool; effects: pure/local; calls: native_mmvq, native_quantize_q8_1, s2_gemv_q8, s_gemv_q8_0_split.
- Trivial group: `basalt::core::qsa_set_kv_int8` (L139), `basalt::core::qsa_kv_int8` (L140), `basalt::core::qsa_set_kv_q4` (L141), `basalt::core::qsa_set_kv_fp4` (L142), `basalt::core::qsa_set_kv_hybrid` (L143), `basalt::core::qsa_kv_hybrid` (L144), `basalt::core::qsa_set_kv_k8v5` (L145), `basalt::core::qsa_kv_k8v5` (L146): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::gdn_buffers_bytes` (L147, 33L): gdn buffers bytes; in: const ModelGeometry& g; out: uint64_t; effects: pure/local; calls: q8k_bytes.
- Trivial group: `basalt::core::gdn_buffers_init` (L180): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::gdn_layer` (L185, 85L): gdn layer; in: const WeightTable& tables, const ModelGeometry& g, int64_t layer, const GdnBuffers& b, const float* mixed, ...; out: bool; effects: pure/local; calls: fused_gdn_ab, fused_gdn_conv_l2, fused_gdn_step_norm, gemv_quantized.
- `basalt::core::moe_buffers_bytes` (L271, 25L): moe buffers bytes; in: const ModelGeometry& g, int64_t k; out: uint64_t; effects: pure/local; calls: basalt::kernels::native_q8_1_bytes, basalt::kernels::shared_expert_scratch_bytes, q8k_bytes.
- Trivial group: `basalt::core::moe_buffers_init` (L296): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::moe_route` (L297, 20L): moe route; in: const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b, const flo...; out: bool; effects: pure/local; calls: basalt::kernels::doorbell_publish, dense, get, name.
- `basalt::core::moe_route_window` (L320, 19L): The verify window's routing: n tokens' logits in one BF16 projection and their top-k in one launch, each token bitwise what `moe_route` gives it (the projection is the sa; in: const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b, const flo...; out: bool; effects: pure/local; calls: bf16_gemv_fp32_mmvf_cols, get, moe_route, name.
- `basalt::core::moe_shared` (L339, 34L): moe shared; in: const WeightTable& tables, const ModelGeometry& g, int64_t layer, const MoEBuffers& b, const float* x, void...; out: bool; effects: pure/local; calls: get, name, plane_ptrs, quantize_q8_0.
- `basalt::core::moe_combine_parts` (L373, 16L): moe combine parts; in: const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b, const float* parts, float* out, void...; out: bool; effects: pure/local; calls: native_moe_combine, std::to_string, what.
- `basalt::core::dense_ffn_token` (L390, 21L): A dense model's feed-forward for one token: down(silu(gate x) * up x), written to `out` (the residual's update); in: const WeightTable& tables, const ModelGeometry& g, int64_t layer, const MoEBuffers& b, const float* x, floa...; out: bool; effects: pure/local; calls: get, name, native_quantize_q8_1, shared_expert_multi_rows.
- `basalt::core::moe_finish` (L411, 7L): moe finish; in: const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b, const flo...; out: bool; effects: pure/local; calls: dense, dense_ffn_token, moe_combine_parts, moe_shared.
- `basalt::core::layer_verify_compatible` (L418, 8L): layer verify compatible; in: std::string& why; out: bool; effects: pure/local.
- Trivial group: `basalt::core::layer_set_fused_gr` (L426), `basalt::core::layer_set_shared_early` (L427): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::moe_layer` (L428, 7L): moe layer; in: const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b, const flo...; out: bool; effects: pure/local; calls: moe_finish, moe_route.
- Trivial group: `basalt::core::qsa_shapes` (L439), `basalt::core::align_up16` (L441), `basalt::core::take` (L443), `basalt::core::take_bytes` (L443): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::kv_plan` (L463, 15L): kv plan; in: const QsaShapes& s, int64_t max_cells, int64_t ring_cells; out: KvPlan; effects: pure/local; calls: qsa_kv_resident_min, std::max.
- Trivial group: `basalt::core::kv_elastic_state` (L481): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::identity_page_table` (L487, 18L): A whole-in-VRAM state's page table is the identity (logical page p at p * page_mul) and nothing writes it: one table per (device, pages, multiplier) serves every such sta; in: int64_t pages, int64_t mul; out: int32_t*; effects: alloc,copy; calls: basalt::core::device_copy, cudaGetDevice, cudaGetLastError, cudaMalloc.
- `basalt::core::kv_pool_bytes` (L505, 14L): kv pool bytes; in: const QsaShapes& s, int64_t pages, bool k8v5, bool hybrid, bool int8; out: uint64_t; effects: pure/local; calls: basalt::kernels::kv_k8v5_bytes_per_head, basalt::kernels::kv_q4_bytes_per_cell, basalt::kernels::kv_q4_bytes_per_head, basalt::kernels::kv_q8_bytes_per_cell.
- Trivial group: `basalt::core::qsa_set_kv_resident` (L521), `basalt::core::qsa_kv_resident` (L522), `basalt::core::qsa_set_kv_disk_dir` (L523), `basalt::core::qsa_kv_disk_dir` (L524), `basalt::core::qsa_kv_resident_min` (L525), `basalt::core::qsa_kv_host_bytes` (L526): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::qsa_state_bytes` (L528, 19L): qsa state bytes; in: const ModelGeometry& g, int64_t max_cells, bool with_rope, int64_t ring_cells; out: uint64_t; effects: pure/local; calls: align_up16, basalt::kernels::kv_stream_map_bytes, basalt::kernels::qsa_step_bytes, kv_elastic_state.
- `basalt::core::qsa_state_init` (L548, 349L): qsa state init; in: const ModelGeometry& g, int64_t max_cells, void* base, QsaState& st, const QsaState* share_rope, int64_t ri...; out: uint64_t; effects: alloc,copy,sync/wait,free/destroy,log; calls: KvArena, array, assign, basalt::core::device_copy.
- Trivial group: `basalt::core::qsa_set_kv_elastic` (L898), `basalt::core::qsa_kv_elastic` (L899), `basalt::core::qsa_set_kv_lazy` (L900), `basalt::core::qsa_set_kv_group` (L901): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::qsa_state_release` (L903, 14L): qsa state release; in: QsaState& st; out: void; effects: free/destroy; calls: cudaFreeHost.
- `basalt::core::qsa_state_zero` (L918, 46L): qsa state zero; in: const QsaState& st, const ModelGeometry& g, void* stream; out: void; effects: memset,stream; calls: basalt::kernels::kv_k8v5_key_bytes_per_head, basalt::kernels::kv_k8v5_value_bytes_per_head, basalt::kernels::kv_q4_bytes_per_head, basalt::kernels::kv_stream_reset.
- `basalt::core::qsa_prompt_layout` (L967, 59L): The prompt-time state's layout, the pool part as qsa_state_init's whole-in-VRAM one; in: const ModelGeometry& g, int64_t max_cells, uint8_t* base, QsaState& st; out: uint64_t; effects: pure/local; calls: basalt::kernels::kv_k8v5_key_bytes_per_head, basalt::kernels::kv_k8v5_value_bytes_per_head, basalt::kernels::kv_q4_bytes_per_head, qsa_shapes.
- `basalt::core::qsa_prompt_state_bytes` (L1028, 4L): qsa prompt state bytes; in: const ModelGeometry& g, int64_t max_cells; out: uint64_t; effects: pure/local; calls: align_up16, qsa_prompt_layout, reinterpret_cast.
- Trivial group: `basalt::core::qsa_prompt_state_carve` (L1033): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::qsa_prompt_state_clear` (L1037, 4L): qsa prompt state clear; in: const QsaState& st, const ModelGeometry& g, void* stream; out: void; effects: pure/local; calls: basalt::kernels::kv_ring_table, qsa_state_zero.
- `basalt::core::qsa_state_copy_cells` (L1042, 77L): qsa state copy cells; in: QsaState& dst, const QsaState& src, const ModelGeometry& g, int64_t cell0, int64_t cell1, const DeviceCopy&...; out: bool; effects: pure/local; calls: basalt::kernels::kv_k8v5_key_bytes_per_head, basalt::kernels::kv_k8v5_value_bytes_per_head, basalt::kernels::kv_q4_bytes_per_head, copy.
- `basalt::core::qsa_attn_pools` (L1120, 10L): qsa attn pools; in: const QsaState& st; out: basalt::kernels::QsaAttnPools; effects: pure/local.
- `basalt::core::qsa_kv_resolve` (L1131, 12L): qsa kv resolve; in: const QsaState& st, const ModelGeometry& g, const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t ...; out: void; effects: pure/local; calls: basalt::kernels::kv_stream_resolve, basalt::kernels::kv_stream_resolve_disk, dev_for_layer, qsa_attn_pools.
- `basalt::core::qsa_buffers_bytes` (L1144, 13L): qsa buffers bytes; in: const ModelGeometry& g, int64_t max_cells; out: uint64_t; effects: pure/local; calls: align_up16, basalt::kernels::qsa_decode_attn_scratch_floats, basalt::kernels::qsa_selection_width, q8k_bytes.
- Trivial group: `basalt::core::qsa_buffers_init` (L1157): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::stage_timing_enable` (L1178, 11L): stage timing enable; in: void; out: bool; effects: event; calls: cudaEventCreate.
- `basalt::core::stage_timing_name` (L1190, 6L): stage timing name; in: int slot, const char* name; out: void; effects: pure/local.
- `basalt::core::st_begin` (L1197, 3L): st begin; in: int64_t layer, int slot, void* stream; out: void; effects: event,stream; calls: cudaEventRecord.
- `basalt::core::st_end` (L1201, 3L): st end; in: int64_t layer, int slot, void* stream; out: void; effects: event,stream; calls: cudaEventRecord.
- `basalt::core::stage_timing_report` (L1205, 37L): stage timing report; in: int64_t n_layers; out: void; effects: sync/wait,log,event; calls: basalt::log::raw, cudaDeviceSynchronize, cudaEventElapsedTime.
- `basalt::core::qsa_layer` (L1248, 131L): qsa layer; in: const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t pos, int32_t pos_base, const QsaS...; out: bool; effects: copy,stream; calls: basalt::kernels::copy_i32_from_mapped, basalt::kernels::fwht256_inplace_cuda, basalt::kernels::kv_append_k8v5_step, basalt::kernels::kv_append_q4_step.
- `basalt::core::doorbell_init` (L1382, 4L): doorbell init; in: const ModelGeometry& g, int64_t k, Doorbell& db; out: uint64_t; effects: alloc,memset,log; calls: alloc, basalt::log::error, cudaHostAlloc, cudaHostGetDevicePointer.
- `basalt::core::doorbell_free` (L1386, 1L): doorbell free; in: Doorbell& db; out: void; effects: free/destroy; calls: cudaFreeHost.
- `basalt::core::doorbell_reset` (L1387, 4L): doorbell reset; in: const Doorbell& db; out: void; effects: pure/local.
- `basalt::core::embed_row` (L1392, 55L): embed row; in: const WeightTable& tables, const ModelGeometry& g, int64_t token, float* out_dev, void* stream, std::string...; out: bool; effects: pure/local; calls: basalt::kernels::embedding_gather, find, gather_one, native_embed.
- `basalt::core::lm_head_mix` (L1447, 21L): lm head mix; in: const WeightTable& tables, const ModelGeometry& g, const BlockBuffers& bb, void* stream, std::string& err; out: bool; effects: pure/local; calls: basalt::kernels::gr_read, find, mix_form.
- `basalt::core::lm_head` (L1469, 17L): lm head; in: const WeightTable& tables, const ModelGeometry& g, const BlockBuffers& bb, float* logits, void* stream, std...; out: bool; effects: pure/local; calls: basalt::kernels::quantize_q8_K, find, gemv_quantized, lm_head_mix.
- `basalt::core::block_buffers_bytes` (L1487, 13L): block buffers bytes; in: const ModelGeometry& g; out: uint64_t; effects: pure/local; calls: align_up16, basalt::kernels::gr_workspace_bytes, q8k_bytes.
- Trivial group: `basalt::core::block_buffers_init` (L1500): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::dump_stride_floats` (L1506, 14L): per layer; this enqueues one slice of it as a device-to-host copy; in: const ModelGeometry& g; out: uint64_t; effects: pure/local.
- `basalt::core::dump_slot` (L1520, 6L): dump slot; in: float* dump, const ModelGeometry& g, int64_t layer, const float* src, uint64_t off, uint64_t n, void* stream; out: void; effects: copy,stream; calls: cudaMemcpyAsync, dump_stride_floats.
- `basalt::core::dump_half` (L1526, 4L): dump half; in: const BlockBuffers& bb, const ModelGeometry& g, int64_t layer, const float* src, uint64_t off, uint64_t n, ...; out: void; effects: pure/local; calls: dump_slot.
- `basalt::core::block_layer_pre` (L1530, 116L): block layer pre; in: const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t pos, int32_t pos_base, const GdnB...; out: bool; effects: pure/local; calls: basalt::kernels::cvec, basalt::kernels::fused_gr_read, basalt::kernels::fused_gr_supported, basalt::kernels::ple_block.
- `basalt::core::ple_issue_token` (L1646, 7L): ple issue token; in: const PleRun& p, std::string& err; out: bool; effects: pure/local; calls: basalt::kernels::ngram_rows, issue, ready.
- `basalt::core::ple_finish_token` (L1654, 10L): ple finish token; in: const PleRun& p, void* stream, std::string& err; out: bool; effects: copy,stream; calls: basalt::kernels::ple_n_embd, collect, cudaMemcpyAsync, ready.
- `basalt::core::ple_stage_token` (L1665, 4L): ple stage token; in: const PleRun& p, void* stream, std::string& err; out: bool; effects: pure/local; calls: ple_finish_token, ple_issue_token.
- `basalt::core::ple_run_scratch_bytes` (L1670, 4L): ple run scratch bytes; in: void; out: uint64_t; effects: pure/local; calls: basalt::kernels::ple_block_scratch_bytes, basalt::kernels::ple_hc_dim.
- `basalt::core::block_layer_post` (L1675, 25L): block layer post; in: const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& mb, const Bl...; out: bool; effects: pure/local; calls: basalt::kernels::cvec, basalt::kernels::cvec_apply, basalt::kernels::fused_gr_supported, covers.
- `basalt::core::block_layer` (L1700, 6L): block layer; in: const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t pos, int32_t pos_base, const GdnB...; out: bool; effects: pure/local; calls: block_layer_post, block_layer_pre.

### `src/models/qwen4exp/decode/layout.cpp` (5 functions, 184 lines)

Issues: F7 (geometry products in want-tables).

- `basalt::core::fail` (L37, 8L): fail; in: std::string& err, const LayerView& v, const char* suffix, const char* what, int64_t got, int64_t want; out: bool; effects: log; calls: c_str, layer, name, std::snprintf.
- `basalt::core::check_one` (L46, 99L): check one; in: const WeightTable& t, const ModelGeometry& g, int64_t layer, std::string& err; out: bool; effects: log; calls: c_str, dense, dense_only, fail.
- Trivial group: `LayerView::name` (L148): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::check_layer` (L152, 7L): check layer; in: const WeightTable& table, const ModelGeometry& g, int64_t layer, std::string& err; out: bool; effects: pure/local; calls: check_one, std::to_string.
- `basalt::core::check_all` (L160, 23L): check all; in: const WeightTable& table, const ModelGeometry& g, std::string& err; out: bool; effects: log; calls: check_one, is_qsa_layer, n_gdn_layers, n_qsa_layers.

### `src/models/qwen4exp/decode/mtp/batching.cpp` (5 functions, 67 lines)

- `MtpDrafter::keep_rows` (L7, 10L): keep rows; in: const float* R_rows, int rows, std::string& err; out: const float* MtpDrafter::; effects: copy; calls: cudaMemcpyAsync, on_device.
- `MtpDrafter::draft_seq` (L18, 15L): draft seq; in: int id, const float* R_rows, int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts, std::string& ...; out: bool MtpDrafter::; effects: copy; calls: cudaMemcpyAsync, draft_rows, flush, on_device.
- `MtpDrafter::flush` (L34, 7L): flush; in: int id, std::string& err; out: bool MtpDrafter::; effects: pure/local; calls: data, empty, prefill_cur, size.
- `MtpDrafter::defer_rows` (L42, 18L): defer rows; in: int id, const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err; out: bool MtpDrafter::; effects: copy; calls: catch_up, cudaMemcpyAsync, empty, end.
- `MtpDrafter::catch_up` (L61, 4L): catch up; in: int id, const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err; out: bool MtpDrafter::; effects: pure/local; calls: flush, prefill_cur, use_store.

### `src/models/qwen4exp/decode/mtp/branches.cpp` (5 functions, 82 lines)

- `MtpDrafter::pf_fork` (L10, 18L): The attention projections' weights (fc_embedding, k, v, o) into L2 by the prefetch stream, from this point of `from` on, while the chain's latency-bound kernels run; join; in: cudaStream_t from; out: void MtpDrafter::; effects: event,stream; calls: basalt::kernels::dense_tc_l2_prefetch, cudaEventRecord, cudaStreamWaitEvent, pf.
- `MtpDrafter::prefetch_end` (L29, 6L): prefetch end; in: cudaStream_t cs; out: void MtpDrafter::; effects: event,stream; calls: cudaEventRecord, cudaStreamWaitEvent.
- `MtpDrafter::step_end` (L39, 9L): The end of chain step j: its token and probability to the mapped outputs and the next step's token, in one launch that also sets the conditional handles this step ends wi; in: int j; out: bool MtpDrafter::; effects: pure/local; calls: mtp_step_end.
- `MtpDrafter::diag_top` (L49, 24L): diag top; in: int j, int k, int32_t* ids, float* probs; out: int MtpDrafter::; effects: pure/local; calls: back, begin, emplace_back, end.
- `MtpDrafter::end_branches` (L74, 6L): end branches; in: void; out: void MtpDrafter::; effects: pure/local; calls: join, prefetch_end.

### `src/models/qwen4exp/decode/mtp/conditional.cpp` (2 functions, 116 lines)

- `MtpDrafter::prewarm` (L10, 16L): [round, h1 <- rule(p0)] -> IF h1 [step 1, h2 <- rule(p0, p1)] -> IF h2 [...] ; in: std::string& err; out: bool MtpDrafter::; effects: pure/local; calls: capture_cond, empty, on_device, std::min.
- `MtpDrafter::capture_cond` (L27, 87L): capture cond; in: int T, int steps; out: bool MtpDrafter::; effects: sync/wait,free/destroy,log,graph,stream; calls: basalt::log::warn, c_str, cudaGetErrorString, cudaGetLastError.

### `src/models/qwen4exp/decode/mtp/context.cpp` (4 functions, 76 lines)

- `MtpDrafter::ctx_note` (L8, 6L): ctx note; in: int64_t t; out: void MtpDrafter::; effects: pure/local; calls: push_back, size.
- `MtpDrafter::note_candidates` (L15, 8L): note candidates; in: const int32_t* ids, int n; out: void MtpDrafter::; effects: pure/local; calls: ctx_note, size.
- `MtpDrafter::begin_request` (L24, 25L): begin request; in: const int64_t* prompt, int64_t n; out: void MtpDrafter::; effects: memset; calls: begin, clear, ctx_note, cudaMemsetAsync.
- `MtpDrafter::ctx_flush` (L51, 23L): The queued tokens' head rows into the next free context rows, ahead of the draft graphs on the same stream; in: cudaStream_t cs; out: void MtpDrafter::; effects: copy,stream; calls: basalt::kernels::gather_rows, basalt::kernels::q5k_proxy_pack, basalt::kernels::q80_proxy_pack, basalt::kernels::q80_to_q40.

### `src/models/qwen4exp/decode/mtp/draft.cpp` (7 functions, 260 lines)

Issues: F2 (-1 draft returned), F20 (done_event record unchecked).

- `MtpDrafter::draft` (L10, 12L): draft; in: int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts, std::string& err, float* probs, int* n_drafts; out: bool MtpDrafter::; effects: copy; calls: cudaMemcpyAsync, draft_rows, on_device.
- `MtpDrafter::draft_rows` (L23, 171L): draft rows; in: int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts, std::string& err, float* probs, int* n_drafts; out: bool MtpDrafter::; effects: copy,sync/wait,file-io,graph,stream; calls: Clock::now, basalt::core::device_copy, basalt::kernels::ngram_rows, basalt::platform::load_fence.
- `MtpDrafter::done_event` (L198, 6L): The drafts the device made past the ones draft() waited for: its conditional graph runs the chain on while the host does other work; in: void; out: cudaEvent_t MtpDrafter::; effects: event; calls: cudaEventCreateWithFlags, cudaEventRecord, on_device.
- `MtpDrafter::draft_more` (L205, 10L): draft more; in: int have, int32_t* drafts, float* probs; out: int MtpDrafter::; effects: pure/local; calls: basalt::platform::load_fence.
- `MtpDrafter::stage_rows` (L216, 14L): stage rows; in: const float* R_rows, int n, const float** staged, std::string& err; out: bool MtpDrafter::; effects: copy,sync/wait,stream; calls: cudaMemcpyAsync, cudaStreamSynchronize, on_device.
- `MtpDrafter::draft_from` (L231, 12L): draft from; in: const float* R_rows, int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts, std::string& err, flo...; out: bool MtpDrafter::; effects: copy; calls: cudaMemcpyAsync, draft_rows, on_device.
- `MtpDrafter::draft_first` (L244, 14L): draft first; in: int T, const float* R_row, int32_t token, int64_t cell, int32_t* drafts, std::string& err, float* probs, in...; out: bool MtpDrafter::; effects: copy; calls: basalt::core::device_copy, data, draft_rows, on_device.

### `src/models/qwen4exp/decode/mtp/forward.cpp` (5 functions, 406 lines)

- Trivial group: `basalt::core::dec_draft_par` (L15): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::dec_draft_hcf` (L18, 5L): Every hyper-connection read of those graphs (and the MLP read's router) as the one-kernel read, whose bits are fused_gr_read_multi's; in: void; out: bool; effects: pure/local; calls: basalt::kernels::hc_fused_supported, basalt::models::qwen4exp::shape_is_flash.
- `basalt::core::hcf_args` (L25, 10L): The one-kernel hyper-connection read of the rows fa[0..T) (rows at the layer's fixed strides); in: const basalt::kernels::FusedGrArgs* fa, int T, float* xn, int n_embd; out: basalt::kernels::HcFusedArgs; effects: pure/local.
- `MtpDrafter::record_hidden` (L39, 10L): The hidden input branch: h2_ <- fc_hidden(rms(R) * w) per stream, T rows; in: const float* R, int T, uint8_t* xq, cudaStream_t cs; out: void MtpDrafter::; effects: stream; calls: f32, native_mmvq, native_qsa_rms_norm_weighted, native_quantize_q8_1.
- `MtpDrafter::record_forward` (L51, 353L): record forward; in: int T, int step_row0, cudaStream_t cs, std::string& err, bool reuse_row; out: bool MtpDrafter::; effects: alloc,copy,file-io,stream; calls: PdlScope, add_streams_broadcast, basalt::kernels::cpu::q2_blob_bytes, basalt::kernels::q5k_proxy_top1.

### `src/models/qwen4exp/decode/mtp/graphs.cpp` (7 functions, 118 lines)

- `basalt::core::finish_capture` (L8, 18L): finish capture; in: cudaStream_t cs, bool ok, cudaGraphExec_t& exec, const char* what, std::string& err; out: bool; effects: sync/wait,free/destroy,graph,stream; calls: cudaGetErrorString, cudaGraphDestroy, cudaGraphInstantiate, cudaGraphUpload.
- `MtpDrafter::capture_prefill` (L28, 10L): capture prefill; in: int T, std::string& err; out: bool MtpDrafter::; effects: stream; calls: copy_i32_from_mapped, cudaStreamBeginCapture, finish_capture, record_forward.
- `MtpDrafter::capture_prefill_dev` (L39, 6L): capture prefill dev; in: int T, std::string& err; out: bool MtpDrafter::; effects: stream; calls: cudaStreamBeginCapture, finish_capture, record_forward.
- `MtpDrafter::record_round` (L50, 30L): The round: the catch-up's K/V for the window's T cells, then the full layer for row a only (its cell's K/V is written again, identically, unless the row is taken from the; in: int T, bool all_rows, std::string& err; out: bool MtpDrafter::; effects: pure/local; calls: end_branches, gpu_stamp, mtp_stage, record_forward.
- `MtpDrafter::record_step` (L83, 17L): Chain step j (1..max_t-2): one row at the cell staged in step row `max_t + j - 1`, from the previous step's residual and token (left in tok_[0] by the previous step); dra; in: int j, bool copy_records, std::string& err; out: bool MtpDrafter::; effects: pure/local; calls: copy_i32_from_mapped, end_branches, gpu_stamp, record_forward.
- `MtpDrafter::capture_round` (L101, 7L): capture round; in: int T, std::string& err; out: bool MtpDrafter::; effects: graph,stream; calls: cudaStreamBeginCapture, finish_capture, record_round.
- `MtpDrafter::capture_step` (L109, 7L): capture step; in: int j, std::string& err; out: bool MtpDrafter::; effects: graph,stream; calls: cudaStreamBeginCapture, finish_capture, record_step.

### `src/models/qwen4exp/decode/mtp/head.cpp` (9 functions, 270 lines)

- Trivial group: `basalt::core::draft_ctx_rows` (L16), `basalt::core::q80_planed` (L19), `basalt::core::draft_rows_mapped` (L20): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::draft_proxy` (L24, 4L): (the 2-bit copy only at the widths its kernels are built for; at others the subset's rows are scored as they are); in: int head_type, int64_t n_in; out: bool; effects: pure/local; calls: basalt::kernels::q5k_proxy_supported, q80_planed.
- `MtpDrafter::q4_mode` (L30, 4L): q4 mode; in: void; out: int MtpDrafter::; effects: pure/local; calls: const_cast, exp_flag.
- Trivial group: `basalt::core::q4_row_bytes` (L36): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `MtpDrafter::bind_bytes` (L38, 31L): bind bytes; in: uint64_t head_row_bytes, int head_type, int64_t n_vocab; out: uint64_t MtpDrafter::; effects: file-io; calls: basalt::kernels::q5k_proxy_bytes, basalt::kernels::q5k_proxy_scratch_bytes, basalt::kernels::q80_screen_bytes, basalt::kernels::q80_screen_scratch_bytes.
- `basalt::core::draft_head_hint` (L72, 14L): What to change when the draft head's token subset does not fit the VRAM left; in: int64_t n_tokens, uint64_t bytes; out: void; effects: log; calls: basalt::core::gpu_mem_info, basalt::log::info, basalt::log::warn, c_str.
- `MtpDrafter::bind` (L88, 180L): bind; in: const WeightTable& wt, const NativeHead* head, const float* window_R, std::string& err; out: bool MtpDrafter::; effects: alloc,copy,memset,sync/wait,free/destroy,log,file-io; calls: assign, basalt::core::device_copy, basalt::kernels::gather_rows, basalt::kernels::q5k_head_top1_scratch_bytes.

### `src/models/qwen4exp/decode/mtp/helpers.cpp` (3 functions, 37 lines)

- Trivial group: `basalt::core::mtp_detail::ms_since` (L5): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::mtp_detail::shapes_of` (L7, 10L): shapes of; in: const ModelGeometry& g; out: basalt::kernels::QsaShapes; effects: pure/local; calls: basalt::kernels::qsa_real_shapes.
- `basalt::core::mtp_detail::read_file` (L18, 17L): read file; in: const FileRange& r, std::vector<uint8_t>& out; out: bool; effects: alloc,file-io; calls: Closer, basalt::platform::advise_willneed, basalt::platform::file_fd, basalt::platform::fseek64.

### `src/models/qwen4exp/decode/mtp/load.cpp` (3 functions, 364 lines)

- `basalt::core::take` (L14, 5L): take; in: uint64_t n; out: T*; effects: pure/local.
- `basalt::core::mapped` (L21, 5L): mapped; in: size_t bytes, void** h, void** d; out: bool; effects: alloc,memset; calls: cudaHostAlloc, cudaHostGetDevicePointer, peer_portable, std::memset.
- `MtpDrafter::load` (L29, 333L): load; in: const MtpFiles& files, const ModelGeometry& g, SessionState& ss, int max_t, LoadPlan& plan, std::string& er...; out: bool MtpDrafter::; effects: alloc,copy,memset,sync/wait,free/destroy,log,event,stream; calls: KvArena, KvFlagGuard, LoadProgress::cuda, LoadProgress::kv.

### `src/models/qwen4exp/decode/mtp/prefill.cpp` (4 functions, 124 lines)

- `MtpDrafter::kv_restore` (L7, 23L): kv restore; in: int64_t upto; out: void MtpDrafter::; effects: sync/wait,log,stream; calls: basalt::kernels::kv_ring_restore, basalt::log::error, c_str, cudaStreamSynchronize.
- `MtpDrafter::prefill` (L31, 4L): prefill; in: const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err; out: bool MtpDrafter::; effects: pure/local; calls: prefill_cur, use_main.
- `MtpDrafter::prefill_store` (L36, 4L): prefill store; in: int id, const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err; out: bool MtpDrafter::; effects: pure/local; calls: prefill_cur, use_store.
- `MtpDrafter::prefill_cur` (L41, 81L): prefill cur; in: const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err; out: bool MtpDrafter::; effects: alloc,copy,sync/wait,free/destroy,graph,stream; calls: Clock::now, capture_prefill_dev, cudaFree, cudaGetErrorString.

### `src/models/qwen4exp/decode/mtp/stores.cpp` (12 functions, 256 lines)

- `MtpDrafter::kv_layout` (L10, 23L): kv layout; in: KvArr* out; out: int MtpDrafter::; effects: pure/local; calls: basalt::kernels::kv_q4_bytes_per_head, shapes_of.
- `MtpDrafter::store_mapped` (L34, 4L): store mapped; in: int id; out: int64_t MtpDrafter::; effects: pure/local; calls: mapped_bytes, std::min.
- `MtpDrafter::note_cells` (L39, 13L): note cells; in: int64_t lo, int64_t hi, bool wrote; out: void MtpDrafter::; effects: pure/local; calls: empty, held_from, shapes_of, std::max.
- Trivial group: `MtpDrafter::restored_main` (L53): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `MtpDrafter::copy_pages` (L57, 24L): copy pages; in: int to, bool to_work, int from, bool from_work, int64_t a, int64_t b, const KvArr* lay, int na; out: void MtpDrafter::; effects: copy; calls: at, cudaMemcpy2DAsync, pitch, run.
- `MtpDrafter::use_store` (L82, 20L): use store; in: int id, std::string& err; out: bool MtpDrafter::; effects: alloc; calls: copy_pages, cudaGetLastError, kv_layout, on_device.
- `MtpDrafter::can_copy_store` (L103, 11L): can copy store; in: int from, int64_t cells; out: bool MtpDrafter::; effects: pure/local; calls: held_from, kept_end, shapes_of, size.
- `MtpDrafter::copy_store` (L115, 28L): copy store; in: int from, int to, int64_t cells, std::string& err, bool held; out: bool MtpDrafter::; effects: sync/wait,stream; calls: clear, copy_pages, cudaStreamSynchronize, flush.
- `MtpDrafter::save_store` (L144, 49L): save store; in: int id, int64_t cells, ConversationKv& out, std::string& err; out: bool MtpDrafter::; effects: copy; calls: basalt::core::device_copy, conversation_kv_save, empty, flush.
- `MtpDrafter::store_source` (L194, 42L): store source; in: int id, int64_t cells, ConversationKvSource& out, std::string& err; out: bool MtpDrafter::; effects: memset,sync/wait,stream; calls: conversation_bytes_over_ring, conversation_kv_source, cudaStreamSynchronize, empty.
- `MtpDrafter::ring_to_host` (L237, 11L): ring to host; in: std::string& err; out: bool MtpDrafter::; effects: sync/wait,stream; calls: basalt::kernels::kv_ring_save, cudaStreamSynchronize, on_device, qsa_attn_pools.
- `MtpDrafter::kv_state_rw` (L249, 5L): kv state rw; in: void; out: QsaState& MtpDrafter::; effects: log; calls: basalt::log::error, c_str, use_main.

### `src/models/qwen4exp/decode/mtp/tensors.cpp` (8 functions, 74 lines)

- `MtpDrafter::f32` (L7, 4L): f32; in: const char* name; out: const float* MtpDrafter::; effects: pure/local.
- `MtpDrafter::bf16` (L11, 5L): bf16; in: const char* name; out: const uint16_t* MtpDrafter::; effects: pure/local.
- `MtpDrafter::hc` (L16, 5L): hc; in: const char* name; out: const uint16_t* MtpDrafter::; effects: pure/local; calls: bf16.
- `MtpDrafter::q8` (L21, 4L): q8; in: const char* name; out: const void* MtpDrafter::; effects: pure/local.
- `MtpDrafter::parse_index` (L26, 15L): parse index; in: const FileRange& index, std::vector<Tensor>& out, std::string& err; out: bool MtpDrafter::; effects: file-io; calls: begin, empty, end, idx.
- `MtpDrafter::is_hc8_matrix` (L42, 4L): is hc8 matrix; in: const Tensor& t; out: bool MtpDrafter::; effects: pure/local; calls: find.
- `MtpDrafter::plan_bytes` (L47, 19L): plan bytes; in: const MtpFiles& files, const ModelGeometry& g, uint64_t& out, std::string& err; out: bool MtpDrafter::; effects: pure/local; calls: basalt::kernels::cpu::q2_blob_bytes, basalt::kernels::hc8_only, hc_fp8_all, hc_fp8_loaded.
- `MtpDrafter::draft_geometry` (L67, 6L): draft geometry; in: const MtpFiles& files, const ModelGeometry& g; out: ModelGeometry MtpDrafter::; effects: pure/local; calls: basalt::kernels::cpu::q2_blob_bytes, size.

### `src/models/qwen4exp/decode/native_dense.cpp` (12 functions, 330 lines)

- `basalt::core::in_range` (L23, 5L): in range; in: const std::string& name; out: bool; effects: pure/local; calls: c_str, rfind, std::atoi.
- `basalt::core::eligible` (L28, 14L): eligible; in: const basalt::TensorInfo& tensor, bool include_ple_key; out: bool; effects: pure/local; calls: ends_with, rfind.
- `basalt::core::operator` (L42, 1L): operator; in: void; out: void; effects: free/destroy; calls: cudaFree.
- `NativeDense::served_names` (L53, 16L): served names; in: const std::vector<std::string>& shards, bool include_ple_key, std::set<std::string>& out, std::string& err; out: bool NativeDense::; effects: pure/local; calls: basalt::kernels::native_mmvq_supported, eligible, gguf, insert.
- `NativeDense::plan_bytes` (L70, 27L): plan bytes; in: const std::vector<std::string>& shards, bool include_ple_key, int64_t layer_lo, int64_t layer_hi, uint64_t&...; out: bool NativeDense::; effects: pure/local; calls: basalt::kernels::native_mmvq_supported, basalt::kernels::native_mmvq_weight_bytes, c_str, count.
- `NativeDense::plan_bytes_by_layer` (L98, 26L): plan bytes by layer; in: const std::vector<std::string>& shards, bool include_ple_key, int64_t n_layers, std::vector<uint64_t>& per_...; out: bool NativeDense::; effects: alloc; calls: assign, basalt::kernels::native_mmvq_supported, basalt::kernels::native_mmvq_weight_bytes, c_str.
- Trivial group: `NativeDense::set_layer_range` (L125): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `NativeDense::projection_name` (L126, 5L): projection name; in: const std::string& name; out: bool NativeDense::; effects: pure/local; calls: eligible.
- Trivial group: `NativeDense::set_served_elsewhere` (L131): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `NativeDense::keep_unquantized_ple_key` (L132, 8L): keep unquantized ple key; in: const PackFiles& pack, std::set<std::string>& skip, std::string& err; out: bool NativeDense::; effects: pure/local; calls: WeightTable::index_code_bits, count, erase.
- Trivial group: `NativeDense::slab_bytes` (L149): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `NativeDense::load` (L151, 179L): load; in: const std::vector<std::string>& shards, WeightTable& table, std::string& err, bool include_ple_key, int64_t...; out: bool NativeDense::; effects: alloc; calls: NativeDense::slab_bytes, add, basalt::block_geometry, basalt::kernels::native_mmvq_supported.

### `src/models/qwen4exp/decode/native_head.cpp` (11 functions, 338 lines)

- `NativeHead::plan_bytes` (L31, 28L): plan bytes; in: const std::vector<std::string>& shards, const ModelFile& mf, uint64_t& out, std::string& err; out: bool NativeHead::; effects: pure/local; calls: basalt::kernels::native_mmvq_supported, basalt::kernels::native_mmvq_weight_bytes, basalt::kernels::q6k_vhead_supported, basalt::kernels::q6k_vproxy_bytes.
- `NativeHead::load` (L60, 65L): load; in: const std::vector<std::string>& shards, const ModelFile& mf, int64_t n_in, int64_t n_out, LoadPlan& reads, ...; out: bool NativeHead::; effects: alloc,free/destroy; calls: add, basalt::kernels::native_mmvq_supported, basalt::kernels::native_mmvq_weight_bytes, basalt::kernels::native_q8_1_bytes.
- Trivial group: `NativeHead::planes_planned` (L126): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `NativeHead::load_i8` (L128, 39L): load i8; in: const ModelFile& mf, int64_t n_in, int64_t n_out, LoadPlan& reads, std::string& err; out: bool NativeHead::; effects: alloc,free/destroy; calls: add, basalt::kernels::i8p_supported, basalt::kernels::native_q8_1_bytes, basalt::kernels::w8a8_plane_bytes.
- `NativeHead::finish` (L168, 28L): finish; in: std::string& err; out: bool NativeHead::; effects: sync/wait,free/destroy; calls: basalt::kernels::i8p_pack, basalt::kernels::q6k_vproxy_pack, basalt::kernels::q80p_pack, cudaDeviceSynchronize.
- `NativeHead::run` (L197, 29L): run; in: const float* mixed, float* logits, void* stream, std::string& err; out: bool NativeHead::; effects: pure/local; calls: basalt::kernels::i8p_head, basalt::kernels::native_mmvq, basalt::kernels::native_q5_k_f32, basalt::kernels::native_quantize_q8_1.
- Trivial group: `basalt::core::set_native_embed` (L232), `basalt::core::native_embed` (L233): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `NativeEmbed::load` (L241, 81L): load; in: const std::vector<std::string>& shards, int64_t n_embd, int64_t n_vocab, LoadPlan& reads, std::string& err; out: bool NativeEmbed::; effects: alloc,free/destroy,log; calls: add, basalt::kernels::embed_type_supported, basalt::kernels::iq_row_bytes, basalt::log::warn.
- `NativeEmbed::gather_dev` (L323, 7L): gather dev; in: const int32_t* tokens, int64_t n_tok, float* out, void* stream; out: void NativeEmbed::; effects: pure/local; calls: basalt::kernels::iq_embed_rows, cudaGetDevice.
- `NativeEmbed::gather_one` (L331, 6L): gather one; in: int64_t token, float* out, void* stream; out: void NativeEmbed::; effects: pure/local; calls: basalt::kernels::iq_dequant_f32, cudaGetDevice.

### `src/models/qwen4exp/decode/session.cpp` (40 functions, 1216 lines)

Issues: F20 (parts copy), F21 (spin timeout).

- Trivial group: `basalt::core::align_up` (L33): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::gdn_state_floats` (L38, 4L): The floats one GDN layer's recurrent + conv state needs; in: const ModelGeometry& g; out: uint64_t; effects: pure/local.
- Trivial group: `basalt::core::ple_hist_bytes` (L47): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::session_bytes` (L51, 20L): session bytes; in: const ModelGeometry& g, int64_t max_cells, int64_t k, int64_t layer_lo, int64_t layer_hi; out: uint64_t; effects: pure/local; calls: align_up, block_buffers_bytes, gdn_buffers_bytes, gdn_state_floats.
- `basalt::core::session_init` (L72, 86L): session init; in: const ModelGeometry& g, int64_t max_cells, int64_t k, void* base, SessionState& s, int64_t layer_lo, int64_...; out: uint64_t; effects: alloc,log; calls: align_up, basalt::kernels::KvDiskBacking, basalt::log::error, block_buffers_bytes.
- `basalt::core::slot_state_bytes` (L159, 13L): slot state bytes; in: const ModelGeometry& g, int64_t max_cells, int64_t layer_lo, int64_t layer_hi; out: uint64_t; effects: pure/local; calls: align_up, gdn_state_floats, n_qsa_layers, ple_hist_bytes.
- `basalt::core::slot_state_init` (L173, 44L): slot state init; in: const ModelGeometry& g, int64_t max_cells, int64_t k, void* base, SessionState& s, const SessionState& rope...; out: uint64_t; effects: alloc; calls: align_up, gdn_state_floats, n_qsa_layers, ple_hist_bytes.
- `basalt::core::slot_state_remap` (L218, 6L): slot state remap; in: SessionState& s; out: void; effects: pure/local.
- `basalt::core::slot_state_zero` (L225, 9L): slot state zero; in: SessionState& s, const ModelGeometry& g, void* stream; out: void; effects: memset,stream; calls: cudaMemsetAsync, gdn_state_floats, ple_hist_bytes, qsa_state_zero.
- `basalt::core::session_release` (L235, 15L): session release; in: SessionState& s; out: void; effects: pure/local; calls: basalt::kernels::rope_table_release, begin, end, erase.
- `basalt::core::session_kv_cells` (L251, 10L): session kv cells; in: const SessionState& s; out: int64_t; effects: pure/local; calls: cells, std::min.
- `basalt::core::session_kv_grow_bytes` (L262, 7L): session kv grow bytes; in: const SessionState& s, int64_t cells; out: uint64_t; effects: pure/local; calls: grow_bytes.
- `basalt::core::session_kv_bytes_for` (L270, 7L): session kv bytes for; in: const SessionState& s, int64_t cells; out: uint64_t; effects: pure/local; calls: bytes_for.
- `basalt::core::session_kv_mapped_bytes` (L278, 7L): session kv mapped bytes; in: const SessionState& s; out: uint64_t; effects: pure/local; calls: mapped_bytes.
- `basalt::core::session_kv_map` (L286, 8L): session kv map; in: SessionState& s, int64_t cells, std::string& err; out: bool; effects: pure/local; calls: map.
- `basalt::core::session_kv_unmap` (L295, 8L): session kv unmap; in: SessionState& s, int64_t cells, std::string& err; out: bool; effects: pure/local; calls: unmap.
- `basalt::core::session_kv_unmap_bytes` (L304, 7L): session kv unmap bytes; in: const SessionState& s, int64_t cells; out: uint64_t; effects: pure/local; calls: unmap_bytes.
- `basalt::core::session_zero` (L312, 26L): session zero; in: SessionState& s, const ModelGeometry& g, const float* R_init, void* stream; out: void; effects: copy,memset,stream; calls: cudaMemcpyAsync, cudaMemsetAsync, gdn_state_floats, ple_hist_bytes.
- `basalt::core::prompt_session_layout` (L341, 33L): the prompt session's layout over `base`; `s` gets the pointers; in: const ModelGeometry& g, int64_t max_cells, int64_t k, uint8_t* base, SessionState& s, int64_t layer_lo, int...; out: uint64_t; effects: alloc; calls: align_up, basalt::kernels::ple_n_embd, gdn_state_floats, n_qsa_layers.
- `basalt::core::prompt_session_bytes` (L376, 7L): prompt session bytes; in: const ModelGeometry& g, int64_t max_cells, int64_t layer_lo, int64_t layer_hi; out: uint64_t; effects: pure/local; calls: align_up, prompt_session_layout, reinterpret_cast.
- `basalt::core::prompt_session_carve` (L384, 4L): prompt session carve; in: const ModelGeometry& g, int64_t max_cells, int64_t k, void* base, SessionState& s, int64_t layer_lo, int64_...; out: void; effects: pure/local; calls: prompt_session_layout.
- `basalt::core::prompt_session_clear` (L389, 9L): prompt session clear; in: SessionState& s, const ModelGeometry& g, void* stream; out: void; effects: memset,stream; calls: cudaMemsetAsync, gdn_state_floats, ple_hist_bytes, qsa_prompt_state_clear.
- `basalt::core::session_copy_state` (L399, 26L): session copy state; in: SessionState& dst, const SessionState& src, const ModelGeometry& g, int64_t layer_lo, int64_t layer_hi, int...; out: bool; effects: pure/local; calls: copy, gdn_state_floats, ple_hist_bytes, qsa_state_copy_cells.
- `basalt::core::gdn_point_at` (L428, 7L): Sets `s.gdn.state`/`conv_state` for `layer`, which is what makes one layer's GDN state its own; in: const ModelGeometry& g, int64_t layer, SessionState& s; out: void; effects: pure/local; calls: gdn_state_floats, is_qsa_layer.
- `basalt::core::stage_token` (L438, 14L): The per-token staging every QSA layer's captured H2D reads FROM; in: const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s; out: void; effects: pure/local; calls: basalt::kernels::qsa_real_shapes, qsa_step_fill.
- `basalt::core::session_capture` (L453, 98L): session capture; in: const WeightTable& tables, const ModelGeometry& g, SessionState& s, const float* parts, SessionGraphs& gr, ...; out: bool; effects: alloc,free/destroy,graph,stream; calls: block_layer_post, block_layer_pre, capture, clear.
- `basalt::core::session_replay` (L552, 14L): session replay; in: const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, SessionGraphs& gr, void* stream, st...; out: bool; effects: graph,stream; calls: cudaGetErrorString, cudaGraphLaunch, stage_token, std::to_string.
- `basalt::core::session_replay_full` (L567, 24L): session replay full; in: const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, SessionGraphs& gr, void* stream, st...; out: bool; effects: graph,stream; calls: cudaGetErrorString, cudaGraphLaunch, stage_token, std::to_string.
- `basalt::core::session_replay_stages_per_layer` (L592, 46L): session replay stages per layer; in: const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, SessionGraphs& gr, void* stream, st...; out: bool; effects: alloc,sync/wait,free/destroy,graph,event,stream; calls: Free, assign, cudaEventCreate, cudaEventDestroy.
- `basalt::core::session_replay_stages` (L639, 9L): session replay stages; in: const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, SessionGraphs& gr, void* stream, do...; out: bool; effects: pure/local; calls: session_replay_stages_per_layer.
- `basalt::core::session_replay_stage_sweep` (L649, 39L): session replay stage sweep; in: const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, SessionGraphs& gr, void* stream, in...; out: bool; effects: sync/wait,free/destroy,graph,event,stream; calls: cudaEventCreate, cudaEventDestroy, cudaEventElapsedTime, cudaEventRecord.
- `basalt::core::session_replay_stage_prefixes` (L689, 71L): session replay stage prefixes; in: const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, SessionGraphs& gr, void* stream, st...; out: bool; effects: alloc,copy,sync/wait,free/destroy,graph,event,stream; calls: Cleanup, assign, cudaEventCreate, cudaEventDestroy.
- `basalt::core::session_graphs_free` (L761, 37L): session graphs free; in: SessionGraphs& gr; out: void; effects: free/destroy,graph; calls: cudaGraphExecDestroy.
- `SessionLoopScratch::init` (L799, 19L): init; in: size_t parts_bytes_in, std::string& err; out: bool SessionLoopScratch::; effects: alloc,memset,free/destroy,event; calls: cudaEventCreate, cudaHostAlloc, free, std::memset.
- `SessionLoopScratch::free` (L819, 5L): free; in: void; out: void SessionLoopScratch::; effects: free/destroy,event; calls: cudaEventDestroy, cudaFreeHost.
- `basalt::core::session_loop` (L825, 204L): session loop; in: const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, SessionGraphs& gr, PoolFn pool, Hit...; out: bool; effects: alloc,copy,sync/wait,free/destroy,graph,event,stream; calls: LocalFree, basalt::platform::cpu_relax, count, cudaEventQuery.
- `basalt::core::session_token` (L1030, 42L): session token; in: const WeightTable& tables, const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, const fl...; out: bool; effects: sync/wait,stream; calls: block_layer, clear, cudaGetErrorString, cudaStreamSynchronize.
- `basalt::core::session_capture_token` (L1077, 73L): session capture token; in: const WeightTable& tables, const ModelGeometry& g, SessionState& s, float* parts_dev, const float* y_miss_h...; out: bool; effects: copy,free/destroy,graph,stream; calls: basalt::kernels::copy_from_mapped, basalt::kernels::doorbell_wait, basalt::kernels::moe_hit_add, basalt::kernels::moe_hit_grouped_s2_dev.
- `basalt::core::session_run_token` (L1151, 59L): session run token; in: const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, TokenGraph& tg, PoolFn pool, void* ...; out: bool; effects: sync/wait,file-io,graph,stream; calls: Clock::now, basalt::platform::cpu_relax, basalt::platform::load_fence, basalt::platform::store_fence.
- `basalt::core::token_graph_free` (L1211, 4L): token graph free; in: TokenGraph& tg; out: void; effects: free/destroy,graph; calls: cudaGraphExecDestroy.

### `src/models/qwen4exp/decode/verify/batch_capture.cpp` (6 functions, 201 lines)

- `Verifier::capture_batch` (L18, 47L): capture batch; in: int R, std::string& err; out: bool Verifier::; effects: sync/wait,free/destroy,log,graph,stream; calls: basalt::core::gpu_mem_info, basalt::kernels::pdl_requested, basalt::log::info, basalt::log::warn.
- `Verifier::instantiate_batch` (L66, 9L): instantiate batch; in: cudaGraphExec_t& ex, cudaGraph_t graph, std::string& err, bool priority; out: bool Verifier::; effects: sync/wait,free/destroy,graph,stream; calls: cudaGetErrorString, cudaGraphDestroy, cudaGraphInstantiate, cudaGraphInstantiateWithFlags.
- Trivial group: `Verifier::capture_commit_batch` (L76): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `Verifier::capture_commit_side_batch` (L82, 58L): The side commit: the indexer and PLE commits and the copies of the window's tables, on the window's stream, so the drafts that follow them in that stream wait only for th; in: int R, std::string& err; out: bool Verifier::; effects: free/destroy,graph,stream; calls: copy_i32_from_mapped, cudaGetErrorString, cudaGetLastError, cudaGraphDestroy.
- `Verifier::capture_commit_gdn_batch` (L143, 34L): The GDN commit of every segment, one launch, in a graph of its own: the commit stream runs it beside the drafts, and the next window's first node waits for it (order_afte; in: int R, std::string& err; out: bool Verifier::; effects: free/destroy,graph,stream; calls: batch_gdn_in_place, cudaGetErrorString, cudaGetLastError, cudaGraphDestroy.
- `Verifier::evict_batch_graph` (L178, 22L): evict batch graph; in: int keep; out: bool Verifier::; effects: sync/wait,free/destroy,log,graph; calls: basalt::log::info, bkey, cudaDeviceSynchronize, cudaGraphExecDestroy.

### `src/models/qwen4exp/decode/verify/batch_execution.cpp` (8 functions, 399 lines)

Issues: F26 (solo/batch duplication).

- `Verifier::batch_graph_charge` (L29, 4L): batch graph charge; in: void; out: uint64_t Verifier::; effects: pure/local; calls: begin, end, std::count_if.
- `Verifier::stage_batch` (L34, 124L): stage batch; in: const int* slots, const int* lens, int S, const int32_t* tokens, const int64_t* pos0, std::string& err; out: bool Verifier::; effects: alloc,sync/wait,file-io; calls: Clock::now, ar_on, assign, basalt::kernels::wait_abort_code.
- `Verifier::run_slot_segs_one` (L159, 116L): run slot segs one; in: const int* rows, const int* lens, int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool, void*...; out: bool Verifier::; effects: sync/wait,file-io,graph,stream; calls: Clock::now, ar_handoff, ar_on, ar_plan_intact.
- `Verifier::run_slot_segs` (L276, 5L): run slot segs; in: const int* rows, const int* lens, int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool, void*...; out: bool Verifier::; effects: pure/local; calls: run_slot_segs_one.
- Trivial group: `Verifier::commit_slots` (L282): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `Verifier::commit_slots_begin` (L286, 46L): commit slots begin; in: const int* n_keep, std::string& err; out: bool Verifier::; effects: alloc,sync/wait,file-io,graph,event,stream; calls: Clock::now, assign, commit_flush, cudaEventRecord.
- `Verifier::commit_slots_end` (L333, 9L): commit slots end; in: std::string& err; out: bool Verifier::; effects: sync/wait,stream; calls: commit_slots, cudaGetErrorString, cudaStreamSynchronize, cudaStreamWaitEvent.
- `Verifier::sample_rows` (L343, 55L): sample rows; in: int S, std::string& err, bool sync; out: bool Verifier::; effects: sync/wait,stream; calls: active, basalt::kernels::sample_rows_sorted, basalt::kernels::sample_rows_supported, basalt::kernels::sample_tokens.

### `src/models/qwen4exp/decode/verify/batch_sessions.cpp` (6 functions, 242 lines)

- Trivial group: `Verifier::slots_arena_bytes` (L48): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `Verifier::init_slots` (L52, 125L): init slots; in: const std::vector<SessionState*>& slots, std::string& err; out: bool Verifier::; effects: alloc,copy,log; calls: assign, at, basalt::core::device_copy, basalt::log::info.
- `Verifier::bind_session` (L178, 38L): bind session; in: SessionState* s, std::string& err, bool fresh; out: bool Verifier::; effects: graph; calls: begin, end, erase, find.
- `Verifier::solo_set_count` (L217, 5L): solo set count; in: void; out: int Verifier::; effects: pure/local; calls: has_solo_set.
- `Verifier::warm_session` (L223, 9L): warm session; in: SessionState* s, std::string& err, bool fresh; out: bool Verifier::; effects: pure/local; calls: bind_session, capture, capture_commit, refresh_ar.
- `Verifier::warm_graphs` (L233, 8L): warm graphs; in: std::string& err; out: bool Verifier::; effects: pure/local; calls: capture, refresh_ar, solo_max_t.

### `src/models/qwen4exp/decode/verify/capture.cpp` (4 functions, 126 lines)

- `Verifier::refresh_ar` (L17, 18L): Whether the zero-doorbell graph is right for the next window: only while every expert of [lb_, le_) is in VRAM now (the host table is the one the device copy was uploaded; in: std::string& err; out: bool Verifier::; effects: log; calls: basalt::log::info, settle_commit, std::min.
- `Verifier::pick_ple_dev` (L37, 8L): --exp ple_dev, decided before the first graph that reads PLE rows: they gather on the device or copy the host's; in: void; out: void Verifier::; effects: log; calls: basalt::core::exp_flag, basalt::kernels::ple_dev_get, basalt::log::warn, c_str.
- `Verifier::capture` (L46, 60L): capture; in: int T, std::string& err; out: bool Verifier::; effects: alloc,sync/wait,free/destroy,log,graph,stream; calls: basalt::kernels::dec_gdn_rec_prepare, basalt::kernels::pdl_count, basalt::kernels::pdl_requested, basalt::log::info.
- `Verifier::place_graph` (L107, 18L): place graph; in: cudaGraphExec_t& ex, bool& stale, cudaGraph_t graph, unsigned long long flags; out: bool Verifier::; effects: alloc,free/destroy,graph; calls: cudaGetLastError, cudaGraphExecDestroy, cudaGraphExecUpdate, cudaGraphInstantiateWithFlags.

### `src/models/qwen4exp/decode/verify/commit.cpp` (18 functions, 357 lines)

- `Verifier::commit_gdn_layer` (L26, 17L): commit gdn layer; in: int64_t gdn_index; out: basalt::kernels::GdnCommitLayers Verifie; effects: pure/local.
- `Verifier::commit_gdn_args` (L45, 10L): the stage's GDN layers from its first (only that one when the later ones are lazy); in: void; out: basalt::kernels::GdnCommitLayers Verifie; effects: pure/local; calls: commit_gdn_layer, is_qsa_layer, lazy_on, std::min.
- `Verifier::finisher_on` (L56, 4L): finisher on; in: void; out: bool Verifier::; effects: pure/local.
- `Verifier::lazy_on` (L61, 7L): lazy on; in: void; out: bool Verifier::; effects: pure/local; calls: finisher_on, tail_on.
- `Verifier::settle_commit` (L69, 17L): settle commit; in: std::string& err; out: bool Verifier::; effects: sync/wait,stream; calls: basalt::kernels::gdn_commit_finish, basalt::kernels::gdn_commit_lazy_none, commit_gdn_args, cudaGetErrorString.
- `Verifier::commit_gdn_lazy_args` (L88, 9L): the stage's GDN layers after its first, the lazy ones; in: void; out: basalt::kernels::GdnCommitLayers Verifie; effects: pure/local; calls: commit_gdn_layer, is_qsa_layer, std::max.
- `Verifier::apply_lazy` (L99, 8L): every lazy layer the last commit still owes, on the commit's stream (what a window already took is done); in: void; out: void Verifier::; effects: event; calls: basalt::kernels::gdn_commit_lazy, commit_gdn_lazy_args, cudaEventRecord.
- `Verifier::commit_begun` (L108, 7L): commit begun; in: void; out: bool Verifier::; effects: pure/local; calls: Clock::now, ms_since.
- `Verifier::order_after_commit` (L116, 4L): order after commit; in: bool solo; out: void Verifier::; effects: stream; calls: apply_lazy, cudaStreamWaitEvent.
- `Verifier::capture_commit` (L123, 65L): The commit on its own stream: the epoch's counters, the indexer and PLE commits, then the GDN items from `kCommitBlocks` blocks that claim them one at a time (the next wi; in: std::string& err; out: bool Verifier::; effects: free/destroy,graph,stream; calls: commit_gdn_args, copy_i32_from_mapped, copy_indexed, cudaGetErrorString.
- Trivial group: `Verifier::set_commit_async` (L189): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `Verifier::commit_in_window` (L194, 13L): a one-row solo window keeps its row, and the window already wrote what the commit graph would: every GDN layer's state and conv history in place (the mid chain), the inde; in: void; out: bool Verifier::; effects: pure/local; calls: is_qsa_layer, lazy_on, size.
- `Verifier::stage_commit` (L208, 11L): stage commit; in: int n_keep; out: void Verifier::; effects: sync/wait,file-io; calls: n_gdn_layers, size, std::atomic_thread_fence.
- `Verifier::commit_defer` (L220, 8L): commit defer; in: int n_keep, std::string& err; out: bool Verifier::; effects: event; calls: commit, commit_flush, cudaEventRecord.
- `Verifier::commit_flush` (L229, 6L): commit flush; in: std::string& err; out: bool Verifier::; effects: pure/local; calls: commit.
- `Verifier::commit_early` (L236, 10L): commit early; in: std::string& err; out: bool Verifier::; effects: pure/local; calls: basalt::core::exp_flag, commit, commit_begun, lazy_on.
- `Verifier::commit` (L247, 90L): commit; in: int n_keep, std::string& err, int parts; out: bool Verifier::; effects: sync/wait,graph,event,stream; calls: Clock::now, basalt::kernels::gdn_commit_layers, commit_flush, commit_in_window.
- `Verifier::wait_commit` (L338, 18L): wait commit; in: std::string& err; out: bool Verifier::; effects: sync/wait,event,stream; calls: apply_lazy, commit_flush, cudaEventSynchronize, cudaGetErrorString.

### `src/models/qwen4exp/decode/verify/common.hpp` (7 functions, 81 lines)

- Trivial group: `basalt::core::verify_detail::ms_since` (L15): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::verify_detail::take` (L20, 5L): take; in: uint64_t n; out: T*; effects: pure/local.
- `basalt::core::verify_detail::mapped` (L27, 9L): mapped; in: size_t bytes, void** h, void** d; out: bool; effects: alloc,memset; calls: cudaHostAlloc, cudaHostGetDevicePointer, peer_portable, std::memset.
- `basalt::core::verify_detail::shapes_of` (L37, 10L): shapes of; in: const ModelGeometry& g; out: basalt::kernels::QsaShapes; effects: pure/local; calls: basalt::kernels::qsa_real_shapes.
- `basalt::core::verify_detail::need` (L48, 5L): need; in: const LayerView& v, const char* suffix, std::string& err; out: const WeightRef*; effects: pure/local; calls: empty, get, name.
- `basalt::core::verify_detail::native_of` (L54, 8L): native of; in: const WeightRef* w, const std::string& name, std::string& err; out: bool; effects: pure/local.
- Trivial group: `basalt::core::verify_detail::batch_gdn_in_place` (L77): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.

### `src/models/qwen4exp/decode/verify/cpu_warm.cpp` (6 functions, 207 lines)

- `basalt::core::verify_detail::warm_logits` (L23, 39L): layer `c.layer`'s router rows [e0, e1) on the job's tokens; in: CpuWarm& c, int e0, int e1, const std::atomic<bool>& stop; out: BASALT_TARGET_AVX2_FMA_F16C void; effects: copy,sync/wait; calls: _mm256_add_epi32, _mm256_castps256_ps128, _mm256_castsi256_si128, _mm256_cvtepi32_ps.
- `basalt::core::verify_detail::warm_logits` (L64, 13L): layer `c.layer`'s router rows [e0, e1) on the job's tokens; in: CpuWarm& c, int e0, int e1, const std::atomic<bool>& stop; out: void; effects: sync/wait; calls: basalt::kernels::cpu::router_q4_dot_neon, data, load, std::min.
- `basalt::core::verify_detail::warm_select` (L80, 29L): every token's top k (softmax weights over them), summed per predicted expert only the CPU holds; the likeliest; in: CpuWarm& c; out: void; effects: pure/local; calls: data, resident_blob, std::exp, std::min.
- `basalt::core::verify_detail::warm_job` (L110, 29L): warm job; in: void* ctx, int w, int W, const std::atomic<bool>& stop; out: void; effects: sync/wait; calls: basalt::platform::cpu_relax, fetch_add, load, std::min.
- `basalt::core::verify_detail::router_codes` (L143, 48L): Every layer's BF16 router [n_expert x n_embd] with one scale per 32 values, read once: as int8 codes for the peer's warm-up (`q8`, `s8`) and as 4-bit codes in CpuWarm's l; in: const WeightTable& wt, const ModelGeometry& g, std::vector<int8_t>* q8, std::vector<float>* s8, std::vector...; out: bool; effects: copy; calls: LayerView, assign, basalt::core::device_copy, cudaGetLastError.
- `basalt::core::verify_detail::warm_router` (L193, 13L): The peer warm-up's predictor rows (router_codes' int8 ones) on the current device; in: const std::vector<int8_t>& q, const std::vector<float>& sc, int8_t** rq, float** rs; out: bool; effects: alloc,copy,free/destroy; calls: basalt::core::device_copy, cudaFree, cudaGetLastError, cudaMalloc.

### `src/models/qwen4exp/decode/verify/diagnostics.cpp` (7 functions, 169 lines)

- `basalt::core::verify_detail::diag_active_verifier` (L26, 10L): diag active verifier; in: std::FILE* f; out: void; effects: pure/local; calls: diag, load.
- `basalt::core::verify_detail::release_live_verifiers` (L37, 12L): every live verifier (a layer split has one per stage), for the release before the engine ends; in: std::FILE* f; out: void; effects: log; calls: Clock::now, c_str, load, ms_since.
- `basalt::core::verify_detail::released_note` (L49, 4L): released note; in: bool drained; out: std::string; effects: pure/local.
- `Verifier::release_gpu_waits` (L55, 40L): release gpu waits; in: int timeout_ms; out: bool Verifier::; effects: sync/wait,file-io,stream; calls: Clock::now, basalt::kernels::wait_abort_release, basalt::platform::store_fence, cudaStreamQuery.
- `Verifier::dm_note` (L96, 35L): dm note; in: void; out: std::string Verifier::; effects: stream; calls: basalt::kernels::dec_moe_peer_diag, cudaGetErrorString, cudaStreamQuery, empty.
- `Verifier::peer_released` (L134, 22L): After release_gpu_waits: whether the peer window ended once its doorbell was raised (it waited for CUDA0) or still runs (it is stuck inside a ring); in: void; out: std::string Verifier::; effects: stream; calls: Clock::now, cudaGetErrorString, cudaStreamQuery, ms_since.
- `Verifier::diag` (L157, 11L): diag; in: std::FILE* f; out: void Verifier::; effects: log; calls: c_str, dm_note, load, progress.

### `src/models/qwen4exp/decode/verify/execution.cpp` (13 functions, 619 lines)

Issues: F8 (pos0), F27 (PLE staging).

- `Verifier::stage_inputs` (L35, 25L): stage inputs; in: int T, const int32_t* tokens, int64_t pos0; out: void Verifier::; effects: sync/wait,file-io; calls: qsa_step_fill, shapes_of, std::atomic_thread_fence.
- `Verifier::run` (L65, 38L): One window through every stage: all of them launch first (a later stage's graph waits on the hand-off flag its predecessor's graph raises), then the host serves each stag; in: int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out, std::string& err; out: bool Verifier::; effects: sync/wait,file-io; calls: commit_early, peer_released, release_from, release_gpu_waits.
- `Verifier::run_begin` (L105, 226L): The window's staging and launch, and the flags that need no host service; in: int T, const int32_t* tokens, int64_t pos0, std::string& err, cudaEvent_t after; out: bool Verifier::; effects: alloc,sync/wait,file-io,graph,event,stream; calls: Clock::now, active, ar_handoff, ar_on.
- `Verifier::run_serve` (L333, 7L): The host's side of the window: each layer's ring, served as the GPU reaches it; in: PoolMultiFn pool, void* user, std::string& err; out: bool Verifier::; effects: pure/local; calls: basalt::platform::cpu_relax, serve_poll.
- `Verifier::serve_poll` (L341, 115L): serve poll; in: PoolMultiFn pool, void* user, std::string& err; out: int Verifier::; effects: sync/wait,file-io,stream; calls: Clock::now, ar_on, basalt::platform::load_fence, basalt::platform::store_fence.
- `Verifier::window_intact` (L459, 10L): The window's results are garbage when kv_disk failed or a bounded device wait timed out (wait_abort.hpp); in: std::string& err; out: bool Verifier::; effects: pure/local; calls: basalt::kernels::wait_abort_code, basalt::kernels::wait_abort_text, has_error, last_error.
- `Verifier::ar_handoff` (L472, 6L): The zero-doorbell graph plans every layer on the device and never rings h_seq_: the host raises the hand-off once, after the window's PLE rows are in h_ple_, and then onl; in: void; out: void Verifier::; effects: sync/wait,file-io; calls: basalt::platform::store_fence, std::atomic_thread_fence.
- `Verifier::ar_plan_intact` (L479, 6L): ar plan intact; in: std::string& err; out: bool Verifier::; effects: pure/local; calls: ar_on.
- `Verifier::run_end` (L487, 96L): The window's end: the GPU's finish, the profile, and on the last stage the head's picks; in: int32_t* out, std::string& err; out: bool Verifier::; effects: copy,memset,sync/wait,log,event,stream; calls: active, ar_plan_intact, basalt::core::cuda_drain_error, basalt::core::device_copy.
- `Verifier::set_plan_slot` (L584, 15L): set plan slot; in: void; out: void Verifier::; effects: pure/local.
- `Verifier::raise_flag` (L601, 5L): raise flag; in: uint32_t* flag, uint32_t value; out: void Verifier::; effects: sync/wait; calls: compare_exchange_strong, f, load.
- `Verifier::raise_flag_b` (L608, 4L): The PCIe groups are planned: raise flag B for the layer (the graph waits for it before staging them); in: void* ctx; out: void Verifier::; effects: pure/local; calls: raise_flag.
- `Verifier::publish_plan` (L613, 5L): publish plan; in: void* ctx; out: void Verifier::; effects: pure/local; calls: basalt::platform::store_fence.

### `src/models/qwen4exp/decode/verify/expert_execution.cpp` (2 functions, 104 lines)

- `Verifier::dm_begin` (L18, 63L): The device-planned tail's window start: residency tables, the flag words, and the peer card's persistent window; in: std::string& err, DecodeGaps* gm; out: bool Verifier::; effects: sync/wait,file-io; calls: basalt::kernels::cpu::expert_layout, basalt::kernels::dec_moe_peer_launch, basalt::kernels::dec_moe_tag_word, basalt::kernels::dec_moe_zero_words.
- `Verifier::dm_end` (L83, 20L): The peer window ends with CUDA0's last ring; in: std::string& err; out: bool Verifier::; effects: sync/wait,stream; calls: basalt::kernels::dec_moe_peer_diag, cudaGetErrorString, cudaStreamSynchronize, empty.

### `src/models/qwen4exp/decode/verify/expert_plan.cpp` (6 functions, 250 lines)

- `basalt::core::copy_small` (L26, 8L): copy small; in: void* dst, const void* src, size_t bytes, cudaStream_t s; out: cudaError_t; effects: copy,stream; calls: cudaMemcpyAsync, std::min.
- `Verifier::dm_sync` (L39, 164L): The residency tables the window classifies with: host_res and the peer's, as they are now (between windows); in: std::string& err; out: bool Verifier::; effects: alloc,copy; calls: addr, back, basalt::kernels::dec_moe_table_put, clear.
- Trivial group: `Verifier::landed_words` (L204): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `Verifier::landed_ok` (L206, 19L): landed ok; in: void; out: bool Verifier::; effects: sync/wait; calls: cudaDeviceGetAttribute, cudaGetLastError, landed_words, load.
- `Verifier::landed_need` (L226, 12L): landed need; in: uint32_t round, std::string& err; out: bool Verifier::; effects: copy; calls: cudaMemcpyAsync, landed_words, on_device.
- `Verifier::dm_fence` (L239, 10L): dm fence; in: cudaStream_t s; out: bool Verifier::; effects: event,stream; calls: cudaEventCreateWithFlags, cudaEventRecord, cudaGetLastError, cudaStreamWaitEvent.

### `src/models/qwen4exp/decode/verify/expert_resources.cpp` (6 functions, 341 lines)

- `Verifier::tile_type` (L32, 7L): tile type; in: int64_t l; out: int Verifier::; effects: pure/local; calls: ar_on, empty, tile_format.
- `Verifier::tile_format` (L40, 15L): tile format; in: int64_t l; out: int Verifier::; effects: pure/local; calls: basalt::kernels::cpu::expert_layout, basalt::kernels::moe::tail_offset, basalt::kernels::native_expert_layout, blob_bytes.
- `Verifier::link_stamps` (L58, 6L): The staged copies of the last batch window, in ns: [layer * 2] the copy's start and [layer * 2 + 1] its end (0: none this window); in: std::vector<unsigned long long>& out; out: bool Verifier::; effects: alloc,copy; calls: assign, cudaMemcpy, data, on_device.
- `Verifier::dm_init` (L65, 225L): dm init; in: std::string& err; out: bool Verifier::; effects: alloc,copy,memset,log,stream; calls: assign, back, basalt::core::device_copy, basalt::kernels::cpu::expert_layout.
- `Verifier::dm_free` (L291, 38L): dm free; in: void; out: void Verifier::; effects: sync/wait,free/destroy,stream; calls: cudaFree, cudaFreeHost, cudaStreamDestroy, cudaStreamSynchronize.
- `Verifier::route_report` (L330, 10L): route report; in: void; out: std::vector<std::string> Verifier::; effects: copy; calls: basalt::core::device_copy, cudaGetLastError, on.

### `src/models/qwen4exp/decode/verify/gdn_split.cpp` (8 functions, 395 lines)

- `basalt::core::gs_plan_bw` (L36, 16L): gs plan bw; in: const ModelGeometry& g, int dev0, int dev1; out: int; effects: pure/local; calls: card_bandwidth, std::floor, std::min.
- Trivial group: `basalt::core::gs_plan` (L53): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `Verifier::gs_decide` (L59, 37L): The split's start-time price, in ms per verify window; in: const WeightTable& wt, const ModelGeometry& g, int dev0, int dev1, int max_t, int64_t displaced; out: bool Verifier::; effects: log; calls: basalt::kernels::native_mmvq_weight_bytes, basalt::log::info, card_bandwidth, get.
- `Verifier::gs_cuda0_bytes` (L97, 17L): gs cuda0 bytes; in: const WeightTable& wt, const ModelGeometry& g, int dev0, int dev1; out: int64_t Verifier::; effects: pure/local; calls: basalt::kernels::native_mmvq_weight_bytes, get, gs_plan, is_qsa_layer.
- `Verifier::gs_peer_bytes` (L115, 23L): gs peer bytes; in: const WeightTable& wt, const ModelGeometry& g, int dev0, int dev1; out: int64_t Verifier::; effects: pure/local; calls: basalt::core::gdn_slice_state_floats, basalt::kernels::native_mmvq_weight_bytes, c, get.
- `Verifier::gs_init` (L139, 170L): gs init; in: void; out: void Verifier::; effects: alloc,copy,memset,free/destroy,log; calls: assign, basalt::core::device_copy, basalt::core::gdn_gather_cols, basalt::core::gdn_gather_rows.
- `Verifier::gs_free` (L310, 35L): gs free; in: void; out: void Verifier::; effects: free/destroy,event; calls: clear, cudaEventDestroy, cudaFree, cudaFreeHost.
- `Verifier::gs_move` (L346, 48L): gs move; in: bool to_peer, std::string& err; out: bool Verifier::; effects: copy,sync/wait,log,stream; calls: basalt::core::device_copy, basalt::core::gdn_slice_state, basalt::core::gdn_slice_state_floats, basalt::core::gdn_unslice_state.

### `src/models/qwen4exp/decode/verify/hc8.cpp` (13 functions, 170 lines)

- Trivial group: `basalt::core::hc8_table_has` (L23): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::hc8_table_adopt` (L25, 21L): hc8 table adopt; in: const std::string& name, const uint16_t* w, int rows, int cols, LoadPlan& reads; out: const void*; effects: pure/local; calls: add, basalt::kernels::hc8_register, cudaGetDevice, hc8_find.
- Trivial group: `basalt::core::fp8_codes_room` (L49), `basalt::core::fp8_room` (L50): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::fp8_held` (L52, 6L): the copies a card's table holds: the layers [lb, le) and every matrix outside the layers but the draft layer's; in: const std::string& name, int64_t lb, int64_t le; out: bool; effects: pure/local; calls: c_str, rfind, std::atoll.
- `basalt::core::fp8_read_into` (L59, 16L): queue the copy's reads into `at` and register it with hc_fp8 (keyed by its codes); in: const HcFp8Copy& c, uint8_t* at, LoadPlan& reads; out: void; effects: file-io; calls: add, basalt::kernels::hc_fp8_mix_register, cudaGetDevice, file.
- `basalt::core::hc_fp8_bytes` (L77, 6L): hc fp8 bytes; in: int64_t lb, int64_t le; out: uint64_t; effects: pure/local; calls: fp8_held, fp8_room, hc_fp8_all.
- `basalt::core::hc_fp8_place` (L84, 22L): hc fp8 place; in: WeightTable& wt, int64_t lb, int64_t le, uint8_t* at, LoadPlan& reads, std::string& err; out: bool; effects: alloc,file-io; calls: add_fp8, cudaGetLastError, cudaMalloc, fp8_codes_room.
- `basalt::core::hc_fp8_draft` (L107, 10L): hc fp8 draft; in: const std::string& name, int rows, int cols, LoadPlan& reads; out: const uint8_t*; effects: alloc,file-io; calls: cudaGetLastError, cudaMalloc, fp8_read_into, fp8_room.
- `basalt::core::hc8_tensors` (L121, 16L): hc8 tensors; in: const ModelGeometry& g; out: std::vector<Hc8Tensor>; effects: pure/local; calls: push_back, s, std::to_string.
- Trivial group: `basalt::core::hc8_copy_bytes` (L138): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `Verifier::hc8_plan_bytes` (L141, 12L): hc8 plan bytes; in: const std::function<bool(const std::string&)>& has, const ModelGeometry& g; out: uint64_t Verifier::; effects: pure/local; calls: basalt::kernels::hc8_enabled, fp8_room, has, hc8_copy_bytes.
- `Verifier::prepare_hc8` (L154, 15L): prepare hc8; in: const WeightTable& wt, const ModelGeometry& g, LoadPlan& reads, std::string& err; out: bool Verifier::; effects: log; calls: basalt::kernels::hc8_bytes, basalt::kernels::hc8_enabled, basalt::log::info, find.

### `src/models/qwen4exp/decode/verify/head_split.cpp` (8 functions, 208 lines)

- `basalt::core::hs_plan` (L25, 11L): The head's rows are split by the time each card takes for its share: CUDA0 streams its rows, the peer streams its rows and its logits cross PCIe twice (to the host, to CU; in: size_t rb, int type, int V, int N, int T, int dev0, int dev1; out: int; effects: pure/local; calls: basalt::kernels::q5k_head_supported, card_bandwidth.
- `basalt::core::hs_plan_two` (L40, 9L): The two-stage head's split on a slower peer: each card screens its rows' top six bits at its own bandwidth, and the peer's share also pays its input's and its list's trip; in: int V, int dev0, int dev1; out: int; effects: pure/local; calls: card_bandwidth.
- `Verifier::hs_two_stage` (L50, 4L): hs two stage; in: int type, int64_t n_vocab, int64_t n_embd, int max_t, int dev0, int dev1; out: bool Verifier::; effects: pure/local; calls: basalt::kernels::q80p_supported, hs_plan_two, std::min.
- Trivial group: `basalt::core::hs_two_input_bytes` (L56): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `Verifier::hs_peer_bytes` (L58, 15L): hs peer bytes; in: size_t row_bytes, int type, int64_t n_vocab, int64_t n_embd, int max_t, int dev0, int dev1; out: int64_t Verifier::; effects: pure/local; calls: basalt::kernels::native_q8_1_bytes, basalt::kernels::q80p_vhead_scratch_bytes, hs_plan, hs_plan_two.
- `Verifier::hs_init` (L74, 87L): hs init; in: void; out: void Verifier::; effects: alloc,copy,memset,sync/wait,free/destroy,log,event,stream; calls: basalt::kernels::native_q8_1_bytes, basalt::kernels::q80p_vhead, basalt::kernels::q80p_vhead_fetch, basalt::kernels::q80p_vhead_input_bytes.
- `Verifier::hs_free` (L162, 22L): hs free; in: void; out: void Verifier::; effects: sync/wait,free/destroy,event,stream; calls: cudaEventDestroy, cudaFree, cudaFreeHost, cudaStreamDestroy.
- `Verifier::hs_launch` (L185, 22L): hs launch; in: int T, std::string& err; out: bool Verifier::; effects: sync/wait,file-io; calls: basalt::kernels::q80p_vhead, basalt::kernels::q80p_vhead_fetch, basalt::kernels::q80p_vhead_list, cudaGetErrorString.

### `src/models/qwen4exp/decode/verify/lifecycle.cpp` (11 functions, 595 lines)

- `basalt::core::tally_add` (L55, 4L): tally add; in: int device, uint32_t* d, int64_t n; out: void; effects: pure/local; calls: lock, push_back.
- `basalt::core::tally_drop` (L59, 4L): tally drop; in: uint32_t* d; out: void; effects: pure/local; calls: begin, end, erase, lock.
- `basalt::core::route_tally_read` (L65, 36L): route tally read; in: int64_t n, std::vector<uint32_t>& out; out: bool; effects: alloc,copy,sync/wait,free/destroy,stream; calls: assign, cudaFreeHost, cudaGetLastError, cudaMallocHost.
- `Verifier::give_back` (L200, 20L): give back; in: void; out: void Verifier::; effects: sync/wait,free/destroy,graph,stream; calls: clear, cudaFree, cudaGraphExecDestroy, cudaStreamSynchronize.
- `Verifier::size_window` (L221, 10L): size window; in: int64_t n_vocab, const ModelGeometry& g, const SessionState& ss, int max_t; out: void Verifier::; effects: pure/local; calls: basalt::kernels::qsa_decode_attn_scratch_floats, basalt::kernels::qsa_selection_width, qsa_primary, shapes_of.
- `Verifier::carve` (L232, 78L): carve; in: uint8_t* base, const ModelGeometry& g, const SessionState& ss, int max_t; out: uint64_t Verifier::; effects: pure/local; calls: basalt::kernels::cpu::expert_layout, basalt::kernels::cpu::stq_pair_supported, basalt::kernels::i8p_vhead_scratch_bytes, basalt::kernels::moe_hit_grouped_scratch_bytes.
- `Verifier::plan_rows` (L311, 5L): plan rows; in: const ModelGeometry& g, const SessionState& ss, int max_t; out: int Verifier::; effects: pure/local; calls: dense, std::max.
- `Verifier::arena_bytes` (L317, 10L): arena bytes; in: const WeightTable& wt, const ModelGeometry& g, const SessionState& ss, const NativeHead* head, int max_t; out: uint64_t Verifier::; effects: pure/local; calls: carve, find, plan_rows, size_window.
- `Verifier::prepare_device` (L328, 6L): prepare device; in: void; out: void Verifier::; effects: pure/local; calls: basalt::kernels::fused_gr_check, basalt::kernels::hc_fused_init, basalt::kernels::mid_chain_init, basalt::kernels::wait_abort_init.
- `Verifier::init` (L335, 257L): init; in: const WeightTable& wt, const ModelGeometry& g, SessionState& ss, const VerifyHits& hits, const NativeHead* ...; out: bool Verifier::; effects: alloc,copy,memset,sync/wait,free/destroy,log,event,stream; calls: assign, basalt::core::device_copy, basalt::core::exp_flag, basalt::kernels::cpu::expert_layout.
- Trivial group: `Verifier::final_R` (L593): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.

### `src/models/qwen4exp/decode/verify/profile.cpp` (7 functions, 305 lines)

- `Verifier::profile_report` (L22, 51L): profile report; in: void; out: std::string Verifier::; effects: log; calls: decode_gaps, std::snprintf, std::string.
- `basalt::core::decode_gaps` (L74, 4L): decode gaps; in: void; out: DecodeGaps&; effects: pure/local.
- `basalt::core::decode_events` (L79, 4L): decode events; in: void; out: DecodeEvents&; effects: pure/local.
- `DecodeEvents::enable` (L84, 27L): enable; in: size_t max_windows; out: void DecodeEvents::; effects: alloc,sync/wait,free/destroy,event; calls: assign, count, cudaEventCreate, cudaEventDestroy.
- `DecodeEvents::record` (L112, 7L): record; in: Kind k, cudaStream_t s, size_t ahead; out: void DecodeEvents::; effects: event,stream; calls: cudaEventRecord, size.
- `DecodeEvents::report` (L120, 127L): report; in: void; out: std::string DecodeEvents::; effects: sync/wait,log,event; calls: at, back, begin, cudaDeviceSynchronize.
- `Verifier::collect_profile` (L248, 56L): collect profile; in: void; out: void Verifier::; effects: copy; calls: at, basalt::core::device_copy, data, decode_gaps.

### `src/models/qwen4exp/decode/verify/projection.cpp` (3 functions, 47 lines)

- `basalt::core::verify_detail::note_fallback` (L15, 7L): one stderr line per distinct fast-path fallback (what, a, b); in: const char* what, int a, int b; out: void; effects: log; calls: basalt::log::warn, insert, lk.
- `basalt::core::verify_detail::dense_proj` (L25, 10L): a dense projection of the window: dense_tc where dense_tc_mask has the projection's bit and the type, else native_mmvq (either one for every window width, so a column's v; in: int bit, int type, const void* w, const void* xq, float* y, int n_in, int n_out, int n, void* s; out: void; effects: pure/local; calls: kernels::dense_tc, kernels::dense_tc_mask, kernels::dense_tc_supported, kernels::dense_tc_type_on.
- `basalt::core::verify_detail::card_bandwidth` (L37, 9L): Memory bandwidth of a card from its attributes, bytes per second; in: int dev; out: double; effects: pure/local; calls: cudaDeviceGetAttribute, cudaGetLastError.

### `src/models/qwen4exp/decode/verify/record.cpp` (2 functions, 61 lines)

- `Verifier::record_window` (L29, 4L): the attention's merge also writes the output projection's q8_1 rows; in: int T, cudaStream_t cs, std::string& err; out: bool Verifier::; effects: stream; calls: recorder, run.
- `Verifier::WindowRecorder::run` (L34, 26L): run; in: void; out: bool Verifier::WindowRecorder::; effects: event,stream; calls: begin, copy_from_mapped, covers, cudaEventRecordWithFlags.

### `src/models/qwen4exp/decode/verify/record.hpp` (3 functions, 103 lines)

- Trivial group: `basalt::core::Rt` (L34): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::stamp` (L35, 6L): stamp; in: int64_t l, int i; out: void; effects: pure/local; calls: kernels::gpu_stamp, kernels::signal_flag.
- Trivial group: `basalt::core::lazy_layer` (L41): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.

### `src/models/qwen4exp/decode/verify/record_gdn.cpp` (1 functions, 223 lines)

- `Verifier::WindowRecorder::gdn` (L15, 207L): gdn; in: int64_t l, const LayerView& v, bool read_q8, bool gs_split; out: bool Verifier::WindowRecorder::; effects: file-io,event,stream; calls: batch_gdn_in_place, cudaEventRecord, cudaStreamWaitEvent, dec_gdn_gates.

### `src/models/qwen4exp/decode/verify/record_head.cpp` (1 functions, 173 lines)

- `Verifier::WindowRecorder::head` (L24, 148L): head; in: void; out: bool Verifier::WindowRecorder::; effects: copy,file-io,event,stream; calls: Rt, cudaEventRecord, cudaEventRecordWithFlags, cudaMemcpy2DAsync.

### `src/models/qwen4exp/decode/verify/record_inputs.cpp` (2 functions, 136 lines)

- `Verifier::WindowRecorder::ple_fork` (L20, 26L): layer 1's PLE projections on their side branch: the host-gated rows' wait, their copy and the two GEMVs (the value's on a second branch); layer 1 joins it before its PLE ; in: void; out: bool Verifier::WindowRecorder::; effects: event,stream; calls: bf16_gemv_fp32_mmvf_multi, copy_from_mapped, cudaEventRecord, cudaStreamWaitEvent.
- `Verifier::WindowRecorder::inputs` (L47, 88L): inputs; in: void; out: bool Verifier::WindowRecorder::; effects: alloc,sync/wait; calls: add, ar_on, assign, broadcast_streams.

### `src/models/qwen4exp/decode/verify/record_layer.cpp` (2 functions, 592 lines)

- `basalt::core::hc_pf_next` (L42, 8L): --exp hc_pf_next: a read ends by pulling the next read's int8-row w_down and w_up into L2 (the weights are constant data), so the next read's dependent hops run against L; in: basalt::kernels::HcFusedArgs& h, const WeightRef* wd, const WeightRef* wu; out: void; effects: pure/local; calls: basalt::core::exp_flag.
- `Verifier::WindowRecorder::pre` (L52, 539L): pre(l, group): up to the ring; in: int64_t l; out: bool Verifier::WindowRecorder::; effects: alloc,copy,file-io,event,stream; calls: LayerView, Rt, add, after.

### `src/models/qwen4exp/decode/verify/record_moe.cpp` (5 functions, 328 lines)

- `Verifier::WindowRecorder::post` (L34, 240L): post(l, group): experts, combine; in: int64_t l; out: bool Verifier::WindowRecorder::; effects: event,stream; calls: add, ar_on, basalt::kernels::cpu::expert_layout, basalt::kernels::cpu::stq_pair_supported.
- `Verifier::WindowRecorder::comb_columns` (L276, 4L): the widest window whose combine layer l's first read forms once a token: the FP8 read's stream route, else one token; in: int64_t l; out: int Verifier::WindowRecorder::; effects: pure/local; calls: LayerView, basalt::kernels::hc_fp8_mix_has, get.
- `Verifier::WindowRecorder::flush_comb` (L281, 4L): flush comb; in: void; out: void Verifier::WindowRecorder::; effects: pure/local; calls: basalt::kernels::native_moe_combine_multi.
- `Verifier::WindowRecorder::layer_tail` (L287, 13L): the layer's output is written (the last layer's, when the head does not fuse it) and a control vector applied; in: int64_t l; out: bool Verifier::WindowRecorder::; effects: pure/local; calls: Rt, covers, cvec, cvec_apply.
- `Verifier::WindowRecorder::dense_ffn` (L302, 25L): a dense model's feed-forward: gate and up on the ffn read's rows, silu(gate) * up, down, into the layer's output; in: int64_t l, const LayerView& v; out: bool Verifier::WindowRecorder::; effects: pure/local; calls: name, native_of, native_quantize_q8_1, need.

### `src/models/qwen4exp/decode/verify/record_qsa.cpp` (1 functions, 426 lines)

- `Verifier::WindowRecorder::qsa` (L27, 398L): qsa; in: int64_t l, const LayerView& v, bool read_q8; out: bool Verifier::WindowRecorder::; effects: copy,file-io,event,stream; calls: basalt::core::exp_flag, bf16_gemv_fp32_mmvf, bf16_gemv_fp32_mmvf_multi, bf16_gemv_fp32_mmvf_pair.

### `src/models/qwen4exp/decode/verify/sampling.cpp` (9 functions, 200 lines)

Issues: F9 (row bounds), F10 (set_head_keep).

- `Verifier::set_logit_bias` (L24, 21L): set logit bias; in: const std::vector<float>& bias, std::string& err; out: bool Verifier::; effects: alloc,copy; calls: cudaMalloc, cudaMemcpyAsync, data, empty.
- `Verifier::head_keep` (L46, 13L): head keep; in: void; out: int Verifier::; effects: pure/local; calls: active, sampler_list_len.
- `Verifier::set_head_keep` (L60, 8L): set head keep; in: int keep; out: void Verifier::; effects: memset; calls: cudaMemsetAsync.
- `Verifier::head_exact_again` (L70, 12L): on cs_, behind the window: whatever follows on the stream reads exact logits; in: void; out: bool Verifier::; effects: pure/local; calls: basalt::kernels::i8p_head, basalt::kernels::q80p_mmvq, basalt::kernels::w8a8_quantize, cudaPeekAtLastError.
- `Verifier::exact_head_rows` (L83, 23L): exact head rows; in: int T, std::string& err; out: bool Verifier::; effects: pure/local; calls: head_exact_again, loaded, native_mmvq, on_device.
- `Verifier::reserve_wide_sampler` (L107, 8L): reserve wide sampler; in: std::string& err; out: bool Verifier::; effects: alloc; calls: basalt::kernels::sampler_wide_reserve, on_device, std::to_string.
- `Verifier::resample_row` (L116, 51L): resample row; in: int t, int64_t pos0, const uint32_t* allow_mask, size_t n_words, const float* bias, int32_t& token, std::st...; out: bool Verifier::; effects: alloc,copy,sync/wait,stream; calls: basalt::kernels::sample_tokens, cudaMalloc, cudaMemcpyAsync, cudaStreamSynchronize.
- `Verifier::row_logprobs` (L168, 22L): row logprobs; in: int t0, int n, const int32_t* picks, int top, float* host, bool bounded; out: bool Verifier::; effects: alloc,copy,sync/wait,free/destroy,stream; calls: basalt::kernels::row_logprobs_scratch_floats, cudaFree, cudaMalloc, cudaMemcpyAsync.
- `Verifier::copy_logits` (L191, 8L): copy logits; in: int t, float* host; out: bool Verifier::; effects: copy,sync/wait,stream; calls: basalt::core::device_copy, cudaStreamSynchronize, head_exact_again, on_device.

### `src/models/qwen4exp/decode/verify/table_puts.hpp` (2 functions, 64 lines)

- Trivial group: `basalt::core::verify_detail::mirror_unknown` (L19): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::core::verify_detail::publish_table_puts` (L26, 37L): Publishes a few changed residency entries as table puts: `want` (the host table, n entries, n even) against `mirror` (what the device tables hold); in: const int32_t* want, std::vector<int32_t>& mirror, Addr addr, basalt::kernels::DmTablePut& rp, basalt::kern...; out: TablePuts; effects: pure/local; calls: addr, clear, empty, launch.

### `src/models/qwen4exp/flags.cpp` (2 functions, 187 lines)

Issues: F24 (atoi flags).

- `basalt::models::qwen4exp::parse_flag` (L24, 141L): parse flag; in: const std::string& a, model::FlagArgs& args, Options& o, int& code; out: bool; effects: log; calls: basalt::core::diagnostics, basalt::log::error, c_str, find.
- `basalt::models::qwen4exp::finish_flags` (L166, 20L): finish flags; in: Options& o; out: std::optional<int>; effects: log; calls: basalt::log::error, model::finish_route_flags, push_back, std::max.

### `src/models/qwen4exp/kernels/attn_chain_bound.cuh` (4 functions, 26 lines)

- `mkb_now` (L10, 1L): mkb now; in: void; out: unsigned long long; effects: pure/local; calls: volatile.
- `mkb_give_up` (L12, 4L): a wait started at t0 that has run kWaitPollNs: true when it gives up; in: unsigned long long t0, int kind, int line; out: bool; effects: pure/local; calls: basalt::kernels::wait_abort_code_of, basalt::kernels::wait_give_up, mkb_now.
- `mkb_try` (L16, 5L): mkb try; in: unsigned bar, unsigned ph; out: bool; effects: pure/local; calls: volatile.
- `mkb_mwait` (L21, 6L): mkb mwait; in: unsigned bar, unsigned ph, int line; out: void; effects: pure/local; calls: mkb_give_up, mkb_now, mkb_try.

### `src/models/qwen4exp/kernels/attn_chain_kernel.cuh` (23 functions, 239 lines)

- Trivial group: `mkc::o_rc` (L31), `mkc::o_redb` (L32): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `mkc::make_geo` (L43, 16L): make geo; in: int tq, int tz, int to, int rc; out: Geo; effects: pure/local; calls: o_redb, one_row_stride, sb_bytes.
- `mkc::by_type` (L60, 9L): f(integral_constant<TYPE>) for a projection type; in: int ty, F f; out: void; effects: pure/local; calls: f, std::integral_constant.
- `mkc::by_tq_tz` (L71, 4L): the kernel instance's types: FQ/FZ/FO fixed (a specialized instance; the layer's types are those), or 0 (generic: the layer's types at run time); in: int ty, int tq, F f; out: void; effects: pure/local; calls: by_type, constexpr, f, std::integral_constant.
- Trivial group: `mkc::by_to` (L75): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `mkc::ldacq` (L79, 1L): ldacq; in: const unsigned* p; out: unsigned; effects: pure/local; calls: volatile.
- `mkc::redrel` (L80, 1L): redrel; in: unsigned* p; out: void; effects: pure/local; calls: volatile.
- `mkc::cbar` (L81, 1L): cbar; in: void; out: void; effects: pure/local; calls: volatile.
- `mkc::barn` (L82, 1L): barn; in: int id, int n; out: void; effects: pure/local; calls: volatile.
- `mkc::pfence` (L86, 1L): thread / block index read opaquely: values derived from them are recomputed per phase instead of being hoisted out of the layer loop (and spilled: a local-memory reload a; in: void; out: void; effects: pure/local; calls: volatile.
- `mkc::spin_ge` (L87, 7L): spin ge; in: const unsigned* c, unsigned target; out: void; effects: sync/wait; calls: ldacq, mkb_give_up, mkb_now.
- `mkc::hop_copy` (L94, 7L): hop copy; in: const unsigned* ctr, unsigned target, void* dst, const void* src, unsigned bytes, uint64_t* bar; out: void; effects: sync/wait; calls: bulk_g2s, mbar_expect_tx, pfence, spin_ge.
- `mkc::pf_l2` (L101, 8L): pf l2; in: const void* p, size_t n; out: void; effects: pure/local; calls: volatile.
- `mkc::bulk_w2s` (L132, 10L): weight copies: L2 evict-first policy (read once per layer; keeps the kernel's code and the activations in L2); in: void* dst, const void* src, unsigned bytes, uint64_t* bar; out: void; effects: pure/local; calls: bulk_g2s, smem_u32, volatile.
- `mkc::ldca32` (L143, 1L): ldca32; in: const void* p; out: unsigned; effects: pure/local; calls: volatile.
- `mkc::ldca16` (L144, 1L): ldca16; in: const void* p; out: unsigned short; effects: pure/local; calls: volatile.
- `mkc::pair_xfrag_cg` (L146, 19L): pair_xfrag with L1-cached loads (L1 invalidated by the acquire): the replicas are written in this kernel (the nc path is only for kernel-constant data); in: XFrag& xf, int c, int hb, int g, int t, const uint8_t* x, int nb32, int ncols; out: void; effects: pure/local; calls: __half2float, __ushort_as_half, ldca16, ldca32.
- `mkc::ldca128` (L165, 1L): ldca128; in: const void* p; out: float4; effects: pure/local; calls: volatile.
- `mkc::ab_one_g` (L167, 27L): ab_one with the row from global (kernel-constant: nc) and x from L1-cached loads (x is written in this kernel); in: const DecRecArgs& a, int head, bool is_beta, int t, int lane; out: float; effects: pure/local; calls: __expf, __ldg, __shfl_xor_sync, __uint_as_float.
- `mkc::conv_silu_x` (L196, 8L): dec_gdn_rec's conv_silu with its contraction spelled out (fma(v0, w0, v1*w1), then + v2*w2, + x*w3); in: const float (&hist)[3], const float (&w)[4], const float (&xv)[N], int t; out: float; effects: pure/local; calls: __expf, fmaf.
- Trivial group: `mkc::tile` (L207): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `mkc::p_split` (L210, 28L): p split; in: int b, int G, int prt; out: PSplit; effects: pure/local.

### `src/models/qwen4exp/kernels/cvec.cu` (10 functions, 177 lines)

- `basalt::kernels::cur_device` (L22, 5L): cur device; in: void; out: int; effects: pure/local; calls: cudaGetDevice.
- `basalt::kernels::upload_here` (L27, 18L): upload here; in: std::string& err; out: bool; effects: alloc,copy,free/destroy; calls: basalt::core::device_copy, cudaFree, cudaMalloc, cur_device.
- Trivial group: `basalt::kernels::sigmoidf_` (L47): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::cvec_kernel` (L51, 50L): one block per (token, stream): the pending write, then h ; in: float* __restrict__ R, const float* __restrict__ dir, const float* __restrict__ s_l, const int* __restrict_...; out: void; effects: sync/wait; calls: __shfl_xor_sync, __syncthreads, fmaf, sigmoidf_.
- Trivial group: `basalt::kernels::cvec` (L104): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::cvec_upload` (L106, 39L): cvec upload; in: const std::vector<float>& dir, const std::vector<float>& s, int mode, int first, int last, int64_t n_embd, ...; out: bool; effects: alloc,sync/wait,free/destroy; calls: assign, clear, cudaDeviceSynchronize, cudaFree.
- Trivial group: `basalt::kernels::cvec_replicate` (L146): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::cvec_set_enabled` (L148, 14L): cvec set enabled; in: bool on; out: void; effects: copy,sync/wait; calls: basalt::core::device_copy, cudaDeviceSynchronize, cudaGetDevice, cudaSetDevice.
- Trivial group: `basalt::kernels::cvec_enabled` (L163): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::cvec_apply` (L165, 11L): cvec apply; in: float* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld, const float* inj, int64_t...; out: void; effects: launch,throw,stream; calls: cudaPeekAtLastError, cur_device, cvec_kernel, grid.

### `src/models/qwen4exp/kernels/dec_moe.cuh` (45 functions, 1889 lines)

Issues: F12 (dm_warm guards), F28 (wave32).

- `basalt::kernels::dm_clock` (L20, 9L): dm clock; in: void; out: unsigned long long; effects: pure/local; calls: volatile, wall_clock64.
- `basalt::kernels::dm_stat_record` (L32, 19L): DM_WAIT_STATS: one layer's times (S[0] doorbell, S[1] CUDA0's work done, S[2] the peer landed, S[3] every tier landed, S[4] the CPU pool landed) into the counters; one th; in: unsigned long long* S, const DmPlan* plan, int layer; out: void; effects: pure/local; calls: min.
- `basalt::kernels::dm_group` (L55, 37L): Entry i (tid < n) of kind `want`: its group (distinct ids in routing order) and position; in: const int32_t* s_ids, const int32_t* s_kind, int n, int want, int tid, int32_t* s_first, int32_t* s_cnt, in...; out: void; effects: sync/wait; calls: __syncthreads.
- `basalt::kernels::dm_group_keys` (L95, 66L): dm_group's plan from a key array (the id of a device entry, -1 else; padded to a multiple of four) read four entries at a time; in: const int32_t* s_key, int n, int tid, int32_t* s_first, int32_t* s_cnt, int32_t* s_gstart, int32_t* s_gidx,...; out: void; effects: sync/wait; calls: __shfl_sync, __shfl_up_sync, __syncthreads.
- `basalt::kernels::dm_tier_rows` (L164, 7L): The tier of expert e from CUDA0's and the peer's residency rows res0 / res1 (global or shared memory; res1 null: no peer) and the further peers' rows: CUDA0, the peer, a ; in: const DmRouteArgs& a, const int32_t* res0, const int32_t* res1, int32_t e; out: int; effects: pure/local.
- Trivial group: `basalt::kernels::dm_tier` (L171): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::dm_xring_headers` (L174, 18L): The further peers' ring headers: each holds its own entries as kind 2 and every other GPU's as 0; in: const DmRouteArgs& a, const int32_t* ids, const int32_t* kind, int n, int tid, const int32_t* nx, int n_vra...; out: void; effects: pure/local.
- `basalt::kernels::dm_xring_doorbells` (L193, 5L): dm xring doorbells; in: const DmRouteArgs& a, const int32_t* nx; out: void; effects: pure/local.
- `basalt::kernels::dm_poll_tiers` (L200, 11L): both tiers' words polled together, each one's landing time kept (S[2] the peer, S[4] the CPU pool, S[3] both); in: const DmPlan* plan, const volatile uint32_t* peer_done, const volatile uint32_t* host_flag, uint32_t ring, ...; out: void; effects: sync/wait; calls: __nanosleep, __threadfence_system, dm_clock.
- `basalt::kernels::dm_ring_head` (L217, 53L): dm_route_kernel's mode 2 kinds (with the peer's cap) for the ring's entries r_ids (shared memory) from the residency rows res0 / res1 (dm_tier_rows), the counts into r_cn; in: const DmRouteArgs& a, const int32_t* res0, const int32_t* res1, int tid, const int32_t* r_ids, int32_t* r_k...; out: void; effects: sync/wait; calls: __syncthreads, atomicAdd, dm_tier_rows, dm_xring_headers.
- `basalt::kernels::pack_half2` (L271, 4L): pack half2; in: float lo, float hi; out: uint32_t; effects: pure/local; calls: __floats2half2_rn, reinterpret_cast.
- `basalt::kernels::dm_xh_rows` (L278, 16L): The ring's f16 rows into mapped memory: row r of x [n_tok][n_embd] fp32 as the pairs (v_j, v_{j+8}) of each 16-value group (xt::xh_pos's layout), rounded to nearest; in: const float* x, uint4* dst, int n_tok, int n_embd, int tid, int nt; out: void; effects: pure/local; calls: __floats2half2_rn, __ldcg, reinterpret_cast.
- `basalt::kernels::dm_glue_ring` (L297, 31L): DEC_GLUE & 2: dm_route_kernel's mode 2 (with kinds) in one block, the mapped q8_1 rows copied from `xq` (the same q8_1_store bits); called after the block's pdl_wait; in: const DmRouteArgs& a, const void* xq, int tid; out: void; effects: sync/wait; calls: __ldcg, __syncthreads, __threadfence_system, dm_clock.
- `basalt::kernels::dm_ld_acquire` (L329, 9L): dm ld acquire; in: const unsigned* p; out: unsigned; effects: sync/wait; calls: __hip_atomic_load, volatile.
- `basalt::kernels::dm_landed_read` (L340, 5L): the layer's landed word, read at the kernel's start (`have`) and spun on only while it is short of `need`; in: const DmGlueArgs& a, unsigned& need, unsigned& have; out: void; effects: pure/local; calls: __ldcg, dm_ld_acquire.
- `basalt::kernels::dm_landed_wait` (L346, 7L): (the mapped stop word is read once in a while: every block polling it would crowd the link the copies come over); in: const DmGlueArgs& a, unsigned need, unsigned have; out: void; effects: sync/wait; calls: __nanosleep, basalt::kernels::doorbell_load_acquire, dm_ld_acquire.
- `basalt::kernels::dm_glue_ring_pub` (L359, 45L): The ring's block after a read that counts its progress (DmRouteArgs::pub_ctr), started with the read: the layer's residency rows into shared memory (s_res: 2 * n_expert w; in: const DmRouteArgs& a, const void* xq, int tid, int32_t* s_res, bool reset; out: void; effects: sync/wait; calls: __ldcg, __nanosleep, __syncthreads, __threadfence_system.
- `basalt::kernels::dm_glue1_blocks` (L786, 15L): dm glue1 blocks; in: void; out: int; effects: pure/local; calls: cudaDeviceGetAttribute, cudaGetDevice, cudaGetLastError, cudaOccupancyMaxActiveBlocksPerMultiprocessor.
- Trivial group: `basalt::kernels::dm_down_rows` (L803): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::dm_swiglu_q8` (L806, 10L): rows per down work item: native_down_multi_kernel's block rows at n_ff == 640 The SwiGLU product and its q8_1 blocks for entries [e0, e1) into shared memory (swiglu_q8_1_; in: const float* __restrict__ gate, const float* __restrict__ up, int e0, int e1, int n_ff, block_q8_1* s_hq, i...; out: void; effects: pure/local; calls: __expf, __fmul_rn, __ldcg, q8_1_store.
- `basalt::kernels::dm_down_item` (L822, 136L): native_down_multi_kernel's body for block row `rb` of one group (`rows`: the address of its first row), from the group's q8_1 rows in s_hq (entry e at s_hq + (e - e0) * (; in: const uint8_t* rows, int e0, int e1, const block_q8_1* s_hq, const NativeExpertLayout& L, int rb, float* s_...; out: void; effects: pure/local; calls: constexpr, dm_down_rows, expert_out_scale, min.
- `basalt::kernels::dm_tile_count` (L977, 5L): The tensor-core experts' tiles over sm's groups (a group's entries in tiles of kDmTileEnt8); in: const DmShared& sm; out: int; effects: pure/local.
- `basalt::kernels::dm_now` (L996, 9L): dm now; in: void; out: unsigned long long; effects: pure/local; calls: volatile, wall_clock64.
- `basalt::kernels::dm_abort` (L1010, 23L): The first block to give up raises the abort word and writes the record: reason (1 a wait past kDmWaitLimitNs, 2 a group of more entries than tokens, 3 released by the hos; in: const DmWatch& w, const DmShared* sm, uint32_t reason, uint32_t phase, int g, uint32_t have, uint32_t want; out: void; effects: sync/wait; calls: __ldcg, __threadfence_system, atomicCAS.
- `basalt::kernels::dm_wait_ge` (L1038, 17L): Thread 0's spin until *word >= want (acquire): false when the window was aborted or released meanwhile (the release and a wait past kDmWaitLimitNs, when `limit`, abort it; in: const DmWatch& w, const DmShared* sm, const unsigned int* word, unsigned int want, uint32_t phase, int g, b...; out: bool; effects: sync/wait; calls: __nanosleep, __threadfence, basalt::kernels::doorbell_load_acquire, dm_abort.
- `basalt::kernels::dm_experts_down` (L1113, 52L): dm_experts_down: the block's down items, each group's after its gate/up items are counted in done[g]; in: DmShared& sm, const NativeExpertLayout& L, float* gate, float* up, float* out, unsigned int* done, int b, i...; out: void; effects: sync/wait; calls: __nanosleep, __syncthreads, __threadfence, basalt::kernels::doorbell_load_acquire.
- `basalt::kernels::dm_experts_down_ni` (L1218, 6L): dm experts down ni; in: DmShared& sm, const NativeExpertLayout& L, float* gate, float* up, float* out, unsigned int* done, int b, i...; out: __noinline__ void; effects: pure/local; calls: dm_experts_down.
- `basalt::kernels::dm_arrive` (L1264, 13L): The last block of a launch (or of a peer ring) to arrive: zero the group counters for the next one; in: unsigned int* arrive, unsigned int target, unsigned int* done, int ng; out: bool; effects: sync/wait; calls: __syncthreads, __threadfence, atomicAdd.
- `basalt::kernels::dm_grid_sync` (L1281, 28L): The peer's grid barrier (the k-th waits for k * nb arrivals on `bar`): false when the window was aborted or released meanwhile (block 0 watches the host's word, as in dm_; in: const DmWatch& w, unsigned int* bar, unsigned int target, int32_t* s_ok; out: bool; effects: sync/wait; calls: __hip_atomic_load, __syncthreads, __threadfence, atomicAdd.
- Trivial group: `basalt::kernels::dm_ld` (L1315): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::dm_warm` (L1324, 169L): Between ring `next - 1` (rows xq of n_tok tokens, layer `layer`) and ring `next` (layer + 1), on blocks 1..nb-1 while block 0 waits for the next doorbell, once every bloc; in: DmPeerArgs a, DmShared& sm, const uint8_t* rows, int n_tok, int layer, uint32_t next, float* logits, unsign...; out: __noinline__ void; effects: sync/wait; calls: __ballot_sync, __dp4a, __float2int_rn, __half22float2.
- `basalt::kernels::dm_mix_rows_t` (L1496, 15L): The mixer item's projections: rows [0, rows) of w (rb bytes each) against the item's nt q8_1 rows (xs blocks apart), one warp a row; token t's sum to out[t * ld + r]; in: const uint8_t* w, size_t rb, int rows, int n_in, const block_q8_1* x, int xs, int nt, float* out, int ld, i...; out: void; effects: pure/local; calls: min, row_dot_multi.
- `basalt::kernels::dm_mix_rows` (L1512, 11L): dm mix rows; in: int type, const void* w, int rows, int n_in, const block_q8_1* x, int nt, float* out, int ld, int gw, int n...; out: void; effects: pure/local; calls: dm_mix_rows_t.
- `basalt::kernels::dm_mix_rows_m_t` (L1526, 23L): dm_mix_rows_t for an output in mapped memory: the block's warps take kDmThreads / 32 consecutive rows, their sums meet in shared memory and leave as one contiguous run pe; in: const uint8_t* w, size_t rb, int rows, int n_in, const block_q8_1* x, int xs, int nt, float* out, int ld, f...; out: void; effects: sync/wait; calls: __syncthreads, min, row_dot_multi.
- `basalt::kernels::dm_mix_rows_m` (L1550, 11L): dm mix rows m; in: int type, const void* w, int rows, int n_in, const block_q8_1* x, int nt, float* out, int ld, float (*sp)[k...; out: void; effects: pure/local; calls: dm_mix_rows_m_t.
- `basalt::kernels::dm_vram_kernel` (L1563, 20L): CUDA0's VRAM share in one launch over the device plan (a co-resident grid; `sync`: [0] arrivals, [1..] per group); in: kDmThreads) dm_vram_kernel(const DmPlan* __restrict__ plan, const block_q8_1* __restrict__ xq, NativeExpert...; out: void __launch_bounds__(kDmThreads); effects: sync/wait; calls: __syncthreads, dm_arrive, dm_experts.
- Trivial group: `basalt::kernels::dm_smem` (L1608): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::dm_bulk` (L1609, 5L): dm bulk; in: void* dst, const void* src, uint32_t bytes, unsigned long long* bar; out: void; effects: pure/local; calls: dm_smem, volatile.
- `basalt::kernels::dm_bar_wait` (L1614, 6L): dm bar wait; in: unsigned long long* bar, uint32_t parity; out: void; effects: pure/local; calls: dm_smem, volatile.
- `basalt::kernels::dm_experts_tma` (L1624, 77L): sm's groups (ng, start, gptr, tok, dst set) through the bulk-copy pipeline: block b of nb takes items b, b + nb, ; in: DmTmaShared& sm, int ng, const block_q8_1* __restrict__ xq, const NativeExpertLayout& L, float* gate, float...; out: int; effects: sync/wait; calls: __nanosleep, __syncthreads, __threadfence, atomicAdd.
- `basalt::kernels::dm_bars_init` (L1702, 7L): dm bars init; in: DmTmaShared& sm; out: void; effects: pure/local; calls: dm_smem, volatile.
- `basalt::kernels::dm_vram_tma_kernel` (L1710, 19L): dm vram tma kernel; in: kDmThreads) dm_vram_tma_kernel(const DmPlan* __restrict__ plan, const block_q8_1* __restrict__ xq, NativeEx...; out: void __launch_bounds__(kDmThreads); effects: pure/local; calls: dm_arrive, dm_bars_init, dm_experts_tma, min.
- `basalt::kernels::rows_dot_multi` (L1734, 52L): row_dot_multi over NR rows at once: each row's sums are row_dot_multi's (the same calls, k lane-strided, added in the same order, the same warp_sum); the rows only share ; in: const uint8_t* const (&rows)[NR], const block_q8_1* x, const int (&off)[NC], int n, int nb, int lane, float...; out: void; effects: pure/local; calls: S::apply, load, warp_sum.
- `basalt::kernels::dm_vram_tma_blocks` (L1853, 16L): dm vram tma blocks; in: void; out: int; effects: pure/local; calls: cudaDeviceGetAttribute, cudaGetDevice, cudaGetLastError, cudaOccupancyMaxActiveBlocksPerMultiprocessor.
- `basalt::kernels::dm_vram_blocks` (L1871, 16L): dm vram blocks; in: void; out: int; effects: pure/local; calls: cudaDeviceGetAttribute, cudaGetDevice, cudaGetLastError, cudaOccupancyMaxActiveBlocksPerMultiprocessor.

### `src/models/qwen4exp/kernels/dec_moe_host.cuh` (30 functions, 481 lines)

Issues: F25 (exit on type).

- Trivial group: `basalt::kernels::dec_moe_route_blocks` (L6): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::dec_moe_route` (L8, 10L): dec moe route; in: const DmRouteArgs& a, void* stream; out: void; effects: launch,exit/abort,log,stream; calls: basalt::log::error, check, dec_moe_route_blocks, dm_route_kernel.
- `basalt::kernels::dec_moe_glue_ok` (L19, 24L): dec moe glue ok; in: const NativeExpertLayout& L; out: bool; effects: pure/local; calls: DM_D_FMTS, GU_MIX, gu2_usable, iq_old_kernels.
- `basalt::kernels::dec_moe_glue` (L44, 58L): dec moe glue; in: const NativeExpertLayout& L, const DmGlueArgs& a_in, void* scratch, float* out, int cap, void* stream; out: void; effects: launch,exit/abort,log,stream; calls: DM_D_FMTS, GU_MIX, basalt::log::error, check.
- `basalt::kernels::dec_moe_wait` (L103, 6L): dec moe wait; in: const DmPlan* plan, const volatile uint32_t* peer_done_m, const volatile uint32_t* host_flag_m, uint32_t ri...; out: void; effects: launch,stream; calls: check, dim3, launch_pdl.
- `basalt::kernels::dm_mix_publish_kernel` (L111, 10L): One block: the rows to mapped memory, then the doorbell after them; in: const uint4* __restrict__ xq, int n16, const uint4* __restrict__ x, int x16, uint4* xq_m, uint4* x_m, uint3...; out: void; effects: sync/wait; calls: __syncthreads, __threadfence_system.
- `basalt::kernels::dm_mix_wait_kernel` (L122, 4L): dm mix wait kernel; in: const volatile uint32_t* done_m, uint32_t ring; out: void; effects: sync/wait; calls: __threadfence_system, basalt::kernels::doorbell_load_acquire, spin_pause.
- `basalt::kernels::dec_moe_mix_publish` (L127, 9L): dec moe mix publish; in: const void* xq, const float* x, int n_tok, int n_embd, uint8_t* xq_m, float* x_m, uint32_t* seq_m, uint32_t...; out: void; effects: launch,stream; calls: check, dm_mix_publish_kernel.
- `basalt::kernels::dm_mix_combine_kernel` (L137, 7L): dm mix combine kernel; in: const volatile uint32_t* done_m, uint32_t ring, const float* part_m, float* out, int count; out: void; effects: sync/wait; calls: __ldcv, __syncthreads, __threadfence_system, basalt::kernels::doorbell_load_acquire.
- `basalt::kernels::dec_moe_mix_combine` (L145, 5L): dec moe mix combine; in: const volatile uint32_t* done_m, uint32_t ring, const float* part_m, float* out, int count, void* stream; out: void; effects: launch,stream; calls: check, dm_mix_combine_kernel.
- `basalt::kernels::dec_moe_mix_wait` (L151, 4L): dec moe mix wait; in: const volatile uint32_t* done_m, uint32_t ring, void* stream; out: void; effects: launch,stream; calls: check, dm_mix_wait_kernel.
- `basalt::kernels::dec_moe_stats_text` (L156, 68L): dec moe stats text; in: const unsigned long long* w, double windows; out: std::string; effects: log; calls: std::snprintf.
- `basalt::kernels::dec_moe_peer_scratch_bytes` (L225, 6L): dec moe peer scratch bytes; in: int n_embd, int n_ff; out: size_t; effects: pure/local; calls: dec_moe_xh_bytes.
- `basalt::kernels::dec_moe_peer_diag` (L232, 12L): dec moe peer diag; in: const uint32_t* d; out: std::string; effects: log; calls: std::snprintf.
- `basalt::kernels::dec_moe_formats_ok` (L245, 38L): dec moe formats ok; in: int gu_type, int d_type, int64_t n_embd, int64_t n_ff, int up_type, bool peer; out: bool; effects: pure/local; calls: DM_D_FMTS, DM_GU_FMTS, DM_MIX, DM_PAIRS.
- `basalt::kernels::dec_moe_layer_ok` (L284, 5L): dec moe layer ok; in: const cpu::NativeFmt& f, bool has_peer; out: bool; effects: pure/local; calls: dec_moe_formats_ok.
- `basalt::kernels::dm_peer_fn` (L290, 5L): dm peer fn; in: bool q2, bool mix = false, bool tile = false; out: const void*; effects: pure/local; calls: dm_peer_fn_q0_m0, dm_peer_fn_q0_m1, dm_peer_fn_q1_m0, dm_peer_fn_q1_m1.
- `basalt::kernels::dm_peer_tile_prepare` (L297, 3L): the tile kernels' dynamic shared memory, set on the current device before an occupancy query or a launch; in: const void* fn; out: bool; effects: pure/local; calls: cudaFuncSetAttribute, dm_peer_tile_smem.
- `basalt::kernels::dec_moe_peer_tile_ok` (L301, 6L): dec moe peer tile ok; in: void; out: bool; effects: pure/local; calls: cudaFuncGetAttributes, cudaGetLastError, dm_peer_fn_t_m0.
- Trivial group: `basalt::kernels::dec_moe_xh_bytes` (L308): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::dec_moe_peer_blocks` (L310, 16L): dec moe peer blocks; in: bool q2, bool tile; out: int; effects: pure/local; calls: cudaDeviceGetAttribute, cudaGetDevice, cudaGetLastError, cudaOccupancyMaxActiveBlocksPerMultiprocessor.
- `basalt::kernels::dec_moe_peer_launch` (L327, 17L): dec moe peer launch; in: const DmPeerArgs& a, int blocks, void* stream, bool q2, bool tile; out: bool; effects: launch,log,stream; calls: basalt::log::error, cudaGetErrorString, cudaGetLastError, cudaLaunchCooperativeKernel.
- Trivial group: `basalt::kernels::dm_table_put_kernel` (L345), `basalt::kernels::dm_zero_words_kernel` (L349): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::dec_moe_table_put` (L353, 11L): dec moe table put; in: const DmTablePut& a, void* stream; out: bool; effects: launch,log,stream; calls: basalt::log::error, cudaGetErrorString, cudaLaunchKernel, dim3.
- `basalt::kernels::dec_moe_table_load` (L365, 16L): dec moe table load; in: void* stream; out: bool; effects: launch,log,stream; calls: basalt::log::error, cudaGetErrorString, cudaLaunchKernel, dim3.
- `basalt::kernels::dec_moe_zero_words` (L382, 12L): dec moe zero words; in: unsigned int* p, int n, void* stream; out: bool; effects: launch,log,stream; calls: basalt::log::error, cudaGetErrorString, cudaLaunchKernel, dim3.
- Trivial group: `basalt::kernels::dec_moe_vram_scratch_bytes` (L395): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::dec_moe_vram` (L399, 66L): dec moe vram; in: const NativeExpertLayout& L, const DmPlan* plan, const void* xq, void* scratch, float* out, unsigned int* s...; out: void; effects: launch,exit/abort,log,stream; calls: DM_D_FMTS, DM_GU_FMTS, basalt::log::error, check.
- `basalt::kernels::dec_moe_peer_math_test` (L466, 14L): dec moe peer math test; in: const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* start, int n_groups, const i...; out: void; effects: launch,stream; calls: check, cudaDeviceGetAttribute, cudaGetDevice, dm_test_kernel.

### `src/models/qwen4exp/kernels/dec_moe_kernels.cuh` (3 functions, 210 lines)

- `basalt::kernels::dm_route_kernel` (L11, 160L): Block 0 plans CUDA0's groups and publishes the ring's header; the other blocks quantize the FFN input (256 values each) into the device q8_1 rows and, for the tiers that ; in: kDmThreads) dm_route_kernel(DmRouteArgs a; out: void __launch_bounds__(kDmThreads); effects: sync/wait; calls: __fmul_rn, __syncthreads, __threadfence_system, __uint_as_float.
- `basalt::kernels::dm_wait_kernel` (L172, 15L): dm wait kernel; in: const DmPlan* plan, const volatile uint32_t* peer_done, const volatile uint32_t* host_flag, uint32_t ring, ...; out: void; effects: sync/wait; calls: __threadfence_system, basalt::kernels::doorbell_load_acquire, dm_clock, dm_poll_tiers.
- `basalt::kernels::dm_test_kernel` (L189, 18L): the tests: the work items over given groups, without rings (one launch); in: kDmThreads) dm_test_kernel(NativeExpertLayout L, const unsigned long long* grp_ptr, const int32_t* start, i...; out: void __launch_bounds__(kDmThreads); effects: sync/wait; calls: __syncthreads, dm_arrive, dm_experts_any.

### `src/models/qwen4exp/kernels/dec_moe_peer.cuh` (1 functions, 263 lines)

- `basalt::kernels::dm_peer_kernel` (L22, 239L): runs its work items with the rows written straight to mapped memory; the last block to finish raises `done`; in: kDmThreads, TILE ? 2 : 4) dm_peer_kernel(DmPeerArgs a; out: void __launch_bounds__(kDmThreads, TILE ; effects: sync/wait; calls: __ldcv, __syncthreads, __threadfence, __threadfence_system.

### `src/models/qwen4exp/kernels/dec_moe_peer_q0_m0.cu` (1 functions, 8 lines)

- Trivial group: `basalt::kernels::dm_peer_fn_q0_m0` (L7): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.

### `src/models/qwen4exp/kernels/dec_moe_peer_q0_m1.cu` (1 functions, 8 lines)

- Trivial group: `basalt::kernels::dm_peer_fn_q0_m1` (L7): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.

### `src/models/qwen4exp/kernels/dec_moe_peer_q1_m0.cu` (1 functions, 8 lines)

- Trivial group: `basalt::kernels::dm_peer_fn_q1_m0` (L7): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.

### `src/models/qwen4exp/kernels/dec_moe_peer_q1_m1.cu` (1 functions, 8 lines)

- Trivial group: `basalt::kernels::dm_peer_fn_q1_m1` (L7): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.

### `src/models/qwen4exp/kernels/dec_moe_peer_t_m0.cu` (2 functions, 10 lines)

- Trivial group: `basalt::kernels::dm_peer_fn_t_m0` (L8), `basalt::kernels::dm_peer_tile_smem` (L9): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.

### `src/models/qwen4exp/kernels/dec_moe_peer_t_m1.cu` (1 functions, 9 lines)

- Trivial group: `basalt::kernels::dm_peer_fn_t_m1` (L8): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.

### `src/models/qwen4exp/kernels/dec_moe_tile.cuh` (4 functions, 75 lines)

- Trivial group: `basalt::kernels::seg` (L22), `basalt::kernels::target` (L23), `basalt::kernels::finish` (L24): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::dm_tile_experts` (L32, 41L): The grouped experts of sm's lists on tensor cores (ng groups: blob gptr[g], entries [start[g], start[g+1]) reading row tok[e] of xh [row][n_embd] as f16 pairs at xt::xh_p; in: std::true_type, DmShared& sm, const uint16_t* xh, const NativeExpertLayout& L, uint16_t* h, float* out, uns...; out: void; effects: sync/wait; calls: __nanosleep, __syncthreads, __threadfence, atomicAdd.

### `src/models/qwen4exp/kernels/dec_moe_vram.cu` (2 functions, 68 lines)

Issues: F1 (HIP cooperative-launch fallback), F25.

- `basalt::kernels::dm_vram_launch` (L8, 30L): cooperative: the grid is resident at once (the down items wait on other blocks' gate/up items); in: F kernel, int blocks, void* stream, const DmPlan* plan, const block_q8_1* xq, NativeExpertLayout L, float* ...; out: void; effects: launch,exit/abort,log,stream; calls: basalt::log::error, cudaDeviceGetAttribute, cudaGetDevice, cudaGetErrorString.
- `basalt::kernels::dm_vram_pair_launch` (L39, 28L): dm vram pair launch; in: const NativeExpertLayout& L, bool tma, const DmPlan* plan, const block_q8_1* xq, float* gate, float* up, fl...; out: int; effects: pure/local; calls: DM_PAIRS, dm_vram_blocks, dm_vram_launch, dm_vram_tma_blocks.

### `src/models/qwen4exp/kernels/dense_sk.cu` (28 functions, 1476 lines)

Issues: F17 (opt-in discarded), F18 (grid truncation), F25.

- `basalt::kernels::dense_stream16` (L34, 11L): dense stream16; in: const void* p; out: uint4; effects: pure/local; calls: __builtin_nontemporal_load, ext_vector_type, make_uint4, reinterpret_cast.
- `basalt::kernels::dense_lds_barrier` (L47, 12L): dense lds barrier; in: void; out: void; effects: sync/wait; calls: __builtin_amdgcn_s_barrier, __builtin_amdgcn_s_barrier_signal, __builtin_amdgcn_s_barrier_wait, __syncthreads.
- `basalt::kernels::step` (L67, 7L): step; in: int L; out: int; effects: pure/local.
- Trivial group: `basalt::kernels::pred` (L74): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::last` (L78, 5L): the lane ending logical warp (q, h)'s chain; in: int q, int h; out: int; effects: pure/local; calls: constexpr.
- Trivial group: `basalt::kernels::chunk_off` (L85): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::dense_sk_kernel` (L92, 269L): dense sk kernel; in: kRowsPerCta * 32) dense_sk_kernel(const uint8_t* __restrict__ w0, float* __restrict__ y0, int n0, const uin...; out: void __launch_bounds__(kRowsPerCta * 32); effects: launch,sync/wait; calls: C::chunk_off, C::last, C::pred, C::step.
- `basalt::kernels::mma_s8` (L373, 9L): then ((h0 + h1) + (h2 + h3)) * row scale; in: int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1; out: void; effects: pure/local; calls: basalt::gpu::mma_m16n8k32_s32_s8, volatile.
- `basalt::kernels::ldsm_x4` (L382, 9L): ldsm x4; in: uint32_t (&r)[4], const void* p; out: void; effects: pure/local; calls: __cvta_generic_to_shared, basalt::gpu::ldmatrix_x4, volatile.
- `basalt::kernels::cp16` (L391, 7L): cp16; in: void* dst, const void* src; out: void; effects: pure/local; calls: __cvta_generic_to_shared, reinterpret_cast, volatile.
- `basalt::kernels::cp16z` (L398, 9L): cp16z; in: void* dst, const void* src, bool valid; out: void; effects: pure/local; calls: __cvta_generic_to_shared, make_uint4, reinterpret_cast, volatile.
- Trivial group: `basalt::kernels::cp_commit` (L408), `basalt::kernels::cp_wait` (L409): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::cp_commit` (L411, 1L): cp commit; in: void; out: void; effects: pure/local; calls: volatile.
- `basalt::kernels::cp_wait` (L412, 1L): cp wait; in: void; out: void; effects: pure/local; calls: volatile.
- Trivial group: `basalt::kernels::sw` (L419), `basalt::kernels::h` (L426): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::c` (L427, 9L): c; in: int i; out: __devi; effects: pure/local.
- `basalt::kernels::dense_sk_mma_kernel` (L438, 142L): dense sk mma kernel; in: 32 * WM * WN) dense_sk_mma_kernel(const uint8_t* __restrict__ w0, float* __restrict__ y0, int n0, const uin...; out: void __launch_bounds__(32 * WM * WN); effects: launch,sync/wait; calls: S::c, S::h, __fmul_rn, __half2float.
- `basalt::kernels::dense_sk_wmma_gfx11_kernel` (L582, 144L): dense sk wmma gfx11 kernel; in: 32 * WM * WN) dense_sk_wmma_gfx11_kernel( const uint8_t* __restrict__ w0, float* __restrict__ y0, int n0, c...; out: void __launch_bounds__(32 * WM * WN); effects: launch,copy,sync/wait; calls: S::c, S::h, __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32, __builtin_memcpy.
- `basalt::kernels::launch_mma_gfx11` (L727, 8L): launch mma gfx11; in: int ncols, const void* w0, float* y0, int n0, const void* w1, float* y1, int n1, const void* x, cudaStream_t s; out: void; effects: launch,stream; calls: dim3, launch_pdl.
- `basalt::kernels::launch_mma` (L737, 15L): launch mma; in: int ncols, const void* w0, float* y0, int n0, const void* w1, float* y1, int n1, const void* x, cudaStream_t s; out: void; effects: launch,sync/wait,stream; calls: cudaFuncSetAttribute, cudaGetDevice, dim3, launch_pdl.
- `basalt::kernels::dense_sk_wmma_gfx11_kernel` (L881, 89L): gfx11 int8 WMMA tile kernel for 2..8 tokens (16 rows/CTA, 8 warps/CTA, zero LDS activation staging, exact chain order); in: 256, 4) dense_sk_wmma_gfx11_kernel(const uint8_t* __restrict__ w0, float* __restrict__ y0, int n0, const ui...; out: void __launch_bounds__(256, 4); effects: copy,sync/wait; calls: __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32, __builtin_memcpy, __fmul_rn, __half2float.
- `basalt::kernels::dense_sk_wmma_gfx12_kernel` (L1090, 89L): gfx12 int8 WMMA tile kernel for 2..8 tokens (16 rows/CTA, 8 warps/CTA, zero LDS activation staging, exact chain order); in: 256, 4) dense_sk_wmma_gfx12_kernel(const uint8_t* __restrict__ w0, float* __restrict__ y0, int n0, const ui...; out: void __launch_bounds__(256, 4); effects: sync/wait; calls: __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12, __fmul_rn, __half2float, __syncthreads.
- `basalt::kernels::launch_sk` (L1299, 76L): launch sk; in: int tiles, const void* w0, float* y0, int n0, const void* w1, float* y1, int n1, const void* x, cudaStream_t s; out: void; effects: launch,stream; calls: constexpr, cudaGetDevice, cudaGetDeviceProperties, dim3.
- `basalt::kernels::launch_ch` (L1377, 69L): tiles of eight columns in one launch, then the last tile of fewer (its own launch); in: int ncols, const void* w0, float* y0, int n0, const void* w1, float* y1, int n1, const void* x, cudaStream_t s; out: void; effects: stream; calls: cudaGetDevice, cudaGetDeviceProperties, launch_mma, launch_mma_gfx11.
- `basalt::kernels::dense_sk_supported` (L1449, 9L): dense sk supported; in: int n_in, int ncols, int n_out0, int n_out1, const void* w0, const void* w1, const void* x; out: bool; effects: pure/local.
- `basalt::kernels::dense_sk` (L1459, 16L): dense sk; in: const void* w0, float* y0, int n_out0, const void* w1, float* y1, int n_out1, const void* x_q8_1, int n_in,...; out: void; effects: exit/abort,log,stream; calls: basalt::log::error, cudaGetErrorString, cudaGetLastError, launch_ch.

### `src/models/qwen4exp/kernels/dense_sk_q8.cu` (15 functions, 647 lines)

Issues: F17 pattern, F28.

- Trivial group: `basalt::kernels::alignbit_16` (L34): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::dense_sk_q8_wmma_hip_kernel` (L38, 200L): dense sk q8 wmma hip kernel; in: 256, 4) dense_sk_q8_wmma_hip_kernel(const uint8_t* __restrict__ w0, float* __restrict__ y0, int n0, const u...; out: void __launch_bounds__(256, 4); effects: launch,copy,sync/wait; calls: __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32, __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12, __builtin_memcpy, __half2float.
- `basalt::kernels::q8_hip_arch_major` (L239, 15L): q8 hip arch major; in: void; out: int; effects: pure/local; calls: cudaGetDevice, cudaGetDeviceProperties, cudaGetLastError.
- `basalt::kernels::mma_s8` (L257, 6L): mma s8; in: int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1; out: void; effects: pure/local; calls: volatile.
- `basalt::kernels::ld32` (L263, 1L): ld32; in: const uint8_t* p; out: uint32_t; effects: pure/local; calls: reinterpret_cast.
- `basalt::kernels::ld32_b2` (L264, 4L): ld32 b2; in: const uint8_t* p; out: uint32_t; effects: pure/local; calls: reinterpret_cast.
- `basalt::kernels::cp16z` (L268, 4L): cp16z; in: void* dst, const void* src, bool valid; out: void; effects: pure/local; calls: __cvta_generic_to_shared, volatile.
- `basalt::kernels::cp_commit` (L272, 1L): cp commit; in: void; out: void; effects: pure/local; calls: volatile.
- `basalt::kernels::cp_wait` (L273, 1L): cp wait; in: void; out: void; effects: pure/local; calls: volatile.
- `basalt::kernels::step_coords` (L279, 40L): Step mapping from linear step i in [0, 2 * nchunk) to (c, sbi) for each dense_tc layout tree; in: int i, int nchunk, int& c, int& sbi, int& q_out; out: void; effects: pure/local; calls: constexpr.
- `basalt::kernels::dense_sk_q8_mma_kernel` (L321, 229L): dense sk q8 mma kernel; in: 32 * WM * WN) dense_sk_q8_mma_kernel(const uint8_t* __restrict__ w0, float* __restrict__ y0, int n0, const ...; out: void __launch_bounds__(32 * WM * WN); effects: launch,sync/wait; calls: __half2float, __int_as_float, __syncthreads, __trap.
- `basalt::kernels::launch_q8_mma` (L551, 20L): launch q8 mma; in: const void* w0, float* y0, int n0, const void* w1, float* y1, int n1, const void* x, int n_in, int ncols, c...; out: void; effects: launch,sync/wait,stream; calls: cudaFuncSetAttribute, cudaGetDevice, dim3, launch_pdl.
- `basalt::kernels::dispatch_q8_tree` (L572, 13L): dispatch q8 tree; in: const void* w0, float* y0, int n0, const void* w1, float* y1, int n1, const void* x, int n_in, int ncols, c...; out: void; effects: stream; calls: launch_q8_mma.
- `basalt::kernels::dense_sk_q8_supported` (L588, 14L): dense sk q8 supported; in: int n_in, int ncols, int n_out0, int n_out1, const void* w0, const void* w1, const void* x; out: bool; effects: pure/local; calls: q8_hip_arch_major.
- `basalt::kernels::dense_sk_q8` (L603, 43L): dense sk q8; in: DenseTcLayout layout, const void* w0, float* y0, int n_out0, const void* w1, float* y1, int n_out1, const v...; out: void; effects: launch,exit/abort,log,stream; calls: basalt::log::error, cudaGetErrorString, cudaGetLastError, dim3.

### `src/models/qwen4exp/kernels/dense_tc.cu` (61 functions, 1772 lines)

- `basalt::kernels::row_stride` (L55, 4L): the int8-row form: a row's codes alone (256 a super-block), its FP32 scale past the matrix's codes, applied to the sum a staged row of a slot: two super-blocks from the 1; in: int sb; out: int; effects: pure/local.
- Trivial group: `basalt::kernels::one_row_stride` (L61): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::mma_k32` (L69, 6L): mma k32; in: int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1; out: void; effects: pure/local; calls: asm.
- `basalt::kernels::mma_k16` (L75, 5L): mma k16; in: int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0; out: void; effects: pure/local; calls: asm.
- `basalt::kernels::ld32` (L80, 1L): ld32; in: const uint8_t* p; out: uint32_t; effects: pure/local; calls: reinterpret_cast.
- `basalt::kernels::ld32_b2` (L81, 4L): ld32 b2; in: const uint8_t* p; out: uint32_t; effects: pure/local; calls: reinterpret_cast.
- Trivial group: `basalt::kernels::byte_of` (L85), `basalt::kernels::sbyte_of` (L86): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::iq4_lookup` (L88, 6L): eight 4-bit codes to their int8 codebook values: .x the low nibbles, .y the high ones; in: uint32_t q4, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3; out: uint2; effects: pure/local; calls: __byte_perm, make_uint2.
- `basalt::kernels::iq3s_signed` (L96, 5L): IQ3_S: the grid word g with byte j negated where bit j of nib is set; in: uint32_t g, uint32_t nib; out: uint32_t; effects: pure/local.
- `basalt::kernels::half_sb_terms` (L111, 257L): Half super-block n (blocks 4n..4n + 3) of the super-blocks at p[0] (row g) and p[1] (row g + 8): the four (row, column) terms added to acc; in: float (&acc)[4], const uint8_t* const (&p)[2], int n, int t, const XFrag& x, uint32_t t0, uint32_t t1, uint...; out: void; effects: pure/local; calls: __dp4a, __half22float2, __half2float, __shfl_sync.
- `basalt::kernels::i8row_out` (L371, 3L): a row's sum as stored: the int8-row form's times the row's scale (past the n_out rows of row_bytes codes); in: float v, const uint8_t* w, int n_out, size_t row_bytes, int row; out: float; effects: pure/local; calls: __fmul_rn, __ldg, reinterpret_cast.
- `basalt::kernels::dtc_out` (L374, 5L): dtc out; in: float v, const uint8_t* w, int n_out, size_t row_bytes, int row; out: float; effects: pure/local; calls: constexpr, i8row_out.
- `basalt::kernels::dense_tc_block` (L383, 103L): block blk of nblk; smem: smem_bytes<TYPE, S, MT, KS>() bytes, 128-byte aligned: the ring, the warp sums and, for IQ3_S, the codebook; in: int blk, int nblk, uint8_t* smem, const uint8_t* __restrict__ w, const uint8_t* __restrict__ x, float* __re...; out: void; effects: launch,sync/wait; calls: __cvta_generic_to_shared, __ldg, __low2float, __syncthreads.
- `basalt::kernels::dense_tc_kernel` (L488, 11L): dense tc kernel; in: MT * KS * 128) dense_tc_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ x, float* __restr...; out: void __launch_bounds__(MT * KS * 128); effects: pure/local; calls: __trap, dense_tc_block.
- `basalt::kernels::dense_tc_tile_block` (L508, 136L): copy (the first two before the grid dependency wait); in: int blk, int nblk, uint8_t* smem, const uint8_t* __restrict__ w, const uint8_t* __restrict__ x, float* __re...; out: void; effects: launch,sync/wait; calls: __cvta_generic_to_shared, __ldg, __low2float, __syncthreads.
- `basalt::kernels::dense_tc_tile_kernel` (L646, 11L): dense tc tile kernel; in: 256) dense_tc_tile_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ x, float* __restrict__...; out: void __launch_bounds__(256); effects: pure/local; calls: __trap, dense_tc_tile_block.
- `basalt::kernels::dense_tc_one_block` (L666, 99L): each, issued before the grid dependency wait, and NW warps share its chunks: warp w takes half super-block w % 4 of the chunks w / 4, w / 4 + NW / 4, ; in: int blk, int split, uint8_t* smem, const uint8_t* __restrict__ w, const uint8_t* __restrict__ x, float* __r...; out: void; effects: launch,sync/wait; calls: __cvta_generic_to_shared, __ldg, __low2float, __syncthreads.
- `basalt::kernels::dense_tc_one_kernel` (L767, 11L): dense tc one kernel; in: NW * 32) dense_tc_one_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ x, float* __restric...; out: void __launch_bounds__(NW * 32); effects: pure/local; calls: __trap, dense_tc_one_block.
- `basalt::kernels::one_smem_bytes` (L779, 5L): one smem bytes; in: int n_in; out: int; effects: pure/local; calls: one_row_stride, std::max.
- `basalt::kernels::sb_bytes` (L792, 4L): sb bytes; in: int type; out: int; effects: pure/local.
- Trivial group: `basalt::kernels::sb_bytes_lq` (L797): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::pair_sb` (L800, 5L): pair sb; in: int type; out: int; effects: pure/local; calls: constexpr, sb_bytes, sb_bytes_lq.
- `basalt::kernels::pair_terms` (L806, 35L): pair terms; in: float (&acc)[4], const uint8_t* rowA, const uint8_t* rowB, int wp, int hb, int n, int g, int t, const uint8...; out: void; effects: pure/local; calls: __ldg, __low2float, constexpr, half_sb_terms.
- `basalt::kernels::pair_xfrag` (L843, 20L): the x fragments of chunk c (as pair_terms loads them); in: XFrag& xf, int c, int hb, int g, int t, const uint8_t* __restrict__ x, int nb32, int ncols; out: void; effects: pure/local; calls: __ldg, __low2float, reinterpret_cast.
- `basalt::kernels::pair_terms_xr` (L865, 20L): pair_terms with the warp's (at most 3) chunks' x fragments held in registers across tiles; in: float (&acc)[4], const uint8_t* rowA, const uint8_t* rowB, int wp, int hb, int n, int t, int nchunk, const ...; out: void; effects: pure/local; calls: constexpr, half_sb_terms, reinterpret_cast.
- `basalt::kernels::dense_tc_pair_block` (L889, 130L): block blk of nblk (256 threads); smem: 128 + 4096 (DB: 8192) + 2048 (IQ3_S grid) + 2 slots of the larger tile; in: int blk, int nblk, uint8_t* smem, PairMat m0, PairMat m1, const uint8_t* __restrict__ x, int n_in, int ncols; out: void; effects: launch,sync/wait; calls: __cvta_generic_to_shared, __syncthreads, constexpr, i8row_out.
- `basalt::kernels::dense_tc_pair_kernel` (L1021, 10L): dense tc pair kernel; in: 256) dense_tc_pair_kernel(PairMat m0, PairMat m1, const uint8_t* __restrict__ x, int n_in, int ncols; out: void __launch_bounds__(256); effects: pure/local; calls: __trap, dense_tc_pair_block.
- `basalt::kernels::dense_tc_l2_kernel` (L1034, 14L): A matrix into L2 for a later kernel: bulk prefetches, then the next kernel let in; the grid ends only after the kernel before it (pdl_wait), so a dependent's pdl_wait sti; in: 32) dense_tc_l2_kernel(const uint8_t* __restrict__ w, size_t bytes; out: void __launch_bounds__(32); effects: launch; calls: pdl_launch_dependents, pdl_wait, volatile.
- `basalt::kernels::wide_tree` (L1057, 22L): wide tree; in: const float (&r)[4][Q]; out: float; effects: pure/local; calls: constexpr.
- `basalt::kernels::dense_tc_wide_nb_kernel` (L1084, 116L): The same contract as dense_tc_wide_kernel without the partial-sum exchange: a warp is one column group and keeps all four hb lane groups' sums of the layout's Q roles its; in: NW * 32) dense_tc_wide_nb_kernel(PairMat m0, PairMat m1, const uint8_t* __restrict__ x, int n_in, int ncols...; out: void __launch_bounds__(NW * 32); effects: launch,sync/wait; calls: __cvta_generic_to_shared, __fmul_rn, __ldg, __low2float.
- `basalt::kernels::dense_tc_wide_kernel` (L1201, 128L): dense tc wide kernel; in: NW * 32) dense_tc_wide_kernel(PairMat m0, PairMat m1, const uint8_t* __restrict__ x, int n_in, int ncols, i...; out: void __launch_bounds__(NW * 32); effects: launch,sync/wait; calls: __cvta_generic_to_shared, __fmul_rn, __ldg, __low2float.
- `basalt::kernels::smem_bytes` (L1330, 5L): smem bytes; in: void; out: size_t; effects: pure/local; calls: row_stride.
- `basalt::kernels::tile_smem_bytes` (L1337, 4L): dense_tc_tile_block's shared memory at a row stride of rs; in: int rs; out: int; effects: pure/local.
- `basalt::kernels::sm_count` (L1342, 9L): sm count; in: void; out: int; effects: pure/local; calls: cudaDeviceGetAttribute, cudaGetDevice.
- `basalt::kernels::opt_in_device` (L1355, 9L): The dynamic shared-memory opt-in of a launch family is applied once per device (a layer split launches these from several threads, one per card); in: const char* who; out: int; effects: exit/abort,log; calls: basalt::log::error, cudaGetDevice, std::abort.
- `basalt::kernels::opt_in_check` (L1364, 6L): opt in check; in: cudaError_t e, const char* who; out: void; effects: exit/abort,log; calls: basalt::log::error, cudaGetErrorString, std::abort.
- `basalt::kernels::launch_s` (L1374, 17L): launch s; in: const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s; out: void; effects: launch,sync/wait,stream; calls: cudaFuncSetAttribute, cudaOccupancyMaxActiveBlocksPerMultiprocessor, dim3, launch_pdl.
- `basalt::kernels::launch_tile` (L1392, 19L): launch tile; in: const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s; out: void; effects: launch,sync/wait,stream; calls: cudaFuncSetAttribute, cudaOccupancyMaxActiveBlocksPerMultiprocessor, dim3, launch_pdl.
- `basalt::kernels::one_ok` (L1414, 5L): the one-tile path takes the shape: a tile per SM of the planning card (core::plan_sms), so a later stage on a smaller card takes the main card's path (the two paths round; in: const void* w, int n_in, int n_out; out: bool; effects: pure/local; calls: basalt::core::plan_sms, one_smem_bytes.
- `basalt::kernels::launch_one` (L1420, 22L): launch one; in: const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s; out: void; effects: launch,sync/wait,stream; calls: cudaFuncSetAttribute, cudaOccupancyMaxActiveBlocksPerMultiprocessor, dim3, launch_pdl.
- `basalt::kernels::layout_of` (L1447, 6L): The layout follows the shape alone (never the column count): where every 16-row tile has a block of its own and fits in shared memory, one bulk copy per row, issued befor; in: const void* w, int n_in, int n_out; out: DenseTcLayout; effects: pure/local; calls: one_ok, sm_count.
- `basalt::kernels::launch` (L1454, 9L): launch; in: const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s; out: void; effects: stream; calls: launch_one, launch_s, launch_tile, layout_of.
- `basalt::kernels::launch_wide_nb` (L1466, 19L): the wide int8-row launch (dense_tc_wide_nb_kernel) of one matrix (m1.n_out 0) or a pair; the tree as the shape takes it alone; in: PairMat m0, PairMat m1, const void* x, int n_in, int ncols, cudaStream_t s; out: void; effects: launch,sync/wait,stream; calls: cudaFuncSetAttribute, cudaOccupancyMaxActiveBlocksPerMultiprocessor, dim3, launch_pdl.
- `basalt::kernels::launch_wide` (L1485, 19L): launch wide; in: PairMat m0, PairMat m1, const void* x, int n_in, int ncols, cudaStream_t s; out: void; effects: launch,sync/wait,stream; calls: cudaFuncSetAttribute, cudaOccupancyMaxActiveBlocksPerMultiprocessor, dim3, launch_pdl.
- Trivial group: `basalt::kernels::two_ctas` (L1506): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::wide_ok` (L1508, 4L): the int8-row form takes the wide launch past kMaxCols columns where its tile fits in shared memory; in: int type, const void* w, const void* x, int n_in; out: bool; effects: pure/local.
- `basalt::kernels::launch_wide_one` (L1513, 9L): one matrix: the tree of the layout launch<kNativeI8Row> picks for the shape; in: const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s; out: void; effects: stream; calls: launch_wide, launch_wide_nb, one_ok, sm_count.
- `basalt::kernels::hip_q8_wmma_supported` (L1528, 15L): hip q8 wmma supported; in: void; out: bool; effects: pure/local; calls: cudaGetDevice, cudaGetDeviceProperties, cudaGetLastError.
- `basalt::kernels::dense_tc_supported` (L1545, 12L): dense tc supported; in: int t, int n_in; out: bool; effects: pure/local; calls: hip_q8_wmma_supported.
- `basalt::kernels::dense_tc_supported` (L1558, 10L): dense tc supported; in: int t, int n_in, int n_out, const void* w; out: bool; effects: pure/local; calls: dense_sk_supported.
- `basalt::kernels::dense_tc_type_on` (L1569, 9L): dense tc type on; in: int t; out: bool; effects: pure/local; calls: hip_q8_wmma_supported.
- `basalt::kernels::dense_tc_layout` (L1579, 16L): dense tc layout; in: int type, int n_in, int n_out, const void* w; out: DenseTcLayout; effects: pure/local; calls: dense_tc_supported, dense_tc_type_on, layout_of.
- `basalt::kernels::dense_tc_tile` (L1596, 24L): dense tc tile; in: int type, const void* w, const void* x, float* y, int n_in, int n_out, int ncols, void* stream; out: void; effects: exit/abort,log,stream; calls: basalt::log::error, cudaGetErrorString, cudaGetLastError, dense_tc_supported.
- `basalt::kernels::dense_tc` (L1623, 34L): A window of more columns than one mma takes runs in tiles of kMaxCols columns, each column its own dots (the weights come from L2 after the first tile): a column's bits d; in: int type, const void* w, const void* x, float* y, int n_in, int n_out, int ncols, void* stream; out: void; effects: exit/abort,log,stream; calls: basalt::log::error, cudaGetErrorString, cudaGetLastError, dense_sk.
- `basalt::kernels::dense_tc_pair_supported` (L1658, 16L): dense tc pair supported; in: int t0, int t1, int n_in; out: bool; effects: pure/local; calls: hip_q8_wmma_supported, ok, sb_bytes_lq, std::max.
- `basalt::kernels::dense_tc_pair_tile` (L1675, 47L): dense tc pair tile; in: int t0, const void* w0, float* y0, int n_out0, int t1, const void* w1, float* y1, int n_out1, const void* x...; out: void; effects: launch,sync/wait,exit/abort,log,stream; calls: basalt::log::error, cudaFuncSetAttribute, cudaGetErrorString, cudaGetLastError.
- `basalt::kernels::dense_tc_pair` (L1723, 34L): dense tc pair; in: int t0, const void* w0, float* y0, int n_out0, int t1, const void* w1, float* y1, int n_out1, const void* x...; out: void; effects: exit/abort,log,stream; calls: basalt::log::error, cudaGetErrorString, cudaGetLastError, dense_sk.
- `basalt::kernels::dense_tc_l2_prefetch` (L1758, 4L): dense tc l2 prefetch; in: const void* w, size_t bytes, void* stream; out: void; effects: launch,stream; calls: dim3, launch_pdl.
- Trivial group: `basalt::kernels::dense_tc_pair_mask` (L1763), `basalt::kernels::dense_tc_mask` (L1767): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.

### `src/models/qwen4exp/kernels/dense_w8a8.cu` (5 functions, 108 lines)

- `basalt::kernels::w8a8_quantize_kernel` (L31, 29L): one block a token: the token's scale is its largest magnitude / 127; the codes round once from the float row; in: 256) w8a8_quantize_kernel(const float* x, int8_t* xo, float* xs, int n_in, int ncols; out: void __launch_bounds__(256); effects: launch,sync/wait; calls: __float2int_rn, __shfl_xor_sync, __syncthreads, fabsf.
- `basalt::kernels::scratch_of` (L66, 18L): scratch of; in: const void* key; out: Plane&; effects: alloc,exit/abort,log,stream; calls: basalt::log::error, basalt::prefill::i8::plane_bytes, cudaGetDevice, cudaGetErrorString.
- `basalt::kernels::w8a8_quantize` (L87, 9L): w8a8 quantize; in: const float* x, const void* key, int n_in, int ncols, void* stream; out: void; effects: launch,stream; calls: dim3, i8::plane_scales, launch_pdl, scratch_of.
- Trivial group: `basalt::kernels::w8a8_plane_bytes` (L97): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::w8a8_act` (L99, 8L): w8a8 act; in: const void* key, int n_in, int ncols; out: const void*; effects: exit/abort,log; calls: basalt::log::error, scratch_of, std::exit.

### `src/models/qwen4exp/kernels/dmtp_ops.cu` (23 functions, 203 lines)

- Trivial group: `basalt::kernels::blocks_for` (L17): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::row_sum_sq` (L21, 16L): A row's sum of squares: thread ti holds the values ti + j * kThreads (j < kHeld), returned in `v`; the block's reduction: warp butterflies, then the lanes' sums added in ; in: const float* row, int n, float (&v)[kHeld]; out: float; effects: sync/wait; calls: __shfl_down_sync, __syncthreads, fmaf.
- `basalt::kernels::block_init_stage` (L38, 7L): block init stage; in: const float* emb, const float* delta, int t1_slot, int hc, int64_t N, float* x, int bi, int ti; out: void; effects: pure/local.
- `basalt::kernels::block_init_kernel` (L46, 4L): block init kernel; in: kThreads) block_init_kernel(const float* emb, const float* delta, int t1_slot, int hc, int64_t N, float* x; out: void __launch_bounds__(kThreads); effects: pure/local; calls: block_init_stage.
- `basalt::kernels::hc_norm_stage` (L51, 8L): hc norm stage; in: const float* x, const float* gamma, float eps, int hc, int64_t N, float* xhat, int s, int ti; out: void; effects: pure/local; calls: row_sum_sq, rsqrtf.
- `basalt::kernels::hc_norm_kernel` (L60, 4L): hc norm kernel; in: kThreads) hc_norm_kernel(const float* x, const float* gamma, float eps, int hc, int64_t N, float* xhat; out: void __launch_bounds__(kThreads); effects: pure/local; calls: hc_norm_stage.
- `basalt::kernels::gate_pre_stage` (L65, 4L): gate pre stage; in: const float* z, int hc, float* out, int64_t i; out: void; effects: pure/local; calls: expf.
- `basalt::kernels::gate_pre_kernel` (L70, 4L): gate pre kernel; in: const float* z, int hc, float* out, int64_t n; out: void; effects: pure/local; calls: gate_pre_stage.
- `basalt::kernels::mix_mean_stage` (L75, 10L): mix mean stage; in: const float* w, const float* xhat, int hc, int64_t N, float* mixed, int64_t i; out: void; effects: pure/local; calls: expf, fmaf.
- `basalt::kernels::mix_mean_kernel` (L86, 4L): mix mean kernel; in: const float* w, const float* xhat, int hc, int64_t N, float* mixed, int64_t n; out: void; effects: pure/local; calls: mix_mean_stage.
- Trivial group: `basalt::kernels::bf16f` (L91): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::hc_combine_stage` (L95, 34L): hc combine stage; in: float* x, const float* y, const float* xhat, const float* inj, const uint16_t* b, int hc, int64_t N, float ...; out: void; effects: sync/wait; calls: __shfl_down_sync, __syncthreads, bf16f, expf.
- `basalt::kernels::hc_combine_kernel` (L130, 4L): hc combine kernel; in: kThreads) hc_combine_kernel(float* x, const float* y, const float* xhat, const float* inj, const uint16_t* ...; out: void __launch_bounds__(kThreads); effects: pure/local; calls: hc_combine_stage.
- `basalt::kernels::conditioner_norm_stage` (L135, 7L): conditioner norm stage; in: const float* h, const float* gamma, float eps, int64_t N, float* out, int ti; out: void; effects: pure/local; calls: row_sum_sq, rsqrtf.
- `basalt::kernels::conditioner_norm_kernel` (L143, 4L): conditioner norm kernel; in: kThreads) conditioner_norm_kernel(const float* h, const float* gamma, float eps, int64_t N, float* out; out: void __launch_bounds__(kThreads); effects: pure/local; calls: conditioner_norm_stage.
- `basalt::kernels::shape` (L148, 6L): shape; in: bool ok; out: void; effects: exit/abort,log; calls: basalt::log::error, std::abort.
- `basalt::kernels::dmtp_block_init` (L157, 6L): dmtp block init; in: const float* emb, const float* delta, int t1_slot, int T, int hc, int64_t N, float* x, void* stream; out: void; effects: launch,stream; calls: block_init_kernel, dim3, shape.
- `basalt::kernels::dmtp_hc_norm` (L164, 5L): dmtp hc norm; in: const float* x, const float* gamma, float eps, int T, int hc, int64_t N, float* xhat, void* stream; out: void; effects: launch,stream; calls: dim3, hc_norm_kernel, shape.
- `basalt::kernels::dmtp_gate_pre` (L170, 5L): dmtp gate pre; in: const float* z, int T, int64_t lowrank, int hc, float* out, void* stream; out: void; effects: launch,stream; calls: blocks_for, gate_pre_kernel.
- `basalt::kernels::dmtp_mix_mean` (L176, 6L): dmtp mix mean; in: const float* w, const float* xhat, int T, int hc, int64_t N, float* mixed, void* stream; out: void; effects: launch,stream; calls: blocks_for, mix_mean_kernel, shape.
- `basalt::kernels::dmtp_hc_combine` (L183, 7L): dmtp hc combine; in: float* x, const float* y, const float* xhat, const uint16_t* b_inject, int T, int hc, int64_t N, float clam...; out: void; effects: launch,stream; calls: dim3, hc_combine_kernel, shape.
- `basalt::kernels::dmtp_hc_combine_inj` (L191, 6L): dmtp hc combine inj; in: float* x, const float* y, const float* inj, int T, int hc, int64_t N, float clamp_abs, void* stream; out: void; effects: launch,stream; calls: dim3, hc_combine_kernel, shape.
- `basalt::kernels::dmtp_conditioner_norm` (L198, 4L): dmtp conditioner norm; in: const float* h, const float* gamma, float eps, int64_t N, float* out, void* stream; out: void; effects: launch,stream; calls: conditioner_norm_kernel, shape.

### `src/models/qwen4exp/kernels/fused_gdn.cu` (6 functions, 167 lines)

- `basalt::kernels::gdn_step_norm_kernel` (L17, 56L): gdn step norm kernel; in: S * RG) gdn_step_norm_kernel(float* __restrict__ state, const float* __restrict__ q, const float* __restric...; out: void __launch_bounds__(S * RG); effects: sync/wait; calls: __expf, __shfl_xor_sync, __syncthreads, fmaf.
- `basalt::kernels::gdn_conv_l2_kernel` (L74, 21L): gdn conv l2 kernel; in: S) gdn_conv_l2_kernel(float* __restrict__ hist, const float* __restrict__ qkv, const float* __restrict__ w,...; out: void __launch_bounds__(S); effects: sync/wait; calls: __expf, __shfl_xor_sync, __syncthreads, rsqrtf.
- `basalt::kernels::gdn_ab_kernel` (L96, 29L): gdn ab kernel; in: 256) gdn_ab_kernel(const float* __restrict__ x, const uint16_t* __restrict__ wa, const uint16_t* __restrict...; out: void __launch_bounds__(256); effects: pure/local; calls: __expf, __ldg, __shfl_xor_sync, __uint_as_float.
- `basalt::kernels::fused_gdn_conv_l2` (L128, 10L): fused gdn conv l2; in: float* history, const float* qkv, const float* conv_w, float* h, int channels, int qk_heads, float eps, voi...; out: void; effects: launch,exit/abort,log,stream; calls: basalt::log::error, cudaGetErrorString, cudaGetLastError, gdn_conv_l2_kernel.
- `basalt::kernels::fused_gdn_ab` (L139, 11L): fused gdn ab; in: const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a, float...; out: void; effects: launch,exit/abort,log,stream; calls: basalt::log::error, cudaGetErrorString, cudaGetLastError, gdn_ab_kernel.
- `basalt::kernels::fused_gdn_step_norm` (L151, 15L): fused gdn step norm; in: float* state, const float* q, const float* k, const float* v, const float* gate, const float* beta, const f...; out: void; effects: launch,exit/abort,log,stream; calls: basalt::log::error, cudaGetErrorString, cudaGetLastError, dim3.

### `src/models/qwen4exp/kernels/fused_gr.cu` (8 functions, 163 lines)

- `basalt::kernels::a3b_fp8_read` (L52, 21L): the 2048-wide shape's matrices are the pack's FP8 rows (read by hc_fp8, NInfer's FP8 mix chain, one token at a time) or its 8-bit copies (the copy of the body above); in: const FusedGrArgs& a, void* stream; out: void; effects: exit/abort,log; calls: basalt::log::error, const_cast, hc_fp8_mix_read, std::exit.
- `basalt::kernels::a3b_read` (L73, 4L): a3b read; in: const FusedGrArgs& a, void* stream; out: void; effects: pure/local; calls: a3b_fp8_read, hc_fp8_mix_has, q4_a3b::fused_gr_read.
- `basalt::kernels::a3b_read_multi` (L77, 48L): a3b read multi; in: const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream, unsigned long long* stamp_buf, int stamp_i0; out: void; effects: exit/abort,log,file-io; calls: a3b_fp8_read, basalt::log::error, const_cast, hc_fp8_mix_has.
- `basalt::kernels::fused_gr_read_multi` (L127, 7L): the entry points, to the active shape's copy; in: const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream, unsigned long long* stamp_buf, int stamp_i0; out: void; effects: file-io; calls: a3b_read_multi, shape_index.
- `basalt::kernels::fused_gr_supported` (L134, 7L): fused gr supported; in: int64_t n_embd, int64_t hc, int64_t hc_lr; out: bool; effects: pure/local; calls: shape_index.
- `basalt::kernels::fused_gr_read` (L141, 7L): fused gr read; in: const FusedGrArgs& a, void* stream; out: void; effects: pure/local; calls: a3b_read, shape_index.
- `basalt::kernels::fused_gr_variant` (L148, 7L): fused gr variant; in: void; out: int; effects: pure/local; calls: shape_index.
- `basalt::kernels::fused_gr_check` (L155, 7L): fused gr check; in: void; out: void; effects: pure/local; calls: shape_index.

### `src/models/qwen4exp/kernels/fused_gr_body.inc` (29 functions, 913 lines)

- `Q4_NS::warp_sum` (L17, 5L): warp sum; in: float v; out: float; effects: pure/local; calls: __shfl_xor_sync.
- Trivial group: `Q4_NS::sigmoidf_` (L22): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `Q4_NS::gr_stream16` (L24, 9L): gr stream16; in: const uint4* p; out: uint4; effects: pure/local; calls: __builtin_nontemporal_load, __ldg, ext_vector_type, make_uint4.
- `Q4_NS::dot8` (L35, 10L): 8 bf16 packed in a uint4 against 8 floats; in: const uint4 w, const float* x; out: float; effects: pure/local; calls: __uint_as_float, fmaf.
- `Q4_NS::gr_down_kernel` (L46, 57L): gr down kernel; in: THREADS) gr_down_kernel(FusedGrArgs a; out: void __launch_bounds__(THREADS); effects: sync/wait; calls: __expf, __ldg, __syncthreads, dot8.
- `Q4_NS::gr_up_kernel` (L104, 32L): gr up kernel; in: THREADS) gr_up_kernel(FusedGrArgs a; out: void __launch_bounds__(THREADS); effects: sync/wait; calls: __ldg, __syncthreads, dot8, fmaf.
- `Q4_NS::gr_norm_multi_kernel` (L145, 40L): Step 1 of `gr_down_kernel`, one block per token, same threads and reduction order: rs[t] and xn[t] to global; in: THREADS) gr_norm_multi_kernel(GrMulti m; out: void __launch_bounds__(THREADS); effects: sync/wait; calls: __syncthreads, fmaf, make_float4, pdl_wait.
- `Q4_NS::gr_up_multi_kernel` (L256, 52L): `gr_up_kernel` for T tokens: each row of w_up read once; the T dots reduced by xor so every lane holds every sum, and lane k runs token k's epilogue - the T epilogues in ; in: THREADS) gr_up_multi_kernel(GrMulti m; out: void __launch_bounds__(THREADS); effects: sync/wait; calls: __syncthreads, dot8, fmaf, gr_stream16.
- `Q4_NS::gr_norm_split_kernel` (L333, 47L): gr norm split kernel; in: THREADS) gr_norm_split_kernel(GrMulti m; out: void __launch_bounds__(THREADS); effects: sync/wait; calls: __syncthreads, fmaf, make_float4, pdl_wait.
- `Q4_NS::cp_async16` (L381, 8L): cp async16; in: void* smem, const void* gmem; out: void; effects: pure/local; calls: __cvta_generic_to_shared, reinterpret_cast, volatile.
- Trivial group: `Q4_NS::cp_async_commit` (L390), `Q4_NS::cp_async_wait1` (L391), `Q4_NS::cp_async_wait0` (L392): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `Q4_NS::cp_async_commit` (L394, 1L): cp async commit; in: void; out: void; effects: pure/local; calls: volatile.
- `Q4_NS::cp_async_wait1` (L395, 1L): cp async wait1; in: void; out: void; effects: pure/local; calls: volatile.
- `Q4_NS::cp_async_wait0` (L396, 1L): cp async wait0; in: void; out: void; effects: pure/local; calls: volatile.
- `Q4_NS::dot8v` (L400, 12L): `dot8` with its 8 activations as two float4: the same eight fmaf in the same order; in: const uint4 w, const float4 x0, const float4 x1; out: float; effects: pure/local; calls: __uint_as_float, fmaf.
- `Q4_NS::stage_htile` (L414, 7L): Stage tile `h` of every token into `buf`: [T][2 planes][160 chunks] float4, plane 0 = floats 0-3 of a chunk; in: const GrMulti& m, int T, int h, float4* buf, int t; out: void; effects: pure/local; calls: cp_async16.
- `Q4_NS::gr_down_staged_deep_kernel` (L496, 71L): gr_down_staged_kernel with PD weight tiles in flight ahead of the one being summed (a register ring; the loop is unrolled so the ring's slots are registers); in: THREADS) gr_down_staged_deep_kernel(GrMulti m; out: void __launch_bounds__(THREADS); effects: sync/wait; calls: __expf, __syncthreads, cp_async_commit, cp_async_wait0.
- `Q4_NS::launch_staged` (L568, 9L): launch staged; in: int depth, const GrMulti& c, dim3 grid, size_t smem, cudaStream_t st; out: void; effects: launch,stream; calls: block, launch_pdl.
- `Q4_NS::gr_opt_in` (L579, 5L): A failed opt-in is fatal on a card that reports one; a card that reports none is sliced by capacity instead; in: K kernel, int bytes, int optin; out: void; effects: pure/local; calls: cudaFuncSetAttribute, opt_in_check.
- `Q4_NS::down_chunk` (L588, 46L): The tokens a down kernel may carry in one launch on the current card, and the plain read's tile: the plain read stages n_tok * TILEV floats (1280 with a small opt-in, 256; in: bool staged, int* tile_out; out: int; effects: sync/wait; calls: cudaDeviceGetAttribute, cudaGetLastError, gr_opt_in, lk.
- `Q4_NS::launch_multi` (L637, 30L): The multi read as `variant` (kHcPlain, kHcSplit or kHcStaged): the norm, the down projection in launches of as many tokens as fit the card, the up projection; the profile; in: const GrMulti& m, int variant, cudaStream_t st, unsigned long long* stamp_buf, int stamp_i0; out: void; effects: launch,stream; calls: db, dg, dim3, down_chunk.
- `Q4_NS::fused_gr_read_multi` (L678, 35L): fused gr read multi; in: const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream, unsigned long long* stamp_buf, int stamp_i0; out: void; effects: exit/abort,log,file-io,stream; calls: basalt::log::error, cudaGetErrorString, cudaGetLastError, fused_gr_variant.
- Trivial group: `Q4_NS::fused_gr_supported` (L714): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `Q4_NS::fused_gr_read` (L718, 17L): fused gr read; in: const FusedGrArgs& a, void* stream; out: void; effects: launch,exit/abort,log,file-io,stream; calls: basalt::log::error, cudaGetErrorString, cudaGetLastError, gr_down_kernel.
- `Q4_NS::fused_gr_selftest` (L743, 131L): The plain read, split, staged and (for one token) the single-token read on random bf16 weights and random inputs, 1..8 tokens, with and without the pending write; every o; in: bool ok_variant[4], std::string why[4]; out: bool; effects: alloc,copy,memset,sync/wait,free/destroy,log,stream; calls: Q4_NS::fused_gr_read, all_same, bf16_from_f32, clear.
- `Q4_NS::fused_gr_variant` (L877, 7L): fused gr variant; in: void; out: int; effects: pure/local; calls: cudaGetDevice, load.
- `Q4_NS::fused_gr_check` (L885, 26L): fused gr check; in: void; out: void; effects: log; calls: basalt::log::info, basalt::log::warn, c_str, cudaGetDevice.

### `src/models/qwen4exp/kernels/fwht256.cuh` (3 functions, 49 lines)

- `basalt::kernels::fwht256_lane_bits` (L14, 9L): Fast Walsh-Hadamard Transform for N = 256 in two stages; in: float v, int lane, float scale; out: float; effects: pure/local; calls: __shfl_xor_sync.
- `basalt::kernels::fwht256_high_bits` (L25, 15L): The high three bits' butterflies of the eight elements 32 j + lane (reg[j]), after their lane bits; in: float (&reg)[8]; out: void; effects: pure/local.
- `basalt::kernels::fwht256_regs` (L43, 5L): The whole transform with one warp per row, 8 values per lane in registers: reg[j] is element 32 j + lane, so the caller loads and stores the row strided by a warp and onl; in: float (&reg)[8], int lane, float scale; out: void; effects: pure/local; calls: fwht256_high_bits, fwht256_lane_bits.

### `src/models/qwen4exp/kernels/gdn.cu` (9 functions, 219 lines)

- Trivial group: `basalt::kernels::sigmoid_f` (L35): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::gdn_step_kernel` (L42, 53L): One step of the recurrence; in: float* __restrict__ state, const float* __restrict__ q, const float* __restrict__ k, const float* __restric...; out: void; effects: sync/wait; calls: __syncthreads, expf, min.
- `basalt::kernels::gdn_conv_kernel` (L98, 15L): `ggml_ssm_conv`: out[c] = sum_i inp[i][c] * kW[c*d_conv + i], inp = [conv_state / x], and the state slides; in: float* __restrict__ cs, const float* __restrict__ x, const float* __restrict__ kW, float* __restrict__ out,...; out: void; effects: alloc.
- `basalt::kernels::gdn_l2_kernel` (L119, 13L): `build_gdn_l2_norm`, one warp per row: x / sqrt(sum(x^2) + eps) over the last axis; in: float* __restrict__ x, int cols, float eps; out: void; effects: sync/wait; calls: __shfl_down_sync, __syncthreads, sqrt.
- `basalt::kernels::gdn_out_norm_kernel` (L134, 17L): y = rms_norm(o, eps) * ssm_norm * sigmoid(z), one warp per head, norm over that head's S values; in: const float* __restrict__ o, const float* __restrict__ z, const float* __restrict__ ssm_norm, float* __rest...; out: void; effects: sync/wait; calls: __shfl_down_sync, __syncthreads, sigmoid_f, sqrt.
- `basalt::kernels::gdn_step` (L154, 20L): gdn step; in: float* state, const float* q, const float* k, const float* v, const float* gate, const float* beta, float* ...; out: void; effects: launch,sync/wait,exit/abort,log,stream; calls: basalt::log::error, cudaDeviceSynchronize, cudaGetErrorString, gdn_step_kernel.
- `basalt::kernels::gdn_conv_step` (L175, 14L): gdn conv step; in: float* conv_state, const float* x, const float* kW, float* out, int64_t channels, int64_t d_conv, void* stream; out: void; effects: launch,sync/wait,exit/abort,log,stream; calls: basalt::log::error, cudaDeviceSynchronize, cudaGetErrorString, gdn_conv_kernel.
- `basalt::kernels::gdn_l2_norm` (L190, 15L): gdn l2 norm; in: float* x, int64_t rows, int64_t cols, float eps, void* stream; out: void; effects: launch,sync/wait,exit/abort,log,stream; calls: basalt::log::error, cudaDeviceSynchronize, cudaGetErrorString, gdn_l2_kernel.
- `basalt::kernels::gdn_out_norm` (L206, 12L): gdn out norm; in: const float* o, const float* z, const float* ssm_norm, float* y, int64_t h_v, int64_t S, float eps, void* s...; out: void; effects: launch,sync/wait,exit/abort,log,stream; calls: basalt::log::error, cudaDeviceSynchronize, cudaGetErrorString, gdn_out_norm_kernel.

### `src/models/qwen4exp/kernels/gdn_dec_hip.cu` (7 functions, 329 lines)

Issues: F28 (wave32).

- `basalt::kernels::dec_gdn_rec_hip_supported` (L15, 1L): dec gdn rec hip supported; in: const DecRecArgs&, int; out: bool; effects: pure/local.
- `basalt::kernels::dec_gdn_rec_hip` (L16, 1L): dec gdn rec hip; in: const DecRecArgs&, int, void*; out: void; effects: pure/local.
- `basalt::kernels::conv_silu_seq` (L28, 8L): conv silu seq; in: const float (&h)[3], const float (&w)[4], const float (&x)[MAXT], int t; out: float; effects: pure/local; calls: __expf.
- `basalt::kernels::rec_fused_hip_kernel` (L51, 243L): rec fused hip kernel; in: 512, 1) void rec_fused_hip_kernel(DecRecArgs a, int T; out: __launch_bounds__(512, 1) void; effects: sync/wait; calls: __builtin_nontemporal_load, __builtin_nontemporal_store, __expf, __shfl_xor_sync.
- `basalt::kernels::launch_nj` (L295, 12L): launch nj; in: const DecRecArgs& a, int T, hipStream_t st; out: void; effects: launch; calls: block, grid, rec_fused_hip_kernel.
- `basalt::kernels::dec_gdn_rec_hip_supported` (L310, 9L): dec gdn rec hip supported; in: const DecRecArgs& a, int n_tok; out: bool; effects: pure/local.
- `basalt::kernels::dec_gdn_rec_hip` (L320, 6L): dec gdn rec hip; in: const DecRecArgs& a, int n_tok, void* stream; out: void; effects: pure/local; calls: launch_nj, static_cast.

### `src/models/qwen4exp/kernels/gr.cu` (3 functions, 148 lines)

- `basalt::kernels::gr_workspace_init` (L31, 35L): gr workspace init; in: const GrShapes& s, void* base, GrWorkspace& out; out: size_t; effects: pure/local.
- `basalt::kernels::gr_read` (L67, 67L): gr read; in: const float* R, const float* w_norm, const uint16_t* w_down, const uint16_t* w_up, const uint16_t* w_inject...; out: void; effects: sync/wait,throw,exit/abort,log,file-io; calls: basalt::log::error, bf16_gemv_fp32_mmvf, const_cast, cudaDeviceSynchronize.
- `basalt::kernels::gr_write` (L135, 12L): gr write; in: const float* R, const float* block_out, const float* inject, const GrShapes& s, float* R_out, void* stream; out: void; effects: sync/wait,exit/abort,log; calls: basalt::log::error, cudaDeviceSynchronize, cudaGetErrorString, native_gr_post.

### `src/models/qwen4exp/kernels/hc8_gr.cu` (13 functions, 394 lines)

- Trivial group: `basalt::kernels::hc8_gr_read_multi` (L29), `s8` (L66), `f16f` (L67), `pend_w` (L70): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `warp_reduce_scatter` (L77, 19L): A warp's P values summed over its 32 lanes as a reduce-scatter: lane l ends with the total of value index (l >> (5 - log2 P)); in: float (&v)[P], int lane; out: float; effects: pure/local; calls: __shfl_xor_sync.
- Trivial group: `pow2_at_least` (L96), `log2_of` (L97): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `hc8_down` (L104, 100L): A cluster of MAX_HC CTAs takes DOWN_ROWS rows of [q_down; q_inject]: CTA c the columns of stream c (its dot products, unscaled, and the stream's sum of squares), then CTA; in: const Hc8Gr& p, int c, int grp; out: void; effects: sync/wait; calls: __syncthreads, cg::this_cluster, expf, f16f.
- `__cluster_dims__` (L204, 4L):   cluster dims  ; in: MAX_HC, 1, 1; out: void; effects: pure/local; calls: hc8_down.
- Trivial group: `pick4` (L213): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `hc8_up` (L216, 102L): hc8 up; in: const Hc8Gr& p, int blk; out: void; effects: sync/wait; calls: __shfl_sync, __syncthreads, expf, f16f.
- Trivial group: `hc8_up_kernel` (L318): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `hc8_gr_read_multi` (L323, 69L): hc8 gr read multi; in: const FusedGrArgs* a, int n_tok, int64_t n_embd, int64_t hc, void* stream; out: bool; effects: launch,exit/abort,log,file-io,stream; calls: basalt::log::error, cudaGetErrorString, cudaGetLastError, dim3.

### `src/models/qwen4exp/kernels/hc_fp8_mix.cu` (55 functions, 2848 lines)

Issues: F16 (dev>=64 alias), F25 (abort), F26, F28.

- `basalt::kernels::ensure_hip_scratch` (L72, 26L): ensure hip scratch; in: void; out: HipScratch; effects: alloc,exit/abort,log; calls: basalt::log::error, cudaGetDevice, cudaMalloc, hipGetDeviceProperties.
- `basalt::kernels::hip_bf16_to_f32` (L99, 3L): hip bf16 to f32; in: std::uint16_t b; out: float; effects: pure/local; calls: __uint_as_float.
- `basalt::kernels::hip_f32_to_bf16_rn` (L103, 5L): hip f32 to bf16 rn; in: float f; out: std::uint16_t; effects: pure/local; calls: __float_as_uint.
- `basalt::kernels::hip_e4m3_to_f32` (L109, 10L): hip e4m3 to f32; in: std::uint8_t c; out: float; effects: pure/local; calls: __uint_as_float.
- `basalt::kernels::hip_e4m3x4_to_f32` (L122, 5L): hip e4m3x4 to f32; in: std::uint32_t p, float& f0, float& f1, float& f2, float& f3; out: void; effects: pure/local; calls: __builtin_amdgcn_cvt_pk_f32_fp8.
- `basalt::kernels::hip_e4m3_to_f32_alu` (L129, 7L): hip e4m3 to f32 alu; in: std::uint8_t c; out: float; effects: pure/local; calls: __float_as_uint, __uint_as_float.
- `basalt::kernels::hip_e4m3_to_f16_bits` (L136, 9L): hip e4m3 to f16 bits; in: std::uint8_t c; out: std::uint16_t; effects: pure/local; calls: __clz.
- `basalt::kernels::hip_sigmoid` (L147, 3L): hip sigmoid; in: float x; out: float; effects: pure/local; calls: expf.
- `basalt::kernels::hip_warp32_sum` (L151, 5L): hip warp32 sum; in: float v; out: float; effects: pure/local; calls: __shfl_xor_sync.
- `basalt::kernels::hip_hc_combine_norm_kernel` (L172, 83L): hip hc combine norm kernel; in: 256) hip_hc_combine_norm_kernel(HipInputs in, std::uint16_t* __restrict__ xn_out; out: void __launch_bounds__(256); effects: sync/wait; calls: __shfl_xor_sync, __syncthreads, fmaf, hip_f32_to_bf16_rn.
- `basalt::kernels::hip_hc_down_inject_fast_kernel` (L256, 163L): hip hc down inject fast kernel; in: 256, 4) __global__ void __launch_bounds__(256) hip_hc_down_inject_fast_kernel(const std::uint16_t* __restri...; out: void __launch_bounds__(256, 4) __global_; effects: sync/wait; calls: __builtin_nontemporal_load, __syncthreads, ext_vector_type, fmaf.
- `basalt::kernels::hip_hc_combine_down_inject_t1_kernel` (L428, 326L): Fused T == 1 combine_norm + down_inject + up_mix (+ optional q8_1) persistent kernel for gfx11; in: 256) hip_hc_combine_down_inject_t1_kernel(HipInputs in, std::uint16_t* __restrict__ xn, const std::uint8_t*...; out: void __launch_bounds__(256); effects: sync/wait; calls: __builtin_nontemporal_load, __fmul_rn, __hip_atomic_fetch_add, __hip_atomic_load.
- `basalt::kernels::hip_hc_up_mix_t1_q8_kernel` (L755, 101L): hip hc up mix t1 q8 kernel; in: 128) hip_hc_up_mix_t1_q8_kernel(const std::uint16_t* __restrict__ xn, const float* __restrict__ lo, const s...; out: void __launch_bounds__(128); effects: sync/wait; calls: __builtin_nontemporal_load, __fmul_rn, __shfl_xor_sync, __syncthreads.
- `basalt::kernels::hip_hc_up_mix_fast_kernel` (L857, 305L): hip hc up mix fast kernel; in: 128) hip_hc_up_mix_fast_kernel(const std::uint16_t* __restrict__ xn, const float* __restrict__ lo, const st...; out: void __launch_bounds__(128); effects: sync/wait; calls: __builtin_nontemporal_load, __fmul_rn, __hip_atomic_fetch_add, __hip_atomic_store.
- `basalt::kernels::hip_f32x2_to_bf16x2_exact` (L1164, 3L): hip f32x2 to bf16x2 exact; in: float f0, float f1; out: std::uint32_t; effects: pure/local; calls: __float_as_uint.
- `basalt::kernels::hip_hc_down_inject_wmma_gfx12_kernel` (L1169, 118L): hip hc down inject wmma gfx12 kernel; in: 256, 4) hip_hc_down_inject_wmma_gfx12_kernel(const std::uint16_t* __restrict__ xn, const std::uint8_t* __re...; out: void __launch_bounds__(256, 4); effects: copy,sync/wait; calls: __builtin_amdgcn_cvt_pk_f32_fp8, __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12, __builtin_memcpy, __builtin_nontemporal_load.
- `basalt::kernels::hip_hc_up_mix_wmma_gfx12_kernel` (L1288, 95L): hip hc up mix wmma gfx12 kernel; in: 256, 4) hip_hc_up_mix_wmma_gfx12_kernel(const std::uint16_t* __restrict__ xn, const float* __restrict__ lo_...; out: void __launch_bounds__(256, 4); effects: copy,sync/wait; calls: __builtin_amdgcn_cvt_pk_f32_fp8, __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12, __builtin_memcpy, __builtin_nontemporal_load.
- `basalt::kernels::hip_hc_down_inject_wmma_gfx11_kernel` (L1384, 136L): hip hc down inject wmma gfx11 kernel; in: 256) hip_hc_down_inject_wmma_gfx11_kernel(const std::uint16_t* __restrict__ xn, const std::uint8_t* __restr...; out: void __launch_bounds__(256); effects: copy,sync/wait; calls: __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32, __builtin_memcpy, __float_as_uint, __syncthreads.
- `basalt::kernels::hip_hc_up_mix_wmma_gfx11_kernel` (L1521, 109L): hip hc up mix wmma gfx11 kernel; in: 256) hip_hc_up_mix_wmma_gfx11_kernel(const std::uint16_t* __restrict__ xn, const float* __restrict__ lo_par...; out: void __launch_bounds__(256); effects: copy,sync/wait; calls: __builtin_amdgcn_wmma_f32_16x16x16_f16_w32, __builtin_memcpy, __float2half_rn, __half_as_ushort.
- `basalt::kernels::launch_hip_down_up` (L1631, 27L): launch hip down up; in: const HipScratch& sc, const HipFp8Copy& down, const HipFp8Copy& up, const HcFusedArgs& a, int n_tiles, cuda...; out: void; effects: launch,stream; calls: constexpr, dim3, hip_hc_up_mix_t1_q8_kernel, reinterpret_cast.
- `basalt::kernels::hc_fp8_mix_register` (L1661, 5L): hc fp8 mix register; in: const void* w, const std::uint8_t* codes, const std::uint16_t* scales; out: void; effects: pure/local; calls: ensure_hip_scratch, lock.
- `basalt::kernels::hc_fp8_mix_has` (L1667, 4L): hc fp8 mix has; in: const void* w; out: bool; effects: pure/local; calls: count, lock.
- `basalt::kernels::hc_fp8_mix_read` (L1672, 75L): hc fp8 mix read; in: const HcFusedArgs& a, void* stream_; out: bool; effects: launch,exit/abort,log,stream; calls: basalt::log::error, cudaGetDevice, cudaGetDeviceProperties, cudaGetLastError.
- Trivial group: `basalt::kernels::gate_of` (L1797): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::block8` (L1800, 27L): Eight consecutive block-output values of token t at feature d; in: const Inputs& o, int t, int d, float (&b)[8]; out: void; effects: pure/local; calls: constexpr, fmaf, load_vec.
- `basalt::kernels::parts2` (L1831, 26L): parts2; in: const Inputs& o, int t, int d; out: float2; effects: pure/local; calls: fmaf, load_vec.
- `basalt::kernels::combine8` (L1860, 25L): combine_pack: eight values of residual row `row` (token t, stream row % 4) at feature d, updated; `dest` takes them (null: none); in: const Inputs& o, int t, std::int64_t row, int d, float (&v)[8], float& sum, float* dest, const float* forme...; out: void; effects: pure/local; calls: block8, constexpr, fmaf, gate_of.
- `basalt::kernels::normalize8` (L1887, 9L): normalize_pair over FP32 values and the FP32 gain (1 + w): the normalized BF16 words; in: const float (&v)[8], const float* gain, float inverse; out: Bf16x8Pack; effects: pure/local; calls: __floats2bfloat162_rn, load_vec.
- `basalt::kernels::at` (L1908, 5L): at; in: int row, int token; out: templ; effects: pure/local.
- `basalt::kernels::store` (L1914, 32L): store; in: UpOutput o, const float* shared, int first, int token0; out: void; effects: pure/local; calls: __bfloat1622float2, __fmul_rn, at, load_vec.
- `basalt::kernels::at` (L1959, 5L): at; in: int r, int t; out: templ; effects: pure/local.
- `basalt::kernels::finish` (L1965, 45L): finish; in: UpOutput o, unsigned char* storage, A& values, int first, int token0, LoadGateInput load; out: void; effects: sync/wait; calls: __syncthreads, at, load, make_float2.
- `basalt::kernels::finish_tile` (L2011, 31L): finish tile; in: UpOutput o, unsigned char* storage, A& values, int first, int token0, int, int; out: void; effects: sync/wait; calls: __bfloat1622float2, __syncthreads, at, constexpr.
- `basalt::kernels::combine_stream_encode` (L2054, 70L): combine stream encode; in: 256) void combine_stream_encode(Inputs o, const Bf* weight, std::uint8_t* codes, float* controls, Bf* norma...; out: __launch_bounds__(256) void; effects: sync/wait; calls: __bfloat1622float2, __nv_cvt_float2_to_fp8x2, __syncthreads, block_reduce_sum.
- `basalt::kernels::down_small` (L2134, 78L): Every CTA owns one fixed row/K partition and publishes raw FP32 partials; in: SmallDownSchedule<Sg, Columns>::kThreads, 1) void down_small( const __grid_constant__ Fp8TmaDescriptors map...; out: __launch_bounds__(SmallDownSchedule<Sg, ; effects: sync/wait; calls: __syncthreads, __syncwarp, cta_fence_reads_before_refill, cta_mbarrier_arrive.
- `basalt::kernels::down_control_elements` (L2213, 4L): down control elements; in: int columns, bool injection; out: int; effects: pure/local.
- `basalt::kernels::finish_small_down` (L2219, 30L): The compact TMA route puts every rank row of a token/partition together; in: Sg::kUpGroup) void finish_small_down(const float* partial, const Bf* weights, const float* control, std::ui...; out: __launch_bounds__(Sg::kUpGroup) void; effects: pure/local; calls: __bfloat162float, __nv_cvt_float_to_fp8, block_max_broadcast, constexpr.
- `basalt::kernels::grouped_up_kernel` (L2265, 139L): Scales and normalized values enter shared memory with the first K group; in: 128, 2) void grouped_up_kernel(const std::uint8_t* input, const float* input_scales, const std::uint8_t* we...; out: __launch_bounds__(128, 2) void; effects: sync/wait; calls: A8UpEpilogue, __bfloat1622float2, __nv_cvt_float_to_fp8, __syncthreads.
- Trivial group: `basalt::kernels::stream_down_shared_bytes` (L2419): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::combine_stream_down` (L2426, 142L): One CTA owns eight rank rows and every K segment; in: 1024, 1) void combine_stream_down(Inputs o, const std::uint8_t* down_codes, const Bf* down_scales, const Bf...; out: __launch_bounds__(1024, 1) void; effects: sync/wait; calls: __bfloat1622float2, __bfloat162float, __nv_cvt_float2_to_fp8x2, __syncthreads.
- `basalt::kernels::scratch_base` (L2596, 12L): the current device's scratch, allocated with its first copy (the reads may run inside a graph capture); in: bool allocate; out: char*; effects: alloc,exit/abort,log; calls: basalt::log::error, cudaGetDevice, cudaMalloc, lock.
- `basalt::kernels::scratch_at` (L2609, 10L): scratch at; in: int slot; out: Scratch; effects: pure/local; calls: reinterpret_cast, scratch_base.
- `basalt::kernels::scratch` (L2620, 5L): scratch; in: void; out: Scratch; effects: pure/local; calls: scratch_at.
- Trivial group: `basalt::kernels::stream_stages` (L2651): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::launch_stream_down` (L2653, 26L): launch stream down; in: const Read& r, Mode mode, Scratch s, cudaStream_t stream; out: void; effects: launch,stream; calls: FP8_TMA_CUDA_CHECK, cudaGetLastError, dim3, launch_pdl.
- `basalt::kernels::launch_stream_up` (L2681, 21L): a programmatic dependent of the down kernel, or (`plain`) a plain launch; in: const Read& r, Mode mode, Scratch s, cudaStream_t stream, bool plain; out: void; effects: launch,stream; calls: FP8_TMA_CUDA_CHECK, cudaGetLastError, dim3, grid.
- `basalt::kernels::launch_stream` (L2703, 4L): launch stream; in: const Read& r, Mode mode, Scratch s, cudaStream_t stream; out: void; effects: stream; calls: launch_stream_down, launch_stream_up.
- `basalt::kernels::launch_encoded_segments` (L2710, 21L): `dependent`: down_small starts during the combine (its weight tiles load while the combine runs); otherwise it is a plain launch after it; in: const Read& r, Scratch s, cudaStream_t stream, bool dependent; out: void; effects: launch,stream; calls: FP8_TMA_CUDA_CHECK, cudaGetLastError, dim3, div_up.
- `basalt::kernels::launch_encoded` (L2732, 32L): launch encoded; in: const Read& r, Mode mode, Scratch s, cudaStream_t stream, bool dependent_down; out: void; effects: launch,stream; calls: FP8_TMA_CUDA_CHECK, cudaGetLastError, dim3, div_up.
- `basalt::kernels::prepare_read` (L2766, 21L): The read's copies and inputs (false: w_down or w_up has no copy); an invalid read aborts; in: const HcFusedArgs& a, Read& r, Mode& mode; out: bool; effects: exit/abort,log; calls: basalt::log::error, end, find, lock.
- `basalt::kernels::hc_fp8_mix_register` (L2790, 5L): hc fp8 mix register; in: const void* w, const std::uint8_t* codes, const std::uint16_t* scales; out: void; effects: pure/local; calls: lock, scratch_base.
- `basalt::kernels::hc_fp8_mix_has` (L2796, 4L): hc fp8 mix has; in: const void* w; out: bool; effects: pure/local; calls: count, lock.
- `basalt::kernels::hc_fp8_mix_read` (L2801, 14L): hc fp8 mix read; in: const HcFusedArgs& a, void* stream_; out: bool; effects: stream; calls: FP8_TMA_CUDA_CHECK, cudaGetLastError, launch_encoded, launch_stream.
- `basalt::kernels::hc_fp8_mix_internal::read_on` (L2818, 13L): read on; in: const HcFusedArgs& a, Route route, void* stream_; out: bool; effects: file-io,stream; calls: FP8_TMA_CUDA_CHECK, cudaGetLastError, launch_encoded, launch_stream.
- `basalt::kernels::hc_fp8_mix_internal::stream_kernel` (L2832, 12L): stream kernel; in: const HcFusedArgs& a, bool up, void* stream_; out: bool; effects: stream; calls: launch_stream_down, launch_stream_up, prepare_read, scratch_at.

### `src/models/qwen4exp/kernels/hc_fused.cu` (131 functions, 2807 lines)

- `basalt::kernels::hc8_quant_kernel` (L43, 27L): hc8 quant kernel; in: const uint16_t* w, int64_t groups, int gpr, int srow, int8_t* q, uint16_t* sc, double* err; out: void; effects: sync/wait; calls: __float2half_rn, __half2float, __half_as_ushort, __shfl_xor_sync.
- `basalt::kernels::hc8_alloc` (L81, 23L): hc8 alloc; in: void** out, size_t bytes; out: cudaError_t; effects: alloc; calls: cudaGetDevice, cudaMalloc.
- `basalt::kernels::hc8_make` (L105, 18L): hc8 make; in: const uint16_t* w, int rows, int cols, Hc8Copy& c; out: bool; effects: launch,memset,sync/wait,log; calls: basalt::log::error, cudaDeviceSynchronize, cudaGetLastError, cudaMemset.
- `basalt::kernels::hc8_dequant_bf16_kernel` (L124, 16L): hc8 dequant bf16 kernel; in: const int8_t* q, const uint16_t* s, int cols, int srow, int64_t row0, int64_t n, uint16_t* out; out: void; effects: pure/local; calls: __bfloat16_as_ushort, __float2bfloat16_rn, __half2float, __ushort_as_half.
- Trivial group: `basalt::kernels::hc8_enabled` (L144), `basalt::kernels::hc8_only` (L145): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::hc8_prepare` (L146, 16L): hc8 prepare; in: const uint16_t* w, int rows, int cols; out: void; effects: pure/local; calls: count, cudaGetDevice, cudaGetLastError, cudaPointerGetAttributes.
- `basalt::kernels::hc8_adopt` (L162, 10L): hc8 adopt; in: const uint16_t* w, int rows, int cols; out: const void*; effects: pure/local; calls: hc8_make, lk.
- `basalt::kernels::hc8_register` (L172, 26L): hc8 register; in: const uint16_t* w, int rows, int cols, int8_t** q, uint16_t** s; out: const void*; effects: log; calls: basalt::log::error, count, cudaGetLastError, hc8_alloc.
- `basalt::kernels::hc8_lookup` (L198, 9L): hc8 lookup; in: const void* w, const int8_t** q, const uint16_t** s, size_t* bytes; out: bool; effects: pure/local; calls: end, find, lk.
- `basalt::kernels::hc8_view` (L207, 8L): hc8 view; in: const void* w, Hc8View& v; out: bool; effects: pure/local; calls: end, find, lk.
- `basalt::kernels::hc8_dequant_bf16` (L215, 6L): hc8 dequant bf16; in: const Hc8View& v, int64_t row0, int64_t n, uint16_t* out, void* stream; out: void; effects: launch,stream; calls: hc8_dequant_bf16_kernel.
- `basalt::kernels::hc8_bytes` (L221, 4L): hc8 bytes; in: void; out: size_t; effects: pure/local; calls: lk.
- Trivial group: `basalt::kernels::hc_fused_supported_a3b` (L228), `basalt::kernels::hc_fused_set_debug_a3b` (L229): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::hc_fused_read_a3b` (L230, 4L): hc fused read a3b; in: const HcFusedArgs&, void*; out: void; effects: exit/abort,log,file-io; calls: basalt::log::error, std::exit.
- Trivial group: `basalt::kernels::hc_fused_supported` (L238), `basalt::kernels::hc_fused_q8_rows_ok` (L239), `basalt::kernels::hc_fused_pub_arrivals` (L240), `basalt::kernels::hc_fused_init` (L241), `basalt::kernels::hc_fused_set_debug` (L242): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::hc_fused_read` (L243, 11L): hc fused read; in: const HcFusedArgs& a, void* stream; out: void; effects: exit/abort,log; calls: basalt::log::error, hc_fp8_mix_has, hc_fp8_mix_read, std::exit.
- Trivial group: `basalt::kernels::hc_test_hold_sms` (L254): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::hc_q8_1_store` (L309, 11L): hc q8 1 store; in: float xi, HcQ81* __restrict__ y, int ib, int lane; out: void; effects: pure/local; calls: __shfl_xor_sync, fabsf, fmaxf, q8_1_ds.
- Trivial group: `basalt::kernels::hc_q8_inv` (L323): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::hc_q8_code` (L324, 4L): hc q8 code; in: float xi, float inv; out: int8_t; effects: pure/local; calls: roundf.
- `basalt::kernels::hc_q8_1_store_i8` (L328, 8L): hc q8 1 store i8; in: float xi, HcQ81* __restrict__ y, int ib, int lane; out: void; effects: pure/local; calls: __shfl_xor_sync, fabsf, fmaxf, hc_q8_code.
- `basalt::kernels::div_approx_ftz` (L338, 5L): native_quantize_q8_1's arithmetic (its file is built with --use_fast_math: approximate flush-to-zero divisions); in: float a, float b; out: float; effects: pure/local; calls: asm.
- `basalt::kernels::hc_q8_1_store_native` (L343, 16L): hc q8 1 store native; in: float xi, HcQ81* __restrict__ y, int ib, int lane; out: void; effects: pure/local; calls: __shfl_xor_sync, div_approx_ftz, fabsf, fmaxf.
- Trivial group: `basalt::kernels::up_q8_inline` (L362): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::hc_up_q8` (L375, 24L): The up slice's mixed columns are written: count them per q8_1 block, and the slice that completes a block writes its q8_1 rows (on the stored values: the same bits as nat; in: const HcFusedArgs& a, int c0, int nc, int tid, unsigned* __restrict__ cnt; out: void; effects: sync/wait; calls: __ldcg, __syncthreads, __threadfence, atomicAdd.
- Trivial group: `basalt::kernels::smem_u32` (L444): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::mbar_init` (L445, 4L): mbar init; in: uint64_t* bar, unsigned count; out: void; effects: pure/local; calls: smem_u32, volatile.
- `basalt::kernels::mbar_expect_tx` (L449, 3L): mbar expect tx; in: uint64_t* bar, unsigned bytes; out: void; effects: pure/local; calls: smem_u32, volatile.
- `basalt::kernels::mbar_wait` (L452, 7L): mbar wait; in: uint64_t* bar, unsigned ph; out: void; effects: pure/local; calls: smem_u32, volatile.
- `basalt::kernels::mbar_arrive` (L459, 3L): mbar arrive; in: uint64_t* bar; out: void; effects: pure/local; calls: smem_u32, volatile.
- `basalt::kernels::bulk_g2s` (L462, 4L): bulk g2s; in: void* dst, const void* src, unsigned bytes, uint64_t* bar; out: void; effects: pure/local; calls: smem_u32, volatile.
- `basalt::kernels::tma_2d` (L467, 5L): A 2D tensor copy (box of the map) at element coordinates (x, y) into shared memory, completing on bar; in: void* dst, const CUtensorMap* map, int x, int y, uint64_t* bar; out: void; effects: pure/local; calls: reinterpret_cast, smem_u32, volatile.
- `basalt::kernels::tma_3d` (L472, 5L): tma 3d; in: void* dst, const CUtensorMap* map, int x, int y, int z, uint64_t* bar; out: void; effects: pure/local; calls: reinterpret_cast, smem_u32, volatile.
- `basalt::kernels::tma_4d` (L477, 5L): tma 4d; in: void* dst, const CUtensorMap* map, int x, int y, int z, int w, uint64_t* bar; out: void; effects: pure/local; calls: reinterpret_cast, smem_u32, volatile.
- `basalt::kernels::prefetch_l2` (L482, 7L): prefetch l2; in: const void* p, size_t bytes; out: void; effects: pure/local; calls: volatile.
- `basalt::kernels::stamp` (L490, 10L): DBG: the bench's phase times (a separate instantiation of the kernel); otherwise no code at all; in: unsigned long long* dbg, int b, int i, int tid; out: void; effects: pure/local; calls: constexpr, volatile.
- `basalt::kernels::ld_acquire` (L500, 5L): ld acquire; in: const unsigned* p; out: unsigned; effects: pure/local; calls: volatile.
- `basalt::kernels::ld_tagged_raw` (L506, 5L): A value carried with the read's tag in one 64-bit access: a reader that sees the tag sees the value; in: const unsigned long long* p; out: unsigned long long; effects: pure/local; calls: volatile.
- `basalt::kernels::st_tagged` (L511, 4L): st tagged; in: unsigned long long* p, float v, unsigned tag; out: void; effects: pure/local; calls: __float_as_uint, volatile.
- `basalt::kernels::tagged_settle` (L516, 13L): Reads again, all together, every value of w whose tag is not `tag` (addr(i): its address), until none is missing; in: unsigned long long (&w)[M], unsigned tag, const F& addr; out: void; effects: pure/local; calls: addr, ld_tagged_raw.
- `basalt::kernels::cta_signal` (L530, 4L): every thread's writes so far (ordered before the increment by the barrier), then one release increment; in: unsigned* ctr, int tid; out: void; effects: sync/wait; calls: __syncthreads, volatile.
- `basalt::kernels::cta_wait` (L535, 7L): fence false: the acquire load and the barrier order the CTA's later accesses (no full fence); in: const unsigned* ctr, unsigned target, int tid, bool fence = true; out: void; effects: sync/wait; calls: __syncthreads, __threadfence, ld_acquire.
- `basalt::kernels::fma_ftz` (L544, 5L): the flush-to-zero single-precision operations of a fast-math build; in: float a, float b, float c; out: float; effects: pure/local; calls: asm.
- `basalt::kernels::add_ftz` (L549, 5L): add ftz; in: float a, float b; out: float; effects: pure/local; calls: asm.
- `basalt::kernels::sub_ftz` (L554, 5L): sub ftz; in: float a, float b; out: float; effects: pure/local; calls: asm.
- `basalt::kernels::mul_ftz` (L559, 5L): mul ftz; in: float a, float b; out: float; effects: pure/local; calls: asm.
- `basalt::kernels::max_ftz` (L564, 5L): max ftz; in: float a, float b; out: float; effects: pure/local; calls: asm.
- `basalt::kernels::ex2_ftz` (L569, 5L): ex2 ftz; in: float a; out: float; effects: pure/local; calls: asm.
- `basalt::kernels::rcp_ftz` (L574, 5L): rcp ftz; in: float a; out: float; effects: pure/local; calls: asm.
- Trivial group: `basalt::kernels::expf_fast` (L579): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::warp_sum_ftz` (L580, 5L): warp sum ftz; in: float v; out: float; effects: pure/local; calls: __shfl_xor_sync, add_ftz.
- `basalt::kernels::warp_max_ftz` (L585, 5L): warp max ftz; in: float v; out: float; effects: pure/local; calls: __shfl_xor_sync, max_ftz.
- `basalt::kernels::warp_sum` (L592, 5L): warp sum; in: float v; out: float; effects: pure/local; calls: __shfl_xor_sync.
- `basalt::kernels::warp_sum16` (L601, 12L): The 32-lane xor tree of `warp_sum`, for 16 values at once: four halving steps (offsets 16, 8, 4, 2) each send half of the values to the partner lane and add the other hal; in: float (&v)[16], int lane; out: float; effects: pure/local; calls: __shfl_xor_sync.
- Trivial group: `basalt::kernels::sigmoidf_` (L614), `basalt::kernels::cb_mul` (L616), `basalt::kernels::cb_fma` (L617), `basalt::kernels::cb_add` (L618): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::bo_at` (L621, 10L): token k's previous write at element e (of n_embd): bo_prev, or the routed experts' combine formed here (CB: a one-token read, the only one the combine is left to; a wider; in: const HcFusedArgs& a, int k, int e; out: float; effects: pure/local; calls: cb_add, cb_fma, cb_mul.
- `basalt::kernels::bo_at4` (L631, 19L): bo at4; in: const HcFusedArgs& a, int k, int e; out: float4; effects: pure/local; calls: cb_add, cb_fma, cb_mul, make_float4.
- Trivial group: `basalt::kernels::h2f` (L652): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::i8x4_f` (L654, 7L): four int8 as floats, exactly: q + 128 as the low byte of 2^23 + (q + 128), less 2^23 + 128; in: uint32_t q; out: float4; effects: pure/local; calls: __byte_perm, __uint_as_float, make_float4.
- `basalt::kernels::i8x2_h2` (L662, 6L): bytes 0, 1 (HI: 2, 3) of four int8 as an f16 pair, exactly: 1024 + (q + 128), less 1152; in: uint32_t q; out: uint32_t; effects: pure/local; calls: __byte_perm, __halves2half2, __hsub2, __ushort_as_half.
- `basalt::kernels::dot8ff` (L668, 12L): dot8ff; in: const float4 w0, const float4 w1, const float4 x0, const float4 x1; out: float; effects: pure/local; calls: fmaf.
- `basalt::kernels::cn_rows` (L692, 8L): cn rows; in: const HcFusedArgs& a, int d; out: CnRows; effects: pure/local.
- `basalt::kernels::cn_issue` (L704, 22L): Warp w's rows [4 w, 4 w + 4) (weights and scales of the half-stream) by two tensor copies into shared memory on bars[w], its scales at CN_SWT per warp; warps past the row; in: const HcFusedArgs& a, int d, int tid, char* smem, uint64_t* bars, const CUtensorMap* tm, float* dw = nullptr; out: bool; effects: pure/local; calls: __ldg, cn_rows, mbar_arrive, mbar_expect_tx.
- `basalt::kernels::cn_dot` (L817, 43L): cn dot; in: const CnRows& w, int tid, const char* smem, uint64_t* bars, unsigned ph, float* cnp; out: void; effects: pure/local; calls: dot8ff, fmaf, h2f, i8x4_f.
- `basalt::kernels::cn_dot_i8` (L865, 39L): cn_dot in the int8-row form: warp w's rows 4 w ; in: const HcFusedArgs& a, const CnRows& w, int tid, const char* smem, uint64_t* bars, unsigned ph, float* cnp, ...; out: void; effects: pure/local; calls: __dp4a, __fadd_rn, __fmul_rn, __ldg.
- `basalt::kernels::cn_lo` (L907, 50L): An up item's lo (into lo_s, row stride ls) and rs (into rs_s) from the down items' sums, read once every down item has stored them (the read's down count); `out`: also th; in: const HcFusedArgs& a, const float* cnp, const float* cns, int tid, float* lo_s, int ls, float* rs_s, bool o...; out: void; effects: sync/wait; calls: __expf, __ldcg, __syncthreads, fmaf.
- `basalt::kernels::up_slice` (L964, 4L): up slice; in: int u, int nu; out: UpSlice; effects: pure/local.
- Trivial group: `basalt::kernels::up_w8_bytes` (L984): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::up_smem` (L985, 9L): up smem; in: char* smem, int nc, int T; out: UpSmem; effects: pure/local; calls: reinterpret_cast, up_w8_bytes.
- `basalt::kernels::hc_up_tma` (L1003, 5L): Thread 0: the slice's 8-bit rows (32 slots per stream from column c0; slots past the slice hold other columns or zeros) and their scales in up_smem's chunk layout, comple; in: UpSlice sl, char* smem, uint16_t* sc, const CUtensorMap* tm, uint64_t* bar, bool i8; out: void; effects: pure/local; calls: mbar_expect_tx, tma_3d, tma_4d.
- `basalt::kernels::hc_up_pre` (L1010, 13L): Before the down items are done: R' for the slice and R' * w_norm; in: const HcFusedArgs& a, UpSlice sl, int tid, char* smem; out: void; effects: pure/local; calls: bo_at, fmaf, sigmoidf_, up_smem.
- `basalt::kernels::hc_up_rout` (L1025, 9L): R' of the slice to the read's R; in: const HcFusedArgs& a, UpSlice sl, int tid, char* smem; out: void; effects: pure/local; calls: up_smem.
- `basalt::kernels::mma_f16` (L1039, 5L): The 8-bit up rows on tensor cores: one ldmatrix.x4 of int8 rows covers a whole scale group (32 values) of the tile's 16 rows, thread (g, t4) holding bytes 4 t4..4 t4 + 3 ; in: float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1; out: void; effects: pure/local; calls: asm.
- `basalt::kernels::split_f16` (L1044, 7L): split f16; in: float a, float b, uint32_t& hi, uint32_t& lo; out: void; effects: pure/local; calls: __floats2half2_rn, __half22float2, reinterpret_cast.
- `basalt::kernels::hc_up_main_mma8` (L1053, 114L): The up rows on tensor cores: lo and rs come from the down items' sums (cn_lo; `out`: this item writes the read's lo, rs and inject), the slice from up_smem's chunk layout; in: const HcFusedArgs& a, UpSlice sl, int tid, char* smem, unsigned long long* dbg, int b, const float* cnp, co...; out: void; effects: sync/wait; calls: __fadd_rn, __fmul_rn, __ldg, __low2float.
- `basalt::kernels::warp_sum16_ftz` (L1169, 12L): warp_sum16 with the flush-to-zero adds of a fast-math build (mmvf_warp_sum); in: float (&v)[16], int lane; out: float; effects: pure/local; calls: __shfl_xor_sync, add_ftz.
- `basalt::kernels::hc_top10` (L1267, 101L): native_router.cu `route` for token k, on one warp, selecting by candidates instead of ten argmax passes; in: const float* logits, int32_t* ids, float* weights, int lane, uint32_t* cand, unsigned long long* dbg, int b...; out: void; effects: sync/wait; calls: __ballot_sync, __ffs, __float_as_uint, __ldcg.
- `basalt::kernels::hc_top10_item` (L1370, 6L): One copy of the top-10's code for the item and its dry run, so the dry run loads the code the item runs; in: const float* logits, int32_t* ids, float* weights, int lane, uint32_t* cand, unsigned long long* dbg, int b...; out: __noinline__ void; effects: pure/local; calls: hc_top10.
- `basalt::kernels::Items` (L1385, 7L): Items; in: int nb, int nu_, bool router; out: ?; effects: pure/local.
- `basalt::kernels::hc_fused_kernel` (L1398, 182L): I8: the int8-row form (HcFusedArgs::i8_down and i8_up), else the 8-bit copies: a kernel per form, so neither form's code takes registers from the other's; in: THREADS, 1) hc_fused_kernel(const __grid_constant__ HcLaunch L; out: void __launch_bounds__(THREADS, 1); effects: launch,sync/wait; calls: __ldcg, __ldg, __syncthreads, __threadfence.
- Trivial group: `basalt::kernels::hc_fused_q8_rows_ok` (L1601), `basalt::kernels::hc_fused_pub_arrivals` (L1603): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::hc_wide_x_kernel` (L1625, 27L): hc wide x kernel; in: THREADS, 1) hc_wide_x_kernel(const __grid_constant__ HcLaunch L, WideArgs W, int t0; out: void __launch_bounds__(THREADS, 1); effects: launch,sync/wait; calls: __syncthreads, cn_dot, cn_issue, cn_rows.
- `basalt::kernels::hc_wide_down_kernel` (L1656, 66L): rows [16 MT bx, +16 MT) of w_down over half-stream z for tokens [32 by, +32): the four warps are the four chains (warp w takes blocks kb = w, w + 4, ..: chain kb % 4, eac; in: 128) hc_wide_down_kernel(const int8_t* __restrict__ w8, WideArgs W, int T; out: void __launch_bounds__(128); effects: launch,sync/wait; calls: __fadd_rn, __fmul_rn, __ldg, __low2float.
- `basalt::kernels::hc_wide_lo_kernel` (L1723, 31L): token blockIdx.x: cn_lo's rs, lo and inject from the window's sums, and lo's q8_1 blocks (one row a thread: LR = THREADS); in: THREADS) hc_wide_lo_kernel(const __grid_constant__ HcLaunch L, WideArgs W; out: void __launch_bounds__(THREADS); effects: launch,sync/wait; calls: __expf, __syncthreads, fmaf, hc_q8_1_store_i8.
- `basalt::kernels::hc_wide_mix_kernel` (L1755, 19L): token blockIdx.x, columns [256 blockIdx.y, +256): the up epilogue's arithmetic on the logits in xn; in: THREADS) hc_wide_mix_kernel(const __grid_constant__ HcLaunch L; out: void __launch_bounds__(THREADS); effects: launch; calls: __fadd_rn, __fmul_rn, bo_at, fmaf.
- `basalt::kernels::hc_wide_upmix_kernel` (L1781, 87L): hc wide upmix kernel; in: 256) hc_wide_upmix_kernel(const __grid_constant__ HcLaunch L, WideArgs W, const int8_t* __restrict__ w8; out: void __launch_bounds__(256); effects: launch,sync/wait; calls: __fadd_rn, __fmul_rn, __ldg, __low2float.
- `basalt::kernels::hc_wide_x_hc8_kernel` (L1875, 25L): More tokens than a tile without int8-row copies: the same stage split over the whole window, matching cn_x, cn_dot, cn_lo, hc_up_main_mma8<..., false>, hc_router_rows and; in: THREADS, 1) hc_wide_x_hc8_kernel(const __grid_constant__ HcLaunch L, WideArgs W, int t0; out: void __launch_bounds__(THREADS, 1); effects: launch,sync/wait; calls: __syncthreads, cn_dot, cn_issue, cn_rows.
- `basalt::kernels::hc_wide_down_hc8_kernel` (L1907, 58L): hc wide down hc8 kernel; in: THREADS) hc_wide_down_hc8_kernel(const int8_t* __restrict__ q_down, const uint16_t* __restrict__ s_down, co...; out: void __launch_bounds__(THREADS); effects: launch,sync/wait; calls: __ldg, __syncthreads, dot8ff, fmaf.
- `basalt::kernels::hc_wide_lo_hc8_kernel` (L1967, 30L): token blockIdx.x: cn_lo's rs, lo and inject for any LR (256 or 320); in: THREADS) hc_wide_lo_hc8_kernel(const __grid_constant__ HcLaunch L, WideArgs W; out: void __launch_bounds__(THREADS); effects: launch,sync/wait; calls: __expf, __syncthreads, fmaf, pdl_launch_dependents.
- `basalt::kernels::hc_wide_upmix_hc8_kernel` (L2000, 105L): Up projection (8-bit copy w_up on f16 tensor cores via split_f16) fused with the mix epilogue: tokens [8 NT by, +8 NT) and columns [32 bx, +32); in: THREADS) hc_wide_upmix_hc8_kernel(const __grid_constant__ HcLaunch L; out: void __launch_bounds__(THREADS); effects: launch,sync/wait; calls: __fadd_rn, __fmul_rn, __ldg, __shfl_sync.
- `basalt::kernels::hc_wide_router_kernel` (L2108, 37L): Wide router rows + optional xq/xq_sh quantization: reuses hc_router_rows<T> verbatim; in: THREADS) hc_wide_router_kernel(const __grid_constant__ HcLaunch L, int base_t0; out: void __launch_bounds__(THREADS); effects: launch,sync/wait; calls: __ldcg, __syncthreads, bulk_g2s, hc_q8_1_store.
- `basalt::kernels::hc_wide_top10_kernel` (L2150, 11L): hc wide top10 kernel; in: THREADS) hc_wide_top10_kernel(const __grid_constant__ HcLaunch L; out: void __launch_bounds__(THREADS); effects: launch; calls: hc_top10, pdl_launch_dependents, pdl_wait.
- `basalt::kernels::dev_info` (L2182, 40L): dev info; in: void; out: const DevInfo&; effects: alloc,copy,memset; calls: basalt::core::cuda_cc_is_ours, basalt::core::device_copy, cudaDeviceGetAttribute, cudaFuncSetAttribute.
- `basalt::kernels::hc8_quant_kernel` (L2227, 27L): 8-bit copies: q = round(w / s) in [-127, 127], s = f16(absmax / 127) per G8 consecutive values of a row; a row's `gpr` scales start every `srow` f16 (a multiple of 8: 16-; in: const uint16_t* w, int64_t groups, int gpr, int srow, int8_t* q, uint16_t* sc, double* err; out: void; effects: sync/wait; calls: __float2half_rn, __half2float, __half_as_ushort, __shfl_xor_sync.
- `basalt::kernels::hc8_alloc` (L2268, 23L): The copies are carved out of large allocations: one cudaMalloc per matrix rounds each up to the allocator's granularity, which costs a fraction of a MiB per matrix; in: void** out, size_t bytes; out: cudaError_t; effects: alloc; calls: cudaGetDevice, cudaMalloc.
- `basalt::kernels::hc8_make` (L2293, 18L): the copy of the bf16 matrix w (device memory of the current card); false when there is no VRAM for it; in: const uint16_t* w, int rows, int cols, Hc8Copy& c; out: bool; effects: launch,memset,sync/wait,log; calls: basalt::log::error, cudaDeviceSynchronize, cudaGetLastError, cudaMemset.
- `basalt::kernels::hc8_dequant_bf16_kernel` (L2312, 16L): hc8 dequant bf16 kernel; in: const int8_t* q, const uint16_t* s, int cols, int srow, int64_t row0, int64_t n, uint16_t* out; out: void; effects: pure/local; calls: __bfloat16_as_ushort, __float2bfloat16_rn, __half2float, __ushort_as_half.
- Trivial group: `basalt::kernels::hc8_enabled` (L2333), `basalt::kernels::hc8_only` (L2335): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::hc8_prepare` (L2337, 16L): hc8 prepare; in: const uint16_t* w, int rows, int cols; out: void; effects: pure/local; calls: count, cudaGetDevice, cudaGetLastError, cudaPointerGetAttributes.
- `basalt::kernels::hc8_adopt` (L2354, 10L): hc8 adopt; in: const uint16_t* w, int rows, int cols; out: const void*; effects: pure/local; calls: hc8_make, lk.
- `basalt::kernels::hc8_register` (L2365, 26L): hc8 register; in: const uint16_t* w, int rows, int cols, int8_t** q, uint16_t** s; out: const void*; effects: log; calls: basalt::log::error, count, cudaGetLastError, hc8_alloc.
- `basalt::kernels::hc8_lookup` (L2392, 9L): hc8 lookup; in: const void* w, const int8_t** q, const uint16_t** s, size_t* bytes; out: bool; effects: pure/local; calls: end, find, lk.
- `basalt::kernels::hc8_view` (L2402, 8L): hc8 view; in: const void* w, Hc8View& v; out: bool; effects: pure/local; calls: end, find, lk.
- `basalt::kernels::hc8_dequant_bf16` (L2411, 6L): hc8 dequant bf16; in: const Hc8View& v, int64_t row0, int64_t n, uint16_t* out, void* stream; out: void; effects: launch,stream; calls: hc8_dequant_bf16_kernel.
- `basalt::kernels::hc8_bytes` (L2418, 4L): hc8 bytes; in: void; out: size_t; effects: pure/local; calls: lk.
- Trivial group: `basalt::kernels::hc_fused_supported_a3b` (L2425), `basalt::kernels::hc_fused_set_debug_a3b` (L2426), `basalt::kernels::hc_fused_supported` (L2431), `basalt::kernels::hc_fused_init` (L2432): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::hc_fused_set_debug` (L2433, 4L): hc fused set debug; in: unsigned long long* dbg; out: void; effects: pure/local; calls: hc_fused_set_debug_a3b.
- `basalt::kernels::encode_fn` (L2446, 13L): encode fn; in: void; out: EncodeFn; effects: pure/local; calls: cudaGetDriverEntryPointByVersion, cudaGetLastError, reinterpret_cast.
- `basalt::kernels::tmap` (L2460, 8L): dims[0] elements of the type, innermost; strides (bytes) of dims 1; in: CUtensorMap* m, const void* base, CUtensorMapDataType ty, int rank, const cuuint64_t* dims, const cuuint64_...; out: bool; effects: pure/local; calls: const_cast, encode_fn, f.
- `basalt::kernels::tmap_2d` (L2469, 6L): A row-major [rows][cols] matrix (row stride `stride` bytes), box [box_r][box_c]; in: CUtensorMap* m, const void* base, CUtensorMapDataType ty, uint64_t cols, uint64_t rows, uint64_t stride, ui...; out: bool; effects: pure/local; calls: tmap.
- `basalt::kernels::cn_maps` (L2480, 26L): The tensor maps of a read's 8-bit matrices; false when one failed; in: const HcFusedArgs& h, CUtensorMap* tm; out: bool; effects: pure/local; calls: emplace, end, find, lk.
- `basalt::kernels::hc_fused_read_tile` (L2511, 64L): chain: a later tile of a wide window (HcLaunch::chain); early_after: the next tile let in once this one waited; in: const HcFusedArgs& a, void* stream, bool chain = false, bool early_after = false; out: void; effects: launch,copy,exit/abort,log,file-io,stream; calls: basalt::log::error, cn_maps, cudaGetErrorString, cudaGetLastError.
- `basalt::kernels::hc_fused_read_wide` (L2577, 57L): A wide window in the int8-row form (HcFusedArgs::i8_down): the stages as kernels over the whole window (hc_wide_*); in: const HcFusedArgs& a, void* stream; out: void; effects: launch,copy,exit/abort,log,file-io,stream; calls: basalt::kernels::native_i8row_mmvq, basalt::log::error, cn_maps, cudaGetErrorString.
- `basalt::kernels::hc_fused_read_wide_hc8` (L2637, 70L): A wide window in the 8-bit copy form (hc8): the stages as kernels over the whole window, matching hc_fused_read_tile bit for bit; in: const HcFusedArgs& a, void* stream; out: void; effects: launch,copy,exit/abort,log,file-io,stream; calls: basalt::log::error, cn_maps, cudaGetErrorString, cudaGetLastError.
- `basalt::kernels::HC_FUSED_READ` (L2717, 68L): HC FUSED READ; in: const HcFusedArgs& a, void* stream; out: void; effects: exit/abort,log,file-io; calls: at, basalt::log::error, hc_fp8_mix_has, hc_fp8_mix_read.
- `basalt::kernels::hold_sms_kernel` (L2788, 9L): hold sms kernel; in: volatile int* go, int* started; out: void; effects: sync/wait; calls: __nanosleep, __threadfence_system, atomicAdd.
- `basalt::kernels::hc_test_hold_sms` (L2798, 5L): hc test hold sms; in: int k, int* go, int* started, void* stream; out: void; effects: launch,stream; calls: cudaFuncSetAttribute, hold_sms_kernel.

### `src/models/qwen4exp/kernels/i8p_head.cu` (23 functions, 556 lines)

- Trivial group: `basalt::kernels::i8_value` (L40): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::load_row` (L43, 35L): lane L's blocks of a row (L and L + 32): bits 4..7, and with Low bits 0..3; in: const uint8_t* __restrict__ row, int lane, i8p::Block (&b)[2]; out: void; effects: pure/local; calls: __builtin_nontemporal_load, __ldcs, __ldg, constexpr.
- `basalt::kernels::load_x` (L81, 7L): the window's codes in shared memory, [column][half of a block][block]: lane L's reads of a block are contiguous; in: const int8_t* x, int4 (&sx)[NC][2][i8p::kBlocks]; out: void; effects: pure/local; calls: reinterpret_cast.
- `basalt::kernels::dot_block` (L90, 10L): a block's eight words against the column's 32 codes of that block; in: const uint32_t (&w)[8], int4 a, int4 e, int s; out: int; effects: pure/local; calls: __dp4a.
- `basalt::kernels::row_sums` (L102, 17L): The row's exact sums for NC columns, summed over the warp: every lane ends with all of them; in: const i8p::Block (&b)[2], const int4 (&sx)[NC][2][i8p::kBlocks], int lane, int (&s)[NC]; out: void; effects: pure/local; calls: __reduce_add_sync, dot_block, i8p::codes.
- `basalt::kernels::i8p_rows_kernel` (L123, 92L): i8p rows kernel; in: NT, 3) i8p_rows_kernel(const uint8_t* __restrict__ w, const float* __restrict__ sw, const int8_t* x, const ...; out: void __launch_bounds__(NT, 3); effects: sync/wait; calls: __ldcg, __ldg, __syncthreads, atomicAdd.
- `basalt::kernels::emit_max` (L217, 12L): Flush one warp's disjoint chunk of rows' maximum lower edges into the histogram (lane j holds column j's); in: float (&lmax)[NC], const int* bad, int lane, VScratch* vs; out: void; effects: sync/wait; calls: __int_as_float, atomicAdd, floorf, fmaxf.
- `basalt::kernels::i8p_screen_kernel` (L234, 121L): Every row's upper edge into y; each warp flushes disjoint row-chunk maximum lower edges to the histogram, and the last block turns the histogram into the columns' thresho; in: NT) i8p_screen_kernel(const uint8_t* __restrict__ w, const float* __restrict__ sw, const int8_t* x, const f...; out: void __launch_bounds__(NT); effects: sync/wait; calls: __ballot_sync, __clz, __dp4a, __float_as_uint.
- `basalt::kernels::grids` (L358, 30L): One resident wave of each kernel: the screen's for eight columns at every column count (its blocks, so its thresholds, do not depend on the window's width), the exact pas; in: int& screen, int& rows, int& arch_flag; out: void; effects: sync/wait; calls: cudaDeviceGetAttribute, cudaOccupancyMaxActiveBlocksPerMultiprocessor, hipGetDeviceProperties, lk.
- `basalt::kernels::check` (L389, 7L): check; in: const char* what; out: void; effects: exit/abort,log; calls: basalt::log::error, cudaGetErrorString, cudaGetLastError, std::exit.
- `basalt::kernels::act_of` (L401, 4L): act of; in: const void* x_key, int n_in, int ncols; out: Act; effects: pure/local; calls: basalt::prefill::i8::plane_scales, const_cast, static_cast, w8a8_act.
- Trivial group: `basalt::kernels::row_scales` (L405): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::launch` (L410, 21L): the exact pass over n_rows rows (ids, or every row), or with k the screen and the listed rows; in: const uint8_t* w, const float* sw, Act x, float* y, int n_rows, int ld, const int32_t* ids, const int* k, V...; out: void; effects: launch,stream; calls: dim3, grids, launch_pdl.
- `basalt::kernels::launch_cols` (L432, 13L): launch cols; in: const uint8_t* w, const float* sw, Act x, float* y, int n_rows, int ld, const int32_t* ids, int ncols, cons...; out: void; effects: stream; calls: launch.
- `basalt::kernels::i8p_pack_kernel` (L447, 35L): one block of NT threads per WPB rows, a warp a row: the row read whole, then written back as planes; in: NT) i8p_pack_kernel(uint8_t* __restrict__ w, int64_t n; out: void __launch_bounds__(NT); effects: sync/wait; calls: __syncwarp, i8p::hi4_at, i8p::lo4_at, make_uint4.
- `basalt::kernels::need` (L483, 6L): need; in: bool ok, const char* who, int n_in, int n_out, int ncols; out: void; effects: exit/abort,log; calls: basalt::log::error, std::exit.
- Trivial group: `basalt::kernels::i8p_supported` (L492): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::i8p_pack` (L494, 6L): i8p pack; in: void* plane, int n_in, int64_t n, void* stream; out: void; effects: launch,stream; calls: check, i8p_pack_kernel, i8p_supported, need.
- `basalt::kernels::i8p_head` (L501, 13L): i8p head; in: const void* planes, int n_in, int n_out, const void* x_key, int ncols, float* y, void* stream; out: void; effects: stream; calls: act_of, basalt::prefill::i8::gemm_segmented, check, i8p_supported.
- `basalt::kernels::i8p_head_rows` (L515, 8L): i8p head rows; in: const void* planes, int n_in, int n_out, const int32_t* ids, int n_rows, const void* x_key, int ncols, floa...; out: void; effects: stream; calls: act_of, check, i8p_supported, launch_cols.
- Trivial group: `basalt::kernels::i8p_vhead_scratch_bytes` (L524), `basalt::kernels::i8p_vhead_columns` (L525): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::i8p_vhead` (L527, 28L): i8p vhead; in: const void* planes, int n_in, int n_out, const void* x_key, int ncols, float* y, const int* k, void* scratc...; out: void; effects: stream; calls: act_of, check, hipGetDevice, hipGetDeviceProperties.

### `src/models/qwen4exp/kernels/kv_disk.cpp` (28 functions, 730 lines)

Issues: F19 (silent success, offset bounds).

- `basalt::kernels::alloc_mapped` (L26, 21L): alloc mapped; in: size_t count, T** out_h, T** out_d, std::string& err, const char* label; out: bool; effects: alloc,memset,free/destroy; calls: cudaFreeHost, cudaGetErrorString, cudaHostAlloc, cudaHostGetDevicePointer.
- `basalt::kernels::free_mapped` (L48, 8L): free mapped; in: T*& h, T*& d; out: void; effects: free/destroy; calls: cudaFreeHost.
- `KvDiskBacking::init` (L61, 107L): init; in: const std::string& dir, int n_layers, int64_t max_blocks, const QsaShapes& s, std::string& err, int64_t rin...; out: bool KvDiskBacking::; effects: alloc,log,file-io; calls: alloc_mapped, alloc_pin, assign, back.
- `KvDiskBacking::release` (L169, 43L): release; in: void; out: void KvDiskBacking::; effects: free/destroy,file-io; calls: clear, close, cudaFree, exchange.
- `KvDiskBacking::publish_flushed` (L213, 6L): publish flushed; in: int layer, int64_t blocks; out: void KvDiskBacking::; effects: sync/wait; calls: std::atomic_ref, store.
- `KvDiskBacking::register_layer` (L220, 27L): register layer; in: int layer, int8_t* ring_k, int8_t* ring_v, uint16_t* ring_ks, uint16_t* ring_vs, std::string& err; out: bool KvDiskBacking::; effects: alloc; calls: assign, load, publish_flushed, size.
- Trivial group: `KvDiskBacking::file_offset` (L248): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `KvDiskBacking::flush_committed` (L252, 55L): flush committed; in: int layer, int64_t upto_blocks, std::string& err; out: bool KvDiskBacking::; effects: copy,sync/wait,file-io; calls: data, file_offset, latch_error, lk.
- `KvDiskBacking::flush_all_layers` (L308, 10L): flush all layers; in: int64_t upto_blocks, std::string& err, int64_t min_batch; out: bool KvDiskBacking::; effects: sync/wait; calls: flush_committed, load, std::atomic_ref.
- `KvDiskBacking::flush_from_stage` (L319, 51L): flush from stage; in: int layer, const QsaAttnPools& stage, int64_t b0, int64_t count, void* stream, std::string& err; out: bool KvDiskBacking::; effects: copy,sync/wait,file-io,stream; calls: cudaGetErrorString, cudaStreamSynchronize, data, dev_for_layer.
- `KvDiskBacking::stage_to_device` (L371, 72L): stage to device; in: int layer, const QsaAttnPools& stage, int64_t n_blocks, void* stream, std::string& err; out: bool KvDiskBacking::; effects: copy,sync/wait,file-io,stream; calls: cudaGetErrorString, cudaStreamSynchronize, data, dev_for_layer.
- `KvDiskBacking::copy_tail_block_to_ring` (L444, 28L): copy tail block to ring; in: int layer, const QsaAttnPools& stage, int64_t block_id, void* stream, std::string& err; out: bool KvDiskBacking::; effects: copy,sync/wait,stream; calls: cudaGetErrorString, cudaStreamSynchronize, dev_for_layer, kv_disk_pack_from_stage.
- `KvDiskBacking::prepare_decode_pos` (L473, 32L): prepare decode pos; in: int64_t pos, int64_t page_size, bool& rewound, std::string& err; out: bool KvDiskBacking::; effects: copy,sync/wait,file-io; calls: data, file_offset, latch_error, lk.
- `KvDiskBacking::reset_state` (L506, 14L): reset state; in: void; out: void KvDiskBacking::; effects: pure/local; calls: clear, lk, publish_flushed, size.
- `KvDiskBacking::rewind_blocks` (L521, 7L): rewind blocks; in: int layer, int64_t new_blocks; out: void KvDiskBacking::; effects: sync/wait; calls: load, publish_flushed, size, std::atomic_ref.
- `KvDiskBacking::dev_for_layer` (L529, 16L): dev for layer; in: int layer; out: KvDiskDev KvDiskBacking::; effects: pure/local.
- `KvDiskBacking::flushed_blocks` (L546, 4L): flushed blocks; in: int layer; out: int64_t KvDiskBacking::; effects: sync/wait; calls: load, size, std::atomic_ref.
- `KvDiskBacking::has_error` (L551, 4L): has error; in: void; out: bool KvDiskBacking::; effects: pure/local; calls: load.
- `KvDiskBacking::last_error` (L556, 4L): last error; in: void; out: std::string KvDiskBacking::; effects: pure/local; calls: lk.
- `KvDiskBacking::counters` (L561, 4L): counters; in: void; out: KvDiskCounters KvDiskBacking::; effects: pure/local; calls: lk.
- `KvDiskBacking::reset_counters` (L566, 4L): reset counters; in: void; out: void KvDiskBacking::; effects: pure/local; calls: lk.
- Trivial group: `KvDiskBacking::host_bytes` (L571), `KvDiskBacking::actual_bytes` (L575), `KvDiskBacking::truncate_backing_for_test` (L579): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `KvDiskBacking::note_ring_copies` (L583, 4L): note ring copies; in: uint64_t n; out: void KvDiskBacking::; effects: pure/local; calls: lk.
- `KvDiskBacking::latch_error` (L588, 12L): latch error; in: const std::string& msg; out: void KvDiskBacking::; effects: sync/wait,log,file-io; calls: basalt::log::error, c_str, empty, lk.
- `KvDiskBacking::worker_loop` (L601, 35L): worker loop; in: void; out: void KvDiskBacking::; effects: sync/wait,file-io; calls: handle_read_batch, load, platform::cpu_relax, std::atomic_thread_fence.
- `KvDiskBacking::handle_read_batch` (L637, 92L): handle read batch; in: uint32_t layer, uint32_t count; out: void KvDiskBacking::; effects: copy,sync/wait,file-io; calls: data, empty, file_offset, latch_error.

### `src/models/qwen4exp/kernels/kv_k8v5.cu` (10 functions, 194 lines)

- `basalt::kernels::check` (L17, 7L): check; in: const char* what; out: void; effects: exit/abort,log; calls: basalt::log::error, cudaGetErrorString, cudaGetLastError, std::exit.
- `basalt::kernels::validate` (L25, 7L): validate; in: const QsaShapes& s, const char* what; out: void; effects: exit/abort,log; calls: basalt::log::error, std::exit.
- `basalt::kernels::store_key` (L33, 5L): store key; in: uint8_t* base, long long row, int b, int lane, uint16_t d, int8_t q, int head_dim; out: void; effects: pure/local; calls: kv8_key_bytes, kv8_store_q8, reinterpret_cast.
- `basalt::kernels::store_value` (L39, 5L): store value; in: uint8_t* base, long long row, int b, int lane, uint16_t d, uint16_t m, uint32_t qh, uint8_t byte, int head_dim; out: void; effects: pure/local; calls: kv8_store_q5, kv8_value_bytes, reinterpret_cast.
- `basalt::kernels::kv_append_k8v5_kernel` (L46, 28L): One block = one 32-value group of one KV head of K (blockIdx.z = 0) or V (1); 32 threads; in: uint8_t* __restrict__ k_q80, uint8_t* __restrict__ v_q51, uint8_t* __restrict__ hk_q80, uint8_t* __restrict...; out: void; effects: file-io; calls: __ldg, kv8_q5_lane, kv8_q8_lane, store_key.
- `basalt::kernels::kv_append_k8v5_batch_kernel` (L76, 35L): The prompt form: grid (T, kv_heads, 2 * blocks), one 32-value group per block, K then V; in: uint8_t* __restrict__ k_q80, uint8_t* __restrict__ v_q51, uint8_t* __restrict__ hk_q80, uint8_t* __restrict...; out: void; effects: file-io; calls: kv8_q5_lane, kv8_q8_lane, store_key, store_value.
- `basalt::kernels::kv_gather_k8v5_kernel` (L113, 44L): One thread = 4 consecutive values of one cell and head (as kv_q8's gather does with char4/ushort4); in: const uint8_t* __restrict__ k_q80, const uint8_t* __restrict__ v_q51, const int32_t* __restrict__ table, co...; out: void; effects: pure/local; calls: __ldg, f16_from_f32, kv8_key_bytes, kv8_q5_value.
- `basalt::kernels::kv_append_k8v5_step` (L160, 9L): kv append k8v5 step; in: uint8_t* k_q80, uint8_t* v_q51, const int32_t* page_table, const int32_t* step, const float* kcur, const fl...; out: void; effects: launch,stream; calls: check, grid, kv_append_k8v5_kernel, validate.
- `basalt::kernels::kv_append_k8v5` (L170, 10L): kv append k8v5; in: uint8_t* k_q80, uint8_t* v_q51, const int32_t* page_table, int64_t pos0, int64_t T, const float* K, const f...; out: void; effects: launch,stream; calls: check, grid, kv_append_k8v5_batch_kernel, validate.
- `basalt::kernels::kv_gather_k8v5_step` (L181, 12L): kv gather k8v5 step; in: const uint8_t* k_q80, const uint8_t* v_q51, const int32_t* page_table, const int32_t* ids, const int32_t* s...; out: void; effects: launch,stream; calls: check, kv_gather_k8v5_kernel, validate.

### `src/models/qwen4exp/kernels/kv_q4.cu` (13 functions, 258 lines)

- `basalt::kernels::check` (L20, 7L): check; in: const char* what; out: void; effects: exit/abort,log; calls: basalt::log::error, cudaGetErrorString, cudaGetLastError, std::exit.
- `basalt::kernels::fwht256_kernel` (L31, 20L): Fast Walsh-Hadamard Transform for N = 256: one warp per row, 8 values per lane in registers; in: const float* __restrict__ src, float* __restrict__ dst, int64_t n_rows, float scale; out: void; effects: pure/local; calls: fwht256_regs.
- `basalt::kernels::q4_group` (L56, 17L): One 32-value group in one warp (lane = element), ggml's q4_0: d = (the value of largest /x/) / -8, q = clamp(trunc(x / d + 8.5), 0, 15); in: float x, int lane, uint8_t& byte; out: uint16_t; effects: pure/local; calls: __float2int_rz, __shfl_down_sync, __shfl_xor_sync, f16_from_f32.
- `basalt::kernels::fp4_group` (L76, 11L): Two 16-value NVFP4 groups packed into one 18-byte block_q4_0 slot: d = d0 / (d1 << 8) (E4M3 scale bytes), qs[j] = code(j) / (code(j + 16) << 4) (E2M1 nibbles); in: float x, int lane, uint8_t& byte; out: uint16_t; effects: pure/local; calls: __shfl_down_sync, kv4_amax16, kv4_e4m3_value, kv4_group_code.
- `basalt::kernels::q4_store` (L88, 5L): q4 store; in: uint8_t* pool, long long row, int b, int lane, uint16_t d, uint8_t byte; out: void; effects: pure/local; calls: reinterpret_cast.
- `basalt::kernels::kv_append_q4_kernel` (L96, 17L): One block = one 32-value group of one KV head of K (blockIdx.z = 0) or V (1); 32 threads; in: uint8_t* __restrict__ k_q4, uint8_t* __restrict__ v_q4, const int32_t* __restrict__ table, const int32_t* _...; out: void; effects: pure/local; calls: __ldg, fp4_group, q4_group, q4_store.
- `basalt::kernels::kv_append_q4_batch_kernel` (L115, 19L): The prompt path: grid (T, kv_heads, groups), K then V; also into the staging pool (identity layout) when given; in: uint8_t* __restrict__ k_q4, uint8_t* __restrict__ v_q4, const int32_t* __restrict__ table, int64_t pos0, co...; out: void; effects: pure/local; calls: fp4_group, q4_group, q4_store.
- `basalt::kernels::kv_gather_q4_kernel` (L136, 50L): Gather step[kStepWidth] cells into FP16 scratch (the non-fused attention paths); in: const uint8_t* __restrict__ k_q4, const uint8_t* __restrict__ v_q4, const int32_t* __restrict__ table, cons...; out: void; effects: pure/local; calls: __ldg, constexpr, f16_from_f32, f32_from_f16.
- `basalt::kernels::need_256` (L187, 6L): need 256; in: const QsaShapes& s, const char* what; out: void; effects: exit/abort,log; calls: basalt::log::error, std::exit.
- `basalt::kernels::fwht256_cuda` (L196, 8L): fwht256 cuda; in: const float* src, float* dst, int64_t n_rows, void* stream; out: void; effects: launch,stream; calls: check, dim3, fwht256_kernel.
- `basalt::kernels::kv_append_q4_step` (L205, 14L): kv append q4 step; in: uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, const int32_t* step, const float* kcur, const floa...; out: void; effects: launch,stream; calls: check, grid, need_256.
- `basalt::kernels::kv_append_q4` (L220, 18L): kv append q4; in: uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, int64_t pos0, int64_t T, const float* K, const flo...; out: void; effects: launch,stream; calls: check, grid, kv_append_q4_batch_kernel, need_256.
- `basalt::kernels::kv_gather_q4_step` (L239, 18L): kv gather q4 step; in: const uint8_t* k_q4, const uint8_t* v_q4, const int32_t* page_table, const int32_t* ids, const int32_t* ste...; out: void; effects: launch,stream; calls: check, dim3.

### `src/models/qwen4exp/kernels/kv_q8.cu` (6 functions, 139 lines)

- `basalt::kernels::check` (L15, 7L): check; in: const char* what; out: void; effects: exit/abort,log; calls: basalt::log::error, cudaGetErrorString, cudaGetLastError, std::exit.
- `basalt::kernels::validate` (L23, 7L): validate; in: const QsaShapes& s, const char* what; out: void; effects: exit/abort,log; calls: basalt::log::error, std::exit.
- `basalt::kernels::kv_append_q8_kernel` (L32, 38L): One block = one 64-value group of one KV head of K (blockIdx.z = 0) or V (1); 64 threads, one value each; in: int8_t* __restrict__ k_q, int8_t* __restrict__ v_q, uint16_t* __restrict__ k_scale, uint16_t* __restrict__ ...; out: void; effects: sync/wait; calls: __float2int_rn, __ldg, __shfl_xor_sync, __syncthreads.
- `basalt::kernels::kv_gather_q8_kernel` (L72, 40L): One thread = 4 consecutive values of one cell and head (as the FP16 gather does with uint2); in: const int8_t* __restrict__ k_q, const int8_t* __restrict__ v_q, const uint16_t* __restrict__ k_scale, const...; out: void; effects: pure/local; calls: __ldg, f16_from_f32, f32_from_f16, isfinite.
- `basalt::kernels::kv_append_q8_step` (L115, 10L): kv append q8 step; in: int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, const int32_t* page_table, const int32_t* s...; out: void; effects: launch,stream; calls: check, grid, kv_append_q8_kernel, validate.
- `basalt::kernels::kv_gather_q8_step` (L126, 12L): kv gather q8 step; in: const int8_t* k_q, const int8_t* v_q, const uint16_t* k_scale, const uint16_t* v_scale, const int32_t* page...; out: void; effects: launch,stream; calls: check, kv_gather_q8_kernel, validate.

### `src/models/qwen4exp/kernels/kv_stream.cu` (40 functions, 745 lines)

- `basalt::kernels::check` (L23, 7L): check; in: const char* what; out: void; effects: exit/abort,log; calls: basalt::log::error, cudaGetErrorString, cudaGetLastError, std::exit.
- `basalt::kernels::runs_int8` (L42, 11L): The INT8 pools' runs: codes, then the fp16 scales (host and device callers); in: const QsaAttnPools& slots, const KvHostPools& host, const QsaShapes& s; out: Runs; effects: pure/local.
- `basalt::kernels::runs_k8v5` (L55, 8L): The K8V5 pools' runs: Q8_0 K blocks, then Q5_1 V blocks (host and device callers); in: const QsaAttnPools& slots, const KvHostPools& host, const QsaShapes& s; out: Runs; effects: pure/local; calls: kv8_key_bytes, kv8_value_bytes.
- `basalt::kernels::runs_q4` (L65, 9L): The Q4_0 and NVFP4 pools' runs: packed K blocks, then packed V blocks (host and device callers); in: const QsaAttnPools& slots, const KvHostPools& host, const QsaShapes& s; out: Runs; effects: pure/local.
- `basalt::kernels::runs_of` (L75, 17L): runs of; in: const QsaAttnPools& slots, const KvHostPools& host, int fmt, const QsaShapes& s; out: Runs; effects: pure/local; calls: runs_int8, runs_k8v5, runs_q4.
- `basalt::kernels::block_scan` (L94, 23L): Block-wide exclusive prefix sum of one int per thread (RT threads); `total` is the sum over the block; in: int v, int* warp_sums, int& total; out: int; effects: sync/wait; calls: __shfl_up_sync, __syncthreads.
- `basalt::kernels::resolve_part` (L121, 89L): One block's part of a map's resolve (RT threads): phase 1 over the ids `chunk`, `chunk + n_chunks`, ; in: const KvStreamMap& m, const int32_t* __restrict__ ids, const int32_t* __restrict__ steps, int n_q, int cap,...; out: void; effects: sync/wait; calls: __ldcg, __syncthreads, __threadfence, atomicAdd.
- `basalt::kernels::resolve_kernel` (L212, 7L): Grid (chunks, queries): block (c, q) walks chunk c of query q's ids; in: RT) resolve_kernel(KvStreamMap m, const int32_t* __restrict__ ids, const int32_t* __restrict__ steps, int c...; out: void __launch_bounds__(RT); effects: launch; calls: pdl_launch_dependents, pdl_wait, resolve_part.
- `basalt::kernels::copy_misses` (L222, 11L): Blocks blk, blk + nblk, ; in: const KvStreamMap& m, const Runs& r, int blk, int nblk; out: void; effects: pure/local; calls: reinterpret_cast.
- `basalt::kernels::copy_kernel` (L234, 5L): copy kernel; in: KvStreamMap m, Runs r; out: void; effects: launch; calls: copy_misses, pdl_launch_dependents, pdl_wait.
- `basalt::kernels::resolve_seg_kernel` (L243, 11L): Grid (chunks, segments): block (c, j) walks chunk c of segment j's rows, which resolve into its slot's map; in: RT) resolve_seg_kernel(QsaSegTable t, const int32_t* __restrict__ ids, const int32_t* __restrict__ steps, i...; out: void __launch_bounds__(RT); effects: launch; calls: pdl_launch_dependents, pdl_wait, resolve_part.
- `basalt::kernels::copy_seg_kernel` (L256, 12L): Grid (copy blocks, segments): segment blockIdx.y's misses into its slot's pool; in: QsaSegTable t, QsaShapes s; out: void; effects: launch; calls: copy_misses, pdl_launch_dependents, pdl_wait, pools.
- `basalt::kernels::reset_kernel` (L269, 10L): reset kernel; in: KvStreamMap m; out: void; effects: pure/local.
- `basalt::kernels::ring_kernel` (L280, 5L): ring kernel; in: int32_t* table, long long n_blocks, long long n_slots; out: void; effects: pure/local.
- `basalt::kernels::kv_block_bytes` (L288, 7L): kv block bytes; in: const QsaShapes& s, int fmt; out: uint64_t; effects: pure/local; calls: kv_k8v5_bytes_per_head, kv_q4_bytes_per_head.
- `basalt::kernels::kv_stream_reset` (L296, 4L): kv stream reset; in: const KvStreamMap& m, void* stream; out: void; effects: launch,stream; calls: check, reset_kernel.
- `basalt::kernels::kv_stream_resolve` (L301, 22L): kv stream resolve; in: const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& host, int fmt, const int32_t* ids, cons...; out: void; effects: launch,exit/abort,log,stream; calls: basalt::log::error, check, dim3, launch_pdl.
- `basalt::kernels::kv_stream_resolve_seg` (L324, 15L): kv stream resolve seg; in: const QsaSegTable& t, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s, void* stream; out: void; effects: launch,exit/abort,log,stream; calls: basalt::log::error, check, dim3, launch_pdl.
- `basalt::kernels::kv_ring_table` (L340, 4L): kv ring table; in: int32_t* page_table, int64_t n_blocks, int64_t n_slots, void* stream; out: void; effects: launch,stream; calls: check, ring_kernel.
- `basalt::kernels::kv_ring_restore` (L345, 12L): kv ring restore; in: const QsaAttnPools& slots, const KvHostPools& host, int fmt, int64_t b0, int64_t b1, int64_t n_slots, const...; out: void; effects: copy,stream; calls: check, cudaMemcpyAsync, runs_of, std::min.
- `basalt::kernels::kv_ring_save` (L358, 12L): kv ring save; in: const QsaAttnPools& slots, const KvHostPools& host, int fmt, int64_t b0, int64_t b1, int64_t n_slots, const...; out: void; effects: copy,stream; calls: check, cudaMemcpyAsync, runs_of, std::min.
- `basalt::kernels::kv_stage_from_host` (L371, 9L): kv stage from host; in: const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t n_blocks, const QsaShapes& s, void* st...; out: void; effects: copy,stream; calls: check, cudaMemcpyAsync, runs_of.
- `basalt::kernels::kv_stream_counters` (L381, 11L): kv stream counters; in: const KvStreamMap& m; out: KvStreamCounters; effects: copy; calls: basalt::core::device_copy, reinterpret_cast.
- `basalt::kernels::disk_gtimer_ticks` (L395, 9L): disk gtimer ticks; in: void; out: unsigned long long; effects: pure/local; calls: volatile, wall_clock64.
- `basalt::kernels::disk_elapsed_ns` (L405, 10L): disk elapsed ns; in: unsigned long long t0, unsigned long long wall_clock_khz; out: unsigned long long; effects: pure/local; calls: disk_gtimer_ticks.
- `basalt::kernels::disk_ld_sys_u32` (L416, 7L): disk ld sys u32; in: const volatile uint32_t* p; out: uint32_t; effects: sync/wait; calls: __hip_atomic_load, const_cast.
- `basalt::kernels::disk_ld_sys_u64` (L424, 7L): disk ld sys u64; in: const volatile uint64_t* p; out: uint64_t; effects: sync/wait; calls: __hip_atomic_load, const_cast.
- `basalt::kernels::disk_ld_sys_i64` (L432, 7L): disk ld sys i64; in: const volatile int64_t* p; out: int64_t; effects: sync/wait; calls: __hip_atomic_load, const_cast.
- `basalt::kernels::disk_st_sys_u32` (L440, 7L): disk st sys u32; in: volatile uint32_t* p, uint32_t v; out: void; effects: sync/wait; calls: __hip_atomic_store, const_cast.
- `basalt::kernels::disk_st_sys_u64` (L448, 7L): disk st sys u64; in: volatile uint64_t* p, uint64_t v; out: void; effects: sync/wait; calls: __hip_atomic_store, const_cast.
- `basalt::kernels::copy_vec16` (L456, 6L): copy vec16; in: void* dst, const void* src, int bytes, int lane, int stride; out: void; effects: pure/local; calls: reinterpret_cast.
- `basalt::kernels::disk_prepare_kernel` (L463, 86L): disk prepare kernel; in: KvStreamMap m, KvDiskDev d, int layer; out: void; effects: sync/wait; calls: __syncthreads, __threadfence_system, atomicAdd, atomicExch.
- `basalt::kernels::disk_copy_ring_kernel` (L550, 22L): disk copy ring kernel; in: KvStreamMap m, QsaAttnPools slots, KvHostPools host, KvDiskDev d; out: void; effects: sync/wait; calls: __syncthreads, const_cast, copy_vec16, disk_ld_sys_u32.
- `basalt::kernels::disk_wait_kernel` (L573, 37L): disk wait kernel; in: KvStreamMap m, KvDiskDoorbell* doorbell, unsigned long long* abort_word, unsigned long long timeout_ns, uns...; out: void; effects: sync/wait; calls: __nanosleep, __threadfence_system, disk_elapsed_ns, disk_gtimer_ticks.
- `basalt::kernels::disk_copy_staging_kernel` (L611, 22L): disk copy staging kernel; in: KvStreamMap m, QsaAttnPools slots, KvDiskDev d; out: void; effects: sync/wait; calls: __syncthreads, const_cast, copy_vec16, disk_ld_sys_u32.
- `basalt::kernels::disk_pack_stage_kernel` (L634, 16L): disk pack stage kernel; in: QsaAttnPools stage, int64_t stage_off, int64_t count, KvDiskDev d; out: void; effects: pure/local; calls: copy_vec16.
- `basalt::kernels::disk_unpack_stage_kernel` (L651, 16L): disk unpack stage kernel; in: QsaAttnPools stage, int64_t stage_off, int64_t count, KvDiskDev d; out: void; effects: pure/local; calls: const_cast, copy_vec16.
- `basalt::kernels::kv_stream_resolve_disk` (L670, 58L): kv stream resolve disk; in: KvStreamMap m, const QsaAttnPools& slots, const KvHostPools& host, const KvDiskDev& disk, int layer, const ...; out: void; effects: launch,sync/wait,exit/abort,log,stream; calls: basalt::log::error, check, cudaGetDevice, cudaGetLastError.
- `basalt::kernels::kv_disk_pack_from_stage` (L729, 7L): kv disk pack from stage; in: const QsaAttnPools& stage, int64_t stage_off, int64_t count, const KvDiskDev& disk, void* stream; out: void; effects: launch,stream; calls: check, disk_pack_stage_kernel, std::min.
- `basalt::kernels::kv_disk_unpack_to_stage` (L737, 7L): kv disk unpack to stage; in: const QsaAttnPools& stage, int64_t stage_off, int64_t count, const KvDiskDev& disk, void* stream; out: void; effects: launch,stream; calls: check, disk_unpack_stage_kernel, std::min.

### `src/models/qwen4exp/kernels/mid_chain.cu` (20 functions, 781 lines)

- Trivial group: `basalt::kernels::MID_FN` (L15), `basalt::kernels::mid_chain_ring_slots` (L17), `basalt::kernels::mid_chain_out_exact` (L18), `basalt::kernels::MID_FN` (L20): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::MID_FN` (L21, 4L): MID FN; in: mid_chain; out: void; effects: exit/abort,log; calls: basalt::log::error, std::exit.
- `mkc::m_tile` (L103, 4L): m tile; in: const MP& p, const MPerm& L, int tile, const uint8_t*& src, int& bytes, int& type, float*& y, int& n_out, i...; out: void; effects: pure/local.
- `mkc::m_fill` (L108, 7L): tile k of this CTA (k < ns: issued at the start) into slot k % ns; in: const MP& p, MPerm& P, const PSplit& ps, int k, char* sm; out: void; effects: pure/local; calls: bulk_w2s, m_tile, mbar_expect_tx, tile.
- `mkc::stamp_at` (L116, 9L): stamp at; in: const MP& p, int b, int pt; out: void; effects: pure/local; calls: volatile, wall_clock64.
- `mkc::k_mid` (L127, 471L): TM: the window's rows, or (TM > RXT) their bound, the rows then read from p.T; in: CT, 1) k_mid(const __grid_constant__ MP p; out: void __launch_bounds__(CT, 1); effects: launch,sync/wait,file-io; calls: MW, STP, __all_sync, __expf.
- `basalt::kernels::mid_dev` (L623, 7L): mid dev; in: void; out: MidDev&; effects: pure/local; calls: cudaGetDevice.
- Trivial group: `basalt::kernels::type_ok` (L634): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::types_ok` (L636, 6L): Q8_0 has its own instance: all three types Q8_0, not the stamping build; so has the int8-row form; in: const MidChainArgs& a; out: bool; effects: pure/local; calls: type_ok.
- `basalt::kernels::mid_pick_t` (L646, 7L): One kernel per (window rows, projection types) for the projection type triples of the packs, and the generic one (the types picked at run time) for any other; in: int q, int z, int o; out: MFn; effects: pure/local.
- `basalt::kernels::mid_pick_st` (L654, 5L): the stamping instances (bench only): (14, 14, 14) and the generic one; in: int q, int z, int o; out: MFn; effects: pure/local.
- `basalt::kernels::mid_pick` (L660, 9L): a window of more than RXT rows: one instance per type triple, the rows at run time; in: int T, int q, int z, int o, bool st = false; out: MFn; effects: pure/local; calls: mid_pick_st, mid_pick_t.
- `basalt::kernels::MID_FN` (L671, 38L): MID FN; in: mid_chain_init; out: void; effects: alloc,copy,memset,sync/wait,exit/abort,log; calls: basalt::log::error, basalt::log::warn, cudaDeviceGetAttribute, cudaDeviceSynchronize.
- Trivial group: `basalt::kernels::mid_chain_ring_slots` (L711), `basalt::kernels::mid_chain_out_exact` (L717): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::MID_FN` (L722, 11L): MID FN; in: mid_chain_supported; out: bool; effects: pure/local; calls: mid_chain_supported_a3b, mid_dev, types_ok.
- `basalt::kernels::MID_FN` (L734, 45L): MID FN; in: mid_chain; out: void; effects: launch,copy,memset,exit/abort,log,stream; calls: basalt::log::error, const_cast, cudaGetErrorString, cudaGetLastError.

### `src/models/qwen4exp/kernels/native_gdn.cu` (5 functions, 118 lines)

- `basalt::kernels::warp_sum` (L37, 6L): warp sum; in: float value; out: float; effects: pure/local; calls: __shfl_xor_sync.
- `basalt::kernels::step` (L44, 36L): step; in: 128, 2) step(float* __restrict__ state, const float* __restrict__ q, const float* __restrict__ k, const flo...; out: void __launch_bounds__(128, 2); effects: pure/local; calls: expf, size_t, warp_sum.
- `basalt::kernels::valid_span` (L81, 4L): valid span; in: const void* pointer, size_t bytes; out: bool; effects: pure/local; calls: reinterpret_cast.
- `basalt::kernels::overlap` (L85, 4L): overlap; in: const void* a, size_t an, const void* b, size_t bn; out: bool; effects: pure/local; calls: reinterpret_cast.
- `basalt::kernels::native_gdn_step` (L92, 26L): native gdn step; in: float* state, const float* q, const float* k, const float* v, const float* gate, const float* beta, float* ...; out: void; effects: launch,throw,stream; calls: cudaGetErrorString, cudaGetLastError, dim3, float.

### `src/models/qwen4exp/kernels/native_gdn_preprocess.cu` (18 functions, 199 lines)

- `basalt::kernels::warp_sum` (L37, 6L): warp sum; in: float value; out: float; effects: pure/local; calls: __shfl_xor_sync.
- `basalt::kernels::norm_sum` (L43, 8L): norm sum; in: float value, float* sums; out: float; effects: sync/wait; calls: __syncthreads, warp_sum.
- Trivial group: `basalt::kernels::sigmoid` (L51): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::conv_silu` (L53, 16L): conv silu; in: float* __restrict__ history, const float* __restrict__ input, const float* __restrict__ weights, float* __r...; out: void; effects: pure/local; calls: __fadd_rn, expf.
- `basalt::kernels::l2_norm` (L70, 15L): l2 norm; in: float* input, float epsilon, float scale_after; out: void; effects: pure/local; calls: __fmaf_rn, __fmul_rn, norm_sum, rsqrtf.
- `basalt::kernels::beta_sigmoid` (L86, 4L): beta sigmoid; in: float* beta, int count; out: void; effects: pure/local; calls: sigmoid.
- `basalt::kernels::gate_softplus` (L90, 8L): gate softplus; in: const float* __restrict__ alpha, const float* __restrict__ dt, const float* __restrict__ ssm_a, float* __re...; out: void; effects: pure/local; calls: __fadd_rn, expf, log1pf.
- `basalt::kernels::out_norm` (L99, 16L): out norm; in: const float* __restrict__ input, const float* __restrict__ z, const float* __restrict__ gamma, float* __res...; out: void; effects: pure/local; calls: __fmul_rn, norm_sum, rsqrtf, sigmoid.
- `basalt::kernels::valid` (L117, 5L): valid; in: Span span; out: void; effects: throw; calls: reinterpret_cast, std::invalid_argument.
- `basalt::kernels::disjoint` (L122, 5L): disjoint; in: Span a, Span b; out: void; effects: throw; calls: reinterpret_cast, std::invalid_argument.
- `basalt::kernels::count_and_stream` (L127, 4L): count and stream; in: int64_t count, void* stream; out: void; effects: throw; calls: std::invalid_argument.
- `basalt::kernels::norm_geometry` (L131, 5L): norm geometry; in: int64_t rows, int64_t cols, float epsilon, void* stream; out: void; effects: throw; calls: count_and_stream, std::invalid_argument, std::isfinite.
- `basalt::kernels::check_launch` (L136, 4L): check launch; in: void; out: void; effects: throw; calls: cudaGetErrorString, cudaGetLastError, std::runtime_error.
- `basalt::kernels::native_gdn_conv_silu` (L142, 18L): native gdn conv silu; in: float* history, const float* input, const float* weights, float* raw_output, float* silu_output, int64_t ch...; out: void; effects: launch,throw,stream; calls: check_launch, conv_silu, count_and_stream, disjoint.
- `basalt::kernels::native_gdn_l2_norm` (L160, 6L): native gdn l2 norm; in: float* input, int64_t rows, int64_t cols, float epsilon, void* stream; out: void; effects: launch,stream; calls: check_launch, float, l2_norm, norm_geometry.
- `basalt::kernels::native_gdn_beta_gate` (L166, 6L): native gdn beta gate; in: float* beta, int64_t heads, void* stream; out: void; effects: launch,stream; calls: beta_sigmoid, check_launch, count_and_stream, int.
- `basalt::kernels::native_gdn_gate` (L172, 13L): native gdn gate; in: const float* alpha, const float* dt, const float* ssm_a, float* gate, int64_t heads, void* stream; out: void; effects: launch,stream; calls: check_launch, count_and_stream, disjoint, gate_softplus.
- `basalt::kernels::native_gdn_out_norm` (L185, 14L): native gdn out norm; in: const float* output, const float* z, const float* gamma, float* destination, int64_t heads, int64_t cols, f...; out: void; effects: launch,stream; calls: check_launch, disjoint, norm_geometry, out_norm.

### `src/models/qwen4exp/kernels/native_gr_norm.cu` (4 functions, 102 lines)

- `basalt::kernels::norm_warp_sum` (L37, 7L): norm warp sum; in: float value; out: float; effects: pure/local; calls: __shfl_xor_sync.
- `basalt::kernels::weighted_rms_norm` (L45, 32L): weighted rms norm; in: const float* __restrict__ input, const float* __restrict__ gamma, float* __restrict__ output, int n_cols, f...; out: void; effects: sync/wait; calls: __syncthreads, norm_warp_sum, rsqrtf, std::size_t.
- `basalt::kernels::check_pointer` (L78, 4L): check pointer; in: const void* p; out: void; effects: throw; calls: reinterpret_cast, std::invalid_argument.
- `basalt::kernels::native_gr_rms_norm_weighted` (L85, 16L): native gr rms norm weighted; in: const float* input, const float* gamma, float* output, int n_cols, int n_rows, float epsilon, void* stream; out: void; effects: launch,throw,stream; calls: check_pointer, cudaGetErrorString, cudaGetLastError, static_cast.

### `src/models/qwen4exp/kernels/native_gr_postops.cu` (12 functions, 115 lines)

- Trivial group: `basalt::kernels::sigmoid` (L36), `basalt::kernels::scale_zero_bias` (L39): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::down_silu` (L42, 6L): down silu; in: float* lo, int count, float scale; out: void; effects: pure/local; calls: expf, scale_zero_bias, std::size_t.
- `basalt::kernels::pre_gated` (L48, 17L): pre gated; in: const float* __restrict__ xn, float* __restrict__ gate, float* __restrict__ mixed, int n_embd, int hc, floa...; out: void; effects: pure/local; calls: __fadd_rn, __fmaf_rn, __fmul_rn, constexpr.
- `basalt::kernels::post` (L65, 10L): post; in: const float* residual, const float* __restrict__ block_out, const float* __restrict__ inject, float* output...; out: void; effects: pure/local; calls: __fmaf_rn, int, scale_zero_bias, sigmoid.
- `basalt::kernels::check_pointer` (L75, 4L): check pointer; in: const void* p; out: void; effects: throw; calls: reinterpret_cast, std::invalid_argument.
- `basalt::kernels::check_shape` (L79, 4L): check shape; in: int n, int hc; out: void; effects: throw; calls: max, std::invalid_argument, std::uint64_t.
- Trivial group: `basalt::kernels::blocks` (L83): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::check_launch` (L84, 5L): check launch; in: void; out: void; effects: throw; calls: cudaGetErrorString, cudaGetLastError, std::runtime_error, std::string.
- `basalt::kernels::native_gr_down_silu` (L91, 6L): native gr down silu; in: float* lo, int hc_lr, int hc, void* stream; out: void; effects: launch,stream; calls: blocks, check_launch, check_pointer, check_shape.
- `basalt::kernels::native_gr_pre_gated` (L97, 10L): native gr pre gated; in: const float* xn, float* gate, float* mixed, int n_embd, int hc, bool fused_layer, void* stream; out: void; effects: launch,stream; calls: blocks, check_launch, check_pointer, check_shape.
- `basalt::kernels::native_gr_post` (L107, 8L): native gr post; in: const float* residual, const float* block_out, const float* inject, float* output, int n_embd, int hc, void...; out: void; effects: launch,stream; calls: blocks, check_launch, check_pointer, check_shape.

### `src/models/qwen4exp/kernels/native_moe.cu` (11 functions, 338 lines)

Issues: F11 (validation drift, plan deref), F14 (kind trust).

- `basalt::kernels::combine` (L36, 18L): combine; in: const float* __restrict__ parts, const float* __restrict__ weights, const float* __restrict__ shared, float...; out: void; effects: launch; calls: int64_t, pdl_launch_dependents, pdl_wait.
- `basalt::kernels::valid_span` (L54, 4L): valid span; in: const void* p, size_t bytes; out: bool; effects: pure/local; calls: reinterpret_cast.
- `basalt::kernels::overlap` (L58, 4L): overlap; in: const void* a, size_t an, const void* b, size_t bn; out: bool; effects: pure/local; calls: reinterpret_cast.
- `basalt::kernels::native_moe_combine` (L63, 17L): native moe combine; in: const float* parts, const float* weights, const float* shared, float* output, int64_t n_embd, int64_t k, vo...; out: void; effects: launch,throw,stream; calls: combine, cudaGetErrorString, cudaGetLastError, int.
- `basalt::kernels::native_moe_combine_multi` (L80, 9L): native moe combine multi; in: const float* parts, const float* weights, const float* shared, float* output, int64_t n_embd, int64_t k, in...; out: void; effects: launch,throw,stream; calls: cudaGetErrorString, cudaGetLastError, dim3, int.
- `basalt::kernels::sh_mul` (L94, 9L): The shared expert's per-token gate as its own kernel applied it: a separate IEEE product, never fused into the sum; in: float a, float b; out: float; effects: pure/local; calls: __fmul_rn, asm.
- `basalt::kernels::dm_combine_kernel` (L103, 30L): dm combine kernel; in: const float* __restrict__ parts, const float* peer_rows, const float* cpu_rows, const DmPlan* __restrict__ ...; out: void; effects: sync/wait; calls: __fadd_rn, __ldcv, __nanosleep, __syncthreads.
- `basalt::kernels::ld_acquire_gpu` (L133, 9L): ld acquire gpu; in: const unsigned* p; out: unsigned; effects: sync/wait; calls: __hip_atomic_load, const_cast, volatile.
- `basalt::kernels::st_release_gpu` (L142, 7L): st release gpu; in: unsigned* p, unsigned v; out: void; effects: sync/wait; calls: __hip_atomic_store, volatile.
- Trivial group: `basalt::kernels::dm_combine4_on` (L273): accessor/constant/forwarding one-liners; in/out as named; effects: pure/local.
- `basalt::kernels::dec_moe_combine` (L276, 62L): dec moe combine; in: const float* parts, const float* peer_rows_m, const float* cpu_rows_m, const DmPlan* plan, const float* wei...; out: void; effects: launch,throw,stream; calls: block, cudaGetErrorString, cudaGetLastError, cudaLaunchKernelEx.

## Coverage footer

- Scope: subsystem `engine/models/qwen4exp`, 3,237 functions / 284 files in `docs/codegraph/functions.jsonl`.
- Boundary: files sorted alphabetically by repo-relative path; this batch is the **first 142 files**
  (`include/basalt/models/qwen4exp/decode/dflash2.hpp` … `src/models/qwen4exp/kernels/native_moe.cu`),
  **1,569 functions** (911 C++, 658 CUDA), 45,406 file lines. Every in-scope function is named above
  (trivial ones grouped, names/lines preserved); generator verified 0 missing names.
- Not reviewed: second half (142 files / 1,668 functions, starting
  `src/models/qwen4exp/kernels/native_ple_postops.cu`), including `ngram.cpp`, `ple*.cu`, load/prefill/serve
  implementations — PLE table-access bounds (F27) and geometry-fill validation (F7) can only be closed there.
- Method: static reading only; no build/run/sanitizer. Cross-file traces for MoE routing/expert loading,
  PLE staging, KV/attention sizing, MTP/dflash2/dmtp speculative paths, HIP vs CUDA branches; pattern scans
  for bare cuda/hip calls (252), `(void)`-discarded errors (66), aborts/exits, spins, casts.
- Findings: 28 (3 High, 20 Medium, 5 Low), each with file:line, quoted code, impact, fix, and the exact
  unverified test that would settle it.

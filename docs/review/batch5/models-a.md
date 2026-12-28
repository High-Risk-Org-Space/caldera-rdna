# Batch 5c — model families A: inkling2 / deepseek41 / hy4flash

Static, read-only review. No builds, no GPU runs, no tests executed; every
"test" below is a proposed, unverified check. Inventory source:
`docs/codegraph/functions.jsonl` in the reviewed repo.

## Coverage

| Subsystem | Functions inventoried | Function-body lines (inventory) |
|---|---:|---:|
| engine/models/inkling2 | 1157 | 26770 |
| engine/models/deepseek41 | 958 | 18852 |
| engine/models/hy4flash | 618 | 12028 |
| **Total** | **2733 / 2733** | **57650** |

Method, stated plainly: every one of the 2733 function bodies was extracted
from the inventory ranges and machine-scanned line by line for the focus
patterns (bare `cuda*` statements: 285 functions; kernel launches: 134;
`reinterpret_cast`: 190; clamp/min/max: 389; NaN/Inf handling: 56;
fallback wording: 20; warp intrinsics, HIP branches, division/modulo,
int-width size arithmetic). Host runtime paths (pack parsing, adapters,
context policy, model plan/attach, session KV save/restore/ensure, logits/
history/logprobs, drafters, CPU experts, Engram, vision, pretokenizers) and
kernel wrappers/guards were then read manually, including same-name copied
functions diffed across the three families (239 names exist in >1 family).
The per-file inventory at the end lists every function by name with its
machine flags; it is not a claim that each kernel body's arithmetic was
re-derived — deep kernel math (MMA fragment layouts, softmax/top-k
reductions) was checked for bounds, guards, divergence and error handling,
not re-proven numerically. Parity/test functions are inventoried and were
scanned, but findings concentrate on runtime code; test-only issues are
labelled as such.

Severity: High = plausible memory unsafety / wrong-device or OOB access from
pack, parked-conversation, or caller input; Medium = silent wrong result,
lost error, or unbounded resource use; Low = robustness/consistency.

## Cross-family divergence summary (fix in one, missing in another)

- Pack tensor/expert/Engram bounds: deepseek41 validates section bounds;
  inkling2 and hy4flash do not (F1, F2).
- `copy_logits` row bound: hy4flash + inkling2 have it, deepseek41 does
  not; copy-result check: deepseek41 + inkling2 have it, hy4flash does not
  (F5).
- `set_history` argument guard: hy4flash only (F6).
- `resample_row` row bound: hy4flash + inkling2 only (F6).
- KV `save_cells` positions bound: hy4flash + inkling2 only; restore size
  validation: hy4flash + inkling2 only (F4).
- Pretokenizer code-point table guard: hy4flash only (F12).
- `--suffix-draft` clamped at 0: deepseek41 + hy4flash, not inkling2 (F11).
- Kernel launch-error `check()`: inkling2 systematically, deepseek41 in
  some files, hy4flash kernel files never (F8).
- Context-past-native refused at flag time: deepseek41 only; hy4flash and
  inkling2 only at plan time (F11).
- Draft token-id validation at `draft_end`: inkling2 truncates at first
  invalid id; deepseek41/hy4flash copy unchecked (F14).

## Findings

### F1 High / bounds+overflow / inkling2+hy4flash pack tensor & expert ranges unvalidated (deepseek41 fixed)

- `src/models/inkling2/pack.cpp:152` QUOTED: `r.bytes = (uint64_t) num_or(t.get("bytes"), 0);`
  and `:165` `r.offset = sec->offset + off->u64();` — no check that
  offset+bytes stays inside the named section, no overflow check on the
  addition, and `bytes` arrives via `double` (negative or >2^53 values
  convert implementation-defined/UB-adjacent and lose precision). Shape
  entries are taken as `dd.u64()` unchecked. hy4flash is the same shape:
  `src/models/hy4flash/pack.cpp:159` / `:172`, additionally without
  inkling2's `off->type != Json::Type::Int` check (`off->is_number()` only,
  so a fractional offset truncates through `u64()`), and without an
  `is_object` check on the tensor entry.
- Expert layout: inkling2 `pack.cpp:185`
  `p.experts[(size_t) l] = {(int) gu, (int) dt, off, by};` and hy4flash
  `pack.cpp:199` accept any `off`/`by` with no bound against
  `experts_range`, and neither checks the experts section exists.
  deepseek41 does all of this: `pack.cpp:207`
  `if (rel_off > sec->bytes || r.bytes > sec->bytes - rel_off)`, expert
  offset/blob bounds at `:260-263,288,330`, missing-section refusal at
  `:220`, tensor type validation at `:139-174`, vocab `INT_MAX` guard at
  `:130` (inkling2 `pack.cpp:85` and hy4flash `pack.cpp:111` cast
  `t->count` to `int` unguarded).
- Impact: a malformed/corrupt pack in inkling2/hy4flash makes loaders read
  outside the section (wrong weights silently, or OOB file/device reads
  downstream where sizes are trusted, e.g. hy4flash `model.cpp` plan
  `embd_.resize(t.bytes)` and per-tensor `cudaMalloc(&d.ptr, d.bytes+past)`
  with `past` addition also unchecked).
- Fix: port deepseek41's checks (Int-typed offset/bytes, section bound,
  experts-range bound + existence, vocab cap) to both packs; read byte
  counts as integers, not `double`.
- Unverified test: mutate a pack's tensor offset/bytes and experts.layout
  `off`/`by` past the section; expect clean refusal in all three families.

### F2 High / bounds / hy4flash Engram rows not bounded by section; token-map size unchecked in both Engram families

- `src/models/hy4flash/pack.cpp:221-224` sets `e.rows = rj->u64()` etc.
  with geometry checks at `:233-237`, but never `rows * row_bytes <=
  sec->bytes`. deepseek41 has it: `pack.cpp:373`
  `if (e.rows > sec->bytes / (uint64_t) e.row_bytes)`. hy4flash plan then
  opens the table at `e.rows * (uint64_t) e.row_bytes` (`model.cpp` plan),
  so a lying pack reads past the section/file.
- Neither family checks `token_map.size()` against `n_vocab`, duplicate
  Engram layers, or negative token-map values; only `pad_token_id` range
  is checked (deepseek41 `pack.cpp:418`, hy4flash `pack.cpp:256`).
  Negative mapped ids flow into the hash as huge `uint64_t`
  (deepseek41 `engram_hash.cpp:60,69`; hy4flash `engram.hpp:42,45`) —
  hash-only, but the resulting row id is cast to `int32_t`/`uint32_t`
  (deepseek41 `engram_hash.cpp:77`) with no check that
  `offset + prime` fits, so a pack with `rows > 2^31` wraps row ids.
- Fix: section bound in hy4flash; token-map size == vocab (or >=), layer
  uniqueness, mapped-id range, and row-id width check in both.
- Unverified test: Engram rows exceeding section; token_map shorter than
  vocab; expect refusal.

### F3 Medium / overflow+silent-truncation / geometry parsed through `double`→`int` in all three packs

- All three use `auto u = [&](const char* k, double d = 0) { return (int) num_or(...); }`
  (inkling2 `pack.cpp:53`, deepseek41 `pack.cpp:82`, hy4flash
  `pack.cpp:75`). A geometry value > INT_MAX, NaN, or fractional is UB /
  silent truncation before any range check runs. Same for
  `context_length = (int64_t) num_or(...)` in all three and inkling2
  `ints()` (`pack.cpp:23`, drafter target layers).
- Unbounded fields that survive validation: inkling2 `loop_passes`
  (only `>= 1`; `loop_visits` at `pack.cpp:29-36` then builds
  `passes * (end-start)` visits with int arithmetic
  `layers + (p - 1) * (end - start) + (l - start)` — overflow/huge
  allocation from pack input), `gate_rank`, `n_layers` (bounded only by
  the `swa` array length), softcap/eps floats (NaN accepted);
  deepseek41 `n_head/head_dim/rope_dim/q_lora/window/o_groups/idx_*`,
  `sinkhorn_iters`, `n_shared` upper bound, clamp NaNs, and
  `compress_ratio`/`clamp_*` silently truncated or padded by `resize`
  (`pack.cpp:126-128`); hy4flash `heads/swa/indexed` silently truncated
  by `resize` (`pack.cpp:120-122`), `idx_heads` unbounded.
- Impact: corrupt pack → UB cast, huge allocation, or a geometry the
  kernels were not built for reaching runtime instead of a load refusal.
  (Inkling2 drafter geometry *is* re-validated downstream:
  `dspark.cpp:148-157`, `dflash2.cpp:138-149` — good; the main geometry
  gaps above are not.)
- Fix: parse integers as integers with range checks per field; cap
  `loop_passes`/visits; reject NaN eps/softcaps/clamps; error instead of
  resize-truncate on length mismatch.
- Unverified test: geometry values 2^31, NaN eps, loop.count=10^9,
  over-long compress_ratio; expect refusal, no huge allocation.

### F4 High / KV bounds / deepseek41 save/restore cells unvalidated (hy4flash+inkling2 fixed)

- Save: hy4flash `session.cpp:1725` and inkling2 `session.cpp:1410` both
  `if (positions < 0 || positions > backed_) return ...Error`. deepseek41
  `session.cpp:823-832` `save_cells` has no positions check, and
  `ops_kernels.cpp:319-346` `save_cache` computes
  `rows = ctxp::cache_rows(positions, ratio)` (`context_policy.hpp:55`
  `(uint64_t) positions / (uint64_t) ratio + 1` — negative positions
  become huge) then resizes host buffers and copies that many bytes from
  device. Also `lat_b_ % (uint64_t) ratio` divides by zero if a
  cache-owning layer ever has ratio 0.
- Restore: hy4flash `session.cpp:1777-1780` and inkling2
  `session.cpp:1452-1454` validate format/cells and
  `kv[i].k.size() < k_bytes` and copy exactly the needed bytes.
  deepseek41 `ops_kernels.cpp:352-374` `restore_cache` validates only
  `page_size`/`format`, then copies `from.size()` bytes
  (`:363` `return from.visit(0, from.size(), ...)`) into the device cache
  — a parked conversation with oversized buffers writes past the cache
  allocation. Extra trailing entries are silently ignored (inkling2
  checks `i != kv.size()`; hy4flash also does not).
- All three: validation and copying are interleaved per layer, so a
  failure mid-restore leaves a partially restored cache while reporting
  error; stream syncs before save/restore are unchecked
  (`cudaStreamSynchronize` bare in all three).
- Fix: port the hy4flash/inkling2 guards to deepseek41 (positions bound,
  cells/size validation, copy exactly `rows*row_bytes`, trailing-entry
  check); validate all entries before copying any; check syncs.
- Unverified test: save/restore with positions -1, > backed, and an
  oversized parked buffer; expect refusal and unchanged caches.

### F5 High / bounds+unchecked-error / copy_logits divergence

- deepseek41 `session.cpp:922-929`: no row bound at all before
  `logits_ + (size_t) row * g_.n_vocab` (negative/huge row → OOB device
  read copied to caller buffer), and `cudaStreamSynchronize(st)` at
  `:925` unchecked. hy4flash `session.cpp:1836` and inkling2
  `session.cpp:961` both bound `row` against the last window.
- hy4flash `session.cpp:1838` discards the copy result:
  `basalt::core::device_copy(out, logits_ + (size_t) row * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost);`
  then returns success — stale/unwritten logits presented as valid.
  deepseek41 `:926` and inkling2 `:962` check `!= cudaSuccess`.
- None of the three checks `out != nullptr`.
- Fix: combine both guards in all three (row bound + checked copy + null).
- Unverified test: row -1 / row == last_rows / null out per family.

### F6 Medium / bounds / set_history, resample_row, row_logprobs divergence

- `set_history`: hy4flash `session.cpp:1794`
  `if (n < 0 || (n > 0 && tokens == nullptr))` guards; deepseek41
  `session.cpp:860` and inkling2 `session.cpp:968` do bare
  `hist_.assign(tokens, tokens + n);` — negative `n` or null+positive is
  UB. History token ids themselves are not range-checked in any family
  (they later index embedding/Engram paths; Engram hashes guard, embedding
  rows guard in deepseek41/hy4flash `embedding_row`, but history is also
  fed to kernels).
- `resample_row`: hy4flash `session.cpp:1813` and inkling2
  `session.cpp:903` bound the row; deepseek41 `session.cpp:883` does not
  before indexing logits.
- `row_logprobs`: deepseek41 `session.cpp:908` bounds against
  `kMaxWindow`, not the last window's row count (stale logits for rows
  never produced; hy4flash `:1844`/inkling2 `:920` use last-rows).
  All three: `row0 + n` int overflow, `picks`/`out` null unchecked,
  `top` unchecked. hy4flash `:1848,1850` discards both `cudaMemcpyAsync`
  results (only the final sync is checked, so an invalid-argument copy
  failure that is not sticky is lost); inkling2 checks the second copy +
  sync but not the first (`:923` vs `:925`); deepseek41 checks both
  (`:913,916`).
- Fix: one shared guard set; check every copy.
- Unverified test: negative n, null tokens, row past last window,
  row0+n overflow.

### F7 Medium / overflow / context planning arithmetic

- deepseek41 `context_policy.hpp:91-104`: `cache_bytes`/`workspace_bytes`
  multiply `(uint64_t) positions` by row bytes with no overflow check;
  `plan_context` (`:116-142`) bounds `requested` only by `native`, which
  comes from pack `context_length` (double-parsed, F3) — a huge native +
  huge `--max-context` wraps `need` small and passes the half-free-memory
  refusal. `cache_rows` (`:55`) divides by `ratio` unguarded (callers
  guard `r > 0` in `cache_bytes`, but `ops_kernels.cpp:331,1569` rely on
  cache-owning layers having ratio != 0).
- hy4flash `context_policy.hpp:167-174` same unchecked products, but
  `plan_context` only sizes the elastic base (`:196`
  `base = min(requested, kElasticKvBase)`), so the wrap needs a huge
  `sparse_layers` instead; a huge accepted context still reaches session
  allocation arithmetic. `ring_bytes`/`cache_bytes` cast signed
  `window`/`sparse_layers`/`positions` to `uint64_t` unguarded.
- inkling2: `spill.hpp:100` `kept_positions` —
  `(need + step - 1) / step * step` divides by `step` unguarded and
  overflows before the `min(context, ...)` clamp; `resume_trims` (`:108`)
  `2 * keep` overflows; `session.cpp:1090` `ensure_positions` computes
  `(positions + kv_step() - 1) / kv_step() * kv_step()` before clamping
  to context (hy4flash `session.cpp:4923` and deepseek41
  `ops_kernels.cpp:509` refuse `positions > context` first — inkling2
  relies on the final `positions > backed_` check at `:1180`, after the
  overflowing arithmetic and after mapping). `kv_step()` (`:1196`)
  divides by `cell_bytes()` unguarded. `caches.hpp:15` `visit_cells`
  `min(window, context) + kDecodeRows` unguarded sign/overflow.
  `CopyLayout::bytes/pages` (`spill.hpp:77-78` in-file numbering:
  `bytes()`/`pages(m)`) divide by `gran` unguarded and `pages(m)` indexes
  `end[m-1]` with no `m <= end.size()` check.
- Fix: checked/saturating arithmetic in the three policy headers; refuse
  `positions > context` up front in inkling2 like the other two.
- Unverified test: plan_context with native/requested near 2^62;
  kept_positions step 0; ensure_positions(INT64_MAX).

### F8 Medium / unchecked errors / kernel launch checking is family-dependent

- inkling2 kernel files define `check()` (`cudaGetLastError` → throw) and
  call it after launches (e.g. `kernels/ops.cu`, `glue.cu`, `attn.cu`).
  deepseek41 has `check_launch` in `attn_index.cu:161`, `attn_mqa.cu:575`,
  `dspark_kernels.cu:406`, but `ops.cu` (9 launches), `attn_out_grouped.cu`
  (8, one inline check), `prefill_ffn.cu` (5), `q_path.cu`, `engram.cu`,
  `attn_dense.cu` launch unchecked. hy4flash kernel files
  (`kernels/ops.cu` 17 launches, `mla.cu` 9, `indexer.cu` 9,
  `dfly_kernels.cu` 5) contain no `cudaGetLastError` at all; wrappers
  only `cudaStreamSynchronize(nullptr)` unchecked when `stream` is null
  (e.g. `indexer.cu:651,657,665`), and do nothing for a real stream.
- Consequence: an invalid launch (grid too large, smem too large,
  bad argument) in hy4flash/deepseek41-ops is silently dropped or surfaces
  later at an unrelated sync with no attribution; in graph capture it can
  poison the graph. Related: hy4flash `mla.cu` `attend_impl` ignores
  `cudaFuncSetAttribute` failure before launching with
  `mma_smem<2>()` dynamic smem — the launch then fails unchecked and
  attention output is stale.
- Also unchecked everywhere (285 functions contain a bare cuda statement):
  `cudaMemset` in alloc helpers (inkling2 `dflash2.cpp:490,984`,
  `dspark.cpp:494,1230`, `model.cpp:353,874`; deepseek41
  `attn_batch.cpp:387`, `dspark.cpp:230`, `ops_kernels.cpp:150,407-408`)
  — a failed memset leaves uninitialized device memory that later reads
  as data; `cudaMemcpyAsync` for draft ids/conf/meta (inkling2
  `dflash2.cpp:762-763,802,1142,1243-1244`, `dspark.cpp:816-817,921,931`,
  deepseek41 `dspark.cpp:562-563,585-586,694-698,835-840`) — failures
  surface only if a later checked sync happens to catch them;
  `cudaEventRecord`/`cudaStreamWaitEvent` pairs that order cross-card
  work (inkling2 `session.cpp:1711-1713,1778-1779,1982-1988`,
  `prompt.cpp:575-577,589-594`; deepseek41 `dspark.cpp:592-593,1098-1103`)
  — a failed wait is a cross-stream race, not just a lost error;
  `cudaSetDevice`/`cudaGetDevice`/`gpu_mem_info` in plan paths
  (inkling2 `model.cpp:259,336,348,458,544-552` vs the checked
  `attach` at `:1258`; hy4flash local `OnDevice` `model.cpp:230-238`
  `(void) cudaSetDevice(dev_)`, and plan `cudaGetDevice(&device_)`
  unchecked in all three models) — work can land on the wrong card.
- Fix: adopt inkling2's `check()` in hy4flash/deepseek41 kernel wrappers;
  check memset/copy/event/device calls on host paths, or document the
  later checked sync that covers each site.
- Unverified test: force an invalid launch config / smem request per
  family; expect an attributed error, not stale output.

### F9 Medium / HIP-CUDA divergence / wave32 and fragment-layout assumptions

- All three families hard-assume 32-lane warps: `__shfl_*_sync(0xffffffffu, ...)`
  reductions `for (m = 16; m; m >>= 1)` throughout (inkling2
  `kernels/attn.cu:69,74`, `ops.cu:32`, `glue.cu:51`, `prep.cuh:16,21`;
  deepseek41 `attn_dense.cu:15`, `dspark_kernels.cu:68`; hy4flash
  `mla.cu`/`ops.cu` `block_sum`), `__syncwarp()`, `__ballot_sync`,
  `__match_any_sync` (deepseek41 `attn_index.cu:905`, hy4flash
  `indexer.cu:478,603`). Correct only while HIP builds force wave32
  (gfx11/gfx12); nothing in these files asserts it, so a wave64 target
  (gfx9-class) would silently compute wrong reductions/top-k. Add a
  compile-time wave-size assert per kernel file.
- HIP branch density is very uneven: inkling2 has ~95
  `__HIPCC__`/`__gfx*`/`BASALT_HIP_*` sites (gfx11 vs gfx12 WMMA fragment
  paths in `attn.cu`, `attn_prompt.cu`, `prompt_ops.cu`, `glue.cu:447,556`),
  deepseek41 ~11, hy4flash ~3. Specific risks:
  inkling2 `attn.cu:131-152` `unpack16_fp8` uses
  `__builtin_amdgcn_cvt_pk_f32_fp8` only on gfx1200/1201 and falls back
  to `__nv_fp8x2_e4m3` types on other HIP targets — E4M3 NaN/overflow
  semantics differ between the AMD builtin and the NV type, so fp8 KV
  decode can differ by target; `attn_cp_wait`/`attn_cp_commit`
  (`attn.cu:108-121`) are no-ops on HIP, relying on
  `cp_sync_masked_16` being fully synchronous (shared helper, outside
  scope — unverified); `glue.cu:447` excludes the RMAX==16 fast path on
  gfx11 only, so gfx11 takes the generic path while gfx12/CUDA take
  hand-reduced paths — three numerically different reduction orders for
  the same op, with parity tests needing per-target coverage.
  deepseek41 `attn_index.cu:305` and inkling2 `attn.cu:1853` use
  `__cluster_dims__` (CUDA clusters) — HIP handling is in shared headers,
  unverified here. hy4flash `ops.cu:145` gates a path on
  `__CUDA_ARCH__ >= 900` with `!defined(__HIPCC__)` — HIP always takes
  the other branch; `ops.cu:118-119` spin-waits with `__nanosleep` +
  `__threadfence_system` (inkling2 `ops.cu:473,503` similar) — no
  timeout, so a missed producer hangs the kernel on either platform.
- Fix: wave-size static asserts; per-target parity for fp8 unpack and
  glue reductions; timeout/abort word on spin-waits (inkling2 CPU-expert
  bell has an abort word; these do not).
- Unverified test: build/run parity suites on gfx11, gfx12, and CUDA;
  compare fp8-KV and ctrl-down outputs bit/tolerance-wise.

### F10 Medium / expert bounds / router and expert-id trust

- inkling2 `kernels/ops.cu:982-1000` `router_select_plan` throws unless
  `n_expert == 128 && rows * k <= kMaxPairs && k <= 16`, but `rows * k`
  is int arithmetic (overflow before the check for huge rows), `k <= 0`
  is not refused (kernels then write `start[]`/`n_groups` from empty
  selections and read uninitialized `sid[]` in the multi-row kernel),
  and `logits`/`bias`/output pointers are unchecked. Caller guards
  `n_expert == 128` (`session.cpp:1834,1848`); pack allows
  `n_expert` up to 512 (`pack.cpp:92`), so non-128 packs depend entirely
  on the shared `moe_plan` path. NaN handling is good here (sigmoid NaN
  → 0, biased NaN → -inf, `ops.cu:763-766,873-876`) — check the shared
  router used by deepseek41/hy4flash does the same (outside scope).
- Expert ids from device routing are trusted by grouped kernels in all
  three families; host-side consumers that do guard show the pattern is
  known: inkling2 `cpu_experts.cpp:151,170` (`e >= 0 && e < n_expert`),
  `prompt.cpp:383,1134`, hy4flash `session.cpp:3911,4387`
  (`e < 0 || e >= NE` / `e >= g_.n_expert`). Unguarded spots:
  hy4flash `session.cpp` `plan_away` indexes `by_off[e+1]` for
  `e < n_expert` assuming `by_off.size() == n_expert+1`;
  `prepare_away`/`away_of` divide by `g_.n_expert` (pack-guarded > 0);
  deepseek41 `dspark.cpp:884` guards kept-expert ranking (good) but
  `draft_end` copies token ids unvalidated (F14).
- `heat_fold` (inkling2 `ops.cu:675-678`) launches `<<<visits, 64>>>`
  with no validation of visits/rows/k/n_expert; tally indexing trusts
  ids. `expert_prefetch` (`ops.cu:730-734`) validates n/bytes and throws
  (good) — the inconsistency is the point.
- Fix: validate k/rows with 64-bit products in router wrappers; assert
  expert-id range in grouped-kernel entry or prove router output range
  per family.
- Unverified test: router_select_plan with k=0/-1, rows near INT_MAX/k;
  grouped experts with an out-of-range id (fault-injection build).

### F11 Low-Medium / fallbacks+flags / silent degradation and atoi parsing

- All numeric flags use `std::atoi` (deepseek41 `adapter.cpp:87-93`,
  inkling2 `dspark.cpp:1537-1540`, hy4flash `dfly_meta.cpp:168-170`,
  `adapter.cpp:131`): non-numeric → 0 silently (`--spec abc` = spec
  off), overflow is UB, trailing junk ignored. inkling2
  `dspark.cpp:1540` `o.suffix_draft = std::atoi(...)` lacks the
  `std::max(0, ...)` the other two have. Negative `--spec` is nowhere
  refused; it is treated as off by `spec >= 2` checks. Deepseek41
  `--diag-drafter-gpu` and hy4flash `--diag-rows` are unbounded.
- Silent fallbacks: spec downgraded with only a warning when the pack
  lacks a drafter (all three `finish_flags`); deepseek41
  `adapter.cpp:142` `if (!meta) return std::nullopt;` — flag validation
  silently skipped if meta fails to load (load fails later, but route
  flags were already finished against `used = 0`); hy4flash
  `adapter.cpp:58-63` tool/reply grammar falls back to the default
  `:opensource` suffix if `tokenizer/vocab.json` is missing/malformed —
  tool parsing then silently never matches; inkling2 plan silently
  reduces session count to what fits (`model.cpp:614-619`, warning
  only); hy4flash `model.cpp` attach falls back from paired Q8_0
  packing to standalone on OOM (commented, benign); graph-capture
  failure falls back to ungraphed execution with a warning (inkling2
  `dspark.cpp:845`, `dflash2.cpp:782` — correct re-execution semantics:
  captured stage did not run; but a failed `cudaGraphLaunch` also
  re-executes the stage, which is only safe if the launch truly did
  not run).
- hy4flash `--kv f32` is accepted (`adapter.cpp:146`) but the error
  message says only fp16/fp8; f32 is handled in plan (`model.cpp:414`)
  but `context_policy` cache_bytes has no f32 row size, so context
  sizing undercounts f32 caches (split_spec does account f32:
  `model.cpp:248,261`).
- Fix: strict integer parsing with range checks; clamp suffix_draft in
  inkling2; make grammar-suffix fallback loud; account f32 in
  hy4flash context policy or refuse it.
- Unverified test: `--spec abc`, `--spec 99999999999999999999`,
  `--suffix-draft -5` per family; hy4flash `--kv f32` context sizing.

### F12 Medium / bounds / pretokenizer + vision input trust

- deepseek41 `pretok_joyai.cpp:100` `fl.push_back(table[c]);` — hy4flash
  `pretok_hy4.cpp:137` guards `c < 0x110000 ? table[c] : 0`. If
  `decode_cp` ever returns >= 0x110000 (invalid sequences), deepseek41
  reads OOB. Both loop `i += len` trusting `decode_cp` never returns
  `len == 0` (infinite loop) and `text != nullptr` when `size > 0`.
- inkling2 `vision.cpp` `encoder_input`: `alpha[i]` and `src.rgb[i*3+c]`
  indexed for `src.w * src.h` pixels with no check that `alpha`/`rgb`
  are that large; `plan_image` `(w + kCell - 1) / kCell` overflows for
  w near INT_MAX. hy4flash `vision.cpp:34-41` token ids cast from
  `double` with no vocab range check. deepseek41 `vision/plan.cpp`
  `align_up`/`block_tokens` int overflow for huge w/h, min_pixels
  rescale cast overflow; `image_patches` does guard src size (good) but
  trusts `fit.rgb` size from the resize helper.
- Fix: port hy4flash's table guard; validate image buffer sizes and
  token-id ranges; 64-bit plan arithmetic.
- Unverified test: invalid UTF-8 sequences, alpha shorter than image,
  w = INT_MAX.

### F13 Medium / concurrency+lifetime / inkling2 CPU experts doorbell

- `cpu_experts.cpp` `serve()`/`quantize()`/`run()`: layer and rows come
  from the bell shape word (`quantize((int)(w >> 8 & 0xffu), (int)(w >> 16))`)
  with no bound check — `fmt[layer]`, `acts[r]` (sized `kBatchRows`),
  `jobs[]`, `kind[]`, `ids[]` are indexed on trust. `make()` caps
  `n_layers <= 64` and `n_used * kBatchRows <= kMaxPairs`, but
  `rows()`/`start()`/`finish()` do not validate `l`/`rows` against
  those caps. `run()` divides `p / k` (k = n_used, pack-guarded >= 1)
  and job count `n` can reach `rows * k` only if rows is in range.
- A rows publication is matched to a ring visit by counter only
  (`pub == taken`); a stale publication for a different layer/shape
  would skip quantization for the visit actually taken.
- Exceptions on the doorbell thread (`run`/`quantize`/pool) terminate
  the process; `peer_failed` sets the abort word (good) but a CPU-side
  throw has no equivalent. Destructor syncs the stream unchecked and
  does not set the abort word before joining the server thread; the
  global `g_owner`/`g_abort`/`release_gpu_fn` registration is
  overwritten by a second instance with no refcount.
- Fix: validate layer/rows at `rows/start/finish` and in `serve`;
  include shape in the publication match; catch in `serve` and set
  abort; refcount or refuse a second instance.
- Unverified test: rows > kBatchRows, layer >= n_layers, second
  CpuExperts instance, peer failure mid-visit.

### F14 Medium / drafter bounds / draft_begin/end trust

- inkling2 `dflash2.cpp` `draft_begin`: silent `return {}` (plain
  decode, no log) when pos is out of the backed range; `anchor` not
  vocab-checked before embedding lookup in the kernel; `meta_h_[1] =
  (int32_t) pos` truncates (bounded by backed cells in practice).
  `draft_end` validates ids (truncates at first invalid — good) but not
  `ids`/`conf` null or `max_n < 0`.
- deepseek41 `dspark.cpp:1052-1148`: `draft_begin` clamps n_out and
  validates window + anchor via `embedding_row` (good), but
  `m[t] = (int32_t)(pos + t)` truncates pos; `draft_end` copies
  `out.token[i]`/`conf` with no vocab/finite check and ignores
  `cudaEventElapsedTime` results. Graph launch failure is an error
  (`:863`, good) unlike inkling2's fallback.
- hy4flash `dfly.cpp:631-663`: `draft_begin` indexes
  `cache[w_->dims.kv_layers[i]]` with no cache-size check, `anchor`
  unchecked, silent plain-decode return when no tap row; diag-dump
  path ignores `device_copy`/`fwrite` results and sizes a host buffer
  by `(size_t) pos * kDflyRowWidth * 2`. `draft_end` trusts
  `made <= kDflyDrafts` from the runner and copies
  `n = min(max_n, made)` entries — negative `max_n` makes `n` negative
  into `std::copy`.
- Engram guard returns leave outputs uninitialized in both families:
  deepseek41 `engram_hash.cpp:32-39` returns without writing `out`;
  hy4flash `engram.hpp:17-28` sets `valid = 0` but leaves `ids`
  untouched — callers still issue those ids to the reader
  (hy4flash `session.cpp` `issue_engram_layer`), so uninitialized row
  ids are read (masked by valid=0 only at apply time).
- Fix: validate anchor/cache/max_n; zero-fill Engram outputs on guard
  return; log silent draft skips at debug level.
- Unverified test: anchor = vocab, max_n = -1, cache vector short,
  Engram e out of range with poisoned ids buffer.

### F15 Low / misc correctness

- deepseek41 `context_policy.hpp:64-81` `choose_drafter_card`:
  `base_no_drafter + drafter` additions can wrap, making an infeasible
  card look feasible; `mean_expert_slot_bytes` sums unchecked.
  hy4flash `model.cpp` `expert_stride`: `std::lcm(unit, ts)` and
  `(blob + unit - 1) / unit * unit` unchecked; `tensor_layer` parses
  `blk.<digits>.` into `int l = l * 10 + ...` with overflow on long
  digit strings (all families have this pattern; deepseek41 pack
  type-validator parses digits without accumulating — safer).
  `split_place` in hy4flash (`model.cpp:317`) indexes `devices[1]` and
  `cut.first[1]` unchecked and can move the cut past the driver's
  approval (re-counted, good) but `split_spec_.layer[l]` assumes the
  spec was built for the same layer count. deepseek41 `split_place`
  (108 lines) is the most defensive of the three; inkling2's is 9 lines
  and delegates — verify the delegate enforces the same invariants.
- `meta.hpp` (all three): `describe_meta` casts `key_u` (uint64) to
  int64 unchecked; hy4flash subtracts nextn layers possibly negative.
  `validate_meta` checks presence/non-zero only — a pack can pass
  validate/describe and fail plan, which is fine, but describe values
  shown to callers can be negative/huge.
- Test/parity code: several parity mains allocate by geometry from
  argv/env-sized constants and use bare cuda calls; they are not
  runtime paths, but a parity failure mode is a crash rather than a
  FAIL line (e.g. unchecked `cudaMemcpy` in inkling2
  `kernels_parity.cpp` helpers). No finding raised beyond this note.
- Fix: saturating adds in card choice; checked stride/layer parse;
  clamp describe values.
- Unverified test: tensor named `blk.99999999999999999999.x`;
  choose_drafter_card with near-UINT64_MAX bases.

## What looked solid (evidence, not just absence of findings)

- deepseek41 pack validation (F1/F2) is the reference implementation:
  section bounds, per-expert layout accounting, Engram geometry/hash
  array sizing, tensor type whitelist.
- Inkling2 drafter geometry re-validation and router NaN handling;
  expert-id guards on CPU/prompt paths; graph-capture fallback
  re-execution semantics.
- hy4flash session guards (`set_history`, `copy_logits` row,
  save/restore positions+size validation, `ensure_positions` context
  refusal) are the most complete of the three at the session API.
- Context refusal (not silent clamp) in deepseek41/hy4flash
  `plan_context` and inkling2 plan `--max-context` range check.
- No `getenv` in any of the three subsystems; no TODO/FIXME markers;
  no bare `assert` as the only guard in runtime code (machine scan).

## Per-file inventory (every function by name; trivial ≤2-line grouped)

One line per non-trivial function: name, start line, length, signature (truncated), machine flags from its body (`unchecked-cuda-stmt` = a bare cuda* statement whose return is discarded in that body; it may still be caught by a later checked sync). Grouped trivial functions are listed by name with start lines. Issue references are in Findings above.


### engine/models/inkling2 — 1157 functions


#### `include/basalt/models/inkling2/kernels.hpp` (3)

- trivial/accessor grouped: `expert_input_bf16`:388
- `kv_cache_row_bytes`:26 (5L) __host__ __device__ constexpr int kv_cache_row_bytes(bool fp8, bool int8, bool nvfp4 = false)
- `seg_table`:91 (5L) __host__ __device__ inline const basalt::kernels::WindowSegs& seg_table(const Segments& s)

#### `src/models/inkling2/adapter.cpp` (16)

- trivial/accessor grouped: `arch`:20, `validate`:22, `describe`:23, `make_model`:24, `tokenizer_spec`:25, `pretokenizer`:49, `max_slots`:51, `pooled_slots`:53, `reads_beside`:55, `gpu_modes`:56, `make_adapter`:85
- `tool_form`:28 (11L) program::grammar::ToolForm tool_form()
- `reply_form`:41 (8L) program::grammar::ReplyForm reply_form()
- `parse_flag`:59 (7L) bool parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o, int&)
- `finish_flags`:67 (8L) std::optional<int> finish_flags(program::CommonOptions& o)
- `token_names`:78 (3L) model::TokenNames token_names()

#### `src/models/inkling2/caches.hpp` (1)

- `visit_cells`:15 (3L) inline int64_t visit_cells(bool ring, int64_t window, int64_t context)

#### `src/models/inkling2/copy_heat.hpp` (7)

- trivial/accessor grouped: `started`:51, `score`:59, `rank`:61
- `start`:31 (20L) void start(size_t pairs, int n_expert, const std::vector<std::pair<int32_t, int32_t>>& order, const std::vecto
- `learn`:54 (5L) void learn(const std::vector<uint32_t>& lookups, int64_t rows)
- `by_score_desc`:69 (8L) inline std::vector<size_t> by_score_desc(const CopyHeat& h, std::vector<size_t> pairs)
- `plan_swaps`:85 (28L) template <class SizeClass> std::vector<CopySwap> plan_swaps(const CopyHeat& h, const std::vector<size_t>& copi

#### `src/models/inkling2/copy_heat_test.cpp` (2)

- `expect`:12 (6L) void expect(bool ok, const char* what)
- `main`:20 (148L) int main()

#### `src/models/inkling2/cpu_expert_drain.hpp` (6)

- `enter`:20 (8L) public: bool enter()
- `leave`:30 (8L) bool leave(cudaError_t synced, bool joined) [checks-cuda]
- `closed`:38 (4L) bool closed()
- `close`:42 (4L) void close()
- `draining`:47 (4L) bool draining()
- `drain`:53 (18L) void drain(int bound_ms) [checks-cuda]

#### `src/models/inkling2/cpu_experts.cpp` (16)

- trivial/accessor grouped: `CpuExperts`:251, `enter`:350, `stopped`:356
- `must`:41 (6L) void must(cudaError_t e, const char* what) [checks-cuda,throws]
- `abort_and_drain`:89 (5L) void abort_and_drain()
- `peer_failed`:123 (4L) void peer_failed(const std::string& why)
- `quantize`:129 (4L) void quantize(int layer, int rows)
- `run`:136 (52L) void run(int layer, int rows, bool quantized)
- `serve`:191 (51L) void serve()
- `release_bell`:245 (4L) void release_bell(std::FILE*)
- `make`:254 (73L) std::unique_ptr<CpuExperts> CpuExperts::make(const InklingModel& m, std::string& err) [unchecked-cuda-stmt,checks-cuda]
- `rows`:328 (6L) void CpuExperts::rows(int l, int rows, const float* input, cudaStream_t stream)
- `start`:335 (8L) void CpuExperts::start(int l, int rows, const int32_t* ids, cudaStream_t stream)
- `finish`:344 (5L) void CpuExperts::finish(int l, int rows, const int32_t* ids, float* out, uint32_t* tally, cudaStream_t stream)
- `leave`:351 (5L) bool CpuExperts::leave(cudaError_t synced, bool joined)
- `wake`:358 (8L) void CpuExperts::wake()

#### `src/models/inkling2/dflash2.cpp` (39)

- trivial/accessor grouped: `q8_bytes`:45, `ring_cells`:47, `dflash2_session_bytes`:402
- `ws_need`:49 (24L) void ws_need(const Dflash2Geometry& d, size_t& partial, size_t& tickets)
- `window_range`:74 (9L) void window_range(const Dflash2Geometry& d, int64_t pos, int64_t lo, int64_t& win, bool& block_win)
- `dev`:93 (10L) void* Dflash2Weights::dev(size_t bytes, bool& ok) [checks-cuda]
- `load_draft_vocab`:108 (15L) model::Result load_draft_vocab(int n_vocab, std::vector<int32_t>& ids)
- `dflash2_vocab_file`:126 (4L) std::string& dflash2_vocab_file()
- `dflash2_plan`:131 (146L) model::Result dflash2_plan(const Pack& pack, core::LoadPlan& reads, int file, int device, std::unique_ptr<Dfla [checks-cuda]
- `finish`:278 (123L) model::Result Dflash2Weights::finish(const void* head_q8, const uint16_t* emb, const float* en, float teps, vo [checks-cuda,throws]
- `dflash2_pool_bytes`:404 (6L) uint64_t dflash2_pool_bytes(const Pack& pack, int64_t positions, uint64_t gran)
- `ensure_shared_scratch`:411 (61L) const Dflash2Weights::SharedScratch* Dflash2Weights::ensure_shared_scratch(std::string& err) [checks-cuda]
- `dev`:484 (10L) void* Dflash2Hook::dev(size_t bytes, bool& ok) [unchecked-cuda-stmt,checks-cuda]
- `init`:495 (45L) bool Dflash2Hook::init(const Dflash2Weights* w, const Geometry& g, int64_t context, int tap_rows, float* tap,  [checks-cuda,reinterpret]
- `slot_of_visit`:541 (3L) int Dflash2Hook::slot_of_visit(int visit)
- `commit`:545 (38L) void Dflash2Hook::commit(const int32_t* pos_d, int rows, void* stream, int row0)
- `commit_prompt`:584 (67L) void Dflash2Hook::commit_prompt(const int32_t* pos_d, int rows, basalt::prefill::mmq::Context& mmq, const Dspa
- `note`:652 (9L) void Dflash2Hook::note(int64_t pos0, int rows)
- `stage`:662 (103L) void Dflash2Hook::stage(int k, int n, void* stream) [unchecked-cuda-stmt]
- `stage_graph`:766 (23L) bool Dflash2Hook::stage_graph(int k, int n, void* stream) [checks-cuda,fallback]
- `draft_begin`:790 (37L) model::Result Dflash2Hook::draft_begin(int32_t anchor, int64_t pos, int n, void* stream) [unchecked-cuda-stmt]
- `draft_end`:828 (24L) model::Result Dflash2Hook::draft_end(int32_t* ids, float* conf, int max_n, int& n, void* stream) [checks-cuda]
- `count_cells`:853 (4L) void Dflash2Hook::count_cells()
- `grow_bytes`:858 (5L) uint64_t Dflash2Hook::grow_bytes(int64_t positions)
- `ensure`:864 (12L) bool Dflash2Hook::ensure(int64_t positions, std::string& err)
- `trim`:877 (5L) void Dflash2Hook::trim(int64_t positions)
- `backing_bytes`:883 (5L) uint64_t Dflash2Hook::backing_bytes()
- `out_of_memory`:889 (5L) bool Dflash2Hook::out_of_memory()
- `usable`:895 (5L) bool Dflash2Hook::usable()
- `running_bytes`:901 (6L) size_t Dflash2Hook::running_bytes()
- `running_state`:910 (21L) void Dflash2Hook::running_state(int64_t pos, bool save, core::RunningState& st) [reinterpret]
- `running_restored`:932 (20L) bool Dflash2Hook::running_restored(int64_t pos, const uint8_t* head)
- `save_cells`:954 (5L) bool Dflash2Hook::save_cells(int64_t positions, void* stream) [checks-cuda]
- `restore_cells`:960 (10L) bool Dflash2Hook::restore_cells(size_t kv_size, size_t at, int64_t positions, void* stream) [checks-cuda]
- `dev`:978 (10L) void* Dflash2Batch::dev(size_t bytes, bool& ok) [unchecked-cuda-stmt,checks-cuda]
- `init`:989 (79L) bool Dflash2Batch::init(const Dflash2Weights* w, int max_sessions, int max_rows, int tap_rows, float* tap, std [checks-cuda]
- `commit`:1069 (37L) void Dflash2Batch::commit(Dflash2Hook* const* hooks, int n_seg, const bk::WindowSegs* at_d, const int32_t* pos
- `draft`:1107 (151L) model::Result Dflash2Batch::draft(Dflash2Hook* const* hooks, const int32_t* anchors, const int64_t* pos, const [unchecked-cuda-stmt]
- `take`:1259 (18L) model::Result Dflash2Batch::take(int slot, int pending, int32_t* ids, float* conf, int max_n, int& n) [checks-cuda]

#### `src/models/inkling2/dflash2.hpp` (9)

- trivial/accessor grouped: `bytes`:50, `on`:116, `tap`:118, `tap_base`:119, `tap_rows`:120, `backed_cells`:139, `ring_cells_for`:164, `on`:188
- `use_tap`:121 (4L) void use_tap(float* tap, int rows)

#### `src/models/inkling2/draft_vocab.cpp` (2)

- `decimal`:15 (9L) bool decimal(const std::string& w, long& v)
- `read_draft_vocab`:27 (74L) std::string read_draft_vocab(const std::string& path, bool given, int n_vocab, int chunk, int min_ids, std::ve

#### `src/models/inkling2/draft_vocab_test.cpp` (5)

- `fixture`:16 (9L) std::string fixture(const std::string& name, const std::string& body)
- `ids_line`:26 (5L) std::string ids_line(int from, int n)
- `expect`:32 (4L) void expect(const char* what, bool ok)
- `run`:42 (5L) Run run(const std::string& name, const std::string& body, bool given, int n_vocab = 1000, int chunk = 4, int m
- `main`:50 (44L) int main()

#### `src/models/inkling2/dspark.cpp` (50)

- trivial/accessor grouped: `q8_bytes`:54, `ring_cells`:56, `full_cells`:57, `full_cell_bytes`:59, `dspark_tap_bytes`:365
- `rope_of`:61 (7L) bk::RopeSpec rope_of(const DsparkGeometry& d)
- `ws_need`:70 (20L) void ws_need(const DsparkGeometry& d, size_t& partial, size_t& tickets)
- `mapped`:103 (14L) void* DsparkWeights::mapped(size_t bytes, bool& ok) [checks-cuda]
- `dev`:118 (10L) void* DsparkWeights::dev(size_t bytes, bool& ok) [checks-cuda]
- `dspark_plan`:129 (120L) model::Result dspark_plan(const Pack& pack, core::LoadPlan& reads, int file, int device, std::unique_ptr<Dspar
- `finish`:250 (100L) model::Result DsparkWeights::finish(const void* head_q8, const uint16_t* emb, const float* en, void* stream) [unchecked-cuda-stmt,checks-cuda,throws,reinterpret]
- `head_args`:351 (13L) DsHead DsparkWeights::head_args()
- `dspark_session_bytes`:367 (10L) uint64_t dspark_session_bytes(const Pack& pack)
- `dspark_pool_bytes`:378 (13L) uint64_t dspark_pool_bytes(const Pack& pack, int64_t positions, uint64_t gran, bool int8)
- `ensure_shared_scratch`:392 (67L) const DsparkWeights::SharedScratch* DsparkWeights::ensure_shared_scratch(int64_t context, std::string& err) [checks-cuda]
- `dev`:480 (18L) void* DsparkHook::dev(size_t bytes, bool& ok) [unchecked-cuda-stmt,checks-cuda]
- `init`:499 (131L) bool DsparkHook::init(const DsparkWeights* w, const Geometry& g, int64_t context, int tap_rows, float* tap, co [unchecked-cuda-stmt,checks-cuda]
- `put_cache`:631 (6L) void DsparkHook::put_cache(const Cache& c, int i, uint16_t** k, uint16_t** v, uint16_t** ks, uint16_t** vs)
- `use_tap`:638 (5L) void DsparkHook::use_tap(float* tap, int rows)
- `slot_of_visit`:644 (4L) int DsparkHook::slot_of_visit(int visit)
- `commit`:649 (28L) void DsparkHook::commit(const int32_t* pos_d, int rows, void* stream, int row0)
- `commit_prompt`:678 (38L) void DsparkHook::commit_prompt(const int32_t* pos_d, int rows, basalt::prefill::mmq::Context& mmq, const Promp
- `note`:717 (24L) void DsparkHook::note(int64_t pos0, int rows) [unchecked-cuda-stmt]
- `stage`:745 (74L) void DsparkHook::stage(int k, int n, void* stream) [unchecked-cuda-stmt]
- `stage_graph`:822 (29L) bool DsparkHook::stage_graph(int k, int n, void* stream) [checks-cuda,throws,fallback]
- `stage_tail`:853 (24L) void DsparkHook::stage_tail(int i0, int n_end, void* stream) [unchecked-cuda-stmt]
- `stage_tail_graph`:878 (22L) bool DsparkHook::stage_tail_graph(int i0, int n_end, void* stream) [checks-cuda]
- `draft_begin`:901 (62L) model::Result DsparkHook::draft_begin(int32_t anchor, int64_t pos, int n, void* stream, const DsDrawMeta* draw [unchecked-cuda-stmt]
- `draft_end`:964 (76L) model::Result DsparkHook::draft_end(int32_t* ids, float* conf, int max_n, int& n, const model::ModelSession::D [checks-cuda]
- `running_bytes`:1041 (7L) size_t DsparkHook::running_bytes()
- `running_state`:1049 (12L) void DsparkHook::running_state(int64_t pos, bool save, core::RunningState& st)
- `running_restored`:1062 (13L) bool DsparkHook::running_restored(int64_t pos, const uint8_t* head)
- `cells_bytes`:1076 (7L) size_t DsparkHook::cells_bytes(int64_t positions)
- `backed_cells`:1084 (3L) int64_t DsparkHook::backed_cells()
- `count_backed`:1088 (5L) void DsparkHook::count_backed()
- `grow_bytes`:1094 (8L) uint64_t DsparkHook::grow_bytes(int64_t target, int64_t positions)
- `ensure`:1103 (13L) bool DsparkHook::ensure(int64_t target, int64_t positions, std::string& err)
- `usable`:1117 (6L) bool DsparkHook::usable()
- `out_of_memory`:1123 (6L) bool DsparkHook::out_of_memory()
- `backing_bytes`:1129 (5L) uint64_t DsparkHook::backing_bytes()
- `trim`:1135 (9L) void DsparkHook::trim(int64_t positions)
- `save_cells`:1145 (33L) bool DsparkHook::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions, void* stream) [checks-cuda]
- `restore_cells`:1179 (35L) bool DsparkHook::restore_cells(const std::vector<core::ConversationKv>& kv, size_t& at, int64_t positions, voi [checks-cuda]
- `dev`:1224 (10L) void* DsparkBatch::dev(size_t bytes, bool& ok) [unchecked-cuda-stmt,checks-cuda]
- `init`:1235 (80L) bool DsparkBatch::init(const DsparkWeights* w, int max_sessions, int max_rows, int tap_rows, float* tap, int64 [checks-cuda]
- `commit`:1316 (30L) void DsparkBatch::commit(DsparkHook* const* hooks, int n_seg, const bk::WindowSegs* at_d, const int32_t* pos_d
- `draft`:1347 (167L) model::Result DsparkBatch::draft(DsparkHook* const* hooks, const int32_t* anchors, const int64_t* pos, const i [unchecked-cuda-stmt]
- `take`:1515 (17L) model::Result DsparkBatch::take(int slot, int pending, int32_t* ids, float* conf, int max_n, int& n) [checks-cuda]
- `dspark_parse_flag`:1535 (15L) bool dspark_parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o)
- `dspark_finish_flags`:1551 (13L) void dspark_finish_flags(program::CommonOptions& o)

#### `src/models/inkling2/dspark.hpp` (12)

- trivial/accessor grouped: `bytes`:86, `on`:161, `dumping`:162, `tap`:166, `tap_base`:169, `tap_rows`:170, `drawn_ready`:201, `ids_dev`:202, `q_ids_dev`:203, `q_p_dev`:204, `on`:309
- `drawn_prefix`:193 (7L) int drawn_prefix(const int32_t* drafts, int n)

#### `src/models/inkling2/expert_map.hpp` (5)

- `card_share`:19 (11L) template <class OnCard, class OnPeer> CardShare card_share(const std::vector<uint32_t>& counts, int n_expert, 
- `read`:38 (8L) public: template <class Where> CardShare read(const std::vector<uint32_t>& counts, int n_expert, Where where, 
- `settle`:46 (5L) template <class Where> void settle(const std::vector<uint32_t>& counts, int n_expert, Where where)
- `add`:52 (15L) private: template <class Where> void add(const std::vector<uint32_t>& counts, int n_expert, Where where, CardS
- `take`:73 (17L) public: void take(const std::vector<uint32_t>& counts, int n_expert, int64_t& total, std::vector<uint8_t>& hom

#### `src/models/inkling2/expert_map_test.cpp` (2)

- `expect`:13 (6L) void expect(bool ok, const char* what)
- `main`:21 (89L) int main()

#### `src/models/inkling2/fill_drain.hpp` (1)

- `fill_drain`:13 (5L) inline FillDrain fill_drain(bool pending, bool query_ok, bool capturing)

#### `src/models/inkling2/fill_drain_test.cpp` (2)

- `expect`:13 (6L) void expect(bool ok, const char* what)
- `main`:21 (11L) int main()

#### `src/models/inkling2/kernels/attn.cu` (53)

- trivial/accessor grouped: `attention_decode_int8_init`:2532, `attention_decode_int8_test_min_keys`:2692, `attention_decode_int8_slices`:2694
- `check`:62 (4L) void check(const char* what) [checks-cuda,throws]
- `warp_sum`:67 (5L) __device__ __forceinline__ float warp_sum(float v) [warp32]
- `warp_max`:72 (5L) __device__ __forceinline__ float warp_max(float v) [warp32]
- `span_of`:83 (4L) __host__ __device__ __forceinline__ int span_of(int n, int slices)
- `row_keys`:88 (5L) __device__ __forceinline__ void row_keys(const AttnArgs& a, int r, int& p, int& lo, int& n)
- `wrap_cap`:94 (4L) __device__ __forceinline__ int wrap_cap(int key, int cap, bool pow2)
- `attn_cp16`:99 (8L) __device__ __forceinline__ void attn_cp16(void* dst, const void* src, bool ok) [HIP-branch]
- `attn_cp_commit`:107 (5L) __device__ __forceinline__ void attn_cp_commit() [HIP-branch]
- `attn_cp_wait`:112 (6L) template <int N> __device__ __forceinline__ void attn_cp_wait() [HIP-branch]
- `unpack8_f16`:120 (9L) __device__ __forceinline__ void unpack8_f16(const uint4 u, float (&f)[8]) [reinterpret]
- `unpack16_fp8`:129 (27L) __device__ __forceinline__ void unpack16_fp8(const uint4 u, float (&f)[16]) [HIP-branch]
- `unpack16_int8`:158 (8L) __device__ __forceinline__ void unpack16_int8(const uint4 u, float scale, float (&f)[16])
- `row_scales`:183 (5L) __device__ __forceinline__ void row_scales(const uint8_t* row, float (&s)[2]) [reinterpret]
- `nvfp4_scales`:189 (3L) __device__ __forceinline__ uint2 nvfp4_scales(const uint8_t* row) [reinterpret]
- `nvfp4_sc2`:192 (3L) __device__ __forceinline__ uint32_t nvfp4_sc2(uint2 s8, int i)
- `decode8_nvfp4_h2`:196 (14L) __device__ __forceinline__ uint4 decode8_nvfp4_h2(uint32_t codes, unsigned sc_h2) [reinterpret]
- `nvfp4_sc2_h2`:210 (6L) __device__ __forceinline__ void nvfp4_sc2_h2(uint32_t sc2, unsigned& s0_h2, unsigned& s1_h2) [reinterpret]
- `unpack32_nvfp4`:217 (16L) __device__ __forceinline__ void unpack32_nvfp4(const uint4 u, uint32_t sc2, float (&f)[32]) [reinterpret]
- `ldsm_x2_t`:246 (8L) __device__ __forceinline__ void ldsm_x2_t(unsigned& r0, unsigned& r1, const void* p) [HIP-branch]
- `fp8x8_to_f16x8`:256 (23L) __device__ __forceinline__ uint4 fp8x8_to_f16x8(uint2 u) [HIP-branch,reinterpret]
- `mma_copy16`:1303 (8L) __device__ __forceinline__ void mma_copy16(void* dst, const void* src, bool valid) [HIP-branch]
- `mma_prefetch`:1312 (38L) __device__ __forceinline__ void mma_prefetch(MmaRawTile& raw, const uint8_t* kc, const uint8_t* vc, int tile,  [HIP-branch]
- `mma_wait`:1351 (5L) __device__ __forceinline__ void mma_wait(int outstanding)
- `mma_store_halves`:1362 (4L) __device__ __forceinline__ void mma_store_halves(__half* dst, const uint32_t (&halves)[8]) [reinterpret]
- `mma_store_key_piece`:1367 (6L) __device__ __forceinline__ void mma_store_key_piece(uint4 code, uint32_t scales, __half* dst, __half2& ksc, in [reinterpret]
- `mma_store_value_piece`:1374 (7L) __device__ __forceinline__ void mma_store_value_piece(uint4 code, unsigned scales, __half* dst, int piece) [warp32]
- `mma_expand`:1382 (11L) __device__ __forceinline__ void mma_expand(const MmaRawTile& raw, __half (&k)[kTile][kMmaLd], __half2 (&ksc)[k
- `mma_load_register_tile`:1400 (21L) __device__ __forceinline__ MmaRegisterTile mma_load_register_tile(const uint8_t* kc, const uint8_t* vc, int ti [reinterpret]
- `mma_expand`:1422 (10L) __device__ __forceinline__ void mma_expand(const MmaRegisterTile& raw, __half (&k)[kTile][kMmaLd], __half2 (&k
- `attn_combine_kernel`:1725 (99L) __global__ void __launch_bounds__(32) attn_combine_kernel(AttnArgs a, int z, int mma_z, const float* __restric [reinterpret]
- `launch_splits`:2171 (3L) int launch_splits(int64_t max_keys, int slices)
- `opt_in_device`:2177 (5L) int opt_in_device() [checks-cuda,throws]
- `attention_decode_scratch`:2183 (4L) size_t attention_decode_scratch(int rows, int64_t max_keys)
- `check_mma_probe`:2209 (3L) void check_mma_probe(cudaError_t error) [checks-cuda,throws]
- `mma_attribute`:2213 (5L) int mma_attribute(int dev, cudaDeviceAttr attr)
- `mma_probe_plans`:2219 (42L) template <int Slabs, bool Narrow> void mma_probe_plans(MmaDevice& device, int per_block, int per_sm, int reser [throws]
- `log_mma_plan`:2264 (7L) void log_mma_plan(int dev, const MmaDevice& d, const char* geometry, const char* regime, const MmaLaunch& plan
- `mma_device`:2272 (47L) const MmaDevice& mma_device(int dev)
- `mma_windows`:2326 (51L) bool mma_windows(int dev, cudaStream_t stream) [checks-cuda,throws]
- `slice_shape`:2384 (4L) SliceShape slice_shape(int64_t n, int slices)
- `mma_makespan`:2392 (35L) double mma_makespan(int shards, SliceShape row, int blocks_per_shard, int slots)
- `least_splits`:2430 (4L) int least_splits(int64_t fewest, int slices)
- `mma_shards`:2438 (33L) int mma_shards(int z, int64_t fewest, int64_t widest, int blocks_per_shard, int slots, int previous, int slice
- `mma_shards_cached`:2474 (24L) int mma_shards_cached(int z, int64_t fewest, int64_t widest, int blocks_per_shard, int slots, int previous, in
- `mma_decode`:2535 (5L) static bool mma_decode(const AttnArgs& a, int rows, int64_t max_keys)
- `launch_attention_decode`:2541 (126L) static bool launch_attention_decode(const AttnArgs& a, int rows, int64_t max_keys, void* scratch, float* out,  [launch]
- `attention_decode`:2668 (4L) void attention_decode(const AttnArgs& a, int rows, int64_t max_keys, void* scratch, float* out, void* stream)
- `attention_decode_int8_test`:2673 (18L) bool attention_decode_int8_test(const AttnArgs& a, int rows, int64_t max_keys, void* scratch, float* out, void [throws]
- `attention_decode_int8_test_set_slices`:2696 (8L) void attention_decode_int8_test_set_slices(int slices) [throws]
- `attention_window`:2705 (51L) void attention_window(const AttnPrep& pa, const AttnArgs& a, int rows, int64_t max_keys, void* scratch, void*  [launch,HIP-branch]

#### `src/models/inkling2/kernels/attn_mma.cuh` (9)

- trivial/accessor grouped: `smem_u32`:25
- `ldsm_x2`:11 (3L) __device__ __forceinline__ void ldsm_x2(unsigned& r0, unsigned& r1, const void* p)
- `ldsm_x4`:14 (3L) __device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p)
- `ldsm_x4_t`:17 (3L) __device__ __forceinline__ void ldsm_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* 
- `mma16816`:20 (4L) __device__ __forceinline__ void mma16816(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, un
- `ldsm_x2`:26 (3L) __device__ __forceinline__ void ldsm_x2(unsigned& r0, unsigned& r1, const void* p)
- `ldsm_x4`:29 (4L) __device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p)
- `ldsm_x4_t`:33 (4L) __device__ __forceinline__ void ldsm_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* 
- `mma16816`:37 (6L) __device__ __forceinline__ void mma16816(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, un

#### `src/models/inkling2/kernels/attn_prompt.cu` (19)

- `check`:103 (4L) void check(const char* what) [checks-cuda,throws]
- `cp16`:116 (7L) __device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) [HIP-branch]
- `cp_commit_grp`:123 (5L) __device__ __forceinline__ void cp_commit_grp() [HIP-branch]
- `cp_wait_grp`:128 (6L) template <int N> __device__ __forceinline__ void cp_wait_grp() [HIP-branch]
- `pack_h2`:134 (4L) __device__ __forceinline__ unsigned pack_h2(float lo, float hi) [reinterpret]
- `quad_max`:138 (4L) __device__ __forceinline__ float quad_max(float v) [warp32]
- `quad_sum`:142 (4L) __device__ __forceinline__ float quad_sum(float v) [warp32]
- `e4m3x2_to_h2`:147 (12L) __device__ __forceinline__ uint32_t e4m3x2_to_h2(uint16_t u) [HIP-branch]
- `wrap_key`:160 (4L) __device__ __forceinline__ int64_t wrap_key(int64_t key, int64_t cap, bool pow2)
- `tile_slot0`:165 (5L) __device__ __forceinline__ uint32_t tile_slot0(int64_t k0, int64_t cap, bool pow2)
- `load_tile_f16`:171 (47L) __device__ __forceinline__ void load_tile_f16(const AttnPromptArgs& a, KvTile& sm, int kvh, int64_t k0, int64_
- `load_raw_tile`:219 (50L) template <KvKind K> __device__ __forceinline__ void load_raw_tile(const AttnPromptArgs& a, RawKvTile<K>& rt, i
- `unpack_raw_tile`:270 (58L) template <KvKind K> __device__ __forceinline__ void unpack_raw_tile(const RawKvTile<K>& rt, KvTile& sm, int ti [reinterpret]
- `vt_swz_col`:330 (4L) __device__ __forceinline__ int vt_swz_col(int d, int j)
- `store_vt_8`:335 (11L) __device__ __forceinline__ void store_vt_8(__half (&vt)[kHeadDim][kKeys], int col, int j, uint4 u) [reinterpret]
- `load_kv_tile_hip`:347 (145L) template <KvKind K> __device__ __forceinline__ void load_kv_tile_hip(const AttnPromptArgs& a, Smem<K>& sm, int [reinterpret]
- `attn_prompt_kernel`:494 (656L) template <KvKind K> __global__ void __launch_bounds__(kThreads, 2) attn_prompt_kernel(const AttnPromptArgs a,  [barrier,warp32,HIP-branch,reinterpret]
- `attn_prompt_kernel`:498 (650L) __global__ void __launch_bounds__(kThreads, 1) attn_prompt_kernel(const AttnPromptArgs a, const int rows, floa [barrier,warp32,HIP-branch,reinterpret]
- `attention_prompt`:1151 (18L) void attention_prompt(const AttnPromptArgs& a, int rows, float* out, void* stream) [launch]

#### `src/models/inkling2/kernels/dflash2.cu` (43)

- trivial/accessor grouped: `bf16f`:45, `f2bf16`:46, `token_id`:743
- `check`:40 (4L) void check(const char* what) [checks-cuda,throws]
- `fast_tanh`:48 (9L) __device__ __forceinline__ float fast_tanh(float x) [HIP-branch]
- `softcap_val`:58 (3L) __device__ __forceinline__ float softcap_val(float v, float cap)
- `warp_sum`:62 (5L) __device__ __forceinline__ float warp_sum(float v) [warp32]
- `warp_max`:68 (5L) __device__ __forceinline__ float warp_max(float v) [warp32]
- `block_sum256`:74 (11L) __device__ __forceinline__ float block_sum256(float v, float* red) [barrier]
- `block_sum512`:87 (11L) __device__ __forceinline__ float block_sum512(float v, float* red) [barrier]
- `better_cand`:99 (3L) __device__ __forceinline__ bool better_cand(float a, int ia, float b, int ib)
- `strict_better`:104 (3L) __device__ __forceinline__ bool strict_better(float a, int ia, int ja, float b, int ib, int jb)
- `pack_tap_bf16_kernel`:111 (11L) __global__ void __launch_bounds__(256) pack_tap_bf16_kernel(const float* __restrict__ tap, int64_t tap_stride,
- `pack_tap_q8_1_kernel`:124 (20L) __global__ void __launch_bounds__(256) pack_tap_q8_1_kernel(const float* __restrict__ tap, int64_t tap_stride,
- `split_fc_q8_kernel`:146 (13L) __global__ void __launch_bounds__(256) split_fc_q8_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict [reinterpret]
- `make_mask_kernel`:162 (19L) __global__ void __launch_bounds__(kThreads) make_mask_kernel(const uint16_t* __restrict__ emb, int32_t mask_id
- `block_inputs_batch_kernel`:182 (31L) __global__ void __launch_bounds__(kThreads) block_inputs_batch_kernel(const uint16_t* __restrict__ emb, const 
- `conv2_pack_kernel`:216 (22L) __global__ void __launch_bounds__(kThreads) conv2_pack_kernel(const float* __restrict__ z, const float* __rest
- `conv2_add_kernel`:239 (21L) __global__ void __launch_bounds__(kThreads) conv2_add_kernel(const float* __restrict__ z, const float* __restr
- `conv2_add_norm_pack_kernel`:262 (54L) __global__ void __launch_bounds__(512) conv2_add_norm_pack_kernel(const float* __restrict__ z, const float* __
- `make_df2_rope`:323 (6L) Df2RopeFreq make_df2_rope(float rope_base)
- `block_qk_prep_batch_kernel`:330 (40L) __global__ void __launch_bounds__(kDf2HeadDim) block_qk_prep_batch_kernel( const float* __restrict__ q, const  [barrier]
- `norm_draft_pack_kernel`:375 (58L) __global__ void __launch_bounds__(512) norm_draft_pack_kernel(const float* __restrict__ x, const float* __rest [barrier]
- `q80_word`:436 (4L) __device__ __forceinline__ int q80_word(const uint8_t* qs, int i32) [reinterpret]
- `q80_lane_dot`:442 (12L) __device__ __forceinline__ float q80_lane_dot(const uint8_t* __restrict__ w, const Q81* x, int nb, int lane) [reinterpret]
- `q8p_lane_dot`:455 (18L) __device__ __forceinline__ float q8p_lane_dot(const void* __restrict__ planes, int64_t n_vocab, int64_t v, con [reinterpret]
- `top16_part_kernel`:476 (103L) __global__ void __launch_bounds__(256) top16_part_kernel(const float* logits, int n_vocab, int64_t ld, float c [barrier,warp32]
- `top16_rescore_kernel`:583 (156L) __global__ void __launch_bounds__(512) top16_rescore_kernel(const float2* part, const float2* part_lse, int ch [barrier,reinterpret]
- `sel_row`:747 (6L) __device__ __forceinline__ const uint16_t* sel_row(const uint16_t* rows, const uint16_t* all, const int32_t* c
- `select_kernel`:754 (79L) __global__ void __launch_bounds__(512) select_kernel(const int32_t* meta, int meta_stride, const int32_t* cand [barrier,warp32,reinterpret]
- `dflash2_pack_tap_bf16`:836 (7L) void dflash2_pack_tap_bf16(const float* tap, int64_t tap_stride, int rows, void* act_bf16, void* stream) [launch]
- `dflash2_pack_tap_q8_1`:844 (7L) void dflash2_pack_tap_q8_1(const float* tap, int64_t tap_stride, int rows, void* act_q8_1, void* stream) [launch]
- `dflash2_split_fc_q8`:852 (7L) void dflash2_split_fc_q8(const void* fc_q8_full, void* fc_q8_parts, void* stream) [launch]
- `dflash2_make_mask`:860 (6L) void dflash2_make_mask(const uint16_t* embedding, int32_t mask_id, const float* embed_norm, float eps, float*  [launch]
- `dflash2_block_inputs_batch`:867 (8L) void dflash2_block_inputs_batch(const uint16_t* embedding, const int32_t* meta, const float* embed_norm, float [launch]
- `dflash2_conv2_pack`:876 (9L) void dflash2_conv2_pack(const float* z, const float* dyn, int64_t ld_dyn, const float* base, int block, int co [launch]
- `dflash2_conv2_add`:886 (8L) void dflash2_conv2_add(const float* z, const float* dyn, int64_t ld_dyn, const float* base, int block, int cou [launch]
- `dflash2_conv2_add_norm_pack`:895 (10L) void dflash2_conv2_add_norm_pack(const float* z, const float* dyn, int64_t ld_dyn, const float* base, int bloc [launch]
- `dflash2_block_qk_prep_batch`:906 (10L) void dflash2_block_qk_prep_batch(const float* q, const float* kb, const float* vb, const float* q_norm, const  [launch]
- `dflash2_norm_draft_pack`:917 (9L) void dflash2_norm_draft_pack(const float* x, const float* norm_w, float eps, int block, int count, int n_draft [launch]
- `dflash2_top16_scratch_bytes`:927 (4L) size_t dflash2_top16_scratch_bytes(int max_rows, int n_vocab)
- `dflash2_top16`:932 (16L) void dflash2_top16(const float* logits, const void* head_q8, bool head_planes, const void* hq, int rows, int n [launch,throws]
- `dflash2_select`:949 (10L) void dflash2_select(const int32_t* meta, int meta_stride, const int32_t* cand, const float* tail_lse, const fl [launch]

#### `src/models/inkling2/kernels/dflash2_parity.cpp` (27)

- trivial/accessor grouped: `code_b`:413
- `randn`:34 (6L) std::vector<float> randn(size_t n, float s = 1.f)
- `to_bf16`:41 (6L) uint16_t to_bf16(float f)
- `from_bf16`:48 (6L) float from_bf16(uint16_t h)
- `bf16s`:55 (5L) std::vector<uint16_t> bf16s(const std::vector<float>& v)
- `dev`:61 (6L) template <class T> T* dev(const std::vector<T>& h)
- `zeros`:68 (7L) template <class T> T* zeros(size_t n) [unchecked-cuda-stmt]
- `host`:76 (6L) template <class T> std::vector<T> host(const T* d, size_t n) [unchecked-cuda-stmt]
- `check_close`:83 (11L) void check_close(const char* what, const std::vector<float>& got, const std::vector<double>& ref, double tol)
- `test_pack_tap_and_split_fc`:95 (61L) void test_pack_tap_and_split_fc() [unchecked-cuda-stmt]
- `test_conv2_and_qk_prep`:157 (115L) void test_conv2_and_qk_prep()
- `test_top16_and_selector`:273 (128L) void test_top16_and_selector()
- `make_rescore_head`:416 (32L) RescoreHead make_rescore_head(int V, int R)
- `copy_head_row`:450 (6L) void copy_head_row(RescoreHead& h, int from, int to)
- `strong_head_row`:458 (8L) void strong_head_row(RescoreHead& h, int r, int id)
- `packed_q8_0`:468 (11L) std::vector<uint8_t> packed_q8_0(const RescoreHead& h)
- `rescore_ref`:480 (11L) double rescore_ref(const RescoreHead& h, int r, int id)
- `unary_order`:494 (14L) std::vector<int> unary_order(const float* lr, int V)
- `top16_ref`:510 (8L) std::vector<std::pair<double, int>> top16_ref(const RescoreHead& h, const float* lr, int r)
- `check_top16_exact`:521 (23L) void check_top16_exact(const char* what, const RescoreHead& h, const std::vector<float>& logits, int R, const 
- `test_top16_rescore`:550 (100L) void test_top16_rescore(bool bench) [unchecked-cuda-stmt]
- `test_select_empty`:654 (72L) void test_select_empty()
- `test_top16_shortlist`:730 (115L) void test_top16_shortlist(bool bench) [unchecked-cuda-stmt]
- `test_select_shortlist`:849 (56L) void test_select_shortlist()
- `test_top16_cutoffs`:911 (67L) void test_top16_cutoffs()
- `test_head_screen`:986 (74L) void test_head_screen(bool bench) [unchecked-cuda-stmt]
- `main`:1061 (19L) int main(int argc, char** argv) [checks-cuda]

#### `src/models/inkling2/kernels/dspark.cu` (74)

- trivial/accessor grouped: `bf16f`:39, `token_of`:252, `dspark_screen_bytes`:889, `dspark_screen_rows`:906, `dspark_head_scratch_bytes`:914
- `check`:34 (4L) void check(const char* what) [checks-cuda,throws]
- `warp_sum`:41 (5L) __device__ __forceinline__ float warp_sum(float v) [warp32]
- `warp_max`:47 (5L) __device__ __forceinline__ float warp_max(float v) [warp32]
- `block_sum`:54 (11L) __device__ __forceinline__ float block_sum(float v, float* red) [barrier]
- `mix_stage`:69 (28L) __device__ __forceinline__ void mix_stage(int r, int j, const float* __restrict__ tap, int64_t tap_stride, con
- `mix_kernel`:98 (8L) __global__ void __launch_bounds__(kThreads) mix_kernel(const float* __restrict__ tap, int64_t tap_stride, DsMi
- `block_inputs_stage`:111 (38L) __device__ __forceinline__ void block_inputs_stage(int t, const uint16_t* __restrict__ emb, const int32_t* __r [reinterpret]
- `block_inputs_kernel`:150 (10L) __global__ void __launch_bounds__(kThreads) block_inputs_kernel(const uint16_t* __restrict__ emb, const int32_
- `markov_step_stage`:174 (42L) __device__ __forceinline__ void markov_step_stage(int b, const float* __restrict__ ctx_h, const float* __restr [barrier,reinterpret]
- `markov_step_kernel`:217 (9L) __global__ void __launch_bounds__(kStepWarps * 32) markov_step_kernel(const float* __restrict__ ctx_h, const f
- `capf`:246 (4L) __device__ __forceinline__ float capf(float x, float cap)
- `q80_word`:255 (4L) __device__ __forceinline__ int q80_word(const uint8_t* qs, int i32) [reinterpret]
- `q80_dot`:261 (12L) __device__ __forceinline__ float q80_dot(const uint8_t* __restrict__ w, const Q81* x, int nb, int lane) [reinterpret]
- `q8p_dot`:275 (17L) __device__ __forceinline__ float q8p_dot(const void* __restrict__ planes, int64_t n_vocab, int64_t v, const Q8 [reinterpret]
- `exact_logit`:294 (8L) __device__ __forceinline__ float exact_logit(const DsHead& h, int64_t v, const Q81* xh, const Q81* xl, int lan
- `combine_h_kernel`:305 (35L) __global__ void __launch_bounds__(256) combine_h_kernel(const float* __restrict__ hd, const float* __restrict_ [barrier,reinterpret]
- `screen_pack_kernel`:342 (15L) template <int N_IN> __global__ void screen_pack_kernel(const uint8_t* __restrict__ q8, int64_t n_rows, uint4*  [reinterpret]
- `screen_acc`:360 (27L) template <int NW> __device__ __forceinline__ float screen_acc(const uint4 (&w)[NW], const uint32_t (&s)[NW], i [reinterpret]
- `screen_x`:389 (12L) __device__ __forceinline__ void screen_x(const Q81* __restrict__ x, int nb, int* xi, float* xs, float* xdd, in [reinterpret]
- `head_base_kernel`:404 (34L) __global__ void __launch_bounds__(128) head_base_kernel(const uint4* __restrict__ wq, const uint32_t* __restri [barrier,HIP-branch]
- `head_step_kernel`:442 (48L) __global__ void __launch_bounds__(32 * kTilesPerBlock) head_step_kernel(const uint4* __restrict__ wq, const ui [barrier,warp32]
- `exact_x`:492 (10L) __device__ __forceinline__ void exact_x(const Q81* __restrict__ xh_g, const Q81* __restrict__ xl_g, Q81* xh, Q [reinterpret]
- `kth_key_delta`:505 (47L) __device__ __forceinline__ unsigned long long kth_key_delta(px::Final& f, int n_tiles, const float2* __restric [barrier,warp32]
- `collect_tiles`:556 (63L) __device__ __forceinline__ int collect_tiles(px::Final& f, int n_tiles, const float2* __restrict__ cand, const [barrier,warp32]
- `pick_or_draw_block`:626 (80L) __device__ __forceinline__ void pick_or_draw_block(px::Final& f, int n, int n_tiles, const float2* __restrict_ [barrier]
- `head_final_kernel`:712 (43L) __global__ void __launch_bounds__(512) head_final_kernel(DsHead h, const Q81* __restrict__ xh_g, const Q81* __ [barrier,reinterpret]
- `screen_rows_kernel`:757 (6L) __global__ void screen_rows_kernel(const float* __restrict__ by_token, int64_t n, int64_t tiles, float* __rest
- `head_exact_kernel`:765 (10L) __global__ void __launch_bounds__(256) head_exact_kernel(DsHead h, const Q81* __restrict__ xh_g, const Q81* __ [barrier]
- `fold_stage`:783 (44L) __device__ __forceinline__ void fold_stage(int b, const uint8_t* __restrict__ head, int64_t n_rows, const uint [barrier,reinterpret]
- `fold_kernel`:828 (5L) __global__ void __launch_bounds__(kDsRank) fold_kernel(const uint8_t* __restrict__ head, int64_t n_rows, const
- `fold_b_kernel`:835 (14L) __global__ void __launch_bounds__(256) fold_b_kernel(const uint8_t* __restrict__ head, int64_t n_rows, const f [reinterpret]
- `split_rnn_kernel`:850 (12L) __global__ void __launch_bounds__(256) split_rnn_kernel(const uint16_t* __restrict__ w, uint16_t* __restrict__
- `dspark_mix`:865 (7L) void dspark_mix(const float* tap, int64_t tap_stride, int rows, const DsMixArgs& a, float* out, int64_t out_st [launch]
- `dspark_block_inputs`:873 (8L) void dspark_block_inputs(const uint16_t* embedding, const int32_t* meta, const float* embed_norm, float eps, c [launch,throws]
- `dspark_markov_step`:882 (6L) void dspark_markov_step(const float* ctx_h, const float* ctx_f, const float* bias, const uint16_t* w_sp, const [launch]
- `dspark_screen_pack`:891 (14L) void dspark_screen_pack(const void* q8_0, int n_in, int64_t n_rows, void* screen, void* stream) [launch,unchecked-cuda-stmt,throws]
- `dspark_screen_order`:908 (5L) void dspark_screen_order(const float* by_token, int64_t n_vocab, float* by_row, void* stream) [launch]
- `dspark_head_base`:916 (7L) void dspark_head_base(const DsHead& h, const void* hq, int rows, float* approx, void* stream) [launch,throws]
- `dspark_combine_h`:924 (6L) void dspark_combine_h(const float* hd_row, const float* latent, const uint16_t* out_w, const float* out_b, voi [launch]
- `dspark_combine_h_batch`:931 (7L) void dspark_combine_h_batch(const float* hd, const float* latent, const uint16_t* out_w, const float* out_b, i [launch]
- `dspark_head_pick`:939 (17L) void dspark_head_pick(const DsHead& h, const void* hq, const void* latq, const float* approx, int i, void* scr [launch]
- `dspark_head_exact`:957 (5L) void dspark_head_exact(const DsHead& h, const void* hq, const void* latq, int i, float* logits, void* stream) [launch]
- `dspark_fold`:963 (9L) void dspark_fold(const void* head_q8_0, int64_t n_rows, const uint16_t* w, const float* b, void* fold_q8_0, fl [launch]
- `dspark_split_rnn`:973 (4L) void dspark_split_rnn(const uint16_t* w, uint16_t* w_sp, uint16_t* w_h, uint16_t* w_f, void* stream) [launch]
- `make_ds_rope`:986 (5L) DsRopeFreq make_ds_rope(float base)
- `block_sum_128`:992 (9L) __device__ __forceinline__ float block_sum_128(float v, float* red) [barrier]
- `store_kv_row`:1005 (33L) __device__ __forceinline__ void store_kv_row(int64_t row, int d, float k, float v, uint16_t* kc, uint16_t* vc, [barrier,warp32,reinterpret]
- `mix_batch_kernel`:1039 (9L) __global__ void __launch_bounds__(kThreads) mix_batch_kernel(const float* tap, int64_t tap_stride, DsMixArgs a
- `kv_commit_batch_kernel`:1049 (24L) __global__ void __launch_bounds__(kHeadDim) kv_commit_batch_kernel(const float* kb, const float* vb, const flo [barrier]
- `block_inputs_batch_kernel`:1074 (15L) __global__ void __launch_bounds__(kThreads) block_inputs_batch_kernel(const uint16_t* __restrict__ emb, const 
- `block_qk_prep_batch_kernel`:1090 (32L) __global__ void __launch_bounds__(kHeadDim) block_qk_prep_batch_kernel(const float* q, const float* kb, const  [barrier]
- `pack_draft_rows_kernel`:1123 (9L) __global__ void __launch_bounds__(256) pack_draft_rows_kernel(const float* h_chunk, int block, int slot0, int  [reinterpret]
- `screen_cols_kernel`:1136 (28L) template <int NB> __global__ void __launch_bounds__(256) screen_cols_kernel(const Q81* __restrict__ x, int col [reinterpret]
- `screen_mma`:1165 (10L) __device__ __forceinline__ void screen_mma(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) [HIP-branch]
- `cp16`:1176 (8L) __device__ __forceinline__ void cp16(void* dst, const void* src) [HIP-branch]
- `head_base_mma_kernel`:1206 (119L) __global__ void __launch_bounds__(kMmaThreads, 2) head_base_mma_kernel(const uint4* __restrict__ wq, const uin [barrier,HIP-branch,reinterpret]
- `markov_step_batch_kernel`:1326 (18L) __global__ void __launch_bounds__(kStepWarps * 32) markov_step_batch_kernel(const float* ctx_h, const float* c
- `head_step_mma_kernel`:1356 (119L) __global__ void __launch_bounds__(kStepThreads) head_step_mma_kernel(const uint4* __restrict__ wq, const uint3 [barrier,warp32,reinterpret]
- `head_final_batch_kernel`:1476 (59L) __global__ void __launch_bounds__(512) head_final_batch_kernel(DsHead h, const Q81* __restrict__ hq, const Q81 [barrier,reinterpret]
- `dspark_mix_batch`:1538 (7L) void dspark_mix_batch(const float* tap, int64_t tap_stride, int rows, const DsMixArgs& a, float* out, int64_t  [launch]
- `dspark_kv_commit_batch`:1546 (7L) void dspark_kv_commit_batch(const float* kb, const float* vb, const float* k_norm, float eps, float rope_base, [launch]
- `dspark_block_inputs_batch`:1554 (9L) void dspark_block_inputs_batch(const uint16_t* embedding, const int32_t* meta, const float* embed_norm, float  [launch]
- `dspark_block_qk_prep_batch`:1564 (8L) void dspark_block_qk_prep_batch(const float* q, const float* kb, const float* vb, const float* q_norm, const f [launch]
- `dspark_pack_draft_rows`:1573 (7L) void dspark_pack_draft_rows(const float* h_chunk, int block, int count_chunk, int slot0, int n_max, float* hd_ [launch]
- `dspark_head_base_cols_bytes`:1581 (4L) size_t dspark_head_base_cols_bytes(int cols)
- `dspark_head_base_batch`:1586 (15L) void dspark_head_base_batch(const DsHead& h, const void* hq, int count, int n_max, void* cols_scratch, float*  [launch]
- `dspark_markov_step_batch`:1602 (8L) void dspark_markov_step_batch(const float* ctx_h, const float* ctx_f, const float* bias, const uint16_t* w_sp, [launch]
- `dspark_head_step_cols_bytes`:1611 (3L) size_t dspark_head_step_cols_bytes(int count)
- `dspark_head_pick_batch`:1615 (30L) void dspark_head_pick_batch(const DsHead& h, const void* hq, const void* latq_step, const float* approx, int s [launch,checks-cuda,throws]

#### `src/models/inkling2/kernels/dspark_parity.cpp` (27)

- `randn`:36 (6L) std::vector<float> randn(size_t n, float s = 1.f, float mean = 0.f)
- `dev`:42 (6L) template <class T> T* dev(const std::vector<T>& h)
- `host`:48 (6L) template <class T> std::vector<T> host(const T* d, size_t n) [unchecked-cuda-stmt]
- `zeros`:54 (6L) template <class T> T* zeros(size_t n) [unchecked-cuda-stmt]
- `to_bf16`:60 (6L) uint16_t to_bf16(float f)
- `from_bf16`:66 (6L) float from_bf16(uint16_t h)
- `bf16s`:72 (5L) std::vector<uint16_t> bf16s(const std::vector<float>& v)
- `q8_value`:77 (6L) double q8_value(const uint8_t* rows, int n, int64_t r, int i)
- `report`:84 (11L) void report(const char* what, const std::vector<float>& got, const std::vector<double>& ref, double tol)
- `check`:95 (4L) void check(const char* what, bool ok)
- `time_us`:99 (8L) double time_us(const std::function<void()>& f, int n = 50) [unchecked-cuda-stmt]
- `timing`:107 (3L) void timing(const char* what, double us, double bytes)
- `test_mix`:111 (66L) void test_mix()
- `test_block_inputs`:178 (49L) void test_block_inputs()
- `test_markov_step`:228 (50L) void test_markov_step() [unchecked-cuda-stmt]
- `q8_1`:280 (18L) std::vector<uint8_t> q8_1(const std::vector<float>& x)
- `q8_1_value`:298 (5L) double q8_1_value(const uint8_t* x, int i)
- `q8_0_rows`:304 (13L) std::vector<uint8_t> q8_0_rows(int64_t rows, int n, float scale, uint32_t seed)
- `test_head`:321 (233L) void test_head() [unchecked-cuda-stmt]
- `test_fold`:555 (53L) void test_fold()
- `test_split`:609 (18L) void test_split()
- `test_head_batch`:632 (138L) void test_head_batch() [unchecked-cuda-stmt]
- `test_combine_h`:771 (85L) void test_combine_h()
- `test_head_base_batch`:860 (44L) void test_head_base_batch() [unchecked-cuda-stmt]
- `check_int8_rows`:908 (32L) void check_int8_rows(const char* what, const std::vector<uint16_t>& k16, const std::vector<uint16_t>& v16, con
- `test_kv_int8`:941 (50L) void test_kv_int8()
- `main`:994 (20L) int main() [checks-cuda]

#### `src/models/inkling2/kernels/experts.cu` (19)

- trivial/accessor grouped: `seg`:37, `expert_h_bytes`:219, `expert_tickets`:221, `experts_down_rows`:302
- `check`:22 (4L) void check(const char* what) [checks-cuda,throws]
- `span`:32 (5L) __device__ void span(int s, int& r0, int& r1)
- `target`:38 (5L) __device__ int target(int s)
- `finish`:45 (30L) __device__ void finish(int s, int c0, int tid, int nt)
- `finish_rows_kernel`:79 (39L) __global__ void __launch_bounds__(256) finish_rows_kernel(Finish f, int n_segs)
- `finish_row_kernel`:121 (33L) __global__ void __launch_bounds__(256) finish_row_kernel(Finish f)
- `plan_of`:168 (9L) xt::Plan plan_of(const ExpertCall& e)
- `gate_up_one`:178 (15L) template<int TY, class C> void gate_up_one(const ExpertCall& e, cudaStream_t s) [launch]
- `down_one`:194 (15L) template<int TY, class C> void down_one(const ExpertCall& e, const Finish& f, bool fin, cudaStream_t s) [launch]
- `check_call`:210 (6L) void check_call(const ExpertCall& e, const char* what) [throws]
- `experts_gate_up`:223 (19L) void experts_gate_up(const ExpertCall& e, void* stream)
- `finish_of`:244 (7L) Finish finish_of(const ExpertCall& e, const MoeFinish& mf, int rows)
- `experts_finish`:254 (15L) void experts_finish(const ExpertCall& e, const MoeFinish& mf, int rows, void* stream) [launch,throws]
- `down_any`:271 (19L) void down_any(const ExpertCall& e, const MoeFinish& mf, int rows, bool fin, void* stream) [throws]
- `experts_down`:294 (8L) void experts_down(const ExpertCall& e, const MoeFinish& mf, int rows, void* stream)

#### `src/models/inkling2/kernels/experts_parity.cpp` (21)

- trivial/accessor grouped: `sig`:86
- `dev`:47 (6L) template <class T> T* dev(const std::vector<T>& h)
- `host`:53 (5L) template <class T> std::vector<T> host(const T* d, size_t n)
- `zeros`:58 (6L) template <class T> T* zeros(size_t n) [unchecked-cuda-stmt]
- `randn`:64 (6L) std::vector<float> randn(size_t n, float s, float mean = 0.f)
- `report`:70 (11L) void report(const char* what, const std::vector<float>& got, const std::vector<double>& ref, double tol)
- `same_bits`:81 (5L) void same_bits(const char* what, const void* a, const void* b, size_t bytes)
- `random_rows`:98 (23L) void random_rows(int type, uint8_t* dst, int rows, int k, size_t row_bytes)
- `make_experts`:123 (41L) Experts make_experts(int type, int blobs = kBlobs, bool deq_w = true)
- `to_half_bits`:165 (3L) uint16_t to_half_bits(float v, bool bf)
- `from_half_bits`:168 (3L) double from_half_bits(uint16_t v, bool bf)
- `make_call`:185 (40L) Call make_call(int rows, bool bf, int pos0)
- `expert_call`:226 (16L) ExpertCall expert_call(const Experts& X, const Call& c, const unsigned long long* table)
- `finish_of`:243 (12L) MoeFinish finish_of(const Call& c, float* ring)
- `reference`:258 (41L) std::vector<double> reference(const Experts& X, const Call& c, int r0, int n, const std::vector<float>& ring0)
- `run`:300 (6L) void run(const Experts& X, Call& c, const MoeFinish& f, const unsigned long long* table, cudaStream_t st)
- `test_format`:307 (214L) void test_format(int type) [unchecked-cuda-stmt]
- `bench`:523 (55L) void bench(int type, bool same) [unchecked-cuda-stmt]
- `median`:584 (4L) float median(std::vector<float> v)
- `bench_small`:589 (66L) void bench_small(int type) [unchecked-cuda-stmt,checks-cuda]
- `main`:658 (25L) int main(int argc, char** argv) [checks-cuda]

#### `src/models/inkling2/kernels/glue.cu` (23)

- `check`:44 (4L) void check(const char* what) [checks-cuda,throws]
- `warp_sum`:49 (5L) __device__ __forceinline__ float warp_sum(float v) [warp32]
- `warp_totals12`:59 (14L) __device__ __forceinline__ float warp_totals12(const float (&p)[12], int lane) [warp32]
- `q8_store3`:78 (30L) __device__ __forceinline__ void q8_store3(const float (&y)[kPer], Q81* row, int w, int lane) [warp32]
- `mix_rows`:114 (58L) __device__ __forceinline__ void mix_rows(const float (&v)[kMaxMix][kPer], int n, const float (&qv)[kPer], floa [barrier,warp32]
- `load_row`:174 (4L) __device__ __forceinline__ void load_row(const float* __restrict__ p, float (&x)[kPer])
- `norm_out`:182 (34L) __device__ __forceinline__ void norm_out(const float (&x)[kPer], const float (&w)[kPer], float eps, void* q8,  [barrier,reinterpret]
- `kv_read_ahead`:227 (32L) __device__ __forceinline__ void kv_read_ahead(const MixNorm& a) [HIP-branch]
- `mix_norm_kernel`:260 (43L) __global__ void __launch_bounds__(kThreads) mix_norm_kernel(MixNorm a)
- `ctrl_down_kernel`:315 (92L) template<int O, int RMAX> __global__ void __launch_bounds__(kDownWarps * 32) ctrl_down_kernel(CtrlArgs a, int  [barrier,reinterpret]
- `butterfly_halve`:410 (11L) template <int L, int M, int N> __device__ __forceinline__ void butterfly_halve(float (&v)[N], int lane) [warp32]
- `ctrl_down_wide_kernel`:425 (279L) template<int O, int RMAX> __global__ void __launch_bounds__(kDownWarps * 32) ctrl_down_wide_kernel(CtrlArgs a, [barrier,warp32,HIP-branch,reinterpret]
- `ctrl_up_kernel`:708 (82L) __global__ void __launch_bounds__(256) ctrl_up_kernel(CtrlArgs a, int rows_all) [barrier,warp32,HIP-branch,reinterpret]
- `ctrl_up_rows_kernel`:795 (63L) template <int RANK> __global__ void __launch_bounds__(256) ctrl_up_rows_kernel(CtrlArgs a, int rows_all) [barrier,HIP-branch,reinterpret]
- `ctrl_blend_kernel`:860 (12L) __global__ void __launch_bounds__(kThreads) ctrl_blend_kernel(CtrlArgs a)
- `prepare_kernel`:877 (32L) __global__ void __launch_bounds__(128) prepare_kernel(AttnPrep a) [reinterpret]
- `post_attn_kernel`:912 (70L) __global__ void __launch_bounds__(kThreads) post_attn_kernel(PostAttn a)
- `check_rows`:983 (3L) void check_rows(int rows, const char* what) [throws]
- `mix_norm`:989 (9L) void mix_norm(const MixNorm& a, int n_out, int rows, void* stream) [launch,throws]
- `ctrl_scratch_floats`:999 (3L) size_t ctrl_scratch_floats(int rank)
- `controllers`:1003 (33L) void controllers(const CtrlArgs& a, int streams, int rows, void* stream) [launch,throws]
- `decode_prepare`:1037 (6L) void decode_prepare(const AttnPrep& a, int rows, void* stream) [launch]
- `post_attn`:1044 (7L) void post_attn(const PostAttn& a, int rows, void* stream) [launch,throws]

#### `src/models/inkling2/kernels/kernels_parity.cpp` (65)

- trivial/accessor grouped: `f2h`:132, `tanhd`:133, `sig`:134, `kv_bytes`:140, `kv_tag`:141, `kv_set`:142, `kv_set`:143, `kv_pad_start`:145, `e4m3_code`:148, `e4m3_value`:149
- `randn`:46 (6L) std::vector<float> randn(size_t n, float s = 1.f, float mean = 0.f)
- `fixed_values`:52 (10L) std::vector<float> fixed_values(size_t n, float scale, uint32_t state)
- `dev`:66 (6L) template <class T> T* dev(const std::vector<T>& h)
- `host`:72 (5L) template <class T> std::vector<T> host(const T* d, size_t n)
- `poisoned`:78 (6L) uint8_t* poisoned(size_t n) [unchecked-cuda-stmt]
- `zeros`:84 (6L) template <class T> T* zeros(size_t n) [unchecked-cuda-stmt]
- `report`:91 (11L) void report(const char* what, const std::vector<float>& got, const std::vector<double>& ref, double tol)
- `same_bits`:102 (5L) void same_bits(const char* what, const void* a, const void* b, size_t bytes)
- `print_hash`:108 (6L) uint64_t print_hash(const char* what, const std::vector<uint8_t>& b)
- `bytes_of`:114 (4L) template <class T> std::vector<uint8_t> bytes_of(const std::vector<T>& v) [reinterpret]
- `time_us`:119 (8L) double time_us(const std::function<void()>& f, int n = 50) [unchecked-cuda-stmt]
- `h2d`:127 (5L) double h2d(uint16_t h)
- `e2m1_code`:150 (13L) uint32_t e2m1_code(double v)
- `e2m1_value`:163 (4L) double e2m1_value(uint32_t c)
- `hadamard128_ref`:168 (25L) void hadamard128_ref(double* x)
- `put_row`:195 (45L) void put_row(Kv kv, const float* x, uint8_t* row, double* got)
- `kv_rows`:241 (10L) std::vector<uint8_t> kv_rows(Kv kv, size_t rows, float s, std::vector<double>* vals = nullptr)
- `get_row`:252 (21L) void get_row(Kv kv, const uint8_t* rows, size_t i, double* out)
- `mix_ref`:275 (22L) std::vector<double> mix_ref(const std::vector<const std::vector<float>*>& st, const float* q, int r)
- `norm_ref`:297 (8L) std::vector<double> norm_ref(const std::vector<double>& x, const std::vector<float>& w, double eps = 1e-6)
- `check_xh`:310 (8L) void check_xh(const char* what, const void* dxh, const std::vector<float>& x, int rows, int width)
- `check_q8`:319 (24L) void check_q8(const char* what, const void* dq8, const std::vector<float>& x, int rows, int width)
- `test_mix`:346 (58L) void test_mix()
- `test_ctrl`:407 (25L) void test_ctrl()
- `conv_input`:436 (7L) double conv_input(const std::vector<float>& y, int ld, const std::vector<float>& ring, int width, const std::v
- `test_prepare`:444 (132L) void test_prepare() [unchecked-cuda-stmt]
- `test_attention`:579 (120L) void test_attention()
- `test_post_conv`:702 (18L) void test_post_conv()
- `test_experts`:723 (103L) void test_experts() [unchecked-cuda-stmt]
- `test_heat_fold`:829 (30L) void test_heat_fold()
- `test_softcap`:860 (9L) void test_softcap()
- `test_mix_norm`:872 (91L) void test_mix_norm()
- `test_controllers`:964 (112L) void test_controllers()
- `test_decode_prepare`:1077 (43L) void test_decode_prepare() [unchecked-cuda-stmt]
- `test_attention_window`:1124 (93L) void test_attention_window() [unchecked-cuda-stmt]
- `test_post_attn`:1218 (62L) void test_post_attn()
- `test_expert_prefetch`:1282 (25L) void test_expert_prefetch() [checks-cuda]
- `test_cpu_merge`:1311 (69L) void test_cpu_merge() [unchecked-cuda-stmt,checks-cuda]
- `run`:1317 (4L) static void CUDART_CB run(void* p)
- `start`:1398 (42L) void start()
- `end`:1440 (4L) void end()
- `rows_acked`:1449 (9L) bool rows_acked(CpuBell* bell)
- `require_ack`:1461 (7L) void require_ack(CpuBell* bell, BellServer& sv, const char* where)
- `test_cpu_ring`:1471 (159L) void test_cpu_ring() [unchecked-cuda-stmt,checks-cuda]
- `test_cpu_abort`:1634 (253L) void test_cpu_abort() [unchecked-cuda-stmt,checks-cuda,reinterpret]
- `publish`:1663 (3L) void publish()
- `test_cpu_rows_reuse`:1893 (135L) void test_cpu_rows_reuse() [unchecked-cuda-stmt,checks-cuda]
- `fire`:1978 (3L) static void fire(void* p)
- `time_cpu_handoff`:2031 (95L) void time_cpu_handoff() [unchecked-cuda-stmt]
- `test_batch_window`:2130 (136L) void test_batch_window() [unchecked-cuda-stmt]
- `test_attention_window_boundary`:2270 (71L) void test_attention_window_boundary()
- `test_router_select_plan`:2342 (58L) void test_router_select_plan() [unchecked-cuda-stmt]
- `test_l2_fill`:2404 (48L) void test_l2_fill() [checks-cuda]
- `bench_projection_l2`:2457 (68L) void bench_projection_l2() [unchecked-cuda-stmt]
- `main`:2528 (36L) int main(int argc, char** argv) [checks-cuda]

#### `src/models/inkling2/kernels/kv_int8_parity.cu` (16)

- trivial/accessor grouped: `flag`:526
- `mma_ring_name`:27 (3L) static const char* mma_ring_name(const ink::Int8MmaPlanInfo& info)
- `mma_plan_name`:31 (14L) static const char* mma_plan_name(ink::Int8MmaPlan plan)
- `encode_rows`:46 (14L) __global__ void encode_rows(const float* input, uint8_t* output, int rows)
- `check_cuda`:61 (5L) static bool check_cuda(cudaError_t e, const char* what) [checks-cuda]
- `stream_read_kernel`:69 (8L) __global__ void stream_read_kernel(const int4* __restrict__ k, const int4* __restrict__ v, size_t n, int* __re
- `bench_register_ring`:82 (126L) static bool bench_register_ring() [launch,unchecked-cuda-stmt]
- `bench_attention`:212 (194L) static bool bench_attention() [unchecked-cuda-stmt]
- `random_cache`:414 (16L) static void random_cache(std::mt19937& rng, std::vector<uint8_t>& bytes, std::vector<double>& exact)
- `cpu_attention`:431 (41L) static void cpu_attention(int pos, const float* q, const float* r, const float* sink, const float* gate, const
- `same_output`:478 (4L) static bool same_output(const DecodeResult& a, int ar, const DecodeResult& b, int br)
- `output_hash`:483 (9L) static uint64_t output_hash(const DecodeResult& a, int row) [reinterpret]
- `reduced_mma_cases`:505 (20L) static std::vector<MmaCase> reduced_mma_cases()
- `check_attention_mma`:528 (280L) static bool check_attention_mma(bool reduced)
- `check_decode_graph`:814 (148L) static bool check_decode_graph(bool reduced)
- `main`:963 (103L) int main(int argc, char** argv) [launch]

#### `src/models/inkling2/kernels/kv_nvfp4_parity.cu` (13)

- trivial/accessor grouped: `e4m3_code_cpu`:68
- `encode_rows_nvfp4`:20 (9L) __global__ void encode_rows_nvfp4(const float* input, uint8_t* output, int rows, int is_key)
- `check_cuda`:30 (5L) static bool check_cuda(cudaError_t e, const char* what) [checks-cuda]
- `hadamard128_cpu`:42 (25L) static void hadamard128_cpu(float* x)
- `e4m3_value_cpu`:69 (3L) static float e4m3_value_cpu(uint32_t q)
- `e2m1_code_cpu`:72 (13L) static uint32_t e2m1_code_cpu(float v)
- `e2m1_value_cpu`:85 (4L) static double e2m1_value_cpu(uint32_t c)
- `put_row_nvfp4`:92 (20L) static void put_row_nvfp4(const float* x, bool is_key, uint8_t* row, double* held)
- `random_cache_nvfp4`:121 (19L) static void random_cache_nvfp4(std::mt19937& rng, std::vector<uint8_t>& bytes, std::vector<double>& exact)
- `cpu_attention`:141 (42L) static void cpu_attention(int pos, const float* q, const float* r, const float* sink, const float* gate, const
- `check_attention_nvfp4`:186 (123L) static bool check_attention_nvfp4()
- `bench_attention`:312 (94L) static bool bench_attention() [unchecked-cuda-stmt]
- `main`:407 (98L) int main(int argc, char** argv) [launch,checks-cuda]

#### `src/models/inkling2/kernels/ops.cu` (45)

- trivial/accessor grouped: `sigmoidf_`:64
- `check`:25 (4L) void check(const char* what) [checks-cuda,throws]
- `warp_sum`:30 (5L) __device__ __forceinline__ float warp_sum(float v) [warp32]
- `int8_scales`:35 (8L) __device__ __forceinline__ void int8_scales(const float (&v)[4], float f, int lane, float (&scale)[2]) [warp32]
- `block_sums`:45 (18L) template <int N> __device__ __forceinline__ void block_sums(float (&v)[N], float* red) [barrier]
- `block_sums_mix`:72 (19L) template <int N> __device__ __forceinline__ void block_sums_mix(float (&v)[N], float* red) [barrier]
- `attnres_mix_kernel`:92 (80L) template <int NQ> __global__ void __launch_bounds__(kMixThreads) attnres_mix_kernel(MixStates st, const float* [reinterpret]
- `ctrl_pair_norm_kernel`:175 (22L) __global__ void __launch_bounds__(kThreads) ctrl_pair_norm_kernel(const float* __restrict__ dest, const float*
- `ctrl_blend_kernel`:198 (8L) __global__ void ctrl_blend_kernel(const float* __restrict__ dest, const float* __restrict__ msg, const float* 
- `tau_of`:209 (3L) __device__ __forceinline__ float tau_of(int p, float floor_, float alpha)
- `conv_in4`:214 (7L) __device__ __forceinline__ float4 conv_in4(const float* __restrict__ y, int ld, const float* __restrict__ ring [reinterpret]
- `store_kv4`:222 (16L) __device__ __forceinline__ void store_kv4(void* cache, bool fp8, size_t idx, float v0, float v1, float v2, flo [reinterpret]
- `store_kv`:239 (17L) __device__ __forceinline__ void store_kv(void* row, bool fp8, bool int8, size_t idx, float v, const float (&sc [reinterpret]
- `attn_prepare_kernel`:259 (86L) __global__ void __launch_bounds__(kThreads) attn_prepare_kernel(AttnPrep a) [reinterpret]
- `ring_store_kernel`:347 (9L) __global__ void ring_store_kernel(const float* __restrict__ x, int ld, int off, int width, const int32_t* __re
- `ring_store`:357 (4L) void ring_store(const float* x, int ld, int off, int width, const int32_t* pos, int rows, float* ring, cudaStr [launch]
- `attn_gate_kernel`:362 (11L) __global__ void attn_gate_kernel(const float* __restrict__ attn, const float* __restrict__ yq, int64_t yq_ld,  [reinterpret]
- `post_conv_kernel`:378 (54L) __global__ void __launch_bounds__(kPostConvThreads) post_conv_kernel(const float* __restrict__ x, const int32_ [reinterpret]
- `moe_cpu_ring_kernel`:440 (37L) __global__ void __launch_bounds__(kRingThreads) moe_cpu_ring_kernel(const int32_t* __restrict__ ids, int rows, [barrier]
- `moe_cpu_rows_kernel`:480 (27L) __global__ void __launch_bounds__(kRingThreads) moe_cpu_rows_kernel(const float* __restrict__ x, int rows, int [barrier,reinterpret]
- `moe_cpu_merge_kernel`:509 (19L) __global__ void __launch_bounds__(kMergeThreads) moe_cpu_merge_kernel(const int32_t* __restrict__ ids, const u [barrier]
- `expert_read_ahead_kernel`:533 (23L) __global__ void __launch_bounds__(32) expert_read_ahead_kernel(const unsigned long long* __restrict__ blobs, c [HIP-branch]
- `expert_prefetch_kernel`:559 (29L) __global__ void __launch_bounds__(kPrefetchThreads) expert_prefetch_kernel(const int32_t* __restrict__ ids, in [barrier,reinterpret]
- `moe_combine_kernel`:589 (9L) __global__ void moe_combine_kernel(const float* __restrict__ out, const float* __restrict__ w, int k, float* _
- `softcap_kernel`:599 (10L) __global__ void softcap_kernel(float* __restrict__ x, int n, int64_t ld, float cap)
- `attnres_mix`:612 (13L) void attnres_mix(const MixStates& st, const float* queries, int n_q, int rows, float eps, float* out, int64_t  [launch,throws]
- `ctrl_pair_norm`:626 (5L) void ctrl_pair_norm(const float* dest, const float* msg, int rows, float* pair, void* stream) [launch]
- `ctrl_blend`:632 (6L) void ctrl_blend(const float* dest, const float* msg, const float* gf, int rows, float* out, void* stream) [launch]
- `attn_prepare`:639 (9L) void attn_prepare(const AttnPrep& a, int rows, void* stream) [launch]
- `attn_gate`:649 (6L) void attn_gate(const float* attn, const float* yq, int rows, float* out, void* stream, int64_t yq_ld) [launch]
- `post_conv`:656 (10L) void post_conv(const float* x, const int32_t* pos, const float* taps, float* ring, const float* add, int rows, [launch]
- `heat_fold_kernel`:667 (7L) __global__ void heat_fold_kernel(const int32_t* __restrict__ ids, const int32_t* __restrict__ layer, int row_s
- `heat_fold`:675 (6L) void heat_fold(const int32_t* ids, const int32_t* layer, int visits, int row_stride, int rows, int k, int n_ex [launch]
- `moe_cpu_rows`:682 (6L) void moe_cpu_rows(const float* x, int rows, int layer, float* x_m, CpuBell* bell, uint32_t* seq, void* stream) [launch,throws]
- `moe_cpu_ring`:689 (8L) void moe_cpu_ring(const int32_t* ids, int rows, int k, const unsigned long long* blobs, int layer, int32_t* id [launch,throws]
- `moe_cpu_merge`:698 (6L) void moe_cpu_merge(const int32_t* ids, int rows, int k, const unsigned long long* blobs, const float* cpu, flo [launch]
- `l2_fill_kernel`:708 (8L) __global__ void __launch_bounds__(256) l2_fill_kernel(const uint4* __restrict__ p, uint64_t n, uint32_t* __res
- `l2_fill`:717 (5L) void l2_fill(const void* p, uint64_t bytes, int blocks, uint32_t* sink, void* stream) [launch,throws]
- `expert_read_ahead`:723 (5L) void expert_read_ahead(const unsigned long long* blobs, const int32_t* n, uint64_t bytes, void* stream) [launch,throws]
- `expert_prefetch`:729 (6L) void expert_prefetch(const int32_t* ids, int n, const unsigned long long* blobs, uint64_t bytes, uint32_t* sin [launch,throws]
- `router_select_plan_kernel`:738 (92L) __global__ void __launch_bounds__(128) router_select_plan_kernel(const float* __restrict__ logits, const float [barrier,warp32]
- `router_select_plan_multi_kernel`:833 (148L) __global__ void __launch_bounds__(256) router_select_plan_multi_kernel(const float* __restrict__ logits, const [barrier,warp32]
- `router_select_plan`:982 (16L) void router_select_plan(const float* logits, const float* bias, int rows, int k, int n_expert, float weight_sc [launch,throws]
- `moe_combine`:999 (5L) void moe_combine(const float* out, const float* w, int rows, int k, float* y, void* stream, const int32_t* ids [launch]
- `softcap`:1005 (5L) void softcap(float* x, int rows, int n, int64_t ld, float cap, void* stream) [launch]

#### `src/models/inkling2/kernels/prep.cuh` (14)

- `warp_sum`:14 (5L) __device__ __forceinline__ float warp_sum(float v) [warp32]
- `warp_max`:19 (5L) __device__ __forceinline__ float warp_max(float v) [warp32]
- `int8_scales`:25 (8L) __device__ __forceinline__ void int8_scales(const float (&v)[4], float f, int lane, float (&scale)[2]) [warp32]
- `tau_of`:34 (3L) __device__ __forceinline__ float tau_of(int p, float floor_, float alpha)
- `conv_ring`:39 (4L) __device__ __forceinline__ float conv_ring(const float* __restrict__ ring, int ring_w, int p, int c)
- `conv_in`:45 (5L) __device__ __forceinline__ float conv_in(const float* __restrict__ y, int64_t ld, const float* __restrict__ ri
- `conv_in_at`:52 (5L) __device__ __forceinline__ float conv_in_at(const float* __restrict__ y, int64_t ld, const float* __restrict__
- `load_weights`:60 (19L) __device__ __forceinline__ void load_weights(const AttnPrep& a, int g, int w, int lane, float (&wt)[4][kConv])
- `kv_row`:83 (27L) __device__ __forceinline__ void kv_row(const AttnPrep& a, int r, int pr, int g, int w, int lane, const float (
- `kv_rows`:113 (46L) template <int N> __device__ __forceinline__ void kv_rows(const AttnPrep& a, int r0, int n, int pr0, int g, int
- `store_kv`:160 (17L) __device__ __forceinline__ void store_kv(void* row, bool fp8, bool int8, size_t idx, float v, const float (&sc [reinterpret]
- `hadamard128_warp`:180 (20L) __device__ __forceinline__ void hadamard128_warp(float (&v)[4], int lane) [warp32]
- `store_kv_nvfp4`:203 (22L) __device__ __forceinline__ void store_kv_nvfp4(void* row, const float (&val)[4], float f, bool is_key, int lan [warp32,reinterpret]
- `q_heads`:229 (44L) __device__ __forceinline__ void q_heads(const AttnPrep& a, int r, int p, int g, int w, int lane, const float ( [reinterpret]

#### `src/models/inkling2/kernels/prompt_ops.cu` (38)

- `check`:19 (4L) void check(const char* what) [checks-cuda,throws]
- `stage_to_ring_kernel`:25 (8L) __global__ void stage_to_ring_kernel(const uint4* __restrict__ k_stage, const uint4* __restrict__ v_stage, int
- `prompt_rows_kernel`:34 (8L) __global__ void prompt_rows_kernel(int32_t* __restrict__ pos, int64_t pos0, int rows, int32_t* __restrict__ bo
- `prompt_rows`:45 (5L) void prompt_rows(int32_t* pos, int64_t pos0, int rows, int32_t* bounds, void* stream) [launch]
- `remap_ids_kernel`:52 (4L) __global__ void remap_ids_kernel(int32_t* __restrict__ ids, int n, const int32_t* __restrict__ map)
- `remap_ids`:58 (5L) void remap_ids(int32_t* ids, int n, const int32_t* map, void* stream) [launch]
- `stage_to_ring`:64 (11L) void stage_to_ring(const void* k_stage, const void* v_stage, int64_t stage_cap, void* k_ring, void* v_ring, in [launch]
- `tf32_of`:79 (9L) __device__ __forceinline__ unsigned tf32_of(float f) [HIP-branch]
- `cp16_cg`:89 (7L) __device__ __forceinline__ void cp16_cg(void* dst, const void* src) [HIP-branch]
- `mma_tf32_2`:97 (15L) __device__ __forceinline__ void mma_tf32_2(float (&acc)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3 [HIP-branch]
- `quad_sum_f`:113 (4L) __device__ __forceinline__ float quad_sum_f(float v) [warp32]
- `f32_to_bf16_rne`:124 (4L) __device__ __forceinline__ uint16_t f32_to_bf16_rne(float f)
- `split_f32_2bf16`:128 (4L) __device__ __forceinline__ void split_f32_2bf16(float f, uint16_t& hi, uint16_t& lo)
- `ctrl_down_prompt_kernel`:134 (194L) __global__ void __launch_bounds__(32 * kCdW) ctrl_down_prompt_kernel(const float* __restrict__ dest, const flo [barrier,warp32,HIP-branch,reinterpret]
- `ctrl_up_blend_prompt_kernel`:335 (240L) __global__ void __launch_bounds__(32 * kCuW, 2) ctrl_up_blend_prompt_kernel(const float* __restrict__ dest, co [barrier,HIP-branch,reinterpret]
- `f32_to_bf16_rn`:581 (6L) __device__ __forceinline__ uint16_t f32_to_bf16_rn(float f)
- `bf16_to_f32_u16`:587 (3L) __device__ __forceinline__ float bf16_to_f32_u16(uint16_t h)
- `split_bf16`:590 (4L) __device__ __forceinline__ void split_bf16(float f, uint16_t& hi, uint16_t& lo)
- `ctrl_down_prompt_gfx12_kernel`:596 (96L) __global__ void __launch_bounds__(256) ctrl_down_prompt_gfx12_kernel(const float* __restrict__ dest, const flo [barrier,HIP-branch,reinterpret]
- `ctrl_up_blend_prompt_gfx12_kernel`:694 (125L) __global__ void __launch_bounds__(256) ctrl_up_blend_prompt_gfx12_kernel(const float* __restrict__ dest, const [barrier,HIP-branch,reinterpret]
- `is_gfx12_prompt_ops`:820 (9L) bool is_gfx12_prompt_ops() [checks-cuda]
- `ctrl_down_prompt`:833 (15L) void ctrl_down_prompt(const float* dest, const float* msg, const uint16_t* w_down, int rows, int rank, float*  [launch,throws,HIP-branch]
- `ctrl_up_blend_prompt`:849 (16L) void ctrl_up_blend_prompt(const float* dest, const float* msg, const float* hid, const uint16_t* w_gf, int row [launch,throws,HIP-branch]
- `emit_q8_planes_sub32`:871 (14L) __device__ __forceinline__ void emit_q8_planes_sub32(float4 v, int col, int r, int cols, int64_t sc_ld, int8_t [warp32,reinterpret]
- `rms_norm_q8_planes_prompt_kernel`:890 (35L) __global__ void __launch_bounds__(kNormQ8Threads) rms_norm_q8_planes_prompt_kernel(const float* __restrict__ x [barrier,warp32,reinterpret]
- `attn_gate_q8_planes_prompt_kernel`:929 (12L) __global__ void __launch_bounds__(kGateQ8Threads) attn_gate_q8_planes_prompt_kernel(const float* __restrict__  [reinterpret]
- `rms_norm_q8_planes_prompt`:944 (9L) void rms_norm_q8_planes_prompt(const float* x, const float* w, int rows, float eps, void* act, void* stream) [launch,reinterpret]
- `attn_gate_q8_planes_prompt`:954 (10L) void attn_gate_q8_planes_prompt(const float* attn, const float* yq, int64_t yq_ld, int rows, void* act, void*  [launch,reinterpret]
- `moe_combine_f16_kernel`:970 (26L) __global__ void __launch_bounds__(kCombF16Threads) moe_combine_f16_kernel(const uint16_t* __restrict__ out, co [barrier,reinterpret]
- `moe_combine_f16`:999 (6L) void moe_combine_f16(const uint16_t* out, const float* w, int rows, int k, float* y, void* stream, const int32 [launch,throws]
- `add_rows_kernel`:1007 (6L) __global__ void add_rows_kernel(const float4* __restrict__ x, float4* __restrict__ y, int64_t n4)
- `add_rows`:1015 (8L) void add_rows(const float* x, float* y, int rows, void* stream) [launch,reinterpret]
- `peer_rows_plan_kernel`:1028 (28L) __global__ void __launch_bounds__(kPlanRows) peer_rows_plan_kernel(const int32_t* __restrict__ ids, int rows,  [barrier,warp32]
- `peer_rows_gather_kernel`:1058 (10L) __global__ void peer_rows_gather_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids, const fl
- `peer_rows_add_kernel`:1069 (4L) __global__ void peer_rows_add_kernel(const float* __restrict__ part, const int32_t* __restrict__ row_ix, float
- `peer_rows_plan`:1075 (4L) void peer_rows_plan(const int32_t* ids, int rows, int k, const int32_t* slot_map, int32_t* row_ix, int32_t* co [launch]
- `peer_rows_gather`:1080 (6L) void peer_rows_gather(const float* x, const int32_t* ids, const float* w, int k, const int32_t* row_ix, int co [launch]
- `peer_rows_add`:1087 (5L) void peer_rows_add(const float* part, const int32_t* row_ix, int count, float* y, void* stream) [launch]

#### `src/models/inkling2/kernels/prompt_parity.cpp` (35)

- trivial/accessor grouped: `f2h`:107, `sig`:117, `kv_bytes`:124, `kv_name`:125, `key`:211, `val`:212
- `randn`:51 (6L) std::vector<float> randn(size_t n, float s = 1.f, float mean = 0.f)
- `dev`:57 (6L) template <class T> T* dev(const std::vector<T>& h)
- `host`:63 (5L) template <class T> std::vector<T> host(const T* d, size_t n)
- `zeros`:68 (6L) template <class T> T* zeros(size_t n) [unchecked-cuda-stmt]
- `report`:75 (11L) void report(const char* what, const std::vector<float>& got, const std::vector<double>& ref, double tol)
- `report`:86 (3L) void report(const char* what, const std::vector<float>& got, const std::vector<float>& ref, double tol)
- `same_bits`:89 (5L) void same_bits(const char* what, const void* a, const void* b, size_t bytes)
- `time_us`:94 (8L) double time_us(const std::function<void()>& f, int n = 20) [unchecked-cuda-stmt]
- `h2d`:102 (5L) double h2d(uint16_t h)
- `f2e4`:108 (4L) uint8_t f2e4(float f) [reinterpret]
- `e42d`:112 (5L) double e42d(uint8_t c) [reinterpret]
- `e2m1_code`:126 (13L) uint32_t e2m1_code(double v)
- `e2m1_value`:139 (4L) double e2m1_value(uint32_t c)
- `put_row`:145 (44L) void put_row(Kv kv, const float* x, uint8_t* row, double* got)
- `make`:197 (14L) void make(Kv f, int64_t n)
- `cache`:214 (9L) std::vector<uint8_t> cache(bool keys, int64_t cap, int64_t lo, int64_t hi2)
- `test_attention_prompt`:225 (342L) void test_attention_prompt() [reinterpret]
- `test_stage_to_ring`:570 (30L) void test_stage_to_ring()
- `test_router`:603 (34L) void test_router() [unchecked-cuda-stmt]
- `test_sort`:640 (53L) void test_sort()
- `test_swiglu`:696 (29L) void test_swiglu()
- `make`:735 (35L) void make(int type, int n, int F)
- `test_experts`:772 (200L) void test_experts(int type)
- `e4m3_round`:975 (4L) float e4m3_round(float v)
- `e2m1_round`:980 (10L) float e2m1_round(float x)
- `fp4_two_round`:992 (22L) std::vector<float> fp4_two_round(const float* x, int cols)
- `test_experts_fp4`:1015 (184L) void test_experts_fp4() [reinterpret]
- `test_dense`:1204 (279L) void test_dense() [unchecked-cuda-stmt,reinterpret]
- `main`:1485 (28L) int main(int argc, char** argv) [checks-cuda]

#### `src/models/inkling2/kernels/slices.hpp` (1)

- `slice_count`:13 (16L) inline int slice_count(int sms, const std::vector<int>& resident, int heads, int lo, int hi)

#### `src/models/inkling2/kernels/slices_test.cpp` (2)

- `expect`:11 (6L) void expect(bool ok, const char* what)
- `main`:19 (21L) int main()

#### `src/models/inkling2/kernels/window_plan.hpp` (1)

- `window_plan`:13 (6L) inline WindowPlan window_plan(bool probed, int plain, int ping_pong, int rings)

#### `src/models/inkling2/kernels/window_plan_test.cpp` (2)

- `expect`:12 (6L) void expect(bool ok, const char* what)
- `main`:20 (11L) int main()

#### `src/models/inkling2/loan_layout.hpp` (1)

- `next_loan_slot`:21 (9L) inline std::optional<LoanSlot> next_loan_slot(uint64_t stride, std::span<const uint64_t> regions, std::span<ui

#### `src/models/inkling2/loan_layout_test.cpp` (3)

- `plan_loan`:12 (10L) std::vector<LoanSlot> plan_loan(const std::vector<uint64_t>& strides, const std::vector<uint64_t>& regions)
- `expect`:24 (6L) void expect(bool ok, const char* what)
- `main`:32 (38L) int main()

#### `src/models/inkling2/meta.hpp` (3)

- `key_u`:14 (4L) inline uint64_t key_u(const GgufFile& g, const char* suffix)
- `validate_meta`:19 (9L) inline std::string validate_meta(const GgufFile& g)
- `describe_meta`:29 (12L) inline model::ModelDesc describe_meta(const GgufFile& g)

#### `src/models/inkling2/model.cpp` (64)

- trivial/accessor grouped: `batch_graphs_bytes`:70, `peer_room`:1049, `late_room`:1376, `learn`:1425
- `driver_floor`:75 (8L) uint64_t driver_floor()
- `quiet`:85 (7L) template <class F> void quiet(F&& f)
- `expert_stride`:108 (5L) uint64_t expert_stride(int gu_type, int d_type, uint64_t blob)
- `visit_cache_bytes`:118 (7L) uint64_t visit_cache_bytes(const Geometry& g, int layer, int64_t context, bool fp8, bool int8, bool nvfp4 = fa
- `session_bytes`:127 (11L) uint64_t session_bytes(const Geometry& g, int64_t context, bool fp8, bool int8, bool nvfp4, int cut, int card)
- `session_ring_bytes`:139 (10L) uint64_t session_ring_bytes(const Geometry& g, int64_t context, bool fp8, bool int8, bool nvfp4, int cut, int 
- `pool_bytes`:150 (7L) uint64_t pool_bytes(const Geometry& g, int64_t positions, bool fp8, bool int8, bool nvfp4, uint64_t gran, int 
- `shared_bytes`:158 (7L) uint64_t shared_bytes(const Geometry& g, bool drafter, bool head, int sessions)
- `small`:194 (24L) float* InklingModel::small(const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, std::str [checks-cuda]
- `small_bf16`:219 (24L) uint16_t* InklingModel::small_bf16(const std::string& name, uint64_t values, core::LoadPlan& reads, int file,  [checks-cuda]
- `plan`:244 (506L) model::Result InklingModel::plan(const model::LoadRequest& req, core::LoadPlan& reads, std::vector<std::unique [unchecked-cuda-stmt,checks-cuda,reinterpret]
- `release_expert_ranges`:751 (20L) bool InklingModel::release_expert_ranges()
- `discard_start_experts`:772 (31L) model::Result InklingModel::discard_start_experts(size_t first_buffer) [checks-cuda]
- `load_experts`:804 (149L) model::Result InklingModel::load_experts(core::LoadPlan& reads, int file, uint64_t& experts) [unchecked-cuda-stmt,checks-cuda,reinterpret]
- `plan_cards`:954 (8L) model::Result InklingModel::plan_cards(const model::LoadRequest& req)
- `pack_trunk_bf16`:963 (4L) bool InklingModel::pack_trunk_bf16()
- `split_spec`:968 (40L) model::SplitSpec InklingModel::split_spec(const model::GpuCards& c) [checks-cuda]
- `split_place`:1009 (9L) bool InklingModel::split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string&)
- `split_part`:1019 (3L) std::string InklingModel::split_part(size_t card)
- `gpu_report`:1023 (5L) std::string InklingModel::gpu_report(int card)
- `peer_card`:1031 (11L) bool InklingModel::peer_card(size_t, int device, std::string& err)
- `peer_rates`:1051 (20L) prefill::ShareRates InklingModel::peer_rates()
- `compute_prefill_arena_`:1072 (24L) void InklingModel::compute_prefill_arena_()
- `fill_prefill_arena`:1097 (72L) void InklingModel::fill_prefill_arena() [checks-cuda]
- `peer_spec`:1170 (7L) model::PeerSpec InklingModel::peer_spec()
- `peer_place`:1178 (65L) bool InklingModel::peer_place(const model::PeerPlacement& p, std::string& err) [unchecked-cuda-stmt,checks-cuda]
- `peer_main`:1244 (5L) std::string InklingModel::peer_main()
- `attach`:1250 (93L) model::Result InklingModel::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession> [unchecked-cuda-stmt,checks-cuda,fallback,reinterpret]
- `copy_range`:1344 (14L) bool InklingModel::copy_range()
- `trim_copies`:1361 (14L) bool InklingModel::trim_copies()
- `settle_start`:1378 (31L) model::Result InklingModel::settle_start() [checks-cuda]
- `sync_room`:1410 (4L) void InklingModel::sync_room() [checks-cuda]
- `copy_candidates`:1415 (9L) std::vector<size_t> InklingModel::copy_candidates()
- `copy_stride`:1427 (3L) uint64_t InklingModel::copy_stride(size_t pair)
- `copy_source`:1431 (7L) const uint8_t* InklingModel::copy_source(size_t pair)
- `join_placement`:1439 (8L) bool InklingModel::join_placement() [checks-cuda]
- `publish_copy`:1448 (8L) bool InklingModel::publish_copy(size_t pair, const void* ptr) [checks-cuda]
- `promote`:1457 (4L) uint64_t InklingModel::promote(uint64_t keep_free)
- `copy_room_wanted`:1462 (9L) uint64_t InklingModel::copy_room_wanted(uint64_t keep_free)
- `promote_pairs`:1472 (56L) uint64_t InklingModel::promote_pairs(const std::vector<size_t>& pairs, uint64_t keep_free) [checks-cuda]
- `note_shortage`:1529 (4L) void InklingModel::note_shortage(const std::string& where)
- `log_copy_change`:1534 (17L) void InklingModel::log_copy_change(const char* event, int64_t before, uint64_t to_map, bool always, bool warni [checks-cuda]
- `resize_reserve`:1552 (33L) bool InklingModel::resize_reserve(uint64_t free_bytes)
- `lend`:1586 (19L) bool InklingModel::lend(bool low)
- `ram_blob`:1606 (6L) const uint8_t* InklingModel::ram_blob(int l, int e)
- `cpu_layers`:1613 (6L) uint64_t InklingModel::cpu_layers()
- `stage`:1620 (27L) bool InklingModel::stage(int l, const uint8_t* want, void* stream, bool with_peer, bool from_copies) [checks-cuda]
- `demote`:1648 (55L) bool InklingModel::demote(uint64_t bytes, uint64_t& freed) [checks-cuda]
- `rebalance`:1704 (28L) int InklingModel::rebalance(int max_swaps) [checks-cuda]
- `set_prompt_arena`:1733 (15L) bool InklingModel::set_prompt_arena(uint8_t* base, uint64_t bytes)
- `loan_ready`:1751 (40L) bool InklingModel::loan_ready() [checks-cuda]
- `queue_loan`:1795 (23L) bool InklingModel::queue_loan(uint64_t budget) [checks-cuda]
- `submit_loan`:1819 (20L) bool InklingModel::submit_loan(int64_t publish_at)
- `publish_loan`:1840 (36L) bool InklingModel::publish_loan(void* stream, int64_t at) [checks-cuda]
- `drain_loan_upload`:1879 (13L) bool InklingModel::drain_loan_upload() [checks-cuda]
- `recall_loan`:1893 (51L) bool InklingModel::recall_loan(void* stream, const std::string& event) [checks-cuda]
- `take_room`:1945 (20L) Take InklingModel::take_room(uint64_t bytes)
- `give_room`:1966 (19L) bool InklingModel::give_room(uint64_t bytes)
- `lend_room`:1987 (52L) bool InklingModel::lend_room(uint64_t bytes, std::string& err) [checks-cuda,throws]
- `refill`:2040 (39L) void InklingModel::refill() [checks-cuda]

#### `src/models/inkling2/model.hpp` (64)

- trivial/accessor grouped: `desc`:75, `context`:76, `peer`:78, `pack`:80, `geo`:81, `layer`:82, `head`:83, `embedding`:84, `embed_norm`:85, `output_norm`:86, `output_query`:87, `msg_queries`:90, `device`:91, `cards`:94, `card_of`:95, `card_device`:96, `split_cut`:97, `sessions`:98, `flags`:99, `cache_fp8`:100, `kv_pool`:102, `placement_mu`:106, `kv_pool`:107, `cache_int8`:108, `cache_nvfp4`:109, `encoder`:112, `shared`:114, `dspark`:115, `on_loan`:123, `loaned_pairs`:124, `has_spill`:125, `copies`:128, `grow_short`:142, `grow_mapped`:143, `promoted`:153, `card_copies`:154, `placement_epoch`:158, `reserve`:163, `lent`:164, `wedged`:171, `held_free`:172, `elastic_keep`:175, `slots_holding`:179, `spare_given`:181, `room`:186, `account`:187, `loan_pending`:210, `loan_publish_at`:211, `loaned`:218, `all_copied`:227, `peer_runs`:229, `spill`:230, `peer_experts`:235, `peer_device`:236, `peer_held`:237, `peer_serves`:240, `peer_n`:243, `peer_base`:244, `peer_stride`:245, `peer_map`:246, `ram_n`:249, `layer_arena`:253
- `on_card`:118 (5L) bool on_card(int l, int e)
- `wedge`:167 (4L) void wedge()

#### `src/models/inkling2/pack.cpp` (5)

- trivial/accessor grouped: `num_or`:11
- `bools`:13 (6L) std::vector<bool> bools(const Json* j)
- `ints`:20 (6L) std::vector<int> ints(const Json* j)
- `loop_visits`:29 (8L) std::vector<Visit> loop_visits(int layers, int start, int end, int passes)
- `open_pack`:38 (157L) bool open_pack(const std::string& path, Pack& p, std::string& err)

#### `src/models/inkling2/pack.hpp` (4)

- trivial/accessor grouped: `looped`:32, `boundary`:33, `find`:81
- `find`:77 (4L) const TensorRef* find(const std::string& n)

#### `src/models/inkling2/peer_prefill_arena.hpp` (10)

- trivial/accessor grouped: `stage_verdict`:178
- `arena_taken`:44 (11L) inline ArenaDecision arena_taken(double link0, double link1, double rows0, double rows1, const std::vector<int
- `layer_arena`:75 (4L) inline ArenaDecision layer_arena(const LayerArgs& a, const prefill::ShareRates& r)
- `estimated_expert_rows`:84 (5L) inline std::vector<int64_t> estimated_expert_rows(int64_t chunk, int n_used, int n_expert)
- `build_layer_args`:95 (15L) inline LayerArgs build_layer_args(const std::vector<int64_t>& ram_rows, int64_t pairs, int cpu_held, double ex
- `fill_plan`:122 (11L) inline std::vector<FillRow> fill_plan(bool taken, const std::vector<int32_t>& hold_slots, int keep, uint64_t e
- `peer_run_order`:138 (6L) inline std::vector<int> peer_run_order(const std::vector<uint8_t>& peer_held)
- `main_slots`:147 (7L) inline std::vector<int32_t> main_slots(const std::vector<int32_t>& slot, const std::vector<int>& run, int take
- `peer_slots`:162 (12L) inline PeerTable peer_slots(const std::vector<int32_t>& slot, const std::vector<int>& run, int take)
- `want_slots`:183 (10L) inline std::vector<uint8_t> want_slots(const std::vector<int32_t>& ids, const std::vector<int32_t>& main_table

#### `src/models/inkling2/peer_prefill_arena_test.cpp` (2)

- `expect`:18 (6L) void expect(bool ok, const char* what)
- `main`:26 (254L) int main()

#### `src/models/inkling2/plan_charge.hpp` (8)

- trivial/accessor grouped: `image_lend_keep`:53, `image_lend_clamp`:55, `plan_batch_rows`:59
- `elastic_keep`:46 (4L) inline uint64_t elastic_keep(int sessions, uint64_t batch_graph_bytes, uint64_t floor)
- `shared_batch_slab`:62 (3L) inline uint64_t shared_batch_slab(int sessions)
- `vmm_margin`:67 (4L) inline uint64_t vmm_margin(uint64_t mapped)
- `retry_spill_need`:73 (3L) inline uint64_t retry_spill_need(uint64_t full, uint64_t device, uint64_t shortfall, uint64_t pool)
- `fit_context`:79 (20L) template <class PoolAt> int64_t fit_context(int64_t want, uint64_t room, int64_t step, PoolAt&& pool_at)

#### `src/models/inkling2/pretok_inkling2.cpp` (15)

- trivial/accessor grouped: `n`:370, `letter`:371, `mark`:372, `number`:373, `space`:374, `newline`:375, `upper`:377, `lower`:378, `lead`:380
- `case_class`:358 (6L) uint8_t case_class(uint32_t c)
- `contraction`:384 (11L) size_t contraction(const Text& t, size_t i)
- `letters_upper_lower`:397 (11L) size_t letters_upper_lower(const Text& t, size_t j)
- `letters_upper_then`:409 (8L) size_t letters_upper_then(const Text& t, size_t j)
- `match`:418 (38L) size_t match(const Text& t, size_t i)
- `pretok_inkling2`:459 (25L) void pretok_inkling2(const char* text, size_t size, std::vector<size_t>& ends)

#### `src/models/inkling2/pretok_test.cpp` (1)

- `main`:9 (40L) int main()

#### `src/models/inkling2/prompt.cpp` (52)

- trivial/accessor grouped: `take`:419, `give`:420, `tap_on`:434, `tap_off`:435, `lane_device`:561, `lane_runs`:562, `lane`:563, `b`:564, `strm`:565, `buf`:566, `quant`:786, `staged_ready`:1109, `fp4_shape`:1142, `mxfp8_shape`:1143
- `take`:59 (6L) template <class T> T* take(size_t n) [reinterpret]
- `carve`:89 (59L) void carve(Carve& c, Bufs& b, const Geometry& g, int chunk, bool has_tap = false) [throws]
- `init`:200 (76L) bool init(std::string& err) [checks-cuda]
- `open_peer_lane`:281 (72L) bool open_peer_lane() [checks-cuda]
- `arena_take`:360 (31L) bool arena_take(const LayerWeights& w, int l, int pairs, int& take, std::vector<int32_t>& main_table, PeerTabl [unchecked-cuda-stmt,checks-cuda]
- `wide_possible`:393 (6L) bool wide_possible()
- `carve_lane`:401 (11L) void carve_lane() [unchecked-cuda-stmt]
- `map`:421 (8L) WideStep map()
- `unmap`:429 (5L) bool unmap()
- `widen`:437 (17L) WideOpen widen(int n)
- `narrow`:458 (16L) bool narrow(bool drained)
- `quiet_error`:474 (6L) static void quiet_error(const char* what)
- `init_lane`:482 (54L) bool init_lane(std::string& err) [checks-cuda,reinterpret]
- `read`:537 (10L) model::Result read(const model::PrefillRequest& r, std::vector<int32_t>& hist, const std::vector<VisitCache>& 
- `read_rows`:548 (9L) model::Result read_rows(const float* rows, int n, int64_t pos, int32_t pad, std::vector<int32_t>& hist, const 
- `lanes`:558 (3L) private: int lanes()
- `bind`:567 (14L) void bind(const std::vector<VisitCache>& caches, DsparkHook& dspark, void* stream) [unchecked-cuda-stmt]
- `cross`:583 (14L) void cross(int from, const Segment& sg, int rows) [unchecked-cuda-stmt]
- `tap_across`:598 (11L) void tap_across(int t, const float* rows_dev, int rows) [unchecked-cuda-stmt]
- `run`:613 (74L) model::Result run(const int32_t* tokens, const float* emb, int n, int64_t pos, const model::PrefillRequest& r, [checks-cuda]
- `drain`:690 (20L) bool drain() [checks-cuda]
- `ok`:711 (4L) bool ok(cudaError_t e) [checks-cuda]
- `chunk`:717 (67L) bool chunk(const int32_t* tokens, const float* emb, int rows, int64_t pos0, std::string& err) [unchecked-cuda-stmt,checks-cuda,reinterpret]
- `controller`:789 (5L) void controller(const LayerWeights& w, int st, const float* dest, const float* msg, int rows, float* out)
- `messages`:796 (6L) void messages(const Step& s, const LayerWeights& w, int rows)
- `layer`:804 (120L) bool layer(const Step& s, int rows, int64_t pos0) [reinterpret]
- `experts`:927 (68L) bool experts(const LayerWeights& w, int l, int rows) [checks-cuda]
- `peer_send`:1000 (36L) int peer_send(const LayerWeights& w, int l, int rows, const int32_t* plan_table, const PeerTable& peer_table) [unchecked-cuda-stmt]
- `peer_join`:1036 (5L) void peer_join(int n) [unchecked-cuda-stmt]
- `local_experts`:1044 (51L) bool local_experts(const LayerWeights& w, int n, int rows)
- `stage_ahead`:1099 (8L) bool stage_ahead(int si)
- `staging_read`:1112 (7L) bool staging_read()
- `staging_failed`:1119 (4L) std::string staging_failed() [checks-cuda]
- `routed`:1128 (9L) const uint8_t* routed(int pairs) [unchecked-cuda-stmt,checks-cuda]
- `experts_mxfp8`:1144 (45L) bool experts_mxfp8(const LayerWeights& w, int n, int rows) [reinterpret]
- `experts_fp4`:1189 (49L) bool experts_fp4(const LayerWeights& w, int n, int rows) [reinterpret]
- `make_prompt`:1283 (5L) std::unique_ptr<PromptRunner> make_prompt(InklingModel& m, void* stream, std::string& err)
- `prompt_bytes`:1289 (6L) uint64_t prompt_bytes(const Geometry& g, bool drafter)

#### `src/models/inkling2/session.cpp` (128)

- trivial/accessor grouped: `call_rows_of`:87, `Session`:268, `batch_rows`:639, `batch_context`:644, `batch_shared`:645, `batch_stream`:646, `batch_ready`:647, `batch_key_per_seg`:648, `prefill_beside_rows`:746, `prefill_yieldable`:747, `max_window`:973, `window_cold`:974, `window_capture_ms`:975, `prompt_fold_window`:976, `copy_drafts`:977, `row_bytes`:1030, `cell_bytes`:1034, `wedged`:1036, `window_read`:1194, `kv_step`:1196, `kv_floor`:1198, `backing_bytes`:1203, `rebalances`:1286, `publish_loan`:1302, `kv_bytes_of`:1348, `conv_ring_bytes`:1349, `cell_format`:1397, `expert_pairs`:1555, `pooled_rings`:1558, `buf`:1917, `cpu_layers`:2002, `proj_bytes`:2069
- `guess_prefetch_fits`:71 (4L) bool guess_prefetch_fits(int device) [checks-cuda]
- `init`:154 (25L) bool init(InklingModel& m, cudaStream_t stream, int max_pulls, std::string& err) [checks-cuda]
- `alloc_scratch`:180 (62L) bool alloc_scratch(InklingModel& m, Scratch& x, int dev, bool first, std::string& err) [checks-cuda,reinterpret]
- `init`:326 (200L) bool init(std::string& err) [unchecked-cuda-stmt,checks-cuda]
- `prepare`:528 (4L) model::Result prepare()
- `decode_window`:533 (60L) model::Result decode_window(const model::DecodeRequest& r) [unchecked-cuda-stmt]
- `decode_kept`:595 (25L) model::Result decode_kept(model::ModelSession* const* sessions, const int* kept, int n)
- `window_limit`:623 (12L) int window_limit(int64_t pos)
- `batch_name`:641 (3L) protected: const char* batch_name()
- `batch_reserve`:649 (7L) bool batch_reserve(const model::DecodeRequest& r, std::string& err)
- `batch_stage`:656 (18L) bool batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string& err)
- `batch_end`:674 (5L) bool batch_end(std::optional<cudaError_t> synced)
- `batch_forward`:679 (6L) bool batch_forward(const model::BatchView& v, std::string&)
- `batch_take`:685 (20L) void batch_take(const model::BatchView& v, int i)
- `greedy_window`:708 (10L) static bool greedy_window(const model::BatchView& v)
- `batch_draw`:718 (17L) const int32_t* batch_draw(const model::BatchView& v, int i, std::string& err) [checks-cuda]
- `prefill_window_rows`:736 (10L) public: int prefill_window_rows()
- `prefill_chunk`:748 (75L) model::Result prefill_chunk(const model::PrefillRequest& r) [checks-cuda]
- `read_windows`:824 (17L) model::Result read_windows(const model::PrefillRequest& r, int t0, int n) [unchecked-cuda-stmt]
- `encode_image`:844 (12L) model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::Im
- `images_done`:856 (5L) void images_done()
- `prefill_embeddings`:861 (30L) model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid)
- `set_logit_bias`:892 (7L) model::Result set_logit_bias(const float* bias)
- `resample_row`:901 (17L) model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) [checks-cuda]
- `row_logprobs`:919 (11L) model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) [unchecked-cuda-stmt,checks-cuda]
- `set_low_memory`:933 (12L) model::Result set_low_memory(bool low, int64_t& expert_slots) [checks-cuda]
- `set_vram_reserve`:948 (11L) model::Result set_vram_reserve(int64_t mib, int64_t& expert_slots) [checks-cuda]
- `copy_logits`:960 (6L) model::Result copy_logits(int row, float* out) [checks-cuda]
- `set_history`:967 (4L) model::Result set_history(const int32_t* tokens, int64_t n)
- `draft_begin`:978 (15L) model::Result draft_begin(int32_t anchor, int64_t pos, int n)
- `draft_batch`:993 (24L) model::Result draft_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const
- `draft_end`:1017 (4L) model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need)
- `visit_row_bytes`:1026 (4L) size_t visit_row_bytes(bool ring)
- `stale`:1031 (3L) static model::Result stale()
- `caches_usable`:1039 (9L) bool caches_usable()
- `count_backed`:1050 (6L) void count_backed()
- `drop_stale_read_ahead`:1067 (10L) bool drop_stale_read_ahead(std::string& err) [checks-cuda]
- `grow_failed`:1079 (3L) model::Result grow_failed(const std::string& err)
- `ensure_positions`:1087 (106L) bool ensure_positions(int64_t positions, std::string& err)
- `backing_on`:1200 (3L) uint64_t backing_on(int card)
- `grow_on`:1206 (3L) uint64_t grow_on(int card, int64_t positions, int64_t dpos)
- `grow_bytes`:1209 (3L) uint64_t grow_bytes(int64_t positions, int64_t dpos)
- `trim_to`:1213 (28L) bool trim_to(int64_t keep) [unchecked-cuda-stmt]
- `fold_rows`:1244 (7L) void fold_rows(int rows, cudaStream_t st = nullptr, int row0 = 0)
- `settle_window`:1252 (3L) void settle_window(int64_t next)
- `feed_heat`:1255 (30L) bool feed_heat() [checks-cuda]
- `next_rebalance_after`:1287 (5L) int64_t next_rebalance_after(int64_t pos)
- `rebalance_copies`:1294 (8L) void rebalance_copies(int64_t at, bool request)
- `recall_loan`:1304 (5L) bool recall_loan(int64_t at)
- `served`:1309 (5L) Served served(int l, int e)
- `settle_hits`:1316 (11L) bool settle_hits()
- `lookup_share`:1328 (3L) CardShare lookup_share(const std::vector<uint32_t>& t, uint64_t& loan)
- `restart_positions`:1334 (14L) bool restart_positions(int64_t positions, int64_t at)
- `running_bytes`:1351 (5L) size_t running_bytes()
- `running_state`:1357 (31L) model::Result running_state(int64_t pos, bool save, core::RunningState& st)
- `running_restored`:1389 (7L) model::Result running_restored(int64_t pos, const uint8_t* head)
- `cells_bytes`:1399 (6L) size_t cells_bytes(int64_t positions)
- `save_cells`:1407 (31L) model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) [unchecked-cuda-stmt,checks-cuda]
- `restore_cells`:1439 (28L) model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) [unchecked-cuda-stmt,checks-cuda]
- `kv_bytes`:1468 (7L) int64_t kv_bytes()
- `kv_back`:1477 (6L) model::Result kv_back(int64_t positions)
- `kv_trim`:1483 (3L) void kv_trim(int64_t positions)
- `kv_pool_line`:1486 (8L) std::string kv_pool_line()
- `kv_room_wanted`:1496 (5L) uint64_t kv_room_wanted(int64_t positions)
- `kv_room_take`:1503 (9L) void kv_room_take()
- `expert_counts`:1516 (7L) ExpertCounts expert_counts()
- `experts_by_card`:1523 (13L) std::vector<CardExperts> experts_by_card()
- `off_card_expert_share`:1536 (6L) double off_card_expert_share()
- `expert_map`:1542 (5L) bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed)
- `info_words`:1547 (7L) std::string info_words()
- `alloc`:1561 (21L) void* alloc(size_t bytes, bool& ok) [checks-cuda]
- `refresh_tally`:1584 (18L) bool refresh_tally() [checks-cuda]
- `run_layer`:1606 (310L) void run_layer(const Visit& v, const float* hid, const float* const* blocks, int n_blocks, const float* msgs,  [unchecked-cuda-stmt,checks-cuda,throws]
- `segments`:1920 (13L) Segments segments(int slot, int card)
- `forward`:1938 (12L) bool forward(const int32_t* tokens, const float* emb, int rows, int64_t pos0, int head, std::string& err, bool
- `full_keys_of`:1952 (7L) int64_t full_keys_of(int64_t last, int rows)
- `stage`:1962 (38L) int64_t stage(const int32_t* tokens, const float* emb, int rows, int64_t pos0, const int32_t* positions, const [unchecked-cuda-stmt]
- `layers`:2006 (53L) bool layers(int rows, int head, int64_t full_keys, std::string& err, bool graphed = true) [throws]
- `body`:2062 (5L) void body(int rows, int head, int64_t full_keys)
- `drain_fills`:2074 (19L) bool drain_fills() [checks-cuda]
- `fill_blocks`:2097 (13L) int fill_blocks(int device) [checks-cuda]
- `join_sides`:2112 (16L) static void join_sides(Lane& k) [unchecked-cuda-stmt,checks-cuda,throws]
- `cross`:2132 (14L) void cross(int from, const Segment& sg, int rows) [unchecked-cuda-stmt]
- `tap_across`:2149 (11L) void tap_across(int t, const float* rows_dev, int rows) [unchecked-cuda-stmt]
- `visits_and_head`:2161 (87L) void visits_and_head(int rows, int head, int64_t full_keys) [unchecked-cuda-stmt]
- `admit`:2252 (10L) bool admit(std::string& err)
- `complete`:2264 (14L) bool complete(cudaError_t synced) [checks-cuda]
- `release`:2279 (3L) void release()
- `end_call`:2283 (7L) model::Result end_call(const char* failed) [checks-cuda]
- `check`:2299 (8L) bool check(std::string& err) [checks-cuda]
- `device_bias`:2308 (17L) bool device_bias(float*& dev, const float* host, std::string& err) [checks-cuda]
- `device_mask`:2326 (17L) bool device_mask(uint32_t*& dev, const uint32_t* host, std::string& err) [checks-cuda]
- `pick`:2345 (10L) bool pick(const model::DecodeRequest& r, int t0, int rows, std::string& err) [checks-cuda]
- `draw`:2357 (9L) const int32_t* draw(const model::DecodeRequest& r, int t0, int rows, std::string& err, cudaStream_t st) [checks-cuda]
- `draw_setup`:2368 (47L) bool draw_setup(const model::DecodeRequest& r, int t0, int rows, std::string& err, cudaStream_t st) [checks-cuda]
- `make_session`:2502 (5L) std::unique_ptr<model::ModelSession> make_session(InklingModel& model, std::string& err)

#### `src/models/inkling2/spill.cpp` (5)

- trivial/accessor grouped: `round_up`:9
- `plan_spill`:12 (87L) bool plan_spill(int n_layers, int n_expert, const std::vector<uint64_t>& stride, uint64_t gran, const std::vec
- `stage_plan`:100 (19L) std::vector<StageOp> stage_plan(int n_spill, const uint8_t* card, const uint8_t* want, bool kept)
- `copy_layout`:120 (6L) CopyLayout copy_layout(const std::vector<uint64_t>& strides, uint64_t gran)
- `keep_for`:127 (5L) int64_t CopyLayout::keep_for(int64_t n, uint64_t mapped, uint64_t bytes)

#### `src/models/inkling2/spill.hpp` (8)

- trivial/accessor grouped: `any`:37, `aligned`:71, `bytes`:77, `pages`:78, `resume_trims`:108
- `append`:72 (5L) void append(uint64_t stride)
- `give_back`:88 (9L) template <class Room, class Copies, class Demote> bool give_back(uint64_t free, Room room, Copies copies, Demo
- `kept_positions`:100 (3L) inline int64_t kept_positions(int64_t need, int64_t step, int64_t base, int64_t context)

#### `src/models/inkling2/spill_test.cpp` (2)

- `expect`:17 (6L) void expect(bool ok, const char* what)
- `main`:25 (400L) int main()

#### `src/models/inkling2/tokenizer_test.cpp` (1)

- `main`:19 (47L) int main(int argc, char** argv)

#### `src/models/inkling2/vision.cpp` (2)

- `plan_image`:6 (24L) bool plan_image(int w, int h, ImagePlan& p, std::string& err)
- `encoder_input`:31 (19L) vision::Image encoder_input(const vision::Image& src, const std::vector<uint8_t>& alpha, const ImagePlan& p)

#### `src/models/inkling2/vision.hpp` (1)

- trivial/accessor grouped: `cells`:32

#### `src/models/inkling2/vision_encoder.cpp` (6)

- trivial/accessor grouped: `region_cells`:12, `weights_bytes`:18, `region_bytes`:19
- `stage`:21 (19L) bool ImageEncoder::stage(const core::FileRange& section, int n_embd, std::string& err)
- `run`:41 (11L) bool ImageEncoder::run(const vision::Image& src, const std::vector<uint8_t>& alpha, const ImagePlan& plan, std
- `encode`:53 (17L) bool ImageEncoder::encode(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::Ima

#### `src/models/inkling2/vision_encoder.hpp` (3)

- trivial/accessor grouped: `staged`:31, `set_lender`:33, `release`:43

#### `src/models/inkling2/vision_parity.cpp` (8)

- trivial/accessor grouped: `ms_since`:37
- `rel_l2`:39 (5L) double rel_l2(const float* a, const float* ref, size_t n)
- `min_row_cosine`:45 (12L) double min_row_cosine(const std::vector<float>& a, const std::vector<float>& b, int width)
- `gate`:58 (5L) void gate(const std::string& what, double got, double limit)
- `stem`:64 (6L) std::string stem(const std::string& path)
- `has_ext`:71 (3L) bool has_ext(const std::string& path, const char* ext, size_t n)
- `write_f32`:75 (6L) bool write_f32(const std::string& path, const std::vector<float>& v)
- `main`:84 (94L) int main(int argc, char** argv)

#### `src/models/inkling2/vision_test.cpp` (4)

- `expect`:22 (6L) void expect(bool ok, const std::string& what)
- `check_plan`:29 (11L) void check_plan(int w, int h, int cols, int rows, bool scaled, int sw = 0, int sh = 0)
- `read_file`:41 (4L) std::vector<uint8_t> read_file(const char* path)
- `main`:48 (74L) int main(int argc, char** argv)

#### `src/models/inkling2/walk.cpp` (3)

- `walk`:8 (47L) bool walk(const Geometry& g, Walk& w, std::string& err)
- `split_walk`:56 (36L) std::vector<Segment> split_walk(const Geometry& g, const Walk& w, const std::vector<int>& card_of)
- `split_handoffs`:93 (8L) int split_handoffs(const Geometry& g, int cut)

#### `src/models/inkling2/walk_test.cpp` (9)

- `expect`:21 (6L) void expect(bool ok, const char* what, int visit)
- `reference`:38 (37L) std::vector<Reads> reference(const Geometry& g, int& final_hid, std::vector<int>& final_blocks)
- `check`:76 (43L) void check(int layers, int block, int passes)
- `check_split`:122 (50L) void check_split(int cut)
- `write_pack_file`:173 (34L) bool write_pack_file(const std::filesystem::path& path, const std::string& meta, const std::string& layout) [reinterpret]
- `make_meta`:208 (23L) std::string make_meta(int n_expert, int n_used, int n_ff_exp, const std::string& tensors_json)
- `make_layout`:232 (8L) std::string make_layout(int layers, unsigned long long blob_bytes, int dup_layer = -1)
- `check_pack_validation`:241 (37L) void check_pack_validation() [reinterpret]
- `main`:281 (40L) int main()

#### `src/models/inkling2/wide_chunk.hpp` (8)

- trivial/accessor grouped: `WideChunk`:30, `wide`:89, `stuck`:90
- `open`:33 (31L) WideOpen open(uint64_t bytes, bool tap)
- `close`:66 (23L) WideClose close(bool drained)
- `refund`:94 (7L) bool refund()
- `left_out`:109 (8L) inline void left_out(const std::vector<size_t>& before, const std::vector<size_t>& after, std::vector<uint8_t>
- `restored`:120 (7L) template <class Has> bool restored(const std::vector<size_t>& pairs, Has&& has, bool fenced)

#### `src/models/inkling2/wide_chunk_test.cpp` (12)

- trivial/accessor grouped: `even`:68
- `expect`:18 (6L) void expect(bool ok, const char* what)
- `take`:31 (8L) Take take(uint64_t bytes)
- `give`:39 (7L) bool give(uint64_t bytes) [throws]
- `map`:46 (5L) WideStep map()
- `unmap`:51 (6L) bool unmap()
- `tap_on`:57 (5L) WideStep tap_on()
- `tap_off`:62 (6L) bool tap_off()
- `set`:76 (5L) void set(std::vector<size_t> v)
- `demote`:81 (6L) void demote(size_t n)
- `promote`:87 (8L) void promote(const std::vector<size_t>& pairs, size_t room)
- `main`:98 (154L) int main() [throws]

### engine/models/deepseek41 — 958 functions


#### `include/basalt/models/deepseek41/attn_index.hpp` (4)

- trivial/accessor grouped: `window_rows`:20, `win_row_bytes`:43, `comp_row_bytes`:44, `idx_row_bytes`:45

#### `include/basalt/models/deepseek41/kernels.hpp` (1)

- trivial/accessor grouped: `n_cols`:67

#### `include/basalt/models/deepseek41/vision.hpp` (2)

- trivial/accessor grouped: `n_patches`:27, `n_tokens`:28

#### `src/models/deepseek41/adapter.cpp` (17)

- trivial/accessor grouped: `arch`:32, `validate`:35, `describe`:37, `make_model`:45, `tokenizer_spec`:52, `pretokenizer`:73, `max_slots`:76, `pooled_slots`:78, `reads_beside`:80, `gpu_modes`:81, `make_adapter`:159
- `shipped_profiles`:40 (4L) std::vector<std::string> shipped_profiles(const std::string& key)
- `side_tables`:47 (4L) std::vector<model::SideTableSpec> side_tables(const model::ModelDesc&)
- `tool_form`:55 (17L) program::grammar::ToolForm tool_form()
- `parse_flag`:84 (15L) bool parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o, int& code)
- `finish_flags`:101 (48L) std::optional<int> finish_flags(program::CommonOptions& o)
- `token_names`:151 (4L) model::TokenNames token_names()

#### `src/models/deepseek41/attn_batch.cpp` (18)

- trivial/accessor grouped: `index_mode`:38, `attn_batch_token_bytes`:419
- `kv_source`:25 (7L) int kv_source(int il)
- `index_source`:32 (6L) int index_source(int il)
- `sizes`:49 (19L) Sizes sizes(CacheFormat f)
- `init`:86 (30L) bool init(std::string& err) [unchecked-cuda-stmt,checks-cuda]
- `run`:117 (17L) bool run(int il, int64_t pos0, int T, const float* x, float* out, void* stream, std::string& err)
- `compress_only`:135 (10L) bool compress_only(int il, int64_t pos0, int T, const float* x, void* stream, std::string& err)
- `upload_positions`:146 (28L) private: void upload_positions(int64_t pos0, int T, cudaStream_t st) [unchecked-cuda-stmt]
- `select_fixed`:181 (16L) void select_fixed(int S, void* stream) [unchecked-cuda-stmt]
- `gemm`:199 (18L) void gemm(const DevTensor* w, int rows, int cols, const void* xq, int S, float* dst, void* stream)
- `dense_in`:218 (20L) bool dense_in(int il, int s0, int S, const float* x, void* stream, std::string& err)
- `dense_out`:239 (28L) bool dense_out(int il, int S, float* out, void* stream, std::string& err)
- `compress_sub`:269 (28L) bool compress_sub(int il, const float* x, const int32_t* d_pos, int S, void* stream, std::string& err)
- `sub`:299 (83L) bool sub(int il, int64_t pos0, int s0, int S, const float* x, void* stream, std::string& err)
- `alloc`:383 (9L) template <class P> bool alloc(P** p, size_t bytes) [unchecked-cuda-stmt,checks-cuda]
- `attn_batch_fixed_bytes`:414 (4L) uint64_t attn_batch_fixed_bytes(CacheFormat format)
- `make_attn_batch`:421 (6L) std::unique_ptr<AttnBatch> make_attn_batch(const DsModel& model, const AttnCaches& caches, int max_tokens, int

#### `src/models/deepseek41/attn_dense.cu` (2)

- `rms_norm_rows_kernel`:10 (15L) __global__ void __launch_bounds__(256) rms_norm_rows_kernel(float* x, const float* w, int n, float eps) [barrier,warp32]
- `rms_norm_rows`:28 (3L) void rms_norm_rows(float* x, const float* w, int n, float eps, int rows, void* stream) [launch]

#### `src/models/deepseek41/context_policy.hpp` (13)

- trivial/accessor grouped: `latent_row_bytes`:24, `index_row_bytes`:25, `cell_format`:27, `cache_rows`:55, `workspace_bytes`:99
- `cache_format`:17 (6L) inline bool cache_format(const std::string& name, CacheFormat& f)
- `owns_cache`:36 (6L) inline bool owns_cache(int layer, int ratio)
- `split_cuts`:47 (6L) inline std::vector<int> split_cuts(int n_layers)
- `choose_drafter_card`:64 (18L) inline int choose_drafter_card(const uint64_t room[2], const uint64_t base_no_drafter[2], const uint64_t exper
- `mean_expert_slot_bytes`:84 (5L) inline void mean_expert_slot_bytes(const std::vector<uint64_t>& layer_avg_blob, int cut, uint64_t out[2])
- `cache_bytes`:91 (6L) inline uint64_t cache_bytes(int64_t positions, const std::vector<int>& ratios, CacheFormat f)
- `context_bytes`:102 (3L) inline uint64_t context_bytes(int64_t positions, const std::vector<int>& ratios, CacheFormat f)
- `plan_context`:116 (27L) inline Plan plan_context(int64_t requested, int64_t native, uint64_t free_bytes, const std::vector<int>& ratio

#### `src/models/deepseek41/context_policy_test.cpp` (4)

- `plan_context_f`:22 (3L) Plan plan_context_f(int64_t requested, int64_t native, uint64_t free_bytes, const std::vector<int>& ratios)
- `kv_source`:27 (7L) int kv_source(int il)
- `cut_reads_own_caches`:36 (5L) bool cut_reads_own_caches(int cut, int n_layers)
- `main`:43 (103L) int main()

#### `src/models/deepseek41/dspark.cpp` (40)

- trivial/accessor grouped: `Impl`:178, `DsparkDrafter`:870, `feature_floats`:916, `device`:922, `device_bytes`:923, `kept`:924, `open_window`:926, `reset`:933
- `gguf_problem`:49 (20L) std::string gguf_problem(const GgufFile& g)
- `alloc`:227 (8L) bool alloc(void** p, size_t bytes) [unchecked-cuda-stmt,checks-cuda]
- `buf`:235 (4L) template <class T> bool buf(T*& p, size_t count)
- `upload`:240 (4L) bool upload(const void* src, size_t bytes, void** dst, size_t pad = 0) [checks-cuda]
- `load`:245 (8L) bool load(const core::FileRange& section, const std::string& ranking, int keep, std::string& err)
- `kept_experts`:255 (13L) std::vector<std::vector<int>> kept_experts(const std::string& ranking, int asked)
- `read`:269 (280L) bool read(const core::FileRange& section, const std::string& ranking, int keep_asked, std::string& err) [checks-cuda]
- `ring_of`:551 (5L) uint16_t* ring_of(int w, int l)
- `bind`:558 (9L) void bind(int w) [unchecked-cuda-stmt]
- `project`:570 (11L) void project(const float* f, const int32_t* pos, int n, uint16_t* const* rows, int slots, cudaStream_t s)
- `inject_staged`:583 (7L) void inject_staged(int w, int n) [unchecked-cuda-stmt]
- `after`:591 (4L) static void after(cudaStream_t from, cudaStream_t to, cudaEvent_t ev) [unchecked-cuda-stmt]
- `run_body`:598 (74L) void run_body()
- `run_head`:675 (26L) void run_head(int n, bool draw_stochastic) [unchecked-cuda-stmt]
- `run_stage_pre_attn_batch`:703 (23L) void run_stage_pre_attn_batch(int S, int l)
- `run_stage_post_ffn_batch`:728 (37L) void run_stage_post_ffn_batch(int S, int l)
- `run_body_batch_seg`:767 (15L) void run_body_batch_seg(int S, int seg)
- `run_mqa_batch`:784 (26L) void run_mqa_batch(int S, int l, const DsparkBatchItem* items)
- `run_head_batch`:812 (31L) void run_head_batch(int S, int n, bool draw_stochastic) [unchecked-cuda-stmt]
- `launch`:845 (23L) template <class F> bool launch(cudaGraphExec_t& exec, F&& body, std::string& err) [checks-cuda]
- `dspark_kept_experts`:879 (18L) std::vector<std::vector<int>> dspark_kept_experts(const std::vector<std::pair<int32_t, int32_t>>& ranked, int 
- `create`:898 (17L) std::unique_ptr<DsparkDrafter> DsparkDrafter::create(const DsModel& main, int device, const std::string& ranki
- `feature_slot`:917 (5L) int DsparkDrafter::feature_slot(int il)
- `forget_from`:928 (4L) void DsparkDrafter::forget_from(int w, int64_t pos)
- `inject`:935 (23L) bool DsparkDrafter::inject(int w, int64_t pos0, int n_rows, const float* features, std::string& err)
- `inject_device`:959 (40L) bool DsparkDrafter::inject_device(int w, int64_t pos0, int n_rows, const float* dev_features, void* ready_stre [unchecked-cuda-stmt,checks-cuda]
- `stage`:1000 (29L) bool DsparkDrafter::stage(int w, int64_t pos0, int n_rows, const float* features, void* ready, std::string& er [unchecked-cuda-stmt,checks-cuda]
- `commit`:1030 (17L) bool DsparkDrafter::commit(int w, int64_t pos0, int n_rows, std::string& err)
- `after_staging`:1048 (3L) void DsparkDrafter::after_staging(void* stream)
- `draft_begin`:1052 (63L) bool DsparkDrafter::draft_begin(int w, int32_t anchor, int64_t pos, int n_out, std::string& err, const DsparkD [unchecked-cuda-stmt,checks-cuda]
- `draft_end`:1116 (33L) bool DsparkDrafter::draft_end(DsparkDraft& out, std::string& err) [checks-cuda]
- `draft_batch`:1150 (121L) bool DsparkDrafter::draft_batch(const DsparkBatchItem* items, int count, DsparkDraft* out, std::string& err) [unchecked-cuda-stmt,checks-cuda]

#### `src/models/deepseek41/dspark.hpp` (2)

- `dspark_ranking_file`:33 (3L) inline std::string dspark_ranking_file()
- `dspark_ranking_path`:38 (3L) inline std::string dspark_ranking_path(const std::string& profile_dir)

#### `src/models/deepseek41/dspark_kernels.cu` (57)

- trivial/accessor grouped: `bf16f`:244
- `stage_q8`:39 (15L) __device__ __forceinline__ void stage_q8(const Q81* __restrict__ x, int nb, XBlock* xs) [reinterpret]
- `e2m1x4`:61 (4L) __device__ __forceinline__ int e2m1x4(uint32_t q)
- `warp_sum`:66 (5L) __device__ __forceinline__ float warp_sum(float v) [warp32]
- `row_load`:75 (12L) template <int ITERS> __device__ __forceinline__ void row_load(const unsigned char* row, int nb, int lane, uint [reinterpret]
- `row_dot`:90 (22L) template <int ITERS> __device__ __forceinline__ float row_dot(const uint32_t (&w)[ITERS][5], const XBlock* xs,
- `k_gate_up`:116 (40L) template <int ITERS> __global__ void __launch_bounds__(256) k_gate_up(const unsigned char* __restrict__ gw, co [barrier,reinterpret]
- `k_down`:158 (34L) template <int ITERS> __global__ void __launch_bounds__(256) k_down(const unsigned char* __restrict__ dw, int n [barrier,reinterpret]
- `k_combine`:193 (8L) __global__ void k_combine(const float* __restrict__ d, const float* __restrict__ w, const float* __restrict__ 
- `block_sum`:202 (10L) __device__ float block_sum(float v, float* scratch) [barrier]
- `k_kv_rope`:213 (22L) __global__ void k_kv_rope(const float* __restrict__ raw, const float* __restrict__ norm_w, const int32_t* __re [barrier]
- `k_hc_mean`:236 (7L) __global__ void k_hc_mean(const float* __restrict__ x, int n, float* __restrict__ out, int out_stride)
- `k_markov_gather`:246 (4L) __global__ void k_markov_gather(const uint16_t* __restrict__ w1, const int32_t* __restrict__ tok, float* __res
- `k_markov_gather_batch`:251 (6L) __global__ void k_markov_gather_batch(const uint16_t* __restrict__ w1, const int32_t* __restrict__ dtok_batch,
- `k_markov_bias`:259 (18L) __global__ void k_markov_bias(const uint16_t* __restrict__ w2, const float* __restrict__ w1p, const float* __r [barrier,reinterpret]
- `k_markov_bias_batch`:279 (34L) __global__ void k_markov_bias_batch(const uint16_t* __restrict__ w2, const float* __restrict__ w1p_batch, cons [barrier,reinterpret]
- `k_conf`:314 (9L) __global__ void k_conf(const float* __restrict__ w, const float* __restrict__ h, const float* __restrict__ w1p
- `k_conf_batch`:324 (13L) __global__ void k_conf_batch(const float* __restrict__ w, const float* __restrict__ hcout, int h_rows_per_slot
- `argmax_better`:346 (3L) __device__ __forceinline__ bool argmax_better(float v, int i, float bv, int bi)
- `k_argmax_batch`:350 (54L) __global__ void k_argmax_batch(const float* __restrict__ col_batch, int n_vocab, int32_t* __restrict__ dtok_ba [barrier,warp32]
- `check`:405 (4L) void check(const char* what) [checks-cuda,throws]
- `dspark_moe_gate_up`:412 (14L) void dspark_moe_gate_up(const void* gate_w, const void* up_w, int n_in, int n_ff, const void* x_q8_1, const in [launch,throws]
- `dspark_moe_down`:427 (11L) void dspark_moe_down(const void* down_w, int n_ff, int n_out, const void* h_q8_1, const int32_t* ids, int n_to [launch,throws]
- `dspark_moe_combine`:439 (6L) void dspark_moe_combine(const float* d, const float* w, const float* shared, int n_tokens, int k, int n, float [launch]
- `dspark_kv_rope`:446 (6L) void dspark_kv_rope(const float* raw, const float* norm_w, const int32_t* pos, int n_tokens, float eps, const  [launch,reinterpret]
- `k_block_inputs`:455 (14L) __global__ void k_block_inputs(const int32_t* __restrict__ meta, int n_meta, const float4* __restrict__ emb, c
- `k_block_inputs_batch`:470 (30L) __global__ void k_block_inputs_batch(const int32_t* __restrict__ meta, int meta_stride, const float4* __restri
- `k_compact_rows`:501 (9L) __global__ void k_compact_rows(const float4* __restrict__ src, int src_rows_per_slot, int dst_rows_per_slot, i
- `k_fill_positions`:511 (3L) __global__ void k_fill_positions(int32_t* pos, int64_t pos0, int n)
- `k_commit_rows`:516 (9L) __global__ void k_commit_rows(const uint4* __restrict__ staged, int stage_slots, uint4* ring0, uint4* ring1, u
- `dspark_block_inputs`:527 (8L) void dspark_block_inputs(const int32_t* meta, int n_meta, const float* emb, const float* mask, int n, int rows [launch,reinterpret]
- `dspark_block_inputs_batch`:536 (11L) void dspark_block_inputs_batch(const int32_t* meta, int meta_stride, int n_slots, const float* emb, const floa [launch,reinterpret]
- `dspark_compact_rows`:548 (8L) void dspark_compact_rows(const float* src, int n_slots, int src_rows_per_slot, int dst_rows_per_slot, int n, f [launch,reinterpret]
- `dspark_fill_positions`:557 (5L) void dspark_fill_positions(int32_t* pos, int64_t pos0, int n, void* stream) [launch]
- `dspark_commit_rows`:563 (8L) void dspark_commit_rows(const uint16_t* staged, int stage_slots, uint16_t* ring0, uint16_t* ring1, uint16_t* r [launch,reinterpret]
- `dspark_hc_mean`:572 (4L) void dspark_hc_mean(const float* x, int n_rows, int n, float* out, int out_stride, void* stream) [launch]
- `dspark_markov_gather`:577 (4L) void dspark_markov_gather(const uint16_t* w1, const int32_t* tok, float* out, void* stream) [launch]
- `dspark_markov_gather_batch`:582 (7L) void dspark_markov_gather_batch(const uint16_t* w1, const int32_t* dtok_batch, int tok_stride, int step_i, int [launch]
- `dspark_markov_bias`:590 (5L) void dspark_markov_bias(const uint16_t* w2, const float* w1p, const float* logits, int n_vocab, float* col, vo [launch]
- `dspark_markov_bias_batch`:596 (8L) void dspark_markov_bias_batch(const uint16_t* w2, const float* w1p_batch, const float* logits, int n_vocab, in [launch,throws]
- `dspark_conf`:605 (4L) void dspark_conf(const float* w, const float* h, const float* w1p, int n_hidden, float* out, void* stream) [launch]
- `dspark_conf_batch`:610 (7L) void dspark_conf_batch(const float* w, const float* hcout, int h_rows_per_slot, int step_i, const float* w1p_b [launch]
- `dspark_argmax_batch_workspace_bytes`:618 (3L) size_t dspark_argmax_batch_workspace_bytes(int max_slots)
- `dspark_argmax_batch`:622 (9L) void dspark_argmax_batch(const float* col_batch, int n_vocab, int n_slots, int32_t* dtok_batch, int tok_stride [launch,throws]
- `ds_sample_k`:640 (5L) __device__ __forceinline__ int ds_sample_k(int32_t top_k, int n_vocab)
- `ds_take_first`:646 (6L) __device__ __forceinline__ void ds_take_first(float& bv, int& bi, float ov, int oi)
- `ds_warp_first`:653 (8L) __device__ __forceinline__ void ds_warp_first(float& bv, int& bi) [warp32]
- `ds_warp_merge_lists`:662 (40L) template <typename Sink> __device__ __forceinline__ void ds_warp_merge_lists(const int2* lists, int nl, int st
- `dspark_sample_part_dev`:703 (45L) __device__ __forceinline__ void dspark_sample_part_dev(const float* __restrict__ logits, int n_vocab, const Ds [barrier]
- `dspark_sample_merge_dev`:749 (112L) __device__ __forceinline__ void dspark_sample_merge_dev(const int2* __restrict__ cand, int n_blocks, int n_voc [warp32]
- `k_dspark_sample_part`:863 (5L) __global__ void __launch_bounds__(kSampleWarps * 32) k_dspark_sample_part(const float* __restrict__ logits, in
- `k_dspark_sample_part_batch`:869 (7L) __global__ void __launch_bounds__(kSampleWarps * 32) k_dspark_sample_part_batch(const float* __restrict__ col_
- `k_dspark_sample_merge`:879 (6L) __global__ void __launch_bounds__(32) k_dspark_sample_merge(const int2* __restrict__ cand, int n_blocks, int n
- `k_dspark_sample_merge_batch`:886 (11L) __global__ void __launch_bounds__(32) k_dspark_sample_merge_batch(const int2* __restrict__ cand_all, int n_blo
- `dspark_sample_workspace_bytes`:900 (3L) size_t dspark_sample_workspace_bytes()
- `dspark_sample_row`:904 (12L) void dspark_sample_row(const float* logits, int n_vocab, const DsparkDrawMeta* meta, int step_i, int32_t* pick [launch,throws]
- `dspark_sample_batch`:917 (13L) void dspark_sample_batch(const float* col_batch, int n_vocab, const DsparkDrawMeta* meta_batch, int step_i, in [launch,throws]

#### `src/models/deepseek41/dspark_kernels.hpp` (1)

- trivial/accessor grouped: `mxfp4_row_bytes`:15

#### `src/models/deepseek41/dspark_parity.cpp` (7)

- `scale_of`:30 (6L) float scale_of(unsigned e)
- `row_dot`:38 (12L) double row_dot(const uint8_t* row, const float* x, int n)
- `random_mxfp4`:51 (7L) std::vector<uint8_t> random_mxfp4(std::mt19937& rng, size_t rows, int n_in)
- `half_bits`:60 (14L) float half_bits(uint16_t h)
- `q8_1_values`:76 (9L) std::vector<float> q8_1_values(const std::vector<uint8_t>& q, size_t n)
- `verdict`:88 (5L) void verdict(const char* what, const dstest::Err& e, double tol)
- `main`:96 (924L) int main() [unchecked-cuda-stmt,reinterpret]

#### `src/models/deepseek41/engram_rows.hpp` (4)

- `engram_block`:24 (10L) inline EngramBlock engram_block(int type)
- `engram_row_bytes`:37 (5L) inline size_t engram_row_bytes(int type, int row_values)
- `dequantize_mxfp8_scaled`:44 (4L) inline void dequantize_mxfp8_scaled(const uint8_t* block, float* out)
- `engram_row_f32`:50 (15L) inline void engram_row_f32(int type, int n, const uint8_t* row, float* out)

#### `src/models/deepseek41/engram_rows_test.cpp` (5)

- trivial/accessor grouped: `read_u16`:18
- `ref_scale_min_k4`:22 (9L) void ref_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m)
- `ref_dequantize_row_q5_K`:34 (21L) void ref_dequantize_row_q5_K(const uint8_t* x, float* y)
- `ref_dequantize_row_q6_K`:58 (22L) void ref_dequantize_row_q6_K(const uint8_t* x, float* y)
- `main`:83 (110L) int main()

#### `src/models/deepseek41/expert_support_test.cpp` (1)

- `main`:17 (23L) int main()

#### `src/models/deepseek41/kernels/attn_index.cu` (86)

- trivial/accessor grouped: `bf16_to_f32`:81, `as_stream`:158, `cp_commit`:451, `cp_wait`:452, `cp_commit`:464, `compress_workspace_bytes`:1828, `sel_stride`:1891, `top_rows_workspace_bytes`:1932
- `rope_freq_table`:47 (21L) void rope_freq_table(const RopeParams& p, float* out)
- `warp_sum`:75 (5L) __device__ __forceinline__ float warp_sum(float v) [warp32]
- `block_sum`:84 (10L) __device__ float block_sum(float v, float* scratch) [barrier]
- `rotate_pair`:96 (8L) __device__ __forceinline__ void rotate_pair(float& x0, float& x1, float pos, float freq)
- `gemv_bf16_row`:112 (35L) __device__ __forceinline__ void gemv_bf16_row(const uint16_t* __restrict__ w, const float* __restrict__ x, int [reinterpret]
- `gemv_bf16_kernel`:149 (8L) __global__ void __launch_bounds__(32 * kGemvWarps) gemv_bf16_kernel(const uint16_t* __restrict__ w, const floa
- `check_launch`:160 (4L) void check_launch(const char* what) [checks-cuda,throws]
- `put_win`:168 (4L) __device__ __forceinline__ void put_win(float o, int c, uint8_t* rows0, size_t r, bool packed) [reinterpret]
- `put_comp`:172 (4L) __device__ __forceinline__ void put_comp(float o, int c, uint8_t* rows0, size_t r, bool packed) [reinterpret]
- `put_idx`:176 (9L) __device__ __forceinline__ void put_idx(float o, int c, uint8_t* rows0, size_t r, bool packed) [reinterpret]
- `kv_window_row`:188 (22L) __device__ __forceinline__ void kv_window_row(const float* __restrict__ raw, const float* __restrict__ norm_w, [barrier]
- `kv_window_kernel`:211 (7L) __global__ void kv_window_kernel(const float* __restrict__ raw, const float* __restrict__ norm_w, const int32_
- `kv_window_batch_kernel`:219 (6L) __global__ void kv_window_batch_kernel(const float* __restrict__ raw, const float* __restrict__ norm_w, const 
- `compress_kernel`:230 (54L) __global__ void compress_kernel(const float* __restrict__ ckv, const float* __restrict__ csc, const int32_t* _ [barrier]
- `index_key_row`:289 (10L) __device__ __forceinline__ float index_key_row(const uint16_t* __restrict__ w, const float* x, int o)
- `__cluster_dims__`:303 (51L) __global__ void __launch_bounds__(32 * kKeyRows) __global__ void __cluster_dims__(kKeyBlocks, 1, 1) [barrier,HIP-branch]
- `idx_rope_round_kernel`:359 (13L) __global__ void idx_rope_round_kernel(float* __restrict__ iq, const int32_t* __restrict__ pos, const float* __ [warp32]
- `eff_rows`:374 (3L) __device__ __forceinline__ int eff_rows(const int32_t* pos, int n_tokens, int ratio, int cap)
- `idx_score_kernel`:380 (50L) __global__ void idx_score_kernel(const float* __restrict__ iq, const float* __restrict__ iw, const int32_t* __ [barrier,reinterpret]
- `tc_smem_bytes`:442 (4L) template <int kTok> constexpr size_t tc_smem_bytes()
- `cp_async16_z`:448 (3L) __device__ __forceinline__ void cp_async16_z(void* dst, const void* src, int bytes)
- `smem_u32`:455 (3L) __device__ __forceinline__ uint32_t smem_u32(const void* p)
- `cp_async16_z`:459 (4L) __device__ __forceinline__ void cp_async16_z(void* dst, const void* src, int bytes)
- `cp_wait`:466 (4L) template <int N> __device__ __forceinline__ void cp_wait()
- `mma16864_mxfp4`:474 (14L) __device__ __forceinline__ void mma16864_mxfp4(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1, uint [HIP-branch]
- `pack_e2m1x8`:490 (27L) __device__ __forceinline__ uint32_t pack_e2m1x8(float4 f0, float4 f1, float inv_s) [HIP-branch]
- `pack_q_group32`:520 (12L) __device__ __forceinline__ uint32_t pack_q_group32(const float* q_g32, int tig, uint32_t& sb) [warp32,reinterpret]
- `load_q_mxfp4`:535 (28L) __device__ __forceinline__ void load_q_mxfp4(const float* iq, int tok_idx, int half, bool valid, uint32_t a0[4
- `idx_score_l2_tc_kernel`:690 (127L) __global__ void __launch_bounds__(kL2Threads, 6) idx_score_l2_tc_kernel( const float* __restrict__ iq, const f [barrier,warp32,reinterpret]
- `block_max_kernel`:819 (13L) __global__ void block_max_kernel(const float* __restrict__ scores, const int32_t* __restrict__ pos, int n_comp
- `mark_blocks_kernel`:833 (12L) __global__ void mark_blocks_kernel(const int32_t* __restrict__ cand, const int32_t* __restrict__ cand_n, int n [barrier]
- `order_key`:852 (5L) __device__ __forceinline__ uint32_t order_key(float f)
- `block_scan`:859 (15L) __device__ int block_scan(int flag, int& total, int* wsum) [barrier,warp32]
- `topk_block_impl`:878 (267L) __device__ void topk_block_impl(const float* __restrict__ s, int n, int K, int32_t* __restrict__ out, int out_ [fallback,barrier,warp32,reinterpret]
- `topk_block`:1146 (4L) __device__ void topk_block(const float* __restrict__ s, int n, int K, int32_t* __restrict__ out, int out_ld, i
- `topk_kernel`:1152 (12L) __global__ void __launch_bounds__(kTopkThreads) topk_kernel(const float* __restrict__ scores, int n, int K, in
- `topk_l2_kernel`:1166 (14L) __global__ void __launch_bounds__(kTopkThreads) topk_l2_kernel( const float* __restrict__ scores, int n_comp, 
- `one_scan`:1193 (24L) __device__ __forceinline__ int one_scan(int v, int& total, int* ws) [barrier,warp32]
- `pick_bin`:1222 (27L) __device__ __forceinline__ int pick_bin(int c, int need, uint32_t prefix, int shift, uint32_t& s_prefix, int&  [barrier,warp32]
- `topk_one`:1250 (70L) __device__ void topk_one(const float* __restrict__ s, int n, int K, int32_t* __restrict__ out, int out_ld, int [barrier]
- `sel_rows`:1342 (4L) __device__ __forceinline__ int sel_rows(int n, const int32_t* pos, int ratio, int block_size)
- `sel_state`:1348 (3L) __device__ __forceinline__ SelState* sel_state(SelState* st, size_t stride) [reinterpret]
- `select_begin_kernel`:1353 (13L) __global__ void __launch_bounds__(kTopkThreads) select_begin_kernel(const float* __restrict__ s, int n, int K,
- `sel_pick`:1370 (5L) __device__ __forceinline__ int sel_pick(SelState* st, int done, int K, uint32_t& s_prefix, int& s_need)
- `select_pass_kernel`:1376 (40L) __global__ void __launch_bounds__(kSelThreads) select_pass_kernel(const float* __restrict__ s, int n, int K, c [barrier]
- `select_mask_kernel`:1418 (46L) __global__ void __launch_bounds__(kSelThreads) select_mask_kernel(const float* __restrict__ s, int n, int K, c [barrier,warp32,reinterpret]
- `select_final_kernel`:1465 (84L) __global__ void __launch_bounds__(kTopkThreads) select_final_kernel(int n, int32_t* __restrict__ out, int out_ [barrier,reinterpret]
- `gemm_bf16_kernel`:1560 (89L) __global__ void __launch_bounds__(128) gemm_bf16_kernel(const uint16_t* __restrict__ w, const float* __restric [barrier,HIP-branch,reinterpret]
- `window_copy_kernel`:1651 (5L) __global__ void window_copy_kernel(const uint4* __restrict__ ring, uint4* __restrict__ stage, int stage_cap, i
- `kv_window_stage_kernel`:1657 (23L) __global__ void kv_window_stage_kernel(const float* __restrict__ raw, const float* __restrict__ norm_w, const  [barrier]
- `compress_batch_kernel`:1683 (47L) __global__ void compress_batch_kernel(const float* __restrict__ ckv, const float* __restrict__ csc, const int3 [barrier]
- `compress_state_kernel`:1732 (12L) __global__ void compress_state_kernel(const float* __restrict__ ckv, const float* __restrict__ csc, const int3
- `device_sms`:1745 (14L) int device_sms() [checks-cuda]
- `launch_idx_score_tc`:1760 (7L) template <int kTok> void launch_idx_score_tc(dim3 g, cudaStream_t s, const float* iq, const float* iw, const i [launch]
- `run_level2_tc`:1768 (13L) void run_level2_tc(const IndexerArgs& a, const float* iq, const float* iw, const int32_t* pos, int n_tokens, f [launch]
- `gemv_bf16`:1786 (6L) void gemv_bf16(const uint16_t* w, const float* x, int n_tokens, int in, int out, float* y, void* stream) [launch,throws]
- `kv_window`:1793 (7L) void kv_window(const float* kv_raw, const float* norm_w, const int32_t* pos, int n_tokens, float rms_eps, cons [launch,throws]
- `kv_window_batch`:1801 (11L) void kv_window_batch(const float* kv_raw, const float* norm_w, const int32_t* pos, int n_rows, float rms_eps,  [launch,throws]
- `index_keys`:1815 (11L) void index_keys(const CompressArgs& a, const float* pre, const int32_t* row_of, const int32_t* pos, int n_toke [launch,HIP-branch]
- `compress`:1830 (17L) void compress(const CompressArgs& a, const float* x, const int32_t* pos, int n_tokens, void* workspace, void*  [launch,throws,reinterpret]
- `compress_window`:1849 (17L) void compress_window(const CompressArgs& a, const float* x, const int32_t* pos, int n_tokens, void* workspace, [launch,throws,reinterpret]
- `compress_window_commit`:1867 (8L) void compress_window_commit(const CompressArgs& a, const int32_t* pos, int n_accepted, void* workspace, void*  [launch]
- `sel_bytes`:1886 (4L) size_t sel_bytes(int max_rows)
- `carve`:1892 (11L) IdxWs carve(void* base, int max_comp) [reinterpret]
- `select_top`:1907 (11L) void select_top(const float* scores, int n, int K, int32_t* out, int out_ld, int32_t* out_n, const int32_t* po [launch]
- `indexer_workspace_bytes`:1920 (4L) size_t indexer_workspace_bytes(int max_comp)
- `top_rows`:1925 (6L) void top_rows(const float* scores, int n, int K, int32_t* out, int out_ld, int32_t* out_n, const int32_t* pos, [launch]
- `indexer_weights`:1934 (4L) void indexer_weights(const IndexerArgs& a, const float* x, int n_tokens, void* workspace, void* stream) [throws]
- `indexer_select`:1939 (5L) void indexer_select(const IndexerArgs& a, const float* qr, const float* x, const int32_t* pos, int n_tokens, v
- `indexer_rank`:1945 (49L) void indexer_rank(const IndexerArgs& a, const float* qr, const int32_t* pos, int n_tokens, void* workspace, vo [launch,throws]
- `gemm_bf16`:1997 (6L) void gemm_bf16(const uint16_t* w, const float* x, int n_tokens, int in, int out, float* y, void* stream) [launch,throws]
- `window_stage_copy`:2004 (7L) void window_stage_copy(const uint8_t* ring, uint8_t* stage, int stage_cap, int64_t p_lo, int count, CacheForma [launch,reinterpret]
- `kv_window_stage`:2012 (8L) void kv_window_stage(const float* kv_raw, const float* norm_w, const int32_t* pos, int n_tokens, float rms_eps [launch,throws]
- `compress_batch_workspace_bytes`:2021 (3L) size_t compress_batch_workspace_bytes(int max_tokens)
- `compress_batch`:2025 (19L) void compress_batch(const CompressArgs& a, const float* x, const int32_t* pos, int n_tokens, void* workspace,  [launch,throws,reinterpret]
- `carve_batch`:2046 (10L) IdxWs carve_batch(void* base, int T, int max_comp) [reinterpret]
- `indexer_batch_workspace_bytes`:2058 (4L) size_t indexer_batch_workspace_bytes(int max_tokens, int max_comp)
- `indexer_select_batch`:2063 (39L) void indexer_select_batch(const IndexerArgs& a, const float* qr, const float* x, const int32_t* pos, int n_tok [launch,throws]

#### `src/models/deepseek41/kernels/attn_index_parity.cpp` (23)

- trivial/accessor grouped: `packed`:66, `WRB`:94, `CRB`:95, `IRB`:96
- `to_bf16`:21 (6L) uint16_t to_bf16(float f)
- `from_bf16`:27 (6L) float from_bf16(uint16_t b)
- `rand_bf16`:34 (6L) std::vector<uint16_t> rand_bf16(size_t n, uint32_t seed, float sigma)
- `make_table`:41 (7L) std::vector<float> make_table(bool compressed)
- `norm_rope`:50 (13L) void norm_rope(std::vector<double>& v, const float* w, double eps, double pos, const std::vector<float>& freq)
- `unpack_rows`:69 (16L) std::vector<float> unpack_rows(const std::vector<uint8_t>& b, const std::vector<int>& ids, int d, int rb, Roun
- `key_rows`:87 (7L) std::vector<uint8_t> key_rows(int n, uint32_t seed)
- `test_kv_window`:100 (49L) void test_kv_window(Verdict& v)
- `fnv`:167 (5L) uint64_t fnv(uint64_t h, const void* p, size_t n)
- `test_frozen`:175 (61L) void test_frozen(Verdict& v)
- `test_compress`:237 (104L) void test_compress(Verdict& v)
- `ref_scores`:348 (42L) Ref ref_scores(const std::vector<float>& qr, const std::vector<float>& x, const std::vector<uint16_t>& wq, con
- `check_topk`:393 (21L) double check_topk(Verdict& v, const char* what, const std::vector<double>& s, const int32_t* got, int got_n, i
- `test_indexer`:415 (107L) void test_indexer(Verdict& v)
- `test_top_rows`:525 (37L) void test_top_rows(Verdict& v)
- `bench_top_rows`:563 (25L) void bench_top_rows()
- `bench`:589 (78L) void bench()
- `test_kv_window_batch`:668 (43L) void test_kv_window_batch(Verdict& v) [unchecked-cuda-stmt]
- `main`:714 (18L) int main(int argc, char** argv)

#### `src/models/deepseek41/kernels/attn_mqa.cu` (34)

- trivial/accessor grouped: `rope_table_window`:74, `scales`:123, `cvt4`:124, `load4`:126, `load2`:127, `cvt4`:128, `cvt2`:129, `scales`:135, `cvt4`:136, `load4`:138, `load2`:139, `win_chunks`:631, `sel_chunks`:632
- `yarn_corr_dim`:45 (3L) float yarn_corr_dim(int n_dims, int n_ctx_orig, float n_rot, float base)
- `make_rope_table`:51 (22L) RopeTable make_rope_table(float freq_base, float freq_scale, float ext_factor, float attn_factor, float beta_f
- `rope_table_compressed`:76 (6L) RopeTable rope_table_compressed(float freq_base, float factor, float beta_fast, float beta_slow, int n_ctx_ori
- `rotate_pair`:87 (11L) __device__ __forceinline__ void rotate_pair(float& x0, float& x1, float pos, float step, float mscale, bool in
- `rope_rows_kernel`:100 (11L) __global__ void rope_rows_kernel(float* rows, int n_rows, int row_stride, int rows_per_pos, const int32_t* pos
- `cvt4`:140 (5L) static __device__ __forceinline__ void cvt4(const Raw4& v, float k[4]) [reinterpret]
- `cvt2`:145 (4L) static __device__ __forceinline__ void cvt2(const Raw2& v, float k[2]) [reinterpret]
- `mqa_tc_chunk`:164 (193L) template <bool kPacked> __device__ __forceinline__ void mqa_tc_chunk(bool kWindow, const uint8_t* base, const  [barrier,warp32,reinterpret]
- `mqa_tc_partial_kernel`:358 (42L) template <bool kPacked> __global__ void __launch_bounds__(kBlockThreads, 2) mqa_tc_partial_kernel(MqaArgs a, i [barrier]
- `mqa_tc_partial_batch_kernel`:401 (48L) template <bool kPacked> __global__ void __launch_bounds__(kBlockThreads, 2) mqa_tc_partial_batch_kernel(MqaBat [barrier]
- `mqa_partial_kernel`:452 (49L) template <class W, class C, int HB> __global__ void __launch_bounds__(kBlockThreads) mqa_partial_kernel(MqaArg [barrier,reinterpret]
- `mqa_partial_batch_kernel`:502 (55L) template <class W, class C, int HB> __global__ void __launch_bounds__(kBlockThreads) mqa_partial_batch_kernel( [barrier,reinterpret]
- `mqa_merge_kernel`:560 (13L) __global__ void __launch_bounds__(256) mqa_merge_kernel(const float* o_part, const float* ml, int n_chunks, co [reinterpret]
- `check_launch`:574 (4L) void check_launch(const char* what) [checks-cuda,throws]
- `sm_count_dev`:579 (15L) int sm_count_dev()
- `launch_partial`:597 (10L) template <class W, class C> void launch_partial(const MqaArgs& a, int n_win, int n_total, float* o_part, float [launch]
- `launch_partial_batch`:608 (12L) template <class W, class C> void launch_partial_batch(const MqaBatchArgs& a, int row0, int tile_rows, int n_wi [launch]
- `rope_rows`:623 (6L) void rope_rows(float* rows, int n_rows, int row_stride, int rows_per_pos, const int32_t* pos, const RopeTable& [launch]
- `sparse_mqa_workspace_floats`:635 (4L) size_t sparse_mqa_workspace_floats(int n_tokens, int n_sel)
- `sparse_mqa`:640 (27L) void sparse_mqa(const MqaArgs& a, float* workspace, void* stream) [launch,throws]
- `sparse_mqa_batch`:668 (38L) void sparse_mqa_batch(const MqaBatchArgs& a, int ws_cap, float* workspace, void* stream) [launch,throws]

#### `src/models/deepseek41/kernels/attn_mqa_parity.cpp` (4)

- `reference`:25 (42L) std::vector<double> reference(const Case& c, const std::vector<float>& q, const std::vector<float>& win, const
- `device_rows`:69 (25L) std::vector<uint8_t> device_rows(std::vector<float>& v, LatentType type)
- `run`:100 (82L) Result run(const Case& c, uint32_t seed, bool bench, const char* name)
- `main`:185 (162L) int main() [unchecked-cuda-stmt]

#### `src/models/deepseek41/kernels/attn_out.cu` (3)

- trivial/accessor grouped: `attn_out_scratch_floats`:39
- `attn_out_scratch_bytes`:34 (4L) size_t attn_out_scratch_bytes(int n_tokens)
- `attn_out`:41 (26L) void attn_out(const float* attn, const AttnOutWeights& w, int n_tokens, void* xq_scratch, float* oa_scratch, f [throws]

#### `src/models/deepseek41/kernels/attn_out_grouped.cu` (20)

- trivial/accessor grouped: `kqs`:194, `kbx0`:195, `dot`:196, `kqs`:202, `kbx0`:203, `dot`:204, `kqs`:211, `kbx0`:212, `dot`:213
- `load_int_b2`:69 (6L) __device__ __forceinline__ int load_int_b2(const void* ptr, int i32)
- `warp_sum`:76 (5L) __device__ __forceinline__ float warp_sum(float x) [warp32]
- `q5_q8_dot_impl`:83 (22L) __device__ __forceinline__ float q5_q8_dot_impl( const int* __restrict__ vl, const int* __restrict__ vh, const
- `q5_q8_dot`:106 (38L) __device__ __forceinline__ float q5_q8_dot(const Q5KBlock* __restrict__ bq5, const Q81Block* __restrict__ bq8, [reinterpret]
- `q6_q8_dot_impl`:147 (14L) __device__ __forceinline__ float q6_q8_dot_impl(int vl, int vh, const int* __restrict__ u, const int8_t* __res
- `q6_q8_dot`:162 (16L) __device__ __forceinline__ float q6_q8_dot(const Q6KBlock* __restrict__ w, const Q81Block* __restrict__ x, int [reinterpret]
- `q8_q8_dot`:181 (8L) __device__ __forceinline__ float q8_q8_dot(const Q80Block* __restrict__ w, const Q81Block* __restrict__ x, int [reinterpret]
- `wo_a_grouped_kernel`:217 (23L) template <typename F> __global__ void __launch_bounds__(WARPS * WARP, 1) wo_a_grouped_kernel(const typename F: [barrier]
- `wo_a_grouped_tokens_kernel`:243 (33L) template <typename F, int NT> __global__ void __launch_bounds__(WARPS * WARP, 1) wo_a_grouped_tokens_kernel(co [barrier]
- `launch`:277 (16L) template <typename F> void launch(const void* wo_a, const void* xq, float* oa, int n_tokens, cudaStream_t s) [launch]
- `wo_a_grouped`:296 (10L) bool wo_a_grouped(int type, const void* wo_a, const void* xq, float* oa, int n_tokens, void* stream) [checks-cuda,throws]

#### `src/models/deepseek41/kernels/attn_out_parity.cpp` (5)

- trivial/accessor grouped: `type_name`:20
- `put_half`:22 (4L) void put_half(uint8_t* p, float v)
- `fnv`:27 (5L) uint64_t fnv(const std::vector<float>& v)
- `run`:35 (75L) int run(int type, int T, bool bench, dstest::Verdict& v)
- `main`:113 (8L) int main()

#### `src/models/deepseek41/kernels/cache_rows.cuh` (16)

- trivial/accessor grouped: `e4m3_code`:46, `ue8m0_value`:74
- `pow2_ceil`:39 (5L) __device__ __forceinline__ float pow2_ceil(float x)
- `e4m3_value`:48 (3L) __device__ __forceinline__ float e4m3_value(uint32_t q)
- `e2m1_code`:53 (13L) __device__ __forceinline__ uint32_t e2m1_code(float v)
- `e2m1_value14`:69 (3L) __device__ __forceinline__ float e2m1_value14(uint32_t c)
- `group_amax`:77 (5L) __device__ __forceinline__ float group_amax(float v, int group) [warp32]
- `put_fp8`:86 (5L) __device__ __forceinline__ void put_fp8(float v, int c, int d, uint8_t* row)
- `put_e2m1`:93 (4L) __device__ __forceinline__ void put_e2m1(uint32_t code, int c, uint8_t* row) [warp32]
- `put_fp4`:99 (6L) __device__ __forceinline__ void put_fp4(float v, int c, int d, uint8_t* row)
- `fp4p_scale`:107 (3L) __device__ __forceinline__ float fp4p_scale(float v)
- `put_fp4p`:112 (5L) __device__ __forceinline__ void put_fp4p(float v, int c, int d, uint8_t* row)
- `round_fp4p`:119 (4L) __device__ __forceinline__ float round_fp4p(float v)
- `fp8_values`:127 (11L) template <int n> __device__ __forceinline__ void fp8_values(uint32_t codes, uint32_t scale, float* k)
- `fp4_values`:143 (15L) template <int n> __device__ __forceinline__ void fp4_values(uint32_t codes, uint32_t scale, float* k) [reinterpret]
- `fp4p_values`:160 (6L) template <int n> __device__ __forceinline__ void fp4p_values(uint32_t codes, uint32_t scale, float* k)

#### `src/models/deepseek41/kernels/cache_rows_parity.cu` (6)

- `pack_kernel`:17 (7L) __global__ void pack_kernel(const float* x, int d, int row_bytes, int kind, uint8_t* out)
- `unpack_kernel`:26 (9L) __global__ void unpack_kernel(const uint8_t* in, int d, int row_bytes, int kind, float* y) [reinterpret]
- `round_q_kernel`:36 (4L) __global__ void round_q_kernel(const float* x, float* y)
- `make_rows`:42 (24L) std::vector<float> make_rows(int n_rows, int d, int g, uint32_t seed, Round k)
- `test_kind`:67 (47L) void test_kind(Verdict& v, int kind) [launch]
- `main`:117 (6L) int main()

#### `src/models/deepseek41/kernels/engram.cu` (5)

- `warp_sum`:33 (5L) __device__ __forceinline__ float warp_sum(float v) [warp32]
- `block_sum`:39 (10L) __device__ __forceinline__ float block_sum(float v, float* red) [barrier]
- `engram_copy`:51 (28L) __device__ void engram_copy(const float* __restrict__ key, const float* __restrict__ value, const float* __res [reinterpret]
- `engram_kernel`:80 (8L) __global__ void engram_kernel(const float* __restrict__ kv, const float* __restrict__ gate_w, const float* __r
- `engram_apply`:91 (7L) void engram_apply(const float* kv, const float* gate_w, const float* keep, int n_tokens, const EngramArgs& a,  [launch,throws]

#### `src/models/deepseek41/kernels/engram_hash.cpp` (1)

- `engram_hash`:29 (53L) void engram_hash(const EngramHashParams& p, int e, const int32_t* tokens, int n, int64_t pos0, const int32_t* 

#### `src/models/deepseek41/kernels/engram_hash_test.cpp` (4)

- `check`:15 (6L) void check(bool ok, const char* what)
- `make_params`:22 (19L) EngramHashParams make_params(int n_layers, int n_gram, int n_head)
- `ref_engram_hash`:42 (35L) void ref_engram_hash(const EngramHashParams& p, int e, const int32_t* tokens, int n, int64_t pos0, const int32
- `main`:80 (93L) int main() [fallback]

#### `src/models/deepseek41/kernels/engram_parity.cpp` (3)

- `ref_apply`:20 (13L) void ref_apply(const float* kv, const std::vector<float>& gw, std::vector<double>& x, const EngramArgs& a)
- `run`:34 (5L) std::vector<float> run(const Dev<float>& gw, const std::vector<float>& kv, std::vector<float> x, int T)
- `main`:42 (189L) int main(int argc, char** argv)

#### `src/models/deepseek41/kernels/hc_parity.cpp` (10)

- trivial/accessor grouped: `DevW`:71
- `ref_coef`:20 (44L) std::vector<double> ref_coef(const float* x, const std::vector<float>& fn, const std::vector<float>& scale, co
- `run_coef`:74 (5L) std::vector<float> run_coef(const DevW& w, const std::vector<float>& x, int T, const HcArgs& a)
- `run_ws`:83 (5L) std::vector<float> run_ws(const DevW& w, const std::vector<float>& x, int T, const HcArgs& a)
- `run_pre`:89 (5L) std::vector<float> run_pre(const std::vector<float>& x, const std::vector<float>& pre, int stride, int T)
- `run_post`:95 (6L) std::vector<float> run_post(const std::vector<float>& f, const std::vector<float>& x, const std::vector<float>
- `ref_pre`:102 (9L) std::vector<double> ref_pre(const std::vector<float>& x, const std::vector<double>& pre, int t)
- `ref_post`:112 (10L) std::vector<double> ref_post(const std::vector<float>& f, const std::vector<float>& x, const std::vector<doubl
- `load_weights`:123 (5L) bool load_weights(const std::string& dir, int L, const char* kind, Weights& w)
- `main`:131 (212L) int main(int argc, char** argv)

#### `src/models/deepseek41/kernels/mqa_tc_helpers.cuh` (8)

- `ldsm4`:36 (3L) __device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p)
- `ldsm4t`:39 (3L) __device__ __forceinline__ void ldsm4t(uint32_t (&r)[4], const void* p)
- `mma16816_hacc`:42 (3L) __device__ __forceinline__ void mma16816_hacc(uint32_t (&c)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t 
- `ldsm4`:46 (5L) __device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p)
- `ldsm4t`:52 (5L) __device__ __forceinline__ void ldsm4t(uint32_t (&r)[4], const void* p)
- `mma16816_hacc`:58 (5L) __device__ __forceinline__ void mma16816_hacc(uint32_t (&c)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t 
- `e4m3x2_to_h2`:65 (4L) __device__ __forceinline__ uint32_t e4m3x2_to_h2(uint32_t codes, __half2 scale) [reinterpret]
- `fp4x8_to_h8`:70 (15L) __device__ __forceinline__ uint4 fp4x8_to_h8(uint32_t codes, __half2 scale) [reinterpret]

#### `src/models/deepseek41/kernels/norm_parity.cpp` (2)

- `ref_norm`:15 (8L) std::vector<double> ref_norm(const float* x, const std::vector<float>& w)
- `main`:26 (68L) int main()

#### `src/models/deepseek41/kernels/prefill_attn.cu` (5)

- `rotate_pair`:56 (11L) __device__ __forceinline__ void rotate_pair(float& x0, float& x1, float pos, float step, float mscale, bool in
- `mqa_tc_fused_kernel`:74 (263L) template <bool kPacked> __global__ void __launch_bounds__(kThreads, 1) mqa_tc_fused_kernel(MqaArgs a, bool spa [barrier,warp32,reinterpret]
- `check`:338 (4L) void check(const char* what) [checks-cuda,throws]
- `launch_fused`:343 (12L) template <bool kPacked> void launch_fused(const MqaArgs& a, bool sparse, cudaStream_t s) [launch]
- `sparse_mqa_tc`:358 (11L) void sparse_mqa_tc(const MqaArgs& a, float* workspace, void* stream) [throws]

#### `src/models/deepseek41/kernels/prefill_attn_parity.cpp` (4)

- `reference`:23 (42L) std::vector<double> reference(const Case& c, const std::vector<float>& q, const std::vector<float>& win, const
- `packed`:67 (21L) std::vector<uint8_t> packed(std::vector<float>& v, bool window, bool fp16)
- `run`:94 (70L) Result run(const Case& c, uint32_t seed, bool bench, const char* name)
- `main`:167 (23L) int main()

#### `src/models/deepseek41/kernels/prefill_index_parity.cpp` (13)

- trivial/accessor grouped: `packed`:47
- `to_bf16`:18 (6L) uint16_t to_bf16(float f)
- `from_bf16`:24 (6L) float from_bf16(uint16_t b)
- `rand_bf16`:31 (6L) std::vector<uint16_t> rand_bf16(size_t n, uint32_t seed, float sigma)
- `make_table`:38 (6L) std::vector<float> make_table()
- `unpacked`:50 (16L) std::vector<float> unpacked(const std::vector<uint8_t>& b, int d, int rb, Round k)
- `key_rows`:68 (7L) std::vector<uint8_t> key_rows(int n, uint32_t seed)
- `test_gemm`:76 (22L) void test_gemm(Verdict& v)
- `test_window`:99 (29L) void test_window(Verdict& v)
- `test_compress`:129 (45L) void test_compress(Verdict& v)
- `test_indexer`:175 (112L) void test_indexer(Verdict& v)
- `bench`:288 (25L) void bench()
- `main`:316 (14L) int main()

#### `src/models/deepseek41/kernels/q_path.cu` (5)

- trivial/accessor grouped: `q_path_scratch_bytes`:59
- `rms_norm_rows_kernel`:36 (20L) __global__ void __launch_bounds__(256) rms_norm_rows_kernel(float* x, const float* w, int n, float eps, kernel [barrier,warp32]
- `q_latent`:61 (6L) void q_latent(const void* x_q8_1, const QPathWeights& w, int n_tokens, float* qr, void* qr_q8_1, void* stream) [launch,throws]
- `q_heads`:68 (6L) void q_heads(const QPathWeights& w, int n_tokens, const int32_t* pos, const RopeTable& rope, const void* qr_q8 [throws]
- `q_path`:75 (5L) void q_path(const void* x_q8_1, const QPathWeights& w, int n_tokens, const int32_t* pos, const RopeTable& rope

#### `src/models/deepseek41/kernels/q_path_parity.cpp` (2)

- `put_half`:20 (4L) void put_half(uint8_t* p, float v)
- `main`:27 (56L) int main()

#### `src/models/deepseek41/kernels/router_parity.cpp` (3)

- `reference`:28 (22L) Ref reference(const float* x, const std::vector<float>& gate, const std::vector<float>& bias, float scale, con
- `run`:57 (6L) Out run(const Dev<float>& gate, const Dev<float>& bias, const std::vector<float>& x, int T, const RouterArgs& 
- `main`:66 (316L) int main(int argc, char** argv)

#### `src/models/deepseek41/kernels/test_util.hpp` (27)

- trivial/accessor grouped: `Dev`:36, `up`:41, `group_of`:101, `e4m3_code`:107, `e4m3_value`:108, `e4m3_round`:109
- `check`:24 (6L) inline void check(cudaError_t e, const char* what) [checks-cuda]
- `down`:42 (5L) std::vector<T> down()
- `compare`:55 (15L) template <class A, class B> Err compare(const std::vector<A>& got, const std::vector<B>& ref, double floor = 1
- `read_file`:71 (8L) inline bool read_file(const std::string& path, std::vector<char>& out)
- `read_vec`:80 (8L) template <class T> bool read_vec(const std::string& path, std::vector<T>& v)
- `randn`:89 (7L) inline std::vector<float> randn(size_t n, uint32_t seed, float sigma = 1.f, float mean = 0.f)
- `pow2_ceil`:102 (5L) inline float pow2_ceil(float x)
- `e2m1_table`:110 (4L) inline const float* e2m1_table()
- `e2m1_round`:114 (6L) inline float e2m1_round(float v)
- `e2m1_code`:120 (5L) inline uint8_t e2m1_code(float r)
- `ref_scale`:126 (7L) inline float ref_scale(const float* v, size_t n, Round k)
- `ref_code_value`:133 (4L) inline float ref_code_value(float x, float s, Round k)
- `ref_round`:137 (11L) template <class T> void ref_round(T* v, size_t n, Round k)
- `ref_pack`:151 (16L) inline std::vector<uint8_t> ref_pack(const float* v, int d, Round k, int row_bytes)
- `ref_unpack`:169 (11L) inline std::vector<float> ref_unpack(const uint8_t* r, int d, Round k)
- `packed_rows`:182 (9L) inline std::vector<uint8_t> packed_rows(int n, int d, int rb, Round k, uint32_t seed)
- `flips`:193 (6L) template <class A, class B> double flips(const std::vector<A>& got, const std::vector<B>& ref)
- `bench_us`:201 (16L) inline double bench_us(const std::function<void()>& fn, int iters = 300) [unchecked-cuda-stmt]
- `bench_stream_us`:219 (19L) inline double bench_stream_us(const std::function<void(void*)>& fn, int iters = 500) [unchecked-cuda-stmt]
- `bench_line`:239 (4L) inline void bench_line(const char* name, double us, double bytes)
- `expect`:246 (3L) void expect(bool ok, const char* what)

#### `src/models/deepseek41/layer_ops.cpp` (4)

- `attention_batch`:7 (9L) bool LayerOps::attention_batch(int layer, int64_t pos0, int n_tokens, const int32_t* tokens, const float* x, f
- `routed_and_shared_staged`:17 (5L) bool LayerOps::routed_and_shared_staged(int, const float*, const int32_t*, const float*, float*, float*, void*
- `routed_experts_batch`:23 (11L) bool LayerOps::routed_experts_batch(int layer, int64_t pos0, int n_tokens, const float* x, const int32_t* ids,
- `shared_expert_batch`:35 (8L) bool LayerOps::shared_expert_batch(int layer, int64_t pos0, int n_tokens, const float* x, float* out, int n_em

#### `src/models/deepseek41/layer_ops.hpp` (22)

- trivial/accessor grouped: `open_batch`:60, `close_batch`:61, `expert_tier`:63, `kv_pool_short`:71, `trim_positions`:74, `trim_to`:76, `kv_backing`:78, `cache_bytes`:80, `save_cache`:81, `restore_cache`:82, `turn_bytes`:84, `turn_regions`:85, `turn_restored`:87, `reset`:89, `begin_token`:91, `commit_window`:100, `end_window`:103, `graph_capable`:130
- `routed_experts_staged`:34 (4L) virtual bool routed_experts_staged(int layer, const float* x, const int32_t* ids, const float* weights, float*
- `compress_batch`:53 (5L) virtual bool compress_batch(int layer, int64_t pos0, int n_tokens, const float* x, void* stream, std::string& 
- `ensure_positions`:66 (4L) virtual bool ensure_positions(int64_t positions, std::string& err)
- `stage_token`:95 (4L) virtual bool stage_token(int64_t pos, int n_tokens, void* stream, std::string& err)

#### `src/models/deepseek41/meta.hpp` (3)

- `key_u`:12 (4L) inline uint64_t key_u(const GgufFile& g, const char* suffix)
- `validate_meta`:17 (9L) inline std::string validate_meta(const GgufFile& g)
- `describe_meta`:27 (13L) inline model::ModelDesc describe_meta(const GgufFile& g)

#### `src/models/deepseek41/model.cpp` (25)

- trivial/accessor grouped: `ctxp_default`:182, `context_bytes`:191, `peer`:790
- `tensor_layer`:64 (7L) int tensor_layer(const std::string& name)
- `tensor_dev_bytes`:73 (5L) uint64_t tensor_dev_bytes(const std::string& name, const TensorRef& t)
- `layer_cache_bytes`:80 (11L) uint64_t layer_cache_bytes(const Geometry& g, int il, int64_t positions, CacheFormat f)
- `dspark_weight_bytes`:95 (20L) bool dspark_weight_bytes(const Pack& pack, int draft_experts, const std::string& profile_dir, uint64_t& bytes,
- `load`:128 (53L) bool DsModel::load(core::LoadPlan& plan, bool ple_ram, std::string& err) [checks-cuda]
- `cache_ratios`:184 (6L) static std::vector<int> cache_ratios(const Geometry& g)
- `context_bytes`:193 (7L) uint64_t DsModel::context_bytes(int card)
- `keep_positions`:201 (3L) int64_t DsModel::keep_positions(int64_t backed)
- `keep_positions`:205 (7L) int64_t DsModel::keep_positions(int64_t backed, int card)
- `tier_spec`:213 (101L) core::ExpertTierSpec DsModel::tier_spec(int card)
- `prompt_dims`:315 (30L) prefillp::Dims DsModel::prompt_dims()
- `resolve_context`:346 (57L) bool DsModel::resolve_context(int64_t requested, std::string& err)
- `tensor`:404 (4L) const DevTensor* DsModel::tensor(const std::string& name)
- `embedding_row`:409 (28L) bool DsModel::embedding_row(int32_t token, float* out, std::string& err)
- `warm_token_table`:438 (3L) void DsModel::warm_token_table()
- `open_mmproj`:442 (7L) bool DsModel::open_mmproj(vision::Mmproj& mp, std::string& err)
- `split_spec`:450 (69L) model::SplitSpec DsModel::split_spec(const model::GpuCards& c) [checks-cuda]
- `split_place`:520 (108L) bool DsModel::split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string& err)
- `split_part`:629 (6L) std::string DsModel::split_part(size_t card)
- `gpu_report`:636 (12L) std::string DsModel::gpu_report(int card)
- `plan`:649 (130L) model::Result DsModel::plan(const model::LoadRequest& req, core::LoadPlan& reads, std::vector<std::unique_ptr<
- `attach`:780 (9L) model::Result DsModel::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>&)

#### `src/models/deepseek41/model.hpp` (41)

- trivial/accessor grouped: `planning`:68, `desc`:70, `context`:71, `cache_format`:80, `set_cache_format`:81, `pack`:83, `geo`:84, `tensor`:87, `engram_reader`:93, `experts_fd`:94, `path`:95, `diag_dump`:97, `set_diag_dump`:98, `diag_tier_ram`:100, `diag_tier_vram`:101, `set_diag_tier`:102, `shared_tier`:109, `decode_iws`:112, `ops_scratch`:116, `window_rows`:117, `short_prompt_holder`:120, `kv_pool`:123, `batch_shared`:125, `shared_drafter`:127, `sessions`:129, `batch_rows`:131, `tiers`:133, `set_tiers`:134, `device`:136, `cards`:138, `card_of`:140, `card_device`:142, `split_at`:144, `head_card`:146, `drafter_card`:149, `context_room`:157, `tier_lo`:168, `tier_layers`:170, `prompt_host`:172, `vision_blas`:174
- `dense_f32`:47 (5L) inline void dense_f32(const DevTensor& w, const float* x, void* scratch_q8_1, float* y, int n_in, int n_out, i

#### `src/models/deepseek41/ops.cu` (21)

- trivial/accessor grouped: `better`:81, `argmax_workspace_bytes`:135, `add_inplace`:188
- `k_add`:14 (4L) __global__ void k_add(const float* a, const float* b, float* out, int n)
- `k_wsum`:19 (7L) __global__ void k_wsum(const float* rows, const float* w, int n_rows, int n, float* out)
- `k_wsum_ptrs`:27 (12L) __global__ void k_wsum_ptrs(RowPtrs r, const float* w, int n_rows, int n, float* out, const float* add)
- `k_wsum_window`:40 (13L) __global__ void k_wsum_window(WindowRowPtrs r, const float* w, int n_rows, int n, float* out, const float* add
- `k_copy_words`:54 (3L) __global__ void k_copy_words(const int* src, int* dst, int n)
- `k_put_words`:63 (4L) template <int N> __global__ void k_put_words(const PutWords<N> s, int* dst, int n)
- `k_copy_rows`:68 (4L) __global__ void k_copy_rows(const float4* __restrict__ src, float4* __restrict__ dst, int n)
- `k_argmax`:84 (48L) __global__ void k_argmax(const float* x, int n, int* out, ArgmaxWs* ws) [barrier,warp32]
- `argmax_index`:137 (3L) void argmax_index(const float* x, int n, int32_t* out, void* ws, void* stream) [launch]
- `weighted_sum_window`:141 (4L) void weighted_sum_window(const WindowRowPtrs& rows, const float* w, int n_tokens, int n_rows, int n, float* ou [launch]
- `argmax_rows`:146 (3L) void argmax_rows(const float* x, int n_rows, int n, int32_t* out, void* ws, void* stream)
- `copy_words`:150 (3L) void copy_words(const void* src, void* dst, int n_words, void* stream) [launch]
- `put_words`:154 (14L) void put_words(const void* src, void* dst, int n_words, void* stream) [launch]
- `copy_rows`:169 (5L) void copy_rows(const float* src, float* dst, int n, void* stream) [launch,reinterpret]
- `weighted_sum_row_ptrs`:175 (4L) void weighted_sum_row_ptrs(const RowPtrs& rows, const float* w, int n_rows, int n, float* out, void* stream, c [launch]
- `weighted_sum_rows`:180 (3L) void weighted_sum_rows(const float* rows, const float* w, int n_rows, int n, float* out, void* stream) [launch]
- `rms_norm`:184 (3L) void rms_norm(const float* x, const float* w, int n_tokens, int n, float eps, float* out, void* stream)
- `add`:190 (3L) void add(const float* a, const float* b, float* out, int n, void* stream) [launch]

#### `src/models/deepseek41/ops_kernels.cpp` (61)

- trivial/accessor grouped: `index_mode`:116, `turn_restored`:398, `graph_capable`:499, `kv_pool_short`:565, `trim_positions`:567, `fixed_extra`:680, `expert_tier`:936
- `now`:61 (4L) void now()
- `is_exl3_type`:92 (3L) inline bool is_exl3_type(int t)
- `layer_is_exl3`:95 (6L) inline bool layer_is_exl3(const ExpertLayer& el)
- `kv_source`:104 (6L) int kv_source(int il)
- `index_source`:110 (6L) int index_source(int il)
- `alloc`:147 (8L) bool alloc(void** p, size_t bytes) [unchecked-cuda-stmt,checks-cuda]
- `host`:155 (7L) bool host(void** p, size_t bytes, unsigned flags) [checks-cuda]
- `init`:179 (74L) bool init(uint64_t extra_fixed, std::string& err) [checks-cuda]
- `shared_scratch`:255 (45L) bool shared_scratch() [unchecked-cuda-stmt]
- `each_cache`:302 (9L) template <class Fn> void each_cache(int64_t positions, Fn fn)
- `cache_bytes`:312 (5L) size_t cache_bytes(int64_t positions)
- `save_cache`:320 (31L) bool save_cache(void* stream, int64_t positions, std::vector<core::ConversationKv>& kv, std::string& err) [unchecked-cuda-stmt,checks-cuda]
- `restore_cache`:352 (23L) bool restore_cache(void* stream, const std::vector<core::ConversationKv>& kv, std::string& err) [unchecked-cuda-stmt,checks-cuda]
- `turn_bytes`:376 (9L) size_t turn_bytes()
- `turn_regions`:386 (11L) void turn_regions(std::vector<core::DeviceRegion>& out)
- `reset`:400 (11L) void reset() [unchecked-cuda-stmt]
- `begin_token`:412 (3L) void begin_token(int64_t, int n_tokens)
- `end_window`:415 (3L) void end_window()
- `attention_batch`:419 (5L) bool attention_batch(int il, int64_t pos0, int n_tokens, const int32_t*, const float* x, float* out, int, void
- `open_batch`:425 (16L) bool open_batch(int max_tokens, std::string& err)
- `close_batch`:441 (4L) void close_batch()
- `batch_open`:445 (4L) bool batch_open(std::string& err)
- `compress_batch`:450 (3L) bool compress_batch(int il, int64_t pos0, int n_tokens, const float* x, void* stream, std::string& err)
- `stage_token`:454 (24L) bool stage_token(int64_t pos, int T, void* stream, std::string& err) [unchecked-cuda-stmt]
- `commit_window`:479 (8L) void commit_window(int64_t next_pos, void* stream)
- `attention_window`:488 (7L) bool attention_window(int il, int T, const float* x, float* out, void* stream, std::string& err)
- `shared_expert_window`:496 (3L) bool shared_expert_window(int il, int T, const float* x, float* out, void* stream, std::string& err)
- `ensure_positions`:505 (60L) bool ensure_positions(int64_t positions, std::string& err) [unchecked-cuda-stmt]
- `trim_to`:569 (8L) void trim_to(int64_t keep)
- `kv_backing`:578 (5L) uint64_t kv_backing()
- `stage_positions`:584 (18L) bool stage_positions(int64_t pos0, int T, void* stream) [unchecked-cuda-stmt]
- `attention`:606 (9L) bool attention(int il, int64_t pos, int32_t token, const float* x, float* out, void* stream, std::string& err)
- `compress_args`:617 (23L) CompressArgs compress_args(int il)
- `attn_impl`:642 (5L) bool attn_impl(int il, int T, const float* x, float* out, void* stream, std::string& err)
- `attention_rows`:648 (26L) bool attention_rows(int il, int n_segs, LayerOps* const* segs, const int* row0, const int* n, int rows, const 
- `window_positions`:675 (4L) const int32_t* window_positions(const int32_t* pos, int rows, void* stream)
- `attn_rows`:685 (150L) bool attn_rows(int il, int n_segs, KernelOps* const* seg, const int* row0, const int* nr, int R, const int32_t
- `ensure_tier`:837 (98L) bool ensure_tier(std::string& err) [checks-cuda]
- `stage_rows`:939 (5L) void stage_rows(int T, const float* x, void* stream)
- `stage_ids`:945 (3L) void stage_ids(int T, const int32_t* ids, void* stream)
- `routed_experts`:949 (7L) bool routed_experts(int il, const float* x, const int32_t* ids, const float* w, float* out, void* stream, std:
- `routed_experts_staged`:957 (4L) bool routed_experts_staged(int il, const float*, const int32_t*, const float* w, float* out, void* stream, std
- `routed_and_shared_staged`:962 (4L) bool routed_and_shared_staged(int il, const float*, const int32_t*, const float* w, float* out, float* shared_
- `routed_shared_window`:969 (288L) bool routed_shared_window(int il, int T, const float* w, float* out, float* shared_out, void* stream, std::str
- `await_ids`:1260 (23L) void await_ids(cudaStream_t st, int n_ids) [fallback]
- `routed_run`:1285 (262L) bool routed_run(int il, const float* w, float* out, float* shared_out, void* stream, std::string& err) [checks-cuda]
- `shared_expert`:1547 (3L) bool shared_expert(int il, const float* x, float* out, void* stream, std::string& err)
- `shared_impl`:1550 (16L) bool shared_impl(int il, int T, const float* x, float* out, void* stream, std::string& err)
- `rows_of`:1567 (3L) private: int64_t rows_of(int il, int64_t positions)
- `after`:1571 (3L) static bool after(cudaStream_t from, cudaStream_t to, cudaEvent_t ev) [checks-cuda]
- `shared_iws`:1575 (16L) bool shared_iws(size_t bytes) [unchecked-cuda-stmt,checks-cuda]
- `alloc`:1591 (8L) bool alloc(void** p, size_t bytes) [unchecked-cuda-stmt,checks-cuda]
- `oom`:1599 (4L) static bool oom(std::string& err)
- `make_kernel_ops`:1653 (5L) std::unique_ptr<LayerOps> make_kernel_ops(const DsModel& model, std::string& err, int card, uint64_t extra_fix

#### `src/models/deepseek41/ops_parity.cpp` (2)

- `mapped`:25 (7L) template <class T> T* mapped(size_t n, T** dev)
- `main`:35 (62L) int main()

#### `src/models/deepseek41/pack.cpp` (6)

- trivial/accessor grouped: `num_or`:17, `member`:19
- `numbers`:21 (6L) std::vector<double> numbers(const Json* j)
- `unsigneds`:28 (6L) std::vector<uint64_t> unsigneds(const Json* j)
- `read_int_array`:37 (20L) bool read_int_array(const std::string& text, const char* key, std::vector<int32_t>& out)
- `open_pack`:60 (366L) bool open_pack(const std::string& path, Pack& p, std::string& err)

#### `src/models/deepseek41/pack.hpp` (8)

- trivial/accessor grouped: `has_per_expert`:47, `gu_type_of`:48, `d_type_of`:49, `blob_size`:50
- `blob_offset`:51 (3L) uint64_t blob_offset(int e)
- `total_bytes`:54 (6L) uint64_t total_bytes(int n_expert)
- `find`:83 (4L) const TensorRef* find(const std::string& n)
- `find`:87 (3L) const TensorRef* find(int layer, const char* suffix)

#### `src/models/deepseek41/pack_test.cpp` (9)

- trivial/accessor grouped: `str`:44
- `check`:25 (7L) void check(bool ok, const char* what, const std::string& detail = {})
- `utf8_path`:33 (4L) std::string utf8_path(const std::filesystem::path& p) [reinterpret]
- `write_pack`:49 (41L) bool write_pack(const std::filesystem::path& path, const std::vector<SectionSpec>& secs) [reinterpret]
- `bytes_of`:91 (3L) std::vector<uint8_t> bytes_of(const std::string& s)
- `sections`:115 (13L) std::vector<SectionSpec> sections()
- `try_open`:132 (9L) bool try_open(const Spec& sp, Pack& p, std::string& err)
- `expect_reject`:142 (7L) void expect_reject(const Spec& sp, const char* label, const char* needle)
- `main`:152 (293L) int main()

#### `src/models/deepseek41/prefill.cpp` (24)

- trivial/accessor grouped: `left_rows`:307
- `init`:105 (105L) bool init(std::string& err) [unchecked-cuda-stmt,checks-cuda]
- `run`:211 (9L) bool run(const int32_t* tokens, int n, int64_t pos0, int64_t rows_after, std::vector<int32_t>& hist, std::stri
- `run_embeddings`:220 (6L) bool run_embeddings(const float* rows, int n, int64_t pos0, std::vector<int32_t>& hist, std::string& err)
- `cancel_ahead`:226 (4L) void cancel_ahead()
- `open_split_shares`:231 (66L) void open_split_shares(int total_tokens)
- `close_split_shares`:298 (8L) void close_split_shares()
- `skip_layer`:310 (12L) int skip_layer()
- `run_rows`:323 (41L) bool run_rows(const int32_t* tokens, const float* embd, int n, int64_t pos0, std::vector<int32_t>& hist, std::
- `engram_window_hash`:377 (18L) static uint64_t engram_window_hash(int n_gram, const int32_t* tokens, int T, int64_t pos0, const std::vector<i
- `raw`:402 (3L) uint8_t* raw(const EngramReads& r, size_t layer)
- `issue_reads`:407 (24L) void issue_reads(EngramReads& r, const EngramReads& other, const int32_t* tokens, int T, int64_t pos0, const s
- `finish_reads`:432 (6L) void finish_reads(EngramReads& r)
- `stage_engram`:444 (46L) bool stage_engram(size_t k, int card, int T, const EngramInfo& en, int n_cols, EngramReads& cur, EngramTiming&
- `tick`:495 (4L) static void CUDART_CB tick(void* p)
- `fail`:525 (4L) bool fail(const std::string& s)
- `wf`:529 (4L) const float* wf(int layer, const char* suffix)
- `sync_streams`:533 (4L) void sync_streams() [unchecked-cuda-stmt]
- `hand_off`:542 (40L) bool hand_off(int T, float*& pre_prev)
- `chunk`:585 (261L) bool chunk(const int32_t* tokens_in, const float* embd, int T, int64_t pos0, int off, std::vector<int32_t>& hi [unchecked-cuda-stmt,checks-cuda]
- `dump_rows`:848 (15L) void dump_rows(const char* name, int layer, int64_t pos0, int T, const float* dev, size_t width, int card) [unchecked-cuda-stmt]
- `hc_pre_first`:865 (4L) void hc_pre_first(const Card& cd, int T, size_t n, cudaStream_t st)
- `make_prefill`:892 (7L) std::unique_ptr<Prefill> make_prefill(DsModel& model, LayerOps& ops, void* stream, int max_chunk, std::string&
- `make_prefill`:900 (6L) std::unique_ptr<Prefill> make_prefill(DsModel& model, LayerOps* const ops[2], void* const stream[2], int max_c

#### `src/models/deepseek41/prefill.hpp` (3)

- trivial/accessor grouped: `cancel_ahead`:41, `open_split_shares`:44, `close_split_shares`:46

#### `src/models/deepseek41/prefill_ffn.cpp` (35)

- trivial/accessor grouped: `has_share`:828
- `is_exl3_type`:61 (3L) inline bool is_exl3_type(int t)
- `layer_is_exl3`:64 (6L) inline bool layer_is_exl3(const ExpertLayer& el)
- `clamped_tails_of`:72 (12L) basalt::prefill::mmq::ClampedTails clamped_tails_of(const ExpertLayer& el, const void* const* w_ptrs, const ui [reinterpret]
- `tails_of`:85 (10L) ExpertTails tails_of(const ExpertLayer& el, const uint8_t* blobs, const int32_t* bounds, int n)
- `init`:134 (116L) bool init(std::string& err) [unchecked-cuda-stmt,checks-cuda]
- `chunk_layers`:251 (9L) void chunk_layers(const std::vector<int>& tokens)
- `prepare_routed`:261 (27L) void prepare_routed(int il, int T, const int32_t* ids, void* stream) [unchecked-cuda-stmt]
- `routed`:289 (188L) bool routed(int il, int T, const float* x, const int32_t* ids, const float* w, float* out, void* stream, std:: [unchecked-cuda-stmt]
- `shared`:478 (30L) bool shared(int il, int T, const float* x, float* out, void* stream, std::string& err)
- `set_split_share`:509 (4L) void set_split_share(prefill::PeerShare* share, const prefill::ShareRates& rates)
- `dense_rows`:514 (27L) bool dense_rows(const void* w, int type, int rows, int cols, const float* x, int T, float* out, void* stream)
- `routed_stq`:542 (256L) private: bool routed_stq(int il, int T, const float* x, const int32_t* ids, const float* w, float* out, cudaSt [unchecked-cuda-stmt]
- `join`:809 (3L) void join()
- `active_share`:822 (5L) prefill::PeerShare* active_share(int tl)
- `share_layer`:831 (19L) prefill::PeerShare::Layer share_layer(int il)
- `start_peer`:853 (28L) bool start_peer(int il, int T, const float* x, const std::vector<std::vector<int32_t>>& by, const std::vector<
- `prepare_peer`:883 (15L) void prepare_peer(int il)
- `peer_count`:901 (13L) int peer_count(int layer, const std::vector<int64_t>& ram_rows, int64_t main_rows, double main_bytes, int64_t 
- `share_buffers`:915 (9L) bool share_buffers(std::string& err)
- `plan_share`:926 (96L) bool plan_share(int il, int T, const float* x, const std::vector<std::vector<int32_t>>& by, std::vector<int>&  [unchecked-cuda-stmt,checks-cuda,fallback]
- `finish_share`:1024 (11L) bool finish_share(Share& s, void* stream, std::string& err) [unchecked-cuda-stmt]
- `plan_peer`:1039 (26L) void plan_peer()
- `start_ahead`:1069 (36L) bool start_ahead() [unchecked-cuda-stmt]
- `release_done`:1107 (19L) void release_done(bool wait_oldest) [checks-cuda]
- `wait_ready`:1129 (16L) bool wait_ready(int64_t seq, std::string& err)
- `ahead_buffers`:1146 (17L) bool ahead_buffers() [checks-cuda]
- `issue_next`:1166 (66L) bool issue_next(std::string& err) [unchecked-cuda-stmt,checks-cuda]
- `routed_ahead`:1236 (144L) bool routed_ahead(int il, int T, const float* x, const int32_t* ids, const float* w, float* out, cudaStream_t  [unchecked-cuda-stmt]
- `stop_prefetch`:1381 (11L) void stop_prefetch()
- `prefetch_loop`:1393 (35L) void prefetch_loop(int nl)
- `dense`:1430 (17L) void dense(const DevTensor* w, int rows, int cols, const void* xq, int nc, float* dst, void* stream)
- `dev`:1448 (8L) template <class P> bool dev(P*& p, size_t bytes) [checks-cuda]
- `pin`:1457 (8L) template <class P> bool pin(P*& p, size_t bytes) [checks-cuda]
- `make_prefill_ffn`:1535 (7L) std::unique_ptr<PrefillFfn> make_prefill_ffn(const DsModel& model, LayerOps& ops, int max_tokens, std::string&

#### `src/models/deepseek41/prefill_ffn.cu` (8)

- `k_swiglu_split`:12 (21L) template <bool TAILS> __global__ void k_swiglu_split(const float* gu, float* h, int64_t n, int n_ff, float lim
- `k_wsum_tokens`:34 (10L) __global__ void k_wsum_tokens(const float* rows, const int32_t* map, const float* w, int n_rows, int n, float*
- `k_gather_f32_to_f16`:45 (8L) __global__ void k_gather_f32_to_f16(const float* __restrict__ x, const int32_t* __restrict__ tok, uint16_t* __
- `k_swiglu_interleaved_clamped_f16`:54 (12L) __global__ void k_swiglu_interleaved_clamped_f16(const float* __restrict__ gu, uint16_t* __restrict__ h, int64
- `weighted_sum_tokens`:69 (5L) void weighted_sum_tokens(const float* rows, const int32_t* map, const float* w, int n_tokens, int n_rows, int  [launch]
- `gather_f32_to_f16`:75 (5L) void gather_f32_to_f16(const float* x, const int32_t* tok, uint16_t* dst, int64_t rows, int n, void* stream) [launch]
- `swiglu_interleaved_clamped_f16`:81 (5L) void swiglu_interleaved_clamped_f16(const float* gu, uint16_t* h, int64_t rows, int n_ff, float limit, void* s [launch]
- `swiglu_split_clamped`:87 (10L) void swiglu_split_clamped(const float* gu, float* h, int64_t rows, int n_ff, float limit, void* stream, const  [launch]

#### `src/models/deepseek41/prefill_ffn.hpp` (1)

- `set_split_share`:63 (4L) virtual void set_split_share(prefill::PeerShare* share, const prefill::ShareRates& rates)

#### `src/models/deepseek41/prefill_ffn_parity.cpp` (7)

- `nvfp4_rows`:43 (11L) std::vector<uint8_t> nvfp4_rows(int64_t rows, int64_t n, float sd, std::mt19937& rng)
- `deq`:55 (7L) std::vector<float> deq(const uint8_t* w, int64_t rows, int64_t n, float s)
- `make_expert`:63 (14L) Expert make_expert(std::mt19937& rng)
- `ref_expert`:78 (19L) std::vector<double> ref_expert(const Expert& e, const float* x)
- `q6k_rows`:103 (11L) std::vector<uint8_t> q6k_rows(int64_t rows, int64_t n, float sd, std::mt19937& rng)
- `test_engram_dense_rows`:115 (86L) void test_engram_dense_rows(dstest::Verdict& v, void* st)
- `main`:204 (374L) int main() [checks-cuda,fallback,reinterpret]

#### `src/models/deepseek41/prefill_plan.hpp` (14)

- trivial/accessor grouped: `whole_from`:43, `may_save`:44, `may_resume`:46, `workspace_bytes`:84, `ahead_bytes`:87
- `far_below`:38 (3L) inline int64_t far_below(int64_t stop, int n_layers, int skip_layer, int window)
- `per_token_bytes`:60 (7L) inline uint64_t per_token_bytes(const Dims& d)
- `stage_rows`:69 (4L) inline int64_t stage_rows(int64_t n_used, int chunk)
- `fixed_bytes`:75 (8L) inline uint64_t fixed_bytes(const Dims& d, int chunk)
- `chunk_bytes`:95 (5L) inline uint64_t chunk_bytes(const Dims& d, int chunk, int tokens)
- `plan_chunk`:102 (14L) inline Fit plan_chunk(const Dims& d, uint64_t free_bytes, uint64_t margin, int tokens, int max_chunk = kMaxChu
- `keep_positions`:119 (4L) inline int64_t keep_positions(int64_t backed, const std::vector<int>& ratios, CacheFormat f)
- `engram_layer_order`:126 (8L) inline std::vector<size_t> engram_layer_order(const std::vector<int>& layers, int n_run, bool picture_rows)
- `plan_chunk_tokens`:138 (4L) inline int plan_chunk_tokens(int reopen_plan, int total_tokens, int n_tokens, bool more)

#### `src/models/deepseek41/prompt_host.cpp` (4)

- `staged_stride`:21 (13L) uint64_t staged_stride(const ExpertLayer& e)
- `open`:41 (56L) bool PromptHost::open(const DsModel& m, int pieces, int slots, bool vision, std::string& err) [checks-cuda]
- `set_ring`:98 (18L) bool PromptHost::set_ring(int pieces, std::string& err) [checks-cuda]
- `take_image`:117 (3L) PromptHost::Image* PromptHost::take_image()

#### `src/models/deepseek41/prompt_host.hpp` (2)

- trivial/accessor grouped: `pinned_bytes`:34, `bytes`:35

#### `src/models/deepseek41/session.cpp` (130)

- trivial/accessor grouped: `Session`:101, `max_window`:394, `copy_drafts`:395, `LossyWindow`:524, `disk_min_tokens`:732, `prefill_window_rows`:1101, `prefill_alone_rows`:1102, `prefill_beside_rows`:1103, `batch_rows`:1111, `measured_rounds`:1114, `routed_experts`:1115, `set_split_pipeline_overlap`:1116, `batch_name`:1118, `batch_context`:1120, `batch_shared`:1121, `batch_stream`:1124, `batch_captured`:1125, `batch_stream_stage0`:1129, `batch_stream_stage1`:1130, `prompt_no_room`:1383, `engram_ahead`:1673, `graph_row`:1892, `stream_on`:2432, `dfeat_on`:2433, `feat_ev_on`:2434, `ekv_on`:2438, `erow_d_on`:2439, `eq8_on`:2440
- `buf`:82 (8L) template <class P> bool buf(P*& p, size_t count) [checks-cuda]
- `host`:90 (8L) template <class P> bool host(P*& p, size_t count) [checks-cuda]
- `free_card`:131 (25L) void free_card(int c)
- `init`:157 (74L) bool init(std::string& err) [checks-cuda]
- `init_card`:233 (110L) bool init_card(int card, std::string& err) [checks-cuda]
- `init_drafter`:346 (37L) bool init_drafter(std::string& err)
- `buf`:385 (8L) template <class P> bool buf(P*& p, size_t count) [checks-cuda]
- `draft_begin`:397 (30L) model::Result draft_begin(int32_t anchor, int64_t pos, int n)
- `draft_batch`:430 (70L) model::Result draft_batch(ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n
- `draft_end`:501 (16L) model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&)
- `set`:526 (9L) void set(bool on)
- `decode_window`:537 (20L) model::Result decode_window(const model::DecodeRequest& r)
- `prefill_chunk`:558 (88L) model::Result prefill_chunk(const model::PrefillRequest& r)
- `prepare`:647 (6L) model::Result prepare()
- `running_bytes`:654 (6L) size_t running_bytes()
- `running_state`:661 (15L) model::Result running_state(int64_t pos, bool save, core::RunningState& s)
- `running_restored`:677 (12L) model::Result running_restored(int64_t pos, const uint8_t*)
- `set_low_memory`:690 (22L) model::Result set_low_memory(bool low, int64_t& expert_slots)
- `set_vram_reserve`:713 (17L) model::Result set_vram_reserve(int64_t mib, int64_t& expert_slots)
- `expert_counts`:734 (13L) ExpertCounts expert_counts()
- `experts_by_card`:748 (10L) std::vector<CardExperts> experts_by_card()
- `off_card_expert_share`:759 (11L) double off_card_expert_share()
- `expert_map`:771 (19L) bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed)
- `info_words`:791 (24L) std::string info_words()
- `cells_bytes`:816 (6L) size_t cells_bytes(int64_t positions)
- `save_cells`:823 (11L) model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions)
- `restore_cells`:836 (21L) model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions)
- `set_history`:858 (5L) model::Result set_history(const int32_t* tokens, int64_t n)
- `end_prompt`:864 (10L) void end_prompt()
- `set_logit_bias`:875 (7L) model::Result set_logit_bias(const float* bias)
- `resample_row`:883 (23L) model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) [unchecked-cuda-stmt,checks-cuda]
- `row_logprobs`:907 (14L) model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) [checks-cuda,reinterpret]
- `copy_logits`:922 (8L) model::Result copy_logits(int row, float* out) [unchecked-cuda-stmt,checks-cuda]
- `encode_image`:931 (58L) model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::Im [unchecked-cuda-stmt,checks-cuda]
- `images_done`:990 (18L) void images_done()
- `prefill_embeddings`:1009 (24L) model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid)
- `kv_back`:1035 (8L) model::Result kv_back(int64_t positions)
- `kv_trim`:1043 (16L) void kv_trim(int64_t positions)
- `kv_pool_line`:1059 (7L) std::string kv_pool_line()
- `kv_room_wanted`:1067 (11L) uint64_t kv_room_wanted(int64_t) [checks-cuda]
- `kv_room_take`:1080 (11L) void kv_room_take() [unchecked-cuda-stmt]
- `kv_bytes`:1091 (6L) int64_t kv_bytes()
- `batch_stage0_capable`:1126 (3L) bool batch_stage0_capable()
- `batch_ready`:1132 (9L) bool batch_ready()
- `batch_reserve`:1143 (14L) bool batch_reserve(const model::DecodeRequest& r, std::string& err)
- `batch_reserve_stage0`:1157 (14L) bool batch_reserve_stage0(const model::DecodeRequest& r, std::string& err)
- `batch_reserve_stage1`:1171 (15L) bool batch_reserve_stage1(const model::DecodeRequest& r, std::string& err) [checks-cuda]
- `batch_stage`:1186 (15L) bool batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key&, std::string& err) [checks-cuda]
- `batch_forward`:1201 (7L) bool batch_forward(const model::BatchView& v, std::string& err)
- `batch_forward_stage0`:1208 (7L) bool batch_forward_stage0(const model::BatchView& v, std::string& err)
- `batch_forward_stage1`:1215 (7L) bool batch_forward_stage1(const model::BatchView& v, std::string& err)
- `batch_take`:1224 (16L) void batch_take(const model::BatchView& v, int i) [unchecked-cuda-stmt]
- `batch_draw`:1241 (33L) const int32_t* batch_draw(const model::BatchView& v, int i, std::string& err) [unchecked-cuda-stmt,checks-cuda]
- `batch_end`:1276 (5L) bool batch_end(std::optional<cudaError_t> synced) [checks-cuda]
- `make_prefill_fit`:1282 (66L) public: private: bool make_prefill_fit(int tokens, std::string& err)
- `lend_tiers`:1350 (7L) void lend_tiers()
- `ensure_positions`:1357 (5L) bool ensure_positions(int64_t positions, std::string& err)
- `prompt_failed`:1366 (16L) model::Result prompt_failed(const std::string& err, model::Status status = model::Status::Error)
- `positions_failed`:1384 (5L) model::Result positions_failed(const std::string& err)
- `open_prompt_path`:1390 (12L) void open_prompt_path(int n_tokens)
- `settle_tier`:1402 (7L) void settle_tier()
- `forget_tier_use`:1411 (7L) void forget_tier_use()
- `release_short_prompt`:1418 (7L) void release_short_prompt()
- `close_prompt_path`:1426 (19L) void close_prompt_path(bool reset_prompt = true)
- `tap_features`:1449 (20L) void tap_features()
- `flush_features`:1472 (43L) bool flush_features(int64_t upto, std::string& err) [checks-cuda]
- `device_bias`:1516 (13L) bool device_bias(float*& dev, const float* host, std::string& err) [checks-cuda]
- `device_mask`:1530 (12L) bool device_mask(uint32_t*& dev, const uint32_t* host, std::string& err) [checks-cuda]
- `prepare_draw`:1544 (94L) bool prepare_draw(const model::DecodeRequest& r, std::string& err) [checks-cuda]
- `fail`:1639 (4L) bool fail(const std::string& s)
- `wf`:1644 (4L) const float* wf(int layer, const char* suffix)
- `dump`:1650 (11L) void dump(const char* name, int layer, int64_t pos, const void* dev, size_t bytes) [unchecked-cuda-stmt]
- `engram_at`:1665 (5L) bool engram_at(int il)
- `engram_prev`:1676 (7L) void engram_prev(int64_t pos, int32_t* prev)
- `engram_issue`:1687 (14L) void engram_issue(const int32_t* tokens, int n, int64_t pos, int from, int slot, bool first)
- `finish_read`:1703 (6L) void finish_read(ngram::PleReader::Ticket& t)
- `engram_rows_of`:1711 (10L) bool engram_rows_of(size_t k, int T, std::string& err)
- `engram_project_of`:1723 (7L) bool engram_project_of(int il, int T, void* s, float* erow, void* q8, float* ekv)
- `prepare_row0`:1733 (16L) void prepare_row0(int32_t token, int64_t pos)
- `take_row0`:1751 (11L) bool take_row0(int32_t token, int64_t pos)
- `drop_row0`:1762 (4L) void drop_row0()
- `enqueue_head`:1769 (86L) bool enqueue_head(int il, int64_t pos, int32_t token, void* st, bool with_prev_tail, int T = 1)
- `enqueue_tail`:1858 (12L) bool enqueue_tail(int il, int64_t pos, void* st, int T = 1)
- `run_graph`:1872 (19L) template <class F> bool run_graph(cudaGraphExec_t& exec, F&& body) [checks-cuda]
- `run_head`:1894 (5L) bool run_head(int il, int64_t pos, int32_t token, bool with_prev_tail, int T = 1)
- `run_tail`:1899 (3L) bool run_tail(int il, int64_t pos, int T = 1)
- `step_prompt_tokens`:1905 (14L) bool step_prompt_tokens(const int32_t* tokens, int n, int64_t pos, const std::function<void(int)>& progress, c
- `step`:1920 (10L) bool step(const int32_t* tokens, int T, int64_t pos, bool want_out, int32_t* next, float* logits_out, std::str
- `sync_rewind`:1933 (17L) void sync_rewind(int64_t pos)
- `batch_prologue`:1955 (38L) bool batch_prologue(const int32_t* tokens, int T, int64_t pos, bool card0_only) [checks-cuda]
- `batch_layers_range`:1997 (140L) bool batch_layers_range(const model::BatchView& v, int il_lo, int il_hi, bool allow_cross_stage)
- `batch_layers`:2141 (13L) bool batch_layers(const model::BatchView& v)
- `batch_layers_stage0`:2156 (10L) bool batch_layers_stage0(const model::BatchView& v)
- `batch_layers_stage1`:2168 (14L) bool batch_layers_stage1(const model::BatchView& v)
- `step_impl`:2184 (192L) bool step_impl(const int32_t* tokens, int T, int64_t pos, bool want_out, int32_t* next, float* logits_out)
- `set_card`:2400 (23L) void set_card(int to)
- `feat_xfer_ev_on`:2435 (3L) cudaEvent_t feat_xfer_ev_on(int c)
- `hand_off_out`:2448 (13L) bool hand_off_out(int R) [unchecked-cuda-stmt,checks-cuda]
- `hand_off_in`:2464 (21L) bool hand_off_in(int R) [unchecked-cuda-stmt,checks-cuda]
- `hand_off_rows`:2486 (22L) bool hand_off_rows(int R) [unchecked-cuda-stmt,checks-cuda]
- `carry_feature_slots`:2516 (57L) bool carry_feature_slots(Session& s, int T, int src_card, int dst_card) [unchecked-cuda-stmt,checks-cuda]
- `make_session_impl`:2679 (5L) std::unique_ptr<model::ModelSession> make_session_impl(DsModel& model, std::string& err)

#### `src/models/deepseek41/tokenizer/pretok_joyai.cpp` (5)

- trivial/accessor grouped: `ascii_letter`:39
- `is_cjk`:31 (3L) bool is_cjk(uint32_t c)
- `ascii_punct`:35 (3L) bool ascii_punct(uint32_t c)
- `match_words`:42 (40L) size_t match_words(const std::vector<uint32_t>& cps, const std::vector<uint16_t>& fl, size_t p, size_t end)
- `pretok_joyai`:85 (53L) void pretok_joyai(const char* text, size_t size, std::vector<size_t>& ends)

#### `src/models/deepseek41/vision/encoder.cu` (25)

- trivial/accessor grouped: `VisionEncoder`:293, `width`:295, `VisionBlas`:304, `blocks`:357
- `k_rmsnorm`:22 (17L) __global__ void k_rmsnorm(const float* x, const float* w, __nv_bfloat16* ob, float* of, float eps) [barrier,warp32]
- `k_qkv`:42 (21L) __global__ void k_qkv(const float* g, const float* bias, float* q, float* k, float* v, int n, int gx)
- `k_softmax`:64 (25L) __global__ void k_softmax(float* s, int n, float scale) [barrier,warp32]
- `k_to_bf16`:90 (4L) __global__ void k_to_bf16(const float* a, __nv_bfloat16* b, size_t n)
- `k_residual`:96 (4L) __global__ void k_residual(float* x, const float* g, const float* bias, size_t n, int cols)
- `k_bias_add`:101 (4L) __global__ void k_bias_add(float* x, const float* bias, size_t n, int cols)
- `k_swiglu`:106 (7L) __global__ void k_swiglu(const float* gate, const float* up, __nv_bfloat16* y, size_t n)
- `k_merge`:115 (10L) __global__ void k_merge(const float* y, __nv_bfloat16* out, int gx, int gy, int lw, int lh)
- `k_gelu`:127 (7L) __global__ void k_gelu(const float* g, const float* bias, __nv_bfloat16* y, size_t n, int cols)
- `k_assemble`:136 (12L) __global__ void k_assemble(const float* aligned, const float* start, const float* end, const float* nl, float*
- `upload`:175 (11L) template <class T> T* upload(const basalt::vision::TensorRef* t) [checks-cuda]
- `alloc`:186 (10L) template <class T> T* alloc(T*& slot, size_t count) [checks-cuda]
- `gemm`:198 (5L) bool gemm(cudaDataType ta, const void* X, int ldx, const void* W, int ldw, float* Y, int ldy, int M, int N, in
- `load`:204 (49L) bool load(const basalt::vision::Mmproj& m, std::string& e)
- `drop_work`:254 (7L) void drop_work()
- `ensure`:264 (19L) bool ensure(int n, int ng, int ntok)
- `work_bytes`:285 (6L) size_t work_bytes(int n, int ng, int ntok)
- `open`:307 (31L) bool VisionBlas::open(std::string& err) [unchecked-cuda-stmt,checks-cuda]
- `init`:339 (9L) bool VisionEncoder::init(const basalt::vision::Mmproj& mp, VisionBlas& blas, std::string& err)
- `reserve`:349 (7L) bool VisionEncoder::reserve(const VisionPlan& pl, std::string& err)
- `encode`:359 (56L) bool VisionEncoder::encode(const std::vector<float>& rows, const VisionPlan& pl, std::vector<float>& out, std: [launch,checks-cuda]

#### `src/models/deepseek41/vision/parity.cpp` (1)

- `main`:14 (58L) int main(int argc, char** argv)

#### `src/models/deepseek41/vision/plan.cpp` (5)

- trivial/accessor grouped: `align_up`:13
- `block_tokens`:15 (4L) int block_tokens(int bh, int bw, int p, int r)
- `bf16_round`:20 (8L) float bf16_round(float v)
- `plan_image`:31 (40L) VisionPlan plan_image(int w, int h, int merge, int min_pixels, int max_tokens)
- `image_patches`:72 (36L) void image_patches(const basalt::vision::Image& src, const VisionPlan& plan, std::vector<float>& rows)

#### `src/models/deepseek41/vision/plan_test.cpp` (3)

- `check`:16 (6L) void check(bool ok, const char* what)
- `check_valid_plan`:23 (10L) void check_valid_plan(const VisionPlan& pl, const char* what)
- `main`:36 (87L) int main()

#### `src/models/deepseek41/vision/reserve_test.cpp` (22)

- trivial/accessor grouped: `put`:45, `str`:46, `kv_str`:47, `kv_u32`:48, `kv_f32`:49, `engaged`:208
- `check`:34 (5L) void check(const std::string& what, bool ok)
- `kv_f32s`:50 (5L) void kv_f32s(const char* k, const std::vector<float>& v)
- `tensor`:55 (7L) void tensor(const std::string& name, uint32_t type, const void* p, size_t elems, size_t esz)
- `bytes`:62 (7L) std::string bytes()
- `bf16`:71 (5L) uint16_t bf16(float v)
- `write_projector`:77 (52L) void write_projector(const char* path)
- `picture`:135 (12L) Picture picture(int w, int h, uint32_t seed, const basalt::vision::Mmproj& mp)
- `Fill`:167 (23L) explicit Fill(size_t left) [checks-cuda]
- `release`:195 (9L) void release()
- `healthy`:210 (5L) bool healthy() [checks-cuda]
- `why`:216 (12L) std::string why() [checks-cuda]
- `note`:229 (6L) private: void note(const char* op, cudaError_t e) [checks-cuda]
- `same`:237 (3L) bool same(const std::vector<float>& a, const std::vector<float>& b)
- `finite`:241 (3L) bool finite(const std::vector<float>& a)
- `skip`:247 (5L) int skip(const std::string& why, const std::string& rest)
- `main`:255 (78L) int main() [checks-cuda]

### engine/models/hy4flash — 618 functions


#### `src/models/hy4flash/adapter.cpp` (25)

- trivial/accessor grouped: `Adapter`:90, `arch`:92, `validate`:93, `describe`:94, `make_model`:95, `tokenizer_spec`:107, `tool_form`:110, `reply_form`:114, `pretokenizer`:119, `max_slots`:120, `pooled_slots`:122, `reads_beside`:124, `gpu_modes`:125
- `hytk_suffix_from_vocab`:25 (32L) std::string hytk_suffix_from_vocab(std::string_view vocab_json)
- `hytk_suffix`:58 (6L) std::string hytk_suffix(const core::ModelFile& file)
- `make_tool_form`:65 (16L) program::grammar::ToolForm make_tool_form(const std::string& suf)
- `make_reply_form`:82 (6L) program::grammar::ReplyForm make_reply_form(const std::string& suf)
- `shipped_profiles`:98 (4L) std::vector<std::string> shipped_profiles(const std::string& key)
- `side_tables`:103 (3L) std::vector<model::SideTableSpec> side_tables(const model::ModelDesc&)
- `tool_form`:111 (3L) program::grammar::ToolForm tool_form(const core::ModelFile& file)
- `reply_form`:115 (3L) program::grammar::ReplyForm reply_form(const core::ModelFile& file)
- `parse_flag`:128 (16L) bool parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o, int& code)
- `finish_flags`:145 (24L) std::optional<int> finish_flags(program::CommonOptions& o)
- `token_names`:173 (4L) model::TokenNames token_names()
- `make_adapter`:184 (6L) std::unique_ptr<model::ModelAdapter> make_adapter()

#### `src/models/hy4flash/context_policy.hpp` (5)

- trivial/accessor grouped: `ring_bytes`:27, `workspace_bytes`:29, `context_bytes`:30
- `cache_bytes`:23 (3L) inline uint64_t cache_bytes(int64_t positions, int sparse_layers, bool fp8 = false)
- `plan_context`:41 (22L) inline Plan plan_context(int64_t requested, int64_t native, uint64_t free_bytes, int sparse_layers, bool fp8 =

#### `src/models/hy4flash/context_policy_test.cpp` (1)

- `main`:8 (28L) int main()

#### `src/models/hy4flash/dfly.cpp` (23)

- trivial/accessor grouped: `invalidate`:245, `source_row`:264
- `allocate`:38 (65L) bool DflyWeights::allocate(const DflyDims& d, std::string& err) [checks-cuda]
- `slot`:104 (4L) void* DflyWeights::slot(const std::string& name)
- `pack_screen`:109 (13L) bool DflyWeights::pack_screen(void* stream, std::string& err) [checks-cuda]
- `dfly_plan`:123 (45L) model::Result dfly_plan(const Pack& pack, core::LoadPlan& reads, int file, int device, std::unique_ptr<DflyWei
- `dfly_target_layers`:169 (21L) bool dfly_target_layers(const Pack& pack, std::vector<int>& kv, std::vector<int>& idx, std::string& err)
- `dfly_weight_bytes`:191 (24L) bool dfly_weight_bytes(const Pack& pack, uint64_t& bytes, std::string& err)
- `create`:218 (14L) std::unique_ptr<DflyTap> DflyTap::create(const DflyDims& d, int sel_cap, std::string& err) [checks-cuda]
- `begin_window`:239 (5L) void DflyTap::begin_window(int64_t pos0)
- `hidden`:247 (5L) void DflyTap::hidden(int row, const float* fin, void* stream) [unchecked-cuda-stmt]
- `selection`:253 (10L) void DflyTap::selection(int layer, int row, const int32_t* cells, int n, void* stream) [unchecked-cuda-stmt]
- `dev`:300 (9L) float* dev(size_t floats, bool& ok) [checks-cuda]
- `host`:309 (9L) float* host(size_t floats, bool& ok) [checks-cuda]
- `mm`:321 (5L) void mm(const void* wt, const float* x, int ldx, float* y, int ldy, int n_in, int n_out, int rows, void* st, b [throws]
- `mmq`:327 (4L) void mmq(const void* wt, const void* xq, float* y, int n_in, int n_out, int rows, void* st, bool q4 = false) [throws]
- `create`:335 (45L) std::unique_ptr<DflyRunner> DflyRunner::create(const Env& env, std::string& err)
- `begin`:383 (131L) bool DflyRunner::begin(int32_t anchor, int64_t pos, int n, const DflyTap& tap, int row, const void* const* cac [unchecked-cuda-stmt,checks-cuda]
- `copy_block`:515 (5L) void DflyRunner::copy_block(float* host, int rows, void* stream) [unchecked-cuda-stmt]
- `finish`:521 (80L) bool DflyRunner::finish(int32_t* ids, float* conf, int& made, void* stream, std::string& err, const std::funct [unchecked-cuda-stmt,checks-cuda]
- `init`:606 (24L) bool DflyHook::init(const DflyWeights* w, int sel_cap, int64_t ctx, std::function<bool(int32_t, float*)> embed
- `draft_begin`:631 (33L) model::Result DflyHook::draft_begin(int32_t anchor, int64_t pos, int n, const std::vector<uint8_t*>& cache, vo [unchecked-cuda-stmt]
- `draft_end`:665 (34L) model::Result DflyHook::draft_end(int32_t* ids, float* conf, int max_n, int& n, void* stream, const model::Mod

#### `src/models/hy4flash/dfly.hpp` (14)

- trivial/accessor grouped: `bytes`:96, `bytes`:119, `hidden_row`:171, `cells`:172, `count`:173, `release`:235, `on`:236, `begin_window`:237, `invalidate`:238, `run`:239, `selection`:246, `on_row`:253
- `dfly_source_row`:151 (5L) inline int dfly_source_row(int64_t pos0, unsigned hid_ok, const unsigned* sel_ok, int layers, int64_t pos)
- `hidden`:241 (4L) void hidden(int first, int n, const float* fin, void* stream)

#### `src/models/hy4flash/dfly_kernels.cu` (11)

- `warp_sum`:16 (5L) __device__ __forceinline__ float warp_sum(float v) [warp32]
- `absorb_k_kernel`:26 (36L) __global__ void __launch_bounds__(64 * kAbsorbSlices) absorb_k_kernel(const uint16_t* __restrict__ kvb, const  [barrier,reinterpret]
- `expand_v_kernel`:64 (28L) __global__ void expand_v_kernel(const uint16_t* __restrict__ kvb, const float* __restrict__ olat, int rows, in [barrier,reinterpret]
- `gather_kernel`:93 (5L) __global__ void gather_kernel(const uint16_t* __restrict__ cache, const int32_t* __restrict__ cells, int width
- `gather_fp8_kernel`:100 (16L) __global__ void gather_fp8_kernel(const uint8_t* __restrict__ cache, const int32_t* __restrict__ cells, uint16 [reinterpret]
- `gate_add_kernel`:117 (5L) __global__ void gate_add_kernel(const float* __restrict__ base, const float* __restrict__ fused, const float* 
- `dfly_absorb_k`:125 (5L) void dfly_absorb_k(const uint16_t* kvb, const float* q, int q_stride, int q_head, int rows, int heads, float*  [launch,throws]
- `dfly_expand_v`:131 (5L) void dfly_expand_v(const uint16_t* kvb, const float* olat, int rows, int heads, float* out, void* stream) [launch,throws]
- `dfly_gather_rows`:137 (5L) void dfly_gather_rows(const uint16_t* cache, const int32_t* cells, int n, int width, uint16_t* out, void* stre [launch]
- `dfly_gather_rows_fp8`:143 (5L) void dfly_gather_rows_fp8(const uint8_t* cache, const int32_t* cells, int n, uint16_t* out, void* stream) [launch]
- `dfly_gate_add`:149 (4L) void dfly_gate_add(const float* base, const float* fused, const float* gate, int n, float* out, void* stream) [launch]

#### `src/models/hy4flash/dfly_meta.cpp` (8)

- `elems`:14 (5L) uint64_t DflySpec::elems()
- `ints`:24 (6L) std::vector<int> ints(const Json* j)
- `parse_dfly_meta`:33 (47L) bool parse_dfly_meta(const Json& d, uint64_t section_offset, DflyPack& out, std::string& err)
- `dfly_specs`:81 (38L) std::vector<DflySpec> dfly_specs(const DflyDims& d)
- `dfly_check_shapes`:120 (33L) bool dfly_check_shapes(const std::map<std::string, DflyTensor>& tensors, DflyDims& d, std::string& err)
- `dfly_draft_loop`:154 (11L) bool dfly_draft_loop(int n, int32_t anchor, const std::function<bool(int, int32_t, int32_t&, float&, bool&)>& 
- `dfly_parse_flag`:166 (11L) bool dfly_parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o)
- `dfly_finish_flags`:178 (17L) void dfly_finish_flags(program::CommonOptions& o)

#### `src/models/hy4flash/dfly_parity.cpp` (18)

- trivial/accessor grouped: `gauss`:38, `to_f16`:52, `from_f16`:53
- `to_bf16`:40 (6L) uint16_t to_bf16(float x)
- `from_bf16`:46 (6L) float from_bf16(uint16_t b)
- `rand_mat`:62 (12L) Mat rand_mat(uint64_t rows, uint64_t cols, float sd)
- `upload`:75 (7L) template <class T> T* upload(const std::vector<T>& h)
- `download`:82 (6L) template <class T> std::vector<T> download(const T* d, size_t n)
- `max_rel`:89 (6L) double max_rel(const std::vector<float>& got, const std::vector<double>& want)
- `test_kernels`:98 (134L) void test_kernels() [unchecked-cuda-stmt]
- `test_tap`:235 (36L) void test_tap() [unchecked-cuda-stmt]
- `mv`:281 (11L) std::vector<double> mv(const Mat& w, const std::vector<double>& x)
- `mvq`:294 (26L) std::vector<double> mvq(const Mat& w, const std::vector<double>& x)
- `mvq4`:322 (31L) std::vector<double> mvq4(const Mat& w, const std::vector<double>& x)
- `rms`:353 (8L) std::vector<double> rms(const std::vector<double>& x, const std::vector<float>& w)
- `rot`:361 (8L) static void rot(double* x, int pos, double base)
- `test_block`:371 (237L) void test_block() [unchecked-cuda-stmt,checks-cuda]
- `main`:611 (8L) int main()

#### `src/models/hy4flash/dfly_real.cpp` (6)

- `open_st`:33 (21L) bool open_st(const std::string& path, St& s, const std::string& prefix)
- `read_at`:55 (8L) std::vector<uint8_t> read_at(const std::string& path, uint64_t off, uint64_t n)
- `slurp`:64 (4L) std::vector<uint8_t> slurp(const std::string& path)
- `bf`:69 (6L) float bf(uint16_t b)
- `check_pack`:79 (39L) static int check_pack(const std::string& pack_path, const std::string& dfly_path) [unchecked-cuda-stmt]
- `main`:119 (121L) int main(int argc, char** argv)

#### `src/models/hy4flash/dfly_test.cpp` (17)

- `real_layer0`:38 (20L) const std::vector<Real>& real_layer0()
- `real_head`:58 (17L) const std::vector<Real>& real_head()
- `real_tensors`:76 (12L) std::map<std::string, DflyTensor> real_tensors(int layers)
- `meta_text`:89 (15L) std::string meta_text(const std::map<std::string, DflyTensor>& t, const std::string& extra = )
- `parse`:105 (5L) bool parse(const std::string& text, DflyPack& out, std::string& err, uint64_t sec = 1u << 21)
- `test_pack_record`:111 (40L) void test_pack_record()
- `test_source_row`:152 (15L) void test_source_row()
- `test_draft_loop`:168 (31L) void test_draft_loop()
- `test_flags`:200 (38L) void test_flags()
- `mix`:249 (4L) static uint64_t mix(uint64_t x)
- `logits`:253 (7L) std::vector<double> logits(const std::vector<int32_t>& hist)
- `pick`:260 (13L) int32_t pick(const std::vector<int32_t>& hist, int64_t out_index)
- `plain`:276 (9L) std::vector<int32_t> plain(const FakeTarget& t, std::vector<int32_t> prompt, int n)
- `drafted`:288 (46L) std::vector<int32_t> drafted(const FakeTarget& t, std::vector<int32_t> prompt, int n, int block, std::mt19937&
- `test_exact_verify`:335 (23L) void test_exact_verify()
- `test_engram_bounds`:359 (67L) void test_engram_bounds()
- `main`:429 (11L) int main()

#### `src/models/hy4flash/engram.hpp` (2)

- `engram_ids`:14 (44L) inline void engram_ids(const EngramInfo& p, int e, int32_t token, int32_t prev1, int32_t prev2, int64_t pos, b
- `e4m3_to_f32`:60 (6L) inline float e4m3_to_f32(uint8_t b)

#### `src/models/hy4flash/kernels/indexer.cu` (29)

- trivial/accessor grouped: `cp_async_commit`:125, `cp_async_wait`:126
- `warp_sum`:17 (5L) __device__ __forceinline__ float warp_sum(float v) [warp32]
- `rot_pair`:24 (8L) __device__ __forceinline__ void rot_pair(float* row, int i, int n_rot, float base, int pos)
- `axis_pos`:34 (8L) template <typename A> __device__ __forceinline__ int axis_pos(const A& a, int cell, int i)
- `pool_kernel`:44 (31L) __global__ void pool_kernel(const float* __restrict__ values, const float* __restrict__ gates, const float* __ [barrier]
- `rope_heads_kernel`:76 (4L) __global__ void rope_heads_kernel(float* __restrict__ q, IndexerArgs a, int pos0)
- `scores_kernel`:83 (29L) __global__ void scores_kernel(const float* __restrict__ q, const float* __restrict__ w, const __half* __restri [barrier,reinterpret]
- `mma_f16`:116 (3L) __device__ __forceinline__ void mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
- `mma_f16_hacc`:119 (3L) __device__ __forceinline__ void mma_f16_hacc(uint32_t (&c)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b
- `cp_async_16`:122 (3L) __device__ __forceinline__ void cp_async_16(void* smem_ptr, const void* gmem_ptr, bool pred)
- `ldmatrix_x4`:128 (3L) __device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void
- `mma_f16`:132 (4L) __device__ __forceinline__ void mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
- `mma_f16_hacc`:137 (4L) __device__ __forceinline__ void mma_f16_hacc(uint32_t (&c)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b
- `cp_async_16`:142 (5L) __device__ __forceinline__ void cp_async_16(void* smem_ptr, const void* gmem_ptr, bool pred)
- `cp_async_commit`:148 (3L) __device__ __forceinline__ void cp_async_commit()
- `cp_async_wait`:152 (4L) template <int N> __device__ __forceinline__ void cp_async_wait()
- `ldmatrix_x4`:157 (5L) __device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void
- `scores_mma_1row_kernel`:297 (52L) __global__ void __launch_bounds__(128) scores_mma_1row_kernel(const float* __restrict__ q, const float* __rest [warp32,reinterpret]
- `order_key`:354 (4L) __device__ __forceinline__ uint32_t order_key(float f)
- `block_bitonic_sort`:359 (18L) __device__ __forceinline__ void block_bitonic_sort(int32_t* arr, int p2, int t) [barrier]
- `block_excl_scan`:378 (23L) __device__ __forceinline__ int block_excl_scan(int val, int* warp_sums, int t) [barrier,warp32]
- `select_kernel`:406 (238L) __global__ void __launch_bounds__(kSelThreads) select_kernel(const float* __restrict__ scores, int n, int k, i [barrier,warp32,reinterpret]
- `idx_pool`:647 (6L) void idx_pool(const float* values, const float* gates, const float* ape, const float* norm_w, const IndexerArg [launch,throws,reinterpret]
- `idx_rope_heads`:654 (5L) void idx_rope_heads(float* q, const IndexerArgs& a, int pos0, int n_tok, void* stream) [launch]
- `idx_scores`:660 (7L) void idx_scores(const float* q, const float* w, const uint16_t* pooled, int n_pool, const IndexerArgs& a, floa [launch,reinterpret]
- `idx_select`:668 (5L) void idx_select(const float* scores, int n_pool, int k, int pool, int tail0, int tail_n, int32_t* cells, void* [launch,throws]
- `idx_scores_rows`:674 (25L) void idx_scores_rows(const float* q, const float* w, const uint16_t* pooled, const int32_t* meta, int max_pool [launch,reinterpret]
- `idx_select_rows`:700 (5L) void idx_select_rows(const float* scores, int stride, const int32_t* meta, int rows, int k, int pool, int32_t* [launch]

#### `src/models/hy4flash/kernels/kernels_parity.cpp` (38)

- trivial/accessor grouped: `sig`:57, `to_f16`:435, `from_f16`:436
- `randn`:35 (6L) std::vector<float> randn(size_t n, float s = 1.f)
- `dev`:41 (6L) template <class T> T* dev(const std::vector<T>& h)
- `host`:47 (5L) template <class T> std::vector<T> host(const T* d, size_t n)
- `devf`:52 (5L) float* devf(size_t n)
- `fnv`:60 (6L) uint64_t fnv(const std::vector<float>& v) [reinterpret]
- `report`:66 (11L) void report(const char* what, const std::vector<float>& got, const std::vector<double>& ref, double tol)
- `f2h`:78 (10L) uint16_t f2h(float f)
- `h2f`:88 (5L) float h2f(uint16_t h)
- `make_q8`:99 (16L) Q8 make_q8(int rows, int k)
- `test_hc`:116 (77L) void test_hc() [unchecked-cuda-stmt]
- `test_add_norm_rows`:196 (41L) void test_add_norm_rows() [unchecked-cuda-stmt]
- `test_router`:238 (69L) void test_router() [unchecked-cuda-stmt]
- `bench_hc_plain`:308 (38L) void bench_hc_plain() [unchecked-cuda-stmt]
- `gemv_emulated`:349 (21L) std::vector<float> gemv_emulated(const Q8& w, const std::vector<float>& x, int xs, int tok, int heads, int row
- `test_gemv`:371 (51L) void test_gemv()
- `to_bf16`:423 (6L) uint16_t to_bf16(float f)
- `from_bf16`:429 (6L) float from_bf16(uint16_t b)
- `ref_attend`:439 (21L) std::vector<double> ref_attend(const std::vector<float>& qcur, const std::vector<float>& cache, const std::vec
- `test_mla`:461 (146L) void test_mla() [unchecked-cuda-stmt]
- `test_engram`:608 (126L) void test_engram() [unchecked-cuda-stmt]
- `test_indexer`:735 (121L) void test_indexer()
- `bench_indexer_batch`:862 (41L) void bench_indexer_batch() [unchecked-cuda-stmt]
- `test_select_long`:904 (71L) void test_select_long() [unchecked-cuda-stmt]
- `test_fp8`:976 (89L) void test_fp8() [unchecked-cuda-stmt,reinterpret]
- `test_query`:1068 (45L) void test_query() [unchecked-cuda-stmt]
- `test_mla_long`:1116 (56L) void test_mla_long() [unchecked-cuda-stmt]
- `bench_mla`:1175 (77L) void bench_mla() [unchecked-cuda-stmt]
- `test_read_ahead`:1255 (82L) void test_read_ahead() [unchecked-cuda-stmt]
- `test_fp8_chunk`:1340 (84L) void test_fp8_chunk() [unchecked-cuda-stmt]
- `test_mmq_dense`:1425 (48L) void test_mmq_dense() [unchecked-cuda-stmt]
- `test_mmq_expert`:1476 (63L) void test_mmq_expert(int type, const char* label) [unchecked-cuda-stmt]
- `test_prompt_vs_decode_nvfp4`:1545 (156L) void test_prompt_vs_decode_nvfp4() [unchecked-cuda-stmt]
- `test_fp4_batch_nvfp4`:1704 (166L) void test_fp4_batch_nvfp4() [unchecked-cuda-stmt]
- `test_fused_q8_planes`:1871 (107L) void test_fused_q8_planes() [unchecked-cuda-stmt,reinterpret]
- `main`:1981 (39L) int main() [checks-cuda]

#### `src/models/hy4flash/kernels/mla.cu` (71)

- trivial/accessor grouped: `bf16_bits`:54, `f16_bits`:55, `scales`:311, `load4`:312, `load2`:313, `loadr`:314, `cvt4`:315, `cvt2`:316, `cvtr`:317, `scales`:334, `load4`:335, `load2`:336, `loadr`:337, `cvt4`:338, `cvt2`:339, `cvtr`:340, `scales`:353, `load4`:354, `loadr`:358, `cvtr`:369, `half8`:469, `mma_groups`:829, `chunks_of`:831, `counters_bytes`:832
- `warp_sum`:25 (5L) __device__ __forceinline__ float warp_sum(float v) [warp32]
- `warp_max`:31 (5L) __device__ __forceinline__ float warp_max(float v) [warp32]
- `block_sum`:38 (11L) template <int N> __device__ __forceinline__ float block_sum(float v, float* red) [barrier]
- `store_cell`:59 (5L) __device__ __forceinline__ void store_cell(float* cache, size_t cell, const float* lat, const float* rp, const
- `store_cell`:64 (5L) __device__ __forceinline__ void store_cell(uint16_t* cache, size_t cell, const float* lat, const float* rp, co
- `store_cell`:72 (14L) __device__ __forceinline__ void store_cell(uint8_t* cache, size_t cell, const float* lat, const float* rp, con [barrier,reinterpret]
- `gemv_smem`:92 (3L) __host__ __device__ constexpr int gemv_smem(int tr, int nb, int n_tok)
- `gemv_tile`:96 (90L) template <int NT, int NB, int TB> __device__ __forceinline__ void gemv_tile(const uint8_t* __restrict__ w, con [barrier,reinterpret]
- `gemv_rows_log2`:189 (8L) int gemv_rows_log2(int rows, int nb, int n_tok, int cap) [throws]
- `heads_gemv_kernel`:202 (7L) template <int NB> __global__ void __launch_bounds__(kGemvThreads) heads_gemv_kernel(const uint8_t* __restrict_
- `rope_pair`:211 (7L) __device__ __forceinline__ void rope_pair(float x0, float x1, int i, int n_rot, float base, int pos, float& o0
- `axis_pos`:220 (8L) template <typename A> __device__ __forceinline__ int axis_pos(const A& a, int cell, int i)
- `query_rope`:230 (12L) __device__ __forceinline__ void query_rope(const float* __restrict__ q, const MlaArgs& a, int pos, int t, int 
- `cache_row`:245 (21L) template <typename C> __device__ __forceinline__ void cache_row(const float* __restrict__ kv_raw, const float* [barrier]
- `prepare_kernel`:268 (14L) template <typename C> __global__ void prepare_kernel(const float* __restrict__ q, const float* __restrict__ q_
- `query_kernel`:286 (16L) template <typename C, int NB> __global__ void __launch_bounds__(kThreads) query_kernel(const uint8_t* __restri
- `bf16x2`:319 (4L) __device__ __forceinline__ void bf16x2(uint32_t v, float* k)
- `f16x2`:323 (5L) __device__ __forceinline__ void f16x2(uint32_t v, float* k) [reinterpret]
- `fp8_value`:343 (4L) __device__ __forceinline__ float fp8_value(uint32_t code, float scale)
- `load2`:355 (3L) static __device__ __forceinline__ Raw2 load2(const uint8_t* r, int i) [reinterpret]
- `cvt4`:359 (5L) static __device__ __forceinline__ void cvt4(const Raw4& v, const Scales& s, int j, float k[4])
- `cvt2`:364 (5L) static __device__ __forceinline__ void cvt2(const Raw2& v, float k[2])
- `span_cell`:373 (5L) __device__ __forceinline__ int span_cell(const RowSpans& r, int ring, int t, int j)
- `attend_kernel`:382 (58L) template <class R, int HB> __global__ void __launch_bounds__(mqa::kThreads) attend_kernel(const float* __restr [barrier,reinterpret]
- `fetch8`:458 (3L) __device__ __forceinline__ uint4 fetch8(const uint16_t* cache, size_t cell, int ch) [reinterpret]
- `fetch8`:461 (8L) __device__ __forceinline__ uint4 fetch8(const uint8_t* cache, size_t cell, int ch) [reinterpret]
- `half8`:470 (5L) __device__ __forceinline__ uint4 half8(const uint8_t*, uint4 v, int ch)
- `mma_smem`:478 (3L) template <int G> constexpr size_t mma_smem()
- `attend_mma_kernel`:481 (148L) template <typename C, int G> __global__ void __launch_bounds__(256) attend_mma_kernel(const float* __restrict_ [barrier,warp32,reinterpret]
- `attend_mma_512_fp8_kernel`:633 (174L) __global__ void __launch_bounds__(512, 1) attend_mma_512_fp8_kernel(const float* __restrict__ qcur, const uint [barrier,warp32,reinterpret]
- `head_major_ids_kernel`:809 (5L) __global__ void head_major_ids_kernel(int32_t* ids, int32_t* bounds, int heads, int rows)
- `prepare_impl`:815 (7L) template <typename C> void prepare_impl(const float* q, const float* q_abs, const float* kv_raw, const float*  [launch]
- `sm_count`:834 (16L) int sm_count() [checks-cuda]
- `attend_impl`:851 (66L) template <typename C> void attend_impl(const float* qcur, const C* cache, const RowSpans& r, int n_tok, const  [launch,checks-cuda,throws]
- `query_impl`:918 (10L) template <typename C> void query_impl(const void* w_kb, const float* q, const float* kv_raw, const float* kv_n [launch,throws]
- `head_major_ids`:931 (6L) void head_major_ids(int32_t* ids, int32_t* bounds, int heads, int rows, void* stream) [launch]
- `q8_0_heads_gemv`:938 (13L) void q8_0_heads_gemv(const void* w, const float* x, int x_head_stride, int x_tok_stride, int heads, int rows,  [launch,throws]
- `mla_attend_work_bytes`:952 (3L) size_t mla_attend_work_bytes(int heads, int max_cells, int max_rows)
- `mla_prepare`:956 (4L) void mla_prepare(const float* q, const float* q_abs, const float* kv_raw, const float* kv_norm, const MlaArgs&
- `mla_prepare`:960 (4L) void mla_prepare(const float* q, const float* q_abs, const float* kv_raw, const float* kv_norm, const MlaArgs&
- `mla_attend`:964 (4L) void mla_attend(const float* qcur, const float* cache, const RowSpans& r, int n_tok, const float* sinks, const
- `mla_query`:968 (4L) void mla_query(const void* w_kb, const float* q, const float* kv_raw, const float* kv_norm, const MlaArgs& a, 
- `mla_attend`:972 (4L) void mla_attend(const float* qcur, const uint16_t* cache, const RowSpans& r, int n_tok, const float* sinks, co
- `mla_query`:976 (4L) void mla_query(const void* w_kb, const float* q, const float* kv_raw, const float* kv_norm, const MlaArgs& a, 
- `mla_prepare`:981 (4L) void mla_prepare(const float* q, const float* q_abs, const float* kv_raw, const float* kv_norm, const MlaArgs&
- `mla_attend`:985 (4L) void mla_attend(const float* qcur, const uint8_t* cache, const RowSpans& r, int n_tok, const float* sinks, con
- `mla_query`:989 (4L) void mla_query(const void* w_kb, const float* q, const float* kv_raw, const float* kv_norm, const MlaArgs& a, 

#### `src/models/hy4flash/kernels/ops.cu` (45)

- trivial/accessor grouped: `sigmoidf`:39
- `warp_sum`:20 (5L) __device__ __forceinline__ float warp_sum(float v) [warp32]
- `block_sum`:27 (11L) template <int N> __device__ __forceinline__ float block_sum(float v, float* red) [barrier]
- `mul_sigmoid_kernel`:41 (6L) __global__ void mul_sigmoid_kernel(const float* __restrict__ g, float* __restrict__ x, int n)
- `gated_q8_planes_vec4_kernel`:48 (34L) template <bool SwiGlu> __global__ void gated_q8_planes_vec4_kernel(const float* __restrict__ g, const float* _ [warp32,reinterpret]
- `rows_gemv_kernel`:84 (14L) __global__ void rows_gemv_kernel(const float* __restrict__ x, const float* __restrict__ gate, int n_expert, in [reinterpret]
- `wsum_kernel`:99 (7L) __global__ void wsum_kernel(const float* const* __restrict__ rows, const float* __restrict__ w, int k, int n, 
- `put_words_kernel`:112 (4L) template <int N> __global__ void put_words_kernel(const PutWords<N> s, int* dst, int n)
- `wait_word_mark_kernel`:117 (5L) __global__ void wait_word_mark_kernel(const volatile uint32_t* word, uint32_t value, volatile uint32_t* mark)
- `l2_read_ahead_block`:128 (28L) __device__ void l2_read_ahead_block(const L2Ranges& r, uint32_t* mark, uint32_t value, int b, int blocks) [HIP-branch]
- `l2_read_ahead_kernel`:157 (3L) __global__ void __launch_bounds__(32) l2_read_ahead_kernel(const L2Ranges r, uint32_t* mark, uint32_t value)
- `swiglu_split_kernel`:161 (25L) template <bool TAILS> __global__ void swiglu_split_kernel(const float* __restrict__ gu, float* __restrict__ h,
- `wsum_tokens_kernel`:187 (8L) __global__ void wsum_tokens_kernel(const float* __restrict__ rows, const int32_t* __restrict__ map, const floa
- `wsum_tokens_f16_vec8_kernel`:196 (24L) __global__ void wsum_tokens_f16_vec8_kernel(const uint16_t* __restrict__ rows, const float* __restrict__ w, in [barrier,reinterpret]
- `wsum_tokens_f16_scalar_kernel`:221 (9L) __global__ void wsum_tokens_f16_scalar_kernel(const uint16_t* __restrict__ rows, const float* __restrict__ w,  [reinterpret]
- `fill_kernel`:231 (6L) __global__ void fill_kernel(const float* __restrict__ e, int n, float* __restrict__ x)
- `e4m3_code_to_f32`:238 (6L) __device__ __forceinline__ float e4m3_code_to_f32(uint8_t b)
- `engram_norm_e4m3_kernel`:250 (29L) __global__ void __launch_bounds__(kEngramNormWarps * 32) engram_norm_e4m3_kernel(const uint8_t* __restrict__ r [barrier,warp32]
- `engram_kernel`:283 (34L) __global__ void engram_kernel(const float* __restrict__ kv, const float* __restrict__ kv_b, const float* __res
- `mul_sigmoid`:320 (5L) void mul_sigmoid(const float* g, float* x, int n, void* stream) [launch]
- `mul_sigmoid_q8_planes`:326 (11L) void mul_sigmoid_q8_planes(const float* g, const float* x, int rows, int cols, void* act, void* stream) [launch,throws]
- `swiglu_q8_planes`:338 (11L) void swiglu_q8_planes(const float* g, const float* u, int rows, int cols, void* act, void* stream) [launch,throws]
- `f32_gemm_rows`:350 (6L) void f32_gemm_rows(const float* x, const float* w, int rows, int cols, float scale, int n_tok, float* y, void* [launch,throws]
- `add_kernel`:357 (6L) __global__ void add_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, 
- `add_norm_hc_post_kernel`:368 (52L) template <int E> __global__ void __launch_bounds__(512) add_norm_hc_post_kernel(const float* __restrict__ a, c [barrier,warp32,reinterpret]
- `add_norm_hc_post`:421 (10L) void add_norm_hc_post(const float* a, const float* b, const float* w, float eps, const float* x, const float*  [launch,throws]
- `swa_meta_kernel`:434 (9L) __global__ void swa_meta_kernel(const int32_t* __restrict__ pos0, int R, int window, int arows, int32_t* __res
- `swa_meta`:444 (5L) void swa_meta(const int32_t* pos0, int R, int window, int arows, int32_t* meta, void* stream) [launch,throws]
- `add_vectors`:450 (5L) void add_vectors(const float* a, const float* b, float* out, int n, void* stream) [launch]
- `weighted_sum_window`:456 (5L) void weighted_sum_window(const float* const* rows, const float* w, int n_tok, int K, int n, float* out, void*  [launch]
- `put_words`:462 (15L) void put_words(const void* src, void* dst, int n_words, void* stream) [launch,throws]
- `wait_word_mark`:478 (3L) void wait_word_mark(const uint32_t* word, uint32_t value, uint32_t* mark, void* stream) [launch]
- `l2_read_ahead`:482 (4L) void l2_read_ahead(const L2Ranges& r, uint32_t* mark, uint32_t value, void* stream) [launch]
- `swiglu_split_clamped`:487 (7L) void swiglu_split_clamped(const float* gu, float* h, int64_t rows, int n_ff, float limit, void* stream, const  [launch]
- `weighted_sum_tokens`:495 (5L) void weighted_sum_tokens(const float* rows, const int32_t* map, const float* w, int n_tok, int K, int n, float [launch]
- `weighted_sum_tokens_f16`:501 (9L) void weighted_sum_tokens_f16(const uint16_t* rows, const float* w, int n_tok, int K, int n, float* out, void*  [launch]
- `fill_streams`:511 (5L) void fill_streams(const float* e, int n, int n_tok, float* x, void* stream) [launch]
- `engram_norm_e4m3`:517 (9L) void engram_norm_e4m3(const uint8_t* raw, const float* norm_w, const float* valid, int n_tok, int n_cols, int  [launch,throws]
- `engram_apply`:527 (6L) void engram_apply(const float* kv, const float* kv_b, const float* gate_w, const float* pre_gamma, const float [launch]
- `q8x_word_b2`:554 (6L) __device__ __forceinline__ int q8x_word_b2(const int8_t* qs, int i) [reinterpret]
- `hy4_q8x_kernel`:561 (70L) template <int NC, int R, int IT> __global__ void __launch_bounds__(128) hy4_q8x_kernel(Q8xArgs a) [barrier,reinterpret]
- `hy4_q8x_rows`:632 (4L) constexpr int hy4_q8x_rows(int nc, int it)
- `hy4_launch_q8x_it`:637 (4L) template <int NC, int IT> void hy4_launch_q8x_it(const Q8xArgs& a, int blocks, cudaStream_t s) [launch]
- `hy4_launch_q8x_nc`:642 (19L) template <int IT> void hy4_launch_q8x_nc(Q8xArgs a, const Q8xMat* mats, int n, int ncols, cudaStream_t s)
- `q8x_mmvq`:663 (17L) void q8x_mmvq(const Q8xMat* mats, int n, int n_in, int ncols, void* stream) [throws]

#### `src/models/hy4flash/meta.hpp` (3)

- `key_u`:17 (4L) inline uint64_t key_u(const GgufFile& g, const char* suffix)
- `validate_meta`:22 (10L) inline std::string validate_meta(const GgufFile& g)
- `describe_meta`:33 (13L) inline model::ModelDesc describe_meta(const GgufFile& g)

#### `src/models/hy4flash/model.cpp` (15)

- trivial/accessor grouped: `peer`:723
- `expert_stride`:62 (12L) size_t Hy4Model::expert_stride()
- `tensor`:105 (4L) const DevTensor* Hy4Model::tensor(const std::string& name)
- `embedding_row`:110 (21L) bool Hy4Model::embedding_row(int32_t token, float* out) [reinterpret]
- `tier_spec`:132 (66L) core::ExpertTierSpec Hy4Model::tier_spec(int card)
- `tensor_layer`:212 (7L) int tensor_layer(const std::string& name)
- `tensor_dev_bytes`:221 (7L) uint64_t tensor_dev_bytes(const std::string& name, const TensorRef& t)
- `OnDevice`:231 (5L) public: explicit OnDevice(int dev) [checks-cuda]
- `split_spec`:247 (69L) model::SplitSpec Hy4Model::split_spec(const model::GpuCards& c) [checks-cuda]
- `split_place`:317 (48L) bool Hy4Model::split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string& err)
- `split_part`:366 (4L) std::string Hy4Model::split_part(size_t card)
- `gpu_report`:371 (6L) std::string Hy4Model::gpu_report(int card)
- `vram_reserve`:378 (3L) program::VramReserve Hy4Model::vram_reserve()
- `plan`:382 (224L) model::Result Hy4Model::plan(const model::LoadRequest& req, core::LoadPlan& reads, std::vector<std::unique_ptr [checks-cuda]
- `attach`:607 (115L) model::Result Hy4Model::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>&) [unchecked-cuda-stmt,checks-cuda,fallback,reinterpret]

#### `src/models/hy4flash/model.hpp` (34)

- trivial/accessor grouped: `window_rows`:46, `desc`:58, `context`:59, `pack`:65, `geo`:66, `tensor`:69, `engram_reader`:72, `tier_lo`:77, `tier_layers`:79, `planning`:84, `shared_tier`:91, `batch_shared`:93, `forward_scratch`:96, `flags`:97, `path`:98, `fd`:100, `sessions`:103, `batch_rows`:105, `kv_pool`:108, `drafter_bytes`:110, `solo_graph_owners`:113, `device`:114, `cards`:116, `card_of`:118, `card_device`:120, `split_at`:122, `head_card`:124, `cache_fp8`:126, `cache_f32`:128, `diag_rows`:130, `dfly`:132, `spec`:133, `diag_dump`:134, `encoder`:136

#### `src/models/hy4flash/pack.cpp` (6)

- trivial/accessor grouped: `num_or`:12
- `numbers`:14 (6L) std::vector<double> numbers(const Json* j)
- `unsigneds`:21 (6L) std::vector<uint64_t> unsigneds(const Json* j)
- `bools`:28 (6L) std::vector<bool> bools(const Json* j)
- `read_int_array`:37 (20L) bool read_int_array(const std::string& text, const char* key, std::vector<int32_t>& out)
- `open_pack`:60 (203L) bool open_pack(const std::string& path, Pack& p, std::string& err)

#### `src/models/hy4flash/pack.hpp` (4)

- trivial/accessor grouped: `head_dim`:29, `n_cols`:57
- `find`:69 (4L) const TensorRef* find(const std::string& n)
- `find`:73 (3L) const TensorRef* find(int layer, const char* suffix)

#### `src/models/hy4flash/pretok_hy4.cpp` (14)

- trivial/accessor grouped: `letter`:32, `mark`:33, `number`:34, `space`:35, `newline`:36, `punct_symbol`:37, `ascii_letter`:42
- `ascii_punct`:38 (4L) bool ascii_punct(size_t i)
- `cjk`:43 (4L) bool cjk(size_t i)
- `digits`:52 (5L) size_t digits(const Text& t, size_t i, size_t end)
- `cjk_run`:58 (5L) size_t cjk_run(const Text& t, size_t i, size_t end)
- `word_piece`:64 (42L) size_t word_piece(const Text& t, size_t i, size_t end)
- `split`:108 (16L) std::vector<std::pair<size_t, size_t>> split(const Text& t, const std::vector<std::pair<size_t, size_t>>& in, 
- `pretok_hy4`:127 (21L) void pretok_hy4(const char* text, size_t size, std::vector<size_t>& ends)

#### `src/models/hy4flash/pretok_test.cpp` (1)

- `main`:8 (29L) int main()

#### `src/models/hy4flash/session.cpp` (201)

- trivial/accessor grouped: `Session`:191, `max_window`:978, `copy_drafts`:979, `batch_rows`:1044, `split_pipeline_draft_on_stage1`:1045, `batch_name`:1047, `batch_context`:1049, `batch_shared`:1050, `batch_stream`:1054, `batch_captured`:1055, `batch_ready`:1056, `batch_stream_stage0`:1061, `pool_cell`:1543, `pool_backed_bytes`:1546, `cell_format`:1665, `ring_bytes`:1666, `raw_bytes`:1667, `disk_row_cells`:1721, `swa_ring`:1867, `max_cells`:1868, `fp8`:1869, `f32`:1870, `elem`:1871, `sparse_row_bytes`:1872, `win`:2098, `T`:2099, `F`:2100, `row_hist`:2207, `expert_ring_bytes`:2599, `expert_ring_bytes`:2600, `bucket`:3621, `diag`:5071, `now_ms`:5439
- `release`:141 (5L) void release()
- `init`:251 (26L) bool init(std::string& err)
- `init_card`:280 (107L) bool init_card(int card, std::string& err) [checks-cuda]
- `build_scratch`:389 (83L) bool build_scratch(Scratch& sc, std::string& err) [checks-cuda]
- `adopt`:474 (14L) void adopt(Scratch& sc)
- `make_bufs`:491 (220L) bool make_bufs(Bufs& b, int R, std::string& err, uint64_t* count = nullptr) [unchecked-cuda-stmt,checks-cuda]
- `use`:713 (32L) void use(const Bufs& b)
- `open_prompt`:751 (121L) bool open_prompt(int total, std::string& err, int forced_rows = 0, int max_rows = 0) [unchecked-cuda-stmt]
- `open_prompt_both`:875 (41L) bool open_prompt_both(int total, std::string& err) [checks-cuda]
- `release_prompt`:916 (7L) void release_prompt()
- `release_prompt_card`:923 (26L) void release_prompt_card() [unchecked-cuda-stmt]
- `end_prompt`:950 (4L) void end_prompt()
- `turn_count`:959 (9L) void turn_count(int n)
- `turn_report`:968 (8L) void turn_report()
- `draft_begin`:980 (8L) model::Result draft_begin(int32_t anchor, int64_t pos, int n)
- `draft_end`:988 (7L) model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need)
- `decode_window`:996 (41L) model::Result decode_window(const model::DecodeRequest& r) [checks-cuda]
- `batch_stage0_capable`:1057 (4L) bool batch_stage0_capable()
- `batch_stream_stage1`:1062 (3L) cudaStream_t batch_stream_stage1()
- `batch_reserve`:1065 (11L) bool batch_reserve(const model::DecodeRequest& r, std::string& err)
- `batch_reserve_stage0`:1076 (15L) bool batch_reserve_stage0(const model::DecodeRequest& r, std::string& err)
- `batch_stage`:1091 (8L) bool batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key&, std::string& err)
- `batch_forward`:1099 (35L) bool batch_forward(const model::BatchView& v, std::string& err)
- `batch_forward_stage0`:1134 (30L) bool batch_forward_stage0(const model::BatchView& v, std::string& err) [unchecked-cuda-stmt]
- `batch_forward_stage1`:1164 (25L) bool batch_forward_stage1(const model::BatchView& v, std::string& err) [unchecked-cuda-stmt]
- `batch_take`:1189 (20L) void batch_take(const model::BatchView& v, int i)
- `batch_draw`:1209 (7L) const int32_t* batch_draw(const model::BatchView& v, int i, std::string& err) [unchecked-cuda-stmt]
- `batch_end`:1219 (17L) bool batch_end(std::optional<cudaError_t> synced) [checks-cuda]
- `prefill_chunk`:1237 (69L) public: model::Result prefill_chunk(const model::PrefillRequest& r) [checks-cuda]
- `encode_image`:1311 (27L) model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::Im [unchecked-cuda-stmt]
- `images_done`:1338 (9L) void images_done()
- `prefill_embeddings`:1348 (28L) model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid grid) [checks-cuda]
- `prepare`:1377 (25L) model::Result prepare() [unchecked-cuda-stmt]
- `drafter_init`:1402 (7L) bool drafter_init(std::string& e)
- `ensure_slot_active`:1412 (31L) bool ensure_slot_active(std::string& err)
- `release_slot_state`:1444 (9L) void release_slot_state()
- `drop_solo_graphs`:1453 (17L) void drop_solo_graphs()
- `own_solo_graphs`:1473 (11L) void own_solo_graphs()
- `kv_back`:1486 (8L) model::Result kv_back(int64_t positions)
- `kv_trim`:1494 (12L) void kv_trim(int64_t positions) [unchecked-cuda-stmt]
- `kv_pool_line`:1506 (7L) std::string kv_pool_line()
- `kv_room_wanted`:1514 (15L) uint64_t kv_room_wanted(int64_t) [checks-cuda]
- `kv_room_take`:1530 (12L) void kv_room_take() [unchecked-cuda-stmt]
- `tier_of`:1549 (3L) core::ExpertTier* tier_of(int c)
- `expert_counts`:1553 (12L) ExpertCounts expert_counts()
- `experts_by_card`:1566 (9L) std::vector<CardExperts> experts_by_card()
- `kv_bytes`:1576 (5L) int64_t kv_bytes()
- `expert_map`:1582 (18L) bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed)
- `info_words`:1601 (20L) std::string info_words()
- `set_low_memory`:1624 (20L) model::Result set_low_memory(bool low, int64_t& expert_slots) [unchecked-cuda-stmt]
- `set_vram_reserve`:1645 (15L) model::Result set_vram_reserve(int64_t mib, int64_t& expert_slots) [unchecked-cuda-stmt]
- `running_bytes`:1669 (5L) size_t running_bytes()
- `running_state`:1675 (29L) model::Result running_state(int64_t pos, bool save, core::RunningState& st)
- `running_restored`:1705 (9L) model::Result running_restored(int64_t pos, const uint8_t*)
- `cells_bytes`:1715 (5L) size_t cells_bytes(int64_t positions)
- `save_cells`:1723 (34L) model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) [unchecked-cuda-stmt,checks-cuda]
- `restore_cells`:1758 (33L) model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) [unchecked-cuda-stmt,checks-cuda]
- `set_history`:1793 (5L) model::Result set_history(const int32_t* tokens, int64_t n)
- `set_logit_bias`:1799 (9L) model::Result set_logit_bias(const float* bias)
- `resample_row`:1810 (23L) model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) [checks-cuda]
- `copy_logits`:1834 (7L) model::Result copy_logits(int row, float* out)
- `row_logprobs`:1842 (11L) model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) [unchecked-cuda-stmt,checks-cuda]
- `alloc`:1854 (10L) private: void* alloc(size_t bytes, bool& ok) [checks-cuda]
- `put_i32`:1876 (19L) void put_i32(int32_t* dst, const int32_t* src, size_t n) [unchecked-cuda-stmt]
- `put_f32`:1896 (11L) void put_f32(float* dst, const float* host_src, const float* dev_src, int64_t n) [unchecked-cuda-stmt]
- `q8_sc_reset`:1908 (4L) void q8_sc_reset()
- `q8_ok`:1912 (6L) bool q8_ok(const DevTensor* w, int n_in, int n_out, int R)
- `q8_max_rows`:1918 (9L) int q8_max_rows(int n_in)
- `q8_sc_get`:1927 (14L) uint16_t* q8_sc_get(const DevTensor* w, int n_in, int n_out) [reinterpret]
- `q8p_mmvq`:1941 (13L) void q8p_mmvq(const DevTensor* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols)
- `q8p_pair`:1954 (3L) static bool q8p_pair(const DevTensor* a, const DevTensor* b)
- `q8p_mmvq_pair`:1957 (8L) void q8p_mmvq_pair(const DevTensor* a, const DevTensor* b, const void* x_q8_1, float* ya, int na, float* yb, i
- `gemm`:1967 (44L) void gemm(const DevTensor* w, const float* x, float* y, int n_in, int n_out, int R)
- `heads_product`:2013 (27L) void heads_product(const DevTensor* w, const float* x, int x_head_stride, int x_tok_stride, int H, int rows, i
- `gemm_mmq_q8`:2041 (18L) void gemm_mmq_q8(const DevTensor* w, const void* xq, float* y, int n_in, int n_out, int nb)
- `quant_n`:2062 (5L) void quant_n(int R)
- `gemm_n`:2067 (29L) void gemm_n(const DevTensor* w, float* y, int n_out, int R)
- `mla_args`:2102 (14L) MlaArgs mla_args(int heads, float base)
- `use_wide`:2131 (14L) bool use_wide(int rows, std::string& err)
- `make_wide`:2145 (45L) bool make_wide(int card, std::string& err) [unchecked-cuda-stmt,checks-cuda]
- `each_seg`:2190 (6L) template <class Fn> void each_seg(int64_t pos0, int R, Fn&& fn)
- `seg_of`:2197 (5L) const Seg& seg_of(int t)
- `row_pos`:2202 (5L) int64_t row_pos(int64_t pos0, int t)
- `attention`:2212 (20L) bool attention(int l, int64_t pos0, int R, std::string& err, bool fuse_hc = false)
- `attention_step`:2241 (193L) bool attention_step(int l, int64_t pos0, int R, int step, std::string& err, int phases = kAll)
- `indexer`:2438 (61L) void indexer(int l, int64_t pos0, int R, bool selecting, const std::vector<int>& pools_of, std::string&) [unchecked-cuda-stmt]
- `engram`:2501 (20L) bool engram(int l, int64_t pos0, int R, const int32_t* tokens, std::string& err)
- `layer_zero_copy`:2579 (5L) bool layer_zero_copy(const ExpertLayer& el)
- `all_layers_zero_copy`:2584 (6L) bool all_layers_zero_copy()
- `expert_past`:2590 (9L) size_t expert_past()
- `ring_target_cap`:2601 (7L) int ring_target_cap(int R)
- `ring_open`:2608 (49L) bool ring_open(int want_cap = 0, bool allow_shrink = false) [unchecked-cuda-stmt,checks-cuda]
- `ring_worker`:2657 (31L) void ring_worker(int dev)
- `ring_wait_idle`:2688 (5L) void ring_wait_idle()
- `ring_join`:2693 (13L) void ring_join()
- `ring_close`:2706 (17L) void ring_close()
- `ring_copy`:2724 (64L) bool ring_copy(int tl) [unchecked-cuda-stmt]
- `file_open`:2799 (17L) bool file_open(std::string& err) [checks-cuda]
- `file_close`:2816 (16L) void file_close()
- `copy_from_file`:2833 (57L) bool copy_from_file(int tl, const std::vector<std::pair<int, uint8_t*>>& to, cudaStream_t s, std::string& err) [checks-cuda]
- `ring_start`:2891 (21L) void ring_start(int tl, int R)
- `ring_ready`:2913 (7L) bool ring_ready(int tl, int R)
- `ring_ahead`:2921 (6L) void ring_ahead(int l, int R)
- `cpu_rates`:2935 (8L) prefill::CpuBusRates cpu_rates()
- `join`:2949 (3L) void join()
- `plan_cpu`:2958 (94L) bool plan_cpu(int tl, int R, const std::vector<int32_t>& by_off, const std::vector<int32_t>& by_pairs, std::ve [unchecked-cuda-stmt,checks-cuda]
- `share_layer`:3054 (20L) prefill::PeerShare::Layer share_layer(int tl)
- `away_of`:3078 (26L) std::vector<uint8_t> away_of(int tl, const std::vector<int64_t>& rows, int tokens = 0)
- `plan_away`:3105 (5L) std::vector<uint8_t> plan_away(int tl, const std::vector<int32_t>& by_off)
- `prepare_away`:3112 (7L) void prepare_away(int tl, int R)
- `stage_away`:3120 (14L) void stage_away(int tl)
- `issue_engram_layer`:3140 (21L) void issue_engram_layer(size_t e)
- `prefetch_next_chunk_engram`:3162 (24L) void prefetch_next_chunk_engram()
- `drain_next_engram`:3187 (7L) void drain_next_engram()
- `prefetch_engram`:3195 (34L) void prefetch_engram(int64_t pos0, int R)
- `drain_prefetch`:3230 (7L) void drain_prefetch()
- `issue_early`:3238 (15L) void issue_early(int64_t pos, int32_t tok, int32_t p1, int32_t p2)
- `early_window`:3254 (7L) void early_window(int32_t anchor, int64_t pos)
- `early_draft_row`:3262 (7L) void early_draft_row(int j, int32_t tok)
- `settle_early`:3270 (7L) void settle_early()
- `engram_step`:3278 (92L) bool engram_step(int l, int64_t pos0, int R, const int32_t* tokens, std::string& err, int off = 0) [unchecked-cuda-stmt]
- `ffn`:3371 (51L) bool ffn(int l, int R, std::string& err, bool fuse_tail = false)
- `ensure_tier`:3425 (40L) bool ensure_tier(std::string& err) [checks-cuda]
- `moe`:3469 (31L) bool moe(int l, int R, std::string& err, bool fuse_tail = false)
- `moe_head`:3503 (102L) void moe_head(int l, int R, bool prompt) [unchecked-cuda-stmt]
- `moe_tail`:3605 (4L) void moe_tail(int l, int R)
- `replay`:3614 (5L) template <class Fn> bool replay(int l, int R, int part, Fn&& body, std::string& err)
- `replay_in`:3622 (28L) template <class Fn> bool replay_in(std::vector<cudaGraphExec_t>& set, int max_rows, int l, int R, int part, Fn [checks-cuda]
- `layer_replayed`:3655 (57L) bool layer_replayed(int l, int64_t pos0, int R, const bk::HcPlainArgs& hc, std::string& err)
- `layer_batched`:3718 (42L) bool layer_batched(int l, int64_t pos0, int R, const bk::HcPlainArgs& hc, std::string& err)
- `fp4_bufs_fit`:3762 (9L) bool fp4_bufs_fit(int R)
- `layer_fp4_prompt`:3771 (8L) bool layer_fp4_prompt(int l, int R)
- `fp4_all_main`:3779 (7L) bool fp4_all_main(int l, int R)
- `moe_prompt_fp4`:3788 (68L) void moe_prompt_fp4(int l, int tl, int R, const kernels::NativeExpertLayout& lay, const uint8_t* const* ptrs,  [unchecked-cuda-stmt,reinterpret]
- `moe_prompt`:3860 (399L) bool moe_prompt(int l, int tl, int R, const kernels::NativeExpertLayout& lay, std::string& err) [unchecked-cuda-stmt]
- `publish`:4262 (7L) void publish(int g0, int G)
- `await_ids`:4271 (23L) bool await_ids(std::string& err) [fallback]
- `read_ahead`:4300 (35L) void read_ahead(int l, uint32_t word, cudaStream_t st) [unchecked-cuda-stmt,checks-cuda]
- `moe_group`:4343 (4L) bool moe_group(int l, int tl, const kernels::NativeExpertLayout& lay, int g0, int G, std::string& err)
- `moe_rows`:4347 (157L) template <class Put> bool moe_rows(int l, int tl, const kernels::NativeExpertLayout& lay, int g0, int G, std::
- `put_host`:4506 (4L) void* put_host(size_t bytes)
- `joiner_loop`:4512 (15L) void joiner_loop()
- `join_moe`:4531 (13L) bool join_moe(std::string& err)
- `join_body`:4544 (26L) bool join_body(std::string& err)
- `run_rows`:4573 (10L) bool run_rows(const int32_t* tokens, int R, int64_t pos0, int head_rows, std::string& err)
- `run_rows_impl`:4583 (21L) bool run_rows_impl(const int32_t* tokens, int R, int64_t pos0, int head_rows, std::string& err)
- `run_body`:4604 (104L) bool run_body(const int32_t* tokens, int R, int64_t pos0, int head_rows, std::string& err) [unchecked-cuda-stmt,checks-cuda]
- `run_layers_range`:4710 (40L) bool run_layers_range(const int32_t* tokens, int R, int64_t pos0, int l_lo, int l_hi, std::string& err)
- `run_body_stage0`:4752 (30L) bool run_body_stage0(const int32_t* tokens, int R, int64_t pos0, std::string& err) [unchecked-cuda-stmt,checks-cuda]
- `run_body_stage1`:4784 (35L) bool run_body_stage1(const int32_t* tokens, int R, int64_t pos0, int head_rows, std::string& err) [checks-cuda]
- `hand_off_out`:4821 (27L) bool hand_off_out(int R, std::string& err) [checks-cuda]
- `hand_off_in`:4850 (16L) bool hand_off_in(int R, int64_t pos0, std::string& err) [unchecked-cuda-stmt,checks-cuda]
- `hand_off`:4870 (42L) bool hand_off(int R, int64_t pos0, std::string& err) [unchecked-cuda-stmt,checks-cuda]
- `ensure_positions`:4919 (80L) bool ensure_positions(int64_t positions, std::string& err)
- `sync_rope`:5002 (10L) void sync_rope(int64_t pos)
- `text_rope`:5013 (4L) int64_t text_rope(int64_t pos)
- `place_rope`:5017 (52L) void place_rope(int64_t pos0, int R) [unchecked-cuda-stmt,checks-cuda]
- `diag_sync`:5075 (5L) void diag_sync() [unchecked-cuda-stmt]
- `dump`:5082 (14L) void dump(const std::string& name, const float* d, int64_t n) [unchecked-cuda-stmt]
- `device_bias`:5097 (11L) bool device_bias(float*& dev, const float* host, std::string& err) [checks-cuda]
- `device_mask`:5109 (11L) bool device_mask(uint32_t*& dev, const uint32_t* host, std::string& err) [checks-cuda]
- `pick`:5122 (9L) bool pick(const model::DecodeRequest& r, int t0, int rows, std::string& err) [checks-cuda]
- `draw`:5132 (38L) bool draw(const model::DecodeRequest& r, int t0, int rows, cudaStream_t st, std::string& err) [unchecked-cuda-stmt,checks-cuda]
- `reset`:5282 (10L) void reset()
- `store_card`:5351 (20L) void store_card(CardState& a)
- `load_card`:5371 (23L) void load_card(CardState& b)
- `set_card`:5394 (8L) void set_card(int to)
- `make_session`:5444 (5L) std::unique_ptr<model::ModelSession> make_session(Hy4Model& model, std::string& err)

#### `src/models/hy4flash/vision.cpp` (3)

- `plan_image`:8 (16L) bool plan_image(int w, int h, ImagePlan& p, std::string& err)
- `image_patches`:25 (5L) void image_patches(const vision::Image& src, const ImagePlan& plan, std::vector<float>& patches)
- `read_vision_tokens`:31 (12L) bool read_vision_tokens(const core::Json& meta, VisionTokens& t, std::string& err)

#### `src/models/hy4flash/vision.hpp` (12)

- trivial/accessor grouped: `n_rows`:42, `n_merged`:43, `last`:58, `size`:77, `has_image`:78, `at`:79, `push_text`:81
- `vision_geometry`:22 (8L) inline vision::Geometry vision_geometry()
- `next`:68 (3L) public: int32_t next()
- `rewind`:72 (5L) void rewind(int64_t pos)
- `push_row`:84 (5L) RopePos push_row(int32_t start, int nx, int j)
- `clear`:89 (4L) void clear()

#### `src/models/hy4flash/vision_encoder.cpp` (7)

- trivial/accessor grouped: `weights_bytes`:16, `region_tokens`:39, `region_bytes`:41
- `stage`:18 (19L) bool ImageEncoder::stage(const core::FileRange& section, int n_embd, std::string& err)
- `reserve`:43 (18L) bool ImageEncoder::reserve(const ImagePlan& plan, std::string& err) [checks-cuda]
- `release`:62 (8L) void ImageEncoder::release()
- `encode`:71 (18L) bool ImageEncoder::encode(const vision::Image& img, const ImagePlan& plan, std::vector<float>& rows, int& n_ro

#### `src/models/hy4flash/vision_encoder.hpp` (3)

- trivial/accessor grouped: `image_grid`:17, `staged`:32, `needs_region`:35

#### `src/models/hy4flash/vision_test.cpp` (2)

- `fnv1a`:21 (5L) uint64_t fnv1a(const std::vector<uint8_t>& b)
- `main`:38 (131L) int main(int argc, char** argv)

Inventory total: 2733 functions.


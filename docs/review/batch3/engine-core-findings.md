# Engine core findings — batch 3a

Static review only; no build/run. Prior `SECURITY-REVIEW.md` findings are not repeated; this file covers native engine core/platform/gpu issues that prior review explicitly did not line-audit. Checkout read: `bot/muse/codegraph-security-review` at `e1ce410` (task named `dev`).

Findings by severity: Critical 9, High 23, Medium 26, Low 5 (total 63).

## 1. [Critical] Deferred checkpoint save with null key is invisible to finish

- Severity: Critical
- Category: lifetime/UAF
- Location: `src/core/checkpoint_transfer.cpp:245`-255

```cpp
245:         }
246:         from += n;
247:     }
248:     if (e = cudaEventRecord(landed_, stream_); e != cudaSuccess) {
249:         (void) cudaStreamSynchronize(stream_);
250:         tail_.clear();
251:         return fail(error, "copy out", e);
252:     }
253:     dst_ = key;
254:     return true;
255: }
```

- Impact: Async D2H copies can still be writing host bytes while pending()/finish() report nothing, so caller may free/reuse the destination.
- Fix: Track pending with a bool separate from key; reject null key or make finish wait whenever a save was queued.
- Status 2026-12-29: fixed in PR #17 (https://github.com/High-Risk-Org-Space/caldera-rdna/pull/17) — in-flight tracked separately from the key (`in_flight()`), and a null-key save is made at once so its bytes have landed on return; `pending()` is null exactly when nothing is writing the host bytes. Falsifier `checkpoint_deferral_test` (cpu-labelled, host fault injection: queued copies land only on synchronize) passes in HIP CI (run 52496530111); null-key case added to gpu `checkpoint_transfer_test`. AMD runtime-unproven: see docs/testing-amd.md.

## 2. [Critical] ExpertCache::admit can admit into shrunk unmapped tail

- Severity: Critical
- Category: KV/expert cache
- Location: `src/core/expert_cache.cpp:445`-463

```cpp
445: int32_t ExpertCache::admit(int64_t layer, int64_t expert) {
446:     if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return kNotResident;
447:     const size_t at = (size_t) (layer * n_expert_ + expert);
448:     if (residency_[at] != kNotResident) return residency_[at];
449:     // THE PER-LAYER PATH.  Same "no eviction" rule, but the ceiling is this layer's own range rather
450:     // than one counter shared by all layers, which would confine hits to the first few layers.
451:     if (per_layer_) {
452:         if (layer_next_.empty()) return kNotResident;
453:         int64_t lo = 0, hi = 0;
454:         layer_slot_range(layer, lo, hi);
455:         if ((int64_t) layer_next_[(size_t) layer] >= hi) return kNotResident;   // this layer's quota is full
456:         residency_[at] = layer_next_[(size_t) layer]++;
457:         ++admitted_;
458:         return residency_[at];
459:     }
460:     if (next_free_ >= slots_) return kNotResident;   // full: no eviction, deliberately - see the header
461:     residency_[at] = (int32_t) next_free_;
462:     return (int32_t) next_free_++;
463: }
```

- Impact: After shrink, live_slots_ is smaller than slots_, but admit uses slots_/layer range; device_slot then returns null or caller-computed pointer faults.
- Fix: Clamp admission and per-layer ranges to live_slots_; add shrink-then-admit test.
- Status 2026-12-29: fixed in PR #18 (https://github.com/High-Risk-Org-Space/caldera-rdna/pull/18) — admission (shared counter and per-layer ranges, whose division stays over the full count so a grow restores them) is clamped to `live_slots_`, and an expert resident in the shrunk tail is reported `kNotResident` with its table entry kept for the grow. Falsifier `expert_cache_accounting_test` (cpu-labelled, host VMM fake via `--wrap`: shrink-then-admit shared + per-layer, tail resident, grow resumes) failed on the unfixed code in HIP CI (run 52503330369: "admit after shrink handed out an unmapped tail slot") and passes with the fix (run 52505619548). AMD runtime-unproven: see docs/testing-amd.md.

## 3. [Critical] ExpertCache fill clamps to max slot size, not this slot capacity

- Severity: Critical
- Category: memory safety
- Location: `src/core/expert_cache.cpp:477`-492

```cpp
477: bool ExpertCache::fill_slot(int32_t slot, const uint8_t* host_blob, void* stream, std::string& err, int64_t bytes) {
478:     const size_t n = (size_t) (bytes > 0 && bytes <= blob_ ? bytes : blob_);
479:     uint8_t* dst = device_slot(slot);
480:     if (dst == nullptr) {
481:         err = "ExpertCache::fill_slot: slot " + std::to_string(slot) + " is outside 0.." +
482:               std::to_string(slots() - 1);
483:         return false;
484:     }
485:     if (host_blob == nullptr) {
486:         err = "ExpertCache::fill_slot: the host blob is null";
487:         return false;
488:     }
489:     const cudaError_t e = cudaMemcpyAsync(dst, host_blob, n, cudaMemcpyHostToDevice,
490:                                           (cudaStream_t) stream);
491:     if (e != cudaSuccess) {
492:         err = std::string("ExpertCache::fill_slot: ") + cudaGetErrorString(e);
```

- Impact: In sized arenas, filling a small slot with bytes up to blob_ overruns into the next slot.
- Fix: Compute capacity from off_[slot+1]-off_[slot] (or blob_ uniform) and reject/clamp to that.
- Status 2026-12-29: fixed in PR #18 — `slot_capacity(slot)` (the slot's own span, blob size when uniform) bounds `fill_slot`/`fill_slot_blocking`/`fill_slot_queued`/`verify_slot` through one checked helper: `bytes == 0` means this slot, a size past capacity or negative is refused with an error (never clamped to the largest slot, never truncated), and `plan_cache_slots` refuses a blob that does not fit its slot before queueing the loader copy. Cases in `expert_cache_accounting_test` (oversize into a 256-byte slot beside a 4096-byte slot refused on every path, neighbour untouched, exact/`bytes == 0` fills pass) pass in HIP CI (run 52505619548). AMD runtime-unproven: see docs/testing-amd.md.

## 4. [Critical] PeerExperts::raise releases armed kernel after plan failure

- Severity: Critical
- Category: scheduling/concurrency
- Location: `src/core/peer_experts.cpp:505`-516

```cpp
505: bool PeerExperts::raise(int64_t layer, const int32_t* ids, const int32_t* kind, std::string& err) {
506:     if (!armed_) return true;
507:     int groups = 0, rows = 0;
508:     bool ok = plan(layer, ids, armed_tok_, armed_k_, kind, groups, rows, err);
509:     if (ok && scratch_used_ > 0) ok = plan_fetched(ids, armed_tok_ * armed_k_, kind, err);
510:     std::atomic_thread_fence(std::memory_order_release);   // the plan before the word
511:     *(volatile uint32_t*) go_ = go_seq_;
512:     armed_ = false;
513:     launched_rows_ = rows;
514:     launched_direct_ = true;
515:     return ok;
516: }
```

- Impact: Go word is written and armed cleared even if plan/plan_fetched failed; peer kernel can run stale/partial plan.
- Fix: Only write go word on success; on failure queue an explicit empty/abort plan or keep armed and fail close/finish.
- Status 2026-12-30: fixed in PR #19 (https://github.com/High-Risk-Org-Space/caldera-rdna/pull/19) — a failed raise releases the go word with an explicit empty abort plan (staging counts/start zeroed, row map cleared, fetched plan dropped, entries/experts counters rolled back), so the already-queued armed kernels compute nothing instead of the partial direct plan plan_fetched left staged; not releasing would hang the stream. Falsifier `land_failure_test` (cpu-labelled, host fault injection: kernel launches wrapped, plan staging captured) failed on the unfixed code in HIP CI (run 52524014062: "a failed raise released the armed kernel with a non-empty plan") and passes with the fix (run 52527956476). AMD runtime-unproven (the abort release on a real peer card): see docs/testing-amd.md.

## 5. [Critical] Loader staging slot reused after failed event sync

- Severity: Critical
- Category: unchecked GPU return
- Location: `src/core/loader.cpp:698`-706

```cpp
698:         auto take_slot = [&]() -> int {
699:             const int s = turn;
700:             turn ^= 1;
701:             if (pending[s]) {
702:                 (void) cudaEventSynchronize(devs[pending_dev[s]]->ev[s]);
703:                 pending[s] = false;
704:             }
705:             return s;
706:         };
```

- Impact: cudaEventSynchronize result is discarded and pending cleared; next read can overwrite staging while H2D copy still reads it.
- Fix: Propagate sync failure and do not reuse slot; also check event record that marks slot pending.
- Status 2026-12-29: fixed in PR #17 — a failed staging-event synchronize fails the run and the slot stays pending (never reused); a failed event record fails the run instead of marking the slot pending on a stale event. Falsifier `loader_staging_test` (cpu-labelled, injected event sync/record failures; no copy queued from the unguarded slot) passes in HIP CI (run 52496530111). AMD runtime-unproven: see docs/testing-amd.md.

## 6. [Critical] ExpertTier applies residency after failed land sync

- Severity: Critical
- Category: unchecked GPU return
- Location: `src/core/expert_tier.cpp:1137`-1152

```cpp
1137:         if (const cudaError_t ce = cudaEventSynchronize(events_[(size_t) p.event]); ce != cudaSuccess)
1138:             basalt::log::error(s_.area.c_str(), "tier land layer %d sync: %s", layer, cudaGetErrorString(ce));
1139:         apply(p);
1140:     }
1141:     pending_.resize(keep);
1142:     if (peer_moves_.empty()) return;
1143:     std::string err;
1144:     keep = 0;
1145:     for (size_t i = 0; i < peer_moves_.size(); ++i) {
1146:         const PeerMove m = peer_moves_[i];
1147:         if (m.layer != layer) {
1148:             peer_moves_[keep++] = m;
1149:             continue;
1150:         }
1151:         peer_for(m.layer)->read_until(m.in_mark, err);
1152:         apply(m);
```

- Impact: Sync/read_until failures are logged/ignored, then apply() marks expert resident even if copy failed or is incomplete.
- Fix: Apply only on success; on failure keep old residency, mark slot poisoned/empty, and surface error to caller.
- Status 2026-12-30: fixed in PR #19 — residency (and the RAM-place swap) is applied only when the land sync / peer read_until / land_all read_wait / peer_after wait succeeded; on failure the slot is poisoned (main-card slot stays busy with no owner and its event leaves the free pool, peer slot evicts both experts and is never a later move victim, spare place stays taken), the incoming expert keeps its RAM/file place, and the failure is sticky: lookup/attach surface it and no new claim/move is made. Falsifier cases in `land_failure_test` (injected land-event sync failure: expert not resident, RAM place kept, next lookup fails) failed on the unfixed code in HIP CI (run 52524014062) and pass with the fix (run 52527956476). AMD runtime-unproven: see docs/testing-amd.md.

## 7. [Critical] FileExpertSource close/open does not stop advise worker

- Severity: Critical
- Category: concurrency/lifetime
- Location: `src/core/expert_source.cpp:197`-200

```cpp
197: FileExpertSource::~FileExpertSource() { advise_worker_.reset(); close(); }
198: 
199: bool FileExpertSource::open(const FileRange& experts, int64_t n_layers, int64_t n_expert, std::string& err) {
200:     close();
```

- Impact: Destructor resets worker before close, but public close/open path does not; worker can race base_/offsets/view during teardown/reopen.
- Fix: Stop/join advise worker at start of close() and before any state reset in open().

- Unverified: Unverified: exact test — open source, queue advise_pairs, call close()/open() repeatedly under TSan/ASan and check no race/UAF.
- Status 2026-12-29: fixed in PR #17 — `close()` stops/joins the advise worker before any state it reads is reset, and `advise_cpu` recreates it after reopen (mutex-guarded creation/enqueue replacing the one-shot `call_once`, which could not restart). Host close/reopen cycles in `file_expert_landed_test` pass in HIP CI (run 52496530111). The race itself is TSan-unproven: exact command in docs/testing-amd.md.

## 8. [Critical] Complement marked ready before reads land; after-reads callback captures this

- Severity: Critical
- Category: lifetime/state
- Location: `src/core/expert_source.cpp:885`-906

```cpp
885:     complement_slice_at_.clear();
886:     complement_slice_dev_.clear();
887:     complement_bytes_ = bytes;
888:     complement_offsets_ = std::move(offsets);
889:     complement_pinned_ = false;
890:     complement_pin_limit_ = 0;
891:     complement_partial_ = false;
892:     complement_locked_ = 0;
893:     complement_lock_off_ = 0;
894:     complement_lent_slots_ = lend ? n_slots - keep_from : 0;
895:     spare_free_.clear();
896:     spare_cap_.clear();
897:     {
898:         uint64_t at = spare_at;
899:         for (const auto& [b, n] : spare_sizes)
900:             for (int64_t i = 0; i < n; ++i, at += stride(b)) spare_free_.emplace_back(at, b);
901:         if (!spare_sizes.empty())
902:             basalt::log::info("basalt", "FileExpertSource: %lld free places for the adaptive swaps (%zu blob sizes, %.0f MiB)",
903:                          (long long) spare_free_.size(), spare_sizes.size(), (double) (at - spare_at) / 1048576.0);
904:     }
905:     complement_ready_ = true;
906:     return true;
```

- Impact: blob() can expose uninitialized arena bytes; LoadPlan callback can UAF if source closes/dies or plan runs late.
- Fix: Set ready only in finish/pin step after reads; tie callback lifetime to source ownership or cancel on close.
- Status 2026-12-29: fixed in PR #17 — `complement_ready()` (laid out, landing addresses valid for queueing) split from `complement_landed()` (reads landed): `blob()`/`resident_blob()`/`copy_blob()` serve the file until landed, `landing_blob()` names the landing address for queued copies, swaps/homes/spares/top-up/unpin require landed, and the after-reads step holds a weak lifetime token plus a generation counter so it fails after close/destruction instead of dereferencing a dead source. The queued reads themselves still write the arena directly, so the plan must be run or discarded before `close()` (documented in the header). Host cases in `file_expert_landed_test` pass in HIP CI (run 52496530111). AMD runtime-unproven: see docs/testing-amd.md.

## 9. [Critical] Spare places can be landed/returned twice and alias experts

- Severity: Critical
- Category: aliasing/accounting
- Location: `src/core/expert_source.cpp:1368`-1410

```cpp
1368: bool FileExpertSource::spare_land(int64_t layer, int64_t out, uint64_t off) {
1369:     if (!complement_ready_ || layer < 0 || out < 0 || layer >= n_layers_ || out >= n_expert_) return false;
1370:     const size_t i = (size_t) layer * (size_t) n_expert_ + (size_t) out;
1371:     const uint64_t need = blob_bytes_at(layer, out);
1372:     if (auto it = spare_cap_.find(off); it != spare_cap_.end() && it->second < need) return false;
1373:     if (i >= complement_offsets_.size() || complement_offsets_[i] != kNoComplement ||
1374:         host_at(off, need) == nullptr) return false;
1375:     complement_offsets_[i] = off;
1376:     ++exchanges_;
1377:     return true;
1378: }
1379: 
1380: bool FileExpertSource::spare_release(int64_t layer, int64_t in) {
1381:     if (!complement_ready_ || layer < 0 || in < 0 || layer >= n_layers_ || in >= n_expert_) return false;
1382:     const size_t i = (size_t) layer * (size_t) n_expert_ + (size_t) in;
1383:     if (i >= complement_offsets_.size() || complement_offsets_[i] == kNoComplement) return false;
1384:     const uint64_t off = complement_offsets_[i];
1385:     uint64_t cap = blob_bytes_at(layer, in);
1386:     if (auto it = spare_cap_.find(off); it != spare_cap_.end()) {
1387:         cap = it->second;
... [quoted range continues] ...
1399: }
1400: 
1401: void FileExpertSource::spare_return(int64_t layer, uint64_t off) {
1402:     if (layer < 0 || layer >= n_layers_) return;
1403:     uint64_t cap = layer_blob_bytes_[(size_t) layer];
1404:     if (auto it = spare_cap_.find(off); it != spare_cap_.end()) {
1405:         cap = it->second;
1406:         spare_cap_.erase(it);
1407:     }
1408:     spare_free_.emplace_back(off, cap);
1409: }
1410: 
```

- Impact: spare_land accepts arbitrary offset and spare_return does not prove ownership; duplicate free places can make two experts share one RAM place.
- Fix: Track taken/landed/free state per offset; reject double land/return and offsets not issued by spare_take.
- Status 2026-12-29: fixed in PR #18 — a place is in exactly one state (free, taken via `spare_out_`, or landed in `complement_offsets_`) and only its owning transition moves it: `spare_land`/`spare_return` accept only a taken place, once; `spare_release`/`home_release` refuse a place another expert reads from or one already free/taken; `homes_reclaim` skips regions holding a taken place; close/plan/release clear the taken set. Falsifier cases in `file_expert_landed_test` (arbitrary land/return, double return, double land, return of a landed place, double release, re-take/re-land) failed on the unfixed code in HIP CI (run 52503330369: "spare_land accepted an offset spare_take never issued") and pass with the fix (run 52505619548). AMD runtime-unproven: see docs/testing-amd.md.

## 10. [High] Shared expert arena identity uses sampled non-cryptographic hash

- Status: closed (phase 5 group 1, 2027-01-02; see docs/review/HIGHS-LEDGER.md and FINDINGS.md 6c).

- Severity: High
- Category: integrity
- Location: `src/core/expert_source.cpp:1712`-1750

```cpp
1712: bool shared_arena_range_hash(const ExpertFiles& files, const basalt::kernels::cpu::ExpertLayout& lay, uint64_t& out,
1713:                              std::string& err) {
1714:     uint64_t h = 1469598103934665603ull;
1715:     hash_text(h, "basalt-shared-expert-arena-pack-v1");
1716:     hash_u64(h, (uint64_t) lay.n_layers);
1717:     hash_u64(h, (uint64_t) lay.n_expert);
1718:     hash_u64(h, lay.total);
1719:     hash_u64(h, lay.max_blob);
1720:     hash_u64(h, lay.native ? 1 : 0);
1721:     const std::pair<const char*, const FileRange*> small[] = {{"index", &files.index}, {"layout", &files.layout}};
1722:     for (const auto& [name, r] : small) {
1723:         hash_text(h, name);
1724:         std::vector<uint8_t> raw;
1725:         std::string e;
1726:         if (r->empty() || !read_range(*r, raw, e)) { hash_u64(h, 0); continue; }
1727:         hash_u64(h, 1);
1728:         h = fnv1a64(raw.data(), (uint64_t) raw.size(), h);
1729:     }
1730:     const uint64_t bytes = files.experts.size();
1731:     hash_text(h, "experts");
... [quoted range continues] ...
1739:         if (!read_range_at(files.experts, at, buf.data(), buf.size(), err)) {
1740:             err = "ArenaExpertSource: cannot sample the experts: " + err;
1741:             return false;
1742:         }
1743:         hash_u64(h, at);
1744:         h = fnv1a64(buf.data(), (uint64_t) buf.size(), h);
1745:     }
1746:     out = h == 0 ? 1 : h;
1747:     return true;
1748: }
1749: 
1750: }  // namespace
```

- Impact: Different expert bytes with same layout/size and same three 64 KiB samples collide by construction; shared arena can silently serve wrong experts.
- Fix: Hash all expert bytes with a strong hash or verify full contents before reuse; include file identity/version.

## 11. [High] Fake CUDART_VERSION disables batched copy and peer verification on HIP

- Severity: High
- Category: HIP divergence
- Location: `include/basalt/gpu/runtime.hpp:55`

```cpp
55: #define CUDART_VERSION 12000
```

- Impact: memcpy_batch_async always returns false on HIP; peer_copy_verified requires batch success, so peer path is always unverified/disabled.
- Fix: Gate on backend capability, not fake CUDART_VERSION; implement HIP batch or make verification accept single-copy-only with explicit note.

- Unverified: Unverified: exact test — HIP gfx1200/gfx1201 peer_copy_verified with known-good peer link; expect true only if both paths actually checked.

## 12. [High] cudaInitDevice shim does not select/create device context

- Severity: High
- Category: HIP divergence
- Location: `include/basalt/gpu/runtime.hpp:203`-208

```cpp
203: inline cudaError_t cudaInitDevice(int device, unsigned int /*deviceFlags*/ = 0, unsigned int /*flags*/ = 0) {
204:     int count = 0;
205:     const cudaError_t e = hipGetDeviceCount(&count);
206:     if (e != hipSuccess) return e;
207:     if (device < 0 || device >= count) return hipErrorInvalidDevice;
208:     return hipInit(0);
```

- Impact: Callers assuming per-device init/context can allocate/pin on wrong device.
- Fix: Call hipSetDevice(device) and create/retain context as CUDA semantics require, or rename/document weaker contract and audit callers.

- Unverified: Unverified: exact test — two HIP devices, cudaInitDevice(1), then cudaGetDevice and allocation device query.

## 13. [High] OnDevice silently proceeds on wrong device

- Severity: High
- Category: device abstraction
- Location: `include/basalt/core/on_device.hpp:1`-40

```cpp
1: #pragma once
2: // Multi-GPU: make `device` current for a scope and restore the caller's device after it.  An object that owns CUDA
3: // streams, graphs and buffers on one device (a verify stage, the drafter) wraps its public calls in this, so the
4: // caller's thread may be on any device.  A negative device, or the device already current, does nothing.
5: 
6: #include "basalt/gpu/runtime.hpp"
7: 
8: namespace basalt::core {
9: 
10: struct OnDevice {
11:     int previous = -1;
12:     explicit OnDevice(int device) {
13:         int cur = 0;
14:         if (device >= 0 && cudaGetDevice(&cur) == cudaSuccess && cur != device && cudaSetDevice(device) == cudaSuccess)
15:             previous = cur;
16:     }
17:     ~OnDevice() { if (previous >= 0) cudaSetDevice(previous); }
18:     OnDevice(const OnDevice&) = delete;
19:     OnDevice& operator=(const OnDevice&) = delete;
20: };
21: 
22: }  // namespace basalt::core
```

- Impact: Failed get/set device is ignored; copies/frees/kernels can target wrong GPU.
- Fix: Return/report failure or abort in debug; make RAII constructor fallible at call sites that allocate/free.

## 14. [High] VMM current_device defaults to 0 and unmap reports success after release failure

- Severity: High
- Category: HIP/VMM
- Location: `src/core/vmm.cpp:61`-70

```cpp
61: int current_device() {
62:     int dev = 0;
63:     (void) hipGetDevice(&dev);
64:     return dev;
65: }
66: 
67: hipMemAllocationProp device_prop(int dev) {
68:     hipMemAllocationProp prop{};
69:     prop.type = hipMemAllocationTypePinned;
70:     prop.location.type = hipMemLocationTypeDevice;
```

- Impact: Map/access can target device 0 after hipGetDevice failure; physical allocation can leak while caller believes freed.
- Fix: Propagate device query failure; return false if hipMemRelease fails and keep handle for retry/report.

## 15. [High] ElasticArray flat fallback removes grow/trim silently

- Severity: High
- Category: silent fallback
- Location: `src/core/elastic_array.cpp:1`-140

```cpp
1: // src/core/elastic_array.cpp - see elastic_array.hpp.
2: #include "basalt/core/elastic_array.hpp"
3: 
4: #include "basalt/core/device.hpp"
5: #include "basalt/core/on_device.hpp"
6: #include "basalt/core/vmm.hpp"
7: 
8: #include "basalt/gpu/runtime.hpp"
9: 
10: #include <algorithm>
11: #include <limits>
12: 
13: namespace basalt::core {
14: 
15: namespace {
16: // The new bytes are zero before any other stream can read them.
17: bool clear_extent(void* data, uint64_t bytes, bool& idle, cudaStream_t stream = nullptr) {
18:     const cudaError_t clear = cudaMemsetAsync(data, 0, bytes, stream);
19:     idle = cudaStreamSynchronize(stream) == cudaSuccess;
20:     return clear == cudaSuccess && idle;
... [quoted range continues] ...
129:     backed_ = want;
130:     return true;
131: }
132: 
133: void ElasticArray::trim(uint64_t bytes) {
134:     if (unusable_ || plain_ || !base_ || extents_.empty() || extents_.back().off < bytes) return;
135:     const OnDevice on_device(device_);
136:     if (cudaDeviceSynchronize() != cudaSuccess) {   // a reader may still use what would go
137:         unusable_ = true;
138:         return;
139:     }
140:     while (!extents_.empty() && extents_.back().off >= bytes) {
```

- Impact: If VMM unsupported/reservation fails, KV/expert elasticity becomes fixed allocation; ensure cannot grow and trim no-ops.
- Fix: Surface degraded mode in API/report and sizing; fail start when elasticity was required.

## 16. [High] Host alias re-registration leaks reservations and corrupts accounting

- Severity: High
- Category: allocator/accounting
- Location: `include/basalt/gpu/host_alias.hpp:1`-120

```cpp
1: // include/basalt/gpu/host_alias.hpp - HIP on Windows: keep the card's addresses of registered RAM out of host use.
2: //
3: // hipHostRegister enters the RAM under two addresses in HIP's lookup: the host's and the card's. On Windows the card's
4: // address is not reserved in this process, so a thread's stack or a heap block may later be laid on the very same
5: // number. HIP then takes a copy from (or to) that stack for one from the registered RAM: it does not wait, reports
6: // success, and moves the wrong bytes.
7: //
8: // Registering therefore reserves the card's range in the host's address space at once. What was already in use there
9: // is kept in a list, and copies from or to it go through a pinned buffer. BASALT_HIP_HOST_ALIAS=0 leaves both off.
10: #ifndef BASALT_GPU_HOST_ALIAS_HPP
11: #define BASALT_GPU_HOST_ALIAS_HPP
12: 
13: #include "basalt/platform/memory.hpp"
14: 
15: #if BASALT_PLATFORM_WINDOWS && defined(BASALT_BACKEND_HIP)
16: 
17: #include <hip/hip_runtime.h>
18: 
19: #include <atomic>
20: #include <cstdint>
... [quoted range continues] ...
109:         return s;
110:     }
111: 
112:     bool on() const { return on_; }
113: 
114: private:
115:     static constexpr uint64_t kPiece = 65536;   // Windows reserves in steps of 64 KiB
116:     struct Range {
117:         uint64_t lo = 0, hi = 0;
118:         std::vector<void*> held;
119:         std::vector<uint64_t> taken;
120:     };
```

- Impact: Re-registering same host pointer overwrites range, old reservations not released and taken_ not decremented.
- Fix: Unregister/release old range first or reject duplicate registration; overflow-check end addresses.

## 17. [High] ConversationCache pooled allocator can terminate/corrupt on allocation failure

- Severity: High
- Category: allocator/exception safety
- Location: `include/basalt/core/conversation_cache.hpp:1`-220

```cpp
1: // CPU-only ownership and matching policy for --serve's parked conversations.
2: // Token equality, image identity, and steering mode are all required for reuse.
3: #pragma once
4: 
5: #include "basalt/core/conversation_buffer.hpp"
6: 
7: #include <algorithm>
8: #include <atomic>
9: #include <memory>
10: #include <array>
11: #include <chrono>
12: #include <cstddef>
13: #include <cstdint>
14: #include <cstring>
15: #include <deque>
16: #include <functional>
17: #include <map>
18: #include <set>
19: #include <mutex>
20: #include <new>
... [quoted range continues] ...
209:         return p.locked_total;
210:     }
211:     template <class U>
212:     bool operator==(const PooledAlloc<U>&) const noexcept { return true; }
213:     template <class U>
214:     bool operator!=(const PooledAlloc<U>&) const noexcept { return false; }
215: 
216: private:
217:     struct Block {
218:         void* ptr;
219:         size_t bytes;
220:     };
```

- Impact: noexcept deallocate locks/allocates; allocate/reserve mutate pool before map/vector insertions that can throw.
- Fix: Make deallocate truly noexcept with preallocated nodes; stage mutations and roll back on throw.

## 18. [High] PooledKv arithmetic and partial backing can desynchronize state

- Severity: High
- Category: KV cache
- Location: `src/core/pooled_kv.cpp:1`-220

```cpp
1: // src/core/pooled_kv.cpp - a session's per-position caches backed from a model's KV pool (pooled_kv.hpp).
2: #include "basalt/core/pooled_kv.hpp"
3: #include "basalt/core/device_copy.hpp"
4: #include "basalt/core/vmm.hpp"
5: 
6: #include <algorithm>
7: #include <cstdint>
8: 
9: namespace basalt::core {
10: 
11: bool cells_copy(uint8_t* host, uint8_t* dev, size_t at, size_t n, size_t row, int64_t cs, bool to_host) {
12:     const auto one = [&](uint8_t* h, uint8_t* d, size_t k) {
13:         if (device_copy(to_host ? h : d, to_host ? d : h, k, to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice) == cudaSuccess)
14:             return true;
15:         (void) cudaGetLastError();
16:         return false;
17:     };
18:     if (cs == 0) return one(host, dev + at, n);
19:     const auto addr = [&](size_t x) { return dev + (x / row) * (size_t) cs + x % row; };
20:     if (at % row != 0) {   // the rest of a cell
... [quoted range continues] ...
199:     for (const auto& a : arrays_)
200:         if (a->out_of_memory()) return true;
201:     return false;
202: }
203: 
204: uint64_t PooledKv::position_bytes() const {
205:     uint64_t n = 0;
206:     for (uint64_t c : cell_) n += c;
207:     return n;
208: }
209: 
210: }  // namespace basalt::core
```

- Impact: row=0 division, negative cells cast huge, per_cell*cells overflow, parallel vectors can desync on throw, trim can understate backing.
- Fix: Validate dimensions with checked arithmetic; reserve parallel vectors before mutation; only advance backed_ on full success.

## 19. [High] Model file allows duplicate/overlapping sections; JSON numbers weakly validated

- Severity: High
- Category: parser/integrity
- Location: `src/core/model_file.cpp:1`-260

```cpp
1: // src/core/model_file.cpp - the .basalt reader, the byte ranges the loaders share, a small JSON parser and the
2: // hc8 table.  Host only.  See the header.
3: #include "basalt/core/model_file.hpp"
4: 
5: #include "basalt/artifact/gguf_reader.hpp"
6: #include "basalt/platform/file.hpp"
7: #include "basalt/platform/memory.hpp"
8: 
9: #include <algorithm>
10: #include <cerrno>
11: #include <cmath>
12: #include <cstdio>
13: #include <cstdlib>
14: #include <cstring>
15: #include <limits>
16: #include <string>
17: 
18: namespace basalt::core {
19: 
20: // ================================ byte ranges ================================
... [quoted range continues] ...
249:                 if (p < end && *p == '}') { ++p; return true; }
250:                 return fail("expected ',' or '}'");
251:             }
252:         }
253:         if (c == '[') {
254:             ++p;
255:             v.type = Json::Type::Array;
256:             ws();
257:             if (p < end && *p == ']') { ++p; return true; }
258:             for (;;) {
259:                 Json child;
260:                 if (!value(child, depth + 1)) return false;
```

- Impact: Crafted/corrupt pack can make first-match section win, overlap payloads, or produce UB via out-of-range numeric casts.
- Fix: Reject duplicate names/overlaps, validate section table fits header, strict JSON number grammar and range-checked casts.

## 20. [High] Weight index sizing and loading validate differently

- Status: closed (phase 5 group 1, 2027-01-02; see docs/review/HIGHS-LEDGER.md and FINDINGS.md 6c).

- Severity: High
- Category: weights
- Location: `src/core/weights.cpp:1`-220

```cpp
1: // src/core/weights.cpp - the dense-weight loader.  See the header for the engine-vs-pack distinction.
2: #include "basalt/core/weights.hpp"
3: #include "basalt/core/loader.hpp"
4: #include "basalt/core/load_progress.hpp"
5: 
6: #include "basalt/platform/file.hpp"
7: #include "basalt/platform/memory.hpp"
8: 
9: #include "basalt/gpu/runtime.hpp"
10: 
11: #include <algorithm>
12: #include <chrono>
13: #include <cinttypes>
14: #include <cstdio>
15: #include <cstdlib>
16: #include <cstring>
17: #include <limits>
18: 
19: namespace basalt::core {
20: namespace {
... [quoted range continues] ...
209:         IndexRow r;
210:         char name[256] = {0};
211:         int kind = 0;
212:         // The format is written when the model file is built and is space-separated with no quoting; a name with a
213:         // space in it would break the parse, which is why the parser REFUSES rather than taking what it got.
214:         const int n = std::sscanf(line,
215:                                   "%255s %d %d %" SCNu64 " %" SCNu64 " %" SCNu64 " %" SCNu64 " %" SCNd64 " %" SCNd64
216:                                   " %d %d %d %d %d %" SCNu64 " %" SCNu64 " %" SCNu64 " %d %d",
217:                                   name, &r.file, &kind, &r.src_off, &r.src_bytes, &r.dst_off, &r.dst_bytes,
218:                                   &r.ne0, &r.ne1, &r.code_bits, &r.code_bias, &r.group_elems, &r.codebook,
219:                                   &r.has_offset, &r.codes_bytes, &r.scales_bytes, &r.offset_bytes,
220:                                   &r.scales_fp16, &r.act_kind);
```

- Impact: pool_bytes skips malformed rows while load refuses; duplicate names/overlapping destinations/kind range are not consistently rejected.
- Fix: Share one strict index parser/validator for sizing and loading; reject duplicates/overlaps/invalid kind/align.

## 21. [High] POSIX DirectFile io_uring submit/wait/close not internally synchronized

- Severity: High
- Category: concurrency
- Location: `src/platform/direct_file_posix.cpp:495`-620

```cpp
495:                 id = (uint32_t) u.reqs.size();
496:                 u.reqs.emplace_back();
497:             }
498:             u.reqs[id] = Impl::Uring::Req{reqs[i].offset, reqs[i].buffer, reqs[i].length, 0, reqs[i].tag};
499:             u.overflow.push_back(id);
500:         }
501:         u.pump_overflow(impl_->fd);
502:         u.submit_pending();
503:         return accepted;
504:     }
505: #endif
506:     {
507:         std::lock_guard<std::mutex> lk(impl_->mu);
508:         for (size_t i = 0; i < accepted; ++i)
509:             impl_->queue.push_back(Pending{reqs[i].offset, reqs[i].buffer, reqs[i].length, reqs[i].tag});
510:     }
511:     if (accepted == 1) impl_->cv_work.notify_one();
512:     else impl_->cv_work.notify_all();
513:     return accepted;
514: }
... [quoted range continues] ...
609:         else impl_->cv_done.wait_for(lk, std::chrono::milliseconds(timeout_ms), ready);
610:     }
611:     int n = 0;
612:     while (n < max && !impl_->done.empty()) {
613:         out[n++] = impl_->done.front();
614:         impl_->done.pop_front();
615:     }
616:     return n;
617: }
618: 
619: }  // namespace basalt::platform
620: #endif  // !defined(_WIN32)
```

- Impact: Concurrent submit/wait/close races reqs/free_ids/overflow/ready and ring teardown; buffers can be reused while kernel writes.
- Fix: Add mutex/state machine around ring operations or document and enforce single submitter/waiter; close must quiesce first.

- Unverified: Unverified: exact test — concurrent submit_batch/wait/close stress under TSan with O_DIRECT file.

## 22. [High] Linux shared arena has no lock or ownership check

- Status: closed (phase 5 group 1, 2027-01-02; see docs/review/HIGHS-LEDGER.md and FINDINGS.md 6c).

- Severity: High
- Category: platform/memory
- Location: `src/platform/memory.cpp:1`-900

```cpp
1: // src/platform/memory.cpp - see include/basalt/platform/memory.hpp.
2: #include "basalt/platform/memory.hpp"
3: #include "basalt/platform/process.hpp"
4: #include "basalt/platform/working_set.hpp"
5: 
6: #include <algorithm>
7: #include <atomic>
8: #include <charconv>
9: #include <chrono>
10: #include <condition_variable>
11: #include <cstdio>
12: #include <cstdlib>
13: #include <filesystem>
14: #include <fstream>
15: #include <sstream>
16: #include <mutex>
17: #include <string>
18: #include <string_view>
19: #include <thread>
20: #include <vector>
... [quoted range continues] ...
889:     static const uintptr_t ps = [] {
890:         SYSTEM_INFO si{};
891:         GetSystemInfo(&si);
892:         return si.dwPageSize > 0 ? (uintptr_t) si.dwPageSize : (uintptr_t) 4096;
893:     }();
894:     return ps;
895: }
896: }  // namespace
897: 
898: bool read_ahead_enabled() { return true; }
899: 
900: void advise_willneed(const void* p, uint64_t bytes) {
```

- Impact: Existing file permissions/owner/symlink not checked; two processes can race create/truncate/map; writable MAP_SHARED lets any writer corrupt experts.
- Fix: Open with O_NOFOLLOW, verify owner/mode, take file lock, fsync file/dir, and verify full arena hash before use.

- Unverified: Unverified: exact test — two processes race first creation and a third mutates arena; expect one creator and detection/refusal.

## 23. [High] capture_output has no timeout/output cap and ignores exit status

- Severity: High
- Category: process
- Location: `src/platform/system.cpp:28`-150

```cpp
28: extern "C" { extern char** environ; }
29: #endif
30: 
31: namespace basalt::platform {
32: 
33: std::optional<std::string> capture_output(const std::vector<std::string>& argv, bool include_stderr) {
34:     if (argv.empty()) return std::nullopt;
35: #if defined(_WIN32)
36:     // Start the program directly with CreateProcessW rather than cmd.exe (_popen), so UTF-8 paths and shell
37:     // metacharacters (&, |, <, >, ^, %) pass literally without shell interpretation.
38:     std::string cmd;
39:     for (const std::string& a : argv) {
40:         if (!cmd.empty()) cmd += ' ';
41:         cmd += quote_arg(a);
42:     }
43:     const std::wstring wcmd = to_wide(cmd);
44:     std::vector<wchar_t> line(wcmd.begin(), wcmd.end());
45:     line.push_back(L'\0');
46: 
47:     SECURITY_ATTRIBUTES sa{};
... [quoted range continues] ...
139:             if (errno == EINTR) continue;
140:             break;
141:         }
142:         if (n == 0) break;
143:         out.append(buf, (size_t) n);
144:     }
145:     close(pfd[0]);
146:     int status = 0;
147:     while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
148:     return out;
149: #endif
150: }
```

- Impact: Child can hang caller forever or exhaust memory with unbounded output; failed command can look like empty success.
- Fix: Add timeout, byte cap, kill/reap on excess, and return status separately from output.

## 24. [High] Stop-child global is racy and signal handler copies Child

- Severity: High
- Category: concurrency/process
- Location: `src/platform/process.cpp:390`-430

```cpp
390: #if defined(_WIN32)
391:     if (c.handle != nullptr) CloseHandle((HANDLE) c.handle);
392: #endif
393:     c.handle = nullptr;
394:     c.id = -1;
395: }
396: 
397: [[noreturn]] void hard_exit(int code) noexcept {
398: #if defined(_WIN32)
399:     (void) TerminateProcess(GetCurrentProcess(), static_cast<UINT>(code));
400:     std::_Exit(code);
401: #else
402:     ::_exit(code);
403: #endif
404: }
405: 
406: namespace {
407: Child g_stop_child;   // the child a stop signal ends: the run's engine, while it is running
408: 
409: void on_stop_signal(int) noexcept {
... [quoted range continues] ...
419: void install_child_stop_signals() {
420:     (void) std::signal(SIGINT, on_stop_signal);
421:     (void) std::signal(SIGTERM, on_stop_signal);
422: }
423: 
424: void ignore_broken_pipe() {
425: #if !defined(_WIN32)
426:     (void) std::signal(SIGPIPE, SIG_IGN);
427: #endif
428: }
429: 
430: namespace {
```

- Impact: set/clear racing signal can terminate wrong/reused pid; only direct child is terminated, grandchildren can survive on POSIX.
- Fix: Use atomic pid/handle, process group/job consistently, and async-signal-safe state only.

## 25. [High] open_app searches PATH/prefer_dir and accepts traversal in file name

- Status: closed (phase 5 group 1, 2027-01-02; see docs/review/HIGHS-LEDGER.md and FINDINGS.md 6c).

- Severity: High
- Category: dynamic loading
- Location: `src/platform/dynlib.cpp:47`-110

```cpp
47: }
48: 
49: DynLib DynLib::open_app(const std::string& file) { return open_app(file, std::string()); }
50: 
51: DynLib DynLib::open_app(const std::string& file, const std::string& prefer_dir) {
52:     // Each candidate by full path: LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR resolves the library's own dependencies in its
53:     // folder, and a bare name would never search PATH with these flags, so PATH is walked here.
54:     auto is_absolute = [](const std::wstring& d) {
55:         return (d.size() >= 3 && d[1] == L':' && (d[2] == L'\\' || d[2] == L'/')) || d.rfind(L"\\\\", 0) == 0;
56:     };
57:     std::vector<std::wstring> dirs;
58:     if (!prefer_dir.empty()) {
59:         const std::wstring pd = to_wide(prefer_dir);
60:         if (is_absolute(pd)) dirs.push_back(pd);
61:     }
62:     const std::string self = module_path();
63:     const size_t cut = self.find_last_of("\\/");
64:     if (cut != std::string::npos) dirs.push_back(to_wide(self.substr(0, cut)));
65:     const DWORD n = GetEnvironmentVariableW(L"PATH", nullptr, 0);
66:     if (n > 0) {
... [quoted range continues] ...
99:     buf[n] = 0;
100:     return to_utf8(buf);
101: }
102: 
103: void* DynLib::address(const char* name) const {
104:     return h_ == nullptr ? nullptr : (void*) GetProcAddress((HMODULE) h_, name);
105: }
106: 
107: void DynLib::reset() {
108:     // The library stays loaded for the life of the process: the function pointers handed out stay valid, and the
109:     // management library keeps threads of its own that must not outlive their code.
110:     h_ = nullptr;
```

- Impact: A writable PATH/prefer dir or ../ name can load unintended library code.
- Fix: Restrict to basename, verify prefer_dir ownership, and prefer absolute trusted dirs; log loaded path.

## 26. [High] Windows overlapped fd registry has fd-reuse races

- Severity: High
- Category: platform/file
- Location: `src/platform/file.cpp:1`-260

```cpp
1: // src/platform/file.cpp - see include/basalt/platform/file.hpp.
2: //
3: // One implementation per platform behind one spelling per call. The Linux half is the plain POSIX call the engine
4: // made there before; the Windows half is the wide-call form of it, plus what reading a CRT descriptor needs there.
5: #include "basalt/platform/file.hpp"
6: 
7: #include <cerrno>
8: #include <chrono>
9: #include <cstdint>
10: #include <filesystem>
11: #include <string>
12: #include <system_error>
13: 
14: #if defined(_WIN32)
15: #include "basalt/platform/win.hpp"
16: #include <direct.h>   // _wchdir, _wfullpath
17: #include <fcntl.h>    // _O_RDONLY, _O_BINARY
18: #include <io.h>       // _wopen, _waccess, _close, _fileno, _get_osfhandle
19: #include <sys/stat.h>  // _S_IREAD, _S_IWRITE
20: #include <atomic>
... [quoted range continues] ...
249:     const HANDLE original = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
250:     return overlapped_descriptor(ReOpenFile(original, GENERIC_READ,
251:         FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED));
252: }
253: 
254: int open_unbuffered(const std::string& path) {
255:     return overlapped_descriptor(CreateFileW(to_wide_path(path).c_str(), GENERIC_READ,
256:         FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
257:         FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr));
258: }
259: 
260: int open_write_utf8(const std::string& path) {
```

- Impact: Bit cleared before close and set after open; reused fd can be misclassified overlapped/non-overlapped by another thread.
- Fix: Serialize registry transitions with fd lifetime or store per-handle state not keyed by reusable fd.

- Unverified: Unverified: exact test — Windows concurrent open/close/read stress with fd reuse.

## 27. [High] Page lock/unlock affects shared pages and process-global quota

- Status: closed (phase 5 group 1, 2027-01-02; see docs/review/HIGHS-LEDGER.md and FINDINGS.md 6c).

- Severity: High
- Category: memory locking
- Location: `src/platform/memory.cpp:1`-420

```cpp
1: // src/platform/memory.cpp - see include/basalt/platform/memory.hpp.
2: #include "basalt/platform/memory.hpp"
3: #include "basalt/platform/process.hpp"
4: #include "basalt/platform/working_set.hpp"
5: 
6: #include <algorithm>
7: #include <atomic>
8: #include <charconv>
9: #include <chrono>
10: #include <condition_variable>
11: #include <cstdio>
12: #include <cstdlib>
13: #include <filesystem>
14: #include <fstream>
15: #include <sstream>
16: #include <mutex>
17: #include <string>
18: #include <string_view>
19: #include <thread>
20: #include <vector>
... [quoted range continues] ...
409:     std::string v2_path, v1_path;   // the unified group; the v1 memory controller's group
410:     if (std::ifstream groups(self_cgroup); groups) {
411:         while (std::getline(groups, line)) {
412:             if (line.rfind("0::/", 0) == 0) {
413:                 v2 = true;
414:                 v2_path = line.substr(4);
415:                 continue;
416:             }
417:             // v1: "N:controller[,controller]:/path"
418:             const size_t c1 = line.find(':'), c2 = c1 == std::string::npos ? c1 : line.find(':', c1 + 1);
419:             if (c2 == std::string::npos) continue;
420:             std::istringstream ctl(line.substr(c1 + 1, c2 - c1 - 1));
```

- Impact: Unaligned ranges lock/unlock whole pages; unlocking can release pages/quota held by neighbouring allocations.
- Fix: Track page ownership/refcounts; align ranges internally and never unlock pages not solely owned.

## 28. [High] ExpertTier claim/issue/fetch copies and events unchecked

- Severity: High
- Category: unchecked GPU return
- Location: `src/core/expert_tier.cpp:1570`-1855

```cpp
1570:     busy_[(size_t) slot] = 1;
1571:     stamp_[(size_t) layer * n_expert_ + e] = tick_;
1572:     const uint64_t slot_stride = s_.layers[(size_t) layer].blob_bytes;
1573:     const uint64_t home_bytes = o >= 0 ? blob_bytes_at(layer, o) : slot_stride;
1574:     uint8_t* dst = const_cast<uint8_t*>(slot_ptr(slot));
1575:     int32_t place = -1;
1576:     const auto pieces = [&](uint8_t* to, const uint8_t* from, uint64_t len, cudaMemcpyKind kind) {
1577:         const uint64_t piece = whole ? len : core::policy::kPieceBytes;
1578:         for (uint64_t off = 0; off < len; off += piece)
1579:             cudaMemcpyAsync(to + off, from + off, std::min(piece, len - off), kind, stream);
1580:     };
1581:     if (home) {   // the home's bytes first: the stream keeps the order
1582:         place = spare_[(size_t) layer];
1583:         spare_[(size_t) layer] = -1;
1584:     }
1585:     const int ev = free_events_.back();
1586:     free_events_.pop_back();
1587:     ++promoted_;
1588:     ++claims_;
1589:     if (later) {
... [quoted range continues] ...
1844:     if (started > 0 || far_started > 0) {
1845:         fetch_main_ = started > 0;
1846:         fetch_peer_ = far_started > 0 ? pc : nullptr;
1847:         fetch_active_.store(true, std::memory_order_release);   // finish_cpu weighs the fetch event(s) against the CPU share
1848:     }
1849:     return started;
1850: }
1851: 
1852: void ExpertTier::await_fetch(cudaStream_t main) { cudaStreamWaitEvent(main, fetch_ev_, 0); }
1853: 
1854: void ExpertTier::release_fetch(cudaStream_t main) {
1855:     if (!fetch_scratch_used_ || fetch_scratch_banks_ <= 0) return;
```

- Impact: Memcpy/event/wait failures can leave slot busy, owner changed, or residency applied with stale bytes.
- Fix: Check every copy/record/wait and roll back pending/owner state on failure.

## 29. [High] PeerExperts fetch/slot copies and kernel launches unchecked

- Severity: High
- Category: unchecked GPU return
- Location: `src/core/peer_experts.cpp:290`-650

```cpp
290: }
291: 
292: void PeerExperts::exchange_slot(int32_t slot, uint8_t* out, const uint8_t* in, uint64_t bytes) {
293:     slot_out(slot, out, 0, bytes);
294:     slot_in(slot, in, 0, bytes);
295: }
296: 
297: void PeerExperts::slot_out(int32_t slot, uint8_t* out, uint64_t off, uint64_t n) {
298:     On on(device_);
299:     cudaMemcpyAsync(out + off, cache_.device_slot(slot) + off, n, cudaMemcpyDeviceToHost, refill_);
300: }
301: 
302: void PeerExperts::slot_in(int32_t slot, const uint8_t* in, uint64_t off, uint64_t n) {
303:     On on(device_);
304:     cudaMemcpyAsync(const_cast<uint8_t*>(cache_.device_slot(slot)) + off, in + off, n, cudaMemcpyHostToDevice, refill_);
305: }
306: 
307: int64_t PeerExperts::mark_in() {
308:     if (marks_.empty()) return -1;
309:     On on(device_);
... [quoted range continues] ...
639:         try {
640:             basalt::kernels::scatter_rows_f32(d_out_, out, dm->out_row, rows, n_embd_, s);
641:         } catch (const std::exception& e) { err = std::string("peer experts: scatter: ") + e.what(); return false; }
642:         launched_direct_ = true;
643:         return true;
644:     }
645:     return ck(cudaMemcpyAsync(h_out_, d_out_, (size_t) rows * n_embd_ * sizeof(float), cudaMemcpyDeviceToHost, s),
646:               "results", err);
647: }
648: 
649: bool PeerExperts::idle(std::string& err) {
650:     const auto t0 = std::chrono::steady_clock::now();
```

- Impact: Fetch can return scratch pointer after failed copy/record; launches can fail silently and finish reads stale rows.
- Fix: Check memcpy/event/launch status; return null/error and poison scratch on failure.

## 30. [High] Graph capture exception leaves stream capturing; shared done event races launches

- Severity: High
- Category: graph
- Location: `src/core/graph.cpp:1`-220

```cpp
1: // src/core/graph.cpp - the GraphRegistry implementation.
2: #include "basalt/core/graph.hpp"
3: #include "basalt/core/window_clock.hpp"
4: 
5: #include "basalt/platform/compiler.hpp"
6: 
7: #include <chrono>
8: #include <cstdio>
9: 
10: namespace basalt::core {
11: namespace {
12: 
13: /// Fills `err` from the CUDA runtime, naming the call that failed.  A bare "invalid argument" with no call
14: /// site is the least useful error this API can produce and the easiest to avoid.
15: bool fail(std::string& err, const char* what, cudaError_t e) {
16:     err = std::string(what) + ": " + cudaGetErrorString(e);
17:     return false;
18: }
19: 
20: }  // namespace
... [quoted range continues] ...
141:     if (!g) {
142:         char buf[128];
143:         std::snprintf(buf, sizeof buf, "launch: no graph recorded for %s n=%d", to_string(type), n_tokens);
144:         err = buf;
145:         return false;
146:     }
147:     if (!g->launch(stream_, err)) return false;
148:     if (!g->wait_ms(timeout_ms)) { err = "launch: timed out waiting for the graph to complete"; return false; }
149:     return true;
150: }
151: 
152: }  // namespace basalt::core
```

- Impact: Throwing capture body leaves stream in capture mode; concurrent launches share done_ event.
- Fix: End capture on exception; per-launch event or serialize launches; check destroy results.

## 31. [High] StagedCopy before init can loop forever or sync default stream

- Severity: High
- Category: staged copy
- Location: `src/core/staged_copy.cpp:1`-220

```cpp
1: // src/core/staged_copy.cpp - see include/basalt/core/staged_copy.hpp.
2: #include "basalt/core/staged_copy.hpp"
3: 
4: #include "basalt/core/host_plan.hpp"
5: #include "basalt/core/on_device.hpp"
6: 
7: #include <algorithm>
8: 
9: namespace basalt::core {
10: 
11: StagedCopy::~StagedCopy() { release(); }
12: 
13: void StagedCopy::release() {
14:     if (src_dev_ >= 0 && src_stream_ != nullptr) {
15:         const OnDevice on(src_dev_);
16:         (void) cudaStreamSynchronize(src_stream_);
17:     }
18:     if (dst_dev_ >= 0 && dst_stream_ != nullptr) {
19:         const OnDevice on(dst_dev_);
20:         (void) cudaStreamSynchronize(dst_stream_);
... [quoted range continues] ...
199: }
200: 
201: bool StagedCopy::wait(std::string& err) {
202:     const OnDevice on(dst_dev_);
203:     if (cudaStreamSynchronize(dst_stream_) != cudaSuccess) {
204:         err = std::string("a staged copy between two cards: ") + cudaGetErrorString(cudaGetLastError());
205:         return false;
206:     }
207:     return true;
208: }
209: 
210: }  // namespace basalt::core
```

- Impact: piece_=0 gives zero-length pieces; wait before init synchronizes null/default stream.
- Fix: Guard initialized state in copy/wait; fail fast.

## 32. [High] HeadDraws negative vocab/row/count can become huge sizes

- Status: closed (phase 5 group 1, 2027-01-02; see docs/review/HIGHS-LEDGER.md and FINDINGS.md 6c).

- Severity: High
- Category: bounds
- Location: `src/core/head_draws.cpp:1`-220

```cpp
1: // src/core/head_draws.cpp - a request's logit bias, the masked redraw of a row and the rows' log probabilities.
2: #include "basalt/core/head_draws.hpp"
3: 
4: #include "basalt/kernels/logprobs.hpp"
5: 
6: namespace basalt::core {
7: 
8: bool HeadDraws::device_bias(float*& dev, const float* host, cudaStream_t stream, std::string& err) {
9:     const size_t bytes = (size_t) n_vocab_ * sizeof(float);
10:     if (dev == nullptr) {
11:         dev = (float*) take_(bytes);
12:         if (dev == nullptr) {
13:             err = "out of device memory for a logit bias";
14:             return false;
15:         }
16:     }
17:     // on the sampling stream itself: a plain cudaMemcpy does not order against it, so a draw could read the previous bias
18:     if (cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
19:         err = "the logit bias upload failed";
20:         return false;
... [quoted range continues] ...
83:         for (int i = 0; i < n; ++i)
84:             kernels::row_logprobs(h.logits + (size_t) h.row_of[row0 + i] * (size_t) n_vocab_, 1, n_vocab_, d_picks + i, top,
85:                                   d_out + (size_t) i * kernels::kLogprobStride, d_scratch, h.stream);
86:     }
87:     if (cudaMemcpyAsync(out, d_out, (size_t) n * kernels::kLogprobStride * sizeof(float), cudaMemcpyDeviceToHost,
88:                         h.stream) != cudaSuccess ||
89:         cudaStreamSynchronize(h.stream) != cudaSuccess)
90:         return Logprobs::rows;
91:     return Logprobs::ok;
92: }
93: 
94: }  // namespace basalt::core
```

- Impact: Unchecked dimensions can drive OOB device/host accesses.
- Fix: Validate n_vocab,row,row0,n,top and buffer non-null before sizing/copying.

## 33. [Medium] Stream priority, cache hints, nanosleep and directed rounding are approximated

- Severity: Medium
- Category: HIP semantics
- Location: `include/basalt/gpu/runtime.hpp:319`-850

```cpp
319: inline cudaError_t cudaStreamCreateWithPriority(cudaStream_t* pStream, unsigned int flags, int priority) {
320:     // Avoid high-priority HSA queues (priority < 0) on HIP: on RDNA3 / ROCm 7.1,
321:     // creating a high-priority queue alongside normal compute queues leaves GFX
322:     // stuck at 100% utilization and max clock while idle.
323:     if (priority < 0) return hipStreamCreateWithFlags(pStream, flags);
324:     return hipStreamCreateWithPriority(pStream, flags, priority);
325: }
326: inline cudaError_t cudaStreamDestroy(cudaStream_t stream) {
327:     return hipStreamDestroy(stream);
328: }
329: inline cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
330:     return hipStreamSynchronize(stream);
331: }
332: inline cudaError_t cudaStreamQuery(cudaStream_t stream) {
333:     return hipStreamQuery(stream);
334: }
335: inline cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int flags = 0) {
336:     return hipStreamWaitEvent(stream, event, flags);
337: }
338: 
... [quoted range continues] ...
839: __device__ __forceinline__ double __dadd_ru(double a, double b) { return __dadd_rn(a, b); }
840: __device__ __forceinline__ double __dsqrt_ru(double a) { return __dsqrt_rn(a); }
841: __device__ __forceinline__ int __vadd4(int a, int b) {
842:     const unsigned int ua = static_cast<unsigned int>(a);
843:     const unsigned int ub = static_cast<unsigned int>(b);
844:     const unsigned int b0 = ((ua & 0xFFu) + (ub & 0xFFu)) & 0xFFu;
845:     const unsigned int b1 = (((ua >> 8) & 0xFFu) + ((ub >> 8) & 0xFFu)) & 0xFFu;
846:     const unsigned int b2 = (((ua >> 16) & 0xFFu) + ((ub >> 16) & 0xFFu)) & 0xFFu;
847:     const unsigned int b3 = (((ua >> 24) & 0xFFu) + ((ub >> 24) & 0xFFu)) & 0xFFu;
848:     return static_cast<int>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
849: }
850: __device__ __forceinline__ unsigned int __vabs4(unsigned int a) {
```

- Impact: Scheduling and numeric/cache semantics differ silently from CUDA; directed rounding becomes round-to-nearest.
- Fix: Document each divergence at call sites, implement where possible, and add numeric/device tests.

- Unverified: Unverified: exact test — gfx1200/gfx1201 kernels comparing __fmaf_ru/__fsub_rd/cache hints/nanosleep against CUDA semantics.

## 34. [Medium] Warp sync/reduce/shuffle masks are ignored or assume 32 lanes

- Severity: Medium
- Category: HIP semantics
- Location: `include/basalt/gpu/runtime.hpp:700`-994

```cpp
700: #pragma unroll
701:     for (int p = 0; p < 8; ++p) {
702:         bf[2 * p]     = __uint_as_float(b32[p] << 16);
703:         bf[2 * p + 1] = __uint_as_float(b32[p] & 0xffff0000u);
704:     }
705: #pragma unroll
706:     for (int i = 0; i < 8; ++i) {
707:         const int src = 2 * i + half;
708:         float acc = c[i];
709: #pragma unroll
710:         for (int p = 0; p < 8; ++p) {
711:             const uint32_t ap = __shfl(a32[p], src, 32);
712:             acc = fmaf(__uint_as_float(ap << 16), bf[2 * p], acc);
713:             acc = fmaf(__uint_as_float(ap & 0xffff0000u), bf[2 * p + 1], acc);
714:         }
715:         c[i] = acc;
716:     }
717:     return c;
718: }
719: 
... [quoted range continues] ...
983: inline cublasStatus_t cublasLtDestroy(cublasLtHandle_t h)  { return hipblasLtDestroy(h); }
984: #define cublasLtMatmulDescCreate          hipblasLtMatmulDescCreate
985: #define cublasLtMatmulDescDestroy         hipblasLtMatmulDescDestroy
986: #define cublasLtMatmulDescSetAttribute    hipblasLtMatmulDescSetAttribute
987: #define cublasLtMatrixLayoutCreate        hipblasLtMatrixLayoutCreate
988: #define cublasLtMatrixLayoutDestroy       hipblasLtMatrixLayoutDestroy
989: #define cublasLtMatmulPreferenceCreate    hipblasLtMatmulPreferenceCreate
990: #define cublasLtMatmulPreferenceDestroy   hipblasLtMatmulPreferenceDestroy
991: #define cublasLtMatmulPreferenceSetAttribute hipblasLtMatmulPreferenceSetAttribute
992: #define cublasLtMatmulAlgoGetHeuristic    hipblasLtMatmulAlgoGetHeuristic
993: #define cublasLtMatmul                    hipblasLtMatmul
994: #endif  // BASALT_GPU_RUNTIME_BLAS_HPP
```

- Impact: Partial-mask or sub-32-width reductions can include wrong lanes.
- Fix: Implement mask/width correctly or static-assert full-warp callers.

- Unverified: Unverified: exact test — widths 2/4/8/16/32 and partial masks on gfx1200/gfx1201 vs reference.

## 35. [Medium] cuBLAS math mode setter returns success while ignoring mode

- Severity: Medium
- Category: HIP stub
- Location: `include/basalt/gpu/hip_shim/cublas_v2.h:18`

```cpp
18: inline cublasStatus_t cublasSetMathMode(cublasHandle_t, int) { return CUBLAS_STATUS_SUCCESS; }
```

- Impact: Caller believes TF32/tensor-op mode changed when it did not.
- Fix: Return not-supported or map mode to hipBLAS equivalent and report actual mode.

## 36. [Medium] Peer tile path disabled on HIP

- Severity: Medium
- Category: HIP divergence
- Location: `src/core/peer_experts.cpp:59`-75

```cpp
59: bool tile_layer(const basalt::kernels::NativeExpertLayout& L) {
60: #if defined(BASALT_BACKEND_HIP)
61:     (void) L;
62:     return false;
63: #else
64:     if (!basalt::kernels::moe::tile_layout_ok(L)) return false;
65:     int dev = 0, major = 0;
66:     return cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
67:            major >= 12;
68: #endif
69: }
70: 
71: /// A layer's experts for the plan block `dm` (device): the tile products on rows in `xh`, h in `scratch`, rows into `out`.
72: void tile_experts(const basalt::kernels::NativeExpertLayout& L, int n_expert, const Meta* dm, int pairs, const void* xh,
73:                   void* scratch, float* out, cudaStream_t s) {
74:     namespace moe = basalt::kernels::moe;
75:     const moe::TilePlan p{dm->ptr, dm->start, dm->count, dm->dst, dm->tok, pairs};
```

- Impact: tile_layer returns false on HIP, silently forcing q8_1 path and different performance/numerics.
- Fix: Enable HIP tile kernels if present or report degraded path in startup/report.

- Unverified: Unverified: exact test — HIP peer launch with tile-eligible layout; record selected kernel and row equality.

## 37. [Medium] HIP device acceptance broader than compiled targets

- Severity: Medium
- Category: device abstraction
- Location: `include/basalt/core/cuda_cc.hpp:1`-120

```cpp
1: // include/basalt/core/cuda_cc.hpp - the GPU target architecture this build's kernels are compiled for.
2: //
3: // On CUDA: 12.0 is a discrete Blackwell card; 12.1 is the integrated Blackwell GPU of a system-on-chip.
4: // On HIP: targets the RDNA architectures listed in BASALT_HIP_ARCHES (e.g. gfx1201;gfx1101).
5: #pragma once
6: 
7: #include <string>
8: 
9: #ifndef BASALT_CUDA_CC
10: #define BASALT_CUDA_CC 120
11: #endif
12: 
13: #ifndef BASALT_HIP_ARCHES_STR
14: #define BASALT_HIP_ARCHES_STR "gfx1201;gfx1101"
15: #endif
16: 
17: namespace basalt::core {
18: 
19: inline constexpr int kCudaCC = BASALT_CUDA_CC;          ///< 120 or 121 on CUDA
20: inline constexpr int kCudaCCMajor = kCudaCC / 10;
... [quoted range continues] ...
30: inline std::string cuda_cc_dotted() { return std::string("AMD RDNA (") + BASALT_HIP_ARCHES_STR + ")"; }
31: #else
32: /// Whether a card of compute capability major.minor runs this build's main kernels.
33: inline constexpr bool cuda_cc_is_ours(int major, int minor) { return major == kCudaCCMajor && minor == kCudaCCMinor; }
34: 
35: /// "sm_120" / "sm_121", for messages.
36: inline std::string cuda_cc_name() { return "sm_" + std::to_string(kCudaCC); }
37: /// "12.0" / "12.1", for messages.
38: inline std::string cuda_cc_dotted() { return std::to_string(kCudaCCMajor) + "." + std::to_string(kCudaCCMinor); }
39: #endif
40: 
41: }  // namespace basalt::core
```

- Impact: Binary built for gfx1201/gfx1101 may accept another RDNA card and fail later at launch.
- Fix: Accept only archs compiled into binary; distinguish gfx1200 vs gfx1201 in messages.

## 38. [Medium] Allocator granule model is CUDA-specific

- Severity: Medium
- Category: sizing
- Location: `include/basalt/core/alloc_granule.hpp:11`-14

```cpp
11: constexpr uint64_t cuda_malloc_bytes(uint64_t bytes) {
12:     constexpr uint64_t kPage = 2ull << 20, kSmall = 512;
13:     return bytes > (1ull << 20) ? (bytes + kPage - 1) / kPage * kPage : (bytes + kSmall - 1) / kSmall * kSmall;
14: }
```

- Impact: Dry-run VRAM sums on gfx1200 can under/over-count.
- Fix: Parameterize allocator rounding by backend/device and overflow-check.

- Unverified: Unverified: exact test — HIP allocation size sweep vs hipMemGetInfo deltas on gfx1200.

## 39. [Medium] Conversation store hashes are non-cryptographic and file identity is sampled

- Severity: Medium
- Category: integrity
- Location: `src/core/conversation_store.cpp:1`-420

```cpp
1: // src/core/conversation_store.cpp - see include/basalt/core/conversation_store.hpp.
2: //
3: // Three kinds of file share one container (little-endian, every offset a multiple of 4096):
4: //   header (4096 B)       magic, version, file kind, identity, keys, geometry, counts, table and hash-table places
5: //   section table         one Section per payload part: kind, owner (a checkpoint, the live state, a K/V layer),
6: //                         offset, bytes, its first block hash, kind fields (a K/V layer's format and extents in its
7: //                         head section's meta[0..6]; meta[7] one past the first cell a draft layer's pages hold as
8: //                         written, 0 when not known, which is what a writer that leaves meta[7] zero records)
9: //   block hashes          one per 1 MiB block of every section, in section order
10: //   payload               each section at its own aligned offset, zero padded to 4096
11: // A conversation file `<identity>-<key>.bcs` holds the live tokens, pictures and state, the checkpoint lengths with
12: // their state files' keys, the K/V layers' shapes, the K/V past its last whole block and the keys of the blocks below.
13: // A block file `<identity>-b<key>.bcs` holds kBlockCells cells of every K/V layer, a state file `<identity>-s<key>.bcs`
14: // one checkpoint's state.  Both are keyed by the token prefix they belong to and by their bytes, so a conversation
15: // written again a few turns on, or another one that starts the same way with the same bytes, refers to the files that
16: // are there and writes only the new ones.  Block and state files nobody refers to are removed between writes.
17: // A conversation stores the state of its root checkpoint (the end of the system prompt) and of its last kTurnStates
18: // turn ends; the checkpoints a stride inside a long prompt and older turn ends are not written.
19: #include "basalt/core/conversation_store.hpp"
20: 
... [quoted range continues] ...
409: }
410: 
411: // ------------------------------------------------------------------------------------------------ index entries
412: 
413: struct ConversationStore::Job {
414:     SavedConversation image;                  ///< what put() queued (empty for a write())
415:     std::string name;
416:     uint64_t key = 0, bytes = 0;
417:     std::vector<std::string> held;            ///< part files it refers to, counted while it is written
418:     std::vector<uint64_t> blocks, check_keys;
419: };
420: 
```

- Impact: Crafted cache can forge hashes/identity and impersonate conversation/KV/state if cache dir is writable.
- Fix: Use keyed MAC or strong hash over full contents; verify filename/header identity binding.

## 40. [Medium] Conversation store GC can delete parts used by another process

- Severity: Medium
- Category: filesystem/concurrency
- Location: `src/core/conversation_store.cpp:900`-1500

```cpp
900:     std::vector<Section> tab;
901:     std::vector<uint64_t> hashes;
902: };
903: 
904: using KvSizes = std::vector<std::array<uint64_t, 5>>;
905: 
906: uint64_t kv_size(const KvSizes& sizes, size_t layer, int part) {
907:     return layer < sizes.size() && part >= 0 && part < 5 ? sizes[layer][(size_t) part] : 0;
908: }
909: 
910: }  // namespace
911: 
912: // The K/V of a read left in its files: they stay open, and the parts point into their tables, until it is read.
913: class ConversationStore::KvFileRead final : public ConversationKvRead {
914: public:
915:     KvFileRead(ConversationStore& store, std::string name, uint64_t entry_id, std::vector<Opened>&& opened,
916:                std::vector<Part>&& parts, KvSizes&& sizes)
917:         : store_(store), name_(std::move(name)), entry_id_(entry_id), opened_(std::move(opened)),
918:           parts_(std::move(parts)), sizes_(std::move(sizes)) {
919:         std::lock_guard<std::mutex> lk(store_.mu_);
... [quoted range continues] ...
1489:         const bool same = old.mine && old.key == e.key;
1490:         const bool superseded = old.mine && old.cvec == e.cvec && deepest > 0 && held(old.ids, deepest) &&
1491:                                 imgs_below(old.imgs, deepest) == imgs_below(e.imgs, deepest);
1492:         if (same || superseded) out.push_back(&old);
1493:     }
1494:     return out;
1495: }
1496: 
1497: // Indexes `e`.  With room for one more entry reserved, nothing here allocates.
1498: ConversationStore::Entry& ConversationStore::place_locked(std::unique_ptr<Entry> e) {
1499:     ++revision_;
1500:     e->used = ++clock_;
```

- Impact: Age-0 orphan removal and drop paths assume single store/process ownership of directory.
- Fix: Add directory lock/lease or age grace and refcount checks across processes.

- Unverified: Unverified: exact test — two stores share directory, one loads while other GCs/drops.

## 41. [Medium] Trace JSON does not escape reason/site and tmp name is predictable

- Severity: Medium
- Category: trace
- Location: `src/core/trace_recorder.cpp:41`-95

```cpp
41: 
42: }  // namespace
43: 
44: std::string chrome_json(const Event* ev, size_t n, int pid, const char* reason, double window_s, uint64_t dropped) {
45:     std::vector<size_t> order(n);
46:     for (size_t i = 0; i < n; ++i) order[i] = i;
47:     std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return ev[a].t0_ns < ev[b].t0_ns; });
48:     bool lane_used[kLanes] = {};
49:     for (size_t i = 0; i < n; ++i)
50:         if (ev[i].lane < kLanes) lane_used[ev[i].lane] = true;
51:     // every piece is appended: a name of any length goes in whole, nothing is ever cut to a fixed buffer
52:     const std::string pid_s = std::to_string(pid);
53:     std::string out = "{\"traceEvents\":[{\"name\":\"process_name\",\"ph\":\"M\",\"pid\":" + pid_s +
54:                       ",\"tid\":0,\"args\":{\"name\":\"basalt\"}}";
55:     for (int lane = 0; lane < kLanes; ++lane) {
56:         if (!lane_used[lane]) continue;
57:         const std::string tname = lane == 0 ? "command" : "lane " + std::to_string(lane);
58:         out += ",{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":" + pid_s + ",\"tid\":" + std::to_string(lane) +
59:                ",\"args\":{\"name\":\"" + tname + "\"}}";
60:     }
... [quoted range continues] ...
84:     out += "],\"otherData\":{\"reason\":\"";
85:     out += reason != nullptr ? reason : "";
86:     out += "\",\"window_s\":";
87:     out += w;
88:     out += ",\"dropped\":";
89:     out += std::to_string(dropped);
90:     out += ",\"events\":";
91:     out += std::to_string(n);
92:     out += "}}";
93:     return out;
94: }
95: 
```

- Impact: Invalid JSON or symlink/tmp collision in dump directory.
- Fix: JSON-escape strings; create tmp with O_EXCL/random suffix and fsync dir if durability matters.

## 42. [Medium] Linux pin_thread_to_cpus uses CPU_SET without bounds

- Severity: Medium
- Category: CPU topology
- Location: `src/platform/cpu.cpp:560`-575

```cpp
560:     CPU_ZERO(&set);
561:     for (int c : cpus) CPU_SET(c, &set);
562:     return pthread_setaffinity_np(th.native_handle(), sizeof set, &set) == 0;
563: }
564: 
565: bool lower_thread_priority() {
566:     errno = 0;
567:     return nice(10) != -1 || errno == 0;
568: }
569: 
570: int current_cpu() { return sched_getcpu(); }
571: 
572: #endif
573: 
574: #if defined(__aarch64__) || defined(_M_ARM64)
575: #if defined(_WIN32)
```

- Impact: Negative or >=CPU_SETSIZE cpu is UB.
- Fix: Validate cpu range or use CPU_SET_S with sized set.

## 43. [Medium] Windows DirectFile drain can return with inflight IO

- Severity: Medium
- Category: direct file
- Location: `src/platform/direct_file.cpp:150`-190

```cpp
150:         }
151:     }
152: 
153:     void drain() {
154:         if (file != INVALID_HANDLE_VALUE) CancelIoEx(file, nullptr);
155:         if (port == nullptr) return;
156:         for (;;) {
157:             {
158:                 std::lock_guard<std::mutex> lk(mu);
159:                 if (inflight == 0) return;
160:             }
161:             DWORD bytes = 0;
162:             ULONG_PTR key = 0;
163:             OVERLAPPED* ov = nullptr;
164:             const BOOL ok = GetQueuedCompletionStatus(port, &bytes, &key, &ov, INFINITE);
165:             if (ov == nullptr) {
166:                 if (!ok) return;
167:                 continue;
168:             }
169:             std::lock_guard<std::mutex> lk(mu);
... [quoted range continues] ...
179:             if (stop && queue.empty()) return;
180:             const Pending p = queue.front();
181:             queue.pop_front();
182:             lk.unlock();
183:             issue(p);
184:             lk.lock();
185:         }
186:     }
187: 
188:     void stop_pool() {
189:         {
190:             std::lock_guard<std::mutex> lk(mu);
```

- Impact: If port null or GetQueuedCompletionStatus fails, Req objects can be reused/destroyed while IO outstanding.
- Fix: Treat drain failure as fatal/quarantine; do not reuse Req until completion or cancellation proven.

- Unverified: Unverified: exact test — Windows close during pending overlapped reads with fault injection.

## 44. [Medium] Windows MappedFile maps whole file and prefetch/release no-op

- Severity: Medium
- Category: mapped file
- Location: `src/platform/mapped_file.cpp:20`-75

```cpp
20:     auto fail = [&](const std::string& why) -> std::optional<MappedFile> {
21:         if (err) *err = why + " " + path;
22:         return std::nullopt;
23:     };
24:     // The section is taken on a file handle, so this open is the wide Win32 one: the file seam has no mapping call.
25:     HANDLE h = CreateFileW(to_wide_path(path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE |
26:                            FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
27:     if (h == INVALID_HANDLE_VALUE) return fail("cannot open");
28:     LARGE_INTEGER li{};
29:     if (!GetFileSizeEx(h, &li)) {
30:         CloseHandle(h);
31:         return fail("cannot stat");
32:     }
33:     const uint64_t fsize = (uint64_t) li.QuadPart;
34:     if (opt.offset > fsize || (opt.bytes != 0 && opt.bytes > fsize - opt.offset)) {
35:         CloseHandle(h);
36:         return fail("cannot map a range past the end of");
37:     }
38:     const uint64_t len = opt.bytes != 0 ? opt.bytes : fsize - opt.offset;
39:     if (len == 0) {
... [quoted range continues] ...
64: void MappedFile::reset() {
65:     if (region_ != nullptr) UnmapViewOfFile(region_);   // from its real start, which precedes data_ by the offset
66:     data_ = nullptr;
67:     size_ = file_size_ = region_bytes_ = 0;
68:     region_ = nullptr;
69: }
70: 
71: void MappedFile::prefetch(uint64_t, uint64_t) const {}   // no per-range read-ahead here; see platform::advise_willneed
72: 
73: uint64_t MappedFile::release(uint64_t, uint64_t) const { return 0; }   // nothing is dropped, so nothing is reported
74: 
75: LockResult lock_view(void* p, uint64_t bytes, const LockProgress& progress) {
```

- Impact: VA use and residency behaviour diverge from Linux; callers may assume release frees pages.
- Fix: Map requested window at allocation granularity; report unsupported prefetch/release explicitly.

## 45. [Medium] Tier policy helpers trust negative/overflow inputs

- Severity: Medium
- Category: scheduling policy
- Location: `include/basalt/core/tier_policy.hpp:18`-260

```cpp
18: 
19: /// One more CPU use of an expert: true, and the count starts over, when it reaches `threshold` (1: every use admits).
20: inline bool count_use(uint16_t& uses, int threshold = kPromoteUses) {
21:     if (++uses < threshold) return false;
22:     uses = 0;
23:     return true;
24: }
25: 
26: /// Whether the tokens from `token` to `token + n` cross a multiple of `period` (0: never).
27: inline bool crosses(uint64_t token, uint64_t n, uint64_t period) {
28:     return period > 0 && token / period != (token + n) / period;
29: }
30: 
31: /// Whether the tokens from `token` to `token + n` cross a kUseHalfLife boundary.
32: inline bool use_half_life(uint64_t token, uint64_t n) { return crosses(token, n, kUseHalfLife); }
33: 
34: /// The most lookups a tier that picks its main card victims by use counts for an expert: one that was hot long ago gives way
35: /// within a few halvings.
36: constexpr uint16_t kLookCap = 15;
37: 
... [quoted range continues] ...
249:         out[l] = std::clamp<int64_t>((int64_t) exact[l], lo, hi);
250:         have += out[l];
251:     }
252:     while (have != total) {
253:         const bool up = have < total;
254:         size_t pick = n;
255:         double gap = 0;
256:         for (size_t l = 0; l < n; ++l) {
257:             if (up ? out[l] >= hi : out[l] <= lo) continue;
258:             const double g = up ? exact[l] - (double) out[l] : (double) out[l] - exact[l];
259:             if (pick == n || g > gap) {
260:                 pick = l;
```

- Impact: Counts, homes, slots and pieces can wrap or go negative and mis-size tiers.
- Fix: Checked arithmetic and domain validation at policy boundaries.

## 46. [Medium] KV floor size/fit arithmetic can overflow or underflow

- Severity: Medium
- Category: KV floor
- Location: `include/basalt/core/kv_floor.hpp:38`-75

```cpp
38: /// The bytes of KV a floor holds: `bytes(p)` is what one conversation of p positions maps (its fixed regions included). full:
39: /// every one of `slots` conversations at the whole `context`; N tokens: whole conversations of `context` and the rest in one,
40: /// never more than full. (A floor larger than the conversations it spreads over is not larger than full.)
41: template <class F>
42: uint64_t kv_floor_size(int64_t floor, int slots, int64_t context, F bytes) {
43:     if (floor == 0 || slots < 1 || context < 1) return 0;
44:     if (floor == kKvFloorFull || floor >= (int64_t) slots * context) return (uint64_t) slots * bytes(context);
45:     const int64_t whole = floor / context, rest = floor % context;
46:     return (uint64_t) whole * bytes(context) + (rest > 0 ? bytes(rest) : 0);
47: }
48: 
49: /// The floor in words: "on", "full" or "300000 tokens".
50: inline std::string kv_floor_text(int64_t floor) {
51:     return floor == 0 ? "on" : floor == kKvFloorFull ? "full" : std::to_string((long long) floor) + " tokens";
52: }
53: 
54: /// What a floor holds on one card: `slots` conversations of at most `context` positions, `conv(p)` the pages one of p
55: /// positions maps there (its fixed regions included). `first`, when set, is the same for the first slot's conversation, where
56: /// that slot maps differently (a session whose state is not a range of the pool): the floor's first conversation is its.
57: struct KvFloorPlan {
... [quoted range continues] ...
64:         if (!first || b == 0) return b;
65:         const int64_t p = floor == kKvFloorFull || floor >= context ? context : floor;   // the first conversation's positions
66:         return b - conv(p) + first(p);
67:     }
68:     /// The largest floor in tokens (at most every slot at the whole context) whose bytes fit in `room`: the count a refusal
69:     /// names.
70:     int64_t fit(uint64_t room) const {
71:         int64_t lo = 0, hi = (int64_t) slots * context;
72:         while (lo < hi) {
73:             const int64_t mid = lo + (hi - lo + 1) / 2;
74:             if (bytes(mid) <= room) lo = mid;
75:             else hi = mid - 1;
```

- Impact: slots*context, page rounding and first-conversation adjustment can produce wrong floor/refusal.
- Fix: Use __int128/checked helpers and validate conv/first monotonicity.

## 47. [Medium] Draft cumulative helpers divide/index without guards

- Severity: Medium
- Category: scheduling
- Location: `include/basalt/core/draft_cum.hpp:1`-160

```cpp
1: // include/basalt/core/draft_cum.hpp - the cumulative draft-length rule.
2: //
3: // The MTP chain keeps draft j while the estimated chance that drafts 0..j are ALL accepted stays at or above the
4: // threshold: the product over i <= j of acc(p_i), where acc maps a draft probability to the acceptance rate the drafter's table
5: // (draft_cum_acc) gives that probability bin.  A middling first draft is cheap to verify and still often right, so it is proposed; a long
6: // run of merely high probabilities stops once the joint chance decays.  The host (the window size, the draft loop)
7: // and the device (the conditional draft graph) evaluate the same products in the same order, so they agree exactly.
8: // Only what is proposed changes: acceptance and outputs stay exact.
9: #pragma once
10: 
11: #include "basalt/core/diag.hpp"
12: 
13: #include <cmath>
14: 
15: #if defined(__CUDACC__) || defined(__HIPCC__)
16: #define DRAFT_CUM_HD __host__ __device__
17: #else
18: #define DRAFT_CUM_HD
19: #endif
20: 
... [quoted range continues] ...
149:             accepts[j] += j < accepted ? 1.0f : 0.0f;
150:         }
151:     }
152:     void observe_ms(int t, double round_ms) {
153:         if (t < 0 || t > kDraftRuleMax + 1 || !(round_ms > 0.0)) return;   // t 0: a round that made no drafts
154:         if (warm[t] < 2) { ++warm[t]; return; }   // a size's first rounds capture its graphs
155:         constexpr double kA = 0.1, kDecay = 0.995;
156:         for (int k = 0; k <= kDraftRuleMax + 1; ++k) n[k] *= kDecay;   // sizes not taken lately weigh less
157:         ms[t] = n[t] < 0.5 ? round_ms : (1.0 - kA) * ms[t] + kA * round_ms;
158:         n[t] += 1.0;
159:     }
160:     /// A weighted line through the sizes' measured times: the round time is close to linear in the rows, and a size
```

- Impact: hist 0/1, negative j, zero cost can NaN/OOB/divide by zero.
- Fix: Clamp/validate inputs and define zero-cost behaviour.

## 48. [Medium] Weight map can stall on zero-byte trailing part; tally note unchecked

- Severity: Medium
- Category: expert map
- Location: `include/basalt/core/expert_map.hpp:69`-110

```cpp
69:         }
70:         homes[(size_t) c] = expert_map_home(look, held);
71:         routed[(size_t) c] = (uint32_t) std::min<uint64_t>(sum, 0xffffffffu);
72:     }
73: }
74: 
75: /// A dense model's weights as the map: `bytes[i]` and `home[i]` are the weights of part i (a layer) in order, laid
76: /// end to end; cell c covers the bytes [c * B / cells, (c + 1) * B / cells) of B (cells as for pairs) and its home is where most of them live
77: /// (a tie goes to the slower tier). Every count is 0.
78: inline void weight_map_build(const std::vector<uint64_t>& bytes, const std::vector<uint8_t>& home,
79:                              std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
80:     uint64_t B = 0;
81:     for (const uint64_t b : bytes) B += b;
82:     const int cells = expert_map_cells((int64_t) B);
83:     homes.assign((size_t) cells, 0);
84:     routed.assign((size_t) cells, 0u);
85:     size_t part = 0;
86:     uint64_t part_end = bytes.empty() ? 0 : bytes[0];   // the end offset of `part`
87:     for (int c = 0; c < cells; ++c) {
88:         const uint64_t lo = (uint64_t) c * B / cells, hi = (uint64_t) (c + 1) * B / cells;   // 576 x the bytes fits 64 bits
... [quoted range continues] ...
99:         homes[(size_t) c] = (uint8_t) best;
100:     }
101: }
102: 
103: /// The lookups of every pair since the last take().
104: class ExpertMapTally {
105: public:
106:     /// Starts counting the pairs of n_layers * n_expert (again from zero).
107:     void open(int n_layers, int n_expert) {
108:         n_expert_ = n_expert;
109:         total_ = n_layers > 0 && n_expert > 0 ? (int64_t) n_layers * n_expert : 0;
110:         n_.assign((size_t) total_, 0);
```

- Impact: take=0 loop or OOB tally increment.
- Fix: Skip zero-byte parts and bounds-check note().

## 49. [Medium] FileReads reopen/start can overwrite live batch/thread

- Severity: Medium
- Category: file reads
- Location: `src/core/file_reads.cpp:37`-90

```cpp
37: bool FileReads::open(const std::string& path, int fd, std::string& err) {
38:     fd_ = fd;
39:     std::string why;
40:     if (direct_.open(path, why, kReaders, /*mapped_elsewhere=*/true)) {
41:         stage_ = (uint8_t*) platform::alloc_aligned(kStage * kDepth, kAlign);
42:         if (stage_ == nullptr) {
43:             err = "cannot allocate the file read buffers";
44:             return false;
45:         }
46:     } else {
47:         basalt::log::warn("basalt", "file experts read through the file cache: %s", why.c_str());
48:     }
49:     try {
50:         thread_ = std::thread([this] { run(); });
51:     } catch (const std::exception& e) {
52:         err = std::string("cannot start the file read thread: ") + e.what();
53:         return false;
54:     }
55:     return true;
56: }
... [quoted range continues] ...
79: 
80: void FileReads::run() {
81:     std::unique_lock<std::mutex> lk(mu_);
82:     for (;;) {
83:         cv_.wait(lk, [&] { return quit_ || ready_; });
84:         if (quit_) return;
85:         ready_ = false;
86:         lk.unlock();
87:         const bool ok = direct_.is_open() ? read_direct(batch_) : read_buffered(batch_);
88:         lk.lock();
89:         ok_ = ok;
90:         done_ = true;
```

- Impact: Assigning joinable thread terminates; start overwrites batch_ while worker reads it.
- Fix: Join/stop before reopen; reject start while busy; make started atomic or mutex-owned.

## 50. [Medium] host_alloc frees held block before allocation success

- Severity: Medium
- Category: host plan
- Location: `src/core/host_plan.cpp:18`-45

```cpp
18: bool host_plan(size_t bytes) {
19:     if (bytes == 0) return true;
20:     void* p = platform::alloc_aligned(bytes, 4096);
21:     if (p == nullptr) return false;
22:     std::memset(p, 0, bytes);
23:     const std::lock_guard<std::mutex> lk(g_mu);
24:     g_held.emplace_back(p, bytes);
25:     return true;
26: }
27: 
28: cudaError_t host_alloc(void** p, size_t bytes, unsigned flags) {
29:     {
30:         const std::lock_guard<std::mutex> lk(g_mu);
31:         size_t pick = g_held.size();
32:         for (size_t i = 0; i < g_held.size(); ++i) {
33:             const size_t b = g_held[i].second;
34:             if (pick == g_held.size()) { pick = i; continue; }
35:             const size_t c = g_held[pick].second;
36:             if ((b >= bytes && (c < bytes || b < c)) || (c < bytes && b > c)) pick = i;
37:         }
38:         if (pick < g_held.size()) {
39:             platform::free_aligned(g_held[pick].first);
40:             g_held.erase(g_held.begin() + (std::ptrdiff_t) pick);
41:         }
42:     }
43:     return cudaHostAlloc(p, bytes, flags);
44: }
45: 
```

- Impact: If cudaHostAlloc fails, planned RAM has already been released and sizing assumption broken.
- Fix: Allocate first or restore held block on failure; guard emplace throw.

## 51. [Medium] Trace rings can be replaced while producers push

- Severity: Medium
- Category: concurrency
- Location: `include/basalt/core/trace_ring.hpp:91`-110

```cpp
91:     return *table;
92: }
93: 
94: /// the lane's ring, or nullptr (no such lane, or the rings are not enabled)
95: inline Ring* lane_ring(int lane) {
96:     return (lane >= 0 && lane < kLanes) ? rings()[(size_t) lane].get() : nullptr;
97: }
98: 
99: /// allocates every lane's ring, then sets ring_on with release; once, at any time (the recorder may enable the
100: /// rings while the producers already run)
101: inline void enable_rings(size_t entries = kRingEntries) {
102:     for (int lane = 0; lane < kLanes; ++lane) rings()[lane] = std::make_unique<Ring>(entries);
103:     ring_on.store(true, std::memory_order_release);
104: }
105: 
106: /// clears ring_on and frees the rings; only after every producer AND the consumer are joined (see ring_on)
107: inline void disable_rings() {
108:     ring_on.store(false, std::memory_order_relaxed);
109:     for (auto& r : rings()) r.reset();
110: }
```

- Impact: enable_rings assigns new Ring objects without quiescing producers; push can race unique_ptr replacement.
- Fix: Enable once with call_once or quiesce producers; disable only after join as documented.

## 52. [Medium] RAM pin accounting/failure propagation gaps

- Severity: Medium
- Category: RAM pinning
- Location: `src/core/ram_load.cpp:1`-260

```cpp
1: // src/core/ram_load.cpp - the RAM tier's memory: allocation, pinning and registration.
2: #include "basalt/core/ram_load.hpp"
3: #include "basalt/core/gpu_mem_info.hpp"
4: #include "basalt/core/vmm.hpp"
5: #include "basalt/log.hpp"
6: #include "basalt/platform/file.hpp"
7: #include "basalt/platform/memory.hpp"
8: 
9: #include "basalt/gpu/runtime.hpp"
10: #if !defined(BASALT_BACKEND_HIP)
11: #include <cuda.h>
12: #endif
13: 
14: #include <algorithm>
15: #include <atomic>
16: #include <chrono>
17: #include <cstring>
18: #include <mutex>
19: #include <thread>
20: #include <utility>
... [quoted range continues] ...
249: #if defined(BASALT_BACKEND_HIP)
250:         if (current_device_integrated()) {
251:             p.lock_note = "none (unified memory, kept pageable)";
252:             return;
253:         }
254: #endif
255:         const platform::LockResult lr = platform::lock_resident((uint8_t*) base + from, lock_bytes - from);
256:         p.locked_bytes = lr.locked_bytes;
257:         p.lock_off = from;
258:         p.lock_note = lr.note;
259:     };
260:     if (register_bytes == 0) {
```

- Impact: Lock-rest underflow, ignored unregister/free failures and span mismatch can leak pins or misreport pinned bytes.
- Fix: Checked arithmetic and propagate/report every unregister/free failure.

## 53. [Medium] Device benchmark ignores copy/sync/free failures

- Severity: Medium
- Category: device probe
- Location: `src/core/device.cu:1`-260

```cpp
1: // src/core/device.cu - the CUDA side of the runtime core.
2: #include "basalt/core/gpu_mem_info.hpp"
3: #include "basalt/core/device.hpp"
4: #include "basalt/core/cuda_cc.hpp"
5: #include "basalt/core/on_device.hpp"
6: #include "basalt/platform/dynlib.hpp"
7: #include "basalt/platform/system.hpp"
8: 
9: #include "basalt/gpu/runtime.hpp"
10: 
11: #include <algorithm>
12: #include <atomic>
13: #include <cstdio>
14: #include <cstring>
15: #include <limits>
16: 
17: namespace basalt::core {
18: 
19: namespace {
20: 
... [quoted range continues] ...
249:     for (cudaEvent_t e : ev)
250:         if (e) cudaEventDestroy(e);
251:     if (st) cudaStreamDestroy(st);
252:     if (dev) cudaFree(dev);
253:     if (host) cudaFreeHost(host);
254:     cudaGetLastError();
255:     cudaSetDevice(prev);
256:     return best;
257: }
258: 
259: }  // namespace basalt::core
260: 
```

- Impact: Bandwidth/info can be reported from failed operations; current device may not be restored.
- Fix: Check all probe operations and restore device on every path.

## 54. [Medium] Cache budget/lock accounting can exceed or leak

- Severity: Medium
- Category: conversation cache
- Location: `include/basalt/core/conversation_cache.hpp:220`-520

```cpp
220:     };
221:     struct Pool {
222:         std::mutex mu;
223:         std::vector<Block> blocks;   // the free ones (reserved blocks and their pieces among them)
224:         std::map<void*, std::pair<const HostPin*, size_t>> locked;   // every page-locked block, in the pool or out
225:         size_t locked_total = 0;
226:         std::map<void*, size_t> reserved;   // the blocks reserved for checkpoints: always kept, never freed
227:         std::map<void*, size_t> out;        // pieces handed out, by their bytes, where those differ from what was asked
228:     };
229:     /// The entry of `m` (a block start -> its bytes) whose block holds `ptr`, else null.
230:     template <class V>
231:     static const std::pair<void* const, V>* in(const std::map<void*, V>& m, const void* ptr) {
232:         auto it = m.upper_bound(const_cast<void*>(ptr));
233:         if (it == m.begin()) return nullptr;
234:         --it;
235:         const size_t bytes = bytes_of(it->second);
236:         return static_cast<const uint8_t*>(ptr) < static_cast<const uint8_t*>(it->first) + bytes ? &*it : nullptr;
237:     }
238:     static size_t bytes_of(size_t b) { return b; }
239:     static size_t bytes_of(const std::pair<const HostPin*, size_t>& v) { return v.second; }
... [quoted range continues] ...
509:         if (index >= entries_.size()) return;
510:         entries_[index].hits += 1;
511:         entries_[index].last_hit = conversation_monotonic_ns();
512:     }
513: 
514:     /// A parked conversation is the engine's one large host region that nothing else pins: the expert arena and the
515:     /// checkpoint pool are page-locked, the parked K/V is not, so the OS writes it to swap and a restore pays for
516:     /// that back in major faults - a GiB a second of them on a box with a full RAM tier.  `rl` locks a parked
517:     /// image's K/V pages for as long as the image stays parked, and `cap` (or `cap_of`, read again for every park)
518:     /// is the most bytes held locked at once: the tier's own size is the ceiling, since `budget_` already promises
519:     /// no more can be parked, and what the machine has to spare can only lower it.  Without a hook nothing is
520:     /// locked, and a range the OS refuses stays ordinary memory, so a box that cannot afford the lock behaves as it
```

- Impact: make_room can return true while over budget; lock_image keyed only by start; refresh index unchecked.
- Fix: Return actual room result, key locks by range+owner, bounds-check indices.

## 55. [Medium] Arena close leaves pinned/dev-slice state stale

- Severity: Medium
- Category: expert source
- Location: `src/core/expert_source.cpp:1895`-1935

```cpp
1895: void ArenaExpertSource::close() {
1896:     map_.reset();
1897:     if (arena_ != nullptr) {
1898:         delete (PinnedArena*) arena_;
1899:         arena_ = nullptr;
1900:     }
1901:     base_ = nullptr;
1902:     blobs_ = 0;
1903:     n_expert_ = 0;
1904: }
1905: 
1906: void ArenaExpertSource::prefetch(int64_t layer, int64_t expert) {
1907:     if (!map_ || layer < 0 || expert < 0 || expert >= n_expert_) return;
1908:     const auto& lay = basalt::kernels::cpu::expert_layout();
1909:     map_.prefetch(lay.blob_offset(layer, expert), lay.blob_size(layer, expert));
1910: }
1911: 
1912: // Only the pages wholly inside the blob: a page shared with a neighbour the CPU may still read stays (see
1913: // MappedFile::release).
1914: uint64_t ArenaExpertSource::release(int64_t layer, int64_t expert) {
... [quoted range continues] ...
1924: }
1925: 
1926: const uint8_t* ArenaExpertSource::device_alias(int64_t layer, int64_t expert) const {
1927:     if (dev_slice_.empty() || !pinned(layer, expert)) return nullptr;
1928:     const auto& lay = basalt::kernels::cpu::expert_layout();
1929:     if (slice_bytes_ == 0) return dev_slice_[0] + lay.blob_offset(layer, expert);
1930:     // one registration slice per layer
1931:     if ((size_t) layer >= dev_slice_.size()) return nullptr;
1932:     return dev_slice_[(size_t) layer] + (lay.blob_offset(layer, expert) - lay.layer_offset(layer));
1933: }
1934: 
1935: const uint8_t* ArenaExpertSource::resident_blob(int64_t layer, int64_t expert) const {
```

- Impact: pinned() can report true while alias is null after partial open/close.
- Fix: Clear all derived state in close and on partial-open failure.

## 56. [Medium] Peer close/wake ordering and wake thread assignment hazards

- Severity: Medium
- Category: peer experts
- Location: `src/core/peer_experts.cpp:90`-140

```cpp
90: void PeerExperts::close() {
91:     if (wake_thread_.joinable()) wake_thread_.join();
92:     if (device_ < 0) return;
93:     {
94:         std::string e;
95:         raise(0, nullptr, nullptr, e);   // an armed share's wait ends
96:         On on(device_);
97:         if (stream_) cudaStreamSynchronize(stream_);
98:         if (refill_) cudaStreamSynchronize(refill_);
99:         cache_.close();
100:         if (d_x_) cudaFree(d_x_);
101:         if (d_out_) cudaFree(d_out_);
102:         if (d_meta_) cudaFree(d_meta_);
103:         if (d_q8_) cudaFree(d_q8_);
104:         if (d_scratch_) cudaFree(d_scratch_);
105:         if (h_x_) cudaFreeHost(h_x_);
106:         if (h_out_) cudaFreeHost(h_out_);
107:         if (h_meta_) cudaFreeHost(h_meta_);
108:         if (go_) cudaFreeHost(go_);
109:         if (refill_ev_) cudaEventDestroy(refill_ev_);
... [quoted range continues] ...
129:     marks_made_ = 0;
130:     d_x_ = d_out_ = h_x_ = h_out_ = nullptr;
131:     d_meta_ = h_meta_ = d_scratch_ = nullptr;
132:     d_q8_ = nullptr;
133:     stream_ = refill_ = nullptr;
134:     refill_ev_ = evict_ev_ = nullptr;
135:     fsrc_ = nullptr;
136:     rows_map_ = nullptr;
137:     meta_map_ = nullptr;
138:     x_host_ = nullptr;
139:     x_map_ = nullptr;
140:     go_ = go_map_ = nullptr;
```

- Impact: Join before raise can deadlock; assigning joinable wake_thread terminates; wake_failed bool races.
- Fix: Raise before join, join before reassign, make wake_failed atomic.

- Unverified: Unverified: exact test — armed peer close and repeated wake with ready callback under TSan.

## 57. [Medium] LoadPlan append/to_host trusts file index and ranges

- Severity: Medium
- Category: loader
- Location: `src/core/loader.cpp:1`-260

```cpp
1: // src/core/loader.cpp - see loader.hpp.
2: #include "basalt/core/loader.hpp"
3: 
4: #include "basalt/core/load_progress.hpp"
5: #include "basalt/kernels/f16_bits.hpp"
6: #include "basalt/log.hpp"
7: #include "basalt/platform/file.hpp"
8: #include "basalt/platform/memory.hpp"
9: 
10: #include "basalt/gpu/runtime.hpp"
11: 
12: #include <algorithm>
13: #include <atomic>
14: #include <cerrno>
15: #include <chrono>
16: #include <cmath>
17: #include <cstring>
18: #include <map>
19: #include <mutex>
20: #include <thread>
... [quoted range continues] ...
249:     std::vector<std::pair<std::string, uint64_t>> rest;   // host memory and the named parts, as the plan queues them
250:     for (const LoadItem& it : items_) {
251:         if (it.part == nullptr && it.dev != nullptr) {
252:             cards[it.device == main_card ? -1 : it.device] += it.count;
253:             continue;
254:         }
255:         if (it.part == nullptr && it.host == nullptr) continue;
256:         const std::string name = part_of(it);
257:         const auto at = std::find_if(rest.begin(), rest.end(), [&](const auto& r) { return r.first == name; });
258:         if (at == rest.end()) rest.emplace_back(name, it.count);
259:         else at->second += it.count;
260:     }
```

- Impact: Invalid file index or overflowing range can OOB/partially overlap destinations.
- Fix: Validate item file/range/destination on add/append/to_host.

## 58. [Medium] Global hc8/hc_fp8 tables return pointers without synchronization

- Severity: Medium
- Category: model file
- Location: `src/core/model_file.cpp:260`-520

```cpp
260:                 if (!value(child, depth + 1)) return false;
261:                 if (v.items.size() < Json::kJsonArrayKeep) v.items.push_back(std::move(child));
262:                 ++v.count;
263:                 ws();
264:                 if (p < end && *p == ',') { ++p; continue; }
265:                 if (p < end && *p == ']') { ++p; return true; }
266:                 return fail("expected ',' or ']'");
267:             }
268:         }
269:         if (c == '"') { v.type = Json::Type::String; return str(v.s); }
270:         if (end - p >= 4 && std::memcmp(p, "true", 4) == 0) { p += 4; v.type = Json::Type::Bool; v.b = true; return true; }
271:         if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) { p += 5; v.type = Json::Type::Bool; v.b = false; return true; }
272:         if (end - p >= 4 && std::memcmp(p, "null", 4) == 0) { p += 4; v.type = Json::Type::Null; return true; }
273:         if (c == '-' || (c >= '0' && c <= '9')) return number(v);
274:         return fail("unexpected character");
275:     }
276: };
277: 
278: }  // namespace
279: 
... [quoted range continues] ...
509:             return true;
510:         };
511:         uint64_t q_bytes = 0, s_elems = 0, s_bytes = 0;
512:         const bool ok_size = mul_u64(e.rows, e.cols, q_bytes) && mul_u64(e.rows, e.srow, s_elems) &&
513:                              mul_u64(s_elems, 2, s_bytes) &&
514:                              q_bytes <= std::numeric_limits<uint64_t>::max() - s_bytes;
515:         const uint64_t want = ok_size ? q_bytes + s_bytes : 0;
516:         if (!ok_size || e.bytes != want || e.offset > total || want > total - e.offset || e.cols % 32 != 0 ||
517:             e.srow < e.cols / 32) {
518:             err = "hc8: entry " + c.name + " is malformed";
519:             return false;
520:         }
```

- Impact: Concurrent replace/clear can dangle returned pointers.
- Fix: Immutable shared snapshot or mutex + lifetime token.

## 59. [Low] Meminfo fallback parser is dead code in available-memory path

- Severity: Low
- Category: conversation memory
- Location: `src/core/conversation_memory.cpp:30`-45

```cpp
30: }
31: 
32: std::optional<uint64_t> conversation_available_memory() {
33:     basalt::platform::HostMemory m;
34:     if (basalt::platform::host_available_memory(m)) return m.available;
35:     const std::string path = basalt::platform::meminfo_path();
36:     if (path.empty()) {
37:         // No memory accounting file here: take the platform probe's available-RAM reading, in bytes. It reports 0
38:         // when the query gives no reading, which stays unknown so admission fails closed.
39:         const uint64_t avail = basalt::platform::available_memory();
40:         if (avail == 0) return {};
41:         return avail;
42:     }
43:     return {};
44: }
45: 
```

- Impact: When host probe fails on Linux, admission fails closed even though parser exists.
- Fix: Open meminfo_path and parse it, or remove parser and document fail-closed.

## 60. [Low] ctz32(0) undefined

- Severity: Low
- Category: compiler
- Location: `include/basalt/platform/compiler.hpp:86`-95

```cpp
86: #if defined(_MSC_VER)
87:     unsigned long i = 0;
88:     _BitScanForward(&i, m);
89:     return (int) i;
90: #else
91:     return __builtin_ctz(m);
92: #endif
93: }
94: 
95: /// One iteration of a spin wait. x86: `pause`, which yields the pipeline to the core's SMT sibling and takes tens of
```

- Impact: Zero mask gives UB/unpredictable index.
- Fix: Document/assert nonzero or return 32 for zero.

## 61. [Low] WorkingSetLedger overflow and clamped release mask bugs

- Severity: Low
- Category: working set
- Location: `include/basalt/platform/working_set.hpp:24`-45

```cpp
24:     /// and costs no change at all. Each member returns true when the minimum to set (`minimum()`) changed.
25:     bool hold(uint64_t bytes) {
26:         held_ += bytes;
27:         if (base_ + held_ <= applied_) return false;
28:         applied_ = base_ + held_ + kSlack;
29:         return true;
30:     }
31:     /// `bytes` are no longer held; releasing more than is held releases what is.
32:     bool release(uint64_t bytes) {
33:         held_ -= (std::min)(bytes, held_);
34:         const uint64_t target = held_ == 0 ? base_ : base_ + held_ + kSlack;
35:         if (held_ != 0 && applied_ <= target + kSlack) return false;
36:         if (applied_ == target) return false;
37:         applied_ = target;
38:         return true;
39:     }
40:     /// The OS refused the minimum `minimum()` last returned: `previous` is what stays in force.
41:     void refused(uint64_t previous) { applied_ = previous; }
42: 
43:     uint64_t minimum() const { return applied_; }
44:     uint64_t held() const { return held_; }
45:     uint64_t base() const { return base_; }
```

- Impact: Double-release is hidden; huge holds wrap minimum.
- Fix: Checked addition and assert/report over-release.

## 62. [Low] Prompt split prints hi-1 for empty range

- Severity: Low
- Category: logging
- Location: `src/core/prompt_stage.cpp:9`-18

```cpp
9: 
10: void log_prompt_split(const char* area, const std::vector<PromptStage>& stages) {
11:     std::string t;
12:     for (const PromptStage& st : stages) {
13:         char b[128];
14:         std::snprintf(b, sizeof b, "%s%d-%d on CUDA%d (%.2f GiB %s)", t.empty() ? "" : ", ", st.lo, st.hi - 1, st.device,
15:                       (double) st.bytes / 1073741824.0, st.home == StageHome::Card ? "on the card" : "in page-locked RAM");
16:         t += b;
17:     }
18:     basalt::log::info(area, "prompt split: layers %s", t.c_str());
```

- Impact: Misleading layer range in logs.
- Fix: Handle empty range explicitly.

## 63. [Low] Shipped profile name joined without traversal check

- Severity: Low
- Category: profiles
- Location: `include/basalt/core/shipped_profiles.hpp:16`-28

```cpp
16: /// The error for the first of `names` (file names under `profile_dir`) that is missing or empty; empty when all are there.
17: inline std::string missing_shipped_profile(const std::string& profile_dir, const std::vector<std::string>& names) {
18:     for (const std::string& name : names) {
19:         const std::string path = profile_dir + "/" + name;
20:         uint64_t bytes = 0;
21:         if (!basalt::platform::file_size(path, bytes) || bytes == 0) {
22:             return "expert profile " + (profile_dir.empty() ? name : path) + " is missing: data/ must sit next to bin/ "
23:                    "(the engine reads data/profiles from the directory above its own executable), so run the binary "
24:                    "from its install folder, or pass --expert-profile";
25:         }
26:     }
27:     return {};
28: }
```

- Impact: Name with ../ can probe outside profile dir.
- Fix: Require basename/no separators.


## Coverage footer
- Reviewed: 1664/1664 inventory functions across 105 files; per-function inventory is in `engine-core.md`.
- Unread: no inventory functions unread. Zero-function declaration/context files are named in `engine-core.md` coverage footer and were not counted as reviewed.
- Static only: hardware-dependent HIP/gfx1200 items above are marked unverified with exact tests.

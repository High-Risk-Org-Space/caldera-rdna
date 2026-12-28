# Batch 7c — Native tests B: line-by-line review

Static review only; no test was built or run. Every inventoried function in scope was read
(assertions, skip paths, tolerances, registration in `CMakeLists.txt`).

**Coverage: 762/762 inventoried functions** — tests/core 293, tests/vision 136, tests/platform 88,
tests/cuda 69, tests/model 64, tests/diffusion 30, tests/audio 27, tests/ngram 27, tests/spec 14,
tests/prefill 8, tests/artifact 5, tests/common 1. Every function is named in the appendix
(trivial helpers grouped per file, tagged `[helper/ref]` where the body contains no assertion).

**The denominator understates the test surface** (finding F1): five registered test files contain
zero inventoried functions, so real entry points exceed 762. Those files were read too.

Overall judgement: this is a strong suite. Most GPU tests compare against double-precision or
bitwise references with anti-vacuity checks (sentinels, exact byte accounting, error-text matching,
fault injection). The defects are concentrated in four places: (1) skip/registration wiring, where
three tests report "skipped" in a way ctest counts as failure and two GPU tests have no skip path
at all; (2) HIP coverage, where whole test files are CUDA-backend-only while the engine claims an
AMD RDNA target; (3) a handful of literally cannot-fail or one-directional assertions; (4) audio /
diffusion end-to-end checks that assert shape/finite/bounded instead of values, so wrong-but-plausible
output passes. Malformed-input coverage is good where a parser is the subject (GGUF split, model
file, conversation validation, mrope) and thin where parsing is incidental (GGUF reader header,
WAV, profile text, adapter metadata).

---

## Findings

### F1 — High / inventory / `docs/codegraph/functions.jsonl` vs five files
Evidence: `tests/core/tier_policy_test.cpp` (687 lines, 205 `CHECK` lines, registered
`CMakeLists.txt:2509` `add_executable(tier_policy_test tests/core/tier_policy_test.cpp)`),
`tests/prefill/chunk_plan_test.cpp` (105 lines, registered `CMakeLists.txt:2614`),
`tests/prefill/peer_take_test.cpp` (registered `CMakeLists.txt:1094`),
`tests/prefill/share_rates_test.cpp` (registered `CMakeLists.txt:1099`), and
`tests/core/protocol_test.py` (the actual assertion half of `protocol_test`,
`CMakeLists.txt:1912-1914`) all have **zero** inventoried functions.
Impact: any coverage claim of the form "N/762" overstates completeness; ~950 lines of checks —
including the entire tier admission/placement policy — are invisible to codegraph-driven review,
dead-code analysis, and change-impact queries.
Fix: fix the extractor for these files (likely the `CHECK` macro / single-`main` shape), regenerate
the inventory, and add a CI check that every `tests/**` source registered in CMake has ≥1 inventoried
function.

### F2 — High / skip wiring / `CMakeLists.txt:1638-1644`, `tests/vision/cls_encoder_parity.cpp:424`
Evidence: `if (cudaFree(nullptr) != cudaSuccess) { std::printf("no CUDA device\n"); return 77; }`
(same at `pool_encoder_parity.cpp:565`, `hy4_encoder_parity.cpp:270`), but registration is only
`basalt_gpu_test(NAME cls_encoder_parity COMMAND cls_encoder_parity)` with no
`SKIP_RETURN_CODE 77`. The helpers at `CMakeLists.txt:101-111` set only a label:
`set_property(TEST ${_t_NAME} APPEND PROPERTY LABELS ${label})`.
Impact: on a GPU-less machine these three tests are reported as **failures**, not skips — the exact
outcome the 77 convention exists to avoid. Every other 77-returning scoped test (25 of 28) does set
the property, so this reads as omission, not policy.
Fix: add `set_tests_properties(... PROPERTIES SKIP_RETURN_CODE 77)` for the three, or better, make
`basalt_gpu_test` set it unconditionally so the next test cannot repeat this.

### F3 — High / HIP coverage / `CMakeLists.txt:1641-1644`, `CMakeLists.txt:3138`, `CMakeLists.txt:3156`
Evidence: `if(BASALT_BACKEND STREQUAL "CUDA")` gates `cls_encoder_parity` and
`pool_encoder_parity`; the same gate wraps `prefill_mmq_iq1s_test` and `prefill_width_test`
(inside `BASALT_MODEL_QWEN4EXP` + CUDA), and `if(BUILD_TESTING AND BASALT_BACKEND STREQUAL "CUDA")`
wraps `prefill_mmq_nvfp4_test`, `prefill_mmq_mxfp4_test`, `prefill_mmq_tiles_test`.
`conversation_validation_test` is likewise CUDA-only (`CMakeLists.txt:1418`), and its
transfer-fault-injection twin needs GNU `--wrap` (`CMakeLists.txt:1434-1436`), so neither runs on
HIP or Windows.
Impact: on the AMD RDNA/HIP build there is no MMQ tile/format parity test at all (only
`prefill_cpu_share_test` and `peer_share_parity` are HIP-marked), no cls/pool vision-encoder parity,
and no invalid-restore validation. Tile-selection and format bugs specific to RDNA wavefronts would
ship untested. Note many other `cuda*`-calling tests do run under HIP via the shim include dir, so
this is about these explicit gates, not API naming.
Fix: port or explicitly waive each gated file for HIP; at minimum register the MMQ tiles test under
HIP with the formats the HIP backend claims to support, returning 77 for unsupported tiles instead
of excluding the whole file.

### F4 — Medium / cannot-fail / `tests/vision/pool_encoder_parity.cpp:497`
Evidence: `if (got.size() != kv.second.size()) { verdict(kv.first + tag + " (size)", (double) got.size(), (double) kv.second.size()); continue; }`
with `void verdict(const std::string& what, double got, double gate, bool less = true)` at line 39.
Impact: an undersized tap passes the size verdict (`got <= gate`) and then `continue` skips the
value comparison — a truncated encoder output is reported as parity. The cls/hy4 siblings pin
equality with two verdicts; pool does not.
Fix: `verdict(..., got.size() == kv.second.size() ? 0 : 1, 0)` or pass `less=false` plus a second
check; simplest is an explicit equality check before the `continue`.

### F5 — Medium / no skip path / `tests/diffusion/zimage_test.cpp:206-212`, `CMakeLists.txt:964-970`
Evidence: `check(cudaMalloc(...) == cudaSuccess, "malloc d_cap");` then unconditionally
`check(pipe.generate_png(42, 8, 8, 8, d_cap, text_len, png, nullptr), ...)` and
`check(png[0] == 0x89 && png[1] == 'P' ...)` after only `check(png.size() > 24, "PNG non-empty")`.
Neither `zimage_test` nor `diffusion_kernels_test` has a device-count skip or `SKIP_RETURN_CODE`.
Impact: on a GPU-less or HIP-without-device host these hard-fail instead of skipping; worse, if
`cudaMalloc` fails, a null `d_cap` is still passed to `generate_png`, and if `png.size() <= 24` the
failed check is recorded but `png[0..3]` is still indexed — crash/UB masking the real failure.
Fix: device probe + `return 77` + `SKIP_RETURN_CODE 77`, and guard the signature check on size.

### F6 — Medium / assertions weaker than claim / `tests/diffusion/zimage_test.cpp:210-212`
Evidence: the whole GPU DiT+VAE end-to-end assertion is `generate_png` returns true, size > 24, PNG
signature. No pixel values, no determinism, no seed sensitivity.
Impact: a constant black image, a wrong VAE, or a seed-ignoring sampler all pass. This is the only
end-to-end diffusion generation test in scope.
Fix: decode the PNG (the kernels test already parses PNG chunks) and assert pixel statistics /
exact pixels for the tiny fixture, plus same-seed-equal and different-seed-different.

### F7 — Medium / assertions weaker than claim / `tests/audio/mel_test.cpp:23`
Evidence: `void test_mel_filterbank_shapes_and_slaney_norm()` asserts shape, finiteness,
non-negativity, and non-zero rows only; the sine-peak check computes the expected bin with the
production `hz_to_mel_slaney` (lines 73-74).
Impact: wrong Slaney normalization, wrong center frequencies, or a permuted filterbank all pass;
the peak test is partially self-referential. Same pattern in `tests/audio/qwen3_tts_test.cpp`
(upsample decode: success/shape/finite/bounded, no reference values) and the SNAC synthetic forward
(size/finite/energy > 0). Wrong-but-bounded audio passes everywhere in tests/audio except the
op-level naive references.
Fix: pin a few filterbank rows/peak values from an independent formula or committed fixture; add
reference PCM for one tiny decode in qwen3_tts and snac.

### F8 — Medium / cannot-fail / `tests/core/checkpoint_transfer_test.cpp:130`, `tests/platform/compiler_test.cpp:43,84`
Evidence: `check(loose.size() > CheckpointDeferral::kBounceBytes || true, "setup");`
`check(true, "cpu_relax returns");` `check(true, "cpu_has_avx512_bf16 answers");`
Impact: three checks that cannot fail inflate pass counts; the checkpoint one also means the
"oversize" setup precondition is never verified, so the following case may not test what its label
says. Related one-directional checks: mapped-file `release(...) <= total` (returning 0 always
passes), region zero-fill sampled every 4096 bytes under a label claiming the whole region,
`disk_free_bytes(dir) > 0`, system-test "usable answer" checks (`pid > 0`, rotational ∈ {-1,0,1}).
Fix: delete or make real; for the checkpoint setup, assert the size precondition and fail the case
if the fixture cannot create it.

### F9 — Medium / dead claim / `tests/spec/suffix_drafter_test.cpp:4,31,43`
Evidence: header advertises `suffix_drafter_test --simulate [--k K] FILE.ids ...`; `read_ids` and
`simulate` are defined but have no call sites; the registered suite runs only `unit_tests`.
Similarly `tests/spec/controller_test.cpp:59-70` prints the acceptance sweep
(`std::printf("  p=%.2f: %s k=%d, %.1f tok/s\n", ...)`) with no assertion on monotonicity or k.
Impact: the simulation path — the only place suffix drafting meets realistic token streams — is
never exercised by ctest, and the controller's acceptance response curve can regress silently.
Fix: wire `--simulate` into the suite with a committed `.ids` fixture, or delete the claim;
assert k is non-decreasing in p in the sweep.

### F10 — Medium / silent partial skip / `tests/core/file_expert_source_test.cpp:707,782` (and peers)
Evidence: GPU sections return early when no CUDA device while the test still passes; same shape in
`conversation_snapshot_test` (elastic backing), `mapped_file_large_test` (sparse >4 GiB),
`ffmpeg_load_test` / `video_test` (no FFmpeg → pass), `affinity` high-CPU path (needs
`--require-high-cpu`, which ctest does not pass), `file_expert_repin_test` (driver-dependent 77s
after partial checks).
Impact: a green run does not tell you which sections ran; on hosted CI (`ctest -L cpu`) several
"covered" behaviours have literally never executed. This is the suite's biggest honesty gap after F1.
Fix: count executed sections and print a `sections run: x/y` line; where a section is the point of
the test, return 77 instead of passing.

### F11 — Medium / malformed-input gaps / `tests/artifact/gguf_reader_test.cpp:135-138`
Evidence: metadata values are dereferenced without null checks (`g.get(...)->num()` style), and the
signed-metadata case is wrapped in `catch (...)`. Covered malformed cases are good (UINT64_MAX
string length, `1ull << 50` tensors, alignment UINT64_MAX / -32) but missing: bad magic,
unsupported version, truncated header/directory, tensor offset past EOF, duplicate metadata keys,
invalid metadata/tensor type, alignment 0 or non-power-of-two, string length merely past EOF.
Impact: a missing key crashes instead of failing cleanly; several reader refusals a hostile or
corrupt model file can trigger are untested. Similar incidental-parser gaps: WAV (stereo, truncated
data, wrong rate), adapter metadata (missing keys, wrong types, zero/negative dims), expert layout
text (duplicate/out-of-order layers, unknown type ids), profile text.
Fix: null-check before deref; add a table of one-field-corrupt GGUF variants reusing `write_gguf`.

### F12 — Low / flakiness & isolation / fixed temp paths, timing, whole-GPU hog
Evidence: fixed names under the temp dir (`gguf_reader_test.gguf`, `snac_test_codec.gguf`,
`basalt_process_crash_test.err` and variants) collide under parallel ctest;
`tests/model/batch_graph_memory_test.cu:79` `while (cudaMalloc(&p, chunk) == cudaSuccess) hog.push_back(p);`
allocates **all** device memory to force graph-capture failure, affecting co-resident processes;
ngram timing gates (delay ≥ 3000 µs, warm < 50 ms vs cold ≥ 100 ms, keep-alive counts in 300 ms
windows), free-VRAM deltas in expert-cache/kv-arena tests, and `exec_interrupt_test.py`'s
timeout-less `readline()` are load-sensitive.
Impact: intermittent red CI that trains people to ignore failures; the memory hog can OOM a
neighbouring test or a serving process on a shared dev GPU.
Fix: unique temp dirs (`mkdtemp`-style) everywhere; bound the hog or run it under a ctest
`RESOURCE_LOCK`; widen or make relative the timing gates; add a timeout to the readline.

### F13 — Low / weak spots worth one line each
- `tests/common/suite_main.hpp` (`run_suite`, the only common function): unknown `-` flags are
  ignored (a typo runs the whole suite and passes), filter is substring despite usage text, first
  failure aborts later entries, `argv[i][0]` assumes non-empty. No test of `run_suite` itself.
- `tests/model/adapter_builtin_test.cpp:183`: `if (m == nullptr) continue;` — a missing bare-route
  adapter silently skips its subcase; the DeepSeek block is similarly `if (ds)`-guarded.
- `tests/audio/kokoro_test.cpp`: config-default tests are tautological constant pins; tokenizer has
  no unknown-codepoint / invalid-UTF-8 case; style lookup checks mostly element 0.
- `tests/diffusion/flux_test.cpp`: timestep embedding checked only for size and unit norm — wrong
  frequencies pass. PNG base64 in diffusion kernels checked only non-empty and length % 4 == 0.
- `tests/vision/cpu_parity.cpp` (manual tool, built only via `tools/vision/CMakeLists.txt:111`):
  missing intermediate reference taps are silently skipped; post-embed gate is rel-L2 1.5e-1.
  `cuda_parity.cu` likewise manual-only, final-embedding gate 1e-1, no no-GPU skip. Neither is a
  ctest test — fine if intended, but they should not be counted as coverage.
- `tests/cuda/prefill_mmq_iq1s_test.cpp`: if MMQ lacks IQ1_S/IQ1_M/IQ2_XXS tiles the test returns 1,
  not 77 — on an arch without those tiles this is a hard failure. `prefill_mmq_mxfp4_test` conversely
  skips missing IQ2_XS/IQ2_S tiles and can pass on IQ2_XXS alone. Pick one policy.
- `tests/core/device_memory_test.cpp`: final check compares `devices_allocate({-1})` against
  `device_memory(-1)` — both can be wrong together; error text is expected to start with `"cuda"`,
  which the HIP shim must preserve or this false-fails on AMD.
- Monolithic functions (`run_conversation_cache_test` 1,233 lines, expert_tier `main` 819,
  conversation_store `main` 637, suffix `unit_tests` 379) with exit-on-first-failure `check` in
  several files mask later cases and make "function covered" a weak statement. Splitting is
  optional; accumulating instead of exiting is cheap.

---

## Per-area assessment

**tests/core (293).** The strongest area. Conversation store/cache/snapshot, loader, file-expert
source/homes/repin, host registration, kv arena, prompt-split state, region copy, trace
recorder/ring, window clock, model file, gguf split, nvfp4 format (exhaustive 256 scale bytes +
16 codes against bit-field formulas) all assert exact bytes/counts/error text, including overflow
wraparounds (`model_file_test` hc8 `rows*cols` wrap, JSON UINT64_MAX±1, INT64_MIN±1) and fault
injection (allocation failure, `--wrap` transfer failures). Weaknesses are F8/F10/F13 plus:
expert-cache segmented tests skip on a substring match of the VMM error string, which can mask a
different open failure containing that phrase; `loader_test` device sections silently absent
without a GPU while the test passes as a CPU test; logit-bias and kv-pool are small but exact.
`tier_policy_test` (un-inventoried, F1) is thorough: admission windows, ghost reset, unified-memory
carve minimality swept w=1..32.

**tests/vision (136).** Parity tests are genuinely strong: random-weight fixtures, per-stage
GPU-vs-CPU, bitwise patch rows/positions, double-precision references for resampling/rotation/merge,
NaN fails verdicts. Defects are F2/F3/F4 and the manual-tool looseness in F13. Preprocess-limit
(PNG pixel budget refused before decode, wrapping tensor offset, deeply nested arrays, zero
`image_std`) and mrope malformed cases (more images than embeddings, zero/negative grid) are good;
JPEG/WebP dimension guards and grid-product overflow are untested. GEMM CPU test is exemplary
(K=0, non-positive dims leave Y untouched, BF16 RNE patterns, thread/row-order bitwise invariance);
its bench mode returns 0 without checks. Video fixture pixel check is channel sums within 2% —
permuted pixels pass.

**tests/platform (88).** Direct-file async, mapped file, path-UTF8, process pipe, cpu topology,
memory pure-functions (cgroup/THP/ledger arithmetic) are extensive and exact. The weak tail is
`system_test`/`region_test`/`file_write_test` "usable answer" checks (F8) and conditional sections
that pass when the OS feature is absent (F10): memlock, hugepages collapse, guard reclaim
(`!measured || ...`), sparse large file. Compiler test mixes real f16/ctz exactness with
standard-library checks (`std::bit_cast`) and the two `check(true)` lines. Affinity test restores
state correctly but its high-CPU path needs a flag ctest never passes.

**tests/cuda (69).** MMQ parity is strong: double references, RMS/worst-row gates, bitwise
launch/width/row-order invariance, sentinel/no-write-beside-rows, zero-token exactness, misaligned
blobs. Gaps: F3 (HIP exclusion), inconsistent missing-tile policy (F13), no malformed routing
(out-of-range/duplicate expert ids), no NaN/Inf activations. `prefill_mmq_tiles_test --bench`
returns 0 unchecked — acceptable only because ctest does not pass `--bench`.

**tests/model (64).** Batch-check fault injection (overwritten hand-off, late commit) and
batch-window exactness are good; adapter registry geometry/pack metadata exact, with some malformed
metadata (layer kind ∉ {0,1}, router keeps > experts) but not missing-key/wrong-type/overflow.
Adapter-builtin silent-skip (F13), batch-graph-memory whole-GPU hog (F12), multi-GPU fake cards use
NVIDIA-style names in expected strings so AMD naming paths are untested, gpu-check trace has no
truncated/corrupt-trace case.

**tests/diffusion (30).** Kernel tests vs double references are strong (AdaLN, RoPE 2D/3D,
bidirectional attention at N=77, GroupNorm, im2col; scheduler monotonicity, Philox moments; PNG
chunk CRC/Adler/pixels). End-to-end is the weak end: F5/F6, flux embedding norm-only, base64
length-only. No zero-size/odd-shape/NaN kernel inputs, no scheduler steps 0/1.

**tests/audio (27).** Op-level naive references (SNAC snake/conv/conv-transpose, RVQ sum, iSTFT
reconstruction <1e-4, WAV roundtrips, Orpheus parser refusals) are solid. Everything end-to-end is
shape/finite/bounded (F7); config tests tautological; malformed WAV/tokenizer/style-table cases
mostly absent.

**tests/ngram (27).** Strong: byte-exact rows incl. out-of-range zero-fill, ticket exactly-once,
double-collect refused, wrap rejection, Q8/Q5_1/BF16 decode incl. Inf/NaN classes, mmap-vs-direct
bitwise, close-with-tickets-in-flight. Risks are timing gates (F12) and untested edges: truncated
table file, collect/issue after close, foreign ticket. Real-table mode needs external fixtures and
is not ctest coverage.

**tests/spec (14).** Draft-policy is the best small test in scope (randomized `may_verify`
soundness with anti-vacuity `stops > asked/10`, calibration, spill prior). Controller assertions are
meaningful but its sweep is print-only; suffix unit tests are extensive but the simulate path is
dead (F9). NaN/negative chances and costs, K=0, negative token ids untested — contract permitting.

**tests/prefill (8 inventoried + 3 un-inventoried).** Chunk-plan sweep (>100k cases, anti-vacuity
`old_off > 0`), peer-take and share-rates exactness are good and CPU-registered. Peer-share parity:
bitwise gather, every-row vs main-card MMQ at 1e-2, but the double reference is sampled
(`e += 5`, `i += 97`) despite a header implying full coverage; one geometry/top-k only; needs two
GPUs and correctly returns 77 with the property set.

**tests/artifact (5).** Good malformed core (F11 lists what's missing); duplicate-tensor error must
name tensor and file; fixed temp paths (F12).

**tests/common (1).** `run_suite` only; see F13. Its 77-on-all-skip contract is honoured by the
spec/load-progress/core-header suites only if their registrations set the property — worth one
grep in the F2 fix.

## HIP/CUDA coverage summary

Runs under HIP via shim/HIP-marked sources: most core GPU tests, diffusion kernels, peer-share,
cpu-share, batch-graph-memory. Explicitly CUDA-only: cls/pool vision parity, MMQ iq1s/width/nvfp4/
mxfp4/tiles, conversation validation + transfer fault injection. Model-flag-gated: hy4 parity
(`BASALT_MODEL_HY4FLASH`), iq1s/width (`BASALT_MODEL_QWEN4EXP`). Manual-only, never ctest:
vision cpu/cuda parity tools, gguf-split `real_model`, nvfp4 `real_pack`, ngram real-table,
suffix `--simulate`. Skip wiring is correct for 25 of 28 scoped 77-returners; the three vision
parity tests (F2) and the two diffusion GPU tests with no skip path (F5) are the exceptions.

## Appendix — every inventoried function by name (762)

Tag `[helper/ref]` = body contains no assertion call (fixture, reference implementation, verdict
plumbing, or bench); unmarked = contains at least one assertion-like call. Line numbers are
definition starts from the inventory.

### tests/core (293)

- `tests/core/checkpoint_transfer_test.cpp` (8): `check`@20; `cuda_check`@24 [helper/ref]; `add`@32 [helper/ref]; `regions`@38 [helper/ref]; `bytes`@43 [helper/ref]; `fill`@44 [helper/ref]; `read`@53 [helper/ref]; `main`@65
- `tests/core/conversation_cache_test.cpp` (7): `check`@16; `image`@20 [helper/ref]; `fake_lock`@28 [helper/ref]; `fake_unlock`@29 [helper/ref]; `half_lock`@30 [helper/ref]; `kv_image`@34 [helper/ref]; `run_conversation_cache_test`@44
- `tests/core/conversation_memory_test.cpp` (2): `check`@12; `main`@18
- `tests/core/conversation_snapshot_test.cpp` (17): `check`@28; `cuda_check`@32 [helper/ref]; `alloc`@42 [helper/ref]; `fill`@104 [helper/ref]; `fill_after`@111 [helper/ref]; `equal`@121 [helper/ref]; `take_dir`@126 [helper/ref]; `ring_pages`@144; `ImageKvRead`@194 [helper/ref]; `layers`@196 [helper/ref]; `bytes`@197 [helper/ref]; `read`@198 [helper/ref]; `buffer`@215 [helper/ref]; `grouped_streams`@226; `full_session`@286; `elastic_backing`@493; `main`@518
- `tests/core/conversation_store_test.cpp` (41): `free_new`@47 [helper/ref]; `fill`@73 [helper/ref]; `fill`@77 [helper/ref]; `state`@81 [helper/ref]; `kv_layer`@94 [helper/ref]; `image`@111 [helper/ref]; `prefix_of`@124 [helper/ref]; `dir_bytes`@130 [helper/ref]; `same_state`@139 [helper/ref]; `check_cut`@144; `chat`@174 [helper/ref]; `copy_state_bytes`@183 [helper/ref]; `state_files`@188 [helper/ref]; `remove_dir`@196 [helper/ref]; `read_kv`@204 [helper/ref]; `same_kv`@239 [helper/ref]; `files_of`@250 [helper/ref]; `shaped`@280 [helper/ref]; `prompt_at`@290 [helper/ref]; `check_kv_read`@297; `copy_only`@313 [helper/ref]; `source`@331 [helper/ref]; `dir_files`@362 [helper/ref]; `the_writers_are_told_apart`@379; `written_from_source`@402; `failed_write_keeps_stored`@463; `index_before_name`@558; `stale_match`@591; `touched_evicted_last`@628; `written_within_budget`@667; `same_name_again`@733; `interrupted_write`@799; `write_within_a_write`@870; `ram_tier_to_store`@896; `kv_left_in_files`@999; `lose_read_buffers`@1088 [helper/ref]; `read_without_buffers`@1100; `bad_block_after_its_reader_left`@1123; `compressed_rows`@1174; `fp16_pooled_rows`@1243; `main`@1314
- `tests/core/conversation_validation_test.cpp` (9): `__wrap_cudaMemcpy`@22 [helper/ref]; `__wrap_cudaMemcpyAsync`@29 [helper/ref]; `__wrap_cudaStreamSynchronize`@32 [helper/ref]; `__wrap_cudaDeviceSynchronize`@33 [helper/ref]; `__wrap_cudaGetLastError`@36 [helper/ref]; `check`@42; `image`@67 [helper/ref]; `fixture`@79; `main`@243
- `tests/core/core_header_suite_main.cpp` (1): `main`@6 [helper/ref]
- `tests/core/device_memory_test.cpp` (2): `check`@12; `main`@20
- `tests/core/elastic_array_test.cpp` (4): `check`@15; `read`@23 [helper/ref]; `pattern`@29 [helper/ref]; `main`@32
- `tests/core/exact_slots_test.cpp` (2): `check`@11; `main`@17
- `tests/core/expert_cache_per_layer_test.cpp` (1): `main`@11 [helper/ref]
- `tests/core/expert_cache_seg_start_test.cpp` (2): `fail`@15; `main`@21
- `tests/core/expert_cache_segmented_test.cpp` (5): `fail`@15; `free_vram`@20 [helper/ref]; `fill`@27 [helper/ref]; `check`@37; `main`@49
- `tests/core/expert_dispatch_test.cpp` (4): `fail`@16; `blob`@24 [helper/ref]; `job_of_clean`@30 [helper/ref]; `main`@36
- `tests/core/expert_layout_test.cpp` (9): `check`@25; `load`@30 [helper/ref]; `read_file`@35 [helper/ref]; `real_layouts`@43; `layout`@81 [helper/ref]; `refusals`@90; `mixed`@120; `per_expert`@144; `main`@231 [helper/ref]
- `tests/core/expert_profile_save_test.cpp` (2): `check`@15; `main`@23
- `tests/core/expert_tier_test.cpp` (6): `next`@38 [helper/ref]; `draw`@45 [helper/ref]; `Model`@58 [helper/ref]; `begin`@63 [helper/ref]; `look`@68 [helper/ref]; `main`@89
- `tests/core/file_expert_homes_test.cpp` (3): `require`@28; `run`@45; `main`@147 [helper/ref]
- `tests/core/file_expert_repin_test.cpp` (5): `require`@32; `require_alias_maps`@51; `registered`@58 [helper/ref]; `run`@65; `main`@194 [helper/ref]
- `tests/core/file_expert_source_test.cpp` (22): `require`@37; `TempDirectory`@44 [helper/ref]; `create_experts`@56; `check_file_size_rejection`@77; `test_native_variable_layout`@93; `test_v8_mixed_layout`@153; `test_complement_plan`@224; `test_resident_lend_region`@257; `test_file_cache_keep`@294; `test_plan_reserve`@332; `test_ram_tier_room`@349; `test_resident_exchange`@385; `test_home_regions`@416; `test_cgroup_memory_budget`@441; `test_cgroup_memory_stat_text`@478; `test_host_memory`@529; `test_host_memory_namespaced`@644; `put`@650 [helper/ref]; `probe`@654 [helper/ref]; `test_arena_v8_mixed_layout`@704; `test_v8_spare_best_fit`@779; `main`@876 [helper/ref]
- `tests/core/file_reads_test.cpp` (1): `main`@28
- `tests/core/gguf_fixture.hpp` (8): `str`@26 [helper/ref]; `u16`@27 [helper/ref]; `i32`@28 [helper/ref]; `u32`@29 [helper/ref]; `u32arr`@30 [helper/ref]; `pattern`@39 [helper/ref]; `split_keys`@42 [helper/ref]; `write`@53 [helper/ref]
- `tests/core/gguf_split_test.cpp` (6): `check`@24; `shard_name`@42 [helper/ref]; `write_model`@52 [helper/ref]; `error_of`@74 [helper/ref]; `real_model`@86 [helper/ref]; `main`@117
- `tests/core/gpu_mem_info_test.cpp` (3): `check`@13; `gib`@17 [helper/ref]; `main`@20
- `tests/core/host_registration_test.cpp` (4): `require`@15; `checked`@18 [helper/ref]; `roundtrip`@22; `main`@43
- `tests/core/kv_arena_test.cpp` (4): `fail`@14; `free_vram`@19 [helper/ref]; `all`@26 [helper/ref]; `main`@35
- `tests/core/kv_pool_test.cpp` (2): `check`@9; `main`@17
- `tests/core/last_look_test.cpp` (2): `look`@30 [helper/ref]; `main`@37
- `tests/core/layout_check_test.cpp` (5): `put`@11 [helper/ref]; `erase`@20 [helper/ref]; `row`@21 [helper/ref]; `build`@28 [helper/ref]; `main`@72
- `tests/core/load_progress_suite_main.cpp` (1): `main`@6 [helper/ref]
- `tests/core/load_progress_test.cpp` (1): `run_load_progress_test`@19 [helper/ref]
- `tests/core/load_progress_two_starts_test.cpp` (1): `run_load_progress_two_starts_test`@16 [helper/ref]
- `tests/core/loader_test.cpp` (19): `check`@33; `TestFile`@43; `has_device`@59 [helper/ref]; `host_ranges`@69; `coalescing`@95; `shares_by_target`@125; `ram_table`@192; `conversions`@219; `bf16_blocks`@270; `errors`@365; `host_aligned`@403; `adjacent_device_allocations`@432; `memory_sources`@504; `steps`@531; `descriptor`@594; `device`@612; `cards_first`@813; `pinned_fallback`@879; `main`@1056 [helper/ref]
- `tests/core/log_test.cpp` (2): `is`@11 [helper/ref]; `main`@22 [helper/ref]
- `tests/core/logit_bias_test.cpp` (1): `main`@7
- `tests/core/model_file_test.cpp` (4): `check`@22; `write_model`@40 [helper/ref]; `hc8_section`@65 [helper/ref]; `main`@85
- `tests/core/native_dense_ple_key_test.cpp` (6): `check`@32; `arch_keys`@54 [helper/ref]; `write_pack`@63 [helper/ref]; `pack_of`@89 [helper/ref]; `load`@97 [helper/ref]; `main`@109
- `tests/core/nvfp4_format_test.cpp` (9): `check`@30; `spec_ue4m3`@39 [helper/ref]; `spec_e2m1`@47 [helper/ref]; `spec_block`@53 [helper/ref]; `exhaustive`@61; `random_blocks`@85; `roundtrip`@124; `real_pack`@145; `main`@185
- `tests/core/peer_reassign_test.cpp` (3): `check`@21; `run`@31; `main`@123
- `tests/core/pinned_shared_test.cpp` (1): `main`@11 [helper/ref]
- `tests/core/prompt_split_state_test.cpp` (9): `fill`@35 [helper/ref]; `get`@40 [helper/ref]; `fill_arr`@49 [helper/ref]; `get_arr`@55 [helper/ref]; `arrays`@62 [helper/ref]; `fill_state`@90 [helper/ref]; `range_is`@97 [helper/ref]; `run_format`@104; `main`@257 [helper/ref]
- `tests/core/protocol_test.cpp` (1): `main`@9 [helper/ref]
- `tests/core/region_copy_test.cpp` (10): `check`@23; `cuda_check`@27 [helper/ref]; `Arena`@36 [helper/ref]; `get`@43 [helper/ref]; `put`@48 [helper/ref]; `layout`@51 [helper/ref]; `test_round_trip`@65; `test_restore`@95; `bench`@115 [helper/ref]; `main`@151 [helper/ref]
- `tests/core/resident_pack_room_test.cpp` (5): `check`@13; `gib`@17 [helper/ref]; `mib`@18 [helper/ref]; `beside`@25 [helper/ref]; `run_resident_pack_room_test`@28
- `tests/core/shipped_profiles_test.cpp` (5): `check`@19; `has`@25 [helper/ref]; `is_permutation`@28 [helper/ref]; `check_split`@41; `main`@99
- `tests/core/trace_recorder_test.cpp` (8): `read_file`@38 [helper/ref]; `pid_tag`@46 [helper/ref]; `json_text`@48; `all_digits`@100 [helper/ref]; `recorder_end_to_end`@104; `error_pruning`@229; `ticket_results`@259; `main`@343 [helper/ref]
- `tests/core/trace_ring_test.cpp` (11): `ev`@24 [helper/ref]; `intact`@35 [helper/ref]; `capacity_rounding`@41; `order_and_full`@50; `wrap_around`@70; `producer_consumer`@92; `off_is_a_noop`@127; `lane_binding`@148; `unbound_thread`@167; `scope_opened_before_enable`@190; `main`@207 [helper/ref]
- `tests/core/window_clock_test.cpp` (9): `add_lands_where_the_thread_says`@31; `two_owners_only_see_their_own_parts`@80; `side_adds_from_a_third_thread_are_seen_by_both`@109; `main_thread_with_and_without_an_owner`@139; `owner_nesting`@155; `timer_times_its_span`@178; `totals_grow_and_fill_converts`@204; `ring_events_respect_the_min_span`@227; `main`@244 [helper/ref]

### tests/vision (136)

- `tests/vision/cls_encoder_parity.cpp` (28): `verdict`@38; `put`@49 [helper/ref]; `str`@50 [helper/ref]; `kv_str`@51 [helper/ref]; `kv_u32`@52 [helper/ref]; `kv_f32`@53 [helper/ref]; `kv_f32s`@54 [helper/ref]; `tensor`@60 [helper/ref]; `bytes`@68 [helper/ref]; `bf16`@77 [helper/ref]; `unbf16`@82 [helper/ref]; `round_bf16`@88 [helper/ref]; `randn`@90 [helper/ref]; `randn_bf16`@97 [helper/ref]; `add_f32`@106 [helper/ref]; `add_bf16`@110 [helper/ref]; `write_gguf`@117 [helper/ref]; `rel_l2`@159 [helper/ref]; `random_picture`@165 [helper/ref]; `patch_at`@176 [helper/ref]; `check_patch_rows`@183; `ref_taps`@211 [helper/ref]; `check_positions`@221; `check_rotation`@257; `check_encoder`@305; `time_us`@360 [helper/ref]; `bench`@379 [helper/ref]; `main`@423 [helper/ref]
- `tests/vision/cpu_parity.cpp` (2): `read_f32`@24 [helper/ref]; `main`@33 [helper/ref]
- `tests/vision/cuda_parity.cu` (16): `dev`@45; `dev_empty`@52; `host`@59; `randn`@66 [helper/ref]; `rel_l2`@73 [helper/ref]; `verdict`@79; `time_ms`@86; `to_half`@102 [helper/ref]; `test_attention`@104; `test_layernorm`@178; `test_embed_rope_qkv`@218; `test_elementwise`@304; `run_encoder`@332; `embed_of`@391 [helper/ref]; `run_video`@397; `main`@496 [helper/ref]
- `tests/vision/ffmpeg_abi_test.cpp` (1): `main`@19 [helper/ref]
- `tests/vision/ffmpeg_load_test.cpp` (2): `check`@16; `main`@22
- `tests/vision/gemm_cpu_test.cpp` (13): `f32_bits`@19 [helper/ref]; `bits_f32`@25 [helper/ref]; `bf16_round_ref`@31 [helper/ref]; `f32_to_bf16`@37 [helper/ref]; `bf16_to_f32`@43 [helper/ref]; `ref_gemm_8lane`@46 [helper/ref]; `ref_gemm_f64`@66 [helper/ref]; `next`@81 [helper/ref]; `uniform`@85 [helper/ref]; `count_bit_diffs`@88 [helper/ref]; `rel_rms`@96 [helper/ref]; `run_bench`@106 [helper/ref]; `main`@167
- `tests/vision/hy4_encoder_parity.cpp` (20): `verdict`@36; `put`@47 [helper/ref]; `str`@48 [helper/ref]; `kv_str`@49 [helper/ref]; `kv_u32`@50 [helper/ref]; `kv_f32`@51 [helper/ref]; `kv_f32s`@52 [helper/ref]; `tensor`@58 [helper/ref]; `bytes`@66 [helper/ref]; `bf16`@75 [helper/ref]; `unbf16`@80 [helper/ref]; `randn`@87 [helper/ref]; `add_f32`@97 [helper/ref]; `add_bf16`@101 [helper/ref]; `write_gguf`@108 [helper/ref]; `rel_l2`@151 [helper/ref]; `random_patches`@158 [helper/ref]; `check_interp`@161; `check_encoder`@204; `main`@269 [helper/ref]
- `tests/vision/mrope_positions_test.cpp` (2): `check`@14; `main`@27
- `tests/vision/pool_encoder_parity.cpp` (37): `verdict`@39; `put`@50 [helper/ref]; `str`@51 [helper/ref]; `kv_str`@52 [helper/ref]; `kv_u32`@53 [helper/ref]; `kv_f32`@54 [helper/ref]; `kv_f32s`@55 [helper/ref]; `tensor`@61 [helper/ref]; `bytes`@69 [helper/ref]; `bf16`@78 [helper/ref]; `unbf16`@83 [helper/ref]; `round_bf16`@89 [helper/ref]; `round_half`@90 [helper/ref]; `randn`@92 [helper/ref]; `randn_bf16`@98 [helper/ref]; `add_f32`@106 [helper/ref]; `add_bf16`@110 [helper/ref]; `write_gguf`@117 [helper/ref]; `rel_l2`@154 [helper/ref]; `random_picture`@160 [helper/ref]; `pool_at`@171 [helper/ref]; `host_patch_rows`@178 [helper/ref]; `dev_copy`@195 [helper/ref]; `host_copy`@202 [helper/ref]; `check_rows_and_positions`@210; `check_qkv`@242; `gelu_tanh`@288 [helper/ref]; `check_glue`@291; `parallel_rows`@340 [helper/ref]; `matmul`@351 [helper/ref]; `rms_bf16`@365 [helper/ref]; `norm_add`@376 [helper/ref]; `reference`@386 [helper/ref]; `check_encoder`@478; `time_us`@504 [helper/ref]; `bench`@523 [helper/ref]; `main`@564 [helper/ref]
- `tests/vision/preprocess_limit_test.cpp` (8): `crc32`@21 [helper/ref]; `adler32`@34 [helper/ref]; `be32`@46 [helper/ref]; `chunk`@53 [helper/ref]; `png`@62 [helper/ref]; `one_pixel`@76 [helper/ref]; `check`@90; `main`@99
- `tests/vision/preprocess_test.cpp` (1): `main`@14 [helper/ref]
- `tests/vision/video_test.cpp` (6): `check`@25; `join`@30 [helper/ref]; `rules`@38; `fixture`@93; `parity`@119; `main`@174 [helper/ref]

### tests/platform (88)

- `tests/platform/affinity_linux_test.cpp` (17): `DynamicCpuSet`@26 [helper/ref]; `get`@39 [helper/ref]; `get`@40 [helper/ref]; `bytes`@41 [helper/ref]; `count`@42 [helper/ref]; `bool`@43 [helper/ref]; `initial_cpu_count`@51 [helper/ref]; `get_affinity`@57 [helper/ref]; `set_affinity`@79 [helper/ref]; `capture`@99 [helper/ref]; `ids`@101 [helper/ref]; `restore`@102 [helper/ref]; `expect_affinity`@109 [helper/ref]; `topology_respects_current_mask`@123 [helper/ref]; `topology_core_classes`@140 [helper/ref]; `topology_under_masks`@197 [helper/ref]; `main`@222 [helper/ref]
- `tests/platform/compiler_test.cpp` (2): `check`@16; `main`@22
- `tests/platform/cpu_test.cpp` (2): `check`@18; `main`@24
- `tests/platform/direct_file_async.cpp` (12): `check`@24; `operator`@25 [helper/ref]; `call_ok`@29 [helper/ref]; `temp_path`@36 [helper/ref]; `at`@79 [helper/ref]; `test_bounded_opens`@84; `test_mapped_elsewhere`@159; `test_unbuffered_descriptor`@231; `test_close_with_reads_in_flight`@279; `test_wait_bounds_and_wakes`@323; `test_buffered_fallback_on_tmpfs`@378; `main`@452
- `tests/platform/exec_interrupt_test.py` (2): `interrupt`@9 [helper/ref]; `main`@19 [helper/ref]
- `tests/platform/file_write_test.cpp` (4): `check`@24; `mode_of`@31 [helper/ref]; `find`@37 [helper/ref]; `main`@44
- `tests/platform/mapped_file_large_test.cpp` (2): `check`@14; `main`@20
- `tests/platform/mapped_file_test.cpp` (3): `check`@18; `byte_at`@23 [helper/ref]; `main`@27
- `tests/platform/memory_test.cpp` (23): `gib`@31 [helper/ref]; `cgroup_vram_cases`@34; `file_cache_keeps_cases`@76 [helper/ref]; `ram_reserve_cases`@107; `read_ahead_cases`@138 [helper/ref]; `drop_view_cases`@221 [helper/ref]; `guard_reclaim_cases`@295 [helper/ref]; `reclaim_due_cases`@401; `exhausted_message_cases`@420 [helper/ref]; `ram_level_sustained_cases`@442; `ram_level_cases`@496 [helper/ref]; `guard_pause_cases`@533; `admit_wait_cases`@562; `stall_parse_cases`@590 [helper/ref]; `stop_message_cases`@607 [helper/ref]; `lock_test_bytes`@657 [helper/ref]; `memlock_limit_cases`@677 [helper/ref]; `hugepages_hint_cases`@714 [helper/ref]; `thp_defrag_cases`@755 [helper/ref]; `thp_budget_cases`@798; `collapse_cases`@942 [helper/ref]; `working_set_ledger_cases`@988; `main`@1045 [helper/ref]
- `tests/platform/path_utf8_test.cpp` (13): `check`@33; `esc`@39 [helper/ref]; `slashes`@51 [helper/ref]; `tail`@58 [helper/ref]; `pattern`@63 [helper/ref]; `write_file`@69 [helper/ref]; `read_file`@78 [helper/ref]; `read_positional`@88 [helper/ref]; `fixture_dir`@116 [helper/ref]; `seam_cases`@120; `long_path_case`@170; `argv_case`@195; `main`@215
- `tests/platform/process_pipe_test.cpp` (4): `check`@26; `child_echo`@31 [helper/ref]; `read_line`@44 [helper/ref]; `main`@52
- `tests/platform/region_test.cpp` (2): `check`@12; `main`@18
- `tests/platform/system_test.cpp` (2): `check`@18; `main`@24

### tests/cuda (69)

- `tests/cuda/prefill_cpu_share_test.cpp` (15): `ck`@38; `Dev`@44; `as`@48 [helper/ref]; `Geo`@58 [helper/ref]; `fill_matrix`@69 [helper/ref]; `make_blob`@81 [helper/ref]; `dequant`@89 [helper/ref]; `make_x`@99 [helper/ref]; `make_ids`@109 [helper/ref]; `sort_rows`@130 [helper/ref]; `run_mmq`@159; `compare`@215 [helper/ref]; `download`@238; `run_pair`@246; `main`@379
- `tests/cuda/prefill_mmq_iq1s_test.cpp` (6): `ck`@26; `Dev`@32; `make_weights`@39 [helper/ref]; `run_case`@65; `mmq_checks`@149; `main`@248 [helper/ref]
- `tests/cuda/prefill_mmq_mxfp4_test.cpp` (17): `Gate`@47 [helper/ref]; `name`@51 [helper/ref]; `ck`@54; `Dev`@60; `as`@64 [helper/ref]; `parallel`@67 [helper/ref]; `make_blob`@77 [helper/ref]; `q8_round`@90 [helper/ref]; `compare`@102 [helper/ref]; `route_ids`@131 [helper/ref]; `route`@150 [helper/ref]; `assign_rows`@166 [helper/ref]; `run_mmq`@182; `download`@228; `parity`@234; `bench`@380; `main`@421
- `tests/cuda/prefill_mmq_nvfp4_test.cpp` (15): `ck`@44; `Dev`@50; `as`@54 [helper/ref]; `parallel`@57 [helper/ref]; `make_blob`@67 [helper/ref]; `q8_round`@91 [helper/ref]; `f16`@99 [helper/ref]; `compare`@104 [helper/ref]; `route`@130 [helper/ref]; `scales`@170 [helper/ref]; `run_mmq`@174; `download`@223; `parity`@229; `bench`@358; `main`@400
- `tests/cuda/prefill_mmq_tiles_test.cpp` (10): `ck`@54; `Dev`@60; `as`@64 [helper/ref]; `parallel`@67 [helper/ref]; `fill_matrix`@78 [helper/ref]; `fnv`@118 [helper/ref]; `launch`@179; `format`@271 [helper/ref]; `bench`@299; `main`@342
- `tests/cuda/prefill_width_test.cpp` (6): `next_value`@32 [helper/ref]; `to_f16`@37 [helper/ref]; `to_bf16`@44 [helper/ref]; `check_width`@58 [helper/ref]; `run_geometry`@103 [helper/ref]; `main`@138 [helper/ref]

### tests/model (64)

- `tests/model/adapter_builtin_test.cpp` (1): `main`@22
- `tests/model/adapter_registry_test.cpp` (2): `check`@14; `main`@20
- `tests/model/batch_check_test.cpp` (18): `check`@19; `mix`@33 [helper/ref]; `batch_rows`@51 [helper/ref]; `split_pipeline_capable`@52 [helper/ref]; `split_pipeline_overlap_check`@53 [helper/ref]; `decode_batch_stage0`@56 [helper/ref]; `decode_batch_stage1`@68 [helper/ref]; `prefill_chunk`@81 [helper/ref]; `decode_window`@87 [helper/ref]; `decode_batch`@94 [helper/ref]; `decode_kept`@101 [helper/ref]; `apply_pending`@118 [helper/ref]; `compute`@125 [helper/ref]; `compute_from`@127 [helper/ref]; `make_prompt`@157 [helper/ref]; `run`@163 [helper/ref]; `contains`@174 [helper/ref]; `main`@177
- `tests/model/batch_graph_memory_test.cu` (15): `check`@11; `touch`@18 [helper/ref]; `decode_window`@23 [helper/ref]; `prefill_chunk`@24 [helper/ref]; `batch_name`@27 [helper/ref]; `batch_context`@29 [helper/ref]; `batch_shared`@30 [helper/ref]; `batch_stream`@31 [helper/ref]; `batch_rows`@32 [helper/ref]; `batch_reserve`@33 [helper/ref]; `batch_stage`@34 [helper/ref]; `batch_forward`@35 [helper/ref]; `batch_take`@40 [helper/ref]; `batch_draw`@41 [helper/ref]; `main`@52
- `tests/model/batch_rows_test.cpp` (3): `check`@18; `model_rows`@25; `main`@38
- `tests/model/batch_window_test.cpp` (2): `check`@12; `main`@18
- `tests/model/gpu_check_test.cpp` (1): `main`@33
- `tests/model/meta_adapters.hpp` (10): `arch`@20 [helper/ref]; `validate`@21 [helper/ref]; `describe`@22 [helper/ref]; `tokenizer_spec`@23 [helper/ref]; `max_slots`@24 [helper/ref]; `gpu_modes`@25 [helper/ref]; `token_names`@26 [helper/ref]; `pretokenizer`@27 [helper/ref]; `tool_form`@28 [helper/ref]; `register_meta_adapters`@36 [helper/ref]
- `tests/model/multi_gpu_test.cpp` (11): `two`@32 [helper/ref]; `near`@52 [helper/ref]; `peer_card`@61 [helper/ref]; `peer_room`@65 [helper/ref]; `peer_spec`@66 [helper/ref]; `peer_place`@67 [helper/ref]; `peer_main`@72 [helper/ref]; `split_spec`@81 [helper/ref]; `split_place`@82 [helper/ref]; `split_part`@88 [helper/ref]; `main`@91
- `tests/model/stage_tuner_test.cpp` (1): `main`@24

### tests/diffusion (30)

- `tests/diffusion/diffusion_kernels_test.cu` (14): `upload`@33 [helper/ref]; `alloc_dev`@41 [helper/ref]; `download`@49 [helper/ref]; `rand_normal`@56 [helper/ref]; `max_abs_diff`@63 [helper/ref]; `check_err`@71 [helper/ref]; `test_adaln_zero`@78 [helper/ref]; `test_rope`@157 [helper/ref]; `test_bidir_attn_case`@267 [helper/ref]; `test_vae_blocks`@321 [helper/ref]; `test_scheduler_and_noise`@452 [helper/ref]; `read_be32`@507 [helper/ref]; `test_png_encoder`@514 [helper/ref]; `main`@597 [helper/ref]
- `tests/diffusion/flux_test.cpp` (6): `check`@15; `near`@20 [helper/ref]; `test_flux_configs`@24; `test_time_shift_and_schedule`@46; `test_3d_axial_rope_ids`@75; `main`@115 [helper/ref]
- `tests/diffusion/zimage_test.cpp` (10): `check`@16; `make_tiny_cfg`@23 [helper/ref]; `fill_seq`@47 [helper/ref]; `make_tiny_block`@55 [helper/ref]; `make_tiny_dit`@79 [helper/ref]; `make_tiny_res`@107 [helper/ref]; `make_tiny_vae`@126 [helper/ref]; `test_config_and_patchify`@168; `test_gpu_dit_and_vae`@196; `main`@219 [helper/ref]

### tests/audio (27)

- `tests/audio/kokoro_test.cpp` (6): `check`@20; `test_config_defaults`@25; `test_phoneme_tokenizer`@36; `test_style_lookup`@59; `test_istft_and_wav_roundtrip`@92; `main`@179 [helper/ref]
- `tests/audio/mel_test.cpp` (6): `check`@18; `test_mel_filterbank_shapes_and_slaney_norm`@23; `test_sine_peak_localization`@46; `test_wav_roundtrip`@88; `test_whisper_norm_bounds`@118; `main`@141 [helper/ref]
- `tests/audio/qwen3_tts_test.cpp` (5): `check`@19; `test_config_defaults`@24; `test_rvq_summation`@35; `test_upsample_decode_and_wav`@91; `main`@130 [helper/ref]
- `tests/audio/snac_test.cpp` (10): `check`@23; `near`@28 [helper/ref]; `read_u16_le`@32 [helper/ref]; `read_u32_le`@36 [helper/ref]; `test_orpheus_parser`@41; `test_ops_against_reference`@74; `test_wav_round_trip`@164; `test_synthetic_snac_forward`@187; `test_gguf_audio_codec_loader`@216; `main`@324 [helper/ref]

### tests/ngram (27)

- `tests/ngram/ple_reader_concurrency_test.cpp` (7): `expected_row`@44 [helper/ref]; `make_table`@49 [helper/ref]; `rows_match`@61; `window_rows`@81 [helper/ref]; `hammer`@95; `run`@142; `main`@241 [helper/ref]
- `tests/ngram/ple_reader_ram_test.cpp` (6): `expected_row`@35 [helper/ref]; `make_table`@40 [helper/ref]; `check_batch`@52; `test_row_size`@74; `test_errors`@186; `main`@210 [helper/ref]
- `tests/ngram/ple_reader_test.cpp` (14): `expected_row`@49 [helper/ref]; `make_table`@54 [helper/ref]; `check_rows`@66; `selftest`@86; `stress`@233; `real`@279; `q8_decode_check`@354 [helper/ref]; `q5_1_decode_check`@384 [helper/ref]; `put`@424 [helper/ref]; `bf16_decode_check`@433 [helper/ref]; `write_q8_table`@459 [helper/ref]; `warm_rows_check`@485; `window_prefetch_check`@543; `main`@693 [helper/ref]

### tests/spec (14)

- `tests/spec/controller_test.cpp` (3): `check`@10; `name`@13 [helper/ref]; `run_controller_test`@16
- `tests/spec/draft_policy_test.cpp` (5): `check`@29; `cost`@33 [helper/ref]; `ds_cost`@34 [helper/ref]; `run`@37 [helper/ref]; `run_draft_policy_test`@56
- `tests/spec/spec_suite_main.cpp` (1): `main`@7 [helper/ref]
- `tests/spec/suffix_drafter_test.cpp` (5): `check`@27; `read_ids`@31 [helper/ref]; `simulate`@43 [helper/ref]; `unit_tests`@63; `run_suffix_drafter_test`@444 [helper/ref]

### tests/prefill (8)

- `tests/prefill/peer_share_parity.cu` (8): `ck`@30; `make_blob`@46 [helper/ref]; `k_swiglu`@64 [helper/ref]; `swiglu`@71 [helper/ref]; `route`@79 [helper/ref]; `main_rows`@95; `compare`@185 [helper/ref]; `main`@206

### tests/artifact (5)

- `tests/artifact/gguf_reader_test.cpp` (5): `check`@23; `put`@28 [helper/ref]; `put_str`@33 [helper/ref]; `write_gguf`@39 [helper/ref]; `main`@59

### tests/common (1)

- `tests/common/suite_main.hpp` (1): `run_suite`@17 [helper/ref]
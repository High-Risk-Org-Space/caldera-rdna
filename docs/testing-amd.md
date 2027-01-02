# Testing on AMD (HIP)

What this does: builds and runs the native test suites on an AMD card, with
skips reported as skips. Example: on an RX 9060 XT (`gfx1200`) the commands
below configure a HIP build with every model, build the tests, and run the
CPU-labelled and GPU-labelled suites; a test that needs a pack or a feature
the machine lacks shows `Skipped` in ctest output, never `Passed`.

CI has no AMD GPU. The GitHub workflow (`.github/workflows/ci.yml`) proves
HIP *compilation and registration* for the portable subset in AMD's ROCm
container and runs the CPU-labelled tests among those it builds. It does
not prove any GPU test passes on AMD hardware; that proof only comes from
running the GPU-labelled suite on a real card with the commands here.

## Linux (ROCm 6.3+ / 7.x), RX 9060 XT

```bash
ROCM_PATH=${ROCM_PATH:-/opt/rocm}
cmake -S . -B build-hip -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
  -DCMAKE_HIP_COMPILER="$ROCM_PATH/lib/llvm/bin/clang++" \
  -DBASALT_BACKEND=HIP \
  -DBASALT_HIP_ARCHES=gfx1200 \
  -DCMAKE_HIP_ARCHITECTURES=gfx1200 \
  -DBASALT_MODELS=all \
  -DBUILD_TESTING=ON
cmake --build build-hip --parallel
ctest --test-dir build-hip -N            # what is registered (total)
ctest --test-dir build-hip -L cpu --output-on-failure
ctest --test-dir build-hip -L gpu --output-on-failure
# Phase 4 theme 3 runtime proof (async lifetime): graph capture/launch,
# staged copies and glm5next pageable uploads need a real card.
ctest --test-dir build-hip -R '^(async_lifetime_test|glm5next_forward|glm5next_model_load)$' --output-on-failure
```

For another card, replace `gfx1200` with its target (`gfx1201` RX 9070 XT,
`gfx1101` RX 7800 XT, `gfx1151` Strix Halo, `gfx1030` RX 6800; see the
presets in `CMakePresets.json`, e.g. `--preset hip-rdna4` builds for
`gfx1200;gfx1201` but does not enable tests, so add `-DBUILD_TESTING=ON`
when configuring by hand as above).

## Windows (AMD HIP SDK)

From a shell with the HIP SDK, CMake and Ninja on `PATH`:

```powershell
cmake -S . -B build-hip -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DBASALT_BACKEND=HIP `
  -DBASALT_HIP_ARCHES=gfx1200 `
  -DCMAKE_HIP_ARCHITECTURES=gfx1200 `
  -DBASALT_MODELS=all `
  -DBUILD_TESTING=ON
cmake --build build-hip --parallel
ctest --test-dir build-hip -L cpu --output-on-failure
ctest --test-dir build-hip -L gpu --output-on-failure
# Phase 4 theme 3 Windows halves: host-alias re-registration and the
# overlapped-fd registry only compile/run here.
ctest --test-dir build-hip -R '^(async_lifetime_test|direct_file_async_test)$' --output-on-failure
```

## Skip semantics (one convention)

A test that cannot run on this machine — no device, no model pack, no
AVX2, no cluster support — prints why and exits **77**. Every test is
registered through `basalt_cpu_test`/`basalt_gpu_test`, which set
`SKIP_RETURN_CODE 77` unconditionally, so ctest reports it **Skipped**:
not Passed (it proved nothing) and not Failed (nothing is broken).
Returning 0 without running the checks is a bug; the known whole-test
cases were fixed to return 77. Partial-section skips inside a test that
also runs real checks (for example the tensor-core section of
`mmvq_multi_parity` on a card without int8 tensor cores) still print
`skipped` for that section while the test as a whole passes or fails on
the sections that ran; read the output, not just the ctest verdict, when
that distinction matters.

Pack-gated Python suites register only when their pack variable is set,
the same convention as the older suites: `-DBASALT_BATCH_IDENTITY_MODEL=`
(prompt cancel/yield/cache-resume, batch identity/stop, reply seed),
`-DBASALT_DEEPSEEK_PREFILL_MODEL=` (DeepSeek prefill admission),
`-DBASALT_DMTP_PARITY=ON` (DMTP drafter parity, needs torch +
safetensors; synthetic weights unless `-DBASALT_DMTP_CKPT=` names a
checkpoint).

## Serve tests

```bash
python3 -m pip install -r requirements-test.txt
python3 scripts/ci_serve_tests.py
```

That runs `serve/tests`, `tests/serve`, and the six web `.cjs` suites
under node (node must exist; CI asserts it so the web suites cannot
silently skip). One pre-existing failure,
`serve.tests.test_salty_api.RealDocs.test_ranking`, is named in the
script: it still runs and is printed as a known failure, but does not
fail the job. Every other failure does.

## Malformed-pack characterization tests

`glm5next_malformed_pack_test`, `museglimmer_malformed_pack_test`,
`qwen35_malformed_pack_test` and `inkling2_malformed_pack_test` are
cpu-labelled, need no pack and no GPU, and are built and run by the HIP CI
job (they are in its named target list). Each feeds synthetic malformed
packs (truncation, overflowing/duplicate offsets, bad counts, wrap-around
sizes; `tests/common/malformed_pack.hpp`) to the family's real reader in a
bounded child process and pins today's outcome per case - accept, clean
rejection, crash or timeout - beside the desired clean rejection, so the
pack-bounds fix flips expectations instead of inventing its falsifier.
Run one directly with e.g.
`ctest --test-dir build-hip -R malformed_pack --output-on-failure`.
A case pinned as accept/crash is a documented defect, not a pass; the
legitimate minimal pack in each suite must load.

## What is still CUDA-only, and why

Portable synthetic and CPU-labelled tests are registered on HIP. These
remain CUDA-only; the reason is per group, and "not yet ported" means
portable in principle but not yet compile-proven under HIP, so it is not
registered until it is:

- NVIDIA hardware features with no RDNA equivalent in the test:
  `fp4_dense_tma_test`, `moe_fp4_tma_test`, `prefill_fp4_test`,
  `qsa_dec_fused_fp4_parity`, `qsa_dec_fused_fp4_split_parity`
  (TMA/FP4 tensor cores), `decode_cluster_parity` (thread-block
  clusters), `doorbell_abort_test`, `pdl_order` (programmatic dependent
  launch), `red_control` (compute-sanitizer control),
  `batch_graph_memory_test` (CUDA graph capture), `nvfp4_planes_test`,
  `narrow_bf16_parity` (checks PTX inline asm `mul.rn.bf16x2`; HIP
  rejects it with `error: invalid instruction`, CI run 52429296696).
- Multi-GPU / peer tier: `window_gemm_two_gpu`, `peer_tile_parity`,
  `ds41_peer_parity`, `dec_moe_peer_tile_parity`, `pair_snapshot_parity`.
- Prefill MMQ/fused paths not yet ported: `prefill_mmq_iq1s_test`,
  `prefill_mmq_kq_test`, `prefill_mmq_mxfp4_test`,
  `prefill_mmq_nvfp4_test`, `prefill_mmq_tiles_test`,
  `prefill_fused_iq_test`, `prefill_fused_moe_test`,
  `prefill_width_test`, `prefill_layout_*`, `prefill_hc_up_mix_test`,
  `prefill_ple_warm_race_test`.
- Model/pack paths not yet ported: `qwen35_checkpoint_round_trip`,
  `qwen35_prompt_split_test`, `qwen35_split_test`,
  `qwen35_moe_parity_test`, `adapter_builtin_test`,
  `expert_tier_test`,
  `file_expert_homes_test`, `file_expert_repin_test`,
  `conversation_snapshot_test`, `prompt_split_state_test`,
  `native_dense_ple_key_test`, `ple_key_rows_parity`.

Ported since: `conversation_transfer_test` is cpu-labelled on HIP and
runs in CI — it fault-injects through GNU `--wrap`, of the `hipMemcpy`
symbols there (the runtime shim's inline `cuda*` wrappers call those
names, so the wrap fires; on CUDA it wraps the `cuda*` names).
`expert_cache_per_layer_test`, `expert_cache_segmented_test`,
`expert_cache_seg_start_test` and `kv_arena_test` are gpu-labelled on
HIP: they compile and register in CI and report Skipped on its
GPU-less runner (device/virtual-memory probes exit 77); running them
needs a real AMD card, so they are not AMD-runtime-proven yet.
- Kernel parity not yet ported: `dec_commit_parity`,
  `dec_commit_finisher`, `dec_commit_lazy`, `dec_moe_parity_kq`,
  `dec_moe_parity_a3b_kq`, `dec_moe_parity_a3b_mxfp8`, `cvec_parity`,
  `dense_kv_k8v5_parity`, `kv_k8v5_parity`, `dm_table_put_parity`,
  `gdn_chunk_parity`, `gdn_head_split_parity`, `iq_parity`,
  `mid_chain_parity`, `mid_chain_parity_a3b`, `mid_chain_hold`,
  `mid_chain_hold_abort`, `mixed_gu_parity`, `mmvf_multi_parity`,
  `mmvq_wide_parity`, `native_grouped_parity`, `q5k_head_parity`,
  `q6k_head_parity`, `q6k_vhead_parity`, `q6k_vhead_5120_parity`,
  `q80_proxy_parity`, `qsa_seg_parity`, `qsa_topk_active_parity`,
  `qsa_dec_fused_q4_parity`, `qsa_dec_fused_q4_split_parity`,
  `s2_expert_grouped_parity`, `s_gemv_q8k_parity`, `q4_attn_bench`
  (bench, `BASALT_BUILD_BENCH` only), `hc_fp8_mix_ref_parity` (below).
- `hc_fp8_mix_ref_parity`, the CPU-reference oracle twin, is blocked on
  route semantics, not just missing symbols. Evidence, checked
  2026-12-29: the test forces CUDA routes — its header says "the stream
  and the encoded route forced at T 1..2" and "the encoded route with
  down_small as the combine's programmatic dependent against its plain
  launch", it includes `basalt/kernels/pdl.hpp`, captures chained reads
  in CUDA graphs, and exits 77 unless `prop.major == 12` ("no sm_120
  device"). The symbols it drives, `hc_fp8_mix_internal::read_on` /
  `stream_kernel`, are defined only in the `!BASALT_BACKEND_HIP` half
  of `src/models/qwen4exp/kernels/hc_fp8_mix.cu` (the `#else` at the
  HIP/CUDA split; HIP link fails with undefined symbol, CI run
  52431395432). The HIP half is one monolithic dispatch
  (`hc_fp8_mix_read`: combine/norm kernel, then a T-templated down/up
  launch, plus a fused T=1 path on gfx11) with no Stream/Encoded/
  EncodedPlain routes and no separable stream down/up pair sharing a
  scratch slot, which is what `stream_kernel` contracts ("the up
  kernel reads what the down kernel last wrote there"). Defining the
  symbols as aliases of the dispatch would make the cross-route
  comparisons compare a path against itself — a vacuous pass — so they
  are deliberately not defined. Unblock, either: (a) split the HIP
  dispatch into named down/up phases with a scratch-slot contract and
  define `read_on`/`stream_kernel` over them, then port the test's
  route/graph sections (PDL has no HIP equivalent; those sections stay
  CUDA-only), or (b) write a HIP oracle twin that drives the public
  `hc_fp8_mix_read` against the same CPU reference, sharing the
  reference code instead of duplicating it. Until then HIP keeps the
  invariance-only `hc_fp8_mix_parity`, which has no CPU oracle.

## Engine-core criticals group A (PR #17): runtime-unproven parts

The #1/#5/#7/#8 fixes are cpu/compile-proven in CI only. On the RX 9060 XT,
after the configure/build above, the exact runtime checks are:

```bash
# #1 null-key deferred save on real hardware (gpu-labelled; also the whole
# checkpoint transfer suite), #5 loader device path, #8 complement landing
ctest --test-dir build-hip --output-on-failure -R '^(checkpoint_transfer_test|loader_test|file_expert_landed_test|file_expert_source_test|file_expert_repin_test|file_expert_homes_test)$'
```

#7's race proof is a host TSan run (no GPU needed), not yet executed:

```bash
cmake -S . -B build-tsan -G Ninja -DCMAKE_BUILD_TYPE=Debug \
  -DBASALT_BACKEND=HIP -DBASALT_HIP_ARCHES=gfx1200 -DCMAKE_HIP_ARCHITECTURES=gfx1200 \
  -DBASALT_MODELS=all -DBUILD_TESTING=ON \
  -DCMAKE_CXX_FLAGS='-fsanitize=thread -g' -DCMAKE_EXE_LINKER_FLAGS='-fsanitize=thread'
cmake --build build-tsan --parallel --target file_expert_landed_test
./build-tsan/file_expert_landed_test
```

Registering any of these on HIP is the same re-registration pattern used
in the HIP block at the end of `CMakeLists.txt`, once it compiles under
HIP and its skip path returns 77.

## Engine-core criticals group B (PR #18): runtime-unproven parts

The #2/#3/#9 fixes are cpu/compile-proven in CI only (host VMM fake for the
segmented arena; the real unmap/remap and device copies did not run). On the
RX 9060 XT, after the configure/build above, the exact runtime checks are:

```bash
# #2 shrink/grow admission on real VMM mappings, #3 sized-slot fills on device,
# #9 spare exchanges against the landed complement
cmake --build build-hip --parallel --target expert_cache_segmented_test \
  expert_cache_per_layer_test expert_cache_seg_start_test \
  expert_cache_accounting_test file_expert_landed_test file_expert_source_test \
  file_expert_homes_test file_expert_repin_test
ctest --test-dir build-hip --output-on-failure -R '^(expert_cache_segmented_test|expert_cache_per_layer_test|expert_cache_seg_start_test|expert_cache_accounting_test|file_expert_landed_test|file_expert_source_test|file_expert_homes_test|file_expert_repin_test)$'
```

`expert_cache_segmented_test`/`expert_cache_per_layer_test`/
`expert_cache_seg_start_test` are gpu-labelled and report Skipped in CI
(run 52505619548); they must report Passed, not Skipped, on the card.

## Engine-core criticals group C (PR #19): runtime-unproven parts

The #4/#6 fixes are cpu/compile-proven in CI only (host fault injection:
wrapped runtime and kernel launches, no device copy or armed kernel ran).
On the RX 9060 XT, after the configure/build above, the exact runtime
checks are:

```bash
# #6 tier land/promotion copies on device (gpu-labelled; must report Passed,
# not Skipped, on the card), plus the cpu falsifier rebuilt on this machine
cmake --build build-hip --parallel --target expert_tier_test land_failure_test peer_reassign_test
ctest --test-dir build-hip --output-on-failure -R '^(expert_tier_test|land_failure_test|peer_reassign_test)$'
```

#4's abort release additionally needs a second card (the armed share runs
on the peer device): with a peer GPU fitted, run a peer-mode session
(`--peer-device 1`) through a share whose fetched plan fails and confirm
the peer stream drains (no hang) and no rows are written for the aborted
share; there is no single-card runtime proof for that path. Until then
#4/#6 are fixed-but-runtime-unproven, like groups A/B.

## qwen4exp HIP trio (FINDINGS top-10 #4): runtime-unproven parts

The cooperative-launch refusal, MTP sentinel and dflash2 anchor/position
fixes are cpu/compile-proven in CI only (`qwen4exp_draft_step_checks_test`
pins the host decisions; no device kernel, graph or draft ran). On the
RX 9060 XT, after the configure/build above, the exact runtime checks are:

```bash
# host decisions rebuilt on this machine, plus the gpu-labelled suites that
# exercise the cooperative VRAM-expert launch and the draft paths on device
cmake --build build-hip --parallel --target qwen4exp_draft_step_checks_test \
  qwen4exp_dflash2_vocab_test qwen4exp_dmtp_ops_test
ctest --test-dir build-hip --output-on-failure -R '^(qwen4exp_draft_step_checks_test|qwen4exp_dflash2_vocab_test|qwen4exp_dmtp_ops_test)$'
# then serve/generate one qwen4exp session with MTP and dflash2 drafting on
# and confirm drafts arrive (no hang, no -1 draft token, no draft error);
# a device/driver reporting cooperativeLaunch=0 must now refuse loudly with
# "dec_moe_vram: cooperative launch unsupported or unproven" instead of hanging
```

Until that runs on the card, the trio is fixed-but-runtime-unproven: CI
proves the refusal/failure decisions and HIP compilation, not that a real
cooperative grid, MTP graph or dflash2 draft completes on AMD hardware.

## Checked GPU calls (FINDINGS theme 2): runtime-unproven parts

Every GPU runtime call and kernel launch in src/include/tests/tools is now
checked (baseline zero; see docs/review/checked-launch-inventory.md), but CI
has no AMD GPU, so this is compile/skip-proven only. On the RX 9060 XT,
after the configure/build above, the exact runtime check is the whole
gpu-labelled suite, which must report Passed (not Skipped) for the tests
the card and packs support:

```bash
ctest --test-dir build-hip --output-on-failure -L gpu
```

Any failure naming "GPU call failed: ..." is a previously-silent error now
surfacing, or a site that was relying on ignoring a benign error (stream
capture, teardown, peer access). Triage it as a real bug, or convert that
one site to BASALT_GPU_IGNORE with the reason recorded at the call site;
do not raise the lint baseline to silence it.

## Phase 4 theme 1 (silent fallbacks): runtime-unproven parts

The 13 theme-1 Highs (docs/review/HIGHS-LEDGER.md) are cpu/compile-proven:
`silent_fallback_test` executes in HIP CI, but CI has no AMD GPU, so the
device paths (dense batch biases/GDN dispatch, FP8 schedule routing,
moe_tile opt-in, moe_fp4 contracts, PeerShare, OnDevice on a real second
card, ZImage sample on a real pack) are not AMD-runtime-proven. On the
RX 9060 XT, after the configure/build above:

```bash
ctest --test-dir build-hip --output-on-failure -R '^silent_fallback_test$'
ctest --test-dir build-hip --output-on-failure -L gpu
```

Then, with real packs: serve a biased-attention dense model and a hybrid
GDN+attention model in batch mode and compare first-token logits against
solo decode (must match; before the fix batch dropped q/k/v biases and ran
GDN layers as attention on the std path); a tree-verify window on a layer
split must now refuse with "tree-verify windows are not supported on a
layer split" instead of diverging; load a ZImage pack and generate (a pack
missing a tensor must fail at load naming it); plan a nemotron_h pack (must
refuse NotImplemented at plan, not after reserving VRAM).

## Phase 4 theme 2 (wave32/HIP arch): runtime-unproven parts

The 6 theme-2 Highs (docs/review/HIGHS-LEDGER.md,
docs/review/wave32-inventory.md) are cpu/compile-proven: `arch_guard_test`
executes in HIP CI with injected wave64/dev-64/mixed-arch values, but CI
has no AMD GPU. On the RX 9060 XT (gfx1200, wave32), after the
configure/build above, the legitimate path must be unchanged:

```bash
ctest --test-dir build-hip --output-on-failure -R '^arch_guard_test$'
ctest --test-dir build-hip --output-on-failure -L gpu
# wave64 configure must refuse before building anything:
cmake -S . -B /tmp/build-wave64 -DBASALT_BACKEND=HIP -DBASALT_HIP_ARCHES=gfx942  # expect FATAL_ERROR
```

Then, on real hardware: a two-card gfx11+gfx12 pair must dispatch prefill
per card (run a gfx12-first then gfx11 prefill and compare against
single-card references); peer_copy_verified must pass on a known-good
peer link (it could never pass on HIP before); cudaInitDevice(1) must
leave the caller's current device unchanged while creating device 1's
context; video decode on HIP must report CPU decode with the NVDEC
reason, never crash.

## Phase 4 theme 5 (F-03/named leftovers): runtime-unproven parts

The 4 theme-5 Highs (docs/review/HIGHS-LEDGER.md) are cpu/compile-proven:
`gguf_reader_test`, `context_policy_test` and `arch_guard_test` execute in
HIP CI and the images suite runs in the serve job, but CI has no AMD GPU, so
the deepseek41 save/restore device copies and the moe_sort/moe_ffn group
kernels with dropped expert ids have not run on AMD hardware. On the
RX 9060 XT, after the configure/build above:

```bash
ctest --test-dir build-hip --output-on-failure -R '^(gguf_reader_test|context_policy_test|arch_guard_test)$'
ctest --test-dir build-hip --output-on-failure -L gpu
```

Then, with real packs: park and restore a deepseek41 conversation (must
round-trip byte-identically; a parked image with an oversized or trailing
cache entry must now refuse with "a parked conversation has other caches"
and leave the running cache untouched); serve a MoE model through prefill
(moe_sort) and decode (moe group) and compare against the pre-theme-5 build
on the same prompts (legitimate router ids are unchanged, so outputs must
match exactly).

## Phase 5 group 1 (engine-core theme-6): runtime-unproven parts

The 6 engine-core Highs (10/20/22/25/27/32, docs/review/HIGHS-LEDGER.md)
are cpu/compile-proven: `engine_core_highs_test` and `pinned_shared_test`
execute in HIP CI, but CI has no AMD GPU and no Windows runner, so the
Windows halves of open_app containment (25) and page-lock quota accounting
(27), a live two-engine shared arena (10/22), and HeadDraws draws (32) have
not run on hardware. On the RX 9060 XT, after the configure/build above:

```bash
ctest --test-dir build-hip --output-on-failure -R '^(engine_core_highs_test|pinned_shared_test|platform_memory_test|platform_system_test|platform_region_test)$'
ctest --test-dir build-hip --output-on-failure -L gpu
```

Then, with real packs: start two engines on the same pack with
`--shared-expert-arena` (both must load and answer identically to a
non-shared run); point a second pack with the same geometry at the same
arena file (must refuse naming the model identity); serve a request with a
logit bias, a grammar-masked redraw and logprobs (outputs must match the
pre-group-1 build on the same prompts). On Windows: load FFmpeg from PATH
and from beside the executable, and lock/unlock overlapping arenas while
watching the working-set minimum return to its original value.

## Phase 5 group 2 (audio/spec theme-6): runtime-unproven parts

The 5 audio/spec Highs (F-AUDIO-3/F-AUDIO-4/F-AUDIO-1/F-SPEC-1/F-SPEC-3,
docs/review/HIGHS-LEDGER.md) are cpu-proven: `snac_test`, `qwen3_tts_test`
and `spec_tests` execute in HIP CI. The one part CI cannot run is the
dflash2 launch path itself (F-SPEC-3's validator is cpu-proven; the
kernels it guards are compile/skip-proven only, CI has no AMD GPU). On
the RX 9060 XT, after the configure/build above:

```bash
ctest --test-dir build-hip --output-on-failure -R '^(snac_test|qwen3_tts_test|spec_tests)$'
ctest --test-dir build-hip --output-on-failure -L gpu
```

Then, with a real museglimmer pack: serve a batched draft round (several
sessions drafting at once) and compare drafts against the pre-group-2
build on the same prompts (legitimate segment counts are unchanged, so
outputs must match exactly); decode a real SNAC/Qwen3-TTS pack and
compare the PCM against the pre-group-2 build.

## Phase 5 group 3 (kernels theme-6): runtime-unproven parts

The 3 kernels Highs (kernels-a F1/F4/F6, docs/review/HIGHS-LEDGER.md) are
cpu-proven where CI can run them: `kernels_highs_test` executes in HIP CI
(F1 pipeline arithmetic, F4 crafted layouts, F6 ISA selector). Two parts CI
cannot run: the F1 cp.async kernel is CUDA PTX, so the HIP build stubs
`fp8_a8_gemm_test` and the small-K calls in it need a CUDA machine; and no
CI host lacks AVX2 / NEON dot product, so F6's abort branch is proven at
the selector level only. On the RX 9060 XT, after the configure/build
above:

```bash
ctest --test-dir build-hip --output-on-failure -R '^kernels_highs_test$'
ctest --test-dir build-hip --output-on-failure -L gpu
```

Then serve a real MoE pack (CPU expert path) and compare outputs against
the pre-group-3 build on the same prompts: legitimate layouts and ISA
selection are unchanged, so outputs must match exactly. On a CUDA machine,
the F1 falsifier with guard allocations:

```bash
compute-sanitizer --tool memcheck ./fp8_a8_gemm_test --stress 1
```

## Phase 5 group 4 (models theme-6): runtime-unproven parts

The 4 models Highs (models-b gemma4/qwen3_moe/glm5next/ernie55,
docs/review/HIGHS-LEDGER.md) are cpu-proven where CI can run them:
`models_highs_test`, `gemma4_malformed_pack_test`,
`ernie55_malformed_pack_test` and `qwen3_moe_config_test` execute in HIP
CI. What CI cannot run is the GPU half: the dense stack's
no-shared-expert forward (window and chunk) and combine, and the
glm5next/ernie55 load paths with real packs. On the RX 9060 XT, after
the configure/build above:

```bash
ctest --test-dir build-hip --output-on-failure -R '^(models_highs_test|gemma4_malformed_pack_test|ernie55_malformed_pack_test|qwen3_moe_config_test)$'
ctest --test-dir build-hip --output-on-failure -L gpu
```

Then serve a real pack without a shared expert (Qwen3-30B-A3B shape) and
compare outputs against a CPU reference on the same prompts; serve real
gemma4, glm5next and ernie55 packs and compare against the pre-group-4
build (legitimate geometry and embeddings are unchanged, so outputs must
match exactly).

## Phase 5 group 5 (tools/tests theme-6, final): runtime-unproven parts

The 4 tools/tests Highs (tools F1/F2/F3, tests-native-b F1,
docs/review/HIGHS-LEDGER.md) are proven where CI can run them:
`serve/tests/test_tools_highs.py` and the web suites in the serve job, and
`tools/codegraph/codegraph.py --verify` in CI. What CI cannot run is the
container on a real card (non-root GPU device access) and the web UI in a
browser under the new CSP. On the RX 9060 XT:

```bash
docker build -t basalt .
# /data writable by uid 10001; host render/video group ids passed through
docker run --rm --device=/dev/kfd --device=/dev/dri \
    --group-add "$(stat -c %g /dev/kfd)" --group-add "$(stat -c %g /dev/dri)" \
    -v "$PWD/appdata/basalt:/data" -v "$PWD/models:/models" \
    -v "$PWD/api-key.txt:/run/secrets/api-key:ro" \
    -p 127.0.0.1:8080:8080 basalt --host 0.0.0.0 --api-key-file /run/secrets/api-key
docker ps   # STATUS shows (healthy) once /health answers
curl -sI http://127.0.0.1:8080/ | grep -i content-security-policy
```

Then in a browser: load a model, chat, open Bench/Share (the share card's
data:/blob: images must still render under the CSP), then use the topbar
menu's Forget API key and confirm the lock panel returns and the old key
no longer authenticates. Also confirm the default entrypoint (no --host
argument) is not reachable through a mapped port.

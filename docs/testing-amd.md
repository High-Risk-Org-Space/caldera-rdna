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
  `expert_cache_per_layer_test`, `expert_cache_seg_start_test`,
  `expert_cache_segmented_test`, `expert_tier_test`,
  `file_expert_homes_test`, `file_expert_repin_test`, `kv_arena_test`,
  `conversation_snapshot_test`, `prompt_split_state_test`,
  `native_dense_ple_key_test`, `ple_key_rows_parity`.
- `conversation_transfer_test`: fault-injects through GNU `--wrap` of
  the `cudaMemcpy` symbols; the HIP shim does not provide those names,
  so the wrap would never fire. Its non-transfer twin
  `conversation_validation_test` runs on HIP.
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
  (bench, `BASALT_BUILD_BENCH` only), `hc_fp8_mix_ref_parity` (calls
  `hc_fp8_mix_internal::read_on`/`stream_kernel`, compiled only under
  `!BASALT_BACKEND_HIP` in `hc_fp8_mix.cu`; HIP link fails with
  undefined symbol, CI run 52431395432 — HIP keeps the
  invariance-only `hc_fp8_mix_parity`).

Registering any of these on HIP is the same re-registration pattern used
in the HIP block at the end of `CMakeLists.txt`, once it compiles under
HIP and its skip path returns 77.

# Wave32 assumption inventory — phase 4 theme 2

What it does: counts every place the kernels assume a 32-lane warp/wave and
states how each class is now guarded, so a wave64 (CDNA) device is refused
loudly instead of producing silent wrong results. Example: configuring
`-DBASALT_HIP_ARCHES=gfx942` fails at CMake configure time; a wave64 card
that somehow runs the binary is refused in `device_info()` before any
kernel launches.

Measured 2026-12-31 on `dev` 1974d27 (grep over `src/` + `include/`,
`.cu`/`.cuh`/`.hpp`):

| Assumption class | Files | Lines/sites |
|---|---|---|
| Full-mask warp ops `0xffffffff` (`__shfl_*_sync`, `__ballot_sync`, …) | 138 | 1,005 |
| Lane/warp arithmetic `& 31` or `>> 5` | 142 | — |
| `__match_any_sync` (32-lane match) | — | 11 |
| `__shfl*` any form | 144 | 1,228 |
| `.cu`/`.cuh` files total (denominator) | 266 | — |
| Files including `gpu/runtime.hpp`/`gpu/check.hpp` | 412 | — |
| Static per-device `[64]`/`[16]` caches | — | 119 |
| Process-wide single arch caches (`static int cached = -1`) | 8 | 13 |

## Disposition by class

- **Compile-time asserted (all kernel TUs):** `runtime.hpp` device-compile
  `static_assert(__AMDGCN_WAVEFRONT_SIZE__ == 32)` covers every TU that
  includes it (412 files, incl. all kernel TUs via `gpu/check.hpp` or
  directly); CMake rejects any `BASALT_HIP_ARCHES` entry outside
  gfx1030-1032/gfx1100-1103/gfx1150-1151/gfx1200-1201 at configure time
  (list kept in step with `hip_arch_wave32()` in
  `include/basalt/gpu/arch_guard.hpp`). `plan_entries<NT>` additionally
  `static_assert(NT % 32 == 0)`.
- **Runtime-checked, loud refusal:** `device_info()` throws naming the
  reported `warpSize` when it is not 32; the HIP `cudaInitDevice` shim
  returns `hipErrorInvalidDevice` for a non-wave32 device (and now actually
  selects/creates the device context, restoring the caller's device).
  There is no degraded wave64 mode.
- **Per-device dispatch (kernels-b F01):** all 13 process-wide arch caches
  (6 named in the finding + 7 same-pattern: inkling2 prompt_ops,
  qwen4exp qsa_prompt_union ×2, expert_fp16 ×2, fp8_gemm kernels ×3
  counted in the named set's files) now use
  `basalt::gpu::PerDeviceIntCache`, keyed by device and atomic; a mixed
  gfx11+gfx12 pair dispatches each card by its own arch.
- **Guarded device index (kernels-b F02):** the 6 named sites
  (`iq_kernels` sm_count/stream_smem, `native_mmvq` raised/sm_count/
  hip_major, `moe_mxfp8` raised) check `device_index_cacheable(dev)`;
  dev ≥ 64 or negative falls back to querying/setting uncached, never
  indexes. The other `[64]` caches already guard (`dev < 0 || dev >= 64`
  at the site, an `opt_in_device()` helper, or a caller-validated ordinal);
  `q8_mma`'s `[16]` cache was already bounds-checked. Non-atomic
  `sms`/`set` in `iq_kernels` became atomic in the same change.
- **Genuinely wave-agnostic / already checked (documented, unchanged):**
  `moe_mxfp8::current_wmma_target()` already requires `prop.warpSize == 32`
  and caches per last-device; the HIP warp shim in `runtime.hpp` promotes
  masks to `uint64_t` and its DPP fast path is gated on `warpSize == 32`
  (correct on wave32, unreachable on wave64 after the refusals above);
  CPU kernels (`src/kernels/cpu/`) have no wave assumption.
- **Intentional:** RDNA parts that can run wave64 mode are built wave32 by
  the arch list above; accepting a new arch requires adding it to both
  lists after audit — that friction is the point.

## Theme-2 Highs closed by this change

engine-core 11 (HIP batched copy implemented per-copy with
`hipMemcpyDefault`; peer verification now actually runs on HIP),
engine-core 12 (cudaInitDevice selects/creates context, wave check),
engine-misc F-VIS-1 (no fabricated HIP context; NVDEC refused on HIP with
CPU decode + reason; NVDEC device cache keyed by (gpu, context)),
kernels-a F5 (expert id bounds + k/n_expert shape in `plan_entries` and
host entries), kernels-b F01 (per-device arch dispatch), kernels-b F02
(guarded device index). Falsifier: cpu-labelled `arch_guard_test`
(injected wave64/arch/dev-64/mixed-arch values). Device paths are
compile/skip-proven only in CI; 9060 XT commands in
`docs/testing-amd.md`.

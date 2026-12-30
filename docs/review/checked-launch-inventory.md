# Checked GPU calls: inventory, helper, sweep status (FINDINGS theme 2)

Theme 2: bare cuda/hip statements throughout kernels, models, prefill and tests;
failed launches/copies leave stale buffers that then pass A/B tests or get served
as results; HIP branches systematically less checked than CUDA twins.

## Helper

`include/basalt/gpu/check.hpp`, one shared helper for CUDA and HIP (the shim in
`basalt/gpu/runtime.hpp` already maps cuda* names onto hip* twins, so call sites
keep writing cuda* and are checked identically on both backends):

- `BASALT_GPU_CHECK(expr)` — throws `basalt::gpu::GpuError` naming the call, the
  backend error text, the numeric code, and file:line. Success path is one compare
  against zero plus a branch; the message is built only on failure (no allocation,
  no extra runtime call). No performance claim beyond that inspection.
- `BASALT_GPU_CHECK_LAUNCH()` — `cudaGetLastError()` check after a `<<<>>>` launch,
  which returns nothing itself.
- `BASALT_GPU_CHECK_QUIET(expr)` — non-throwing variant for destructors/cleanup
  (free/destroy/unregister/reset and `(void)`-cast cleanup calls): logs to stderr
  and returns false instead of throwing through a destructor or masking the
  original failure.
- `BASALT_GPU_IGNORE(expr, reason)` — explicit intentional ignore; the reason is
  mandatory at the call site. Used for the 10 cublasLt descriptor destroys in
  `src/vision/encoder_cuda.cu` (cleanup; failure only leaks the descriptor, and
  the cublas status text is not a cudaError_t).

Falsifier: `tests/core/gpu_check_helper_test.cpp` (cpu-labelled, runs in HIP CI)
drives the backend-agnostic core with fake error codes: success passes, an injected
failure throws with call/text/code/location, the quiet variant reports without
throwing.

## Inventory (denominators)

`scripts/check_gpu_calls.py --inventory` classifies every cuda*/hip*/cublas*/hipblas*
call site and `<<<>>>` launch in src/include/tests/tools/examples as bare
(statement whose result is discarded), launch (no launch check after the statement),
checked (result used/wrapped), launch_checked, other (passed onward, not provably
checked by this scan), or shim (the runtime.hpp mapping definitions themselves).
Counts below are from that script on dev before this sweep and after it; the
review's "1,499 in tests alone" used a different counting method — this script
counts 3,273 bare statements in tests, and the script is the denominator the lint
enforces from here on.

Before (dev e2b197b): 17,213 sites = 6,335 bare + 843 unchecked launches +
9,109 checked + 244 checked launches + 544 other + 138 shim.
Unchecked total: 7,178.

After this sweep: 17,218 sites (5 added by the new helper test's fake call
strings) = 5,969 bare + 497 unchecked launches + 9,470 checked + 590 checked
launches + 554 other + 138 shim.
Unchecked total: 6,466. Converted/exempted: 712 = 366 bare (356 wrapped in
BASALT_GPU_CHECK/QUIET + 10 BASALT_GPU_IGNORE) + 346 launches now followed by
BASALT_GPU_CHECK_LAUNCH (or an existing GetLastError check after an if/else chain).

| subsystem | bare before→after | unchecked launches before→after |
|---|---|---|
| include/* | 7 → 0 | 1 → 0 |
| src/core | 94 → 0 | 0 → 0 |
| src/dense | 162 → 0 | 0 → 0 |
| src/diffusion | 1 → 0 | 9 → 0 |
| src/kernels | 54 → 0 | 188 → 0 |
| src/prefill | 27 → 0 | 119 → 0 |
| src/program | 4 → 0 | 0 → 0 |
| src/vision | 17 → 0 | 29 → 0 |
| src/models | 2,693 → 2,693 | 475 → 475 |
| tests | 3,273 → 3,273 | 22 → 22 |
| tools | 3 → 3 | 0 → 0 |

So the served production path outside the model families (core, dense, kernels,
prefill, vision, diffusion, program, headers) has zero bare statements and zero
unchecked launches. Not yet swept, exact remaining denominators: src/models
3,168 (2,693 bare + 475 launches), tests 3,295 (3,273 + 22), tools 3 — total
6,466. Those are the next subsystem batches; this sweep does not claim them.

## Enforcement

`scripts/gpu_call_baseline.json` is the explicit allowlist: the exact remaining
unchecked count per file (387 files, 6,466 sites). CI runs
`scripts/test_check_gpu_calls.py` (unit tests, including the injected-site
falsifier: a new bare `cudaMemcpy` in a scratch tree fails the lint, the checked
form passes) and `scripts/check_gpu_calls.py`, which fails when any file's count
grows above its baseline entry or a new file gains unchecked sites. After each
conversion batch, `--update-baseline` rewrites the allowlist; that diff must only
shrink counts.

## Runtime proof status

No AMD GPU was available for this sweep: HIP CI compiles the converted code and
runs the cpu-labelled helper test; gpu-labelled tests compile/register and report
Skipped. That the checks fire on real hardware (and that no converted call site
was relying on ignoring a benign error, e.g. during stream capture or teardown)
is runtime-unproven. On the RX 9060 XT, after the configure/build in
docs/testing-amd.md, run the gpu-labelled suite:

```bash
ctest --test-dir build-hip --output-on-failure -L gpu
```

Any failure naming "GPU call failed: ..." is a previously-silent error now
surfacing; triage it as a real bug or convert that site to BASALT_GPU_IGNORE
with the reason recorded.

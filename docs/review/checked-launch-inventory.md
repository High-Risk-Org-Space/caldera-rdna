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
- `BASALT_BLAS_CHECK(expr)` / `BASALT_BLAS_CHECK_QUIET(expr)` — same check for
  cublas/hipblas status codes, which are not cudaError_t: the message carries
  the numeric BLAS status instead of unrelated cudaGetErrorString text.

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
unchecked launches. Not yet swept at that point, exact remaining denominators:
src/models 3,168 (2,693 bare + 475 launches), tests 3,295 (3,273 + 22), tools 3
— total 6,466.

## src/models sweep (phase 3, stage 2b)

Four family batches (inkling2+hy4flash, qwen4exp, deepseek41+ernie55,
mistral5+gemma4+museglimmer+glm5next+qwen3_moe+qwen35+llama_qwen3+nemotron_h)
took src/models to zero bare statements and zero unchecked launches.
Denominator reconciliation, script-counted at each step:

- Start: models 3,168 unchecked (2,693 bare + 475 launches), baseline 6,466.
- Lint corrections in batch 1: scan `.inc` kernel-body files (94 unchecked
  sites in qwen4exp `.inc` bodies were invisible to the lint; 24 of them are
  unchecked under the corrected lint) and recognise launches already followed
  by the local `check("...")`/`check_launch()` helpers that throw on
  cudaGetLastError (292 model launches were lint false positives;
  `check(bool, ...)` test assertions do not count). Models denominator after
  corrections: 2,970 (2,705 bare + 265 launches).
- Batches: 2,970 -> 1,592 -> 992 -> 502 -> 0. Baseline 6,466 -> 4,890 ->
  4,290 -> 3,800 -> 3,298.
- Beyond the lint denominator, 1,048 discarded statement-position calls the
  line-start lint does not count (e.g. `if (x) cudaFree(p);`,
  `for (...) cudaFree(p);`, comma chains) were converted as well.
- 420 launches gained BASALT_GPU_CHECK_LAUNCH; conditional (unbraced
  if/else/for) launches are brace-wrapped so else-binding cannot break, and
  the one macro-definition launch (dec_moe_host.cuh) keeps its continuation
  backslashes. Launches already followed by a local check helper were left.
- Intentional ignores (46, each with the reason at the call site):
  stream/event-query polling and flush probes (not-ready is an expected
  result), BLAS descriptor/handle destroys in cleanup, peer-access enable
  (already-enabled is benign), and 2 device-side cudaGraphSetConditional
  calls inside __global__ kernels (no host error path; the checking macro
  cannot run on device).
- Throw semantics: BASALT_GPU_CHECK throws GpuError. 411 converted sites sit
  in bool+err functions, which may now throw on GPU failure instead of
  returning false — documented in each batch, same precedent as the
  production-path sweep. Destructor/noexcept/cleanup sites and free/destroy
  calls use the non-throwing QUIET variant, which logs instead.

Remaining exact denominators: tests 3,295 (3,273 bare + 22 launches), tools 3
— total 3,298, all of it outside src/. Those are the next subsystem batches;
this sweep does not claim them.

## Enforcement

`scripts/gpu_call_baseline.json` is the explicit allowlist: the exact remaining
unchecked count per file (141 files, 3,298 sites, all in tests/tools). CI runs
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

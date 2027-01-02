# Function analysis

Computed from `functions.jsonl` by `tools/codegraph/codegraph.py`. Every
count below is derived from the graph, not hand-typed. Coverage:
25687 function definitions in 2088 source
files; 37544 call edges resolved to a single definition,
52681 ambiguous, 57213 external or
unresolved. 1829 functions are GPU kernels (`__global__` or launch
sites); 8176 are test functions.

Parser honesty: Python functions come from `ast` and are exact. C/C++/CUDA
functions come from a brace-tracking definition scanner — accurate for
ordinary definitions, but macro-generated functions, some template
instantiations, and functions produced by preprocessor conditionals can be
missed, and declarations without bodies are excluded by design. JS method
detection is heuristic. Treat caller counts as a lower bound: virtual
dispatch, function pointers, kernel launches through wrappers, and
cross-language calls (Python -> engine subprocess, JS -> HTTP API) do not
appear as edges. Caller counts count resolved edges only. Both branches of
preprocessor conditionals are scanned, so conditional duplicate definitions
can appear twice.

## Subsystems

| Subsystem | Functions | Files | Internal edges | External calls | Test fns |
|---|---|---|---|---|---|
| `serve/tests` | 3377 | 137 | 2426 | 8844 | 3377 |
| `engine/models/qwen4exp` | 3242 | 285 | 4546 | 5330 | 0 |
| `engine/kernels` | 2281 | 128 | 1586 | 5391 | 0 |
| `tools/convert` | 1493 | 78 | 1630 | 6316 | 774 |
| `engine/models/inkling2` | 1157 | 66 | 1436 | 2194 | 261 |
| `tests/models` | 1156 | 152 | 55 | 3949 | 1156 |
| `engine/core` | 1133 | 82 | 1051 | 1006 | 0 |
| `engine/program` | 967 | 74 | 1564 | 1323 | 1 |
| `engine/models/deepseek41` | 961 | 67 | 1222 | 1799 | 168 |
| `tests/kernels` | 676 | 79 | 89 | 2893 | 676 |
| `engine/prefill` | 633 | 26 | 411 | 1298 | 0 |
| `engine/models/hy4flash` | 617 | 28 | 749 | 1036 | 77 |
| `serve` | 562 | 15 | 812 | 1510 | 0 |
| `engine/models/mistral5` | 543 | 45 | 677 | 789 | 63 |
| `engine/models/museglimmer` | 543 | 43 | 601 | 790 | 8 |
| `tools` | 503 | 39 | 333 | 1626 | 191 |
| `engine/models/ernie55` | 494 | 22 | 680 | 1346 | 45 |
| `serve/web` | 447 | 11 | 0 | 671 | 0 |
| `tests/core` | 446 | 60 | 32 | 873 | 446 |
| `engine/vision` | 421 | 18 | 198 | 720 | 0 |
| `engine/platform` | 380 | 17 | 274 | 765 | 0 |
| `tests/program` | 346 | 60 | 78 | 837 | 346 |
| `serve/engine` | 326 | 12 | 366 | 828 | 0 |
| `engine/models/gemma4` | 291 | 22 | 277 | 405 | 32 |
| `engine/model` | 272 | 27 | 118 | 178 | 0 |
| `serve/models` | 263 | 16 | 112 | 517 | 0 |
| `engine/models/glm5next` | 251 | 29 | 319 | 229 | 4 |
| `engine/dense` | 236 | 6 | 501 | 192 | 0 |
| `engine/gpu` | 203 | 9 | 43 | 323 | 0 |
| `tests/vision` | 136 | 12 | 0 | 319 | 136 |
| `serve/api` | 126 | 12 | 30 | 349 | 0 |
| `serve/util` | 111 | 11 | 55 | 237 | 0 |
| `engine/spec` | 89 | 10 | 76 | 66 | 0 |
| `tests/platform` | 88 | 13 | 1 | 310 | 88 |
| `engine/diffusion` | 87 | 8 | 87 | 157 | 0 |
| `tests/cuda` | 69 | 6 | 0 | 263 | 69 |
| `engine/artifact` | 68 | 5 | 60 | 48 | 0 |
| `engine/audio` | 68 | 8 | 61 | 152 | 0 |
| `engine/models/qwen35` | 66 | 2 | 60 | 48 | 0 |
| `tests/model` | 66 | 10 | 5 | 68 | 66 |
| `tools/quality_suite` | 58 | 6 | 29 | 243 | 25 |
| `engine/models/qwen3_moe` | 48 | 2 | 39 | 22 | 0 |
| `engine/models/llama_qwen3` | 46 | 2 | 36 | 25 | 0 |
| `engine/models/nemotron_h` | 44 | 6 | 14 | 27 | 0 |
| `engine/ngram` | 36 | 1 | 22 | 58 | 0 |
| `scripts` | 34 | 6 | 9 | 67 | 10 |
| `tests/diffusion` | 30 | 3 | 0 | 72 | 30 |
| `tests/audio` | 29 | 4 | 0 | 86 | 29 |
| `tools/migrations` | 28 | 4 | 23 | 112 | 20 |
| `tests/ngram` | 27 | 3 | 0 | 143 | 27 |
| `tools/codegraph` | 23 | 1 | 3 | 77 | 0 |
| `tests/spec` | 14 | 4 | 0 | 29 | 14 |
| `engine/log.hpp` | 13 | 1 | 11 | 18 | 0 |
| `tests/common` | 11 | 2 | 5 | 33 | 11 |
| `tests/prefill` | 11 | 4 | 0 | 56 | 11 |
| `tests/serve` | 10 | 1 | 10 | 40 | 10 |
| `root` | 6 | 1 | 0 | 24 | 0 |
| `engine/protocol.hpp` | 6 | 1 | 1 | 6 | 0 |
| `cmake` | 5 | 2 | 0 | 28 | 0 |
| `tests/artifact` | 5 | 1 | 0 | 19 | 5 |
| `tools/port` | 4 | 1 | 0 | 12 | 0 |
| `tools/vision` | 2 | 1 | 0 | 21 | 0 |
| `engine/models/vram_reserve.hpp` | 1 | 1 | 0 | 0 | 0 |
| `engine/models/builtin.cpp` | 1 | 1 | 0 | 0 | 0 |
| `engine/models/registry_table.cpp` | 1 | 1 | 0 | 0 | 0 |

Reading guide: `engine/core` is model loading, expert cache/tiering, and
memory management; `engine/models/*` is one runtime per model family;
`engine/kernels` + `engine/prefill` are the compute kernels;
`engine/program` is CLI/generation/grammar/tokenizer; `serve/` is the
Python HTTP layer (router, handler, engine subprocess management, web UI
assets); `tools/` is conversion and maintenance utilities; `tests/` mirrors
the engine layout.

## Dependency direction (top cross-subsystem edges)

| From | To | Edges |
|---|---|---|
| `tests/kernels` | `engine/kernels` | 683 |
| `tests/models` | `engine/models/qwen4exp` | 624 |
| `engine/models/qwen4exp` | `engine/kernels` | 583 |
| `engine/models/qwen4exp` | `engine/core` | 531 |
| `tools/convert` | `engine/core` | 524 |
| `tests/core` | `engine/core` | 455 |
| `serve/tests` | `serve` | 450 |
| `engine/models/qwen4exp` | `engine/log.hpp` | 371 |
| `serve/tests` | `serve/engine` | 289 |
| `serve/tests` | `engine/core` | 275 |
| `tests/program` | `engine/program` | 250 |
| `tests/models` | `engine/kernels` | 239 |
| `tools/convert` | `serve` | 231 |
| `engine/program` | `engine/core` | 217 |
| `engine/models/inkling2` | `engine/kernels` | 164 |
| `engine/models/hy4flash` | `engine/core` | 163 |
| `tests/models` | `engine/program` | 162 |
| `engine/models/deepseek41` | `engine/kernels` | 160 |
| `tools/convert` | `tools` | 153 |
| `tests/kernels` | `engine/program` | 151 |
| `engine/models/deepseek41` | `engine/core` | 144 |
| `tools` | `serve` | 137 |
| `serve/models` | `serve` | 135 |
| `engine/kernels` | `engine/log.hpp` | 133 |
| `engine/models/inkling2` | `engine/core` | 119 |

## Largest functions

| Function | Location | Lines |
|---|---|---|
| `make_handler` | `serve/handler.py:334` | 1694 |
| `moe_fp4_run_wmma_128_kernel` | `src/prefill/moe_fp4.cu:2745` | 1548 |
| `main` | `tests/models/qwen4exp/kernels/dec_moe_parity.cpp:586` | 1499 |
| `test_all` | `tests/program/grammar_llama_schema_test.cpp:70` | 1477 |
| `main` | `tests/models/qwen4exp/kernels/qsa_parity.cpp:371` | 1250 |
| `run_conversation_cache_test` | `tests/core/conversation_cache_test.cpp:44` | 1233 |
| `run_grammar_guard_test` | `tests/program/grammar_guard_test.cpp:113` | 1224 |
| `main` | `src/program/bench_main.cpp:962` | 1106 |
| `main` | `tests/kernels/sampler_parity.cpp:1249` | 1083 |
| `main` | `tests/kernels/gqa_attn_parity.cpp:181` | 1075 |
| `main` | `tests/models/qwen4exp/kernels/ple_parity.cpp:235` | 933 |
| `main` | `src/models/deepseek41/dspark_parity.cpp:97` | 924 |
| `main` | `tests/models/qwen4exp/kernels/hc_fused_parity.cpp:50` | 922 |
| `main` | `tests/kernels/gqa_window_parity.cpp:143` | 831 |
| `main` | `tests/core/expert_tier_test.cpp:90` | 819 |
| `main` | `tests/kernels/cpu/iq_avx2_test.cpp:496` | 819 |
| `basalt::kernels::union_attn_gfx12_kernel` | `src/models/qwen4exp/kernels/qsa_prompt_union.cu:1433` | 766 |
| `basalt::kernels::gdn_chunk_coop_gfx12_kernel` | `src/kernels/cuda/gdn_prompt.cu:1126` | 764 |
| `basalt::models::ernie55::forward_part` | `src/models/ernie55/session.cpp:3628` | 754 |
| `main` | `tests/models/glm5next/forward_test.cpp:90` | 726 |

## Most connected (callers + callees)

| Function | Location | Callers | Callees |
|---|---|---|---|
| `_TextBuf.append` | `serve/monitor.py:39` | 653 | 2 |
| `ModelFile::range` | `src/core/model_file.cpp:364` | 524 | 2 |
| `basalt::log::error` | `include/basalt/log.hpp:98` | 489 | 3 |
| `basalt::core::items` | `include/basalt/core/loader.hpp:95` | 464 | 0 |
| `basalt::program::serve::rng` | `src/program/serve/batch_plan.hpp:480` | 379 | 0 |
| `move` | `serve/web/monitor.js:259` | 369 | 5 |
| `make_handler` | `serve/handler.py:334` | 0 | 340 |
| `main` | `src/models/deepseek41/dspark_parity.cpp:97` | 0 | 279 |
| `PooledKv::back` | `src/core/pooled_kv.cpp:176` | 235 | 15 |
| `basalt::log::info` | `include/basalt/log.hpp:84` | 232 | 3 |
| `basalt::program::empty` | `include/basalt/program/script_guard.hpp:49` | 206 | 0 |
| `main` | `tests/models/qwen4exp/kernels/qsa_parity.cpp:371` | 0 | 193 |
| `basalt::models::inkling2::any` | `src/models/inkling2/spill.hpp:37` | 188 | 0 |
| `basalt::log::warn` | `include/basalt/log.hpp:91` | 183 | 3 |
| `basalt::core::device_copy` | `include/basalt/core/device_copy.hpp:42` | 156 | 3 |
| `main` | `tests/kernels/gqa_attn_parity.cpp:181` | 0 | 152 |
| `main` | `src/program/bench_main.cpp:962` | 0 | 150 |
| `main` | `tests/models/qwen4exp/kernels/dec_moe_parity.cpp:586` | 0 | 147 |
| `main` | `tests/models/qwen4exp/kernels/hc_fused_parity.cpp:50` | 0 | 145 |
| `basalt::models::qwen4exp::serve::grid` | `src/models/qwen4exp/serve/engine.hpp:354` | 144 | 0 |

## Most called

| Function | Location | Callers |
|---|---|---|
| `_TextBuf.append` | `serve/monitor.py:39` | 653 |
| `ModelFile::range` | `src/core/model_file.cpp:364` | 524 |
| `basalt::log::error` | `include/basalt/log.hpp:98` | 489 |
| `basalt::core::items` | `include/basalt/core/loader.hpp:95` | 464 |
| `basalt::program::serve::rng` | `src/program/serve/batch_plan.hpp:480` | 379 |
| `move` | `serve/web/monitor.js:259` | 369 |
| `PooledKv::back` | `src/core/pooled_kv.cpp:176` | 235 |
| `basalt::log::info` | `include/basalt/log.hpp:84` | 232 |
| `basalt::program::empty` | `include/basalt/program/script_guard.hpp:49` | 206 |
| `basalt::models::inkling2::any` | `src/models/inkling2/spill.hpp:37` | 188 |
| `basalt::log::warn` | `include/basalt/log.hpp:91` | 183 |
| `basalt::core::device_copy` | `include/basalt/core/device_copy.hpp:42` | 156 |
| `basalt::models::qwen4exp::serve::grid` | `src/models/qwen4exp/serve/engine.hpp:354` | 144 |
| `WakeEvent.set` | `serve/engine/process.py:131` | 134 |
| `basalt::core::erase` | `tests/core/layout_check_test.cpp:20` | 118 |

## Risky-function surface (cross-reference SECURITY-REVIEW.md)

Tag counts across all functions: auth=79, entry-point=506, filesystem=1075, gpu-kernel=1829, network=387, parser=897, subprocess=193, test=8176, vendored=32.
Non-test functions per risk tag, with examples:

| Tag | Functions | Examples |
|---|---|---|
| subprocess | 44 | `scripts/ci_serve_tests.py:60`; `serve/config.py:33`; `serve/engine/lifeline.py:88`; `serve/engine/lifeline.py:130`; `serve/engine/lifeline.py:137` |
| network | 100 | `serve/api/documents.py:101`; `serve/api/documents.py:182`; `serve/engine/image_source.py:163`; `serve/engine/image_source.py:190`; `serve/engine/image_source.py:335` |
| auth | 30 | `serve/config.py:196`; `serve/config.py:633`; `serve/handler.py:334`; `serve/handler.py:418`; `serve/handler.py:519` |
| parser | 348 | `include/basalt/artifact/gguf_reader.hpp:553`; `include/basalt/model/adapter.hpp:257`; `include/basalt/model/batch_driver.hpp:68`; `include/basalt/program/request_limits.hpp:78`; `scripts/check_gpu_calls.py:172` |
| filesystem | 418 | `include/basalt/artifact/gguf_reader.hpp:501`; `include/basalt/artifact/gguf_split.hpp:21`; `include/basalt/core/conversation_prefault.hpp:38`; `include/basalt/core/conversation_prefault.hpp:90`; `scripts/check_gpu_calls.py:138` |

The shell-execution and auth findings in `SECURITY-REVIEW.md` live in the
`subprocess`/`auth` sets above (`serve/service.py` `before_load` hook;
`serve/config.py`/`serve/server.py` API-key handling). Pack parsing risk
concentrates in the `parser`-tagged engine functions; only load trusted
packs.

## Dead / unreferenced candidates

6788 non-test, non-entry, non-kernel functions have zero resolved
callers. This is a candidate list, not proof of dead code: virtual
overrides, exported/header-inline APIs, macro or template instantiation,
function-pointer tables, and cross-language entry points all show up here.
By subsystem (top 15):

| Subsystem | Zero-caller functions |
|---|---|
| `engine/kernels` | 982 |
| `engine/models/qwen4exp` | 861 |
| `tools/convert` | 431 |
| `engine/core` | 394 |
| `engine/models/inkling2` | 312 |
| `engine/vision` | 288 |
| `serve` | 272 |
| `engine/models/deepseek41` | 270 |
| `engine/prefill` | 268 |
| `engine/program` | 250 |
| `engine/models/museglimmer` | 226 |
| `engine/models/hy4flash` | 210 |
| `engine/platform` | 201 |
| `serve/models` | 184 |
| `tools` | 183 |

## Duplicated names (possible duplicated logic / per-model copies)

| Name | Definitions |
|---|---|
| `main` | 506 |
| `check` | 229 |
| `__init__` | 213 |
| `setUp` | 101 |
| `run` | 97 |
| `ck` | 90 |
| `BASALT_WRAP` | 77 |
| `warp_sum` | 58 |
| `read` | 54 |
| `generate` | 52 |
| `init` | 51 |
| `tearDown` | 50 |
| `get` | 47 |
| `bytes` | 47 |
| `finish` | 47 |

Per-model-family runtimes under `engine/models/*` intentionally repeat
similarly-named functions; ambiguous call edges are the measurable cost of
that duplication in this graph.

## Error-handling shape

External/unresolved edges (57213) are dominated by
standard-library, CUDA/HIP runtime, and macro calls — the engine checks
runtime return codes inline rather than throwing across kernel boundaries,
while the Python serve layer raises/returns HTTP errors at the handler
boundary. Functions tagged `filesystem`/`parser` are where malformed-input
handling concentrates; see `SECURITY-REVIEW.md` limits.

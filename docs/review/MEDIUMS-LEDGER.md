# Mediums ledger — phase 6

Every Medium finding from the batch files (`docs/review/batch*/`),
enumerated 2027-01-02 against `dev` 18f9e19 (PRs #9-#40 merged; all 89
Highs closed per `HIGHS-LEDGER.md`), with its disposition. Sweep lanes
update the Status column and the counts; the total must always reconcile:
open + already-fixed + fixed in phase 6 = 261 deduped mediums.

Method: headings/bullets carrying a Medium severity were extracted from the
17 findings-bearing batch files and reconciled per file. The same extraction
recovers exactly 89 Highs and 9 Criticals, matching `HIGHS-LEDGER.md` and the
engine-core criticals, which validates the denominator. `FINDINGS.md` themes
and the models-b cross-family patterns are summaries of the items below, not
separate findings, and are not counted again.

Denominator notes (enumerated counts, not the FINDINGS.md table, which is
wrong in the same way its High total was): native-parsing lists 17 Medium /
11 Low (table: 16/12); engine-misc 19/7 (table: 17/9); tests-native-b 8/2
(table: 7/3); tools-ui-build 14 Medium F4-F17 (table: ~12); models-b, left
blank in the table, lists 55 Medium bullets. Two hybrid labels are counted
as Mediums so the sweep cannot miss them: models-a F11 (Low-Medium) and
tests-native-a F4 (MEDIUM-HIGH). Raw medium-labelled items: 262.

Dedupe: 262 raw -> 261 deduped. One exact duplicate merged:
models-b `qwen3_moe/inherited` ("llama_qwen3 findings repeat") is cited on
the llama_qwen3 items it repeats instead of counted separately. The
unchecked-GPU-error pattern items (kernels-b F08/F10, qwen4exp-a F20,
qwen4exp-b F6, models-a F8, tests-native-a F10) stay separate rows because
each names a different subsystem's sites, but one sweep closed all six.

Already-fixed means verified in the current tree during enumeration (file
and line or inventory cited per row), not inferred from a phase summary.
Everything else is left open for its sweep lane to re-verify first: several
open rows were probably narrowed by the pack-bounds, checked-launch,
request-limits or geometry work, and a lane may close a row with evidence
instead of a code change. No AMD GPU here or in CI: cpu tests execute, gpu
tests compile/skip only; no row below claims AMD runtime proof.

## Counts

| | Count |
|---|---|
| Medium-labelled items in batch files | 262 |
| Deduped mediums enumerated | 261 |
| Already fixed (verified in current tree) | 13 |
| Open at phase 6 start | 248 |
| Fixed in phase 6 so far | 78 |
| Open now | 170 |
| Low / Info (count only, out of scope) | 170 low + 14 info = 184 |
| Check: 170 open + 13 already-fixed + 78 fixed | 261 |

By area (deduped / open): serve-core 10/0; serve-engine-models 14/0; convert-a 7/0; convert-b 10/0; native-parsing 17/0; engine-core 26/0; engine-misc 19/19; kernels-a 15/15; kernels-b 13/11; qwen4exp-a 20/19; qwen4exp-b 9/8; models-a 10/9; models-b 54/54; tools-ui-build 14/14; tests-serve 8/8; tests-native-a 7/5; tests-native-b 8/8.

By theme (deduped, one primary theme per row, assigned from the finding title): correctness-robustness 51; bounds-overflow 43; hip-arch 36; concurrency-lifetime 33; pack-parsing 33; silent-fallback 24; tests 23; unchecked-errors 11; security 7.

## Proposed sweep lanes

PR-sized lanes grouped by area/mechanism so files rarely overlap between
lanes; merge sequentially in lane order. Counts are open rows only. A lane
re-verifies each row against current code first (close with evidence if
already fixed), then fixes what remains item by item.

| Lane | Open | Scope |
|---|---:|---|
| L01 | 0 | serve-core (serve/api, router, monitor) — done, 10 fixed |
| L02 | 0 | serve-engine-models (serve/engine, serve/models) — done, 14 fixed |
| L03 | 0 | convert-a + convert-b remaining (tools/convert) — done, 12 fixed |
| L04 | 0 | native-parsing: GGUF/pack_json/tokenizer/grammar arena — done, 8 fixed |
| L05 | 0 | native-parsing: planner/bench/guard/serve contracts — done, 8 fixed |
| L06 | 0 | engine-core 33-45 (HIP shim, conversation store, trace, platform) — done, 13 fixed |
| L07 | 0 | engine-core 46-58 (KV/draft math, cache/arena/peer, load plan) — done, 13 fixed |
| L08 | 13 | engine-misc audio/diffusion/spec/ngram/vision |
| L09 | 6 | engine-misc dense |
| L10 | 15 | kernels-a |
| L11 | 11 | kernels-b + prefill |
| L12 | 11 | qwen4exp-a KV/draft/session |
| L13 | 8 | qwen4exp-a MoE/launch |
| L14 | 8 | qwen4exp-b (PLE/router/MTP) |
| L15 | 9 | models-a (inkling2/deepseek41/hy4flash) |
| L16 | 9 | models-b gemma4 |
| L17 | 12 | models-b nemotron_h/llama_qwen3/qwen3_moe/qwen35 |
| L18 | 8 | models-b glm5next |
| L19 | 8 | models-b ernie55 |
| L20 | 7 | models-b mistral5 |
| L21 | 10 | models-b museglimmer |
| L22 | 14 | tools/UI/build |
| L23 | 13 | tests-serve + tests-native-a |
| L24 | 8 | tests-native-b |
| **Total open** | **183** | |

## serve-core (10 deduped, 0 open)

| ID | Theme | Finding | Source | Status | Disposition |
|---|---|---|---|---|---|
| serve-core 2 | concurrency-lifetime | [security] No API-key rate limiting, delay or lockout | batch1/serve-core-findings.md:29 | fixed | fixed L01: AuthThrottle per-peer 30 failures/60s then 429+Retry-After, success clears, wrong Bearer falls back to x-api-key; serve/tests/test_phase6_l01.py |
| serve-core 3 | security | [security] Own-page control routes pass under DNS rebinding when --allowed-host * is set without a key | batch1/serve-core-findings.md:49 | fixed | fixed L01: _own_page same-host requires a known host name (host_allowed without '*') or an authorized API key; startup warning names the interaction |
| serve-core 4 | correctness-robustness | [memory-safety] Monitor dumps the entire request JSON before truncating it | batch1/serve-core-findings.md:87 | fixed | fixed L01: monitor _bounded_json consumes JSONEncoder.iterencode and stops past CHARS; argument text bounded the same way |
| serve-core 5 | concurrency-lifetime | [concurrency] Router worker thread has no exception guard and is never restarted | batch1/serve-core-findings.md:104 | fixed | fixed L01: router worker loop guarded (fail waiting batch, clear swap, continue); _start_worker checks is_alive and leave() restarts a dead worker |
| serve-core 6 | concurrency-lifetime | [concurrency] Router queue is unbounded and grants are all-at-once | batch1/serve-core-findings.md:150 | fixed | fixed L01: router queue bounded QUEUE_MAX=128 (503 past it); grants capped at generation slots + 32 admission allowance, preserving engine admission-queue semantics |
| serve-core 7 | hip-arch | [concurrency] No cap on HTTP handler threads; refusal drain holds threads | batch1/serve-core-findings.md:167 | fixed | fixed L01: handler threads bounded HANDLER_THREADS_MAX=128 with raw 503 on saturation; refusal drain capped 10s/16MiB |
| serve-core 8 | correctness-robustness | [memory-safety] PDF document cache is entry-counted, not byte-budgeted | batch1/serve-core-findings.md:194 | fixed | fixed L01: PDF cache byte-budgeted (128MiB extracted, LRU, oversize not kept) and single-flight per document |
| serve-core 9 | concurrency-lifetime | [performance] Tokenize/detokenize/template/count routes bypass the turn queue and model load | batch1/serve-core-findings.md:225 | fixed | fixed L01: tokenize/detokenize/template/count/tokencount share a 4-place semaphore; text capped 4Mi chars, token ids 1Mi, template/count strings walked and capped |
| serve-core 10 | correctness-robustness | [memory-safety] Request images are fully read into RAM before the waiting-bytes budget is checked | batch1/serve-core-findings.md:271 | fixed | fixed L01: media waiting-bytes reserved per item as read (refuse before reading the rest), repeated source held once, 128 items/request cap |
| serve-core 11 | concurrency-lifetime | [concurrency] run() accounting runs under status_lock, including a disk write; an accounting error wedges status | batch1/serve-core-findings.md:305 | fixed | fixed L01: run/run_raw accounting guarded, busy/live cleanup in finally, totals snapshot under lock with disk write + done lines after it |

## serve-engine-models (14 deduped, 0 open)

| ID | Theme | Finding | Source | Status | Disposition |
|---|---|---|---|---|---|
| serve-engine-models F01 | security | [security] Video options interpolated unsanitised into the ENCV protocol line | batch1/serve-engine-models-findings.md:8 | fixed | fixed L02: video_words allowlist {fps,max_frames,max_tokens} typed/range-checked; protocol paths with whitespace/control refused in vision and engine encode paths; serve/tests/test_phase6_l02.py |
| serve-engine-models F02 | concurrency-lifetime | [security] _send and direct stdin writes have no newline-injection guard and inconsistent locking | batch1/serve-engine-models-findings.md:27 | fixed | fixed L02: _send refuses newline/CR; GENT/GEN, STOP and QUIT writes under wlock; embeddings path validated as one protocol word; serve/tests/test_phase6_l02.py |
| serve-engine-models F03 | concurrency-lifetime | [concurrency] Vision lock held across the whole encode (up to 300 s) | batch1/serve-engine-models-findings.md:50 | fixed | fixed L02: separate encode_lock; cache lock only for pin/check/publish, encode outside it (Vision and EngineVision); serve/tests/test_phase6_l02.py |
| serve-engine-models F04 | correctness-robustness | [correctness] Vision.read counts a repeated source once toward the request byte cap | batch1/serve-engine-models-findings.md:71 | fixed | fixed L02: Vision.read counts each occurrence toward IMAGE_REQUEST_BYTES before appending; serve/tests/test_phase6_l02.py |
| serve-engine-models F05 | correctness-robustness | [error-handling] Malformed READY/INFO during start leaks a running engine and the narrator | batch1/serve-engine-models-findings.md:119 | fixed | fixed L02: malformed INFO/READY is a failed start with child kill/wait, pump join, stream/log close (no leaked engine/narrator); serve/tests/test_phase6_l02.py |
| serve-engine-models F06 | concurrency-lifetime | [memory-safety] Engine-reported batch_slots is trusted for unbounded allocation; pump queues and lines are unbounded | batch1/serve-engine-models-findings.md:140 | fixed | fixed L02: batch_slots validated 0..1024 else failed start; pump queues bounded 4096; engine/vision lines capped 1MiB with tail dropped; serve/tests/test_phase6_l02.py |
| serve-engine-models F07 | concurrency-lifetime | [concurrency] _vram_command/_encode consume and discard unrelated reply lines | batch1/serve-engine-models-findings.md:163 | fixed | fixed L02: pump routes VRAM/ENC replies (and ERR while a VRAM command is outstanding) to reply_q; a timeout retires the engine so no stale reply survives; serve/tests/test_phase6_l02.py |
| serve-engine-models F08 | correctness-robustness | [error-handling] sleep() leaves the engine cache down if ram_check raises; wake() state on EngineDied | batch1/serve-engine-models-findings.md:211 | fixed | fixed L02: post-SLEEP failure attempts WAKE before re-raising; wake treats EngineDied like ValueError and retires the engine; serve/tests/test_phase6_l02.py |
| serve-engine-models F09 | concurrency-lifetime | [concurrency] _bounded spawns an unbounded daemon thread per read; timeouts leak threads and buffers | batch1/serve-engine-models-findings.md:244 | fixed | fixed L02: bounded-read semaphore (32); a timed-out read thread keeps its place until it ends, saturation refuses; serve/tests/test_phase6_l02.py |
| serve-engine-models F10 | security | [security] Tool names and parameter keys interpolated into call markup without escaping (all dialects) | batch1/serve-engine-models-findings.md:286 | fixed | fixed L02: tool/parameter names validated centrally (no whitespace/quotes/angle/structural chars) in tool lists, schemas and call history; structural close tags added to literal-tag escaping; serve/tests/test_phase6_l02.py |
| serve-engine-models F11 | bounds-overflow | [memory-safety] Gemma4 _value recurses on nested arrays/objects with no depth cap; float overflow emits Infinity | batch1/serve-engine-models-findings.md:316 | fixed | fixed L02: Gemma4 _value depth cap 64 (ValueError, not RecursionError); non-finite numbers refused, allow_nan=False on emission; serve/tests/test_phase6_l02.py |
| serve-engine-models F12 | bounds-overflow | [correctness] parse_xslot accepts malformed accept tuples that crash _slot; counts/slots unvalidated | batch1/serve-engine-models-findings.md:346 | fixed | fixed L02: parse_xslot requires exactly accepted/offered pairs, slot in range, counts non-negative, bounded accept list; serve/tests/test_phase6_l02.py |
| serve-engine-models F13 | correctness-robustness | [memory-safety] parse_l3 expands ranges without bound | batch1/serve-engine-models-findings.md:371 | fixed | fixed L02: parse_l3 range/total expansion capped (8192), lo<=hi; parse_cards rejects negative/non-finite/empty-bus entries; serve/tests/test_phase6_l02.py |
| serve-engine-models F14 | correctness-robustness | [performance] Start-failure log reads are unbounded; narrator re-reads a newline-less log every 50 ms | batch1/serve-engine-models-findings.md:397 | fixed | fixed L02: start hint/error log reads bounded to 1MiB tail; narrator chunk-capped, truncation resets position, huge newline-less line skipped; serve/tests/test_phase6_l02.py |

## convert-a (7 deduped, 0 open)

| ID | Theme | Finding | Source | Status | Disposition |
|---|---|---|---|---|---|
| convert-a F-02 | pack-parsing | MTP manifest / undo state path traversal and index injection | batch2/convert-a-findings.md:18 | already-fixed: phase 3 stage 3 converter integrity: path_guard containment at MTP manifest/undo joins; FINDINGS theme 7 (9/9), tools/convert/path_guard.py + test_converter_integrity.py in tree | — (closed) |
| convert-a F-03 | pack-parsing | safetensors header validation does not tie shape/dtype to byte extent (most loaders) | batch2/convert-a-findings.md:31 | fixed | fixed L03: validate_safetensors_header ties dtype/shape to exact byte extent, non-overlap, in-file bounds; central reader plus flux/kokoro/qwen3_tts/glm5next use it; tools/convert/test_converter_integrity.py |
| convert-a F-04 | correctness-robustness | mtp_fetch: remote index controls local filenames and URLs | batch2/convert-a-findings.md:49 | already-fixed: phase 3 stage 3: mtp_fetch validates remote names/URLs, https off localhost; FINDINGS theme 7, test_mtp_fetch.py in tree | — (closed) |
| convert-a F-05 | silent-fallback | mtp_fetch silently drops hash verification when pinned revision 404s (refines SECURITY-REVIEW.md) | batch2/convert-a-findings.md:62 | already-fixed: phase 3 stage 3: mtp_fetch fails closed on pinned-revision 404 (--allow-unpinned opt-in only); verified tools/convert/mtp_fetch.py:169-183 | — (closed) |
| convert-a F-06 | correctness-robustness | mtp_fetch reads unbounded response bodies into memory | batch2/convert-a-findings.md:76 | already-fixed: phase 3 stage 3: mtp_fetch bounds response reads; FINDINGS theme 7, test_mtp_fetch.py in tree | — (closed) |
| convert-a F-08 | hip-arch | fp4q_cuda: unchecked dimensions reach ctypes/CUDA; kernel-side overflow and freed-pointer reuse | batch2/convert-a-findings.md:104 | fixed | fixed L03: fp4q rows/cols/size/gs validated in Python before ctypes; CUDA side overflow/grid checks, pointers+cap reset on alloc failure (GPU runtime unproven, no CUDA here); tools/convert/test_converter_integrity.py |
| convert-a F-13 | pack-parsing | llama_qwen3 / qwen3_moe / nemotron_h / flux-family: unmapped and duplicate tensors silently dropped or overwritten, no completeness check | batch2/convert-a-findings.md:177 | fixed | fixed L03: llama_qwen3/qwen3_moe/nemotron_h refuse unmapped tensors (rotary inv_freq allowlisted), duplicate mapped/GGUF names refused, token_embd/output_norm/layer completeness; nemotron staged publish, F16 preserved, meta type name+id; flux-family collect-all with duplicate refusal; tools/convert/test_converter_integrity.py |

## convert-b (10 deduped, 0 open)

| ID | Theme | Finding | Source | Status | Disposition |
|---|---|---|---|---|---|
| convert-b B-02 | pack-parsing | silent corruption — zimage drops unmapped tensors, no completeness check | batch2/convert-b-findings.md:28 | fixed | fixed L03: zimage refuses unmapped DiT/VAE tensors (VAE encoder/quant_conv explicit drop), completeness needs x_emb/final_proj/conv_in/conv_out; tools/convert/test_converter_integrity.py |
| convert-b B-03 | pack-parsing | path traversal — checkpoint `weight_map` paths escape the component/checkpoint directory | batch2/convert-b-findings.md:39 | already-fixed: phase 3 stage 3: weight_map paths contained via path_guard at every converter loader; verified imports/calls in tools/convert/checkpoint*.py | — (closed) |
| convert-b B-04 | pack-parsing | pack writing — stq_pack verifies after publishing; base sections copied without SHA check | batch2/convert-b-findings.md:55 | fixed | fixed L03: stq_pack verifies staged partial before publish; every copied base section SHA-checked against base header; tools/convert/test_converter_integrity.py |
| convert-b B-05 | pack-parsing | silent corruption — engram tensor entry copied without validating offset/bytes/section | batch2/convert-b-findings.md:72 | fixed | fixed L03: engram tensor entry validated section=engram, offset/bytes inside section, shape sane, before writing; tools/convert/test_converter_integrity.py |
| convert-b B-06 | pack-parsing | verifier soundness — verify_pack negative offsets wrap instead of failing | batch2/convert-b-findings.md:85 | fixed | fixed L03: verify_pack bounds-checks dense/meta/mtp placements (section exists, integer non-negative offset/bytes, inside section) via bad() before slicing; tools/convert/test_converter_integrity.py |
| convert-b B-07 | pack-parsing | robustness — verify_pack parsers crash on malformed layout/index; v8 layout lines unparseable | batch2/convert-b-findings.md:103 | fixed | fixed L03: parse_layout/parse_index defensive (empty/short/duplicate/negative rows are problems); v8 e-rows parsed and reported not GGUF-verifiable instead of crashing; tools/convert/test_converter_integrity.py |
| convert-b B-08 | bounds-overflow | unchecked shapes — qwen4moe_spec validation gaps | batch2/convert-b-findings.md:118 | fixed | fixed L03: qwen4moe_spec typed int/float parsing (no bool/truncation/NaN), positivity before division, layer_types/ple ids typed+unique, ple rows split over parts, is_qsa/mixer kind bounds; tools/convert/test_converter_integrity.py |
| convert-b B-09 | silent-fallback | silent corruption — stq rate/window unchecked, wraps to wrong codebook row | batch2/convert-b-findings.md:137 | fixed | fixed L03: stq pair/spec1 rate and window validated (StqError), no codebook wrap; tools/convert/test_converter_integrity.py |
| convert-b B-10 | silent-fallback | silent corruption — router matching has no margin; bias_vl check skippable | batch2/convert-b-findings.md:152 | fixed | fixed L03: router match requires best/second-best cosine margin; bias/bias_vl presence mismatch refuses instead of skipping; tools/convert/test_converter_integrity.py |
| convert-b B-11 | pack-parsing | unchecked offsets — parse_stq_layer aliasing/negative offsets; plan geometry unchecked | batch2/convert-b-findings.md:166 | fixed | fixed L03: parse_stq_layer slice bounds + pairwise non-overlap, missing tensors named, rate/geometry positivity, coda split validated against layer count; tools/convert/test_converter_integrity.py |

## native-parsing (17 deduped, 0 open)

| ID | Theme | Finding | Source | Status | Disposition |
|---|---|---|---|---|---|
| native-parsing F-04 | pack-parsing | Virtual GGUF registry: unsynchronized, path-keyed, stale-view risk | batch2/native-parsing-findings.md:60 | fixed | fixed L04: registry mutex + canonical-path key + size/mtime identity stamped at registration, stale view refused at open; gguf_reader_test (spelling, concurrent register/open, stale) |
| native-parsing F-06 | bounds-overflow | JSON scanner integer overflow (feeds tokenizer and guard) | batch2/native-parsing-findings.md:65 | already-fixed: phase 4 theme 4: JSON scanner integer overflow refused; verified include/basalt/program/json_scan.hpp:85 overflow guard | — (closed) |
| native-parsing F-07 | pack-parsing | pack_json: double→int UB and textual array extraction | batch2/native-parsing-findings.md:70 | fixed | fixed L04: pack_json int_value/int_saturating checked casts (model copies in ernie55/hy4flash/inkling2 routed through them), int_array anchored to a real member outside strings, errno checked, output cleared on failure; gguf_reader_test |
| native-parsing F-08 | pack-parsing | pack_json `tensor_layer` signed overflow from tensor name | batch2/native-parsing-findings.md:75 | fixed | fixed L04: tensor_layer accumulates capped in int64 (pack_json + deepseek41/ernie55/hy4flash copies), blk.9999999999.x is no layer; gguf_reader_test |
| native-parsing F-09 | bounds-overflow | Tokenizer `token_bytes(id)` unchecked, contrary to its contract | batch2/native-parsing-findings.md:80 | fixed | fixed L04: token_bytes bounds-checked, empty for id without a token; tokenizer_test |
| native-parsing F-10 | correctness-robustness | Tokenizer load state: partial/stale state, duplicate ids, merge-table assumption | batch2/native-parsing-findings.md:85 | fixed | fixed L04: failed load clears all state incl. literals (loaded() false), duplicate vocab keys/ids refused, negative token type refused, find_merge/encode_plain guards (no pre-tokenizer, out-of-range/uncovered pieces, >2^31 text); tokenizer_test |
| native-parsing F-12 | correctness-robustness | Grammar arena growth and vocab-trie 32-bit limits | batch2/native-parsing-findings.md:89 | fixed | fixed L04: arena budget (262144 nodes/65536 sets/4M set elems/1M overflow entries) disables grammar with one log line, budget_exhausted(); Vocab refuses >1MiB token / >256MiB total; grammar_test right-recursive + vocab caps |
| native-parsing F-13 | correctness-robustness | JSON-schema conversion: $ref recursion and quadratic/exponential blowups | batch2/native-parsing-findings.md:93 | fixed | fixed L04: schema build depth 256 + 100k nodes, collect_variants capped 256, visit_pattern journaled rollback (no map snapshot), optional-property rest rules iterative, not_strings length caps, generated-rule budget 100k/64MiB; grammar_schema_test ($defs chain, 5000 optional, nested unions) |
| native-parsing F-15 | concurrency-lifetime | GPU trace read allocates from header before proving file length | batch2/native-parsing-findings.md:99 | fixed | fixed L04: trace read proves exact file length before allocating, failed read leaves caller untouched, trailing bytes refused, compare shape-checked, record shape bounded; gpu_check_test wired into CI |
| native-parsing F-16 | pack-parsing | Memory/peer planner arithmetic on pack-declared sizes | batch2/native-parsing-findings.md:103 | fixed | fixed L05: saturating planner arithmetic (tier_policy sat_add/sat_mul/round256) across plan_tier/plan_tier_card/plan_split/plan_peers/split_cut/deal_experts/split_by_bytes, shares finite/positive or equal fallback, layer counts capped 100000 for quadratic DPs, per-peer reserves honoured in block+expert deals, deal outputs range-checked before indexing, largest_context step validated; multi_gpu_test wired into CI |
| native-parsing F-17 | correctness-robustness | PPL gate crafted base header | batch2/native-parsing-findings.md:107 | fixed | fixed L05: base header proven against file size (__int128) before allocating, checked chunk/row offsets, stream ids range-checked before narrowing, stream vocab separate from base vocab, token() bounds-checked, configure frozen at first get under mutex; ppl_gate_test + ppl_gate_crafted_test wired into CI |
| native-parsing F-18 | correctness-robustness | Bench KLD base allocation and temp-path handling | batch2/native-parsing-findings.md:111 | fixed | fixed L05: bench_guards.hpp - KLD header proven against file before allocating, plan-answer quality_flags allowlisted {--spec,--adapt-swaps,--peer-adapt-swaps,--resident-experts} (injected --model dropped with value), scratch/plan dirs exclusively created under unpredictable names (pre-created symlink never followed/removed), empty prefill body refused; bench_guards_test wired into CI |
| native-parsing F-19 | hip-arch | Path traversal via model/architecture strings | batch2/native-parsing-findings.md:116 | fixed | fixed L05: path_component.hpp sanitize/validate one component - community slug sanitized (../../x stays in runs/), write atomic via rename with symlink refusal, fixtures_for arch and profile_key arch must be one valid component or are ignored; community_row_test wired into CI |
| native-parsing F-20 | pack-parsing | Quality suite safetensors header: recursion + shape overflow | batch2/native-parsing-findings.md:122 | fixed | fixed L05: skip_json depth cap 64, shape dims capped 16, shape product checked in __int128 against payload, duplicate tensor/metadata/model/tensor-info keys refused, trailing header garbage refused, I64->I32/U8 truncation refused; quality_suite_test wired into CI |
| native-parsing F-26 | concurrency-lifetime | Guard/script globals and caller contracts | batch2/native-parsing-findings.md:127 | fixed | fixed L05: reply/tool form globals mutex + snapshot-by-value, Guard scan/refine argument validation (n_in clamped to capacity), null-vocab guards (is_end/feed/mask/begin), decode_pack_bytes negative type + duplicate id/text refused, Vocab oversize throw converted to err; ScriptVocab build swaps under mutex and clears bias cache, combined_bias hard ban wins over +inf/NaN, check_window argument validation; grammar_tests + script_guard_test wired into CI |
| native-parsing F-32 | correctness-robustness | Serve internal contracts: trusted counts/pointers across phases | batch2/native-parsing-findings.md:131 | fixed | fixed L05: spells_the_prompt/shared_start validate k/pointers, tail-role scan bounds i+1<n, keep_check prompt_cache<=0 keeps nothing + victim bounds, slot_turn_checkpoint slot/victim bounds (all-protected keeps extra), trim_check_pool victim bounds + __int128 pool compare, complete() null finish + fresh clamped, checkpoint_at to<=prompt size, decode_loop validates fold_p0/row_cap/T/TB/accepted against buffers, slot_ck reacquired by index+ids after make_room/park_current; program_header_tests wired into CI |
| native-parsing F-33 | concurrency-lifetime | Session engine async/lifetime edges | batch2/native-parsing-findings.md:135 | fixed | fixed L05: prompt_sfx task owns a copy of the ids (finish ordering no longer load-bearing), session/slot_session/set_active/set_slot_sampling index-guarded, prepare_image n<=ids.size + embedding header rows/width capped, ENC input capped 64MiB + at most 64 images + symlink/dir output refused (protocol writer is the trusted front-end owning GEN/QUIT on the same pipe; output confinement beyond symlink refusal would break legitimate temp paths) |

## engine-core (26 deduped, 13 open)

| ID | Theme | Finding | Source | Status | Disposition |
|---|---|---|---|---|---|
| engine-core 33 | correctness-robustness | Stream priority, cache hints, nanosleep and directed rounding are approximated | batch3/engine-core-findings.md:1232 | fixed | fixed L06: directed rounding implemented (directed_rounding.hpp, residual-step method, fesetround-checked in engine_core_mediums_test); __ldcs/__stcs nontemporal, __ldcg/__ldcv volatile; __nanosleep scaled/capped; high-priority stream downgrade documented as deliberate divergence at the shim (idle-clock fault), not silent |
| engine-core 34 | correctness-robustness | Warp sync/reduce/shuffle masks are ignored or assume 32 lanes | batch3/engine-core-findings.md:1279 | fixed | fixed L06: reduce_* mask-correct (full-mask xor tree, partial mask reads mask lanes directly); shuffle widths validated; DPP xor path exact for partial masks; __syncwarp documented stronger-than-CUDA whole-wave barrier |
| engine-core 35 | correctness-robustness | cuBLAS math mode setter returns success while ignoring mode | batch3/engine-core-findings.md:1326 | fixed | fixed L06: cublasSetMathMode returns HIPBLAS_STATUS_NOT_SUPPORTED for non-default modes; only default callers exist in tree |
| engine-core 36 | hip-arch | Peer tile path disabled on HIP | batch3/engine-core-findings.md:1339 | fixed | fixed L06: HIP peer tile path stays q8_1 (tile kernels are Blackwell-only) but now logs once when a tile-eligible layout takes it; enabling needs AMD runtime row-equality proof (docs/testing-amd.md) |
| engine-core 37 | hip-arch | HIP device acceptance broader than compiled targets | batch3/engine-core-findings.md:1370 | fixed | fixed L06: exact gfx arch acceptance vs compiled list (cuda_cc hip_arch_in_list, GpuCard.arch from gcnArchName, device_info exact check naming actual vs compiled); major/minor check narrowed to compiled families; gpu_select_test + engine_core_mediums_test |
| engine-core 38 | hip-arch | Allocator granule model is CUDA-specific | batch3/engine-core-findings.md:1415 | fixed | fixed L06: allocator model backend-parameterized (device_malloc_bytes; HIP model named an upper bound, not a measurement, pending AMD allocation sweep), saturating rounding and caller sums/products |
| engine-core 39 | correctness-robustness | Conversation store hashes are non-cryptographic and file identity is sampled | batch3/engine-core-findings.md:1433 | fixed | fixed L06: model identity is full-file SHA-256 truncated (no sampling); conversation/part keys and header/table hashes SHA-256 truncated, format bumped to 3; filename/header binding verified at open; payload block hashes remain XXH64 corruption checks. Residual: a writable cache dir can still forge a self-consistent file (no keyed MAC); identity cost is one full model read at startup |
| engine-core 40 | correctness-robustness | Conversation store GC can delete parts used by another process | batch3/engine-core-findings.md:1478 | fixed | fixed L06: cross-process directory lock (flock/LockFileEx) over index/GC/drop/publish/load-open sections; all GC paths use the 60 s orphan-age grace; young invalid/missing-part files are skipped, not deleted. Residual: a process paused past the grace mid-publish can still lose a part; the load then fails closed and drops the entry |
| engine-core 41 | concurrency-lifetime | Trace JSON does not escape reason/site and tmp name is predictable | batch3/engine-core-findings.md:1525 | fixed | fixed L06: chrome_json escapes reason/site/thread names; dump tmp is random-suffix exclusively created, synced before rename, directory synced after; trace_recorder_test + platform_file_write_test |
| engine-core 42 | concurrency-lifetime | Linux pin_thread_to_cpus uses CPU_SET without bounds | batch3/engine-core-findings.md:1570 | fixed | fixed L06: Linux pin_thread_to_cpus validates joinable/non-empty/[0,CPU_SETSIZE); platform_cpu_test |
| engine-core 43 | correctness-robustness | Windows DirectFile drain can return with inflight IO | batch3/engine-core-findings.md:1598 | fixed | fixed L06: Windows DirectFile drain returns failure with IO outstanding and close quarantines (leaks) handles/Reqs instead of resetting inflight; destructor leaks quarantined state. Windows runtime unproven; direct_file_async_test on Windows per docs/testing-amd.md |
| engine-core 44 | silent-fallback | Windows MappedFile maps whole file and prefetch/release no-op | batch3/engine-core-findings.md:1645 | fixed | fixed L06: Windows MappedFile maps the requested window at allocation granularity (region_bytes observable), prefetch via PrefetchVirtualMemory, release drops whole pages from the working set and reports them; mapped_file_test. Windows runtime unproven |
| engine-core 45 | bounds-overflow | Tier policy helpers trust negative/overflow inputs | batch3/engine-core-findings.md:1690 | fixed | fixed L06: tier_policy helpers clamp/saturate negative, NaN/inf and overflow inputs (count_use, crosses, repeat_miss, unified_*, place_of_rank, split_layers/owner_of, uniform_peer_slots, split_by_bytes size cap, local_slot, layer_slots bulk distribution, bus counts/shares, peer_groups, pieces, grow/holds_exact, pick_victim); tier_policy_test |
| engine-core 46 | bounds-overflow | KV floor size/fit arithmetic can overflow or underflow | batch3/engine-core-findings.md:1735 | fixed | fixed L07: kv_floor_size/fit/kv_pages saturate (slots*context in __int128, negative non-full floor holds nothing, first-conversation swap saturates); engine_core_mediums_test |
| engine-core 47 | bounds-overflow | Draft cumulative helpers divide/index without guards | batch3/engine-core-findings.md:1780 | fixed | fixed L07: draft helpers guard NaN/negative/null and zero/non-finite costs (acc bin, keep, log-odds clamp, adapt/window/skip fallbacks); engine_core_mediums_test |
| engine-core 48 | bounds-overflow | Weight map can stall on zero-byte trailing part; tally note unchecked | batch3/engine-core-findings.md:1825 | fixed | fixed L07: weight_map_build skips zero-byte trailing parts without spinning, cell/home arithmetic in __int128, tally note bounds-checked and saturating, open caps pair count; engine_core_mediums_test |
| engine-core 49 | concurrency-lifetime | FileReads reopen/start can overwrite live batch/thread | batch3/engine-core-findings.md:1870 | fixed | fixed L07: FileReads reopen refused, start waits for the live batch and refuses with no reader, worker copies its batch, started_ atomic, blob range/dst validated; engine_core_mediums_test |
| engine-core 50 | concurrency-lifetime | host_alloc frees held block before allocation success | batch3/engine-core-findings.md:1915 | fixed | fixed L07: host_alloc restores the held reservation when the pinned allocation is refused, null out-pointer refused, host_plan emplace failure frees, byte totals saturate; engine_core_mediums_test |
| engine-core 51 | concurrency-lifetime | Trace rings can be replaced while producers push | batch3/engine-core-findings.md:1955 | fixed | fixed L07: trace ring table is atomic per lane, enable-once under a mutex (re-enable replaces nothing), Ring size clamped; engine_core_mediums_test |
| engine-core 52 | correctness-robustness | RAM pin accounting/failure propagation gaps | batch3/engine-core-findings.md:1987 | fixed | fixed L07: RAM pin locked accounting clamped to the asked span, null base refused, alias-failure error captured, unregister failures logged (QUIET), ram_padded/alloc_ram and span totals saturate; engine_core_mediums_test |
| engine-core 53 | unchecked-errors | Device benchmark ignores copy/sync/free failures | batch3/engine-core-findings.md:2032 | fixed | fixed L07: device benchmark returns 0 (unmeasured) on any copy/sync/record/elapsed failure with cleanup and device restore always run and checked; device_memory/devices_allocate check free and restore; engine_core_mediums_test |
| engine-core 54 | concurrency-lifetime | Cache budget/lock accounting can exceed or leak | batch3/engine-core-findings.md:2077 | fixed | fixed L07: make_room returns the room actually made, refresh_park bounds-checked, shared-range locks recorded per lock and all handed back, accounting saturates (note_hit was already bounds-checked); engine_core_mediums_test |
| engine-core 55 | correctness-robustness | Arena close leaves pinned/dev-slice state stale | batch3/engine-core-findings.md:2122 | fixed | fixed L07: arena close clears dev slices/pinned/note/rate, pinned/device_alias/resident/blob bounds-check layer without overflow; engine_core_mediums_test |
| engine-core 56 | concurrency-lifetime | Peer close/wake ordering and wake thread assignment hazards | batch3/engine-core-findings.md:2167 | fixed | fixed L07: peer close raises before joining the wake thread, wake joins a previous thread before assigning, wake_failed atomic, close cleanup checked and state cleared; engine_core_mediums_test |
| engine-core 57 | correctness-robustness | LoadPlan append/to_host trusts file index and ranges | batch3/engine-core-findings.md:2214 | fixed | fixed L07: LoadPlan append/append_reusing snapshot (self-append safe) and drop bad file indices, to_host moves only wholly-inside items, merge/count/conversion arithmetic saturates, run validates ranges/devices (file/destination validation already present); engine_core_mediums_test |
| engine-core 58 | concurrency-lifetime | Global hc8/hc_fp8 tables return pointers without synchronization | batch3/engine-core-findings.md:2259 | fixed | fixed L07: hc8/hc_fp8 tables are immutable shared snapshots under a mutex, find/all hand out shared handles, hc_fp8_read builds aside and publishes whole; engine_core_mediums_test |

## engine-misc (19 deduped, 19 open)

| ID | Theme | Finding | Source | Status | Disposition |
|---|---|---|---|---|---|
| engine-misc F-AUDIO-2 | correctness-robustness | WAV decode resample amplification, no duration cap | batch3/engine-misc-findings.md:76 | open | L08 |
| engine-misc F-DIFF-2 | hip-arch | diffusion kernels silently no-op / stale output on unsupported shapes; wave32 assumption | batch3/engine-misc-findings.md:82 | open | L08 |
| engine-misc F-DIFF-3 | correctness-robustness | scheduler/flux clamp lo>hi UB and NaN schedules | batch3/engine-misc-findings.md:89 | open | L08 |
| engine-misc F-SPEC-2 | correctness-robustness | DraftCtx alignment/vocab edges | batch3/engine-misc-findings.md:95 | open | L08 |
| engine-misc F-SPEC-4 | silent-fallback | draft_vocab unbounded read, chunk<=0 div-zero, silent empty | batch3/engine-misc-findings.md:101 | open | L08 |
| engine-misc F-SPEC-5 | correctness-robustness | draft_policy accounting poisonable by out-of-range/NaN/inf inputs | batch3/engine-misc-findings.md:107 | open | L08 |
| engine-misc F-SPEC-6 | correctness-robustness | suffix_drafter capacity/history growth | batch3/engine-misc-findings.md:112 | open | L08 |
| engine-misc F-NGRAM-1 | silent-fallback | ple_reader issue() when not open silently zero-fills and completes | batch3/engine-misc-findings.md:117 | open | L08 |
| engine-misc F-NGRAM-2 | bounds-overflow | ticket id wrap collision | batch3/engine-misc-findings.md:122 | open | L08 |
| engine-misc F-NGRAM-3 | correctness-robustness | close/duplicate-completion lifecycle | batch3/engine-misc-findings.md:128 | open | L08 |
| engine-misc F-VIS-2 | correctness-robustness | decode_image max_pixels not rechecked after load | batch3/engine-misc-findings.md:133 | open | L08 |
| engine-misc F-VIS-3 | silent-fallback | video decode silent truncation and CPU DoS shape | batch3/engine-misc-findings.md:139 | open | L08 |
| engine-misc F-VIS-4 | correctness-robustness | vision kernel launchers validate nothing | batch3/engine-misc-findings.md:145 | open | L08 |
| engine-misc F-DENSE-1 | pack-parsing | Geometry::check incomplete; make_model trusts weights/options | batch3/engine-misc-findings.md:151 | open | L09 |
| engine-misc F-DENSE-2 | bounds-overflow | scratch size math wraps; only last arena pointer checked | batch3/engine-misc-findings.md:157 | open | L09 |
| engine-misc F-DENSE-5 | silent-fallback | block draft_batch skips kv_back; tree compaction drops planes | batch3/engine-misc-findings.md:163 | open | L09 |
| engine-misc F-DENSE-6 | correctness-robustness | prompt split assumes kChunk scratch; kv format gaps; stopped read state | batch3/engine-misc-findings.md:169 | open | L09 |
| engine-misc F-DENSE-7 | correctness-robustness | graph capture bakes pointers/positions; entry ranges trusted | batch3/engine-misc-findings.md:175 | open | L09 |
| engine-misc F-DENSE-8 | correctness-robustness | session state reset/restore partiality | batch3/engine-misc-findings.md:182 | open | L09 |

## kernels-a (15 deduped, 15 open)

| ID | Theme | Finding | Source | Status | Disposition |
|---|---|---|---|---|---|
| kernels-a F8. | hip-arch | PDL CUDA launch failure: no fallback launch | batch4/kernels-a-findings.md:69 | open | L10 |
| kernels-a F9. | silent-fallback | Non-x86 MXFP4 row stubs silently do nothing | batch4/kernels-a-findings.md:75 | open | L10 |
| kernels-a F10. | correctness-robustness | MappedSegs::add writes past fixed arrays | batch4/kernels-a-findings.md:81 | open | L10 |
| kernels-a F11. | correctness-robustness | Q80P row_dot reduces uninitialized accumulators for NB < 32 | batch4/kernels-a-findings.md:87 | open | L10 |
| kernels-a F12. | concurrency-lifetime | Doorbell spin may never check abort | batch4/kernels-a-findings.md:93 | open | L10 |
| kernels-a F13. | concurrency-lifetime | for_each_token_slice hangs on non-positive block columns; block_reduce_sum repeat-call race | batch4/kernels-a-findings.md:99 | open | L10 |
| kernels-a F14. | concurrency-lifetime | Head-proxy helpers assume exact block sizes and pre-zeroed state | batch4/kernels-a-findings.md:105 | open | L10 |
| kernels-a F15. | hip-arch | GDN commit: CUDA truncates n>MAXT, HIP does not; negative c unchecked | batch4/kernels-a-findings.md:111 | open | L10 |
| kernels-a F16. | hip-arch | i8p packed layout is architecture-dependent with no tag | batch4/kernels-a-findings.md:117 | open | L10 |
| kernels-a F17. | hip-arch | GGML assert-only contracts: release builds truncate and ignore multi-row work | batch4/kernels-a-findings.md:124 | open | L10 |
| kernels-a F18. | correctness-robustness | ggml_quantize_chunk / ggml_row_size argument handling | batch4/kernels-a-findings.md:130 | open | L10 |
| kernels-a F19. | bounds-overflow | Quantizer float-to-int casts overflow on inf/NaN; nearest_int range assert-only | batch4/kernels-a-findings.md:136 | open | L10 |
| kernels-a F20. | hip-arch | act_quant_q8_1 is unconditionally AVX-512; fixed-width overflow | batch4/kernels-a-findings.md:142 | open | L10 |
| kernels-a F21. | bounds-overflow | CPU table/dispatch helpers index unchecked and return zero tables | batch4/kernels-a-findings.md:148 | open | L10 |
| kernels-a F22. | hip-arch | Shared-memory sizing assumes CUDA limits (99 KiB) in code with HIP paths | batch4/kernels-a-findings.md:154 | open | L10 |

## kernels-b (13 deduped, 11 open)

| ID | Theme | Finding | Source | Status | Disposition |
|---|---|---|---|---|---|
| kernels-b F08 | unchecked-errors | unchecked errors, shared memory — `cudaFuncSetAttribute` result ignored, "done" flag set anyway (family) | batch4/kernels-b-prefill-findings.md:93 | already-fixed: phase 3 checked-launch sweep: cudaFuncSetAttribute results checked (e.g. BASALT_GPU_CHECK in gdn_window.cu), flag set only after success; scripts/gpu_call_baseline.json is {} (lint zero) | — (closed) |
| kernels-b F09 | hip-arch | shared memory — 61 KiB dynamic LDS launched with no opt-in and no launch check | batch4/kernels-b-prefill-findings.md:106 | open | L11 |
| kernels-b F10 | unchecked-errors | unchecked errors — public launch entries with no error check anywhere in the function (family) | batch4/kernels-b-prefill-findings.md:113 | already-fixed: phase 3 checked-launch sweep: every subsystem zero bare/unchecked launches, baseline {} enforced in CI (checked-launch-inventory.md) | — (closed) |
| kernels-b F11 | bounds-overflow | launch config overflow — token/row counts in `grid.y`/`grid.z`, int64 counts cast to grid.x | batch4/kernels-b-prefill-findings.md:126 | open | L11 |
| kernels-b F12 | bounds-overflow | bounds/indexing (CPU) — warm/prefetch reads up to 7 bytes past the span | batch4/kernels-b-prefill-findings.md:132 | open | L11 |
| kernels-b F13 | bounds-overflow | bounds/indexing (CPU) — `split_by_groups` negative cpu id; partial pin failure leaves inconsistent state | batch4/kernels-b-prefill-findings.md:139 | open | L11 |
| kernels-b F15 | hip-arch | atomics/synchronisation — MMQ caching pool frees buffers that async kernels may still use | batch4/kernels-b-prefill-findings.md:151 | open | L11 |
| kernels-b F16 | hip-arch | bounds, HIP divergence — MMQ shared-memory-limit macro indexes `[16]` unchecked; HIP version is a no-op | batch4/kernels-b-prefill-findings.md:165 | open | L11 |
| kernels-b F18 | hip-arch | synchronisation — `q6k_vhead` early return reads a volatile word per thread before a barrier | batch4/kernels-b-prefill-findings.md:177 | open | L11 |
| kernels-b F20 | correctness-robustness | PDL contract — reads before `pdl_wait()` that are not constant weights | batch4/kernels-b-prefill-findings.md:190 | open | L11 |
| kernels-b F23 | hip-arch | bounds, synchronisation — doorbell spins have no timeout; gather/scatter ids unbounded; `row_bytes = 0` divides by zero | batch4/kernels-b-prefill-findings.md:207 | open | L11 |
| kernels-b F26 | hip-arch | shared memory, gfx paths — expert-tile HIP LDS budget vs the 100 KiB static bound; `__trap` fallbacks | batch4/kernels-b-prefill-findings.md:223 | open | L11 |
| kernels-b F27 | unchecked-errors | unchecked errors, synchronisation — static scratch realloc frees a possibly in-use buffer | batch4/kernels-b-prefill-findings.md:229 | open | L11 |

## qwen4exp-a (20 deduped, 19 open)

| ID | Theme | Finding | Source | Status | Disposition |
|---|---|---|---|---|---|
| qwen4exp-a F4 | unchecked-errors | unchecked errors: dflash2 `take`/`take_batch` ignore sync failure and index bounds, return stale drafts | batch5/qwen4exp-a.md:60 | open | L12 |
| qwen4exp-a F5 | unchecked-errors | unchecked errors, silent state advance: mask rows marked set before the async copy/gather is known good | batch5/qwen4exp-a.md:71 | open | L12 |
| qwen4exp-a F6 | bounds-overflow | KV/attention, overflow/OOB: `KvArena::open` accepts zero `page_bytes`; `recount` then divides by it | batch5/qwen4exp-a.md:82 | open | L12 |
| qwen4exp-a F7 | pack-parsing | overflow/OOB: geometry predicates divide/modulo by pack-controlled `qsa_interval` without a guard | batch5/qwen4exp-a.md:94 | open | L12 |
| qwen4exp-a F8 | bounds-overflow | KV/attention, OOB: verify window accepts negative `pos0`; `pos0 + T` can overflow | batch5/qwen4exp-a.md:106 | open | L12 |
| qwen4exp-a F9 | bounds-overflow | OOB: `resample_row`/`row_logprobs` have no upper row bound | batch5/qwen4exp-a.md:116 | open | L12 |
| qwen4exp-a F10 | silent-fallback | unchecked error + silent fallback: `set_head_keep` advances host state when the device write fails | batch5/qwen4exp-a.md:127 | open | L12 |
| qwen4exp-a F11 | correctness-robustness | MoE, duplication divergence: `native_moe_combine_multi`/`dec_moe_combine` skip the validation the single form has | batch5/qwen4exp-a.md:137 | open | L13 |
| qwen4exp-a F12 | bounds-overflow | MoE routing, OOB: `dm_warm` predictor guards are incomplete (k, ne, pt, expert index) | batch5/qwen4exp-a.md:150 | open | L13 |
| qwen4exp-a F13 | bounds-overflow | MoE expert loading, OOB: dispatch indexes per-layer tables by an unchecked, self-incrementing layer counter | batch5/qwen4exp-a.md:163 | open | L13 |
| qwen4exp-a F14 | silent-fallback | MoE routing, silent fallback: device-planned `ext_kind` values are trusted; an unknown kind drops the expert silently | batch5/qwen4exp-a.md:174 | open | L13 |
| qwen4exp-a F15 | bounds-overflow | MoE expert loading, OOB risk: `expert_hit_run` writes `h_slot`/`h_dst` sized only by setup convention | batch5/qwen4exp-a.md:186 | open | L13 |
| qwen4exp-a F16 | hip-arch | HIP/CUDA divergence, silent fallback: HIP scratch silently aliases device 0 for dev >= 64 | batch5/qwen4exp-a.md:196 | open | L13 |
| qwen4exp-a F17 | unchecked-errors | unchecked error, silent fallback: shared-memory opt-in failure is discarded and cached as done | batch5/qwen4exp-a.md:207 | open | L13 |
| qwen4exp-a F18 | silent-fallback | silent fallback / wrong results: dense launch grids truncate non-multiple row counts | batch5/qwen4exp-a.md:219 | open | L13 |
| qwen4exp-a F19 | silent-fallback | KV/attention, silent fallback: `prepare_decode_pos` reports success when uninitialized or given a bad position | batch5/qwen4exp-a.md:229 | open | L12 |
| qwen4exp-a F20 | unchecked-errors | unchecked errors: bare async copies/syncs on the token path (252 bare cuda/hip statements in scope) | batch5/qwen4exp-a.md:242 | already-fixed: phase 3 checked-launch sweep: token-path copies/syncs checked, baseline {} (checked-launch-inventory.md) | — (closed) |
| qwen4exp-a F21 | concurrency-lifetime | hang risk: session doorbell spin has no timeout (verify path has one) | batch5/qwen4exp-a.md:256 | open | L12 |
| qwen4exp-a F22 | concurrency-lifetime | process-global KV format toggles: drafter/main state creation races on `g_kv_*` globals | batch5/qwen4exp-a.md:266 | open | L12 |
| qwen4exp-a F23 | silent-fallback | overflow: arena `Cursor::take` and identity page table wrap silently | batch5/qwen4exp-a.md:278 | open | L12 |

## qwen4exp-b (9 deduped, 8 open)

| ID | Theme | Finding | Source | Status | Disposition |
|---|---|---|---|---|---|
| qwen4exp-b F4 | correctness-robustness | PLE device cache keyed only by base pointer; sticky failure; leak on partial alloc | batch5/qwen4exp-b.md:29 | open | L14 |
| qwen4exp-b F5 | silent-fallback | MoE routing — `k > n_expert` duplicates expert 0; NaN logits silently route to low indices | batch5/qwen4exp-b.md:34 | open | L14 |
| qwen4exp-b F6 | unchecked-errors | unchecked GPU errors — routing/KV/statistics copies and syncs (pattern, many sites) | batch5/qwen4exp-b.md:39 | already-fixed: phase 3 checked-launch sweep: routing/KV/statistics copies/syncs checked, baseline {} (checked-launch-inventory.md) | — (closed) |
| qwen4exp-b F7 | silent-fallback | attention/KV — step values truncated to int32, `idx_block` divided unchecked | batch5/qwen4exp-b.md:44 | open | L14 |
| qwen4exp-b F8 | hip-arch | attention — shared-memory opt-in cache is a plain static array (race) | batch5/qwen4exp-b.md:49 | open | L14 |
| qwen4exp-b F9 | bounds-overflow | MTP — device row/j unchecked; conditional-graph result unchecked | batch5/qwen4exp-b.md:54 | open | L14 |
| qwen4exp-b F10 | silent-fallback | fallback — PLE entry points silently no-op on null | batch5/qwen4exp-b.md:59 | open | L14 |
| qwen4exp-b F11 | unchecked-errors | error policy — `exit(1)`/`abort` as library error handling (161 sites in scope) | batch5/qwen4exp-b.md:64 | open | L14 |
| qwen4exp-b F12 | hip-arch | HIP/CUDA divergence — HIP-only router definitions, unguarded header; arch caches | batch5/qwen4exp-b.md:69 | open | L14 |

## models-a (10 deduped, 9 open)

| ID | Theme | Finding | Source | Status | Disposition |
|---|---|---|---|---|---|
| models-a F3 | pack-parsing | overflow+silent-truncation / geometry parsed through `double`→`int` in all three packs | batch5/models-a.md:114 | open | L15 |
| models-a F6 | bounds-overflow | bounds / set_history, resample_row, row_logprobs divergence | batch5/models-a.md:189 | open | L15 |
| models-a F7 | bounds-overflow | overflow / context planning arithmetic | batch5/models-a.md:215 | open | L15 |
| models-a F8 | unchecked-errors | unchecked errors / kernel launch checking is family-dependent | batch5/models-a.md:250 | already-fixed: phase 3 stage 2b: src/models swept to zero unchecked launches/calls incl. .inc bodies, baseline {} (checked-launch-inventory.md) | — (closed) |
| models-a F9 | hip-arch | HIP-CUDA divergence / wave32 and fragment-layout assumptions | batch5/models-a.md:293 | open | L15 |
| models-a F10 | bounds-overflow | expert bounds / router and expert-id trust | batch5/models-a.md:333 | open | L15 |
| models-a F11 | silent-fallback | [Low-Medium] fallbacks+flags / silent degradation and atoi parsing | batch5/models-a.md:366 | open | L15 |
| models-a F12 | bounds-overflow | bounds / pretokenizer + vision input trust | batch5/models-a.md:403 | open | L15 |
| models-a F13 | concurrency-lifetime | concurrency+lifetime / inkling2 CPU experts doorbell | batch5/models-a.md:423 | open | L15 |
| models-a F14 | bounds-overflow | drafter bounds / draft_begin/end trust | batch5/models-a.md:448 | open | L15 |

## models-b (54 deduped, 54 open)

| ID | Theme | Finding | Source | Status | Disposition |
|---|---|---|---|---|---|
| models-b gemma4/expert layout bounds | pack-parsing | gemma4: expert layout bounds — `pack.cpp:183-196` expert `off`/`by` never checked against experts section; trailing junk on a line accepted; types cast from long long.… | batch5/models-b.md:2891 | open | L16 |
| models-b gemma4/matrix shape | correctness-robustness | gemma4: matrix shape — `model.cpp:217` `mat()` checks `shape[0]==K` and bytes but not `shape[1]==rows`; `small()` ignores shape entirely; embedding check `:277` ignores… | batch5/models-b.md:2892 | open | L16 |
| models-b gemma4/plan re-entry & context | hip-arch | gemma4: plan re-entry & context — `plan()` overwrites `fd_`, `embd_host_`, `tier_rows_`, appends to `dev_`/`desc_.expert_*_type` without cleanup (leak/double state on… | batch5/models-b.md:2893 | open | L16 |
| models-b gemma4/attach partial state | correctness-robustness | gemma4: attach partial state — `attach()` returns error after pushing some sessions (`model.cpp:495-509`), leaving partial sessions in the caller's vector; clear-stream… | batch5/models-b.md:2894 | open | L16 |
| models-b gemma4/session request bounds | bounds-overflow | gemma4: session request bounds — `session.cpp:294` `r.pos + r.n_tokens` overflow/negative pos not rejected (hist resize `min(pos,size)` → huge size_t); same pattern… | batch5/models-b.md:2895 | open | L16 |
| models-b gemma4/async pageable copies | hip-arch | gemma4: async pageable copies — bias/mask/history uploads (`session.cpp:1105,1123,1151`), row_logprobs picks/out (`:515-518`), prompt picture rows (`prompt.cpp:245`)… | batch5/models-b.md:2896 | open | L16 |
| models-b gemma4/experts doorbell bounds | concurrency-lifetime | gemma4: experts doorbell bounds — `experts.cpp:132` layer/rows decoded from ring word unchecked — rows>kRows overflows `quant[kRows]`/jobs, layer OOB indexes… | batch5/models-b.md:2897 | open | L16 |
| models-b gemma4/prompt path | bounds-overflow | gemma4: prompt path — `Carve::take` overflow unchecked (`prompt.cpp:35-39`); negative context cast in layout k16 sizing; `begin()` dereferences `m.experts()` if tier… | batch5/models-b.md:2898 | open | L16 |
| models-b gemma4/kernel launch guards | hip-arch | gemma4: kernel launch guards — glue launches accept width/ld<=0 → huge unsigned grids (`glue.cu:260,268,281`), `ffn_end` dynamic smem unchecked vs device max and… | batch5/models-b.md:2899 | open | L16 |
| models-b nemotron_h/geometry validation | pack-parsing | nemotron_h: geometry validation — `meta.hpp` validate_meta checks only some keys; no `n_used <= n_expert`, `ssm_inner % ssm_heads`, positive head dims, vocab/context… | batch5/models-b.md:2913 | open | L17 |
| models-b nemotron_h/pack bounds | pack-parsing | nemotron_h: pack bounds — `pack.cpp` geometry from JSON doubles unchecked; tensor offset+bytes not vs section/file; experts_layout optional even for MoE (missing →… | batch5/models-b.md:2914 | open | L17 |
| models-b nemotron_h/kernel overflow | silent-fallback | nemotron_h: kernel overflow — `kernels/mamba2.cu` overflow in `rows * H_m`, conv_dim, block counts; relu2_ungated casts block count to int; `dt_min > dt_max` silently… | batch5/models-b.md:2915 | open | L17 |
| models-b llama_qwen3/cross-arch metadata | hip-arch | llama_qwen3: cross-arch metadata — `meta.hpp` `key()` falls back to `llama_qwen3.*` keys even for llama/qwen2/qwen3/phi3/mistral archs. Impact: stale/foreign keys… | batch5/models-b.md:2919; also models-b qwen3_moe/inherited (batch5/models-b.md, Findings — qwen3_moe) | open | L17 |
| models-b llama_qwen3/geometry overflow | pack-parsing | llama_qwen3: geometry overflow — block_configs unchecked ffn_dim truncation and `lround(ffn_mult * n_embd)` overflow; geometry unchecked… | batch5/models-b.md:2920; also models-b qwen3_moe/inherited (batch5/models-b.md, Findings — qwen3_moe) | open | L17 |
| models-b llama_qwen3/adapter state | concurrency-lifetime | llama_qwen3: adapter state — `adapter.cpp` attach() derefs model_ without plan check; partial sessions left in output on later failure; reserve_block overwrites… | batch5/models-b.md:2921; also models-b qwen3_moe/inherited (batch5/models-b.md, Findings — qwen3_moe) | open | L17 |
| models-b qwen3_moe/layout divergence | hip-arch | qwen3_moe: layout divergence — layout_summary doesn't call geometry()/Geometry::check(); recomputes with unchecked casts, int overflow q_dim/kv_dim — can disagree with… | batch5/models-b.md:2928 | open | L17 |
| models-b qwen3_moe/experts sizing | pack-parsing | qwen3_moe: experts sizing — plan_experts `layer_bytes_ * n_layers` overflow can match a small experts section; experts_dev_ freed in destructor without OnDevice guard.… | batch5/models-b.md:2929 | open | L17 |
| models-b qwen35/validation skipped | pack-parsing | qwen35: validation skipped — `meta.hpp` geometry() does not call validate_meta (unlike llama/qwen3_moe); rope section sums/`3*sec[i]` overflow, negative/huge sections… | batch5/models-b.md:2934 | open | L17 |
| models-b qwen35/block_meta | pack-parsing | qwen35: block_meta — mask_id not vs vocab; rank unbounded; theta/eps zero/NaN accepted; duplicate target layers not rejected; huge block_count → huge layers alloc. Fix:… | batch5/models-b.md:2935 | open | L17 |
| models-b qwen35/plan state | concurrency-lifetime | qwen35: plan state — plan_load drafter window negative if req.max_context negative; stage-layer failure returns without restoring queue_to_ from stage_plan_ to plan_… | batch5/models-b.md:2936 | open | L17 |
| models-b qwen35/split hooks | bounds-overflow | qwen35: split hooks — split_place indexes cut.first[1]/cut.need[i] unchecked; split_part(card)/peer_room(card)/peer_place/gpu_report(card) index vectors unchecked. Fix:… | batch5/models-b.md:2937 | open | L17 |
| models-b glm5next/meta | hip-arch | glm5next: meta — drafter_layers `nextn_predict_layers > block_count` → negative loop start, huge vector; validate bounds few relationships; describe can yield negative… | batch5/models-b.md:2946 | open | L18 |
| models-b glm5next/model plan | hip-arch | glm5next: model plan — cudaGetDevice failure → device 0; dense alloc uses pack bytes without shape/type validation; duplicate mtp tensor leaks (alloc then emplace… | batch5/models-b.md:2947 | open | L18 |
| models-b glm5next/cache | hip-arch | glm5next: cache — negative geometry → huge uint64, cache_bytes overflow; cache_buf negative dims → small allocs then kernel OOB; cudaMemset in alloc unchecked; free()… | batch5/models-b.md:2948 | open | L18 |
| models-b glm5next/prefill plan | bounds-overflow | glm5next: prefill plan — negative casts, `g.n_head * g.v_dim` int overflow, window_bytes wrap, max_chunk relies on possibly wrapped window_units; test only sane… | batch5/models-b.md:2949 | open | L18 |
| models-b glm5next/forward state | bounds-overflow | glm5next: forward state — grow negative tokens → huge size_t, `good &= alloc(...)` keeps allocating after failure and overwrites error; embed token vs geo vocab but… | batch5/models-b.md:2950 | open | L18 |
| models-b glm5next/session fallbacks | silent-fallback | glm5next: session fallbacks — stream_ uninitialized if stream creation fails (dtor checks it); window_cap free-memory query failure returns INT_MAX → huge grow;… | batch5/models-b.md:2951 | open | L18 |
| models-b glm5next/prompt MoE | silent-fallback | glm5next: prompt MoE — prompt_stage_stride LCM/type-size overflow; group_pairs negative router IDs dropped but routed only rejects >=NE → negative IDs uncomputed;… | batch5/models-b.md:2952 | open | L18 |
| models-b glm5next/kernel guards | silent-fallback | glm5next: kernel guards — silent no-launch fallbacks (head_major width%4 leaves stale output; weighted_sum_block K>8 reads past r.p, n<=0 grid 0; put_words n>kPlanWords… | batch5/models-b.md:2953 | open | L18 |
| models-b ernie55/pack (better than siblings, still gaps) | pack-parsing | ernie55: pack (better than siblings, still gaps) — req_int/req_float double→int casts unchecked (truncation, UB out of range, no finite/integer check); bounds-check… | batch5/models-b.md:2961 | open | L19 |
| models-b ernie55/context policy | bounds-overflow | ernie55: context policy — bytes_per_position divides by (uint64_t)hca_ratio — ratio 0 div0, negative → huge; startup_kv_bytes negative asked cast huge; split_ceiling… | batch5/models-b.md:2962 | open | L19 |
| models-b ernie55/adapter flags | silent-fallback | ernie55: adapter flags — atoi flags, --diag-rows unclamped, --draft-experts comment 0..128 but >128 not clamped; finish_flags silently treats unreadable model as… | batch5/models-b.md:2963 | open | L19 |
| models-b ernie55/model plan | pack-parsing | ernie55: model plan — tensor_layer int overflow on huge layer numbers in names (model.cpp:65); plan allocates every pack tensor regardless of shape/type; re-entry leaks… | batch5/models-b.md:2964 | open | L19 |
| models-b ernie55/dspark | concurrency-lifetime | ernie55: dspark — h_grp_* sized maxR*n_used but entries use kDraftTopK=4 → overflow if n_used<4; promote marks slot owner before async copy, copy errors unchecked →… | batch5/models-b.md:2965 | open | L19 |
| models-b ernie55/session | bounds-overflow | ernie55: session — PromptFileReader::start count unchecked vs jobs[16] array; set_card(to) unchecked, d_resample_bias_ not in CardState/CARRY (not rotated, freed on… | batch5/models-b.md:2966 | open | L19 |
| models-b ernie55/kernels ops | silent-fallback | ernie55: kernels ops — rope tables freq_base<=0, factor 0/negative, beta 0 → NaN silently; situ_glu beta=0 → inf/NaN (linear_beta guarded, beta not); route top_k>64… | batch5/models-b.md:2967 | open | L19 |
| models-b ernie55/kernels hca/mla | pack-parsing | ernie55: kernels hca/mla — fp8 row assumes head_dim=512 layout (other head_dim corrupts; pack checks, launcher doesn't); q_norm_rope head_dim<64 OOB; slot=pos%win_cap… | batch5/models-b.md:2968 | open | L19 |
| models-b mistral5/model plan | hip-arch | mistral5: model plan — tensor type+exact bytes checked (better than siblings) but shape/rank never; cudaGetDevice unchecked (:279); re-plan leaks fd_/dev_, desc expert… | batch5/models-b.md:2974 | open | L20 |
| models-b mistral5/experts/peer | concurrency-lifetime | mistral5: experts/peer — doorbell run layer/rows decoded from ring word unchecked vs n_layers/rows_cap → OOB if corrupt; make() doesn't check n_used>=0/n_expert>0;… | batch5/models-b.md:2975 | open | L20 |
| models-b mistral5/prompt | bounds-overflow | mistral5: prompt — begin rows negative, buffer/work byte sums overflow, Carve take `(bytes+255)&~255` overflow, stage rows>kMaxChunk → io_h_ overflow, issue/experts… | batch5/models-b.md:2976 | open | L20 |
| models-b mistral5/vision | bounds-overflow | mistral5: vision — plan_image image_size 0 div0, w/h<=0 → cols/rows<=0; preprocess src.rgb size unchecked vs w*h*3, clamp(...,0,src-1) UB if src=0; encode alpha size… | batch5/models-b.md:2977 | open | L20 |
| models-b mistral5/session | pack-parsing | mistral5: session — lay_work aliasing correctness unverified statically (audit risk), top_k div0 :113 if pack check bypassed, score_cap/sel products overflow; decode… | batch5/models-b.md:2978 | open | L20 |
| models-b mistral5/kernels ops | bounds-overflow | mistral5: kernels ops — embed token unchecked; relu2 cap 0/negative/NaN → inf/NaN; gdp_conv_commit keep[8] taps>9 overflow and launcher (:844) has no taps check unlike… | batch5/models-b.md:2979 | open | L20 |
| models-b mistral5/kernels ring/peer/sdsa | bounds-overflow | mistral5: kernels ring/peer/sdsa — moe_ring tab[e]/has[e] e>=0 no n_expert bound, rows*k int overflow in kernel and launcher check itself; moe_merge same tab bound,… | batch5/models-b.md:2980 | open | L20 |
| models-b museglimmer/geometry holes | pack-parsing | museglimmer: geometry holes — pack validation n_head=0 passes (0%kv=0, group 0), n_embd=0 passes %256, n_ff=0 passes, softcap/eps/q_scale `<=0` checks pass NaN,… | batch5/models-b.md:2986 | open | L21 |
| models-b museglimmer/adapter | hip-arch | museglimmer: adapter — --spec via atoi (overflow UB, trailing junk), finish_flags range-checks after; draft_block negative block_size → negative spec default; silent… | batch5/models-b.md:2987 | open | L21 |
| models-b museglimmer/model plan | hip-arch | museglimmer: model plan — cudaGetDevice unchecked (:333); weights allocated before context range check (:448) — huge want → huge rope tables/allocs before refusal;… | batch5/models-b.md:2988 | open | L21 |
| models-b museglimmer/drafter | concurrency-lifetime | museglimmer: drafter — draft_blocks ds_ deref without null check (:33); anchors vocab unchecked → embed OOB; pending/tree_ready set before check(err) — launch error… | batch5/models-b.md:2989 | open | L21 |
| models-b museglimmer/prompt path | pack-parsing | museglimmer: prompt path — Carve take alignment overflow, counting mode nullptr scratch init unverified; layout negative geometry casts huge; bytes() undercounts… | batch5/models-b.md:2990 | open | L21 |
| models-b museglimmer/session | bounds-overflow | museglimmer: session — prefill_chunk stop() break then stale_=false (:64) despite partial prompt — divergence from mistral5 (stale cleared only when done==n);… | batch5/models-b.md:2991 | open | L21 |
| models-b museglimmer/split | bounds-overflow | museglimmer: split — split_spec_of atoi blk. layer numbers, context negative cast; split_place devices empty/first mismatch unchecked, peer access result ignored;… | batch5/models-b.md:2992 | open | L21 |
| models-b museglimmer/vision | pack-parsing | museglimmer: vision — read_geometry casts unchecked, eps/theta/video_fps/max_frames unchecked, width=heads*96 overflow, ff negative multiple passes; plan_image… | batch5/models-b.md:2993 | open | L21 |
| models-b museglimmer/kernels attn/glue | bounds-overflow | museglimmer: kernels attn/glue — check_shape n_head=0 passes (attn.cu), n_kv=0 div0 in attn_mma check_shape %; pos negative rotate hi_row negative index, cap 0 modulo;… | batch5/models-b.md:2994 | open | L21 |
| models-b museglimmer/STQ kernels | bounds-overflow | museglimmer: STQ kernels — pair_row(n) index unchecked (rate validated at API, internal callers trust); split128 amax inf → exponent shift overflow, NaN treated… | batch5/models-b.md:2995 | open | L21 |

## tools-ui-build (14 deduped, 14 open)

| ID | Theme | Finding | Source | Status | Disposition |
|---|---|---|---|---|---|
| tools-ui-build F4 | security | SSRF+credential — prefix URL allowlist | batch6/tools-ui-build.md:67 | open | L22 |
| tools-ui-build F5 | security | supply-chain — mutable base image, unpinned apt, hashless pip | batch6/tools-ui-build.md:73 | open | L22 |
| tools-ui-build F6 | correctness-robustness | build-context leakage | batch6/tools-ui-build.md:81 | open | L22 |
| tools-ui-build F7 | hip-arch | XSS (conditional) — unescaped server fields in monitor | batch6/tools-ui-build.md:87 | open | L22 |
| tools-ui-build F8 | correctness-robustness | markdown renderer reliance | batch6/tools-ui-build.md:95 | open | L22 |
| tools-ui-build F9 | pack-parsing | parser DoS — GGUF reader trusts all counts | batch6/tools-ui-build.md:103 | open | L22 |
| tools-ui-build F10 | correctness-robustness | parser robustness — model-file reader | batch6/tools-ui-build.md:111 | open | L22 |
| tools-ui-build F11 | correctness-robustness | C++ parser UB — quality-suite projector | batch6/tools-ui-build.md:120 | open | L22 |
| tools-ui-build F12 | correctness-robustness | C++ protocol — vision helper | batch6/tools-ui-build.md:129 | open | L22 |
| tools-ui-build F13 | hip-arch | packaging — symlink following into release archives | batch6/tools-ui-build.md:138 | open | L22 |
| tools-ui-build F14 | correctness-robustness | load tool footgun | batch6/tools-ui-build.md:146 | open | L22 |
| tools-ui-build F15 | correctness-robustness | secret-scanner gaps | batch6/tools-ui-build.md:153 | open | L22 |
| tools-ui-build F16 | security | host injection via env | batch6/tools-ui-build.md:162 | open | L22 |
| tools-ui-build F17 | security | prompt-injection surface in chat tools | batch6/tools-ui-build.md:168 | open | L22 |

## tests-serve (8 deduped, 8 open)

| ID | Theme | Finding | Source | Status | Disposition |
|---|---|---|---|---|---|
| tests-serve F-02 | tests | dead code — `conftest.py` never loads under unittest | batch7/tests-serve.md:23 | open | L23 |
| tests-serve F-04 | tests | cannot fail — one truly assert-free test; one name overclaims | batch7/tests-serve.md:33 | open | L23 |
| tests-serve F-05 | tests | weak oracle — either-status assertions | batch7/tests-serve.md:39 | open | L23 |
| tests-serve F-06 | tests | flaky timing — sleep-as-synchronisation | batch7/tests-serve.md:44 | open | L23 |
| tests-serve F-07 | tests | flaky — network calls without timeouts; free-port TOCTOU | batch7/tests-serve.md:49 | open | L23 |
| tests-serve F-08 | tests | mocking hides the real path — engine, tokenizer, vision, GPU | batch7/tests-serve.md:54 | open | L23 |
| tests-serve F-09 | tests | missing error cases — HTTP method and framing edges | batch7/tests-serve.md:60 | open | L23 |
| tests-serve F-10 | tests | silent coverage loss — conditional skips | batch7/tests-serve.md:65 | open | L23 |

## tests-native-a (7 deduped, 5 open)

| ID | Theme | Finding | Source | Status | Disposition |
|---|---|---|---|---|---|
| tests-native-a F4 | tests | [MEDIUM-HIGH] invariance-only oracle, and HIP gets the weaker twin / hc_fp8_mix | batch7/tests-native-a.md:76 | open | L23 |
| tests-native-a F5 | tests | assertion hole / tests/program/grammar_llama_parser_test.cpp:163-176 | batch7/tests-native-a.md:90 | open | L23 |
| tests-native-a F6 | tests | skip-code inconsistency / registration | batch7/tests-native-a.md:97 | open | L23 |
| tests-native-a F7 | tests | arch gate excludes supported AMD / glm5next + others | batch7/tests-native-a.md:108 | open | L23 |
| tests-native-a F8 | tests | golden-fixture and real-pack dependence / multiple | batch7/tests-native-a.md:121 | open | L23 |
| tests-native-a F9 | tests | missing bounds & malformed-pack cases / pack readers | batch7/tests-native-a.md:139 | already-fixed: phase 2 pack-bounds: synthetic malformed-pack builders (tests/common/malformed_pack.hpp) + malformed_pack_test.cpp suites for 10 families in tree; dflash2_vocab_test registered (CMakeLists.txt:483-486) | — (closed) |
| tests-native-a F10 | tests | unchecked device calls / 104 files | batch7/tests-native-a.md:155 | already-fixed: phase 3 stage 2c: tests swept to zero unchecked device calls, baseline {} (checked-launch-inventory.md) | — (closed) |

## tests-native-b (8 deduped, 8 open)

| ID | Theme | Finding | Source | Status | Disposition |
|---|---|---|---|---|---|
| tests-native-b F4 | tests | cannot-fail / `tests/vision/pool_encoder_parity.cpp:497` | batch7/tests-native-b.md:73 | open | L24 |
| tests-native-b F5 | tests | no skip path / `tests/diffusion/zimage_test.cpp:206-212`, `CMakeLists.txt:964-970` | batch7/tests-native-b.md:82 | open | L24 |
| tests-native-b F6 | tests | assertions weaker than claim / `tests/diffusion/zimage_test.cpp:210-212` | batch7/tests-native-b.md:92 | open | L24 |
| tests-native-b F7 | tests | assertions weaker than claim / `tests/audio/mel_test.cpp:23` | batch7/tests-native-b.md:100 | open | L24 |
| tests-native-b F8 | tests | cannot-fail / `tests/core/checkpoint_transfer_test.cpp:130`, `tests/platform/compiler_test.cpp:43,84` | batch7/tests-native-b.md:112 | open | L24 |
| tests-native-b F9 | tests | dead claim / `tests/spec/suffix_drafter_test.cpp:4,31,43` | batch7/tests-native-b.md:123 | open | L24 |
| tests-native-b F10 | tests | silent partial skip / `tests/core/file_expert_source_test.cpp:707,782` (and peers) | batch7/tests-native-b.md:133 | open | L24 |
| tests-native-b F11 | tests | malformed-input gaps / `tests/artifact/gguf_reader_test.cpp:135-138` | batch7/tests-native-b.md:144 | open | L24 |

## Sweep rules (carried from phases 4-5)

- One lane = one PR into `dev`; `main` untouched; push only via git-guard.
- Re-verify before fixing: a row closed as already-fixed needs quoted
  current-code evidence in this ledger, same standard as the 13 above.
- Update the row Status and the Counts table in the same PR that closes it;
  open + already-fixed + closed-in-sweep must always sum to 261.
- cpu-labelled falsifiers execute in CI; gpu-labelled paths are
  compile/skip only and must be reported as runtime-unproven (9060 XT
  commands in `docs/testing-amd.md`).


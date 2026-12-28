# Native pack parsing, tokenizer, grammar — findings (batch 2c)

Static review only; nothing built or run, no packs downloaded. Line numbers refer to the checkout as observed (`bot/muse/codegraph-security-review`, clean tree; the task named `dev` — see the main review). Prior `SECURITY-REVIEW.md` findings are not repeated. "Unverified" means reachability depends on code outside the three in-scope subsystems; an exact test is given.

Severity summary: High 7 (F-01, F-02, F-03, F-05, F-11, F-14, F-31), Medium 16, Low 12. No Critical: every memory-corruption path found needs either a crafted pack/request plus a specific caller state, or is a crash/DoS rather than a demonstrated write primitive.

## High

### F-01 — GBNF parser recursion: nested groups exhaust the stack (request-reachable)
- Category: recursion depth / stack exhaustion. `src/program/grammar/grammar.cpp:352-365,457-458`
- Quoted: `const char* pos = sequence(p, rule_name, rule, nested);` … `pos = alternates(pos, rule_name, sub, true);` (inside the `'('` branch of `sequence`)
- Impact: `alternates -> sequence -> alternates` recurses once per nesting level with no depth cap. Request grammar reaches this directly (`grammar_from_request` passes request GBNF to `Grammar::parse`). A grammar of `root ::= (((((…` (tens of thousands of parens, well within any request-size limit) segfaults the serving process.
- Fix: depth parameter with a cap (e.g. 256) in `alternates`/`sequence`, erroring like other parse failures.
- Test (unverified end-to-end): submit a request with grammar `root ::= ` + `(`×100000 + `"a"` + `)`×100000; expect a parse error, observe crash pre-fix.

### F-02 — GBNF repetition expansion ignores literal/class length (memory amplification)
- Category: allocation amplification. `src/program/grammar/grammar.cpp:368-399,404-422`
- Quoted: `if (total > 1 && total > kMaxRepetition / (std::max<uint64_t>)(1, n_prev))` with `n_prev = 1;` set for literal and class items regardless of element count; expansion `for (uint64_t i = 1; i < min_t; ++i) rule.insert(rule.end(), prev.begin(), prev.end());`
- Impact: the 2000 cap is charged against `n_prev`, but a 100k-character literal has `n_prev=1`. `"…100k chars…"{2000}` expands to ~200M rule elements (~1.6 GB at 8 bytes/element) from a ~100 KB request. Same for large character classes. Also `{m,n}` with n>2000 silently becomes unbounded repetition (semantic change).
- Fix: charge `prev.size()` (elements actually copied) against the repetition budget; reject or explicitly document max>2000 conversion.
- Test: grammar `root ::= "` + `a`×100000 + `"{2000}`; measure RSS/time pre-fix.

### F-03 — GGUF `elements()` overflow and unchecked `tensor_data()` pointer
- Category: integer overflow / OOB pointer. `include/basalt/artifact/gguf_reader.hpp:316-320,532`
- Quoted: `uint64_t elements() const { uint64_t n = 1; for (auto d : shape) n *= d; return n; }` and `const uint8_t* tensor_data(const TensorInfo& t) const { return base_ + data_start_ + t.offset; }`
- Impact: the checked sibling `tensor_payload_bytes()` (:634-645) rejects overflowing shapes, but `elements()` does not — shape `[2^32, 2^32]` wraps to 0, `[2^32+1, 2^32]` wraps small. Any caller sizing a copy/allocation from `elements()` while reading `tensor_payload_bytes()` worth (or vice versa) gets a heap overflow. `tensor_data()` forms an unchecked pointer from a pack-controlled offset; safety rests entirely on every caller calling `in_bounds()` first. Virtual-GGUF tensors are copied from registration with no offset validation at open.
- Fix: make `elements()` checked (return 0 / optional on overflow, matching `tensor_payload_bytes`); validate tensor offsets at parse/registration, or have `tensor_data` assert `in_bounds`.
- Test (unverified, caller-dependent): crafted GGUF tensor shape `[4294967296, 4294967296]`, type F32, small payload; trace which in-tree caller sizes from `elements()`.

### F-05 — Pack-controlled vocabulary size drives multi-GB allocations (tokenizer + guard)
- Category: unchecked count / OOM. `src/program/tokenizer/bpe.cpp:118-120`; `src/program/grammar/guard.cpp:58-79`
- Quoted: `raw_.assign((size_t) max_id + 1, std::string()); special_.assign((size_t) max_id + 1, 0);` and `std::vector<int8_t> types(n_vocab, -1); … bytes.assign(n_vocab, std::string());`
- Impact: `max_id`/`n_vocab` come from pack metadata with no cap relative to entry count or file size. A tiny vocab `{"a":2000000000}` attempts tens of GB (vector<string> alone) and OOM-kills the loader; ids above INT32_MAX additionally truncate in `(int32_t)id` casts, and token type 259 wraps through int8_t to 3 (control), manufacturing special tokens.
- Fix: cap max_id/n_vocab against a sanity bound (e.g. entries × some factor, and an absolute ceiling); reject id > INT32_MAX and type outside 0..4 instead of truncating.
- Test: pack with tokenizer vocab `{"a":2000000000}` and one type entry `259`; observe allocation attempt / manufactured control token.

### F-11 — Grammar trigger regex: recursive pattern parse + unbounded tail + `std::regex` per token
- Category: recursion / ReDoS / quadratic DoS. `src/program/grammar/grammar.cpp:1049,1221,1251,1823`
- Quoted: `static size_t pattern_max_match_bytes(std::string_view p)` (recursive group parsing, no depth cap); `std::regex_search(input.cbegin() + (std::ptrdiff_t) lo, input.cend(), m, re[i])`
- Impact: pattern `((((…` exhausts the stack before `std::regex` is even constructed. Unbounded trigger patterns retain the whole inactive tail and run ECMAScript `regex_search` over growing output each token (quadratic; catastrophic backtracking for e.g. `(a+)+$`); inactive-pattern `fill_bitmask_view` tests every vocabulary token by appending it to the tail and regex-searching — O(vocab × regex) per step.
- Fix: depth-cap the pattern parser; bound retained tail or require bounded patterns; consider a linear-time regex engine or a match-attempt budget.
- Test: trigger pattern `((((…`×50000 (crash), and `(a+)+$` with a long run of `a` output (CPU).

### F-14 — Batch serve: stale `tree_accepted` pointer after SlotWin move; RoundArms key −1; decode_batch n≤0
- Category: use-after-free / OOB. `src/program/serve/batch_round.cpp:143,557-568,843-848`; `src/program/serve/batch_plan.hpp:326-338`; `include/basalt/model/batch_driver.hpp:68-78`
- Quoted: `if (T > 1 && !w.from_sfx && !w.from_grammar) w.d.tree_accepted = &w.tree_acc;` … `job->wins.push_back(std::move(wins_in[i]));` … `rebind_win_ptrs(job->wins[k]);` where rebind fixes only `tokens`/`row_tokens`/`next_token`/`history`.
- Impact: `d.tree_accepted` (and `d.sampling`) still point into the moved-from `wins_in` element. The split-pipeline worker writes the accepted count through that pointer; `wins_in` is a `batch_round` local while the job can stay in flight across rounds, so the write can land in freed memory, and in all cases `slot_window_accept` reads the job copy's `tree_acc`, which stays −1. Separately, `RoundArms::first(slots<2)` sets `key_ = -1` without clearing `retry_`; the next `first(slots>=2)` reads/writes `value_[-1][…]`, `wait_[-1]`, `due_[-1]`, `runs_[-1]`. And `BatchSession::decode_batch` handles `n==1` but not `n<=0`, reaching `ss[0]` on an empty vector (`decode_batch_stage0` does check `n<1`).
- Fix: rebind `tree_accepted`/`sampling` in `rebind_win_ptrs`; clear `retry_` (or guard `key_>=0`) in `RoundArms::first`; reject `n<1` in `decode_batch`.
- Test (unverified, needs split-pipeline model): 2+ batch slots, T>1, no sfx/grammar drafts, job in flight across a round boundary; ASan should flag the worker write. RoundArms: drive to a retry run, call `first(1)`, then `first(2)` under ASan.

### F-31 — Serve request surface: atoi/atoll overflow UB, skipped validation, 2 GiB payloads
- Category: integer UB / validation bypass / DoS. `src/program/serve/request_parse.cpp:88-124,154-168`; `src/program/serve/protocol.cpp:367-372`
- Quoted: `else if (key == "top_k") req_top_k = std::atoi(tok.c_str() + eq + 1);` and `if (tk.size() < lead || nbytes < 0 || nbytes > (1LL << 31))`
- Impact: request values like `top_k=99999999999999999999` overflow `atoi` (UB); partial values (`temperature=1x`) are accepted; unknown keys silently ignored. The validation else-if chain skips the `relax` and `logprobs` range checks whenever the list-filter or dynatemp/smoothing branch is taken, so `tfs=0.5 top_k=20 relax=nan logprobs=999` (more-samplers on) passes unvalidated into sampler/logprob code. GENT/PROMPT payloads up to 2 GiB are read and copied before tokenizer/context limits; the reader line buffer and queue are unbounded and `buf.erase(0,nl+1)` is quadratic. Held prompts are capped by count, not bytes.
- Fix: `from_chars` with whole-string and range checks (pattern already used for newer CLI flags); make relax/logprobs checks independent `if`s; cap payload/line/queue and held-prompt bytes.
- Test: the two request strings above; a GENT header declaring `nbytes=2147483648` with a slow-drip body.

## Medium

### F-04 — Virtual GGUF registry: unsynchronized, path-keyed, stale-view risk
- `include/basalt/artifact/gguf_reader.hpp:482-490,551-562`. Quoted: `inline std::map<std::string, std::shared_ptr<const VirtualGguf>>& gguf_virtual_registry() { static std::map<…> r; return r; }`
- Impact: concurrent register/open is a data race on the map; a later open of the same path silently receives the virtual view even if the file changed or a real GGUF was intended (parser confusion between `.basalt` meta and on-disk GGUF).
- Fix: mutex (or register-before-threads contract enforced by assert); key by canonical path + file identity, or make registration one-shot per path.

### F-06 — JSON scanner integer overflow (feeds tokenizer and guard)
- `include/basalt/program/json_scan.hpp:79-85`. Quoted: `while (i < s.size() && s[i] >= '0' && s[i] <= '9') v = v * 10 + (s[i++] - '0');`
- Impact: signed-overflow UB on long digit strings from pack/request JSON; this scanner parses vocabulary ids/types, so a crafted id can wrap to a small/negative value that later indexing trusts.
- Fix: overflow check with saturation/error return. Test: vocab id `99999999999999999999999`.

### F-07 — pack_json: double→int UB and textual array extraction
- `include/basalt/model/pack_json.hpp:36-66`. Quoted: `v.push_back((int) x.num());` and `size_t p = text.find(needle); … const long long v = std::strtoll(s + p, &end, 10); … out.push_back((int32_t) v);`
- Impact: out-of-range/NaN double→int is UB. `int_array` finds the first textual `"key"` anywhere (nested object or string), ignores `strtoll` overflow, truncates to int32, and leaves partial output populated on malformed return.
- Fix: range-check before cast; parse structurally or at least anchor the key; check errno and int32 range; clear output on failure.

### F-08 — pack_json `tensor_layer` signed overflow from tensor name
- `include/basalt/model/pack_json.hpp:70-75`. Quoted: `while (i < name.size() && name[i] >= '0' && name[i] <= '9') l = l * 10 + (name[i++] - '0');`
- Impact: pack tensor name `blk.9999999999.x` overflows signed int (UB) during load.
- Fix: accumulate in int64 with a cap, or bail to −1 past a sane layer bound.

### F-09 — Tokenizer `token_bytes(id)` unchecked, contrary to its contract
- `include/basalt/program/tokenizer.hpp:71`. Quoted: `/// The raw bytes one token stands for (empty for an id without a token).` / `const std::string& token_bytes(int32_t id) const { return raw_[(size_t) id]; }`
- Impact: negative/oversized id is OOB (contrast `is_special`, which checks). The serve caller bounds-checks first, mitigating that path; any other caller trusting the doc comment is exposed.
- Fix: bounds-check and return a static empty string.

### F-10 — Tokenizer load state: partial/stale state, duplicate ids, merge-table assumption
- `src/program/tokenizer/bpe.cpp` (load/encode paths). Impact: duplicate vocab ids/keys last-wins with multiple special literals accumulating; a failed `load()` can leave `raw_` non-empty so `loaded()` returns true, and `always_`/`all_` literal sets are not cleared, so stale literals survive a failed reload; `find_merge()` dereferences `merges_[0]` assuming a successful load; `encode_plain()` dereferences `pretokenize_` unchecked and trusts returned end offsets. Long-piece merge casts positions to int32.
- Fix: load into fresh state and swap on success; reject duplicates; guard merge/pretokenizer presence in encode paths. Test (unverified): load valid vocab, then load malformed vocab, then encode text containing a literal only in the first.

### F-12 — Grammar arena growth and vocab-trie 32-bit limits
- `src/program/grammar/grammar.cpp` (state/trie). Impact: interned stack nodes/sets and overflow transition maps grow without a hard cap — a right-recursive grammar creates a node per token, so long generation grows memory indefinitely; complex grammars mint many stack sets per step. Trie node/token indices are 32-bit and token depth is packed `(depth<<8)|byte`, so >4B token bytes or a >16M-byte token (pack-controlled) truncates/breaks walk assumptions.
- Fix: arena budget with graceful grammar disable; reject oversized tokens at vocab build. Test: right-recursive grammar `root ::= "a" root | "b"` over a long generation; pack token of 20M bytes.

### F-13 — JSON-schema conversion: $ref recursion and quadratic/exponential blowups
- `src/program/grammar/json_schema.cpp:148-160`; `src/program/grammar/schema.cpp:347-360`; `src/program/grammar/schema_convert.cpp:635,891,1152-1171`
- Quoted: `refs_[ref] = build_node(resolve_ref(ref, path), ref);` (build_ref → build_node → build_ref, no depth cap; cycle guard does not bound a long acyclic chain)
- Impact: a flat `$defs` chain A→B→C… (shallow JSON, so the depth-200 JSON cap does not help) exhausts the stack. `collect_variants` caps depth at 8 but branching explodes exponentially through nested unions/refs, then repeatedly dumps/compares. `visit_pattern` snapshots the whole rules map per pattern; optional-property generation is O(n²) in rule construction; `not_strings` recurses by excluded-string length. Tool/answer schemas are request-reachable.
- Fix: depth cap on ref resolution; memoize variant collection; avoid full-map snapshots; cap total generated rules. Test: `$defs` chain of 100k refs; schema with 5000 optional properties.

### F-15 — GPU trace read allocates from header before proving file length
- `src/model/gpu_check.cpp` (`read_gpu_trace`). Impact: steps are capped but `n_vocab` is not; `steps*n_vocab` floats are allocated before checking the file contains that data. Crafted header, huge `n_vocab`, one step → bad_alloc/OOM. Output object partially mutated on failure; trailing bytes ignored. `compare_gpu_traces` trusts each logits vector's size.
- Fix: validate against remaining file size before allocating. Test: header steps=1, n_vocab=2000000000, tiny file.

### F-16 — Memory/peer planner arithmetic on pack-declared sizes
- `src/model/memory_plan.cpp`, `src/model/multi_gpu.cpp`. Impact: repeated unchecked sums/products (card bytes, expert bytes, prefix sums, `(b+255)/256*256` rounding, `one_each` denominators wrapping small → huge slot counts, negative `n_expert` cast to huge uint64, slot counts cast to int unchecked); `deal_peers` ignores per-peer reserves and indexes `b.hi[i]`/`s.unit[l]` without size/range checks; share validation lets NaN/inf/negative shares reach `lround` and split math; `split_cut` DP is O(cards×layers²) on a pack-claimed layer count; `largest_context` divides by `step<=0`.
- Fix: checked arithmetic helpers at planner entry; validate shares finite/positive; cap layer count against tensor evidence. Test (unverified): pack metadata claiming 10^7 layers / expert counts near 2^63.

### F-17 — PPL gate crafted base header
- `include/basalt/program/ppl_gate.hpp`. Impact: base header `n_ctx` up to UINT32_MAX resizes the token vector; `n_vocab` sizes a multi-GB row buffer; `n_chunk*n_ctx*4` offset math can wrap 64-bit, reading at wrapped offsets; stream ids truncate int64→int32 before range check (`2^32+5` → 5); `token(pos)` unchecked; singleton unsynchronized and `begin_stream` overwrites the base vocab size.
- Fix: cap header fields against file size before allocating; checked offset math; range-check before truncation.

### F-18 — Bench KLD base allocation and temp-path handling
- `src/program/bench_main.cpp:875-887`. Quoted: `std::vector<int32_t> t(n_ctx); if (!f.read((char*) t.data(), (std::streamsize) (4ull * n_ctx)))`
- Impact: `n_ctx=0xffffffff` in a tiny file allocates ~16 GB before the read fails. Predictable PID temp paths with `create_directories` + `remove_all` (pre-created symlink semantics unverified); empty prefill body → `body[k % body.size()]` division by zero; engine plan-answer `quality_flags` are applied as engine flags, so attacker-influenced plan output can inject e.g. a replacement `--model`. Operator surface, hence Medium not High.
- Fix: bound n_ctx by file size; unique temp dir with no-follow creation; allowlist plan flags.

### F-19 — Path traversal via model/architecture strings
- `src/program/community_row.cpp:321,333-334`; `src/program/engine_session.cpp` (`fixtures_for`); `src/program/generate/adapter.cpp` (profile path)
- Quoted: `std::string community_model_slug(const std::string& model) { return lower_ascii(model); }` … `const std::string folder = dir + "/runs/" + community_model_slug(row.model);`
- Impact: slug lowercases only; a model value containing `../../x` escapes the runs folder on write (non-atomic, follows symlinks). Same pattern: plan-answer `arch` joined to a fixtures directory, and pack architecture text joined into `…/data/profiles/<key>.prof`. Reachability is constrained (adapter must match arch; model value normally from registered pack identity) — unverified.
- Fix: sanitize to `[a-z0-9._-]` with no separators/`..`, or reject. Test: community row / plan answer with model/arch `../../tmp/x`.

### F-20 — Quality suite safetensors header: recursion + shape overflow
- `src/program/quality_suite.cpp:87,183-197`. Quoted: `count *= static_cast<uint64_t>(d);` … `if (count * static_cast<uint64_t>(ds) != nbytes)`
- Impact: `skip_json_value` recurses over nested arrays/objects with no depth cap; header may be 128 MiB, so `[[[[…` in metadata exhausts the stack. Shape product and byte count are unchecked: I64 shape `[2^61+1]` wraps byte count to 8, passes the length check against a small payload, then `out.resize(n)` attempts a huge allocation (and would copy OOB if it succeeded). Duplicate tensor names first-wins; trailing header garbage unchecked.
- Fix: depth cap in skip; checked product like `tensor_payload_bytes`. Test: header with shape `[2305843009213693953]`, dtype I64, offsets spanning 8 bytes.

### F-26 — Guard/script globals and caller contracts
- `src/program/grammar/guard.cpp`, `src/program/grammar/schema.cpp`, `src/program/script_guard.cpp`. Impact: `g_reply_form`/`g_tool_form` unsynchronized globals (data race if config changes mid-request); `Guard::scan` does not validate `first>=0`/null out; `refine_drafts` does not ensure `n_in<=max_k` or buffer capacity; `is_end`/`feed_state` deref `pv_.vocab` unchecked; script-guard `build()` mutates without the bias mutex and leaves a stale-size bias cache after rebuild (concurrent build/bias is a race; +inf/−inf bias combination yields NaN).
- Fix: synchronize or freeze globals at startup; validate scan/refine arguments; clear bias cache on rebuild.

### F-32 — Serve internal contracts: trusted counts/pointers across phases
- `src/program/serve/{decode_loop.hpp,prefix_anchor.hpp,prompt_parts.hpp,request_finish.cpp,request_prefill.cpp,request_restore.cpp,runtime.cpp,session_engine.cpp}`. Concrete instances: `spells_the_prompt` does not validate `k` (negative or `k>h` indexes `held[hi]` OOB, prefix_anchor.hpp:100-109); tail-role scan reads `ids[i+1]` with `i=n-1` when `turn_at==n` (request_prefill.cpp:60-63); `keep_check` with negative `prompt_cache` evicts to empty then touches `checks[0]`, and `slot_turn_checkpoint` can `erase(begin+size)` when the victim is `checks.size()` (runtime.cpp:396-408,522-523); `complete()` uses possibly-null `finish` in printf/strcmp and `clamp(lo>hi)` UB when `fresh<0`; `checkpoint_at` builds `prompt.begin()+to` without proving `to<=prompt.size()`; decode loop trusts backend T/accepted/row_cap and indexes `outv[a]`; `slot_ck` held across `make_room`/`park_current` vector mutation (unverified). Most need an inconsistent internal state rather than direct request control, hence Medium as a cluster.
- Fix: validate at phase boundaries (the values are already computed there); assert in debug builds. Tests: unit-level — `spells_the_prompt(k=h+1)`, `keep_check` with `prompt_cache=-1`, checkpoint victim = size case (root + only protected media checkpoints at cap).

### F-33 — Session engine async/lifetime edges
- `src/program/serve/session_engine.cpp`, `sfx_sync_task.hpp`. Impact: `prompt_sfx_begin` captures `ids32.data()` into an async task (safe only if finish strictly precedes any ids32 mutation — unverified); `session()`/`slot_session(b)` index unchecked; `prepare_image` trusts `n<=ids.size()`; `enc_command` reads whole image files unbounded and takes output paths from the protocol line (operator/protocol-controlled; a compromised front-end gets arbitrary file write of embedding records). Restore/swap running-state size checks are present and good.
- Fix: copy ids or document+assert the finish ordering; cap ENC input size; confine ENC output paths if the front-end is not fully trusted.

## Low

### F-21 — Duplicate GGUF metadata keys silently first-wins
- `gguf_reader.hpp:584` `meta_.emplace(std::move(key), read_value(c, t));` — unlike duplicate tensor names, which are refused (:590-596). Parser-differential risk for architecture/alignment/split keys. Fix: refuse duplicates like tensor names.

### F-22 — Split-GGUF filename shard probing
- `gguf_split.hpp`: shard count from filename up to 99999, each candidate path probed/opened — local path probing and slow-open DoS from a crafted filename; symlinks followed as normal. Fix: cap count to a sane bound and stop at first missing shard (if semantics allow).

### F-23 — Dequantizers take no lengths
- `include/basalt/artifact/dequant.hpp:368-370` `std::memcpy(out, p, (size_t)n * 4);` — negative `n` becomes a huge memcpy; f16/bf16 `p + 2*i` signed arithmetic overflows at very large n; all block dequantizers assume a full block and enough output space. Caller contract today; the self-test main honours it. Fix: span/length parameters or debug asserts.

### F-24 — UTF-8/escape leniency across scanners
- `json_scan.hpp`, `json_value.hpp`, tokenizer decode: overlong/surrogate/out-of-range sequences accepted, invalid escapes emitted as the escaped char, raw control characters accepted, lone surrogates encoded as invalid UTF-8, high surrogate + non-low `\uXXXX` underflows `lo - 0xDC00` into a huge code point. Mostly correctness/interop, but invalid bytes reaching downstream parsers is a confusion risk. Fix: validate in `next_cp`/`put_utf8` and the escape path.

### F-25 — Unchecked grammar accessors; fresh-name collision; duplicate rules
- `grammar.hpp` `rule_start`/`class_rep`/`Vocab::bytes` unchecked. `grammar.cpp:231-235` `ids[base + "_" + std::to_string(next)] = next;` — predefining e.g. `root_2` collides with a synthetic rule, overwriting the mapping; duplicate rule definitions silently overwrite. Escaped `\uD800`/`\U00110000` unvalidated in `character()`. Fix: fresh() loop until unused; warn/refuse duplicate definitions; validate escape range.

### F-27 — Model-layer contract gaps
- `decode_batch` covered in F-14. Also: `FlagArgs::take` past argc; `PackReads::get<T>` type confusion on second T; registry duplicate-arch destroys an adapter others may point at and `register_adapter(nullptr)` derefs; peer/split `open_` set before place succeeds; `flag_name` unchecked enum; `model_bit` 32-bit shift past 32 models; beside credit overdraw race / possible permanent wait; GraphLru pointer invalidation; batch window copy-before-cap and int32 position truncation; stage-tuner NaN handling and `lround(NaN)`. Internal/operator inputs mostly. Fix: boundary checks at each named site.

### F-28 — Batch/GPU check drivers trust sizes
- `src/model/batch_check.cpp`: negative/huge `n_vocab`/steps reach allocations; `check_mixed` derefs `peers[0]` when the peer list is empty and sets beside credit to INT64_MAX/2 without restoring (disables pacing afterwards). Fix: validate inputs; save/restore credit.

### F-29 — CLI/bench numeric parsing via atoi/atoll/sscanf
- `src/program/cli/arguments.cpp`, `src/program/bench_main.cpp`: partial values accepted (`12x` → 12), non-numeric → 0, overflow UB (`atoi`/`atoll`, `sscanf %d` in draft-log parsing). Operator input, but a wrapper passing through untrusted values inherits it. Fix: `from_chars` everywhere (already the pattern for newer flags).

### F-30 — Engine/generate trust in subprocess and backend returns
- `engine_session.cpp`: unbounded log line/INFO map, prefix-matched protocol replies, request `keys` inserted into a protocol line (newline = command injection if caller-controlled), `atoll`/`atof` on DONE fields. `generate/adapter.cpp`: image `at`/`n_rows`, reuse, draft/tree counts trusted; diagnostic logits sized by pack `n_vocab` uncapped; unsynchronized diagnostic globals. Fix: caps and validation at the protocol/backend boundary.

### F-34 — Grammar semantic surprises worth a deliberate decision
- `{m,n}` max>2000 → unbounded (F-02); duplicate rules overwrite (F-25); `advance()` consumes a token-reference while UTF-8 partial state is pending (correctness question); mask-cache pointers invalidated by next fill/clone (documented). No fix required if intended — document in the grammar spec.

### F-35 — Miscellaneous low-severity notes
- `pretok_cased` int run counter (>2^31 digits); `conv_cache::eviction_victim` n=0; `script_guard::check_window` argument relationships; `auto_plan` double→uint64 cast; `host_rates` 2 GiB probe and thread-failure termination; `load_summary` terminal escapes and cast UB; `gpu_select` empty/negative spec and NaN JSON; `kv_formats` unescaped JSON names; rope/route flag partial-value acceptance; `console_stats` unchecked slot; `decode_gaps` NaN counting; `logprobs`/`reply_rows` pointer trust; `media_cache` rows deref; `prompt_window` atoi; `sleep_order` wake-failure reporting; `state.hpp` negative-MiB shift wrap; `trace_reply` unsanitized protocol text; CLI startup `--model` pre-scan mismatches; token/oracle file caps. Each is a one-line guard at the named site.

## Coverage

- Reviewed: 1296/1296 functions, 105 files (`engine/program` 961, `engine/artifact` 68, `engine/model` 267).
- Unread: none in scope. Callees in core/kernel/spec/vision/platform were not reviewed; findings depending on them are marked unverified with exact tests.

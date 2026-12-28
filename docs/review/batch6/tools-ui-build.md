# Batch 6 review — tools / scripts / web UI / build

Static, line-by-line review only. Nothing was executed, built, installed or tested;
every runtime claim below is **unverified** and every test in scope is **unverified**.

## Coverage

Inventory: `docs/codegraph/functions.jsonl` (25,154 functions repo-wide).

| Subsystem | Functions |
|---|---:|
| tools | 503 |
| serve/web | 446 |
| tools/quality_suite | 58 |
| tools/migrations | 28 |
| tools/codegraph | 22 |
| scripts | 13 |
| root | 6 |
| cmake | 5 |
| tools/port | 4 (brief said 5; inventory has 4 — denominator uses inventory) |
| tools/vision | 2 |
| **Total in stated scope** | **1087** |
| minus vendored `serve/web/marked.js` (tagged `vendored`, excluded) | **−32** |
| **Reviewed denominator** | **1087 − 32 = 1055** |

All 1055 are listed by name in §4, grouped by file (68 files). Non-function files
also read line by line: `CMakeLists.txt` (3,661 lines; target/source lists skimmed,
all custom commands/definitions/grep-audited), `CMakePresets.json`,
`cmake/presets/{Linux,Windows}.json`, all `cmake/*.cmake`, `tools/vision/CMakeLists.txt`,
`Dockerfile`, `.dockerignore`, `requirements.txt`, `requirements-test.txt`,
`scripts/install.sh`, `scripts/install.ps1`, `scripts/audit-public-sanitization.sh`,
`serve/web/index.html`. CSS and i18n dictionaries are outside the function inventory;
server-side API validation is another batch. The codegraph inventory is heuristic
(regex/brace tracking for C/JS/shell), so 1055 is coverage against the inventory,
not proof no other functions exist.

## 1. Findings

### High

**F1. High / supply-chain — download-and-execute advice, unpinned.**
`scripts/install.ps1:112`: `irm https://astral.sh/uv/install.ps1 | iex` (quoted in the
"uv not found" message). Impact: anyone following the installer's own advice executes
unpinned remote code with no hash/signature check. `scripts/install.sh:153` only links
docs but claims "CMake will fetch uv if needed" — no uv fetching exists in CMake
(grep: no FetchContent/ExternalProject/`file(DOWNLOAD)`/curl/wget anywhere in
CMakeLists/cmake/scripts), so the claim is false and the Python env step
(`uv sync`, gated on `pyproject.toml`, which is absent at root) is a no-op in this tree.
Fix: pin uv version + hash, or vendor/document a verified install; delete the false claim.

**F2. High / privilege+exposure — container runs as root, bound to all interfaces.**
`Dockerfile` final stage has no `USER`; `Dockerfile:100`:
`ENTRYPOINT ["basalt", "serve", "--config", "/data/basalt_config.json", "--host", "0.0.0.0"]`.
Impact: default deployment is a root process (typically with GPU device mounts)
listening externally; an API key is optional and only mentioned in a comment.
Fix: non-root `USER`, default `--host 127.0.0.1`, require/document the key, add `HEALTHCHECK`.

**F3. High / XSS-adjacent — API key in `sessionStorage`, no CSP.**
`serve/web/lock.js:12-13`: `sessionStorage.setItem("basalt.key", k)`; every page reads
it and sends `Authorization: Bearer …` (app/bench/chat/monitor/topbar). Key is never in
a URL (good), but any XSS reads it; `index.html` has no CSP meta and no SRI (scripts are
same-origin, no CDN — good). No logout/clear-key path exists. Fix: CSP header/meta
(`default-src 'self'`), consider HttpOnly cookie session, add key clearing.

### Medium

**F4. Medium / SSRF+credential — prefix URL allowlist.**
`tools/llm_review.py:31`: `cfg["base"].startswith("http://localhost")` (and `127.0.0.1`).
`http://localhost.evil.example` / `http://127.0.0.1.evil.example` pass, and the bearer
key is then sent there. Env is operator-controlled, so this bites when CI config/secrets
are attacker-influenced. Fix: `urllib.parse` + exact hostname match.

**F5. Medium / supply-chain — mutable base image, unpinned apt, hashless pip.**
`Dockerfile:33-36,64`: `FROM rocm/dev-ubuntu-24.04:${ROCM_TAG}` (tag `10.2.0-full`, no
digest). `Dockerfile:45-48,68-73`: `apt-get install -y` unpinned in both stages.
`Dockerfile:60-61`: `pip install -r requirements.txt` — versions are exact-pinned
(numpy/jinja2/markupsafe/regex/pyyaml/tqdm/pillow/pypdf/psutil; test file adds
safetensors) but no hashes, no `--require-hashes`, transitive deps unlocked.
Fix: digest-pin base, snapshot/pin apt, hash-locked requirements.

**F6. Medium / build-context leakage.**
`Dockerfile:51`: `COPY . /opt/basalt/`. `.dockerignore` excludes build/dist/.venv/models
and model/archive patterns but not `.git`, local config or secret files. Final stage
copies selected trees only (`Dockerfile:79-88`), so exposure is builder cache/context
sharing, not the shipped image directly. Fix: allowlist copy or broaden `.dockerignore`.

**F7. Medium / XSS (conditional) — unescaped server fields in monitor.**
`serve/web/monitor.js:64-67`: `data-id="${r.id}"`, `<span class="state" data-s="${esc(r.state)}">${r.state}…`,
`HTTP ${r.http_status}`; `monitor.js:125`: `data-open="${key}"` (key from `d.id`).
Elsewhere escaping is consistent (`esc()`/`chatEsc()`/`textContent`; log lines use
`textContent`, `app.js:937-944`). If request ids/state/status are ever attacker-influenced
(they describe API callers), this is attribute-breakout XSS — which then steals the F3 key.
Fix: escape/coerce every interpolation; numeric-coerce status.

**F8. Medium / markdown renderer reliance.**
`serve/web/chat.js:14-35` customises vendored marked well: raw HTML escaped, images
reduced to alt text, links http(s)-only with escaped href + `rel="noopener noreferrer"`,
code/lang escaped. Residual risk: table renderer delegates to the vendored prototype
(`chat.js:29`) and marked itself is excluded from this batch, so cell/header escaping,
autolinks and entity tricks are **unverified**. Fix: add XSS regression tests for tables/
autolinks/entities; keep marked version pinned and reviewed.

**F9. Medium / parser DoS — GGUF reader trusts all counts.**
`tools/gguf_reader.py`: `n_kv`, `n_tensors`, string/array lengths and `n_dims` are
trusted; `fh.read(n)` can attempt huge allocation, short reads raise `struct.error`,
unknown metadata/array types raise `KeyError`, nested arrays unhandled, metadata
alignment unchecked, tensor offsets/shapes not validated against file size, duplicate
names unchecked. Model files are commonly downloaded — treat as untrusted.
Fix: bound every count/length against remaining file size, typed errors.

**F10. Medium / parser robustness — model-file reader.**
`tools/model_file.py`: header read without minimum-size check (`struct.error` on short
file); section count not checked against `MAX_SECTIONS`; offsets/sizes not validated
against file size, overlaps/duplicates (later wins) unchecked, name UTF-8 can raise;
`read(name)` loads a whole section into memory. Writer: `add_file` negative offset/size
unchecked, `add_parts` align 0/negative breaks, no fsync/context manager, partial file
on exception. (`append_section`/`undo_append` are much more careful; still TOCTOU
between checks and writes.) Fix: validate table fully before use; stream large sections.

**F11. Medium / C++ parser UB — quality-suite projector.**
`tools/quality_suite/llama_project.cpp`: unchecked `fopen` then `fread` on possibly-null
`FILE*`; file-supplied counts drive `vector` resize (negative/huge → crash/overflow);
token ids/positions index logits unvalidated; `partial_sort(ord.begin(), ord.begin()+4097)`
is UB if vocab < 4097; check mode loops model A's vocab indexing model B's logits;
`ub` from `atoi` can be 0/negative (infinite loop); `ngl` argument ignored (hardcoded 99);
unchecked `fwrite`/`fclose`. Local research tool, but inputs are files. Fix: validate
counts/ids/vocab equality, check all IO.

**F12. Medium / C++ protocol — vision helper.**
`tools/vision/vision.cpp`: reads whole image into memory with no size cap; output path
overwritten via `fopen(...,"wb")`; `fclose` result unchecked (flush errors reported OK);
encoder output size not validated before `fwrite(out.data(), sizeof(float)*n_embd, n, o)`
(short vector = out-of-bounds read); video slicing assumes exact patch counts;
`atoi` threads/max_tokens unvalidated; error lines embed paths, so a newline in a path
forges protocol lines for the stdout-parsing caller. Fix: size caps, validate sizes,
check close, sanitise protocol output.

**F13. Medium / packaging — symlink following into release archives.**
`tools/package_release.py`: members via `rglob`, `is_file()` follows symlinks, so a
symlink inside a packed tree packs content from outside the root under the link path;
no symlink/special-file/case-collision/duplicate-path checks; archive written directly
to final path (partial on failure); skip list narrow, so local config/secrets placed
under packed trees (`serve`, `docs`, data) ship. Tag/platform validation and uid/gid/mode
normalisation are good. Fix: reject symlinks, atomic write, deny-list secret-like names.

**F14. Medium / load tool footgun.**
`tools/serve_soak.py:31,89`: always `http.client.HTTPConnection` regardless of URL
scheme; path/query/userinfo ignored; hardcoded `"x-api-key": "k"` (`:33,100`); unbounded
`r.read()`/stream lines; no guard against targeting a remote/production host while
generating cancels/over-long prompts/images. Fix: honour scheme, refuse non-local hosts
without explicit flag, cap reads.

**F15. Medium / secret-scanner gaps.**
`scripts/audit-public-sanitization.sh`: `git grep -IEn` skips binary files, untracked
files unscanned; patterns cover only private-key headers and two token shapes (no
generic API keys/passwords/cloud keys); allowlist (line 93) suppresses any line
containing an allowed substring; `git log --all -p` into a `mktemp` file can be huge
and holds full history at default temp permissions; commit-email check is one narrow
pattern. It is a sanitisation check, not a complete secret scanner — don't rely on it
as one. Fix: real scanner (e.g. gitleaks) + binary/untracked coverage.

**F16. Medium / host injection via env.**
`tools/community_sync.py:32`: `R2_HOST = "{account}.r2.cloudflarestorage.com"` with the
account id from env interpolated unvalidated (dots/slashes/userinfo change the host);
success/error bodies read unbounded. Signing itself is careful; secret never printed.
Fix: validate account id charset; cap body reads.

**F17. Medium / prompt-injection surface in chat tools.**
`serve/web/chat.js:473-488`: model-supplied `search_docs`/`read_doc` arguments go to the
server (path validation is server-side, other batch); `live_state` sends a state snapshot
plus the loaded model's full config entry to the model (`chat.js:236-239,478-479`), and
tool results feed back into the transcript persisted in `sessionStorage`. If the config
entry ever contains credentials/paths, they enter model context and stored chat.
Fix: allowlist config fields sent; cap tool-result size; confirm before doc reads if
docs are sensitive.

### Low / robustness

**F18. Low / stream parsers.** `serve/web/logs.js:4-16` caps frames at 8 MiB (good) but
`JSON.parse` throws on malformed frames; `chat.js:50-60` SSE parser has no buffer cap
and unguarded `JSON.parse` — a hostile/buggy server stream grows memory or breaks chat.
Topbar stream (`topbar.js:26-63`) retries every 2 s forever, including after an oversized
frame. Fix: cap + catch in both parsers, backoff.

**F19. Low / storage assumptions.** `serve/web/i18n.js:31,64` unguarded
`localStorage` get/set can throw in blocked contexts and break the UI; `t()` assumes the
dictionary exists. Chat/bench `sessionStorage` writes are guarded but silently drop data
at quota. Fix: guard like chat.js does.

**F20. Low / install-script inconsistencies.** `install.ps1:14-15` arch list omits
`gfx1103` (present in `install.sh` and presets). `install.sh` usage says `--skip-doctor`
skips `bin/caldera doctor` but runs `bin/basalt-device` (`install.sh:259-263`);
`install.ps1:212-214` runs `caldera.cmd doctor`. PowerShell script doesn't check native
exit codes for `uv sync`/doctor. Both scripts execute tools found via `PATH` after
prepending ROCm/HIP dirs from env/defaults — normal for build scripts, but it is a
trusted-toolchain assumption worth stating. No sudo/elevation; argument quoting is
generally safe; `--build-dir`/`--arch`/`--preset` values pass through to CMake.
Fix: align arch lists/doctor behaviour; check `$LASTEXITCODE`.

**F21. Low / build hygiene.** `cmake/platform.cmake` ships executables into source-tree
`bin/` (out-of-source builds clobber a shared tree). `CMakeLists.txt:1683` embeds
absolute source/build paths in bench compile definitions (binary info leak,
non-reproducible). No explicit hardening flags found (`-fstack-protector`,
`_FORTIFY_SOURCE`, RELRO/PIE, `/GS`, `/guard:cf` — grep clean; PIE only mentioned in a
comment at `CMakeLists.txt:62-63`), so hardening depends on distro/toolchain defaults.
Custom commands are benign (manifest copy, cuobjdump stack check, ROCm DLL copy, git
stamp); no `install()` rules surfaced. `cmake/check_kernel_stack.cmake` executes a
caller-supplied `${CUOBJDUMP}`; `cmake/git_stamp.cmake` runs git at configure time.
Fix: explicit hardening flags; relative paths; build-tree output dir.

**F22. Low / migration tools.** `tools/migrations/basalt_v1_to_v2.py`: `.partial` path
unlinked then created — pre-planted symlink race; `meta` JSON assumed dict (crash on
non-dict); whole `dense.index` read into memory; output parent not created; no fsync
before `os.replace`; same-file check misses hardlink aliases. Config migration preserves
unknown keys (possibly secrets) into output and silently overwrites duplicate keys after
normalisation (`api_key` vs `api-key`); exclusive-create output is good.
Fix: `O_EXCL`/no-follow create, type checks, fsync, warn on preserved secret-like keys.

**F23. Low / writers.** `tools/gguf_writer.py`: whole file built in memory, non-atomic
write, `alignment=0` divides by zero, `add_raw` length vs shape/type unchecked,
duplicate tensors allowed, NaN/Inf weights and fp16 scale overflow unchecked, self-check
temp dir not cleaned. `tools/codegraph/codegraph.py`: reads every source file fully with
no size cap, writes generated docs non-atomically, markdown tables don't escape
`|`/newlines in names/paths, heuristic parsers can miss/merge functions (inventory
itself may undercount). Fix: validate + atomic writes.

**F24. Low / engine-spawning test tools.** Identity/agreement/ppl tools
(`batch_identity`, `greedy_identity`, `gpu_identity`, `distribution_agreement`,
`forced_score_agreement`, `ppl_gate`, sampler reference) spawn an operator-supplied
binary with argv lists (no shell — good) but several block on `readline()` for READY
with no timeout, truncate stderr logs, leave temp dirs, and trust fixture/token formats;
`ppl_gate.py:56-57` trusts header counts (`struct.unpack(f"<{n_ctx*n_chunk}i", …)`);
sampler reference `subprocess.run` has no timeout (`koboldcpp_sampler_reference.py:220`).
`tools/qwen4_golden.py:148-153` deliberately `exec_module`s reference code from a
user-supplied dir — arbitrary code execution by design; trusted input only, document it.
Fix: timeouts everywhere; document trusted-input tools.

**F25. Low / quality-suite scripts.** `extract.py`/`gen.py` run argparse/work at import
time; `gen.py` does `glob(...)[0]` unchecked; `extract.py` hashes only the checkpoint
index JSON (not weight shards) and `--model-sha` overrides the recorded hash unverified;
`score.py` file-supplied offsets/counts drive allocation/indexing, bootstrap allocates
B×nconv, and `json.dump(res, open(a.json, "w"))` leaks the handle. Parquet/safetensors/
npz inputs are trusted parsers. Fix: `main()` guards, verify shard hashes, close files.

**F26. Low / misc tools.** `tools/check_benchmarks.py --fix` rewrites JSON in place
(non-atomic). `check_isa_isolation.py:37` hardcodes a Windows LLVM path fallback;
subprocess calls lack timeouts in several checkers; `check_pdl_order.py` runs
caller-supplied `cuobjdump`/`c++filt` from PATH. `tools/port/extract_ggml_neon.py`:
`evaluate` splits `||` before `&&` with no parentheses, unknown `||` terms keep the whole
expression, `unifdef` stack underflows on stray `#elif/#else/#endif`, `chunks` raises
`IndexError` at EOF, output overwrites a checked-in C file directly, argv unchecked.
`tools/iq_fixture.py` rows/cols weakly validated before allocation. `tools/tokenizer.py`
builds BPE from GGUF metadata (special-token alternation escaped, longest-first — good)
but metadata sizes/token bounds are trusted. `tools/ggufq.py` relies on `assert` for
shape/dtype invariants (disabled under `-O`). `tools/dmtp_reference.py` uses safetensors
+ `np.load` (pickle off by default) on trusted checkpoints; `--ctx` can allocate heavily.
Community/code-review tools are comparatively strong: deterministic gate, fail-closed
LLM verdicts, reply caps, key scrubbing, diff treated as data — residual gaps are
display-name author comparison, whole-file reads without size caps in the gate,
terminal-escape injection when printing untrusted author/reason strings, markdown
sanitisers that don't neutralise every construct, and raw off-schema model replies
printed to job logs (`tools/code_review.py:249`, up to 1500 chars — could echo prompt
secrets). No `eval`/`exec`/`pickle`/`yaml.load`/`torch.load`/`shell=True`/`os.system`
found in scope; subprocess is argv-list form throughout (argument-injection via values
starting with `-` remains possible where `--` separators are absent, e.g. git/gh calls
with PR-derived refs).

**F27. Low / web UI misc.** Relative fetch paths (`v1/load`, `api/docs/…`) assume the UI
is served at root; under a subpath prefix, calls (with the bearer key) go to the wrong
path. `index.html:11-12` font preloads use `fonts/…` while other assets use `web/…` —
verify server routing. Log `className = e.lvl` allows class injection (styling only).
Bench result restored from `sessionStorage` is trusted for rendering. Share card fetches
`web/mark.svg` unauthenticated and `btoa`s it (throws on non-Latin-1). Model output
rendering re-runs markdown per frame on the live turn (large outputs = jank/ReDoS surface
in the vendored parser, unverified).

## 2. Build / supply-chain summary

| Area | State |
|---|---|
| CMake downloads | None found (no FetchContent/ExternalProject/file(DOWNLOAD)/curl/wget) |
| Base image | Mutable tag, no digest (F5) |
| apt | Unpinned, both stages (F5) |
| pip | Exact versions, no hashes/lock (F5) |
| uv | `irm … \| iex` advice; false "CMake will fetch" claim; env step no-op (F1) |
| Privilege | No sudo in install scripts; container root + 0.0.0.0 (F2) |
| Presets | Linux/Windows JSON read; arch list mismatch vs install.ps1 (F20) |
| Hardening flags | None explicit; toolchain defaults (F21) |

## 3. Web UI summary

| Area | State |
|---|---|
| Model-output XSS | Markdown renderer escapes HTML/images/links well; table path unverified (F8) |
| innerHTML sinks | 14 outside marked; mostly escaped; monitor fields unescaped (F7) |
| Token storage | `sessionStorage`, bearer header only, never URL; no CSP/logout (F3) |
| API calls | All authenticated when key present except static SVG fetch; relative-path assumption (F27) |
| Stream parsers | Log parser capped; chat SSE uncapped (F18) |

## 4. Function inventory (1055 = 1087 − 32 vendored marked.js)

One line per in-scope function; trivial helpers/test cases grouped by file with
name-derived descriptions. All tests **unverified** (static review only).

#### cmake/arm64.cmake (cmake, 4 functions)

- `basalt_arm64_global_flags` (cmake/arm64.cmake:10, 5L) — basalt arm64 global flags
- `basalt_drop_sources` (cmake/arm64.cmake:24, 5L) — basalt drop sources
- `basalt_arm64_kernels_cpu` (cmake/arm64.cmake:32, 15L) — basalt arm64 kernels cpu
- `basalt_arm64_disable` (cmake/arm64.cmake:49, 10L) — Tests and benches of the x86 kernels alone: not built, and their ctest entries disabled.

#### cmake/platform.cmake (cmake, 1 functions)

- `basalt_ship_to_bin` (cmake/platform.cmake:52, 3L) — basalt ship to bin

#### CMakeLists.txt (root, 6 functions)

- `_basalt_labelled_test` (CMakeLists.txt:101, 5L) — `gpu` tests need a device. `ctest -L cpu` is what the hosted CI runs.
- `basalt_cpu_test` (CMakeLists.txt:106, 3L) — basalt cpu test
- `basalt_gpu_test` (CMakeLists.txt:109, 3L) — basalt gpu test
- `basalt_mark_hip_sources` (CMakeLists.txt:193, 3L) — basalt mark hip sources
- `basalt_mark_hip_sources` (CMakeLists.txt:212, 2L) — basalt mark hip sources
- `basalt_embed_manifest` (CMakeLists.txt:252, 20L) — basalt embed manifest

#### scripts/audit-public-sanitization.sh (scripts, 5 functions)

- `usage` (scripts/audit-public-sanitization.sh:13, 12L) — usage
- `filter_jira_hits` (scripts/audit-public-sanitization.sh:96, 17L) — filter jira hits
- `filter_benign` (scripts/audit-public-sanitization.sh:113, 4L) — filter benign
- `scan_git_files` (scripts/audit-public-sanitization.sh:117, 32L) — scan git files
- `scan_git_history` (scripts/audit-public-sanitization.sh:149, 49L) — scan git history

#### scripts/install.ps1 (scripts, 3 functions)

- `Write-Info` (scripts/install.ps1:17, 5L) — write-info
- `Fail` (scripts/install.ps1:22, 6L) — fail
- `Get-DetectedRdnaArchs` (scripts/install.ps1:116, 17L) — 5. Resolve GPU architecture targets.

#### scripts/install.sh (scripts, 5 functions)

- `usage` (scripts/install.sh:13, 16L) — usage
- `die` (scripts/install.sh:29, 5L) — die
- `info` (scripts/install.sh:34, 4L) — info
- `version_ge` (scripts/install.sh:38, 15L) — version ge
- `detect_gpu_archs` (scripts/install.sh:157, 37L) — 2. Resolve GPU architecture targets.

#### serve/web/app.js (serve/web, 170 functions)

- `clamp` (serve/web/app.js:6, 1L) — clamp
- `num` (serve/web/app.js:7, 1L) — num
- `fmt` (serve/web/app.js:8, 1L) — fmt
- `p2` (serve/web/app.js:9, 1L) — p2
- `clock` (serve/web/app.js:10, 1L) — clock
- `gib` (serve/web/app.js:11, 1L) — gib
- `esc` (serve/web/app.js:13, 1L) — esc
- `html` (serve/web/app.js:15, 1L) — html
- `text` (serve/web/app.js:16, 1L) — text
- `kt` (serve/web/app.js:18, 1L) — kt
- `lim` (serve/web/app.js:19, 1L) — lim
- `tick` (serve/web/app.js:20, 1L) — tick
- `storeGet` (serve/web/app.js:23, 1L) — store get
- `storeSet` (serve/web/app.js:24, 1L) — store set
- `apiKey` (serve/web/app.js:25, 1L) — api key
- `ahead` (serve/web/app.js:34, 1L) — ahead
- `tail` (serve/web/app.js:38, 1L) — tail
- `v` (serve/web/app.js:38, 1L) — v
- `stats` (serve/web/app.js:39, 2L) — stats
- `busyStats` (serve/web/app.js:43, 1L) — busy stats
- `nice` (serve/web/app.js:46, 1L) — nice
- `lines` (serve/web/app.js:48, 9L) — lines
- `poly` (serve/web/app.js:57, 1L) — poly
- `area` (serve/web/app.js:58, 1L) — area
- `sbChart` (serve/web/app.js:62, 9L) — sb chart
- `spark` (serve/web/app.js:71, 5L) — spark
- `miniChart` (serve/web/app.js:78, 6L) — `shown`: the number above the chart, so an idle chart's axis is not smaller than its headline
- `y` (serve/web/app.js:80, 1L) — `shown`: the number above the chart, so an idle chart's axis is not smaller than its headline
- `hoverChart` (serve/web/app.js:86, 29L) — chart is redrawn on every poll, so the pointer's position is kept on the container and the overlay is put back after each draw.
- `paint` (serve/web/app.js:88, 12L) — paint
- `at` (serve/web/app.js:103, 2L) — at
- `big` (serve/web/app.js:117, 1L) — ---- session figures ----
- `dur` (serve/web/app.js:118, 1L) — ---- session figures ----
- `uptime` (serve/web/app.js:119, 1L) — ---- session figures ----
- `cached` (serve/web/app.js:121, 1L) — the conversation cache, only when something is cached and a model is up
- `usd` (serve/web/app.js:122, 1L) — the conversation cache, only when something is cached and a model is up
- `drawTotals` (serve/web/app.js:123, 12L) — the conversation cache, only when something is cached and a model is up
- `heatAt` (serve/web/app.js:138, 6L) — heat at
- `heatTop` (serve/web/app.js:144, 1L) — heat top
- `drawHero` (serve/web/app.js:149, 35L) — draw hero
- `mapLayout` (serve/web/app.js:195, 16L) — map layout
- `buildMap` (serve/web/app.js:211, 23L) — build map
- `pts` (serve/web/app.js:220, 1L) — pts
- `paintMap` (serve/web/app.js:235, 7L) — paint map
- `splitCells` (serve/web/app.js:243, 8L) — split cells
- `drawSplit` (serve/web/app.js:251, 5L) — draw split
- `drawExpertMap` (serve/web/app.js:256, 9L) — draw expert map
- `actGeom` (serve/web/app.js:272, 9L) — prefers-reduced-motion keeps the heat and drops the sparks and ripples, one still frame a second. ----
- `actFeed` (serve/web/app.js:282, 13L) — rates: each cell's lookups a second, or null when there is no map
- `actTarget` (serve/web/app.js:296, 1L) — a cell's heat for its rate: 0 at the quieter cells, 1 at the busy end
- `actKick` (serve/web/app.js:297, 5L) — a cell's heat for its rate: 0 at the quieter cells, 1 at the busy end
- `actLoop` (serve/web/app.js:302, 10L) — act loop
- `actHex` (serve/web/app.js:312, 5L) — act hex
- `sweepFrame` (serve/web/app.js:318, 23L) — sweep frame
- `actFrame` (serve/web/app.js:341, 45L) — act frame
- `swatch` (serve/web/app.js:389, 1L) — swatch
- `legend` (serve/web/app.js:390, 6L) — legend
- `drawExperts` (serve/web/app.js:396, 27L) — draw experts
- `drawWeights` (serve/web/app.js:425, 24L) — draw weights
- `B` (serve/web/app.js:426, 1L) — b
- `fromHash` (serve/web/app.js:452, 1L) — from hash
- `tab` (serve/web/app.js:453, 1L) — tab
- `setTab` (serve/web/app.js:454, 5L) — set tab
- `onKey` (serve/web/app.js:460, 2L) — on key
- `drawTabs` (serve/web/app.js:467, 12L) — draw tabs
- `drawPanes` (serve/web/app.js:479, 5L) — draw panes
- `link` (serve/web/app.js:486, 1L) — link
- `bar` (serve/web/app.js:487, 1L) — bar
- `kc` (serve/web/app.js:488, 1L) — kc
- `kn` (serve/web/app.js:489, 1L) — kn
- `pctOf` (serve/web/app.js:490, 1L) — pct of
- `slotWord` (serve/web/app.js:491, 1L) — slot word
- `accept` (serve/web/app.js:493, 1L) — accept
- `prefixHit` (serve/web/app.js:494, 1L) — prefix hit
- `drafts` (serve/web/app.js:495, 1L) — drafts
- `mine` (serve/web/app.js:497, 1L) — mine
- `slotRows` (serve/web/app.js:498, 24L) — slot rows
- `seg` (serve/web/app.js:522, 1L) — seg
- `ep` (serve/web/app.js:523, 1L) — ep
- `kv` (serve/web/app.js:524, 1L) — kv
- `kvs` (serve/web/app.js:525, 1L) — kvs
- `settled` (serve/web/app.js:529, 6L) — settled
- `slotParts` (serve/web/app.js:535, 5L) — slot parts
- `slotSections` (serve/web/app.js:540, 38L) — slot sections
- `pct` (serve/web/app.js:545, 1L) — pct
- `head` (serve/web/app.js:547, 1L) — head
- `cellBlock` (serve/web/app.js:579, 12L) — a small block of hex cells in the tier colours, echoing the hero map: 60 cells, one per 1/60 of this slot's lookups
- `slotStrip` (serve/web/app.js:592, 9L) — slot strip
- `y` (serve/web/app.js:594, 1L) — y
- `slotCard` (serve/web/app.js:601, 9L) — slot card
- `slotsDown` (serve/web/app.js:611, 7L) — slots down
- `card` (serve/web/app.js:613, 3L) — card
- `drawSlots` (serve/web/app.js:619, 15L) — with many slots only the busy ones and those that ran in the last 60 s are listed, the rest being idle capacity
- `requestsPane` (serve/web/app.js:636, 30L) — ---- Requests: queue and history | tokens per request | last and best, cache | totals ----
- `kn` (serve/web/app.js:646, 1L) — kn
- `th` (serve/web/app.js:648, 1L) — th
- `before` (serve/web/app.js:650, 3L) — prefill is the rate the hero's "last read" uses, so a follow-up that read only a few tokens past its cache shows none
- `after` (serve/web/app.js:653, 1L) — after
- `mss` (serve/web/app.js:666, 1L) — mss
- `queuePane` (serve/web/app.js:667, 9L) — queue pane
- `ctxHistory` (serve/web/app.js:677, 20L) — ctx history
- `lastList` (serve/web/app.js:697, 10L) — last list
- `cacheList` (serve/web/app.js:707, 8L) — cache list
- `sessionList` (serve/web/app.js:715, 9L) — session list
- `drawReq` (serve/web/app.js:724, 3L) — draw req
- `drawStats` (serve/web/app.js:728, 4L) — Stats: the tokens of the recent requests, the last request with the best since the server started, and the totals
- `sbRow` (serve/web/app.js:734, 1L) — sb row
- `r0` (serve/web/app.js:735, 1L) — r0
- `sbLoad` (serve/web/app.js:736, 4L) — sb load
- `sbPower` (serve/web/app.js:740, 4L) — sb power
- `sbTemp` (serve/web/app.js:744, 4L) — sb temp
- `gpuMeta` (serve/web/app.js:748, 1L) — gpu meta
- `vramRow` (serve/web/app.js:749, 1L) — vram row
- `sbGpu` (serve/web/app.js:750, 5L) — sb gpu
- `sbTable` (serve/web/app.js:755, 17L) — sb table
- `series` (serve/web/app.js:763, 2L) — the mean load and total power of all cards, sample by sample
- `sum` (serve/web/app.js:767, 1L) — sum
- `labelledBar` (serve/web/app.js:773, 7L) — labelled bar
- `need` (serve/web/app.js:776, 1L) — need
- `VP` (serve/web/app.js:781, 1L) — vp
- `vramSplit` (serve/web/app.js:782, 6L) — vram split
- `mb` (serve/web/app.js:788, 1L) — mb
- `cells` (serve/web/app.js:790, 1L) — cells
- `when` (serve/web/app.js:791, 1L) — when
- `gpuDetail` (serve/web/app.js:792, 8L) — gpu detail
- `gpuRich` (serve/web/app.js:800, 5L) — gpu rich
- `gpuFoot` (serve/web/app.js:805, 4L) — gpu foot
- `drawHw` (serve/web/app.js:809, 25L) — draw hw
- `title` (serve/web/app.js:813, 1L) — title
- `ccd` (serve/web/app.js:819, 1L) — ccd
- `mix` (serve/web/app.js:841, 1L) — prefers-reduced-motion draws one still frame. ----
- `saverLayout` (serve/web/app.js:842, 14L) — saver layout
- `near` (serve/web/app.js:852, 1L) — the mark: the cell nearest the centre and its six neighbours
- `hexPath` (serve/web/app.js:856, 5L) — hex path
- `saverFrame` (serve/web/app.js:861, 21L) — saver frame
- `d` (serve/web/app.js:873, 1L) — d
- `still` (serve/web/app.js:882, 1L) — still
- `saverLoop` (serve/web/app.js:883, 5L) — saver loop
- `saver` (serve/web/app.js:888, 9L) — saver
- `draw` (serve/web/app.js:900, 21L) — ---- the whole page ----
- `total` (serve/web/app.js:903, 1L) — total
- `shortLog` (serve/web/app.js:924, 7L) — short log
- `k` (serve/web/app.js:925, 1L) — k
- `srcTag` (serve/web/app.js:936, 1L) — src tag
- `lineEl` (serve/web/app.js:937, 9L) — line el
- `append` (serve/web/app.js:946, 14L) — append
- `drawTicker` (serve/web/app.js:970, 1L) — the footer's newest line, and the log itself: the entries, or the note that stands in for them
- `drawLogNote` (serve/web/app.js:971, 3L) — the footer's newest line, and the log itself: the entries, or the note that stands in for them
- `clearLog` (serve/web/app.js:974, 5L) — clear log
- `fresh` (serve/web/app.js:990, 1L) — fresh
- `drawLogStatus` (serve/web/app.js:996, 2L) — draw log status
- `openSupport` (serve/web/app.js:1001, 13L) — open support
- `link` (serve/web/app.js:1006, 1L) — link
- `priceVal` (serve/web/app.js:1017, 1L) — price val
- `pricePreview` (serve/web/app.js:1019, 8L) — the dialog's live figure: the same formula as serve/totals.py, from the counts and the rates as typed
- `cost` (serve/web/app.js:1023, 1L) — cost
- `openPricing` (serve/web/app.js:1027, 28L) — open pricing
- `field` (serve/web/app.js:1031, 2L) — field
- `short` (serve/web/app.js:1056, 1L) — short
- `priceMeta` (serve/web/app.js:1057, 1L) — price meta
- `priceMsg` (serve/web/app.js:1060, 6L) — price msg
- `drawPricing` (serve/web/app.js:1067, 6L) — what the open dialog shows of the totals and the date: redrawn on a language switch with the rest
- `resetLabel` (serve/web/app.js:1073, 1L) — reset label
- `authHeaders` (serve/web/app.js:1074, 1L) — auth headers
- `savePricing` (serve/web/app.js:1075, 10L) — save pricing
- `resetTotals` (serve/web/app.js:1086, 18L) — reset totals
- `start` (serve/web/app.js:1124, 6L) — start
- `stop` (serve/web/app.js:1131, 7L) — stop
- `state` (serve/web/app.js:1139, 1L) — the shell's state stream, while shown: null when the server is locked or offline
- `unlocked` (serve/web/app.js:1141, 1L) — the key was accepted: the log stream starts over with it

#### serve/web/bench.js (serve/web, 29 functions)

- `benchPayload` (serve/web/bench.js:16, 2L) — bench payload
- `benchFiller` (serve/web/bench.js:21, 14L) — bench filler
- `rnd` (serve/web/bench.js:23, 1L) — rnd
- `pick` (serve/web/bench.js:24, 1L) — pick
- `benchPrefillPayload` (serve/web/bench.js:35, 3L) — bench prefill payload
- `benchBody` (serve/web/bench.js:38, 1L) — bench body
- `benchSpec` (serve/web/bench.js:42, 4L) — without draft counters.
- `benchTimings` (serve/web/bench.js:47, 11L) — bench timings
- `t` (serve/web/bench.js:48, 1L) — t
- `take` (serve/web/bench.js:50, 1L) — take
- `benchRow` (serve/web/bench.js:59, 2L) — what a fixture keeps: generation rows read decode, prefill reads the prompt rate
- `BTBench` (serve/web/bench.js:64, 2L) — btbench
- `t` (serve/web/bench.js:65, 1L) — t
- `esc` (serve/web/bench.js:66, 1L) — esc
- `key` (serve/web/bench.js:71, 1L) — key
- `saved` (serve/web/bench.js:72, 1L) — saved
- `save` (serve/web/bench.js:73, 1L) — private mode: the card still shows
- `fmt` (serve/web/bench.js:74, 1L) — fmt
- `rowHtml` (serve/web/bench.js:76, 8L) — row html
- `panel` (serve/web/bench.js:84, 12L) — panel
- `draw` (serve/web/bench.js:96, 11L) — draw
- `tickRows` (serve/web/bench.js:108, 4L) — the running rows' timers only: the panel is not rebuilt, so focus and hover survive
- `close` (serve/web/bench.js:112, 7L) — close
- `onKey` (serve/web/bench.js:119, 1L) — on key
- `cancel` (serve/web/bench.js:120, 7L) — cancel
- `post` (serve/web/bench.js:128, 10L) — post
- `start` (serve/web/bench.js:138, 26L) — start
- `show` (serve/web/bench.js:164, 5L) — show
- `open` (serve/web/bench.js:169, 14L) — open

#### serve/web/chat.js (serve/web, 70 functions)

- `chatEsc` (serve/web/chat.js:8, 1L) — chat esc
- `CHAT_MD` (serve/web/chat.js:14, 2L) — chat md
- `heading` (serve/web/chat.js:20, 1L) — heading
- `link` (serve/web/chat.js:21, 4L) — link
- `code` (serve/web/chat.js:25, 4L) — code
- `lang` (serve/web/chat.js:26, 1L) — lang
- `table` (serve/web/chat.js:29, 1L) — table
- `chatRender` (serve/web/chat.js:33, 4L) — chat render
- `chatSplit` (serve/web/chat.js:38, 11L) — chat split
- `chatFrames` (serve/web/chat.js:50, 12L) — chat frames
- `chatOk` (serve/web/chat.js:65, 1L) — api/docs/search and /api/docs/read. With Salty off a request carries no system message and no tools. ----
- `chatPos` (serve/web/chat.js:66, 1L) — api/docs/search and /api/docs/read. With Salty off a request carries no system message and no tools. ----
- `chatTxt` (serve/web/chat.js:67, 1L) — api/docs/search and /api/docs/read. With Salty off a request carries no system message and no tools. ----
- `chatSnapshotInput` (serve/web/chat.js:69, 39L) — chat snapshot input
- `names` (serve/web/chat.js:76, 1L) — names
- `real` (serve/web/chat.js:84, 1L) — real
- `rate` (serve/web/chat.js:85, 1L) — rate
- `chatSnapshot` (serve/web/chat.js:108, 38L) — chat snapshot
- `n` (serve/web/chat.js:110, 1L) — n
- `gp` (serve/web/chat.js:116, 2L) — gp
- `rates` (serve/web/chat.js:125, 4L) — rates
- `chatTools` (serve/web/chat.js:162, 1L) — what the request offers: nothing with Salty off
- `chatMessages` (serve/web/chat.js:165, 30L) — chat messages
- `chatToolDeltas` (serve/web/chat.js:196, 9L) — streamed tool_calls arrive in pieces, keyed by index: the id and name once, the arguments in fragments
- `chatCalls` (serve/web/chat.js:205, 1L) — chat calls
- `chatRun` (serve/web/chat.js:207, 28L) — chat run
- `chatLiveState` (serve/web/chat.js:236, 4L) — the tool results, as text for the model
- `chatSearchText` (serve/web/chat.js:240, 1L) — chat search text
- `chatToolArgs` (serve/web/chat.js:241, 1L) — chat tool args
- `chatClip` (serve/web/chat.js:242, 1L) — chat clip
- `chatTokens` (serve/web/chat.js:243, 1L) — chat tokens
- `t` (serve/web/chat.js:248, 1L) — t
- `get` (serve/web/chat.js:250, 1L) — get
- `put` (serve/web/chat.js:251, 1L) — put
- `save` (serve/web/chat.js:257, 1L) — save
- `num` (serve/web/chat.js:260, 1L) — num
- `statLine` (serve/web/chat.js:261, 8L) — stat line
- `toolParts` (serve/web/chat.js:279, 7L) — tool parts
- `toolOutcome` (serve/web/chat.js:286, 6L) — tool outcome
- `toolHtml` (serve/web/chat.js:292, 7L) — tool html
- `HEXRUN` (serve/web/chat.js:301, 2L) — hexrun
- `localeSig` (serve/web/chat.js:304, 1L) — locale sig
- `turnSnapshot` (serve/web/chat.js:305, 28L) — turn snapshot
- `turnMatches` (serve/web/chat.js:333, 26L) — turn matches
- `renderTurn` (serve/web/chat.js:359, 51L) — render turn
- `pending` (serve/web/chat.js:370, 1L) — the row names what is happening now: a tool still waiting for its result, else Thinking
- `thinkRow` (serve/web/chat.js:377, 4L) — think row
- `msgHtml` (serve/web/chat.js:410, 16L) — msg html
- `turns` (serve/web/chat.js:426, 5L) — turns
- `patch` (serve/web/chat.js:434, 11L) — patch
- `draw` (serve/web/chat.js:445, 10L) — draw
- `key` (serve/web/chat.js:455, 1L) — key
- `auth` (serve/web/chat.js:456, 1L) — auth
- `probeDocs` (serve/web/chat.js:459, 6L) — Salty needs the docs the server ships: without them its toggle is off and says why
- `on` (serve/web/chat.js:465, 1L) — on
- `getJson` (serve/web/chat.js:466, 6L) — get json
- `runTool` (serve/web/chat.js:473, 16L) — run tool
- `kfmt` (serve/web/chat.js:490, 1L) — kfmt
- `buddy` (serve/web/chat.js:495, 6L) — buddy
- `nextTip` (serve/web/chat.js:501, 1L) — next tip
- `usage` (serve/web/chat.js:502, 7L) — usage
- `clock` (serve/web/chat.js:509, 1L) — clock
- `snapshot` (serve/web/chat.js:510, 1L) — snapshot
- `chrome` (serve/web/chat.js:511, 16L) — chrome
- `streamOnce` (serve/web/chat.js:529, 48L) — stream once
- `send` (serve/web/chat.js:578, 18L) — send
- `resize` (serve/web/chat.js:597, 1L) — resize
- `setOpen` (serve/web/chat.js:598, 5L) — set open
- `newChat` (serve/web/chat.js:603, 1L) — new chat
- `build` (serve/web/chat.js:605, 41L) — build

#### serve/web/i18n.js (serve/web, 4 functions)

- `browser` (serve/web/i18n.js:32, 1L) — browser
- `s` (serve/web/i18n.js:41, 1L) — s
- `apply` (serve/web/i18n.js:76, 12L) — apply
- `one` (serve/web/i18n.js:77, 6L) — one

#### serve/web/lock.js (serve/web, 10 functions)

- `BTLock` (serve/web/lock.js:5, 2L) — btlock
- `t` (serve/web/lock.js:6, 1L) — t
- `esc` (serve/web/lock.js:10, 1L) — esc
- `key` (serve/web/lock.js:12, 1L) — key
- `keep` (serve/web/lock.js:13, 1L) — private mode: kept for this page only
- `build` (serve/web/lock.js:16, 26L) — what the panel holds besides its words: the typed key, whether it shows, and where the focus is
- `reveal` (serve/web/lock.js:27, 2L) — reveal
- `init` (serve/web/lock.js:43, 7L) — init
- `show` (serve/web/lock.js:56, 10L) — show
- `hide` (serve/web/lock.js:66, 4L) — hide

#### serve/web/logs.js (serve/web, 1 functions)

- `createLogParser` (serve/web/logs.js:4, 14L) — Streaming fetch keeps the bearer key in headers, never in the URL.

#### serve/web/monitor.js (serve/web, 40 functions)

- `VIEWS` (serve/web/monitor.js:6, 1L) — views
- `apiKey` (serve/web/monitor.js:8, 1L) — api key
- `live` (serve/web/monitor.js:14, 1L) — live
- `esc` (serve/web/monitor.js:15, 1L) — esc
- `int` (serve/web/monitor.js:16, 1L) — int
- `sec` (serve/web/monitor.js:17, 1L) — sec
- `ms` (serve/web/monitor.js:18, 1L) — ms
- `clock` (serve/web/monitor.js:19, 1L) — clock
- `wall` (serve/web/monitor.js:20, 1L) — wall
- `set` (serve/web/monitor.js:21, 1L) — set
- `headers` (serve/web/monitor.js:22, 1L) — headers
- `phone` (serve/web/monitor.js:23, 1L) — phone
- `counts` (serve/web/monitor.js:26, 11L) — token counts under either API's names
- `get` (serve/web/monitor.js:38, 8L) — get
- `shown` (serve/web/monitor.js:48, 5L) — ---------- the list ----------
- `drawList` (serve/web/monitor.js:54, 16L) — draw list
- `plain` (serve/web/monitor.js:72, 9L) — ---------- the transcript ----------
- `args` (serve/web/monitor.js:83, 4L) — args
- `call` (serve/web/monitor.js:87, 1L) — call
- `turns` (serve/web/monitor.js:90, 30L) — turns
- `tool` (serve/web/monitor.js:94, 1L) — tool
- `flush` (serve/web/monitor.js:107, 1L) — flush
- `turn` (serve/web/monitor.js:121, 6L) — turn
- `readView` (serve/web/monitor.js:128, 27L) — read view
- `toolsView` (serve/web/monitor.js:157, 6L) — the tools the request offered, parsed from their schemas
- `rawView` (serve/web/monitor.js:164, 7L) — raw view
- `colophon` (serve/web/monitor.js:172, 15L) — colophon
- `side` (serve/web/monitor.js:188, 12L) — side
- `copyable` (serve/web/monitor.js:201, 1L) — copyable
- `drawDetail` (serve/web/monitor.js:203, 11L) — draw detail
- `drawFoot` (serve/web/monitor.js:216, 4L) — draw foot
- `pull` (serve/web/monitor.js:223, 12L) — ---------- data ----------
- `refresh` (serve/web/monitor.js:237, 15L) — refresh
- `select` (serve/web/monitor.js:253, 6L) — select
- `move` (serve/web/monitor.js:259, 5L) — move
- `copy` (serve/web/monitor.js:265, 11L) — copy
- `onKey` (serve/web/monitor.js:301, 3L) — on key
- `start` (serve/web/monitor.js:323, 5L) — ---- the shell's calls ----
- `stop` (serve/web/monitor.js:328, 6L) — stop
- `unlocked` (serve/web/monitor.js:334, 1L) — unlocked

#### serve/web/share.js (serve/web, 35 functions)

- `mulberry` (serve/web/share.js:7, 1L) — mulberry
- `makeNoise` (serve/web/share.js:8, 5L) — make noise
- `g` (serve/web/share.js:9, 1L) — g
- `v` (serve/web/share.js:10, 2L) — v
- `ramp` (serve/web/share.js:13, 2L) — ramp
- `drawTerrain` (serve/web/share.js:21, 34L) — draw terrain
- `sd` (serve/web/share.js:25, 1L) — a new terrain each time: the noise and the ridge's place and angle
- `dx` (serve/web/share.js:30, 1L) — dx
- `k` (serve/web/share.js:39, 1L) — k
- `P` (serve/web/share.js:40, 1L) — p
- `u` (serve/web/share.js:47, 1L) — u
- `smooth` (serve/web/share.js:55, 1L) — smooth
- `cardTerrain` (serve/web/share.js:57, 1L) — card terrain
- `lockTerrain` (serve/web/share.js:59, 4L) — the locked screen's backdrop, full size: the ridge toward the lower right, lines quiet toward the middle and at half strength
- `drawBench` (serve/web/share.js:63, 21L) — draw bench
- `n` (serve/web/share.js:72, 1L) — n
- `drawBest` (serve/web/share.js:85, 20L) — draw best
- `stat` (serve/web/share.js:94, 3L) — stat
- `spaced` (serve/web/share.js:119, 1L) — spaced capitals: hair spaces between the letters, as the Best card's labels do
- `fit` (serve/web/share.js:121, 1L) — the largest size up to px at which text fits in w
- `drawSalty` (serve/web/share.js:122, 55L) — the largest size up to px at which text fits in w
- `n` (serve/web/share.js:162, 1L) — n
- `drawCard` (serve/web/share.js:178, 1L) — draw card
- `BTShare` (serve/web/share.js:180, 2L) — btshare
- `t` (serve/web/share.js:181, 1L) — t
- `esc` (serve/web/share.js:182, 1L) — esc
- `markImage` (serve/web/share.js:194, 8L) — the mark without its tile, cropped to the columns
- `svg` (serve/web/share.js:195, 2L) — svg
- `setCopied` (serve/web/share.js:202, 8L) — set copied
- `note` (serve/web/share.js:212, 1L) — the note under the card: a dictionary key, or none
- `copyImage` (serve/web/share.js:213, 7L) — the note under the card: a dictionary key, or none
- `close` (serve/web/share.js:220, 7L) — close
- `onKey` (serve/web/share.js:227, 1L) — on key
- `open` (serve/web/share.js:229, 49L) — open
- `draw` (serve/web/share.js:255, 12L) — draw

#### serve/web/shell.js (serve/web, 7 functions)

- `BTShell` (serve/web/shell.js:8, 2L) — it hands each state to the view on screen.
- `parts` (serve/web/shell.js:10, 1L) — it hands each state to the view on screen.
- `viewOf` (serve/web/shell.js:14, 1L) — the view a URL path names: "/api-monitor" with or without a trailing slash, anything else is the Console
- `show` (serve/web/shell.js:16, 12L) — the view a URL path names: "/api-monitor" with or without a trailing slash, anything else is the Console
- `onClick` (serve/web/shell.js:30, 7L) — on click
- `go` (serve/web/shell.js:37, 4L) — go
- `init` (serve/web/shell.js:45, 8L) — init

#### serve/web/topbar.js (serve/web, 48 functions)

- `shortGpu` (serve/web/topbar.js:8, 1L) — ---- helpers the console and the bench card both read ----
- `shortCpu` (serve/web/topbar.js:9, 2L) — ---- helpers the console and the bench card both read ----
- `readOf` (serve/web/topbar.js:15, 1L) — its fallback all use that rule ----
- `realRead` (serve/web/topbar.js:16, 1L) — its fallback all use that rule ----
- `readRate` (serve/web/topbar.js:17, 1L) — read rate
- `bestRead` (serve/web/topbar.js:19, 5L) — best read
- `stream` (serve/web/topbar.js:26, 38L) — stream
- `cancel` (serve/web/topbar.js:28, 4L) — cancel
- `connect` (serve/web/topbar.js:32, 25L) — connect
- `open` (serve/web/topbar.js:60, 1L) — open
- `BTBar` (serve/web/topbar.js:65, 2L) — btbar
- `t` (serve/web/topbar.js:66, 1L) — t
- `esc` (serve/web/topbar.js:68, 1L) — esc
- `isNum` (serve/web/topbar.js:69, 1L) — is num
- `key` (serve/web/topbar.js:70, 1L) — key
- `ACT` (serve/web/topbar.js:90, 2L) — act
- `control` (serve/web/topbar.js:93, 12L) — control
- `settle` (serve/web/topbar.js:106, 7L) — settle
- `WORD` (serve/web/topbar.js:118, 1L) — word
- `rowWord` (serve/web/topbar.js:119, 1L) — row word
- `kt` (serve/web/topbar.js:120, 1L) — kt
- `unloadView` (serve/web/topbar.js:123, 9L) — the loaded model's Unload: off while a request runs or waits, when the server would refuse it
- `sleepView` (serve/web/topbar.js:134, 9L) — sleep view
- `view` (serve/web/topbar.js:145, 22L) — what the control shows: the model's name and a status word in the same line, in every state
- `name` (serve/web/topbar.js:152, 1L) — name
- `refused` (serve/web/topbar.js:163, 1L) — refused
- `buildOf` (serve/web/topbar.js:170, 2L) — build of
- `shareData` (serve/web/topbar.js:173, 8L) — the Share card's figures: the state's best decode and best prefill since the server started
- `rig` (serve/web/topbar.js:182, 9L) — rig
- `st` (serve/web/topbar.js:183, 1L) — st
- `gpu` (serve/web/topbar.js:184, 1L) — gpu
- `pp` (serve/web/topbar.js:194, 1L) — pp
- `modelPop` (serve/web/topbar.js:195, 22L) — model pop
- `morePop` (serve/web/topbar.js:217, 17L) — more pop
- `sharePop` (serve/web/topbar.js:234, 5L) — share pop
- `markup` (serve/web/topbar.js:239, 20L) — markup
- `cur` (serve/web/topbar.js:251, 1L) — cur
- `render` (serve/web/topbar.js:260, 9L) — render
- `closeAll` (serve/web/topbar.js:269, 1L) — close all
- `copyText` (serve/web/topbar.js:271, 10L) — copy text
- `onClick` (serve/web/topbar.js:282, 27L) — on click
- `onKey` (serve/web/topbar.js:309, 9L) — on key
- `init` (serve/web/topbar.js:319, 8L) — init
- `update` (serve/web/topbar.js:328, 5L) — update
- `setPage` (serve/web/topbar.js:334, 1L) — set page
- `follow` (serve/web/topbar.js:339, 6L) — follow
- `model` (serve/web/topbar.js:346, 5L) — the model the chat talks to: the one loaded and awake, else the engine's current
- `m` (serve/web/topbar.js:348, 1L) — m

#### tools/batch_identity.py (tools, 11 functions)

- `fixture_ids` (tools/batch_identity.py:28, 3L) — fixture ids
- `Engine.__init__` (tools/batch_identity.py:34, 8L) — init
- `Engine.send` (tools/batch_identity.py:43, 3L) — send
- `Engine.read` (tools/batch_identity.py:47, 5L) — read
- `Engine.stop` (tools/batch_identity.py:53, 6L) — stop
- `ram_experts` (tools/batch_identity.py:61, 9L) — The experts the engine's start put in RAM: its "experts: N of M in RAM" line, or the expert tier's "expert homes of
- `run_slots` (tools/batch_identity.py:72, 54L) — run slots
- `run_slots.handle` (tools/batch_identity.py:81, 20L) — handle
- `run_slots.admit` (tools/batch_identity.py:102, 13L) — admit
- `main` (tools/batch_identity.py:128, 66L) — main
- `main.prompt_ids` (tools/batch_identity.py:145, 3L) — prompt ids

#### tools/check_benchmarks.py (tools, 24 functions)

- `_reject_constant` (tools/check_benchmarks.py:37, 2L) — reject constant
- `loads_strict` (tools/check_benchmarks.py:41, 2L) — loads strict
- `is_num` (tools/check_benchmarks.py:45, 7L) — is num
- `is_pos` (tools/check_benchmarks.py:54, 2L) — is pos
- `is_text` (tools/check_benchmarks.py:58, 2L) — is text
- `check_gpu` (tools/check_benchmarks.py:62, 15L) — check gpu
- `check_row` (tools/check_benchmarks.py:79, 67L) — check row
- `ordered` (tools/check_benchmarks.py:159, 5L) — Known keys in the fixed order, unknown keys after them in file order.
- `canonical_row` (tools/check_benchmarks.py:166, 6L) — The one accepted form of a run file: fixed key order, 2-space indent, one trailing newline.
- `canonical_preset` (tools/check_benchmarks.py:174, 2L) — canonical preset
- `lower_ascii` (tools/check_benchmarks.py:178, 3L) — lower ascii
- `model_slug` (tools/check_benchmarks.py:183, 3L) — The folder of a model's runs: its name in ASCII lower case.
- `row_id` (tools/check_benchmarks.py:188, 18L) — row id
- `row_id.q` (tools/check_benchmarks.py:193, 2L) — as "%.0f" and strings quoted as json_quote in community_row.cpp does, so the bench computes the same id."""
- `row_id.n` (tools/check_benchmarks.py:196, 2L) — n
- `run_path` (tools/check_benchmarks.py:208, 3L) — run path
- `same_setup` (tools/check_benchmarks.py:213, 23L) — same setup
- `same_setup.eq` (tools/check_benchmarks.py:217, 6L) — eq
- `read_text` (tools/check_benchmarks.py:238, 3L) — read text
- `write_text` (tools/check_benchmarks.py:243, 3L) — write text
- `list_runs` (tools/check_benchmarks.py:248, 19L) — list runs
- `check_file` (tools/check_benchmarks.py:269, 21L) — check file
- `check_dir` (tools/check_benchmarks.py:292, 48L) — check dir
- `main` (tools/check_benchmarks.py:342, 12L) — main

#### tools/check_isa_isolation.py (tools, 4 functions)

- `is_dedicated_avx512` (tools/check_isa_isolation.py:27, 3L) — is dedicated avx512
- `disassembler` (tools/check_isa_isolation.py:32, 7L) — disassembler
- `scan` (tools/check_isa_isolation.py:41, 18L) — scan
- `main` (tools/check_isa_isolation.py:61, 31L) — main

#### tools/check_model_layering.py (tools, 5 functions)

- `fail` (tools/check_model_layering.py:14, 7L) — fail
- `statements` (tools/check_model_layering.py:23, 5L) — statements
- `owner` (tools/check_model_layering.py:34, 6L) — owner
- `is_test` (tools/check_model_layering.py:42, 2L) — is test
- `own_tool` (tools/check_model_layering.py:46, 3L) — Every source in one model's folder: the target is that model's.

#### tools/check_pdl_order.py (tools, 14 functions)

- `family` (tools/check_pdl_order.py:35, 14L) — The kernel's qualified name without template arguments, parameters or anonymous namespaces.
- `strip_pred` (tools/check_pdl_order.py:51, 2L) — strip pred
- `split_ins` (tools/check_pdl_order.py:55, 7L) — split ins
- `width` (tools/check_pdl_order.py:64, 6L) — width
- `Tracer.__init__` (tools/check_pdl_order.py:75, 10L) — init
- `Tracer.before` (tools/check_pdl_order.py:86, 15L) — reg's roots as instruction k reads it.
- `Tracer.at` (tools/check_pdl_order.py:102, 19L) — at
- `pre_wait_loads` (tools/check_pdl_order.py:123, 22L) — Indices of the LDG*.CONSTANT instructions reachable from the entry without passing an ACQBULK.
- `scan_function` (tools/check_pdl_order.py:147, 15L) — scan function
- `scan_file` (tools/check_pdl_order.py:164, 21L) — scan file
- `scan_file.flush` (tools/check_pdl_order.py:170, 5L) — flush
- `load_allow` (tools/check_pdl_order.py:187, 10L) — load allow
- `demangle` (tools/check_pdl_order.py:199, 6L) — demangle
- `main` (tools/check_pdl_order.py:207, 57L) — main

#### tools/code_review.py (tools, 13 functions)

- `split_files` (tools/code_review.py:87, 11L) — split files
- `annotate` (tools/code_review.py:100, 23L) — annotate
- `build_chunks` (tools/code_review.py:125, 20L) — build chunks
- `parse_reply` (tools/code_review.py:147, 20L) — parse reply
- `fetch_files` (tools/code_review.py:169, 22L) — fetch files
- `fetch_files.gh` (tools/code_review.py:173, 3L) — gh
- `full_files_section` (tools/code_review.py:193, 17L) — full files section
- `review` (tools/code_review.py:212, 71L) — The comment body. Chunks that fail are reported, never silently dropped.
- `safe_markdown` (tools/code_review.py:285, 13L) — A model's answer as comment text: markdown and fenced code stay, but nothing can ping someone, load an
- `order_for_question` (tools/code_review.py:300, 6L) — order for question
- `ask` (tools/code_review.py:308, 32L) — ask
- `parse_command` (tools/code_review.py:342, 4L) — parse command
- `main` (tools/code_review.py:348, 22L) — main

#### tools/community_apply.py (tools, 3 functions)

- `mode_of` (tools/community_apply.py:20, 2L) — mode of
- `plan` (tools/community_apply.py:24, 30L) — plan
- `main` (tools/community_apply.py:56, 6L) — main

#### tools/community_calibrate.py (tools, 7 functions)

- `gh` (tools/community_calibrate.py:25, 5L) — gh
- `file_at` (tools/community_calibrate.py:32, 3L) — file at
- `is_community_pr` (tools/community_calibrate.py:37, 2L) — is community pr
- `normalize_changed` (tools/community_calibrate.py:41, 2L) — normalize changed
- `base_tree` (tools/community_calibrate.py:45, 19L) — base tree
- `head_files_at` (tools/community_calibrate.py:66, 6L) — Fetch added and modified run files at `sha`, matching community-review.yml's cap and path filter.
- `main` (tools/community_calibrate.py:74, 28L) — main

#### tools/community_gate.py (tools, 14 functions)

- `Gate.fail` (tools/community_gate.py:55, 3L) — fail
- `Gate.to_json` (tools/community_gate.py:59, 2L) — to json
- `free_texts` (tools/community_gate.py:63, 6L) — free texts
- `check_text` (tools/community_gate.py:71, 18L) — check text
- `check_engine_args` (tools/community_gate.py:91, 12L) — check engine args
- `plausible` (tools/community_gate.py:105, 32L) — plausible
- `plausible.key_of` (tools/community_gate.py:118, 3L) — key of
- `parse_run` (tools/community_gate.py:139, 7L) — The row of a run file's text, or None when it is not a JSON object.
- `run_gate` (tools/community_gate.py:148, 86L) — run gate
- `human` (tools/community_gate.py:236, 5L) — human
- `git_known_commit` (tools/community_gate.py:243, 9L) — True for a commit reachable from origin/main of a full checkout. Fails closed.
- `git_known_commit.known` (tools/community_gate.py:245, 6L) — """True for a commit reachable from origin/main of a full checkout. Fails closed."""
- `read_tree` (tools/community_gate.py:254, 7L) — read tree
- `main` (tools/community_gate.py:263, 18L) — community_gate.py BASE_DIR HEAD_DIR AUTHOR CHANGED.json OUT.json

#### tools/community_sync.py (tools, 10 functions)

- `stored_row` (tools/community_sync.py:39, 4L) — The row as the snapshot holds it: the registry's label for a pack it could not identify is "Unknown", and a run
- `run_rows` (tools/community_sync.py:45, 5L) — run rows
- `snapshot` (tools/community_sync.py:52, 5L) — snapshot
- `_hmac` (tools/community_sync.py:59, 2L) — hmac
- `sigv4_headers` (tools/community_sync.py:63, 17L) — The request's headers with x-amz-date, x-amz-content-sha256 and the AWS Signature Version 4 Authorization added.
- `R2.__init__` (tools/community_sync.py:85, 5L) — """Object writes through R2's S3 API, retried on 429, 5xx and network errors."""
- `R2.put` (tools/community_sync.py:91, 28L) — put
- `R2.errors` (tools/community_sync.py:121, 5L) — The Code and Message of an S3 XML error body.
- `sync` (tools/community_sync.py:128, 6L) — Write the snapshot. Returns its size in bytes.
- `main` (tools/community_sync.py:136, 19L) — main

#### tools/distribution_agreement.py (tools, 3 functions)

- `read_ids` (tools/distribution_agreement.py:27, 5L) — from pathlib import Path
- `run_one` (tools/distribution_agreement.py:34, 51L) — One engine session: the prompt's token ids in, each generated token's logprob and top-N out.
- `main` (tools/distribution_agreement.py:87, 74L) — main

#### tools/dmtp_reference.py (tools, 19 functions)

- `tensor_table` (tools/dmtp_reference.py:37, 19L) — Every tensor the forward reads with its exact shape.
- `check_config` (tools/dmtp_reference.py:58, 24L) — check config
- `check_config.flat` (tools/dmtp_reference.py:70, 6L) — flat
- `load_model` (tools/dmtp_reference.py:84, 20L) — load model
- `synthetic_model` (tools/dmtp_reference.py:106, 5L) — synthetic model
- `scale` (tools/dmtp_reference.py:113, 7L) — scale
- `gemma_norm` (tools/dmtp_reference.py:123, 4L) — gemma norm
- `hc_norm_mix` (tools/dmtp_reference.py:129, 8L) — hc norm mix
- `conv_coefficients` (tools/dmtp_reference.py:139, 3L) — conv coefficients
- `dyn_conv` (tools/dmtp_reference.py:144, 11L) — dyn conv
- `rope` (tools/dmtp_reference.py:157, 11L) — Neox partial rotary on the first ROT dims of each head: rotate_half, absolute positions.
- `attention` (tools/dmtp_reference.py:170, 28L) — attention
- `mlp` (tools/dmtp_reference.py:200, 4L) — mlp
- `sublayer` (tools/dmtp_reference.py:206, 17L) — GatedResidual hyper-connection sublayer: norm/mix, conv prepare, sublayer, conv finish, gated add per stream.
- `forward` (tools/dmtp_reference.py:225, 26L) — forward
- `make_case` (tools/dmtp_reference.py:254, 13L) — make case
- `load_case` (tools/dmtp_reference.py:269, 18L) — load case
- `run` (tools/dmtp_reference.py:289, 4L) — run
- `selftest` (tools/dmtp_reference.py:295, 19L) — Shapes, dtypes, finiteness, determinism and the max-abs of each stage on a small random case.

#### tools/forced_score_agreement.py (tools, 3 functions)

- `read_ids` (tools/forced_score_agreement.py:29, 5L) — from pathlib import Path
- `session` (tools/forced_score_agreement.py:36, 34L) — One engine session: the script lines in, the engine's stdout back.
- `main` (tools/forced_score_agreement.py:72, 96L) — main

#### tools/gguf_reader.py (tools, 8 functions)

- `TensorInfo.elements` (tools/gguf_reader.py:59, 5L) — elements
- `TensorInfo.expected_bytes` (tools/gguf_reader.py:65, 8L) — expected bytes
- `GGUFFile.__init__` (tools/gguf_reader.py:76, 10L) — init
- `GGUFFile._parse` (tools/gguf_reader.py:88, 22L) — ------------------------------------------------------------------ internals
- `GGUFFile._str` (tools/gguf_reader.py:111, 3L) — str
- `GGUFFile._value` (tools/gguf_reader.py:115, 21L) — The next metadata value, with the type the file declares it as. A reader that keeps only the value
- `GGUFFile.by_type` (tools/gguf_reader.py:138, 5L) — ------------------------------------------------------------------ helpers
- `GGUFFile.find` (tools/gguf_reader.py:144, 2L) — find

#### tools/gguf_writer.py (tools, 11 functions)

- `quantize_q2_0` (tools/gguf_writer.py:33, 20L) — quantize q2 0
- `dequantize_q2_0` (tools/gguf_writer.py:55, 11L) — Inverse of the above, for the round-trip check. Mirrors `dequantize_row_q2_0`.
- `GGUFWriter.__init__` (tools/gguf_writer.py:78, 4L) — init
- `GGUFWriter.add` (tools/gguf_writer.py:84, 12L) — add
- `GGUFWriter.add_f32` (tools/gguf_writer.py:98, 3L) — add f32
- `GGUFWriter.add_raw` (tools/gguf_writer.py:102, 3L) — add raw
- `GGUFWriter.add_q2_0` (tools/gguf_writer.py:106, 12L) — add q2 0
- `GGUFWriter._kv_bytes` (tools/gguf_writer.py:120, 15L) — ---- serialisation
- `GGUFWriter._scalar` (tools/gguf_writer.py:137, 7L) — scalar
- `GGUFWriter.write` (tools/gguf_writer.py:145, 33L) — write
- `_selfcheck` (tools/gguf_writer.py:181, 45L) — ------------------------------------------------------------------ self-check

#### tools/ggufq.py (tools, 33 functions)

- `quant_shape_to_byte_shape` (tools/ggufq.py:73, 5L) — quant shape to byte shape
- `quant_shape_from_byte_shape` (tools/ggufq.py:80, 5L) — quant shape from byte shape
- `_apply_over_grouped_rows` (tools/ggufq.py:88, 11L) — This is faster than np.vectorize and np.apply_along_axis because it works on more than one row at a time
- `quantize` (tools/ggufq.py:107, 9L) — quantize
- `dequantize` (tools/ggufq.py:118, 8L) — dequantize
- `_Quant.__init_subclass__` (tools/ggufq.py:138, 5L) — init subclass
- `_Quant.init_grid` (tools/ggufq.py:145, 19L) — init grid
- `_Quant.dequantize_rows` (tools/ggufq.py:166, 9L) — dequantize rows
- `_Quant.quantize_rows` (tools/ggufq.py:177, 9L) — quantize rows
- `_Quant.quantize` (tools/ggufq.py:188, 5L) — quantize
- `_Quant.dequantize` (tools/ggufq.py:195, 4L) — dequantize
- `BF16.quantize_blocks` (tools/ggufq.py:204, 7L) — same as ggml_compute_fp32_to_bf16 in ggml-impl.h
- `BF16.dequantize_blocks` (tools/ggufq.py:213, 2L) — dequantize blocks
- `Q4_0.dequantize_blocks` (tools/ggufq.py:220, 11L) — dequantize blocks
- `Q4_1.dequantize_blocks` (tools/ggufq.py:236, 13L) — dequantize blocks
- `Q5_0.dequantize_blocks` (tools/ggufq.py:254, 17L) — dequantize blocks
- `Q5_1.dequantize_blocks` (tools/ggufq.py:276, 19L) — dequantize blocks
- `Q8_0.dequantize_blocks` (tools/ggufq.py:300, 6L) — dequantize blocks
- `Q2_K.dequantize_blocks` (tools/ggufq.py:310, 23L) — dequantize blocks
- `Q3_K.dequantize_blocks` (tools/ggufq.py:337, 40L) — dequantize blocks
- `Q4_K.get_scale_min` (tools/ggufq.py:383, 23L) — get scale min
- `Q4_K.dequantize_blocks` (tools/ggufq.py:408, 19L) — dequantize blocks
- `Q5_K.dequantize_blocks` (tools/ggufq.py:431, 23L) — dequantize blocks
- `Q6_K.dequantize_blocks` (tools/ggufq.py:458, 19L) — dequantize blocks
- `IQ2_XXS.dequantize_blocks` (tools/ggufq.py:515, 27L) — dequantize blocks
- `IQ2_XS.dequantize_blocks` (tools/ggufq.py:585, 27L) — dequantize blocks
- `IQ2_S.dequantize_blocks` (tools/ggufq.py:687, 29L) — dequantize blocks
- `IQ3_XXS.dequantize_blocks` (tools/ggufq.py:741, 27L) — dequantize blocks
- `IQ3_S.dequantize_blocks` (tools/ggufq.py:809, 30L) — dequantize blocks
- `IQ1_S.dequantize_blocks` (tools/ggufq.py:980, 22L) — dequantize blocks
- `IQ1_M.dequantize_blocks` (tools/ggufq.py:1013, 28L) — dequantize blocks
- `IQ4_NL.dequantize_blocks` (tools/ggufq.py:1047, 15L) — dequantize blocks
- `IQ4_XS.dequantize_blocks` (tools/ggufq.py:1066, 25L) — dequantize blocks

#### tools/gpu_identity.py (tools, 2 functions)

- `logit_rows` (tools/gpu_identity.py:35, 8L) — logit rows
- `main` (tools/gpu_identity.py:45, 61L) — main

#### tools/greedy_identity.py (tools, 15 functions)

- `model_arch` (tools/greedy_identity.py:45, 8L) — model arch
- `build_args` (tools/greedy_identity.py:55, 4L) — Engine args for `model_path`: qwen4exp-only adaptive-swap pinning is added only for qwen4exp packs.
- `set_args` (tools/greedy_identity.py:61, 16L) — set args
- `run` (tools/greedy_identity.py:79, 48L) — One engine session over the prompts: the generated ids of each, or None when the engine failed.
- `Engine.__init__` (tools/greedy_identity.py:132, 4L) — init
- `Engine.line` (tools/greedy_identity.py:137, 7L) — line
- `Engine.ready` (tools/greedy_identity.py:145, 3L) — ready
- `Engine.send` (tools/greedy_identity.py:149, 3L) — send
- `Engine.gen` (tools/greedy_identity.py:153, 7L) — gen
- `Engine.batch` (tools/greedy_identity.py:161, 23L) — batch
- `Engine.batch.take` (tools/greedy_identity.py:166, 8L) — take
- `Engine.close` (tools/greedy_identity.py:185, 11L) — close
- `first_diff` (tools/greedy_identity.py:198, 4L) — first diff
- `slots_check` (tools/greedy_identity.py:204, 35L) — --slots: every prompt solo, alone in each slot, and all together under each rotation of the slot order.
- `main` (tools/greedy_identity.py:241, 52L) — main

#### tools/iq_fixture.py (tools, 4 functions)

- `repair_scales` (tools/iq_fixture.py:55, 13L) — repair scales
- `blocks` (tools/iq_fixture.py:73, 29L) — blocks
- `build` (tools/iq_fixture.py:104, 5L) — build
- `main` (tools/iq_fixture.py:111, 21L) — main

#### tools/koboldcpp_sampler_reference.py (tools, 18 functions)

- `Case.__init__` (tools/koboldcpp_sampler_reference.py:29, 6L) — init
- `Case.line` (tools/koboldcpp_sampler_reference.py:36, 5L) — line
- `softmax` (tools/koboldcpp_sampler_reference.py:48, 11L) — softmax
- `top_k` (tools/koboldcpp_sampler_reference.py:61, 5L) — top k
- `top_a` (tools/koboldcpp_sampler_reference.py:68, 10L) — top a
- `tail_free` (tools/koboldcpp_sampler_reference.py:80, 18L) — tail free
- `typical` (tools/koboldcpp_sampler_reference.py:100, 16L) — typical
- `top_p` (tools/koboldcpp_sampler_reference.py:118, 11L) — top p
- `min_p` (tools/koboldcpp_sampler_reference.py:131, 15L) — min p
- `smooth` (tools/koboldcpp_sampler_reference.py:148, 7L) — smooth
- `temperature` (tools/koboldcpp_sampler_reference.py:157, 5L) — temperature
- `entropy_temp` (tools/koboldcpp_sampler_reference.py:164, 12L) — entropy temp
- `xtc` (tools/koboldcpp_sampler_reference.py:178, 14L) — xtc
- `reference` (tools/koboldcpp_sampler_reference.py:194, 20L) — The chain's final distribution over the vocabulary: koboldcpp's order, each step as defined above
- `engine_dists` (tools/koboldcpp_sampler_reference.py:217, 10L) — `sampler_parity --dist`: one line of probabilities per case, in the order sent.
- `cases_for` (tools/koboldcpp_sampler_reference.py:229, 50L) — The cases: each new sampler alone over a few logit rows, then all of them together.
- `cases_for.row` (tools/koboldcpp_sampler_reference.py:235, 5L) — row
- `main` (tools/koboldcpp_sampler_reference.py:281, 20L) — main

#### tools/llm_review.py (tools, 9 functions)

- `config_from_env` (tools/llm_review.py:24, 10L) — config from env
- `_error_message` (tools/llm_review.py:36, 10L) — error message
- `chat` (tools/llm_review.py:48, 41L) — chat
- `parse_verdict` (tools/llm_review.py:110, 11L) — Strict: a JSON object with exactly verdict and reason, nothing around it. Raises LLMError otherwise.
- `community_review` (tools/llm_review.py:123, 12L) — community review
- `plain` (tools/llm_review.py:137, 5L) — A reason as safe comment text: no links, mentions, markup or HTML, whatever the row said.
- `decide` (tools/llm_review.py:144, 26L) — decide
- `main` (tools/llm_review.py:172, 20L) — main
- `main.no_call` (tools/llm_review.py:180, 2L) — no call

#### tools/model_file.py (tools, 19 functions)

- `_align` (tools/model_file.py:33, 2L) — align
- `Stream.__init__` (tools/model_file.py:40, 2L) — """A part of `add_parts` produced on the fly: `size` bytes yielded by the iterable `chunks`."""
- `ModelWriter.__init__` (tools/model_file.py:47, 9L) — init
- `ModelWriter._start` (tools/model_file.py:57, 10L) — start
- `ModelWriter.add_bytes` (tools/model_file.py:68, 4L) — add bytes
- `ModelWriter.add_file` (tools/model_file.py:73, 17L) — add file
- `ModelWriter.add_chunks` (tools/model_file.py:91, 11L) — add chunks
- `ModelWriter.add_parts` (tools/model_file.py:103, 40L) — add parts
- `ModelWriter.add_parts.put` (tools/model_file.py:110, 5L) — put
- `ModelWriter.close` (tools/model_file.py:144, 7L) — close
- `_sync` (tools/model_file.py:153, 3L) — sync
- `_write_zeros` (tools/model_file.py:158, 5L) — write zeros
- `append_section` (tools/model_file.py:165, 70L) — Adds a section to a file without moving or changing any other: the section and `new_meta` go past the file's end,
- `undo_append` (tools/model_file.py:237, 38L) — Restores the file append_section changed, bit for bit.
- `ModelFile.__init__` (tools/model_file.py:278, 17L) — init
- `ModelFile.names` (tools/model_file.py:296, 2L) — names
- `ModelFile.section` (tools/model_file.py:299, 3L) — section
- `ModelFile.read` (tools/model_file.py:303, 5L) — read
- `ModelFile.verify` (tools/model_file.py:309, 13L) — verify

#### tools/package_release.py (tools, 2 functions)

- `members` (tools/package_release.py:29, 25L) — members
- `main` (tools/package_release.py:56, 34L) — main

#### tools/ppl_gate.py (tools, 14 functions)

- `_max_or_nan` (tools/ppl_gate.py:35, 8L) — max or nan
- `_safe_exp` (tools/ppl_gate.py:45, 5L) — safe exp
- `read_base` (tools/ppl_gate.py:52, 7L) — read base
- `summary` (tools/ppl_gate.py:61, 62L) — summary
- `base_stats` (tools/ppl_gate.py:125, 32L) — What the base file says on its own: llama.cpp's perplexity over the scored rows, without the engine.
- `carryover` (tools/ppl_gate.py:159, 26L) — The same chunk scored `repeat` times inside one engine process. The rows file is append-written, so a
- `diff` (tools/ppl_gate.py:187, 18L) — diff
- `diff.load` (tools/ppl_gate.py:188, 3L) — load
- `diff.row_same` (tools/ppl_gate.py:195, 2L) — row same
- `gpu_count` (tools/ppl_gate.py:207, 6L) — gpu count
- `gpu_ids` (tools/ppl_gate.py:215, 3L) — gpu ids
- `set_args` (tools/ppl_gate.py:220, 16L) — set args
- `run` (tools/ppl_gate.py:238, 101L) — run
- `main` (tools/ppl_gate.py:341, 38L) — main

#### tools/qwen4_golden.py (tools, 7 functions)

- `call` (tools/qwen4_golden.py:20, 2L) — call
- `tc` (tools/qwen4_golden.py:118, 3L) — tc
- `load` (tools/qwen4_golden.py:148, 6L) — load
- `Tok.tokenize_segment` (tools/qwen4_golden.py:157, 2L) — tokenize segment
- `Tok.decode` (tools/qwen4_golden.py:160, 3L) — decode
- `ids_of` (tools/qwen4_golden.py:165, 5L) — ids of
- `main` (tools/qwen4_golden.py:172, 22L) — main

#### tools/run_sanitizer.sh (tools, 1 functions)

- `run_control` (tools/run_sanitizer.sh:78, 19L) — $1 is the control's flag, $2 is what the control proves.

#### tools/serve_soak.py (tools, 19 functions)

- `http_json` (tools/serve_soak.py:29, 12L) — http json
- `served_model` (tools/serve_soak.py:46, 5L) — served model
- `png` (tools/serve_soak.py:53, 6L) — png
- `png.chunk` (tools/serve_soak.py:56, 2L) — chunk
- `message` (tools/serve_soak.py:61, 9L) — message
- `Req.__init__` (tools/serve_soak.py:73, 11L) — init
- `stream` (tools/serve_soak.py:86, 63L) — stream
- `series` (tools/serve_soak.py:151, 13L) — series
- `run_topics` (tools/serve_soak.py:166, 41L) — run topics
- `run_topics.worker` (tools/serve_soak.py:171, 9L) — worker
- `count_tokens` (tools/serve_soak.py:209, 3L) — count tokens
- `long_text` (tools/serve_soak.py:214, 6L) — A prompt of about `target` tokens.
- `sample_system` (tools/serve_soak.py:222, 22L) — sample system
- `is_bad` (tools/serve_soak.py:246, 7L) — is bad
- `run_soak` (tools/serve_soak.py:255, 123L) — run soak
- `run_soak.launch` (tools/serve_soak.py:271, 18L) — launch
- `run_soak.pick` (tools/serve_soak.py:290, 7L) — pick
- `run_soak.monitor` (tools/serve_soak.py:298, 22L) — monitor
- `main` (tools/serve_soak.py:380, 16L) — main

#### tools/test_bench_fixtures.py (tools, 4 functions)

- `ids` (tools/test_bench_fixtures.py:13, 4L) — ids
- `Fixtures.test_every_decode_fixture_is_one_prompt_of_token_ids` (tools/test_bench_fixtures.py:20, 5L) — every decode fixture is one prompt of token ids
- `Fixtures.test_deepseek_fixtures_end_at_the_generation_header` (tools/test_bench_fixtures.py:26, 7L) — deepseek fixtures end at the generation header
- `Fixtures.test_mistral5_fixtures_use_tekken_chat_framing` (tools/test_bench_fixtures.py:35, 17L) — mistral5 fixtures use tekken chat framing

#### tools/test_bench_flags.py (tools, 21 functions)

- `engine_flags` (tools/test_bench_flags.py:20, 3L) — engine flags
- `BenchFlags.setUp` (tools/test_bench_flags.py:27, 7L) — set up
- `BenchFlags.tearDown` (tools/test_bench_flags.py:35, 2L) — tear down
- `BenchFlags.command` (tools/test_bench_flags.py:38, 5L) — command
- `BenchFlags.test_the_flag_list_is_found` (tools/test_bench_flags.py:44, 12L) — the flag list is found
- `BenchFlags.test_every_engine_flag_reaches_the_engine` (tools/test_bench_flags.py:57, 7L) — every engine flag reaches the engine
- `BenchFlags.test_a_flag_replaces_the_built_in` (tools/test_bench_flags.py:65, 5L) — a flag replaces the built in
- `BenchFlags.test_a_flag_the_engine_keeps_every_value_of_is_passed_each_time` (tools/test_bench_flags.py:71, 5L) — a flag the engine keeps every value of is passed each time
- `BenchFlags.test_a_switch_does_not_take_the_next_option` (tools/test_bench_flags.py:77, 5L) — a switch does not take the next option
- `BenchFlags.test_seed_is_the_benchs_and_is_not_passed_to_the_engine` (tools/test_bench_flags.py:83, 6L) — seed is the benchs and is not passed to the engine
- `BenchFlags.test_built_ins_are_minimal` (tools/test_bench_flags.py:90, 6L) — built ins are minimal
- `BenchFlags.test_grammar_fixture_enables_grammar_and_stays_opt_in` (tools/test_bench_flags.py:97, 11L) — grammar fixture enables grammar and stays opt in
- `BenchFlags.test_spec_zero_is_passed_when_given` (tools/test_bench_flags.py:109, 3L) — spec zero is passed when given
- `BenchFlags.test_community_keeps_the_engine_defaults` (tools/test_bench_flags.py:113, 3L) — community keeps the engine defaults
- `BenchFlags.command_community` (tools/test_bench_flags.py:117, 5L) — command community
- `BenchFlags.test_community_refuses_anything_that_changes_the_workload` (tools/test_bench_flags.py:123, 11L) — community refuses anything that changes the workload
- `BenchFlags.test_community_refuses_a_submitter_the_table_checker_rejects` (tools/test_bench_flags.py:135, 7L) — community refuses a submitter the table checker rejects
- `BenchFlags.test_community_takes_the_users_cards_and_mode` (tools/test_bench_flags.py:143, 14L) — community takes the users cards and mode
- `BenchFlags.test_a_card_list_needs_a_mode` (tools/test_bench_flags.py:158, 4L) — a card list needs a mode
- `BenchFlags.test_help_lists_the_engine_flags` (tools/test_bench_flags.py:163, 14L) — help lists the engine flags
- `BenchFlags.test_quality_and_kld_flag_validation` (tools/test_bench_flags.py:178, 25L) — quality and kld flag validation

#### tools/test_community_gate.py (tools, 49 functions)

- `good_row` (tools/test_community_gate.py:25, 7L) — good row
- `path_of` (tools/test_community_gate.py:34, 2L) — path of
- `run` (tools/test_community_gate.py:38, 11L) — run
- `run_files` (tools/test_community_gate.py:51, 3L) — The gate on raw file texts, for a file that is not what the writer would produce.
- `Gate.test_good_row_passes` (tools/test_community_gate.py:57, 4L) — good row passes
- `Gate.owned` (tools/test_community_gate.py:62, 4L) — An existing run file, its row and its submitter's login.
- `Gate.bumped` (tools/test_community_gate.py:68, 5L) — bumped
- `Gate.test_owner_modifying_their_file_passes` (tools/test_community_gate.py:74, 6L) — owner modifying their file passes
- `Gate.test_owner_login_case_does_not_matter` (tools/test_community_gate.py:81, 3L) — owner login case does not matter
- `Gate.test_modifying_someone_elses_file_needs_a_person` (tools/test_community_gate.py:85, 5L) — modifying someone elses file needs a person
- `Gate.test_implausible_modification_fails` (tools/test_community_gate.py:91, 3L) — implausible modification fails
- `Gate.test_deleted_file_needs_a_person` (tools/test_community_gate.py:95, 6L) — deleted file needs a person
- `Gate.test_adding_with_a_deletion_still_needs_a_person` (tools/test_community_gate.py:102, 5L) — adding with a deletion still needs a person
- `Gate.test_no_change_fails` (tools/test_community_gate.py:108, 2L) — no change fails
- `Gate.test_url_in_notes_fails` (tools/test_community_gate.py:111, 4L) — url in notes fails
- `Gate.test_a_scheme_inside_a_word_is_not_a_url` (tools/test_community_gate.py:116, 3L) — a scheme inside a word is not a url
- `Gate.test_url_in_other_free_text_fails` (tools/test_community_gate.py:120, 5L) — url in other free text fails
- `Gate.test_submitter_may_differ_from_author` (tools/test_community_gate.py:126, 2L) — submitter may differ from author
- `Gate.test_implausible_numbers_fail` (tools/test_community_gate.py:129, 5L) — implausible numbers fail
- `Gate.test_new_card_needs_a_person` (tools/test_community_gate.py:135, 4L) — new card needs a person
- `Gate.test_files_outside_the_runs_folder_fail` (tools/test_community_gate.py:140, 8L) — files outside the runs folder fail
- `Gate.test_the_old_table_fails_with_a_clear_reason` (tools/test_community_gate.py:149, 7L) — the old table fails with a clear reason
- `Gate.test_renamed_and_copied_files_fail` (tools/test_community_gate.py:157, 4L) — renamed and copied files fail
- `Gate.test_unknown_commit_fails` (tools/test_community_gate.py:162, 2L) — unknown commit fails
- `Gate.test_lossy_and_off_preset_fail` (tools/test_community_gate.py:165, 7L) — lossy and off preset fail
- `Gate.test_a_second_file_of_one_setup_fails` (tools/test_community_gate.py:173, 11L) — a second file of one setup fails
- `Gate.test_the_name_and_folder_must_match_the_row` (tools/test_community_gate.py:185, 10L) — the name and folder must match the row
- `Gate.test_a_file_outside_the_house_format_fails` (tools/test_community_gate.py:196, 7L) — a file outside the house format fails
- `Gate.test_malformed_files_fail` (tools/test_community_gate.py:204, 5L) — malformed files fail
- `Gate.test_too_many_files_fail` (tools/test_community_gate.py:210, 4L) — too many files fail
- `Gate.test_nonfinite_numbers_fail` (tools/test_community_gate.py:215, 16L) — nonfinite numbers fail
- `Gate.test_multi_row_pr_cannot_chain_band` (tools/test_community_gate.py:232, 27L) — multi row pr cannot chain band
- `Gate.test_injection_in_notes_is_still_gated` (tools/test_community_gate.py:260, 10L) — injection in notes is still gated
- `Gate.test_main_reads_directories` (tools/test_community_gate.py:271, 16L) — main reads directories
- `Decide.test_gate_failure_never_reaches_the_llm_client` (tools/test_community_gate.py:290, 8L) — gate failure never reaches the llm client
- `Decide.new_card` (tools/test_community_gate.py:300, 4L) — new card
- `Decide.test_review_label_is_the_only_effect_of_a_passing_gate` (tools/test_community_gate.py:305, 4L) — review label is the only effect of a passing gate
- `Decide.test_no_model_flag_refuses_the_call` (tools/test_community_gate.py:310, 10L) — no model flag refuses the call
- `Decide.test_comment_has_no_links_from_row_text` (tools/test_community_gate.py:321, 4L) — comment has no links from row text
- `Mode.test_every_comment_says_it_was_posted_by_an_automated_check` (tools/test_community_gate.py:330, 5L) — every comment says it was posted by an automated check
- `Mode.test_only_exact_live_merges` (tools/test_community_gate.py:336, 8L) — only exact live merges
- `Mode.test_shadow_comment_names_the_mode_and_live_does_not` (tools/test_community_gate.py:345, 7L) — shadow comment names the mode and live does not
- `Mode.test_needs_human_comments_with_the_reasons` (tools/test_community_gate.py:353, 9L) — needs human comments with the reasons
- `Mode.test_needs_human_labels_and_requests_review` (tools/test_community_gate.py:363, 3L) — needs human labels and requests review
- `Workflows.text` (tools/test_community_gate.py:369, 2L) — text
- `Workflows.test_model_step_runs_only_after_a_passing_gate` (tools/test_community_gate.py:372, 6L) — model step runs only after a passing gate
- `Workflows.test_privileged_workflow_never_runs_pr_code` (tools/test_community_gate.py:379, 7L) — privileged workflow never runs pr code
- `Workflows.test_actions_are_pinned_by_sha` (tools/test_community_gate.py:387, 4L) — actions are pinned by sha
- `Workflows.test_review_trigger_is_owner_only` (tools/test_community_gate.py:392, 11L) — review trigger is owner only

#### tools/test_community_sync.py (tools, 19 functions)

- `real_runs` (tools/test_community_sync.py:26, 4L) — real runs
- `FakeR2.__init__` (tools/test_community_sync.py:33, 2L) — init
- `FakeR2.put` (tools/test_community_sync.py:36, 2L) — put
- `Rows.test_run_rows_are_the_files` (tools/test_community_sync.py:41, 7L) — run rows are the files
- `Rows.test_unknown_quant_is_stored_capitalised` (tools/test_community_sync.py:49, 4L) — unknown quant is stored capitalised
- `Rows.test_run_rows_rejects_nonfinite` (tools/test_community_sync.py:54, 5L) — run rows rejects nonfinite
- `Snapshot.test_ordered_by_date_then_id` (tools/test_community_sync.py:62, 6L) — ordered by date then id
- `Snapshot.test_the_real_runs_each_once_unchanged` (tools/test_community_sync.py:69, 8L) — the real runs each once unchanged
- `Snapshot.test_sync_writes_the_one_object` (tools/test_community_sync.py:78, 5L) — sync writes the one object
- `Signing.test_the_aws_put_object_example` (tools/test_community_sync.py:86, 12L) — the aws put object example
- `Client.client` (tools/test_community_sync.py:103, 10L) — client
- `Client.client.opener` (tools/test_community_sync.py:106, 6L) — opener
- `Client.http` (tools/test_community_sync.py:115, 2L) — http
- `Client.test_request_shape` (tools/test_community_sync.py:118, 11L) — request shape
- `Client.test_retries_rate_limits_and_server_errors` (tools/test_community_sync.py:130, 4L) — retries rate limits and server errors
- `Client.test_failures_are_loud_and_never_hold_the_secret` (tools/test_community_sync.py:135, 11L) — failures are loud and never hold the secret
- `Main.test_missing_settings_fail_by_name` (tools/test_community_sync.py:149, 11L) — missing settings fail by name
- `Main.test_invalid_run_files_stop_before_any_call` (tools/test_community_sync.py:161, 4L) — invalid run files stop before any call
- `Main.test_the_secret_never_reaches_the_output` (tools/test_community_sync.py:166, 8L) — the secret never reaches the output

#### tools/test_iq_fixture.py (tools, 3 functions)

- `IqFixtureTest.test_iq1_m_scale_is_one_and_preserves_subscales` (tools/test_iq_fixture.py:17, 15L) — iq1 m scale is one and preserves subscales
- `IqFixtureTest.test_build_all_types_finite_and_iq1_m_nontrivial` (tools/test_iq_fixture.py:33, 15L) — build all types finite and iq1 m nontrivial
- `IqFixtureTest.test_cli_generates_all_fixtures` (tools/test_iq_fixture.py:49, 8L) — cli generates all fixtures

#### tools/test_llm_review.py (tools, 41 functions)

- `Handler.do_POST` (tools/test_llm_review.py:26, 11L) — do post
- `Handler.log_message` (tools/test_llm_review.py:38, 2L) — log message
- `Server.__enter__` (tools/test_llm_review.py:43, 7L) — enter
- `Server.__exit__` (tools/test_llm_review.py:51, 2L) — exit
- `say` (tools/test_llm_review.py:55, 2L) — say
- `Client.test_request_shape` (tools/test_llm_review.py:60, 10L) — request shape
- `Client.test_adapts_to_a_model_without_temperature_or_max_completion_tokens` (tools/test_llm_review.py:71, 10L) — adapts to a model without temperature or max completion tokens
- `Client.test_error_message_is_reported_without_the_key` (tools/test_llm_review.py:82, 7L) — error message is reported without the key
- `Client.test_review_footer_names_the_model` (tools/test_llm_review.py:90, 4L) — review footer names the model
- `Client.test_bad_answers_are_needs_human` (tools/test_llm_review.py:95, 11L) — bad answers are needs human
- `Client.test_api_failures_are_needs_human` (tools/test_llm_review.py:107, 9L) — api failures are needs human
- `Client.test_timeout_is_needs_human` (tools/test_llm_review.py:117, 6L) — timeout is needs human
- `Client.test_missing_key_is_needs_human_without_a_request` (tools/test_llm_review.py:124, 8L) — missing key is needs human without a request
- `Client.test_error_fallback_sets_reviewed_false_and_avoids_missing_model_crash` (tools/test_llm_review.py:133, 19L) — error fallback sets reviewed false and avoids missing model crash
- `Client.test_ui_screenshot_workflow_guards_bot_comments` (tools/test_llm_review.py:153, 6L) — ui screenshot workflow guards bot comments
- `Client.test_http_base_must_be_https` (tools/test_llm_review.py:160, 3L) — http base must be https
- `Client.test_injection_text_is_data` (tools/test_llm_review.py:164, 8L) — injection text is data
- `CodeReview.test_skips_data_and_numbers_lines` (tools/test_llm_review.py:192, 5L) — skips data and numbers lines
- `CodeReview.test_findings_are_ranked_with_file_and_line` (tools/test_llm_review.py:198, 8L) — findings are ranked with file and line
- `CodeReview.test_summary_and_bold_verdict_lead_the_comment` (tools/test_llm_review.py:207, 7L) — summary and bold verdict lead the comment
- `CodeReview.test_worst_part_verdict_wins_and_a_failed_part_needs_review` (tools/test_llm_review.py:215, 22L) — worst part verdict wins and a failed part needs review
- `CodeReview.test_no_findings_is_one_line_and_focus_is_passed` (tools/test_llm_review.py:238, 5L) — no findings is one line and focus is passed
- `CodeReview.test_off_schema_reply_is_reported_not_trusted` (tools/test_llm_review.py:244, 5L) — off schema reply is reported not trusted
- `CodeReview.test_large_diff_is_chunked_within_budget` (tools/test_llm_review.py:250, 9L) — large diff is chunked within budget
- `CodeReview.test_whole_changed_files_ride_along_within_budget` (tools/test_llm_review.py:260, 11L) — whole changed files ride along within budget
- `CodeReview.test_a_normal_pull_request_goes_whole_with_its_description` (tools/test_llm_review.py:272, 10L) — a normal pull request goes whole with its description
- `Command.test_no_mode` (tools/test_llm_review.py:285, 3L) — no mode
- `Command.test_deep_then_focus_with_newlines` (tools/test_llm_review.py:289, 3L) — deep then focus with newlines
- `Command.test_deep_is_a_whole_leading_word` (tools/test_llm_review.py:293, 3L) — deep is a whole leading word
- `Command.test_the_mode_picks_the_model` (tools/test_llm_review.py:297, 15L) — the mode picks the model
- `Command.test_the_mode_picks_the_model.chat` (tools/test_llm_review.py:300, 3L) — chat
- `Ask.run_ask` (tools/test_llm_review.py:330, 5L) — run ask
- `Ask.test_the_question_and_the_diff_reach_the_model_and_the_answer_is_the_comment` (tools/test_llm_review.py:336, 12L) — the question and the diff reach the model and the answer is the comment
- `Ask.test_an_empty_question_is_answered_without_a_model_call` (tools/test_llm_review.py:349, 4L) — an empty question is answered without a model call
- `Ask.test_files_the_question_names_come_first` (tools/test_llm_review.py:354, 4L) — files the question names come first
- `Ask.test_a_diff_over_one_request_names_what_was_left_out` (tools/test_llm_review.py:359, 6L) — a diff over one request names what was left out
- `Ask.test_the_answer_cannot_ping_link_or_inject` (tools/test_llm_review.py:366, 5L) — the answer cannot ping link or inject
- `Ask.test_fenced_code_and_a_cut_fence` (tools/test_llm_review.py:372, 5L) — fenced code and a cut fence
- `Ask.test_a_failed_call_raises_for_main_to_report` (tools/test_llm_review.py:378, 5L) — a failed call raises for main to report
- `Ask.test_a_failed_call_raises_for_main_to_report.fail` (tools/test_llm_review.py:379, 2L) — fail
- `Ask.test_main_asks_with_the_flag_and_reviews_without` (tools/test_llm_review.py:384, 11L) — main asks with the flag and reviews without

#### tools/test_model_metadata.py (tools, 3 functions)

- `engine_names` (tools/test_model_metadata.py:11, 3L) — engine names
- `test_one_entry_per_engine_model` (tools/test_model_metadata.py:16, 4L) — one entry per engine model
- `test_entries` (tools/test_model_metadata.py:22, 8L) — entries

#### tools/test_model_registry.py (tools, 4 functions)

- `registry_entries` (tools/test_model_registry.py:15, 3L) — registry entries
- `Registry.test_the_checker_names_the_registry_models` (tools/test_model_registry.py:21, 3L) — the checker names the registry models
- `Registry.test_the_registry_labels_are_capitalised_as_written` (tools/test_model_registry.py:25, 2L) — the registry labels are capitalised as written
- `Registry.test_the_kv_formats_are_ones_the_checker_knows` (tools/test_model_registry.py:28, 3L) — the kv formats are ones the checker knows

#### tools/test_serve_launcher.py (tools, 8 functions)

- `ServeLauncher.setUp` (tools/test_serve_launcher.py:17, 11L) — set up
- `ServeLauncher.tearDown` (tools/test_serve_launcher.py:29, 2L) — tear down
- `ServeLauncher.served` (tools/test_serve_launcher.py:32, 7L) — served
- `ServeLauncher.test_option_values_pass_through` (tools/test_serve_launcher.py:40, 2L) — option values pass through
- `ServeLauncher.test_a_symlinked_config_keeps_its_name` (tools/test_serve_launcher.py:44, 7L) — a symlinked config keeps its name
- `ServeLauncher.test_joined_paths_are_made_absolute` (tools/test_serve_launcher.py:52, 3L) — joined paths are made absolute
- `ServeLauncher.test_first_bare_argument_is_the_model` (tools/test_serve_launcher.py:56, 2L) — first bare argument is the model
- `ServeLauncher.test_later_bare_word_is_not_a_model` (tools/test_serve_launcher.py:59, 3L) — later bare word is not a model

#### tools/test_tokenizer.py (tools, 19 functions)

- `synthetic` (tools/test_tokenizer.py:30, 37L) — A small byte-level BPE trained on `texts`, with CONTROL and USER_DEFINED literals.
- `make` (tools/test_tokenizer.py:69, 5L) — make
- `PieceMemo.setUpClass` (tools/test_tokenizer.py:78, 12L) — set up class
- `PieceMemo.check_identical` (tools/test_tokenizer.py:91, 11L) — check identical
- `PieceMemo.test_identical_synthetic` (tools/test_tokenizer.py:103, 2L) — identical synthetic
- `PieceMemo.test_identical_real_vocabulary` (tools/test_tokenizer.py:106, 4L) — identical real vocabulary
- `PieceMemo.test_plain_span_and_resend` (tools/test_tokenizer.py:111, 8L) — plain span and resend
- `PieceMemo.test_bounded` (tools/test_tokenizer.py:120, 6L) — bounded
- `PieceMemo.test_cached_lists_not_aliased` (tools/test_tokenizer.py:127, 5L) — cached lists not aliased
- `Extract.test_line_endings` (tools/test_tokenizer.py:135, 10L) — line endings
- `PreTokenizer.make` (tools/test_tokenizer.py:151, 3L) — reference engine, and a round trip of the pieces back to text cannot show that."""
- `PreTokenizer.test_glm4_split` (tools/test_tokenizer.py:155, 6L) — glm4 split
- `PreTokenizer.test_glm5_is_the_same_pre_tokenizer` (tools/test_tokenizer.py:162, 5L) — glm5 is the same pre tokenizer
- `PreTokenizer.test_mistral5_and_tekken_split_digits_from_the_right` (tools/test_tokenizer.py:168, 5L) — mistral5 and tekken split digits from the right
- `PreTokenizer.test_a_pack_names_the_pattern_it_split_with` (tools/test_tokenizer.py:174, 9L) — a pack names the pattern it split with
- `Qwen4PreTokenizer.setUpClass` (tools/test_tokenizer.py:193, 9L) — set up class
- `Qwen4PreTokenizer.test_the_split_is_qwen35s_and_merges_are_ignored` (tools/test_tokenizer.py:203, 9L) — the split is qwen35s and merges are ignored
- `Qwen4PreTokenizer.test_ids_equal_the_tokenizers_library` (tools/test_tokenizer.py:213, 13L) — ids equal the tokenizers library
- `Qwen4PreTokenizer.test_a_pack_names_qwen4` (tools/test_tokenizer.py:227, 7L) — a pack names qwen4

#### tools/test_tools_fixes.py (tools, 20 functions)

- `TestCommunityCalibrate.test_pr_filter_and_status_normalization` (tools/test_tools_fixes.py:33, 11L) — pr filter and status normalization
- `TestCommunityCalibrate.test_base_tree_and_head_files` (tools/test_tools_fixes.py:45, 29L) — base tree and head files
- `TestCommunityCalibrate.test_main_uses_current_run_gate_signature` (tools/test_tools_fixes.py:75, 30L) — main uses current run gate signature
- `TestCommunityCalibrate.test_main_uses_current_run_gate_signature.fake_gh` (tools/test_tools_fixes.py:86, 10L) — fake gh
- `TestServeSoak._start_server` (tools/test_tools_fixes.py:108, 58L) — start server
- `TestServeSoak._start_server.Handler.do_GET` (tools/test_tools_fixes.py:112, 12L) — do get
- `TestServeSoak._start_server.Handler.do_POST` (tools/test_tools_fixes.py:125, 33L) — do post
- `TestServeSoak._start_server.Handler.log_message` (tools/test_tools_fixes.py:159, 2L) — log message
- `TestServeSoak.test_is_bad_flags_hung_and_unsuccessful_requests` (tools/test_tools_fixes.py:167, 19L) — is bad flags hung and unsuccessful requests
- `TestServeSoak.test_run_topics_returns_nonzero_on_hang_and_zero_on_ok` (tools/test_tools_fixes.py:187, 21L) — run topics returns nonzero on hang and zero on ok
- `TestServeSoak.test_run_soak_returns_nonzero_on_hang_and_closes_log` (tools/test_tools_fixes.py:209, 17L) — run soak returns nonzero on hang and closes log
- `TestGreedyIdentity._make_pack` (tools/test_tools_fixes.py:229, 4L) — make pack
- `TestGreedyIdentity.test_model_aware_flags` (tools/test_tools_fixes.py:234, 17L) — model aware flags
- `TestPplGate._row` (tools/test_tools_fixes.py:255, 2L) — row
- `TestPplGate.test_summary_and_diff_do_not_mask_nan` (tools/test_tools_fixes.py:258, 25L) — summary and diff do not mask nan
- `TestPplGate.test_run_early_err_exits_promptly_and_closes_log` (tools/test_tools_fixes.py:284, 43L) — run early err exits promptly and closes log
- `TestPplGate.test_run_early_err_exits_promptly_and_closes_log.wrap_popen` (tools/test_tools_fixes.py:315, 2L) — wrap popen
- `TestCheckIsaIsolation.test_dedicated_avx512_matches_msvc_and_ninja_paths` (tools/test_tools_fixes.py:330, 18L) — dedicated avx512 matches msvc and ninja paths
- `TestCheckIsaIsolation.test_empty_dir_and_objdump_failure_return_nonzero` (tools/test_tools_fixes.py:349, 33L) — empty dir and objdump failure return nonzero
- `TestCMakeInvariants.test_cmake_ordering_and_windows_settings` (tools/test_tools_fixes.py:385, 16L) — cmake ordering and windows settings

#### tools/tokenizer.py (tools, 20 functions)

- `bytes_to_unicode` (tools/tokenizer.py:17, 12L) — The GPT-2 byte encoder: bytes 33..126, 161..172, 174..255 map to themselves, the other 68 are shifted to
- `_one_character` (tools/tokenizer.py:105, 8L) — A token spelled in the byte alphabet that is one whole UTF-8 character.
- `Tokenizer.__init__` (tools/tokenizer.py:116, 47L) — init
- `Tokenizer._alt` (tools/tokenizer.py:165, 4L) — alt
- `Tokenizer.from_gguf` (tools/tokenizer.py:172, 2L) — from gguf
- `Tokenizer.from_metadata` (tools/tokenizer.py:176, 14L) — from metadata
- `Tokenizer._bpe` (tools/tokenizer.py:192, 16L) — bpe
- `Tokenizer._bpe_heap` (tools/tokenizer.py:211, 35L) — bpe heap
- `Tokenizer._split` (tools/tokenizer.py:249, 18L) — split
- `Tokenizer._encode_plain` (tools/tokenizer.py:268, 26L) — encode plain
- `Tokenizer._spm_symbols` (tools/tokenizer.py:295, 10L) — spm symbols
- `Tokenizer._encode_run` (tools/tokenizer.py:306, 8L) — `text[a:b]` BPE-d, pre-tokenized afresh at each of the sorted `cuts` inside it.
- `Tokenizer._encode_matching` (tools/tokenizer.py:315, 33L) — Encode `text`, emitting literal `pat` matches as single tokens and BPE-ing the rest. The split is on raw
- `Tokenizer.encode` (tools/tokenizer.py:349, 5L) — encode
- `Tokenizer.token_bytes` (tools/tokenizer.py:355, 21L) — token bytes
- `Tokenizer.decode` (tools/tokenizer.py:377, 2L) — decode
- `_gguf_metadata` (tools/tokenizer.py:382, 4L) — ------------------------------------------------------------------ the pack's tokenizer/ directory
- `extract` (tools/tokenizer.py:388, 3L) — extract
- `extract_metadata` (tools/tokenizer.py:393, 34L) — `extract` from GGUF tokenizer metadata held in a dict.
- `main` (tools/tokenizer.py:429, 27L) — main

#### tools/codegraph/codegraph.py (tools/codegraph, 22 functions)

- `subsystem_of` (tools/codegraph/codegraph.py:79, 24L) — subsystem of
- `is_test` (tools/codegraph/codegraph.py:105, 9L) — is test
- `blank_c_like` (tools/codegraph/codegraph.py:126, 9L) — Blank comments and string/char literals, preserving offsets/newlines.
- `blank_c_like.repl` (tools/codegraph/codegraph.py:128, 2L) — """Blank comments and string/char literals, preserving offsets/newlines."""
- `match_delim` (tools/codegraph/codegraph.py:137, 10L) — match delim
- `line_of` (tools/codegraph/codegraph.py:152, 13L) — line of
- `extract_callees` (tools/codegraph/codegraph.py:171, 13L) — extract callees
- `namespace_ranges` (tools/codegraph/codegraph.py:186, 9L) — namespace ranges
- `parse_c_like` (tools/codegraph/codegraph.py:197, 130L) — parse c like
- `parse_python` (tools/codegraph/codegraph.py:329, 53L) — parse python
- `parse_python.callee_names` (tools/codegraph/codegraph.py:336, 17L) — callee names
- `parse_python.visit` (tools/codegraph/codegraph.py:354, 25L) — visit
- `parse_js` (tools/codegraph/codegraph.py:392, 49L) — parse js
- `parse_shell` (tools/codegraph/codegraph.py:443, 32L) — parse shell
- `collect_files` (tools/codegraph/codegraph.py:477, 16L) — collect files
- `build_graph` (tools/codegraph/codegraph.py:495, 82L) — build graph
- `render_jsonl` (tools/codegraph/codegraph.py:579, 12L) — render jsonl
- `md_table` (tools/codegraph/codegraph.py:593, 6L) — md table
- `subsystem_stats` (tools/codegraph/codegraph.py:601, 5L) — subsystem stats
- `render_readme` (tools/codegraph/codegraph.py:608, 78L) — render readme
- `render_analysis` (tools/codegraph/codegraph.py:688, 145L) — render analysis
- `main` (tools/codegraph/codegraph.py:835, 27L) — main

#### tools/migrations/basalt_v1_to_v2.py (tools/migrations, 5 functions)

- `die` (tools/migrations/basalt_v1_to_v2.py:33, 2L) — die
- `new_meta` (tools/migrations/basalt_v1_to_v2.py:37, 13L) — new meta
- `migrate` (tools/migrations/basalt_v1_to_v2.py:52, 52L) — migrate
- `migrate.read` (tools/migrations/basalt_v1_to_v2.py:67, 8L) — read
- `main` (tools/migrations/basalt_v1_to_v2.py:106, 14L) — main

#### tools/migrations/config_v1_to_v2.py (tools/migrations, 3 functions)

- `name_of` (tools/migrations/config_v1_to_v2.py:30, 2L) — name of
- `migrated` (tools/migrations/config_v1_to_v2.py:34, 32L) — migrated
- `main` (tools/migrations/config_v1_to_v2.py:68, 21L) — main

#### tools/migrations/test_basalt_v1_to_v2.py (tools/migrations, 8 functions)

- `Migrate.setUp` (tools/migrations/test_basalt_v1_to_v2.py:24, 27L) — set up
- `Migrate.tearDown` (tools/migrations/test_basalt_v1_to_v2.py:52, 2L) — tear down
- `Migrate.test_migrate` (tools/migrations/test_basalt_v1_to_v2.py:55, 24L) — migrate
- `Migrate.test_refusals` (tools/migrations/test_basalt_v1_to_v2.py:80, 12L) — refusals
- `Migrate._write_v1` (tools/migrations/test_basalt_v1_to_v2.py:93, 10L) — write v1
- `Migrate.test_migrate_without_dense_index` (tools/migrations/test_basalt_v1_to_v2.py:104, 9L) — migrate without dense index
- `Migrate.test_migrate_omits_empty_hc8` (tools/migrations/test_basalt_v1_to_v2.py:114, 10L) — migrate omits empty hc8
- `Migrate.test_migrate_mtp_only_hc8` (tools/migrations/test_basalt_v1_to_v2.py:125, 10L) — migrate mtp only hc8

#### tools/migrations/test_config_v1_to_v2.py (tools/migrations, 12 functions)

- `Migration.run_it` (tools/migrations/test_config_v1_to_v2.py:23, 5L) — run it
- `Migration.test_the_shape` (tools/migrations/test_config_v1_to_v2.py:29, 7L) — the shape
- `Migration.test_names_are_normalized` (tools/migrations/test_config_v1_to_v2.py:37, 4L) — names are normalized
- `Migration.test_a_single_model_file_marked_version_2` (tools/migrations/test_config_v1_to_v2.py:42, 9L) — a single model file marked version 2
- `Migration.test_refused` (tools/migrations/test_config_v1_to_v2.py:52, 5L) — refused
- `Migration.test_the_server_reads_what_it_writes_and_refuses_the_input` (tools/migrations/test_config_v1_to_v2.py:58, 16L) — the server reads what it writes and refuses the input
- `Migration.test_an_output_file_must_be_new` (tools/migrations/test_config_v1_to_v2.py:75, 12L) — an output file must be new
- `Migration.test_a_missing_or_broken_file` (tools/migrations/test_config_v1_to_v2.py:88, 6L) — a missing or broken file
- `Migration.test_entry_keys_cover_all_serve_model_options` (tools/migrations/test_config_v1_to_v2.py:95, 3L) — entry keys cover all serve model options
- `Migration.test_migrates_media_cache_as_a_model_option` (tools/migrations/test_config_v1_to_v2.py:99, 9L) — migrates media cache as a model option
- `Migration.test_migrates_gpu_reasoning_and_video_keys` (tools/migrations/test_config_v1_to_v2.py:109, 27L) — migrates gpu reasoning and video keys
- `Migration.test_refuses_non_object_sections` (tools/migrations/test_config_v1_to_v2.py:137, 4L) — refuses non object sections

#### tools/port/extract_ggml_neon.py (tools/port, 4 functions)

- `evaluate` (tools/port/extract_ggml_neon.py:32, 24L) — evaluate
- `unifdef` (tools/port/extract_ggml_neon.py:58, 55L) — unifdef
- `chunks` (tools/port/extract_ggml_neon.py:115, 19L) — chunks
- `main` (tools/port/extract_ggml_neon.py:136, 25L) — main

#### tools/quality_suite/common.py (tools/quality_suite, 7 functions)

- `special_ids` (tools/quality_suite/common.py:10, 3L) — special ids
- `token_roles` (tools/quality_suite/common.py:15, 43L) — token roles
- `chat_family` (tools/quality_suite/common.py:60, 6L) — The chat markup a checkpoint uses, from its config.json model_type: "gemma4" or "qwen4".
- `qwen4_special_ids` (tools/quality_suite/common.py:68, 3L) — qwen4 special ids
- `qwen4_roles` (tools/quality_suite/common.py:73, 23L) — qwen4 roles
- `chat_roles` (tools/quality_suite/common.py:98, 7L) — chat roles
- `smoke_convs` (tools/quality_suite/common.py:107, 5L) — --smoke: a fixed deterministic slice of the corpus, every `stride`-th conversation shorter than max_len tokens

#### tools/quality_suite/extract.py (tools/quality_suite, 2 functions)

- `rows_of` (tools/quality_suite/extract.py:40, 16L) — rows of
- `flush` (tools/quality_suite/extract.py:60, 8L) — flush

#### tools/quality_suite/gen.py (tools/quality_suite, 8 functions)

- `enc` (tools/quality_suite/gen.py:37, 2L) — enc
- `prompt_ids` (tools/quality_suite/gen.py:40, 2L) — prompt ids
- `enc` (tools/quality_suite/gen.py:46, 2L) — enc
- `prompt_ids` (tools/quality_suite/gen.py:49, 2L) — prompt ids
- `next_turn` (tools/quality_suite/gen.py:52, 6L) — next turn
- `parse_glaive` (tools/quality_suite/gen.py:90, 15L) — parse glaive
- `qwen4_next` (tools/quality_suite/gen.py:137, 12L) — qwen4 next
- `fa` (tools/quality_suite/gen.py:169, 7L) — fa

#### tools/quality_suite/llama_project.cpp (tools/quality_suite, 5 functions)

- `rd` (tools/quality_suite/llama_project.cpp:24, 1L) — rd
- `open_model` (tools/quality_suite/llama_project.cpp:27, 11L) — open model
- `decode` (tools/quality_suite/llama_project.cpp:38, 5L) — decode
- `logsm` (tools/quality_suite/llama_project.cpp:43, 5L) — logsm
- `main` (tools/quality_suite/llama_project.cpp:49, 65L) — main

#### tools/quality_suite/score.py (tools/quality_suite, 11 functions)

- `load` (tools/quality_suite/score.py:11, 15L) — from safetensors.numpy import load_file
- `by_name` (tools/quality_suite/score.py:27, 19L) — by name
- `load_basalt` (tools/quality_suite/score.py:48, 87L) — load basalt
- `load_basalt.add` (tools/quality_suite/score.py:71, 4L) — add
- `load_basalt.mismatch` (tools/quality_suite/score.py:97, 9L) — mismatch
- `per_row` (tools/quality_suite/score.py:137, 22L) — per row
- `boot_sums` (tools/quality_suite/score.py:160, 5L) — boot sums
- `summarize` (tools/quality_suite/score.py:166, 26L) — summarize
- `summarize.stat` (tools/quality_suite/score.py:174, 4L) — stat
- `paired` (tools/quality_suite/score.py:193, 15L) — paired
- `fmt` (tools/quality_suite/score.py:209, 2L) — fmt

#### tools/quality_suite/test_score.py (tools/quality_suite, 25 functions)

- `write_reference` (tools/quality_suite/test_score.py:26, 11L) — write reference
- `write_test_bin` (tools/quality_suite/test_score.py:39, 7L) — write test bin
- `kld` (tools/quality_suite/test_score.py:48, 3L) — kld
- `ScorerTest.setUp` (tools/quality_suite/test_score.py:54, 4L) — set up
- `ScorerTest.tearDown` (tools/quality_suite/test_score.py:59, 2L) — tear down
- `ScorerTest.stats` (tools/quality_suite/test_score.py:62, 4L) — stats
- `ScorerTest.test_basalt_refuses_a_later_target_mismatch_for_text_and_binary` (tools/quality_suite/test_score.py:67, 12L) — basalt refuses a later target mismatch for text and binary
- `ScorerTest.test_basalt_refuses_incomplete_binary_and_duplicate_positions` (tools/quality_suite/test_score.py:80, 8L) — basalt refuses incomplete binary and duplicate positions
- `ScorerTest.test_basalt_detects_target_indices` (tools/quality_suite/test_score.py:89, 5L) — basalt detects target indices
- `ScorerTest.test_basalt_requires_an_explicit_position_when_both_match` (tools/quality_suite/test_score.py:95, 12L) — basalt requires an explicit position when both match
- `ScorerTest.test_identical_model_has_zero_kld_and_full_top1` (tools/quality_suite/test_score.py:108, 9L) — identical model has zero kld and full top1
- `ScorerTest.test_known_kld_top1_and_ppl_ratio` (tools/quality_suite/test_score.py:118, 17L) — known kld top1 and ppl ratio
- `ScorerTest.test_paired_difference_is_exact` (tools/quality_suite/test_score.py:136, 10L) — paired difference is exact
- `ScorerTest.test_paired_mode_reads_both_builds_as_basalt_rows` (tools/quality_suite/test_score.py:147, 24L) — paired mode reads both builds as basalt rows
- `ScorerTest.test_paired_mode_reads_both_builds_as_basalt_rows.write` (tools/quality_suite/test_score.py:148, 8L) — write
- `ScorerTest.test_basalt_target_below_test_topk` (tools/quality_suite/test_score.py:172, 12L) — basalt target below test topk
- `ScorerTest.test_basalt_rows_match_the_binary_path` (tools/quality_suite/test_score.py:185, 23L) — basalt rows match the binary path
- `ScorerTest.named` (tools/quality_suite/test_score.py:209, 10L) — basalt_score.py's files for `convs` in d: conv_N.txt, the reference's own probabilities on every row.
- `ScorerTest.test_named_files_select_their_conversations_in_any_order` (tools/quality_suite/test_score.py:220, 8L) — named files select their conversations in any order
- `ScorerTest.test_named_files_must_cover_the_selection` (tools/quality_suite/test_score.py:229, 8L) — named files must cover the selection
- `ScorerTest.test_paired_runs_of_different_conversations_are_refused` (tools/quality_suite/test_score.py:238, 11L) — paired runs of different conversations are refused
- `ScorerTest.test_smoke_paired_reads_test2_on_the_slice` (tools/quality_suite/test_score.py:250, 12L) — smoke paired reads test2 on the slice
- `RolesTest.test_assistant_span_and_tool_response` (tools/quality_suite/test_score.py:268, 11L) — assistant span and tool response
- `RolesTest.test_qwen4_assistant_spans_tool_call_and_tool_turn` (tools/quality_suite/test_score.py:280, 13L) — qwen4 assistant spans tool call and tool turn
- `RolesTest.test_smoke_slice` (tools/quality_suite/test_score.py:294, 4L) — smoke slice

#### tools/vision/vision.cpp (tools/vision, 2 functions)

- `parse_enc` (tools/vision/vision.cpp:49, 9L) — the server always writes paths without spaces, but a user calling the tool by hand might not
- `main` (tools/vision/vision.cpp:68, 165L) — main

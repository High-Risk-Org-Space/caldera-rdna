# Batch 2b findings — tools/convert second half

Scope: `tools/convert/qwen4moe_spec.py` through `tools/convert/zimage.py` (38 files, 848 functions; boundary and coverage in `convert-b.md`). Static review only; no repo code run. Severity reflects silent-corruption/security impact on untrusted checkpoints/packs, not likelihood on well-formed inputs. Prior `SECURITY-REVIEW.md` findings are cross-referenced, not repeated. Items marked **unverified** carry the exact test that would settle them.

Summary: 1 high, 10 medium, 7 low.

## B-01 — High — silent corruption — zimage duplicate mapped name shifts all later tensor offsets

`tools/convert/zimage.py:69-72`, `:227-247`

```python
"all_x_embedder.2-1.weight": "dit.x_emb_w",
"all_x_embedder.2-1.bias": "dit.x_emb_b",
"x_embedder.proj.weight": "dit.x_emb_w",
"x_embedder.proj.bias": "dit.x_emb_b",
```
```python
parts.append(raw)
tens_meta[cname] = {"type": dtype, "shape": [int(d) for d in arr.shape], "bytes": len(raw)}
...
offs = w.add_parts("weights", parts, TENSOR_ALIGN)
for tname, off in zip(tens_meta, offs):
    tens_meta[tname]["offset"] = off
```

Impact: every mapped tensor appends to `parts`, but a repeated pack name overwrites `tens_meta[cname]` without adding a key. `zip(tens_meta, offs)` then pairs names with offsets positionally, so one duplicate (the two `x_emb` aliases above, or any DiT/VAE name collision) misaligns the offset of every tensor after it. The pack is well-formed, hashes match its own sections, and every later tensor silently reads another tensor's bytes. **Unverified** whether a real checkpoint ships both aliases. Exact test: build a tiny HF dir whose transformer safetensors contains both `all_x_embedder.2-1.weight` and `x_embedder.proj.weight` plus one later tensor; convert; check each meta offset points at its own bytes. Fix: refuse (or explicitly dedupe after byte-equality check) when `cname in tens_meta`; assign offsets from the part index recorded at append time, not by zipping dict order.

## B-02 — Medium — silent corruption — zimage drops unmapped tensors, no completeness check

`tools/convert/zimage.py:229-230`, `:238-239`

```python
if cname is None:
    continue
```

Impact: any tensor the name tables don't know — renamed upstream tensor, typo'd layer, missing component file content — is silently omitted. There is no required-tensor set derived from the config (layer counts, refiner counts), so an empty or partial component still produces a valid-looking pack with zero/few tensors. The VAE encoder drop may be intended, but no allowlist distinguishes intended drops from accidents, and nothing is logged. Fix: collect dropped names, fail on any not in an explicit allowlist (encoder prefixes), and check the mapped set against config-derived expectations.

## B-03 — Medium — path traversal — checkpoint `weight_map` paths escape the component/checkpoint directory

`tools/convert/zimage.py:30-32`; same pattern `tools/convert/verify_museglimmer_stq.py:236-238`

```python
wm = json.loads(idx.read_text("utf-8"))["weight_map"]
shards = sorted({comp_dir / f for f in wm.values()})
return {k: comp_dir / v for k, v in wm.items()}, {s: safe_open(str(s), framework="numpy") for s in shards}
```
```python
for k, rel in wm.items():
    self.files[k] = directory / rel
```

Impact: `weight_map` values come from the untrusted checkpoint's index.json. An absolute value replaces `comp_dir` entirely in pathlib joining, and `../` walks out; the converter/verifier then opens safetensors outside the checkpoint directory and packs/compares their tensors. Read-only impact, but it breaks the "convert this directory" boundary and can pull in a different model's weights silently. Fix: resolve each joined path and require it to stay under the component/checkpoint directory; reject absolute values.

## B-04 — Medium — pack writing — stq_pack verifies after publishing; base sections copied without SHA check

`tools/convert/stq_pack.py:579-588`, `:609-622`

```python
w.add_file(sec_name, str(base_path), sec_off, sec_sz)
...
S.publish_pack(partial, out_path, force=force)
...
if verify:
    ...
    if not out_mf.verify(sec_name):
        raise IOError(f"{out_path}: SHA-256 verification FAILED for section '{sec_name}'")
```

Impact: only the copied `engram` section is SHA-checked during the copy (`copy_engram`, :570-576); every other base section is copied on trust in the base header, and `--verify` is optional. When `--verify` does run, it runs after `publish_pack` — a pack that fails verification is already at the destination (possibly overwriting a good pack under `--force`) and is not removed. Fix: verify the staged partial before publishing, and SHA-check each copied base section against the base header during copy, as engram already does.

## B-05 — Medium — silent corruption — engram tensor entry copied without validating offset/bytes/section

`tools/convert/stq_pack.py:499-502`, `:534-539`

```python
if isinstance(tname, str) and isinstance(em_tensors, dict) and tname in em_tensors:
    engram_tensor_entry = (tname, em_tensors[tname])
...
new_tensors[engram_tensor_entry[0]] = engram_tensor_entry[1]
```

Impact: the section size is checked against `meta.engram.bytes` (:493-497), but the tensor entry itself — `offset`, `bytes`, `section`, `shape` — is copied verbatim into the output meta. A source pack whose entry points outside the engram section, into another section, or with mismatched bytes produces an output pack whose meta describes bytes that aren't there. `test_stq_pack.py` only exercises a valid entry. Fix: validate `section == "engram"`, `0 <= offset`, `offset + bytes <= section size`, and shape/type consistency before copying. **Unverified** end-to-end. Exact test: engram source with tensor entry `offset` beyond the section; `build_pack(..., engram_from=...)` should refuse and leave no output.

## B-06 — Medium — verifier soundness — verify_pack negative offsets wrap instead of failing

`tools/convert/verify_pack.py:173-178`, `:207-208`, `:220-222`

```python
place(name, (pre + "dense", int(r[3]), int(r[4]), r[2]))
...
place(name, (e.get("section", "gguf"), e["offset"], e["bytes"], e))
...
if loc[0] == "gguf" and loc[1] % TENSOR_ALIGN:
...
sec = section_view(loc[0])
off, n = loc[1], loc[2]
return sha(sec[off:off + n])
```

Impact: dense-index and meta.tensors offsets/lengths are never bounds-checked before slicing the memmap (the experts path does check, :147, and the external MTP index does, :170). A negative offset that is a multiple of 4096 passes the alignment check (`-4096 % 4096 == 0` in Python) and `sec[-4096:-4096+n]` hashes bytes near the end of the section — the verifier can hash the wrong region, crash, or in crafted cases pass a tensor whose recorded location is invalid. Oversized `off+n` similarly slices short and only fails as a hash mismatch with a misleading message. Fix: for every placement, require `0 <= off`, `0 <= n`, `off + n <= section size`, reported via `bad()`.

## B-07 — Medium — robustness — verify_pack parsers crash on malformed layout/index; v8 layout lines unparseable

`tools/convert/verify_pack.py:44-65`

```python
lines = text.decode("utf-8").splitlines()
m = re.search(r"\(n_expert (\d+), total (\d+)\)", lines[0])
...
f = [int(x) for x in line.split()]
...
out[r[0]] = r
```

Impact: empty layout (`lines[0]` IndexError), missing `(n_expert …, total …)` (`m.group` AttributeError), short rows (IndexError), duplicate layer rows and duplicate dense-index names (silent overwrite — a duplicated row can hide a tensor), and short index rows crashing later at `r[4]` (:174) all abort verification with a traceback instead of a FAIL verdict. Separately, stq_pack writes v8 per-expert lines `e {l} {e} …` (`stq_pack.py:423`); `int("e")` raises ValueError, so verify_pack cannot read an stq_pack layout at all. **Unverified** whether verify_pack is ever pointed at STQ packs (it is the GGUF verifier). Exact test: feed v8 layout text from `test_stq_pack.py`'s fixture to `parse_layout`; and run `verify` on a pack with a duplicated dense.index row. Fix: parse defensively into `bad()` problems, reject duplicates, and either skip or properly parse `e …` lines.

## B-08 — Medium — unchecked shapes — qwen4moe_spec validation gaps

`tools/convert/qwen4moe_spec.py:217-255` (`check`), `:178-185`, `:396-398`, `:356-370`, `:164-165`

```python
if self.heads % self.kv_heads:
...
if self.gdn_v_heads % self.gdn_k_heads:
...
if self.idx_budget % self.idx_ratio:
...
if self.ple_embed % self.ple_heads:
```
```python
rows = self.ple_rows(table) // self.ple_parts
```

Impact: `check` has no positivity checks on most dimensions (hidden, layers, heads, head_dim, moe_ff, context, vocab can be zero/negative and pass, producing negative tensor shapes downstream), and zero divisors (`kv_heads=0`, `gdn_k_heads=0`, `idx_ratio=0`, `ple_heads=0` when `ngram_size=1`) raise ZeroDivisionError instead of SpecError. `ple_tensors` floor-divides rows by `ple_parts`, so shard rows can total less than `ple_rows` — silent truncation of the n-gram table when not divisible; `ple_parts` itself is unchecked (0/negative). `from_text_config` iterates a string `layer_types` character by character, silently dedupes `ple_layer_ids` via `set`, truncates `rope_dim` via `int(float)`, and accepts NaN/inf `eps`/`rope_theta` and bools as ints. `mixer_tensors` treats any kind other than LINEAR as QSA; `is_qsa(-1)` wraps to the last layer. `test_qwen4moe_spec.py` pins reference fixtures but has no negative/zero cases. Fix: positivity/finiteness validation for every field in `check` before any modulo, require `ple_rows % ple_parts == 0`, type-check `layer_types`/`ple_layer_ids`.

## B-09 — Medium — silent corruption — stq rate/window unchecked, wraps to wrong codebook row

`tools/convert/stq.py:136-150`

```python
mult, rot, mask0, mask1 = PAIR_ROWS[(n - PAIR_N_LO) // 2]
...
name = "spec1-w15" if window == 15 else "spec1-w16"
_, _, n_lo, rows, _ = table(name)
mult, mask = rows[(n - n_lo) // 2]
cw = np.ascontiguousarray(cw, dtype=np.uint32) & np.uint32((1 << window) - 1)
```

Impact: `pair_decode` never checks `n` against the documented even 24..64 range (`PAIR_N_LO/HI`, :28; `stq_pack.pair1_type_id` does check, but `stq.weight`/`tile_weights` callers don't all go through it). `n=22` indexes `PAIR_ROWS[-1]` — the last row — silently decoding with the wrong codebook; odd `n` truncates to the even row below; `n>64` raises IndexError. `spec1_decode` treats any `window != 15` as 16 (window=14 or 99 silently use the w16 table, then mask by the unchecked window), with the same negative-index wrap. This is the reference decoder other tools verify against, so a wrong-row decode can also make verification agree with a wrong pack. Fix: validate `n` even and in range and `window in (15, 16)` at entry, raising StqError.

## B-10 — Medium — silent corruption — router matching has no margin; bias_vl check skippable

`tools/convert/stq_pack.py:144-149`, `:163-179`

```python
perm = np.argmax(sim, axis=1).astype(np.int64)
if len(set(perm.tolist())) != n_exp:
    raise ValueError(f"L{layer:02d}: router match with {stq_trunk.name} is NOT a bijection!")
min_cos = float(np.min(sim[np.arange(n_exp), perm]))
if not (min_cos >= min_cos_tol):
```

Impact: expert identity is decided by argmax cosine plus a minimum-cosine floor, with no margin over the second-best match. Two identical or near-identical router rows (plausible for duplicated/pruned experts) can swap experts while staying a bijection above tolerance; the bias check is the only backstop, and it is skipped when the base has no bias, and the `bias_vl` half is skipped entirely if the STQ trunk lacks that tensor (:167) despite the docstring's "strict … bias verification" — with no warning. Swapped experts pack cleanly and route wrong at inference. Fix: require a margin between best and second-best cosine per row (or exact-row equality), and warn/fail when `bias_vl` exists in base but not in the trunk. **Unverified** with crafted rows. Exact test: base router with two identical rows and distinct biases absent; permuted trunk; check whether `match_router` returns the swapped perm.

## B-11 — Medium — unchecked offsets — parse_stq_layer aliasing/negative offsets; plan geometry unchecked

`tools/convert/stq_pack.py:235-266`, `:306-328`, `:345-349`, `:367`

```python
cnt = gi["shape"][0]
...
if (gi["data_offsets"][1] - gi["data_offsets"][0]) != cnt * gate_eb:
...
gate_off=gi["data_offsets"][0],
```
```python
use_hi_all = hybrid == "full-loop-coda" and l >= 24
```

Impact: byte *sizes* are checked but absolute offsets are not: negative offsets, offsets past EOF (only caught later as short reads in `read_expert_blob`, and a negative seek target raises OSError, not a clean refusal), and overlapping/aliased ranges are all accepted — gate and up pointing at the same bytes pack silently as identical matrices. Missing vec keys raise KeyError instead of the ValueError used elsewhere. In `plan_pack`, base geometry is trusted: `block_count<=0` or `expert_count=0` yields an empty plan/layout and `build_pack` writes a pack with no experts; `full-loop-coda` hardcodes layer 24 regardless of layer count, so a shallower model silently never uses the hi directory. Fix: validate `0 <= start < end <= file size` and pairwise non-overlap of the 9 slices per group; validate geometry positivity; derive or validate the coda split against `n_layers`.

## B-12 — Low — silent corruption — tiktoken_tokenizer missing regex / duplicate ids

`tools/convert/tiktoken_tokenizer.py:86-99`

```python
for i, a in (cfg.get("added_tokens_decoder") or {}).items():
    i = int(i)
    ...
    names[i] = a["content"]
...
split = cfg.get("pretokenize_regex")
...
{"type": "Split", "pattern": {"Regex": split}, ...}
```

Impact: a tokenizer_config without `pretokenize_regex` emits `"Regex": None` into the tokenizer fields instead of refusing — a corrupt tokenizer that fails (or worse, defaults) downstream. Duplicate ids after `int()` conversion (`"01"` vs `"1"`) overwrite silently; a special-token name colliding with a base-vocab token is not checked (only duplicates among specials are, :92); non-dict `cfg`/entries crash with AttributeError/TypeError rather than ConvertError. Fix: require a non-empty string regex, detect id collisions before assignment, check special names against the spelled base vocab.

## B-13 — Low — dtype/config arithmetic — zimage `_encode_array` and `build_zimage_config`

`tools/convert/zimage.py:157-164`, `:173-180`, `:87-89`, `:122-126`

```python
if arr.dtype == np.uint16:
    return np.ascontiguousarray(arr).tobytes(), "BF16"
u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
bf16 = ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16).astype(np.uint16)
```
```python
head_dim = dim // n_heads
...
vae_mult = [int(c // base_ch) for c in ch_mult] if ch_mult else [1, 2, 4, 4]
```

Impact: any uint16 array is assumed to be BF16 bits — an fp16 or integer tensor from a differently-saved checkpoint is silently reinterpreted; 1-D arrays are always stored F32 (integer vectors converted); float64 downcasts lossily; the BF16 rounding addition can wrap for inf/NaN/max-magnitude values. Config: `dim // n_heads` floors without a divisibility check, `n_heads=0` or a zero `block_out_channels` entry divides by zero, negative/zero patch size and `axes_dims` sum vs `head_dim` are unchecked, `vae_mult` floors. Layer indices in names are not validated numeric/in-range (`layers.999.…`, arbitrary strings embedded in pack tensor names; `int(parts[0])` at :125 can raise uncaught). Fix: check source dtype explicitly (accept BF16/F32/F16 by name from safetensors metadata, refuse others), validate config divisibility/positivity, validate index components.

## B-14 — Low — robustness/DoS — safetensors header readers trust length and offsets

`tools/convert/stq_pack.py:69-94`, `:97-107`; `tools/convert/verify_museglimmer_stq.py:248-275`

```python
hdr_len = struct.unpack("<Q", f.read(8))[0]
hdr = json.loads(f.read(hdr_len))
```
```python
s, e = info["data_offsets"]
with open(path, "rb") as f:
    f.seek(data_base + s)
    raw = f.read(e - s)
```

Impact: header length is read unchecked (a crafted file claims a huge header → huge read/alloc attempt; a short file raises struct.error/json errors, not the module's error type); header is not validated as a dict of tensor entries. `data_offsets` negative/reversed/past-EOF are not bounds-checked against file size — shape-vs-bytes mismatch is only caught incidentally by `reshape`, and a huge in-range-looking span is read whole into memory. `read_base_tensor_f32` checks `off + nbytes > sec_sz` but negative `off`/`nbytes` pass and seek before the section. The museglimmer reader additionally discards the headers it pre-reads (`self._header(p)` result unused, :245-246 — perf only) and lets duplicate tensors across shards overwrite. Fix: bound header length by file size, validate entry structure, and check `0 <= s <= e <= file_size` plus exact shape byte count before reading.

## B-15 — Low — verifier gaps — copied-section trust, extra tensors, overlap, misc

`tools/convert/verify_pack.py:93-95`, `:225-255`, `:68`, `:283`, `:27-30`; `tools/convert/verify_museglimmer_stq.py:339-369`, `:385-389`, `:72-108`

```python
copied = frozenset(meta.get("sections_from", {}).get("copied", ()))
```
```python
if require_full:
    expected = {f"blk.{l}.{p}.weight" for l in range(N_LAYERS) for p in PROJECTIONS}
    missing = sorted(expected - set(layout["tensors"]))
```

Impact: verify_pack takes the list of sections whose tensor bytes may be skipped from the pack's own meta (`sections_from.copied`) — the pack under verification declares what not to check (**unverified** how far `SourceModel` constrains this; it is out of scope in batch 2a). Its `workers` parameter is unused (hardcoded 8/12 thread pools), vocab-size is only checked for the `hy_v4_flash.vocab_size` key, missing meta keys crash with KeyError instead of FAIL, and `import arch as A` is duplicated (:27, :30). verify_museglimmer_stq: `_check_base_unchanged` only iterates base tensors (extra tensors in the new pack unchecked) and its `.weight`/`.scale` suffix stripping can skip unrelated tensors; `verify(require_full=True)` refuses missing tensors but allows extra STQ tensors beyond the expected 52×5; `parse_dense_layout` accepts negative rows/K in multiples of 128 through byte accounting (caught only later at slice read) and never checks blob ranges for overlap/aliasing between tensors; `_hf_names_for_pack` `int()` ValueError and other non-VerifyError exceptions escape `main` as tracebacks. Fix: bound the copied list to sections the caller names, check extras/overlaps, wrap parse errors as verifier failures.

## B-16 — Low — codebook integrity — stq table digest not self-verified; coercions

`tools/convert/stq.py:113-124`, `:127-133`, `:158-164`, `:196-204`, `:207-228`

```python
def table(name: str):
    """(codebook, window, first n, rows, digest) of a shipped table."""
    try:
        return TABLES[name]
```

Impact: `table()` returns the stored digest without checking `digest_of(...)` against the rows, so an edited/corrupted table constant ships under the pinned digest packs name (no `test_stq.py` in scope; `test_stq_pack.py` covers weight finiteness and pack round-trip, not digest-vs-rows). `digest_of` formats constants wider than 32 bits without masking, so its output depends on caller hygiene. `half_sum_scaled`/`pair_major_to_pack` coerce dtypes via `ascontiguousarray` (float inputs truncate silently); `tile_codewords` checks only last-dim == n (odd n breaks the `<u4` view; n<=0 paths unguarded); `weight` checks suh/svh shape but not dtype (float64 vectors silently accepted, integer vectors scaled as-is); `step_ends` accepts negative n. Fix: assert digest matches rows at import or first use; validate dtype/shape strictly in decode entry points.

## B-17 — Low — resource exhaustion — config-driven CPU/memory

`tools/convert/qwen4moe_spec.py:50-62`, `:264-279`, `:338-350`, `:418-423`; `tools/convert/tiktoken_tokenizer.py:50`, `:68-75`; `tools/convert/zimage.py:224-245`

Impact: `_is_prime`/`_nth_prime_after` trial-divide up to `ngram_vocab_size_base` from config — a huge base is a CPU DoS, repeated per head per table with no caching; `ple_rows` uses float division (`math.ceil(sum/d)*d`) losing precision for huge sums; `tensors()`/`moe_tensors()` materialise experts×layers dict entries from config counts (giant allocation from a small config). `read_ranks` reads the whole tiktoken.model into memory and `merges` is quadratic in entry length (every split of every entry, with spelled strings built per split) — adversarial long tokens blow up time/memory. `convert_zimage` holds every tensor's encoded bytes in a `parts` list — whole-model RAM on top of the safetensors mappings. These are local-converter inputs, so severity is low; fix with sanity caps on config magnitudes, prime caching/sieve, and streaming writes where cheap.

## B-18 — Low — test-quality gaps

- `test_checkpoint_qwen4moe.py`: fixture built from `spec.tensors()`/`spec.meta()` — a tensor dropped by qwen4moe_spec also drops from the fixture, so completeness tests cannot catch it. Mutates the global FIXTURE dict (restored via addCleanup).
- `test_convert_deepseek41.py`: `unittest.main()` mid-file, before `FromBaseTest`/`DefaultNameTest`/`DenseTypeValidationTest` — running the file directly exits before those classes exist; discovery import is unaffected. `FromBaseTest(DeepSeek41Test)` reruns all parent tests.
- `test_dmtp_attach.py`: `read_header` mocked; source file is 1000 zero bytes while the record claims 717,714,432 tensor bytes and offsets beyond the section are asserted — truncation-vs-header validation is bypassed, not covered.
- `test_checkpoint_qwen35.py`: local `e4m3()` reference returns 480.0 for NaN code 0x7F; generated codes exclude it, but the reference is wrong for NaN codes.
- `test_checkpoint_ernie55.py`: `test_missing_required_config_keys_fail_loudly` sequences Experts/Plan/model_kv calls in one assertRaises — only the first raising call per key actually runs.
- `test_dspark_graft.py`: fixture built from the tool's own `G.wanted()` map (partially circular). `test_format_and_perf.py` references are verbatim pre-optimisation code — parity proof, not independent correctness.
- Skips that silently reduce coverage: regex-package (`needs_regex`), CUDA (`test_checkpoint_qwen4moe.py:401`), env-gated real checkpoints (`BASALT_QWEN4_GGUF_DIR`, `BASALT_QWEN4_DIR`).

Positive coverage worth keeping: `test_exl3_checkpoint.py` (extent/non-finite/vocabulary/config refusals), `test_mtp_fetch.py` (range/hash/revision behaviour behind the SECURITY-REVIEW.md note), `test_exl3.py`/`test_hc8.py` independent references, `test_pack_vision.py` chunk-boundary/truncation, flipped-byte verify tests in the hy4flash convert tests.

## Coverage footer

Reviewed 848/848 functions in scope, 38/38 files (7 production, 31 test), 14,133 file lines. Unread: none. Static only; unverified items: B-01 (both aliases in one checkpoint), B-05 (end-to-end), B-07 (v8 layout intent), B-10 (crafted router rows), B-15 (SourceModel constraint on copied sections) — each with its exact test above.

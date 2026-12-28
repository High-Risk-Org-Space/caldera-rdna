# Batch 2a — tools/convert first half: findings

Scope: 38 files, `tools/convert/arch/__init__.py` … `tools/convert/qwen4_expert_stats.py`, 611 functions (see convert-a.md). Static only. Severity assumes the documented threat model: operator converts a checkpoint/GGUF they may not fully trust into a pack; the converter runs with the operator's privileges. `SECURITY-REVIEW.md` findings are not repeated; cross-references noted.

## F-01 High — path traversal / arbitrary file deletion via `weight_map` shard names
Category: path traversal, destructive write. Files: checkpoint_deepseek41.py:205,211,237; checkpoint_glm5next.py:43,123; flux.py:125; kokoro.py:86; qwen3_tts.py:91; llama_qwen3.py:113-114; qwen3_moe.py:111-112; qwen4_expert_stats.py:81.
Quoted:
```python
self.where = json.loads((self.dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
p = self.dir / f
(self.dir / f).unlink(missing_ok=True)   # Shards.release, with --stream-shards
shards = sorted({d / fname for fname in weight_map.values()})   # flux.py:125
```
Impact: shard names come from the checkpoint's own index.json and are joined without containment or basename check. A crafted checkpoint with `"../../something"` reads safetensors data outside the checkpoint dir in all listed loaders; in checkpoint_deepseek41 with `--stream-shards`, `release()` then deletes that path. Absolute paths also win the join.
Fix: reject any shard name that is not a plain filename (or resolve and require parent == checkpoint dir) in one shared helper; apply before read and before unlink.
Unverified test: index.json mapping one tensor to `../victim.safetensors`, run deepseek41 build with --stream-shards in a sandbox dir, check victim survives / is refused.

## F-02 Medium — MTP manifest / undo state path traversal and index injection
Category: path traversal, format injection. Files: model_sections.py:573,607,591; dspark_ernie55_attach.py:536; mtp_fetch.py:224-226.
Quoted:
```python
raw16 = np.fromfile(self.src / t["file"], dtype="<u2")
gu_path, dn_path = str(self.src / gu_t["file"]), str(self.src / dn_t["file"])
self.dense_lines.append(f"{short} {kind} {rows} {cols} {off} {len(raw)}")
os.remove(os.path.join(actual_undo, fn))
```
Impact: `mtp-manifest.json` `file`/`name` fields are trusted: `../` reads arbitrary files as BF16 tensors into the pack, and a name containing spaces/newlines corrupts `mtp/dense.index` rows (engine parser then misreads offsets). Undo-dir filenames are removed without containment check.
Fix: basename/containment-check manifest files; validate tensor names against `^[A-Za-z0-9_.-]+$` before writing index lines; same for undo entries.
Unverified test: manifest with `file: ../../etc/hostname`-style path and a name with a newline; conversion should refuse both.

## F-03 Medium — safetensors header validation does not tie shape/dtype to byte extent (most loaders)
Category: untrusted parsing, silent corruption. Files: model_sections.py:805-826; flux.py:210-214 (same pattern kokoro.py, qwen3_tts.py); checkpoint_glm5next.py:39-55; checkpoint.py:80-88.
Quoted:
```python
a, b = v["data_offsets"]
if not 0 <= a <= b:
    raise ConvertError(f"{path}: {k} has bad data offsets {a}..{b}")
end = max(end, b)
...
off0, off1 = info["data_offsets"]
if off1 < off0:
    raise FluxConvertError(f"{shard}: invalid offsets for {tname}")
size = off1 - off0
```
Impact: shared `read_safetensors_header` checks only `0<=a<=b` and total file length — not that `b-a == prod(shape)*dtype_size`, not negative/zero dims, not overlap between tensors, not dtype known, not bool/float offsets. flux/kokoro/qwen3_tts don't even check `off0>=0` (negative offset seeks from EOF-ish / streams wrong bytes). Callers then `np.fromfile(count=prod(shape))` or memmap with shape, so a lying header yields truncated reads, reshape crashes, or silently aliased/overlapping tensor data in the pack. Contrast exl3_checkpoint.py `_check_extents` (63-72), which does this correctly.
Fix: centralise validation in `read_safetensors_header`: known dtype, non-negative int shape, exact extent, non-overlap; make flux/kokoro/tts/glm use it.
Unverified test: header with shape [1000,1000] BF16 but 4-byte extent, and two tensors sharing one extent; expect refusal, currently pack/crash.

## F-04 Medium — mtp_fetch: remote index controls local filenames and URLs
Category: path traversal (network). File: mtp_fetch.py:172-181,233,247.
Quoted:
```python
mtp = {k: v for k, v in index.items() if k.startswith("mtp.")}
...
path = os.path.join(tdir, r["name"] + ".bin")
f.write(get(REPO + r["shard"], pos, end))
```
Impact: tensor names and shard names come from the remote `model.safetensors.index.json`. A name like `mtp/../../x` writes downloaded bytes outside `tensors/`; a shard like `../../` changes the fetched URL path. Hash check (when pinned) limits content but not destination. Also dtype/shape vs `bytes=b-a` never validated, and `a>b` gives negative sizes.
Fix: allowlist tensor names (`mtp.` + safe chars, no `/`), basename shard names, validate `bytes == prod(shape)*DTYPE_BYTES[dtype]` (the table exists but is unused).
Unverified test: serve a fake index with name `mtp/../escape` from a local mirror via HF_ENDPOINT; check nothing is written outside --out.

## F-05 Medium — mtp_fetch silently drops hash verification when pinned revision 404s (refines SECURITY-REVIEW.md)
Category: network fetch, integrity downgrade. File: mtp_fetch.py:147-161,234,253.
Quoted:
```python
if e.code == 404 and "/resolve/main/" not in REPO:
    print("the checkpoint's pinned revision %s is gone: reading its current files (main)" % REVISION, file=sys.stderr)
    REPO = REPO.replace("/resolve/%s/" % REVISION, "/resolve/main/")
...
want = SHA256.get(r["name"]) if pinned() else None
```
Impact: SECURITY-REVIEW.md credits a "SHA-256-verified model-file fetch". In fact a 404 on the pinned commit (or `--revision`, or an `HF_ENDPOINT` mirror serving 404) switches to `main` and `want=None`, so tensors are accepted with no hash check at all — only a stderr line. `HF_ENDPOINT` may also be plain `http://`.
Fix: fail closed on pinned 404 unless an explicit `--allow-unpinned` is given; require https endpoint unless localhost.
Unverified test: point HF_ENDPOINT at a stub returning 404 for the pinned index and 200/206 for main; fetch should refuse, currently succeeds unverified.

## F-06 Medium — mtp_fetch reads unbounded response bodies into memory
Category: DoS. File: mtp_fetch.py:104-115,164-168.
Quoted:
```python
with urllib.request.urlopen(req, timeout=120) as r:
    if start is not None:
        check_range(r.status, r.headers.get("Content-Range"), start, end)
    data = r.read()
if start is not None and len(data) != end - start + 1:
```
Impact: length is checked only after `r.read()` buffers the whole body; a mirror/proxy can send gigabytes despite a correct 206 header. Non-range reads (index) and `shard_header`'s header length `n` (remote-controlled, `get(url, 8, 8+n-1)`) are likewise unbounded. `n=0` makes end<start.
Fix: `r.read(expected+1)` with expected from range/Content-Length; cap header length (e.g. 64 MiB, as dfly_attach does) and index size.
Unverified test: stub server sending 206 with correct Content-Range but a 4 GiB body; client should abort early, currently buffers.

## F-07 Low — mtp_fetch verify: mtime/size stamp cache and false-pass exits
Category: integrity check bypass. File: mtp_fetch.py:266-295.
Quoted:
```python
if not pinned() or not os.path.isdir(tdir):
    return []
...
key = [st.st_size, st.st_mtime_ns, want]
if stamps.get(name) != key and sha256_of(path) != want:
```
Impact: replacing a tensor file with same-size content and restoring `mtime_ns` passes verify without hashing. Verify also returns success (exit 0) when unpinned or the tensors dir is missing, so automation can read "verified" when nothing was checked.
Fix: hash unconditionally (or key the stamp on inode+ctime and document it); return a distinct "nothing checked" exit.
Unverified test: corrupt one byte, restore size+mtime_ns, run verify; expect exit 3.

## F-08 Medium — fp4q_cuda: unchecked dimensions reach ctypes/CUDA; kernel-side overflow and freed-pointer reuse
Category: memory safety. Files: fp4q_cuda.py:33-42; fp4q_cuda.cu:92-103.
Quoted:
```python
u16 = np.ascontiguousarray(u16, dtype="<u2")
codes = np.empty((rows, cols // 2), np.uint8)
if lib.fp4q_rows(u16.ctypes.data, rows, cols, float(gs), codes.ctypes.data, scales.ctypes.data) != 0:
```
```c
const int64_t n = rows * cols, groups = n / 16;
if (cols % 16 || n <= 0) return 2;
if (n > cap) {
    cudaFree(d_w); cudaFree(d_codes); cudaFree(d_scales);
    if (cudaMalloc(&d_w, n * 2) || cudaMalloc(&d_codes, n / 2) || cudaMalloc(&d_scales, groups)) return 3;
    cap = n;
}
fp4q_kernel<<<(unsigned) ((groups + 127) / 128), 128>>>(d_w, groups, gs, d_codes, d_scales);
```
Impact: Python never checks `u16.size == rows*cols` (or cols%16, gs finite/positive), so a mismatched caller makes CUDA read/write past host buffers. In C++: `rows*cols` and `n*2` can overflow int64; grid size truncates to unsigned for huge groups; after a failed cudaMalloc, `cap` keeps its old value while pointers are freed, so the next smaller call reuses freed device memory. DLL is loaded from beside the script if present (planted-DLL risk in a writable checkout).
Fix: validate shapes/gs in Python; overflow-check in C++; null pointers and reset cap on alloc failure; check grid limit.
Unverified test: call rows_bf16 with u16 of 16 values but rows=1024, cols=1024 on a GPU host under compute-sanitizer.

## F-09 High — qwen4_expert_stats executes checkpoint-supplied code (trust_remote_code)
Category: code execution from untrusted checkpoint. File: qwen4_expert_stats.py:65,103-105.
Quoted:
```python
tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
llm = LLM(a.model, dtype="bfloat16", trust_remote_code=True, enforce_eager=True, ...)
```
Impact: SECURITY-REVIEW.md states no eval/exec/pickle in tools/; this is the equivalent: a checkpoint directory containing Python modelling/tokenizer code runs it with operator privileges, twice. Nothing in the file warns about it. Calibration parquet files are also parsed by pandas/pyarrow from --data.
Fix: drop trust_remote_code (fail with a clear message if the checkpoint needs it) or gate behind an explicit flag + warning.
Unverified test: checkpoint dir with a tokenizer_config pointing at a module that writes a marker file; run stats, check marker.

## F-10 Low — pack_vision GGUF metadata walker: recursion and unbounded prefix growth
Category: DoS. File: pack_vision.py:26-75.
Quoted:
```python
for _ in range(count):
    pos = _skip_value(buf, pos, etype)
...
size *= 4
```
Impact: nested arrays recurse per level (crafted mmproj -> RecursionError/stack exhaustion); `_read_header_prefix` quadruples the read with no cap, re-reading from 0 each time, so a header claiming huge KV counts forces reading the whole file into memory repeatedly. Vocab alignment is hardcoded 32, ignoring `general.alignment`.
Fix: iterative walker with depth cap; cap prefix at file size and grow incrementally; honour general.alignment.
Unverified test: GGUF with array-of-array nesting depth 100k; expect clean ValueError.

## F-11 Low — PleFp8: negative shard index silently dropped; scale not validated
Category: silent corruption. File: model_sections.py:877-896.
Quoted:
```python
i = int(k[len(stem) + len("shard_"):-len(".weight")])
...
missing = sorted(set(range(max(found) + 1)) - set(found))
self.shards = [found[i] for i in range(max(found) + 1)]
```
Impact: `shard_-1.weight` parses to i=-1, passes duplicate/shape checks, then is excluded from `self.shards` — rows silently missing from the n-gram table. A zero/negative/NaN PLE scale is only caught indirectly if a used code becomes non-finite; scale 0 yields an all-zero table. Stem is taken from the first file and never re-derived, so a second file with a different prefix is ignored.
Fix: require i>=0; validate scale finite and >0; derive/check stem per file.
Unverified test: checkpoint with only shard_-1 plus scale; expect refusal, currently rows=0 table.

## F-12 Low — convert_tensor records quantized->F32 as exact widening
Category: silent corruption (provenance). File: model_sections.py:246-251.
Quoted:
```python
# form == "F32"
if type_name not in ("F16", "BF16") and not compat_bf16:
    return f"{name} is {type_name}, but the engine reads F32; use --compat-bf16"
data = values.astype("<f4").tobytes()
rec.update(method="%s->f32 widening" % type_name.lower(), exact=True, max_abs_err=0.0)
```
Impact: with --compat-bf16 a quantized tensor dequantized to F32 is recorded in meta.conversions as exact with zero error, which is false and defeats the conversion audit trail other branches maintain carefully.
Fix: exact only for F16/BF16 sources; compute max_abs_err like the BF16 branch.
Unverified test: Q8_0 tensor with form F32 + compat; inspect meta.conversions record.

## F-13 Medium — llama_qwen3 / qwen3_moe / nemotron_h / flux-family: unmapped and duplicate tensors silently dropped or overwritten, no completeness check
Category: silent corruption. Files: llama_qwen3.py:231-273; qwen3_moe.py:220-272 (same shape); nemotron_h.py:113-125,145-172; flux.py:201-217; kokoro.py/qwen3_tts.py equivalents.
Quoted:
```python
gname = _hf_map_name(hf_name)
if gname is None:
    continue
...
parts.append(raw)
tens_meta[gname] = {...}
...
offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
for tname, off in zip(tens_meta, offs):
```
Impact: any tensor the name table doesn't know is dropped without a word (new architecture variants lose weights silently); two HF names mapping to one GGUF name both append parts but overwrite tens_meta, so `zip(tens_meta, offs)` then assigns wrong offsets to subsequent tensors. No check that required tensors (embed, norm, per-layer set, lm_head vs tied embeddings) exist, or shapes match config. nemotron_h additionally overwrites duplicate names in `_load_hf_tensors`, widens every F16 tensor to F32, records meta type as int id (inconsistent with other converters), and writes directly to out_path via Stream with no staging/atomic publish, so a failure mid-write destroys a --force target. Flux/kokoro/tts accept any tensor set at all.
Fix: collect unmapped names and refuse (allowlist known extras); refuse duplicate mapped names; completeness check against config; stage+publish like convert.py.
Unverified test: HF dir with an extra `model.layers.0.mlp.router.weight` and a duplicated mapping; expect refusal / correct offsets.

## F-14 Low — unknown GGUF architecture silently converted as qwen4exp
Category: silent corruption. Files: arch/__init__.py:88-91; convert.py:2198-2207; llama_qwen3.py:158.
Quoted:
```python
return REGISTRY.get(name) or REGISTRY["qwen4exp"]
arch = HF_ARCH_MAP.get(archs[0], "llama_qwen3")
```
Impact: a GGUF whose `general.architecture` is missing/typo'd/new is converted with Flash-Next form table, license and sampling defaults instead of being refused; SourceModel's metadata-prefix allowlist then also keys off the resolved arch. Pack meta will claim qwen4exp.
Fix: refuse unknown architectures unless an explicit --arch override is given; print the fallback loudly at minimum.
Unverified test: GGUF with architecture `llama` converted via convert.py; check meta.arch and whether operator was warned.

## F-15 Low — arch/checkpoint config parsing crashes or misreads on malformed kv/config instead of ConvertError
Category: robustness. Examples: arch/qwen4exp.py:49-81 (rows=0 -> `t.expected_bytes() % rows` ZeroDivision when halves sum to 0); arch/hy4flash.py:58-74 (`conf["text_config"]["rope_parameters"]` KeyError, non-dict config); arch/glm5next.py:71-74 (negative nextn); arch/deepseek41.py:171-178 (truncating `elements // vals`); hc8.py:85-129 (index rows trusted, duplicate names overwrite); inkling2_gguf.py:167-240 (kv types trusted); checkpoint_inkling2.py:93-101 (module-global trunk flag mutated, not thread/process-safe to reuse).
Impact: malformed inputs produce tracebacks or wrong packs rather than clean refusals; none is memory-unsafe in Python.
Fix: validate ints/shapes at hook entry, raise ConvertError with the key name.
Unverified test: qwen4exp GGUF with ssm/hyper_connection keys zeroed and a merged tensor present.

## F-16 Low — unbounded operator/config-driven allocations and waits
Category: DoS (self-inflicted / crafted config). Examples: checkpoint_gemma4.py:705-712 parse_layers (`0-999999999` expands a huge list); convert.py:1980,1930 (--workers/--expert-batch unvalidated, Pool(0)/negative/huge); checkpoint.py:274-317 expert_stats (npz entries decompressed before shape check — zip-bomb); checkpoint_deepseek41.py:212-215 (stream wait loop has no timeout); model_sections.py:79-89 expand_shards (total=99999 builds 100k paths; total=0 returns []).
Quoted:
```python
while not p.is_file():
    time.sleep(5)
```
Fix: bound ranges/workers/batch; check npz member sizes from zip headers before loading; optional stream timeout.
Unverified test: `--experts-mxfp8 0-100000000` memory/time.

## F-17 Low — quantizer kernels assume finite, block-multiple inputs; NaN/Inf silently become codes
Category: silent corruption. Files: model_sections.py q8_0:462-488, q2_0:415-459, iq4_nl:674-776, q6_k:920-1036; checkpoint.py nvfp4_rows:115-130, mxfp8_rows:150-154, mxfp8_matrix:157-170; checkpoint_qwen35.py fp4q_rows/e4m3_round/ue4m3_round; nvfp4_gptq_cuda.py; exl3.py tile helpers.
Impact: most callers check `np.isfinite` first (good), but the kernels themselves don't: NaN amax yields zero/NaN scales and arbitrary codes, and non-multiple lengths raise reshape errors or truncate (`x.size // 256` in q6_k drops a tail silently if size isn't a multiple — nb computed by floor, reshape(nb,16,16) then fails only if total mismatches... actually reshape raises; mxfp8_expert_bytes floors h/ff). Any future caller skipping the finite check corrupts silently. Arithmetic equivalence to ggml references was not re-derived in this static pass.
Fix: assert finite + exact block multiples at kernel entry (cheap relative to quantization), or document precondition in each docstring.
Unverified test: q8_0/q6_k/iq4_nl on arrays containing NaN/Inf and on length 100; check outputs/refusals.

## Positive notes (verified while reading)
- No shell-outs, eval/exec, or pickle in scope (grep); subprocess absent. SECURITY-REVIEW.md's subprocess note stands.
- Pack publishing is generally staged + atomic with --force respected (model_sections.stage_pack/publish_pack, uuid partial names, link-not-replace on POSIX); nemotron_h is the exception (F-13).
- dfly_attach.read_header and exl3_checkpoint._check_extents/_check_markers are the strongest parsers in scope; F-03 is fixable by reusing them.
- CheckpointDense/Plan classes refuse unknown tensors and check completeness — the pattern F-13 loaders lack.
- mtp_fetch range handling (206 + Content-Range) is correct as far as it goes; F-05/F-06 are about fallback and buffering, not range parsing.

## Coverage footer
Reviewed 611/611 in-scope functions, 38 files (`tools/convert/arch/__init__.py` … `tools/convert/qwen4_expert_stats.py`). Unread: none in scope. Not reviewed: batch 2b files, tools/ root callees (gguf_reader/model_file/ggufq/tokenizer), engine-side pack parser. All findings static; each carries an unverified test.

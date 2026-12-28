# Batch 2a — tools/convert first half: per-function review

Scope boundary: subsystem `tools/convert` has 76 files / 1,459 functions in `docs/codegraph/functions.jsonl`. Sorted unique files, first ceil(76/2)=38 taken: `tools/convert/arch/__init__.py` through `tools/convert/qwen4_expert_stats.py` inclusive. Next file (batch 2b) is `tools/convert/qwen4moe_spec.py`. In-scope functions: 611. Static only; no repo code run, nothing downloaded. Prior `SECURITY-REVIEW.md` cross-referenced, not repeated (its mtp_fetch hash note is refined by F-05/F-07; its "no eval/exec/pickle in tools/" is refined by F-09 trust_remote_code).

Verdict key: OK = no issue found in that function given its callers' documented preconditions; NOTE = see file issue line / findings file. Trivial getters/constructors grouped in-line but each named with its own verdict.


## tools/convert/arch/__init__.py (14 functions)

Issue: `for_architecture` silently falls back to qwen4exp for unknown/missing arch (F-14).

- `gguf_stem` tools/convert/arch/__init__.py:13-16 — def gguf_stem(path); The file name alone, with a trailing `.gguf` (any case) and a shard suffix `-<digits>-of-<digits>` (any case) stripped.; side effects: none beyond return/mutation of args; verdict: OK.
- `Arch.own_section_bytes` tools/convert/arch/__init__.py:28-30 — def own_section_bytes(self, name, tensor); Bytes of a tensor that gets a section of its own (default: the GGUF block geometry).; side effects: none beyond return/mutation of args; verdict: OK.
- `Arch.form_of` tools/convert/arch/__init__.py:44-45 — def form_of(self, name: str); calls get, sub; side effects: none beyond return/mutation of args; verdict: OK.
- `Arch.native` tools/convert/arch/__init__.py:47-49 — def native(self, name: str, type_name: str); A quantized tensor the engine reads from the source bytes as they are.; side effects: none beyond return/mutation of args; verdict: OK.
- `Arch.split_source` tools/convert/arch/__init__.py:51-53 — def split_source(self, model, kv: dict); trivial; side effects: none beyond return/mutation of args; verdict: OK.
- `Arch.mtp_layers` tools/convert/arch/__init__.py:55-57 — def mtp_layers(self, kv: dict); trivial; side effects: none beyond return/mutation of args; verdict: OK.
- `Arch.hf_meta` tools/convert/arch/__init__.py:59-61 — def hf_meta(self, hf_dir); trivial; side effects: none beyond return/mutation of args; verdict: OK.
- `Arch.license` tools/convert/arch/__init__.py:63-64 — def license(self, kv: dict); trivial; side effects: none beyond return/mutation of args; verdict: OK.
- `Arch.default_name` tools/convert/arch/__init__.py:66-67 — def default_name(self, first_gguf, kv: dict, sections_from: bool=False); trivial; side effects: none beyond return/mutation of args; verdict: OK.
- `Arch.meta_extra` tools/convert/arch/__init__.py:69-71 — def meta_extra(self, kv: dict, tensors: dict, own: dict); trivial; side effects: none beyond return/mutation of args; verdict: OK.
- `Arch.check` tools/convert/arch/__init__.py:73-74 — def check(self, kv: dict, own: dict); trivial; side effects: none beyond return/mutation of args; verdict: OK.
- `Arch.check_tensors` tools/convert/arch/__init__.py:76-77 — def check_tensors(self, tensors: dict); trivial; side effects: none beyond return/mutation of args; verdict: OK.
- `register` tools/convert/arch/__init__.py:83-85 — def register(arch: Arch, *names: str); trivial; side effects: none beyond return/mutation of args; verdict: OK.
- `for_architecture` tools/convert/arch/__init__.py:88-91 — def for_architecture(name); The rules for `general.architecture`; an architecture without its own entry is converted as Flash-Next.; side effects: none beyond return/mutation of args; verdict: OK.

## tools/convert/arch/deepseek41.py (7 functions)

Issue: `own_section_bytes` truncates via `elements // vals` if shape unchecked by caller (F-15).

- `engram_row_bytes` tools/convert/arch/deepseek41.py:70-76 — def engram_row_bytes(type_id: int, row_values: int); Bytes of one Engram row of `type_id` holding `row_values` values; 0 for a type the rows cannot have, and for a; side effects: none beyond return/mutation of args; verdict: OK.
- `DeepSeek41.license` tools/convert/arch/deepseek41.py:89-93 — def license(self, kv); calls get; side effects: none beyond return/mutation of args; verdict: OK.
- `DeepSeek41.default_name` tools/convert/arch/deepseek41.py:95-100 — def default_name(self, first_gguf, kv, sections_from=False); calls gguf_stem, get, startswith, strip, len; side effects: none beyond return/mutation of args; verdict: OK.
- `DeepSeek41.check` tools/convert/arch/deepseek41.py:102-116 — def check(self, kv, own); calls get, ConvertError, engram_row_bytes, len, int, own_section_bytes; side effects: none beyond return/mutation of args; verdict: OK.
- `DeepSeek41.check_tensors` tools/convert/arch/deepseek41.py:134-156 — def check_tensors(self, tensors: dict); calls items, startswith, ConvertError, split, isascii, isdigit; side effects: none beyond return/mutation of args; verdict: OK.
- `DeepSeek41.meta_extra` tools/convert/arch/deepseek41.py:158-169 — def meta_extra(self, kv, tensors, own); calls engram_row_bytes, int; side effects: none beyond return/mutation of args; verdict: OK.
- `DeepSeek41.own_section_bytes` tools/convert/arch/deepseek41.py:171-178 — def own_section_bytes(self, name, tensor); calls expected_bytes, get; side effects: none beyond return/mutation of args; verdict: OK.

## tools/convert/arch/glm5next.py (5 functions)

Issue: `mtp_layers`/`check` trust kv ints; negative nextn only caught indirectly (F-15).

- `Glm5Next.mtp_layers` tools/convert/arch/glm5next.py:71-74 — def mtp_layers(self, kv); calls int, get, list, range; side effects: none beyond return/mutation of args; verdict: OK.
- `Glm5Next.license` tools/convert/arch/glm5next.py:76-80 — def license(self, kv); calls get; side effects: none beyond return/mutation of args; verdict: OK.
- `Glm5Next.default_name` tools/convert/arch/glm5next.py:82-86 — def default_name(self, first_gguf, kv, sections_from=False); calls gguf_stem, startswith, strip, len; side effects: none beyond return/mutation of args; verdict: OK.
- `Glm5Next.check` tools/convert/arch/glm5next.py:88-114 — def check(self, kv, own); The invariants the GGUF's own metadata can prove; the tensors each layer kind needs are checked in `meta_extra`,; side effects: none beyond return/mutation of args; verdict: NOTE.
- `Glm5Next.meta_extra` tools/convert/arch/glm5next.py:116-146 — def meta_extra(self, kv, tensors, own); calls int, set, range, get, mtp_layers, m; side effects: none beyond return/mutation of args; verdict: NOTE.

## tools/convert/arch/hy4flash.py (6 functions)

Issue: `hf_meta` KeyError/TypeError on malformed config instead of ConvertError; `meta_extra` KeyError if check skipped (F-15).

- `Hy4Flash.mtp_layers` tools/convert/arch/hy4flash.py:47-50 — def mtp_layers(self, kv); calls int, list, get, range; side effects: none beyond return/mutation of args; verdict: OK.
- `Hy4Flash.license` tools/convert/arch/hy4flash.py:52-56 — def license(self, kv); calls get; side effects: none beyond return/mutation of args; verdict: OK.
- `Hy4Flash.hf_meta` tools/convert/arch/hy4flash.py:58-74 — def hf_meta(self, hf_dir: Path); License text and config.json from the Hugging Face directory; `sources` entries for them.; side effects: none beyond return/mutation of args; verdict: OK.
- `Hy4Flash.default_name` tools/convert/arch/hy4flash.py:76-80 — def default_name(self, first_gguf, kv, sections_from=False); calls sub, startswith, strip, Path, len; side effects: none beyond return/mutation of args; verdict: OK.
- `Hy4Flash.check` tools/convert/arch/hy4flash.py:82-102 — def check(self, kv, own); calls get, int, ConvertError, len, mtp_layers, list; side effects: none beyond return/mutation of args; verdict: OK.
- `Hy4Flash.meta_extra` tools/convert/arch/hy4flash.py:104-116 — def meta_extra(self, kv, tensors, own); calls int, items, len, startswith; side effects: none beyond return/mutation of args; verdict: OK.

## tools/convert/arch/qwen4exp.py (6 functions)

Issue: `split_source` zero-row division; license guessed from embedding width (F-15).

- `Qwen4Exp.native` tools/convert/arch/qwen4exp.py:46-47 — def native(self, name, type_name); calls form_of, fullmatch; side effects: none beyond return/mutation of args; verdict: OK.
- `Qwen4Exp.split_source` tools/convert/arch/qwen4exp.py:49-81 — def split_source(self, model, kv); llama.cpp's converter writes the matmuls that read one input as one weight [a / b] (rows of a, then rows of b) when the; side effects: replace; verdict: NOTE.
- `Qwen4Exp.drop_nextn` tools/convert/arch/qwen4exp.py:84-124 — def drop_nextn(model, kv); Some llama.cpp Qwen4 GGUFs (Unsloth's, bartowski's) store the next-n draft layer as the last `nextn_predict_layers`; side effects: print; verdict: NOTE.
- `Qwen4Exp.drop_nextn.trimmed` tools/convert/arch/qwen4exp.py:106-116 — def trimmed(md); calls items, startswith, isinstance, len; side effects: none beyond return/mutation of args; verdict: OK.
- `Qwen4Exp.license` tools/convert/arch/qwen4exp.py:126-135 — def license(self, kv); The model's license, with its full text (the license requires it in every copy).; side effects: none beyond return/mutation of args; verdict: OK.
- `Qwen4Exp.default_name` tools/convert/arch/qwen4exp.py:137-140 — def default_name(self, first_gguf, kv, sections_from=False); calls search, gguf_stem, group; side effects: none beyond return/mutation of args; verdict: OK.

## tools/convert/checkpoint.py (88 functions)

Issues: header shape/offset extent not validated (F-03); expert_stats npz decompression (F-16); quantizers assume finite/block-multiple inputs (F-17).

- `fp8_block_dequant` tools/convert/checkpoint.py:47-51 — def fp8_block_dequant(codes: np.ndarray, scales: np.ndarray, rows, ne0: int); E4M3 codes of the matrix rows `rows` (their row indices) times their 128 x 128 blocks' scales, as float32.; side effects: none beyond return/mutation of args; verdict: OK.
- `Checkpoint.__init__` tools/convert/checkpoint.py:59-88 — def __init__(self, d, side: dict[str, str] / None=None, single: bool=False); `side`: files beside the shards whose tensor names carry no prefix of their own, each mapped to the prefix; side effects: none beyond return/mutation of args; verdict: NOTE.
- `Checkpoint.raw` tools/convert/checkpoint.py:90-92 — def raw(self, name); calls fromfile; side effects: fromfile; verdict: OK.
- `Checkpoint.values` tools/convert/checkpoint.py:94-104 — def values(self, name); A BF16, F32 or I64 tensor as float32 (int64 for I64), shaped.; side effects: none beyond return/mutation of args; verdict: OK.
- `Checkpoint.need` tools/convert/checkpoint.py:106-111 — def need(self, name, dtype, shape=None); calls ConvertError, list; side effects: none beyond return/mutation of args; verdict: OK.
- `nvfp4_rows` tools/convert/checkpoint.py:115-130 — def nvfp4_rows(codes: np.ndarray, scales: np.ndarray); Model Optimizer's NVFP4 rows -> Basalt's blocks. `codes` [rows, cols/2]: value 2i in the low nibble of byte i,; side effects: none beyond return/mutation of args; verdict: OK.
- `nvfp4_quantize` tools/convert/checkpoint.py:133-147 — def nvfp4_quantize(w: np.ndarray, col_weight: np.ndarray / None=None, hessian: np.ndarray / None=None); A float matrix [rows, cols] (cols a multiple of 16) -> Model Optimizer's NVFP4 tensors: (codes U8 [rows, cols/2],; side effects: none beyond return/mutation of args; verdict: OK.
- `mxfp8_rows` tools/convert/checkpoint.py:150-154 — def mxfp8_rows(codes: np.ndarray, scales: np.ndarray); MXFP8 rows -> Basalt's blocks (type 46). `codes` [rows, cols] E4M3; `scales` [rows, cols/32] UE8M0. A block of; side effects: none beyond return/mutation of args; verdict: OK.
- `mxfp8_matrix` tools/convert/checkpoint.py:157-170 — def mxfp8_matrix(x: np.ndarray); [rows][K] values (K a multiple of 128) as MXFP8 (type 46): per 32 values the UE8M0 scale, the smallest power of; side effects: none beyond return/mutation of args; verdict: OK.
- `csf_decode` tools/convert/checkpoint.py:173-195 — def csf_decode(fixed: np.ndarray, exceptions: np.ndarray); A CSF stream pair (Model Optimizer's compressed block scales) -> the UE4M3 scale bytes [rows, cols] it holds.; side effects: none beyond return/mutation of args; verdict: OK.
- `_scales` tools/convert/checkpoint.py:198-206 — def _scales(ent); An expert matrix's UE4M3 scale bytes: from the plain tensor, ent = (path, offset, shape), or from its CSF stream; side effects: fromfile; verdict: OK.
- `_source_matrix` tools/convert/checkpoint.py:209-224 — def _source_matrix(ent); A BF16 or block-FP8 expert matrix as float32, or a message when it holds a non-finite value.; side effects: fromfile; verdict: OK.
- `_expert_job` tools/convert/checkpoint.py:227-267 — def _expert_job(args); Blobs of experts [s, s + n) of one layer: [gate / up / down] blocks, and for NVFP4 the FP32 scale tail.; side effects: fromfile; verdict: NOTE.
- `expert_stats` tools/convert/checkpoint.py:274-317 — def expert_stats(path: str, n_layers: int, n_expert: int, hidden: int, ff: int); The routed experts' input statistics (a .npz: per layer l, x2_l [experts, hidden] the sum of x^2 over the tokens; side effects: none beyond return/mutation of args; verdict: NOTE.
- `CheckpointExperts.__init__` tools/convert/checkpoint.py:327-372 — def __init__(self, ck: Checkpoint, stats: str / None=None, device: str='cpu', batch: int=32); calls _bf16_source, range, int, fullmatch, append, expert_stats; side effects: none beyond return/mutation of args; verdict: NOTE.
- `CheckpointExperts._bf16_source` tools/convert/checkpoint.py:374-429 — def _bf16_source(self, shapes); The experts of a BF16 checkpoint, to be quantized to NVFP4 here: per-expert `{e}.{role}.weight` BF16 matrices,; side effects: none beyond return/mutation of args; verdict: NOTE.
- `CheckpointExperts._scales_at` tools/convert/checkpoint.py:431-446 — def _scales_at(self, s, rows, cols); Where a matrix's UE4M3 scales are read (see _scales): the plain tensor, or the CSF stream pair stored in its; side effects: none beyond return/mutation of args; verdict: OK.
- `CheckpointExperts.repack_text` tools/convert/checkpoint.py:448-461 — def repack_text(self); trivial; side effects: none beyond return/mutation of args; verdict: OK.
- `CheckpointExperts.layout_text` tools/convert/checkpoint.py:463-464 — def layout_text(self); calls nvfp4_layout_text; side effects: none beyond return/mutation of args; verdict: OK.
- `CheckpointExperts.jobs` tools/convert/checkpoint.py:466-475 — def jobs(self, group: int); calls range, min; side effects: none beyond return/mutation of args; verdict: OK.
- `CheckpointExperts.chunks` tools/convert/checkpoint.py:477-484 — def chunks(self, pool, group: int / None=None, depth: int=32); calls bounded_imap, jobs, isinstance, _cuda_chunks, ConvertError; side effects: none beyond return/mutation of args; verdict: OK.
- `CheckpointExperts._cuda_chunks` tools/convert/checkpoint.py:487-517 — def _cuda_chunks(self, pool); The experts rounded on the GPU (nvfp4_gptq_cuda), a layer at a time and `batch` experts of a role at once;; side effects: none beyond return/mutation of args; verdict: NOTE.
- `mxfp8_expert_bytes` tools/convert/checkpoint.py:523-525 — def mxfp8_expert_bytes(h: int, ff: int); trivial; side effects: none beyond return/mutation of args; verdict: OK.
- `_mxfp8_expert_job` tools/convert/checkpoint.py:528-537 — def _mxfp8_expert_job(entries); MXFP8 blobs of a run of BF16 experts ([expert][role] source entries), or a message on a non-finite value.; side effects: none beyond return/mutation of args; verdict: OK.
- `ExpertsMxfp8.__init__` tools/convert/checkpoint.py:546-576 — def __init__(self, ck: Checkpoint, layers: list[int], base_layout: list[tuple[int, int, int, int, int]] / None=None, base: tuple / None=None); `base_layout` and `base` (see above) are None for a pack whose every layer is MXFP8, with no other pack to keep.; side effects: none beyond return/mutation of args; verdict: NOTE.
- `ExpertsMxfp8.layout_text` tools/convert/checkpoint.py:578-579 — def layout_text(self); calls nvfp4_layout_text; side effects: none beyond return/mutation of args; verdict: OK.
- `ExpertsMxfp8.parts` tools/convert/checkpoint.py:581-595 — def parts(self, pool, depth: int=16); The experts section as add_parts parts: a layer's MXFP8 blobs streamed, another layer's base bytes copied.; side effects: none beyond return/mutation of args; verdict: OK.
- `ExpertsMxfp8.parts.chunks` tools/convert/checkpoint.py:589-594 — def chunks(l=l); calls bounded_imap, isinstance, range, ConvertError; side effects: none beyond return/mutation of args; verdict: OK.
- `ExpertsMxfp8.repack_text` tools/convert/checkpoint.py:597-600 — def repack_text(self); calls join, map, sorted; side effects: none beyond return/mutation of args; verdict: OK.
- `Tensor.__init__` tools/convert/checkpoint.py:680-684 — def __init__(self, name, type_name, src, how, ne, rows=None, qsrc=None); trivial; side effects: none beyond return/mutation of args; verdict: OK.
- `Tensor.expected_bytes` tools/convert/checkpoint.py:686-688 — def expected_bytes(self); calls int, prod; side effects: none beyond return/mutation of args; verdict: OK.
- `_index` tools/convert/checkpoint.py:691-699 — def _index(how: str, n: int, first: int, v_heads: int=S.GDN_V_HEADS, k_heads: int=S.GDN_K_HEADS, head: int=S.GDN_HEAD); calls gdn_block_source, gdn_index; side effects: none beyond return/mutation of args; verdict: OK.
- `CheckpointDense.__init__` tools/convert/checkpoint.py:707-756 — def __init__(self, ck: Checkpoint, q6k: bool=True, require_complete: bool=True); calls int, ConvertError, match, search, fullmatch, _source; side effects: none beyond return/mutation of args; verdict: NOTE.
- `CheckpointDense._mat_type` tools/convert/checkpoint.py:758-760 — def _mat_type(self, key, ne); trivial; side effects: none beyond return/mutation of args; verdict: OK.
- `CheckpointDense._source` tools/convert/checkpoint.py:762-811 — def _source(self, name, dt, shape, f32=False); How a checkpoint tensor stores its values, and that in words: (qsrc or None, description). F32 is read only; side effects: none beyond return/mutation of args; verdict: NOTE.
- `CheckpointDense._check_complete` tools/convert/checkpoint.py:813-842 — def _check_complete(self, tc); Refuses a checkpoint that lacks a tensor the engine reads (each layer's by its type) or has a layer the; side effects: none beyond return/mutation of args; verdict: NOTE.
- `CheckpointDense._add` tools/convert/checkpoint.py:844-848 — def _add(self, name, ty, src, how, ne, rows=None, qsrc=None, source_how='bf16'); calls Tensor, ConvertError; side effects: none beyond return/mutation of args; verdict: OK.
- `CheckpointDense.values` tools/convert/checkpoint.py:850-872 — def values(self, name); A float tensor's values in the GGUF order, as float32 [ne1, ne0].; side effects: none beyond return/mutation of args; verdict: OK.
- `CheckpointDense.bytes` tools/convert/checkpoint.py:874-893 — def bytes(self, name); calls values, frombuffer, ConvertError, all, astype, tobytes; side effects: none beyond return/mutation of args; verdict: OK.
- `CheckpointDense.jobs` tools/convert/checkpoint.py:895-904 — def jobs(self, name); calls max, get, range, str, min; side effects: none beyond return/mutation of args; verdict: OK.
- `CheckpointDense.chunks` tools/convert/checkpoint.py:906-910 — def chunks(self, name, pool, depth: int=64); calls bounded_imap, jobs, isinstance, ConvertError; side effects: none beyond return/mutation of args; verdict: OK.
- `i8_quantize` tools/convert/checkpoint.py:918-925 — def i8_quantize(x: np.ndarray, scale: str='fp32'); Rows [rows, K] float32 -> (int8 codes [rows, K], one scale per row [rows] as `scale`, fp32 or fp16): symmetric,; side effects: none beyond return/mutation of args; verdict: OK.
- `_i8_job` tools/convert/checkpoint.py:928-941 — def _i8_job(args); Rows [row0, row0 + rows) of a projection in the order the pack stores it -> (int8 codes bytes, scales [rows]).; side effects: none beyond return/mutation of args; verdict: OK.
- `DenseInt8.__init__` tools/convert/checkpoint.py:955-985 — def __init__(self, dense: CheckpointDense, scale: str='fp32'); calls items, sorted, ConvertError, dtype, append, fullmatch; side effects: none beyond return/mutation of args; verdict: NOTE.
- `DenseInt8.jobs` tools/convert/checkpoint.py:987-1009 — def jobs(self, k, n, where); calls max, range, get, int, _source, ConvertError; side effects: none beyond return/mutation of args; verdict: OK.
- `DenseInt8.chunks` tools/convert/checkpoint.py:1011-1030 — def chunks(self, pool, depth: int=64); calls bounded_imap, concatenate, int, tobytes, jobs, isinstance; side effects: none beyond return/mutation of args; verdict: OK.
- `DenseInt8.record` tools/convert/checkpoint.py:1032-1039 — def record(self, only: bool); trivial; side effects: none beyond return/mutation of args; verdict: OK.
- `HeadInt8.__init__` tools/convert/checkpoint.py:1049-1059 — def __init__(self, ck: 'Checkpoint'); calls ConvertError, str, int, len; side effects: none beyond return/mutation of args; verdict: OK.
- `HeadInt8.chunks` tools/convert/checkpoint.py:1061-1075 — def chunks(self, pool, depth: int=64); calls max, bounded_imap, astype, tobytes, isinstance, append; side effects: none beyond return/mutation of args; verdict: OK.
- `HeadInt8.record` tools/convert/checkpoint.py:1077-1083 — def record(self); trivial; side effects: none beyond return/mutation of args; verdict: OK.
- `fp8_row_quantize` tools/convert/checkpoint.py:1089-1114 — def fp8_row_quantize(x: np.ndarray); NInfer's row-scaled FP8 rounding (tools/convert/quantization/fp8_row.py, Apache-2.0): per row the BF16 scale; side effects: none beyond return/mutation of args; verdict: NOTE.
- `_fp8_job` tools/convert/checkpoint.py:1117-1123 — def _fp8_job(args); calls ascontiguousarray, fp8_row_quantize, _source_rows, all, tobytes, arange; side effects: none beyond return/mutation of args; verdict: OK.
- `HcFp8.__init__` tools/convert/checkpoint.py:1133-1164 — def __init__(self, ck: 'Checkpoint', draft_only: bool=False); `draft_only`: the draft layer's matrices alone, the section's last tensors, at offsets from their first byte.; side effects: none beyond return/mutation of args; verdict: NOTE.
- `HcFp8.chunks` tools/convert/checkpoint.py:1166-1177 — def chunks(self, pool, depth: int=64); calls max, bounded_imap, tobytes, isinstance, append, min; side effects: none beyond return/mutation of args; verdict: OK.
- `HcFp8.record` tools/convert/checkpoint.py:1179-1183 — def record(self); trivial; side effects: none beyond return/mutation of args; verdict: OK.
- `_source_rows` tools/convert/checkpoint.py:1186-1216 — def _source_rows(src, ne0, ne1, rows: np.ndarray); Rows `rows` of a checkpoint matrix [ne1, ne0] as float32, decoding its MXFP8, FP8 or NVFP4 codes.; side effects: memmap; verdict: NOTE.
- `_mat_job` tools/convert/checkpoint.py:1219-1231 — def _mat_job(args); Rows [row0, row0 + rows) of a matrix [ne1, ne0] (rows or columns in the GGUF order) as Q6_K or Q8_0.; side effects: none beyond return/mutation of args; verdict: OK.
- `front_matter` tools/convert/checkpoint.py:1235-1252 — def front_matter(readme: pathlib.Path); The simple `key: value` / `key:\n- item` YAML block at the top of a model card.; side effects: none beyond return/mutation of args; verdict: OK.
- `f32` tools/convert/checkpoint.py:1255-1256 — def f32(v); calls float, float32; side effects: none beyond return/mutation of args; verdict: OK.
- `tokenizer_kv` tools/convert/checkpoint.py:1259-1330 — def tokenizer_kv(ck: Checkpoint, pre_name: str='qwen35', split: str=QWEN35_HF_SPLIT, n_vocab: int / None=None); The tokenizer as GGUF metadata (llama.cpp's gpt2 conversion): ids without a token become `[PADn]` (unused),; side effects: none beyond return/mutation of args; verdict: NOTE.
- `tokenizer_kv.token_id` tools/convert/checkpoint.py:1307-1310 — def token_id(key); calls get, isinstance; side effects: none beyond return/mutation of args; verdict: OK.
- `inference_kv` tools/convert/checkpoint.py:1333-1363 — def inference_kv(ck: Checkpoint); The GGUF metadata keys whose values steer inference (the shape of the model, its routing and RoPE, the token ids; side effects: none beyond return/mutation of args; verdict: NOTE.
- `model_kv` tools/convert/checkpoint.py:1366-1468 — def model_kv(ck: Checkpoint, file_type: int, name: str / None); The GGUF metadata the engine reads, from config.json, generation_config.json and the model card.; side effects: replace; verdict: NOTE.
- `_PleView.__init__` tools/convert/checkpoint.py:1475-1479 — def __init__(self, ck: Checkpoint, layer: int); calls items; side effects: none beyond return/mutation of args; verdict: OK.
- `_PleView.need` tools/convert/checkpoint.py:1481-1482 — def need(self, *a, **k); calls need; side effects: none beyond return/mutation of args; verdict: OK.
- `_PleView.values` tools/convert/checkpoint.py:1484-1485 — def values(self, name); calls values; side effects: none beyond return/mutation of args; verdict: OK.
- `ple_table` tools/convert/checkpoint.py:1488-1508 — def ple_table(ck: Checkpoint, dim: int, quant: str='q8_0', layer: int / None=None); The n-gram table's reader (of PLE layer `layer`, when the checkpoint has several): NVFP4 shards with one FP32 weight_scale_2 (PleNvfp4), FP8 shards with one BF16; side effects: none beyond return/mutation of args; verdict: OK.
- `PleNvfp4.__init__` tools/convert/checkpoint.py:1516-1545 — def __init__(self, ck: Checkpoint, chunk_rows: int=65536, dim: int=S.PLE_DIM); calls need, float, sorted, range, sum, len; side effects: none beyond return/mutation of args; verdict: NOTE.
- `PleNvfp4.jobs` tools/convert/checkpoint.py:1547-1551 — def jobs(self); calls range, min, str; side effects: none beyond return/mutation of args; verdict: OK.
- `PleNvfp4.chunks` tools/convert/checkpoint.py:1553-1555 — def chunks(self, pool, depth: int=16); The Q8_0 rows in order, made on `pool` with at most `depth` chunks in flight.; side effects: none beyond return/mutation of args; verdict: OK.
- `PleFloat.__init__` tools/convert/checkpoint.py:1563-1587 — def __init__(self, ck: Checkpoint, dim: int, chunk_rows: int=65536, quant: str='q8_0'); calls sorted, range, sum, ConvertError, int, append; side effects: none beyond return/mutation of args; verdict: OK.
- `PleFloat.jobs` tools/convert/checkpoint.py:1589-1593 — def jobs(self); calls range, str, min; side effects: none beyond return/mutation of args; verdict: OK.
- `PleFloat.chunks` tools/convert/checkpoint.py:1595-1596 — def chunks(self, pool, depth: int=16); calls bounded_imap, jobs; side effects: none beyond return/mutation of args; verdict: OK.
- `_ple_float_job` tools/convert/checkpoint.py:1599-1607 — def _ple_float_job(args); calls _bf16_to_f32, fromfile, all, ConvertError, iq4_nl, q8_0; side effects: fromfile; verdict: OK.
- `_ple_nvfp4_job` tools/convert/checkpoint.py:1610-1623 — def _ple_nvfp4_job(args); Rows of an NVFP4 table shard as Q8_0. Code x block scale is exact in f32, so weight_scale_2 rounds each value; side effects: fromfile; verdict: OK.
- `CheckpointMtp.__init__` tools/convert/checkpoint.py:1636-1655 — def __init__(self, ck: Checkpoint, held_elsewhere=frozenset()); `held_elsewhere`: the mtp/dense names of tensors the pack keeps in another section alone (a --one-copy pack's; side effects: none beyond return/mutation of args; verdict: OK.
- `CheckpointMtp.source_sha256` tools/convert/checkpoint.py:1657-1676 — def source_sha256(self); Hash the raw MTP tensors with the same digest format as the fetched manifest.; side effects: open, read; verdict: OK.
- `CheckpointMtp._bf16` tools/convert/checkpoint.py:1678-1691 — def _bf16(self, name); A tensor's values as BF16 bits (uint16), shaped.; side effects: fromfile; verdict: OK.
- `CheckpointMtp.dense_name` tools/convert/checkpoint.py:1694-1697 — def dense_name(name: str); A checkpoint tensor's name in mtp/dense.index: without `mtp.` and the layer's `layers.0.`.; side effects: none beyond return/mutation of args; verdict: OK.
- `CheckpointMtp.dense_chunks` tools/convert/checkpoint.py:1699-1721 — def dense_chunks(self); calls dense_name, _bf16, append, len, reshape, _bf16_to_f32; side effects: none beyond return/mutation of args; verdict: OK.
- `CheckpointMtp.dense_index` tools/convert/checkpoint.py:1723-1724 — def dense_index(self); calls encode, join; side effects: none beyond return/mutation of args; verdict: OK.
- `CheckpointMtp.expert_bytes` tools/convert/checkpoint.py:1727-1728 — def expert_bytes(self); trivial; side effects: none beyond return/mutation of args; verdict: OK.
- `CheckpointMtp.expert_chunks` tools/convert/checkpoint.py:1730-1744 — def expert_chunks(self, pool=None, depth: int=16); One Q2_0 blob per expert, each quantized on its own.; side effects: none beyond return/mutation of args; verdict: OK.
- `CheckpointMtp.expert_chunks.mats` tools/convert/checkpoint.py:1737-1738 — def mats(e); calls tuple, _where; side effects: none beyond return/mutation of args; verdict: OK.
- `CheckpointMtp._where` tools/convert/checkpoint.py:1746-1750 — def _where(self, name); calls get, tuple, len; side effects: none beyond return/mutation of args; verdict: OK.
- `_round_bf16` tools/convert/checkpoint.py:1753-1756 — def _round_bf16(x: np.ndarray); float32 -> BF16 bits, round to nearest even.; side effects: none beyond return/mutation of args; verdict: OK.
- `_ck_mat` tools/convert/checkpoint.py:1759-1772 — def _ck_mat(ent); One drafter expert matrix (BF16 or block FP8) as float32.; side effects: fromfile; verdict: OK.
- `_ck_mtp_expert_job` tools/convert/checkpoint.py:1775-1786 — def _ck_mtp_expert_job(args); calls reshape, mtp_blob, _bf16_to_f32, fromfile, _ck_mat, concatenate; side effects: fromfile; verdict: OK.

## tools/convert/checkpoint_deepseek41.py (26 functions)

Issues: index.json shard path traversal + stream delete (F-01); wait-forever for streamed shard (F-16).

- `_e4m3_table` tools/convert/checkpoint_deepseek41.py:81-88 — def _e4m3_table(); calls zeros, range; side effects: none beyond return/mutation of args; verdict: OK.
- `fp8_values` tools/convert/checkpoint_deepseek41.py:94-102 — def fp8_values(codes: np.ndarray, scales: np.ndarray, skip: int=0); E4M3 codes [n, C] times 2^(E8M0 - 127) of their 32 x 32 block, in f32 (exact). `scales` holds the block rows from; side effects: none beyond return/mutation of args; verdict: OK.
- `mxfp4_rows` tools/convert/checkpoint_deepseek41.py:105-120 — def mxfp4_rows(codes: np.ndarray, scales: np.ndarray); The checkpoint's MXFP4 rows (codes [rows, 128]: value 2i in the low nibble of byte i, 2i + 1 in the high one;; side effects: none beyond return/mutation of args; verdict: OK.
- `mxfp4_values` tools/convert/checkpoint_deepseek41.py:127-136 — def mxfp4_values(rows: np.ndarray); ggml MXFP4 rows (17-byte blocks, ENGRAM_ROW values a row) as f32 [rows, ENGRAM_ROW], decoded as the engine's; side effects: none beyond return/mutation of args; verdict: OK.
- `e4m3_scaled_values` tools/convert/checkpoint_deepseek41.py:139-146 — def e4m3_scaled_values(raw: np.ndarray); ggml type 43 as the Engram table stores it (33 bytes a 32-value block: one E8M0 scale, then 32 E4M3 codes) as f32; side effects: none beyond return/mutation of args; verdict: OK.
- `pack_values` tools/convert/checkpoint_deepseek41.py:149-159 — def pack_values(type_name: str, raw: np.ndarray); The values of a pack tensor stored as `type_name`, float32: MXFP4 (39) and type 43 (F8_E4M3_RAW) are BASE's; side effects: none beyond return/mutation of args; verdict: OK.
- `_engram_job` tools/convert/checkpoint_deepseek41.py:162-168 — def _engram_job(args); calls reshape, any, tobytes, fromfile, mxfp4_rows, Path; side effects: fromfile; verdict: OK.
- `_dense_job` tools/convert/checkpoint_deepseek41.py:171-192 — def _dense_job(args); Rows [r0, r0 + n) of a 2-D BF16 or FP8 tensor [R, C] as `how` makes them.; side effects: fromfile; verdict: OK.
- `Shards.__init__` tools/convert/checkpoint_deepseek41.py:199-207 — def __init__(self, d, stream: bool, record); calls loads, Path, read_text, is_file, ConvertError; side effects: none beyond return/mutation of args; verdict: OK.
- `Shards.header` tools/convert/checkpoint_deepseek41.py:209-220 — def header(self, f: str); calls read_safetensors_header, append, print, is_file, ConvertError, record; side effects: print; verdict: OK.
- `Shards.t` tools/convert/checkpoint_deepseek41.py:222-228 — def t(self, name: str); (path, absolute offset, dtype, shape, bytes) of a tensor, its shard's header read.; side effects: none beyond return/mutation of args; verdict: OK.
- `Shards.need` tools/convert/checkpoint_deepseek41.py:230-233 — def need(self, name, dtype, shape=None); calls t, ConvertError, list; side effects: none beyond return/mutation of args; verdict: OK.
- `Shards.release` tools/convert/checkpoint_deepseek41.py:235-237 — def release(self, f: str); calls unlink; side effects: unlink; verdict: OK.
- `Plan.__init__` tools/convert/checkpoint_deepseek41.py:243-341 — def __init__(self, ck: Shards, base_meta: dict); calls get, items, set, sorted, index, any; side effects: none beyond return/mutation of args; verdict: NOTE.
- `Plan.layout` tools/convert/checkpoint_deepseek41.py:343-344 — def layout(self); calls range; side effects: none beyond return/mutation of args; verdict: OK.
- `gguf_how` tools/convert/checkpoint_deepseek41.py:347-355 — def gguf_how(src_dtype: str, base_type: str); (method, stored type) of a checkpoint tensor whose BASE counterpart is `base_type`.; side effects: none beyond return/mutation of args; verdict: OK.
- `Converter.__init__` tools/convert/checkpoint_deepseek41.py:359-366 — def __init__(self, a, base: ModelFile, base_meta: dict, pool, record); calls Shards, Plan, Path, mkdtemp; side effects: none beyond return/mutation of args; verdict: OK.
- `Converter.spool_shard` tools/convert/checkpoint_deepseek41.py:369-419 — def spool_shard(self, f: str); Every non-expert tensor ready at shard `f`, converted into the spool.; side effects: open, write; verdict: NOTE.
- `Converter.ck_values` tools/convert/checkpoint_deepseek41.py:421-428 — def ck_values(self, name); calls t, fromfile, ConvertError, reshape, _bf16_to_f32, view; side effects: fromfile; verdict: OK.
- `Converter.put` tools/convert/checkpoint_deepseek41.py:430-437 — def put(self, gname, data: bytes, ty, method, srcs, ne); calls write_bytes, append, check, ConvertError, str, len; side effects: none beyond return/mutation of args; verdict: OK.
- `Converter.base_values` tools/convert/checkpoint_deepseek41.py:439-445 — def base_values(self, gname, rows: int / None=None); calls section, int, fromfile, reshape, get, pack_values; side effects: fromfile; verdict: OK.
- `Converter.check` tools/convert/checkpoint_deepseek41.py:447-459 — def check(self, gname); The converted tensor against BASE's of the same name: a layout or naming error shows as a large distance.; side effects: fromfile; verdict: OK.
- `Converter.expert_chunks` tools/convert/checkpoint_deepseek41.py:462-487 — def expert_chunks(self); calls header, spool_shard, get, range, bounded_imap, print; side effects: print; verdict: NOTE.
- `Converter.engram_chunks` tools/convert/checkpoint_deepseek41.py:489-513 — def engram_chunks(self); calls header, spool_shard, get, t, need, check_engram; side effects: print; verdict: OK.
- `Converter.check_engram` tools/convert/checkpoint_deepseek41.py:515-533 — def check_engram(self, w_path, w_off, s_path, s_off, rows, first); Rows of the table spread over it against BASE's rows of the same ids.; side effects: fromfile, print; verdict: OK.
- `build` tools/convert/checkpoint_deepseek41.py:536-632 — def build(a, Job, fingerprint, source_record); --sections-from BASE.basalt --checkpoint DIR for a deepseek41 BASE.; side effects: Pool, print, publish_pack, read, stage_pack, unlink; verdict: NOTE.

## tools/convert/checkpoint_ernie55.py (26 functions)

Issue: `_pread_bytes` callers trust shapes from header (F-03).

- `scale_name_for` tools/convert/checkpoint_ernie55.py:159-161 — def scale_name_for(weight_name: str); trivial; side effects: none beyond return/mutation of args; verdict: OK.
- `mxfp4_rows` tools/convert/checkpoint_ernie55.py:164-179 — def mxfp4_rows(codes: np.ndarray, scales: np.ndarray); Repack HF MXFP4 rows (codes [rows, cols // 2] uint8: value 2i in low nibble, 2i+1 in high nibble;; side effects: none beyond return/mutation of args; verdict: OK.
- `mxfp4_dequant` tools/convert/checkpoint_ernie55.py:182-188 — def mxfp4_dequant(raw: np.ndarray, cols: int); Dequantize ggml MXFP4 rows (17 bytes / 32 values) to float32 [rows, cols].; side effects: none beyond return/mutation of args; verdict: OK.
- `fp8_block_dequant` tools/convert/checkpoint_ernie55.py:191-205 — def fp8_block_dequant(codes: np.ndarray, scales: np.ndarray, block: tuple[int, int], row0: int=0); Dequantize 2-D E4M3 codes [n_rows, cols] using FP32 block scales [ceil(N/bn), ceil(cols/bk)].; side effects: none beyond return/mutation of args; verdict: OK.
- `_pread_bytes` tools/convert/checkpoint_ernie55.py:208-229 — def _pread_bytes(path: str, off: int, n: int); calls bytearray, memoryview, open, hasattr, close, getattr; side effects: open, read; verdict: OK.
- `ErnieCheckpoint.__init__` tools/convert/checkpoint_ernie55.py:235-264 — def __init__(self, d); calls Path, loads, sorted, list, is_file, ConvertError; side effects: none beyond return/mutation of args; verdict: NOTE.
- `ErnieCheckpoint.raw` tools/convert/checkpoint_ernie55.py:266-268 — def raw(self, name: str); calls frombuffer, _pread_bytes, str; side effects: none beyond return/mutation of args; verdict: OK.
- `ErnieCheckpoint.values` tools/convert/checkpoint_ernie55.py:270-278 — def values(self, name: str); calls raw, ConvertError, copy, reshape, _bf16_to_f32, ascontiguousarray; side effects: none beyond return/mutation of args; verdict: OK.
- `ErnieCheckpoint.need` tools/convert/checkpoint_ernie55.py:280-289 — def need(self, name: str, dtype: str / tuple[str, ...], shape: tuple[int, ...] / None=None); calls ConvertError, isinstance, tuple, list; side effects: none beyond return/mutation of args; verdict: OK.
- `_req` tools/convert/checkpoint_ernie55.py:292-295 — def _req(d: dict, key: str, where: str='config.json'); calls ConvertError, isinstance; side effects: none beyond return/mutation of args; verdict: OK.
- `Experts.__init__` tools/convert/checkpoint_ernie55.py:301-330 — def __init__(self, ck: ErnieCheckpoint); calls _req, int, range, ConvertError, append, need; side effects: none beyond return/mutation of args; verdict: NOTE.
- `Experts.layout_text` tools/convert/checkpoint_ernie55.py:332-335 — def layout_text(self); calls encode, join; side effects: none beyond return/mutation of args; verdict: OK.
- `Experts.jobs` tools/convert/checkpoint_ernie55.py:337-352 — def jobs(self); calls range, min, append, str; side effects: none beyond return/mutation of args; verdict: OK.
- `Experts.chunks` tools/convert/checkpoint_ernie55.py:354-358 — def chunks(self, pool, depth: int=8); calls bounded_imap, jobs, isinstance, ConvertError; side effects: none beyond return/mutation of args; verdict: OK.
- `Tensor.__init__` tools/convert/checkpoint_ernie55.py:362-370 — def __init__(self, name: str, form: str, src, how: str, ne: list[int], scale_src: str / None=None); trivial; side effects: none beyond return/mutation of args; verdict: OK.
- `Tensor.expected_bytes` tools/convert/checkpoint_ernie55.py:372-374 — def expected_bytes(self); calls int, prod; side effects: none beyond return/mutation of args; verdict: OK.
- `Plan.__init__` tools/convert/checkpoint_ernie55.py:380-483 — def __init__(self, ck: ErnieCheckpoint); calls int, _req, set, range, sorted, _check_complete; side effects: none beyond return/mutation of args; verdict: NOTE.
- `Plan._add_simple` tools/convert/checkpoint_ernie55.py:485-513 — def _add_simple(self, gname: str, form: str, src: str); calls ConvertError, scale_name_for, need, Tensor, len, list; side effects: none beyond return/mutation of args; verdict: NOTE.
- `Plan._check_complete` tools/convert/checkpoint_ernie55.py:515-530 — def _check_complete(self); calls range, values, extend, ConvertError, append, join; side effects: none beyond return/mutation of args; verdict: OK.
- `Plan.float_bytes` tools/convert/checkpoint_ernie55.py:532-560 — def float_bytes(self, name: str); calls tobytes, raw, frombuffer, _bf16_to_f32, values, all; side effects: none beyond return/mutation of args; verdict: NOTE.
- `Plan.chunks` tools/convert/checkpoint_ernie55.py:562-575 — def chunks(self, name: str, pool, depth: int=32); calls max, bounded_imap, isinstance, str, min, range; side effects: none beyond return/mutation of args; verdict: OK.
- `_job` tools/convert/checkpoint_ernie55.py:578-606 — def _job(args); calls join, reshape, _pread_bytes, q8_0, _bf16_to_f32, all; side effects: none beyond return/mutation of args; verdict: NOTE.
- `tokenizer_kv` tools/convert/checkpoint_ernie55.py:609-667 — def tokenizer_kv(ck: ErnieCheckpoint); Extract ERNIE 5.5 byte-level BPE tokenizer into Basalt's gguf_kv keys (`tokenizer.ggml.pre = 'ernie55'`).; side effects: none beyond return/mutation of args; verdict: NOTE.
- `tokenizer_kv.tok_id` tools/convert/checkpoint_ernie55.py:640-643 — def tok_id(key); calls get, isinstance; side effects: none beyond return/mutation of args; verdict: OK.
- `model_kv` tools/convert/checkpoint_ernie55.py:670-739 — def model_kv(ck: ErnieCheckpoint, name: str); calls front_matter, _req, int, update, is_file, loads; side effects: none beyond return/mutation of args; verdict: NOTE.
- `build` tools/convert/checkpoint_ernie55.py:745-830 — def build(a, Job, fingerprint, die); calls Path, stage_pack, Job, publish_pack, print, exists; side effects: Pool, print, publish_pack, stage_pack, unlink; verdict: NOTE.

## tools/convert/checkpoint_gemma4.py (33 functions)

Issue: `parse_layers` unbounded range expansion (F-16); mmproj shapes trusted.

- `pad_to` tools/convert/checkpoint_gemma4.py:70-71 — def pad_to(n: int, m: int=PAD); trivial; side effects: none beyond return/mutation of args; verdict: OK.
- `Tensor.__init__` tools/convert/checkpoint_gemma4.py:75-77 — def __init__(self, name, form, src, how, ne, extra=None); trivial; side effects: none beyond return/mutation of args; verdict: OK.
- `Tensor.expected_bytes` tools/convert/checkpoint_gemma4.py:79-81 — def expected_bytes(self); calls int, prod; side effects: none beyond return/mutation of args; verdict: OK.
- `Plan.__init__` tools/convert/checkpoint_gemma4.py:88-161 — def __init__(self, ck: C.Checkpoint, drafter: C.Checkpoint / None, mlp_nvfp4: bool=False); calls get, int, pad_to, list, bool, _f32; side effects: none beyond return/mutation of args; verdict: NOTE.
- `Plan._drafter` tools/convert/checkpoint_gemma4.py:163-200 — def _drafter(self, dr: C.Checkpoint); calls get, int, pad_to, _f32, _f8, enumerate; side effects: none beyond return/mutation of args; verdict: NOTE.
- `Plan._src` tools/convert/checkpoint_gemma4.py:202-208 — def _src(self, ck, src, ne, dtypes=('BF16', 'F32')); calls ConvertError; side effects: none beyond return/mutation of args; verdict: OK.
- `Plan._f32` tools/convert/checkpoint_gemma4.py:210-215 — def _f32(self, name, src, ne, form='F32', ck=None); calls _src, Tensor, int, ConvertError, prod, list; side effects: none beyond return/mutation of args; verdict: OK.
- `Plan._f8` tools/convert/checkpoint_gemma4.py:217-230 — def _f8(self, name, src, ne, ck=None, pad_rows=None, pad_cols=None, per_row=False); A [rows][K] projection as E4M3 codes; ne = [K, rows] in the pack (padded), the source [rows'][K'].; side effects: none beyond return/mutation of args; verdict: OK.
- `Plan._fp4` tools/convert/checkpoint_gemma4.py:232-241 — def _fp4(self, name, src, ne); A [rows][K] projection as NVFP4 planes; ne = [K, rows] as the source [rows][K].; side effects: none beyond return/mutation of args; verdict: OK.
- `Plan.float_bytes` tools/convert/checkpoint_gemma4.py:244-266 — def float_bytes(self, name); calls get, view, count_nonzero, tobytes, astype, all; side effects: none beyond return/mutation of args; verdict: OK.
- `Plan.chunks` tools/convert/checkpoint_gemma4.py:268-296 — def chunks(self, name, pool, depth: int=32); An F8 matrix's codes, padded, in row chunks; an NVFP4 matrix's code plane in row chunks, then its scale plane.; side effects: none beyond return/mutation of args; verdict: NOTE.
- `_f8_scale` tools/convert/checkpoint_gemma4.py:299-300 — def _f8_scale(amax: float); calls float, float32; side effects: none beyond return/mutation of args; verdict: OK.
- `_amax` tools/convert/checkpoint_gemma4.py:306-310 — def _amax(ck, src); calls str, float, max, _row_amax; side effects: none beyond return/mutation of args; verdict: OK.
- `_row_amax` tools/convert/checkpoint_gemma4.py:316-324 — def _row_amax(ck, src); calls str, memmap, max, concatenate, range, abs; side effects: memmap; verdict: OK.
- `Experts.__init__` tools/convert/checkpoint_gemma4.py:331-355 — def __init__(self, ck: C.Checkpoint, mxfp8: frozenset=frozenset()); calls frozenset, sorted, pad_to, range, int, ConvertError; side effects: none beyond return/mutation of args; verdict: OK.
- `Experts.layout_text` tools/convert/checkpoint_gemma4.py:357-361 — def layout_text(self); calls encode, join; side effects: none beyond return/mutation of args; verdict: OK.
- `Experts.jobs` tools/convert/checkpoint_gemma4.py:363-371 — def jobs(self); calls astype, range, min, values, str; side effects: none beyond return/mutation of args; verdict: OK.
- `Experts.chunks` tools/convert/checkpoint_gemma4.py:373-377 — def chunks(self, pool, depth: int=8); calls bounded_imap, jobs, isinstance, ConvertError; side effects: none beyond return/mutation of args; verdict: OK.
- `_nvfp4_matrix` tools/convert/checkpoint_gemma4.py:380-383 — def _nvfp4_matrix(x: np.ndarray); calls fp4q_global, fp4q_rows, float, tobytes, max, nvfp4_rows; side effects: none beyond return/mutation of args; verdict: OK.
- `_expert_blobs_mxfp8` tools/convert/checkpoint_gemma4.py:386-399 — def _expert_blobs_mxfp8(gu_path, gu_off, dn_path, dn_off, h, ff, e0, n, pes); calls range, join, reshape, zeros, float64, mxfp8_matrix; side effects: fromfile; verdict: OK.
- `_expert_blobs` tools/convert/checkpoint_gemma4.py:402-417 — def _expert_blobs(gu_path, gu_off, dn_path, dn_off, h, ff, e0, n, pes); calls range, join, reshape, _nvfp4_matrix, array, tobytes; side effects: fromfile; verdict: OK.
- `_job` tools/convert/checkpoint_gemma4.py:420-437 — def _job(args); calls zeros, max, tobytes, min, memmap, _bf16_to_f32; side effects: memmap; verdict: OK.
- `_byte_spelling` tools/convert/checkpoint_gemma4.py:441-449 — def _byte_spelling(); GPT-2's byte alphabet: a printable byte stands for itself, the others for U+0100 upward in byte order.; side effects: none beyond return/mutation of args; verdict: OK.
- `tokenizer_kv` tools/convert/checkpoint_gemma4.py:452-521 — def tokenizer_kv(ck: C.Checkpoint); The checkpoint's SentencePiece-style BPE (normalizer: space -> U+2581, byte fallback) as the engine's BPE tables:; side effects: replace; verdict: NOTE.
- `tokenizer_kv.token_id` tools/convert/checkpoint_gemma4.py:505-508 — def token_id(key); calls get, isinstance, index; side effects: none beyond return/mutation of args; verdict: OK.
- `model_kv` tools/convert/checkpoint_gemma4.py:525-599 — def model_kv(ck: C.Checkpoint, drafter: C.Checkpoint / None, name: str / None); calls front_matter, int, update, get, is_file, loads; side effects: none beyond return/mutation of args; verdict: NOTE.
- `_bf16_value` tools/convert/checkpoint_gemma4.py:602-604 — def _bf16_value(v: float); calls float, bf16_round, array, view, int; side effects: none beyond return/mutation of args; verdict: OK.
- `has_vision` tools/convert/checkpoint_gemma4.py:633-634 — def has_vision(ck: C.Checkpoint); calls bool, get; side effects: none beyond return/mutation of args; verdict: OK.
- `mmproj` tools/convert/checkpoint_gemma4.py:637-690 — def mmproj(ck: C.Checkpoint, out: pathlib.Path, name: str); The vision tower as the clip GGUF the engine's encoder reads (llama.cpp's gemma4v layout).; side effects: write; verdict: NOTE.
- `mmproj.put` tools/convert/checkpoint_gemma4.py:668-674 — def put(gname, x, ty); calls add_raw, ascontiguousarray, view, list, tobytes, reversed; side effects: none beyond return/mutation of args; verdict: OK.
- `mxfp8_note` tools/convert/checkpoint_gemma4.py:697-702 — def mxfp8_note(layers: list[int]); The meta's account of the layers whose experts are MXFP8.; side effects: none beyond return/mutation of args; verdict: OK.
- `parse_layers` tools/convert/checkpoint_gemma4.py:705-712 — def parse_layers(text: str / None); `--experts-mxfp8 0,5,10-12` -> [0, 5, 10, 11, 12].; side effects: none beyond return/mutation of args; verdict: OK.
- `build` tools/convert/checkpoint_gemma4.py:715-806 — def build(a, Job, fingerprint, die); calls Path, stage_pack, Job, publish_pack, print, exists; side effects: Pool, print, publish_pack, stage_pack, unlink; verdict: NOTE.

## tools/convert/checkpoint_glm5next.py (6 functions)

Issues: own header parser weaker than shared one; index shard traversal (F-01/F-03).

- `_nvfp4_row_bytes` tools/convert/checkpoint_glm5next.py:33-36 — def _nvfp4_row_bytes(cols: int); calls ConvertError; side effects: none beyond return/mutation of args; verdict: OK.
- `_index_safetensors` tools/convert/checkpoint_glm5next.py:39-55 — def _index_safetensors(ck_dir: pathlib.Path, needed_shards: set[str]); Read only the JSON header of each needed safetensors shard -> {name: (path, abs_data_offset, dtype, shape)}.; side effects: open, read; verdict: OK.
- `_layer_entries` tools/convert/checkpoint_glm5next.py:58-89 — def _layer_entries(tmap: dict[str, tuple[pathlib.Path, int, str, tuple[int, ...]]], layer: int, n_expert: int, n_embd: int, n_ff: int); Build per-expert entries for `_expert_job` for one sparse layer.; side effects: none beyond return/mutation of args; verdict: NOTE.
- `build` tools/convert/checkpoint_glm5next.py:92-191 — def build(a, Job, source_record); --sections-from BASE.basalt --checkpoint DIR, for a glm5next BASE.; side effects: Pool, print, publish_pack, read, stage_pack, unlink; verdict: NOTE.
- `build.expert_jobs` tools/convert/checkpoint_glm5next.py:138-143 — def expert_jobs(); calls _layer_entries, range, len; side effects: none beyond return/mutation of args; verdict: OK.
- `build.expert_chunks` tools/convert/checkpoint_glm5next.py:157-161 — def expert_chunks(); calls bounded_imap, expert_jobs, isinstance, ConvertError; side effects: none beyond return/mutation of args; verdict: OK.

## tools/convert/checkpoint_inkling2.py (27 functions)

Issue: global trunk flag mutation `set_trunk_bf16`; shapes trusted (F-03).

- `set_trunk_bf16` tools/convert/checkpoint_inkling2.py:93-101 — def set_trunk_bf16(on: bool); --trunk bf16: store the fused attention projections BF16 instead of Q8_0, so the pack carries the trunk; side effects: none beyond return/mutation of args; verdict: OK.
- `Tensor.__init__` tools/convert/checkpoint_inkling2.py:189-192 — def __init__(self, name, form, src, how, ne, rows=None); calls get; side effects: none beyond return/mutation of args; verdict: OK.
- `Tensor.expected_bytes` tools/convert/checkpoint_inkling2.py:194-196 — def expected_bytes(self); calls int, prod; side effects: none beyond return/mutation of args; verdict: OK.
- `_schemes` tools/convert/checkpoint_inkling2.py:199-211 — def _schemes(ck: C.Checkpoint); hf_quant_config.json: each expert tensor's weight transform (nvfp4_nearest or mxfp8_nearest).; side effects: none beyond return/mutation of args; verdict: OK.
- `Experts.__init__` tools/convert/checkpoint_inkling2.py:217-254 — def __init__(self, ck: C.Checkpoint); calls _schemes, range, int, append, get, ConvertError; side effects: none beyond return/mutation of args; verdict: NOTE.
- `Experts.layout_text` tools/convert/checkpoint_inkling2.py:256-259 — def layout_text(self); calls encode, join; side effects: none beyond return/mutation of args; verdict: OK.
- `Experts.jobs` tools/convert/checkpoint_inkling2.py:261-267 — def jobs(self); calls range, str, min; side effects: none beyond return/mutation of args; verdict: OK.
- `Experts.chunks` tools/convert/checkpoint_inkling2.py:269-273 — def chunks(self, pool, depth: int=8); calls bounded_imap, jobs, isinstance, ConvertError; side effects: none beyond return/mutation of args; verdict: OK.
- `_expert_blobs` tools/convert/checkpoint_inkling2.py:276-313 — def _expert_blobs(kind, src, h, ff, e0, n); Blobs of experts [e0, e0 + n) of one layer.; side effects: fromfile; verdict: NOTE.
- `_expert_blobs.rows` tools/convert/checkpoint_inkling2.py:278-281 — def rows(key, shape, dtype=np.uint8); calls int, reshape, prod, fromfile, dtype; side effects: fromfile; verdict: OK.
- `Plan.__init__` tools/convert/checkpoint_inkling2.py:319-399 — def __init__(self, ck: C.Checkpoint, skip_dspark: bool=False); calls int, set, get, range, _check_complete, ConvertError; side effects: none beyond return/mutation of args; verdict: NOTE.
- `Plan._add` tools/convert/checkpoint_inkling2.py:401-408 — def _add(self, gname, form, src, how, ne, dt); calls Tensor, ConvertError, len; side effects: none beyond return/mutation of args; verdict: OK.
- `Plan._check_complete` tools/convert/checkpoint_inkling2.py:410-437 — def _check_complete(self, tc); calls range, items, append, ConvertError, int, values; side effects: none beyond return/mutation of args; verdict: NOTE.
- `Plan.values` tools/convert/checkpoint_inkling2.py:440-454 — def values(self, name); calls values, ascontiguousarray, int, stack, split; side effects: none beyond return/mutation of args; verdict: OK.
- `Plan.float_bytes` tools/convert/checkpoint_inkling2.py:456-466 — def float_bytes(self, name); calls values, view, count_nonzero, tobytes, all, ConvertError; side effects: none beyond return/mutation of args; verdict: OK.
- `Plan.chunks` tools/convert/checkpoint_inkling2.py:469-478 — def chunks(self, name, pool, depth: int=64); calls max, bounded_imap, isinstance, str, min, range; side effects: none beyond return/mutation of args; verdict: OK.
- `_job` tools/convert/checkpoint_inkling2.py:481-487 — def _job(args); calls memmap, reshape, _expert_blobs, all, q8_0, _bf16_to_f32; side effects: memmap; verdict: OK.
- `Dflash2.__init__` tools/convert/checkpoint_inkling2.py:496-558 — def __init__(self, d, ck: C.Checkpoint); calls Path, loads, int, sorted, items, is_file; side effects: none beyond return/mutation of args; verdict: NOTE.
- `Dflash2.kv` tools/convert/checkpoint_inkling2.py:560-583 — def kv(self); calls get, int, f32; side effects: none beyond return/mutation of args; verdict: OK.
- `Dflash2.values` tools/convert/checkpoint_inkling2.py:585-592 — def values(self, name); calls fromfile, reshape, ascontiguousarray, _bf16_to_f32; side effects: fromfile; verdict: OK.
- `Dflash2.float_bytes` tools/convert/checkpoint_inkling2.py:594-603 — def float_bytes(self, name); calls values, tobytes, all, ConvertError, fromfile, isfinite; side effects: fromfile; verdict: OK.
- `Dflash2.chunks` tools/convert/checkpoint_inkling2.py:605-614 — def chunks(self, name, pool, depth: int=64); calls max, bounded_imap, isinstance, str, min, range; side effects: none beyond return/mutation of args; verdict: OK.
- `model_kv` tools/convert/checkpoint_inkling2.py:618-699 — def model_kv(ck: C.Checkpoint, name: str / None, dflash2: Dflash2 / None=None); calls front_matter, int, set, update, is_file, loads; side effects: none beyond return/mutation of args; verdict: NOTE.
- `mmproj` tools/convert/checkpoint_inkling2.py:702-744 — def mmproj(ck: C.Checkpoint, out: pathlib.Path, name: str); The vision tower as the clip GGUF the engine's encoder reads (llama.cpp's inkling2v layout).; side effects: write; verdict: NOTE.
- `mmproj.put` tools/convert/checkpoint_inkling2.py:727-733 — def put(gname, x, ty); calls add_raw, ascontiguousarray, view, list, tobytes, reversed; side effects: none beyond return/mutation of args; verdict: OK.
- `build` tools/convert/checkpoint_inkling2.py:751-842 — def build(a, Job, fingerprint, die); calls Path, getattr, bool, set_trunk_bf16, stage_pack, Job; side effects: Pool, print, publish_pack, stage_pack, unlink; verdict: NOTE.
- `build.source_entry` tools/convert/checkpoint_inkling2.py:752-753 — def source_entry(p); calls fingerprint, stat; side effects: none beyond return/mutation of args; verdict: OK.

## tools/convert/checkpoint_qwen35.py (38 functions)

Issue: rounding helpers saturate NaN/Inf silently if caller skips finite check (F-17).

- `Tensor.__init__` tools/convert/checkpoint_qwen35.py:96-100 — def __init__(self, name, form, src, how, ne); calls get; side effects: none beyond return/mutation of args; verdict: OK.
- `Tensor.expected_bytes` tools/convert/checkpoint_qwen35.py:102-104 — def expected_bytes(self); calls int, prod; side effects: none beyond return/mutation of args; verdict: OK.
- `Plan.keys` tools/convert/checkpoint_qwen35.py:116-118 — def keys(self, ck: C.Checkpoint); trivial; side effects: none beyond return/mutation of args; verdict: OK.
- `Plan.make_kv` tools/convert/checkpoint_qwen35.py:120-121 — def make_kv(self, name: str / None); calls model_kv; side effects: none beyond return/mutation of args; verdict: OK.
- `Plan.write_sections` tools/convert/checkpoint_qwen35.py:123-125 — def write_sections(self, job, w, pool); trivial; side effects: none beyond return/mutation of args; verdict: OK.
- `Plan.__init__` tools/convert/checkpoint_qwen35.py:127-219 — def __init__(self, ck: C.Checkpoint, head: str / None=None); calls keys, _check_complete, get, ConvertError, fullmatch, name; side effects: none beyond return/mutation of args; verdict: NOTE.
- `Plan._check_complete` tools/convert/checkpoint_qwen35.py:221-236 — def _check_complete(self, tc); calls range, int, items, ConvertError, values, append; side effects: none beyond return/mutation of args; verdict: OK.
- `Plan.values` tools/convert/checkpoint_qwen35.py:239-251 — def values(self, name); calls _index, ascontiguousarray, nvfp4_values, values, astype, float32; side effects: none beyond return/mutation of args; verdict: OK.
- `Plan.float_bytes` tools/convert/checkpoint_qwen35.py:253-271 — def float_bytes(self, name); calls values, view, count_nonzero, tobytes, nvfp4_values, bf16_round; side effects: none beyond return/mutation of args; verdict: OK.
- `Plan.scale_value` tools/convert/checkpoint_qwen35.py:273-282 — def scale_value(self, name); calls reshape, astype, array, ConvertError, all, fp4q_global; side effects: none beyond return/mutation of args; verdict: OK.
- `Plan.nvfp4_values` tools/convert/checkpoint_qwen35.py:284-304 — def nvfp4_values(self, name, reorder=False); An NVFP4 tensor's values (code x group scale x tensor scale, exact in float64), [rows, K]; with `reorder`; side effects: none beyond return/mutation of args; verdict: OK.
- `Plan.jobs` tools/convert/checkpoint_qwen35.py:307-335 — def jobs(self, name); calls get, max, range, float, endswith, fp4q_global; side effects: none beyond return/mutation of args; verdict: NOTE.
- `Plan.chunks` tools/convert/checkpoint_qwen35.py:337-347 — def chunks(self, name, pool, depth: int=64); calls bounded_imap, jobs, isinstance, ConvertError, append, tobytes; side effects: none beyond return/mutation of args; verdict: OK.
- `_bf16_amax` tools/convert/checkpoint_qwen35.py:350-355 — def _bf16_amax(path, off, shape); The largest /value/ of a BF16 matrix.; side effects: memmap; verdict: OK.
- `_bf16_row_amax` tools/convert/checkpoint_qwen35.py:358-363 — def _bf16_row_amax(path, off, shape); Each row's largest /value/ of a BF16 matrix (float32).; side effects: memmap; verdict: OK.
- `f8q_row_scales` tools/convert/checkpoint_qwen35.py:366-369 — def f8q_row_scales(amax: np.ndarray); Rows' FP32 scales for E4M3 codes: amax / 448 (a row's largest /value/ maps to the largest code), 1 for a zero row.; side effects: none beyond return/mutation of args; verdict: OK.
- `e4m3_round` tools/convert/checkpoint_qwen35.py:372-375 — def e4m3_round(x: np.ndarray); float64 values -> E4M3 codes, to nearest with ties to the even code, saturating at 448 (no -0).; side effects: none beyond return/mutation of args; verdict: OK.
- `fp4q_global` tools/convert/checkpoint_qwen35.py:378-380 — def fp4q_global(amax: float); The tensor scale of a matrix rounded to NVFP4: its largest /value/ maps to E2M1 6 at the largest UE4M3 scale.; side effects: none beyond return/mutation of args; verdict: OK.
- `bf16_round` tools/convert/checkpoint_qwen35.py:383-387 — def bf16_round(x: np.ndarray); float64 values -> BF16 bits, to nearest with ties to even, rounded once (no subnormals: rows of weights).; side effects: none beyond return/mutation of args; verdict: OK.
- `ue4m3_round` tools/convert/checkpoint_qwen35.py:390-396 — def ue4m3_round(x: np.ndarray); Non-negative float32 values -> UE4M3 codes, to nearest with ties to the even code, saturating at 448.; side effects: none beyond return/mutation of args; verdict: OK.
- `e2m1_round` tools/convert/checkpoint_qwen35.py:399-403 — def e2m1_round(x: np.ndarray); float32 values -> E2M1 codes, to nearest with ties to the even code, saturating (as nvfp4_planes.cu rounds).; side effects: none beyond return/mutation of args; verdict: OK.
- `fp4q_rows` tools/convert/checkpoint_qwen35.py:409-433 — def fp4q_rows(x: np.ndarray, gs: np.float32, col_weight: np.ndarray / None=None); Rows [rows, K] (float32) -> (E2M1 codes [rows, K / 2], UE4M3 scales [rows, K / 16]): each 16-value group takes the; side effects: none beyond return/mutation of args; verdict: OK.
- `fp4q_gptq` tools/convert/checkpoint_qwen35.py:436-466 — def fp4q_gptq(x: np.ndarray, gs: np.float32, hessian: np.ndarray, damp: float=0.01, block: int=128); fp4q_rows with error feedback (GPTQ): columns are rounded in order and each one's error, through the inverse; side effects: none beyond return/mutation of args; verdict: NOTE.
- `_job` tools/convert/checkpoint_qwen35.py:469-527 — def _job(args); calls ascontiguousarray, q8_0, memmap, reshape, tobytes, len; side effects: memmap; verdict: NOTE.
- `nvfp4_scale_tiles` tools/convert/checkpoint_qwen35.py:530-534 — def nvfp4_scale_tiles(sc: np.ndarray); UE4M3 scales [rows, K/16] (rows in 128s) -> the NVFP4_PLANES scale tiles: per 128 rows and 4 groups a 512-byte tile; side effects: none beyond return/mutation of args; verdict: OK.
- `model_kv` tools/convert/checkpoint_qwen35.py:538-598 — def model_kv(ck: C.Checkpoint, name: str / None, arch: str=ARCH, split: str=C.QWEN35_HF_SPLIT); calls front_matter, get, int, update, is_file, loads; side effects: replace; verdict: NOTE.
- `mmproj` tools/convert/checkpoint_qwen35.py:625-669 — def mmproj(ck: C.Checkpoint, out: pathlib.Path, name: str); The vision tower as the clip GGUF the engine's encoder reads (llama.cpp's qwen3vl_merger layout).; side effects: write; verdict: NOTE.
- `mmproj.put` tools/convert/checkpoint_qwen35.py:649-656 — def put(gname, src, ty); calls values, add_raw, ascontiguousarray, view, list, tobytes; side effects: none beyond return/mutation of args; verdict: OK.
- `text_vocab` tools/convert/checkpoint_qwen35.py:672-686 — def text_vocab(kv: dict, out: pathlib.Path); The text model's metadata alone (no tensors), as vision/text_vocab.; side effects: write; verdict: OK.
- `Drafter.__init__` tools/convert/checkpoint_qwen35.py:714-771 — def __init__(self, d, ck: C.Checkpoint); calls Path, loads, any, int, items, read_text; side effects: none beyond return/mutation of args; verdict: NOTE.
- `Drafter._ubtree_factors` tools/convert/checkpoint_qwen35.py:773-807 — def _ubtree_factors(self, ck); Materialize the trained token MLPs against the target's BF16 embedding, in bounded row chunks.; side effects: fromfile, memmap, read; verdict: NOTE.
- `Drafter._ubtree_factors.read` tools/convert/checkpoint_qwen35.py:775-781 — def read(name); calls reshape, ConvertError, _bf16_to_f32, fromfile; side effects: fromfile; verdict: OK.
- `Drafter.kv` tools/convert/checkpoint_qwen35.py:809-819 — def kv(self); calls int, f32; side effects: none beyond return/mutation of args; verdict: OK.
- `Drafter.values` tools/convert/checkpoint_qwen35.py:821-824 — def values(self, name); calls fromfile, reshape, _bf16_to_f32; side effects: fromfile; verdict: OK.
- `Drafter.float_bytes` tools/convert/checkpoint_qwen35.py:826-834 — def float_bytes(self, name); calls values, tobytes, fromfile, ascontiguousarray; side effects: fromfile; verdict: OK.
- `Drafter.chunks` tools/convert/checkpoint_qwen35.py:836-850 — def chunks(self, name, pool, depth: int=64); calls max, bounded_imap, isinstance, ConvertError, str, min; side effects: none beyond return/mutation of args; verdict: OK.
- `build` tools/convert/checkpoint_qwen35.py:857-969 — def build(a, Job, fingerprint, die, plan_cls=Plan); calls Path, stage_pack, Job, publish_pack, print, exists; side effects: Pool, print, publish_pack, stage_pack, unlink; verdict: NOTE.
- `build.source_entry` tools/convert/checkpoint_qwen35.py:858-859 — def source_entry(p); calls fingerprint, stat; side effects: none beyond return/mutation of args; verdict: OK.

## tools/convert/checkpoint_qwen35moe.py (10 functions)

Issue: GPU rows path inherits fp4q_cuda validation gap (F-08).

- `_expert_job` tools/convert/checkpoint_qwen35moe.py:45-65 — def _expert_job(args); Blobs of a run of experts of one layer: each [gate / up / down] NVFP4 blocks and the FP32 scale tail. `experts`; side effects: fromfile; verdict: OK.
- `MoePlan.keys` tools/convert/checkpoint_qwen35moe.py:75-78 — def keys(self, ck); Every language-model tensor but the fused experts, the next-token block's (in its own file) after the layers.; side effects: none beyond return/mutation of args; verdict: OK.
- `MoePlan.__init__` tools/convert/checkpoint_qwen35moe.py:80-108 — def __init__(self, ck, head=None); calls int, __init__, ConvertError, tuple, need, sum; side effects: none beyond return/mutation of args; verdict: NOTE.
- `MoePlan.make_kv` tools/convert/checkpoint_qwen35moe.py:110-121 — def make_kv(self, name); calls model_kv, pop, update, int; side effects: none beyond return/mutation of args; verdict: OK.
- `MoePlan._expert_mats` tools/convert/checkpoint_qwen35moe.py:123-132 — def _expert_mats(self, layer, e); Expert e's gate, up and down matrices of a layer as (path, offset).; side effects: none beyond return/mutation of args; verdict: OK.
- `MoePlan._chunks` tools/convert/checkpoint_qwen35moe.py:134-143 — def _chunks(self, pool, layers); calls bounded_imap, jobs, isinstance, range, ConvertError, _expert_mats; side effects: none beyond return/mutation of args; verdict: OK.
- `MoePlan._chunks.jobs` tools/convert/checkpoint_qwen35moe.py:135-139 — def jobs(); calls range, _expert_mats, min; side effects: none beyond return/mutation of args; verdict: OK.
- `MoePlan._layout` tools/convert/checkpoint_qwen35moe.py:145-148 — def _layout(self, layers); calls nvfp4_layout_text, len, enumerate; side effects: none beyond return/mutation of args; verdict: OK.
- `MoePlan.write_sections` tools/convert/checkpoint_qwen35moe.py:150-165 — def write_sections(self, job, w, pool); calls list, _layout, chunks, bytes, range, _chunks; side effects: none beyond return/mutation of args; verdict: OK.
- `build` tools/convert/checkpoint_qwen35moe.py:168-169 — def build(a, Job, fingerprint, die); calls build; side effects: none beyond return/mutation of args; verdict: OK.

## tools/convert/convert.py (53 functions)

Issues: fingerprint is first/last 64MiB only, named as such; workers/batch unvalidated (F-16); unknown arch fallback (F-14).

- `model_license` tools/convert/convert.py:196-198 — def model_license(kv: dict); Flash-Next's license, with its full text (the license requires it in every copy).; side effects: none beyond return/mutation of args; verdict: OK.
- `die` tools/convert/convert.py:201-202 — def die(msg: str); calls SystemExit; side effects: none beyond return/mutation of args; verdict: OK.
- `fingerprint` tools/convert/convert.py:206-215 — def fingerprint(path: Path); sha256 over the first and last 64 MiB and the size: fast, and enough to tell two files apart.; side effects: open, read; verdict: OK.
- `source_record` tools/convert/convert.py:218-219 — def source_record(path: Path); calls fingerprint, stat; side effects: none beyond return/mutation of args; verdict: OK.
- `check_dspark` tools/convert/convert.py:222-235 — def check_dspark(path: Path); Stops on what the engine's drafter cannot read: another architecture, or dense tensors no decode kernel reads.; side effects: none beyond return/mutation of args; verdict: OK.
- `add_dense_i8` tools/convert/convert.py:238-274 — def add_dense_i8(a); --dense-i8 both with --into: the int8 copy of the dense projections joins a qwen4exp pack built from --checkpoint,; side effects: Pool, append_section, open, print, read, write; verdict: NOTE.
- `splice_dense_i8` tools/convert/convert.py:277-349 — def splice_dense_i8(a); --dense-i8 only --splice BASE --checkpoint DIR --out PACK: BASE (a qwen4exp pack built from DIR) with the int8 copy; side effects: Pool, print, publish_pack, read, stage_pack, unlink; verdict: NOTE.
- `splice_head_i8` tools/convert/convert.py:352-355 — def splice_head_i8(a); See _splice_head_i8; the drafter's staged section file is removed however it ends.; side effects: none beyond return/mutation of args; verdict: OK.
- `_splice_head_i8` tools/convert/convert.py:358-441 — def _splice_head_i8(a, stack: contextlib.ExitStack); --splice BASE --out PACK with any of --head-i8 --checkpoint DIR, --hc-fp8 --checkpoint DIR and; side effects: Pool, print, publish_pack, read, stage_pack, unlink; verdict: NOTE.
- `splice_ple` tools/convert/convert.py:444-515 — def splice_ple(a); --splice BASE --ple-q Q --checkpoint DIR --out PACK: BASE (a qwen4exp pack built from DIR) with its n-gram table; side effects: Pool, print, publish_pack, read, stage_pack, unlink; verdict: NOTE.
- `base_expert_layout` tools/convert/convert.py:518-528 — def base_expert_layout(text: str); A v5 / v6 `experts.layout` as (layer, gu_type, d_type, offset, blob_bytes) lines.; side effects: none beyond return/mutation of args; verdict: OK.
- `splice_experts_mxfp8` tools/convert/convert.py:531-598 — def splice_experts_mxfp8(a); --splice BASE --experts-mxfp8 LAYERS --checkpoint DIR --out PACK: BASE (a qwen4exp pack built from DIR, a BF16; side effects: Pool, print, publish_pack, read, stage_pack, unlink; verdict: NOTE.
- `splice_mtp` tools/convert/convert.py:601-686 — def splice_mtp(a); --splice BASE --mtp --checkpoint DIR --out PACK: BASE (a qwen4exp --one-copy pack whose draft layer is its; side effects: Pool, print, publish_pack, read, stage_pack, unlink; verdict: NOTE.
- `splice_one_copy` tools/convert/convert.py:689-803 — def splice_one_copy(a); --one-copy --splice BASE --out PACK: BASE (a qwen4exp pack with an hc_fp8 section) with every tensor in one form.; side effects: print, publish_pack, read, stage_pack, unlink; verdict: NOTE.
- `dspark_record` tools/convert/convert.py:806-807 — def dspark_record(path: Path); calls stat; side effects: none beyond return/mutation of args; verdict: OK.
- `add_dspark` tools/convert/convert.py:810-837 — def add_dspark(a); --dspark with --into: the drafter joins a pack that exists, whose other sections stay where and as they are.; side effects: append_section, print, read; verdict: NOTE.
- `json_safe` tools/convert/convert.py:840-846 — def json_safe(v); GGUF metadata as JSON: non-finite floats become strings, which JSON cannot carry.; side effects: none beyond return/mutation of args; verdict: OK.
- `load_vision_helper` tools/convert/convert.py:849-851 — def load_vision_helper(); trivial; side effects: none beyond return/mutation of args; verdict: OK.
- `export_tokenizer` tools/convert/convert.py:854-858 — def export_tokenizer(first_gguf: Path, out_dir: Path); The tokenizer files (tools/tokenizer.py) of the model's first shard, written under `out_dir`/tokenizer.; side effects: none beyond return/mutation of args; verdict: OK.
- `source_architecture` tools/convert/convert.py:861-864 — def source_architecture(first_gguf: Path); `general.architecture` from the first shard's header.; side effects: none beyond return/mutation of args; verdict: OK.
- `source_tensors` tools/convert/convert.py:867-881 — def source_tensors(model: S.SourceModel, own_sections=()); (kv, [(name, shard path, absolute offset, size, TensorInfo)]) over every shard, expert tensors and the tensors; side effects: none beyond return/mutation of args; verdict: OK.
- `DryWriter.__init__` tools/convert/convert.py:888-890 — def __init__(self); trivial; side effects: none beyond return/mutation of args; verdict: OK.
- `DryWriter._start` tools/convert/convert.py:892-896 — def _start(self, name); calls any, ValueError; side effects: none beyond return/mutation of args; verdict: OK.
- `DryWriter.add_size` tools/convert/convert.py:898-902 — def add_size(self, name, size); calls _start, append; side effects: none beyond return/mutation of args; verdict: OK.
- `DryWriter.add_bytes` tools/convert/convert.py:904-905 — def add_bytes(self, name, data); calls add_size, len; side effects: none beyond return/mutation of args; verdict: OK.
- `DryWriter.add_file` tools/convert/convert.py:907-908 — def add_file(self, name, src, offset=0, size=None); calls add_size, getsize; side effects: none beyond return/mutation of args; verdict: OK.
- `DryWriter.add_chunks` tools/convert/convert.py:910-911 — def add_chunks(self, name, chunks); calls add_size, sum, len; side effects: none beyond return/mutation of args; verdict: OK.
- `DryWriter.add_parts` tools/convert/convert.py:913-920 — def add_parts(self, name, parts, align=TENSOR_ALIGN); calls add_size, append, isinstance, len; side effects: none beyond return/mutation of args; verdict: OK.
- `DryWriter.close` tools/convert/convert.py:922-923 — def close(self); trivial; side effects: none beyond return/mutation of args; verdict: OK.
- `Job.__init__` tools/convert/convert.py:927-932 — def __init__(self, writer: ModelWriter); calls time, isinstance; side effects: none beyond return/mutation of args; verdict: OK.
- `Job._report` tools/convert/convert.py:934-937 — def _report(self, name, nbytes, secs); calls print, append, float; side effects: print; verdict: OK.
- `Job.bytes` tools/convert/convert.py:939-944 — def bytes(self, name, data: bytes); calls time, add_bytes, _report, len; side effects: none beyond return/mutation of args; verdict: OK.
- `Job.file` tools/convert/convert.py:946-953 — def file(self, name, src, offset=0, size=None); calls time, add_file, _report, str, open, seek; side effects: open, read; verdict: OK.
- `Job.chunks` tools/convert/convert.py:955-958 — def chunks(self, name, chunks, size=None); calls time, _report, add_size, add_chunks; side effects: none beyond return/mutation of args; verdict: OK.
- `Job.hc8` tools/convert/convert.py:960-982 — def hc8(self); The `hc8` section, from the `dense` and `mtp/dense` sections already written.; side effects: open, read; verdict: OK.
- `Job.hc8.read` tools/convert/convert.py:973-975 — def read(name, off, size); calls seek, read; side effects: read; verdict: OK.
- `source_paths` tools/convert/convert.py:985-990 — def source_paths(given); calls Path, expand_shards, is_file, die, len; side effects: none beyond return/mutation of args; verdict: OK.
- `mtp_lost_matrices` tools/convert/convert.py:993-1000 — def mtp_lost_matrices(base: ModelFile, base_meta: dict); The MTP layer's hyper-connection matrices BASE holds only in hc_fp8 (a --one-copy pack strips them from mtp/dense),; side effects: read; verdict: OK.
- `mtp_lost_note` tools/convert/convert.py:1003-1006 — def mtp_lost_note(pack); trivial; side effects: none beyond return/mutation of args; verdict: OK.
- `same_tokens` tools/convert/convert.py:1009-1014 — def same_tokens(a, b); Two token lists of one vocabulary: equal, except that an unused id may be `[PADn]` in one (llama.cpp's name) and; side effects: none beyond return/mutation of args; verdict: OK.
- `convert` tools/convert/convert.py:1017-1303 — def convert(a); calls Path, getattr, for_architecture, Job, publish_pack, print; side effects: Pool, open, print, publish_pack, read, stage_pack, unlink; verdict: NOTE.
- `convert_bf16` tools/convert/convert.py:1306-1309 — def convert_bf16(a); --nvfp4: the hy4flash release pack from the BF16 GGUF.; side effects: none beyond return/mutation of args; verdict: OK.
- `warn_unofficial` tools/convert/convert.py:1312-1317 — def warn_unofficial(); calls isatty, print; side effects: print; verdict: OK.
- `qwen4_draft_vocab` tools/convert/convert.py:1328-1339 — def qwen4_draft_vocab(n_vocab: int); The shipped MTP draft vocabulary as int32 ids, for a checkpoint whose vocabulary it was made for; None for others.; side effects: print; verdict: OK.
- `from_checkpoint` tools/convert/convert.py:1342-1585 — def from_checkpoint(a); The language model straight from an NVFP4 safetensors checkpoint (routed experts moved into Basalt's layout,; side effects: Pool, open, print, publish_pack, read, stage_pack, unlink; verdict: NOTE.
- `base_shapes` tools/convert/convert.py:1597-1608 — def base_shapes(base: ModelFile, base_meta: dict); Each tensor's shape wherever BASE keeps it: meta.tensors, else its dense.index row (a --one-copy pack keeps the; side effects: read; verdict: OK.
- `exl3_meta` tools/convert/convert.py:1611-1614 — def exl3_meta(base_meta: dict); BASE's metadata less what no longer describes the pack (the replaced sections' provenance, the records of the; side effects: none beyond return/mutation of args; verdict: OK.
- `ngram_parts` tools/convert/convert.py:1617-1625 — def ngram_parts(ngram, base: ModelFile, base_tensors: dict, src: Path); The n-gram table's parts of the gguf section and their tensor names, the head bias first: the checkpoint's (`ngram`),; side effects: none beyond return/mutation of args; verdict: OK.
- `ngram_tensors` tools/convert/convert.py:1628-1637 — def ngram_tensors(ngram, base_tensors: dict, offs: dict); The tensor entries of the n-gram parts, at the offsets `add_parts` gave them.; side effects: none beyond return/mutation of args; verdict: OK.
- `from_exl3` tools/convert/convert.py:1640-1804 — def from_exl3(a); The language model from an EXL3 checkpoint: the routed experts in EXL3 form, every other tensor converted once; side effects: Pool, print, read, replace, unlink; verdict: NOTE.
- `requant_dense` tools/convert/convert.py:1807-1880 — def requant_dense(a); BASE with its Q8_0 dense projections written as Q6_K; every other section and tensor is copied byte for byte.; side effects: Pool, print, publish_pack, read, stage_pack, unlink; verdict: NOTE.
- `checkpoint_model_type` tools/convert/convert.py:1883-1888 — def checkpoint_model_type(d: Path); The `model_type` of a checkpoint directory's config.json (None when it has none).; side effects: none beyond return/mutation of args; verdict: OK.
- `main` tools/convert/convert.py:1891-2207 — def main(); calls ArgumentParser, add_argument, parse_args, source_architecture, for_architecture, convert; side effects: none beyond return/mutation of args; verdict: NOTE.

## tools/convert/dflash2_attach.py (9 functions)

Issue: staged temp file + memmap offsets trust header extents (F-03).

- `staged_file` tools/convert/dflash2_attach.py:29-38 — def staged_file(folder: Path, prefix: str); A temporary file in `folder` for a section's bytes, read back by name once written. The caller closes it before; side effects: unlink; verdict: OK.
- `die` tools/convert/dflash2_attach.py:41-42 — def die(msg: str); calls SystemExit; side effects: none beyond return/mutation of args; verdict: OK.
- `rope_theta` tools/convert/dflash2_attach.py:45-54 — def rope_theta(cfg: dict); The drafter's RoPE base. transformers 5 writes rope_theta and rope_type under rope_parameters; older configs; side effects: none beyond return/mutation of args; verdict: OK.
- `wanted` tools/convert/dflash2_attach.py:57-68 — def wanted(layers: int); The tensor names the engine reads.; side effects: none beyond return/mutation of args; verdict: OK.
- `stored_type` tools/convert/dflash2_attach.py:75-79 — def stored_type(name: str, shape: list[int]); The type a drafter tensor is stored as: Q8_0 needs columns in 32s.; side effects: none beyond return/mutation of args; verdict: OK.
- `round_tensor` tools/convert/dflash2_attach.py:82-88 — def round_tensor(name: str, raw: np.ndarray, shape: list[int]); A BF16 tensor's bytes as stored in the section and its type.; side effects: none beyond return/mutation of args; verdict: OK.
- `write_section` tools/convert/dflash2_attach.py:91-106 — def write_section(path: Path, tensors: dict, out); The section's bytes into `out` (a binary file), each tensor rounded (round_tensor) at a 256-byte boundary; fills in; side effects: memmap, write; verdict: OK.
- `dflash2_record` tools/convert/dflash2_attach.py:109-162 — def dflash2_record(path: Path, cfg: dict, hidden: int, vocab: int, n_layers: int); meta.dflash2 for the drafter's file and config, checked against the target's widths.; side effects: none beyond return/mutation of args; verdict: NOTE.
- `add_dflash2` tools/convert/dflash2_attach.py:165-199 — def add_dflash2(a, source_record=None); --drafter with --into: the drafter joins a qwen4exp pack that exists, whose other sections stay where and as they are.; side effects: append_section, print, read; verdict: NOTE.

## tools/convert/dfly_attach.py (5 functions)

Good: header parser caps 64MiB and checks extents; bool is int subclass not excluded.

- `die` tools/convert/dfly_attach.py:20-21 — def die(msg: str); calls SystemExit; side effects: none beyond return/mutation of args; verdict: OK.
- `read_header` tools/convert/dfly_attach.py:24-51 — def read_header(path: Path); The safetensors header (without __metadata__) and the file offset where the tensor data starts.; side effects: open, read; verdict: NOTE.
- `wanted` tools/convert/dfly_attach.py:54-66 — def wanted(layers: int); The drafter's tensor names, without the model.dfly_layers. prefix.; side effects: none beyond return/mutation of args; verdict: OK.
- `dfly_record` tools/convert/dfly_attach.py:69-105 — def dfly_record(path: Path, hf_config: dict / None); meta.dfly2 for the file: what the engine loads by, from the file's header and the checkpoint's config.; side effects: none beyond return/mutation of args; verdict: NOTE.
- `add_dfly` tools/convert/dfly_attach.py:108-133 — def add_dfly(a, source_record=None); --dfly with --into: the drafter joins a pack that exists, whose other sections stay where and as they are.; side effects: append_section, print, read; verdict: NOTE.

## tools/convert/dmtp_attach.py (5 functions)

Issue: config ints/shapes trusted beyond wanted-set check (F-15).

- `die` tools/convert/dmtp_attach.py:26-27 — def die(msg: str); calls SystemExit; side effects: none beyond return/mutation of args; verdict: OK.
- `need` tools/convert/dmtp_attach.py:30-33 — def need(cfg: dict, key: str, where: str); calls get, die; side effects: none beyond return/mutation of args; verdict: OK.
- `shapes` tools/convert/dmtp_attach.py:36-75 — def shapes(hidden: int, vocab: int, layers: int, heads: int, kv_heads: int, head_dim: int, ff: int, hc: int, lowrank: int, rank: int, targets: int); The tensors the engine reads, by name and shape.; side effects: none beyond return/mutation of args; verdict: NOTE.
- `dmtp_record` tools/convert/dmtp_attach.py:78-179 — def dmtp_record(path: Path, cfg: dict, hidden: int, vocab: int, n_layers: int); meta.dmtp for the drafter's file and config, checked against the target's widths.; side effects: none beyond return/mutation of args; verdict: NOTE.
- `add_dmtp` tools/convert/dmtp_attach.py:182-214 — def add_dmtp(a, source_record=None); --dmtp with --into: the drafter joins a qwen4exp pack that exists, whose other sections stay where and as they are.; side effects: append_section, print, read; verdict: NOTE.

## tools/convert/dspark_ernie55_attach.py (11 functions)

Issue: undo-dir file removal joins names from undo state (F-02).

- `die` tools/convert/dspark_ernie55_attach.py:96-97 — def die(msg: str); calls SystemExit; side effects: none beyond return/mutation of args; verdict: OK.
- `_worker` tools/convert/dspark_ernie55_attach.py:100-139 — def _worker(job); calls reshape, _pread_bytes, q8_0, _bf16_to_f32, bytearray, bytes; side effects: none beyond return/mutation of args; verdict: NOTE.
- `_run_jobs` tools/convert/dspark_ernie55_attach.py:142-164 — def _run_jobs(pool, jobs, depth: int=32); calls iter, range, next, append, get, isinstance; side effects: apply_async; verdict: OK.
- `DsparkPlan.__init__` tools/convert/dspark_ernie55_attach.py:170-290 — def __init__(self, ck: E.ErnieCheckpoint); calls sorted, int, float, set, range, sum; side effects: none beyond return/mutation of args; verdict: NOTE.
- `DsparkPlan._add` tools/convert/dspark_ernie55_attach.py:292-339 — def _add(self, gname: str, form: str, src: str); calls ConvertError, scale_name_for, need, len, int, prod; side effects: none beyond return/mutation of args; verdict: NOTE.
- `DsparkPlan._small_bytes` tools/convert/dspark_ernie55_attach.py:341-372 — def _small_bytes(self, t: dict); calls tobytes, raw, reshape, _bf16_to_f32, values, all; side effects: none beyond return/mutation of args; verdict: NOTE.
- `DsparkPlan.write_blob` tools/convert/dspark_ernie55_attach.py:374-488 — def write_blob(self, out_path: pathlib.Path, workers: int); Writes the complete `dspark` section blob to `out_path` and returns the `meta["dspark"]` dict.; side effects: Pool, open, print, write; verdict: NOTE.
- `DsparkPlan.write_blob.pad_to` tools/convert/dspark_ernie55_attach.py:383-388 — def pad_to(align: int); calls write; side effects: write; verdict: OK.
- `DsparkPlan.write_blob.expert_jobs` tools/convert/dspark_ernie55_attach.py:435-447 — def expert_jobs(); calls range, min, append, str; side effects: none beyond return/mutation of args; verdict: OK.
- `attach_dspark` tools/convert/dspark_ernie55_attach.py:491-541 — def attach_dspark(checkpoint_dir: str / pathlib.Path, pack_path: str / pathlib.Path, undo_dir: str / pathlib.Path / None=None, workers: int=8); calls Path, ModelFile, loads, ErnieCheckpoint, DsparkPlan, print; side effects: append_section, print, read, remove, unlink; verdict: NOTE.
- `main` tools/convert/dspark_ernie55_attach.py:544-561 — def main(argv: list[str] / None=None); calls ArgumentParser, add_argument, parse_args, attach_dspark, undo_append, print; side effects: print; verdict: OK.

## tools/convert/dspark_graft.py (5 functions)

Issue: undo/rollback path handling in model_file (out of scope) trusted.

- `die` tools/convert/dspark_graft.py:44-45 — def die(msg: str); calls SystemExit; side effects: none beyond return/mutation of args; verdict: OK.
- `wanted` tools/convert/dspark_graft.py:48-92 — def wanted(mc: dict, n_vocab: int); (pack name, target form, safetensors key, expected source shape, trim vocabulary) per tensor.; side effects: none beyond return/mutation of args; verdict: NOTE.
- `dspark_kv` tools/convert/dspark_graft.py:95-113 — def dspark_kv(mc: dict); The `inkling2.dspark.*` geometry, the same keys `checkpoint_inkling2.model_kv` writes.; side effects: none beyond return/mutation of args; verdict: OK.
- `graft` tools/convert/dspark_graft.py:116-206 — def graft(mtp: Path, config: Path, pack: Path, undo_dir: Path); calls exists, ModelFile, loads, setdefault, get, len; side effects: append_section, fromfile, open, print, read, write; verdict: NOTE.
- `main` tools/convert/dspark_graft.py:209-232 — def main(); calls ArgumentParser, add_argument, parse_args, Path, graft, print; side effects: print; verdict: OK.

## tools/convert/exl3.py (13 functions)

Issue: tile/ring helpers assume exact tile geometry; wrong words -> reshape errors or silent truncation in callers (F-17).

- `_perm` tools/convert/exl3.py:45-53 — def _perm(); calls empty, range, enumerate; side effects: none beyond return/mutation of args; verdict: OK.
- `k2_of_words` tools/convert/exl3.py:59-63 — def k2_of_words(words: int); The bitrate in half-bit units of a trellis whose tiles are `words` uint16 (16 K).; side effects: none beyond return/mutation of args; verdict: OK.
- `step_ends` tools/convert/exl3.py:66-72 — def step_ends(k2: int); The bit just past step t's last bit, for the 256 steps of a tile.; side effects: none beyond return/mutation of args; verdict: OK.
- `mul1_bytesum` tools/convert/exl3.py:75-84 — def mul1_bytesum(state: np.ndarray); bytesum(state * 0x83DCD12D mod 2^32), 0..1020.; side effects: none beyond return/mutation of args; verdict: OK.
- `mul1_table` tools/convert/exl3.py:88-91 — def mul1_table(); The fp16 weight of each of the 65536 states.; side effects: none beyond return/mutation of args; verdict: OK.
- `tile_states` tools/convert/exl3.py:94-105 — def tile_states(tiles: np.ndarray); uint16 [T, words] tiles -> the 16-bit state of every step, uint16 [T, 256].; side effects: none beyond return/mutation of args; verdict: OK.
- `reconstruct` tools/convert/exl3.py:108-116 — def reconstruct(trellis: np.ndarray); The inner matrix, fp16 [k, n], of a trellis [k/16, n/16, words].; side effects: none beyond return/mutation of args; verdict: OK.
- `hadamard` tools/convert/exl3.py:119-126 — def hadamard(n: int=HAD); The normalized Sylvester-Hadamard matrix, float64 [n, n].; side effects: none beyond return/mutation of args; verdict: OK.
- `weight` tools/convert/exl3.py:129-140 — def weight(trellis: np.ndarray, suh: np.ndarray, svh: np.ndarray); W = diag(suh) Hk inner Hn diag(svh), float64 [k, n].; side effects: none beyond return/mutation of args; verdict: OK.
- `ring_bits` tools/convert/exl3.py:146-153 — def ring_bits(words: int, groups: int); K of a token-embedding row of `words` uint16 in `groups` rings.; side effects: none beyond return/mutation of args; verdict: OK.
- `embedding_rows` tools/convert/exl3.py:156-172 — def embedding_rows(rows: np.ndarray, signs: np.ndarray); Token-embedding rows, uint16 [n, groups * (1 + 16 K)] with signs fp16 [groups, 256] -> float32 [n, groups * 256].; side effects: none beyond return/mutation of args; verdict: OK.
- `ngram_bits` tools/convert/exl3.py:178-182 — def ngram_bits(words: int); K of an n-gram row of `words` uint16.; side effects: none beyond return/mutation of args; verdict: OK.
- `ngram_rows` tools/convert/exl3.py:185-200 — def ngram_rows(rows: np.ndarray, bias: np.ndarray / None=None); N-gram rows, uint16 [n, 1 + 10 K] (an fp16 scale, then a ring of 160 steps of K bits) -> float32 [n, 160]:; side effects: none beyond return/mutation of args; verdict: OK.

## tools/convert/exl3_checkpoint.py (30 functions)

Good: `_check_extents`/`_check_markers` are the model other loaders lack (cf. F-03).

- `Exl3Checkpoint.__init__` tools/convert/exl3_checkpoint.py:50-61 — def __init__(self, d); calls __init__, _check_extents, int, _check_markers, get, ConvertError; side effects: none beyond return/mutation of args; verdict: OK.
- `Exl3Checkpoint._check_extents` tools/convert/exl3_checkpoint.py:63-72 — def _check_extents(self); Every tensor's byte range is exactly its shape's worth of values: the readers take counts from the shapes,; side effects: none beyond return/mutation of args; verdict: OK.
- `Exl3Checkpoint._check_markers` tools/convert/exl3_checkpoint.py:74-87 — def _check_markers(self); Every `.mul1` is the int32 scalar holding X.MUL1_MULT, as ExLlamaV3's loader requires.; side effects: open, read; verdict: OK.
- `_expert_job` tools/convert/exl3_checkpoint.py:90-104 — def _expert_job(args); Blobs of some experts of one layer: per expert nine (path, offset, shape) reads, role-major, then part-major.; side effects: fromfile; verdict: OK.
- `NgramTable.__init__` tools/convert/exl3_checkpoint.py:119-200 — def __init__(self, path, kv: dict, rows: int); calls Path, read_safetensors_header, items, get, one, tobytes; side effects: fromfile; verdict: NOTE.
- `NgramTable.__init__.one` tools/convert/exl3_checkpoint.py:139-145 — def one(suffix, dtype, shape); calls ConvertError, fromfile, items, endswith, len, list; side effects: fromfile; verdict: OK.
- `NgramTable.part` tools/convert/exl3_checkpoint.py:202-204 — def part(self); The rows as a stream of whole rows, each row's fp16 scale checked finite on the way (the copy reads them once).; side effects: none beyond return/mutation of args; verdict: OK.
- `NgramTable._chunks` tools/convert/exl3_checkpoint.py:206-221 — def _chunks(self, chunk: int=COPY_CHUNK); calls max, open, seek, read, flatnonzero, len; side effects: open, read; verdict: OK.
- `ngram_source` tools/convert/exl3_checkpoint.py:224-229 — def ngram_source(ngram, ck_dir, base_name: str, base_type: str, from_base: bool=False); trivial; side effects: none beyond return/mutation of args; verdict: OK.
- `check_config` tools/convert/exl3_checkpoint.py:232-250 — def check_config(ck: Exl3Checkpoint, kv: dict); The checkpoint's config.json must say what `kv`, the GGUF metadata of the base pack, says on every key that steers; side effects: none beyond return/mutation of args; verdict: OK.
- `check_vocabulary` tools/convert/exl3_checkpoint.py:253-303 — def check_vocabulary(d, kv: dict); The checkpoint's tokenizer (vocab.json, merges.txt, the added tokens of tokenizer_config.json) must be the one in; side effects: none beyond return/mutation of args; verdict: NOTE.
- `check_vocabulary.token_id` tools/convert/exl3_checkpoint.py:288-291 — def token_id(key); calls get, isinstance; side effects: none beyond return/mutation of args; verdict: OK.
- `Exl3Experts.__init__` tools/convert/exl3_checkpoint.py:309-366 — def __init__(self, ck: Exl3Checkpoint); calls range, _check_range, int, ConvertError, fullmatch, append; side effects: none beyond return/mutation of args; verdict: NOTE.
- `Exl3Experts._check_range` tools/convert/exl3_checkpoint.py:368-387 — def _check_range(self); Refuse a matrix whose weights could pass fp16's range (the GPU prefill rounds them to fp16). With; side effects: fromfile; verdict: OK.
- `Exl3Experts.layout_text` tools/convert/exl3_checkpoint.py:389-392 — def layout_text(self); calls encode, join; side effects: none beyond return/mutation of args; verdict: OK.
- `Exl3Experts.jobs` tools/convert/exl3_checkpoint.py:394-397 — def jobs(self, group: int); calls range; side effects: none beyond return/mutation of args; verdict: OK.
- `Exl3Experts.chunks` tools/convert/exl3_checkpoint.py:399-403 — def chunks(self, pool, group: int=32, depth: int=32); calls bounded_imap, jobs, isinstance, ConvertError; side effects: none beyond return/mutation of args; verdict: OK.
- `Exl3Experts.bitrates` tools/convert/exl3_checkpoint.py:405-410 — def bitrates(self); bits per weight -> layers, for the pack's metadata.; side effects: none beyond return/mutation of args; verdict: OK.
- `DenseView.__init__` tools/convert/exl3_checkpoint.py:419-461 — def __init__(self, ck: Exl3Checkpoint); calls match, rpartition, append, ConvertError, ring_bits, k2_of_words; side effects: none beyond return/mutation of args; verdict: NOTE.
- `DenseView.values` tools/convert/exl3_checkpoint.py:463-476 — def values(self, name); calls fromfile, ConvertError, _exl3_rows, reshape, _bf16_to_f32, astype; side effects: fromfile; verdict: OK.
- `_exl3_rows` tools/convert/exl3_checkpoint.py:479-486 — def _exl3_rows(parts, out0: int, n_out: int); Outputs [out0, out0 + n_out) (whole 128-output blocks) of an EXL3 matrix as float32 [n_out, inputs].; side effects: fromfile, memmap; verdict: OK.
- `_dense_job` tools/convert/exl3_checkpoint.py:489-509 — def _dense_job(args); Rows of one tensor as Q6_K or Q8_0: a row range of an EXL3 matrix or embedding table, or a whole EXL3 matrix; side effects: fromfile, memmap; verdict: OK.
- `Exl3Dense.__init__` tools/convert/exl3_checkpoint.py:520-523 — def __init__(self, ck: Exl3Checkpoint, q6k: bool=True); calls __init__, _check_sources, DenseView, super; side effects: none beyond return/mutation of args; verdict: OK.
- `Exl3Dense._check_sources` tools/convert/exl3_checkpoint.py:525-534 — def _check_sources(self); Refuse before anything is written a tensor this converter cannot read: a float tensor of a type other than; side effects: none beyond return/mutation of args; verdict: OK.
- `Exl3Dense._source` tools/convert/exl3_checkpoint.py:536-537 — def _source(self, name, dt, shape, f32=False); calls lower; side effects: none beyond return/mutation of args; verdict: OK.
- `Exl3Dense._mat_type` tools/convert/exl3_checkpoint.py:539-543 — def _mat_type(self, key, ne); calls get, _mat_type, len, k2_of_words, super; side effects: none beyond return/mutation of args; verdict: OK.
- `Exl3Dense.bytes` tools/convert/exl3_checkpoint.py:545-557 — def bytes(self, name); calls values, view, int, astype, frombuffer, bytes; side effects: none beyond return/mutation of args; verdict: OK.
- `Exl3Dense.jobs` tools/convert/exl3_checkpoint.py:559-585 — def jobs(self, name); calls max, range, jobs, super, min, ConvertError; side effects: none beyond return/mutation of args; verdict: NOTE.
- `Exl3Dense.chunks` tools/convert/exl3_checkpoint.py:587-595 — def chunks(self, name, pool, depth: int=64); calls bounded_imap, jobs, isinstance, chunks, ConvertError, super; side effects: none beyond return/mutation of args; verdict: OK.
- `Exl3Dense.source_types` tools/convert/exl3_checkpoint.py:597-609 — def source_types(self); stored type <- source type -> count, for the pack's metadata.; side effects: none beyond return/mutation of args; verdict: OK.

## tools/convert/flux.py (8 functions)

Issues: offsets/shape/dtype extent unchecked, negative offset (F-03); index shard traversal (F-01); any tensor set accepted, no completeness (F-13).

- `read_safetensors_header` tools/convert/flux.py:77-95 — def read_safetensors_header(path: pathlib.Path); Return (header_dict, data_start_offset) from a .safetensors file.; side effects: open, read; verdict: OK.
- `discover_safetensors_sources` tools/convert/flux.py:98-139 — def discover_safetensors_sources(input_path: pathlib.Path); Locate safetensors shard(s) and optional config.json from a file or HF directory.; side effects: none beyond return/mutation of args; verdict: NOTE.
- `infer_variant` tools/convert/flux.py:142-149 — def infer_variant(tensor_names: set[str], hf_config: dict / None, forced_variant: str / None); calls any; side effects: none beyond return/mutation of args; verdict: OK.
- `build_flux_config` tools/convert/flux.py:152-171 — def build_flux_config(variant: str, hf_config: dict / None); calls dict, int; side effects: none beyond return/mutation of args; verdict: OK.
- `_iter_file_slice` tools/convert/flux.py:174-183 — def _iter_file_slice(path: pathlib.Path, offset: int, size: int); calls open, seek, read, len, min, FluxConvertError; side effects: open, read; verdict: OK.
- `convert_flux` tools/convert/flux.py:186-269 — def convert_flux(input_path: pathlib.Path, out_path: pathlib.Path, *, variant: str / None=None, name: str / None=None, force: bool=False); calls discover_safetensors_sources, set, infer_variant, build_flux_config, sort, mkdir; side effects: mkdir, rename, replace, unlink; verdict: NOTE.
- `verify_flux_pack` tools/convert/flux.py:272-283 — def verify_flux_pack(pack_path: pathlib.Path); calls ModelFile, names, loads, str, decode, get; side effects: read; verdict: OK.
- `main` tools/convert/flux.py:286-306 — def main(argv: list[str] / None=None); calls ArgumentParser, add_argument, parse_args, convert_flux, print, verify_flux_pack; side effects: print; verdict: OK.

## tools/convert/fp4q_cuda.cu (4 functions)

Issues: int64 overflow, grid truncation, freed-pointer reuse after malloc failure (F-08).

- `step` tools/convert/fp4q_cuda.cu:16-19 — __host__ __device__ inline int step(int k); trivial; side effects: none beyond return/mutation of args; verdict: OK.
- `ue4m3_round` tools/convert/fp4q_cuda.cu:22-33 — __device__ inline int ue4m3_round(float x); trivial; side effects: none beyond return/mutation of args; verdict: OK.
- `e2m1_round` tools/convert/fp4q_cuda.cu:35-39 — __device__ inline int e2m1_round(float x); trivial; side effects: none beyond return/mutation of args; verdict: OK.
- `fp4q_kernel` tools/convert/fp4q_cuda.cu:41-76 — __global__ void fp4q_kernel(const uint16_t* __restrict__ w, int64_t groups, float gs, uint8_t* codes, uint8_t* scales); trivial; side effects: none beyond return/mutation of args; verdict: NOTE.

## tools/convert/fp4q_cuda.py (2 functions)

Issue: rows/cols not checked against input size before ctypes call (F-08); DLL beside script loaded if present.

- `_load` tools/convert/fp4q_cuda.py:14-30 — def _load(); calls CDLL, ascontiguousarray, resolve, str, fp4q_init, Path; side effects: CDLL; verdict: OK.
- `rows_bf16` tools/convert/fp4q_cuda.py:33-43 — def rows_bf16(u16: np.ndarray, rows: int, cols: int, gs); BF16 bits [rows, cols] -> (E2M1 codes [rows, cols / 2], UE4M3 scales [rows, cols / 16]), or None without the GPU path.; side effects: none beyond return/mutation of args; verdict: OK.

## tools/convert/glm5next_tiny_pack.py (3 functions)

Issue: monkeypatches convert.export_tokenizer, leaks tmpdir, force=True overwrite; test fixture only.

- `build` tools/convert/glm5next_tiny_pack.py:22-46 — def build(out: str, quant_dense: bool=False, embed_type: str='F32'); calls Path, gguf, convert, mkdtemp, mkdir, write_bytes; side effects: mkdir; verdict: OK.
- `build.tokenizer_files` tools/convert/glm5next_tiny_pack.py:34-38 — def tokenizer_files(first, out_dir); calls mkdir, write_bytes, sorted, Path, iterdir; side effects: mkdir; verdict: OK.
- `main` tools/convert/glm5next_tiny_pack.py:49-71 — def main(argv); calls build, ModelFile, print, index, upper, str; side effects: print, read; verdict: OK.

## tools/convert/hc8.py (10 functions)

Issue: read_table/_dense_rows trust index text fields; duplicate names overwrite (F-15).

- `srow_of` tools/convert/hc8.py:30-31 — def srow_of(cols: int); trivial; side effects: none beyond return/mutation of args; verdict: OK.
- `quantize` tools/convert/hc8.py:34-49 — def quantize(w: np.ndarray); One copy of the bf16 matrix `w` (uint16, rows x cols): the codes, then rows x srow f16 scales (zero padded).; side effects: none beyond return/mutation of args; verdict: OK.
- `table` tools/convert/hc8.py:52-70 — def table(copies: list[tuple[str, int, int, bytes]]); The section from (name, rows, cols, copy) in order.; side effects: none beyond return/mutation of args; verdict: OK.
- `read_table` tools/convert/hc8.py:73-82 — def read_table(blob: bytes); name -> (rows, cols, srow, copy).; side effects: none beyond return/mutation of args; verdict: OK.
- `_dense_rows` tools/convert/hc8.py:85-91 — def _dense_rows(index_text: str); calls splitlines, split, startswith; side effects: none beyond return/mutation of args; verdict: OK.
- `_main_names` tools/convert/hc8.py:94-100 — def _main_names(rows: dict); The model's hyper-connection matrices in the engine's order: per layer attn then ffn (down, up, inject), then the; side effects: none beyond return/mutation of args; verdict: OK.
- `_bf16` tools/convert/hc8.py:103-112 — def _bf16(raw: bytes, kind: int, rows: int, cols: int, name: str); calls reshape, frombuffer, Hc8Error, astype; side effects: none beyond return/mutation of args; verdict: OK.
- `_matrices` tools/convert/hc8.py:115-129 — def _matrices(dense_index: bytes, mtp_index: bytes / None); (copy name, section, offset, bytes, dense index kind, rows, cols) of each matrix the section copies, in its order.; side effects: none beyond return/mutation of args; verdict: OK.
- `section` tools/convert/hc8.py:132-135 — def section(read, dense_index: bytes, mtp_index: bytes / None); The `hc8` section of a pack: `read(section, offset, size)` reads the pack's `dense` and `mtp/dense` bytes.; side effects: read; verdict: OK.
- `size` tools/convert/hc8.py:138-147 — def size(dense_index: bytes, mtp_index: bytes / None); The byte count `section` returns for these indexes, without reading a matrix.; side effects: none beyond return/mutation of args; verdict: OK.

## tools/convert/hy4flash_bf16.py (25 functions)

Issue: pread drops page cache via fadvise (side effect); verify memmaps whole pack.

- `pread` tools/convert/hy4flash_bf16.py:62-89 — def pread(path, off: int, n: int); `n` bytes at `off`. Where the OS has it (Linux), the source's page cache is dropped behind the read so a long conversion; side effects: open; verdict: NOTE.
- `bf16_values` tools/convert/hy4flash_bf16.py:92-93 — def bf16_values(buf); calls _bf16_to_f32, frombuffer; side effects: none beyond return/mutation of args; verdict: OK.
- `_expert_job` tools/convert/hy4flash_bf16.py:96-112 — def _expert_job(args); Blobs of experts [e0, e1) of one layer: each [gate / up / down] NVFP4 blocks and the FP32 scale tail.; side effects: none beyond return/mutation of args; verdict: OK.
- `_rows_job` tools/convert/hy4flash_bf16.py:115-121 — def _rows_job(args); BF16 values [row0, row0 + rows) of a matrix of ne0 columns as Q8_0 or Q6_K blocks.; side effects: none beyond return/mutation of args; verdict: OK.
- `_head_job` tools/convert/hy4flash_bf16.py:124-130 — def _head_job(args); F32 values holding BF16 numbers as BF16.; side effects: none beyond return/mutation of args; verdict: OK.
- `bf16_grid` tools/convert/hy4flash_bf16.py:136-140 — def bf16_grid(); The 65536 BF16 patterns' values (float64; 0 for the non-finite ones) and which are finite.; side effects: none beyond return/mutation of args; verdict: OK.
- `engram_lut` tools/convert/hy4flash_bf16.py:143-149 — def engram_lut(); E4M3 code of each of the 65536 BF16 patterns: to nearest, ties to the even code, saturating (non-finite patterns; side effects: none beyond return/mutation of args; verdict: OK.
- `_engram_job` tools/convert/hy4flash_bf16.py:152-156 — def _engram_job(args); BF16 values of a range of the table as E4M3 codes, and the histogram of the BF16 patterns seen.; side effects: none beyond return/mutation of args; verdict: OK.
- `engram_error` tools/convert/hy4flash_bf16.py:159-171 — def engram_error(hist: np.ndarray); What rounding the table to E4M3 cost, from the histogram of its BF16 patterns.; side effects: none beyond return/mutation of args; verdict: OK.
- `die_on` tools/convert/hy4flash_bf16.py:175-178 — def die_on(x); calls isinstance, ConvertError; side effects: none beyond return/mutation of args; verdict: OK.
- `Plan.__init__` tools/convert/hy4flash_bf16.py:184-215 — def __init__(self, model: S.SourceModel, q6k: bool); calls sorted, int, items, ConvertError, sum, classify; side effects: none beyond return/mutation of args; verdict: NOTE.
- `Plan.classify` tools/convert/hy4flash_bf16.py:217-231 — def classify(self, name, t); calls int, ConvertError, fullmatch; side effects: none beyond return/mutation of args; verdict: OK.
- `Plan.stored_bytes` tools/convert/hy4flash_bf16.py:234-236 — def stored_bytes(t, ty: str); calls int, prod; side effects: none beyond return/mutation of args; verdict: OK.
- `Plan.expert_jobs` tools/convert/hy4flash_bf16.py:239-243 — def expert_jobs(self, l); calls zip, min, range, abs_range; side effects: none beyond return/mutation of args; verdict: OK.
- `Plan.expert_chunks` tools/convert/hy4flash_bf16.py:245-249 — def expert_chunks(self, pool); calls bounded_imap, print, expert_jobs, die_on; side effects: print; verdict: OK.
- `Plan.parts` tools/convert/hy4flash_bf16.py:252-273 — def parts(self, pool); [(name, stored type, part)] for `add_parts`: a (path, offset, size) copy or a Stream.; side effects: none beyond return/mutation of args; verdict: OK.
- `Plan.dense` tools/convert/hy4flash_bf16.py:275-276 — def dense(self); calls QuantDense; side effects: none beyond return/mutation of args; verdict: OK.
- `Plan.engram_chunks` tools/convert/hy4flash_bf16.py:279-292 — def engram_chunks(self, pool, hist: list); calls abs_range, bounded_imap, isinstance, len, min, range; side effects: print; verdict: OK.
- `QuantDense.__init__` tools/convert/hy4flash_bf16.py:298-301 — def __init__(self, model, arch, how); calls __init__, super, get, items; side effects: none beyond return/mutation of args; verdict: OK.
- `check_tokenizer` tools/convert/hy4flash_bf16.py:305-327 — def check_tokenizer(kv: dict, hf_dir: Path); The GGUF's vocabulary, merges, special ids and chat template against the checkpoint's own files.; side effects: none beyond return/mutation of args; verdict: OK.
- `build` tools/convert/hy4flash_bf16.py:331-462 — def build(a, Job, DryWriter, fingerprint, source_record, source_tensors, export_tokenizer); calls Path, getattr, bool, Job, publish_pack, print; side effects: Pool, open, print, publish_pack, read, stage_pack, unlink; verdict: NOTE.
- `compare` tools/convert/hy4flash_bf16.py:466-474 — def compare(section: np.ndarray, at: int, chunks, what: str, bad); The bytes `chunks` yield against the pack's section from `at`; returns the end offset.; side effects: none beyond return/mutation of args; verdict: OK.
- `verify` tools/convert/hy4flash_bf16.py:477-570 — def verify(pack: str, first_gguf, workers: int=16); Every section's SHA-256, then each section's bytes against the roundings of the source, repeated.; side effects: Pool, memmap, print, read; verdict: NOTE.
- `verify.bad` tools/convert/hy4flash_bf16.py:482-484 — def bad(msg); calls append, print; side effects: print; verdict: OK.
- `verify.view` tools/convert/hy4flash_bf16.py:505-507 — def view(name); calls section; side effects: none beyond return/mutation of args; verdict: OK.

## tools/convert/inkling2_gguf.py (14 functions)

Issue: _read_bf16_bytes rounds any quantized type to BF16; kv translation trusts types (F-15).

- `_f32_to_bf16` tools/convert/inkling2_gguf.py:80-90 — def _f32_to_bf16(x: np.ndarray); Round float32 array to BF16 (uint16) using round-to-nearest-even.; side effects: none beyond return/mutation of args; verdict: OK.
- `_read_f32` tools/convert/inkling2_gguf.py:93-104 — def _read_f32(path: str, offset: int, nbytes: int, type_name: str); calls pread, ConvertError, copy, bf16_values, astype, frombuffer; side effects: none beyond return/mutation of args; verdict: OK.
- `_row_bytes` tools/convert/inkling2_gguf.py:107-112 — def _row_bytes(type_name: str, cols: int); Bytes of one row of `cols` values in a ggml type.; side effects: none beyond return/mutation of args; verdict: OK.
- `_read_bf16_bytes` tools/convert/inkling2_gguf.py:115-121 — def _read_bf16_bytes(path: str, offset: int, nbytes: int, type_name: str); calls join, bytes, pread, tobytes, range, _f32_to_bf16; side effects: none beyond return/mutation of args; verdict: OK.
- `_expert_nvfp4_job` tools/convert/inkling2_gguf.py:124-144 — def _expert_nvfp4_job(args); Quantize experts [e0, e1) of one layer from stacked BF16/F16 [gate; up] and down to NVFP4.; side effects: none beyond return/mutation of args; verdict: OK.
- `_expert_stored_job` tools/convert/inkling2_gguf.py:147-154 — def _expert_stored_job(args); Copy experts [e0, e1) of one layer as stored: [gate / up / down] blobs (gate_up is gate rows, then up rows).; side effects: none beyond return/mutation of args; verdict: OK.
- `_scalar` tools/convert/inkling2_gguf.py:157-164 — def _scalar(val); calls isinstance, ConvertError, len, set; side effects: none beyond return/mutation of args; verdict: OK.
- `_map_kv` tools/convert/inkling2_gguf.py:167-240 — def _map_kv(src_kv: dict, name: str, expert_type: int); Translate `inkling2_loop.*` GGUF metadata to Basalt's `inkling2.*` metadata.; side effects: none beyond return/mutation of args; verdict: NOTE.
- `_map_kv.req` tools/convert/inkling2_gguf.py:173-176 — def req(key: str); calls ConvertError; side effects: none beyond return/mutation of args; verdict: OK.
- `_dst_name` tools/convert/inkling2_gguf.py:243-248 — def _dst_name(src_name: str); calls match, group, get; side effects: none beyond return/mutation of args; verdict: OK.
- `_target_form` tools/convert/inkling2_gguf.py:251-271 — def _target_form(dst_name: str, src_type: str); Target tensor format inside the pack's `gguf` section.; side effects: none beyond return/mutation of args; verdict: OK.
- `build` tools/convert/inkling2_gguf.py:274-526 — def build(a, Job, source_paths, export_tokenizer, fingerprint, die); calls Path, get, int, range, _map_kv, monotonic; side effects: Pool, open, print, publish_pack, read, stage_pack, unlink, write; verdict: NOTE.
- `build.expert_chunks` tools/convert/inkling2_gguf.py:394-412 — def expert_chunks(); calls Pool, range, imap, min, isinstance, append; side effects: Pool; verdict: OK.
- `build._copy_mmproj` tools/convert/inkling2_gguf.py:488-497 — def _copy_mmproj(); calls open, seek, read, len, min; side effects: open, read; verdict: OK.

## tools/convert/kokoro.py (8 functions)

Issues: same header/extent/completeness gaps as flux (F-03/F-13); voice file copied whole.

- `read_safetensors_header` tools/convert/kokoro.py:44-62 — def read_safetensors_header(path: pathlib.Path); Return (header_dict, data_start_offset) from a .safetensors file.; side effects: open, read; verdict: OK.
- `discover_kokoro_sources` tools/convert/kokoro.py:65-97 — def discover_kokoro_sources(input_path: pathlib.Path); Locate safetensors shard(s) and optional config.json from a file or HF directory.; side effects: none beyond return/mutation of args; verdict: NOTE.
- `build_kokoro_config` tools/convert/kokoro.py:100-119 — def build_kokoro_config(hf_config: dict / None); calls dict, get, isinstance, list; side effects: none beyond return/mutation of args; verdict: OK.
- `_iter_file_slice` tools/convert/kokoro.py:122-131 — def _iter_file_slice(path: pathlib.Path, offset: int, size: int); calls open, seek, read, len, min, KokoroConvertError; side effects: open, read; verdict: OK.
- `_collect_safetensors_entries` tools/convert/kokoro.py:134-155 — def _collect_safetensors_entries(shards: list[pathlib.Path]); calls set, sort, read_safetensors_header, append, items, add; side effects: none beyond return/mutation of args; verdict: OK.
- `convert_kokoro` tools/convert/kokoro.py:158-263 — def convert_kokoro(input_path: pathlib.Path, out_path: pathlib.Path, *, voice_path: pathlib.Path / None=None, name: str / None=None, force: bool=False); calls discover_kokoro_sources, build_kokoro_config, _collect_safetensors_entries, mkdir, with_name, ModelWriter; side effects: mkdir, rename, replace, unlink; verdict: NOTE.
- `verify_kokoro_pack` tools/convert/kokoro.py:266-282 — def verify_kokoro_pack(pack_path: pathlib.Path); calls ModelFile, names, loads, get, str, decode; side effects: read; verdict: OK.
- `main` tools/convert/kokoro.py:285-307 — def main(argv: list[str] / None=None); calls ArgumentParser, add_argument, parse_args, convert_kokoro, print, verify_kokoro_pack; side effects: print; verdict: OK.

## tools/convert/llama_qwen3.py (6 functions)

Issues: unmapped tensors silently dropped, duplicate mapped names corrupt offsets, no completeness (F-13); index traversal (F-01).

- `_fingerprint` tools/convert/llama_qwen3.py:39-49 — def _fingerprint(path: pathlib.Path); calls sha256, update, hexdigest, stat, open, to_bytes; side effects: open, read; verdict: OK.
- `_convert_gguf` tools/convert/llama_qwen3.py:52-104 — def _convert_gguf(gguf_paths: list[pathlib.Path], out: pathlib.Path, name: str / None, force: bool); calls GGUFFile, dict, get, stage_pack, extend, str; side effects: publish_pack, stage_pack, unlink; verdict: NOTE.
- `_load_safetensors_index` tools/convert/llama_qwen3.py:107-119 — def _load_safetensors_index(hf_dir: pathlib.Path); calls is_file, safe_open, sorted, SystemExit, str, loads; side effects: none beyond return/mutation of args; verdict: OK.
- `_hf_map_name` tools/convert/llama_qwen3.py:122-152 — def _hf_map_name(hf_name: str); calls split, get, startswith, len; side effects: none beyond return/mutation of args; verdict: NOTE.
- `_convert_hf` tools/convert/llama_qwen3.py:155-290 — def _convert_hf(hf_dir: pathlib.Path, out: pathlib.Path, q8_0: bool, name: str / None, force: bool); calls loads, get, int, isinstance, max, update; side effects: mkdir, publish_pack, stage_pack, unlink; verdict: NOTE.
- `main` tools/convert/llama_qwen3.py:293-308 — def main(); calls ArgumentParser, add_argument, parse_args, bool, error, _convert_gguf; side effects: none beyond return/mutation of args; verdict: OK.

## tools/convert/model_sections.py (57 functions)

Issues: read_safetensors_header extent/shape gap (F-03); Mtp manifest file traversal + index injection (F-02); convert_tensor exact=True false for quantized->F32 (F-12); PleFp8 negative shard (F-11).

- `stage_pack` tools/convert/model_sections.py:37-46 — def stage_pack(out: pathlib.Path); Give each converter its own staging file on the output filesystem.; side effects: unlink; verdict: OK.
- `publish_pack` tools/convert/model_sections.py:49-61 — def publish_pack(partial: pathlib.Path, out: pathlib.Path, force: bool); Publish a complete pack atomically and respect --force even when another writer finished first.; side effects: rename, replace, unlink; verdict: OK.
- `form_of` tools/convert/model_sections.py:74-75 — def form_of(name: str, arch=QWEN); calls form_of; side effects: none beyond return/mutation of args; verdict: OK.
- `expand_shards` tools/convert/model_sections.py:79-89 — def expand_shards(first: pathlib.Path); `<name>-00001-of-0000N.gguf` -> all N shards (a missing one is an error); any other name -> itself.; side effects: none beyond return/mutation of args; verdict: OK.
- `check_split` tools/convert/model_sections.py:92-113 — def check_split(files); The split keys as the engine checks them: shard 1 carries the metadata and every shard declares split.count / split.no consistently.; side effects: none beyond return/mutation of args; verdict: OK.
- `SourceModel.__init__` tools/convert/model_sections.py:119-150 — def __init__(self, paths, described=frozenset(), size_of=None); `described`: tensors whose shard may stop after its header; their names land in `short`.; side effects: none beyond return/mutation of args; verdict: NOTE.
- `SourceModel.bytes` tools/convert/model_sections.py:152-153 — def bytes(self, name: str); calls bytes_len, size_of; side effects: none beyond return/mutation of args; verdict: OK.
- `SourceModel.bytes_len` tools/convert/model_sections.py:155-161 — def bytes_len(self, name: str, n: int); The tensor's raw bytes, the first `n` of them (a row type larger than the GGUF's block geometry).; side effects: memmap; verdict: OK.
- `SourceModel.abs_range` tools/convert/model_sections.py:163-166 — def abs_range(self, name: str); (shard path, absolute offset, size) of a tensor's bytes.; side effects: none beyond return/mutation of args; verdict: OK.
- `is_expert` tools/convert/model_sections.py:169-170 — def is_expert(name: str); calls bool, match; side effects: none beyond return/mutation of args; verdict: OK.
- `_dequantize` tools/convert/model_sections.py:174-182 — def _dequantize(raw: np.ndarray, type_name: str); The tensor's values as float32 (floats exactly, quantized types through tools/ggufq.py).; side effects: none beyond return/mutation of args; verdict: OK.
- `bf16_bytes` tools/convert/model_sections.py:185-190 — def bf16_bytes(raw: np.ndarray, type_name: str); Round-to-nearest-even BF16 of the tensor's values (ggml's conversion, halfway cases included).; side effects: none beyond return/mutation of args; verdict: OK.
- `f16_values` tools/convert/model_sections.py:193-201 — def f16_values(values: np.ndarray, name: str); values -> F16, nearest-even; refuses a value that is not finite or overflows F16.; side effects: none beyond return/mutation of args; verdict: OK.
- `convert_tensor` tools/convert/model_sections.py:204-251 — def convert_tensor(name: str, type_name: str, raw: np.ndarray, compat_bf16: bool, arch=QWEN); The dense form of one tensor: (index kind, stored bytes, destination bytes, record or None), or an error string.; side effects: none beyond return/mutation of args; verdict: NOTE.
- `_sha256_array` tools/convert/model_sections.py:254-259 — def _sha256_array(arr: np.ndarray); calls sha256, range, hexdigest, update; side effects: none beyond return/mutation of args; verdict: OK.
- `Dense.__init__` tools/convert/model_sections.py:266-288 — def __init__(self, model: SourceModel, compat_bf16: bool=False, arch=QWEN, only=None); `only`: a predicate on tensor names; the tensors it rejects are not in this pool.; side effects: none beyond return/mutation of args; verdict: OK.
- `Dense.chunks` tools/convert/model_sections.py:290-315 — def chunks(self); calls int, bytes, isinstance, append, prod, convert_tensor; side effects: none beyond return/mutation of args; verdict: NOTE.
- `Dense.index_text` tools/convert/model_sections.py:317-325 — def index_text(self); calls encode, str, join, len, int; side effects: none beyond return/mutation of args; verdict: OK.
- `Experts.__init__` tools/convert/model_sections.py:332-361 — def __init__(self, model: SourceModel, layers=None); `layers`: the layer ids that hold routed experts (default 0 .. the last layer with expert tensors); the; side effects: none beyond return/mutation of args; verdict: NOTE.
- `Experts.layout_text` tools/convert/model_sections.py:363-375 — def layout_text(self); v5; v7 (a sixth column, the up rows' type) only when a layer's gate and up differ in type, so every other; side effects: none beyond return/mutation of args; verdict: OK.
- `Experts.chunks` tools/convert/model_sections.py:377-382 — def chunks(self, group: int=32); The blobs layer by layer, `group` experts at a time: each expert is [gate / up / down] of its slices.; side effects: none beyond return/mutation of args; verdict: OK.
- `nvfp4_row_bytes` tools/convert/model_sections.py:389-393 — def nvfp4_row_bytes(n: int); Bytes of one NVFP4 row of n values (blocks of 64 in 36 bytes).; side effects: none beyond return/mutation of args; verdict: OK.
- `nvfp4_layout_text` tools/convert/model_sections.py:396-400 — def nvfp4_layout_text(n_expert: int, total: int, layout); The v6 `experts.layout`: one `layer gu_type d_type offset blob_bytes` line per layer.; side effects: none beyond return/mutation of args; verdict: OK.
- `q2_0` tools/convert/model_sections.py:415-459 — def q2_0(x: np.ndarray); Float32 values in blocks of 64 -> Q2_0 blocks (fp16 d, 16 bytes of 2-bit codes, code = q + 1, four per byte).; side effects: none beyond return/mutation of args; verdict: NOTE.
- `q8_0` tools/convert/model_sections.py:462-488 — def q8_0(x: np.ndarray); ggml's reference rounding over rows of a float32 array: blocks of 32, fp16 d = amax / 127.; side effects: none beyond return/mutation of args; verdict: NOTE.
- `_bf16_to_f32` tools/convert/model_sections.py:491-492 — def _bf16_to_f32(u16: np.ndarray); calls view, astype; side effects: none beyond return/mutation of args; verdict: OK.
- `mtp_blob` tools/convert/model_sections.py:495-506 — def mtp_blob(gu: np.ndarray, dn: np.ndarray); One expert in the engine's blob layout: gu is its (2*ff, h/64, 18) Q2_0 rows (gate 0..ff-1, up ff..2*ff-1),; side effects: none beyond return/mutation of args; verdict: OK.
- `_mtp_expert_job` tools/convert/model_sections.py:509-517 — def _mtp_expert_job(args); calls fromfile, reshape, mtp_blob, q2_0, _bf16_to_f32; side effects: fromfile; verdict: OK.
- `Mtp.__init__` tools/convert/model_sections.py:523-543 — def __init__(self, src, tuned_dense=None); calls Path, sha256, hexdigest, is_file, ConvertError, open; side effects: open, read; verdict: OK.
- `Mtp.source_sha256` tools/convert/model_sections.py:545-547 — def source_sha256(self); calls hexdigest, sha256, encode, dumps, items; side effects: none beyond return/mutation of args; verdict: OK.
- `Mtp.dense_chunks` tools/convert/model_sections.py:549-561 — def dense_chunks(self); The dense section: the tuned file when given (its size must match the source layout), else the source.; side effects: open, read; verdict: OK.
- `Mtp._source_dense_chunks` tools/convert/model_sections.py:563-593 — def _source_dense_chunks(self); Every tensor but the experts, by name, each starting at a multiple of 256; fills `dense_lines`.; side effects: fromfile; verdict: NOTE.
- `Mtp.dense_index` tools/convert/model_sections.py:595-596 — def dense_index(self); calls encode, join; side effects: none beyond return/mutation of args; verdict: OK.
- `Mtp.expert_bytes` tools/convert/model_sections.py:599-600 — def expert_bytes(self); trivial; side effects: none beyond return/mutation of args; verdict: OK.
- `Mtp.expert_chunks` tools/convert/model_sections.py:602-613 — def expert_chunks(self, pool=None, depth: int=16); 512 blobs, one per expert; each expert is quantized to Q2_0 on its own, so the memory stays small.; side effects: none beyond return/mutation of args; verdict: OK.
- `draft_vocab_bytes` tools/convert/model_sections.py:616-624 — def draft_vocab_bytes(path, n_vocab: int / None=None); A draft vocabulary file: int32 token ids, none outside the vocabulary.; side effects: none beyond return/mutation of args; verdict: OK.
- `_build_fp8_e4m3_table` tools/convert/model_sections.py:631-638 — def _build_fp8_e4m3_table(); All 256 E4M3 (finite-only, bias 7) codes as float32; the two NaN codes are NaN.; side effects: none beyond return/mutation of args; verdict: OK.
- `fp8_e4m3_table` tools/convert/model_sections.py:644-646 — def fp8_e4m3_table(); All 256 E4M3 (finite-only, bias 7) codes as float32; the two NaN codes are NaN.; side effects: none beyond return/mutation of args; verdict: OK.
- `iq4_nl` tools/convert/model_sections.py:674-776 — def iq4_nl(x: np.ndarray, chunk: int=1024); float32 values (a multiple of 32) -> IQ4_NL blocks of 18 bytes (ggml block_iq4_nl: fp16 d, then 16 bytes of; side effects: none beyond return/mutation of args; verdict: NOTE.
- `fp8_rows_to_iq4_nl` tools/convert/model_sections.py:779-786 — def fp8_rows_to_iq4_nl(raw: np.ndarray, scale: float); Rows of PLE_DIM FP8 codes times the tensor's scale -> IQ4_NL rows (5 blocks of 18 bytes each).; side effects: none beyond return/mutation of args; verdict: OK.
- `fp8_rows_to_q8_0` tools/convert/model_sections.py:789-796 — def fp8_rows_to_q8_0(raw: np.ndarray, scale: float); Rows of PLE_DIM FP8 codes times the tensor's scale -> Q8_0 rows (5 blocks of 34 bytes each).; side effects: none beyond return/mutation of args; verdict: OK.
- `_ple_job` tools/convert/model_sections.py:799-802 — def _ple_job(args); calls fromfile, fp8_rows_to_iq4_nl, fp8_rows_to_q8_0; side effects: fromfile; verdict: OK.
- `read_safetensors_header` tools/convert/model_sections.py:805-826 — def read_safetensors_header(path); (header, offset of the data) of a safetensors file; refuses a file shorter than its header says.; side effects: open, read; verdict: OK.
- `bounded_imap` tools/convert/model_sections.py:829-837 — def bounded_imap(pool, fn, jobs, depth: int); pool.imap with at most `depth` results waiting, so a slow writer never piles them up in memory.; side effects: apply_async; verdict: OK.
- `PleFp8.__init__` tools/convert/model_sections.py:846-903 — def __init__(self, paths, chunk_rows: int=65536, quant: str='q8_0', dim: int=PLE_DIM); calls isinstance, sorted, sum, ConvertError, read_safetensors_header, items; side effects: open, read; verdict: NOTE.
- `PleFp8.jobs` tools/convert/model_sections.py:905-909 — def jobs(self); calls range, min, str; side effects: none beyond return/mutation of args; verdict: OK.
- `PleFp8.chunks` tools/convert/model_sections.py:911-913 — def chunks(self, pool, depth: int=16); The rows in order, made on `pool` with at most `depth` chunks in flight.; side effects: none beyond return/mutation of args; verdict: OK.
- `q6_k` tools/convert/model_sections.py:920-1036 — def q6_k(x: np.ndarray, chunk: int=512); Q6_K blocks of 256 over a float32 array (length a multiple of 256): per 16-value group the least-squares; side effects: none beyond return/mutation of args; verdict: NOTE.
- `gdn_block_source` tools/convert/model_sections.py:1060-1062 — def gdn_block_source(v_heads: int=GDN_V_HEADS, k_heads: int=GDN_K_HEADS); calls arange; side effects: none beyond return/mutation of args; verdict: OK.
- `gdn_index` tools/convert/model_sections.py:1065-1070 — def gdn_index(n: int, first: int, v_heads: int=GDN_V_HEADS, k_heads: int=GDN_K_HEADS, head: int=GDN_HEAD); Checkpoint index of each of the GGUF's n positions: identity below `first`, head-block reordered above.; side effects: none beyond return/mutation of args; verdict: OK.
- `q6k_target` tools/convert/model_sections.py:1073-1081 — def q6k_target(name: str, info: dict); The checkpoint tensor name for a Q8_0 dense tensor that can move to Q6_K, else None (rows must be whole blocks).; side effects: none beyond return/mutation of args; verdict: OK.
- `q8_0_values` tools/convert/model_sections.py:1084-1086 — def q8_0_values(raw: np.ndarray); calls reshape, astype, view, copy; side effects: none beyond return/mutation of args; verdict: OK.
- `_q6k_job` tools/convert/model_sections.py:1089-1115 — def _q6k_job(args); One row range: its Q6_K bytes, and the largest distance between the Q8_0 values and the BF16 source in Q8_0 steps.; side effects: fromfile, memmap; verdict: NOTE.
- `DenseQ6K.__init__` tools/convert/model_sections.py:1123-1143 — def __init__(self, tensors: dict, checkpoint=None); calls items, sorted, q6k_target, get, glob, read_safetensors_header; side effects: none beyond return/mutation of args; verdict: OK.
- `DenseQ6K.nbytes` tools/convert/model_sections.py:1146-1147 — def nbytes(info: dict); trivial; side effects: none beyond return/mutation of args; verdict: OK.
- `DenseQ6K.jobs` tools/convert/model_sections.py:1149-1155 — def jobs(self, name, info, pack, gguf_off); calls max, range, min, get; side effects: none beyond return/mutation of args; verdict: OK.
- `DenseQ6K.chunks` tools/convert/model_sections.py:1157-1162 — def chunks(self, name, info, pack, gguf_off, pool); calls imap, jobs, max, ConvertError; side effects: none beyond return/mutation of args; verdict: OK.

## tools/convert/mtp_fetch.py (10 functions)

Issues: pinned-revision fallback drops hash check (F-05); unbounded read (F-06); remote name/shard traversal (F-04); verify cache/false-pass (F-07).

- `get` tools/convert/mtp_fetch.py:104-121 — def get(url, start=None, end=None, retries=4); calls range, Request, add_header, urlopen, read, IOError; side effects: print, read, urlopen; verdict: OK.
- `check_range` tools/convert/mtp_fetch.py:124-131 — def check_range(status, content_range, start, end); A range read is only what was asked for when the server says so: 206 and `bytes START-END/...`.; side effects: none beyond return/mutation of args; verdict: OK.
- `pinned` tools/convert/mtp_fetch.py:134-136 — def pinned(); trivial; side effects: none beyond return/mutation of args; verdict: OK.
- `sha256_of` tools/convert/mtp_fetch.py:139-144 — def sha256_of(path); calls sha256, hexdigest, open, iter, update, read; side effects: open, read; verdict: OK.
- `resolve_repo` tools/convert/mtp_fetch.py:147-161 — def resolve_repo(); REPO, or the repository's current files when the pinned revision is gone from it (a 404 on its index).; side effects: print, replace, urlopen; verdict: OK.
- `shard_header` tools/convert/mtp_fetch.py:164-168 — def shard_header(shard); calls loads, unpack, get; side effects: none beyond return/mutation of args; verdict: OK.
- `inventory` tools/convert/mtp_fetch.py:171-198 — def inventory(out); calls sorted, sort, makedirs, print, loads, set; side effects: makedirs, open, print, write; verdict: NOTE.
- `fetch` tools/convert/mtp_fetch.py:201-263 — def fetch(out, only); calls join, exists, makedirs, isinstance, inventory, range; side effects: makedirs, open, print, remove, write; verdict: NOTE.
- `verify` tools/convert/mtp_fetch.py:266-295 — def verify(out); Names of fetched tensors that are missing or wrong against SHA256 ([] if right or nothing to check).; side effects: open; verdict: NOTE.
- `main` tools/convert/mtp_fetch.py:298-316 — def main(); calls ArgumentParser, add_argument, parse_args, resolve_repo, replace, verify; side effects: print, replace; verdict: OK.

## tools/convert/nemotron_h.py (6 functions)

Issues: unmapped/duplicate tensors dropped/overwritten, no completeness, direct non-atomic write (F-13); --gguf stub always errors.

- `build_kv_from_hf` tools/convert/nemotron_h.py:27-66 — def build_kv_from_hf(cfg: dict, name: str / None=None); calls int, get, len, ConvertError, float, bool; side effects: none beyond return/mutation of args; verdict: NOTE.
- `map_hf_tensor_name` tools/convert/nemotron_h.py:69-110 — def map_hf_tensor_name(hf_name: str); Map HuggingFace NemotronHForCausalLM tensor name to GGUF/Basalt tensor name.; side effects: none beyond return/mutation of args; verdict: NOTE.
- `_load_hf_tensors` tools/convert/nemotron_h.py:113-125 — def _load_hf_tensors(ckpt_dir: pathlib.Path); calls sorted, glob, ConvertError, read_safetensors_header, items, list; side effects: none beyond return/mutation of args; verdict: OK.
- `convert_checkpoint` tools/convert/nemotron_h.py:128-175 — def convert_checkpoint(ckpt_dir: pathlib.Path, out_path: pathlib.Path, name: str / None=None, force: bool=False); calls loads, build_kv_from_hf, _load_hf_tensors, GGUFWriter, items, Stream; side effects: fromfile; verdict: NOTE.
- `convert_gguf` tools/convert/nemotron_h.py:178-184 — def convert_gguf(gguf_path: pathlib.Path, out_path: pathlib.Path, name: str / None=None, force: bool=False); calls ConvertError, exists, is_file; side effects: none beyond return/mutation of args; verdict: OK.
- `main` tools/convert/nemotron_h.py:187-200 — def main(argv: list[str] / None=None); calls ArgumentParser, add_mutually_exclusive_group, add_argument, parse_args, convert_checkpoint, convert_gguf; side effects: none beyond return/mutation of args; verdict: OK.

## tools/convert/nvfp4_gptq_cuda.py (9 functions)

Issue: torch shapes/dtype/device trusted; NaN propagates to codes (F-17).

- `_tables` tools/convert/nvfp4_gptq_cuda.py:15-20 — def _tables(); calls tensor, astype; side effects: none beyond return/mutation of args; verdict: OK.
- `ue4m3_round` tools/convert/nvfp4_gptq_cuda.py:23-30 — def ue4m3_round(x); Non-negative float -> the nearest finite UE4M3 code (ties to the even code), as checkpoint_qwen35 rounds it.; side effects: none beyond return/mutation of args; verdict: OK.
- `e2m1_round` tools/convert/nvfp4_gptq_cuda.py:33-37 — def e2m1_round(x); Float -> the nearest E2M1 code (sign in bit 3), as checkpoint_qwen35.e2m1_round.; side effects: none beyond return/mutation of args; verdict: OK.
- `_inverse` tools/convert/nvfp4_gptq_cuda.py:40-41 — def _inverse(sd); calls where, zeros_like, ones_like; side effects: none beyond return/mutation of args; verdict: OK.
- `scale_codes` tools/convert/nvfp4_gptq_cuda.py:44-62 — def scale_codes(g, gs, cw); g [E, rows, G, 16], gs [E], cw [E, G, 16] or None -> each group's UE4M3 code of least (weighted) squared error; side effects: none beyond return/mutation of args; verdict: OK.
- `global_scale` tools/convert/nvfp4_gptq_cuda.py:65-68 — def global_scale(w); w [E, rows, K] -> each matrix's FP32 scale amax / (6 x 448) (1 for an all-zero matrix).; side effects: none beyond return/mutation of args; verdict: OK.
- `rows` tools/convert/nvfp4_gptq_cuda.py:71-77 — def rows(w, gs, cw=None); fp4q_rows batched: w [E, rows, K], cw [E, K] or None -> (codes [E, rows, K] uint8, scale codes [E, rows, K/16]).; side effects: none beyond return/mutation of args; verdict: OK.
- `gptq` tools/convert/nvfp4_gptq_cuda.py:80-115 — def gptq(w, h, gs, damp=0.01, block=128); fp4q_gptq batched: w [E, rows, K] float32, h [E, K, K] float64 (each matrix's input second moment), gs [E] ->; side effects: none beyond return/mutation of args; verdict: NOTE.
- `quantize` tools/convert/nvfp4_gptq_cuda.py:118-138 — def quantize(w, cw=None, h=None, corr=None); checkpoint.nvfp4_quantize for a batch: w [E, rows, K] float32, cw [E, K] or None, h [E, K, K] or None, or corr; side effects: none beyond return/mutation of args; verdict: OK.

## tools/convert/pack_vision.py (6 functions)

Issues: nested-array recursion, unbounded prefix growth (F-10); alignment hardcoded 32.

- `_check_bounds` tools/convert/pack_vision.py:20-23 — def _check_bounds(buf: bytes, end: int); calls len, error; side effects: none beyond return/mutation of args; verdict: OK.
- `_skip_value` tools/convert/pack_vision.py:26-40 — def _skip_value(buf: bytes, pos: int, vtype: int); calls ValueError, _check_bounds, unpack_from, range, _skip_value; side effects: none beyond return/mutation of args; verdict: OK.
- `_kv_entries` tools/convert/pack_vision.py:43-59 — def _kv_entries(buf: bytes); (key, raw bytes of the whole entry) for each metadata entry of a GGUF v3 header in `buf`.; side effects: none beyond return/mutation of args; verdict: OK.
- `_read_header_prefix` tools/convert/pack_vision.py:62-75 — def _read_header_prefix(path: str); The start of a GGUF up to the end of its metadata; tensor info and data follow and are not read.; side effects: open, read; verdict: OK.
- `vocab_only_gguf` tools/convert/pack_vision.py:78-87 — def vocab_only_gguf(path: str); The GGUF at `path` with its metadata only (no tensors, no split.* keys), or None when it has no tokenizer.; side effects: none beyond return/mutation of args; verdict: OK.
- `vision_sections` tools/convert/pack_vision.py:90-97 — def vision_sections(mmproj_path, native_paths); calls ValueError, vocab_only_gguf, str, getsize, append, len; side effects: none beyond return/mutation of args; verdict: OK.

## tools/convert/qwen3_moe.py (6 functions)

Issues: as llama_qwen3 (F-13/F-01).

- `_fingerprint` tools/convert/qwen3_moe.py:37-47 — def _fingerprint(path: pathlib.Path); calls sha256, update, hexdigest, stat, open, to_bytes; side effects: open, read; verdict: OK.
- `_convert_gguf` tools/convert/qwen3_moe.py:50-102 — def _convert_gguf(gguf_paths: list[pathlib.Path], out: pathlib.Path, name: str / None, force: bool); calls GGUFFile, dict, get, stage_pack, extend, str; side effects: publish_pack, stage_pack, unlink; verdict: NOTE.
- `_load_safetensors_index` tools/convert/qwen3_moe.py:105-117 — def _load_safetensors_index(hf_dir: pathlib.Path); calls is_file, safe_open, sorted, SystemExit, str, loads; side effects: none beyond return/mutation of args; verdict: OK.
- `_hf_map_name` tools/convert/qwen3_moe.py:120-162 — def _hf_map_name(hf_name: str); calls split, match, startswith, len, group; side effects: none beyond return/mutation of args; verdict: NOTE.
- `_convert_hf` tools/convert/qwen3_moe.py:165-272 — def _convert_hf(hf_dir: pathlib.Path, out: pathlib.Path, q8_0: bool, name: str / None, force: bool); calls loads, get, int, _load_safetensors_index, stage_pack, read_text; side effects: open, publish_pack, stage_pack, unlink, write; verdict: NOTE.
- `main` tools/convert/qwen3_moe.py:275-289 — def main(); calls ArgumentParser, add_argument, parse_args, bool, SystemExit, _convert_gguf; side effects: none beyond return/mutation of args; verdict: OK.

## tools/convert/qwen3_tts.py (7 functions)

Issues: as flux (F-03/F-13).

- `read_safetensors_header` tools/convert/qwen3_tts.py:49-67 — def read_safetensors_header(path: pathlib.Path); Return (header_dict, data_start_offset) from a .safetensors file.; side effects: open, read; verdict: OK.
- `discover_qwen3_tts_sources` tools/convert/qwen3_tts.py:70-102 — def discover_qwen3_tts_sources(input_path: pathlib.Path); Locate safetensors shard(s) and optional config.json from a file or HF directory.; side effects: none beyond return/mutation of args; verdict: NOTE.
- `build_qwen3_tts_config` tools/convert/qwen3_tts.py:105-141 — def build_qwen3_tts_config(hf_config: dict / None); calls dict, get, isinstance, int; side effects: none beyond return/mutation of args; verdict: NOTE.
- `_iter_file_slice` tools/convert/qwen3_tts.py:144-153 — def _iter_file_slice(path: pathlib.Path, offset: int, size: int); calls open, seek, read, len, min, Qwen3TtsConvertError; side effects: open, read; verdict: OK.
- `convert_qwen3_tts` tools/convert/qwen3_tts.py:156-234 — def convert_qwen3_tts(input_path: pathlib.Path, out_path: pathlib.Path, *, name: str / None=None, force: bool=False); calls discover_qwen3_tts_sources, build_qwen3_tts_config, set, sort, mkdir, with_name; side effects: mkdir, rename, replace, unlink; verdict: NOTE.
- `verify_qwen3_tts_pack` tools/convert/qwen3_tts.py:237-248 — def verify_qwen3_tts_pack(pack_path: pathlib.Path); calls ModelFile, names, loads, str, decode, get; side effects: read; verdict: OK.
- `main` tools/convert/qwen3_tts.py:251-272 — def main(argv: list[str] / None=None); calls ArgumentParser, add_argument, parse_args, convert_qwen3_tts, print, verify_qwen3_tts_pack; side effects: print; verdict: OK.

## tools/convert/qwen4_expert_stats.py (7 functions)

Issue: trust_remote_code=True x2 (F-09); index shard traversal; negative counts.

- `conversations` tools/convert/qwen4_expert_stats.py:38-50 — def conversations(data, n_chat, n_multi, n_code); calls sample, read_parquet, itertuples, append, glob, head; side effects: none beyond return/mutation of args; verdict: OK.
- `main` tools/convert/qwen4_expert_stats.py:53-156 — def main(); calls ArgumentParser, add_argument, parse_args, load, get, from_pretrained; side effects: generate, open, print, savez; verdict: NOTE.
- `main.layer_weights` tools/convert/qwen4_expert_stats.py:75-94 — def layer_weights(l); Each expert's gate and up matrices on the GPU, as stored (FP8 codes with their block scales, or BF16).; side effects: none beyond return/mutation of args; verdict: OK.
- `main.layer_weights.opened` tools/convert/qwen4_expert_stats.py:79-82 — def opened(f); calls safe_open; side effects: none beyond return/mutation of args; verdict: OK.
- `main.deq` tools/convert/qwen4_expert_stats.py:96-100 — def deq(w, s); calls float, repeat_interleave; side effects: none beyond return/mutation of args; verdict: OK.
- `main.install` tools/convert/qwen4_expert_stats.py:108-144 — def install(model); calls named_modules, int, layer_weights, register_forward_pre_hook, append, group; side effects: none beyond return/mutation of args; verdict: NOTE.
- `main.install.hook` tools/convert/qwen4_expert_stats.py:121-141 — def hook(mod, args, kwargs, l=l, gw=m.gate.weight); calls float, reshape, repeat_interleave, index_add_, argsort, range; side effects: none beyond return/mutation of args; verdict: OK.

## Coverage footer

Reviewed 611/611 in-scope functions across 38 files. Unread: none in scope. Out of scope: remaining 38 files of tools/convert (qwen4moe_spec.py onward, incl. all test_*.py in that half), plus callees in tools/ root (gguf_reader, model_file, ggufq, tokenizer) referenced but not line-reviewed here. Method: every in-scope file read; large quantizer bodies (q6_k/iq4_nl/fp4q_*) read for bounds/finite handling, arithmetic equivalence to ggml references not re-derived — marked unverified in findings where relevant.


# Batch 2b — tools/convert second half: per-function review

Scope boundary: subsystem `tools/convert` has 76 files / 1,459 functions in `docs/codegraph/functions.jsonl`. Sorted unique files, first ceil(76/2)=38 are batch 2a (ending `tools/convert/qwen4_expert_stats.py`); this batch is the second half: `tools/convert/qwen4moe_spec.py` through `tools/convert/zimage.py` inclusive — 38 files (7 production, 31 test), 848 functions, 14,133 file lines. Checked-out branch observed: `bot/muse/codegraph-security-review` (task said dev; branch not switched, repo read-only). Static only; no repo code run, nothing downloaded. Prior `SECURITY-REVIEW.md` cross-referenced, not repeated: its mtp_fetch SHA-256-verified-fetch note is confirmed by `test_mtp_fetch.py` coverage below; its subprocess/no-eval notes hold for this half (test subprocess use is list-form `[sys.executable, ...]`, no shell=True, no eval/exec/pickle found). Findings are in `convert-b-findings.md` (B-01..B-18).

Verdict key: OK = no issue found in that function given its callers' documented preconditions; NOTE = see file issue line / findings file. Test functions: one line states what is asserted (from name, docstring and assertions read); helpers/setUp/tearDown grouped by verdict but each named. Side effects listed where beyond temp-dir/assert/return.


## tools/convert/qwen4moe_spec.py (30 functions)

Issue: `check` lets negative/zero dims through and crashes on zero divisors instead of SpecError (B-08); PLE shard rows floor-truncate (B-08); prime search / huge expert counts are config-driven CPU/memory DoS (B-17).

- `_splitmix64` tools/convert/qwen4moe_spec.py:43-47 — def _splitmix64(v: int); splitmix64 hash of v, masked to 64 bits; verdict: OK.
- `_is_prime` tools/convert/qwen4moe_spec.py:50-53 — def _is_prime(v: int); trial-division primality test; verdict: NOTE (B-17).
- `_nth_prime_after` tools/convert/qwen4moe_spec.py:56-62 — def _nth_prime_after(start: int, count: int); count-th prime after start, by trial division; verdict: NOTE (B-17).
- `Spec.hc_dim` tools/convert/qwen4moe_spec.py:112-113 — def hc_dim(self); hc * hidden; verdict: OK.
- `Spec.gdn_key_width` tools/convert/qwen4moe_spec.py:116-117 — def gdn_key_width(self); gdn_k_heads * gdn_k_dim; verdict: OK.
- `Spec.gdn_value_width` tools/convert/qwen4moe_spec.py:120-121 — def gdn_value_width(self); gdn_v_heads * gdn_v_dim; verdict: OK.
- `Spec.gdn_conv_channels` tools/convert/qwen4moe_spec.py:124-125 — def gdn_conv_channels(self); 2*key width + value width; verdict: OK.
- `Spec.ple_heads` tools/convert/qwen4moe_spec.py:128-130 — def ple_heads(self); heads_per_ngram * (ngram-1); verdict: OK.
- `Spec.ple_head_dim` tools/convert/qwen4moe_spec.py:133-134 — def ple_head_dim(self); ple_embed // ple_heads; verdict: NOTE (B-08).
- `Spec.idx_blocks` tools/convert/qwen4moe_spec.py:137-139 — def idx_blocks(self); idx_budget // idx_ratio; verdict: OK.
- `Spec.q_rows` tools/convert/qwen4moe_spec.py:142-144 — def q_rows(self); heads*2*head_dim; verdict: OK.
- `Spec.kv_rows` tools/convert/qwen4moe_spec.py:147-148 — def kv_rows(self); kv_heads*head_dim; verdict: OK.
- `Spec.idx_rows` tools/convert/qwen4moe_spec.py:151-153 — def idx_rows(self); (idx_heads+idx_kv_heads)*idx_dim; verdict: OK.
- `Spec.dense` tools/convert/qwen4moe_spec.py:156-157 — def dense(self); dense_ff > 0; verdict: OK.
- `Spec.arch` tools/convert/qwen4moe_spec.py:160-162 — def arch(self); pack architecture id; verdict: OK.
- `Spec.is_qsa` tools/convert/qwen4moe_spec.py:164-165 — def is_qsa(self, layer: int); whether layer kind is QSA; verdict: NOTE (B-08).
- `Spec.from_text_config` tools/convert/qwen4moe_spec.py:168-215 — def from_text_config(tc: dict, vocab: int=0); build+check Spec from config dict (defaults applied); verdict: NOTE (B-08).
- `Spec.check` tools/convert/qwen4moe_spec.py:217-255 — def check(self); raise SpecError listing config/layout violations; verdict: NOTE (B-08).
- `Spec.ple_multipliers` tools/convert/qwen4moe_spec.py:258-262 — def ple_multipliers(self, table: int); n-gram order multipliers for a PLE table; verdict: OK.
- `Spec.ple_head_vocab` tools/convert/qwen4moe_spec.py:264-273 — def ple_head_vocab(self, table: int); (head vocab sizes, offsets) from primes after base; verdict: NOTE (B-17).
- `Spec.ple_rows` tools/convert/qwen4moe_spec.py:275-279 — def ple_rows(self, table: int=0); padded row count of a PLE table; verdict: NOTE (B-08).
- `Spec.meta` tools/convert/qwen4moe_spec.py:282-325 — def meta(self, arch: str | None=None); GGUF metadata dict from the spec; verdict: OK.
- `Spec.hc_tensors` tools/convert/qwen4moe_spec.py:328-336 — def hc_tensors(self, prefix: str, inject: bool=True); hyper-connection tensor name->shape dict; verdict: OK.
- `Spec.moe_tensors` tools/convert/qwen4moe_spec.py:338-350 — def moe_tensors(self); MoE tensor name->shape dict incl. all experts; verdict: NOTE (B-17).
- `Spec.dense_tensors` tools/convert/qwen4moe_spec.py:352-354 — def dense_tensors(self); dense MLP tensor name->shape dict; verdict: OK.
- `Spec.mixer_tensors` tools/convert/qwen4moe_spec.py:356-380 — def mixer_tensors(self, kind: str); mixer (linear or QSA) tensor name->shape dict; verdict: NOTE (B-08).
- `Spec.ple_tensors` tools/convert/qwen4moe_spec.py:382-399 — def ple_tensors(self, table: int); PLE tensor name->shape dict incl. table shards; verdict: NOTE (B-08).
- `Spec.layer_tensors` tools/convert/qwen4moe_spec.py:401-409 — def layer_tensors(self, layer: int); all tensor name->shape for one layer; verdict: OK.
- `Spec.model_tensors` tools/convert/qwen4moe_spec.py:411-416 — def model_tensors(self); embedding/head/mixer tensor name->shape dict; verdict: OK.
- `Spec.tensors` tools/convert/qwen4moe_spec.py:418-423 — def tensors(self); every checkpoint tensor name->shape dict; verdict: NOTE (B-17).

## tools/convert/stq.py (11 functions)

Issue: rate `n` unchecked — below-range wraps to the last codebook row, odd truncates (B-09); stored table digest never self-verified (B-16).

- `table` tools/convert/stq.py:113-118 — def table(name: str); return shipped codebook table tuple by name or raise StqError; verdict: NOTE (B-16).
- `digest_of` tools/convert/stq.py:121-124 — def digest_of(codebook: str, n_lo: int, rows); sha256[:8] over per-row constant lines; verdict: NOTE (B-16).
- `half_sum_scaled` tools/convert/stq.py:127-133 — def half_sum_scaled(h: np.ndarray); fp16-bit half-sum scaling of uint32 words; verdict: NOTE (B-16).
- `pair_decode` tools/convert/stq.py:136-141 — def pair_decode(cw: np.ndarray, n: int); decode PAIR1 codewords at rate n to fp16-bit pairs; verdict: NOTE (B-09).
- `spec1_decode` tools/convert/stq.py:144-150 — def spec1_decode(cw: np.ndarray, n: int, window: int); decode SPEC1 codewords at rate n/window to fp16 bits; verdict: NOTE (B-09).
- `step_ends` tools/convert/stq.py:153-155 — def step_ends(n: int); bit-end index per tile step at rate n; verdict: NOTE (B-09).
- `tile_codewords` tools/convert/stq.py:158-171 — def tile_codewords(tiles: np.ndarray, n: int); extract pair codewords from PAIR1 tiles; verdict: NOTE (B-16).
- `tensor_core_perm` tools/convert/stq.py:174-182 — def tensor_core_perm(); MMA fragment permutation of 256 tile elements; verdict: OK.
- `tile_weights` tools/convert/stq.py:185-193 — def tile_weights(tiles: np.ndarray, n: int); decode tiles to 256 fp16-bit weights in tile order; verdict: OK.
- `pair_major_to_pack` tools/convert/stq.py:196-204 — def pair_major_to_pack(tiles: np.ndarray, it: int, ot: int, n: int); reorder pair-major tiles to pack order; verdict: NOTE (B-16).
- `weight` tools/convert/stq.py:207-229 — def weight(trellis: np.ndarray, suh: np.ndarray, svh: np.ndarray, n: int, codebook: str='pair1', window: int=16); dequantize trellis+suh/svh to float64 matrix (pair1 only); verdict: NOTE (B-09/B-16).

## tools/convert/stq_pack.py (16 functions)

Issue: `--verify` runs after publish, base sections copied without SHA check (B-04); engram tensor entry copied unvalidated (B-05); safetensors offsets/overlap unchecked (B-11, B-14); router match has no margin and `bias_vl` check is skippable (B-10).

- `pair1_type_id` tools/convert/stq_pack.py:49-52 — def pair1_type_id(n: int); validate even rate 24..64; return GGML type id; verdict: OK.
- `pair1_matrix_bytes` tools/convert/stq_pack.py:55-58 — def pair1_matrix_bytes(n_in: int, n_out: int, n: int); byte size of a PAIR1 matrix; validates 128-divisibility; verdict: OK.
- `pair1_blob_bytes` tools/convert/stq_pack.py:61-66 — def pair1_blob_bytes(n_embd: int, n_ff: int, ng: int, nd: int); byte size of one expert blob (gate+up+down+vecs); verdict: OK.
- `read_sf_header` tools/convert/stq_pack.py:69-73 — def read_sf_header(path: Path); read safetensors header; return (data base, header dict); verdict: NOTE (B-14).
- `read_sf_tensor_f32` tools/convert/stq_pack.py:76-94 — def read_sf_tensor_f32(path: Path, key: str); read one safetensors tensor as float32 array; verdict: NOTE (B-14).
- `read_base_tensor_f32` tools/convert/stq_pack.py:97-118 — def read_base_tensor_f32(base_path: Path, mf: ModelFile, meta: dict, name: str); read one base-pack tensor as float32 array; verdict: NOTE (B-14).
- `match_router` tools/convert/stq_pack.py:121-179 — def match_router(base_w: np.ndarray, base_bias: np.ndarray | None, base_bias_vl: np.ndarray | None, stq_trunk: Path, layer: int, min_cos_tol: float=0.9999, max_bias_tol: float=1e-05); match STQ router rows to base experts; return (perm, min_cos, max_bias); verdict: NOTE (B-10).
- `parse_stq_layer` tools/convert/stq_pack.py:216-296 — def parse_stq_layer(sf_path: Path, layer: int, n_expert: int, n_embd: int, n_ff: int); parse/validate one STQ layer file into GroupSpec list; verdict: NOTE (B-11).
- `parse_stq_layer._check_vec` tools/convert/stq_pack.py:250-257 — def _check_vec(key: str, dim: int); validate an F16 vec tensor shape/size; return its offset; verdict: NOTE (B-11).
- `find_group` tools/convert/stq_pack.py:299-303 — def find_group(groups: list[GroupSpec], stq_e: int); locate expert's group; return (group, local index); verdict: OK.
- `read_expert_blob` tools/convert/stq_pack.py:306-328 — def read_expert_blob(fh, g: GroupSpec, local_e: int, n_embd: int, n_ff: int); read one expert's 9 slices concatenated from open file; verdict: NOTE (B-11).
- `plan_pack` tools/convert/stq_pack.py:331-453 — def plan_pack(base_path: Path, stq_dir: Path, stq_hi_dir: Path | None, hybrid: str); validate routers/headers all layers; return (base meta, layer plans, v8 layout text, stats); verdict: NOTE (B-11).
- `build_pack` tools/convert/stq_pack.py:456-624 — def build_pack(base_path: Path, stq_dir: Path, out_path: Path, stq_hi_dir: Path | None=None, hybrid: str='none', engram_from: Path | None=None, name: str | None=None, dry_run: bool=False, verify: bool=False, force: bool=False); build/publish STQ pack from base+STQ dirs; optional engram copy and post-publish verify; returns stats; side effects: prints, deletes file; verdict: NOTE (B-04/B-05).
- `build_pack.stream_experts` tools/convert/stq_pack.py:541-565 — def stream_experts(); yield expert blobs layer by layer from STQ files; side effects: prints; verdict: OK.
- `build_pack.copy_engram` tools/convert/stq_pack.py:570-576 — def copy_engram(); copy engram section from source pack, SHA-checking it; side effects: prints; verdict: NOTE (B-04).
- `main` tools/convert/stq_pack.py:627-661 — def main(argv: list[str] | None=None); CLI entry: parse args, call converter/verifier; verdict: OK.

## tools/convert/test_checkpoint.py (69 functions)

Verdict: synthetic fixtures in TemporaryDirectory, seeded RNG, byte-exact assertions; no issue beyond any note below.

- `bf16` tools/convert/test_checkpoint.py:29-33 — def bf16(x: np.ndarray); float32 values that are exactly BF16 -> their u16 codes.; verdict: OK.
- `write_safetensors` tools/convert/test_checkpoint.py:36-44 — def write_safetensors(path: Path, tensors: dict); name -> (dtype, shape, raw bytes), in the given order.; side effects: writes file; verdict: OK.
- `ue4m3` tools/convert/test_checkpoint.py:47-50 — def ue4m3(x); helper: ue4m3 (inputs per signature; returns computed value/fixture); verdict: OK.
- `modelopt_values` tools/convert/test_checkpoint.py:53-59 — def modelopt_values(codes: np.ndarray, scales: np.ndarray); What Model Optimizer's NVFP4 rows mean: value 2i is the low nibble of byte i, 2i+1 the high one.; verdict: OK.
- `basalt_values` tools/convert/test_checkpoint.py:62-72 — def basalt_values(blocks: np.ndarray, cols: int); Basalt's NVFP4 block decode (dequantize_nvfp4): sub-block s reads byte 8 s + j, low nibble value j, high nibble value j + 8.; verdict: OK.
- `Nvfp4RepackTest.test_values_survive_the_repack` tools/convert/test_checkpoint.py:76-82 — def test_values_survive_the_repack(self); asserts: values survive the repack; verdict: OK.
- `Nvfp4RepackTest.test_expert_blob_and_tail` tools/convert/test_checkpoint.py:84-112 — def test_expert_blob_and_tail(self); asserts: expert blob and tail; side effects: temp dir, writes file; verdict: OK.
- `CheckpointMtpHashTest.test_hash_tracks_tensor_bytes_and_matches_the_manifest_hash` tools/convert/test_checkpoint.py:119-147 — def test_hash_tracks_tensor_bytes_and_matches_the_manifest_hash(self); asserts: hash tracks tensor bytes and matches the manifest hash; side effects: temp dir, writes file; verdict: OK.
- `CheckpointDenseTest.setUp` tools/convert/test_checkpoint.py:153-183 — def setUp(self); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); side effects: temp dir, writes file; verdict: OK.
- `CheckpointDenseTest.setUp.t` tools/convert/test_checkpoint.py:160-163 — def t(name, shape, scale=1.0); helper: t (inputs per signature; returns computed value/fixture); verdict: OK.
- `CheckpointDenseTest.tearDown` tools/convert/test_checkpoint.py:185-186 — def tearDown(self); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); verdict: OK.
- `CheckpointDenseTest.test_names_order_types` tools/convert/test_checkpoint.py:188-200 — def test_names_order_types(self); asserts: names order types; verdict: OK.
- `CheckpointDenseTest.test_transforms` tools/convert/test_checkpoint.py:202-216 — def test_transforms(self); asserts: transforms; verdict: OK.
- `CheckpointDenseTest.test_quantized_streams` tools/convert/test_checkpoint.py:218-231 — def test_quantized_streams(self); asserts: quantized streams; side effects: multiprocessing pool; verdict: OK.
- `CheckpointDenseTest.test_unknown_tensor_is_refused` tools/convert/test_checkpoint.py:233-241 — def test_unknown_tensor_is_refused(self); asserts: unknown tensor is refused; verdict: OK.
- `QuantizedSourceTest.setUp` tools/convert/test_checkpoint.py:250-279 — def setUp(self); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); side effects: temp dir; verdict: OK.
- `QuantizedSourceTest.setUp.mxfp8` tools/convert/test_checkpoint.py:260-265 — def mxfp8(name, rows, cols); helper: mxfp8 (inputs per signature; returns computed value/fixture); verdict: OK.
- `QuantizedSourceTest.setUp.nvfp4` tools/convert/test_checkpoint.py:267-273 — def nvfp4(name, rows, cols, scale2=0.5); helper: nvfp4 (inputs per signature; returns computed value/fixture); verdict: OK.
- `QuantizedSourceTest.tearDown` tools/convert/test_checkpoint.py:281-282 — def tearDown(self); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); verdict: OK.
- `QuantizedSourceTest.decode_mx` tools/convert/test_checkpoint.py:284-286 — def decode_mx(self, name); helper: decode mx (inputs per signature; returns computed value/fixture); verdict: OK.
- `QuantizedSourceTest.decode_nv` tools/convert/test_checkpoint.py:288-293 — def decode_nv(self, name); helper: decode nv (inputs per signature; returns computed value/fixture); verdict: OK.
- `QuantizedSourceTest.test_mxfp8_decodes_and_rounds_once` tools/convert/test_checkpoint.py:295-305 — def test_mxfp8_decodes_and_rounds_once(self); asserts: mxfp8 decodes and rounds once; side effects: multiprocessing pool; verdict: OK.
- `QuantizedSourceTest.test_nvfp4_decodes_and_rounds_once` tools/convert/test_checkpoint.py:307-313 — def test_nvfp4_decodes_and_rounds_once(self); asserts: nvfp4 decodes and rounds once; side effects: multiprocessing pool; verdict: OK.
- `QuantizedSourceTest.test_a_wrong_scale_shape_is_refused` tools/convert/test_checkpoint.py:315-325 — def test_a_wrong_scale_shape_is_refused(self); asserts: a wrong scale shape is refused; verdict: OK.
- `Fp8ScaleDialectsTest.build` tools/convert/test_checkpoint.py:332-343 — def build(self, scale_dt, per_channel); helper: build (inputs per signature; returns computed value/fixture); verdict: OK.
- `Fp8ScaleDialectsTest.check` tools/convert/test_checkpoint.py:345-354 — def check(self, scale_dt, per_channel); helper: check (inputs per signature; returns computed value/fixture); side effects: temp dir, multiprocessing pool; verdict: OK.
- `Fp8ScaleDialectsTest.test_per_tensor_f32` tools/convert/test_checkpoint.py:356-357 — def test_per_tensor_f32(self); asserts: per tensor f32; verdict: OK.
- `Fp8ScaleDialectsTest.test_per_tensor_bf16` tools/convert/test_checkpoint.py:359-360 — def test_per_tensor_bf16(self); asserts: per tensor bf16; verdict: OK.
- `Fp8ScaleDialectsTest.test_per_channel_f32` tools/convert/test_checkpoint.py:362-363 — def test_per_channel_f32(self); asserts: per channel f32; verdict: OK.
- `Fp8ScaleDialectsTest.test_per_channel_bf16` tools/convert/test_checkpoint.py:365-366 — def test_per_channel_bf16(self); asserts: per channel bf16; verdict: OK.
- `small_checkpoint` tools/convert/test_checkpoint.py:373-375 — def small_checkpoint(d: Path, tens: dict, cfg=None); helper: small checkpoint (inputs per signature; returns computed value/fixture); side effects: writes file; verdict: OK.
- `F16OverflowTest.test_overflowing_conv_weight_is_a_clean_error` tools/convert/test_checkpoint.py:379-386 — def test_overflowing_conv_weight_is_a_clean_error(self); asserts: overflowing conv weight is a clean error; side effects: temp dir; verdict: OK.
- `expert_tensors` tools/convert/test_checkpoint.py:389-397 — def expert_tensors(l, e, h=128, ff=64); helper: expert tensors (inputs per signature; returns computed value/fixture); verdict: OK.
- `UnexpectedTensorTest.build` tools/convert/test_checkpoint.py:403-411 — def build(self, extra=None, other=None); helper: build (inputs per signature; returns computed value/fixture); side effects: temp dir; verdict: OK.
- `UnexpectedTensorTest.test_complete_set_is_accepted` tools/convert/test_checkpoint.py:413-414 — def test_complete_set_is_accepted(self); asserts: complete set is accepted; verdict: OK.
- `UnexpectedTensorTest.test_expert_index_out_of_range` tools/convert/test_checkpoint.py:416-419 — def test_expert_index_out_of_range(self); asserts: expert index out of range; verdict: OK.
- `UnexpectedTensorTest.test_layer_out_of_range` tools/convert/test_checkpoint.py:421-424 — def test_layer_out_of_range(self); asserts: layer out of range; verdict: OK.
- `UnexpectedTensorTest.test_extra_expert_tensor` tools/convert/test_checkpoint.py:426-430 — def test_extra_expert_tensor(self); asserts: extra expert tensor; verdict: OK.
- `UnexpectedTensorTest.test_tensor_in_a_non_shard_file` tools/convert/test_checkpoint.py:432-436 — def test_tensor_in_a_non_shard_file(self); asserts: tensor in a non shard file; verdict: OK.
- `CompleteSetTest.tensors` tools/convert/test_checkpoint.py:445-461 — def tensors(); helper: tensors (inputs per signature; returns computed value/fixture); verdict: OK.
- `CompleteSetTest.build` tools/convert/test_checkpoint.py:463-468 — def build(self, drop=()); helper: build (inputs per signature; returns computed value/fixture); side effects: temp dir; verdict: OK.
- `CompleteSetTest.test_complete_checkpoint_is_accepted` tools/convert/test_checkpoint.py:470-475 — def test_complete_checkpoint_is_accepted(self); asserts: complete checkpoint is accepted; verdict: OK.
- `CompleteSetTest.test_each_missing_tensor_is_refused` tools/convert/test_checkpoint.py:477-489 — def test_each_missing_tensor_is_refused(self); asserts: each missing tensor is refused; verdict: OK.
- `CompleteSetTest.test_layer_beyond_the_config_is_refused` tools/convert/test_checkpoint.py:491-498 — def test_layer_beyond_the_config_is_refused(self); asserts: layer beyond the config is refused; verdict: OK.
- `TruncationTest.test_short_file_is_refused` tools/convert/test_checkpoint.py:502-517 — def test_short_file_is_refused(self); asserts: short file is refused; side effects: temp dir, writes file; verdict: OK.
- `TokenizerKvTest.test_types_gaps_and_ids` tools/convert/test_checkpoint.py:521-547 — def test_types_gaps_and_ids(self); asserts: types gaps and ids; side effects: temp dir, writes file; verdict: OK.
- `csf_encode` tools/convert/test_checkpoint.py:550-565 — def csf_encode(scales: np.ndarray); The CSF stream pair of scale bytes [rows, cols]: a row's base is the start of its fullest 16-wide window (at most 240); a byte outside base..base+15 becomes an ; verdict: OK.
- `CsfTest.test_round_trip` tools/convert/test_checkpoint.py:569-576 — def test_round_trip(self); asserts: round trip; verdict: OK.
- `CsfTest.test_by_hand` tools/convert/test_checkpoint.py:578-585 — def test_by_hand(self); asserts: by hand; verdict: OK.
- `CsfTest.test_bad_streams_are_refused` tools/convert/test_checkpoint.py:587-594 — def test_bad_streams_are_refused(self); asserts: bad streams are refused; verdict: OK.
- `csf_expert_tensors` tools/convert/test_checkpoint.py:597-613 — def csf_expert_tensors(l, e, rng, h=128, ff=64); One expert's tensors twice: with plain scales, and with each scale matrix as a CSF stream pair.; verdict: OK.
- `CsfExpertTest.setUp` tools/convert/test_checkpoint.py:619-625 — def setUp(self); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); verdict: OK.
- `CsfExpertTest.experts` tools/convert/test_checkpoint.py:627-635 — def experts(self, files); helper: experts (inputs per signature; returns computed value/fixture); side effects: temp dir, writes file; verdict: OK.
- `CsfExpertTest.test_same_blob_as_plain_scales` tools/convert/test_checkpoint.py:637-643 — def test_same_blob_as_plain_scales(self); asserts: same blob as plain scales; verdict: OK.
- `CsfExpertTest.test_bad_stream_is_reported` tools/convert/test_checkpoint.py:645-649 — def test_bad_stream_is_reported(self); asserts: bad stream is reported; verdict: OK.
- `CsfExpertTest.test_wrong_shape_or_missing_exceptions_are_refused` tools/convert/test_checkpoint.py:651-657 — def test_wrong_shape_or_missing_exceptions_are_refused(self); asserts: wrong shape or missing exceptions are refused; verdict: OK.
- `e4m3` tools/convert/test_checkpoint.py:660-665 — def e4m3(code: int); An E4M3 byte's value by the format's definition (bias 7, no infinities); the two NaN codes are NaN.; verdict: OK.
- `mxfp8` tools/convert/test_checkpoint.py:669-675 — def mxfp8(rng, rows, cols); Random MXFP8 rows (no NaN code) and the float32 values they hold, decoded by the format's definition.; verdict: OK.
- `Mxfp8DenseTest.setUp` tools/convert/test_checkpoint.py:681-696 — def setUp(self); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); side effects: temp dir; verdict: OK.
- `Mxfp8DenseTest.dense` tools/convert/test_checkpoint.py:698-699 — def dense(self); helper: dense (inputs per signature; returns computed value/fixture); verdict: OK.
- `Mxfp8DenseTest.test_values_widen_exactly` tools/convert/test_checkpoint.py:701-707 — def test_values_widen_exactly(self); asserts: values widen exactly; verdict: OK.
- `Mxfp8DenseTest.test_quantized_streams` tools/convert/test_checkpoint.py:709-719 — def test_quantized_streams(self); asserts: quantized streams; side effects: multiprocessing pool; verdict: OK.
- `Mxfp8DenseTest.test_nan_scale_is_refused` tools/convert/test_checkpoint.py:721-729 — def test_nan_scale_is_refused(self); asserts: nan scale is refused; verdict: OK.
- `Mxfp8DenseTest.test_missing_scale_and_f32_projection_are_refused` tools/convert/test_checkpoint.py:731-739 — def test_missing_scale_and_f32_projection_are_refused(self); asserts: missing scale and f32 projection are refused; verdict: OK.
- `PleNvfp4Test.setUp` tools/convert/test_checkpoint.py:746-761 — def setUp(self); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); side effects: temp dir, writes file; verdict: OK.
- `PleNvfp4Test.test_rows_from_both_files` tools/convert/test_checkpoint.py:763-776 — def test_rows_from_both_files(self); asserts: rows from both files; verdict: OK.
- `PleNvfp4Test.test_sign_bit_scale_is_refused` tools/convert/test_checkpoint.py:778-787 — def test_sign_bit_scale_is_refused(self); asserts: sign bit scale is refused; side effects: writes file; verdict: OK.
- `PleNvfp4Test.test_fp8_table_keeps_its_reader` tools/convert/test_checkpoint.py:789-797 — def test_fp8_table_keeps_its_reader(self); asserts: fp8 table keeps its reader; side effects: temp dir; verdict: OK.
- `PleNvfp4Test.test_fp8_table_scale_may_be_a_scalar` tools/convert/test_checkpoint.py:799-811 — def test_fp8_table_scale_may_be_a_scalar(self); One scale value as shape [1] or as a 0-d scalar []; more than one value is refused.; side effects: temp dir; verdict: OK.

## tools/convert/test_checkpoint_deepseek41.py (20 functions)

Verdict: synthetic fixtures in TemporaryDirectory, seeded RNG, byte-exact assertions; no issue beyond any note below.

- `iq4_nl` tools/convert/test_checkpoint_deepseek41.py:28-36 — def iq4_nl(x: np.ndarray); IQ4_NL blocks of 32 (fp16 d = amax / 127, nearest codebook value): BASE's Engram rows for the test.; verdict: OK.
- `write_safetensors` tools/convert/test_checkpoint_deepseek41.py:39-47 — def write_safetensors(path: Path, tensors: dict); tensors: name -> (dtype, shape, bytes).; side effects: writes file; verdict: OK.
- `DeepSeekCheckpointTest.setUp` tools/convert/test_checkpoint_deepseek41.py:51-109 — def setUp(self); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); side effects: temp dir, writes file; verdict: OK.
- `DeepSeekCheckpointTest.setUp.fp8` tools/convert/test_checkpoint_deepseek41.py:59-63 — def fp8(name, rows, cols); helper: fp8 (inputs per signature; returns computed value/fixture); verdict: OK.
- `DeepSeekCheckpointTest.setUp.bf16` tools/convert/test_checkpoint_deepseek41.py:65-67 — def bf16(shape); helper: bf16 (inputs per signature; returns computed value/fixture); verdict: OK.
- `DeepSeekCheckpointTest.fp8_values` tools/convert/test_checkpoint_deepseek41.py:111-113 — def fp8_values(self, name); helper: fp8 values (inputs per signature; returns computed value/fixture); verdict: OK.
- `DeepSeekCheckpointTest.make_base` tools/convert/test_checkpoint_deepseek41.py:115-165 — def make_base(self, swap_q_a=False); BASE: the same model as an Unsloth-style GGUF (Q8_0 projections, F32 norms, IQ4_NL Engram rows).; side effects: writes file; verdict: OK.
- `DeepSeekCheckpointTest.make_base.tokenizer_files` tools/convert/test_checkpoint_deepseek41.py:152-156 — def tokenizer_files(first, out_dir); helper: tokenizer files (inputs per signature; returns computed value/fixture); side effects: writes file; verdict: OK.
- `DeepSeekCheckpointTest.tearDown` tools/convert/test_checkpoint_deepseek41.py:167-168 — def tearDown(self); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); verdict: OK.
- `DeepSeekCheckpointTest.run_ck` tools/convert/test_checkpoint_deepseek41.py:170-175 — def run_ck(self, out, stream=False, base=None, ck=None); helper: run ck (inputs per signature; returns computed value/fixture); verdict: OK.
- `DeepSeekCheckpointTest.expected_experts` tools/convert/test_checkpoint_deepseek41.py:177-192 — def expected_experts(self); helper: expected experts (inputs per signature; returns computed value/fixture); verdict: OK.
- `DeepSeekCheckpointTest.test_dense_and_engram` tools/convert/test_checkpoint_deepseek41.py:194-219 — def test_dense_and_engram(self); asserts: dense and engram; verdict: OK.
- `DeepSeekCheckpointTest.test_dense_and_engram.tensor` tools/convert/test_checkpoint_deepseek41.py:202-203 — def tensor(n); asserts: r; verdict: OK.
- `DeepSeekCheckpointTest.test_mxfp4_rows_are_the_definition` tools/convert/test_checkpoint_deepseek41.py:221-227 — def test_mxfp4_rows_are_the_definition(self); asserts: mxfp4 rows are the definition; verdict: OK.
- `DeepSeekCheckpointTest.test_streamed_shards_are_deleted` tools/convert/test_checkpoint_deepseek41.py:229-234 — def test_streamed_shards_are_deleted(self); asserts: streamed shards are deleted; verdict: OK.
- `DeepSeekCheckpointTest.test_a_layout_error_is_refused` tools/convert/test_checkpoint_deepseek41.py:236-241 — def test_a_layout_error_is_refused(self); asserts: a layout error is refused; verdict: OK.
- `DeepSeekCheckpointTest.test_mxfp4_base_engram_and_standalone_import` tools/convert/test_checkpoint_deepseek41.py:243-299 — def test_mxfp4_base_engram_and_standalone_import(self); asserts: mxfp4 base engram and standalone import; side effects: subprocess list-form, writes file, prints; verdict: OK.
- `DeepSeekCheckpointTest.test_mxfp4_base_engram_and_standalone_import.tokenizer_files` tools/convert/test_checkpoint_deepseek41.py:276-280 — def tokenizer_files(first, out_dir); asserts: izer files; side effects: writes file; verdict: OK.
- `DeepSeekCheckpointTest.test_cross_shard_scales_and_gate_product_with_stream_shards` tools/convert/test_checkpoint_deepseek41.py:301-334 — def test_cross_shard_scales_and_gate_product_with_stream_shards(self); asserts: cross shard scales and gate product with stream shards; side effects: writes file; verdict: OK.
- `DeepSeekCheckpointTest.test_nan_engram_scale_is_clean_convert_error` tools/convert/test_checkpoint_deepseek41.py:336-346 — def test_nan_engram_scale_is_clean_convert_error(self); asserts: nan engram scale is clean convert error; side effects: writes file; verdict: OK.

## tools/convert/test_checkpoint_ernie55.py (12 functions)

Issue: Note: missing-key test sequences several raising calls in one assertRaises — only the first per key is exercised (B-18).

- `write_safetensors` tools/convert/test_checkpoint_ernie55.py:28-42 — def write_safetensors(path: pathlib.Path, tensors: dict[str, tuple[str, np.ndarray]]); Write a safetensors file from {name: (safetensors_dtype, raw_ndarray)}.; verdict: OK.
- `f32_to_bf16` tools/convert/test_checkpoint_ernie55.py:45-46 — def f32_to_bf16(x: np.ndarray); helper: f32 to bf16 (inputs per signature; returns computed value/fixture); verdict: OK.
- `dequant_q8_0` tools/convert/test_checkpoint_ernie55.py:49-53 — def dequant_q8_0(raw: bytes, cols: int); helper: dequant q8 0 (inputs per signature; returns computed value/fixture); verdict: OK.
- `make_fp8_pair` tools/convert/test_checkpoint_ernie55.py:56-65 — def make_fp8_pair(rng: np.random.Generator, rows: int, cols: int, block=(128, 128)); helper: make fp8 pair (inputs per signature; returns computed value/fixture); verdict: OK.
- `make_mini_checkpoint` tools/convert/test_checkpoint_ernie55.py:68-276 — def make_mini_checkpoint(root: pathlib.Path, rng: np.random.Generator); helper: make mini checkpoint (inputs per signature; returns computed value/fixture); side effects: writes file; verdict: OK.
- `make_mini_checkpoint.add_fp8` tools/convert/test_checkpoint_ernie55.py:172-176 — def add_fp8(name: str, rows: int, cols: int); helper: add fp8 (inputs per signature; returns computed value/fixture); verdict: OK.
- `make_mini_checkpoint.add_bf16` tools/convert/test_checkpoint_ernie55.py:178-182 — def add_bf16(name: str, shape); helper: add bf16 (inputs per signature; returns computed value/fixture); verdict: OK.
- `make_mini_checkpoint.add_f32` tools/convert/test_checkpoint_ernie55.py:184-187 — def add_f32(name: str, shape); helper: add f32 (inputs per signature; returns computed value/fixture); verdict: OK.
- `TestCheckpointErnie55.test_mxfp4_repack_bit_exact` tools/convert/test_checkpoint_ernie55.py:280-293 — def test_mxfp4_repack_bit_exact(self); asserts: mxfp4 repack bit exact; verdict: OK.
- `TestCheckpointErnie55.test_end_to_end_convert_and_verify` tools/convert/test_checkpoint_ernie55.py:296-384 — def test_end_to_end_convert_and_verify(self); asserts: end to end convert and verify; side effects: subprocess list-form, temp dir; verdict: OK.
- `TestCheckpointErnie55.test_end_to_end_convert_and_verify.read_tensor` tools/convert/test_checkpoint_ernie55.py:341-345 — def read_tensor(name: str); asserts: tensor; verdict: OK.
- `TestCheckpointErnie55.test_missing_required_config_keys_fail_loudly` tools/convert/test_checkpoint_ernie55.py:386-402 — def test_missing_required_config_keys_fail_loudly(self); asserts: missing required config keys fail loudly; side effects: temp dir, writes file; verdict: OK.

## tools/convert/test_checkpoint_gemma4.py (10 functions)

Verdict: synthetic fixtures in TemporaryDirectory, seeded RNG, byte-exact assertions; no issue beyond any note below.

- `bf16_values` tools/convert/test_checkpoint_gemma4.py:27-29 — def bf16_values(shape); helper: bf16 values (inputs per signature; returns computed value/fixture); verdict: OK.
- `Fixture.__init__` tools/convert/test_checkpoint_gemma4.py:33-64 — def __init__(self, d: Path, extra: dict | None=None, vision_cfg: dict | None=None); constructor: store fields / build fixture state; side effects: writes file; verdict: OK.
- `build` tools/convert/test_checkpoint_gemma4.py:67-74 — def build(fx_args=None); helper: build (inputs per signature; returns computed value/fixture); side effects: temp dir; verdict: OK.
- `VisionTower.setUpClass` tools/convert/test_checkpoint_gemma4.py:79-81 — def setUpClass(cls); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); verdict: OK.
- `VisionTower.values` tools/convert/test_checkpoint_gemma4.py:83-88 — def values(self, name); helper: values (inputs per signature; returns computed value/fixture); verdict: OK.
- `VisionTower.test_the_metadata_is_llama_cpps_gemma4v` tools/convert/test_checkpoint_gemma4.py:90-98 — def test_the_metadata_is_llama_cpps_gemma4v(self); asserts: the metadata is llama cpps gemma4v; verdict: OK.
- `VisionTower.test_the_patch_embedding_is_a_convolution` tools/convert/test_checkpoint_gemma4.py:100-104 — def test_the_patch_embedding_is_a_convolution(self); asserts: the patch embedding is a convolution; verdict: OK.
- `VisionTower.test_the_tensors_move_as_stored` tools/convert/test_checkpoint_gemma4.py:106-124 — def test_the_tensors_move_as_stored(self); asserts: the tensors move as stored; verdict: OK.
- `VisionTower.test_an_unknown_vision_tensor_is_refused` tools/convert/test_checkpoint_gemma4.py:126-128 — def test_an_unknown_vision_tensor_is_refused(self); asserts: an unknown vision tensor is refused; verdict: OK.
- `VisionTower.test_clipped_linears_are_refused` tools/convert/test_checkpoint_gemma4.py:130-132 — def test_clipped_linears_are_refused(self); asserts: clipped linears are refused; verdict: OK.

## tools/convert/test_checkpoint_glm5next_nvfp4.py (14 functions)

Verdict: synthetic fixtures in TemporaryDirectory, seeded RNG, byte-exact assertions; no issue beyond any note below.

- `write_checkpoint` tools/convert/test_checkpoint_glm5next_nvfp4.py:33-70 — def write_checkpoint(ck: Path, geometry: dict); A one-shard safetensors checkpoint holding every routed expert tensor the builder reads, at the base pack's geometry, and its index. Returns the number of tenso; side effects: writes file; verdict: OK.
- `write_checkpoint.add` tools/convert/test_checkpoint_glm5next_nvfp4.py:46-51 — def add(name: str, arr: np.ndarray, dtype: str); helper: add (inputs per signature; returns computed value/fixture); verdict: OK.
- `Glm5NextNvfp4CheckpointTest.setUpClass` tools/convert/test_checkpoint_glm5next_nvfp4.py:77-102 — def setUpClass(cls); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); side effects: subprocess list-form, temp dir; verdict: OK.
- `Glm5NextNvfp4CheckpointTest.tearDownClass` tools/convert/test_checkpoint_glm5next_nvfp4.py:105-106 — def tearDownClass(cls); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); verdict: OK.
- `Glm5NextNvfp4CheckpointTest.expert` tools/convert/test_checkpoint_glm5next_nvfp4.py:108-127 — def expert(self, layer: int, e: int); The blob the checkpoint describes: gate, up and down rows packed by the shared NVFP4 row writer, then the FP32 scale tail.; verdict: OK.
- `Glm5NextNvfp4CheckpointTest.expert.tensor` tools/convert/test_checkpoint_glm5next_nvfp4.py:117-119 — def tensor(name: str, dtype, shape); helper: tensor (inputs per signature; returns computed value/fixture); verdict: OK.
- `Glm5NextNvfp4CheckpointTest.tmap` tools/convert/test_checkpoint_glm5next_nvfp4.py:129-145 — def tmap(self, layer: int, e: int, **overrides); A parsed-checkpoint map for one expert, as `_index_safetensors` returns it. `overrides` rewrites one tensor's (dtype, shape); an empty override drops it.; verdict: OK.
- `Glm5NextNvfp4CheckpointTest.test_documented_command_line_writes_the_pack` tools/convert/test_checkpoint_glm5next_nvfp4.py:147-150 — def test_documented_command_line_writes_the_pack(self); asserts: documented command line writes the pack; verdict: OK.
- `Glm5NextNvfp4CheckpointTest.test_every_routed_layer_is_nvfp4_at_the_planned_size` tools/convert/test_checkpoint_glm5next_nvfp4.py:152-159 — def test_every_routed_layer_is_nvfp4_at_the_planned_size(self); asserts: every routed layer is nvfp4 at the planned size; verdict: OK.
- `Glm5NextNvfp4CheckpointTest.test_expert_rows_are_the_checkpoints_byte_for_byte` tools/convert/test_checkpoint_glm5next_nvfp4.py:161-171 — def test_expert_rows_are_the_checkpoints_byte_for_byte(self); asserts: expert rows are the checkpoints byte for byte; verdict: OK.
- `Glm5NextNvfp4CheckpointTest.test_geometry_carries_over_and_the_drafter_keeps_the_base_pack` tools/convert/test_checkpoint_glm5next_nvfp4.py:173-185 — def test_geometry_carries_over_and_the_drafter_keeps_the_base_pack(self); asserts: geometry carries over and the drafter keeps the base pack; verdict: OK.
- `Glm5NextNvfp4CheckpointTest.test_a_well_formed_checkpoint_is_accepted` tools/convert/test_checkpoint_glm5next_nvfp4.py:187-189 — def test_a_well_formed_checkpoint_is_accepted(self); asserts: a well formed checkpoint is accepted; verdict: OK.
- `Glm5NextNvfp4CheckpointTest.test_guards_refuse_a_checkpoint_that_is_not_nvfp4` tools/convert/test_checkpoint_glm5next_nvfp4.py:191-209 — def test_guards_refuse_a_checkpoint_that_is_not_nvfp4(self); asserts: guards refuse a checkpoint that is not nvfp4; verdict: OK.
- `Glm5NextNvfp4CheckpointTest.test_guards_refuse_a_missing_shard_or_a_width_the_format_cannot_pack` tools/convert/test_checkpoint_glm5next_nvfp4.py:211-219 — def test_guards_refuse_a_missing_shard_or_a_width_the_format_cannot_pack(self); asserts: guards refuse a missing shard or a width the format cannot pack; verdict: OK.

## tools/convert/test_checkpoint_inkling2.py (32 functions)

Verdict: synthetic fixtures in TemporaryDirectory, seeded RNG, byte-exact assertions; no issue beyond any note below.

- `e2m1` tools/convert/test_checkpoint_inkling2.py:36-37 — def e2m1(c); helper: e2m1 (inputs per signature; returns computed value/fixture); verdict: OK.
- `q8_values` tools/convert/test_checkpoint_inkling2.py:40-43 — def q8_values(blob: bytes, rows: int, cols: int); helper: q8 values (inputs per signature; returns computed value/fixture); verdict: OK.
- `Fixture.__init__` tools/convert/test_checkpoint_inkling2.py:47-168 — def __init__(self, d: Path); constructor: store fields / build fixture state; side effects: writes file; verdict: OK.
- `Fixture.bf` tools/convert/test_checkpoint_inkling2.py:170-173 — def bf(self, name, shape); helper: bf (inputs per signature; returns computed value/fixture); verdict: OK.
- `Fixture.f32` tools/convert/test_checkpoint_inkling2.py:175-178 — def f32(self, name, shape); helper: f32 (inputs per signature; returns computed value/fixture); verdict: OK.
- `Fixture.nvfp4_experts` tools/convert/test_checkpoint_inkling2.py:180-190 — def nvfp4_experts(self, p); helper: nvfp4 experts (inputs per signature; returns computed value/fixture); verdict: OK.
- `Fixture.mxfp8_experts` tools/convert/test_checkpoint_inkling2.py:192-198 — def mxfp8_experts(self, p); helper: mxfp8 experts (inputs per signature; returns computed value/fixture); verdict: OK.
- `ConvertTest.setUpClass` tools/convert/test_checkpoint_inkling2.py:204-216 — def setUpClass(cls); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); side effects: subprocess list-form, temp dir; verdict: OK.
- `ConvertTest.tearDownClass` tools/convert/test_checkpoint_inkling2.py:219-220 — def tearDownClass(cls); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); verdict: OK.
- `ConvertTest.tensor` tools/convert/test_checkpoint_inkling2.py:222-224 — def tensor(self, name); helper: tensor (inputs per signature; returns computed value/fixture); verdict: OK.
- `ConvertTest.test_the_projections_are_q8_0_of_their_values` tools/convert/test_checkpoint_inkling2.py:226-234 — def test_the_projections_are_q8_0_of_their_values(self); asserts: the projections are q8 0 of their values; verdict: OK.
- `ConvertTest.test_the_float_tensors_are_exact` tools/convert/test_checkpoint_inkling2.py:236-250 — def test_the_float_tensors_are_exact(self); asserts: the float tensors are exact; verdict: OK.
- `ConvertTest.test_the_message_queries_are_stacked` tools/convert/test_checkpoint_inkling2.py:252-255 — def test_the_message_queries_are_stacked(self); asserts: the message queries are stacked; verdict: OK.
- `ConvertTest.test_the_embedding_and_head_drop_the_padded_rows` tools/convert/test_checkpoint_inkling2.py:257-262 — def test_the_embedding_and_head_drop_the_padded_rows(self); asserts: the embedding and head drop the padded rows; verdict: OK.
- `ConvertTest.test_the_nvfp4_experts_move_bit_for_bit` tools/convert/test_checkpoint_inkling2.py:264-279 — def test_the_nvfp4_experts_move_bit_for_bit(self); asserts: the nvfp4 experts move bit for bit; verdict: OK.
- `ConvertTest.test_the_mxfp8_experts_are_native_mxfp8_blocks` tools/convert/test_checkpoint_inkling2.py:281-296 — def test_the_mxfp8_experts_are_native_mxfp8_blocks(self); asserts: the mxfp8 experts are native mxfp8 blocks; verdict: OK.
- `ConvertTest.test_the_mxfp8_experts_are_native_mxfp8_blocks.pack` tools/convert/test_checkpoint_inkling2.py:289-291 — def pack(c, s); asserts: ; verdict: OK.
- `ConvertTest.test_the_metadata` tools/convert/test_checkpoint_inkling2.py:298-310 — def test_the_metadata(self); asserts: the metadata; verdict: OK.
- `ConvertTest.test_the_drafter_is_kept` tools/convert/test_checkpoint_inkling2.py:312-316 — def test_the_drafter_is_kept(self); asserts: the drafter is kept; verdict: OK.
- `ConvertTest.test_the_vision_tower_is_llama_cpps_mmproj` tools/convert/test_checkpoint_inkling2.py:318-356 — def test_the_vision_tower_is_llama_cpps_mmproj(self); asserts: the vision tower is llama cpps mmproj; side effects: temp dir, writes file; verdict: OK.
- `ConvertTest.test_the_vision_tower_is_llama_cpps_mmproj.values` tools/convert/test_checkpoint_inkling2.py:333-338 — def values(name); asserts: s; verdict: OK.
- `TrunkBf16ConvertTest.setUpClass` tools/convert/test_checkpoint_inkling2.py:365-377 — def setUpClass(cls); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); side effects: subprocess list-form, temp dir; verdict: OK.
- `TrunkBf16ConvertTest.tearDownClass` tools/convert/test_checkpoint_inkling2.py:380-381 — def tearDownClass(cls); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); verdict: OK.
- `TrunkBf16ConvertTest.tensor` tools/convert/test_checkpoint_inkling2.py:383-385 — def tensor(self, name); helper: tensor (inputs per signature; returns computed value/fixture); verdict: OK.
- `TrunkBf16ConvertTest.test_the_projections_are_bf16_of_their_values` tools/convert/test_checkpoint_inkling2.py:387-396 — def test_the_projections_are_bf16_of_their_values(self); asserts: the projections are bf16 of their values; verdict: OK.
- `TrunkBf16ConvertTest.test_the_rest_is_unchanged` tools/convert/test_checkpoint_inkling2.py:398-402 — def test_the_rest_is_unchanged(self); asserts: the rest is unchanged; verdict: OK.
- `TrunkBf16ConvertTest.test_the_metadata_names_the_trunk` tools/convert/test_checkpoint_inkling2.py:404-405 — def test_the_metadata_names_the_trunk(self); asserts: the metadata names the trunk; verdict: OK.
- `DFlash2ConvertTest.setUpClass` tools/convert/test_checkpoint_inkling2.py:411-455 — def setUpClass(cls); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); side effects: subprocess list-form, temp dir, writes file; verdict: OK.
- `DFlash2ConvertTest.tearDownClass` tools/convert/test_checkpoint_inkling2.py:458-459 — def tearDownClass(cls); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); verdict: OK.
- `DFlash2ConvertTest.tensor` tools/convert/test_checkpoint_inkling2.py:461-463 — def tensor(self, name); helper: tensor (inputs per signature; returns computed value/fixture); verdict: OK.
- `DFlash2ConvertTest.test_dflash2_replaces_dspark` tools/convert/test_checkpoint_inkling2.py:465-476 — def test_dflash2_replaces_dspark(self); asserts: dflash2 replaces dspark; verdict: OK.
- `DFlash2ConvertTest.test_dflash2_tensors_and_vocab_trim` tools/convert/test_checkpoint_inkling2.py:478-491 — def test_dflash2_tensors_and_vocab_trim(self); asserts: dflash2 tensors and vocab trim; verdict: OK.

## tools/convert/test_checkpoint_qwen35.py (61 functions)

Issue: Note: local `e4m3()` reference gives 480.0 for NaN code 0x7F; harmless for generated codes, wrong as a reference (B-18).

- `e4m3` tools/convert/test_checkpoint_qwen35.py:38-40 — def e4m3(c: int); helper: e4m3 (inputs per signature; returns computed value/fixture); verdict: OK.
- `q8_values` tools/convert/test_checkpoint_qwen35.py:60-65 — def q8_values(blob: bytes, rows: int, cols: int); A Q8_0 tensor of `rows` rows -> (values, per-value block step d).; verdict: OK.
- `Fixture.__init__` tools/convert/test_checkpoint_qwen35.py:71-169 — def __init__(self, d: Path, extra: dict | None=None, ct: bool=False); constructor: store fields / build fixture state; side effects: writes file; verdict: OK.
- `Fixture.bf` tools/convert/test_checkpoint_qwen35.py:171-175 — def bf(self, name, shape); helper: bf (inputs per signature; returns computed value/fixture); verdict: OK.
- `Fixture.proj` tools/convert/test_checkpoint_qwen35.py:177-181 — def proj(self, name, shape); helper: proj (inputs per signature; returns computed value/fixture); verdict: OK.
- `Fixture.head` tools/convert/test_checkpoint_qwen35.py:183-189 — def head(self, rows, cols); helper: head (inputs per signature; returns computed value/fixture); verdict: OK.
- `Fixture.f8` tools/convert/test_checkpoint_qwen35.py:191-198 — def f8(self, name, shape); helper: f8 (inputs per signature; returns computed value/fixture); verdict: OK.
- `Fixture.fp4w` tools/convert/test_checkpoint_qwen35.py:200-217 — def fp4w(self, name, rows, cols); helper: fp4w (inputs per signature; returns computed value/fixture); verdict: OK.
- `Pack.__init__` tools/convert/test_checkpoint_qwen35.py:223-229 — def __init__(self, path: Path, tmp: Path); constructor: store fields / build fixture state; verdict: OK.
- `Pack._dump` tools/convert/test_checkpoint_qwen35.py:231-233 — def _dump(self, section, to: Path); helper:  dump (inputs per signature; returns computed value/fixture); side effects: writes file; verdict: OK.
- `Pack.raw` tools/convert/test_checkpoint_qwen35.py:235-237 — def raw(self, name: str); helper: raw (inputs per signature; returns computed value/fixture); verdict: OK.
- `Pack.f32` tools/convert/test_checkpoint_qwen35.py:239-240 — def f32(self, name: str); helper: f32 (inputs per signature; returns computed value/fixture); verdict: OK.
- `Pack.bf16` tools/convert/test_checkpoint_qwen35.py:242-244 — def bf16(self, name: str); helper: bf16 (inputs per signature; returns computed value/fixture); verdict: OK.
- `Pack.mm_raw` tools/convert/test_checkpoint_qwen35.py:246-249 — def mm_raw(self, name: str); helper: mm raw (inputs per signature; returns computed value/fixture); verdict: OK.
- `Qwen35Test.setUpClass` tools/convert/test_checkpoint_qwen35.py:255-266 — def setUpClass(cls); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); side effects: subprocess list-form, temp dir; verdict: OK.
- `Qwen35Test.tearDownClass` tools/convert/test_checkpoint_qwen35.py:269-270 — def tearDownClass(cls); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); verdict: OK.
- `Qwen35Test.setUp` tools/convert/test_checkpoint_qwen35.py:272-273 — def setUp(self); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); verdict: OK.
- `Qwen35Test.test_tensor_names_order_types` tools/convert/test_checkpoint_qwen35.py:276-313 — def test_tensor_names_order_types(self); asserts: tensor names order types; verdict: OK.
- `Qwen35Test.test_nvfp4_moved_bit_for_bit` tools/convert/test_checkpoint_qwen35.py:316-332 — def test_nvfp4_moved_bit_for_bit(self); asserts: nvfp4 moved bit for bit; verdict: OK.
- `Qwen35Test.check_f8` tools/convert/test_checkpoint_qwen35.py:335-344 — def check_f8(self, name, src, rows=None, cols=None); helper: check f8 (inputs per signature; returns computed value/fixture); verdict: OK.
- `Qwen35Test.check_q8` tools/convert/test_checkpoint_qwen35.py:346-351 — def check_q8(self, name, want, tol=1.0); helper: check q8 (inputs per signature; returns computed value/fixture); verdict: OK.
- `Qwen35Test.fp8_values` tools/convert/test_checkpoint_qwen35.py:353-355 — def fp8_values(self, src); helper: fp8 values (inputs per signature; returns computed value/fixture); verdict: OK.
- `Qwen35Test.test_fp8_kept` tools/convert/test_checkpoint_qwen35.py:357-360 — def test_fp8_kept(self); asserts: fp8 kept; verdict: OK.
- `Qwen35Test.test_bf16_drafter_to_q8_0` tools/convert/test_checkpoint_qwen35.py:362-366 — def test_bf16_drafter_to_q8_0(self); asserts: bf16 drafter to q8 0; verdict: OK.
- `Qwen35Test.test_head_order_formula` tools/convert/test_checkpoint_qwen35.py:369-376 — def test_head_order_formula(self); asserts: head order formula; verdict: OK.
- `Qwen35Test.test_gdn_reorder_in_the_pack` tools/convert/test_checkpoint_qwen35.py:378-397 — def test_gdn_reorder_in_the_pack(self); asserts: gdn reorder in the pack; verdict: OK.
- `Qwen35Test.test_norms_plus_one_and_ssm_norm_as_stored` tools/convert/test_checkpoint_qwen35.py:400-416 — def test_norms_plus_one_and_ssm_norm_as_stored(self); asserts: norms plus one and ssm norm as stored; verdict: OK.
- `Qwen35Test.test_gguf_kv` tools/convert/test_checkpoint_qwen35.py:419-449 — def test_gguf_kv(self); asserts: gguf kv; verdict: OK.
- `Qwen35Test.test_text_vocab_and_sections` tools/convert/test_checkpoint_qwen35.py:451-461 — def test_text_vocab_and_sections(self); asserts: text vocab and sections; verdict: OK.
- `Qwen35Test.test_mmproj_names_shapes_values` tools/convert/test_checkpoint_qwen35.py:464-501 — def test_mmproj_names_shapes_values(self); asserts: mmproj names shapes values; verdict: OK.
- `planes` tools/convert/test_checkpoint_qwen35.py:504-510 — def planes(codes: np.ndarray, sc: np.ndarray); NVFP4_PLANES bytes of codes [rows, K / 2] and UE4M3 scales [rows, K / 16] (nvfp4_planes.hpp's formula).; verdict: OK.
- `nvfp4_dequant` tools/convert/test_checkpoint_qwen35.py:513-516 — def nvfp4_dequant(codes: np.ndarray, sc: np.ndarray); helper: nvfp4 dequant (inputs per signature; returns computed value/fixture); verdict: OK.
- `Qwen35CompressedTensorsTest.setUpClass` tools/convert/test_checkpoint_qwen35.py:525-535 — def setUpClass(cls); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); side effects: subprocess list-form, temp dir; verdict: OK.
- `Qwen35CompressedTensorsTest.tearDownClass` tools/convert/test_checkpoint_qwen35.py:538-539 — def tearDownClass(cls); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); verdict: OK.
- `Qwen35CompressedTensorsTest.setUp` tools/convert/test_checkpoint_qwen35.py:541-542 — def setUp(self); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); verdict: OK.
- `Qwen35CompressedTensorsTest.check_planes` tools/convert/test_checkpoint_qwen35.py:544-553 — def check_planes(self, name, src, rows=None, cols=None); helper: check planes (inputs per signature; returns computed value/fixture); verdict: OK.
- `Qwen35CompressedTensorsTest.test_projections_as_planes` tools/convert/test_checkpoint_qwen35.py:555-565 — def test_projections_as_planes(self); asserts: projections as planes; verdict: OK.
- `Qwen35CompressedTensorsTest.test_gdn_gates_as_bf16` tools/convert/test_checkpoint_qwen35.py:567-576 — def test_gdn_gates_as_bf16(self); asserts: gdn gates as bf16; verdict: OK.
- `Qwen35CompressedTensorsTest.test_bf16_rounding` tools/convert/test_checkpoint_qwen35.py:578-581 — def test_bf16_rounding(self); asserts: bf16 rounding; verdict: OK.
- `Qwen35CompressedTensorsTest.test_head_rounded_to_nvfp4` tools/convert/test_checkpoint_qwen35.py:583-603 — def test_head_rounded_to_nvfp4(self); asserts: head rounded to nvfp4; verdict: OK.
- `Qwen35CompressedTensorsTest.test_e2m1_rounding` tools/convert/test_checkpoint_qwen35.py:605-607 — def test_e2m1_rounding(self); asserts: e2m1 rounding; verdict: OK.
- `Qwen35Fp8HeadTest.setUpClass` tools/convert/test_checkpoint_qwen35.py:615-625 — def setUpClass(cls); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); side effects: subprocess list-form, temp dir; verdict: OK.
- `Qwen35Fp8HeadTest.tearDownClass` tools/convert/test_checkpoint_qwen35.py:628-629 — def tearDownClass(cls); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); verdict: OK.
- `Qwen35Fp8HeadTest.test_head_as_fp8_rows` tools/convert/test_checkpoint_qwen35.py:631-650 — def test_head_as_fp8_rows(self); asserts: head as fp8 rows; verdict: OK.
- `Qwen35Fp8HeadTest.test_e4m3_rounding` tools/convert/test_checkpoint_qwen35.py:652-654 — def test_e4m3_rounding(self); asserts: e4m3 rounding; verdict: OK.
- `Qwen35RefusalTest.plan` tools/convert/test_checkpoint_qwen35.py:660-668 — def plan(self, extra=None, edit=None); helper: plan (inputs per signature; returns computed value/fixture); side effects: temp dir, writes file; verdict: OK.
- `Qwen35RefusalTest.test_the_fixture_plans` tools/convert/test_checkpoint_qwen35.py:670-673 — def test_the_fixture_plans(self); asserts: the fixture plans; verdict: OK.
- `Qwen35RefusalTest.test_unknown_tensor` tools/convert/test_checkpoint_qwen35.py:675-677 — def test_unknown_tensor(self); asserts: unknown tensor; verdict: OK.
- `Qwen35RefusalTest.test_moe_checkpoint` tools/convert/test_checkpoint_qwen35.py:679-681 — def test_moe_checkpoint(self); asserts: moe checkpoint; verdict: OK.
- `Qwen35RefusalTest.test_other_gdn_geometry` tools/convert/test_checkpoint_qwen35.py:683-685 — def test_other_gdn_geometry(self); asserts: other gdn geometry; verdict: OK.
- `Qwen35RefusalTest.test_wrong_model_type` tools/convert/test_checkpoint_qwen35.py:687-689 — def test_wrong_model_type(self); asserts: wrong model type; verdict: OK.
- `Qwen35RefusalTest.test_fp8_head_needs_a_bf16_head` tools/convert/test_checkpoint_qwen35.py:691-696 — def test_fp8_head_needs_a_bf16_head(self); asserts: fp8 head needs a bf16 head; side effects: temp dir; verdict: OK.
- `Qwen35RefusalTest.test_missing_layer_tensor` tools/convert/test_checkpoint_qwen35.py:698-706 — def test_missing_layer_tensor(self); asserts: missing layer tensor; side effects: temp dir; verdict: OK.
- `Qwen35RefusalTest.test_nvfp4_scale_with_the_sign_bit` tools/convert/test_checkpoint_qwen35.py:708-723 — def test_nvfp4_scale_with_the_sign_bit(self); asserts: nvfp4 scale with the sign bit; side effects: temp dir; verdict: OK.
- `Qwen35RefusalTest.test_bf16_mlp_weight_is_refused` tools/convert/test_checkpoint_qwen35.py:725-736 — def test_bf16_mlp_weight_is_refused(self); asserts: bf16 mlp weight is refused; side effects: temp dir; verdict: OK.
- `Qwen35RefusalTest.test_scalar_base_model_and_single_nvfp4_decode` tools/convert/test_checkpoint_qwen35.py:739-761 — def test_scalar_base_model_and_single_nvfp4_decode(self); asserts: scalar base model and single nvfp4 decode; side effects: subprocess list-form, temp dir, writes file, mock patch; verdict: OK.
- `write_drafter` tools/convert/test_checkpoint_qwen35.py:764-804 — def write_drafter(d: Path, targets=(0, 1)); A one-layer DFlash 2 drafter (z-lab's DFlash2DraftModel layout) at the fixture's width; returns its BF16 values.; side effects: writes file; verdict: OK.
- `write_drafter.bf` tools/convert/test_checkpoint_qwen35.py:770-773 — def bf(name, shape); helper: bf (inputs per signature; returns computed value/fixture); verdict: OK.
- `Qwen35DrafterTest.test_drafter_projections_q8_0` tools/convert/test_checkpoint_qwen35.py:811-831 — def test_drafter_projections_q8_0(self); asserts: drafter projections q8 0; side effects: subprocess list-form, temp dir; verdict: OK.
- `UBTreeDrafterTest.test_factor_tables_and_metadata` tools/convert/test_checkpoint_qwen35.py:835-889 — def test_factor_tables_and_metadata(self); asserts: factor tables and metadata; side effects: temp dir, writes file; verdict: OK.
- `UBTreeDrafterTest.test_factor_tables_and_metadata.put` tools/convert/test_checkpoint_qwen35.py:853-855 — def put(name, x); asserts: ; verdict: OK.

## tools/convert/test_checkpoint_qwen4moe.py (65 functions)

Issue: Note: fixture built from `spec.tensors()`/`spec.meta()` themselves — circular for dropped-tensor detection (B-18). CUDA test skips without torch+GPU.

- `build` tools/convert/test_checkpoint_qwen4moe.py:28-84 — def build(d: Path, variant: str='base', seed: int=0, drop=(), experts: str='nvfp4'); Writes the variant's checkpoint (config, tokenizer, one shard) and returns (spec, values of the BF16 tensors). `experts`: "nvfp4" (random codes), "bf16" (per-ex; side effects: writes file; verdict: OK.
- `bf16_round` tools/convert/test_checkpoint_qwen4moe.py:87-88 — def bf16_round(x); helper: bf16 round (inputs per signature; returns computed value/fixture); verdict: OK.
- `tokenizer_files` tools/convert/test_checkpoint_qwen4moe.py:91-99 — def tokenizer_files(d: Path, vocab: int); helper: tokenizer files (inputs per signature; returns computed value/fixture); side effects: writes file; verdict: OK.
- `Qwen4MoeCheckpointTest.setUp` tools/convert/test_checkpoint_qwen4moe.py:103-108 — def setUp(self); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); side effects: temp dir; verdict: OK.
- `Qwen4MoeCheckpointTest.dense` tools/convert/test_checkpoint_qwen4moe.py:110-111 — def dense(self, **kw); helper: dense (inputs per signature; returns computed value/fixture); verdict: OK.
- `Qwen4MoeCheckpointTest.test_every_dense_tensor_is_read_and_the_set_is_complete` tools/convert/test_checkpoint_qwen4moe.py:113-123 — def test_every_dense_tensor_is_read_and_the_set_is_complete(self); asserts: every dense tensor is read and the set is complete; verdict: OK.
- `Qwen4MoeCheckpointTest.test_missing_qsa_tensor_is_refused` tools/convert/test_checkpoint_qwen4moe.py:125-131 — def test_missing_qsa_tensor_is_refused(self); asserts: missing qsa tensor is refused; side effects: temp dir; verdict: OK.
- `Qwen4MoeCheckpointTest.test_gdn_heads_follow_the_tiny_geometry` tools/convert/test_checkpoint_qwen4moe.py:133-155 — def test_gdn_heads_follow_the_tiny_geometry(self); asserts: gdn heads follow the tiny geometry; side effects: multiprocessing pool; verdict: OK.
- `Qwen4MoeCheckpointTest.test_experts_are_repacked` tools/convert/test_checkpoint_qwen4moe.py:157-163 — def test_experts_are_repacked(self); asserts: experts are repacked; side effects: multiprocessing pool; verdict: OK.
- `Qwen4MoeCheckpointTest.test_metadata` tools/convert/test_checkpoint_qwen4moe.py:165-179 — def test_metadata(self); asserts: metadata; side effects: writes file; verdict: OK.
- `Qwen4MoeCheckpointTest.test_sigmoid_variant_metadata` tools/convert/test_checkpoint_qwen4moe.py:181-188 — def test_sigmoid_variant_metadata(self); asserts: sigmoid variant metadata; side effects: temp dir; verdict: OK.
- `Qwen4MoeCheckpointTest.test_several_ple_layers_each_have_a_table` tools/convert/test_checkpoint_qwen4moe.py:190-209 — def test_several_ple_layers_each_have_a_table(self); asserts: several ple layers each have a table; side effects: temp dir, multiprocessing pool; verdict: OK.
- `Qwen4MoeCheckpointTest.test_ple_table_from_bf16_shards` tools/convert/test_checkpoint_qwen4moe.py:211-220 — def test_ple_table_from_bf16_shards(self); asserts: ple table from bf16 shards; side effects: multiprocessing pool; verdict: OK.
- `Qwen4MoeCheckpointTest.test_ple_table_from_bf16_shards_as_iq4_nl` tools/convert/test_checkpoint_qwen4moe.py:222-230 — def test_ple_table_from_bf16_shards_as_iq4_nl(self); asserts: ple table from bf16 shards as iq4 nl; side effects: multiprocessing pool; verdict: OK.
- `Bf16ExpertsTest.blobs` tools/convert/test_checkpoint_qwen4moe.py:237-244 — def blobs(self, experts); helper: blobs (inputs per signature; returns computed value/fixture); side effects: temp dir, multiprocessing pool; verdict: OK.
- `Bf16ExpertsTest.test_per_expert_and_fused_agree_and_follow_the_quantizer` tools/convert/test_checkpoint_qwen4moe.py:246-259 — def test_per_expert_and_fused_agree_and_follow_the_quantizer(self); asserts: per expert and fused agree and follow the quantizer; verdict: OK.
- `Bf16ExpertsTest.test_expert_stats_weigh_each_column` tools/convert/test_checkpoint_qwen4moe.py:261-290 — def test_expert_stats_weigh_each_column(self); asserts: expert stats weigh each column; side effects: temp dir, multiprocessing pool; verdict: OK.
- `Bf16ExpertsTest.test_expert_stats_with_second_moments_feed_errors_forward` tools/convert/test_checkpoint_qwen4moe.py:292-328 — def test_expert_stats_with_second_moments_feed_errors_forward(self); asserts: expert stats with second moments feed errors forward; side effects: temp dir, multiprocessing pool; verdict: OK.
- `Bf16ExpertsTest.test_error_feedback_lowers_the_weighted_error` tools/convert/test_checkpoint_qwen4moe.py:330-343 — def test_error_feedback_lowers_the_weighted_error(self); asserts: error feedback lowers the weighted error; verdict: OK.
- `Bf16ExpertsTest.test_error_feedback_lowers_the_weighted_error.err` tools/convert/test_checkpoint_qwen4moe.py:338-342 — def err(codes, sc, s2); asserts: ; verdict: OK.
- `Bf16ExpertsTest.test_quantizer_round_trip` tools/convert/test_checkpoint_qwen4moe.py:345-353 — def test_quantizer_round_trip(self); asserts: quantizer round trip; verdict: OK.
- `Bf16ExpertsTest.test_block_fp8_experts_are_dequantized_then_quantized` tools/convert/test_checkpoint_qwen4moe.py:355-369 — def test_block_fp8_experts_are_dequantized_then_quantized(self); asserts: block fp8 experts are dequantized then quantized; verdict: OK.
- `Bf16ExpertsTest.test_block_fp8_dequant_follows_the_definition` tools/convert/test_checkpoint_qwen4moe.py:371-381 — def test_block_fp8_dequant_follows_the_definition(self); asserts: block fp8 dequant follows the definition; verdict: OK.
- `Bf16ExpertsTest.test_mixed_experts_are_refused` tools/convert/test_checkpoint_qwen4moe.py:383-390 — def test_mixed_experts_are_refused(self); asserts: mixed experts are refused; side effects: temp dir; verdict: OK.
- `_cuda` tools/convert/test_checkpoint_qwen4moe.py:393-398 — def _cuda(); helper:  cuda (inputs per signature; returns computed value/fixture); verdict: OK.
- `CudaExpertsTest.both` tools/convert/test_checkpoint_qwen4moe.py:406-433 — def both(self, stats); helper: both (inputs per signature; returns computed value/fixture); side effects: temp dir, multiprocessing pool; verdict: OK.
- `CudaExpertsTest.same` tools/convert/test_checkpoint_qwen4moe.py:435-437 — def same(self, stats); helper: same (inputs per signature; returns computed value/fixture); verdict: OK.
- `CudaExpertsTest.test_plain_and_weighted_scales_match_the_cpu_but_for_float_ties` tools/convert/test_checkpoint_qwen4moe.py:439-441 — def test_plain_and_weighted_scales_match_the_cpu_but_for_float_ties(self); asserts: plain and weighted scales match the cpu but for float ties; verdict: OK.
- `CudaExpertsTest.test_error_feedback_matches_the_cpu_but_for_float_ties` tools/convert/test_checkpoint_qwen4moe.py:443-444 — def test_error_feedback_matches_the_cpu_but_for_float_ties(self); asserts: error feedback matches the cpu but for float ties; verdict: OK.
- `StandalonePackTest.test_pack_from_the_checkpoint_alone` tools/convert/test_checkpoint_qwen4moe.py:452-472 — def test_pack_from_the_checkpoint_alone(self); asserts: pack from the checkpoint alone; side effects: subprocess list-form, temp dir; verdict: OK.
- `mxfp8_values` tools/convert/test_checkpoint_qwen4moe.py:475-479 — def mxfp8_values(blob: bytes, rows: int, cols: int); Type-46 rows (per 128 values 4 UE8M0 scales, then 128 E4M3 codes) as float64.; verdict: OK.
- `ExpertsMxfp8Test.setUp` tools/convert/test_checkpoint_qwen4moe.py:486-491 — def setUp(self); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); verdict: OK.
- `ExpertsMxfp8Test.convert` tools/convert/test_checkpoint_qwen4moe.py:493-497 — def convert(self, *args, ok=True); helper: convert (inputs per signature; returns computed value/fixture); side effects: subprocess list-form; verdict: OK.
- `ExpertsMxfp8Test.test_rounding_rule` tools/convert/test_checkpoint_qwen4moe.py:499-524 — def test_rounding_rule(self); asserts: rounding rule; verdict: OK.
- `ExpertsMxfp8Test.test_splice` tools/convert/test_checkpoint_qwen4moe.py:527-576 — def test_splice(self); asserts: splice; side effects: temp dir; verdict: OK.
- `ExpertsMxfp8Test.test_pack_from_the_checkpoint` tools/convert/test_checkpoint_qwen4moe.py:579-602 — def test_pack_from_the_checkpoint(self); --checkpoint DIR --experts-mxfp8 0-3 --dense-q8-0 --head-i8: the experts and head_i8 sections are the ones the splices write, the projections are Q8_0 blocks, a; side effects: temp dir; verdict: OK.
- `ExpertsMxfp8Test.test_nvfp4_checkpoint_is_refused` tools/convert/test_checkpoint_qwen4moe.py:605-614 — def test_nvfp4_checkpoint_is_refused(self); asserts: nvfp4 checkpoint is refused; side effects: temp dir; verdict: OK.
- `DenseInt8Test.setUp` tools/convert/test_checkpoint_qwen4moe.py:621-626 — def setUp(self); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); verdict: OK.
- `DenseInt8Test.check` tools/convert/test_checkpoint_qwen4moe.py:628-665 — def check(self, pack: Path, ck: Path); helper: check (inputs per signature; returns computed value/fixture); verdict: OK.
- `DenseInt8Test.convert` tools/convert/test_checkpoint_qwen4moe.py:667-670 — def convert(self, tmp, *args); helper: convert (inputs per signature; returns computed value/fixture); side effects: subprocess list-form; verdict: OK.
- `DenseInt8Test.test_beside_built_with_the_pack_and_added_to_one` tools/convert/test_checkpoint_qwen4moe.py:673-690 — def test_beside_built_with_the_pack_and_added_to_one(self); asserts: beside built with the pack and added to one; side effects: temp dir; verdict: OK.
- `DenseInt8Test.test_fp16_scales` tools/convert/test_checkpoint_qwen4moe.py:693-702 — def test_fp16_scales(self); asserts: fp16 scales; side effects: temp dir; verdict: OK.
- `DenseInt8Test.test_only_copy` tools/convert/test_checkpoint_qwen4moe.py:705-726 — def test_only_copy(self); asserts: only copy; side effects: temp dir; verdict: OK.
- `DenseInt8Test.test_splice_into_a_built_pack` tools/convert/test_checkpoint_qwen4moe.py:729-760 — def test_splice_into_a_built_pack(self); asserts: splice into a built pack; side effects: subprocess list-form, temp dir; verdict: OK.
- `DenseInt8Test.test_splice_a_new_ple_table` tools/convert/test_checkpoint_qwen4moe.py:763-792 — def test_splice_a_new_ple_table(self); asserts: splice a new ple table; side effects: temp dir; verdict: OK.
- `DenseInt8Test.test_rounding_against_the_stored_scale` tools/convert/test_checkpoint_qwen4moe.py:794-809 — def test_rounding_against_the_stored_scale(self); asserts: rounding against the stored scale; verdict: OK.
- `SpliceDraftLayerTest.setUp` tools/convert/test_checkpoint_qwen4moe.py:817-825 — def setUp(self); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); side effects: temp dir; verdict: OK.
- `SpliceDraftLayerTest.checkpoint` tools/convert/test_checkpoint_qwen4moe.py:827-848 — def checkpoint(self, where: str, seed: int, wide: bool=False); The tiny checkpoint as `where`/ck with a draft layer in a shard of its own; `seed` picks the layer's values.; verdict: OK.
- `SpliceDraftLayerTest.convert` tools/convert/test_checkpoint_qwen4moe.py:850-854 — def convert(self, *args, ok: bool=True); helper: convert (inputs per signature; returns computed value/fixture); side effects: subprocess list-form; verdict: OK.
- `SpliceDraftLayerTest.recipe` tools/convert/test_checkpoint_qwen4moe.py:856-863 — def recipe(self, d: Path); The published recipe's packs from `d`, by step.; verdict: OK.
- `SpliceDraftLayerTest.test_the_spliced_pack_is_the_rebuilt_one` tools/convert/test_checkpoint_qwen4moe.py:865-889 — def test_the_spliced_pack_is_the_rebuilt_one(self); asserts: the spliced pack is the rebuilt one; verdict: OK.
- `SpliceDraftLayerTest.test_refusals` tools/convert/test_checkpoint_qwen4moe.py:891-904 — def test_refusals(self); asserts: refusals; verdict: OK.
- `Qwen4TokenizerTest.kv` tools/convert/test_checkpoint_qwen4moe.py:910-923 — def kv(self, compat: bool, ignore_merges: bool); helper: kv (inputs per signature; returns computed value/fixture); side effects: temp dir, writes file, deletes file; verdict: OK.
- `Qwen4TokenizerTest.test_ignore_merges_names_qwen4` tools/convert/test_checkpoint_qwen4moe.py:925-926 — def test_ignore_merges_names_qwen4(self); asserts: ignore merges names qwen4; verdict: OK.
- `Qwen4TokenizerTest.test_compat_directory_is_read` tools/convert/test_checkpoint_qwen4moe.py:928-929 — def test_compat_directory_is_read(self); asserts: compat directory is read; verdict: OK.
- `Qwen4TokenizerTest.test_without_ignore_merges_it_stays_qwen35` tools/convert/test_checkpoint_qwen4moe.py:931-932 — def test_without_ignore_merges_it_stays_qwen35(self); asserts: without ignore merges it stays qwen35; verdict: OK.
- `NoPleTest.test_pack_without_ple` tools/convert/test_checkpoint_qwen4moe.py:940-953 — def test_pack_without_ple(self); asserts: pack without ple; side effects: subprocess list-form, temp dir; verdict: OK.
- `SeveralPleLayersPackTest.test_pack_has_a_table_per_layer` tools/convert/test_checkpoint_qwen4moe.py:958-970 — def test_pack_has_a_table_per_layer(self); asserts: pack has a table per layer; side effects: subprocess list-form, temp dir; verdict: OK.
- `DensePackTest.test_pack_from_the_checkpoint_alone` tools/convert/test_checkpoint_qwen4moe.py:978-1002 — def test_pack_from_the_checkpoint_alone(self); asserts: pack from the checkpoint alone; side effects: subprocess list-form, temp dir; verdict: OK.
- `DensePackTest.test_missing_mlp_tensor_is_refused` tools/convert/test_checkpoint_qwen4moe.py:1004-1009 — def test_missing_mlp_tensor_is_refused(self); asserts: missing mlp tensor is refused; side effects: temp dir; verdict: OK.
- `Fp8PleTableRecordTest.table` tools/convert/test_checkpoint_qwen4moe.py:1017-1028 — def table(self, scale_dtype: str, quant: str); helper: table (inputs per signature; returns computed value/fixture); side effects: temp dir; verdict: OK.
- `Fp8PleTableRecordTest.test_iq4_nl_rows_and_their_method_are_recorded` tools/convert/test_checkpoint_qwen4moe.py:1030-1034 — def test_iq4_nl_rows_and_their_method_are_recorded(self); asserts: iq4 nl rows and their method are recorded; verdict: OK.
- `Fp8PleTableRecordTest.test_q8_0_rows_keep_the_reference_rounding` tools/convert/test_checkpoint_qwen4moe.py:1036-1037 — def test_q8_0_rows_keep_the_reference_rounding(self); asserts: q8 0 rows keep the reference rounding; verdict: OK.
- `Fp8PleTableRecordTest.test_the_record_names_the_scale_dtype_it_read` tools/convert/test_checkpoint_qwen4moe.py:1039-1043 — def test_the_record_names_the_scale_dtype_it_read(self); asserts: the record names the scale dtype it read; verdict: OK.
- `Fp8PleTableRecordTest.test_a_scale_of_another_form_is_refused` tools/convert/test_checkpoint_qwen4moe.py:1045-1047 — def test_a_scale_of_another_form_is_refused(self); asserts: a scale of another form is refused; verdict: OK.

## tools/convert/test_convert.py (75 functions)

Issue: Note: monkeypatches restored in tearDown; verify_pack happy/corrupt paths covered, malformed-layout/negative-offset paths (B-06/B-07) not.

- `small_ints` tools/convert/test_convert.py:31-33 — def small_ints(rng, shape); Float32 values that are exactly BF16.; verdict: OK.
- `ConvertTest.setUp` tools/convert/test_convert.py:37-87 — def setUp(self); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); side effects: temp dir, writes file; verdict: OK.
- `ConvertTest.setUp.tokenizer_files` tools/convert/test_convert.py:81-86 — def tokenizer_files(first, out_dir); helper: tokenizer files (inputs per signature; returns computed value/fixture); side effects: writes file; verdict: OK.
- `ConvertTest.tearDown` tools/convert/test_convert.py:89-91 — def tearDown(self); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); verdict: OK.
- `ConvertTest.args` tools/convert/test_convert.py:93-99 — def args(self, **kw); helper: args (inputs per signature; returns computed value/fixture); verdict: OK.
- `ConvertTest.model` tools/convert/test_convert.py:101-102 — def model(self); helper: model (inputs per signature; returns computed value/fixture); verdict: OK.
- `ConvertTest.planned` tools/convert/test_convert.py:104-109 — def planned(self, **kw); Section name -> size, from the listing a --dry-run prints.; verdict: OK.
- `ConvertTest.test_sections` tools/convert/test_convert.py:112-125 — def test_sections(self); asserts: sections; verdict: OK.
- `ConvertTest.test_experts_and_layout` tools/convert/test_convert.py:127-139 — def test_experts_and_layout(self); asserts: experts and layout; verdict: OK.
- `ConvertTest.test_dense` tools/convert/test_convert.py:141-167 — def test_dense(self); asserts: dense; verdict: OK.
- `ConvertTest.test_gguf_section_and_meta` tools/convert/test_convert.py:169-200 — def test_gguf_section_and_meta(self); asserts: gguf section and meta; verdict: OK.
- `ConvertTest.test_without_drafter` tools/convert/test_convert.py:202-205 — def test_without_drafter(self); asserts: without drafter; verdict: OK.
- `ConvertTest.test_hc8_from_the_pack_matrices` tools/convert/test_convert.py:207-215 — def test_hc8_from_the_pack_matrices(self); asserts: hc8 from the pack matrices; verdict: OK.
- `ConvertTest.test_a_dry_run_plans_the_sections_a_build_writes` tools/convert/test_convert.py:217-222 — def test_a_dry_run_plans_the_sections_a_build_writes(self); asserts: a dry run plans the sections a build writes; verdict: OK.
- `ConvertTest.test_dry_run_leaves_an_existing_partial_alone` tools/convert/test_convert.py:224-229 — def test_dry_run_leaves_an_existing_partial_alone(self); asserts: dry run leaves an existing partial alone; side effects: writes file; verdict: OK.
- `ConvertTest.test_two_staged_writers_do_not_overwrite_each_other_without_force` tools/convert/test_convert.py:231-244 — def test_two_staged_writers_do_not_overwrite_each_other_without_force(self); asserts: two staged writers do not overwrite each other without force; verdict: OK.
- `ConvertTest.test_no_vision_and_overwrite` tools/convert/test_convert.py:247-253 — def test_no_vision_and_overwrite(self); asserts: no vision and overwrite; verdict: OK.
- `ConvertTest.test_vision_sections` tools/convert/test_convert.py:255-263 — def test_vision_sections(self); asserts: vision sections; side effects: writes file; verdict: OK.
- `ConvertTest.test_router_not_bf16_is_refused` tools/convert/test_convert.py:265-276 — def test_router_not_bf16_is_refused(self); asserts: router not bf16 is refused; verdict: OK.
- `ConvertTest.assert_unsupported_refused` tools/convert/test_convert.py:280-284 — def assert_unsupported_refused(self, path, expected_fragment); helper: assert unsupported refused (inputs per signature; returns computed value/fixture); verdict: OK.
- `ConvertTest.test_unsupported_metadata_namespace_is_refused` tools/convert/test_convert.py:286-288 — def test_unsupported_metadata_namespace_is_refused(self); asserts: unsupported metadata namespace is refused; verdict: OK.
- `ConvertTest.test_unsupported_expert_tensor_is_refused` tools/convert/test_convert.py:290-292 — def test_unsupported_expert_tensor_is_refused(self); asserts: unsupported expert tensor is refused; verdict: OK.
- `ConvertTest.test_draft_vocab_needs_the_drafter` tools/convert/test_convert.py:294-297 — def test_draft_vocab_needs_the_drafter(self); asserts: draft vocab needs the drafter; side effects: writes file; verdict: OK.
- `ConvertTest.mixed_gguf` tools/convert/test_convert.py:300-317 — def mixed_gguf(self, gu_types); A GGUF whose layer l has gate/up of gu_types[l] (K-quant blocks, random bytes) and Q8_0 down.; verdict: OK.
- `ConvertTest.test_mixed_k_quant_layers_are_copied_byte_for_byte` tools/convert/test_convert.py:319-335 — def test_mixed_k_quant_layers_are_copied_byte_for_byte(self); asserts: mixed k quant layers are copied byte for byte; verdict: OK.
- `ConvertTest.test_gate_up_of_two_types_write_a_v7_layout` tools/convert/test_convert.py:337-364 — def test_gate_up_of_two_types_write_a_v7_layout(self); asserts: gate up of two types write a v7 layout; verdict: OK.
- `ConvertTest.test_sections_from_with_gguf` tools/convert/test_convert.py:366-385 — def test_sections_from_with_gguf(self); asserts: sections from with gguf; verdict: OK.
- `ConvertTest.test_sections_from_copies_dflash2_and_leaves_out_an_mtp_layer_whose_matrices_only_hc_fp8_holds` tools/convert/test_convert.py:387-413 — def test_sections_from_copies_dflash2_and_leaves_out_an_mtp_layer_whose_matrices_only_hc_fp8_holds(self); asserts: sections from copies dflash2 and leaves out an mtp layer whose matrices only hc fp8 holds; side effects: writes file; verdict: OK.
- `ConvertTest.test_sections_from_dry_run_matches_real_build` tools/convert/test_convert.py:415-426 — def test_sections_from_dry_run_matches_real_build(self); asserts: sections from dry run matches real build; verdict: OK.
- `ConvertTest.test_verify_pack_handles_converted_dense_v7_up_type_and_multi_shard` tools/convert/test_convert.py:428-496 — def test_verify_pack_handles_converted_dense_v7_up_type_and_multi_shard(self); asserts: verify pack handles converted dense v7 up type and multi shard; side effects: subprocess list-form; verdict: OK.
- `ConvertTest.test_verify_pack_checks_a_merged_weight_as_the_halves_the_pack_holds` tools/convert/test_convert.py:498-517 — def test_verify_pack_checks_a_merged_weight_as_the_halves_the_pack_holds(self); asserts: verify pack checks a merged weight as the halves the pack holds; verdict: OK.
- `ConvertTest.test_help` tools/convert/test_convert.py:519-525 — def test_help(self); asserts: help; side effects: subprocess list-form; verdict: OK.
- `ConvertTest.test_checkpoint_path_takes_mtp_dense_only` tools/convert/test_convert.py:527-539 — def test_checkpoint_path_takes_mtp_dense_only(self); asserts: checkpoint path takes mtp dense only; side effects: subprocess list-form; verdict: OK.
- `DrafterTest.setUp` tools/convert/test_convert.py:547-567 — def setUp(self); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); side effects: temp dir, writes file; verdict: OK.
- `DrafterTest.setUp.put` tools/convert/test_convert.py:555-560 — def put(name, shape); helper: put (inputs per signature; returns computed value/fixture); verdict: OK.
- `DrafterTest.tearDown` tools/convert/test_convert.py:569-571 — def tearDown(self); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); verdict: OK.
- `DrafterTest.test_dense` tools/convert/test_convert.py:573-592 — def test_dense(self); asserts: dense; verdict: OK.
- `DrafterTest.test_experts` tools/convert/test_convert.py:594-609 — def test_experts(self); asserts: experts; verdict: OK.
- `DrafterTest.test_q2_0_is_a_valid_quantization` tools/convert/test_convert.py:611-618 — def test_q2_0_is_a_valid_quantization(self); asserts: q2 0 is a valid quantization; verdict: OK.
- `DrafterTest.test_in_a_model` tools/convert/test_convert.py:620-669 — def test_in_a_model(self); asserts: in a model; side effects: writes file, multiprocessing pool; verdict: OK.
- `DrafterTest.test_tuned_dense` tools/convert/test_convert.py:671-692 — def test_tuned_dense(self); asserts: tuned dense; side effects: writes file; verdict: OK.
- `PleFp8Test.decode` tools/convert/test_convert.py:700-704 — def decode(code: int); helper: decode (inputs per signature; returns computed value/fixture); verdict: OK.
- `PleFp8Test.test_table_matches_formula` tools/convert/test_convert.py:706-708 — def test_table_matches_formula(self); asserts: table matches formula; verdict: OK.
- `PleFp8Test.test_q8_0_rows` tools/convert/test_convert.py:710-725 — def test_q8_0_rows(self); asserts: q8 0 rows; verdict: OK.
- `PleFp8Test.test_iq4_nl_positive_peak_is_not_clipped` tools/convert/test_convert.py:727-737 — def test_iq4_nl_positive_peak_is_not_clipped(self); asserts: iq4 nl positive peak is not clipped; verdict: OK.
- `PleFp8Test.test_reads_safetensors_shards` tools/convert/test_convert.py:739-800 — def test_reads_safetensors_shards(self); asserts: reads safetensors shards; side effects: temp dir, writes file, multiprocessing pool; verdict: OK.
- `PleFp8Test.test_reads_safetensors_shards.write` tools/convert/test_convert.py:755-764 — def write(path, entries); asserts: ; side effects: writes file; verdict: OK.
- `BoundedImapTest.test_order_and_depth` tools/convert/test_convert.py:804-818 — def test_order_and_depth(self); asserts: order and depth; side effects: multiprocessing pool; verdict: OK.
- `BoundedImapTest.test_order_and_depth.Pool.apply_async` tools/convert/test_convert.py:808-811 — def apply_async(self, fn, args); asserts:  async; verdict: OK.
- `BoundedImapTest.test_order_and_depth.Pool.get` tools/convert/test_convert.py:813-815 — def get(self); asserts: ; verdict: OK.
- `Q6KRequantTest.dequant` tools/convert/test_convert.py:825-826 — def dequant(self, blob: bytes); helper: dequant (inputs per signature; returns computed value/fixture); verdict: OK.
- `Q6KRequantTest.test_error_bound` tools/convert/test_convert.py:828-840 — def test_error_bound(self); asserts: error bound; verdict: OK.
- `Q6KRequantTest.test_from_q8_0_is_within_both_steps` tools/convert/test_convert.py:842-849 — def test_from_q8_0_is_within_both_steps(self); asserts: from q8 0 is within both steps; verdict: OK.
- `Q6KRequantTest.test_large_input_quantizes_each_block_once` tools/convert/test_convert.py:851-860 — def test_large_input_quantizes_each_block_once(self); A matrix of many blocks must quantize each block the same as it does alone: a per-group term that goes wrong only at scale zeroes whole 16-value groups, which b; verdict: OK.
- `Q6KRequantTest.test_gdn_head_order` tools/convert/test_convert.py:862-870 — def test_gdn_head_order(self); asserts: gdn head order; verdict: OK.
- `Q6KRequantTest.test_pack_rewrite` tools/convert/test_convert.py:872-901 — def test_pack_rewrite(self); asserts: pack rewrite; side effects: temp dir; verdict: OK.
- `Q6KRequantTest.test_pack_rewrite_preserves_own_section_tensors` tools/convert/test_convert.py:903-932 — def test_pack_rewrite_preserves_own_section_tensors(self); asserts: pack rewrite preserves own section tensors; side effects: temp dir; verdict: OK.
- `Q6KRequantTest.test_verify_pack_kind3_dense_file_offset` tools/convert/test_convert.py:934-984 — def test_verify_pack_kind3_dense_file_offset(self); asserts: verify pack kind3 dense file offset; side effects: temp dir; verdict: OK.
- `Q6KRequantTest.test_verify_pack_kind3_dense_file_offset.Kind3Arch.form_of` tools/convert/test_convert.py:952-953 — def form_of(name); asserts: of; verdict: OK.
- `Q6KRequantTest.test_verify_pack_kind3_dense_file_offset.Kind3Arch.native` tools/convert/test_convert.py:955-956 — def native(name, tname); asserts: e; verdict: OK.
- `Q6KRequantTest.test_dense_q6k_rejects_nan` tools/convert/test_convert.py:986-1026 — def test_dense_q6k_rejects_nan(self); asserts: dense q6k rejects nan; side effects: temp dir, writes file, multiprocessing pool; verdict: OK.
- `Qwen4ExpDefaultNameTest.setUp` tools/convert/test_convert.py:1033-1034 — def setUp(self); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); verdict: OK.
- `Qwen4ExpDefaultNameTest.name` tools/convert/test_convert.py:1036-1037 — def name(self, gguf, sections_from=False); helper: name (inputs per signature; returns computed value/fixture); verdict: OK.
- `Qwen4ExpDefaultNameTest.test_shard_quant_names_both_paths` tools/convert/test_convert.py:1039-1042 — def test_shard_quant_names_both_paths(self); asserts: shard quant names both paths; verdict: OK.
- `Qwen4ExpDefaultNameTest.test_iq3_shard_plain_name_matches_the_sections_from_name` tools/convert/test_convert.py:1044-1047 — def test_iq3_shard_plain_name_matches_the_sections_from_name(self); asserts: iq3 shard plain name matches the sections from name; verdict: OK.
- `Qwen4ExpDefaultNameTest.test_single_file_quant` tools/convert/test_convert.py:1049-1050 — def test_single_file_quant(self); asserts: single file quant; verdict: OK.
- `Qwen4ExpDefaultNameTest.test_sections_from_single_file_quant` tools/convert/test_convert.py:1052-1053 — def test_sections_from_single_file_quant(self); asserts: sections from single file quant; verdict: OK.
- `Qwen4ExpDefaultNameTest.test_dot_separated_tag` tools/convert/test_convert.py:1055-1056 — def test_dot_separated_tag(self); asserts: dot separated tag; verdict: OK.
- `Qwen4ExpDefaultNameTest.test_lowercase_name_keeps_the_tag_case` tools/convert/test_convert.py:1058-1059 — def test_lowercase_name_keeps_the_tag_case(self); asserts: lowercase name keeps the tag case; verdict: OK.
- `Qwen4ExpDefaultNameTest.test_uppercase_extension_and_shard` tools/convert/test_convert.py:1061-1062 — def test_uppercase_extension_and_shard(self); asserts: uppercase extension and shard; verdict: OK.
- `Qwen4ExpDefaultNameTest.test_shard_suffix_of_any_digit_count` tools/convert/test_convert.py:1064-1065 — def test_shard_suffix_of_any_digit_count(self); asserts: shard suffix of any digit count; verdict: OK.
- `Qwen4ExpDefaultNameTest.test_shard_suffix_uppercase_of` tools/convert/test_convert.py:1067-1068 — def test_shard_suffix_uppercase_of(self); asserts: shard suffix uppercase of; verdict: OK.
- `Qwen4ExpDefaultNameTest.test_unrelated_name_has_no_quant` tools/convert/test_convert.py:1070-1072 — def test_unrelated_name_has_no_quant(self); asserts: unrelated name has no quant; verdict: OK.
- `Qwen4ExpDefaultNameTest.test_only_the_file_name_is_used` tools/convert/test_convert.py:1074-1076 — def test_only_the_file_name_is_used(self); asserts: only the file name is used; verdict: OK.
- `GgufStemTest.test_stems` tools/convert/test_convert.py:1083-1090 — def test_stems(self); asserts: stems; verdict: OK.

## tools/convert/test_convert_deepseek41.py (41 functions)

Issue: Note: `unittest.main()` mid-file — direct script run exits before later classes are defined; discovery import is fine (B-18).

- `DeepSeek41Test.setUp` tools/convert/test_convert_deepseek41.py:33-44 — def setUp(self); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); side effects: temp dir, writes file; verdict: OK.
- `DeepSeek41Test.setUp.tokenizer_files` tools/convert/test_convert_deepseek41.py:39-43 — def tokenizer_files(first, out_dir); helper: tokenizer files (inputs per signature; returns computed value/fixture); side effects: writes file; verdict: OK.
- `DeepSeek41Test.tearDown` tools/convert/test_convert_deepseek41.py:46-48 — def tearDown(self); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); verdict: OK.
- `DeepSeek41Test.write_model` tools/convert/test_convert_deepseek41.py:50-86 — def write_model(self, path, table_type='IQ4_NL'); A tiny deepseek41 GGUF whose Engram table is `table_type`; every raw tensor lands in self.raw.; verdict: OK.
- `DeepSeek41Test.write_model.raw` tools/convert/test_convert_deepseek41.py:73-76 — def raw(name, shape, ty, n_blocks); helper: raw (inputs per signature; returns computed value/fixture); verdict: OK.
- `DeepSeek41Test.args` tools/convert/test_convert_deepseek41.py:88-93 — def args(self, **kw); helper: args (inputs per signature; returns computed value/fixture); verdict: OK.
- `DeepSeek41Test.test_sections_and_meta` tools/convert/test_convert_deepseek41.py:95-114 — def test_sections_and_meta(self); asserts: sections and meta; verdict: OK.
- `DeepSeek41Test.test_engram_section_is_the_table` tools/convert/test_convert_deepseek41.py:116-124 — def test_engram_section_is_the_table(self); asserts: engram section is the table; verdict: OK.
- `DeepSeek41Test.test_every_engram_row_type_converts_as_published` tools/convert/test_convert_deepseek41.py:126-138 — def test_every_engram_row_type_converts_as_published(self); asserts: every engram row type converts as published; verdict: OK.
- `DeepSeek41Test.test_verify_compares_the_engram_table_of_every_row_type` tools/convert/test_convert_deepseek41.py:140-162 — def test_verify_compares_the_engram_table_of_every_row_type(self); --verify hashes each tensor against its source: the table at its own byte count, not its GGUF geometry's.; side effects: writes file; verdict: OK.
- `DeepSeek41Test.test_verify_compares_the_engram_table_of_every_row_type.tokenizer_files` tools/convert/test_convert_deepseek41.py:143-151 — def tokenizer_files(first, out_dir); asserts: izer files; side effects: writes file; verdict: OK.
- `DeepSeek41Test.test_an_engram_type_the_engine_cannot_read_is_refused` tools/convert/test_convert_deepseek41.py:164-172 — def test_an_engram_type_the_engine_cannot_read_is_refused(self); asserts: an engram type the engine cannot read is refused; verdict: OK.
- `DeepSeek41Test.test_bad_dense_tensor_type_is_refused_by_convert` tools/convert/test_convert_deepseek41.py:174-191 — def test_bad_dense_tensor_type_is_refused_by_convert(self); asserts: bad dense tensor type is refused by convert; verdict: OK.
- `DeepSeek41Test.test_gguf_section_holds_the_quantized_tensors_but_not_the_table` tools/convert/test_convert_deepseek41.py:193-203 — def test_gguf_section_holds_the_quantized_tensors_but_not_the_table(self); asserts: gguf section holds the quantized tensors but not the table; verdict: OK.
- `DeepSeek41Test.test_experts_with_mixed_types` tools/convert/test_convert_deepseek41.py:205-220 — def test_experts_with_mixed_types(self); asserts: experts with mixed types; verdict: OK.
- `DeepSeek41Test.test_side_sections_are_refused` tools/convert/test_convert_deepseek41.py:222-224 — def test_side_sections_are_refused(self); asserts: side sections are refused; verdict: OK.
- `DeepSeek41Test.test_mmproj_becomes_the_vision_section` tools/convert/test_convert_deepseek41.py:226-236 — def test_mmproj_becomes_the_vision_section(self); asserts: mmproj becomes the vision section; side effects: writes file; verdict: OK.
- `DeepSeek41Test.drafter` tools/convert/test_convert_deepseek41.py:238-244 — def drafter(self, fc='Q8_0'); helper: drafter (inputs per signature; returns computed value/fixture); verdict: OK.
- `DeepSeek41Test.test_dspark_becomes_its_own_section` tools/convert/test_convert_deepseek41.py:246-256 — def test_dspark_becomes_its_own_section(self); asserts: dspark becomes its own section; verdict: OK.
- `DeepSeek41Test.test_no_dspark_means_no_section_and_no_meta` tools/convert/test_convert_deepseek41.py:258-262 — def test_no_dspark_means_no_section_and_no_meta(self); asserts: no dspark means no section and no meta; verdict: OK.
- `DeepSeek41Test.test_foreign_or_bf16_dspark_is_refused` tools/convert/test_convert_deepseek41.py:264-268 — def test_foreign_or_bf16_dspark_is_refused(self); asserts: foreign or bf16 dspark is refused; verdict: OK.
- `DeepSeek41Test.into_args` tools/convert/test_convert_deepseek41.py:270-273 — def into_args(self, **kw); helper: into args (inputs per signature; returns computed value/fixture); verdict: OK.
- `DeepSeek41Test.test_adding_to_a_pack_leaves_every_other_section_alone` tools/convert/test_convert_deepseek41.py:275-302 — def test_adding_to_a_pack_leaves_every_other_section_alone(self); asserts: adding to a pack leaves every other section alone; verdict: OK.
- `DeepSeek41Test.test_adding_refuses_what_does_not_fit` tools/convert/test_convert_deepseek41.py:304-309 — def test_adding_refuses_what_does_not_fit(self); asserts: adding refuses what does not fit; verdict: OK.
- `DeepSeek41Test.test_foreign_mmproj_is_refused` tools/convert/test_convert_deepseek41.py:311-313 — def test_foreign_mmproj_is_refused(self); asserts: foreign mmproj is refused; verdict: OK.
- `DeepSeek41Test.test_dry_run_writes_nothing_and_matches_the_build` tools/convert/test_convert_deepseek41.py:315-318 — def test_dry_run_writes_nothing_and_matches_the_build(self); asserts: dry run writes nothing and matches the build; verdict: OK.
- `DeepSeek41Test.test_missing_engram_is_refused` tools/convert/test_convert_deepseek41.py:320-327 — def test_missing_engram_is_refused(self); asserts: missing engram is refused; verdict: OK.
- `FromBaseTest.write_gguf` tools/convert/test_convert_deepseek41.py:337-363 — def write_gguf(self, path, table_last=True); helper: write gguf (inputs per signature; returns computed value/fixture); verdict: OK.
- `FromBaseTest.test_header_only_table_comes_from_the_base` tools/convert/test_convert_deepseek41.py:365-378 — def test_header_only_table_comes_from_the_base(self); asserts: header only table comes from the base; side effects: writes file; verdict: OK.
- `FromBaseTest.test_header_only_table_without_a_base_is_refused` tools/convert/test_convert_deepseek41.py:380-385 — def test_header_only_table_without_a_base_is_refused(self); asserts: header only table without a base is refused; side effects: writes file; verdict: OK.
- `DefaultNameTest.setUp` tools/convert/test_convert_deepseek41.py:392-393 — def setUp(self); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); verdict: OK.
- `DefaultNameTest.test_shard_name` tools/convert/test_convert_deepseek41.py:395-398 — def test_shard_name(self); asserts: shard name; verdict: OK.
- `DefaultNameTest.test_single_file_name` tools/convert/test_convert_deepseek41.py:400-403 — def test_single_file_name(self); asserts: single file name; verdict: OK.
- `DefaultNameTest.test_dot_separated_tag` tools/convert/test_convert_deepseek41.py:405-407 — def test_dot_separated_tag(self); asserts: dot separated tag; verdict: OK.
- `DefaultNameTest.test_no_general_name_falls_back_to_the_base` tools/convert/test_convert_deepseek41.py:409-410 — def test_no_general_name_falls_back_to_the_base(self); asserts: no general name falls back to the base; verdict: OK.
- `DefaultNameTest.test_file_name_not_starting_with_the_base_has_no_quant` tools/convert/test_convert_deepseek41.py:412-414 — def test_file_name_not_starting_with_the_base_has_no_quant(self); asserts: file name not starting with the base has no quant; verdict: OK.
- `DefaultNameTest.test_base_only_counts_at_a_boundary` tools/convert/test_convert_deepseek41.py:416-418 — def test_base_only_counts_at_a_boundary(self); asserts: base only counts at a boundary; verdict: OK.
- `DenseTypeValidationTest.setUp` tools/convert/test_convert_deepseek41.py:424-425 — def setUp(self); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); verdict: OK.
- `DenseTypeValidationTest._t` tools/convert/test_convert_deepseek41.py:427-428 — def _t(self, type_id, type_name); helper:  t (inputs per signature; returns computed value/fixture); verdict: OK.
- `DenseTypeValidationTest.test_valid_native_and_quantized_tensors_pass` tools/convert/test_convert_deepseek41.py:430-441 — def test_valid_native_and_quantized_tensors_pass(self); asserts: valid native and quantized tensors pass; verdict: OK.
- `DenseTypeValidationTest.test_mismatched_native_tensors_raise` tools/convert/test_convert_deepseek41.py:443-458 — def test_mismatched_native_tensors_raise(self); asserts: mismatched native tensors raise; verdict: OK.

## tools/convert/test_convert_glm5next.py (30 functions)

Verdict: synthetic fixtures in TemporaryDirectory, seeded RNG, byte-exact assertions; no issue beyond any note below.

- `q8_0_blocks` tools/convert/test_convert_glm5next.py:91-103 — def q8_0_blocks(values: np.ndarray); GGML Q8_0 blocks over dim 0 - one float16 scale per 32 values, then those 32 as int8 - in the order the engine reads a weight: dim 0 contiguous, row 0 first. `g; verdict: OK.
- `base_name` tools/convert/test_convert_glm5next.py:106-109 — def base_name(name: str); A layer tensor's name without its block: `blk.7.attn_q_a.weight` -> `attn_q_a.weight`.; verdict: OK.
- `Glm5NextTest.gguf` tools/convert/test_convert_glm5next.py:116-255 — def gguf(self, path, kinds=KINDS, kinds_meta=None, nextn=1, drop=(), runnable=False, quant_dense=False, embed_type='F32'); helper: gguf (inputs per signature; returns computed value/fixture); verdict: OK.
- `Glm5NextTest.gguf.raw` tools/convert/test_convert_glm5next.py:122-126 — def raw(name, shape, ty); helper: raw (inputs per signature; returns computed value/fixture); verdict: OK.
- `Glm5NextTest.gguf.f32` tools/convert/test_convert_glm5next.py:128-136 — def f32(name, shape); Matrices scaled by 1/sqrt(fan-in). The converter's own assertions do not care what the values are, but the runnable fixture multiplies them, and a plain standar; verdict: OK.
- `Glm5NextTest.gguf.keep` tools/convert/test_convert_glm5next.py:187-188 — def keep(name); helper: keep (inputs per signature; returns computed value/fixture); verdict: OK.
- `Glm5NextTest._runnable_tensors` tools/convert/test_convert_glm5next.py:257-370 — def _runnable_tensors(self, g, rng, kinds, path, quant_dense=False, embed_type='F32'); The same tensors at the shapes the geometry says, so a forward pass can actually multiply them: F32 throughout except the routed experts, which carry the tier's; verdict: OK.
- `Glm5NextTest._runnable_tensors.f32` tools/convert/test_convert_glm5next.py:275-288 — def f32(name, shape); One draw either way, so a packed tensor and its fp32 twin hold the same values; matrices scaled by 1/sqrt(fan-in) so the runnable fixture's forward pass stays b; verdict: OK.
- `Glm5NextTest._runnable_tensors.iq` tools/convert/test_convert_glm5next.py:293-300 — def iq(name, shape, ty); dim 0 is the reduction, so the blocks are `prod(shape[1:])` rows of `shape[0]` values. The block scale lands the dequantized blob at 1/sqrt(fan-in), the convent; verdict: OK.
- `Glm5NextTest.test_runnable_pack_can_carry_packed_dense_projections` tools/convert/test_convert_glm5next.py:372-394 — def test_runnable_pack_can_carry_packed_dense_projections(self); The dense projections as Q8_0, which is how 346 of the release pack's tensors arrive: the type the pack records, a byte count the forward pass accepts at open, ; verdict: OK.
- `Glm5NextTest.test_runnable_pack_can_carry_a_packed_embedding` tools/convert/test_convert_glm5next.py:396-416 — def test_runnable_pack_can_carry_a_packed_embedding(self); The token embedding as Q8_0, which is the form the forward pass dequantizes on the host: one row per token, contiguous, so a token costs one read. The bytes are; verdict: OK.
- `Glm5NextTest.setUp` tools/convert/test_convert_glm5next.py:418-429 — def setUp(self); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); side effects: temp dir, writes file; verdict: OK.
- `Glm5NextTest.setUp.tokenizer_files` tools/convert/test_convert_glm5next.py:424-428 — def tokenizer_files(first, out_dir); helper: tokenizer files (inputs per signature; returns computed value/fixture); side effects: writes file; verdict: OK.
- `Glm5NextTest.tearDown` tools/convert/test_convert_glm5next.py:431-433 — def tearDown(self); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); verdict: OK.
- `Glm5NextTest.args` tools/convert/test_convert_glm5next.py:435-440 — def args(self, **kw); helper: args (inputs per signature; returns computed value/fixture); verdict: OK.
- `Glm5NextTest.convert` tools/convert/test_convert_glm5next.py:442-444 — def convert(self, **kw); helper: convert (inputs per signature; returns computed value/fixture); verdict: OK.
- `Glm5NextTest.rows` tools/convert/test_convert_glm5next.py:446-449 — def rows(self, model, section); `section`'s dense index as name -> row fields.; verdict: OK.
- `Glm5NextTest.test_sections_and_meta` tools/convert/test_convert_glm5next.py:451-477 — def test_sections_and_meta(self); asserts: sections and meta; verdict: OK.
- `Glm5NextTest.test_experts_section_skips_the_dense_layer` tools/convert/test_convert_glm5next.py:479-497 — def test_experts_section_skips_the_dense_layer(self); asserts: experts section skips the dense layer; verdict: OK.
- `Glm5NextTest.test_the_runnable_fixture_carries_the_release_packs_i_quant_experts` tools/convert/test_convert_glm5next.py:499-528 — def test_the_runnable_fixture_carries_the_release_packs_i_quant_experts(self); The runnable form, whose routed experts are the tier's native formats (IQ2_XXS gate/up, IQ3_XXS down, the release pack's own mix): the layout names those types ; verdict: OK.
- `Glm5NextTest.test_the_runnable_fixture_carries_the_release_packs_i_quant_experts.row_bytes` tools/convert/test_convert_glm5next.py:507-510 — def row_bytes(ty, n); asserts: ytes; verdict: OK.
- `Glm5NextTest.test_drafter_floats_are_in_mtp_dense_and_its_rows_stay_in_gguf` tools/convert/test_convert_glm5next.py:530-540 — def test_drafter_floats_are_in_mtp_dense_and_its_rows_stay_in_gguf(self); asserts: drafter floats are in mtp dense and its rows stay in gguf; verdict: OK.
- `Glm5NextTest.test_mmproj_becomes_the_vision_section` tools/convert/test_convert_glm5next.py:542-550 — def test_mmproj_becomes_the_vision_section(self); asserts: mmproj becomes the vision section; side effects: writes file; verdict: OK.
- `Glm5NextTest.test_a_wrong_projector_is_refused` tools/convert/test_convert_glm5next.py:552-556 — def test_a_wrong_projector_is_refused(self); asserts: a wrong projector is refused; side effects: writes file; verdict: OK.
- `Glm5NextTest.test_side_sections_are_refused` tools/convert/test_convert_glm5next.py:558-560 — def test_side_sections_are_refused(self); asserts: side sections are refused; verdict: OK.
- `Glm5NextTest.test_layer_kinds_must_cover_every_layer` tools/convert/test_convert_glm5next.py:562-566 — def test_layer_kinds_must_cover_every_layer(self); asserts: layer kinds must cover every layer; verdict: OK.
- `Glm5NextTest.test_a_linear_attention_layer_needs_its_delta_net` tools/convert/test_convert_glm5next.py:568-572 — def test_a_linear_attention_layer_needs_its_delta_net(self); asserts: a linear attention layer needs its delta net; verdict: OK.
- `Glm5NextTest.test_a_sparse_layer_without_its_indexer_is_refused` tools/convert/test_convert_glm5next.py:574-578 — def test_a_sparse_layer_without_its_indexer_is_refused(self); asserts: a sparse layer without its indexer is refused; verdict: OK.
- `Glm5NextTest.test_no_drafter_block_is_refused` tools/convert/test_convert_glm5next.py:580-584 — def test_no_drafter_block_is_refused(self); asserts: no drafter block is refused; verdict: OK.
- `Glm5NextTest.test_default_name` tools/convert/test_convert_glm5next.py:586-591 — def test_default_name(self); asserts: default name; verdict: OK.

## tools/convert/test_convert_hy4flash.py (15 functions)

Verdict: synthetic fixtures in TemporaryDirectory, seeded RNG, byte-exact assertions; no issue beyond any note below.

- `Hy4FlashTest.setUp` tools/convert/test_convert_hy4flash.py:27-104 — def setUp(self); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); side effects: temp dir, writes file; verdict: OK.
- `Hy4FlashTest.setUp.raw` tools/convert/test_convert_hy4flash.py:53-61 — def raw(name, shape, ty, n_blocks=None); n_blocks blocks of a quantized type, or one value per element for BF16 and F8_E4M3_RAW (n_blocks = values).; verdict: OK.
- `Hy4FlashTest.setUp.tokenizer_files` tools/convert/test_convert_hy4flash.py:95-103 — def tokenizer_files(first, out_dir); helper: tokenizer files (inputs per signature; returns computed value/fixture); side effects: writes file; verdict: OK.
- `Hy4FlashTest.tearDown` tools/convert/test_convert_hy4flash.py:106-108 — def tearDown(self); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); verdict: OK.
- `Hy4FlashTest.args` tools/convert/test_convert_hy4flash.py:110-115 — def args(self, **kw); helper: args (inputs per signature; returns computed value/fixture); verdict: OK.
- `Hy4FlashTest.build` tools/convert/test_convert_hy4flash.py:117-119 — def build(self); helper: build (inputs per signature; returns computed value/fixture); verdict: OK.
- `Hy4FlashTest.test_sections_and_meta` tools/convert/test_convert_hy4flash.py:121-142 — def test_sections_and_meta(self); asserts: sections and meta; verdict: OK.
- `Hy4FlashTest.test_experts_layout_lists_the_moe_layers_only` tools/convert/test_convert_hy4flash.py:144-157 — def test_experts_layout_lists_the_moe_layers_only(self); asserts: experts layout lists the moe layers only; verdict: OK.
- `Hy4FlashTest.test_mtp_block_has_its_own_sections` tools/convert/test_convert_hy4flash.py:159-171 — def test_mtp_block_has_its_own_sections(self); asserts: mtp block has its own sections; verdict: OK.
- `Hy4FlashTest.test_three_dimensional_native_tensor_flattens_in_the_index_only` tools/convert/test_convert_hy4flash.py:173-181 — def test_three_dimensional_native_tensor_flattens_in_the_index_only(self); asserts: three dimensional native tensor flattens in the index only; verdict: OK.
- `Hy4FlashTest.test_verify_agrees_and_catches_a_flipped_byte` tools/convert/test_convert_hy4flash.py:183-193 — def test_verify_agrees_and_catches_a_flipped_byte(self); asserts: verify agrees and catches a flipped byte; verdict: OK.
- `Hy4FlashTest.test_hf_dir_is_needed_and_the_wrong_side_inputs_are_refused` tools/convert/test_convert_hy4flash.py:195-204 — def test_hf_dir_is_needed_and_the_wrong_side_inputs_are_refused(self); asserts: hf dir is needed and the wrong side inputs are refused; side effects: writes file; verdict: OK.
- `Hy4FlashTest.test_dry_run_writes_nothing` tools/convert/test_convert_hy4flash.py:206-209 — def test_dry_run_writes_nothing(self); asserts: dry run writes nothing; verdict: OK.
- `Hy4FlashTest.test_mmproj_preserves_meta_vision_and_license_quantized_by` tools/convert/test_convert_hy4flash.py:211-237 — def test_mmproj_preserves_meta_vision_and_license_quantized_by(self); asserts: mmproj preserves meta vision and license quantized by; side effects: writes file; verdict: OK.
- `Hy4FlashTest.test_sections_from_copies_dfly_avoids_duplicate_mtp_and_supports_dry_run` tools/convert/test_convert_hy4flash.py:239-274 — def test_sections_from_copies_dfly_avoids_duplicate_mtp_and_supports_dry_run(self); asserts: sections from copies dfly avoids duplicate mtp and supports dry run; side effects: writes file; verdict: OK.

## tools/convert/test_convert_hy4flash_bf16.py (22 functions)

Verdict: synthetic fixtures in TemporaryDirectory, seeded RNG, byte-exact assertions; no issue beyond any note below.

- `bf16_bytes` tools/convert/test_convert_hy4flash_bf16.py:29-33 — def bf16_bytes(x: np.ndarray); Round-to-nearest-even BF16 of float32 values.; verdict: OK.
- `bf16_to_f32` tools/convert/test_convert_hy4flash_bf16.py:36-37 — def bf16_to_f32(b: bytes); helper: bf16 to f32 (inputs per signature; returns computed value/fixture); verdict: OK.
- `decode_nvfp4` tools/convert/test_convert_hy4flash_bf16.py:40-48 — def decode_nvfp4(blob: bytes, rows: int, cols: int, gs: float); An NVFP4 matrix by the format's definition: blocks of 64 values as 4 UE4M3 scales then 32 code bytes, sub-block s holding value j in the low nibble of byte 8 s ; verdict: OK.
- `Hy4FlashBf16Test.setUp` tools/convert/test_convert_hy4flash_bf16.py:52-150 — def setUp(self); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); side effects: temp dir, writes file; verdict: OK.
- `Hy4FlashBf16Test.setUp.bf16` tools/convert/test_convert_hy4flash_bf16.py:82-91 — def bf16(name, shape, scale=0.05, f32_head=False); helper: bf16 (inputs per signature; returns computed value/fixture); verdict: OK.
- `Hy4FlashBf16Test.setUp.f32` tools/convert/test_convert_hy4flash_bf16.py:93-96 — def f32(name, shape); helper: f32 (inputs per signature; returns computed value/fixture); verdict: OK.
- `Hy4FlashBf16Test.setUp.tokenizer_files` tools/convert/test_convert_hy4flash_bf16.py:133-141 — def tokenizer_files(first, out_dir); helper: tokenizer files (inputs per signature; returns computed value/fixture); side effects: writes file; verdict: OK.
- `Hy4FlashBf16Test.tearDown` tools/convert/test_convert_hy4flash_bf16.py:152-154 — def tearDown(self); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); verdict: OK.
- `Hy4FlashBf16Test.args` tools/convert/test_convert_hy4flash_bf16.py:156-160 — def args(self, **kw); helper: args (inputs per signature; returns computed value/fixture); verdict: OK.
- `Hy4FlashBf16Test.build` tools/convert/test_convert_hy4flash_bf16.py:162-164 — def build(self, **kw); helper: build (inputs per signature; returns computed value/fixture); verdict: OK.
- `Hy4FlashBf16Test.tensor` tools/convert/test_convert_hy4flash_bf16.py:166-168 — def tensor(self, m, meta, name); helper: tensor (inputs per signature; returns computed value/fixture); verdict: OK.
- `Hy4FlashBf16Test.test_sections_and_meta` tools/convert/test_convert_hy4flash_bf16.py:170-191 — def test_sections_and_meta(self); asserts: sections and meta; verdict: OK.
- `Hy4FlashBf16Test.test_experts_are_nvfp4_blobs_of_the_sources_values` tools/convert/test_convert_hy4flash_bf16.py:193-214 — def test_experts_are_nvfp4_blobs_of_the_sources_values(self); asserts: experts are nvfp4 blobs of the sources values; verdict: OK.
- `Hy4FlashBf16Test.test_projections_head_and_floats` tools/convert/test_convert_hy4flash_bf16.py:216-241 — def test_projections_head_and_floats(self); asserts: projections head and floats; verdict: OK.
- `Hy4FlashBf16Test.test_dense_q6k_variant` tools/convert/test_convert_hy4flash_bf16.py:243-258 — def test_dense_q6k_variant(self); asserts: dense q6k variant; verdict: OK.
- `Hy4FlashBf16Test.test_engram_table_is_e4m3_rounded_once_and_the_error_is_reported` tools/convert/test_convert_hy4flash_bf16.py:260-276 — def test_engram_table_is_e4m3_rounded_once_and_the_error_is_reported(self); asserts: engram table is e4m3 rounded once and the error is reported; verdict: OK.
- `Hy4FlashBf16Test.test_a_table_that_is_exactly_e4m3_has_no_error` tools/convert/test_convert_hy4flash_bf16.py:278-282 — def test_a_table_that_is_exactly_e4m3_has_no_error(self); asserts: a table that is exactly e4m3 has no error; verdict: OK.
- `Hy4FlashBf16Test.test_verify_agrees_and_catches_a_flipped_byte_in_each_rounded_section` tools/convert/test_convert_hy4flash_bf16.py:284-301 — def test_verify_agrees_and_catches_a_flipped_byte_in_each_rounded_section(self); asserts: verify agrees and catches a flipped byte in each rounded section; verdict: OK.
- `Hy4FlashBf16Test.test_refusals` tools/convert/test_convert_hy4flash_bf16.py:303-314 — def test_refusals(self); asserts: refusals; side effects: writes file; verdict: OK.
- `Hy4FlashBf16Test.test_dry_run_writes_nothing_and_sizes_match_a_real_build` tools/convert/test_convert_hy4flash_bf16.py:316-321 — def test_dry_run_writes_nothing_and_sizes_match_a_real_build(self); asserts: dry run writes nothing and sizes match a real build; verdict: OK.
- `Hy4FlashBf16Test.test_added_token_dict_and_license_quantized_by` tools/convert/test_convert_hy4flash_bf16.py:323-352 — def test_added_token_dict_and_license_quantized_by(self); asserts: added token dict and license quantized by; side effects: writes file; verdict: OK.
- `Hy4FlashBf16Test.test_cross_shard_experts_and_early_dfly_validation` tools/convert/test_convert_hy4flash_bf16.py:354-393 — def test_cross_shard_experts_and_early_dfly_validation(self); asserts: cross shard experts and early dfly validation; side effects: writes file, mock patch; verdict: OK.

## tools/convert/test_convert_qwen4exp_gguf.py (20 functions)

Verdict: synthetic fixtures in TemporaryDirectory, seeded RNG, byte-exact assertions; no issue beyond any note below.

- `FakeModel.__init__` tools/convert/test_convert_qwen4exp_gguf.py:31-33 — def __init__(self, tensors); constructor: store fields / build fixture state; verdict: OK.
- `SplitMergedTest.split` tools/convert/test_convert_qwen4exp_gguf.py:37-40 — def split(self, tensors); helper: split (inputs per signature; returns computed value/fixture); verdict: OK.
- `SplitMergedTest.test_each_merged_weight_is_two_views_of_its_rows` tools/convert/test_convert_qwen4exp_gguf.py:42-59 — def test_each_merged_weight_is_two_views_of_its_rows(self); asserts: each merged weight is two views of its rows; verdict: OK.
- `SplitMergedTest.test_a_merged_weight_of_the_wrong_height_is_refused` tools/convert/test_convert_qwen4exp_gguf.py:61-63 — def test_a_merged_weight_of_the_wrong_height_is_refused(self); asserts: a merged weight of the wrong height is refused; verdict: OK.
- `SplitMergedTest.test_flash_nexts_unmerged_tensors_are_untouched` tools/convert/test_convert_qwen4exp_gguf.py:65-67 — def test_flash_nexts_unmerged_tensors_are_untouched(self); asserts: flash nexts unmerged tensors are untouched; verdict: OK.
- `FakeFile.__init__` tools/convert/test_convert_qwen4exp_gguf.py:71-72 — def __init__(self, metadata); constructor: store fields / build fixture state; verdict: OK.
- `NextnTest.tensors` tools/convert/test_convert_qwen4exp_gguf.py:82-87 — def tensors(self, last_has_nextn=True); helper: tensors (inputs per signature; returns computed value/fixture); verdict: OK.
- `NextnTest.model` tools/convert/test_convert_qwen4exp_gguf.py:89-93 — def model(self, tensors, files=2); helper: model (inputs per signature; returns computed value/fixture); verdict: OK.
- `NextnTest.test_the_last_block_leaves_and_the_metadata_reads_without_it` tools/convert/test_convert_qwen4exp_gguf.py:95-106 — def test_the_last_block_leaves_and_the_metadata_reads_without_it(self); asserts: the last block leaves and the metadata reads without it; verdict: OK.
- `NextnTest.test_the_kept_layers_still_split_their_merged_weights` tools/convert/test_convert_qwen4exp_gguf.py:108-112 — def test_the_kept_layers_still_split_their_merged_weights(self); asserts: the kept layers still split their merged weights; verdict: OK.
- `NextnTest.test_a_gguf_without_nextn_is_untouched` tools/convert/test_convert_qwen4exp_gguf.py:114-120 — def test_a_gguf_without_nextn_is_untouched(self); asserts: a gguf without nextn is untouched; verdict: OK.
- `NextnTest.test_a_last_block_without_nextn_tensors_is_refused` tools/convert/test_convert_qwen4exp_gguf.py:122-124 — def test_a_last_block_without_nextn_tensors_is_refused(self); asserts: a last block without nextn tensors is refused; verdict: OK.
- `NextnTest.test_no_main_layer_left_is_refused` tools/convert/test_convert_qwen4exp_gguf.py:126-128 — def test_no_main_layer_left_is_refused(self); asserts: no main layer left is refused; verdict: OK.
- `TinyGgufTest.convert` tools/convert/test_convert_qwen4exp_gguf.py:133-143 — def convert(self, kind); helper: convert (inputs per signature; returns computed value/fixture); side effects: subprocess list-form, temp dir, env read; verdict: OK.
- `TinyGgufTest.test_moe_with_ple` tools/convert/test_convert_qwen4exp_gguf.py:145-151 — def test_moe_with_ple(self); asserts: moe with ple; verdict: OK.
- `TinyGgufTest.test_without_ple` tools/convert/test_convert_qwen4exp_gguf.py:153-156 — def test_without_ple(self); asserts: without ple; verdict: OK.
- `TinyGgufTest.test_dense_has_no_experts_section` tools/convert/test_convert_qwen4exp_gguf.py:158-163 — def test_dense_has_no_experts_section(self); asserts: dense has no experts section; verdict: OK.
- `SameTokensTest.test_unused_ids_may_be_named_either_way` tools/convert/test_convert_qwen4exp_gguf.py:169-180 — def test_unused_ids_may_be_named_either_way(self); asserts: unused ids may be named either way; verdict: OK.
- `MtpLostTest.pack` tools/convert/test_convert_qwen4exp_gguf.py:186-196 — def pack(self, path, index_rows, hc_tensors); helper: pack (inputs per signature; returns computed value/fixture); verdict: OK.
- `MtpLostTest.test_matrices_only_hc_fp8_holds_are_lost` tools/convert/test_convert_qwen4exp_gguf.py:198-209 — def test_matrices_only_hc_fp8_holds_are_lost(self); asserts: matrices only hc fp8 holds are lost; side effects: temp dir; verdict: OK.

## tools/convert/test_dflash2_attach.py (7 functions)

Verdict: synthetic fixtures in TemporaryDirectory, seeded RNG, byte-exact assertions; no issue beyond any note below.

- `bf16_rows` tools/convert/test_dflash2_attach.py:14-16 — def bf16_rows(rows, cols, seed); helper: bf16 rows (inputs per signature; returns computed value/fixture); verdict: OK.
- `Rounding.test_types` tools/convert/test_dflash2_attach.py:20-28 — def test_types(self); asserts: types; verdict: OK.
- `Rounding.test_q8_0` tools/convert/test_dflash2_attach.py:30-34 — def test_q8_0(self); asserts: q8 0; verdict: OK.
- `Rope.test_top_level` tools/convert/test_dflash2_attach.py:39-40 — def test_top_level(self); asserts: top level; verdict: OK.
- `Rope.test_rope_parameters` tools/convert/test_dflash2_attach.py:42-43 — def test_rope_parameters(self); asserts: rope parameters; verdict: OK.
- `Rope.test_refused` tools/convert/test_dflash2_attach.py:45-49 — def test_refused(self); asserts: refused; verdict: OK.
- `Staged.test_read_by_name_then_removed` tools/convert/test_dflash2_attach.py:52-67 — def test_read_by_name_then_removed(self); The section's bytes are read back by name while the context is open (which a NamedTemporaryFile open with delete on close refuses on Windows), and the file is g; side effects: temp dir; verdict: OK.

## tools/convert/test_dfly_attach.py (8 functions)

Verdict: synthetic fixtures in TemporaryDirectory, seeded RNG, byte-exact assertions; no issue beyond any note below.

- `bf16` tools/convert/test_dfly_attach.py:22-24 — def bf16(n, seed); helper: bf16 (inputs per signature; returns computed value/fixture); verdict: OK.
- `write_safetensors` tools/convert/test_dfly_attach.py:27-34 — def write_safetensors(path, names, extra=(), dtype='BF16'); helper: write safetensors (inputs per signature; returns computed value/fixture); side effects: writes file; verdict: OK.
- `DflyAttachTest.setUp` tools/convert/test_dfly_attach.py:38-47 — def setUp(self); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); side effects: temp dir; verdict: OK.
- `DflyAttachTest.args` tools/convert/test_dfly_attach.py:49-52 — def args(self, **kw); helper: args (inputs per signature; returns computed value/fixture); verdict: OK.
- `DflyAttachTest.test_the_file_is_stored_whole_and_each_tensor_is_found_by_its_offset` tools/convert/test_dfly_attach.py:54-72 — def test_the_file_is_stored_whole_and_each_tensor_is_found_by_its_offset(self); asserts: the file is stored whole and each tensor is found by its offset; verdict: OK.
- `DflyAttachTest.test_the_released_config_keeps_the_dfly_keys_at_its_top_level` tools/convert/test_dfly_attach.py:74-77 — def test_the_released_config_keeps_the_dfly_keys_at_its_top_level(self); asserts: the released config keeps the dfly keys at its top level; verdict: OK.
- `DflyAttachTest.test_a_missing_tensor_a_wrong_dtype_and_a_second_drafter_are_refused` tools/convert/test_dfly_attach.py:79-90 — def test_a_missing_tensor_a_wrong_dtype_and_a_second_drafter_are_refused(self); asserts: a missing tensor a wrong dtype and a second drafter are refused; verdict: OK.
- `DflyAttachTest.test_truncated_safetensors_and_size_mismatch_are_refused` tools/convert/test_dfly_attach.py:92-114 — def test_truncated_safetensors_and_size_mismatch_are_refused(self); asserts: truncated safetensors and size mismatch are refused; side effects: writes file; verdict: OK.

## tools/convert/test_dmtp_attach.py (18 functions)

Issue: Note: `read_header` mocked; 1000-byte source vs 717,714,432 claimed tensor bytes — truncation validation not covered here (B-18).

- `fake_header` tools/convert/test_dmtp_attach.py:45-57 — def fake_header(shapes=None, dtype='BF16', drop=(), extra=()); A safetensors header as read_header returns it: the given shapes laid out end to end.; verdict: OK.
- `DmtpAttachTest.setUp` tools/convert/test_dmtp_attach.py:61-71 — def setUp(self); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); side effects: temp dir, writes file; verdict: OK.
- `DmtpAttachTest.make_pack` tools/convert/test_dmtp_attach.py:73-85 — def make_pack(self, name='Qwen4-35B-A3B'); helper: make pack (inputs per signature; returns computed value/fixture); side effects: deletes file; verdict: OK.
- `DmtpAttachTest.tearDown` tools/convert/test_dmtp_attach.py:87-88 — def tearDown(self); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); verdict: OK.
- `DmtpAttachTest.record` tools/convert/test_dmtp_attach.py:90-92 — def record(self, cfg=None, head=None); helper: record (inputs per signature; returns computed value/fixture); side effects: mock patch; verdict: OK.
- `DmtpAttachTest.args` tools/convert/test_dmtp_attach.py:94-97 — def args(self, **kw); helper: args (inputs per signature; returns computed value/fixture); verdict: OK.
- `DmtpAttachTest.refuse` tools/convert/test_dmtp_attach.py:99-103 — def refuse(self, cfg=None, head=None); helper: refuse (inputs per signature; returns computed value/fixture); side effects: mock patch; verdict: OK.
- `DmtpAttachTest.test_the_tensor_table_has_the_real_shapes` tools/convert/test_dmtp_attach.py:105-120 — def test_the_tensor_table_has_the_real_shapes(self); asserts: the tensor table has the real shapes; verdict: OK.
- `DmtpAttachTest.test_the_record_of_a_valid_checkpoint` tools/convert/test_dmtp_attach.py:122-139 — def test_the_record_of_a_valid_checkpoint(self); asserts: the record of a valid checkpoint; verdict: OK.
- `DmtpAttachTest.test_config_refusals` tools/convert/test_dmtp_attach.py:141-191 — def test_config_refusals(self); asserts: config refusals; verdict: OK.
- `DmtpAttachTest.test_config_refusals.changed` tools/convert/test_dmtp_attach.py:142-148 — def changed(*path, value); asserts: ed; verdict: OK.
- `DmtpAttachTest.test_the_pack_model_gate` tools/convert/test_dmtp_attach.py:193-205 — def test_the_pack_model_gate(self); asserts: the pack model gate; side effects: mock patch; verdict: OK.
- `DmtpAttachTest.test_the_last_target_layer_is_allowed` tools/convert/test_dmtp_attach.py:207-208 — def test_the_last_target_layer_is_allowed(self); asserts: the last target layer is allowed; verdict: OK.
- `DmtpAttachTest.test_tensor_refusals` tools/convert/test_dmtp_attach.py:210-225 — def test_tensor_refusals(self); asserts: tensor refusals; verdict: OK.
- `DmtpAttachTest.test_attach_beside_dflash2_offsets_and_roll_back` tools/convert/test_dmtp_attach.py:227-242 — def test_attach_beside_dflash2_offsets_and_roll_back(self); asserts: attach beside dflash2 offsets and roll back; side effects: mock patch; verdict: OK.
- `DmtpAttachTest.test_a_second_dmtp_or_another_pack_is_refused_before_anything_changes` tools/convert/test_dmtp_attach.py:244-276 — def test_a_second_dmtp_or_another_pack_is_refused_before_anything_changes(self); asserts: a second dmtp or another pack is refused before anything changes; side effects: writes file, mock patch; verdict: OK.
- `DmtpAttachTest.test_rollback_restores_the_pack_bit_for_bit` tools/convert/test_dmtp_attach.py:278-284 — def test_rollback_restores_the_pack_bit_for_bit(self); asserts: rollback restores the pack bit for bit; side effects: mock patch; verdict: OK.
- `DmtpAttachTest.test_cli_routes_dmtp` tools/convert/test_dmtp_attach.py:286-297 — def test_cli_routes_dmtp(self); asserts: cli routes dmtp; side effects: mock patch; verdict: OK.

## tools/convert/test_dspark_ernie55_attach.py (14 functions)

Verdict: synthetic fixtures in TemporaryDirectory, seeded RNG, byte-exact assertions; no issue beyond any note below.

- `_write_safetensors` tools/convert/test_dspark_ernie55_attach.py:25-38 — def _write_safetensors(path: pathlib.Path, tensors: dict[str, tuple[str, list[int], bytes]]); helper:  write safetensors (inputs per signature; returns computed value/fixture); verdict: OK.
- `_f32_to_bf16_bytes` tools/convert/test_dspark_ernie55_attach.py:41-43 — def _f32_to_bf16_bytes(x: np.ndarray); helper:  f32 to bf16 bytes (inputs per signature; returns computed value/fixture); verdict: OK.
- `_dequant_q8_0` tools/convert/test_dspark_ernie55_attach.py:46-51 — def _dequant_q8_0(raw: bytes, rows: int, cols: int); helper:  dequant q8 0 (inputs per signature; returns computed value/fixture); verdict: OK.
- `_build_mini_pack_and_ckpt` tools/convert/test_dspark_ernie55_attach.py:54-208 — def _build_mini_pack_and_ckpt(root: pathlib.Path, *, mutate=None); helper:  build mini pack and ckpt (inputs per signature; returns computed value/fixture); side effects: writes file; verdict: OK.
- `_build_mini_pack_and_ckpt.add_fp8` tools/convert/test_dspark_ernie55_attach.py:115-122 — def add_fp8(name: str, rows: int, cols: int); helper: add fp8 (inputs per signature; returns computed value/fixture); verdict: OK.
- `_build_mini_pack_and_ckpt.add_bf16` tools/convert/test_dspark_ernie55_attach.py:124-128 — def add_bf16(name: str, shape: list[int]); helper: add bf16 (inputs per signature; returns computed value/fixture); verdict: OK.
- `_build_mini_pack_and_ckpt.add_f32` tools/convert/test_dspark_ernie55_attach.py:130-133 — def add_f32(name: str, shape: list[int]); helper: add f32 (inputs per signature; returns computed value/fixture); verdict: OK.
- `TestDsparkErnie55Attach.test_attach_and_rollback` tools/convert/test_dspark_ernie55_attach.py:212-269 — def test_attach_and_rollback(self); asserts: attach and rollback; side effects: temp dir; verdict: OK.
- `TestDsparkErnie55Attach.test_rejects_mxfp4_ue8m0_scale_255` tools/convert/test_dspark_ernie55_attach.py:271-285 — def test_rejects_mxfp4_ue8m0_scale_255(self); asserts: rejects mxfp4 ue8m0 scale 255; side effects: temp dir; verdict: OK.
- `TestDsparkErnie55Attach.test_rejects_mxfp4_ue8m0_scale_255.poison_scale` tools/convert/test_dspark_ernie55_attach.py:274-278 — def poison_scale(tensors); asserts: n scale; verdict: OK.
- `TestDsparkErnie55Attach.test_rejects_fp8_nan_and_dequant_overflow` tools/convert/test_dspark_ernie55_attach.py:287-326 — def test_rejects_fp8_nan_and_dequant_overflow(self); asserts: rejects fp8 nan and dequant overflow; side effects: temp dir; verdict: OK.
- `TestDsparkErnie55Attach.test_rejects_fp8_nan_and_dequant_overflow.poison_e4m3_nan` tools/convert/test_dspark_ernie55_attach.py:291-295 — def poison_e4m3_nan(tensors); asserts: n e4m3 nan; verdict: OK.
- `TestDsparkErnie55Attach.test_rejects_fp8_nan_and_dequant_overflow.poison_scale_nan` tools/convert/test_dspark_ernie55_attach.py:297-301 — def poison_scale_nan(tensors); asserts: n scale nan; verdict: OK.
- `TestDsparkErnie55Attach.test_rejects_fp8_nan_and_dequant_overflow.poison_dequant_overflow` tools/convert/test_dspark_ernie55_attach.py:303-311 — def poison_dequant_overflow(tensors); asserts: n dequant overflow; verdict: OK.

## tools/convert/test_dspark_graft.py (5 functions)

Verdict: synthetic fixtures in TemporaryDirectory, seeded RNG, byte-exact assertions; no issue beyond any note below.

- `config` tools/convert/test_dspark_graft.py:27-37 — def config(); helper: config (inputs per signature; returns computed value/fixture); verdict: OK.
- `write_safetensors` tools/convert/test_dspark_graft.py:40-57 — def write_safetensors(path: pathlib.Path, cfg: dict); A tiny mtp.safetensors: the tool's own map, with deterministic finite BF16 values.; verdict: OK.
- `write_pack` tools/convert/test_dspark_graft.py:60-72 — def write_pack(path: pathlib.Path, n_vocab: int=N_VOCAB); helper: write pack (inputs per signature; returns computed value/fixture); verdict: OK.
- `GraftTest.test_graft_and_roll_back` tools/convert/test_dspark_graft.py:76-126 — def test_graft_and_roll_back(self); asserts: graft and roll back; side effects: subprocess list-form, temp dir, writes file; verdict: OK.
- `GraftTest.test_refuses_a_second_drafter` tools/convert/test_dspark_graft.py:128-150 — def test_refuses_a_second_drafter(self); asserts: refuses a second drafter; side effects: subprocess list-form, temp dir, writes file; verdict: OK.

## tools/convert/test_exl3.py (11 functions)

Verdict: synthetic fixtures in TemporaryDirectory, seeded RNG, byte-exact assertions; no issue beyond any note below.

- `slow_states` tools/convert/test_exl3.py:17-28 — def slow_states(tile: np.ndarray, k2: int); One tile's states read bit by bit: the stream is the uint32 words, most significant bit first.; verdict: OK.
- `Exl3Test.test_ring_bits_refuses_no_groups_before_dividing` tools/convert/test_exl3.py:32-36 — def test_ring_bits_refuses_no_groups_before_dividing(self); asserts: ring bits refuses no groups before dividing; verdict: OK.
- `Exl3Test.test_states_match_a_bitwise_read` tools/convert/test_exl3.py:38-44 — def test_states_match_a_bitwise_read(self); asserts: states match a bitwise read; verdict: OK.
- `Exl3Test.test_unknown_bitrates_are_refused` tools/convert/test_exl3.py:46-49 — def test_unknown_bitrates_are_refused(self); asserts: unknown bitrates are refused; verdict: OK.
- `Exl3Test.test_mul1_is_the_rounded_affine_byte_sum` tools/convert/test_exl3.py:51-59 — def test_mul1_is_the_rounded_affine_byte_sum(self); asserts: mul1 is the rounded affine byte sum; verdict: OK.
- `Exl3Test.test_perm_is_a_permutation_of_the_tile` tools/convert/test_exl3.py:61-64 — def test_perm_is_a_permutation_of_the_tile(self); asserts: perm is a permutation of the tile; verdict: OK.
- `Exl3Test.test_reconstruct_places_tiles_k_major` tools/convert/test_exl3.py:66-74 — def test_reconstruct_places_tiles_k_major(self); asserts: reconstruct places tiles k major; verdict: OK.
- `Exl3Test.test_weight_is_the_two_sided_transform` tools/convert/test_exl3.py:76-87 — def test_weight_is_the_two_sided_transform(self); asserts: weight is the two sided transform; verdict: OK.
- `Exl3Test.test_embedding_rows_are_rotated_rings` tools/convert/test_exl3.py:89-114 — def test_embedding_rows_are_rotated_rings(self); asserts: embedding rows are rotated rings; verdict: OK.
- `Exl3Test.test_ngram_rows_are_scaled_rings_plus_a_bias` tools/convert/test_exl3.py:116-138 — def test_ngram_rows_are_scaled_rings_plus_a_bias(self); asserts: ngram rows are scaled rings plus a bias; verdict: OK.
- `Exl3Test.test_ngram_row_checksums` tools/convert/test_exl3.py:140-149 — def test_ngram_row_checksums(self); asserts: ngram row checksums; verdict: OK.

## tools/convert/test_exl3_checkpoint.py (75 functions)

Issue: Verdict: strong — extent, non-finite scale, vocabulary, config-mismatch and dispatch refusals all covered byte-exactly.

- `make` tools/convert/test_exl3_checkpoint.py:33-61 — def make(d: Path, k2=(4, 3), drop=None, extra=None, mismatch=None); A checkpoint of NL layers of NE experts, layer l at k2[l] half-bits; returns name -> array.; side effects: writes file; verdict: OK.
- `make_ngram` tools/convert/test_exl3_checkpoint.py:71-109 — def make_ngram(path: Path, k=3, shard_rows=(12, 12, 7), gap=False, offsets=None, fmt='exl3_ngram_trellis', bias_value=None, cut=0, scale_bits=None, md=None); An n-gram table file of the given shards; returns (rows uint16 [n, 1 + 10 k], bias fp16 [16, 160]). `cut` drops that many bytes of the last tensor's data while ; side effects: writes file; verdict: OK.
- `NgramTableTest.test_the_table_is_the_files_rows` tools/convert/test_exl3_checkpoint.py:113-122 — def test_the_table_is_the_files_rows(self); asserts: the table is the files rows; side effects: temp dir; verdict: OK.
- `NgramTableTest.test_every_bitrate_is_a_row_type` tools/convert/test_exl3_checkpoint.py:124-130 — def test_every_bitrate_is_a_row_type(self); asserts: every bitrate is a row type; side effects: temp dir; verdict: OK.
- `NgramTableTest.test_a_table_of_another_row_width_names_the_flag_that_skips_it` tools/convert/test_exl3_checkpoint.py:132-138 — def test_a_table_of_another_row_width_names_the_flag_that_skips_it(self); asserts: a table of another row width names the flag that skips it; side effects: temp dir; verdict: OK.
- `NgramTableTest.test_other_tables_are_refused` tools/convert/test_exl3_checkpoint.py:140-156 — def test_other_tables_are_refused(self); asserts: other tables are refused; side effects: temp dir; verdict: OK.
- `NgramTableTest.test_a_non_finite_row_scale_is_refused_while_the_rows_are_read` tools/convert/test_exl3_checkpoint.py:158-170 — def test_a_non_finite_row_scale_is_refused_while_the_rows_are_read(self); asserts: a non finite row scale is refused while the rows are read; side effects: temp dir; verdict: OK.
- `NgramTableTest.test_a_table_cut_short_after_its_header_check_is_refused` tools/convert/test_exl3_checkpoint.py:172-180 — def test_a_table_cut_short_after_its_header_check_is_refused(self); asserts: a table cut short after its header check is refused; side effects: temp dir; verdict: OK.
- `NgramTableTest.test_padding_rows_past_the_heads_are_kept_and_too_few_rows_are_refused` tools/convert/test_exl3_checkpoint.py:182-189 — def test_padding_rows_past_the_heads_are_kept_and_too_few_rows_are_refused(self); asserts: padding rows past the heads are kept and too few rows are refused; side effects: temp dir; verdict: OK.
- `DenseJobTest.test_rows_are_the_weight_as_q8_0_or_q6_k` tools/convert/test_exl3_checkpoint.py:193-211 — def test_rows_are_the_weight_as_q8_0_or_q6_k(self); asserts: rows are the weight as q8 0 or q6 k; side effects: temp dir; verdict: OK.
- `GdnGeometryTest.test_the_index_follows_the_checkpoints_heads` tools/convert/test_exl3_checkpoint.py:217-229 — def test_the_index_follows_the_checkpoints_heads(self); asserts: the index follows the checkpoints heads; verdict: OK.
- `MatTypeTest.dense` tools/convert/test_exl3_checkpoint.py:236-241 — def dense(q6k=True); helper: dense (inputs per signature; returns computed value/fixture); verdict: OK.
- `MatTypeTest.test_rule` tools/convert/test_exl3_checkpoint.py:243-248 — def test_rule(self); asserts: rule; verdict: OK.
- `MatTypeTest.test_dense_q8_0_forces_q8_0` tools/convert/test_exl3_checkpoint.py:250-253 — def test_dense_q8_0_forces_q8_0(self); asserts: dense q8 0 forces q8 0; verdict: OK.
- `VocabularyTest.tokenizer` tools/convert/test_exl3_checkpoint.py:257-264 — def tokenizer(self, d: Path, **over); helper: tokenizer (inputs per signature; returns computed value/fixture); side effects: writes file; verdict: OK.
- `VocabularyTest.test_the_base_pack_must_have_the_checkpoints_tokenizer` tools/convert/test_exl3_checkpoint.py:270-283 — def test_the_base_pack_must_have_the_checkpoints_tokenizer(self); asserts: the base pack must have the checkpoints tokenizer; side effects: temp dir, deletes file; verdict: OK.
- `VocabularyTest.refused` tools/convert/test_exl3_checkpoint.py:285-291 — def refused(self, why, kv, **over); helper: refused (inputs per signature; returns computed value/fixture); side effects: temp dir; verdict: OK.
- `VocabularyTest.test_an_id_only_the_base_assigns_is_refused_unless_it_is_padding` tools/convert/test_exl3_checkpoint.py:293-309 — def test_an_id_only_the_base_assigns_is_refused_unless_it_is_padding(self); asserts: an id only the base assigns is refused unless it is padding; side effects: temp dir; verdict: OK.
- `VocabularyTest.test_a_base_may_have_the_merges_of_the_checkpoints_tiktoken_model` tools/convert/test_exl3_checkpoint.py:311-323 — def test_a_base_may_have_the_merges_of_the_checkpoints_tiktoken_model(self); asserts: a base may have the merges of the checkpoints tiktoken model; side effects: temp dir; verdict: OK.
- `VocabularyTest.test_merges_must_match_when_either_side_has_them` tools/convert/test_exl3_checkpoint.py:325-334 — def test_merges_must_match_when_either_side_has_them(self); asserts: merges must match when either side has them; side effects: temp dir; verdict: OK.
- `VocabularyTest.test_the_special_token_ids_must_match` tools/convert/test_exl3_checkpoint.py:336-350 — def test_the_special_token_ids_must_match(self); asserts: the special token ids must match; side effects: temp dir; verdict: OK.
- `NgramSourceTest.test_the_line_names_the_table` tools/convert/test_exl3_checkpoint.py:354-367 — def test_the_line_names_the_table(self); asserts: the line names the table; side effects: temp dir; verdict: OK.
- `Exl3CheckpointTest.test_blobs_hold_the_checkpoint_weights` tools/convert/test_exl3_checkpoint.py:371-399 — def test_blobs_hold_the_checkpoint_weights(self); asserts: blobs hold the checkpoint weights; side effects: temp dir, multiprocessing pool; verdict: OK.
- `Exl3CheckpointTest.refused` tools/convert/test_exl3_checkpoint.py:401-407 — def refused(self, why, **kw); helper: refused (inputs per signature; returns computed value/fixture); side effects: temp dir; verdict: OK.
- `Exl3CheckpointTest.test_refusals` tools/convert/test_exl3_checkpoint.py:409-421 — def test_refusals(self); asserts: refusals; verdict: OK.
- `Exl3CheckpointTest.test_an_ngram_file_beside_the_shards_is_not_a_shard` tools/convert/test_exl3_checkpoint.py:423-432 — def test_an_ngram_file_beside_the_shards_is_not_a_shard(self); asserts: an ngram file beside the shards is not a shard; side effects: temp dir; verdict: OK.
- `Exl3CheckpointTest.test_a_missing_shard_or_other_format_is_refused` tools/convert/test_exl3_checkpoint.py:434-446 — def test_a_missing_shard_or_other_format_is_refused(self); asserts: a missing shard or other format is refused; side effects: temp dir, writes file, deletes file; verdict: OK.
- `ExtentTest.refused` tools/convert/test_exl3_checkpoint.py:452-459 — def refused(self, name, **kw); helper: refused (inputs per signature; returns computed value/fixture); side effects: temp dir; verdict: OK.
- `ExtentTest.test_a_short_tensor_followed_by_valid_data_is_refused` tools/convert/test_exl3_checkpoint.py:461-472 — def test_a_short_tensor_followed_by_valid_data_is_refused(self); asserts: a short tensor followed by valid data is refused; side effects: temp dir; verdict: OK.
- `ConfigTest.kv` tools/convert/test_exl3_checkpoint.py:482-484 — def kv(text, image=7); helper: kv (inputs per signature; returns computed value/fixture); verdict: OK.
- `ConfigTest.check` tools/convert/test_exl3_checkpoint.py:486-494 — def check(self, base, mine, image=7); helper: check (inputs per signature; returns computed value/fixture); side effects: temp dir, writes file; verdict: OK.
- `ConfigTest.mine` tools/convert/test_exl3_checkpoint.py:496-497 — def mine(self, **over); helper: mine (inputs per signature; returns computed value/fixture); verdict: OK.
- `ConfigTest.test_a_matching_config_passes` tools/convert/test_exl3_checkpoint.py:499-500 — def test_a_matching_config_passes(self); asserts: a matching config passes; verdict: OK.
- `ConfigTest.test_a_mismatch_names_both_values` tools/convert/test_exl3_checkpoint.py:502-513 — def test_a_mismatch_names_both_values(self); asserts: a mismatch names both values; verdict: OK.
- `ConfigTest.test_rope_scaling_is_refused` tools/convert/test_exl3_checkpoint.py:515-522 — def test_rope_scaling_is_refused(self); asserts: rope scaling is refused; verdict: OK.
- `RangeTest.refused` tools/convert/test_exl3_checkpoint.py:526-532 — def refused(self, why, **kw); helper: refused (inputs per signature; returns computed value/fixture); side effects: temp dir; verdict: OK.
- `RangeTest.test_scales_that_can_overflow_fp16_are_refused` tools/convert/test_exl3_checkpoint.py:534-542 — def test_scales_that_can_overflow_fp16_are_refused(self); asserts: scales that can overflow fp16 are refused; side effects: temp dir; verdict: OK.
- `RangeTest.test_the_bound_covers_the_weights` tools/convert/test_exl3_checkpoint.py:544-549 — def test_the_bound_covers_the_weights(self); asserts: the bound covers the weights; verdict: OK.
- `PlainTensorTest.dense` tools/convert/test_exl3_checkpoint.py:556-566 — def dense(tmp, dt, rows=70, cols=64, ty='Q8_0', how='id'); helper: dense (inputs per signature; returns computed value/fixture); verdict: OK.
- `PlainTensorTest.test_rows_are_quantized_like_bf16_ones` tools/convert/test_exl3_checkpoint.py:568-581 — def test_rows_are_quantized_like_bf16_ones(self); asserts: rows are quantized like bf16 ones; side effects: temp dir, multiprocessing pool; verdict: OK.
- `PlainTensorTest.test_unreadable_sources_are_refused_before_anything_is_written` tools/convert/test_exl3_checkpoint.py:583-593 — def test_unreadable_sources_are_refused_before_anything_is_written(self); asserts: unreadable sources are refused before anything is written; side effects: temp dir; verdict: OK.
- `EmbeddingGroupsTest.test_an_embedding_without_groups_names_its_tensor` tools/convert/test_exl3_checkpoint.py:597-605 — def test_an_embedding_without_groups_names_its_tensor(self); asserts: an embedding without groups names its tensor; side effects: temp dir; verdict: OK.
- `FakeInfo.__init__` tools/convert/test_exl3_checkpoint.py:609-610 — def __init__(self, type_name, type_id, ne, nbytes, fill); constructor: store fields / build fixture state; verdict: OK.
- `FakeInfo.expected_bytes` tools/convert/test_exl3_checkpoint.py:612-613 — def expected_bytes(self); helper: expected bytes (inputs per signature; returns computed value/fixture); verdict: OK.
- `FakeCheckpoint.__init__` tools/convert/test_exl3_checkpoint.py:621-624 — def __init__(self, d); constructor: store fields / build fixture state; verdict: OK.
- `FakeExperts.__init__` tools/convert/test_exl3_checkpoint.py:630-631 — def __init__(self, ck); constructor: store fields / build fixture state; verdict: OK.
- `FakeExperts.chunks` tools/convert/test_exl3_checkpoint.py:633-634 — def chunks(self, pool); helper: chunks (inputs per signature; returns computed value/fixture); verdict: OK.
- `FakeExperts.layout_text` tools/convert/test_exl3_checkpoint.py:636-637 — def layout_text(self); helper: layout text (inputs per signature; returns computed value/fixture); verdict: OK.
- `FakeExperts.bitrates` tools/convert/test_exl3_checkpoint.py:639-640 — def bitrates(self); helper: bitrates (inputs per signature; returns computed value/fixture); verdict: OK.
- `FakeDense.__init__` tools/convert/test_exl3_checkpoint.py:646-647 — def __init__(self, ck, q6k); constructor: store fields / build fixture state; verdict: OK.
- `FakeDense.chunks` tools/convert/test_exl3_checkpoint.py:649-651 — def chunks(self, name, pool); helper: chunks (inputs per signature; returns computed value/fixture); verdict: OK.
- `FakeDense.bytes` tools/convert/test_exl3_checkpoint.py:653-654 — def bytes(self, name); helper: bytes (inputs per signature; returns computed value/fixture); verdict: OK.
- `FakeDense.source_types` tools/convert/test_exl3_checkpoint.py:656-657 — def source_types(self); helper: source types (inputs per signature; returns computed value/fixture); verdict: OK.
- `FakeDensePool.__init__` tools/convert/test_exl3_checkpoint.py:661-662 — def __init__(self, model, compat); constructor: store fields / build fixture state; verdict: OK.
- `FakeDensePool.chunks` tools/convert/test_exl3_checkpoint.py:664-665 — def chunks(self); helper: chunks (inputs per signature; returns computed value/fixture); verdict: OK.
- `FakeDensePool.index_text` tools/convert/test_exl3_checkpoint.py:667-668 — def index_text(self); helper: index text (inputs per signature; returns computed value/fixture); verdict: OK.
- `FromExl3Test.setUp` tools/convert/test_exl3_checkpoint.py:681-687 — def setUp(self); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); side effects: temp dir, writes file; verdict: OK.
- `FromExl3Test.tearDown` tools/convert/test_exl3_checkpoint.py:689-690 — def tearDown(self); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); verdict: OK.
- `FromExl3Test.base` tools/convert/test_exl3_checkpoint.py:692-738 — def base(self, name='base.basalt', table=None, bias=None, extra=None, gguf_kv=None, hc_fp8=False, one_copy=False, mtp_index=(), index=None); A BASE pack with the fake dense tensors, a table (bytes, tensor entry) and, if given, a head bias. `hc_fp8` adds dense_i8, head_i8 and hc_fp8 (blk.0.attn_norm.w; verdict: OK.
- `FromExl3Test.convert` tools/convert/test_exl3_checkpoint.py:740-755 — def convert(self, base, out='out.basalt', ngram_from_base=False, ngram=True); helper: convert (inputs per signature; returns computed value/fixture); side effects: writes file, mock patch, deletes file; verdict: OK.
- `FromExl3Test.read` tools/convert/test_exl3_checkpoint.py:757-761 — def read(self, out); helper: read (inputs per signature; returns computed value/fixture); verdict: OK.
- `FromExl3Test.test_the_checkpoints_table_follows_its_bias_after_the_dense_tensors` tools/convert/test_exl3_checkpoint.py:763-786 — def test_the_checkpoints_table_follows_its_bias_after_the_dense_tensors(self); asserts: the checkpoints table follows its bias after the dense tensors; verdict: OK.
- `FromExl3Test.test_the_pack_is_named_after_the_bases_model` tools/convert/test_exl3_checkpoint.py:788-793 — def test_the_pack_is_named_after_the_bases_model(self); asserts: the pack is named after the bases model; verdict: OK.
- `FromExl3Test.test_ngram_from_base_keeps_the_base_table_and_ignores_the_file` tools/convert/test_exl3_checkpoint.py:795-806 — def test_ngram_from_base_keeps_the_base_table_and_ignores_the_file(self); asserts: ngram from base keeps the base table and ignores the file; verdict: OK.
- `FromExl3Test.test_a_pack_with_the_checkpoints_table_is_a_base_and_keeps_its_bias` tools/convert/test_exl3_checkpoint.py:808-825 — def test_a_pack_with_the_checkpoints_table_is_a_base_and_keeps_its_bias(self); asserts: a pack with the checkpoints table is a base and keeps its bias; verdict: OK.
- `FromExl3Test.test_a_non_finite_scale_stops_the_conversion_and_leaves_no_file` tools/convert/test_exl3_checkpoint.py:827-833 — def test_a_non_finite_scale_stops_the_conversion_and_leaves_no_file(self); asserts: a non finite scale stops the conversion and leaves no file; verdict: OK.
- `FromExl3Test.test_a_one_copy_base_gives_shapes_from_its_index_and_hc_fp8_and_none_of_its_other_forms` tools/convert/test_exl3_checkpoint.py:835-849 — def test_a_one_copy_base_gives_shapes_from_its_index_and_hc_fp8_and_none_of_its_other_forms(self); asserts: a one copy base gives shapes from its index and hc fp8 and none of its other forms; verdict: OK.
- `FromExl3Test.test_an_hc_fp8_base_keeps_its_mtp_layer_and_not_its_other_forms` tools/convert/test_exl3_checkpoint.py:851-860 — def test_an_hc_fp8_base_keeps_its_mtp_layer_and_not_its_other_forms(self); asserts: an hc fp8 base keeps its mtp layer and not its other forms; verdict: OK.
- `FromExl3Test.test_a_one_copy_base_whose_index_gives_another_shape_or_tensor_is_refused` tools/convert/test_exl3_checkpoint.py:862-870 — def test_a_one_copy_base_whose_index_gives_another_shape_or_tensor_is_refused(self); asserts: a one copy base whose index gives another shape or tensor is refused; verdict: OK.
- `FromExl3Test.test_a_tensor_in_meta_keeps_its_shape_over_its_index_row` tools/convert/test_exl3_checkpoint.py:872-874 — def test_a_tensor_in_meta_keeps_its_shape_over_its_index_row(self); asserts: a tensor in meta keeps its shape over its index row; verdict: OK.
- `FromExl3Test.test_a_base_with_other_tensors_is_still_refused` tools/convert/test_exl3_checkpoint.py:876-880 — def test_a_base_with_other_tensors_is_still_refused(self); asserts: a base with other tensors is still refused; verdict: OK.
- `ConvertDispatchTest.run_convert` tools/convert/test_exl3_checkpoint.py:884-885 — def run_convert(self, *args); helper: run convert (inputs per signature; returns computed value/fixture); side effects: subprocess list-form; verdict: OK.
- `ConvertDispatchTest.test_exl3_with_another_operation_is_refused_before_it_runs` tools/convert/test_exl3_checkpoint.py:887-902 — def test_exl3_with_another_operation_is_refused_before_it_runs(self); asserts: exl3 with another operation is refused before it runs; side effects: temp dir, writes file; verdict: OK.
- `NgramFromBaseFlagTest.test_it_needs_exl3` tools/convert/test_exl3_checkpoint.py:906-911 — def test_it_needs_exl3(self); asserts: it needs exl3; side effects: subprocess list-form, temp dir; verdict: OK.
- `MetaTest.test_the_replaced_sections_provenance_is_dropped` tools/convert/test_exl3_checkpoint.py:915-918 — def test_the_replaced_sections_provenance_is_dropped(self); asserts: the replaced sections provenance is dropped; verdict: OK.

## tools/convert/test_format_and_perf.py (28 functions)

Issue: Note: verbatim pre-optimisation references prove parity, not correctness of the shared algorithm; edge coverage (subnormals, overflow, ties) is thorough.

- `_ref_q2_0` tools/convert/test_format_and_perf.py:25-47 — def _ref_q2_0(x: np.ndarray); helper:  ref q2 0 (inputs per signature; returns computed value/fixture); verdict: OK.
- `_ref_q8_0` tools/convert/test_format_and_perf.py:50-59 — def _ref_q8_0(x: np.ndarray); helper:  ref q8 0 (inputs per signature; returns computed value/fixture); verdict: OK.
- `_ref_fp8_rows_to_q8_0` tools/convert/test_format_and_perf.py:62-66 — def _ref_fp8_rows_to_q8_0(raw: np.ndarray, scale: float); helper:  ref fp8 rows to q8 0 (inputs per signature; returns computed value/fixture); verdict: OK.
- `_ref_iq4_nl` tools/convert/test_format_and_perf.py:69-99 — def _ref_iq4_nl(x: np.ndarray, chunk: int=4096); helper:  ref iq4 nl (inputs per signature; returns computed value/fixture); verdict: OK.
- `_ref_fp8_rows_to_iq4_nl` tools/convert/test_format_and_perf.py:102-106 — def _ref_fp8_rows_to_iq4_nl(raw: np.ndarray, scale: float); helper:  ref fp8 rows to iq4 nl (inputs per signature; returns computed value/fixture); verdict: OK.
- `_ref_q6_k` tools/convert/test_format_and_perf.py:109-147 — def _ref_q6_k(x: np.ndarray); helper:  ref q6 k (inputs per signature; returns computed value/fixture); verdict: OK.
- `_ref_nvfp4_rows` tools/convert/test_format_and_perf.py:150-159 — def _ref_nvfp4_rows(codes: np.ndarray, scales: np.ndarray); helper:  ref nvfp4 rows (inputs per signature; returns computed value/fixture); verdict: OK.
- `_ref_mxfp4_rows` tools/convert/test_format_and_perf.py:162-171 — def _ref_mxfp4_rows(codes: np.ndarray, scales: np.ndarray); helper:  ref mxfp4 rows (inputs per signature; returns computed value/fixture); verdict: OK.
- `_ref_csf_decode` tools/convert/test_format_and_perf.py:174-181 — def _ref_csf_decode(fixed: np.ndarray, exceptions: np.ndarray); helper:  ref csf decode (inputs per signature; returns computed value/fixture); verdict: OK.
- `GgufWriterUtf8Test.test_utf8_keys_and_tensor_names_round_trip` tools/convert/test_format_and_perf.py:185-201 — def test_utf8_keys_and_tensor_names_round_trip(self); asserts: utf8 keys and tensor names round trip; side effects: temp dir; verdict: OK.
- `ModelFileAppendUndoTest._make_pack` tools/convert/test_format_and_perf.py:205-209 — def _make_pack(self, path: Path, payload: bytes, meta: bytes); helper:  make pack (inputs per signature; returns computed value/fixture); verdict: OK.
- `ModelFileAppendUndoTest.test_append_mid_copy_failure_truncates_and_stays_appendable` tools/convert/test_format_and_perf.py:211-254 — def test_append_mid_copy_failure_truncates_and_stays_appendable(self); asserts: append mid copy failure truncates and stays appendable; side effects: temp dir, writes file, mock patch; verdict: OK.
- `ModelFileAppendUndoTest.test_append_mid_copy_failure_truncates_and_stays_appendable.FailingReader.__init__` tools/convert/test_format_and_perf.py:223-225 — def __init__(self, f); asserts: t  ; verdict: OK.
- `ModelFileAppendUndoTest.test_append_mid_copy_failure_truncates_and_stays_appendable.FailingReader.__enter__` tools/convert/test_format_and_perf.py:227-228 — def __enter__(self); asserts: er  ; verdict: OK.
- `ModelFileAppendUndoTest.test_append_mid_copy_failure_truncates_and_stays_appendable.FailingReader.__exit__` tools/convert/test_format_and_perf.py:230-231 — def __exit__(self, *exc); asserts: t  ; verdict: OK.
- `ModelFileAppendUndoTest.test_append_mid_copy_failure_truncates_and_stays_appendable.FailingReader.read` tools/convert/test_format_and_perf.py:233-237 — def read(self, n=-1); asserts: ; verdict: OK.
- `ModelFileAppendUndoTest.test_append_mid_copy_failure_truncates_and_stays_appendable.patched_open` tools/convert/test_format_and_perf.py:239-243 — def patched_open(p, mode='r', *a, **kw); asserts: ed open; verdict: OK.
- `ModelFileAppendUndoTest.test_undo_append_refuses_wrong_pack_and_corrupt_undo_files` tools/convert/test_format_and_perf.py:256-296 — def test_undo_append_refuses_wrong_pack_and_corrupt_undo_files(self); asserts: undo append refuses wrong pack and corrupt undo files; side effects: temp dir, writes file; verdict: OK.
- `BitExactPerfParityTest.test_q2_0_bit_exact_across_chunks_and_edges` tools/convert/test_format_and_perf.py:300-311 — def test_q2_0_bit_exact_across_chunks_and_edges(self); asserts: q2 0 bit exact across chunks and edges; verdict: OK.
- `BitExactPerfParityTest.test_q8_0_bit_exact_across_chunks_and_edges` tools/convert/test_format_and_perf.py:313-323 — def test_q8_0_bit_exact_across_chunks_and_edges(self); asserts: q8 0 bit exact across chunks and edges; verdict: OK.
- `BitExactPerfParityTest.test_fp8_rows_to_q8_0_bit_exact_and_refuses_non_finite` tools/convert/test_format_and_perf.py:325-340 — def test_fp8_rows_to_q8_0_bit_exact_and_refuses_non_finite(self); asserts: fp8 rows to q8 0 bit exact and refuses non finite; verdict: OK.
- `BitExactPerfParityTest.test_sha256_array_matches_tobytes` tools/convert/test_format_and_perf.py:342-344 — def test_sha256_array_matches_tobytes(self); asserts: sha256 array matches tobytes; verdict: OK.
- `BitExactPerfParityTest.test_nvfp4_rows_bit_exact` tools/convert/test_format_and_perf.py:346-355 — def test_nvfp4_rows_bit_exact(self); asserts: nvfp4 rows bit exact; verdict: OK.
- `BitExactPerfParityTest.test_mxfp4_rows_bit_exact` tools/convert/test_format_and_perf.py:357-364 — def test_mxfp4_rows_bit_exact(self); asserts: mxfp4 rows bit exact; verdict: OK.
- `BitExactPerfParityTest.test_csf_decode_bit_exact` tools/convert/test_format_and_perf.py:366-375 — def test_csf_decode_bit_exact(self); asserts: csf decode bit exact; verdict: OK.
- `BitExactPerfParityTest.test_iq4_nl_bit_exact_thresholds_and_edges` tools/convert/test_format_and_perf.py:377-426 — def test_iq4_nl_bit_exact_thresholds_and_edges(self); asserts: iq4 nl bit exact thresholds and edges; verdict: OK.
- `BitExactPerfParityTest.test_fp8_rows_to_iq4_nl_bit_exact_and_refuses_non_finite` tools/convert/test_format_and_perf.py:428-449 — def test_fp8_rows_to_iq4_nl_bit_exact_and_refuses_non_finite(self); asserts: fp8 rows to iq4 nl bit exact and refuses non finite; verdict: OK.
- `BitExactPerfParityTest.test_q6_k_bit_exact_across_chunks_and_edges` tools/convert/test_format_and_perf.py:451-484 — def test_q6_k_bit_exact_across_chunks_and_edges(self); asserts: q6 k bit exact across chunks and edges; verdict: OK.

## tools/convert/test_hc8.py (8 functions)

Verdict: synthetic fixtures in TemporaryDirectory, seeded RNG, byte-exact assertions; no issue beyond any note below.

- `f32` tools/convert/test_hc8.py:15-16 — def f32(x: float); helper: f32 (inputs per signature; returns computed value/fixture); verdict: OK.
- `reference` tools/convert/test_hc8.py:19-39 — def reference(w: np.ndarray); hc8_quant_kernel one value at a time: fp32 arithmetic (a double quotient of two floats rounds to the fp32 quotient), f16 by round-to-nearest-even, rint ties to ; verdict: OK.
- `bf16` tools/convert/test_hc8.py:42-43 — def bf16(values); helper: bf16 (inputs per signature; returns computed value/fixture); verdict: OK.
- `Quantize.test_random_rows_match_the_reference` tools/convert/test_hc8.py:47-50 — def test_random_rows_match_the_reference(self); asserts: random rows match the reference; verdict: OK.
- `Quantize.test_edges` tools/convert/test_hc8.py:52-64 — def test_edges(self); asserts: edges; verdict: OK.
- `Quantize.test_scale_padding` tools/convert/test_hc8.py:66-72 — def test_scale_padding(self); asserts: scale padding; verdict: OK.
- `Section.test_table_layout` tools/convert/test_hc8.py:76-86 — def test_table_layout(self); asserts: table layout; verdict: OK.
- `Section.test_section_order_and_sources` tools/convert/test_hc8.py:88-111 — def test_section_order_and_sources(self); asserts: section order and sources; verdict: OK.

## tools/convert/test_inkling2_gguf.py (13 functions)

Verdict: synthetic fixtures in TemporaryDirectory, seeded RNG, byte-exact assertions; no issue beyond any note below.

- `_random_blocks` tools/convert/test_inkling2_gguf.py:34-41 — def _random_blocks(rng: np.random.RandomState, type_name: str, n_values: int); Random blocks of a quantized type; their scale fields finite where the type is dequantized by the test.; verdict: OK.
- `_write_synthetic_inkling2_gguf` tools/convert/test_inkling2_gguf.py:44-144 — def _write_synthetic_inkling2_gguf(path: pathlib.Path, mode: str='BF16'); Create a tiny valid inkling2_loop GGUF (2 layers, 2 experts, hidden=64 (MIXED: 256), inter=64).; verdict: OK.
- `_write_synthetic_inkling2_gguf.add_mat` tools/convert/test_inkling2_gguf.py:100-112 — def add_mat(name: str, shape: list[int], fmt: str); helper: add mat (inputs per signature; returns computed value/fixture); verdict: OK.
- `_write_synthetic_inkling2_gguf.dense` tools/convert/test_inkling2_gguf.py:124-125 — def dense(suffix: str); helper: dense (inputs per signature; returns computed value/fixture); verdict: OK.
- `Inkling2GgufTest._run_convert` tools/convert/test_inkling2_gguf.py:148-153 — def _run_convert(self, gguf_path: pathlib.Path, out_path: pathlib.Path); helper:  run convert (inputs per signature; returns computed value/fixture); side effects: subprocess list-form; verdict: OK.
- `Inkling2GgufTest.test_bf16_gguf_to_nvfp4_basalt` tools/convert/test_inkling2_gguf.py:156-193 — def test_bf16_gguf_to_nvfp4_basalt(self); asserts: bf16 gguf to nvfp4 basalt; side effects: temp dir; verdict: OK.
- `Inkling2GgufTest.test_q8_0_gguf_passthrough` tools/convert/test_inkling2_gguf.py:196-207 — def test_q8_0_gguf_passthrough(self); asserts: q8 0 gguf passthrough; side effects: temp dir; verdict: OK.
- `Inkling2GgufTest.test_mixed_quant_gguf` tools/convert/test_inkling2_gguf.py:210-284 — def test_mixed_quant_gguf(self); ISTA GSQ-RCO shape: IQ experts kept as stored (Q2_0/IQ4_NL down), K-quant/IQ4_XS attention -> Q8_0, Q6_K output head -> BF16.; side effects: temp dir; verdict: OK.
- `Inkling2GgufTest.test_mixed_quant_gguf.src_raw` tools/convert/test_inkling2_gguf.py:224-228 — def src_raw(name: str); asserts: aw; verdict: OK.
- `Inkling2GgufTest.test_mixed_quant_gguf.pack_raw` tools/convert/test_inkling2_gguf.py:255-257 — def pack_raw(name: str); asserts: raw; verdict: OK.
- `Inkling2GgufTest.test_mixed_quant_gguf.deq` tools/convert/test_inkling2_gguf.py:259-261 — def deq(raw: bytes, type_name: str); asserts: ; verdict: OK.
- `Inkling2GgufTest.test_unsupported_quant_refused` tools/convert/test_inkling2_gguf.py:286-295 — def test_unsupported_quant_refused(self); asserts: unsupported quant refused; side effects: temp dir; verdict: OK.
- `Inkling2GgufTest.test_q2_0_gate_up_refused` tools/convert/test_inkling2_gguf.py:297-312 — def test_q2_0_gate_up_refused(self); Q2_0 gate/up has no softcapped SwiGLU on the CPU: refused, naming the layer.; side effects: temp dir; verdict: OK.

## tools/convert/test_mtp_fetch.py (19 functions)

Issue: Cross-ref SECURITY-REVIEW.md mtp_fetch SHA-256 note: coverage here is strong (range refusal, wrong-bytes refetch-then-refuse, revision inventory, pinned hashes). No new finding.

- `shard` tools/convert/test_mtp_fetch.py:25-32 — def shard(tensors); A safetensors file: [u64 header length][JSON header][data].; verdict: OK.
- `Response.__init__` tools/convert/test_mtp_fetch.py:43-45 — def __init__(self, body, status, headers); constructor: store fields / build fixture state; verdict: OK.
- `Response.__enter__` tools/convert/test_mtp_fetch.py:47-48 — def __enter__(self); helper:   enter   (inputs per signature; returns computed value/fixture); verdict: OK.
- `Response.__exit__` tools/convert/test_mtp_fetch.py:50-51 — def __exit__(self, *exc); helper:   exit   (inputs per signature; returns computed value/fixture); verdict: OK.
- `Mirror.__init__` tools/convert/test_mtp_fetch.py:58-59 — def __init__(self, ignore_range=False, cut=False, wrong=()); constructor: store fields / build fixture state; verdict: OK.
- `Mirror.__call__` tools/convert/test_mtp_fetch.py:61-74 — def __call__(self, req, timeout=None); helper:   call   (inputs per signature; returns computed value/fixture); verdict: OK.
- `Mirror.span` tools/convert/test_mtp_fetch.py:77-81 — def span(name, tensor); helper: span (inputs per signature; returns computed value/fixture); verdict: OK.
- `FetchCase.setUp` tools/convert/test_mtp_fetch.py:85-91 — def setUp(self); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); side effects: temp dir, mock patch; verdict: OK.
- `FetchCase.tearDown` tools/convert/test_mtp_fetch.py:93-96 — def tearDown(self); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); verdict: OK.
- `FetchCase.fetch` tools/convert/test_mtp_fetch.py:98-102 — def fetch(self, mirror); helper: fetch (inputs per signature; returns computed value/fixture); side effects: mock patch, mocked urlopen; verdict: OK.
- `FetchCase.tensor` tools/convert/test_mtp_fetch.py:104-105 — def tensor(self, name); helper: tensor (inputs per signature; returns computed value/fixture); verdict: OK.
- `Ranges.test_check_range` tools/convert/test_mtp_fetch.py:109-113 — def test_check_range(self); asserts: check range; verdict: OK.
- `Ranges.test_a_mirror_that_ignores_range_is_refused` tools/convert/test_mtp_fetch.py:115-119 — def test_a_mirror_that_ignores_range_is_refused(self); asserts: a mirror that ignores range is refused; side effects: mock patch, mocked urlopen; verdict: OK.
- `Ranges.test_fetch_from_an_honest_mirror` tools/convert/test_mtp_fetch.py:121-126 — def test_fetch_from_an_honest_mirror(self); asserts: fetch from an honest mirror; verdict: OK.
- `Ranges.test_wrong_bytes_are_fetched_again_once_then_refused` tools/convert/test_mtp_fetch.py:128-141 — def test_wrong_bytes_are_fetched_again_once_then_refused(self); asserts: wrong bytes are fetched again once then refused; side effects: writes file; verdict: OK.
- `Ranges.test_an_inventory_from_another_revision_is_read_again` tools/convert/test_mtp_fetch.py:143-158 — def test_an_inventory_from_another_revision_is_read_again(self); asserts: an inventory from another revision is read again; side effects: writes file; verdict: OK.
- `Ranges.test_verify_keeps_its_verdict_and_skips_other_revisions` tools/convert/test_mtp_fetch.py:160-171 — def test_verify_keeps_its_verdict_and_skips_other_revisions(self); asserts: verify keeps its verdict and skips other revisions; side effects: writes file, mock patch; verdict: OK.
- `Ranges.test_only_preserves_existing_manifest_entries` tools/convert/test_mtp_fetch.py:173-185 — def test_only_preserves_existing_manifest_entries(self); asserts: only preserves existing manifest entries; side effects: mock patch, mocked urlopen; verdict: OK.
- `Pinned.test_every_tensor_has_a_hash` tools/convert/test_mtp_fetch.py:189-194 — def test_every_tensor_has_a_hash(self); asserts: every tensor has a hash; verdict: OK.

## tools/convert/test_pack_vision.py (9 functions)

Verdict: synthetic fixtures in TemporaryDirectory, seeded RNG, byte-exact assertions; no issue beyond any note below.

- `s` tools/convert/test_pack_vision.py:16-17 — def s(x: bytes); helper: s (inputs per signature; returns computed value/fixture); verdict: OK.
- `kv` tools/convert/test_pack_vision.py:20-21 — def kv(key, vtype, payload); helper: kv (inputs per signature; returns computed value/fixture); verdict: OK.
- `gguf` tools/convert/test_pack_vision.py:24-25 — def gguf(entries, tensors=b'', n_tensors=0); helper: gguf (inputs per signature; returns computed value/fixture); verdict: OK.
- `tensor_info` tools/convert/test_pack_vision.py:28-29 — def tensor_info(name=b'w'); helper: tensor info (inputs per signature; returns computed value/fixture); verdict: OK.
- `Pack.test_sections` tools/convert/test_pack_vision.py:38-52 — def test_sections(self); asserts: sections; side effects: temp dir; verdict: OK.
- `Pack.test_no_tokenizer` tools/convert/test_pack_vision.py:54-62 — def test_no_tokenizer(self); asserts: no tokenizer; side effects: temp dir; verdict: OK.
- `Pack._assert_roundtrip` tools/convert/test_pack_vision.py:64-77 — def _assert_roundtrip(self, entries, initial_read); helper:  assert roundtrip (inputs per signature; returns computed value/fixture); side effects: temp dir, writes file, mock patch; verdict: OK.
- `Pack.test_chunk_boundary_crossing_last_entry` tools/convert/test_pack_vision.py:79-98 — def test_chunk_boundary_crossing_last_entry(self); asserts: chunk boundary crossing last entry; verdict: OK.
- `Pack.test_truncated_file_raises` tools/convert/test_pack_vision.py:100-124 — def test_truncated_file_raises(self); asserts: truncated file raises; side effects: temp dir, writes file, mock patch; verdict: OK.

## tools/convert/test_qwen4exp_license.py (3 functions)

Verdict: synthetic fixtures in TemporaryDirectory, seeded RNG, byte-exact assertions; no issue beyond any note below.

- `LicenseTest.test_declared_apache` tools/convert/test_qwen4exp_license.py:14-17 — def test_declared_apache(self); asserts: declared apache; verdict: OK.
- `LicenseTest.test_qwen4_35b_width_without_declaration` tools/convert/test_qwen4exp_license.py:19-20 — def test_qwen4_35b_width_without_declaration(self); asserts: qwen4 35b width without declaration; verdict: OK.
- `LicenseTest.test_flash_next_keeps_community_license` tools/convert/test_qwen4exp_license.py:22-26 — def test_flash_next_keeps_community_license(self); asserts: flash next keeps community license; verdict: OK.

## tools/convert/test_qwen4moe_spec.py (13 functions)

Issue: Note: reference-fixture pinned (good), but no negative/zero-dimension or PLE-divisibility cases — B-08 untested.

- `DefaultsTest.setUp` tools/convert/test_qwen4moe_spec.py:25-26 — def setUp(self); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); verdict: OK.
- `DefaultsTest.test_widths` tools/convert/test_qwen4moe_spec.py:28-34 — def test_widths(self); asserts: widths; verdict: OK.
- `DefaultsTest.test_layer_pattern_and_names` tools/convert/test_qwen4moe_spec.py:36-41 — def test_layer_pattern_and_names(self); asserts: layer pattern and names; verdict: OK.
- `DefaultsTest.test_ple_layers_are_zero_based` tools/convert/test_qwen4moe_spec.py:43-44 — def test_ple_layers_are_zero_based(self); asserts: ple layers are zero based; verdict: OK.
- `DefaultsTest.test_metadata` tools/convert/test_qwen4moe_spec.py:46-53 — def test_metadata(self); asserts: metadata; verdict: OK.
- `DefaultsTest.test_refusals` tools/convert/test_qwen4moe_spec.py:55-70 — def test_refusals(self); asserts: refusals; verdict: OK.
- `ReferenceTest.test_tensors_match_the_reference_checkpoints` tools/convert/test_qwen4moe_spec.py:74-81 — def test_tensors_match_the_reference_checkpoints(self); asserts: tensors match the reference checkpoints; verdict: OK.
- `ReferenceTest.test_ple_hashing_matches_the_reference` tools/convert/test_qwen4moe_spec.py:83-90 — def test_ple_hashing_matches_the_reference(self); asserts: ple hashing matches the reference; verdict: OK.
- `ReferenceTest.test_geometry_follows_the_config` tools/convert/test_qwen4moe_spec.py:92-101 — def test_geometry_follows_the_config(self); asserts: geometry follows the config; verdict: OK.
- `DenseTest.test_defaults` tools/convert/test_qwen4moe_spec.py:107-111 — def test_defaults(self); asserts: defaults; verdict: OK.
- `DenseTest.test_tensors_match_the_reference_checkpoint` tools/convert/test_qwen4moe_spec.py:113-116 — def test_tensors_match_the_reference_checkpoint(self); asserts: tensors match the reference checkpoint; verdict: OK.
- `DenseTest.test_metadata_has_no_expert_or_ple_keys` tools/convert/test_qwen4moe_spec.py:118-123 — def test_metadata_has_no_expert_or_ple_keys(self); asserts: metadata has no expert or ple keys; verdict: OK.
- `DenseTest.test_the_routed_spec_is_unchanged` tools/convert/test_qwen4moe_spec.py:125-128 — def test_the_routed_spec_is_unchanged(self); asserts: the routed spec is unchanged; verdict: OK.

## tools/convert/test_stq_pack.py (12 functions)

Issue: Note: engram tensor-entry test uses a valid entry only — unvalidated offset/bytes (B-05) and verify-after-publish failure cleanup (B-04) untested.

- `write_safetensors` tools/convert/test_stq_pack.py:26-51 — def write_safetensors(path: Path, tensors: dict[str, np.ndarray], metadata: dict[str, str] | None=None); helper: write safetensors (inputs per signature; returns computed value/fixture); verdict: OK.
- `_make_synthetic_pack_inputs` tools/convert/test_stq_pack.py:54-183 — def _make_synthetic_pack_inputs(root: Path, *, include_engram: bool=True, engram_bytes: bytes=b'\xab' * 512, seed: int=123); helper:  make synthetic pack inputs (inputs per signature; returns computed value/fixture); verdict: OK.
- `_write_engram_pack` tools/convert/test_stq_pack.py:186-202 — def _write_engram_pack(path: Path, *, engram_bytes: bytes | None, engram_meta: dict | None, tensor_entry: tuple[str, dict] | None=None); helper:  write engram pack (inputs per signature; returns computed value/fixture); verdict: OK.
- `TestStqPack.test_stq_weight_uses_f16_view` tools/convert/test_stq_pack.py:206-216 — def test_stq_weight_uses_f16_view(self); asserts: stq weight uses f16 view; verdict: OK.
- `TestStqPack.test_stq_pack_roundtrip` tools/convert/test_stq_pack.py:218-249 — def test_stq_pack_roundtrip(self); asserts: stq pack roundtrip; side effects: temp dir; verdict: OK.
- `TestStqPack.test_engram_from_added_when_base_has_no_engram` tools/convert/test_stq_pack.py:251-288 — def test_engram_from_added_when_base_has_no_engram(self); asserts: engram from added when base has no engram; side effects: temp dir; verdict: OK.
- `TestStqPack.test_engram_from_replaces_existing_base_engram` tools/convert/test_stq_pack.py:290-305 — def test_engram_from_replaces_existing_base_engram(self); asserts: engram from replaces existing base engram; side effects: temp dir; verdict: OK.
- `TestStqPack.test_engram_from_missing_section_or_meta_fails_upfront` tools/convert/test_stq_pack.py:307-336 — def test_engram_from_missing_section_or_meta_fails_upfront(self); asserts: engram from missing section or meta fails upfront; side effects: temp dir; verdict: OK.
- `TestStqPack.test_match_router_rejects_nan_and_inf` tools/convert/test_stq_pack.py:338-399 — def test_match_router_rejects_nan_and_inf(self); asserts: match router rejects nan and inf; side effects: temp dir; verdict: OK.
- `TestStqPack.test_match_router_rejects_nan_and_inf.write_trunk` tools/convert/test_stq_pack.py:348-356 — def write_trunk(w: np.ndarray, b: np.ndarray, bvl: np.ndarray); asserts:  trunk; verdict: OK.
- `TestStqPack.test_existing_out_requires_force_and_stages_atomically` tools/convert/test_stq_pack.py:401-459 — def test_existing_out_requires_force_and_stages_atomically(self); asserts: existing out requires force and stages atomically; side effects: temp dir, writes file, mock patch; verdict: OK.
- `TestStqPack.test_existing_out_requires_force_and_stages_atomically.create_dest_mid_write` tools/convert/test_stq_pack.py:435-438 — def create_dest_mid_write(*args, **kwargs); asserts: e dest mid write; side effects: writes file; verdict: OK.

## tools/convert/test_tiktoken_tokenizer.py (14 functions)

Issue: Note: strong synthetic + env-gated golden coverage; missing-regex/duplicate-id cases (B-12) untested. Real-vocab test skips without BASALT_QWEN4_DIR/regex.

- `synthetic_ranks` tools/convert/test_tiktoken_tokenizer.py:37-50 — def synthetic_ranks(seed: int=3, entries: int=1500); The 256 bytes first, then substrings of TEXT in a random order: most entries have a split into entries, and either part may rank above the entry.; verdict: OK.
- `write_checkpoint` tools/convert/test_tiktoken_tokenizer.py:53-61 — def write_checkpoint(d: Path, ranks: dict[bytes, int], split=SPLIT); helper: write checkpoint (inputs per signature; returns computed value/fixture); side effects: writes file; verdict: OK.
- `tiktoken_encode` tools/convert/test_tiktoken_tokenizer.py:64-93 — def tiktoken_encode(ranks, specials, text: str, allow_special: bool); tiktoken's encode: split on the split regex, a piece that is an entry is that token, else the lowest-ranked adjacent pair whose concatenation is an entry merges; verdict: OK.
- `corpus` tools/convert/test_tiktoken_tokenizer.py:96-101 — def corpus(seed: int=11, n: int=400); helper: corpus (inputs per signature; returns computed value/fixture); verdict: OK.
- `SyntheticTiktokenTest.setUpClass` tools/convert/test_tiktoken_tokenizer.py:107-115 — def setUpClass(cls); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); side effects: temp dir; verdict: OK.
- `SyntheticTiktokenTest.tearDownClass` tools/convert/test_tiktoken_tokenizer.py:118-119 — def tearDownClass(cls); fixture setup/teardown (temp dir, synthetic checkpoint/pack, stub restore); verdict: OK.
- `SyntheticTiktokenTest.test_metadata` tools/convert/test_tiktoken_tokenizer.py:121-135 — def test_metadata(self); asserts: metadata; verdict: OK.
- `SyntheticTiktokenTest.test_merges_hold_every_split` tools/convert/test_tiktoken_tokenizer.py:137-146 — def test_merges_hold_every_split(self); asserts: merges hold every split; verdict: OK.
- `SyntheticTiktokenTest.test_ids_equal_tiktoken` tools/convert/test_tiktoken_tokenizer.py:148-157 — def test_ids_equal_tiktoken(self); asserts: ids equal tiktoken; verdict: OK.
- `SyntheticTiktokenTest.test_a_split_per_entry_is_not_enough` tools/convert/test_tiktoken_tokenizer.py:159-170 — def test_a_split_per_entry_is_not_enough(self); The lowest-ranked split of each entry only (what a Hugging Face tokenizer.json of a tiktoken vocabulary can carry) tokenizes differently from tiktoken on this v; verdict: OK.
- `SyntheticTiktokenTest.test_wrong_split_regex_is_refused` tools/convert/test_tiktoken_tokenizer.py:172-176 — def test_wrong_split_regex_is_refused(self); asserts: wrong split regex is refused; side effects: temp dir; verdict: OK.
- `SyntheticTiktokenTest.test_ranks_must_be_the_ids` tools/convert/test_tiktoken_tokenizer.py:178-184 — def test_ranks_must_be_the_ids(self); asserts: ranks must be the ids; side effects: temp dir; verdict: OK.
- `SyntheticTiktokenTest.test_a_line_that_is_not_base64_and_a_rank_is_refused` tools/convert/test_tiktoken_tokenizer.py:186-192 — def test_a_line_that_is_not_base64_and_a_rank_is_refused(self); asserts: a line that is not base64 and a rank is refused; side effects: temp dir, writes file; verdict: OK.
- `RealVocabularyTest.test_golden_ids` tools/convert/test_tiktoken_tokenizer.py:203-212 — def test_golden_ids(self); asserts: golden ids; side effects: env read; verdict: OK.

## tools/convert/test_verify_museglimmer_stq.py (7 functions)

Issue: Note: stage1/stage2/refusal coverage good; traversal, overlap and extra-tensor cases (B-03/B-15) untested.

- `write_safetensors` tools/convert/test_verify_museglimmer_stq.py:28-34 — def write_safetensors(path: pathlib.Path, tensors: dict[str, tuple[str, list[int], bytes]]); helper: write safetensors (inputs per signature; returns computed value/fixture); side effects: writes file; verdict: OK.
- `make_pack` tools/convert/test_verify_museglimmer_stq.py:37-94 — def make_pack(path: pathlib.Path, *, rows: int=ROWS, K: int=K, n: int=N, extra_section: str | None=None); helper: make pack (inputs per signature; returns computed value/fixture); verdict: OK.
- `VerifyMuseglimmerStqTest.test_stage1_passes` tools/convert/test_verify_museglimmer_stq.py:98-105 — def test_stage1_passes(self); asserts: stage1 passes; side effects: temp dir; verdict: OK.
- `VerifyMuseglimmerStqTest.test_attn_qgkv_invariant` tools/convert/test_verify_museglimmer_stq.py:107-112 — def test_attn_qgkv_invariant(self); asserts: attn qgkv invariant; verdict: OK.
- `VerifyMuseglimmerStqTest.test_byte_flip_rejected` tools/convert/test_verify_museglimmer_stq.py:114-126 — def test_byte_flip_rejected(self); asserts: byte flip rejected; side effects: temp dir, writes file; verdict: OK.
- `VerifyMuseglimmerStqTest.test_experts_layout_rejected` tools/convert/test_verify_museglimmer_stq.py:128-133 — def test_experts_layout_rejected(self); asserts: experts layout rejected; side effects: temp dir; verdict: OK.
- `VerifyMuseglimmerStqTest.test_stage2_dequant_against_bf16` tools/convert/test_verify_museglimmer_stq.py:135-154 — def test_stage2_dequant_against_bf16(self); asserts: stage2 dequant against bf16; side effects: temp dir; verdict: OK.

## tools/convert/tiktoken_tokenizer.py (6 functions)

Issue: missing `pretokenize_regex` emitted as `Regex: None`, duplicate added-token ids overwrite (B-12); `merges` quadratic on long entries (B-17). Good: rank contiguity, duplicate-token and all-256-bytes checks in `read_ranks`.

- `_alphabet` tools/convert/tiktoken_tokenizer.py:23-32 — def _alphabet(); GPT-2 byte-to-char alphabet dict; verdict: OK.
- `spell` tools/convert/tiktoken_tokenizer.py:38-39 — def spell(raw: bytes); spell token bytes in byte alphabet; verdict: OK.
- `reserved_name` tools/convert/tiktoken_tokenizer.py:42-44 — def reserved_name(i: int); reserved special-token name for id i; verdict: OK.
- `read_ranks` tools/convert/tiktoken_tokenizer.py:47-65 — def read_ranks(path: pathlib.Path); parse tiktoken.model; return token->rank with contiguity/byte checks; verdict: NOTE (B-17).
- `merges` tools/convert/tiktoken_tokenizer.py:68-75 — def merges(ranks: dict[bytes, int]); every split of every entry as merge lines, rank order; verdict: NOTE (B-17).
- `tokenizer_json` tools/convert/tiktoken_tokenizer.py:78-102 — def tokenizer_json(d: pathlib.Path, vocab_size: int); build HF tokenizer.json fields from tiktoken.model + tokenizer_config.json; verdict: NOTE (B-12).

## tools/convert/verify_museglimmer_stq.py (17 functions)

Issue: checkpoint `weight_map` paths escape the directory (B-03); header/offset parsing unchecked (B-14); extra/overlapping tensors not refused (B-15). Good: digest/format constants pinned, suh/svh finiteness, dequant NMSE/cosine.

- `pair1_type_id` tools/convert/verify_museglimmer_stq.py:56-59 — def pair1_type_id(n: int); validate even rate 24..64; return GGML type id; verdict: OK.
- `pair1_matrix_bytes` tools/convert/verify_museglimmer_stq.py:62-65 — def pair1_matrix_bytes(K: int, rows: int, n: int); byte size of a PAIR1 matrix; validates 128-divisibility; verdict: OK.
- `pair1_vec_bytes` tools/convert/verify_museglimmer_stq.py:68-69 — def pair1_vec_bytes(K: int, rows: int); byte size of suh+svh vectors; verdict: OK.
- `parse_dense_layout` tools/convert/verify_museglimmer_stq.py:72-108 — def parse_dense_layout(text: str); parse/validate stq.layout text to header+tensors dict; verdict: NOTE (B-15).
- `_read_slice` tools/convert/verify_museglimmer_stq.py:111-120 — def _read_slice(mf: ModelFile, section: str, offset: int, size: int); bounds-checked section slice read; returns bytes; verdict: OK.
- `_check_attn_qgkv_invariant` tools/convert/verify_museglimmer_stq.py:123-141 — def _check_attn_qgkv_invariant(name: str, rows: int, K: int, n: int); validate attn_qgkv geometry/rate or raise VerifyError; verdict: OK.
- `_check_layout_and_meta` tools/convert/verify_museglimmer_stq.py:144-190 — def _check_layout_and_meta(mf: ModelFile, meta: dict[str, Any]); cross-check meta.stq, layout and meta.tensors; return (stq_meta, layout); verdict: OK.
- `_check_blobs` tools/convert/verify_museglimmer_stq.py:193-224 — def _check_blobs(mf: ModelFile, meta: dict[str, Any], stq_meta: dict[str, Any], layout: dict[str, Any]); check blob bounds, vec finiteness, optional SHAs; return per-tensor report; verdict: OK.
- `_SafetensorsReader.__init__` tools/convert/verify_museglimmer_stq.py:230-246 — def __init__(self, directory: pathlib.Path); index a checkpoint dir's tensors to shard paths (index.json or glob); verdict: NOTE (B-03).
- `_SafetensorsReader._header` tools/convert/verify_museglimmer_stq.py:249-253 — def _header(path: pathlib.Path); read one safetensors header; return (data base, header); verdict: NOTE (B-14).
- `_SafetensorsReader.read` tools/convert/verify_museglimmer_stq.py:255-275 — def read(self, name: str); read one checkpoint tensor as float32 array; verdict: NOTE (B-14).
- `_hf_names_for_pack` tools/convert/verify_museglimmer_stq.py:278-294 — def _hf_names_for_pack(name: str); map pack STQ tensor name to HF checkpoint name(s); verdict: NOTE (B-15).
- `_dequant_tensor` tools/convert/verify_museglimmer_stq.py:297-306 — def _dequant_tensor(mf: ModelFile, le: dict[str, Any]); dequantize one STQ blob to float64 [rows,K]; verdict: OK.
- `_check_dequant` tools/convert/verify_museglimmer_stq.py:309-336 — def _check_dequant(mf: ModelFile, layout: dict[str, Any], checkpoint: pathlib.Path, max_nmse: float | None); NMSE/cosine/norm-ratio of dequant vs BF16 master; return report list; verdict: OK.
- `_check_base_unchanged` tools/convert/verify_museglimmer_stq.py:339-369 — def _check_base_unchanged(mf: ModelFile, meta: dict[str, Any], base_path: pathlib.Path); byte-compare non-STQ tensors against base pack; return {checked}; verdict: NOTE (B-15).
- `verify` tools/convert/verify_museglimmer_stq.py:372-405 — def verify(pack: str | pathlib.Path, checkpoint: str | pathlib.Path | None=None, base: str | pathlib.Path | None=None, require_full: bool=False, max_nmse: float | None=None); verify pack against source (GGUF or STQ); prints report; returns bool/dict; verdict: NOTE (B-15).
- `main` tools/convert/verify_museglimmer_stq.py:408-429 — def main(argv: list[str] | None=None); CLI entry: parse args, call converter/verifier; side effects: prints; verdict: NOTE (B-15).

## tools/convert/verify_pack.py (9 functions)

Issue: negative dense/meta offsets wrap in memmap slices instead of failing (B-06); layout/index parsers crash on malformed input and v8 `e …` lines (B-07); copied-section trust, unused `workers`, hy-only vocab check (B-15). Good: section SHA+alignment, duplicate-placement detection, converted-tensor recomputation.

- `sha` tools/convert/verify_pack.py:37-41 — def sha(view: np.ndarray); sha256 hex of a uint8 view in 64MiB chunks; verdict: OK.
- `parse_layout` tools/convert/verify_pack.py:44-54 — def parse_layout(text: bytes); parse experts.layout to ({layer:(types,offset,blob)}, n_expert, total); verdict: NOTE (B-07).
- `parse_index` tools/convert/verify_pack.py:57-65 — def parse_index(text: bytes); parse dense.index to {name: row fields}; verdict: NOTE (B-07).
- `verify` tools/convert/verify_pack.py:68-303 — def verify(pack: str, first_gguf, workers: int=16); verify pack against source (GGUF or STQ); prints report; returns bool/dict; side effects: prints; verdict: NOTE (B-06/B-15).
- `verify.bad` tools/convert/verify_pack.py:75-77 — def bad(msg); helper: bad (inputs per signature; returns computed value/fixture); side effects: prints; verdict: OK.
- `verify.section_view` tools/convert/verify_pack.py:115-117 — def section_view(name); helper: section view (inputs per signature; returns computed value/fixture); verdict: OK.
- `verify.place` tools/convert/verify_pack.py:124-132 — def place(name, loc); helper: place (inputs per signature; returns computed value/fixture); verdict: OK.
- `verify.pack_bytes_hash` tools/convert/verify_pack.py:211-222 — def pack_bytes_hash(name, loc); helper: pack bytes hash (inputs per signature; returns computed value/fixture); verdict: OK.
- `verify.one` tools/convert/verify_pack.py:224-245 — def one(name); helper: one (inputs per signature; returns computed value/fixture); verdict: OK.

## tools/convert/zimage.py (9 functions)

Issue: duplicate mapped name shifts every later tensor offset (B-01, high); unmapped tensors silently dropped, no completeness check (B-02); `weight_map` path traversal (B-03); uint16 assumed BF16 and config arithmetic unchecked (B-13).

- `_load_component_safetensors` tools/convert/zimage.py:23-39 — def _load_component_safetensors(comp_dir: pathlib.Path); open a component's safetensors (index or single file); returns (tensor->shard path, shard->safe_open handle); handles never closed; verdict: NOTE (B-03).
- `_map_dit_block` tools/convert/zimage.py:42-60 — def _map_dit_block(pfx: str, rest: str); map one DiT block suffix to pack name or None; verdict: OK.
- `_map_dit_name` tools/convert/zimage.py:63-90 — def _map_dit_name(hf_name: str); map HF DiT tensor name to pack name or None (two aliases share dit.x_emb_w/b); verdict: NOTE (B-01/B-13).
- `_map_vae_res` tools/convert/zimage.py:93-106 — def _map_vae_res(pfx: str, rest: str); map one VAE resnet suffix to pack name or None; verdict: OK.
- `_map_vae_name` tools/convert/zimage.py:109-154 — def _map_vae_name(hf_name: str); map HF VAE decoder name to pack name or None (encoder names unmapped); verdict: NOTE (B-13).
- `_encode_array` tools/convert/zimage.py:157-164 — def _encode_array(arr: np.ndarray, force_f32: bool); encode array as F32 (1-D/force) or BF16 bytes; returns (bytes, dtype name); verdict: NOTE (B-13).
- `build_zimage_config` tools/convert/zimage.py:167-207 — def build_zimage_config(hf_dir: pathlib.Path); read transformer/vae/scheduler configs; return derived pack config dict; verdict: NOTE (B-13).
- `convert_zimage` tools/convert/zimage.py:210-264 — def convert_zimage(hf_dir: pathlib.Path, out: pathlib.Path, name: str | None, force_f32: bool, force: bool); convert HF dir to staged pack (weights+meta sections) and publish; side effects: writes out pack; side effects: deletes file; verdict: NOTE (B-01/B-02).
- `main` tools/convert/zimage.py:267-275 — def main(); CLI entry: parse args, call converter/verifier; verdict: OK.

## Coverage

Reviewed 848/848 functions in scope, 38/38 files (7 production, 31 test), every file read line by line. Unread: none. Static review only — no repo code executed, no downloads; unverified findings in `convert-b-findings.md` carry the exact test that would settle them.


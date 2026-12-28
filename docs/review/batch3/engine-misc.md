# Engine misc — line-by-line review (batch 3b)

Coverage: **946/946 functions reviewed** (static only; no build/execution). Scope: vision 421, dense 235, diffusion 87, spec 83, audio 65, ngram 36, log.hpp 13, protocol.hpp 6. Inventory: `docs/codegraph/functions.jsonl` filtered to those subsystems (`engine/...` labels map to `src/...` + `include/basalt/...`). Declaration-only headers with zero inventory functions were read for context and are not counted. Vendored `stb_image.h` is v2.30 (2024-05-31); only JPEG/PNG/BMP/GIF are compiled (`STBI_ONLY_*`, `STBI_NO_STDIO` in preprocess.cpp), so TGA/PSD/PIC/HDR/PNM functions are listed but unreachable in this build.

Cross-reference: `SECURITY-REVIEW.md` (2026-12-28) explicitly left the C++/HIP kernels and native pack parsers unaudited and unfuzzed. This batch closes the static-read part of that gap for mmproj GGUF, SNAC GGUF, ZImage pack, and dense geometry/weights intake; it does not fuzz anything, and several findings below are exactly the malicious-pack cases that review flagged as untested.

How to read: per file, every function is named with its start line; trivial/internal helpers are grouped under one verdict line describing their shared inputs/outputs/side-effects. Issues cite `file:line`; full detail in `engine-misc-findings.md` (finding IDs F-*).


### `include/basalt/log.hpp` (13 functions)

Leveled stderr logging: format/parse/write helpers. Verdict: sound except unchecked fwrite/fflush and tag-prefix parsing (F-LOG-1/2).

`write_all`:28, `format`:33, `line`:55, `render_v`:62, `render`:67, `emit_v`:75, `info`:84, `warn`:91, `error`:98, `raw`:105, `parse`:120, `stream`:152, `raw_text`:155


### `include/basalt/protocol.hpp` (6 functions)

Line-protocol formatting for context/KV figures. Verdict: trivial; unsanitized `why` interpolation (F-PROTO-1).

`emit_text`:20, `emit`:26, `context_overflow_line`:35, `context_no_room_line`:45, `context_kv_room_line`:53, `conversation_line`:73


## audio

TTS/audio: WAV encode/decode, mel, Kokoro, Qwen3-TTS, SNAC GGUF decode. Untrusted-media surface is WAV decode (resample amplification); pack surface is SNAC/Qwen weight-shape validation.


### `include/basalt/audio/kokoro.hpp` (1 functions)

`kokoro_encode_wav_pcm16`:65


### `include/basalt/audio/qwen3_tts.hpp` (2 functions)

`total_upsample_factor`:41, `qwen3_tts_encode_wav_pcm16`:84


### `include/basalt/audio/snac.hpp` (3 functions)

`samples_per_frame`:40, `loaded`:103, `config`:104


### `include/basalt/audio/wav.hpp` (8 functions)

`put_u16_le`:15, `put_u32_le`:20, `write_wav_header`:31, `make_wav_header`:56, `float_to_pcm16`:65, `encode_pcm16_bytes`:75, `encode_wav_pcm16`:88, `encode_wav_f32`:98


## dense

Dense decoder runtime: geometry/scratch sizing, window/chunk/batch forwards, session state, layer/prompt splits, MTP/block drafters. No geometry/weights validation at make_model beyond kernel-shape checks; many entry points trust caller ranges; async CUDA errors surface late.


### `include/basalt/dense/model.hpp` (6 functions)

`window_rows`:33, `conv_channels`:117, `value_width`:118, `kv_quantized`:149, `kv_format`:151, `operator`:170


## diffusion

Flux/ZImage schedulers, PNG encode, GPU kernels, ZImage pack load. Pack validation is the weak point: missing/short tensors are silently accepted and later read OOB.


### `include/basalt/diffusion/flux.hpp` (5 functions)

`schnell`:44, `dev`:53, `packed_height`:62, `packed_width`:66, `packed_seq_len`:70


### `include/basalt/diffusion/png.hpp` (7 functions)

`append_be32`:14, `crc32_update`:21, `adler32_calc`:32, `append_png_chunk`:45, `base64_encode`:60, `encode_png_rgb`:82, `encode_png_rgb_base64`:155


### `include/basalt/diffusion/scheduler.hpp` (4 functions)

`num_steps`:39, `active_shift`:40, `sigmas`:41, `timesteps`:42


### `include/basalt/diffusion/zimage.hpp` (9 functions)

`patch_dim`:50, `vae_spatial_scale`:51, `config`:100, `weights`:101, `config`:167, `weights`:168, `config`:196, `dit`:197, `vae`:198


## spec

Speculative-decode policy/drafting. Proposals are verified downstream, so most defects cost acceptance/accounting, not output correctness; the exceptions are OOB writes in public entry points that trust caller ranges (Controller, DraftCtx, dflash2 block, draft_vocab).


### `include/basalt/spec/controller.hpp` (4 functions)

`mtp_accept`:58, `lookup_accept`:59, `cost`:60, `bucket`:62


### `include/basalt/spec/dflash2_block.hpp` (5 functions)

`groups`:50, `block_rope`:54, `block_layers`:94, `context_layers`:166, `draft_path`:180


### `include/basalt/spec/draft_ctx.hpp` (9 functions)

`init`:14, `on`:23, `rows`:24, `cap`:25, `prompt`:30, `note`:42, `take`:49, `lacks`:64, `clear`:66


### `include/basalt/spec/suffix_drafter.hpp` (3 functions)

`append`:37, `last_match`:60, `size`:61


## vision

Image/video input and ViT encoders (CPU/CUDA/HIP), mmproj GGUF, FFmpeg dlopen, vendored stb_image v2.30 (JPEG/PNG/BMP/GIF only, NO_STDIO).


### `include/basalt/vision/encoder_region.hpp` (2 functions)

`set_lender`:29, `tokens`:35


### `include/basalt/vision/ffmpeg_abi.hpp` (2 functions)

`q2d`:34, `field`:136


### `include/basalt/vision/mmproj.hpp` (3 functions)

`elems`:23, `hp`:49, `projector`:51


### `include/basalt/vision/video.hpp` (1 functions)

`groups`:59


## audio

TTS/audio: WAV encode/decode, mel, Kokoro, Qwen3-TTS, SNAC GGUF decode. Untrusted-media surface is WAV decode (resample amplification); pack surface is SNAC/Qwen weight-shape validation.


### `src/audio/kokoro.cpp` (7 functions)

`next_utf8_codepoint`:201, `make_periodic_hann`:248, `kokoro_vocab_lookup`:259, `kokoro_tokenize_phonemes`:266, `kokoro_select_style_vec`:284, `kokoro_stft_analyze`:295, `kokoro_istft_synthesize`:349


### `src/audio/mel.cpp` (17 functions)

`get_u16_le`:17, `get_u32_le`:21, `get_i16_le`:26, `get_i32_le`:33, `get_f32_le`:40, `next_pow2`:47, `fft_radix2`:54, `RealDftPlan`:102, `power_spectrum`:127, `linear_resample`:157, `decode_wav_mono_f32`:180, `pcm16_le_to_f32`:278, `hz_to_mel_slaney`:295, `mel_to_hz_slaney`:309, `make_hann_window`:323, `make_slaney_mel_filterbank`:335, `compute_mel_spectrogram`:377


### `src/audio/qwen3_tts.cpp` (7 functions)

`fill_deterministic`:11, `make_synth_conv1d`:20, `make_synth_conv_t1d`:34, `qwen3_tts_rvq_sum`:49, `qwen3_tts_rvq_sum`:87, `init_synthetic_qwen3_tts_weights`:120, `qwen3_tts_upsample_decode`:155


### `src/audio/snac/snac.cpp` (20 functions)

`get`:22, `str`:33, `scalar_size`:45, `read_value`:61, `fp16_to_f32`:104, `bf16_to_f32`:132, `elems`:145, `tensor_to_f32`:152, `run_conv1d`:177, `parse_orpheus_frame`:190, `parse_orpheus_tokens`:207, `snake1d`:231, `conv1d`:248, `conv_transpose1d`:280, `release`:313, `open`:322, `open`:331, `init_synthetic`:596, `decode_frames`:677, `decode_tokens`:779


## dense

Dense decoder runtime: geometry/scratch sizing, window/chunk/batch forwards, session state, layer/prompt splits, MTP/block drafters. No geometry/weights validation at make_model beyond kernel-shape checks; many entry points trust caller ranges; async CUDA errors surface late.


### `src/dense/forward.cpp` (82 functions)

`cuda_ok`:32, `on_wg`:45, `std_attn`:46, `post_scale`:49, `mmq_tile`:50, `draft_vocab`:52, `wact`:58, `wnorm`:67, `wnorm`:77, `embed_rows`:87, `mmq_run`:92, `wcall`:110, `wmat`:120, `prod`:127, `prod_group`:142, `prod_add`:158, `prod_swiglu`:171, `gemm`:198, `chunk_act`:231, `text_positions`:240, `win_attn_out`:249, `gdn_args`:266, `rec_wait`:292, `mtp_cells`:298, `win_attn`:304, `win_gdn`:344, `moe_apply`:369, `win_ffn`:436, `all_of`:466, `all_f8`:471, `all_nvfp4`:472, `f8_seg`:473, `residual`:477, `bf`:478, `chunk_residual_f8`:481, `chunk_residual`:487, `chunk_residual_fp4`:502, `stage_rows`:514, `stage_prefetch`:530, `stage_far`:540, `prompt_cells`:549, `chunk_attn`:558, `chunk_gdn`:687, `chunk_ffn`:732, `block_rope`:780, `mtp_input`:788, `commit_window`:798, `win_tap`:828, `window_layers`:843, `window_body`:889, `launch_window`:920, `lower_flags`:972, `forward_window`:981, `batch_ameta`:997, `batch_total_tiles`:1001, `batch_attn_ntl`:1009, `batch_max_n_bucket`:1018, `batch_attn`:1025, `batch_gdn`:1050, `batch_graph_key`:1086, `batch_body`:1109, `stage_batch`:1140, `batch_attn_std`:1184, `launch_batch`:1233, `forward_batch`:1273, `chunk_start`:1290, `chunk_layers`:1312, `chunk_tap`:1353, `block_ctx_chunk`:1364, `chunk_finish`:1384, `forward_chunk`:1427, `block_ctx_window`:1449, `block_draft`:1501, `block_draft_batch`:1506, `mtp_chunk`:1702, `mtp_upload`:1731, `mtp_body`:1742, `mtp_window`:1777, `stage_mtp_attn`:1792, `mtp_batch`:1813, `mtp_history_batch`:1871, `mtp_step`:1921


### `src/dense/internal.hpp` (6 functions)

`decode_priority`:42, `take`:55, `rewind`:57, `mark`:58, `size`:59, `mtp_vocab`:250


### `src/dense/model.cpp` (36 functions)

`adopt`:29, `reserve`:37, `take_bytes`:52, `gdn_layers`:59, `attn_layers`:60, `check`:62, `block_scratch_floats`:85, `widest_input`:92, `act_slot`:97, `q8_slot`:100, `wgemm_need`:104, `window_bytes`:148, `chunk_attn_split_floats`:163, `chunk_bytes`:172, `decode_drafter`:194, `attach_drafter`:333, `cell_bytes`:350, `resident_cells`:358, `shared_bytes`:362, `session_host_bytes`:368, `session_layer_bytes`:372, `session_bytes`:380, `block_session_bytes`:389, `split_spec`:395, `vision_attach`:439, `vision_detach`:461, `decode_planes`:473, `ready_products`:611, `ensure_chunk`:654, `moe_scratch`:737, `pool_position_bytes`:778, `pool_room`:781, `room_for_session`:789, `size_kv_pool`:795, `make_model`:814, `destroy`:1019


### `src/dense/session.cpp` (77 functions)

`fail`:27, `sync_chain`:29, `init_state`:40, `drop_graphs`:219, `free_state`:250, `Session`:262, `init`:273, `max_window`:286, `copy_drafts`:290, `block_width`:295, `draft_begin`:302, `draft_chain`:337, `draft_batch_mtp`:359, `draft_batch`:452, `draft_end`:520, `decode_window`:594, `batch_rows`:757, `round_rows`:760, `batch_name`:765, `batch_ready`:771, `batch_context`:772, `batch_shared`:773, `batch_stream`:774, `batch_captured`:776, `batch_key_per_seg`:777, `batch_key_sessions`:778, `batch_reserve`:780, `seg_of`:812, `batch_pack`:819, `batch_stage`:833, `batch_forward`:853, `batch_take`:862, `batch_draw`:877, `prefill_window_rows`:961, `prefill_chunk`:964, `reads_patches`:1015, `encode_image`:1017, `encode_patches`:1033, `images_done`:1041, `prefill_embeddings`:1043, `block_ring_bytes`:1078, `running_bytes`:1079, `running_state`:1086, `running_restored`:1127, `set_low_memory`:1144, `row_bytes`:1151, `q_row`:1153, `v_row`:1158, `q_per_scale`:1161, `q_format`:1163, `kv_layers`:1166, `kv_state`:1171, `kv_back`:1180, `kv_trim`:1190, `kv_pool_line`:1198, `kv_bytes`:1206, `cells_bytes`:1208, `save_cells`:1215, `restore_cells`:1266, `set_logit_bias`:1313, `resample_row`:1321, `row_logprobs`:1343, `copy_logits`:1366, `weight_map`:1376, `info_words`:1389, `disk_min_tokens`:1399, `each_later_card`:1401, `join_commit`:1419, `settle`:1431, `device_bias`:1529, `device_mask`:1542, `lp_buffers`:1554, `prepare_draw`:1565, `draw`:1617, `draw`:1618, `operator`:1624, `make_session`:1659


### `src/dense/stage.cpp` (28 functions)

`operator`:82, `send`:112, `read`:125, `cell_bytes`:163, `count_kind`:169, `pin`:175, `bytes`:188, `cell_regions`:191, `ring_tails`:214, `take_cells`:221, `open`:249, `make_prompt_split`:355, `stage_main_bytes`:407, `prompt_split_main_bytes`:413, `plan_prompt_split`:417, `warm_prompt_split`:427, `prompt_split_read`:450, `operator`:653, `attach_split`:659, `attach_split_chain`:712, `split_session`:729, `card_dev`:742, `stage_owning`:750, `chain_chunk`:759, `chain_apply_taps`:821, `chain_read`:845, `split_chunk`:1007, `split_read`:1056


## diffusion

Flux/ZImage schedulers, PNG encode, GPU kernels, ZImage pack load. Pack validation is the weak point: missing/short tensors are silently accepted and later read OOB.


### `src/diffusion/flux.cpp` (8 functions)

`flux_time_shift`:10, `flux_compute_mu`:18, `flux_schedule`:28, `flux_txt_rope_ids`:47, `flux_img_rope_ids`:54, `flux_rope_ids`:71, `flux_timestep_embedding`:78, `flux_guidance_value`:94


### `src/diffusion/kernels.cu` (18 functions)

`warp_reduce_sum`:14, `block_reduce_sum`:22, `adaln_zero_k`:42, `residual_gate_k`:86, `rope_2d_k`:97, `rope_3d_k`:128, `bidir_attn_k`:174, `groupnorm_silu_k`:249, `upsample2d_nearest_k`:288, `im2col_2d_k`:307, `launch_adaln_zero`:344, `launch_residual_gate`:353, `launch_rope_2d`:361, `launch_rope_3d`:369, `launch_bidir_attn`:378, `launch_groupnorm_silu`:391, `launch_upsample2d_nearest`:403, `launch_im2col_2d`:415


### `src/diffusion/scheduler.cpp` (7 functions)

`philox4x32_10`:14, `FlowMatchEulerScheduler`:46, `apply_shift`:48, `compute_dynamic_shift`:54, `set_timesteps`:64, `step`:89, `generate_latent_noise`:100


### `src/diffusion/zimage.cpp` (29 functions)

`DeviceBuf`:23, `alloc`:42, `reset`:52, `upload_vec`:61, `download_vec`:67, `linear_cpu`:74, `rms_norm_cpu`:92, `silu_inplace_cpu`:111, `sinusoidal_timestep`:118, `run_adaln_gpu`:130, `run_residual_gate_gpu`:144, `run_dit_block`:155, `conv2d_gpu`:277, `run_resblock_gpu`:309, `run_vae_attn_gpu`:353, `decode_tensor_f32`:440, `validate`:466, `ZImageDiT`:495, `patchify`:498, `unpatchify`:519, `build_rope_positions`:540, `forward_step`:557, `sample`:644, `ZImageVAE`:681, `decode`:684, `to_rgb_u8`:787, `ZImagePipeline`:804, `load_pack`:809, `generate_png`:979


## ngram

PLE row reader: async file/RAM row fetch with cache and tickets. Bounds checking on file extents is careful; lifecycle/concurrency edges (close, duplicate completions, ticket wrap, not-open silent zeros) are the risk.


### `src/ngram/ple_reader.cpp` (36 functions)

`percentile`:29, `init`:53, `mix`:61, `find`:65, `insert`:72, `busy`:131, `slot_buf`:164, `signal_done`:166, `cancel_queued`:171, `record_latency`:179, `submit_queued`:188, `keepalive_due`:249, `queue_keepalive`:255, `finish`:267, `process`:329, `release_delayed`:350, `worker_loop`:364, `PleReader`:441, `open`:447, `open_ram`:502, `close`:517, `is_open`:558, `row_bytes`:559, `ram_bytes`:560, `prefetch_mapped_rows`:562, `issue`:580, `ready`:724, `collect`:731, `set_keepalive`:766, `rearm_keepalive`:779, `set_injected_delay_us`:789, `stats`:793, `snapshot`:794, `reset_stats`:799, `cache_capacity`:805, `cache_size`:806


## spec

Speculative-decode policy/drafting. Proposals are verified downstream, so most defects cost acceptance/accounting, not output correctness; the exceptions are OOB writes in public entry points that trust caller ranges (Controller, DraftCtx, dflash2 block, draft_vocab).


### `src/spec/controller.cpp` (5 functions)

`step_ms`:8, `Controller`:20, `expected`:27, `choose`:36, `observe`:57


### `src/spec/draft_policy.cpp` (22 functions)

`DraftPolicy`:44, `bucket`:55, `unmeasured`:60, `chance_bin`:62, `chance_rate`:68, `best_rate`:75, `lookup_rate`:84, `recent`:89, `base`:91, `base_from`:102, `cost_ms`:119, `mtp_tokens`:124, `choose`:129, `choose_window`:139, `drafter_tokens`:146, `lookup_over`:156, `window`:184, `may_verify`:206, `observe_window`:227, `observe_chances`:232, `observe_cost`:243, `observe`:261


### `src/spec/draft_vocab.cpp` (2 functions)

`decimal`:15, `read_draft_vocab`:27


### `src/spec/fields.cpp` (5 functions)

`parse`:15, `same`:37, `recent`:42, `continue_rows`:62, `propose_fields`:113


### `src/spec/suffix_drafter.cpp` (28 functions)

`mix`:12, `line_number_prefix_len`:22, `has_json_escapable`:41, `json_escape_into`:48, `SuffixDrafter`:64, `reset`:73, `reset_aux`:82, `grow`:92, `is_prefix_of`:108, `sync_prefix`:113, `sync`:120, `sync_and_append`:124, `key_at`:140, `long_key_at`:145, `find_slot`:151, `append`:166, `push`:177, `propose`:184, `find_slot_ro`:238, `propose_after`:247, `aux_key_at`:317, `aux_long_key_at`:322, `find_aux_slot`:328, `find_aux_slot_ro`:343, `grow_aux`:353, `append_aux`:369, `index_prompt_views`:400, `propose_series`:478


## vision

Image/video input and ViT encoders (CPU/CUDA/HIP), mmproj GGUF, FFmpeg dlopen, vendored stb_image v2.30 (JPEG/PNG/BMP/GIF only, NO_STDIO).


### `src/vision/encoder_cpu.cpp` (11 functions)

`f16_round`:19, `parallel_for`:21, `gelu_erf`:32, `gelu_exact`:34, `gelu_f16`:39, `layer_norm`:45, `attend_all`:63, `init`:97, `encode`:205, `init_cls`:370, `encode_padded`:423


### `src/vision/encoder_cuda.cu` (37 functions)

`probe_kernel`:37, `probe_device`:40, `current_context`:52, `up`:91, `fail`:174, `dev_weights`:194, `release_image`:195, `total`:211, `work`:213, `gemm_lt`:233, `gemm_bf16`:268, `gemm_f32`:271, `gemm_bf16`:276, `gemm_f32`:282, `create`:290, `stage`:328, `stage_cls`:475, `stage_pool`:575, `arena_bytes`:659, `attach`:663, `detach`:734, `init`:742, `run`:773, `run_cls`:852, `run_pool`:931, `CudaEncoder`:1002, `init`:1005, `encode`:1011, `encode_padded`:1015, `stage`:1024, `create`:1025, `weights_bytes`:1026, `arena_bytes`:1027, `attach`:1028, `detach`:1033, `device_bytes`:1034, `last_error`:1035


### `src/vision/encoder_region.cpp` (3 functions)

`open`:8, `drop`:30, `release`:38


### `src/vision/ffmpeg_api.cpp` (6 functions)

`version_text`:16, `bind`:21, `error_text`:75, `load_ffmpeg`:81, `ffmpeg`:130, `video_line`:140


### `src/vision/gemm_cpu.cpp` (12 functions)

`bf16_round`:24, `round_bf16_range`:32, `unpack_bf16_row`:46, `hsum`:59, `tile`:68, `run_m_strip`:93, `dispatch_range`:102, `dispatch_gemm`:115, `panel_tiles_for`:130, `cpu_has_bf16`:137, `gemm_bf16w`:139, `gemm_f32w`:195


### `src/vision/gemm_cpu_avx512.cpp` (2 functions)

`tile4`:18, `gemm_bf16_avx512`:47


### `src/vision/gemm_cpu_neon.cpp` (9 functions)

`bf16_round`:20, `hsum`:29, `tile`:36, `run_col_tile`:65, `dispatch_tiles`:71, `cpu_has_bf16`:87, `gemm_bf16_avx512`:88, `gemm_bf16w`:92, `gemm_f32w`:137


### `src/vision/hy4_weights.hpp` (4 functions)

`bf16_of`:13, `unbf16`:20, `merge_matrix`:29, `out_matrix`:40


### `src/vision/mmproj.cpp` (8 functions)

`get`:21, `str`:29, `scalar_size`:38, `read_value`:55, `release`:100, `open`:110, `find`:285, `need`:290


### `src/vision/mrope_positions.cpp` (1 functions)

`mrope_positions`:8


### `src/vision/preprocess.cpp` (14 functions)

`decode_image`:20, `fit_size`:62, `cubic`:114, `make_taps`:122, `clip8`:156, `resample_x`:158, `resample_y`:181, `resize_bicubic`:198, `resize_bicubic_to`:220, `to_canvas`:222, `normalize_planar`:226, `patchify`:233, `padded_canvas`:250, `patchify_padded`:255


### `src/vision/stb_image.h` (222 functions)

`stbi__cpuid3`:732, `stbi__cpuid3`:739, `stbi__sse2_available`:754, `stbi__sse2_available`:765, `stbi__start_mem`:826, `stbi__start_callbacks`:836, `stbi__stdio_read`:850, `stbi__stdio_skip`:855, `stbi__stdio_eof`:865, `stbi__start_file`:877, `stbi__rewind`:886, `stbi_failure_reason`:972, `stbi__err`:978, `stbi__malloc`:985, `stbi__addsizes_valid`:1002, `stbi__mul2sizes_valid`:1014, `stbi__mad2sizes_valid`:1024, `stbi__mad3sizes_valid`:1031, `stbi__mad4sizes_valid`:1039, `stbi__malloc_mad2`:1048, `stbi__malloc_mad3`:1055, `stbi__malloc_mad4`:1062, `stbi__addints_valid`:1070, `stbi__mul2shorts_valid`:1078, `stbi_image_free`:1101, `stbi_set_flip_vertically_on_load`:1116, `stbi_set_flip_vertically_on_load_thread`:1126, `stbi__load_main`:1133, `stbi__convert_16_to_8`:1190, `stbi__convert_8_to_16`:1206, `stbi__vertical_flip`:1222, `stbi__vertical_flip_slices`:1247, `stbi__load_and_postprocess_8bit`:1260, `stbi__load_and_postprocess_16bit`:1286, `stbi__float_postprocess`:1314, `stbi_convert_wchar_to_utf8`:1331, `stbi__fopen`:1337, `stbi_load`:1366, `stbi_load_from_file`:1376, `stbi_load_from_file_16`:1389, `stbi_load_16`:1402, `stbi_load_16_from_memory`:1415, `stbi_load_16_from_callbacks`:1422, `stbi_load_from_memory`:1429, `stbi_load_from_callbacks`:1436, `stbi_load_gif_from_memory`:1444, `stbi__loadf_main`:1460, `stbi_loadf_from_memory`:1478, `stbi_loadf_from_callbacks`:1485, `stbi_loadf`:1493, `stbi_loadf_from_file`:1503, `stbi_is_hdr_from_memory`:1517, `stbi_is_hdr`:1531, `stbi_is_hdr_from_file`:1542, `stbi_is_hdr_from_callbacks`:1559, `stbi_ldr_to_hdr_gamma`:1575, `stbi_ldr_to_hdr_scale`:1576, `stbi_hdr_to_ldr_gamma`:1581, `stbi_hdr_to_ldr_scale`:1582, `stbi__refill_buffer`:1597, `stbi__get8`:1614, `stbi__at_eof`:1628, `stbi__skip`:1644, `stbi__getn`:1666, `stbi__get16be`:1694, `stbi__get32be`:1704, `stbi__get16le`:1714, `stbi__get32le`:1722, `stbi__compute_y`:1746, `stbi__convert_format`:1755, `stbi__compute_y_16`:1803, `stbi__convert_format16`:1812, `stbi__ldr_to_hdr`:1858, `stbi__hdr_to_ldr`:1884, `stbi__build_huffman`:2003, `stbi__build_fast_ac`:2050, `stbi__grow_buffer_unsafe`:2075, `stbi__jpeg_huff_decode`:2097, `stbi__extend_receive`:2153, `stbi__jpeg_get_bits`:2169, `stbi__jpeg_get_bit`:2181, `stbi__jpeg_decode_block`:2210, `stbi__jpeg_decode_block_prog_dc`:2265, `stbi__jpeg_decode_block_prog_ac`:2295, `stbi__clamp`:2416, `stbi__idct_block`:2467, `stbi__idct_simd`:2530, `stbi__idct_simd`:2711, `stbi__get_marker`:2919, `stbi__jpeg_reset`:2936, `stbi__parse_entropy_coded_data`:2949, `stbi__jpeg_dequantize`:3073, `stbi__jpeg_finish`:3080, `stbi__process_marker`:3099, `stbi__process_scan_header`:3203, `stbi__free_jpeg_components`:3242, `stbi__process_frame_header`:3264, `stbi__decode_jpeg_header`:3365, `stbi__skip_jpeg_junk_at_end`:3389, `stbi__decode_jpeg_image`:3412, `resample_row_1`:3456, `stbi__resample_row_v_2`:3465, `stbi__resample_row_h_2`:3475, `stbi__resample_row_hv_2`:3505, `stbi__resample_row_hv_2_simd`:3530, `stbi__resample_row_generic`:3646, `stbi__YCbCr_to_RGB_row`:3660, `stbi__YCbCr_to_RGB_simd`:3686, `stbi__setup_jpeg`:3821, `stbi__cleanup_jpeg`:3843, `stbi__blinn_8x8`:3859, `load_jpeg_image`:3865, `stbi__jpeg_load`:4028, `stbi__jpeg_test`:4042, `stbi__jpeg_info_raw`:4056, `stbi__jpeg_info`:4068, `stbi__bitreverse16`:4107, `stbi__bit_reverse`:4116, `stbi__zbuild_huffman`:4124, `stbi__zeof`:4192, `stbi__zget8`:4197, `stbi__fill_bits`:4202, `stbi__zreceive`:4214, `stbi__zhuffman_decode_slowpath`:4224, `stbi__zhuffman_decode`:4243, `stbi__zexpand`:4273, `stbi__parse_huffman_block`:4309, `stbi__compute_huffman_codes`:4359, `stbi__parse_uncompressed_block`:4409, `stbi__parse_zlib_header`:4438, `stbi__parse_zlib`:4481, `stbi__do_zlib`:4510, `stbi_zlib_decode_malloc_guesssize`:4520, `stbi_zlib_decode_malloc`:4536, `stbi_zlib_decode_malloc_guesssize_headerflag`:4541, `stbi_zlib_decode_buffer`:4557, `stbi_zlib_decode_noheader_malloc`:4568, `stbi_zlib_decode_noheader_buffer`:4584, `stbi__get_chunk_header`:4613, `stbi__check_png_header`:4621, `stbi__paeth`:4657, `stbi__create_png_alpha_expand8`:4675, `stbi__create_png_image_raw`:4696, `stbi__create_png_image`:4861, `stbi__compute_transparency`:4906, `stbi__compute_transparency16`:4931, `stbi__expand_png_palette`:4956, `stbi_set_unpremultiply_on_load`:4996, `stbi_convert_iphone_png_to_rgb`:5001, `stbi_set_unpremultiply_on_load_thread`:5013, `stbi_convert_iphone_png_to_rgb_thread`:5019, `stbi__de_iphone`:5026, `stbi__parse_png_file`:5078, `stbi__do_png`:5263, `stbi__png_load`:5295, `stbi__png_test`:5302, `stbi__png_info_raw`:5310, `stbi__png_info`:5322, `stbi__png_is16`:5329, `stbi__bmp_test_raw`:5346, `stbi__bmp_test`:5361, `stbi__high_bit`:5370, `stbi__bitcount`:5382, `stbi__shiftsigned`:5395, `stbi__bmp_set_mask_defaults`:5422, `stbi__bmp_parse_header`:5448, `stbi__bmp_load`:5531, `stbi__tga_get_comp`:5739, `stbi__tga_info`:5755, `stbi__tga_test`:5820, `stbi__tga_read_rgb16`:5852, `stbi__tga_load`:5871, `stbi__psd_test`:6081, `stbi__psd_decode_rle`:6088, `stbi__psd_load`:6126, `stbi__pic_is4`:6336, `stbi__pic_test_core`:6346, `stbi__readval`:6367, `stbi__copyval`:6381, `stbi__pic_load_core`:6390, `stbi__pic_load`:6500, `stbi__pic_test`:6541, `stbi__gif_test_raw`:6580, `stbi__gif_test`:6590, `stbi__gif_parse_colortable`:6597, `stbi__gif_header`:6608, `stbi__gif_info_raw`:6639, `stbi__out_gif_code`:6654, `stbi__process_gif_raster`:6691, `stbi__gif_load_next`:6778, `stbi__load_gif_main_outofmem`:6952, `stbi__load_gif_main`:6963, `stbi__gif_load`:7048, `stbi__gif_info`:7077, `stbi__hdr_test_core`:7087, `stbi__hdr_test`:7097, `stbi__hdr_gettoken`:7109, `stbi__hdr_convert`:7131, `stbi__hdr_load`:7158, `stbi__hdr_info`:7289, `stbi__bmp_info`:7335, `stbi__psd_info`:7359, `stbi__psd_is16`:7394, `stbi__pic_info`:7423, `stbi__pnm_test`:7494, `stbi__pnm_load`:7506, `stbi__pnm_isspace`:7543, `stbi__pnm_skip_whitespace`:7548, `stbi__pnm_isdigit`:7562, `stbi__pnm_getinteger`:7567, `stbi__pnm_info`:7581, `stbi__pnm_is16`:7624, `stbi__info_main`:7632, `stbi__is_16_main`:7674, `stbi_info`:7691, `stbi_info_from_file`:7701, `stbi_is_16_bit`:7712, `stbi_is_16_bit_from_file`:7722, `stbi_info_from_memory`:7734, `stbi_info_from_callbacks`:7741, `stbi_is_16_bit_from_memory`:7748, `stbi_is_16_bit_from_callbacks`:7755


### `src/vision/video.cpp` (20 functions)

`nvdec_need`:24, `sample_indices`:28, `fit_video`:42, `group_times`:84, `patchify_video`:96, `video_frame_to_canvas`:120, `video_nvdec_bytes`:122, `parse_encv`:145, `times_text`:170, `nvdec_device`:188, `Reader`:227, `open`:239, `next`:289, `start`:319, `push`:326, `finish`:335, `run`:353, `convert`:382, `read_video`:493, `read_video_once`:511


### `src/vision/vision_kernels.cu` (64 functions)

`gelu_tanh`:14, `axis_taps`:19, `patch_pos`:33, `embed_finish_k`:39, `rope_table_k`:54, `layernorm_k`:72, `qkv_epilogue_k`:101, `mma16816`:119, `pack_half2`:129, `attention_k`:136, `bias_residual_k`:259, `bias_gelu_k`:263, `bias_copy_k`:267, `gelu_erf`:272, `interp_taps`:277, `embed_finish_interp_k`:286, `qkv_plain_k`:302, `rmsnorm_k`:315, `bias_gelu_erf_k`:333, `bias_copy_lines_k`:339, `patch_rows_k`:354, `hat_taps`:370, `embed_cls_k`:381, `rope_axial_k`:399, `qkv_axial_k`:416, `bias_scale_residual_k`:434, `to_bf16_k`:441, `pool_pos`:450, `warp_sum`:457, `pool_patch_rows_k`:464, `pool_embed_k`:477, `rope_pool_k`:485, `qkv_normed_k`:502, `norm_residual_k`:533, `gelu_gate_k`:546, `pool_finish_k`:556, `blocks`:576, `launch_embed_finish`:580, `launch_rope_table`:583, `launch_layernorm`:584, `launch_qkv_epilogue`:590, `launch_attention`:594, `launch_bias_residual`:600, `launch_bias_gelu`:603, `launch_bias_copy`:606, `launch_embed_finish_interp`:610, `launch_qkv_plain`:616, `launch_rmsnorm`:619, `launch_bias_gelu_erf`:622, `launch_bias_copy_lines`:625, `launch_patch_rows`:632, `launch_embed_cls`:636, `launch_layernorm_inplace`:639, `launch_rope_axial`:642, `launch_qkv_axial`:643, `launch_bias_scale_residual`:647, `launch_to_bf16`:650, `launch_pool_patch_rows`:654, `launch_pool_embed`:657, `launch_rope_pool`:660, `launch_qkv_normed`:663, `launch_norm_residual`:667, `launch_gelu_gate`:670, `launch_pool_finish`:673

## Per-file verdicts and issues

### spec
- `include/basalt/spec/controller.hpp` + `src/spec/controller.cpp`: CostModel/Controller choose/observe draft length by expected gain; EMA acceptance tracking. Issue: `observe`/`mtp_accept` trust k/position ranges (F-SPEC-1); negative-k draft cost.
- `include/basalt/spec/draft_ctx.hpp`: queued draft tokens with dedupe/padding to alignment. Issues: align=0 modulo-by-zero, negative vocab, duplicate spare rows after truncation (F-SPEC-2).
- `include/basalt/spec/dflash2_block.hpp`: block-drafter layer runner over segments. Issues: S unchecked vs kWindowSegsMax stack arrays, AQ overflow, negative row offsets (F-SPEC-3).
- `include/basalt/spec/suffix_drafter.hpp` + `src/spec/suffix_drafter.cpp`: suffix-index proposals from history/prompt views; proposals verified downstream. Issues: capacity overflow, unbounded history growth, aux-index tie yielding k=0, stale aux index on exception (F-SPEC-6).
- `src/spec/draft_policy.cpp`: acceptance/cost policy accounting. Issues: out-of-range accepted, inf/NaN poisoning of cost model, unchecked t indexing (F-SPEC-5).
- `src/spec/draft_vocab.cpp`: reads draft vocab file, maps ids. Issues: unbounded file read, chunk<=0 division by zero, silent empty result on mismatch (F-SPEC-4).
- `src/spec/fields.cpp`: structured-field proposals; bounded rows/fields. Minor: trusts out pointer/callback id range; UTF-8 split in truncated tail (proposal only).

### ngram
- `src/ngram/ple_reader.cpp`: async PLE row reader (file/RAM, cache, tickets, keepalive). File-extent bounds are careful. Issues: not-open issue() silently zero-fills and completes (F-NGRAM-1); ticket-id wrap collision/UAF shape (F-NGRAM-2); close/duplicate-completion slot duplication and drain spin (F-NGRAM-3); cache sizing overflow/sentinel collision; inf keepalive/delay UB casts; unsynchronized stats() reference.

### audio
- `include/basalt/audio/wav.hpp`: WAV header/PCM16/f32 encoders; NaN/Inf samples sanitized. Issue: f32 encoder heap OOB write past ~1G samples (F-AUDIO-1); invalid headers for zero channels/rate silently emitted.
- `src/audio/mel.cpp`: WAV decode to mono f32, resample, mel filterbank/spectrogram. Issues: resample amplification from declared sample_rate=1, no duration cap (F-AUDIO-2); truncated data chunk silently clamped; float samples unclamped; n_fft/n_mels overflow edges; reflect padding is edge-clamp when pad>=n (diverges from torch).
- `src/audio/kokoro.cpp` + `include/basalt/audio/kokoro.hpp`: phoneme/token + STFT/iSTFT path. Issues: UTF-8 decoder accepts overlong/surrogate/>U+10FFFF forms (overlong vocab char maps to its token); invalid bytes silently skipped; frame-count int truncation.
- `src/audio/qwen3_tts.cpp` + `include/basalt/audio/qwen3_tts.hpp`: RVQ + upsample decode. Issues: no weight-size validation in upsample decode (F-AUDIO-4); >16 codebooks silently zero-filled; negative dims to huge allocations; cur_len/next_len overflow.
- `src/audio/snac/snac.cpp` + `include/basalt/audio/snac.hpp`: SNAC GGUF parse + decode, Orpheus token parse. Metadata/tensor extent checks are generally careful. Issues: load_conv does not validate tensor shape vs in/out/groups (F-AUDIO-3); rates/dilations unvalidated; duplicate keys/tensors last-wins; unaligned/overlapping tensors; NaN survives tanh into PCM; token parser resync can fabricate frames; empty input returns success with empty PCM.

### diffusion
- `include/basalt/diffusion/flux.hpp` + `src/diffusion/flux.cpp`: packed dims, mu/time-shift, rope ids, timestep embedding. Issues: division by vae_scale*patch unchecked; clamp lo>hi UB; NaN sigma/mu schedules (F-DIFF-3).
- `include/basalt/diffusion/scheduler.hpp` + `src/diffusion/scheduler.cpp`: sigma schedule + Philox/Box-Muller noise (correct; u in (0,1)). Issues: shift<=0/NaN non-monotonic sigmas; set_timesteps partial mutation on throw; huge num_steps allocation.
- `include/basalt/diffusion/png.hpp`: PNG chunk/CRC/Adler/base64/RGB encode; CRC/Adler correct. Issues: chunk length truncated to 32 bits (>2GB IDAT corrupt); null payload reads past data.
- `include/basalt/diffusion/zimage.hpp` + `src/diffusion/zimage.cpp`: ZImage pack load + DiT/VAE forward. Issues: load_opt missing tensor = success, no tensor-size checks, head_dim default divides by n_heads before validation (F-DIFF-1); validate() incomplete; forward/sample/VAE shape edges; unchecked kernel-launch errors; DeviceBuf size overflow.
- `src/diffusion/kernels.cu`: DiT/VAE kernels+launchers. Issues: warp size hardcoded 32 (CDNA wave64 divergence); launchers silently no-op on invalid dims/unsupported head_dim leaving stale output (F-DIFF-2); grid limits; groupnorm trailing channels unwritten; NaN attention scores leave output unwritten.

### vision
- Headers (`encoder_region.hpp`, `ffmpeg_abi.hpp`, `mmproj.hpp`, `video.hpp`): region/ABI/parser/reader declarations; ffmpeg_abi is a hand-declared per-release offset table — correctness rests entirely on offsets matching the loaded library major version.
- `src/vision/encoder_region.cpp`: device-region lend/attach. Issues: destructor drop() never returns lender room; open failure leaves lent_ true; cudaFree unchecked.
- `src/vision/ffmpeg_api.cpp`: dlopen FFmpeg, major-version check only, sets global log level quiet, load failure cached for process life. Check DynLib search path for DLL-planting relevance (out of scope file).
- `src/vision/preprocess.cpp`: decode_image (stb), fit_size, bicubic resize, normalize/patchify. Issues: max_pixels checked from stbi_info but not rechecked after stbi_load overwrites w/h (F-VIS-2); input length truncated to INT_MAX; geometry helpers trust caller sizes (patch=0, canvas/merge mismatch OOB).
- `src/vision/mmproj.cpp`: mmproj GGUF parser; bounds/alignment/hparam checks generally careful. Issues: duplicate keys/tensors last-wins; need() checks type+elems not shape; tensor offset alignment unchecked; whole file copied to RAM; error strings embed path/arch unsanitized.
- `src/vision/video.cpp`: FFmpeg video sampling/convert. Issues: send_packet errors ignored incl. EAGAIN, read errors treated as EOF (silent truncation) (F-VIS-3); no wall-clock decode guard (CPU DoS shape); NVDEC cache keyed by gpu only ignores later context; linesize/sws_scale unchecked; parse_encv locale/hex-float/partial mutation.
- `src/vision/encoder_cpu.cpp` + `hy4_weights.hpp` + `gemm_cpu*.cpp` + `mrope_positions.cpp`: CPU ViT + GEMMs. Shape constants hard-checked, tensors size-checked. Issues: thread-creation exceptions; attention O(n^2) with no token cap in encode itself; AVX2 file assumes compile flags (verify CMake); bf16 NaN handling diverges AVX/NEON vs hy4 helper; mrope rows!=nx*ny unchecked.
- `src/vision/encoder_cuda.cu`: CUDA/HIP ViT (plain/hy4/cls/pool towers), staging, arena attach, run paths. Issues: HIP current_context returns fabricated pointer passed toward FFmpeg NVDEC (F-VIS-1); stage state not reset between stage calls; attach/run range edges; gemm_lt descriptor leak on CB failure; probe synchronizes whole device.
- `src/vision/vision_kernels.cu`: encoder kernels+launchers. Issues: warp-32 assumption throughout (CDNA divergence); launchers validate nothing (n<=0 grid, cols/head_dim silently defaulted) (F-VIS-4); NaN attention scores.
- `src/vision/stb_image.h`: vendored stb_image v2.30; JPEG/PNG/BMP/GIF compiled, rest unreachable. STBI_MAX_DIMENSIONS=1<<24 per axis; PNG/JPEG/BMP/GIF allocation guards present (mad3sizes etc.). Issues: PNG CRC never verified, unknown-critical-chunk static buffer race (comment admits not threadsafe), BMP img_y=INT_MIN abs UB, convert_16_to_8 int length relies on loader guards (F-VIS-5). Failure-reason/flip globals are thread-local where supported.

### dense
- `include/basalt/dense/model.hpp`: Geometry/Weights/Options + sizing/API declarations. Issues: conv_channels/value_width int overflow; window_rows trusts sessions.
- `src/dense/internal.hpp`: Model/SessionState/scratch structs, decode_priority, Arena decl, mtp_vocab. Issues: cudaDeviceGetStreamPriorityRange unchecked; Arena::take n*sizeof overflow, rewind unchecked.
- `src/dense/model.cpp`: Arena, Geometry::check, scratch sizing, decode_drafter/decode_planes conversion, make_model, KV-pool sizing, vision attach. Issues: check() misses negative widths/vocab/eps/context (F-DENSE-1); size math wraps to undersized arenas with only last-pointer checks (F-DENSE-2); bd.layers[0] when drafter absent; attach_drafter clears steps on failure (half-converted weights, no retry); destructor destroys streams/owned without sync or device set.
- `src/dense/forward.cpp`: window/chunk/batch forwards, GDN/attention/FFN/MoE, MTP/block drafters, graph capture. Issues: batch_attn drops q/k/v biases (F-DENSE-3); launch_batch std path runs GDN layers as attention; split peer segments drop tree (F-DENSE-4); T/rows/pos ranges trusted (wg[T] index); graph capture bakes pointers/pos/tree; chunk o_bias dropped on gated paths; mtp_step k index unchecked; block_draft_batch S vs gs[64].
- `src/dense/session.cpp`: Session engine (draft/decode/batch/prefill/images/KV save-restore/running state/sampling). Issues: block draft_batch skips kv_back (F-DENSE-5); tree compaction silently drops planes past cap and far/peer KV; settle(pos=0) leaves KV/drafter cells; restore_cells partial apply on failure; shared encoder attach/detach race; sampling params unvalidated.
- `src/dense/stage.cpp`: prompt/layer splits across cards. Issues: prompt-split uses kChunk even when ensure_chunk cut chunk smaller (F-DENSE-6); kv_k8v5/fp4 not handled in cell transfer; stopped read leaves GDN state on stage; attach_split/chain argument validation; dacc base garbage when no main-card tap.

### log/protocol
- `include/basalt/log.hpp`: see header note; F-LOG-1/2.
- `include/basalt/protocol.hpp`: see header note; F-PROTO-1.

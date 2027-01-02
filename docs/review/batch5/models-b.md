# Batch 5d — model families B: line-by-line static review

Static review only; no builds or tests run. Repo read-only. Coverage target: 2327 functions.

## Findings

Findings are appended per family below the inventory (severity/category/quoted code/impact/fix/unverified test), plus a cross-family section and coverage statement at the end.


## mistral5 (543)


### include/basalt/models/mistral5/kernels.hpp (11)

- `tiles` (include/basalt/models/mistral5/kernels.hpp:146) — declaration/inline helper: tiles.
- `history_floats` (include/basalt/models/mistral5/kernels.hpp:147) — declaration/inline helper: history floats.
- `q_cols` (include/basalt/models/mistral5/kernels.hpp:151) — declaration/inline helper: q cols.
- `k_cols` (include/basalt/models/mistral5/kernels.hpp:152) — declaration/inline helper: k cols.
- `v_cols` (include/basalt/models/mistral5/kernels.hpp:153) — declaration/inline helper: v cols.
- `conv_cols` (include/basalt/models/mistral5/kernels.hpp:154) — declaration/inline helper: conv cols.
- `out_cols` (include/basalt/models/mistral5/kernels.hpp:155) — declaration/inline helper: out cols.
- `rec_n` (include/basalt/models/mistral5/kernels.hpp:156) — declaration/inline helper: rec n.
- `kv_row_bytes` (include/basalt/models/mistral5/kernels.hpp:230) — declaration/inline helper: kv row bytes.
- `kv_stride` (include/basalt/models/mistral5/kernels.hpp:245) — declaration/inline helper: kv stride.
- `idx_stride` (include/basalt/models/mistral5/kernels.hpp:246) — declaration/inline helper: idx stride.

### src/models/mistral5/adapter.cpp (21)

- `pretok_mistral5` (src/models/mistral5/adapter.cpp:21) — pretok mistral5.
- `arch` (src/models/mistral5/adapter.cpp:26) — arch.
- `validate` (src/models/mistral5/adapter.cpp:28) — validate.
- `describe` (src/models/mistral5/adapter.cpp:29) — describe.
- `make_model` (src/models/mistral5/adapter.cpp:30) — make model.
- `tokenizer_spec` (src/models/mistral5/adapter.cpp:31) — tokenizer spec.
- `shipped_profiles` (src/models/mistral5/adapter.cpp:35) — shipped profiles.
- `tool_form` (src/models/mistral5/adapter.cpp:40) — tool form.
- `reply_form` (src/models/mistral5/adapter.cpp:49) — reply form.
- `pretokenizer` (src/models/mistral5/adapter.cpp:55) — pretokenizer.
- `pretokenizers` (src/models/mistral5/adapter.cpp:63) — pretokenizers.
- `gpu_modes` (src/models/mistral5/adapter.cpp:69) — gpu modes.
- `max_slots` (src/models/mistral5/adapter.cpp:70) — max slots.
- `pooled_slots` (src/models/mistral5/adapter.cpp:72) — pooled slots.
- `reads_beside` (src/models/mistral5/adapter.cpp:74) — reads beside.
- `kv_formats` (src/models/mistral5/adapter.cpp:76) — kv formats.
- `parse_flag` (src/models/mistral5/adapter.cpp:77) — parse flag.
- `apply_flag` (src/models/mistral5/adapter.cpp:94) — apply flag.
- `finish_flags` (src/models/mistral5/adapter.cpp:99) — finish flags.
- `token_names` (src/models/mistral5/adapter.cpp:106) — token names.
- `make_adapter` (src/models/mistral5/adapter.cpp:111) — make adapter.

### src/models/mistral5/experts.cpp (26)

- `fail` (src/models/mistral5/experts.cpp:105) — fail.
- `run` (src/models/mistral5/experts.cpp:116) — run.
- `serve` (src/models/mistral5/experts.cpp:162) — serve.
- `wake` (src/models/mistral5/experts.cpp:201) — wake.
- `tab_n` (src/models/mistral5/experts.cpp:209) — tab n.
- `place` (src/models/mistral5/experts.cpp:212) — place.
- `ready` (src/models/mistral5/experts.cpp:252) — ready.
- `learn` (src/models/mistral5/experts.cpp:259) — learn.
- `TierExperts` (src/models/mistral5/experts.cpp:288) — Tier Experts.
- `make` (src/models/mistral5/experts.cpp:291) — make.
- `off_card` (src/models/mistral5/experts.cpp:372) — off card.
- `tab` (src/models/mistral5/experts.cpp:373) — tab.
- `choices` (src/models/mistral5/experts.cpp:375) — choices.
- `begin_window` (src/models/mistral5/experts.cpp:377) — begin window.
- `launch_peers` (src/models/mistral5/experts.cpp:388) — launch peers.
- `peer_send` (src/models/mistral5/experts.cpp:396) — peer send.
- `ring` (src/models/mistral5/experts.cpp:401) — ring.
- `peer` (src/models/mistral5/experts.cpp:407) — peer.
- `ring_peer` (src/models/mistral5/experts.cpp:409) — ring peer.
- `merge_peer` (src/models/mistral5/experts.cpp:415) — merge peer.
- `merge` (src/models/mistral5/experts.cpp:420) — merge.
- `issue_copies` (src/models/mistral5/experts.cpp:435) — issue copies.
- `end_window` (src/models/mistral5/experts.cpp:444) — end window.
- `settle_rows` (src/models/mistral5/experts.cpp:462) — settle rows.
- `prompt_begin` (src/models/mistral5/experts.cpp:468) — prompt begin.
- `failed` (src/models/mistral5/experts.cpp:476) — failed.

### src/models/mistral5/kernels/bench_mma_peak.cu (3)

- `mma_w4a8` (src/models/mistral5/kernels/bench_mma_peak.cu:22) — test/parity/bench helper or case: mma w4a8.
- `mma_peak_kernel` (src/models/mistral5/kernels/bench_mma_peak.cu:39) — test/parity/bench helper or case: mma peak kernel.
- `run_mma_peak_bench` (src/models/mistral5/kernels/bench_mma_peak.cu:56) — test/parity/bench helper or case: run mma peak bench.

### src/models/mistral5/kernels/conv_prompt_parity.hpp (1)

- `test_conv_prompt` (src/models/mistral5/kernels/conv_prompt_parity.hpp:9) — test/parity/bench helper or case: test conv prompt.

### src/models/mistral5/kernels/decode_bench.hpp (1)

- `run_decode_grouped_bench` (src/models/mistral5/kernels/decode_bench.hpp:36) — test/parity/bench helper or case: run decode grouped bench.

### src/models/mistral5/kernels/kernel_test.hpp (18)

- `DeviceGuard` (src/models/mistral5/kernels/kernel_test.hpp:21) — test/parity/bench helper or case: Device Guard.
- `ck` (src/models/mistral5/kernels/kernel_test.hpp:30) — test/parity/bench helper or case: ck.
- `fnv1a64` (src/models/mistral5/kernels/kernel_test.hpp:35) — test/parity/bench helper or case: fnv1a64.
- `Rng` (src/models/mistral5/kernels/kernel_test.hpp:47) — test/parity/bench helper or case: Rng.
- `next` (src/models/mistral5/kernels/kernel_test.hpp:48) — test/parity/bench helper or case: next.
- `unit` (src/models/mistral5/kernels/kernel_test.hpp:54) — test/parity/bench helper or case: unit.
- `seeded_uniform` (src/models/mistral5/kernels/kernel_test.hpp:58) — test/parity/bench helper or case: seeded uniform.
- `rnd` (src/models/mistral5/kernels/kernel_test.hpp:65) — test/parity/bench helper or case: rnd.
- `dev` (src/models/mistral5/kernels/kernel_test.hpp:73) — test/parity/bench helper or case: dev.
- `zeros` (src/models/mistral5/kernels/kernel_test.hpp:80) — test/parity/bench helper or case: zeros.
- `host` (src/models/mistral5/kernels/kernel_test.hpp:87) — test/parity/bench helper or case: host.
- `rel_err` (src/models/mistral5/kernels/kernel_test.hpp:95) — test/parity/bench helper or case: rel err.
- `bf16_round` (src/models/mistral5/kernels/kernel_test.hpp:101) — test/parity/bench helper or case: bf16 round.
- `report_error` (src/models/mistral5/kernels/kernel_test.hpp:109) — test/parity/bench helper or case: report error.
- `sig` (src/models/mistral5/kernels/kernel_test.hpp:119) — test/parity/bench helper or case: sig.
- `e4m3` (src/models/mistral5/kernels/kernel_test.hpp:121) — test/parity/bench helper or case: e4m3.
- `bf16` (src/models/mistral5/kernels/kernel_test.hpp:126) — test/parity/bench helper or case: bf16.
- `time_us` (src/models/mistral5/kernels/kernel_test.hpp:133) — test/parity/bench helper or case: time us.

### src/models/mistral5/kernels/kernels_parity.cpp (10)

- `expect` (src/models/mistral5/kernels/kernels_parity.cpp:40) — test/parity/bench helper or case: expect.
- `test_residual` (src/models/mistral5/kernels/kernels_parity.cpp:48) — test/parity/bench helper or case: test residual.
- `test_gdp_commit` (src/models/mistral5/kernels/kernels_parity.cpp:200) — test/parity/bench helper or case: test gdp commit.
- `test_gdp` (src/models/mistral5/kernels/kernels_parity.cpp:243) — test/parity/bench helper or case: test gdp.
- `kv_host` (src/models/mistral5/kernels/kernels_parity.cpp:467) — test/parity/bench helper or case: kv host.
- `test_sdsa` (src/models/mistral5/kernels/kernels_parity.cpp:474) — test/parity/bench helper or case: test sdsa.
- `test_topk_split` (src/models/mistral5/kernels/kernels_parity.cpp:718) — test/parity/bench helper or case: test topk split.
- `test_vision` (src/models/mistral5/kernels/kernels_parity.cpp:756) — test/parity/bench helper or case: test vision.
- `test_head_screen` (src/models/mistral5/kernels/kernels_parity.cpp:833) — test/parity/bench helper or case: test head screen.
- `main` (src/models/mistral5/kernels/kernels_parity.cpp:931) — test/parity/bench driver: runs this file's checks and reports failures.

### src/models/mistral5/kernels/latent_parity.hpp (1)

- `test_latent_combine` (src/models/mistral5/kernels/latent_parity.hpp:9) — test/parity/bench helper or case: test latent combine.

### src/models/mistral5/kernels/moe_ring.cu (5)

- `check` (src/models/mistral5/kernels/moe_ring.cu:20) — kernel-side helper/launcher: check.
- `moe_ring_kernel` (src/models/mistral5/kernels/moe_ring.cu:28) — device kernel: moe ring kernel.
- `moe_merge_kernel` (src/models/mistral5/kernels/moe_ring.cu:81) — device kernel: moe merge kernel.
- `moe_ring` (src/models/mistral5/kernels/moe_ring.cu:125) — kernel-side helper/launcher: moe ring.
- `moe_merge` (src/models/mistral5/kernels/moe_ring.cu:135) — kernel-side helper/launcher: moe merge.

### src/models/mistral5/kernels/moe_ring_parity.hpp (1)

- `test_moe_ring` (src/models/mistral5/kernels/moe_ring_parity.hpp:11) — test/parity/bench helper or case: test moe ring.

### src/models/mistral5/kernels/ops.cu (62)

- `check` (src/models/mistral5/kernels/ops.cu:29) — kernel-side helper/launcher: check.
- `warp_sum` (src/models/mistral5/kernels/ops.cu:34) — kernel-side helper/launcher: warp sum.
- `block_sum` (src/models/mistral5/kernels/ops.cu:41) — kernel-side helper/launcher: block sum.
- `softplusf` (src/models/mistral5/kernels/ops.cu:58) — kernel-side helper/launcher: softplusf.
- `embed_streams_kernel` (src/models/mistral5/kernels/ops.cu:62) — device kernel: embed streams kernel.
- `replicate_kernel` (src/models/mistral5/kernels/ops.cu:86) — device kernel: replicate kernel.
- `relu2_kernel` (src/models/mistral5/kernels/ops.cu:96) — device kernel: relu2 kernel.
- `add_kernel` (src/models/mistral5/kernels/ops.cu:104) — device kernel: add kernel.
- `bf16_lo_kernel` (src/models/mistral5/kernels/ops.cu:110) — device kernel: bf16 lo kernel.
- `latent_combine_kernel` (src/models/mistral5/kernels/ops.cu:119) — device kernel: latent combine kernel.
- `mtp_concat_kernel` (src/models/mistral5/kernels/ops.cu:156) — device kernel: mtp concat kernel.
- `gdp_conv_kernel` (src/models/mistral5/kernels/ops.cu:178) — device kernel: gdp conv kernel.
- `gdp_conv_commit_kernel` (src/models/mistral5/kernels/ops.cu:196) — device kernel: gdp conv commit kernel.
- `gdp_prep_kernel` (src/models/mistral5/kernels/ops.cu:215) — device kernel: gdp prep kernel.
- `conv_taps` (src/models/mistral5/kernels/ops.cu:250) — kernel-side helper/launcher: conv taps.
- `conv_prep_row` (src/models/mistral5/kernels/ops.cu:256) — kernel-side helper/launcher: conv prep row.
- `gdp_conv_prep_kernel` (src/models/mistral5/kernels/ops.cu:298) — device kernel: gdp conv prep kernel.
- `gdp_history_kernel` (src/models/mistral5/kernels/ops.cu:315) — device kernel: gdp history kernel.
- `gdp_conv_prep_rows_kernel` (src/models/mistral5/kernels/ops.cu:332) — device kernel: gdp conv prep rows kernel.
- `gdp_conv_prep_segs_kernel` (src/models/mistral5/kernels/ops.cu:389) — device kernel: gdp conv prep segs kernel.
- `scan_load` (src/models/mistral5/kernels/ops.cu:415) — kernel-side helper/launcher: scan load.
- `scan_rows` (src/models/mistral5/kernels/ops.cu:434) — kernel-side helper/launcher: scan rows.
- `gdp_scan_kernel` (src/models/mistral5/kernels/ops.cu:476) — device kernel: gdp scan kernel.
- `gdp_commit_kernel` (src/models/mistral5/kernels/ops.cu:486) — device kernel: gdp commit kernel.
- `gdp_scan_segs_kernel` (src/models/mistral5/kernels/ops.cu:497) — device kernel: gdp scan segs kernel.
- `warp_sum_multi` (src/models/mistral5/kernels/ops.cu:510) — kernel-side helper/launcher: warp sum multi.
- `constexpr_pow2` (src/models/mistral5/kernels/ops.cu:538) — kernel-side helper/launcher: constexpr pow2.
- `gdp_gram_kernel` (src/models/mistral5/kernels/ops.cu:541) — device kernel: gdp gram kernel.
- `mbar_init` (src/models/mistral5/kernels/ops.cu:599) — kernel-side helper/launcher: mbar init.
- `mbar_expect` (src/models/mistral5/kernels/ops.cu:600) — kernel-side helper/launcher: mbar expect.
- `mbar_arrive` (src/models/mistral5/kernels/ops.cu:601) — kernel-side helper/launcher: mbar arrive.
- `mbar_wait` (src/models/mistral5/kernels/ops.cu:602) — kernel-side helper/launcher: mbar wait.
- `bulk_copy` (src/models/mistral5/kernels/ops.cu:603) — kernel-side helper/launcher: bulk copy.
- `su32` (src/models/mistral5/kernels/ops.cu:610) — kernel-side helper/launcher: su32.
- `mbar_init` (src/models/mistral5/kernels/ops.cu:611) — kernel-side helper/launcher: mbar init.
- `mbar_expect` (src/models/mistral5/kernels/ops.cu:614) — kernel-side helper/launcher: mbar expect.
- `mbar_arrive` (src/models/mistral5/kernels/ops.cu:617) — kernel-side helper/launcher: mbar arrive.
- `mbar_wait` (src/models/mistral5/kernels/ops.cu:620) — kernel-side helper/launcher: mbar wait.
- `bulk_copy` (src/models/mistral5/kernels/ops.cu:628) — kernel-side helper/launcher: bulk copy.
- `gdp_scan_prompt_kernel` (src/models/mistral5/kernels/ops.cu:635) — device kernel: gdp scan prompt kernel.
- `gdp_gate_norm_kernel` (src/models/mistral5/kernels/ops.cu:748) — device kernel: gdp gate norm kernel.
- `elems_grid` (src/models/mistral5/kernels/ops.cu:778) — kernel-side helper/launcher: elems grid.
- `embed_streams` (src/models/mistral5/kernels/ops.cu:782) — kernel-side helper/launcher: embed streams.
- `embed_rows` (src/models/mistral5/kernels/ops.cu:788) — kernel-side helper/launcher: embed rows.
- `replicate_streams` (src/models/mistral5/kernels/ops.cu:794) — kernel-side helper/launcher: replicate streams.
- `relu2` (src/models/mistral5/kernels/ops.cu:800) — kernel-side helper/launcher: relu2.
- `latent_combine` (src/models/mistral5/kernels/ops.cu:806) — kernel-side helper/launcher: latent combine.
- `bf16_lo` (src/models/mistral5/kernels/ops.cu:815) — kernel-side helper/launcher: bf16 lo.
- `add` (src/models/mistral5/kernels/ops.cu:821) — kernel-side helper/launcher: add.
- `mtp_concat` (src/models/mistral5/kernels/ops.cu:827) — kernel-side helper/launcher: mtp concat.
- `gdp_conv` (src/models/mistral5/kernels/ops.cu:834) — kernel-side helper/launcher: gdp conv.
- `gdp_conv_commit` (src/models/mistral5/kernels/ops.cu:844) — kernel-side helper/launcher: gdp conv commit.
- `gdp_conv_prep` (src/models/mistral5/kernels/ops.cu:853) — kernel-side helper/launcher: gdp conv prep.
- `gdp_conv_prompt` (src/models/mistral5/kernels/ops.cu:865) — kernel-side helper/launcher: gdp conv prompt.
- `gdp_conv_prep_segs` (src/models/mistral5/kernels/ops.cu:891) — kernel-side helper/launcher: gdp conv prep segs.
- `gdp_scan_segs` (src/models/mistral5/kernels/ops.cu:903) — kernel-side helper/launcher: gdp scan segs.
- `gdp_prep` (src/models/mistral5/kernels/ops.cu:918) — kernel-side helper/launcher: gdp prep.
- `gdp_scan` (src/models/mistral5/kernels/ops.cu:926) — kernel-side helper/launcher: gdp scan.
- `gdp_commit` (src/models/mistral5/kernels/ops.cu:954) — kernel-side helper/launcher: gdp commit.
- `gdp_gram` (src/models/mistral5/kernels/ops.cu:970) — kernel-side helper/launcher: gdp gram.
- `gdp_scan_prompt` (src/models/mistral5/kernels/ops.cu:984) — kernel-side helper/launcher: gdp scan prompt.
- `gdp_gate_norm` (src/models/mistral5/kernels/ops.cu:1003) — kernel-side helper/launcher: gdp gate norm.

### src/models/mistral5/kernels/peer.cu (9)

- `check` (src/models/mistral5/kernels/peer.cu:17) — kernel-side helper/launcher: check.
- `peer_send_kernel` (src/models/mistral5/kernels/peer.cu:23) — device kernel: peer send kernel.
- `peer_wait_kernel` (src/models/mistral5/kernels/peer.cu:42) — device kernel: peer wait kernel.
- `peer_take_kernel` (src/models/mistral5/kernels/peer.cu:58) — device kernel: peer take kernel.
- `peer_done_kernel` (src/models/mistral5/kernels/peer.cu:66) — device kernel: peer done kernel.
- `peer_send` (src/models/mistral5/kernels/peer.cu:74) — kernel-side helper/launcher: peer send.
- `peer_wait` (src/models/mistral5/kernels/peer.cu:83) — kernel-side helper/launcher: peer wait.
- `peer_take` (src/models/mistral5/kernels/peer.cu:90) — kernel-side helper/launcher: peer take.
- `peer_return` (src/models/mistral5/kernels/peer.cu:95) — kernel-side helper/launcher: peer return.

### src/models/mistral5/kernels/peer_exchange_parity.cpp (7)

- `expect` (src/models/mistral5/kernels/peer_exchange_parity.cpp:19) — test/parity/bench helper or case: expect.
- `rnd` (src/models/mistral5/kernels/peer_exchange_parity.cpp:26) — test/parity/bench helper or case: rnd.
- `dev` (src/models/mistral5/kernels/peer_exchange_parity.cpp:34) — test/parity/bench helper or case: dev.
- `zeros` (src/models/mistral5/kernels/peer_exchange_parity.cpp:41) — test/parity/bench helper or case: zeros.
- `host` (src/models/mistral5/kernels/peer_exchange_parity.cpp:48) — test/parity/bench helper or case: host.
- `test_peer_exchange` (src/models/mistral5/kernels/peer_exchange_parity.cpp:58) — test/parity/bench helper or case: test peer exchange.
- `main` (src/models/mistral5/kernels/peer_exchange_parity.cpp:188) — test/parity/bench driver: runs this file's checks and reports failures.

### src/models/mistral5/kernels/peer_flags.cuh (4)

- `timer_ns` (src/models/mistral5/kernels/peer_flags.cuh:14) — kernel-side helper/launcher: timer ns.
- `load_flag` (src/models/mistral5/kernels/peer_flags.cuh:24) — kernel-side helper/launcher: load flag.
- `store_flag` (src/models/mistral5/kernels/peer_flags.cuh:28) — kernel-side helper/launcher: store flag.
- `wait_flag` (src/models/mistral5/kernels/peer_flags.cuh:34) — kernel-side helper/launcher: wait flag.

### src/models/mistral5/kernels/prompt_prefill_bench.hpp (1)

- `run_prompt_prefill_bench` (src/models/mistral5/kernels/prompt_prefill_bench.hpp:42) — test/parity/bench helper or case: run prompt prefill bench.

### src/models/mistral5/kernels/q8_1_put.cuh (1)

- `q8_1_put` (src/models/mistral5/kernels/q8_1_put.cuh:20) — kernel-side helper/launcher: q8 1 put.

### src/models/mistral5/kernels/scan_parity.hpp (1)

- `test_scan_bits` (src/models/mistral5/kernels/scan_parity.hpp:9) — test/parity/bench helper or case: test scan bits.

### src/models/mistral5/kernels/sdsa.cu (41)

- `check` (src/models/mistral5/kernels/sdsa.cu:25) — kernel-side helper/launcher: check.
- `warp_max` (src/models/mistral5/kernels/sdsa.cu:30) — kernel-side helper/launcher: warp max.
- `warp_sum` (src/models/mistral5/kernels/sdsa.cu:35) — kernel-side helper/launcher: warp sum.
- `pow2_scale` (src/models/mistral5/kernels/sdsa.cu:41) — kernel-side helper/launcher: pow2 scale.
- `to_e4m3` (src/models/mistral5/kernels/sdsa.cu:48) — kernel-side helper/launcher: to e4m3.
- `from_e4m3` (src/models/mistral5/kernels/sdsa.cu:51) — kernel-side helper/launcher: from e4m3.
- `fp8_group` (src/models/mistral5/kernels/sdsa.cu:57) — kernel-side helper/launcher: fp8 group.
- `int8_group` (src/models/mistral5/kernels/sdsa.cu:68) — kernel-side helper/launcher: int8 group.
- `kv_store_stage` (src/models/mistral5/kernels/sdsa.cu:80) — kernel-side helper/launcher: kv store stage.
- `kv_store_kernel` (src/models/mistral5/kernels/sdsa.cu:102) — device kernel: kv store kernel.
- `idx_prepare_stage` (src/models/mistral5/kernels/sdsa.cu:109) — kernel-side helper/launcher: idx prepare stage.
- `idx_prepare_kernel` (src/models/mistral5/kernels/sdsa.cu:151) — device kernel: idx prepare kernel.
- `mma_e4m3` (src/models/mistral5/kernels/sdsa.cu:159) — kernel-side helper/launcher: mma e4m3.
- `key_tile_load` (src/models/mistral5/kernels/sdsa.cu:185) — kernel-side helper/launcher: key tile load.
- `key_tile_store` (src/models/mistral5/kernels/sdsa.cu:198) — kernel-side helper/launcher: key tile store.
- `idx_scores_wide_stage` (src/models/mistral5/kernels/sdsa.cu:211) — kernel-side helper/launcher: idx scores wide stage.
- `idx_scores_kernel` (src/models/mistral5/kernels/sdsa.cu:280) — device kernel: idx scores kernel.
- `idx_scores_decode_stage` (src/models/mistral5/kernels/sdsa.cu:291) — kernel-side helper/launcher: idx scores decode stage.
- `idx_scores_decode_kernel` (src/models/mistral5/kernels/sdsa.cu:362) — device kernel: idx scores decode kernel.
- `idx_topk_reg8k_kernel` (src/models/mistral5/kernels/sdsa.cu:371) — device kernel: idx topk reg8k kernel.
- `idx_topk_kernel` (src/models/mistral5/kernels/sdsa.cu:384) — device kernel: idx topk kernel.
- `idx_topk_chunk_kernel` (src/models/mistral5/kernels/sdsa.cu:397) — device kernel: idx topk chunk kernel.
- `idx_topk_merge_kernel` (src/models/mistral5/kernels/sdsa.cu:427) — device kernel: idx topk merge kernel.
- `idx_topk_group_kernel` (src/models/mistral5/kernels/sdsa.cu:450) — device kernel: idx topk group kernel.
- `idx_topk_merge_groups_kernel` (src/models/mistral5/kernels/sdsa.cu:476) — device kernel: idx topk merge groups kernel.
- `attend_kernel` (src/models/mistral5/kernels/sdsa.cu:492) — device kernel: attend kernel.
- `attend_rows_kernel` (src/models/mistral5/kernels/sdsa.cu:505) — device kernel: attend rows kernel.
- `merge_kernel` (src/models/mistral5/kernels/sdsa.cu:515) — device kernel: merge kernel.
- `attn_chunks` (src/models/mistral5/kernels/sdsa.cu:524) — kernel-side helper/launcher: attn chunks.
- `multiprocessors` (src/models/mistral5/kernels/sdsa.cu:529) — kernel-side helper/launcher: multiprocessors.
- `top_chunks` (src/models/mistral5/kernels/sdsa.cu:567) — kernel-side helper/launcher: top chunks.
- `launch_sdsa_attend` (src/models/mistral5/kernels/sdsa.cu:575) — kernel-side helper/launcher: launch sdsa attend.
- `kv_store` (src/models/mistral5/kernels/sdsa.cu:615) — kernel-side helper/launcher: kv store.
- `idx_prepare` (src/models/mistral5/kernels/sdsa.cu:622) — kernel-side helper/launcher: idx prepare.
- `idx_scores` (src/models/mistral5/kernels/sdsa.cu:632) — kernel-side helper/launcher: idx scores.
- `idx_topk_scratch_bytes` (src/models/mistral5/kernels/sdsa.cu:652) — kernel-side helper/launcher: idx topk scratch bytes.
- `idx_topk` (src/models/mistral5/kernels/sdsa.cu:664) — kernel-side helper/launcher: idx topk.
- `attn_scratch_bytes` (src/models/mistral5/kernels/sdsa.cu:704) — kernel-side helper/launcher: attn scratch bytes.
- `sdsa_attend_rows` (src/models/mistral5/kernels/sdsa.cu:711) — kernel-side helper/launcher: sdsa attend rows.
- `sdsa_attend` (src/models/mistral5/kernels/sdsa.cu:735) — kernel-side helper/launcher: sdsa attend.
- `sdsa_attend_q8_1` (src/models/mistral5/kernels/sdsa.cu:742) — kernel-side helper/launcher: sdsa attend q8 1.

### src/models/mistral5/kernels/sdsa_attend.cuh (19)

- `pack_bf16` (src/models/mistral5/kernels/sdsa_attend.cuh:33) — kernel-side helper/launcher: pack bf16.
- `ldsm_x2` (src/models/mistral5/kernels/sdsa_attend.cuh:38) — kernel-side helper/launcher: ldsm x2.
- `ldsm_x2_t` (src/models/mistral5/kernels/sdsa_attend.cuh:41) — kernel-side helper/launcher: ldsm x2 t.
- `ldsm_x4` (src/models/mistral5/kernels/sdsa_attend.cuh:44) — kernel-side helper/launcher: ldsm x4.
- `mma_bf16` (src/models/mistral5/kernels/sdsa_attend.cuh:47) — kernel-side helper/launcher: mma bf16.
- `smem_u32` (src/models/mistral5/kernels/sdsa_attend.cuh:51) — kernel-side helper/launcher: smem u32.
- `ldsm_x2` (src/models/mistral5/kernels/sdsa_attend.cuh:52) — kernel-side helper/launcher: ldsm x2.
- `ldsm_x2_t` (src/models/mistral5/kernels/sdsa_attend.cuh:55) — kernel-side helper/launcher: ldsm x2 t.
- `ldsm_x4` (src/models/mistral5/kernels/sdsa_attend.cuh:58) — kernel-side helper/launcher: ldsm x4.
- `mma_bf16` (src/models/mistral5/kernels/sdsa_attend.cuh:63) — kernel-side helper/launcher: mma bf16.
- `e4m3x4_to_bf16x4` (src/models/mistral5/kernels/sdsa_attend.cuh:70) — kernel-side helper/launcher: e4m3x4 to bf16x4.
- `int8x4_to_bf16x4` (src/models/mistral5/kernels/sdsa_attend.cuh:78) — kernel-side helper/launcher: int8x4 to bf16x4.
- `unpack16_to_smem` (src/models/mistral5/kernels/sdsa_attend.cuh:88) — kernel-side helper/launcher: unpack16 to smem.
- `load_u4_checked` (src/models/mistral5/kernels/sdsa_attend.cuh:119) — kernel-side helper/launcher: load u4 checked.
- `load_f4_checked` (src/models/mistral5/kernels/sdsa_attend.cuh:125) — kernel-side helper/launcher: load f4 checked.
- `load_raw_part` (src/models/mistral5/kernels/sdsa_attend.cuh:131) — kernel-side helper/launcher: load raw part.
- `store_raw_tile` (src/models/mistral5/kernels/sdsa_attend.cuh:155) — kernel-side helper/launcher: store raw tile.
- `attend_tiles_stage` (src/models/mistral5/kernels/sdsa_attend.cuh:171) — kernel-side helper/launcher: attend tiles stage.
- `merge_stage` (src/models/mistral5/kernels/sdsa_attend.cuh:351) — kernel-side helper/launcher: merge stage.

### src/models/mistral5/kernels/sdsa_parity.cpp (19)

- `expect` (src/models/mistral5/kernels/sdsa_parity.cpp:25) — test/parity/bench helper or case: expect.
- `ck` (src/models/mistral5/kernels/sdsa_parity.cpp:32) — test/parity/bench helper or case: ck.
- `rnd` (src/models/mistral5/kernels/sdsa_parity.cpp:39) — test/parity/bench helper or case: rnd.
- `dev` (src/models/mistral5/kernels/sdsa_parity.cpp:47) — test/parity/bench helper or case: dev.
- `zeros` (src/models/mistral5/kernels/sdsa_parity.cpp:55) — test/parity/bench helper or case: zeros.
- `host` (src/models/mistral5/kernels/sdsa_parity.cpp:64) — test/parity/bench helper or case: host.
- `host_order_key` (src/models/mistral5/kernels/sdsa_parity.cpp:71) — test/parity/bench helper or case: host order key.
- `host_e4m3` (src/models/mistral5/kernels/sdsa_parity.cpp:77) — test/parity/bench helper or case: host e4m3.
- `host_bf16` (src/models/mistral5/kernels/sdsa_parity.cpp:83) — test/parity/bench helper or case: host bf16.
- `cpu_topk_ref` (src/models/mistral5/kernels/sdsa_parity.cpp:90) — test/parity/bench helper or case: cpu topk ref.
- `test_idx_scores_parity` (src/models/mistral5/kernels/sdsa_parity.cpp:103) — test/parity/bench helper or case: test idx scores parity.
- `fnv64` (src/models/mistral5/kernels/sdsa_parity.cpp:196) — test/parity/bench helper or case: fnv64.
- `test_idx_scores_depth` (src/models/mistral5/kernels/sdsa_parity.cpp:209) — test/parity/bench helper or case: test idx scores depth.
- `test_idx_topk_parity` (src/models/mistral5/kernels/sdsa_parity.cpp:335) — test/parity/bench helper or case: test idx topk parity.
- `test_idx_topk_mixed_depth` (src/models/mistral5/kernels/sdsa_parity.cpp:433) — test/parity/bench helper or case: test idx topk mixed depth.
- `bench_idx_topk_depth` (src/models/mistral5/kernels/sdsa_parity.cpp:464) — test/parity/bench helper or case: bench idx topk depth.
- `test_attend_and_q8_parity` (src/models/mistral5/kernels/sdsa_parity.cpp:498) — test/parity/bench helper or case: test attend and q8 parity.
- `run_microbenches` (src/models/mistral5/kernels/sdsa_parity.cpp:702) — test/parity/bench helper or case: run microbenches.
- `main` (src/models/mistral5/kernels/sdsa_parity.cpp:773) — test/parity/bench driver: runs this file's checks and reports failures.

### src/models/mistral5/kernels/sdsa_topk.cuh (9)

- `order_key` (src/models/mistral5/kernels/sdsa_topk.cuh:19) — kernel-side helper/launcher: order key.
- `hist_add_warp` (src/models/mistral5/kernels/sdsa_topk.cuh:33) — kernel-side helper/launcher: hist add warp.
- `find_thr_bin_2048` (src/models/mistral5/kernels/sdsa_topk.cuh:40) — kernel-side helper/launcher: find thr bin 2048.
- `find_thr_bin_1024` (src/models/mistral5/kernels/sdsa_topk.cuh:77) — kernel-side helper/launcher: find thr bin 1024.
- `block_excl_scan` (src/models/mistral5/kernels/sdsa_topk.cuh:107) — kernel-side helper/launcher: block excl scan.
- `emit_4x_ordered` (src/models/mistral5/kernels/sdsa_topk.cuh:131) — kernel-side helper/launcher: emit 4x ordered.
- `top_select_f32_reg8k_stage` (src/models/mistral5/kernels/sdsa_topk.cuh:174) — kernel-side helper/launcher: top select f32 reg8k stage.
- `top_select_f32_stage` (src/models/mistral5/kernels/sdsa_topk.cuh:280) — kernel-side helper/launcher: top select f32 stage.
- `top_select_cand_stage` (src/models/mistral5/kernels/sdsa_topk.cuh:365) — kernel-side helper/launcher: top select cand stage.

### src/models/mistral5/kernels/streams.cu (7)

- `sigmoidf` (src/models/mistral5/kernels/streams.cu:29) — kernel-side helper/launcher: sigmoidf.
- `step` (src/models/mistral5/kernels/streams.cu:41) — kernel-side helper/launcher: step.
- `__cluster_dims__` (src/models/mistral5/kernels/streams.cu:141) — kernel-side helper/launcher: cluster dims.
- `step_rows_kernel` (src/models/mistral5/kernels/streams.cu:149) — device kernel: step rows kernel.
- `relu2_q8_1_kernel` (src/models/mistral5/kernels/streams.cu:237) — device kernel: relu2 q8 1 kernel.
- `relu2_q8_1` (src/models/mistral5/kernels/streams.cu:249) — kernel-side helper/launcher: relu2 q8 1.
- `stream_step` (src/models/mistral5/kernels/streams.cu:258) — kernel-side helper/launcher: stream step.

### src/models/mistral5/kernels/vision.cu (18)

- `check` (src/models/mistral5/kernels/vision.cu:17) — kernel-side helper/launcher: check.
- `to_bf16` (src/models/mistral5/kernels/vision.cu:22) — kernel-side helper/launcher: to bf16.
- `block_sum` (src/models/mistral5/kernels/vision.cu:28) — kernel-side helper/launcher: block sum.
- `block_max` (src/models/mistral5/kernels/vision.cu:40) — kernel-side helper/launcher: block max.
- `patches_kernel` (src/models/mistral5/kernels/vision.cu:52) — device kernel: patches kernel.
- `rms_bf16_kernel` (src/models/mistral5/kernels/vision.cu:61) — device kernel: rms bf16 kernel.
- `qkv_rope_kernel` (src/models/mistral5/kernels/vision.cu:71) — device kernel: qkv rope kernel.
- `softmax_kernel` (src/models/mistral5/kernels/vision.cu:96) — device kernel: softmax kernel.
- `swiglu_kernel` (src/models/mistral5/kernels/vision.cu:108) — device kernel: swiglu kernel.
- `unfold2_kernel` (src/models/mistral5/kernels/vision.cu:116) — device kernel: unfold2 kernel.
- `gelu_kernel` (src/models/mistral5/kernels/vision.cu:124) — device kernel: gelu kernel.
- `v_patches` (src/models/mistral5/kernels/vision.cu:134) — kernel-side helper/launcher: v patches.
- `v_rms_bf16` (src/models/mistral5/kernels/vision.cu:139) — kernel-side helper/launcher: v rms bf16.
- `v_qkv_rope` (src/models/mistral5/kernels/vision.cu:144) — kernel-side helper/launcher: v qkv rope.
- `v_softmax_bf16` (src/models/mistral5/kernels/vision.cu:150) — kernel-side helper/launcher: v softmax bf16.
- `v_swiglu` (src/models/mistral5/kernels/vision.cu:155) — kernel-side helper/launcher: v swiglu.
- `v_unfold2` (src/models/mistral5/kernels/vision.cu:160) — kernel-side helper/launcher: v unfold2.
- `v_gelu_bf16` (src/models/mistral5/kernels/vision.cu:165) — kernel-side helper/launcher: v gelu bf16.

### src/models/mistral5/meta.hpp (3)

- `key_u` (src/models/mistral5/meta.hpp:14) — declaration/inline helper: key u.
- `validate_meta` (src/models/mistral5/meta.hpp:19) — declaration/inline helper: validate meta.
- `describe_meta` (src/models/mistral5/meta.hpp:30) — declaration/inline helper: describe meta.

### src/models/mistral5/model.cpp (17)

- `mx8_bytes` (src/models/mistral5/model.cpp:61) — mx8 bytes.
- `peer` (src/models/mistral5/model.cpp:84) — peer.
- `experts_off` (src/models/mistral5/model.cpp:86) — experts off.
- `draft_vocab_file` (src/models/mistral5/model.cpp:88) — draft vocab file.
- `draft_vocab` (src/models/mistral5/model.cpp:96) — draft vocab.
- `draft_ctx` (src/models/mistral5/model.cpp:138) — draft ctx.
- `device_buf` (src/models/mistral5/model.cpp:157) — device buf.
- `small` (src/models/mistral5/model.cpp:167) — small.
- `mx8` (src/models/mistral5/model.cpp:188) — mx8.
- `bf16` (src/models/mistral5/model.cpp:212) — bf16.
- `ports` (src/models/mistral5/model.cpp:236) — ports.
- `sdsa` (src/models/mistral5/model.cpp:242) — sdsa.
- `moe` (src/models/mistral5/model.cpp:255) — moe.
- `plan` (src/models/mistral5/model.cpp:269) — plan.
- `open_tier` (src/models/mistral5/model.cpp:441) — open tier.
- `attach` (src/models/mistral5/model.cpp:515) — attach.
- `prompt_room` (src/models/mistral5/model.cpp:563) — prompt room.

### src/models/mistral5/model.hpp (35)

- `desc` (src/models/mistral5/model.hpp:92) — declaration/inline helper: desc.
- `context` (src/models/mistral5/model.hpp:93) — declaration/inline helper: context.
- `pack` (src/models/mistral5/model.hpp:96) — declaration/inline helper: pack.
- `geo` (src/models/mistral5/model.hpp:97) — declaration/inline helper: geo.
- `blocks` (src/models/mistral5/model.hpp:98) — declaration/inline helper: blocks.
- `mtp` (src/models/mistral5/model.hpp:99) — declaration/inline helper: mtp.
- `embedding` (src/models/mistral5/model.hpp:100) — declaration/inline helper: embedding.
- `embedding_host` (src/models/mistral5/model.hpp:101) — declaration/inline helper: embedding host.
- `head` (src/models/mistral5/model.hpp:102) — declaration/inline helper: head.
- `draft_head` (src/models/mistral5/model.hpp:105) — declaration/inline helper: draft head.
- `draft_map` (src/models/mistral5/model.hpp:106) — declaration/inline helper: draft map.
- `head_screen` (src/models/mistral5/model.hpp:107) — declaration/inline helper: head screen.
- `readout` (src/models/mistral5/model.hpp:113) — declaration/inline helper: readout.
- `output_norm` (src/models/mistral5/model.hpp:114) — declaration/inline helper: output norm.
- `kv_fmt` (src/models/mistral5/model.hpp:115) — declaration/inline helper: kv fmt.
- `device` (src/models/mistral5/model.hpp:116) — declaration/inline helper: device.
- `flags` (src/models/mistral5/model.hpp:117) — declaration/inline helper: flags.
- `drafts` (src/models/mistral5/model.hpp:118) — declaration/inline helper: drafts.
- `tier` (src/models/mistral5/model.hpp:119) — declaration/inline helper: tier.
- `experts` (src/models/mistral5/model.hpp:120) — declaration/inline helper: experts.
- `stage_experts` (src/models/mistral5/model.hpp:122) — declaration/inline helper: stage experts.
- `stage_slot` (src/models/mistral5/model.hpp:123) — declaration/inline helper: stage slot.
- `weight_bytes` (src/models/mistral5/model.hpp:125) — declaration/inline helper: weight bytes.
- `encoder` (src/models/mistral5/model.hpp:126) — declaration/inline helper: encoder.
- `slots` (src/models/mistral5/model.hpp:128) — declaration/inline helper: slots.
- `batch_rows` (src/models/mistral5/model.hpp:131) — declaration/inline helper: batch rows.
- `window_rows` (src/models/mistral5/model.hpp:133) — declaration/inline helper: window rows.
- `stream` (src/models/mistral5/model.hpp:136) — declaration/inline helper: stream.
- `side` (src/models/mistral5/model.hpp:138) — declaration/inline helper: side.
- `fork_ev` (src/models/mistral5/model.hpp:139) — declaration/inline helper: fork ev.
- `join_ev` (src/models/mistral5/model.hpp:140) — declaration/inline helper: join ev.
- `prompt` (src/models/mistral5/model.hpp:141) — declaration/inline helper: prompt.
- `batch` (src/models/mistral5/model.hpp:142) — declaration/inline helper: batch.
- `kv_pool` (src/models/mistral5/model.hpp:145) — declaration/inline helper: kv pool.
- `reserve_mib` (src/models/mistral5/model.hpp:146) — declaration/inline helper: reserve mib.

### src/models/mistral5/pack.cpp (2)

- `parse_pattern` (src/models/mistral5/pack.cpp:18) — parse pattern.
- `open_pack` (src/models/mistral5/pack.cpp:42) — open pack.

### src/models/mistral5/pack.hpp (3)

- `sdsa_layers` (src/models/mistral5/pack.hpp:51) — declaration/inline helper: sdsa layers.
- `gdp_layers` (src/models/mistral5/pack.hpp:56) — declaration/inline helper: gdp layers.
- `find` (src/models/mistral5/pack.hpp:83) — declaration/inline helper: find.

### src/models/mistral5/peer_direct.cpp (19)

- `take` (src/models/mistral5/peer_direct.cpp:104) — take.
- `link` (src/models/mistral5/peer_direct.cpp:117) — link.
- `side_of` (src/models/mistral5/peer_direct.cpp:132) — side of.
- `chain_of` (src/models/mistral5/peer_direct.cpp:138) — chain of.
- `enqueue` (src/models/mistral5/peer_direct.cpp:151) — enqueue.
- `warm` (src/models/mistral5/peer_direct.cpp:180) — warm.
- `build` (src/models/mistral5/peer_direct.cpp:190) — build.
- `launch` (src/models/mistral5/peer_direct.cpp:222) — launch.
- `run` (src/models/mistral5/peer_direct.cpp:249) — run.
- `PeerDirect` (src/models/mistral5/peer_direct.cpp:276) — Peer Direct.
- `layers` (src/models/mistral5/peer_direct.cpp:279) — layers.
- `make` (src/models/mistral5/peer_direct.cpp:280) — make.
- `set` (src/models/mistral5/peer_direct.cpp:418) — set.
- `push` (src/models/mistral5/peer_direct.cpp:430) — push.
- `post` (src/models/mistral5/peer_direct.cpp:466) — post.
- `settle` (src/models/mistral5/peer_direct.cpp:481) — settle.
- `link` (src/models/mistral5/peer_direct.cpp:499) — link.
- `end` (src/models/mistral5/peer_direct.cpp:501) — end.
- `lost` (src/models/mistral5/peer_direct.cpp:507) — lost.

### src/models/mistral5/prefill_policy.hpp (1)

- `prefill_window_only` (src/models/mistral5/prefill_policy.hpp:9) — declaration/inline helper: prefill window only.

### src/models/mistral5/prompt.cpp (31)

- `pass_row_bytes` (src/models/mistral5/prompt.cpp:35) — pass row bytes.
- `input_bytes` (src/models/mistral5/prompt.cpp:39) — input bytes.
- `PromptPath` (src/models/mistral5/prompt.cpp:50) — Prompt Path.
- `open_bounce` (src/models/mistral5/prompt.cpp:75) — open bounce.
- `init` (src/models/mistral5/prompt.cpp:133) — init.
- `buffer_bytes` (src/models/mistral5/prompt.cpp:159) — buffer bytes.
- `reserve_bytes` (src/models/mistral5/prompt.cpp:169) — reserve bytes.
- `work_bytes` (src/models/mistral5/prompt.cpp:173) — work bytes.
- `take` (src/models/mistral5/prompt.cpp:175) — take.
- `alloc_all` (src/models/mistral5/prompt.cpp:184) — alloc all.
- `free_all` (src/models/mistral5/prompt.cpp:215) — free all.
- `pass_limit` (src/models/mistral5/prompt.cpp:231) — pass limit.
- `use` (src/models/mistral5/prompt.cpp:233) — use.
- `begin` (src/models/mistral5/prompt.cpp:238) — begin.
- `end` (src/models/mistral5/prompt.cpp:407) — end.
- `held_bytes` (src/models/mistral5/prompt.cpp:415) — held bytes.
- `restore_tier` (src/models/mistral5/prompt.cpp:420) — restore tier.
- `stage` (src/models/mistral5/prompt.cpp:434) — stage.
- `issue` (src/models/mistral5/prompt.cpp:446) — issue.
- `flush_copies` (src/models/mistral5/prompt.cpp:524) — flush copies.
- `start` (src/models/mistral5/prompt.cpp:536) — start.
- `plan_rows` (src/models/mistral5/prompt.cpp:544) — plan rows.
- `one` (src/models/mistral5/prompt.cpp:552) — one.
- `mx8` (src/models/mistral5/prompt.cpp:566) — mx8.
- `mlp` (src/models/mistral5/prompt.cpp:575) — mlp.
- `bf16` (src/models/mistral5/prompt.cpp:589) — bf16.
- `gemm_xb` (src/models/mistral5/prompt.cpp:597) — gemm xb.
- `route` (src/models/mistral5/prompt.cpp:609) — route.
- `hidden_bytes` (src/models/mistral5/prompt.cpp:627) — hidden bytes.
- `expert_products` (src/models/mistral5/prompt.cpp:631) — expert products.
- `experts` (src/models/mistral5/prompt.cpp:669) — experts.

### src/models/mistral5/prompt.hpp (8)

- `bytes` (src/models/mistral5/prompt.hpp:68) — declaration/inline helper: bytes.
- `chunk_rows` (src/models/mistral5/prompt.hpp:79) — declaration/inline helper: chunk rows.
- `pass_cap` (src/models/mistral5/prompt.hpp:83) — declaration/inline helper: pass cap.
- `hold` (src/models/mistral5/prompt.hpp:89) — declaration/inline helper: hold.
- `began` (src/models/mistral5/prompt.hpp:92) — declaration/inline helper: began.
- `work` (src/models/mistral5/prompt.hpp:95) — declaration/inline helper: work.
- `staging_bytes` (src/models/mistral5/prompt.hpp:123) — declaration/inline helper: staging bytes.
- `bounce_slot` (src/models/mistral5/prompt.hpp:169) — declaration/inline helper: bounce slot.

### src/models/mistral5/session.cpp (24)

- `q8_bytes` (src/models/mistral5/session.cpp:22) — q8 bytes.
- `proj_width` (src/models/mistral5/session.cpp:24) — proj width.
- `lay_work` (src/models/mistral5/session.cpp:32) — lay work.
- `cell_sizes` (src/models/mistral5/session.cpp:123) — cell sizes.
- `lay_own` (src/models/mistral5/session.cpp:138) — lay own.
- `operator` (src/models/mistral5/session.cpp:155) — operator.
- `lay_drafts` (src/models/mistral5/session.cpp:164) — lay drafts.
- `lay_draft_own` (src/models/mistral5/session.cpp:174) — lay draft own.
- `fixed_bytes` (src/models/mistral5/session.cpp:180) — fixed bytes.
- `lp_floats` (src/models/mistral5/session.cpp:191) — lp floats.
- `prompt_work_bytes` (src/models/mistral5/session.cpp:197) — prompt work bytes.
- `work_layout` (src/models/mistral5/session.cpp:207) — work layout.
- `cell_bytes` (src/models/mistral5/session.cpp:214) — cell bytes.
- `slot_bytes` (src/models/mistral5/session.cpp:220) — slot bytes.
- `lay_batch_drafts` (src/models/mistral5/session.cpp:225) — lay batch drafts.
- `lay_row_kv` (src/models/mistral5/session.cpp:236) — lay row kv.
- `batch_bytes` (src/models/mistral5/session.cpp:244) — batch bytes.
- `batch_init` (src/models/mistral5/session.cpp:278) — batch init.
- `shared_init` (src/models/mistral5/session.cpp:332) — shared init.
- `alloc` (src/models/mistral5/session.cpp:362) — alloc.
- `init` (src/models/mistral5/session.cpp:364) — init.
- `keys_of` (src/models/mistral5/session.cpp:426) — keys of.
- `settle` (src/models/mistral5/session.cpp:434) — settle.
- `make_session` (src/models/mistral5/session.cpp:481) — make session.

### src/models/mistral5/session_batch.cpp (8)

- `batch_shared` (src/models/mistral5/session_batch.cpp:19) — batch shared.
- `batch_reserve` (src/models/mistral5/session_batch.cpp:22) — batch reserve.
- `batch_stage` (src/models/mistral5/session_batch.cpp:38) — batch stage.
- `stage_row_kv` (src/models/mistral5/session_batch.cpp:75) — stage row kv.
- `batch_forward` (src/models/mistral5/session_batch.cpp:97) — batch forward.
- `batch_take` (src/models/mistral5/session_batch.cpp:111) — batch take.
- `batch_draw` (src/models/mistral5/session_batch.cpp:133) — batch draw.
- `batch_end` (src/models/mistral5/session_batch.cpp:140) — batch end.

### src/models/mistral5/session_decode.cpp (11)

- `decode_window` (src/models/mistral5/session_decode.cpp:16) — decode window.
- `set_logit_bias` (src/models/mistral5/session_decode.cpp:50) — set logit bias.
- `resample_row` (src/models/mistral5/session_decode.cpp:56) — resample row.
- `row_logprobs` (src/models/mistral5/session_decode.cpp:66) — row logprobs.
- `copy_logits` (src/models/mistral5/session_decode.cpp:76) — copy logits.
- `set_history` (src/models/mistral5/session_decode.cpp:83) — set history.
- `info_words` (src/models/mistral5/session_decode.cpp:88) — info words.
- `expert_counts` (src/models/mistral5/session_decode.cpp:93) — expert counts.
- `experts_by_card` (src/models/mistral5/session_decode.cpp:99) — experts by card.
- `expert_map` (src/models/mistral5/session_decode.cpp:104) — expert map.
- `set_low_memory` (src/models/mistral5/session_decode.cpp:111) — set low memory.

### src/models/mistral5/session_forward.cpp (18)

- `stage` (src/models/mistral5/session_forward.cpp:24) — stage.
- `check` (src/models/mistral5/session_forward.cpp:36) — check.
- `forward` (src/models/mistral5/session_forward.cpp:47) — forward.
- `mx8` (src/models/mistral5/session_forward.cpp:102) — mx8.
- `bf16` (src/models/mistral5/session_forward.cpp:111) — bf16.
- `gdp` (src/models/mistral5/session_forward.cpp:122) — gdp.
- `seg_cache` (src/models/mistral5/session_forward.cpp:158) — seg cache.
- `sdsa_keys` (src/models/mistral5/session_forward.cpp:165) — sdsa keys.
- `sdsa` (src/models/mistral5/session_forward.cpp:190) — sdsa.
- `moe` (src/models/mistral5/session_forward.cpp:238) — moe.
- `moe_start` (src/models/mistral5/session_forward.cpp:243) — moe start.
- `moe_finish` (src/models/mistral5/session_forward.cpp:258) — moe finish.
- `moe_route` (src/models/mistral5/session_forward.cpp:273) — moe route.
- `decode_own` (src/models/mistral5/session_forward.cpp:292) — decode own.
- `glu` (src/models/mistral5/session_forward.cpp:305) — glu.
- `shared_expert` (src/models/mistral5/session_forward.cpp:309) — shared expert.
- `body` (src/models/mistral5/session_forward.cpp:323) — body.
- `draw` (src/models/mistral5/session_forward.cpp:407) — draw.

### src/models/mistral5/session_internal.hpp (16)

- `Session` (src/models/mistral5/session_internal.hpp:122) — declaration/inline helper: Session.
- `max_window` (src/models/mistral5/session_internal.hpp:139) — declaration/inline helper: max window.
- `max_verify_window` (src/models/mistral5/session_internal.hpp:140) — declaration/inline helper: max verify window.
- `copy_drafts` (src/models/mistral5/session_internal.hpp:141) — declaration/inline helper: copy drafts.
- `routed_experts` (src/models/mistral5/session_internal.hpp:142) — declaration/inline helper: routed experts.
- `measured_rounds` (src/models/mistral5/session_internal.hpp:145) — declaration/inline helper: measured rounds.
- `batch_captured` (src/models/mistral5/session_internal.hpp:148) — declaration/inline helper: batch captured.
- `cells_bytes` (src/models/mistral5/session_internal.hpp:160) — declaration/inline helper: cells bytes.
- `batch_rows` (src/models/mistral5/session_internal.hpp:163) — declaration/inline helper: batch rows.
- `prefill_window_rows` (src/models/mistral5/session_internal.hpp:176) — declaration/inline helper: prefill window rows.
- `prefill_beside_rows` (src/models/mistral5/session_internal.hpp:177) — declaration/inline helper: prefill beside rows.
- `batch_name` (src/models/mistral5/session_internal.hpp:183) — declaration/inline helper: batch name.
- `batch_context` (src/models/mistral5/session_internal.hpp:186) — declaration/inline helper: batch context.
- `batch_stream` (src/models/mistral5/session_internal.hpp:188) — declaration/inline helper: batch stream.
- `prompt_rows` (src/models/mistral5/session_internal.hpp:210) — declaration/inline helper: prompt rows.
- `stale` (src/models/mistral5/session_internal.hpp:211) — declaration/inline helper: stale.

### src/models/mistral5/session_mtp.cpp (7)

- `mtp_history` (src/models/mistral5/session_mtp.cpp:24) — mtp history.
- `draft_rows` (src/models/mistral5/session_mtp.cpp:43) — draft rows.
- `draft_batch` (src/models/mistral5/session_mtp.cpp:80) — draft batch.
- `draft_chain` (src/models/mistral5/session_mtp.cpp:153) — draft chain.
- `draft_ready` (src/models/mistral5/session_mtp.cpp:193) — draft ready.
- `draft_begin` (src/models/mistral5/session_mtp.cpp:207) — draft begin.
- `draft_end` (src/models/mistral5/session_mtp.cpp:241) — draft end.

### src/models/mistral5/session_prompt.cpp (8)

- `prefill_step` (src/models/mistral5/session_prompt.cpp:23) — prefill step.
- `prompt_end` (src/models/mistral5/session_prompt.cpp:116) — prompt end.
- `chunk_from` (src/models/mistral5/session_prompt.cpp:120) — chunk from.
- `file_prefill_windows` (src/models/mistral5/session_prompt.cpp:125) — file prefill windows.
- `prompt_room_wanted` (src/models/mistral5/session_prompt.cpp:133) — prompt room wanted.
- `prefill_chunk` (src/models/mistral5/session_prompt.cpp:145) — prefill chunk.
- `encode_image` (src/models/mistral5/session_prompt.cpp:191) — encode image.
- `prefill_embeddings` (src/models/mistral5/session_prompt.cpp:244) — prefill embeddings.

### src/models/mistral5/session_state.cpp (13)

- `ensure` (src/models/mistral5/session_state.cpp:24) — ensure.
- `take_back` (src/models/mistral5/session_state.cpp:91) — take back.
- `ensured` (src/models/mistral5/session_state.cpp:100) — ensured.
- `kv_back` (src/models/mistral5/session_state.cpp:107) — kv back.
- `kv_room_wanted` (src/models/mistral5/session_state.cpp:109) — kv room wanted.
- `kv_trim` (src/models/mistral5/session_state.cpp:126) — kv trim.
- `kv_room_take` (src/models/mistral5/session_state.cpp:135) — kv room take.
- `kv_pool_line` (src/models/mistral5/session_state.cpp:145) — kv pool line.
- `running_bytes` (src/models/mistral5/session_state.cpp:160) — running bytes.
- `running_state` (src/models/mistral5/session_state.cpp:165) — running state.
- `running_restored` (src/models/mistral5/session_state.cpp:181) — running restored.
- `save_cells` (src/models/mistral5/session_state.cpp:192) — save cells.
- `restore_cells` (src/models/mistral5/session_state.cpp:210) — restore cells.

### src/models/mistral5/vision.cpp (14)

- `align` (src/models/mistral5/vision.cpp:30) — align.
- `cubic_weights` (src/models/mistral5/vision.cpp:33) — cubic weights.
- `taps` (src/models/mistral5/vision.cpp:46) — taps.
- `cuda_ok` (src/models/mistral5/vision.cpp:61) — cuda ok.
- `blas_ok` (src/models/mistral5/vision.cpp:67) — blas ok.
- `plan_image` (src/models/mistral5/vision.cpp:75) — plan image.
- `preprocess` (src/models/mistral5/vision.cpp:88) — preprocess.
- `max_patches` (src/models/mistral5/vision.cpp:141) — max patches.
- `carve` (src/models/mistral5/vision.cpp:156) — carve.
- `weights_bytes` (src/models/mistral5/vision.cpp:185) — weights bytes.
- `region_bytes` (src/models/mistral5/vision.cpp:187) — region bytes.
- `stage` (src/models/mistral5/vision.cpp:189) — stage.
- `encode` (src/models/mistral5/vision.cpp:285) — encode.
- `run` (src/models/mistral5/vision.cpp:320) — run.

### src/models/mistral5/vision.hpp (4)

- `w` (src/models/mistral5/vision.hpp:26) — declaration/inline helper: w.
- `h` (src/models/mistral5/vision.hpp:27) — declaration/inline helper: h.
- `block_rows` (src/models/mistral5/vision.hpp:28) — declaration/inline helper: block rows.
- `staged` (src/models/mistral5/vision.hpp:48) — declaration/inline helper: staged.

### src/models/mistral5/vision_parity.cpp (3)

- `save_npy` (src/models/mistral5/vision_parity.cpp:15) — test/parity/bench helper or case: save npy.
- `slurp` (src/models/mistral5/vision_parity.cpp:29) — test/parity/bench helper or case: slurp.
- `main` (src/models/mistral5/vision_parity.cpp:35) — test/parity/bench driver: runs this file's checks and reports failures.

### src/models/mistral5/vision_test.cpp (2)

- `synth` (src/models/mistral5/vision_test.cpp:13) — test/parity/bench helper or case: synth.
- `main` (src/models/mistral5/vision_test.cpp:35) — test/parity/bench driver: runs this file's checks and reports failures.

## museglimmer (543)


### include/basalt/models/museglimmer/kernels.hpp (9)

- `window_rows` (include/basalt/models/museglimmer/kernels.hpp:22) — declaration/inline helper: window rows.
- `rope_lo_floats` (include/basalt/models/museglimmer/kernels.hpp:44) — declaration/inline helper: rope lo floats.
- `rope_hi_floats` (include/basalt/models/museglimmer/kernels.hpp:45) — declaration/inline helper: rope hi floats.
- `kv_name` (include/basalt/models/museglimmer/kernels.hpp:53) — declaration/inline helper: kv name.
- `layer_kv` (include/basalt/models/museglimmer/kernels.hpp:58) — declaration/inline helper: layer kv.
- `kv_elem_bytes` (include/basalt/models/museglimmer/kernels.hpp:61) — declaration/inline helper: kv elem bytes.
- `kv_cell_bytes` (include/basalt/models/museglimmer/kernels.hpp:70) — declaration/inline helper: kv cell bytes.
- `kv_elem` (include/basalt/models/museglimmer/kernels.hpp:91) — declaration/inline helper: kv elem.
- `tree_cell` (include/basalt/models/museglimmer/kernels.hpp:111) — declaration/inline helper: tree cell.

### src/models/museglimmer/adapter.cpp (19)

- `pretok_museglimmer` (src/models/museglimmer/adapter.cpp:24) — pretok museglimmer.
- `arch` (src/models/museglimmer/adapter.cpp:29) — arch.
- `validate` (src/models/museglimmer/adapter.cpp:31) — validate.
- `describe` (src/models/museglimmer/adapter.cpp:32) — describe.
- `make_model` (src/models/museglimmer/adapter.cpp:33) — make model.
- `plan_memory` (src/models/museglimmer/adapter.cpp:34) — plan memory.
- `tokenizer_spec` (src/models/museglimmer/adapter.cpp:35) — tokenizer spec.
- `tool_form` (src/models/museglimmer/adapter.cpp:40) — tool form.
- `pretokenizer` (src/models/museglimmer/adapter.cpp:55) — pretokenizer.
- `gpu_modes` (src/models/museglimmer/adapter.cpp:57) — gpu modes.
- `max_slots` (src/models/museglimmer/adapter.cpp:59) — max slots.
- `pooled_slots` (src/models/museglimmer/adapter.cpp:60) — pooled slots.
- `kv_formats` (src/models/museglimmer/adapter.cpp:62) — kv formats.
- `parse_flag` (src/models/museglimmer/adapter.cpp:63) — parse flag.
- `planned_spec` (src/models/museglimmer/adapter.cpp:77) — planned spec.
- `finish_flags` (src/models/museglimmer/adapter.cpp:81) — finish flags.
- `token_names` (src/models/museglimmer/adapter.cpp:98) — token names.
- `draft_block` (src/models/museglimmer/adapter.cpp:105) — draft block.
- `make_adapter` (src/models/museglimmer/adapter.cpp:116) — make adapter.

### src/models/museglimmer/batch_draft.cpp (3)

- `draft_batch` (src/models/museglimmer/batch_draft.cpp:11) — draft batch.
- `draft_blocks` (src/models/museglimmer/batch_draft.cpp:24) — draft blocks.
- `batch_commit` (src/models/museglimmer/batch_draft.cpp:157) — batch commit.

### src/models/museglimmer/drafter.cpp (12)

- `tap_into` (src/models/museglimmer/drafter.cpp:15) — tap into.
- `commit_rows` (src/models/museglimmer/drafter.cpp:27) — commit rows.
- `drafter_tap` (src/models/museglimmer/drafter.cpp:37) — drafter tap.
- `drafter_tap` (src/models/museglimmer/drafter.cpp:45) — drafter tap.
- `project_tap` (src/models/museglimmer/drafter.cpp:67) — project tap.
- `draft_commit` (src/models/museglimmer/drafter.cpp:74) — draft commit.
- `layer` (src/models/museglimmer/drafter.cpp:83) — layer.
- `kv` (src/models/museglimmer/drafter.cpp:87) — kv.
- `draft_commit` (src/models/museglimmer/drafter.cpp:101) — draft commit.
- `draft_reset` (src/models/museglimmer/drafter.cpp:108) — draft reset.
- `draft_begin` (src/models/museglimmer/drafter.cpp:115) — draft begin.
- `draft_end` (src/models/museglimmer/drafter.cpp:120) — draft end.

### src/models/museglimmer/drafter.hpp (17)

- `draft_ring_cells` (src/models/museglimmer/drafter.hpp:51) — declaration/inline helper: draft ring cells.
- `draft_ring_bytes` (src/models/museglimmer/drafter.hpp:53) — declaration/inline helper: draft ring bytes.
- `draft_shape` (src/models/museglimmer/drafter.hpp:114) — declaration/inline helper: draft shape.
- `layer` (src/models/museglimmer/drafter.hpp:139) — declaration/inline helper: layer.
- `ff` (src/models/museglimmer/drafter.hpp:143) — declaration/inline helper: ff.
- `norm` (src/models/museglimmer/drafter.hpp:144) — declaration/inline helper: norm.
- `act_of` (src/models/museglimmer/drafter.hpp:148) — declaration/inline helper: act of.
- `act` (src/models/museglimmer/drafter.hpp:152) — declaration/inline helper: act.
- `mat` (src/models/museglimmer/drafter.hpp:153) — declaration/inline helper: mat.
- `run` (src/models/museglimmer/drafter.hpp:154) — declaration/inline helper: run.
- `prod` (src/models/museglimmer/drafter.hpp:155) — declaration/inline helper: prod.
- `qkv` (src/models/museglimmer/drafter.hpp:171) — declaration/inline helper: qkv.
- `swiglu` (src/models/museglimmer/drafter.hpp:182) — declaration/inline helper: swiglu.
- `kv` (src/models/museglimmer/drafter.hpp:193) — declaration/inline helper: kv.
- `upload_positions` (src/models/museglimmer/drafter.hpp:206) — declaration/inline helper: upload positions.
- `note_commit` (src/models/museglimmer/drafter.hpp:213) — declaration/inline helper: note commit.
- `lay_draft` (src/models/museglimmer/drafter.hpp:219) — declaration/inline helper: lay draft.

### src/models/museglimmer/drafter_load.cpp (3)

- `f32_of_bf16` (src/models/museglimmer/drafter_load.cpp:18) — f32 of bf16.
- `bf16_as_stored` (src/models/museglimmer/drafter_load.cpp:42) — bf16 as stored.
- `load_drafter` (src/models/museglimmer/drafter_load.cpp:66) — load drafter.

### src/models/museglimmer/kernels/attn.cu (14)

- `check` (src/models/museglimmer/kernels/attn.cu:29) — kernel-side helper/launcher: check.
- `warp_sum` (src/models/museglimmer/kernels/attn.cu:34) — kernel-side helper/launcher: warp sum.
- `seg_kv` (src/models/museglimmer/kernels/attn.cu:40) — kernel-side helper/launcher: seg kv.
- `rotate` (src/models/museglimmer/kernels/attn.cu:46) — kernel-side helper/launcher: rotate.
- `warm_keys` (src/models/museglimmer/kernels/attn.cu:68) — kernel-side helper/launcher: warm keys.
- `prep_kernel` (src/models/museglimmer/kernels/attn.cu:97) — device kernel: prep kernel.
- `attn_merge_kernel` (src/models/museglimmer/kernels/attn.cu:195) — device kernel: attn merge kernel.
- `tree_compact_kernel` (src/models/museglimmer/kernels/attn.cu:251) — device kernel: tree compact kernel.
- `check_shape` (src/models/museglimmer/kernels/attn.cu:266) — kernel-side helper/launcher: check shape.
- `attn_prep` (src/models/museglimmer/kernels/attn.cu:274) — kernel-side helper/launcher: attn prep.
- `rope_tables` (src/models/museglimmer/kernels/attn.cu:282) — kernel-side helper/launcher: rope tables.
- `tree_compact` (src/models/museglimmer/kernels/attn.cu:297) — kernel-side helper/launcher: tree compact.
- `attn_scratch_floats` (src/models/museglimmer/kernels/attn.cu:306) — kernel-side helper/launcher: attn scratch floats.
- `attn_decode` (src/models/museglimmer/kernels/attn.cu:308) — kernel-side helper/launcher: attn decode.

### src/models/museglimmer/kernels/attn_mma.cu (20)

- `check` (src/models/museglimmer/kernels/attn_mma.cu:40) — kernel-side helper/launcher: check.
- `smem` (src/models/museglimmer/kernels/attn_mma.cu:63) — kernel-side helper/launcher: smem.
- `pack_h2` (src/models/museglimmer/kernels/attn_mma.cu:78) — kernel-side helper/launcher: pack h2.
- `attn_mma_hip_kernel` (src/models/museglimmer/kernels/attn_mma.cu:88) — device kernel: attn mma hip kernel.
- `launch_kf` (src/models/museglimmer/kernels/attn_mma.cu:482) — kernel-side helper/launcher: launch kf.
- `smem_u32` (src/models/museglimmer/kernels/attn_mma.cu:490) — kernel-side helper/launcher: smem u32.
- `ldsm_x4` (src/models/museglimmer/kernels/attn_mma.cu:491) — kernel-side helper/launcher: ldsm x4.
- `ldsm_x4_t` (src/models/museglimmer/kernels/attn_mma.cu:495) — kernel-side helper/launcher: ldsm x4 t.
- `mma16816` (src/models/museglimmer/kernels/attn_mma.cu:499) — kernel-side helper/launcher: mma16816.
- `cp16` (src/models/museglimmer/kernels/attn_mma.cu:504) — kernel-side helper/launcher: cp16.
- `cp4` (src/models/museglimmer/kernels/attn_mma.cu:507) — kernel-side helper/launcher: cp4.
- `cp8` (src/models/museglimmer/kernels/attn_mma.cu:510) — kernel-side helper/launcher: cp8.
- `cp_commit` (src/models/museglimmer/kernels/attn_mma.cu:513) — kernel-side helper/launcher: cp commit.
- `cp_wait_all` (src/models/museglimmer/kernels/attn_mma.cu:514) — kernel-side helper/launcher: cp wait all.
- `quad_max` (src/models/museglimmer/kernels/attn_mma.cu:515) — kernel-side helper/launcher: quad max.
- `quad_sum` (src/models/museglimmer/kernels/attn_mma.cu:519) — kernel-side helper/launcher: quad sum.
- `launch_kf` (src/models/museglimmer/kernels/attn_mma.cu:827) — kernel-side helper/launcher: launch kf.
- `launch` (src/models/museglimmer/kernels/attn_mma.cu:837) — kernel-side helper/launcher: launch.
- `check_shape` (src/models/museglimmer/kernels/attn_mma.cu:845) — kernel-side helper/launcher: check shape.
- `attn_chunks` (src/models/museglimmer/kernels/attn_mma.cu:853) — kernel-side helper/launcher: attn chunks.

### src/models/museglimmer/kernels/attn_prompt.cu (24)

- `su32` (src/models/museglimmer/kernels/attn_prompt.cu:34) — kernel-side helper/launcher: su32.
- `ldsm4` (src/models/museglimmer/kernels/attn_prompt.cu:35) — kernel-side helper/launcher: ldsm4.
- `ldsm4t` (src/models/museglimmer/kernels/attn_prompt.cu:39) — kernel-side helper/launcher: ldsm4t.
- `mma` (src/models/museglimmer/kernels/attn_prompt.cu:43) — kernel-side helper/launcher: mma.
- `h2` (src/models/museglimmer/kernels/attn_prompt.cu:49) — kernel-side helper/launcher: h2.
- `qmax` (src/models/museglimmer/kernels/attn_prompt.cu:53) — kernel-side helper/launcher: qmax.
- `qsum` (src/models/museglimmer/kernels/attn_prompt.cu:57) — kernel-side helper/launcher: qsum.
- `attn_prompt_hip_kernel` (src/models/museglimmer/kernels/attn_prompt.cu:88) — device kernel: attn prompt hip kernel.
- `shape_hip` (src/models/museglimmer/kernels/attn_prompt.cu:491) — kernel-side helper/launcher: shape hip.
- `launch_hip` (src/models/museglimmer/kernels/attn_prompt.cu:504) — kernel-side helper/launcher: launch hip.
- `ex2` (src/models/museglimmer/kernels/attn_prompt.cu:520) — kernel-side helper/launcher: ex2.
- `bar_init` (src/models/museglimmer/kernels/attn_prompt.cu:525) — kernel-side helper/launcher: bar init.
- `bar_expect` (src/models/museglimmer/kernels/attn_prompt.cu:528) — kernel-side helper/launcher: bar expect.
- `bar_arrive` (src/models/museglimmer/kernels/attn_prompt.cu:531) — kernel-side helper/launcher: bar arrive.
- `bar_wait` (src/models/museglimmer/kernels/attn_prompt.cu:534) — kernel-side helper/launcher: bar wait.
- `tma3` (src/models/museglimmer/kernels/attn_prompt.cu:541) — kernel-side helper/launcher: tma3.
- `tma2` (src/models/museglimmer/kernels/attn_prompt.cu:547) — kernel-side helper/launcher: tma2.
- `sw` (src/models/museglimmer/kernels/attn_prompt.cu:563) — kernel-side helper/launcher: sw.
- `smem` (src/models/museglimmer/kernels/attn_prompt.cu:599) — kernel-side helper/launcher: smem.
- `attn_prompt_kernel` (src/models/museglimmer/kernels/attn_prompt.cu:602) — device kernel: attn prompt kernel.
- `encode_fn` (src/models/museglimmer/kernels/attn_prompt.cu:930) — kernel-side helper/launcher: encode fn.
- `encode` (src/models/museglimmer/kernels/attn_prompt.cu:944) — kernel-side helper/launcher: encode.
- `shape` (src/models/museglimmer/kernels/attn_prompt.cu:962) — kernel-side helper/launcher: shape.
- `attn_prompt` (src/models/museglimmer/kernels/attn_prompt.cu:1025) — kernel-side helper/launcher: attn prompt.

### src/models/museglimmer/kernels/attn_split.cuh (4)

- `part_ml` (src/models/museglimmer/kernels/attn_split.cuh:19) — kernel-side helper/launcher: part ml.
- `chunk_len` (src/models/museglimmer/kernels/attn_split.cuh:27) — kernel-side helper/launcher: chunk len.
- `chunk_bound` (src/models/museglimmer/kernels/attn_split.cuh:32) — kernel-side helper/launcher: chunk bound.
- `split_of` (src/models/museglimmer/kernels/attn_split.cuh:36) — kernel-side helper/launcher: split of.

### src/models/museglimmer/kernels/glue.cu (18)

- `check` (src/models/museglimmer/kernels/glue.cu:28) — kernel-side helper/launcher: check.
- `e2m1` (src/models/museglimmer/kernels/glue.cu:61) — kernel-side helper/launcher: e2m1.
- `embed_kernel` (src/models/museglimmer/kernels/glue.cu:68) — device kernel: embed kernel.
- `add_norm_kernel` (src/models/museglimmer/kernels/glue.cu:112) — device kernel: add norm kernel.
- `add_norm_pack_kernel` (src/models/museglimmer/kernels/glue.cu:142) — device kernel: add norm pack kernel.
- `ffn_end_kernel` (src/models/museglimmer/kernels/glue.cu:210) — device kernel: ffn end kernel.
- `softcap_kernel` (src/models/museglimmer/kernels/glue.cu:254) — device kernel: softcap kernel.
- `embed_rows` (src/models/museglimmer/kernels/glue.cu:265) — kernel-side helper/launcher: embed rows.
- `add_norm` (src/models/museglimmer/kernels/glue.cu:277) — kernel-side helper/launcher: add norm.
- `add_norm_pack` (src/models/museglimmer/kernels/glue.cu:284) — kernel-side helper/launcher: add norm pack.
- `ffn_end` (src/models/museglimmer/kernels/glue.cu:293) — kernel-side helper/launcher: ffn end.
- `softcap_rows` (src/models/museglimmer/kernels/glue.cu:300) — kernel-side helper/launcher: softcap rows.
- `bf16_gemm_scaled_gfx12_kernel` (src/models/museglimmer/kernels/glue.cu:310) — device kernel: bf16 gemm scaled gfx12 kernel.
- `ue4m3_f32_g` (src/models/museglimmer/kernels/glue.cu:382) — kernel-side helper/launcher: ue4m3 f32 g.
- `bf16_gemm_scaled_nvfp4_gfx12_kernel` (src/models/museglimmer/kernels/glue.cu:391) — device kernel: bf16 gemm scaled nvfp4 gfx12 kernel.
- `bf16_gemm_scaled_supported` (src/models/museglimmer/kernels/glue.cu:475) — kernel-side helper/launcher: bf16 gemm scaled supported.
- `bf16_gemm_scaled` (src/models/museglimmer/kernels/glue.cu:501) — kernel-side helper/launcher: bf16 gemm scaled.
- `bf16_gemm_scaled_nvfp4` (src/models/museglimmer/kernels/glue.cu:516) — kernel-side helper/launcher: bf16 gemm scaled nvfp4.

### src/models/museglimmer/kernels/kv_fp4.cuh (5)

- `kv4_scale_code` (src/models/museglimmer/kernels/kv_fp4.cuh:16) — kernel-side helper/launcher: kv4 scale code.
- `kv4_scale_value` (src/models/museglimmer/kernels/kv_fp4.cuh:20) — kernel-side helper/launcher: kv4 scale value.
- `kv4_code` (src/models/museglimmer/kernels/kv_fp4.cuh:26) — kernel-side helper/launcher: kv4 code.
- `kv4_value` (src/models/museglimmer/kernels/kv_fp4.cuh:42) — kernel-side helper/launcher: kv4 value.
- `kv4_decode8` (src/models/museglimmer/kernels/kv_fp4.cuh:47) — kernel-side helper/launcher: kv4 decode8.

### src/models/museglimmer/kernels/stq_dense.cu (31)

- `check_cuda` (src/models/museglimmer/kernels/stq_dense.cu:27) — kernel-side helper/launcher: check cuda.
- `take` (src/models/museglimmer/kernels/stq_dense.cu:35) — kernel-side helper/launcher: take.
- `carve_decode` (src/models/museglimmer/kernels/stq_dense.cu:44) — kernel-side helper/launcher: carve decode.
- `carve_prompt` (src/models/museglimmer/kernels/stq_dense.cu:53) — kernel-side helper/launcher: carve prompt.
- `make` (src/models/museglimmer/kernels/stq_dense.cu:87) — kernel-side helper/launcher: make.
- `rate_n` (src/models/museglimmer/kernels/stq_dense.cu:88) — kernel-side helper/launcher: rate n.
- `frag` (src/models/museglimmer/kernels/stq_dense.cu:89) — kernel-side helper/launcher: frag.
- `make` (src/models/museglimmer/kernels/stq_dense.cu:100) — kernel-side helper/launcher: make.
- `rate_n` (src/models/museglimmer/kernels/stq_dense.cu:101) — kernel-side helper/launcher: rate n.
- `frag` (src/models/museglimmer/kernels/stq_dense.cu:102) — kernel-side helper/launcher: frag.
- `dense_in_stage` (src/models/museglimmer/kernels/stq_dense.cu:110) — kernel-side helper/launcher: dense in stage.
- `stq_dense_in_kernel` (src/models/museglimmer/kernels/stq_dense.cu:125) — device kernel: stq dense in kernel.
- `t8_stage` (src/models/museglimmer/kernels/stq_dense.cu:135) — kernel-side helper/launcher: t8 stage.
- `stq_dense_t8_kernel` (src/models/museglimmer/kernels/stq_dense.cu:321) — device kernel: stq dense t8 kernel.
- `dense_out_stage` (src/models/museglimmer/kernels/stq_dense.cu:335) — kernel-side helper/launcher: dense out stage.
- `stq_dense_out_kernel` (src/models/museglimmer/kernels/stq_dense.cu:344) — device kernel: stq dense out kernel.
- `dense_swiglu_stage` (src/models/museglimmer/kernels/stq_dense.cu:350) — kernel-side helper/launcher: dense swiglu stage.
- `stq_dense_swiglu_kernel` (src/models/museglimmer/kernels/stq_dense.cu:369) — device kernel: stq dense swiglu kernel.
- `launch_t8_grid` (src/models/museglimmer/kernels/stq_dense.cu:379) — kernel-side helper/launcher: launch t8 grid.
- `launch_rows` (src/models/museglimmer/kernels/stq_dense.cu:394) — kernel-side helper/launcher: launch rows.
- `validate_mat` (src/models/museglimmer/kernels/stq_dense.cu:435) — kernel-side helper/launcher: validate mat.
- `make_rows_args` (src/models/museglimmer/kernels/stq_dense.cu:445) — kernel-side helper/launcher: make rows args.
- `stq_decode_scratch_bytes` (src/models/museglimmer/kernels/stq_dense.cu:472) — kernel-side helper/launcher: stq decode scratch bytes.
- `stq_decode_scratch_init` (src/models/museglimmer/kernels/stq_dense.cu:479) — kernel-side helper/launcher: stq decode scratch init.
- `stq_prompt_scratch_bytes` (src/models/museglimmer/kernels/stq_dense.cu:484) — kernel-side helper/launcher: stq prompt scratch bytes.
- `stq_prompt_scratch_init` (src/models/museglimmer/kernels/stq_dense.cu:491) — kernel-side helper/launcher: stq prompt scratch init.
- `stq_dense_prepare_device` (src/models/museglimmer/kernels/stq_dense.cu:496) — kernel-side helper/launcher: stq dense prepare device.
- `stq_dense_gemm` (src/models/museglimmer/kernels/stq_dense.cu:502) — kernel-side helper/launcher: stq dense gemm.
- `stq_dense_swiglu` (src/models/museglimmer/kernels/stq_dense.cu:517) — kernel-side helper/launcher: stq dense swiglu.
- `stq_dense_mlp` (src/models/museglimmer/kernels/stq_dense.cu:546) — kernel-side helper/launcher: stq dense mlp.
- `stq_dense_gemm_prepped` (src/models/museglimmer/kernels/stq_dense.cu:580) — kernel-side helper/launcher: stq dense gemm prepped.

### src/models/museglimmer/kernels/stq_dense_internal.cuh (1)

- `current_device_sm_count` (src/models/museglimmer/kernels/stq_dense_internal.cuh:18) — kernel-side helper/launcher: current device sm count.

### src/models/museglimmer/kernels/stq_dense_ws.cu (14)

- `make` (src/models/museglimmer/kernels/stq_dense_ws.cu:27) — kernel-side helper/launcher: make.
- `rate_n` (src/models/museglimmer/kernels/stq_dense_ws.cu:28) — kernel-side helper/launcher: rate n.
- `frag` (src/models/museglimmer/kernels/stq_dense_ws.cu:29) — kernel-side helper/launcher: frag.
- `make` (src/models/museglimmer/kernels/stq_dense_ws.cu:40) — kernel-side helper/launcher: make.
- `rate_n` (src/models/museglimmer/kernels/stq_dense_ws.cu:41) — kernel-side helper/launcher: rate n.
- `frag` (src/models/museglimmer/kernels/stq_dense_ws.cu:42) — kernel-side helper/launcher: frag.
- `ws4_stage` (src/models/museglimmer/kernels/stq_dense_ws.cu:58) — kernel-side helper/launcher: ws4 stage.
- `stq_dense_ws16_kernel` (src/models/museglimmer/kernels/stq_dense_ws.cu:278) — device kernel: stq dense ws16 kernel.
- `stq_dense_ws32_kernel` (src/models/museglimmer/kernels/stq_dense_ws.cu:289) — device kernel: stq dense ws32 kernel.
- `launch_ws_grid` (src/models/museglimmer/kernels/stq_dense_ws.cu:300) — kernel-side helper/launcher: launch ws grid.
- `run` (src/models/museglimmer/kernels/stq_dense_ws.cu:314) — kernel-side helper/launcher: run.
- `run` (src/models/museglimmer/kernels/stq_dense_ws.cu:320) — kernel-side helper/launcher: run.
- `dispatch_ws` (src/models/museglimmer/kernels/stq_dense_ws.cu:326) — kernel-side helper/launcher: dispatch ws.
- `launch_dense_ws` (src/models/museglimmer/kernels/stq_dense_ws.cu:362) — kernel-side helper/launcher: launch dense ws.

### src/models/museglimmer/kernels/stq_pair_common.cuh (25)

- `pair_row` (src/models/museglimmer/kernels/stq_pair_common.cuh:25) — kernel-side helper/launcher: pair row.
- `pair_mask1_rot3` (src/models/museglimmer/kernels/stq_pair_common.cuh:51) — kernel-side helper/launcher: pair mask1 rot3.
- `pair_step_end` (src/models/museglimmer/kernels/stq_pair_common.cuh:54) — kernel-side helper/launcher: pair step end.
- `pair_bits_rot3` (src/models/museglimmer/kernels/stq_pair_common.cuh:56) — kernel-side helper/launcher: pair bits rot3.
- `mma16816` (src/models/museglimmer/kernels/stq_pair_common.cuh:68) — kernel-side helper/launcher: mma16816.
- `mma16816_f16` (src/models/museglimmer/kernels/stq_pair_common.cuh:79) — kernel-side helper/launcher: mma16816 f16.
- `fold_f16_block` (src/models/museglimmer/kernels/stq_pair_common.cuh:91) — kernel-side helper/launcher: fold f16 block.
- `cp_async_cg_16` (src/models/museglimmer/kernels/stq_pair_common.cuh:108) — kernel-side helper/launcher: cp async cg 16.
- `cp_async_commit` (src/models/museglimmer/kernels/stq_pair_common.cuh:117) — kernel-side helper/launcher: cp async commit.
- `cp_async_wait` (src/models/museglimmer/kernels/stq_pair_common.cuh:123) — kernel-side helper/launcher: cp async wait.
- `StaticPairWin` (src/models/museglimmer/kernels/stq_pair_common.cuh:138) — kernel-side helper/launcher: Static Pair Win.
- `ext16` (src/models/museglimmer/kernels/stq_pair_common.cuh:149) — kernel-side helper/launcher: ext16.
- `frag` (src/models/museglimmer/kernels/stq_pair_common.cuh:155) — kernel-side helper/launcher: frag.
- `DynPairWin` (src/models/museglimmer/kernels/stq_pair_common.cuh:187) — kernel-side helper/launcher: Dyn Pair Win.
- `frag` (src/models/museglimmer/kernels/stq_pair_common.cuh:214) — kernel-side helper/launcher: frag.
- `fwht128` (src/models/museglimmer/kernels/stq_pair_common.cuh:234) — kernel-side helper/launcher: fwht128.
- `frag_pos` (src/models/museglimmer/kernels/stq_pair_common.cuh:252) — kernel-side helper/launcher: frag pos.
- `split128_hi` (src/models/museglimmer/kernels/stq_pair_common.cuh:260) — kernel-side helper/launcher: split128 hi.
- `split128_hi_t` (src/models/museglimmer/kernels/stq_pair_common.cuh:291) — kernel-side helper/launcher: split128 hi t.
- `wmma_pack_a_gfx12` (src/models/museglimmer/kernels/stq_pair_common.cuh:317) — kernel-side helper/launcher: wmma pack a gfx12.
- `wmma_pack_a_lds_gfx12` (src/models/museglimmer/kernels/stq_pair_common.cuh:321) — kernel-side helper/launcher: wmma pack a lds gfx12.
- `wmma_pack_a_pair_lds_gfx12` (src/models/museglimmer/kernels/stq_pair_common.cuh:336) — kernel-side helper/launcher: wmma pack a pair lds gfx12.
- `wmma_accum_gfx12` (src/models/museglimmer/kernels/stq_pair_common.cuh:356) — kernel-side helper/launcher: wmma accum gfx12.
- `fold_wmma_gfx12` (src/models/museglimmer/kernels/stq_pair_common.cuh:364) — kernel-side helper/launcher: fold wmma gfx12.
- `load_act` (src/models/museglimmer/kernels/stq_pair_common.cuh:376) — kernel-side helper/launcher: load act.

### src/models/museglimmer/kernels/stq_prompt.cu (26)

- `check_cuda` (src/models/museglimmer/kernels/stq_prompt.cu:26) — kernel-side helper/launcher: check cuda.
- `block_sum_1024` (src/models/museglimmer/kernels/stq_prompt.cu:38) — kernel-side helper/launcher: block sum 1024.
- `stq_rms_norm_f32_kernel` (src/models/museglimmer/kernels/stq_prompt.cu:56) — device kernel: stq rms norm f32 kernel.
- `stq_prompt_in_kernel` (src/models/museglimmer/kernels/stq_prompt.cu:79) — device kernel: stq prompt in kernel.
- `stq_prompt_norm_fp16_in_kernel` (src/models/museglimmer/kernels/stq_prompt.cu:98) — device kernel: stq prompt norm fp16 in kernel.
- `make` (src/models/museglimmer/kernels/stq_prompt.cu:178) — kernel-side helper/launcher: make.
- `rate_n` (src/models/museglimmer/kernels/stq_prompt.cu:179) — kernel-side helper/launcher: rate n.
- `frag` (src/models/museglimmer/kernels/stq_prompt.cu:180) — kernel-side helper/launcher: frag.
- `make` (src/models/museglimmer/kernels/stq_prompt.cu:189) — kernel-side helper/launcher: make.
- `rate_n` (src/models/museglimmer/kernels/stq_prompt.cu:190) — kernel-side helper/launcher: rate n.
- `frag` (src/models/museglimmer/kernels/stq_prompt.cu:191) — kernel-side helper/launcher: frag.
- `prompt_gemm_stage` (src/models/museglimmer/kernels/stq_prompt.cu:197) — kernel-side helper/launcher: prompt gemm stage.
- `stq_prompt_gemm_kernel` (src/models/museglimmer/kernels/stq_prompt.cu:394) — device kernel: stq prompt gemm kernel.
- `stq_prompt_out_inplace_kernel` (src/models/museglimmer/kernels/stq_prompt.cu:403) — device kernel: stq prompt out inplace kernel.
- `stq_prompt_swiglu_strip_kernel` (src/models/museglimmer/kernels/stq_prompt.cu:412) — device kernel: stq prompt swiglu strip kernel.
- `validate_prompt_mat` (src/models/museglimmer/kernels/stq_prompt.cu:437) — kernel-side helper/launcher: validate prompt mat.
- `launch_prompt_gemm_t` (src/models/museglimmer/kernels/stq_prompt.cu:446) — kernel-side helper/launcher: launch prompt gemm t.
- `make_prompt_args` (src/models/museglimmer/kernels/stq_prompt.cu:463) — kernel-side helper/launcher: make prompt args.
- `run_swiglu_strips_fp16` (src/models/museglimmer/kernels/stq_prompt.cu:485) — kernel-side helper/launcher: run swiglu strips fp16.
- `stq_prompt_mode` (src/models/museglimmer/kernels/stq_prompt.cu:522) — kernel-side helper/launcher: stq prompt mode.
- `stq_set_prompt_mode` (src/models/museglimmer/kernels/stq_prompt.cu:526) — kernel-side helper/launcher: stq set prompt mode.
- `stq_rms_norm_f32` (src/models/museglimmer/kernels/stq_prompt.cu:528) — kernel-side helper/launcher: stq rms norm f32.
- `stq_prompt_gemm` (src/models/museglimmer/kernels/stq_prompt.cu:537) — kernel-side helper/launcher: stq prompt gemm.
- `stq_prompt_swiglu` (src/models/museglimmer/kernels/stq_prompt.cu:562) — kernel-side helper/launcher: stq prompt swiglu.
- `stq_prompt_mlp` (src/models/museglimmer/kernels/stq_prompt.cu:577) — kernel-side helper/launcher: stq prompt mlp.
- `stq_prompt_norm_mlp` (src/models/museglimmer/kernels/stq_prompt.cu:598) — kernel-side helper/launcher: stq prompt norm mlp.

### src/models/museglimmer/kernels/stq_prompt_mxfp8.cu (32)

- `check_cuda_mx` (src/models/museglimmer/kernels/stq_prompt_mxfp8.cu:47) — kernel-side helper/launcher: check cuda mx.
- `smem_u32` (src/models/museglimmer/kernels/stq_prompt_mxfp8.cu:53) — kernel-side helper/launcher: smem u32.
- `ldsm4` (src/models/museglimmer/kernels/stq_prompt_mxfp8.cu:56) — kernel-side helper/launcher: ldsm4.
- `cp_async_ca_4` (src/models/museglimmer/kernels/stq_prompt_mxfp8.cu:66) — kernel-side helper/launcher: cp async ca 4.
- `sw128` (src/models/museglimmer/kernels/stq_prompt_mxfp8.cu:74) — kernel-side helper/launcher: sw128.
- `ue8m0_to_f32` (src/models/museglimmer/kernels/stq_prompt_mxfp8.cu:77) — kernel-side helper/launcher: ue8m0 to f32.
- `mma_mxfp8` (src/models/museglimmer/kernels/stq_prompt_mxfp8.cu:82) — kernel-side helper/launcher: mma mxfp8.
- `ue8m0_from_amax` (src/models/museglimmer/kernels/stq_prompt_mxfp8.cu:111) — kernel-side helper/launcher: ue8m0 from amax.
- `quant128_mxfp8` (src/models/museglimmer/kernels/stq_prompt_mxfp8.cu:127) — kernel-side helper/launcher: quant128 mxfp8.
- `stq_prompt_mxfp8_in_kernel` (src/models/museglimmer/kernels/stq_prompt_mxfp8.cu:153) — device kernel: stq prompt mxfp8 in kernel.
- `stq_prompt_norm_mxfp8_in_kernel` (src/models/museglimmer/kernels/stq_prompt_mxfp8.cu:178) — device kernel: stq prompt norm mxfp8 in kernel.
- `make` (src/models/museglimmer/kernels/stq_prompt_mxfp8.cu:270) — kernel-side helper/launcher: make.
- `rate_n` (src/models/museglimmer/kernels/stq_prompt_mxfp8.cu:271) — kernel-side helper/launcher: rate n.
- `frag` (src/models/museglimmer/kernels/stq_prompt_mxfp8.cu:272) — kernel-side helper/launcher: frag.
- `make` (src/models/museglimmer/kernels/stq_prompt_mxfp8.cu:281) — kernel-side helper/launcher: make.
- `rate_n` (src/models/museglimmer/kernels/stq_prompt_mxfp8.cu:282) — kernel-side helper/launcher: rate n.
- `frag` (src/models/museglimmer/kernels/stq_prompt_mxfp8.cu:283) — kernel-side helper/launcher: frag.
- `pack_row_mxfp8` (src/models/museglimmer/kernels/stq_prompt_mxfp8.cu:289) — kernel-side helper/launcher: pack row mxfp8.
- `stq_dequant_pair1_mxfp8_kernel` (src/models/museglimmer/kernels/stq_prompt_mxfp8.cu:313) — device kernel: stq dequant pair1 mxfp8 kernel.
- `stq_mxfp8_gemm_kernel` (src/models/museglimmer/kernels/stq_prompt_mxfp8.cu:379) — device kernel: stq mxfp8 gemm kernel.
- `stq_prompt_mxfp8_swiglu_strip_kernel` (src/models/museglimmer/kernels/stq_prompt_mxfp8.cu:671) — device kernel: stq prompt mxfp8 swiglu strip kernel.
- `ensure_mxfp8_smem` (src/models/museglimmer/kernels/stq_prompt_mxfp8.cu:698) — kernel-side helper/launcher: ensure mxfp8 smem.
- `align256` (src/models/museglimmer/kernels/stq_prompt_mxfp8.cu:708) — kernel-side helper/launcher: align256.
- `launch_dequant` (src/models/museglimmer/kernels/stq_prompt_mxfp8.cu:710) — kernel-side helper/launcher: launch dequant.
- `launch_mx_gemm` (src/models/museglimmer/kernels/stq_prompt_mxfp8.cu:754) — kernel-side helper/launcher: launch mx gemm.
- `max_strip_rows_for` (src/models/museglimmer/kernels/stq_prompt_mxfp8.cu:765) — kernel-side helper/launcher: max strip rows for.
- `run_single_mxfp8_strips` (src/models/museglimmer/kernels/stq_prompt_mxfp8.cu:773) — kernel-side helper/launcher: run single mxfp8 strips.
- `run_swiglu_mxfp8_impl` (src/models/museglimmer/kernels/stq_prompt_mxfp8.cu:787) — kernel-side helper/launcher: run swiglu mxfp8 impl.
- `stq_prompt_mxfp8_prepare_device` (src/models/museglimmer/kernels/stq_prompt_mxfp8.cu:832) — kernel-side helper/launcher: stq prompt mxfp8 prepare device.
- `stq_prompt_mxfp8_gemm` (src/models/museglimmer/kernels/stq_prompt_mxfp8.cu:834) — kernel-side helper/launcher: stq prompt mxfp8 gemm.
- `stq_prompt_mxfp8_swiglu` (src/models/museglimmer/kernels/stq_prompt_mxfp8.cu:851) — kernel-side helper/launcher: stq prompt mxfp8 swiglu.
- `stq_prompt_mxfp8_mlp` (src/models/museglimmer/kernels/stq_prompt_mxfp8.cu:866) — kernel-side helper/launcher: stq prompt mxfp8 mlp.

### src/models/museglimmer/meta.hpp (3)

- `key_u` (src/models/museglimmer/meta.hpp:14) — declaration/inline helper: key u.
- `validate_meta` (src/models/museglimmer/meta.hpp:19) — declaration/inline helper: validate meta.
- `describe_meta` (src/models/museglimmer/meta.hpp:29) — declaration/inline helper: describe meta.

### src/models/museglimmer/model.cpp (24)

- `kv_type_of` (src/models/museglimmer/model.cpp:41) — kv type of.
- `cell_bytes` (src/models/museglimmer/model.cpp:46) — cell bytes.
- `conv_bytes` (src/models/museglimmer/model.cpp:49) — conv bytes.
- `pool_cells` (src/models/museglimmer/model.cpp:58) — pool cells.
- `logits_bytes` (src/models/museglimmer/model.cpp:70) — logits bytes.
- `ring_stride` (src/models/museglimmer/model.cpp:71) — ring stride.
- `pool_fixed_bytes` (src/models/museglimmer/model.cpp:74) — pool fixed bytes.
- `pool_draft_rings` (src/models/museglimmer/model.cpp:78) — pool draft rings.
- `kv_floor_shape` (src/models/museglimmer/model.cpp:89) — kv floor shape.
- `window_workspace` (src/models/museglimmer/model.cpp:111) — window workspace.
- `device_buf` (src/models/museglimmer/model.cpp:168) — device buf.
- `norm` (src/models/museglimmer/model.cpp:177) — norm.
- `small_f32` (src/models/museglimmer/model.cpp:204) — small f32.
- `mat` (src/models/museglimmer/model.cpp:225) — mat.
- `mapped_mat` (src/models/museglimmer/model.cpp:253) — mapped mat.
- `proj_mat` (src/models/museglimmer/model.cpp:285) — proj mat.
- `shared_bytes` (src/models/museglimmer/model.cpp:320) — shared bytes.
- `plan` (src/models/museglimmer/model.cpp:327) — plan.
- `attach` (src/models/museglimmer/model.cpp:484) — attach.
- `position_bytes` (src/models/museglimmer/model.cpp:532) — position bytes.
- `pool_room` (src/models/museglimmer/model.cpp:540) — pool room.
- `vision_room` (src/models/museglimmer/model.cpp:550) — vision room.
- `plan_memory` (src/models/museglimmer/model.cpp:560) — plan memory.
- `drafter_card_bytes` (src/models/museglimmer/model.cpp:647) — drafter card bytes.

### src/models/museglimmer/model.hpp (31)

- `dense_of` (src/models/museglimmer/model.hpp:52) — declaration/inline helper: dense of.
- `desc` (src/models/museglimmer/model.hpp:67) — declaration/inline helper: desc.
- `context` (src/models/museglimmer/model.hpp:68) — declaration/inline helper: context.
- `gpu_report` (src/models/museglimmer/model.hpp:69) — declaration/inline helper: gpu report.
- `pack` (src/models/museglimmer/model.hpp:71) — declaration/inline helper: pack.
- `geo` (src/models/museglimmer/model.hpp:72) — declaration/inline helper: geo.
- `layer` (src/models/museglimmer/model.hpp:73) — declaration/inline helper: layer.
- `embedding` (src/models/museglimmer/model.hpp:74) — declaration/inline helper: embedding.
- `head` (src/models/museglimmer/model.hpp:75) — declaration/inline helper: head.
- `output_norm` (src/models/museglimmer/model.hpp:76) — declaration/inline helper: output norm.
- `kv_type` (src/models/museglimmer/model.hpp:77) — declaration/inline helper: kv type.
- `layer_kv_type` (src/models/museglimmer/model.hpp:79) — declaration/inline helper: layer kv type.
- `device` (src/models/museglimmer/model.hpp:80) — declaration/inline helper: device.
- `sessions` (src/models/museglimmer/model.hpp:81) — declaration/inline helper: sessions.
- `flags` (src/models/museglimmer/model.hpp:82) — declaration/inline helper: flags.
- `has_drafter` (src/models/museglimmer/model.hpp:84) — declaration/inline helper: has drafter.
- `drafter` (src/models/museglimmer/model.hpp:85) — declaration/inline helper: drafter.
- `shared` (src/models/museglimmer/model.hpp:87) — declaration/inline helper: shared.
- `layer_bytes` (src/models/museglimmer/model.hpp:89) — declaration/inline helper: layer bytes.
- `weight_bytes` (src/models/museglimmer/model.hpp:90) — declaration/inline helper: weight bytes.
- `window_rows` (src/models/museglimmer/model.hpp:91) — declaration/inline helper: window rows.
- `cut` (src/models/museglimmer/model.hpp:93) — declaration/inline helper: cut.
- `card_of` (src/models/museglimmer/model.hpp:94) — declaration/inline helper: card of.
- `device_of` (src/models/museglimmer/model.hpp:95) — declaration/inline helper: device of.
- `kv_pool` (src/models/museglimmer/model.hpp:97) — declaration/inline helper: kv pool.
- `kv_pool` (src/models/museglimmer/model.hpp:98) — declaration/inline helper: kv pool.
- `clear_stream` (src/models/museglimmer/model.hpp:100) — declaration/inline helper: clear stream.
- `set_least` (src/models/museglimmer/model.hpp:102) — declaration/inline helper: set least.
- `encoder` (src/models/museglimmer/model.hpp:104) — declaration/inline helper: encoder.
- `card_spare` (src/models/museglimmer/model.hpp:105) — declaration/inline helper: card spare.
- `ring_cells` (src/models/museglimmer/model.hpp:177) — declaration/inline helper: ring cells.

### src/models/museglimmer/pack.cpp (1)

- `open_pack` (src/models/museglimmer/pack.cpp:16) — open pack.

### src/models/museglimmer/pack.hpp (8)

- `shape` (src/models/museglimmer/pack.hpp:34) — declaration/inline helper: shape.
- `vocab_rows` (src/models/museglimmer/pack.hpp:45) — declaration/inline helper: vocab rows.
- `trellis` (src/models/museglimmer/pack.hpp:65) — declaration/inline helper: trellis.
- `suh` (src/models/museglimmer/pack.hpp:66) — declaration/inline helper: suh.
- `svh` (src/models/museglimmer/pack.hpp:67) — declaration/inline helper: svh.
- `find` (src/models/museglimmer/pack.hpp:76) — declaration/inline helper: find.
- `stq_pair_type` (src/models/museglimmer/pack.hpp:83) — declaration/inline helper: stq pair type.
- `stq_pair_blob_bytes` (src/models/museglimmer/pack.hpp:89) — declaration/inline helper: stq pair blob bytes.

### src/models/museglimmer/prompt.cpp (11)

- `take` (src/models/museglimmer/prompt.cpp:30) — take.
- `layout` (src/models/museglimmer/prompt.cpp:39) — layout.
- `bytes` (src/models/museglimmer/prompt.cpp:90) — bytes.
- `init` (src/models/museglimmer/prompt.cpp:110) — init.
- `park` (src/models/museglimmer/prompt.cpp:158) — park.
- `unpark` (src/models/museglimmer/prompt.cpp:165) — unpark.
- `positions` (src/models/museglimmer/prompt.cpp:183) — positions.
- `picture` (src/models/museglimmer/prompt.cpp:191) — picture.
- `chunk` (src/models/museglimmer/prompt.cpp:199) — chunk.
- `product` (src/models/museglimmer/prompt.cpp:219) — product.
- `forward` (src/models/museglimmer/prompt.cpp:240) — forward.

### src/models/museglimmer/prompt.hpp (6)

- `beside_stream` (src/models/museglimmer/prompt.hpp:52) — declaration/inline helper: beside stream.
- `taps_to` (src/models/museglimmer/prompt.hpp:58) — declaration/inline helper: taps to.
- `x_rows` (src/models/museglimmer/prompt.hpp:66) — declaration/inline helper: x rows.
- `xn_rows` (src/models/museglimmer/prompt.hpp:67) — declaration/inline helper: xn rows.
- `a4_rows` (src/models/museglimmer/prompt.hpp:68) — declaration/inline helper: a4 rows.
- `gs_rows` (src/models/museglimmer/prompt.hpp:69) — declaration/inline helper: gs rows.

### src/models/museglimmer/session.cpp (7)

- `lay_shared` (src/models/museglimmer/session.cpp:18) — lay shared.
- `lay_own` (src/models/museglimmer/session.cpp:50) — lay own.
- `attach_bytes` (src/models/museglimmer/session.cpp:66) — attach bytes.
- `later_card_bytes` (src/models/museglimmer/session.cpp:88) — later card bytes.
- `init` (src/models/museglimmer/session.cpp:100) — init.
- `init` (src/models/museglimmer/session.cpp:141) — init.
- `make_session` (src/models/museglimmer/session.cpp:236) — make session.

### src/models/museglimmer/session_decode.cpp (14)

- `decode_window` (src/models/museglimmer/session_decode.cpp:7) — decode window.
- `tree_window` (src/models/museglimmer/session_decode.cpp:45) — tree window.
- `batch_reserve` (src/models/museglimmer/session_decode.cpp:129) — batch reserve.
- `batch_stage` (src/models/museglimmer/session_decode.cpp:141) — batch stage.
- `batch_forward` (src/models/museglimmer/session_decode.cpp:151) — batch forward.
- `batch_take` (src/models/museglimmer/session_decode.cpp:161) — batch take.
- `set_logit_bias` (src/models/museglimmer/session_decode.cpp:175) — set logit bias.
- `resample_row` (src/models/museglimmer/session_decode.cpp:181) — resample row.
- `row_logprobs` (src/models/museglimmer/session_decode.cpp:191) — row logprobs.
- `info_words` (src/models/museglimmer/session_decode.cpp:200) — info words.
- `weight_map` (src/models/museglimmer/session_decode.cpp:206) — weight map.
- `set_low_memory` (src/models/museglimmer/session_decode.cpp:217) — set low memory.
- `copy_logits` (src/models/museglimmer/session_decode.cpp:222) — copy logits.
- `set_history` (src/models/museglimmer/session_decode.cpp:229) — set history.

### src/models/museglimmer/session_forward.cpp (11)

- `alloc` (src/models/museglimmer/session_forward.cpp:10) — alloc.
- `full_keys_of` (src/models/museglimmer/session_forward.cpp:13) — full keys of.
- `stage` (src/models/museglimmer/session_forward.cpp:21) — stage.
- `forward` (src/models/museglimmer/session_forward.cpp:38) — forward.
- `check` (src/models/museglimmer/session_forward.cpp:60) — check.
- `kv_segs` (src/models/museglimmer/session_forward.cpp:70) — kv segs.
- `attn_rows` (src/models/museglimmer/session_forward.cpp:83) — attn rows.
- `product` (src/models/museglimmer/session_forward.cpp:107) — product.
- `body` (src/models/museglimmer/session_forward.cpp:119) — body.
- `layers` (src/models/museglimmer/session_forward.cpp:139) — layers.
- `draw` (src/models/museglimmer/session_forward.cpp:215) — draw.

### src/models/museglimmer/session_internal.hpp (23)

- `Session` (src/models/museglimmer/session_internal.hpp:84) — declaration/inline helper: Session.
- `batch_rows` (src/models/museglimmer/session_internal.hpp:95) — declaration/inline helper: batch rows.
- `round_rows` (src/models/museglimmer/session_internal.hpp:99) — declaration/inline helper: round rows.
- `no_context` (src/models/museglimmer/session_internal.hpp:104) — declaration/inline helper: no context.
- `full_draft_windows` (src/models/museglimmer/session_internal.hpp:108) — declaration/inline helper: full draft windows.
- `batch_name` (src/models/museglimmer/session_internal.hpp:111) — declaration/inline helper: batch name.
- `batch_context` (src/models/museglimmer/session_internal.hpp:114) — declaration/inline helper: batch context.
- `batch_shared` (src/models/museglimmer/session_internal.hpp:115) — declaration/inline helper: batch shared.
- `batch_stream` (src/models/museglimmer/session_internal.hpp:116) — declaration/inline helper: batch stream.
- `batch_captured` (src/models/museglimmer/session_internal.hpp:121) — declaration/inline helper: batch captured.
- `batch_draw` (src/models/museglimmer/session_internal.hpp:123) — declaration/inline helper: batch draw.
- `reads_video` (src/models/museglimmer/session_internal.hpp:137) — declaration/inline helper: reads video.
- `prefill_embeddings` (src/models/museglimmer/session_internal.hpp:138) — declaration/inline helper: prefill embeddings.
- `max_verify_window` (src/models/museglimmer/session_internal.hpp:152) — declaration/inline helper: max verify window.
- `max_window` (src/models/museglimmer/session_internal.hpp:154) — declaration/inline helper: max window.
- `copy_drafts` (src/models/museglimmer/session_internal.hpp:156) — declaration/inline helper: copy drafts.
- `cell_format` (src/models/museglimmer/session_internal.hpp:173) — declaration/inline helper: cell format.
- `cell_bytes` (src/models/museglimmer/session_internal.hpp:177) — declaration/inline helper: cell bytes.
- `prefill_window_rows` (src/models/museglimmer/session_internal.hpp:185) — declaration/inline helper: prefill window rows.
- `prefill_beside_rows` (src/models/museglimmer/session_internal.hpp:186) — declaration/inline helper: prefill beside rows.
- `stale` (src/models/museglimmer/session_internal.hpp:190) — declaration/inline helper: stale.
- `head_rows` (src/models/museglimmer/session_internal.hpp:211) — declaration/inline helper: head rows.
- `alone` (src/models/museglimmer/session_internal.hpp:215) — declaration/inline helper: alone.

### src/models/museglimmer/session_prompt.cpp (6)

- `prefill_chunk` (src/models/museglimmer/session_prompt.cpp:14) — prefill chunk.
- `lend_encoder` (src/models/museglimmer/session_prompt.cpp:70) — lend encoder.
- `encode_image` (src/models/museglimmer/session_prompt.cpp:100) — encode image.
- `encode_video` (src/models/museglimmer/session_prompt.cpp:110) — encode video.
- `images_done` (src/models/museglimmer/session_prompt.cpp:137) — images done.
- `prefill_embeddings` (src/models/museglimmer/session_prompt.cpp:139) — prefill embeddings.

### src/models/museglimmer/session_state.cpp (9)

- `running_bytes` (src/models/museglimmer/session_state.cpp:7) — running bytes.
- `running_state` (src/models/museglimmer/session_state.cpp:18) — running state.
- `running_restored` (src/models/museglimmer/session_state.cpp:66) — running restored.
- `cells_bytes` (src/models/museglimmer/session_state.cpp:73) — cells bytes.
- `save_cells` (src/models/museglimmer/session_state.cpp:81) — save cells.
- `restore_cells` (src/models/museglimmer/session_state.cpp:114) — restore cells.
- `kv_back` (src/models/museglimmer/session_state.cpp:144) — kv back.
- `kv_trim` (src/models/museglimmer/session_state.cpp:156) — kv trim.
- `kv_pool_line` (src/models/museglimmer/session_state.cpp:171) — kv pool line.

### src/models/museglimmer/split.cpp (10)

- `card_of` (src/models/museglimmer/split.cpp:26) — card of.
- `split_spec_of` (src/models/museglimmer/split.cpp:32) — split spec of.
- `main_fixed_bytes` (src/models/museglimmer/split.cpp:66) — main fixed bytes.
- `card_fixed_bytes` (src/models/museglimmer/split.cpp:80) — card fixed bytes.
- `main_reserve` (src/models/museglimmer/split.cpp:85) — main reserve.
- `split_spec` (src/models/museglimmer/split.cpp:91) — split spec.
- `split_place` (src/models/museglimmer/split.cpp:98) — split place.
- `split_part` (src/models/museglimmer/split.cpp:111) — split part.
- `split_fit` (src/models/museglimmer/split.cpp:119) — split fit.
- `plan_split_memory` (src/models/museglimmer/split.cpp:175) — plan split memory.

### src/models/museglimmer/split.hpp (5)

- `cards` (src/models/museglimmer/split.hpp:27) — declaration/inline helper: cards.
- `split` (src/models/museglimmer/split.hpp:28) — declaration/inline helper: split.
- `begin` (src/models/museglimmer/split.hpp:29) — declaration/inline helper: begin.
- `end` (src/models/museglimmer/split.hpp:30) — declaration/inline helper: end.
- `device_of` (src/models/museglimmer/split.hpp:32) — declaration/inline helper: device of.

### src/models/museglimmer/split_blas.cpp (3)

- `shape_of` (src/models/museglimmer/split_blas.cpp:30) — shape of.
- `init` (src/models/museglimmer/split_blas.cpp:67) — init.
- `gemm` (src/models/museglimmer/split_blas.cpp:79) — gemm.

### src/models/museglimmer/split_forward.cpp (8)

- `sync` (src/models/museglimmer/split_forward.cpp:25) — sync.
- `init` (src/models/museglimmer/split_forward.cpp:35) — init.
- `split_init` (src/models/museglimmer/split_forward.cpp:102) — split init.
- `split_sync` (src/models/museglimmer/split_forward.cpp:110) — split sync.
- `split_main_body` (src/models/museglimmer/split_forward.cpp:118) — split main body.
- `split_card_body` (src/models/museglimmer/split_forward.cpp:150) — split card body.
- `split_window` (src/models/museglimmer/split_forward.cpp:179) — split window.
- `split_prompt` (src/models/museglimmer/split_forward.cpp:225) — split prompt.

### src/models/museglimmer/split_test.cpp (2)

- `check` (src/models/museglimmer/split_test.cpp:21) — test/parity/bench helper or case: check.
- `main` (src/models/museglimmer/split_test.cpp:27) — test/parity/bench driver: runs this file's checks and reports failures.

### src/models/museglimmer/vision/encoder.cpp (21)

- `align` (src/models/museglimmer/vision/encoder.cpp:28) — align.
- `mx8_bytes` (src/models/museglimmer/vision/encoder.cpp:29) — mx8 bytes.
- `planes_bytes` (src/models/museglimmer/vision/encoder.cpp:30) — planes bytes.
- `cuda_ok` (src/models/museglimmer/vision/encoder.cpp:32) — cuda ok.
- `blas_ok` (src/models/museglimmer/vision/encoder.cpp:38) — blas ok.
- `bf16f` (src/models/museglimmer/vision/encoder.cpp:44) — bf16f.
- `max_blocks` (src/models/museglimmer/vision/encoder.cpp:97) — max blocks.
- `carve` (src/models/museglimmer/vision/encoder.cpp:98) — carve.
- `drop` (src/models/museglimmer/vision/encoder.cpp:144) — drop.
- `open` (src/models/museglimmer/vision/encoder.cpp:152) — open.
- `geometry` (src/models/museglimmer/vision/encoder.cpp:177) — geometry.
- `set_lender` (src/models/museglimmer/vision/encoder.cpp:178) — set lender.
- `weights_bytes` (src/models/museglimmer/vision/encoder.cpp:181) — weights bytes.
- `region_bytes` (src/models/museglimmer/vision/encoder.cpp:182) — region bytes.
- `release` (src/models/museglimmer/vision/encoder.cpp:184) — release.
- `lay_out` (src/models/museglimmer/vision/encoder.cpp:205) — lay out.
- `region_bytes` (src/models/museglimmer/vision/encoder.cpp:249) — region bytes.
- `stage` (src/models/museglimmer/vision/encoder.cpp:256) — stage.
- `encode` (src/models/museglimmer/vision/encoder.cpp:330) — encode.
- `encode_frames` (src/models/museglimmer/vision/encoder.cpp:350) — encode frames.
- `run` (src/models/museglimmer/vision/encoder.cpp:383) — run.

### src/models/museglimmer/vision/encoder.hpp (1)

- `staged` (src/models/museglimmer/vision/encoder.hpp:34) — declaration/inline helper: staged.

### src/models/museglimmer/vision/kernels.cu (32)

- `blocks` (src/models/museglimmer/vision/kernels.cu:19) — kernel-side helper/launcher: blocks.
- `gelu_erf` (src/models/museglimmer/vision/kernels.cu:21) — kernel-side helper/launcher: gelu erf.
- `block_sum` (src/models/museglimmer/vision/kernels.cu:24) — kernel-side helper/launcher: block sum.
- `row_stats` (src/models/museglimmer/vision/kernels.cu:38) — kernel-side helper/launcher: row stats.
- `store_mx8` (src/models/museglimmer/vision/kernels.cu:51) — kernel-side helper/launcher: store mx8.
- `patch_rows_k` (src/models/museglimmer/vision/kernels.cu:68) — device kernel: patch rows k.
- `taps` (src/models/museglimmer/vision/kernels.cu:81) — kernel-side helper/launcher: taps.
- `embed_k` (src/models/museglimmer/vision/kernels.cu:93) — device kernel: embed k.
- `ln_mx8_k` (src/models/museglimmer/vision/kernels.cu:117) — device kernel: ln mx8 k.
- `ln_bf16_k` (src/models/museglimmer/vision/kernels.cu:130) — device kernel: ln bf16 k.
- `mx8_k` (src/models/museglimmer/vision/kernels.cu:139) — device kernel: mx8 k.
- `qkv_k` (src/models/museglimmer/vision/kernels.cu:150) — device kernel: qkv k.
- `mma16816` (src/models/museglimmer/vision/kernels.cu:172) — kernel-side helper/launcher: mma16816.
- `pack_half2` (src/models/museglimmer/vision/kernels.cu:182) — kernel-side helper/launcher: pack half2.
- `attention_k` (src/models/museglimmer/vision/kernels.cu:188) — device kernel: attention k.
- `bias_residual_k` (src/models/museglimmer/vision/kernels.cu:312) — device kernel: bias residual k.
- `nvfp4_bf16_k` (src/models/museglimmer/vision/kernels.cu:319) — device kernel: nvfp4 bf16 k.
- `post_pool_shuffle_k` (src/models/museglimmer/vision/kernels.cu:335) — device kernel: post pool shuffle k.
- `gelu_bf16_k` (src/models/museglimmer/vision/kernels.cu:357) — device kernel: gelu bf16 k.
- `rms_k` (src/models/museglimmer/vision/kernels.cu:362) — device kernel: rms k.
- `launch_patch_rows` (src/models/museglimmer/vision/kernels.cu:373) — kernel-side helper/launcher: launch patch rows.
- `launch_embed` (src/models/museglimmer/vision/kernels.cu:377) — kernel-side helper/launcher: launch embed.
- `launch_ln_mx8` (src/models/museglimmer/vision/kernels.cu:382) — kernel-side helper/launcher: launch ln mx8.
- `launch_ln_bf16` (src/models/museglimmer/vision/kernels.cu:387) — kernel-side helper/launcher: launch ln bf16.
- `launch_mx8` (src/models/museglimmer/vision/kernels.cu:391) — kernel-side helper/launcher: launch mx8.
- `launch_qkv` (src/models/museglimmer/vision/kernels.cu:396) — kernel-side helper/launcher: launch qkv.
- `launch_attention` (src/models/museglimmer/vision/kernels.cu:402) — kernel-side helper/launcher: launch attention.
- `launch_bias_residual` (src/models/museglimmer/vision/kernels.cu:410) — kernel-side helper/launcher: launch bias residual.
- `launch_nvfp4_bf16` (src/models/museglimmer/vision/kernels.cu:415) — kernel-side helper/launcher: launch nvfp4 bf16.
- `launch_post_pool_shuffle` (src/models/museglimmer/vision/kernels.cu:420) — kernel-side helper/launcher: launch post pool shuffle.
- `launch_gelu_bf16` (src/models/museglimmer/vision/kernels.cu:426) — kernel-side helper/launcher: launch gelu bf16.
- `launch_rms` (src/models/museglimmer/vision/kernels.cu:430) — kernel-side helper/launcher: launch rms.

### src/models/museglimmer/vision/preprocess.cpp (16)

- `tuple_hash` (src/models/museglimmer/vision/preprocess.cpp:15) — tuple hash.
- `python_set` (src/models/museglimmer/vision/preprocess.cpp:34) — python set.
- `sinc` (src/models/museglimmer/vision/preprocess.cpp:57) — sinc.
- `lanczos` (src/models/museglimmer/vision/preprocess.cpp:63) — lanczos.
- `axis` (src/models/museglimmer/vision/preprocess.cpp:75) — axis.
- `clip8` (src/models/museglimmer/vision/preprocess.cpp:113) — clip8.
- `read_geometry` (src/models/museglimmer/vision/preprocess.cpp:120) — read geometry.
- `plan_image` (src/models/museglimmer/vision/preprocess.cpp:164) — plan image.
- `plan_video` (src/models/museglimmer/vision/preprocess.cpp:193) — plan video.
- `composite_white` (src/models/museglimmer/vision/preprocess.cpp:195) — composite white.
- `resize_lanczos` (src/models/museglimmer/vision/preprocess.cpp:211) — resize lanczos.
- `patch_rows` (src/models/museglimmer/vision/preprocess.cpp:250) — patch rows.
- `window_order` (src/models/museglimmer/vision/preprocess.cpp:268) — window order.
- `sample_rate` (src/models/museglimmer/vision/preprocess.cpp:284) — sample rate.
- `sample_frames` (src/models/museglimmer/vision/preprocess.cpp:286) — sample frames.
- `group_label` (src/models/museglimmer/vision/preprocess.cpp:304) — group label.

### src/models/museglimmer/vision/vision.hpp (8)

- `head_dim` (src/models/museglimmer/vision/vision.hpp:33) — declaration/inline helper: head dim.
- `cell` (src/models/museglimmer/vision/vision.hpp:34) — declaration/inline helper: cell.
- `video_cell` (src/models/museglimmer/vision/vision.hpp:35) — declaration/inline helper: video cell.
- `max_patches` (src/models/museglimmer/vision/vision.hpp:37) — declaration/inline helper: max patches.
- `w` (src/models/museglimmer/vision/vision.hpp:47) — declaration/inline helper: w.
- `h` (src/models/museglimmer/vision/vision.hpp:48) — declaration/inline helper: h.
- `cells` (src/models/museglimmer/vision/vision.hpp:49) — declaration/inline helper: cells.
- `patches` (src/models/museglimmer/vision/vision.hpp:50) — declaration/inline helper: patches.

### src/models/museglimmer/vision/vision_parity.cpp (4)

- `save_npy` (src/models/museglimmer/vision/vision_parity.cpp:27) — test/parity/bench helper or case: save npy.
- `slurp` (src/models/museglimmer/vision/vision_parity.cpp:41) — test/parity/bench helper or case: slurp.
- `load_frames` (src/models/museglimmer/vision/vision_parity.cpp:47) — test/parity/bench helper or case: load frames.
- `main` (src/models/museglimmer/vision/vision_parity.cpp:71) — test/parity/bench driver: runs this file's checks and reports failures.

### src/models/museglimmer/vision/vision_test.cpp (2)

- `synth` (src/models/museglimmer/vision/vision_test.cpp:17) — test/parity/bench helper or case: synth.
- `main` (src/models/museglimmer/vision/vision_test.cpp:34) — test/parity/bench driver: runs this file's checks and reports failures.

## ernie55 (492)


### include/basalt/models/ernie55/cache_layout.hpp (3)

- `hca_row_bytes` (include/basalt/models/ernie55/cache_layout.hpp:43) — declaration/inline helper: hca row bytes.
- `dsa_row_bytes` (include/basalt/models/ernie55/cache_layout.hpp:47) — declaration/inline helper: dsa row bytes.
- `idx_row_bytes` (include/basalt/models/ernie55/cache_layout.hpp:51) — declaration/inline helper: idx row bytes.

### include/basalt/models/ernie55/kernels.hpp (1)

- `attn_splits` (include/basalt/models/ernie55/kernels.hpp:139) — declaration/inline helper: attn splits.

### src/models/ernie55/adapter.cpp (15)

- `arch` (src/models/ernie55/adapter.cpp:24) — arch.
- `validate` (src/models/ernie55/adapter.cpp:26) — validate.
- `describe` (src/models/ernie55/adapter.cpp:27) — describe.
- `make_model` (src/models/ernie55/adapter.cpp:28) — make model.
- `tokenizer_spec` (src/models/ernie55/adapter.cpp:30) — tokenizer spec.
- `shipped_profiles` (src/models/ernie55/adapter.cpp:32) — shipped profiles.
- `tool_form` (src/models/ernie55/adapter.cpp:38) — tool form.
- `reply_form` (src/models/ernie55/adapter.cpp:56) — reply form.
- `pretokenizer` (src/models/ernie55/adapter.cpp:63) — pretokenizer.
- `gpu_modes` (src/models/ernie55/adapter.cpp:64) — gpu modes.
- `max_slots` (src/models/ernie55/adapter.cpp:65) — max slots.
- `parse_flag` (src/models/ernie55/adapter.cpp:67) — parse flag.
- `finish_flags` (src/models/ernie55/adapter.cpp:99) — finish flags.
- `token_names` (src/models/ernie55/adapter.cpp:132) — token names.
- `make_adapter` (src/models/ernie55/adapter.cpp:142) — make adapter.

### src/models/ernie55/context_policy.hpp (7)

- `cache_format` (src/models/ernie55/context_policy.hpp:15) — declaration/inline helper: cache format.
- `dsa_bytes_per_position` (src/models/ernie55/context_policy.hpp:22) — declaration/inline helper: dsa bytes per position.
- `bytes_per_position` (src/models/ernie55/context_policy.hpp:28) — declaration/inline helper: bytes per position.
- `startup_kv_bytes` (src/models/ernie55/context_policy.hpp:38) — declaration/inline helper: startup kv bytes.
- `split_ceiling` (src/models/ernie55/context_policy.hpp:50) — declaration/inline helper: split ceiling.
- `plan_context` (src/models/ernie55/context_policy.hpp:68) — declaration/inline helper: plan context.
- `plan_tier_reserve` (src/models/ernie55/context_policy.hpp:102) — declaration/inline helper: plan tier reserve.

### src/models/ernie55/context_policy_test.cpp (2)

- `check` (src/models/ernie55/context_policy_test.cpp:11) — test/parity/bench helper or case: check.
- `main` (src/models/ernie55/context_policy_test.cpp:20) — test/parity/bench driver: runs this file's checks and reports failures.

### src/models/ernie55/dspark.cpp (32)

- `bf16_to_f32` (src/models/ernie55/dspark.cpp:49) — bf16 to f32.
- `ck` (src/models/ernie55/dspark.cpp:56) — ck.
- `dalloc` (src/models/ernie55/dspark.cpp:62) — dalloc.
- `dfree` (src/models/ernie55/dspark.cpp:69) — dfree.
- `init` (src/models/ernie55/dspark.cpp:91) — init.
- `lookup` (src/models/ernie55/dspark.cpp:101) — lookup.
- `alloc_victim` (src/models/ernie55/dspark.cpp:109) — alloc victim.
- `experts_data` (src/models/ernie55/dspark.cpp:141) — experts data.
- `req` (src/models/ernie55/dspark.cpp:258) — req.
- `req` (src/models/ernie55/dspark.cpp:267) — req.
- `matmul_q8_on` (src/models/ernie55/dspark.cpp:271) — matmul q8 on.
- `matmul_f32_on` (src/models/ernie55/dspark.cpp:277) — matmul f32 on.
- `begin_stage` (src/models/ernie55/dspark.cpp:283) — begin stage.
- `hint_stage` (src/models/ernie55/dspark.cpp:291) — hint stage.
- `warm_next` (src/models/ernie55/dspark.cpp:308) — warm next.
- `run_stage_experts` (src/models/ernie55/dspark.cpp:327) — run stage experts.
- `ErnieDsparkDrafter` (src/models/ernie55/dspark.cpp:487) — Ernie Dspark Drafter.
- `plan_load` (src/models/ernie55/dspark.cpp:490) — plan load.
- `device_weight_bytes` (src/models/ernie55/dspark.cpp:746) — device weight bytes.
- `open_window` (src/models/ernie55/dspark.cpp:765) — open window.
- `feature_slot` (src/models/ernie55/dspark.cpp:770) — feature slot.
- `feature_floats` (src/models/ernie55/dspark.cpp:776) — feature floats.
- `block_size` (src/models/ernie55/dspark.cpp:777) — block size.
- `n_stages` (src/models/ernie55/dspark.cpp:778) — n stages.
- `device_bytes` (src/models/ernie55/dspark.cpp:779) — device bytes.
- `host_bytes` (src/models/ernie55/dspark.cpp:780) — host bytes.
- `forget_from` (src/models/ernie55/dspark.cpp:784) — forget from.
- `reset` (src/models/ernie55/dspark.cpp:795) — reset.
- `inject_device` (src/models/ernie55/dspark.cpp:806) — inject device.
- `draft_begin` (src/models/ernie55/dspark.cpp:845) — draft begin.
- `draft_end` (src/models/ernie55/dspark.cpp:1073) — draft end.
- `draft` (src/models/ernie55/dspark.cpp:1134) — draft.

### src/models/ernie55/kernels/dspark.cu (20)

- `warp_sum` (src/models/ernie55/kernels/dspark.cu:28) — kernel-side helper/launcher: warp sum.
- `warp_max` (src/models/ernie55/kernels/dspark.cu:34) — kernel-side helper/launcher: warp max.
- `warp_argmax` (src/models/ernie55/kernels/dspark.cu:40) — kernel-side helper/launcher: warp argmax.
- `rotate_pair` (src/models/ernie55/kernels/dspark.cu:52) — kernel-side helper/launcher: rotate pair.
- `mhc_stream_mean_kernel` (src/models/ernie55/kernels/dspark.cu:63) — device kernel: mhc stream mean kernel.
- `dspark_kv_ctx_store_kernel` (src/models/ernie55/kernels/dspark.cu:73) — device kernel: dspark kv ctx store kernel.
- `dspark_swa_block_attn_kernel` (src/models/ernie55/kernels/dspark.cu:116) — device kernel: dspark swa block attn kernel.
- `dspark_markov_multimax_argmax_p1` (src/models/ernie55/kernels/dspark.cu:205) — kernel-side helper/launcher: dspark markov multimax argmax p1.
- `dspark_markov_multimax_argmax_p2` (src/models/ernie55/kernels/dspark.cu:251) — kernel-side helper/launcher: dspark markov multimax argmax p2.
- `dspark_confidence_kernel` (src/models/ernie55/kernels/dspark.cu:274) — device kernel: dspark confidence kernel.
- `dspark_conf_h_kernel` (src/models/ernie55/kernels/dspark.cu:294) — device kernel: dspark conf h kernel.
- `q8_0_row_dot` (src/models/ernie55/kernels/dspark.cu:314) — kernel-side helper/launcher: q8 0 row dot.
- `dspark_markov_q8_multimax_argmax_p1` (src/models/ernie55/kernels/dspark.cu:332) — kernel-side helper/launcher: dspark markov q8 multimax argmax p1.
- `mhc_stream_mean` (src/models/ernie55/kernels/dspark.cu:444) — kernel-side helper/launcher: mhc stream mean.
- `dspark_kv_ctx_store` (src/models/ernie55/kernels/dspark.cu:450) — kernel-side helper/launcher: dspark kv ctx store.
- `dspark_swa_block_attn` (src/models/ernie55/kernels/dspark.cu:458) — kernel-side helper/launcher: dspark swa block attn.
- `dspark_markov_multimax_argmax` (src/models/ernie55/kernels/dspark.cu:469) — kernel-side helper/launcher: dspark markov multimax argmax.
- `dspark_confidence` (src/models/ernie55/kernels/dspark.cu:478) — kernel-side helper/launcher: dspark confidence.
- `dspark_conf_h` (src/models/ernie55/kernels/dspark.cu:484) — kernel-side helper/launcher: dspark conf h.
- `dspark_markov_q8_multimax_argmax` (src/models/ernie55/kernels/dspark.cu:490) — kernel-side helper/launcher: dspark markov q8 multimax argmax.

### src/models/ernie55/kernels/dspark_parity.cpp (7)

- `check_err` (src/models/ernie55/kernels/dspark_parity.cpp:20) — test/parity/bench helper or case: check err.
- `test_mhc_stream_mean` (src/models/ernie55/kernels/dspark_parity.cpp:29) — test/parity/bench helper or case: test mhc stream mean.
- `test_dspark_ctx_and_swa_attn` (src/models/ernie55/kernels/dspark_parity.cpp:59) — test/parity/bench helper or case: test dspark ctx and swa attn.
- `test_markov_multimax_argmax_and_conf` (src/models/ernie55/kernels/dspark_parity.cpp:168) — test/parity/bench helper or case: test markov multimax argmax and conf.
- `quantize_q8_0_rows` (src/models/ernie55/kernels/dspark_parity.cpp:243) — test/parity/bench helper or case: quantize q8 0 rows.
- `test_conf_h_and_fused_markov` (src/models/ernie55/kernels/dspark_parity.cpp:267) — test/parity/bench helper or case: test conf h and fused markov.
- `main` (src/models/ernie55/kernels/dspark_parity.cpp:360) — test/parity/bench driver: runs this file's checks and reports failures.

### src/models/ernie55/kernels/hca.cu (40)

- `warp_sum` (src/models/ernie55/kernels/hca.cu:33) — kernel-side helper/launcher: warp sum.
- `warp_max` (src/models/ernie55/kernels/hca.cu:39) — kernel-side helper/launcher: warp max.
- `rotate_pair` (src/models/ernie55/kernels/hca.cu:45) — kernel-side helper/launcher: rotate pair.
- `store_hca_row` (src/models/ernie55/kernels/hca.cu:57) — kernel-side helper/launcher: store hca row.
- `load_hca_elem` (src/models/ernie55/kernels/hca.cu:91) — kernel-side helper/launcher: load hca elem.
- `hca_q_norm_rope_warp` (src/models/ernie55/kernels/hca.cu:111) — kernel-side helper/launcher: hca q norm rope warp.
- `hca_q_norm_rope_kernel` (src/models/ernie55/kernels/hca.cu:129) — device kernel: hca q norm rope kernel.
- `hca_inv_rope_kernel` (src/models/ernie55/kernels/hca.cu:139) — device kernel: hca inv rope kernel.
- `hca_kv_norm_rope_kernel` (src/models/ernie55/kernels/hca.cu:152) — device kernel: hca kv norm rope kernel.
- `hca_win_commit_kernel` (src/models/ernie55/kernels/hca.cu:190) — device kernel: hca win commit kernel.
- `hca_kv_store_kernel` (src/models/ernie55/kernels/hca.cu:203) — device kernel: hca kv store kernel.
- `hca_compress_blocks_kernel` (src/models/ernie55/kernels/hca.cu:242) — device kernel: hca compress blocks kernel.
- `hca_compress_kernel` (src/models/ernie55/kernels/hca.cu:290) — device kernel: hca compress kernel.
- `hca_attention_kernel` (src/models/ernie55/kernels/hca.cu:347) — device kernel: hca attention kernel.
- `hca_attention_gqa512_kernel` (src/models/ernie55/kernels/hca.cu:430) — device kernel: hca attention gqa512 kernel.
- `mma512_smem` (src/models/ernie55/kernels/hca.cu:549) — kernel-side helper/launcher: mma512 smem.
- `fetch_row8` (src/models/ernie55/kernels/hca.cu:572) — kernel-side helper/launcher: fetch row8.
- `fetch_f32_8` (src/models/ernie55/kernels/hca.cu:588) — kernel-side helper/launcher: fetch f32 8.
- `hca_attention_mma512_kernel` (src/models/ernie55/kernels/hca.cu:602) — device kernel: hca attention mma512 kernel.
- `hca_q_rope` (src/models/ernie55/kernels/hca.cu:779) — kernel-side helper/launcher: hca q rope.
- `hca_inv_rope` (src/models/ernie55/kernels/hca.cu:786) — kernel-side helper/launcher: hca inv rope.
- `hca_kv_norm_rope` (src/models/ernie55/kernels/hca.cu:792) — kernel-side helper/launcher: hca kv norm rope.
- `hca_win_commit` (src/models/ernie55/kernels/hca.cu:800) — kernel-side helper/launcher: hca win commit.
- `hca_kv_store_window` (src/models/ernie55/kernels/hca.cu:811) — kernel-side helper/launcher: hca kv store window.
- `hca_compress` (src/models/ernie55/kernels/hca.cu:821) — kernel-side helper/launcher: hca compress.
- `hca_attention` (src/models/ernie55/kernels/hca.cu:855) — kernel-side helper/launcher: hca attention.
- `attn_partial_store` (src/models/ernie55/kernels/hca.cu:900) — kernel-side helper/launcher: attn partial store.
- `hca_attention_split_kernel` (src/models/ernie55/kernels/hca.cu:911) — device kernel: hca attention split kernel.
- `hca_attention_split_fp8_kernel` (src/models/ernie55/kernels/hca.cu:987) — device kernel: hca attention split fp8 kernel.
- `attn_split_combine_kernel` (src/models/ernie55/kernels/hca.cu:1124) — device kernel: attn split combine kernel.
- `split_mma512_smem` (src/models/ernie55/kernels/hca.cu:1153) — kernel-side helper/launcher: split mma512 smem.
- `hca_attention_split_mma512_kernel` (src/models/ernie55/kernels/hca.cu:1159) — device kernel: hca attention split mma512 kernel.
- `hca_attention_split_prepare` (src/models/ernie55/kernels/hca.cu:1367) — kernel-side helper/launcher: hca attention split prepare.
- `hca_attention_split` (src/models/ernie55/kernels/hca.cu:1378) — kernel-side helper/launcher: hca attention split.
- `hca_qkv_rope_commit_kernel` (src/models/ernie55/kernels/hca.cu:1432) — device kernel: hca qkv rope commit kernel.
- `div_approx_ftz` (src/models/ernie55/kernels/hca.cu:1478) — kernel-side helper/launcher: div approx ftz.
- `q8_quant_fm` (src/models/ernie55/kernels/hca.cu:1487) — kernel-side helper/launcher: q8 quant fm.
- `hca_post_rope_q8_kernel` (src/models/ernie55/kernels/hca.cu:1501) — device kernel: hca post rope q8 kernel.
- `hca_qkv_rope_commit` (src/models/ernie55/kernels/hca.cu:1530) — kernel-side helper/launcher: hca qkv rope commit.
- `hca_post_rope_q8` (src/models/ernie55/kernels/hca.cu:1541) — kernel-side helper/launcher: hca post rope q8.

### src/models/ernie55/kernels/kernels_parity.cpp (27)

- `DevBuf` (src/models/ernie55/kernels/kernels_parity.cpp:51) — test/parity/bench helper or case: Dev Buf.
- `upload` (src/models/ernie55/kernels/kernels_parity.cpp:59) — test/parity/bench helper or case: upload.
- `upload` (src/models/ernie55/kernels/kernels_parity.cpp:60) — test/parity/bench helper or case: upload.
- `download` (src/models/ernie55/kernels/kernels_parity.cpp:61) — test/parity/bench helper or case: download.
- `zero` (src/models/ernie55/kernels/kernels_parity.cpp:64) — test/parity/bench helper or case: zero.
- `rand_vec` (src/models/ernie55/kernels/kernels_parity.cpp:69) — test/parity/bench helper or case: rand vec.
- `max_abs_err` (src/models/ernie55/kernels/kernels_parity.cpp:77) — test/parity/bench helper or case: max abs err.
- `rel_l2_err` (src/models/ernie55/kernels/kernels_parity.cpp:83) — test/parity/bench helper or case: rel l2 err.
- `check_tol` (src/models/ernie55/kernels/kernels_parity.cpp:95) — test/parity/bench helper or case: check tol.
- `quantize_q8_0` (src/models/ernie55/kernels/kernels_parity.cpp:104) — test/parity/bench helper or case: quantize q8 0.
- `dequantize_q8_0` (src/models/ernie55/kernels/kernels_parity.cpp:126) — test/parity/bench helper or case: dequantize q8 0.
- `test_mhc` (src/models/ernie55/kernels/kernels_parity.cpp:145) — test/parity/bench helper or case: test mhc.
- `test_elementwise_and_router` (src/models/ernie55/kernels/kernels_parity.cpp:264) — test/parity/bench helper or case: test elementwise and router.
- `test_hca` (src/models/ernie55/kernels/kernels_parity.cpp:417) — test/parity/bench helper or case: test hca.
- `test_mla_dsa` (src/models/ernie55/kernels/kernels_parity.cpp:555) — test/parity/bench helper or case: test mla dsa.
- `test_dsa_split` (src/models/ernie55/kernels/kernels_parity.cpp:686) — test/parity/bench helper or case: test dsa split.
- `same_bits` (src/models/ernie55/kernels/kernels_parity.cpp:748) — test/parity/bench helper or case: same bits.
- `check_bits` (src/models/ernie55/kernels/kernels_parity.cpp:756) — test/parity/bench helper or case: check bits.
- `test_fused` (src/models/ernie55/kernels/kernels_parity.cpp:761) — test/parity/bench helper or case: test fused.
- `test_prefill_fast_kernels` (src/models/ernie55/kernels/kernels_parity.cpp:1032) — test/parity/bench helper or case: test prefill fast kernels.
- `e4m3_code_f64` (src/models/ernie55/kernels/kernels_parity.cpp:1332) — test/parity/bench helper or case: e4m3 code f64.
- `test_hca_mma512` (src/models/ernie55/kernels/kernels_parity.cpp:1339) — test/parity/bench helper or case: test hca mma512.
- `test_dsa_preabsorbed_mma512` (src/models/ernie55/kernels/kernels_parity.cpp:1480) — test/parity/bench helper or case: test dsa preabsorbed mma512.
- `test_dsa_indexer_batched128` (src/models/ernie55/kernels/kernels_parity.cpp:1610) — test/parity/bench helper or case: test dsa indexer batched128.
- `test_mhc_prefill` (src/models/ernie55/kernels/kernels_parity.cpp:1765) — test/parity/bench helper or case: test mhc prefill.
- `test_long_ctx_decode_kernels` (src/models/ernie55/kernels/kernels_parity.cpp:1795) — test/parity/bench helper or case: test long ctx decode kernels.
- `main` (src/models/ernie55/kernels/kernels_parity.cpp:2074) — test/parity/bench driver: runs this file's checks and reports failures.

### src/models/ernie55/kernels/mla_dsa.cu (60)

- `warp_sum` (src/models/ernie55/kernels/mla_dsa.cu:39) — kernel-side helper/launcher: warp sum.
- `warp_max` (src/models/ernie55/kernels/mla_dsa.cu:45) — kernel-side helper/launcher: warp max.
- `rotate_pair` (src/models/ernie55/kernels/mla_dsa.cu:51) — kernel-side helper/launcher: rotate pair.
- `quant_e2m1` (src/models/ernie55/kernels/mla_dsa.cu:60) — kernel-side helper/launcher: quant e2m1.
- `dsa_q_rope_kernel` (src/models/ernie55/kernels/mla_dsa.cu:74) — device kernel: dsa q rope kernel.
- `dsa_kv_store_kernel` (src/models/ernie55/kernels/mla_dsa.cu:89) — device kernel: dsa kv store kernel.
- `neox_partial_rope_kernel` (src/models/ernie55/kernels/mla_dsa.cu:160) — device kernel: neox partial rope kernel.
- `store_idx_k_kernel` (src/models/ernie55/kernels/mla_dsa.cu:175) — device kernel: store idx k kernel.
- `load_idx_k_elem` (src/models/ernie55/kernels/mla_dsa.cu:212) — kernel-side helper/launcher: load idx k elem.
- `dsa_indexer_score_fast128_kernel` (src/models/ernie55/kernels/mla_dsa.cu:227) — device kernel: dsa indexer score fast128 kernel.
- `swiz_idx128` (src/models/ernie55/kernels/mla_dsa.cu:310) — kernel-side helper/launcher: swiz idx128.
- `ldsm4_idx` (src/models/ernie55/kernels/mla_dsa.cu:315) — kernel-side helper/launcher: ldsm4 idx.
- `mma16816_bf16` (src/models/ernie55/kernels/mla_dsa.cu:319) — kernel-side helper/launcher: mma16816 bf16.
- `ldsm4_idx` (src/models/ernie55/kernels/mla_dsa.cu:323) — kernel-side helper/launcher: ldsm4 idx.
- `mma16816_bf16` (src/models/ernie55/kernels/mla_dsa.cu:329) — kernel-side helper/launcher: mma16816 bf16.
- `f8_to_bf16x8` (src/models/ernie55/kernels/mla_dsa.cu:337) — kernel-side helper/launcher: f8 to bf16x8.
- `dsa_indexer_score_tc128_kernel` (src/models/ernie55/kernels/mla_dsa.cu:346) — device kernel: dsa indexer score tc128 kernel.
- `dsa_indexer_score_kernel` (src/models/ernie55/kernels/mla_dsa.cu:506) — device kernel: dsa indexer score kernel.
- `fp32_to_ordered` (src/models/ernie55/kernels/mla_dsa.cu:538) — kernel-side helper/launcher: fp32 to ordered.
- `dsa_indexer_select_cached_kernel` (src/models/ernie55/kernels/mla_dsa.cu:549) — device kernel: dsa indexer select cached kernel.
- `sel_state_at` (src/models/ernie55/kernels/mla_dsa.cu:752) — kernel-side helper/launcher: sel state at.
- `sel_block_range` (src/models/ernie55/kernels/mla_dsa.cu:756) — kernel-side helper/launcher: sel block range.
- `dsa_sel_init_kernel` (src/models/ernie55/kernels/mla_dsa.cu:762) — device kernel: dsa sel init kernel.
- `dsa_sel_hist_pass_kernel` (src/models/ernie55/kernels/mla_dsa.cu:792) — device kernel: dsa sel hist pass kernel.
- `dsa_sel_pick_bin_kernel` (src/models/ernie55/kernels/mla_dsa.cu:859) — device kernel: dsa sel pick bin kernel.
- `dsa_sel_count_kernel` (src/models/ernie55/kernels/mla_dsa.cu:903) — device kernel: dsa sel count kernel.
- `dsa_sel_prefix_kernel` (src/models/ernie55/kernels/mla_dsa.cu:974) — device kernel: dsa sel prefix kernel.
- `dsa_sel_emit_kernel` (src/models/ernie55/kernels/mla_dsa.cu:993) — device kernel: dsa sel emit kernel.
- `q8_0_row_dot` (src/models/ernie55/kernels/mla_dsa.cu:1085) — kernel-side helper/launcher: q8 0 row dot.
- `load_dsa_kv_row` (src/models/ernie55/kernels/mla_dsa.cu:1100) — kernel-side helper/launcher: load dsa kv row.
- `dsa_mla_attention_kernel` (src/models/ernie55/kernels/mla_dsa.cu:1124) — device kernel: dsa mla attention kernel.
- `dsa_mla_attention_gqa512_kernel` (src/models/ernie55/kernels/mla_dsa.cu:1212) — device kernel: dsa mla attention gqa512 kernel.
- `dequant_q8_0_to_f16_kernel` (src/models/ernie55/kernels/mla_dsa.cu:1357) — device kernel: dequant q8 0 to f16 kernel.
- `dsa_pack_q_nope_f16_kernel` (src/models/ernie55/kernels/mla_dsa.cu:1369) — device kernel: dsa pack q nope f16 kernel.
- `dsa_mla_attention_preabsorbed_gqa512_kernel` (src/models/ernie55/kernels/mla_dsa.cu:1382) — device kernel: dsa mla attention preabsorbed gqa512 kernel.
- `dsa_mma512_smem` (src/models/ernie55/kernels/mla_dsa.cu:1500) — kernel-side helper/launcher: dsa mma512 smem.
- `dsa_fetch_row8` (src/models/ernie55/kernels/mla_dsa.cu:1520) — kernel-side helper/launcher: dsa fetch row8.
- `dsa_mla_attention_preabsorbed_mma512_kernel` (src/models/ernie55/kernels/mla_dsa.cu:1536) — device kernel: dsa mla attention preabsorbed mma512 kernel.
- `dsa_dequant_idx_k_bf16_kernel` (src/models/ernie55/kernels/mla_dsa.cu:1713) — device kernel: dsa dequant idx k bf16 kernel.
- `dsa_indexer_reduce_tile_kernel` (src/models/ernie55/kernels/mla_dsa.cu:1734) — device kernel: dsa indexer reduce tile kernel.
- `dsa_qkv_rope_and_store` (src/models/ernie55/kernels/mla_dsa.cu:1763) — kernel-side helper/launcher: dsa qkv rope and store.
- `dsa_indexer_prepare` (src/models/ernie55/kernels/mla_dsa.cu:1774) — kernel-side helper/launcher: dsa indexer prepare.
- `dsa_indexer_select_workspace_bytes` (src/models/ernie55/kernels/mla_dsa.cu:1792) — kernel-side helper/launcher: dsa indexer select workspace bytes.
- `dsa_indexer_select_cached` (src/models/ernie55/kernels/mla_dsa.cu:1796) — kernel-side helper/launcher: dsa indexer select cached.
- `dsa_indexer_topk_merge` (src/models/ernie55/kernels/mla_dsa.cu:1826) — kernel-side helper/launcher: dsa indexer topk merge.
- `dsa_dequant_idx_k_bf16` (src/models/ernie55/kernels/mla_dsa.cu:1857) — kernel-side helper/launcher: dsa dequant idx k bf16.
- `dsa_indexer_reduce_tile` (src/models/ernie55/kernels/mla_dsa.cu:1863) — kernel-side helper/launcher: dsa indexer reduce tile.
- `dsa_mla_attention` (src/models/ernie55/kernels/mla_dsa.cu:1871) — kernel-side helper/launcher: dsa mla attention.
- `dequant_q8_0_to_f16` (src/models/ernie55/kernels/mla_dsa.cu:1893) — kernel-side helper/launcher: dequant q8 0 to f16.
- `dsa_pack_q_nope_f16` (src/models/ernie55/kernels/mla_dsa.cu:1899) — kernel-side helper/launcher: dsa pack q nope f16.
- `dsa_mla_attention_preabsorbed` (src/models/ernie55/kernels/mla_dsa.cu:1906) — kernel-side helper/launcher: dsa mla attention preabsorbed.
- `dsa_absorb_kernel` (src/models/ernie55/kernels/mla_dsa.cu:1946) — device kernel: dsa absorb kernel.
- `dsa_attention_split_kernel` (src/models/ernie55/kernels/mla_dsa.cu:1972) — device kernel: dsa attention split kernel.
- `dsa_attention_split_fp8_kernel` (src/models/ernie55/kernels/mla_dsa.cu:2068) — device kernel: dsa attention split fp8 kernel.
- `dsa_absorb4_kernel` (src/models/ernie55/kernels/mla_dsa.cu:2193) — device kernel: dsa absorb4 kernel.
- `dsa_split_combine_kernel` (src/models/ernie55/kernels/mla_dsa.cu:2227) — device kernel: dsa split combine kernel.
- `dsa_absorb_multi_kernel` (src/models/ernie55/kernels/mla_dsa.cu:2268) — device kernel: dsa absorb multi kernel.
- `dsa_split_reduce_kernel` (src/models/ernie55/kernels/mla_dsa.cu:2316) — device kernel: dsa split reduce kernel.
- `dsa_uv_multi_kernel` (src/models/ernie55/kernels/mla_dsa.cu:2344) — device kernel: dsa uv multi kernel.
- `dsa_mla_attention_split` (src/models/ernie55/kernels/mla_dsa.cu:2393) — kernel-side helper/launcher: dsa mla attention split.

### src/models/ernie55/kernels/ops.cu (74)

- `yarn_corr_dim` (src/models/ernie55/kernels/ops.cu:28) — kernel-side helper/launcher: yarn corr dim.
- `make_rope_table` (src/models/ernie55/kernels/ops.cu:34) — kernel-side helper/launcher: make rope table.
- `rope_table_plain` (src/models/ernie55/kernels/ops.cu:57) — kernel-side helper/launcher: rope table plain.
- `rope_table_yarn` (src/models/ernie55/kernels/ops.cu:59) — kernel-side helper/launcher: rope table yarn.
- `warp_sum` (src/models/ernie55/kernels/ops.cu:72) — kernel-side helper/launcher: warp sum.
- `block_sum` (src/models/ernie55/kernels/ops.cu:78) — kernel-side helper/launcher: block sum.
- `sigmoidf_ieee` (src/models/ernie55/kernels/ops.cu:89) — kernel-side helper/launcher: sigmoidf ieee.
- `mhc_partial_kernel` (src/models/ernie55/kernels/ops.cu:93) — device kernel: mhc partial kernel.
- `mhc_coef_ernie_kernel` (src/models/ernie55/kernels/ops.cu:122) — device kernel: mhc coef ernie kernel.
- `mhc_mixes_prefill_kernel` (src/models/ernie55/kernels/ops.cu:182) — device kernel: mhc mixes prefill kernel.
- `mhc_contract_coef_kernel` (src/models/ernie55/kernels/ops.cu:302) — device kernel: mhc contract coef kernel.
- `mhc_pre_kernel` (src/models/ernie55/kernels/ops.cu:318) — device kernel: mhc pre kernel.
- `mhc_post_kernel` (src/models/ernie55/kernels/ops.cu:339) — device kernel: mhc post kernel.
- `broadcast_streams_kernel` (src/models/ernie55/kernels/ops.cu:372) — device kernel: broadcast streams kernel.
- `relu_nan` (src/models/ernie55/kernels/ops.cu:384) — kernel-side helper/launcher: relu nan.
- `multimax_kernel` (src/models/ernie55/kernels/ops.cu:386) — device kernel: multimax kernel.
- `situ_glu_kernel` (src/models/ernie55/kernels/ops.cu:405) — device kernel: situ glu kernel.
- `put_words_kernel` (src/models/ernie55/kernels/ops.cu:422) — device kernel: put words kernel.
- `wait_word_mark_kernel` (src/models/ernie55/kernels/ops.cu:426) — device kernel: wait word mark kernel.
- `l2_read_ahead_block` (src/models/ernie55/kernels/ops.cu:437) — kernel-side helper/launcher: l2 read ahead block.
- `l2_read_ahead_kernel` (src/models/ernie55/kernels/ops.cu:466) — device kernel: l2 read ahead kernel.
- `bf16_widen_kernel` (src/models/ernie55/kernels/ops.cu:470) — device kernel: bf16 widen kernel.
- `split_sigmoid_route_kernel` (src/models/ernie55/kernels/ops.cu:475) — device kernel: split sigmoid route kernel.
- `split_sigmoid_route_sort_kernel` (src/models/ernie55/kernels/ops.cu:623) — device kernel: split sigmoid route sort kernel.
- `vha_postmix_kernel` (src/models/ernie55/kernels/ops.cu:675) — device kernel: vha postmix kernel.
- `sigmoid_gate_mul_kernel` (src/models/ernie55/kernels/ops.cu:695) — device kernel: sigmoid gate mul kernel.
- `layernorm_kernel` (src/models/ernie55/kernels/ops.cu:701) — device kernel: layernorm kernel.
- `hadamard_128_kernel` (src/models/ernie55/kernels/ops.cu:734) — device kernel: hadamard 128 kernel.
- `weighted_sum_kernel` (src/models/ernie55/kernels/ops.cu:753) — device kernel: weighted sum kernel.
- `add_f32_kernel` (src/models/ernie55/kernels/ops.cu:769) — device kernel: add f32 kernel.
- `weighted_sum_mapped_kernel` (src/models/ernie55/kernels/ops.cu:775) — device kernel: weighted sum mapped kernel.
- `hca_group_split_kernel` (src/models/ernie55/kernels/ops.cu:791) — device kernel: hca group split kernel.
- `hca_group_merge_kernel` (src/models/ernie55/kernels/ops.cu:798) — device kernel: hca group merge kernel.
- `mhc_workspace_bytes` (src/models/ernie55/kernels/ops.cu:807) — kernel-side helper/launcher: mhc workspace bytes.
- `mhc_mixes` (src/models/ernie55/kernels/ops.cu:811) — kernel-side helper/launcher: mhc mixes.
- `mhc_pre` (src/models/ernie55/kernels/ops.cu:827) — kernel-side helper/launcher: mhc pre.
- `mhc_post` (src/models/ernie55/kernels/ops.cu:833) — kernel-side helper/launcher: mhc post.
- `mhc_contract` (src/models/ernie55/kernels/ops.cu:840) — kernel-side helper/launcher: mhc contract.
- `broadcast_streams` (src/models/ernie55/kernels/ops.cu:851) — kernel-side helper/launcher: broadcast streams.
- `multimax_f32` (src/models/ernie55/kernels/ops.cu:855) — kernel-side helper/launcher: multimax f32.
- `situ_glu_f32` (src/models/ernie55/kernels/ops.cu:861) — kernel-side helper/launcher: situ glu f32.
- `put_words` (src/models/ernie55/kernels/ops.cu:869) — kernel-side helper/launcher: put words.
- `wait_word_mark` (src/models/ernie55/kernels/ops.cu:877) — kernel-side helper/launcher: wait word mark.
- `l2_read_ahead` (src/models/ernie55/kernels/ops.cu:881) — kernel-side helper/launcher: l2 read ahead.
- `bf16_widen_f32` (src/models/ernie55/kernels/ops.cu:885) — kernel-side helper/launcher: bf16 widen f32.
- `split_sigmoid_route` (src/models/ernie55/kernels/ops.cu:890) — kernel-side helper/launcher: split sigmoid route.
- `vha_postmix_f32` (src/models/ernie55/kernels/ops.cu:904) — kernel-side helper/launcher: vha postmix f32.
- `sigmoid_gate_mul_f32` (src/models/ernie55/kernels/ops.cu:911) — kernel-side helper/launcher: sigmoid gate mul f32.
- `layernorm_f32` (src/models/ernie55/kernels/ops.cu:916) — kernel-side helper/launcher: layernorm f32.
- `hadamard_128_f32` (src/models/ernie55/kernels/ops.cu:924) — kernel-side helper/launcher: hadamard 128 f32.
- `weighted_sum_f32` (src/models/ernie55/kernels/ops.cu:929) — kernel-side helper/launcher: weighted sum f32.
- `weighted_sum_mapped_f32` (src/models/ernie55/kernels/ops.cu:936) — kernel-side helper/launcher: weighted sum mapped f32.
- `group_transpose_kernel` (src/models/ernie55/kernels/ops.cu:945) — device kernel: group transpose kernel.
- `hca_groups_split_f32` (src/models/ernie55/kernels/ops.cu:956) — kernel-side helper/launcher: hca groups split f32.
- `hca_groups_merge_f32` (src/models/ernie55/kernels/ops.cu:962) — kernel-side helper/launcher: hca groups merge f32.
- `hca_group_split_f32` (src/models/ernie55/kernels/ops.cu:968) — kernel-side helper/launcher: hca group split f32.
- `hca_group_merge_f32` (src/models/ernie55/kernels/ops.cu:974) — kernel-side helper/launcher: hca group merge f32.
- `add_f32` (src/models/ernie55/kernels/ops.cu:980) — kernel-side helper/launcher: add f32.
- `warp_max` (src/models/ernie55/kernels/ops.cu:994) — kernel-side helper/launcher: warp max.
- `div_approx_ftz` (src/models/ernie55/kernels/ops.cu:1001) — kernel-side helper/launcher: div approx ftz.
- `q8_quant_fm` (src/models/ernie55/kernels/ops.cu:1010) — kernel-side helper/launcher: q8 quant fm.
- `q8_store` (src/models/ernie55/kernels/ops.cu:1017) — kernel-side helper/launcher: q8 store.
- `q8_store4` (src/models/ernie55/kernels/ops.cu:1031) — kernel-side helper/launcher: q8 store4.
- `norm_finish` (src/models/ernie55/kernels/ops.cu:1055) — kernel-side helper/launcher: norm finish.
- `mhc_pre_norm_kernel` (src/models/ernie55/kernels/ops.cu:1085) — device kernel: mhc pre norm kernel.
- `norm_q8_kernel` (src/models/ernie55/kernels/ops.cu:1194) — device kernel: norm q8 kernel.
- `norm_q8_ptrs_kernel` (src/models/ernie55/kernels/ops.cu:1222) — device kernel: norm q8 ptrs kernel.
- `situ_glu_q8_kernel` (src/models/ernie55/kernels/ops.cu:1248) — device kernel: situ glu q8 kernel.
- `merge_gate_q8_kernel` (src/models/ernie55/kernels/ops.cu:1260) — device kernel: merge gate q8 kernel.
- `mhc_pre_norm` (src/models/ernie55/kernels/ops.cu:1273) — kernel-side helper/launcher: mhc pre norm.
- `rms_norm_q8` (src/models/ernie55/kernels/ops.cu:1285) — kernel-side helper/launcher: rms norm q8.
- `rms_norm_q8_ptrs` (src/models/ernie55/kernels/ops.cu:1293) — kernel-side helper/launcher: rms norm q8 ptrs.
- `situ_glu_q8` (src/models/ernie55/kernels/ops.cu:1302) — kernel-side helper/launcher: situ glu q8.
- `merge_gate_q8` (src/models/ernie55/kernels/ops.cu:1311) — kernel-side helper/launcher: merge gate q8.

### src/models/ernie55/kernels/q8x.cu (8)

- `load_q80_pair` (src/models/ernie55/kernels/q8x.cu:42) — kernel-side helper/launcher: load q80 pair.
- `bfly` (src/models/ernie55/kernels/q8x.cu:58) — kernel-side helper/launcher: bfly.
- `q8x_kernel` (src/models/ernie55/kernels/q8x.cu:65) — device kernel: q8x kernel.
- `q8x_rows` (src/models/ernie55/kernels/q8x.cu:135) — kernel-side helper/launcher: q8x rows.
- `launch_it` (src/models/ernie55/kernels/q8x.cu:140) — kernel-side helper/launcher: launch it.
- `launch_nc` (src/models/ernie55/kernels/q8x.cu:145) — kernel-side helper/launcher: launch nc.
- `q8x_mmvq` (src/models/ernie55/kernels/q8x.cu:167) — kernel-side helper/launcher: q8x mmvq.
- `q8_mmvq` (src/models/ernie55/kernels/q8x.cu:192) — kernel-side helper/launcher: q8 mmvq.

### src/models/ernie55/meta.hpp (3)

- `key_u` (src/models/ernie55/meta.hpp:11) — declaration/inline helper: key u.
- `validate_meta` (src/models/ernie55/meta.hpp:16) — declaration/inline helper: validate meta.
- `describe_meta` (src/models/ernie55/meta.hpp:26) — declaration/inline helper: describe meta.

### src/models/ernie55/model.cpp (14)

- `bf16_to_f32` (src/models/ernie55/model.cpp:57) — bf16 to f32.
- `tensor_layer` (src/models/ernie55/model.cpp:65) — tensor layer.
- `tensor_dev_bytes` (src/models/ernie55/model.cpp:74) — tensor dev bytes.
- `tensor` (src/models/ernie55/model.cpp:101) — tensor.
- `embedding_row` (src/models/ernie55/model.cpp:106) — embedding row.
- `expert_stride` (src/models/ernie55/model.cpp:114) — expert stride.
- `tier_spec` (src/models/ernie55/model.cpp:124) — tier spec.
- `split_spec` (src/models/ernie55/model.cpp:205) — split spec.
- `split_place` (src/models/ernie55/model.cpp:281) — split place.
- `split_part` (src/models/ernie55/model.cpp:325) — split part.
- `gpu_report` (src/models/ernie55/model.cpp:331) — gpu report.
- `plan` (src/models/ernie55/model.cpp:338) — plan.
- `attach` (src/models/ernie55/model.cpp:551) — attach.
- `peer` (src/models/ernie55/model.cpp:561) — peer.

### src/models/ernie55/model.hpp (22)

- `desc` (src/models/ernie55/model.hpp:51) — declaration/inline helper: desc.
- `context` (src/models/ernie55/model.hpp:52) — declaration/inline helper: context.
- `pack` (src/models/ernie55/model.hpp:57) — declaration/inline helper: pack.
- `geo` (src/models/ernie55/model.hpp:58) — declaration/inline helper: geo.
- `tensor` (src/models/ernie55/model.hpp:60) — declaration/inline helper: tensor.
- `cards` (src/models/ernie55/model.hpp:68) — declaration/inline helper: cards.
- `cut` (src/models/ernie55/model.hpp:70) — declaration/inline helper: cut.
- `card_of` (src/models/ernie55/model.hpp:72) — declaration/inline helper: card of.
- `head_card` (src/models/ernie55/model.hpp:74) — declaration/inline helper: head card.
- `card_device` (src/models/ernie55/model.hpp:76) — declaration/inline helper: card device.
- `tier_lo` (src/models/ernie55/model.hpp:82) — declaration/inline helper: tier lo.
- `tier_n` (src/models/ernie55/model.hpp:84) — declaration/inline helper: tier n.
- `planning` (src/models/ernie55/model.hpp:90) — declaration/inline helper: planning.
- `shared_tier` (src/models/ernie55/model.hpp:98) — declaration/inline helper: shared tier.
- `flags` (src/models/ernie55/model.hpp:100) — declaration/inline helper: flags.
- `sessions` (src/models/ernie55/model.hpp:101) — declaration/inline helper: sessions.
- `path` (src/models/ernie55/model.hpp:102) — declaration/inline helper: path.
- `fd` (src/models/ernie55/model.hpp:103) — declaration/inline helper: fd.
- `device` (src/models/ernie55/model.hpp:104) — declaration/inline helper: device.
- `cache_fp8` (src/models/ernie55/model.hpp:105) — declaration/inline helper: cache fp8.
- `cache_format` (src/models/ernie55/model.hpp:106) — declaration/inline helper: cache format.
- `dspark` (src/models/ernie55/model.hpp:107) — declaration/inline helper: dspark.

### src/models/ernie55/pack.cpp (10)

- `req_int` (src/models/ernie55/pack.cpp:17) — req int.
- `req_i64` (src/models/ernie55/pack.cpp:27) — req i64.
- `req_u64` (src/models/ernie55/pack.cpp:37) — req u64.
- `req_float` (src/models/ernie55/pack.cpp:47) — req float.
- `req_bool` (src/models/ernie55/pack.cpp:57) — req bool.
- `req_ints` (src/models/ernie55/pack.cpp:67) — req ints.
- `req_unsigneds` (src/models/ernie55/pack.cpp:86) — req unsigneds.
- `check_dim` (src/models/ernie55/pack.cpp:105) — check dim.
- `f32_range_is_bf16` (src/models/ernie55/pack.cpp:113) — f32 range is bf16.
- `open_pack` (src/models/ernie55/pack.cpp:138) — open pack.

### src/models/ernie55/pack.hpp (7)

- `is_dsa` (src/models/ernie55/pack.hpp:44) — declaration/inline helper: is dsa.
- `num_dsa_layers` (src/models/ernie55/pack.hpp:45) — declaration/inline helper: num dsa layers.
- `num_hca_layers` (src/models/ernie55/pack.hpp:50) — declaration/inline helper: num hca layers.
- `find` (src/models/ernie55/pack.hpp:83) — declaration/inline helper: find.
- `find` (src/models/ernie55/pack.hpp:87) — declaration/inline helper: find.
- `find` (src/models/ernie55/pack.hpp:100) — declaration/inline helper: find.
- `find` (src/models/ernie55/pack.hpp:104) — declaration/inline helper: find.

### src/models/ernie55/pack_test.cpp (7)

- `expect` (src/models/ernie55/pack_test.cpp:21) — test/parity/bench helper or case: expect.
- `expect_err_has` (src/models/ernie55/pack_test.cpp:28) — test/parity/bench helper or case: expect err has.
- `make_temp_path` (src/models/ernie55/pack_test.cpp:46) — test/parity/bench helper or case: make temp path.
- `write_synthetic_pack` (src/models/ernie55/pack_test.cpp:50) — test/parity/bench helper or case: write synthetic pack.
- `base_kv` (src/models/ernie55/pack_test.cpp:108) — test/parity/bench helper or case: base kv.
- `build_meta_json` (src/models/ernie55/pack_test.cpp:158) — test/parity/bench helper or case: build meta json.
- `main` (src/models/ernie55/pack_test.cpp:172) — test/parity/bench driver: runs this file's checks and reports failures.

### src/models/ernie55/pretok_test.cpp (2)

- `check` (src/models/ernie55/pretok_test.cpp:12) — test/parity/bench helper or case: check.
- `main` (src/models/ernie55/pretok_test.cpp:33) — test/parity/bench driver: runs this file's checks and reports failures.

### src/models/ernie55/session.cpp (124)

- `now_ms` (src/models/ernie55/session.cpp:114) — now ms.
- `ck` (src/models/ernie55/session.cpp:119) — ck.
- `dalloc` (src/models/ernie55/session.cpp:125) — dalloc.
- `dfree` (src/models/ernie55/session.cpp:132) — dfree.
- `ensure_started` (src/models/ernie55/session.cpp:183) — ensure started.
- `start` (src/models/ernie55/session.cpp:216) — start.
- `wait` (src/models/ernie55/session.cpp:238) — wait.
- `shutdown` (src/models/ernie55/session.cpp:254) — shutdown.
- `release` (src/models/ernie55/session.cpp:306) — release.
- `ErnieSession` (src/models/ernie55/session.cpp:333) — Ernie Session.
- `init` (src/models/ernie55/session.cpp:338) — init.
- `init_card` (src/models/ernie55/session.cpp:403) — init card.
- `set_card` (src/models/ernie55/session.cpp:656) — set card.
- `hand_off` (src/models/ernie55/session.cpp:737) — hand off.
- `prepare` (src/models/ernie55/session.cpp:793) — prepare.
- `end_prompt` (src/models/ernie55/session.cpp:841) — end prompt.
- `max_window` (src/models/ernie55/session.cpp:843) — max window.
- `copy_drafts` (src/models/ernie55/session.cpp:847) — copy drafts.
- `window_limit` (src/models/ernie55/session.cpp:850) — window limit.
- `draft_begin` (src/models/ernie55/session.cpp:857) — draft begin.
- `draft_end` (src/models/ernie55/session.cpp:877) — draft end.
- `decode_window` (src/models/ernie55/session.cpp:890) — decode window.
- `prefill_chunk` (src/models/ernie55/session.cpp:1008) — prefill chunk.
- `set_logit_bias` (src/models/ernie55/session.cpp:1090) — set logit bias.
- `resample_row` (src/models/ernie55/session.cpp:1099) — resample row.
- `row_logprobs` (src/models/ernie55/session.cpp:1119) — row logprobs.
- `copy_logits` (src/models/ernie55/session.cpp:1133) — copy logits.
- `running_bytes` (src/models/ernie55/session.cpp:1143) — running bytes.
- `running_state` (src/models/ernie55/session.cpp:1154) — running state.
- `running_restored` (src/models/ernie55/session.cpp:1178) — running restored.
- `cell_format` (src/models/ernie55/session.cpp:1184) — cell format.
- `hca_row_bytes` (src/models/ernie55/session.cpp:1185) — hca row bytes.
- `dsa_row_bytes` (src/models/ernie55/session.cpp:1186) — dsa row bytes.
- `idx_row_bytes` (src/models/ernie55/session.cpp:1189) — idx row bytes.
- `hca_ratio` (src/models/ernie55/session.cpp:1190) — hca ratio.
- `disk_row_cells` (src/models/ernie55/session.cpp:1196) — disk row cells.
- `cells_bytes` (src/models/ernie55/session.cpp:1198) — cells bytes.
- `save_cells` (src/models/ernie55/session.cpp:1213) — save cells.
- `restore_cells` (src/models/ernie55/session.cpp:1264) — restore cells.
- `kv_base_limit` (src/models/ernie55/session.cpp:1322) — kv base limit.
- `elastic` (src/models/ernie55/session.cpp:1323) — elastic.
- `kv_base` (src/models/ernie55/session.cpp:1324) — kv base.
- `kv_above_base` (src/models/ernie55/session.cpp:1325) — kv above base.
- `prompt_floor_bytes` (src/models/ernie55/session.cpp:1328) — prompt floor bytes.
- `free_on_device` (src/models/ernie55/session.cpp:1330) — free on device.
- `card_dsa_cell_bytes` (src/models/ernie55/session.cpp:1340) — card dsa cell bytes.
- `card_spare_bytes` (src/models/ernie55/session.cpp:1347) — card spare bytes.
- `kv_ceiling` (src/models/ernie55/session.cpp:1354) — kv ceiling.
- `kv_ceiling_total` (src/models/ernie55/session.cpp:1365) — kv ceiling total.
- `grow_bytes_card` (src/models/ernie55/session.cpp:1376) — grow bytes card.
- `ensure_positions` (src/models/ernie55/session.cpp:1388) — ensure positions.
- `trim_kv` (src/models/ernie55/session.cpp:1458) — trim kv.
- `expert_counts` (src/models/ernie55/session.cpp:1495) — expert counts.
- `experts_by_card` (src/models/ernie55/session.cpp:1508) — experts by card.
- `kv_bytes` (src/models/ernie55/session.cpp:1518) — kv bytes.
- `expert_map` (src/models/ernie55/session.cpp:1530) — expert map.
- `info_words` (src/models/ernie55/session.cpp:1549) — info words.
- `set_low_memory` (src/models/ernie55/session.cpp:1570) — set low memory.
- `set_vram_reserve` (src/models/ernie55/session.cpp:1590) — set vram reserve.
- `req_t` (src/models/ernie55/session.cpp:1605) — req t.
- `req_t` (src/models/ernie55/session.cpp:1611) — req t.
- `make_prompt_bufs` (src/models/ernie55/session.cpp:1617) — make prompt bufs.
- `bounds_fit` (src/models/ernie55/session.cpp:1751) — bounds fit.
- `active_share` (src/models/ernie55/session.cpp:1761) — active share.
- `share_peer_take` (src/models/ernie55/session.cpp:1767) — share peer take.
- `open_split_shares` (src/models/ernie55/session.cpp:1779) — open split shares.
- `close_split_shares` (src/models/ernie55/session.cpp:1819) — close split shares.
- `open_prompt` (src/models/ernie55/session.cpp:1826) — open prompt.
- `open_prompt_card` (src/models/ernie55/session.cpp:1847) — open prompt card.
- `open_prompt_ring` (src/models/ernie55/session.cpp:1992) — open prompt ring.
- `release_prompt` (src/models/ernie55/session.cpp:1999) — release prompt.
- `release_prompt_card` (src/models/ernie55/session.cpp:2028) — release prompt card.
- `expert_past` (src/models/ernie55/session.cpp:2056) — expert past.
- `expert_ring_bytes` (src/models/ernie55/session.cpp:2066) — expert ring bytes.
- `ring_target_cap` (src/models/ernie55/session.cpp:2072) — ring target cap.
- `ring_open` (src/models/ernie55/session.cpp:2100) — ring open.
- `ring_join` (src/models/ernie55/session.cpp:2148) — ring join.
- `ring_close` (src/models/ernie55/session.cpp:2153) — ring close.
- `ring_copy` (src/models/ernie55/session.cpp:2174) — ring copy.
- `ring_start` (src/models/ernie55/session.cpp:2239) — ring start.
- `ring_ready` (src/models/ernie55/session.cpp:2255) — ring ready.
- `ring_ahead` (src/models/ernie55/session.cpp:2265) — ring ahead.
- `make_share_layer` (src/models/ernie55/session.cpp:2270) — make share layer.
- `ensure_oa_plan` (src/models/ernie55/session.cpp:2288) — ensure oa plan.
- `set_mmq_bounds` (src/models/ernie55/session.cpp:2301) — set mmq bounds.
- `quantize_q8_input` (src/models/ernie55/session.cpp:2310) — quantize q8 input.
- `matmul_q8_prequant` (src/models/ernie55/session.cpp:2319) — matmul q8 prequant.
- `matmul_q8` (src/models/ernie55/session.cpp:2345) — matmul q8.
- `quant8` (src/models/ernie55/session.cpp:2365) — quant8.
- `mmvq8` (src/models/ernie55/session.cpp:2366) — mmvq8.
- `q8_products` (src/models/ernie55/session.cpp:2371) — q8 products.
- `q8_run` (src/models/ernie55/session.cpp:2384) — q8 run.
- `matmul_bf16_preconv` (src/models/ernie55/session.cpp:2387) — matmul bf16 preconv.
- `matmul_bf16` (src/models/ernie55/session.cpp:2394) — matmul bf16.
- `after_join` (src/models/ernie55/session.cpp:2411) — after join.
- `router_logits` (src/models/ernie55/session.cpp:2415) — router logits.
- `matmul_f32` (src/models/ernie55/session.cpp:2428) — matmul f32.
- `prepare_peer` (src/models/ernie55/session.cpp:2436) — prepare peer.
- `moe_prompt` (src/models/ernie55/session.cpp:2456) — moe prompt.
- `join` (src/models/ernie55/session.cpp:2571) — join.
- `ensure_file_bounce` (src/models/ernie55/session.cpp:3022) — ensure file bounce.
- `run_moe_experts_decode` (src/models/ernie55/session.cpp:3034) — run moe experts decode.
- `join` (src/models/ernie55/session.cpp:3123) — join.
- `await_ids` (src/models/ernie55/session.cpp:3213) — await ids.
- `read_ahead` (src/models/ernie55/session.cpp:3242) — read ahead.
- `moe_group` (src/models/ernie55/session.cpp:3300) — moe group.
- `joiner_loop` (src/models/ernie55/session.cpp:3442) — joiner loop.
- `join_body` (src/models/ernie55/session.cpp:3461) — join body.
- `join_moe` (src/models/ernie55/session.cpp:3491) — join moe.
- `stage_rows` (src/models/ernie55/session.cpp:3506) — stage rows.
- `start` (src/models/ernie55/session.cpp:3544) — start.
- `stop` (src/models/ernie55/session.cpp:3574) — stop.
- `ok` (src/models/ernie55/session.cpp:3575) — ok.
- `replayed` (src/models/ernie55/session.cpp:3576) — replayed.
- `close` (src/models/ernie55/session.cpp:3578) — close.
- `gx_moe_layer` (src/models/ernie55/session.cpp:3609) — gx moe layer.
- `forward_rows` (src/models/ernie55/session.cpp:3615) — forward rows.
- `forward_part` (src/models/ernie55/session.cpp:3627) — forward part.
- `release` (src/models/ernie55/session.cpp:4382) — release.
- `device_bias` (src/models/ernie55/session.cpp:4471) — device bias.
- `device_mask` (src/models/ernie55/session.cpp:4477) — device mask.
- `ensure_hist` (src/models/ernie55/session.cpp:4483) — ensure hist.
- `flush_features` (src/models/ernie55/session.cpp:4494) — flush features.
- `make_session` (src/models/ernie55/session.cpp:4653) — make session.

### src/models/ernie55/tokenizer/pretok_ernie55.cpp (7)

- `is_cjk` (src/models/ernie55/tokenizer/pretok_ernie55.cpp:26) — is cjk.
- `is_decimal_digit` (src/models/ernie55/tokenizer/pretok_ernie55.cpp:30) — is decimal digit.
- `ascii_punct` (src/models/ernie55/tokenizer/pretok_ernie55.cpp:36) — ascii punct.
- `ascii_letter` (src/models/ernie55/tokenizer/pretok_ernie55.cpp:41) — ascii letter.
- `match_words` (src/models/ernie55/tokenizer/pretok_ernie55.cpp:43) — match words.
- `split_cjk_and_words` (src/models/ernie55/tokenizer/pretok_ernie55.cpp:84) — split cjk and words.
- `pretok_ernie55` (src/models/ernie55/tokenizer/pretok_ernie55.cpp:114) — pretok ernie55.

## gemma4 (291)


### include/basalt/models/gemma4/kernels.hpp (5)

- `window_rows` (include/basalt/models/gemma4/kernels.hpp:22) — kernel API declaration / inline sizing helper (see kernels .cu for the launch).
- `rope_lo_floats` (include/basalt/models/gemma4/kernels.hpp:44) — rotary lo-table float count.
- `rope_hi_floats` (include/basalt/models/gemma4/kernels.hpp:45) — rotary hi-table float count.
- `kv_elem_bytes` (include/basalt/models/gemma4/kernels.hpp:49) — bytes per KV element by type.
- `kv_elem` (include/basalt/models/gemma4/kernels.hpp:64) — element offset of a head in a cache cell.

### src/models/gemma4/adapter.cpp (17)

- `pretok_gemma4` (src/models/gemma4/adapter.cpp:21) — pre-tokenizer: whole span is one piece.
- `arch` (src/models/gemma4/adapter.cpp:27) — implementation helper for this file (see findings for issues).
- `validate` (src/models/gemma4/adapter.cpp:29) — validates metadata, returns error string.
- `describe` (src/models/gemma4/adapter.cpp:30) — builds the model description from metadata.
- `make_model` (src/models/gemma4/adapter.cpp:31) — factory: constructs and returns.
- `tokenizer_spec` (src/models/gemma4/adapter.cpp:32) — implementation helper for this file (see findings for issues).
- `shipped_profiles` (src/models/gemma4/adapter.cpp:34) — implementation helper for this file (see findings for issues).
- `tool_form` (src/models/gemma4/adapter.cpp:39) — implementation helper for this file (see findings for issues).
- `reply_form` (src/models/gemma4/adapter.cpp:56) — implementation helper for this file (see findings for issues).
- `pretokenizer` (src/models/gemma4/adapter.cpp:62) — implementation helper for this file (see findings for issues).
- `gpu_modes` (src/models/gemma4/adapter.cpp:70) — implementation helper for this file (see findings for issues).
- `max_slots` (src/models/gemma4/adapter.cpp:72) — implementation helper for this file (see findings for issues).
- `pooled_slots` (src/models/gemma4/adapter.cpp:73) — implementation helper for this file (see findings for issues).
- `parse_flag` (src/models/gemma4/adapter.cpp:76) — implementation helper for this file (see findings for issues).
- `finish_flags` (src/models/gemma4/adapter.cpp:91) — implementation helper for this file (see findings for issues).
- `token_names` (src/models/gemma4/adapter.cpp:114) — implementation helper for this file (see findings for issues).
- `make_adapter` (src/models/gemma4/adapter.cpp:124) — factory: constructs and returns.

### src/models/gemma4/experts.cpp (17)

- `fail` (src/models/gemma4/experts.cpp:85) — implementation helper for this file (see findings for issues).
- `run` (src/models/gemma4/experts.cpp:96) — host expert jobs for one layer window.
- `serve` (src/models/gemma4/experts.cpp:124) — doorbell server thread: runs off-card expert pairs.
- `wake` (src/models/gemma4/experts.cpp:156) — implementation helper for this file (see findings for issues).
- `place` (src/models/gemma4/experts.cpp:165) — refreshes expert placement tables.
- `learn` (src/models/gemma4/experts.cpp:197) — tier lookups/promotions from the pending choice log.
- `TierExperts` (src/models/gemma4/experts.cpp:224) — implementation helper for this file (see findings for issues).
- `make` (src/models/gemma4/experts.cpp:227) — implementation helper for this file (see findings for issues).
- `off_card` (src/models/gemma4/experts.cpp:286) — whether any expert is off card.
- `tab` (src/models/gemma4/experts.cpp:287) — device expert table pointer for a layer.
- `begin_window` (src/models/gemma4/experts.cpp:289) — begins a window/chunk: staging and tier/table refresh.
- `ring` (src/models/gemma4/experts.cpp:297) — queues moe_ring + choice-log copy for a layer.
- `merge` (src/models/gemma4/experts.cpp:306) — queues moe_merge + completion event.
- `issue_copies` (src/models/gemma4/experts.cpp:317) — issues tier copies after each layer merge event.
- `end_window` (src/models/gemma4/experts.cpp:323) — records rows and queues choice-log read-back.
- `prompt_begin` (src/models/gemma4/experts.cpp:333) — prompt-path tier refresh.
- `failed` (src/models/gemma4/experts.cpp:340) — reports stored off-card expert error.

### src/models/gemma4/kernels/attn.cu (14)

- `check` (src/models/gemma4/kernels/attn.cu:25) — validation/error check helper.
- `warp_sum` (src/models/gemma4/kernels/attn.cu:30) — implementation helper for this file (see findings for issues).
- `seg_kv` (src/models/gemma4/kernels/attn.cu:36) — implementation helper for this file (see findings for issues).
- `store_cell` (src/models/gemma4/kernels/attn.cu:40) — implementation helper for this file (see findings for issues).
- `rotate` (src/models/gemma4/kernels/attn.cu:55) — implementation helper for this file (see findings for issues).
- `prep_kernel` (src/models/gemma4/kernels/attn.cu:74) — device kernel body.
- `attn_merge_kernel` (src/models/gemma4/kernels/attn.cu:124) — device kernel body.
- `derive_keys_kernel` (src/models/gemma4/kernels/attn.cu:156) — device kernel body.
- `check_shape` (src/models/gemma4/kernels/attn.cu:199) — validation/error check helper.
- `attn_prep` (src/models/gemma4/kernels/attn.cu:207) — attention kernel/launch.
- `rope_tables` (src/models/gemma4/kernels/attn.cu:217) — rotary table/embedding helper.
- `attn_scratch_floats` (src/models/gemma4/kernels/attn.cu:232) — attention kernel/launch.
- `derive_keys` (src/models/gemma4/kernels/attn.cu:234) — derives fp16 K (and V) tiles from a k=v cache.
- `attn_decode` (src/models/gemma4/kernels/attn.cu:250) — decode window entry point.

### src/models/gemma4/kernels/attn_mma.cu (30)

- `kv_slot` (src/models/gemma4/kernels/attn_mma.cu:33) — cache slot for a key (cap truncated to int).
- `check` (src/models/gemma4/kernels/attn_mma.cu:59) — validation/error check helper.
- `smem` (src/models/gemma4/kernels/attn_mma.cu:86) — implementation helper for this file (see findings for issues).
- `ldsm_x4` (src/models/gemma4/kernels/attn_mma.cu:106) — implementation helper for this file (see findings for issues).
- `ldsm_x4_t` (src/models/gemma4/kernels/attn_mma.cu:109) — implementation helper for this file (see findings for issues).
- `mma16816` (src/models/gemma4/kernels/attn_mma.cu:112) — implementation helper for this file (see findings for issues).
- `cp16` (src/models/gemma4/kernels/attn_mma.cu:115) — implementation helper for this file (see findings for issues).
- `cp_commit` (src/models/gemma4/kernels/attn_mma.cu:118) — implementation helper for this file (see findings for issues).
- `cp_wait_all` (src/models/gemma4/kernels/attn_mma.cu:119) — implementation helper for this file (see findings for issues).
- `bar_sync` (src/models/gemma4/kernels/attn_mma.cu:120) — implementation helper for this file (see findings for issues).
- `smem_u32` (src/models/gemma4/kernels/attn_mma.cu:122) — implementation helper for this file (see findings for issues).
- `ldsm_x4` (src/models/gemma4/kernels/attn_mma.cu:123) — implementation helper for this file (see findings for issues).
- `ldsm_x4_t` (src/models/gemma4/kernels/attn_mma.cu:127) — implementation helper for this file (see findings for issues).
- `mma16816` (src/models/gemma4/kernels/attn_mma.cu:131) — implementation helper for this file (see findings for issues).
- `cp16` (src/models/gemma4/kernels/attn_mma.cu:136) — implementation helper for this file (see findings for issues).
- `cp_commit` (src/models/gemma4/kernels/attn_mma.cu:139) — implementation helper for this file (see findings for issues).
- `cp_wait_all` (src/models/gemma4/kernels/attn_mma.cu:140) — implementation helper for this file (see findings for issues).
- `bar_sync` (src/models/gemma4/kernels/attn_mma.cu:141) — implementation helper for this file (see findings for issues).
- `pack_h2` (src/models/gemma4/kernels/attn_mma.cu:143) — implementation helper for this file (see findings for issues).
- `quad_max` (src/models/gemma4/kernels/attn_mma.cu:147) — implementation helper for this file (see findings for issues).
- `quad_sum` (src/models/gemma4/kernels/attn_mma.cu:151) — implementation helper for this file (see findings for issues).
- `raw_at` (src/models/gemma4/kernels/attn_mma.cu:156) — implementation helper for this file (see findings for issues).
- `is_gfx12_device` (src/models/gemma4/kernels/attn_mma.cu:1474) — cached per-device gfx12+ probe.
- `is_gfx11_device` (src/models/gemma4/kernels/attn_mma.cu:1487) — cached per-device gfx11 probe.
- `attn_decode_gfx12_kernel` (src/models/gemma4/kernels/attn_mma.cu:1505) — RDNA direct-register split-KV decode attention kernel.
- `launch_decode_gfx12_cfg` (src/models/gemma4/kernels/attn_mma.cu:1960) — dispatches gfx12 decode kernel by KV type/k=v.
- `launch_decode_gfx12` (src/models/gemma4/kernels/attn_mma.cu:1971) — dispatches gfx12 decode kernel by group size.
- `check_shape` (src/models/gemma4/kernels/attn_mma.cu:1996) — validation/error check helper.
- `attn_prompt` (src/models/gemma4/kernels/attn_mma.cu:2005) — prompt attention launch (arch/shape dispatch).
- `attn_chunks` (src/models/gemma4/kernels/attn_mma.cu:2029) — decode attention chunk launch (arch/shape dispatch).

### src/models/gemma4/kernels/attn_split.cuh (3)

- `chunk_len` (src/models/gemma4/kernels/attn_split.cuh:23) — chunk length for n keys.
- `chunk_bound` (src/models/gemma4/kernels/attn_split.cuh:28) — max chunks for n keys (grid bound).
- `split_of` (src/models/gemma4/kernels/attn_split.cuh:32) — key split (lo/count/chunk) for a position/window.

### src/models/gemma4/kernels/glue.cu (21)

- `check` (src/models/gemma4/kernels/glue.cu:23) — validation/error check helper.
- `gelu_tanh` (src/models/gemma4/kernels/glue.cu:56) — GELU gate/up glue kernel or launch.
- `embed_kernel` (src/models/gemma4/kernels/glue.cu:60) — device kernel body.
- `add_norm_kernel` (src/models/gemma4/kernels/glue.cu:70) — device kernel body.
- `moe_inputs_kernel` (src/models/gemma4/kernels/glue.cu:82) — device kernel body.
- `gelu_pack_kernel` (src/models/gemma4/kernels/glue.cu:97) — device kernel body.
- `gelu_mul_kernel` (src/models/gemma4/kernels/glue.cu:107) — device kernel body.
- `gelu_mul_vec4_kernel` (src/models/gemma4/kernels/glue.cu:117) — device kernel body.
- `ffn_end_kernel` (src/models/gemma4/kernels/glue.cu:135) — ends a window/chunk: read-back and release.
- `softcap_kernel` (src/models/gemma4/kernels/glue.cu:176) — device kernel body.
- `moe_ring_kernel` (src/models/gemma4/kernels/glue.cu:187) — device kernel body.
- `moe_merge_kernel` (src/models/gemma4/kernels/glue.cu:227) — device kernel body.
- `embed_rows` (src/models/gemma4/kernels/glue.cu:245) — embedding-row gather.
- `add_norm` (src/models/gemma4/kernels/glue.cu:251) — residual + RMS-norm glue.
- `moe_inputs` (src/models/gemma4/kernels/glue.cu:257) — MoE routing/expert hand-off kernel or launch.
- `gelu_pack` (src/models/gemma4/kernels/glue.cu:266) — GELU gate/up glue kernel or launch.
- `gelu_mul` (src/models/gemma4/kernels/glue.cu:273) — GELU gate/up glue kernel or launch.
- `ffn_end` (src/models/gemma4/kernels/glue.cu:287) — ends a window/chunk: read-back and release.
- `softcap` (src/models/gemma4/kernels/glue.cu:295) — logit softcap kernel/launch.
- `moe_ring` (src/models/gemma4/kernels/glue.cu:301) — MoE routing/expert hand-off kernel or launch.
- `moe_merge` (src/models/gemma4/kernels/glue.cu:311) — MoE routing/expert hand-off kernel or launch.

### src/models/gemma4/kernels/kernels_parity.cpp (25)

- `expect` (src/models/gemma4/kernels/kernels_parity.cpp:29) — test assertion helper: records/prints a failure.
- `dev` (src/models/gemma4/kernels/kernels_parity.cpp:34) — test helper: copies a host vector to/from device (unchecked CUDA errors).
- `host` (src/models/gemma4/kernels/kernels_parity.cpp:41) — test helper: copies a host vector to/from device (unchecked CUDA errors).
- `randv` (src/models/gemma4/kernels/kernels_parity.cpp:48) — parity/test case or fixture builder for this file.
- `h2d` (src/models/gemma4/kernels/kernels_parity.cpp:55) — CPU reference/oracle helper for the parity checks.
- `prep` (src/models/gemma4/kernels/kernels_parity.cpp:65) — CPU reference/oracle helper for the parity checks.
- `run_case` (src/models/gemma4/kernels/kernels_parity.cpp:94) — parity/test case or fixture builder for this file.
- `glue_checks` (src/models/gemma4/kernels/kernels_parity.cpp:218) — parity/test case or fixture builder for this file.
- `batch_check` (src/models/gemma4/kernels/kernels_parity.cpp:301) — parity/test case or fixture builder for this file.
- `bench` (src/models/gemma4/kernels/kernels_parity.cpp:360) — microbenchmark case (timing only).
- `prompt_case` (src/models/gemma4/kernels/kernels_parity.cpp:402) — parity/test case or fixture builder for this file.
- `span_case` (src/models/gemma4/kernels/kernels_parity.cpp:480) — parity/test case or fixture builder for this file.
- `prompt_bench` (src/models/gemma4/kernels/kernels_parity.cpp:557) — microbenchmark case (timing only).
- `bf` (src/models/gemma4/kernels/kernels_parity.cpp:604) — CPU reference/oracle helper for the parity checks.
- `fused_checks` (src/models/gemma4/kernels/kernels_parity.cpp:613) — parity/test case or fixture builder for this file.
- `e4m3_val` (src/models/gemma4/kernels/kernels_parity.cpp:718) — CPU reference/oracle helper for the parity checks.
- `mx_round` (src/models/gemma4/kernels/kernels_parity.cpp:726) — CPU reference/oracle helper for the parity checks.
- `mx_layer` (src/models/gemma4/kernels/kernels_parity.cpp:749) — parity/test case or fixture builder for this file.
- `mx_ref_h` (src/models/gemma4/kernels/kernels_parity.cpp:769) — CPU reference/oracle helper for the parity checks.
- `mx_ref_down` (src/models/gemma4/kernels/kernels_parity.cpp:778) — CPU reference/oracle helper for the parity checks.
- `mx_act_row` (src/models/gemma4/kernels/kernels_parity.cpp:788) — CPU reference/oracle helper for the parity checks.
- `mx_prompt` (src/models/gemma4/kernels/kernels_parity.cpp:803) — parity/test case or fixture builder for this file.
- `mx_decode` (src/models/gemma4/kernels/kernels_parity.cpp:845) — parity/test case or fixture builder for this file.
- `experts_mxfp8_checks` (src/models/gemma4/kernels/kernels_parity.cpp:873) — parity/test case or fixture builder for this file.
- `main` (src/models/gemma4/kernels/kernels_parity.cpp:976) — parity/test driver: runs the checks/benches in this file and reports failures.

### src/models/gemma4/meta.hpp (3)

- `key_u` (src/models/gemma4/meta.hpp:14) — reads a gemma4.* uint metadata value (0 if absent; type unchecked).
- `validate_meta` (src/models/gemma4/meta.hpp:19) — validates metadata, returns error string.
- `describe_meta` (src/models/gemma4/meta.hpp:29) — builds the model description from metadata.

### src/models/gemma4/model.cpp (18)

- `layer_cache_bytes` (src/models/gemma4/model.cpp:46) — per-layer cache bytes for a context/KV type.
- `session_bytes` (src/models/gemma4/model.cpp:54) — per-session device bytes (caches+logits+fixed).
- `mlp_workspace` (src/models/gemma4/model.cpp:60) — split-K workspace sizes for NVFP4 MLP products.
- `shared_bytes` (src/models/gemma4/model.cpp:81) — shared scratch+prompt-path byte accounting.
- `expert_room` (src/models/gemma4/model.cpp:103) — expert slot room (one per layer, largest slot).
- `open_tier` (src/models/gemma4/model.cpp:116) — sizes homes/staging and opens the expert tier.
- `device_buf` (src/models/gemma4/model.cpp:183) — cudaMalloc tracked in dev_ for model-lifetime free.
- `small` (src/models/gemma4/model.cpp:190) — loads an F32 tensor of exact byte size to device.
- `mat` (src/models/gemma4/model.cpp:211) — loads an FP8/NVFP4 matrix + scale, checking type/bytes/shape[0].
- `plan` (src/models/gemma4/model.cpp:245) — plans/loads: sizes, allocates and queues reads.
- `attach` (src/models/gemma4/model.cpp:483) — attaches sessions after plan.
- `position_bytes` (src/models/gemma4/model.cpp:523) — byte-size accounting for the named buffers.
- `rings_bytes` (src/models/gemma4/model.cpp:534) — byte-size accounting for the named buffers.
- `experts_off` (src/models/gemma4/model.cpp:545) — expert tier/count/placement helper.
- `window_rows` (src/models/gemma4/model.cpp:547) — decode/batch window row count.
- `pool_room` (src/models/gemma4/model.cpp:551) — implementation helper for this file (see findings for issues).
- `lend_room` (src/models/gemma4/model.cpp:558) — parks prompt buffers and checks encoder room.
- `refill` (src/models/gemma4/model.cpp:573) — unparks prompt buffers (aborts on failure).

### src/models/gemma4/model.hpp (32)

- `desc` (src/models/gemma4/model.hpp:84) — implementation helper for this file (see findings for issues).
- `context` (src/models/gemma4/model.hpp:85) — implementation helper for this file (see findings for issues).
- `pack` (src/models/gemma4/model.hpp:87) — implementation helper for this file (see findings for issues).
- `geo` (src/models/gemma4/model.hpp:88) — implementation helper for this file (see findings for issues).
- `mxfp8_experts` (src/models/gemma4/model.hpp:89) — expert tier/count/placement helper.
- `layer` (src/models/gemma4/model.hpp:90) — implementation helper for this file (see findings for issues).
- `embedding` (src/models/gemma4/model.hpp:91) — embedding-row gather.
- `head` (src/models/gemma4/model.hpp:92) — implementation helper for this file (see findings for issues).
- `output_norm` (src/models/gemma4/model.hpp:93) — implementation helper for this file (see findings for issues).
- `ones` (src/models/gemma4/model.hpp:94) — implementation helper for this file (see findings for issues).
- `n_ff_pad` (src/models/gemma4/model.hpp:95) — implementation helper for this file (see findings for issues).
- `mlp_nvfp4` (src/models/gemma4/model.hpp:96) — implementation helper for this file (see findings for issues).
- `kv_type` (src/models/gemma4/model.hpp:97) — KV-pool/cache accounting or backing.
- `device` (src/models/gemma4/model.hpp:98) — implementation helper for this file (see findings for issues).
- `sessions` (src/models/gemma4/model.hpp:99) — implementation helper for this file (see findings for issues).
- `flags` (src/models/gemma4/model.hpp:100) — implementation helper for this file (see findings for issues).
- `drafter` (src/models/gemma4/model.hpp:102) — speculative-draft entry point.
- `shared` (src/models/gemma4/model.hpp:104) — implementation helper for this file (see findings for issues).
- `encoder` (src/models/gemma4/model.hpp:106) — implementation helper for this file (see findings for issues).
- `set_prompt` (src/models/gemma4/model.hpp:109) — setter: stores/uploads the named state.
- `tier` (src/models/gemma4/model.hpp:111) — implementation helper for this file (see findings for issues).
- `experts` (src/models/gemma4/model.hpp:112) — expert tier/count/placement helper.
- `stage_experts` (src/models/gemma4/model.hpp:115) — stages inputs/weights for the next launch.
- `stage_slot` (src/models/gemma4/model.hpp:116) — stages inputs/weights for the next launch.
- `pooled` (src/models/gemma4/model.hpp:119) — implementation helper for this file (see findings for issues).
- `layer_bytes` (src/models/gemma4/model.hpp:121) — byte-size accounting for the named buffers.
- `weight_bytes` (src/models/gemma4/model.hpp:122) — byte-size accounting for the named buffers.
- `embedding_bytes` (src/models/gemma4/model.hpp:123) — byte-size accounting for the named buffers.
- `embedding_in_ram` (src/models/gemma4/model.hpp:124) — embedding-row gather.
- `kv_pool` (src/models/gemma4/model.hpp:131) — KV-pool/cache accounting or backing.
- `clear_stream` (src/models/gemma4/model.hpp:132) — implementation helper for this file (see findings for issues).
- `set_least` (src/models/gemma4/model.hpp:134) — setter: stores/uploads the named state.

### src/models/gemma4/pack.cpp (2)

- `bools` (src/models/gemma4/pack.cpp:11) — parses a JSON array into vector<bool> (numbers/bools, other types read as false).
- `open_pack` (src/models/gemma4/pack.cpp:20) — opens/parses and validates.

### src/models/gemma4/pack.hpp (3)

- `moe` (src/models/gemma4/pack.hpp:34) — whether geometry has experts.
- `shape` (src/models/gemma4/pack.hpp:37) — layer attention shape from geometry.
- `find` (src/models/gemma4/pack.hpp:71) — tensor lookup by name.

### src/models/gemma4/prompt.cpp (13)

- `take` (src/models/gemma4/prompt.cpp:34) — implementation helper for this file (see findings for issues).
- `layout` (src/models/gemma4/prompt.cpp:43) — carves prompt-path buffers (counting or real).
- `bytes` (src/models/gemma4/prompt.cpp:80) — byte-size accounting for the named buffers.
- `init` (src/models/gemma4/prompt.cpp:98) — initializes buffers/state.
- `park` (src/models/gemma4/prompt.cpp:123) — frees prompt-path buffer block.
- `unpark` (src/models/gemma4/prompt.cpp:129) — reallocates and re-carves prompt-path buffers.
- `begin` (src/models/gemma4/prompt.cpp:146) — begins a window/chunk: staging and tier/table refresh.
- `end` (src/models/gemma4/prompt.cpp:205) — ends a window/chunk: read-back and release.
- `issue` (src/models/gemma4/prompt.cpp:217) — copies a layer's RAM experts into staging.
- `stage` (src/models/gemma4/prompt.cpp:225) — stages vision projector + warm-up encode (encoder) / stages tokens+positions (session/prompt).
- `chunk` (src/models/gemma4/prompt.cpp:236) — prompt chunk: stage, embed, layers.
- `picture` (src/models/gemma4/prompt.cpp:243) — picture rows as a span prompt chunk.
- `layers` (src/models/gemma4/prompt.cpp:249) — prompt chunk layer loop (attn, MLP, experts).

### src/models/gemma4/prompt.hpp (1)

- `beside_stream` (src/models/gemma4/prompt.hpp:49) — implementation helper for this file (see findings for issues).

### src/models/gemma4/session.cpp (69)

- `init` (src/models/gemma4/session.cpp:86) — initializes buffers/state.
- `g_alloc` (src/models/gemma4/session.cpp:149) — implementation helper for this file (see findings for issues).
- `Session` (src/models/gemma4/session.cpp:171) — implementation helper for this file (see findings for issues).
- `init` (src/models/gemma4/session.cpp:183) — initializes buffers/state.
- `decode_window` (src/models/gemma4/session.cpp:291) — decode window entry point.
- `batch_rows` (src/models/gemma4/session.cpp:325) — implementation helper for this file (see findings for issues).
- `batch_name` (src/models/gemma4/session.cpp:327) — implementation helper for this file (see findings for issues).
- `batch_context` (src/models/gemma4/session.cpp:330) — implementation helper for this file (see findings for issues).
- `batch_shared` (src/models/gemma4/session.cpp:331) — implementation helper for this file (see findings for issues).
- `batch_stream` (src/models/gemma4/session.cpp:332) — implementation helper for this file (see findings for issues).
- `batch_reserve` (src/models/gemma4/session.cpp:333) — implementation helper for this file (see findings for issues).
- `batch_stage` (src/models/gemma4/session.cpp:344) — stages inputs/weights for the next launch.
- `batch_forward` (src/models/gemma4/session.cpp:349) — forward pass over the given rows.
- `batch_take` (src/models/gemma4/session.cpp:355) — implementation helper for this file (see findings for issues).
- `batch_draw` (src/models/gemma4/session.cpp:376) — implementation helper for this file (see findings for issues).
- `prefill_chunk` (src/models/gemma4/session.cpp:380) — prompt/prefill entry point.
- `encode_image` (src/models/gemma4/session.cpp:448) — implementation helper for this file (see findings for issues).
- `images_done` (src/models/gemma4/session.cpp:456) — implementation helper for this file (see findings for issues).
- `prefill_embeddings` (src/models/gemma4/session.cpp:457) — prompt/prefill entry point.
- `set_logit_bias` (src/models/gemma4/session.cpp:485) — setter: stores/uploads the named state.
- `resample_row` (src/models/gemma4/session.cpp:493) — implementation helper for this file (see findings for issues).
- `row_logprobs` (src/models/gemma4/session.cpp:511) — implementation helper for this file (see findings for issues).
- `info_words` (src/models/gemma4/session.cpp:524) — status/info string.
- `weight_map` (src/models/gemma4/session.cpp:536) — weight-map reporting.
- `set_low_memory` (src/models/gemma4/session.cpp:547) — setter: stores/uploads the named state.
- `copy_logits` (src/models/gemma4/session.cpp:552) — implementation helper for this file (see findings for issues).
- `set_history` (src/models/gemma4/session.cpp:559) — setter: stores/uploads the named state.
- `auto_spec_off` (src/models/gemma4/session.cpp:567) — implementation helper for this file (see findings for issues).
- `max_window` (src/models/gemma4/session.cpp:568) — implementation helper for this file (see findings for issues).
- `max_verify_window` (src/models/gemma4/session.cpp:569) — implementation helper for this file (see findings for issues).
- `window_limit` (src/models/gemma4/session.cpp:570) — implementation helper for this file (see findings for issues).
- `copy_drafts` (src/models/gemma4/session.cpp:571) — speculative-draft entry point.
- `draft_begin` (src/models/gemma4/session.cpp:572) — begins a window/chunk: staging and tier/table refresh.
- `draft_end` (src/models/gemma4/session.cpp:606) — ends a window/chunk: read-back and release.
- `ring_bytes` (src/models/gemma4/session.cpp:623) — byte-size accounting for the named buffers.
- `running_bytes` (src/models/gemma4/session.cpp:624) — running-state (ring checkpoint) handling.
- `running_state` (src/models/gemma4/session.cpp:634) — running-state (ring checkpoint) handling.
- `running_restored` (src/models/gemma4/session.cpp:672) — restores conversation/cache state.
- `cell_format` (src/models/gemma4/session.cpp:678) — cache cell format/size helper.
- `cell_bytes` (src/models/gemma4/session.cpp:679) — byte-size accounting for the named buffers.
- `cells_bytes` (src/models/gemma4/session.cpp:683) — byte-size accounting for the named buffers.
- `save_cells` (src/models/gemma4/session.cpp:691) — saves conversation/cache state.
- `restore_cells` (src/models/gemma4/session.cpp:721) — restores conversation/cache state.
- `kv_back` (src/models/gemma4/session.cpp:748) — KV-pool/cache accounting or backing.
- `kv_trim` (src/models/gemma4/session.cpp:756) — KV-pool/cache accounting or backing.
- `kv_pool_line` (src/models/gemma4/session.cpp:767) — KV-pool/cache accounting or backing.
- `prefill_window_rows` (src/models/gemma4/session.cpp:775) — prompt/prefill entry point.
- `prefill_beside_rows` (src/models/gemma4/session.cpp:778) — prompt/prefill entry point.
- `kv_bytes` (src/models/gemma4/session.cpp:780) — KV-pool/cache accounting or backing.
- `cells_bytes_layer` (src/models/gemma4/session.cpp:786) — byte-size accounting for the named buffers.
- `expert_counts` (src/models/gemma4/session.cpp:789) — expert tier/count/placement helper.
- `experts_by_card` (src/models/gemma4/session.cpp:794) — expert tier/count/placement helper.
- `stale` (src/models/gemma4/session.cpp:802) — implementation helper for this file (see findings for issues).
- `alloc` (src/models/gemma4/session.cpp:807) — implementation helper for this file (see findings for issues).
- `full_keys_of` (src/models/gemma4/session.cpp:818) — implementation helper for this file (see findings for issues).
- `stage` (src/models/gemma4/session.cpp:826) — stages vision projector + warm-up encode (encoder) / stages tokens+positions (session/prompt).
- `forward` (src/models/gemma4/session.cpp:842) — forward pass over the given rows.
- `launch_window` (src/models/gemma4/session.cpp:853) — kernel launch dispatcher (shape/arch selection).
- `check` (src/models/gemma4/session.cpp:872) — validation/error check helper.
- `kv_segs` (src/models/gemma4/session.cpp:882) — KV-pool/cache accounting or backing.
- `attn_rows` (src/models/gemma4/session.cpp:895) — attention kernel/launch.
- `product` (src/models/gemma4/session.cpp:916) — implementation helper for this file (see findings for issues).
- `body` (src/models/gemma4/session.cpp:927) — implementation helper for this file (see findings for issues).
- `dproduct` (src/models/gemma4/session.cpp:1026) — implementation helper for this file (see findings for issues).
- `draft_chain` (src/models/gemma4/session.cpp:1039) — speculative-draft entry point.
- `device_bias` (src/models/gemma4/session.cpp:1094) — implementation helper for this file (see findings for issues).
- `device_mask` (src/models/gemma4/session.cpp:1112) — implementation helper for this file (see findings for issues).
- `draw` (src/models/gemma4/session.cpp:1131) — implementation helper for this file (see findings for issues).
- `make_session` (src/models/gemma4/session.cpp:1199) — factory: constructs and returns.

### src/models/gemma4/vision.cpp (2)

- `plan_image` (src/models/gemma4/vision.cpp:9) — plans resized image size in whole cells under the soft-token budget.
- `encoder_input` (src/models/gemma4/vision.cpp:44) — alpha-composites over white and bicubic-resizes to the plan.

### src/models/gemma4/vision.hpp (1)

- `cells` (src/models/gemma4/vision.hpp:26) — image cell count cols*rows.

### src/models/gemma4/vision_encoder.cpp (5)

- `weights_bytes` (src/models/gemma4/vision_encoder.cpp:11) — vision weights byte count.
- `region_bytes` (src/models/gemma4/vision_encoder.cpp:12) — vision region byte count.
- `stage` (src/models/gemma4/vision_encoder.cpp:14) — stages vision projector + warm-up encode (encoder) / stages tokens+positions (session/prompt).
- `run` (src/models/gemma4/vision_encoder.cpp:38) — host expert jobs for one layer window.
- `encode` (src/models/gemma4/vision_encoder.cpp:50) — decodes/plans/encodes an image to embedding rows.

### src/models/gemma4/vision_encoder.hpp (3)

- `staged` (src/models/gemma4/vision_encoder.hpp:32) — whether vision encoder is staged.
- `set_lender` (src/models/gemma4/vision_encoder.hpp:34) — sets vision region lender.
- `release` (src/models/gemma4/vision_encoder.hpp:42) — releases vision region.

### src/models/gemma4/vision_parity.cpp (5)

- `ms_since` (src/models/gemma4/vision_parity.cpp:30) — parity/test case or fixture builder for this file.
- `stem` (src/models/gemma4/vision_parity.cpp:32) — parity/test case or fixture builder for this file.
- `has_ext` (src/models/gemma4/vision_parity.cpp:39) — parity/test case or fixture builder for this file.
- `write_bytes` (src/models/gemma4/vision_parity.cpp:43) — parity/test case or fixture builder for this file.
- `main` (src/models/gemma4/vision_parity.cpp:52) — parity/test driver: runs the checks/benches in this file and reports failures.

### src/models/gemma4/vision_test.cpp (2)

- `expect` (src/models/gemma4/vision_test.cpp:18) — test assertion helper: records/prints a failure.
- `main` (src/models/gemma4/vision_test.cpp:25) — parity/test driver: runs the checks/benches in this file and reports failures.

## glm5next (251)


### src/models/glm5next/adapter.cpp (13)

- `Adapter` (src/models/glm5next/adapter.cpp:35) — Adapter.
- `arch` (src/models/glm5next/adapter.cpp:38) — arch.
- `validate` (src/models/glm5next/adapter.cpp:40) — validate.
- `describe` (src/models/glm5next/adapter.cpp:42) — describe.
- `make_model` (src/models/glm5next/adapter.cpp:44) — make model.
- `max_slots` (src/models/glm5next/adapter.cpp:49) — max slots.
- `parse_flag` (src/models/glm5next/adapter.cpp:53) — parse flag.
- `tokenizer_spec` (src/models/glm5next/adapter.cpp:62) — tokenizer spec.
- `gpu_modes` (src/models/glm5next/adapter.cpp:67) — gpu modes.
- `pretokenizer` (src/models/glm5next/adapter.cpp:69) — pretokenizer.
- `token_names` (src/models/glm5next/adapter.cpp:71) — token names.
- `tool_form` (src/models/glm5next/adapter.cpp:78) — tool form.
- `make_adapter` (src/models/glm5next/adapter.cpp:99) — make adapter.

### src/models/glm5next/cache.cpp (2)

- `cache_dims` (src/models/glm5next/cache.cpp:6) — cache dims.
- `cache_bytes` (src/models/glm5next/cache.cpp:38) — cache bytes.

### src/models/glm5next/cache.hpp (1)

- `n_pools` (src/models/glm5next/cache.hpp:45) — declaration/inline helper: n pools.

### src/models/glm5next/cache_buf.cpp (11)

- `alloc_f32` (src/models/glm5next/cache_buf.cpp:9) — alloc f32.
- `alloc` (src/models/glm5next/cache_buf.cpp:21) — alloc.
- `free` (src/models/glm5next/cache_buf.cpp:66) — free.
- `reset` (src/models/glm5next/cache_buf.cpp:79) — reset.
- `kda_state` (src/models/glm5next/cache_buf.cpp:90) — kda state.
- `kda_conv` (src/models/glm5next/cache_buf.cpp:93) — kda conv.
- `mla_latent` (src/models/glm5next/cache_buf.cpp:96) — mla latent.
- `draft_latent` (src/models/glm5next/cache_buf.cpp:99) — draft latent.
- `idx_pooled` (src/models/glm5next/cache_buf.cpp:102) — idx pooled.
- `idx_pending` (src/models/glm5next/cache_buf.cpp:105) — idx pending.
- `running_blocks` (src/models/glm5next/cache_buf.cpp:109) — running blocks.

### src/models/glm5next/cache_buf.hpp (7)

- `empty` (src/models/glm5next/cache_buf.hpp:45) — declaration/inline helper: empty.
- `bytes` (src/models/glm5next/cache_buf.hpp:46) — declaration/inline helper: bytes.
- `context` (src/models/glm5next/cache_buf.hpp:47) — declaration/inline helper: context.
- `n_seq` (src/models/glm5next/cache_buf.hpp:48) — declaration/inline helper: n seq.
- `latent_floats` (src/models/glm5next/cache_buf.hpp:66) — declaration/inline helper: latent floats.
- `pooled_floats` (src/models/glm5next/cache_buf.hpp:67) — declaration/inline helper: pooled floats.
- `dims` (src/models/glm5next/cache_buf.hpp:68) — declaration/inline helper: dims.

### src/models/glm5next/forward.cpp (37)

- `ck` (src/models/glm5next/forward.cpp:62) — ck.
- `kda_first_floats` (src/models/glm5next/forward.cpp:71) — kda first floats.
- `GlmForward` (src/models/glm5next/forward.cpp:147) — Glm Forward.
- `free_scratch` (src/models/glm5next/forward.cpp:393) — free scratch.
- `pin_rows` (src/models/glm5next/forward.cpp:406) — pin rows.
- `release_wide_window` (src/models/glm5next/forward.cpp:422) — release wide window.
- `grow` (src/models/glm5next/forward.cpp:430) — grow.
- `proj` (src/models/glm5next/forward.cpp:553) — proj.
- `proj_at` (src/models/glm5next/forward.cpp:574) — proj at.
- `quantize_act` (src/models/glm5next/forward.cpp:604) — quantize act.
- `proj_heads` (src/models/glm5next/forward.cpp:616) — proj heads.
- `proj_rows` (src/models/glm5next/forward.cpp:692) — proj rows.
- `grow_mmq` (src/models/glm5next/forward.cpp:703) — grow mmq.
- `mmq_weight` (src/models/glm5next/forward.cpp:728) — mmq weight.
- `proj_mmq` (src/models/glm5next/forward.cpp:749) — proj mmq.
- `weight` (src/models/glm5next/forward.cpp:799) — weight.
- `dequantized` (src/models/glm5next/forward.cpp:837) — dequantized.
- `embed` (src/models/glm5next/forward.cpp:885) — embed.
- `layernorm_rows` (src/models/glm5next/forward.cpp:943) — layernorm rows.
- `kda_attention` (src/models/glm5next/forward.cpp:955) — kda attention.
- `dsa_cells` (src/models/glm5next/forward.cpp:1058) — dsa cells.
- `mla_latents` (src/models/glm5next/forward.cpp:1125) — mla latents.
- `mla_read` (src/models/glm5next/forward.cpp:1145) — mla read.
- `mla_attention` (src/models/glm5next/forward.cpp:1173) — mla attention.
- `mtp_block` (src/models/glm5next/forward.cpp:1213) — mtp block.
- `mtp_rows` (src/models/glm5next/forward.cpp:1261) — mtp rows.
- `draft` (src/models/glm5next/forward.cpp:1294) — draft.
- `mlp` (src/models/glm5next/forward.cpp:1353) — mlp.
- `shared_rows` (src/models/glm5next/forward.cpp:1572) — shared rows.
- `add_shared` (src/models/glm5next/forward.cpp:1590) — add shared.
- `first_row_back` (src/models/glm5next/forward.cpp:1596) — first row back.
- `settle_at` (src/models/glm5next/forward.cpp:1612) — settle at.
- `restored` (src/models/glm5next/forward.cpp:1625) — restored.
- `run` (src/models/glm5next/forward.cpp:1632) — run.
- `copy_logits` (src/models/glm5next/forward.cpp:1768) — copy logits.
- `copy_row_logits` (src/models/glm5next/forward.cpp:1773) — copy row logits.
- `forward_footprint_bytes` (src/models/glm5next/forward.cpp:1782) — forward footprint bytes.

### src/models/glm5next/forward.hpp (12)

- `ok` (src/models/glm5next/forward.hpp:54) — declaration/inline helper: ok.
- `row_logits` (src/models/glm5next/forward.hpp:67) — declaration/inline helper: row logits.
- `logit_rows` (src/models/glm5next/forward.hpp:68) — declaration/inline helper: logit rows.
- `drafts` (src/models/glm5next/forward.hpp:73) — declaration/inline helper: drafts.
- `draft_ready` (src/models/glm5next/forward.hpp:77) — declaration/inline helper: draft ready.
- `memo_bytes` (src/models/glm5next/forward.hpp:88) — declaration/inline helper: memo bytes.
- `held_bytes` (src/models/glm5next/forward.hpp:91) — declaration/inline helper: held bytes.
- `scratch_units` (src/models/glm5next/forward.hpp:95) — declaration/inline helper: scratch units.
- `window_cap` (src/models/glm5next/forward.hpp:96) — declaration/inline helper: window cap.
- `prompt_moe` (src/models/glm5next/forward.hpp:98) — declaration/inline helper: prompt moe.
- `mtp_layer` (src/models/glm5next/forward.hpp:173) — declaration/inline helper: mtp layer.
- `mtp_keep_row` (src/models/glm5next/forward.hpp:186) — declaration/inline helper: mtp keep row.

### src/models/glm5next/kernels/cell_expand.cu (2)

- `cell_expand_kernel` (src/models/glm5next/kernels/cell_expand.cu:15) — device kernel: cell expand kernel.
- `cell_expand` (src/models/glm5next/kernels/cell_expand.cu:52) — kernel-side helper/launcher: cell expand.

### src/models/glm5next/kernels/cell_expand.hpp (1)

- `cell_expand_n_sel` (src/models/glm5next/kernels/cell_expand.hpp:26) — declaration/inline helper: cell expand n sel.

### src/models/glm5next/kernels/expert_sum.cu (6)

- `k_weighted_sum_block` (src/models/glm5next/kernels/expert_sum.cu:16) — kernel-side helper/launcher: k weighted sum block.
- `k_weighted_sum_map` (src/models/glm5next/kernels/expert_sum.cu:31) — kernel-side helper/launcher: k weighted sum map.
- `k_put_words` (src/models/glm5next/kernels/expert_sum.cu:54) — kernel-side helper/launcher: k put words.
- `weighted_sum_block` (src/models/glm5next/kernels/expert_sum.cu:60) — kernel-side helper/launcher: weighted sum block.
- `weighted_sum_map` (src/models/glm5next/kernels/expert_sum.cu:66) — kernel-side helper/launcher: weighted sum map.
- `put_words` (src/models/glm5next/kernels/expert_sum.cu:73) — kernel-side helper/launcher: put words.

### src/models/glm5next/kernels/head_transpose.cu (4)

- `head_major_kernel` (src/models/glm5next/kernels/head_transpose.cu:12) — device kernel: head major kernel.
- `head_store_kernel` (src/models/glm5next/kernels/head_transpose.cu:23) — device kernel: head store kernel.
- `head_major` (src/models/glm5next/kernels/head_transpose.cu:34) — kernel-side helper/launcher: head major.
- `head_store` (src/models/glm5next/kernels/head_transpose.cu:41) — kernel-side helper/launcher: head store.

### src/models/glm5next/kernels/idx_score.cu (3)

- `warp_sum` (src/models/glm5next/kernels/idx_score.cu:19) — kernel-side helper/launcher: warp sum.
- `idx_score_kernel` (src/models/glm5next/kernels/idx_score.cu:25) — device kernel: idx score kernel.
- `idx_score` (src/models/glm5next/kernels/idx_score.cu:98) — kernel-side helper/launcher: idx score.

### src/models/glm5next/kernels/idx_select.cu (6)

- `order_key` (src/models/glm5next/kernels/idx_select.cu:21) — kernel-side helper/launcher: order key.
- `warp_sum` (src/models/glm5next/kernels/idx_select.cu:27) — kernel-side helper/launcher: warp sum.
- `block_scan` (src/models/glm5next/kernels/idx_select.cu:34) — kernel-side helper/launcher: block scan.
- `topk_block` (src/models/glm5next/kernels/idx_select.cu:50) — kernel-side helper/launcher: topk block.
- `idx_select_kernel` (src/models/glm5next/kernels/idx_select.cu:149) — device kernel: idx select kernel.
- `idx_select` (src/models/glm5next/kernels/idx_select.cu:162) — kernel-side helper/launcher: idx select.

### src/models/glm5next/kernels/kda.cu (4)

- `kda_step_kernel` (src/models/glm5next/kernels/kda.cu:20) — device kernel: kda step kernel.
- `kda_scan_kernel` (src/models/glm5next/kernels/kda.cu:67) — device kernel: kda scan kernel.
- `kda_scan` (src/models/glm5next/kernels/kda.cu:135) — kernel-side helper/launcher: kda scan.
- `kda_step` (src/models/glm5next/kernels/kda.cu:152) — kernel-side helper/launcher: kda step.

### src/models/glm5next/kernels/kda_front.cu (4)

- `sigmoid_f` (src/models/glm5next/kernels/kda_front.cu:16) — kernel-side helper/launcher: sigmoid f.
- `kda_front_kernel` (src/models/glm5next/kernels/kda_front.cu:24) — device kernel: kda front kernel.
- `kda_front` (src/models/glm5next/kernels/kda_front.cu:102) — kernel-side helper/launcher: kda front.
- `kda_front_rows` (src/models/glm5next/kernels/kda_front.cu:110) — kernel-side helper/launcher: kda front rows.

### src/models/glm5next/kernels/kda_norm.cu (2)

- `kda_norm_kernel` (src/models/glm5next/kernels/kda_norm.cu:16) — device kernel: kda norm kernel.
- `kda_norm` (src/models/glm5next/kernels/kda_norm.cu:47) — kernel-side helper/launcher: kda norm.

### src/models/glm5next/kernels/kpool.cu (5)

- `kpool_compress_kernel` (src/models/glm5next/kernels/kpool.cu:14) — device kernel: kpool compress kernel.
- `kpool_stage_kernel` (src/models/glm5next/kernels/kpool.cu:44) — device kernel: kpool stage kernel.
- `kpool_pend_kernel` (src/models/glm5next/kernels/kpool.cu:66) — device kernel: kpool pend kernel.
- `kpool_stage` (src/models/glm5next/kernels/kpool.cu:80) — kernel-side helper/launcher: kpool stage.
- `kpool_compress` (src/models/glm5next/kernels/kpool.cu:99) — kernel-side helper/launcher: kpool compress.

### src/models/glm5next/kernels/mla_sparse.cu (10)

- `scales` (src/models/glm5next/kernels/mla_sparse.cu:31) — kernel-side helper/launcher: scales.
- `load4` (src/models/glm5next/kernels/mla_sparse.cu:32) — kernel-side helper/launcher: load4.
- `load2` (src/models/glm5next/kernels/mla_sparse.cu:33) — kernel-side helper/launcher: load2.
- `cvt4` (src/models/glm5next/kernels/mla_sparse.cu:34) — kernel-side helper/launcher: cvt4.
- `cvt4` (src/models/glm5next/kernels/mla_sparse.cu:35) — kernel-side helper/launcher: cvt4.
- `cvt2` (src/models/glm5next/kernels/mla_sparse.cu:36) — kernel-side helper/launcher: cvt2.
- `mla_partial_kernel` (src/models/glm5next/kernels/mla_sparse.cu:40) — device kernel: mla partial kernel.
- `mla_merge_kernel` (src/models/glm5next/kernels/mla_sparse.cu:87) — device kernel: mla merge kernel.
- `mla_sparse_workspace_floats` (src/models/glm5next/kernels/mla_sparse.cu:114) — kernel-side helper/launcher: mla sparse workspace floats.
- `mla_sparse` (src/models/glm5next/kernels/mla_sparse.cu:119) — kernel-side helper/launcher: mla sparse.

### src/models/glm5next/meta.hpp (5)

- `key_u` (src/models/glm5next/meta.hpp:28) — declaration/inline helper: key u.
- `layer_kinds` (src/models/glm5next/meta.hpp:36) — declaration/inline helper: layer kinds.
- `drafter_layers` (src/models/glm5next/meta.hpp:46) — declaration/inline helper: drafter layers.
- `validate_meta` (src/models/glm5next/meta.hpp:54) — declaration/inline helper: validate meta.
- `describe_meta` (src/models/glm5next/meta.hpp:87) — declaration/inline helper: describe meta.

### src/models/glm5next/model.cpp (11)

- `load` (src/models/glm5next/model.cpp:57) — load.
- `check_expert_layouts` (src/models/glm5next/model.cpp:153) — check expert layouts.
- `check_draft_weights` (src/models/glm5next/model.cpp:218) — check draft weights.
- `plan` (src/models/glm5next/model.cpp:284) — plan.
- `peer` (src/models/glm5next/model.cpp:316) — peer.
- `tier_spec` (src/models/glm5next/model.cpp:318) — tier spec.
- `ensure_tier` (src/models/glm5next/model.cpp:365) — ensure tier.
- `draft_spec` (src/models/glm5next/model.cpp:423) — draft spec.
- `ensure_draft_tier` (src/models/glm5next/model.cpp:447) — ensure draft tier.
- `attach` (src/models/glm5next/model.cpp:479) — attach.
- `tensor` (src/models/glm5next/model.cpp:486) — tensor.

### src/models/glm5next/model.hpp (20)

- `desc` (src/models/glm5next/model.hpp:46) — declaration/inline helper: desc.
- `pack` (src/models/glm5next/model.hpp:47) — declaration/inline helper: pack.
- `geo` (src/models/glm5next/model.hpp:48) — declaration/inline helper: geo.
- `dev_tensors` (src/models/glm5next/model.hpp:53) — declaration/inline helper: dev tensors.
- `tensor` (src/models/glm5next/model.hpp:54) — declaration/inline helper: tensor.
- `device` (src/models/glm5next/model.hpp:58) — declaration/inline helper: device.
- `footprint_bytes` (src/models/glm5next/model.hpp:61) — declaration/inline helper: footprint bytes.
- `path` (src/models/glm5next/model.hpp:62) — declaration/inline helper: path.
- `read_fd` (src/models/glm5next/model.hpp:64) — declaration/inline helper: read fd.
- `tier` (src/models/glm5next/model.hpp:67) — declaration/inline helper: tier.
- `draft_tier` (src/models/glm5next/model.hpp:70) — declaration/inline helper: draft tier.
- `host_rows` (src/models/glm5next/model.hpp:76) — declaration/inline helper: host rows.
- `host_rows_dev` (src/models/glm5next/model.hpp:79) — declaration/inline helper: host rows dev.
- `host_act` (src/models/glm5next/model.hpp:82) — declaration/inline helper: host act.
- `expert_layout` (src/models/glm5next/model.hpp:85) — declaration/inline helper: expert layout.
- `has_experts` (src/models/glm5next/model.hpp:87) — declaration/inline helper: has experts.
- `draft_expert_layout` (src/models/glm5next/model.hpp:92) — declaration/inline helper: draft expert layout.
- `has_draft_experts` (src/models/glm5next/model.hpp:93) — declaration/inline helper: has draft experts.
- `wide_windows_asked` (src/models/glm5next/model.hpp:97) — declaration/inline helper: wide windows asked.
- `drafting_asked` (src/models/glm5next/model.hpp:99) — declaration/inline helper: drafting asked.

### src/models/glm5next/pack.cpp (6)

- `num_or` (src/models/glm5next/pack.cpp:14) — num or.
- `member` (src/models/glm5next/pack.cpp:15) — member.
- `clamp_array` (src/models/glm5next/pack.cpp:20) — clamp array.
- `read_expert_layout` (src/models/glm5next/pack.cpp:39) — read expert layout.
- `read_pool_index` (src/models/glm5next/pack.cpp:84) — read pool index.
- `open_pack` (src/models/glm5next/pack.cpp:163) — open pack.

### src/models/glm5next/pack.hpp (7)

- `n_model_layers` (src/models/glm5next/pack.hpp:42) — declaration/inline helper: n model layers.
- `is_mla` (src/models/glm5next/pack.hpp:43) — declaration/inline helper: is mla.
- `shared_ffn` (src/models/glm5next/pack.hpp:45) — declaration/inline helper: shared ffn.
- `find` (src/models/glm5next/pack.hpp:76) — declaration/inline helper: find.
- `find` (src/models/glm5next/pack.hpp:80) — declaration/inline helper: find.
- `find_mtp` (src/models/glm5next/pack.hpp:83) — declaration/inline helper: find mtp.
- `find_mtp` (src/models/glm5next/pack.hpp:87) — declaration/inline helper: find mtp.

### src/models/glm5next/prefill_plan.hpp (4)

- `window_units` (src/models/glm5next/prefill_plan.hpp:39) — declaration/inline helper: window units.
- `kda_units` (src/models/glm5next/prefill_plan.hpp:104) — declaration/inline helper: kda units.
- `window_bytes` (src/models/glm5next/prefill_plan.hpp:111) — declaration/inline helper: window bytes.
- `max_chunk` (src/models/glm5next/prefill_plan.hpp:123) — declaration/inline helper: max chunk.

### src/models/glm5next/prefill_plan_test.cpp (4)

- `check` (src/models/glm5next/prefill_plan_test.cpp:17) — test/parity/bench helper or case: check.
- `tiny` (src/models/glm5next/prefill_plan_test.cpp:25) — test/parity/bench helper or case: tiny.
- `real` (src/models/glm5next/prefill_plan_test.cpp:38) — test/parity/bench helper or case: real.
- `main` (src/models/glm5next/prefill_plan_test.cpp:51) — test/parity/bench driver: runs this file's checks and reports failures.

### src/models/glm5next/prompt_moe.cpp (21)

- `read_past` (src/models/glm5next/prompt_moe.cpp:33) — read past.
- `prompt_stage_stride` (src/models/glm5next/prompt_moe.cpp:45) — prompt stage stride.
- `prompt_moe_usable` (src/models/glm5next/prompt_moe.cpp:57) — prompt moe usable.
- `prompt_moe_fixed_bytes` (src/models/glm5next/prompt_moe.cpp:72) — prompt moe fixed bytes.
- `init` (src/models/glm5next/prompt_moe.cpp:103) — init.
- `rows_for` (src/models/glm5next/prompt_moe.cpp:153) — rows for.
- `start_ids` (src/models/glm5next/prompt_moe.cpp:169) — start ids.
- `wait_ids` (src/models/glm5next/prompt_moe.cpp:181) — wait ids.
- `group_pairs` (src/models/glm5next/prompt_moe.cpp:189) — group pairs.
- `start_peer` (src/models/glm5next/prompt_moe.cpp:203) — start peer.
- `routed` (src/models/glm5next/prompt_moe.cpp:247) — routed.
- `copy_expert` (src/models/glm5next/prompt_moe.cpp:374) — copy expert.
- `products` (src/models/glm5next/prompt_moe.cpp:398) — products.
- `finish` (src/models/glm5next/prompt_moe.cpp:457) — finish.
- `ring_bytes` (src/models/glm5next/prompt_moe.cpp:475) — ring bytes.
- `open_ring` (src/models/glm5next/prompt_moe.cpp:489) — open ring.
- `close_ring` (src/models/glm5next/prompt_moe.cpp:523) — close ring.
- `plan_away` (src/models/glm5next/prompt_moe.cpp:552) — plan away.
- `ring_begin` (src/models/glm5next/prompt_moe.cpp:578) — ring begin.
- `ring_start` (src/models/glm5next/prompt_moe.cpp:589) — ring start.
- `routed_ring` (src/models/glm5next/prompt_moe.cpp:630) — routed ring.

### src/models/glm5next/prompt_moe.hpp (4)

- `size` (src/models/glm5next/prompt_moe.hpp:55) — declaration/inline helper: size.
- `forget` (src/models/glm5next/prompt_moe.hpp:68) — declaration/inline helper: forget.
- `cap` (src/models/glm5next/prompt_moe.hpp:69) — declaration/inline helper: cap.
- `ring_on` (src/models/glm5next/prompt_moe.hpp:83) — declaration/inline helper: ring on.

### src/models/glm5next/session.cpp (29)

- `forward` (src/models/glm5next/session.cpp:67) — forward.
- `mla_scratch_units` (src/models/glm5next/session.cpp:82) — mla scratch units.
- `fixed_units` (src/models/glm5next/session.cpp:90) — fixed units.
- `fit_window` (src/models/glm5next/session.cpp:96) — fit window.
- `window_cost` (src/models/glm5next/session.cpp:108) — window cost.
- `window_cap` (src/models/glm5next/session.cpp:120) — window cap.
- `check_fits` (src/models/glm5next/session.cpp:163) — check fits.
- `set_logit_bias` (src/models/glm5next/session.cpp:175) — set logit bias.
- `resample_row` (src/models/glm5next/session.cpp:195) — resample row.
- `max_window` (src/models/glm5next/session.cpp:244) — max window.
- `expert_counts` (src/models/glm5next/session.cpp:252) — expert counts.
- `experts_by_card` (src/models/glm5next/session.cpp:261) — experts by card.
- `expert_map` (src/models/glm5next/session.cpp:271) — expert map.
- `draft_begin` (src/models/glm5next/session.cpp:278) — draft begin.
- `draft_end` (src/models/glm5next/session.cpp:297) — draft end.
- `copy_logits` (src/models/glm5next/session.cpp:313) — copy logits.
- `decode_window` (src/models/glm5next/session.cpp:339) — decode window.
- `running_bytes` (src/models/glm5next/session.cpp:427) — running bytes.
- `running_state` (src/models/glm5next/session.cpp:433) — running state.
- `running_restored` (src/models/glm5next/session.cpp:451) — running restored.
- `pooled_rows_for` (src/models/glm5next/session.cpp:461) — pooled rows for.
- `cells_bytes` (src/models/glm5next/session.cpp:468) — cells bytes.
- `disk_row_cells` (src/models/glm5next/session.cpp:475) — disk row cells.
- `save_cells` (src/models/glm5next/session.cpp:477) — save cells.
- `restore_cells` (src/models/glm5next/session.cpp:521) — restore cells.
- `prefill_chunk` (src/models/glm5next/session.cpp:556) — prefill chunk.
- `open_ring` (src/models/glm5next/session.cpp:589) — open ring.
- `end_prompt` (src/models/glm5next/session.cpp:615) — end prompt.
- `make_session_impl` (src/models/glm5next/session.cpp:629) — make session impl.

### src/models/glm5next/session.hpp (10)

- `model` (src/models/glm5next/session.hpp:32) — declaration/inline helper: model.
- `caches` (src/models/glm5next/session.hpp:33) — declaration/inline helper: caches.
- `device` (src/models/glm5next/session.hpp:34) — declaration/inline helper: device.
- `stream` (src/models/glm5next/session.hpp:35) — declaration/inline helper: stream.
- `logits` (src/models/glm5next/session.hpp:37) — declaration/inline helper: logits.
- `logits` (src/models/glm5next/session.hpp:38) — declaration/inline helper: logits.
- `n_vocab` (src/models/glm5next/session.hpp:39) — declaration/inline helper: n vocab.
- `context` (src/models/glm5next/session.hpp:40) — declaration/inline helper: context.
- `n_seq` (src/models/glm5next/session.hpp:41) — declaration/inline helper: n seq.
- `disk_min_tokens` (src/models/glm5next/session.hpp:90) — declaration/inline helper: disk min tokens.

## qwen35 (66)


### src/models/qwen35/adapter.cpp (59)

- `vram_reserve` (src/models/qwen35/adapter.cpp:39) — vram reserve.
- `block_meta` (src/models/qwen35/adapter.cpp:44) — block meta.
- `weight_bytes` (src/models/qwen35/adapter.cpp:82) — weight bytes.
- `on_card` (src/models/qwen35/adapter.cpp:85) — on card.
- `run_options` (src/models/qwen35/adapter.cpp:95) — run options.
- `layer_weights` (src/models/qwen35/adapter.cpp:120) — layer weights.
- `plan_pack` (src/models/qwen35/adapter.cpp:132) — plan pack.
- `desc` (src/models/qwen35/adapter.cpp:167) — desc.
- `gpu_report` (src/models/qwen35/adapter.cpp:169) — gpu report.
- `plan` (src/models/qwen35/adapter.cpp:178) — plan.
- `attach` (src/models/qwen35/adapter.cpp:186) — attach.
- `plan_load` (src/models/qwen35/adapter.cpp:212) — plan load.
- `plan_cards` (src/models/qwen35/adapter.cpp:446) — plan cards.
- `split_spec` (src/models/qwen35/adapter.cpp:482) — split spec.
- `split_place` (src/models/qwen35/adapter.cpp:488) — split place.
- `split_part` (src/models/qwen35/adapter.cpp:516) — split part.
- `peer_card` (src/models/qwen35/adapter.cpp:521) — peer card.
- `peer_room` (src/models/qwen35/adapter.cpp:522) — peer room.
- `peer_spec` (src/models/qwen35/adapter.cpp:527) — peer spec.
- `peer_place` (src/models/qwen35/adapter.cpp:533) — peer place.
- `peer_main` (src/models/qwen35/adapter.cpp:537) — peer main.
- `plan_stage` (src/models/qwen35/adapter.cpp:541) — plan stage.
- `plan_stage_memory` (src/models/qwen35/adapter.cpp:565) — plan stage memory.
- `layer` (src/models/qwen35/adapter.cpp:572) — layer.
- `moe_ffn` (src/models/qwen35/adapter.cpp:608) — moe ffn.
- `plan_experts` (src/models/qwen35/adapter.cpp:620) — plan experts.
- `block_drafter` (src/models/qwen35/adapter.cpp:655) — block drafter.
- `bf16_concat` (src/models/qwen35/adapter.cpp:711) — bf16 concat.
- `bf16` (src/models/qwen35/adapter.cpp:727) — bf16.
- `need` (src/models/qwen35/adapter.cpp:732) — need.
- `reserve_block` (src/models/qwen35/adapter.cpp:748) — reserve block.
- `take` (src/models/qwen35/adapter.cpp:766) — take.
- `upload` (src/models/qwen35/adapter.cpp:781) — upload.
- `queue` (src/models/qwen35/adapter.cpp:790) — queue.
- `floats` (src/models/qwen35/adapter.cpp:800) — floats.
- `bf16_pair` (src/models/qwen35/adapter.cpp:806) — bf16 pair.
- `linear` (src/models/qwen35/adapter.cpp:823) — linear.
- `Adapter` (src/models/qwen35/adapter.cpp:888) — Adapter.
- `arch` (src/models/qwen35/adapter.cpp:890) — arch.
- `validate` (src/models/qwen35/adapter.cpp:891) — validate.
- `describe` (src/models/qwen35/adapter.cpp:892) — describe.
- `make_model` (src/models/qwen35/adapter.cpp:894) — make model.
- `tokenizer_spec` (src/models/qwen35/adapter.cpp:896) — tokenizer spec.
- `pretokenizer` (src/models/qwen35/adapter.cpp:897) — pretokenizer.
- `token_names` (src/models/qwen35/adapter.cpp:898) — token names.
- `tool_form` (src/models/qwen35/adapter.cpp:899) — tool form.
- `max_slots` (src/models/qwen35/adapter.cpp:902) — max slots.
- `quality_window` (src/models/qwen35/adapter.cpp:903) — quality window.
- `pooled_slots` (src/models/qwen35/adapter.cpp:906) — pooled slots.
- `reads_beside` (src/models/qwen35/adapter.cpp:912) — reads beside.
- `gpu_modes` (src/models/qwen35/adapter.cpp:913) — gpu modes.
- `parse_flag` (src/models/qwen35/adapter.cpp:915) — parse flag.
- `planned_spec` (src/models/qwen35/adapter.cpp:929) — planned spec.
- `finish_flags` (src/models/qwen35/adapter.cpp:934) — finish flags.
- `default_spec` (src/models/qwen35/adapter.cpp:973) — default spec.
- `has_drafter` (src/models/qwen35/adapter.cpp:974) — has drafter.
- `make_adapter` (src/models/qwen35/adapter.cpp:986) — make adapter.
- `make_moe_adapter` (src/models/qwen35/adapter.cpp:987) — make moe adapter.
- `make_adapter` (src/models/qwen35/adapter.cpp:994) — make adapter.

### src/models/qwen35/meta.hpp (7)

- `linear_type_error` (src/models/qwen35/meta.hpp:18) — declaration/inline helper: linear type error.
- `is_moe` (src/models/qwen35/meta.hpp:33) — declaration/inline helper: is moe.
- `key` (src/models/qwen35/meta.hpp:37) — declaration/inline helper: key.
- `key_u` (src/models/qwen35/meta.hpp:40) — declaration/inline helper: key u.
- `validate_meta` (src/models/qwen35/meta.hpp:45) — declaration/inline helper: validate meta.
- `describe_meta` (src/models/qwen35/meta.hpp:65) — declaration/inline helper: describe meta.
- `geometry` (src/models/qwen35/meta.hpp:76) — declaration/inline helper: geometry.

## qwen3_moe (48)


### src/models/qwen3_moe/adapter.cpp (36)

- `weight_bytes` (src/models/qwen3_moe/adapter.cpp:35) — weight bytes.
- `on_card` (src/models/qwen3_moe/adapter.cpp:37) — on card.
- `run_options` (src/models/qwen3_moe/adapter.cpp:45) — run options.
- `desc` (src/models/qwen3_moe/adapter.cpp:79) — desc.
- `plan` (src/models/qwen3_moe/adapter.cpp:81) — plan.
- `attach` (src/models/qwen3_moe/adapter.cpp:91) — attach.
- `plan_load` (src/models/qwen3_moe/adapter.cpp:110) — plan load.
- `plan_experts` (src/models/qwen3_moe/adapter.cpp:217) — plan experts.
- `layer` (src/models/qwen3_moe/adapter.cpp:245) — layer.
- `need` (src/models/qwen3_moe/adapter.cpp:278) — need.
- `reserve_block` (src/models/qwen3_moe/adapter.cpp:292) — reserve block.
- `take` (src/models/qwen3_moe/adapter.cpp:310) — take.
- `upload` (src/models/qwen3_moe/adapter.cpp:324) — upload.
- `floats` (src/models/qwen3_moe/adapter.cpp:337) — floats.
- `floats_opt` (src/models/qwen3_moe/adapter.cpp:342) — floats opt.
- `bf16_concat` (src/models/qwen3_moe/adapter.cpp:347) — bf16 concat.
- `linear` (src/models/qwen3_moe/adapter.cpp:364) — linear.
- `Adapter` (src/models/qwen3_moe/adapter.cpp:417) — Adapter.
- `arch` (src/models/qwen3_moe/adapter.cpp:419) — arch.
- `validate` (src/models/qwen3_moe/adapter.cpp:420) — validate.
- `describe` (src/models/qwen3_moe/adapter.cpp:421) — describe.
- `make_model` (src/models/qwen3_moe/adapter.cpp:423) — make model.
- `tokenizer_spec` (src/models/qwen3_moe/adapter.cpp:425) — tokenizer spec.
- `pretokenizer` (src/models/qwen3_moe/adapter.cpp:426) — pretokenizer.
- `pretokenizers` (src/models/qwen3_moe/adapter.cpp:427) — pretokenizers.
- `token_names` (src/models/qwen3_moe/adapter.cpp:439) — token names.
- `tool_form` (src/models/qwen3_moe/adapter.cpp:440) — tool form.
- `max_slots` (src/models/qwen3_moe/adapter.cpp:441) — max slots.
- `quality_window` (src/models/qwen3_moe/adapter.cpp:442) — quality window.
- `pooled_slots` (src/models/qwen3_moe/adapter.cpp:443) — pooled slots.
- `reads_beside` (src/models/qwen3_moe/adapter.cpp:444) — reads beside.
- `gpu_modes` (src/models/qwen3_moe/adapter.cpp:445) — gpu modes.
- `parse_flag` (src/models/qwen3_moe/adapter.cpp:447) — parse flag.
- `planned_spec` (src/models/qwen3_moe/adapter.cpp:456) — planned spec.
- `finish_flags` (src/models/qwen3_moe/adapter.cpp:458) — finish flags.
- `make_adapter` (src/models/qwen3_moe/adapter.cpp:483) — make adapter.

### src/models/qwen3_moe/meta.hpp (12)

- `is_supported_arch` (src/models/qwen3_moe/meta.hpp:17) — declaration/inline helper: is supported arch.
- `arch_prefix` (src/models/qwen3_moe/meta.hpp:21) — declaration/inline helper: arch prefix.
- `key` (src/models/qwen3_moe/meta.hpp:27) — declaration/inline helper: key.
- `key_u` (src/models/qwen3_moe/meta.hpp:35) — declaration/inline helper: key u.
- `key_b` (src/models/qwen3_moe/meta.hpp:40) — declaration/inline helper: key b.
- `key_s` (src/models/qwen3_moe/meta.hpp:46) — declaration/inline helper: key s.
- `expert_ff_len` (src/models/qwen3_moe/meta.hpp:51) — declaration/inline helper: expert ff len.
- `linear_type_error` (src/models/qwen3_moe/meta.hpp:56) — declaration/inline helper: linear type error.
- `validate_meta` (src/models/qwen3_moe/meta.hpp:70) — declaration/inline helper: validate meta.
- `describe_meta` (src/models/qwen3_moe/meta.hpp:92) — declaration/inline helper: describe meta.
- `geometry` (src/models/qwen3_moe/meta.hpp:107) — declaration/inline helper: geometry.
- `layout_summary` (src/models/qwen3_moe/meta.hpp:161) — declaration/inline helper: layout summary.

## llama_qwen3 (46)


### src/models/llama_qwen3/adapter.cpp (34)

- `weight_bytes` (src/models/llama_qwen3/adapter.cpp:33) — weight bytes.
- `on_card` (src/models/llama_qwen3/adapter.cpp:35) — on card.
- `run_options` (src/models/llama_qwen3/adapter.cpp:43) — run options.
- `desc` (src/models/llama_qwen3/adapter.cpp:76) — desc.
- `plan` (src/models/llama_qwen3/adapter.cpp:78) — plan.
- `attach` (src/models/llama_qwen3/adapter.cpp:88) — attach.
- `plan_load` (src/models/llama_qwen3/adapter.cpp:107) — plan load.
- `layer` (src/models/llama_qwen3/adapter.cpp:209) — layer.
- `need` (src/models/llama_qwen3/adapter.cpp:245) — need.
- `reserve_block` (src/models/llama_qwen3/adapter.cpp:259) — reserve block.
- `take` (src/models/llama_qwen3/adapter.cpp:277) — take.
- `upload` (src/models/llama_qwen3/adapter.cpp:291) — upload.
- `floats` (src/models/llama_qwen3/adapter.cpp:304) — floats.
- `floats_opt` (src/models/llama_qwen3/adapter.cpp:309) — floats opt.
- `linear` (src/models/llama_qwen3/adapter.cpp:314) — linear.
- `Adapter` (src/models/llama_qwen3/adapter.cpp:366) — Adapter.
- `arch` (src/models/llama_qwen3/adapter.cpp:368) — arch.
- `validate` (src/models/llama_qwen3/adapter.cpp:369) — validate.
- `describe` (src/models/llama_qwen3/adapter.cpp:370) — describe.
- `make_model` (src/models/llama_qwen3/adapter.cpp:372) — make model.
- `tokenizer_spec` (src/models/llama_qwen3/adapter.cpp:374) — tokenizer spec.
- `pretokenizer` (src/models/llama_qwen3/adapter.cpp:375) — pretokenizer.
- `pretokenizers` (src/models/llama_qwen3/adapter.cpp:376) — pretokenizers.
- `token_names` (src/models/llama_qwen3/adapter.cpp:387) — token names.
- `tool_form` (src/models/llama_qwen3/adapter.cpp:388) — tool form.
- `max_slots` (src/models/llama_qwen3/adapter.cpp:389) — max slots.
- `quality_window` (src/models/llama_qwen3/adapter.cpp:390) — quality window.
- `pooled_slots` (src/models/llama_qwen3/adapter.cpp:391) — pooled slots.
- `reads_beside` (src/models/llama_qwen3/adapter.cpp:392) — reads beside.
- `gpu_modes` (src/models/llama_qwen3/adapter.cpp:393) — gpu modes.
- `parse_flag` (src/models/llama_qwen3/adapter.cpp:395) — parse flag.
- `planned_spec` (src/models/llama_qwen3/adapter.cpp:404) — planned spec.
- `finish_flags` (src/models/llama_qwen3/adapter.cpp:406) — finish flags.
- `make_adapter` (src/models/llama_qwen3/adapter.cpp:431) — make adapter.

### src/models/llama_qwen3/meta.hpp (12)

- `is_supported_arch` (src/models/llama_qwen3/meta.hpp:20) — declaration/inline helper: is supported arch.
- `arch_prefix` (src/models/llama_qwen3/meta.hpp:24) — declaration/inline helper: arch prefix.
- `key` (src/models/llama_qwen3/meta.hpp:30) — declaration/inline helper: key.
- `key_u` (src/models/llama_qwen3/meta.hpp:38) — declaration/inline helper: key u.
- `key_b` (src/models/llama_qwen3/meta.hpp:43) — declaration/inline helper: key b.
- `has_block_configs` (src/models/llama_qwen3/meta.hpp:56) — declaration/inline helper: has block configs.
- `block_configs` (src/models/llama_qwen3/meta.hpp:67) — declaration/inline helper: block configs.
- `linear_type_error` (src/models/llama_qwen3/meta.hpp:115) — declaration/inline helper: linear type error.
- `validate_meta` (src/models/llama_qwen3/meta.hpp:129) — declaration/inline helper: validate meta.
- `describe_meta` (src/models/llama_qwen3/meta.hpp:161) — declaration/inline helper: describe meta.
- `geometry` (src/models/llama_qwen3/meta.hpp:172) — declaration/inline helper: geometry.
- `layout_summary` (src/models/llama_qwen3/meta.hpp:224) — declaration/inline helper: layout summary.

## nemotron_h (44)


### src/models/nemotron_h/kernels/mamba2.cu (14)

- `check` (src/models/nemotron_h/kernels/mamba2.cu:17) — kernel-side helper/launcher: check.
- `siluf` (src/models/nemotron_h/kernels/mamba2.cu:22) — kernel-side helper/launcher: siluf.
- `softplusf` (src/models/nemotron_h/kernels/mamba2.cu:24) — kernel-side helper/launcher: softplusf.
- `warp_sum` (src/models/nemotron_h/kernels/mamba2.cu:26) — kernel-side helper/launcher: warp sum.
- `block_sum` (src/models/nemotron_h/kernels/mamba2.cu:32) — kernel-side helper/launcher: block sum.
- `mamba2_conv_prep_kernel` (src/models/nemotron_h/kernels/mamba2.cu:51) — device kernel: mamba2 conv prep kernel.
- `mamba2_dt_da_kernel` (src/models/nemotron_h/kernels/mamba2.cu:81) — device kernel: mamba2 dt da kernel.
- `mamba2_scan_kernel` (src/models/nemotron_h/kernels/mamba2.cu:97) — device kernel: mamba2 scan kernel.
- `mamba2_gated_group_rmsnorm_kernel` (src/models/nemotron_h/kernels/mamba2.cu:154) — device kernel: mamba2 gated group rmsnorm kernel.
- `relu2_ungated_kernel` (src/models/nemotron_h/kernels/mamba2.cu:183) — device kernel: relu2 ungated kernel.
- `mamba2_conv_prep` (src/models/nemotron_h/kernels/mamba2.cu:194) — kernel-side helper/launcher: mamba2 conv prep.
- `mamba2_scan` (src/models/nemotron_h/kernels/mamba2.cu:213) — kernel-side helper/launcher: mamba2 scan.
- `mamba2_gated_group_rmsnorm` (src/models/nemotron_h/kernels/mamba2.cu:225) — kernel-side helper/launcher: mamba2 gated group rmsnorm.
- `relu2_ungated` (src/models/nemotron_h/kernels/mamba2.cu:238) — kernel-side helper/launcher: relu2 ungated.

### src/models/nemotron_h/meta.hpp (4)

- `key` (src/models/nemotron_h/meta.hpp:13) — declaration/inline helper: key.
- `key_u` (src/models/nemotron_h/meta.hpp:17) — declaration/inline helper: key u.
- `validate_meta` (src/models/nemotron_h/meta.hpp:22) — declaration/inline helper: validate meta.
- `describe_meta` (src/models/nemotron_h/meta.hpp:39) — declaration/inline helper: describe meta.

### src/models/nemotron_h/model.cpp (15)

- `arch` (src/models/nemotron_h/model.cpp:19) — arch.
- `validate` (src/models/nemotron_h/model.cpp:21) — validate.
- `describe` (src/models/nemotron_h/model.cpp:22) — describe.
- `make_model` (src/models/nemotron_h/model.cpp:23) — make model.
- `tokenizer_spec` (src/models/nemotron_h/model.cpp:24) — tokenizer spec.
- `reply_form` (src/models/nemotron_h/model.cpp:26) — reply form.
- `tool_form` (src/models/nemotron_h/model.cpp:33) — tool form.
- `max_slots` (src/models/nemotron_h/model.cpp:48) — max slots.
- `gpu_modes` (src/models/nemotron_h/model.cpp:49) — gpu modes.
- `pretokenizer` (src/models/nemotron_h/model.cpp:50) — pretokenizer.
- `kv_formats` (src/models/nemotron_h/model.cpp:52) — kv formats.
- `token_names` (src/models/nemotron_h/model.cpp:54) — token names.
- `plan` (src/models/nemotron_h/model.cpp:62) — plan.
- `attach` (src/models/nemotron_h/model.cpp:82) — attach.
- `make_adapter` (src/models/nemotron_h/model.cpp:87) — make adapter.

### src/models/nemotron_h/model.hpp (4)

- `desc` (src/models/nemotron_h/model.hpp:22) — declaration/inline helper: desc.
- `context` (src/models/nemotron_h/model.hpp:23) — declaration/inline helper: context.
- `pack` (src/models/nemotron_h/model.hpp:25) — declaration/inline helper: pack.
- `geo` (src/models/nemotron_h/model.hpp:26) — declaration/inline helper: geo.

### src/models/nemotron_h/pack.cpp (2)

- `parse_pattern` (src/models/nemotron_h/pack.cpp:14) — parse pattern.
- `open_pack` (src/models/nemotron_h/pack.cpp:50) — open pack.

### src/models/nemotron_h/pack.hpp (5)

- `mamba_layers` (src/models/nemotron_h/pack.hpp:60) — declaration/inline helper: mamba layers.
- `attn_layers` (src/models/nemotron_h/pack.hpp:65) — declaration/inline helper: attn layers.
- `mlp_layers` (src/models/nemotron_h/pack.hpp:70) — declaration/inline helper: mlp layers.
- `moe_layers` (src/models/nemotron_h/pack.hpp:75) — declaration/inline helper: moe layers.
- `find` (src/models/nemotron_h/pack.hpp:100) — declaration/inline helper: find.

## shared (3)

- `default_vram_reserve_mib` (include/basalt/models/vram_reserve.hpp:21) — default VRAM reserve by card count.
- `register_builtin_models` (src/models/builtin.cpp:15) — registers built-in model adapters (idempotent).
- `register_model_table` (src/models/registry_table.cpp:49) — registers the hardcoded model shape table.

## Findings — gemma4

- **High / bounds (pack)**: `src/models/gemma4/pack.cpp:128` `r.offset = sec->offset + t.get("offset")->u64();` — no null check on `offset`, no `offset+bytes` vs section/file bound; tensor `bytes` from `(uint64_t) t.get("bytes")->num()` (double, negative/huge wraps). Impact: malformed pack crashes loader or queues out-of-file reads. Fix: require offset/bytes, checked add vs section size. Unverified test: pack with missing offset / offset past section end must error, not crash.
- **High / geometry validation**: `pack.cpp:86-105` geometry cast from JSON doubles unchecked (`(int) num(...)`); validation at `:125` only checks layers/swa/vocab/`n_embd%128`/window/softcap/embed_scale — negative `n_embd` divisible by 128, negative `n_ff`, `n_head`, `partial_rotary` outside [0,1], NaN eps/rope bases, negative `n_used`/`n_ff_exp` (moe check `:140` only upper bounds) pass. `Geometry::shape` (`pack.hpp:81`) indexes `swa[l]` unchecked and `rot` can exceed hd/2 via partial_rotary>1 (kernel check_shape catches some, prompt/session sizing does not). Fix: range/finite checks for every field + relationships (n_used<=n_expert, rot<=hd/2). Unverified test: fuzz geometry fields one at a time.
  - Status 2027-01-02 (phase 5 group 4): closed. Every geometry field through a checked cast (number, finite, integral, in range); eps/rope/partial-rotary relationships, image token inside vocab, stated expert_count >= 1, window/drafter caps; gemma4_malformed_pack_test geometry cases beside the legitimate pack.
- **Medium / expert layout bounds**: `pack.cpp:183-196` expert `off`/`by` never checked against experts section; trailing junk on a line accepted; types cast from long long. Blob size is checked later in model.cpp:356 but offset is not. Fix: `off+by<=experts_range.bytes`, full-line parse. Unverified test: layout offset past section.
- **Medium / matrix shape**: `model.cpp:217` `mat()` checks `shape[0]==K` and bytes but not `shape[1]==rows`; `small()` ignores shape entirely; embedding check `:277` ignores shape. A transposed/wrong-rows tensor with same bytes loads and is read with wrong rows. Fix: check both dims. Unverified test: swap shape dims, same bytes.
- **Medium / plan re-entry & context**: `plan()` overwrites `fd_`, `embd_host_`, `tier_rows_`, appends to `dev_`/`desc_.expert_*_type` without cleanup (leak/double state on retry); `cudaGetDevice(&device_)` unchecked (`:252`); rotary tables sized by `want` before `want` is validated (`:301-313` vs `:426`), and `context_length==0` allows unbounded `want`; `per` at `:451` is 0 when all layers are window layers → division by zero at `:455` on the OOM message path. Fix: validate want first, guard per==0, make plan idempotent or reject re-entry. Unverified test: all-SWA geometry + oversized context; plan twice.
- **Medium / attach partial state**: `attach()` returns error after pushing some sessions (`model.cpp:495-509`), leaving partial sessions in the caller's vector; clear-stream priority query unchecked, stream leaked on re-attach. Fix: build locally, publish on success. Unverified test: fail session 2 of 3.
- **Medium / session request bounds**: `session.cpp:294` `r.pos + r.n_tokens` overflow/negative pos not rejected (hist resize `min(pos,size)` → huge size_t); same pattern prefill `:390`, embeddings `:460`; `set_history` negative n (`:560`); `draft_end` negative `max_n`/null ids/conf (`:611`); `running_state(save=false)` no pos validation → negative region sizes (`:646-667`); `restore_cells` writes layer-by-layer, partial restore on later mismatch (`:726-743`). Fix: validate pos/n/max_n once at entry; validate all layers before writing. Unverified tests: negative pos, draft_end max_n=-1, corrupt last layer only.
- **Medium / async pageable copies**: bias/mask/history uploads (`session.cpp:1105,1123,1151`), row_logprobs picks/out (`:515-518`), prompt picture rows (`prompt.cpp:245`) use `cudaMemcpyAsync` from pageable host memory with no lifetime guarantee in the API; `set_logit_bias` sets `bias_on_=true` before upload succeeds (`:486-490`) so a failed upload leaves a stale/null bias active. Fix: pinned staging or sync; set flag after success. Unverified test: free/reuse host buffer immediately after call under compute-sanitizer.
- **Medium / experts doorbell bounds**: `experts.cpp:132` layer/rows decoded from ring word unchecked — rows>kRows overflows `quant[kRows]`/jobs, layer OOB indexes blob/on_card; `learn()` uniq buffer `kMoePairs` overflows if `log_rows*k>kMoePairs` (`end_window` rows unchecked) and expert ids >= n_expert reach tier lookup. `moe_ring/moe_merge` kernels index `tab[e]` with no n_expert bound (`glue.cu:200,234`). Fix: clamp/validate at ring decode and log ingestion; pass n_expert to kernels. Unverified test: corrupt ring word / router id = n_expert.
- **Medium / prompt path**: `Carve::take` overflow unchecked (`prompt.cpp:35-39`); negative context cast in layout k16 sizing; `begin()` dereferences `m.experts()` if tier exists but experts not made (`:151`), staging leaked on double-begin, failure after `began_=true` leaves tier shrunk; `stage()` rows>kChunk overflows pinned io (`:227-232`, chunk/picture rows unchecked); `derive_keys(pos0+rows)` can exceed context-sized k16 (`:296`). Fix: bounds in chunk/picture/stage, RAII begin/end. Unverified test: chunk rows=kChunk+1.
- **Medium / kernel launch guards**: glue launches accept width/ld<=0 → huge unsigned grids (`glue.cu:260,268,281`), `ffn_end` dynamic smem unchecked vs device max and `cudaFuncSetAttribute` result ignored (`:289-291`); `embed_kernel` token id unchecked (`:65`) — any out-of-vocab token (incl. image_token from geometry) reads OOB; `attn_chunks` rows<=0/max_keys<0 → grid 0/huge, max_keys below actual pos leaves merge reading unwritten scratch (`attn_mma.cu:2034-2035`); `derive_keys` n truncated to unsigned grid (`attn.cu:239`). Fix: validate in launchers, clamp token ids or validate upstream. Unverified tests: token=-1/vocab, max_keys=0 with pos>0.
- **Low / HIP divergence**: `is_gfx12_device` uses `prop.major >= 12` (future archs take gfx12 path) with unsynchronized static cache and unchecked device queries (`attn_mma.cu:1474-1498`); prompt.cpp:287-292 caches gfx12 in a function-static across devices; gfx12 hd=512 decode falls back to generic `launch<512,1,8>` while hd=256 uses direct kernel — divergent numerics by head width. Fix: exact arch match, per-device cache with mutex. Unverified test: two devices different arch.
- **Low / vision**: `plan_image` patch/k/max_cells<=0 → div-by-zero (`vision.cpp:15-24`); `encoder_input` alpha size unchecked vs w*h (`:53-55`); `encode` rows% n_rows div0 if cells==0 (`vision_encoder.cpp:59`). Fix: validate inputs. Unverified test: max_cells=0, short alpha.
- **Low / adapter flags**: `--spec/--suffix-draft` via atoi unchecked (`adapter.cpp:76-79` in file-local lines; parse_flag), negative batch/spec propagate; finish_flags silently treats unreadable model as no-drafter/no-MoE. Fix: strtol with range. Unverified test: --spec -5 / 999999999999.
- **Low / test code**: parity helpers ignore all CUDA errors (`kernels_parity.cpp:35-46`), so a failed alloc/copy can pass or crash misleadingly; vision_parity reps/cells atoi. Fix: check errors in dev/host. Unverified: run parity with CUDA_VISIBLE_DEVICES empty (main returns 77 only for device count).

## Findings — shared

- **Low / API contract**: `include/basalt/models/vram_reserve.hpp:21` `cards <= 1` treats zero/negative card counts as single-card. Impact: caller bug silently priced as one card. Fix: assert/return error for cards<1. Unverified test: cards=0.
- **Info**: `src/models/builtin.cpp` registration is idempotent via find_adapter check; `registry_table.cpp` hardcoded fingerprints, no runtime issue found.

## Findings — nemotron_h

- **High / advertised-but-unrunnable**: `src/models/nemotron_h/model.cpp` plan() can succeed while attach() always returns NotImplemented ("runtime session forward is not wired yet"). Impact: model loads, reserves VRAM, then cannot serve. Fix: fail plan/validate until wired, or wire forward. Unverified test: plan+attach a valid pack.
- **Medium / geometry validation**: `meta.hpp` validate_meta checks only some keys; no `n_used <= n_expert`, `ssm_inner % ssm_heads`, positive head dims, vocab/context sanity; describe casts uint64 to int64 directly. Fix: relationship/range checks. Unverified test: n_used=n_expert+1.
- **Medium / pack bounds**: `pack.cpp` geometry from JSON doubles unchecked; tensor offset+bytes not vs section/file; experts_layout optional even for MoE (missing → empty experts); expert blob offset/size unchecked; parse_pattern leaves partial blocks on error. Fix: checked casts, bounds, required layout for MoE, clear on error. Unverified test: MoE pack without experts_layout.
- **Medium / kernel overflow**: `kernels/mamba2.cu` overflow in `rows * H_m`, conv_dim, block counts; relu2_ungated casts block count to int; `dt_min > dt_max` silently skips clamp; block_sum assumes 256 threads/32-lane warps; launch check() only immediate errors. Fix: int64 sizing, grid limits, validate dt range. Unverified test: rows near INT_MAX/H_m.

## Findings — llama_qwen3

- **Medium / cross-arch metadata**: `meta.hpp` `key()` falls back to `llama_qwen3.*` keys even for llama/qwen2/qwen3/phi3/mistral archs. Impact: stale/foreign keys silently override geometry. Fix: arch-prefixed keys only, explicit alias list. Unverified test: qwen3 pack with only llama_qwen3.* keys.
- **Medium / geometry overflow**: block_configs unchecked ffn_dim truncation and `lround(ffn_mult * n_embd)` overflow; geometry unchecked head_dim/rope/sliding-window/eps/theta, rope width may exceed head_dim or be odd; layout_summary `q_dim = n_head * head_dim` int overflow; linear_type_error negative cols divisible by 256 pass F8 check. Fix: checked arithmetic + ranges. Unverified test: n_head*head_dim > INT_MAX.
- **Medium / adapter state**: `adapter.cpp` attach() derefs model_ without plan check; partial sessions left in output on later failure; reserve_block overwrites blocks_[dev] (leak), ignores cudaGetDevice error; linear() uses t->shape[0] without rank check; `--kv-resident` via atoll unvalidated. Fix: plan guard, build-then-publish, rank check, strtoll range. Unverified test: attach before plan.
- **Low / copy divergence**: tokenizer/pretokenizer uniformly qwen/qwen35 for llama/mistral/phi archs — verify intent; if unintended, prompts tokenize wrongly for those archs. Unverified test: llama pack tokenization vs reference.

## Findings — qwen3_moe

- **High / shared-expert requirement**: `src/models/qwen3_moe/adapter.cpp:135` rejects `g.n_ff == 0` (no shared expert) though layout treats it optional; router assumes `ffn_gate_inp_shexp.weight` exists. Impact: Qwen3/Mixtral/GPT-OSS packs without shared experts appear unloadable. Fix: optional shared-expert path. Unverified test: pack without shexp tensors.
  - Status 2027-01-02 (phase 5 group 4): closed. Shared expert optional in the dense stack (n_ff == 0 beside routed experts, router E rows, combine gated term absent); qwen3_moe/qwen35moe load shexp-less packs, width/tensor disagreement refused; models_highs_test geometry matrix, moe_ffn_parity combine without shared expert (gpu).
- **Medium / layout divergence**: layout_summary doesn't call geometry()/Geometry::check(); recomputes with unchecked casts, int overflow q_dim/kv_dim — can disagree with validated geometry. Fix: single geometry source. Unverified test: geometry where summary and check disagree.
- **Medium / experts sizing**: plan_experts `layer_bytes_ * n_layers` overflow can match a small experts section; experts_dev_ freed in destructor without OnDevice guard. Fix: checked multiply, device guard. Unverified test: crafted layer_bytes.
- **Medium / inherited**: llama_qwen3 findings repeat (key fallback, attach without plan, partial sessions, shape[0] rank, atoll flags, uniform qwen tokenizer for GPT-OSS/Mixtral). Fix/test as there.

## Findings — qwen35

- **Medium / validation skipped**: `meta.hpp` geometry() does not call validate_meta (unlike llama/qwen3_moe); rope section sums/`3*sec[i]` overflow, negative/huge sections truncate; describe_meta omits MoE fields (reports zero experts). Fix: validate in geometry, checked sums. Unverified test: rope section = INT_MAX.
- **Medium / block_meta**: mask_id not vs vocab; rank unbounded; theta/eps zero/NaN accepted; duplicate target layers not rejected; huge block_count → huge layers alloc. Fix: ranges + dedupe. Unverified test: mask_id=vocab.
- **Medium / plan state**: plan_load drafter window negative if req.max_context negative; stage-layer failure returns without restoring queue_to_ from stage_plan_ to plan_ (retry contamination); duplicate non-main split devices not rejected → blocks_[dev] overwrite/leak; experts_dev_ freed without device guard; attach() derefs model_. Fix: restore on failure, dedupe devices, guards. Unverified test: fail stage layer then retry plan.
- **Medium / split hooks**: split_place indexes cut.first[1]/cut.need[i] unchecked; split_part(card)/peer_room(card)/peer_place/gpu_report(card) index vectors unchecked. Fix: bounds-check card/cut. Unverified test: card = cards.
- **Low / silent spec disable**: finish_flags `--spec` up to 32 gated by tensor-name presence; silent spec disable when drafter absent; has_drafter silently false on file/meta errors. Fix: warn/error distinctly. Unverified test: corrupt drafter file with --spec.

## Findings — glm5next

- **High / null copy**: `src/models/glm5next/forward.cpp:1774` `if (!logit_rows_)` guards copy_row_logits, but logit_rows_ is initialized/reset to 1 while row_rows_ may be null — copy from null before any multi-row run. Fix: guard row_rows_ (and rows count). Unverified test: copy_row_logits on fresh session.
  - Status 2027-01-02 (phase 5 group 4): closed. logit_rows_ is 0 until a window's head lands; copy_row_logits requires row_logits_copyable (multi-row buffer sized for the claimed rows); models_highs_test matrix.
- **High / async pageable lifetime**: `forward.cpp:939` `cudaMemcpyAsync(out, host.data(), ...)` from a local vector destroyed on return (same pattern dsa_cells tail/host, session bias/mask uploads). CUDA does not guarantee pageable copies complete before return. Impact: use-after-free / corrupted embeddings. Fix: pinned staging or synchronize. Unverified test: compute-sanitizer with immediate host reuse.
- **High / pack null deref + bounds**: `pack.cpp:302` `r.offset = sec->offset + t.get("offset")->u64();` no null check; offset+bytes not vs section; expert layout offset/blob unchecked, duplicates overwrite, trailing junk accepted, absent version accepted, negative types cast; pool index off+bytes overflow. Fix: require fields, checked bounds, strict parse. Unverified test: tensor without offset.
- **Medium / meta**: drafter_layers `nextn_predict_layers > block_count` → negative loop start, huge vector; validate bounds few relationships; describe can yield negative layer counts. Fix: clamp/validate. Unverified test: nextn = block_count+1.
- **Medium / model plan**: cudaGetDevice failure → device 0; dense alloc uses pack bytes without shape/type validation; duplicate mtp tensor leaks (alloc then emplace fails); expert-layout check after allocating all dense tensors; negative n_model_layers → huge assign; plan doesn't cap context to model context, silently forces sessions=1; ensure_tier succeeds if pack experts empty even if routed layers need them; pinned alloc failures leak; reserve/context casts overflow. Fix: validate before alloc, checked casts. Unverified test: routed pack with empty experts.
- **Medium / cache**: negative geometry → huge uint64, cache_bytes overflow; cache_buf negative dims → small allocs then kernel OOB; cudaMemset in alloc unchecked; free() doesn't set device; accessors no seq/layer bounds (null+offset); reset() zeroes KDA state/conv but not indexer pending rows — stale pending keys/gates survive a new conversation. Fix: validate dims, clear pending on reset. Unverified test: reset then decode, compare fresh session.
- **Medium / prefill plan**: negative casts, `g.n_head * g.v_dim` int overflow, window_bytes wrap, max_chunk relies on possibly wrapped window_units; test only sane geometries. Fix: int64 + saturation. Unverified test: n_head*v_dim overflow geometry.
- **Medium / forward state**: grow negative tokens → huge size_t, `good &= alloc(...)` keeps allocating after failure and overwrites error; embed token vs geo vocab but embedding rows may be fewer, shape[1] unchecked; run positions cast int32 unchecked, kda_end_/kda_first_pos_ updated before success (failure leaves state claimed, retry corrupts recurrent state); logit_rows silently clamped; footprint omits big-weight slot/drafter/row-logits/pinned/per-head q8 (under-reserve). Fix: validate, commit state on success, complete footprint. Unverified test: fail mid-run then retry same window.
- **Medium / session fallbacks**: stream_ uninitialized if stream creation fails (dtor checks it); window_cap free-memory query failure returns INT_MAX → huge grow; set_logit_bias sets bias_on_ before alloc/upload success, greedy indexes possibly-empty host_bias_; draft_end max_n>0 writes ids[0] unchecked, negative max_n → negative n; decode_window resets caches at pos 0 before forward succeeds; restore_cells layer-by-layer partial restore; cells_bytes negative positions → huge. Fix: safe fallbacks, validate, two-phase restore. Unverified tests: draft_end max_n=-1; corrupt last restore layer.
- **Medium / prompt MoE**: prompt_stage_stride LCM/type-size overflow; group_pairs negative router IDs dropped but routed only rejects >=NE → negative IDs uncomputed; pinned tok/map sized kMaxChunk*K but routed checks T<=cap_ → overflow if cap>kMaxChunk; ring_start copy failure breaks loop but layer still marked present (stale/missing experts); open_ring stride-0 div0, bytes<past underflow; tier/layer indexing unchecked; event syncs/async copies/launches unchecked. Fix: validate ids/cap, mark present only on success. Unverified test: router id -1; cap=kMaxChunk+1.
- **Medium / kernel guards**: silent no-launch fallbacks (head_major width%4 leaves stale output; weighted_sum_block K>8 reads past r.p, n<=0 grid 0; put_words n>kPlanWords stack overflow; cell_expand negative n_top_pool; idx_score smem>48K launch failure unchecked, n_head>128 leaves ww partially uninitialized); idx_select NaN counted valid, +inf valid; kda_step dv>1024 launch fail silent and block threads<dk leaves shared entries uninitialized; kda_front hc not multiple of 32 → shuffle mask includes inactive lanes; mla_sparse grid y/z >65535, merge NaN max. Fix: launcher validation + error propagation. Unverified tests: width%4!=0, K=9, NaN scores.
- **Low / contracts**: kernel headers document contracts (width%4, K<=2048, kpool<=8, hd<=1024, n_head divisible by 8/16, latent 512) launchers only partially enforce. Fix: enforce at launch boundary.

## Findings — ernie55

- **High / embedding bounds**: `src/models/ernie55/model.cpp` embedding_row checks token vs vocab but embedding tensor shape[1] (rows) and bytes never validated at plan (only shape[0], type, rank); token_embd may be missing entirely → embd_ null deref. Impact: OOB host read if pack rows < vocab. Fix: require token_embd, shape[1]>=vocab, bytes match. Unverified test: embedding rows = vocab-1.
  - Status 2027-01-02 (phase 5 group 4): closed. plan requires token_embd via embedding_tensor_ok (BF16 [n_embd][rows >= vocab], bytes covering shape) before mapping; embedding_row refuses null; models_highs_test matrix.
- **High / ring copy errors ignored**: session ring_copy: all cudaMemcpyAsync unchecked and always returns true → ring_ok true with stale/missing experts on copy failure; ring_target_cap clamp lo>hi if n_expert<64; expert_ring_bytes cap negative → huge size_t. Fix: propagate copy errors. Unverified test: force copy failure (bad tier pointer) in a test harness.
- **Medium / pack (better than siblings, still gaps)**: req_int/req_float double→int casts unchecked (truncation, UB out of range, no finite/integer check); bounds-check overflow `rel + tr.bytes > gguf->bytes` (pack.cpp:251), dspark :336, expert blob :281/:356; eps/thetas/yarn/softcaps finite/positive unchecked; idx_top_k unbounded above; non-object tensor entries silently skipped (:242,:327); shape vs bytes/type not cross-checked; duplicate names keep first; expert layout duplicate layers overwrite (:285), trailing junk accepted; dspark noise_token_id not vs vocab, block_size/window/n_stages unbounded, duplicate target_layers accepted. Fix: checked casts/adds, strict entries. Unverified tests: rel near UINT64_MAX; noise_token_id=vocab.
- **Medium / context policy**: bytes_per_position divides by (uint64_t)hca_ratio — ratio 0 div0, negative → huge; startup_kv_bytes negative asked cast huge; split_ceiling NaN/inf spare → UB double→int64; plan_context skips VRAM check when free_vram==0 (model.cpp gpu_mem_info unchecked at :505,:516 → free_b=0 → context accepted unpriced). Fix: validate ratio/asked, treat mem-info failure as refusal. Unverified test: hca_ratio=0.
- **Medium / adapter flags**: atoi flags, --diag-rows unclamped, --draft-experts comment 0..128 but >128 not clamped; finish_flags silently treats unreadable model as no-drafter; top_k from (int)used->num() unchecked. Fix: strtol+range, distinct errors. Unverified test: --draft-experts 100000.
- **Medium / model plan**: tensor_layer int overflow on huge layer numbers in names (model.cpp:65); plan allocates every pack tensor regardless of shape/type; re-entry leaks dev_/fd_/embd_map; partial sessions left on make_session failure; only sessions.front()->prepare() called (:546); split_spec derefs req_ unconditionally (:207), split_place indexes cut.first[1] unchecked, gpu_report card upper bound unchecked; expert_stride lcm with unchecked types. Fix: validate first, idempotent plan. Unverified test: tensor name blk.9999999999.x.
- **Medium / dspark**: h_grp_* sized maxR*n_used but entries use kDraftTopK=4 → overflow if n_used<4; promote marks slot owner before async copy, copy errors unchecked → stale expert served as cache hit; tensor shapes/types unvalidated except markov_w1/conf_proj (wrong-type reinterpreted); q_dim/gate_dim/feat_dim int overflow; hca_heads/hca_o_groups div0; inject_device pos0 negative/gaps move ctx bookkeeping backward, ring slot negative modulo; draft_begin pos cast int32 unchecked; draft_end pending cleared before validation (error loses draft); device_weight_bytes router counted bytes/2 unconditionally (split undercount). Fix: size by max(n_used,4), validate types, check copies. Unverified test: n_used=2 drafter.
- **Medium / session**: PromptFileReader::start count unchecked vs jobs[16] array; set_card(to) unchecked, d_resample_bias_ not in CardState/CARRY (not rotated, freed on wrong device in split); hand_off T unchecked, cut_slice_bytes 0 → infinite loop; window_limit negative pos → wrong limit; draft_end negative max_n → negative-count copy; decode_window pos0 resets drafter/feat before forward succeeds; set_logit_bias bias_on_ set before alloc/upload (session.cpp:1091); restore_cells partial (validate+write per layer), page_size/head_dim/idx_dim fields not validated; ensure_oa_plan/set_mmq_bounds async copy from local buffers destroyed on return; q8_products mats>8 stack overflow; cublas statuses unchecked; moe_prompt share_peer_take unchecked vs ram.size(); run_moe_experts_decode eid>=n_expert not checked; join_moe busy-spins no timeout; forward_part async embedding copies from pageable h_emb_/h_pos_ reused next chunk without sync; flush_features feat_n_=0 before inject_device → failure loses rows permanently. Fix: bounds, propagate errors, pinned/sync, commit-on-success. Unverified tests: draft_end max_n=-1; eid=n_expert; inject failure.
- **Medium / kernels ops**: rope tables freq_base<=0, factor 0/negative, beta 0 → NaN silently; situ_glu beta=0 → inf/NaN (linear_beta guarded, beta not); route top_k>64 overflow picked[64] non-sort, top_k>n_expert duplicates expert 0, NaN sel divergence sort vs non-sort; launcher smem 2*n_expert floats may exceed 48K → launch fail unchecked; layernorm dim<=0 div0; put_words throws >1024 (uncaught → terminate; same q8x_mmvq bad geometry); wait_word_mark infinite spin no timeout; grid-y >65535 unchecked in several launchers. Fix: validate params, unify NaN policy, check launches. Unverified tests: top_k=65, beta=0, NaN router scores.
- **Medium / kernels hca/mla**: fp8 row assumes head_dim=512 layout (other head_dim corrupts; pack checks, launcher doesn't); q_norm_rope head_dim<64 OOB; slot=pos%win_cap negative pos/win_cap<=0; compress ratio<=0 modulo, den=0 NaN; attention_split combine L=0 → inv=inf NaN out; indexer idx_heads>64 sw[64] overflow in generic kernel, idx_dim>128 k_reg[128] overflow; sel cell >=0 unchecked vs cache size; dsa_mla_attention_preabsorbed fallback launches gqa512 kernel assuming kv_lora=512/qk_rope=64 even when geometry differs — silent wrong-geometry kernel; topk_merge silent return leaves out_idx stale; launch errors unchecked throughout. Fix: launcher geometry gates, no silent fallback. Unverified tests: head_dim=256 fp8, idx_heads=65, empty split.
- **Low / pretok+tests**: is_decimal_digit uses kNumber flag (broader than Nd) vs spec comment; match_words assumes p<end; tests cover sane geometry only, pack_test synthetic pack with only output_norm opens — confirms pack doesn't require runtime tensors. Fix: align digit class, add negative tests.

## Findings — mistral5

- **High / pack bounds**: `src/models/mistral5/pack.cpp:148` `r.offset = sec->offset + t.get("offset")->u64();` offset+bytes not vs gguf section (addition can overflow); duplicate names keep first; shape vs bytes/type unchecked; geometry from JSON doubles cast int unchecked; validation :125-131 negative dims divisible by 256 pass, n_head<=0/idx_heads<0/n_expert<=0/n_used<0 pass, top_k unbounded above, eps/theta/clamp/decay NaN/inf/negative accepted, gdp.conv unchecked (kernels assume taps<=9), vision dims negative/zero, image token ids not vs vocab, empty pattern → zero blocks accepted; reopen tensors not cleared (stale emplace). Fix: checked casts/bounds, clear on reopen. Unverified tests: n_embd=-256; offset past section.
- **Medium / model plan**: tensor type+exact bytes checked (better than siblings) but shape/rank never; cudaGetDevice unchecked (:279); re-plan leaks fd_/dev_, desc expert type vectors append; expert geometry/clamp validation after allocating all dense weights (:378); need+reserve overflow, reserve negative cast; layers==0 → tier gpu_slots()/layers div0 in log (:433); attach tier_ null deref if plan not run/failed, partial sessions left; draft_vocab ids resize can become empty → ids.back() UB (:118) if <16 ids. Fix: validate first, guards. Unverified tests: zero-layer pattern; draft vocab 8 ids.
- **Medium / experts/peer**: doorbell run layer/rows decoded from ring word unchecked vs n_layers/rows_cap → OOB if corrupt; make() doesn't check n_used>=0/n_expert>0; learn() uniq e>=n_expert not checked before tier lookup; tab/choices/merge/ring_peer layer unchecked; peer set(layer,e) e unchecked, post(rows) rows unchecked vs kPeerRows buffers, push() staging overwritten while main-stream copy may still read, graph LRU eviction destroys exec without sync. Fix: validate at decode/API boundary. Unverified test: ring word rows=rows_cap+1.
- **Medium / prompt**: begin rows negative, buffer/work byte sums overflow, Carve take `(bytes+255)&~255` overflow, stage rows>kMaxChunk → io_h_ overflow, issue/experts layer unchecked, plan_rows async pageable copy with comment claiming completion before return (not guaranteed), bf16 throws K>width, gemm_xb int casts, lend rounds termination relies on most_off growth, held_bytes recomputed may differ from allocated. Fix: bounds + checked carve. Unverified test: stage rows=kMaxChunk+1.
- **Medium / vision**: plan_image image_size 0 div0, w/h<=0 → cols/rows<=0; preprocess src.rgb size unchecked vs w*h*3, clamp(...,0,src-1) UB if src=0; encode alpha size unchecked; stage layers negative → host_bytes underflow, chunk div by F (F=0 div0 :407); run impl_ null deref (encode checks, run doesn't); fetch/event/cublasSet unchecked. Fix: validate dims/sizes. Unverified tests: 0x0 image, short alpha.
- **Medium / session**: lay_work aliasing correctness unverified statically (audit risk), top_k div0 :113 if pack check bypassed, score_cap/sel products overflow; decode pos negative, tokens vocab unchecked (batch path checks — divergence), set_history negative n; forward stage rows>kRows io overflow, head>rows negative offset, graph key collisions head/rows>=256, capture failure leaves win_* updated and issue_copies/end_window called — state claimed despite failure; batch_stage tokens/positions longer than 2R/R copy overflow; mtp draft_end max_n negative → negative n, draft_begin anchor vocab unchecked, io_h async pageable reuse without sync; prompt encode_image img ids unchecked vs vocab → host embedding OOB; state ensure negative positions returns true, restore partial, regions appended without clearing. Fix: entry validation, commit-on-success. Unverified tests: token=vocab in decode; draft_end max_n=-1.
- **Medium / kernels ops**: embed token unchecked; relu2 cap 0/negative/NaN → inf/NaN; gdp_conv_commit keep[8] taps>9 overflow and launcher (:844) has no taps check unlike siblings; conv_prep_row cols not multiple of 128 reads/writes OOB, taps>9 wt overflow; scan cur=nxt copies uninitialized on last row; warp_sum_multi MV=1 wrong L; grid-y rows>65535 unchecked (check() throws, late); HIP mbarrier shim: mbar_expect no-op, bulk_copy sequential — correctness depends on shim semantics outside scope, verify. Fix: launcher taps/cols checks. Unverified test: gdp_conv_commit taps=10.
- **Medium / kernels ring/peer/sdsa**: moe_ring tab[e]/has[e] e>=0 no n_expert bound, rows*k int overflow in kernel and launcher check itself; moe_merge same tab bound, peer taken test may take stale rows if sent not advanced; peer_send negative width divisible by 4 passes, k negative passes; wait_flag volatile not atomic acquire/release, HIP wall_clock64()*40 assumes 25MHz (timeout arch-dependent); sdsa kv_store pos negative/huge cache OOB, idx_topk scratch sized by current device SM count while top_chunks uses stream device — multi-GPU mismatch undersizes scratch → OOB; top_k<=0 take huge; attend load_scales key=-1 OOB read (load_raw_part guards, load_scales doesn't); invalid fmt launches only merge over uninitialized parts (garbage silently); merge M=-inf → NaN weights. Fix: bounds, single device source for scratch, fmt default error. Unverified tests: sel key -1; two GPUs different SM counts.
- **Low / vision kernels + tests**: vision.cu launchers unguarded (gx=0 div0, n<=0 div, hd odd truncation, theta<=0); kernel_test helpers ignore CUDA errors, rel_err indexes got without size check, e4m3 NaN codes decode as large finite, time_us reps<=0 div0; bench_mma_peak HIP measures e4m3xe4m3 but prints mxf8f6f4 e4m3xe2m1 label — misleading HIP numbers; frozen hashes skipped on HIP (weaker parity). Fix: check errors, label HIP bench correctly.

## Findings — museglimmer

- **High / pack null deref**: `src/models/museglimmer/pack.cpp:156` `r.offset = sec->offset + t.get("offset")->u64();` — non-STQ tensor missing offset → null deref crash in open_pack (STQ path checks offset at :146, non-STQ doesn't); non-STQ offset+bytes vs section not checked; type_id/bytes via num() without is_number (missing type_id → 0=F32); duplicate names keep first; reopen tensors/has_stq/draft geometry not reset → stale drafter on re-plan. Fix: mirror STQ checks for all tensors, reset on reopen. Unverified test: tensor entry without offset.
- **Medium / geometry holes**: pack validation n_head=0 passes (0%kv=0, group 0), n_embd=0 passes %256, n_ff=0 passes, softcap/eps/q_scale `<=0` checks pass NaN, rope_base unchecked, image_token not vs vocab, context_length negative/zero accepted (unlimited), n_vocab cast truncates; drafter layers/rank/window unbounded above, d.n_ff unchecked, tap layers vs n_layers not checked. Fix: positive/finite/range checks. Unverified tests: n_head=0, rope_base=NaN.
- **Medium / adapter**: --spec via atoi (overflow UB, trailing junk), finish_flags range-checks after; draft_block negative block_size → negative spec default; silent spec disable without drafter. Fix: strtol+range, clamp block>=0. Unverified test: --spec 999999999999.
- **Medium / model plan**: cudaGetDevice unchecked (:333); weights allocated before context range check (:448) — huge want → huge rope tables/allocs before refusal; context_length<=0 any want>=1024 accepted; re-plan leaks fd_/dev_/embd_host_; attach no plan-success guard (floor_shapes_ indexed empty → OOB), partial sessions left, stream priority query unchecked; plan_memory ask.paths.front() without empty check (:572), laid[0] indexed even on plan_kv_floor error (:629), weights count unused tensors and all BF16 x2 (overcount), embedding excluded (undercount if mapped alloc falls back to VRAM). Fix: validate want first, guards. Unverified tests: attach before plan; want=2^40.
- **Medium / drafter**: draft_blocks ds_ deref without null check (:33); anchors vocab unchecked → embed OOB; pending/tree_ready set before check(err) — launch error leaves pending>0 stale ids; draft_end max_n negative → negative n both branches, ids/conf null unchecked; note_commit claimed before async completes; prompt draft_commit tmp sizing rows*kd vs C*E unverified if kd>E/2. Fix: null/vocab/max_n checks, commit on success. Unverified tests: draft_end max_n=-1; session without drafter state.
- **Medium / prompt path**: Carve take alignment overflow, counting mode nullptr scratch init unverified; layout negative geometry casts huge; bytes() undercounts later-split-card prompt path (force_blas buffers not counted) → split reserve short; positions/chunk/picture rows>kChunk io_h_/x_ overflow, tokens vocab unchecked; forward l0/l1 vs n_layers/caches unchecked, paced div by g.n_layers, mixed STQ MLP throws mid-forward after caches written (partial state); park/unpark wrong-device sync risk, unpark m_ null deref. Fix: bounds, count force_blas. Unverified test: chunk rows=kChunk+1 on split later card.
- **Medium / session**: prefill_chunk stop() break then stale_=false (:64) despite partial prompt — divergence from mistral5 (stale cleared only when done==n); pos/n_tokens negative, tokens vocab unchecked; lend_encoder want+spare overflow, cudaMemGetInfo unchecked, abort() on unpark failure; tree_window parent/depth unvalidated (dep>=64 OOB, parent cycle infinite loop), tc.n=n_layers vs kTreeLayers=64 array overflow if n_layers>64; batch_stage rows>kBatchRows cpos_h overflow; batch_take i/head unchecked; draws_.init alloc lambda ignores failure → init succeeds with null bias buffers; running_state load pos negative → region sizes huge, card0 regions appended not cleared; restore_cells partial, extra kv accepted, page_size unchecked; cells_bytes negative positions. Fix: validate entry, keep stale on partial, bound tree/layers. Unverified tests: stop after first chunk then decode at pos>0; n_layers=65 tree.
- **Medium / split**: split_spec_of atoi blk. layer numbers, context negative cast; split_place devices empty/first mismatch unchecked, peer access result ignored; split_fit flags gpus.cards[c] label OOB if cut cards > flags cards, floor_shapes_[0] unchecked; split_blas global shape cache key lacks main device (wrong algorithm across mains), failed shape cached, runs check only workspace not algorithm validity, lt destroyed on wrong device; split_forward launch later-card failure leaves later cards waiting on flags (hang), staged_h async pageable copy, split_prompt event/peer/wait unchecked. Fix: validate cut/devices, key cache by main, unwind on launch failure. Unverified test: two splits different main cards same process.
- **Medium / vision**: read_geometry casts unchecked, eps/theta/video_fps/max_frames unchecked, width=heads*96 overflow, ff negative multiple passes; plan_image w/h/max/cell unchecked; composite_white alpha longer than px OOB; resize dims/px unchecked, precision 0 shift -1; patch_rows b dims unchecked; window_order window 0 div0; sample_frames fps NaN/total negative/temporal 0; encoder carve align overflow, open() lent set before room success (malloc failure leaves lent), geometry() impl_ null deref, stage host_bytes overflow, run pool overflow cell=28*pool, px size unchecked, async pageable order/tab/rgb/out copies, plan_rows pageable comment claim, adapter linear() return ignored; vision kernels launchers unguarded, embed smem W unchecked, attention empty keys NaN, nvfp4 K<64 scale layout. Fix: validate geometry/inputs, pinned staging. Unverified tests: alpha longer than image; pool=INT_MAX/28.
- **Medium / kernels attn/glue**: check_shape n_head=0 passes (attn.cu), n_kv=0 div0 in attn_mma check_shape %; pos negative rotate hi_row negative index, cap 0 modulo; merge L=0 NaN; tree_compact path/cap unchecked; rope_tables base/positions unchecked; attn_chunks max_keys negative grid, invalid kv_type falls back F16 silently; attn_prompt pos0 cast int, shape sms/G unchecked, HIP ring cap%32 throw only window>0; glue embed token OOB, width negative passes %64, softcap cap 0, HIP bf16 gemm nvfp4 partial-K vb zero (wrong results), ld unchecked. Fix: shape/token/pos validation, no silent kv fallback. Unverified tests: token=vocab; kv_type invalid.
- **Medium / STQ kernels**: pair_row(n) index unchecked (rate validated at API, internal callers trust); split128 amax inf → exponent shift overflow, NaN treated not-live; carve scratch overflow/negative dims; validate_mat rows/K >INT_MAX truncate in make_args, ld_y<rows unchecked, scratch pointers null unchecked, inner_u dual 2*T*rows vs max_out unverified; prompt mode global atomic (cross-session race), invalid mode falls through Fp16; mxfp8 ensure_smem dev>=64 mask shift guarded but cudaGetDevice failure returns silently then launch may fail; strip pool sizing align256 overflow. Fix: int range checks, per-session mode or documented global. Unverified tests: rows=2^31, ld_y=rows-1.
- **Low / tests**: split_test/vision_test sane cases only; vision_parity load_frames header length OOB, negative dims, meta get null deref, name path traversal (test tool). Fix: bounds in loader.

## Findings — cross-family patterns

- **Geometry from JSON**: key_u/num() helpers return values without type checks; uint64/double→int casts unchecked (2^32+valid truncates to plausible geometry, negative/huge double→int UB); eps/theta/scale/clamp accept NaN/inf/zero/negative in most families (ernie55/mistral5/museglimmer partial exceptions). Fix once in pack_json helpers: typed, finite, range-checked getters.
- **Tensor table**: total bytes sometimes checked, rank/full shape and offset+bytes vs section/file often not; duplicate names silently keep first/overwrite while reserve math counts every tensor; forward assumes type by name (wrong-type reinterpreted) except mistral5/museglimmer per-tensor type+bytes+shape checks. Fix: shared tensor-table validator.
- **Adapter/session lifecycle**: attach() before successful plan() derefs null model/tier in several families; plan/plan_load not re-entrant (leaks/overwrites on retry); partial sessions left in output vector on later failure; cudaGetDevice failures ignored → device 0; gpu_mem_info unchecked → free_b=0 (safe-refuse in some, skips VRAM check in ernie55/glm5next — distinguish per site). Fix: plan-state guard, build-then-publish, checked device/mem queries.
- **Reserve math**: counts unused/no-op/bias/scale/duplicate tensors; sessions*full, need+reserve+512MiB, (uint64)mib<<20 overflow; negative reserve → huge; on_card atoi(name+4) layer overflow, output* prefix over-reserves. Fix: checked arithmetic, parse layer with strtol bounds.
- **Async pageable copies**: cudaMemcpyAsync from pageable host buffers whose lifetime ends at return recurs (glm5next concrete, ernie55 ensure_oa_plan/set_mmq_bounds, mistral5 plan_rows, museglimmer vision/plan_rows comments claim completion — not guaranteed). Fix: pinned staging or sync, remove comments.
- **Token/draft bounds**: token ids unchecked vs vocab before embedding gather in several decode/prefill/draft paths (batch paths often check — copy divergence); draft_end negative max_n → negative n / negative-count copy in ernie55/glm5next/mistral5/museglimmer; bias flag set before alloc/upload success (glm5next, ernie55 session.cpp:1091, gemma4); partial restore validate+write per layer (glm5next/ernie55/gemma4/museglimmer). Fix: validate at API entry, commit flags/state on success, two-phase restore.
- **Kernel launchers**: launch errors frequently unchecked; cudaGetLastError after launch doesn't catch async faults; some families throw on launch error (exception across C++ callers may terminate if uncaught — verify callers); silent no-launch fallbacks leave stale output (glm5next/gemma4/ernie55/museglimmer fmt fallback). Fix: validate dims, propagate errors, no silent stale-output paths.
- **HIP/CUDA**: 0xffffffffu shuffle masks alone are not a bug (runtime shim promotes to uint64, Wave32 intended); real risks are wave64 assumptions, ballot truncation, block reductions assuming 32-lane warps, arch kernels (cp.async.bulk/mma.sync/DP4A) and __CUDA_ARCH__ guards silently selecting different paths, gfx12 exact-match vs major>=12, wall-clock timeout assumptions, HIP bench labels not matching measured MMA. Fix: exact arch checks, per-device caches, label benches by measured path.

## Coverage

2327/2327 functions read (mistral5 543, museglimmer 543, ernie55 492, gemma4 291, glm5next 251, qwen35 66, qwen3_moe 48, llama_qwen3 46, nemotron_h 44, shared 3), each listed by name above per file. Static review only; no builds or tests run; all tests named are unverified suggestions.

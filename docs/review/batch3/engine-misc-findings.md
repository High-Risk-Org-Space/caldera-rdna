# Engine misc — findings (batch 3b)

Coverage: 946/946 functions reviewed, static only. Severity: High = memory-safety or wrong-output reachable from untrusted input/pack or a plausible caller; Medium = DoS, silent wrong result, or state corruption needing specific conditions; Low = robustness/hardening. "Test" = exact check for items not dynamically verified (none were; no code was built or run).

## High

### F-DIFF-1 — ZImage pack: missing/short tensors silently accepted, later read OOB; div-by-zero before validation
- Category: malicious pack / OOB read. `src/diffusion/zimage.cpp:835`, `:871-881`
- Quoted: `cfg.head_dim = jint("head_dim", cfg.dim / cfg.n_heads);` … `auto load_opt = [&](const std::string& name, std::vector<float>& dst) -> bool { const core::Json* t = tensors->get(name); if (!t || !t->is_object()) return true;`
- Impact: pack with `n_heads=0` crashes in load; pack omitting/shortening any DiT/VAE tensor loads "successfully" and `linear_cpu`/conv read past empty/short weight vectors. No expected-size check exists anywhere in the loader; wrong-size bias/alpha are silently ignored in norm/linear helpers.
- Fix: validate config before deriving head_dim; require every tensor the forward reads, with exact element counts per config; fail load otherwise.
- Test: craft pack JSON with n_heads=0 (expect clean error, not SIGFPE); pack with one tensor removed and one truncated (expect load failure naming the tensor); ASan run of sample() on both.

### F-AUDIO-3 — SNAC GGUF: conv tensor shape not validated against in/out/groups
- Category: malicious pack / OOB read. `src/audio/snac/snac.cpp:533-555`
- Quoted: `if (it->second.ne.size() != 3) { err = "tensor " + prefix + ".weight must be 3D"; return false; } cw.in_ch = in_ch; cw.out_ch = out_ch; cw.kernel = static_cast<int>(it->second.ne[0]);`
- Impact: only rank and in-file bytes are checked. A tensor with huge kernel dim but small total elems (or ne[1]/ne[2] inconsistent with in_ch/out_ch/groups) makes conv1d/conv_transpose1d read weights out of bounds during decode. `snac.rates`/`snac.dilations` values are likewise unvalidated (`cfg_.rates.push_back(static_cast<int>(d));` :440), so zero/negative/huge rates reach decode sizing.
- Fix: check ne[0]*ne[1]*ne[2] == kernel*in_per_group*out_ch (transpose variant accordingly), kernel>0; range-check rates/dilations and decoder_dim multiples.
- Test: GGUF with in_conv weight ne=[100000,1,1] but 8 elems in file; rates=[0], rates=[-1], dilations=[2^40]; expect load rejection, ASan-clean decode attempt.
- Status: closed (phase 5 group 2, 2027-01-02; see docs/review/HIGHS-LEDGER.md and FINDINGS.md 6d).

### F-AUDIO-4 — Qwen3-TTS upsample decode: no weight-size validation
- Category: OOB read. `src/audio/qwen3_tts.cpp` (qwen3_tts_upsample_decode and synthetic init)
- Impact: in/up/res/out weights, biases, alphas and in_ch mismatches are trusted; conv ops read past short vectors. RVQ overload with num_codebooks>16 silently zero-fills extra codebooks (wrong latents, no error); negative config dims become huge size_t allocations before validation.
- Fix: validate every weight vector size against config at entry; reject num_codebooks>16 or handle explicitly.
- Test: call decode with each weight vector truncated by one element under ASan; num_codebooks=17 expecting error.
- Status: closed (phase 5 group 2, 2027-01-02; see docs/review/HIGHS-LEDGER.md and FINDINGS.md 6d).

### F-AUDIO-1 — encode_wav_f32 heap OOB write past ~1G samples
- Category: overflow/OOB write. `include/basalt/audio/wav.hpp:98-110`
- Quoted: `const uint32_t data_bytes = static_cast<uint32_t>(count * sizeof(float)); std::vector<uint8_t> wav(44 + data_bytes);` … `for (size_t i = 0; i < count; ++i) { … detail::put_u32_le(wav.data() + 44 + i * 4, bits); }`
- Impact: count > 2^30 truncates data_bytes, allocation shrinks, loop writes the full count — heap buffer overflow write. Reachable if a caller encodes >1G float samples (long TTS output concatenated).
- Fix: reject count > (UINT32_MAX-44)/4 (and same audit for pcm16 header truncation).
- Test: unit call with count=2^30+1 under ASan (allocation will fail first on small machines — use a counting allocator or check the guard returns error before allocating).
- Status: closed (phase 5 group 2, 2027-01-02; see docs/review/HIGHS-LEDGER.md and FINDINGS.md 6d).

### F-SPEC-1 — Controller::observe / mtp_accept OOB on k or position > K_MAX
- Category: OOB write/read, public API. `src/spec/controller.cpp:57-70`, `include/basalt/spec/controller.hpp:58`
- Quoted: `const int seen = std::min(c.k, accepted + 1); for (int i = 0; i < seen; ++i) { … if (c.source == Source::Mtp) mtp_p_[i] += …` and `double mtp_accept(int position) const { return mtp_p_[position]; }`
- Impact: choose() caps k at K_MAX=8, but observe() is public and trusts Choice.k; k>8 writes past `std::array<double, K_MAX> mtp_p_`. mtp_accept(position) is unchecked entirely.
- Fix: clamp/reject k>K_MAX in observe; bounds-check mtp_accept.
- Test: observe({Mtp, 64}, 64, 0) and mtp_accept(64) under ASan/UBSan.
- Status: closed (phase 5 group 2, 2027-01-02; see docs/review/HIGHS-LEDGER.md and FINDINGS.md 6d).

### F-SPEC-3 — dflash2 block_layers: segment count unchecked vs fixed stack arrays
- Category: OOB write. `include/basalt/spec/dflash2_block.hpp:95-131`
- Quoted: `void block_layers(Ops& ops, int n_layers, const Shape& sh, const Scratch<X>& b, const Seg* segs, int S, …)` … `kernels::GqaWindowSeg gs[kernels::kWindowSegsMax];` … `gs[k].k_cache = g.dk[l];`
- Impact: S > kWindowSegsMax (64) overflows gs[] (and wsegs.row0[]); AQ=n_head*head_dim int overflow; negative r0 cast to size_t; draft_path B<=0 passes negative rows to kernels; context_layers dereferences dk[l]/dv[l] unchecked.
- Fix: reject S>kWindowSegsMax, validate shape products in int64, check segment pointers.
- Test: block_layers with S=65 dummy segments under ASan.
- Status: closed (phase 5 group 2, 2027-01-02; see docs/review/HIGHS-LEDGER.md and FINDINGS.md 6d).

### F-DENSE-3 — batch_attn drops q/k/v biases; std batch path runs GDN layers as attention
- Category: silent wrong output. `src/dense/forward.cpp:1025-1048` vs `:1191-1193`; `:1244-1248`
- Quoted: batch_attn goes `prod_group(…q/k/v…)` then directly `attn_qk_prepare_segs_dev(…)` with no bias adds, while batch_attn_std has `if (L.q_bias) kernels::add_row_bias(…); if (L.k_bias) … if (L.v_bias) …`. launch_batch std path: `batch_attn_std(m, L, m.attn_index[(size_t) il], …)` for every layer, no kind check.
- Impact: batched decode of a biased-attention model silently computes different logits than solo decode (batch vs solo divergence). A hybrid GDN+attention geometry that is std_attn (sliding_window>0 or non-gated) runs GDN layers through the attention path in batch mode.
- Fix: add bias adds to batch_attn; dispatch by L.kind in launch_batch (or reject std_attn+GDN at make_model).
- Test: same prompt solo vs batch=2 on a biased model, compare first-token logits bit-exact; hybrid sliding-window model batch vs solo.

### F-DENSE-4 — layer-split peer segments drop the draft tree
- Category: speculative-decode correctness. `src/dense/forward.cpp:1283`
- Quoted: `ps[(size_t) k] = {segs[k].st->peer.get(), segs[k].T, segs[k].pos};` (tree field defaulted null)
- Impact: on a layer split, later cards run causal attention/GDN for a tree-verify window while the main card runs the tree — accepted-path state/logits diverge from single-card tree verification.
- Fix: carry segs[k].tree into peer segments (and audit stage_batch tree pointers per card).
- Test: tree window on 2-card split vs single card, compare picks and post-settle state.

### F-VIS-1 — HIP current_context fabricates a pointer handed toward FFmpeg NVDEC
- Category: HIP/CUDA divergence. `src/vision/encoder_cuda.cu:52-61`
- Quoted: `return hipGetDevice(&dev) == hipSuccess ? reinterpret_cast<void*>(static_cast<uintptr_t>(dev + 1)) : nullptr;`
- Impact: on HIP this "context" is not a CUDA context; video.cpp's NVDEC path memcpy's the caller context into FFmpeg structs at assumed offsets and caches devices keyed by gpu only, ignoring a later different context. On HIP the decode path will dereference a bogus context or must be unreachable — nothing in the reviewed code proves unreachability.
- Fix: return nullptr on HIP and make the video path fail cleanly / use VAAPI; key NVDEC cache by (gpu, context).
- Test: HIP build, request video decode; expect clean error, not crash. Grep callers of current_context on HIP.

## Medium

### F-AUDIO-2 — WAV decode resample amplification, no duration cap
- `src/audio/mel.cpp:157-168,266-268`. Quoted: `const size_t out_len = static_cast<size_t>(std::max<int64_t>(1, std::llround(static_cast<double>(in.size()) * ratio)));` with ratio=dst/src from the file's declared rate.
- Impact: a WAV declaring sample_rate=1 resampled to 16000 multiplies allocation 16000x; llround overflow is UB for huge inputs; truncated data chunk is silently clamped; float samples not clamped to [-1,1] despite the doc. Untrusted-audio memory DoS.
- Fix: cap output samples/duration in the decoder, sanity-range declared rate, check llround domain.
- Test: 1MB WAV, fmt rate=1, 16-bit mono; measure peak RSS / expect rejection past cap.

### F-DIFF-2 — diffusion kernels silently no-op / stale output on unsupported shapes; wave32 assumption
- `src/diffusion/kernels.cu` (launchers), `src/vision/vision_kernels.cu:576-599` same pattern.
- Quoted (vision): `if (head_dim == 64) attention_k<64, 64><<<…>>>; else attention_k<D, DP><<<…>>>;` and `if (cols == 1024) layernorm_k<1024, false>… else layernorm_k<E, false>…` — any other value silently runs the wrong width.
- Impact: invalid dims, unsupported head_dim (bidir attn only 64/128), grid.y=n_heads>65535, groupnorm channels%groups!=0 (trailing channels unwritten), NaN scores (output unwritten) all produce stale/garbage buffers with success reported. Warp size 32 hardcoded in both files: correct RDNA wave32/CUDA, wrong on CDNA wave64.
- Fix: validate in launchers and return status; assert wave size at build/init.
- Test: launch each with head_dim=96 / cols=512 / NaN scores, poison output buffer first, check error or full overwrite.

### F-DIFF-3 — scheduler/flux clamp lo>hi UB and NaN schedules
- `src/diffusion/flux.cpp:24`, `src/diffusion/scheduler.cpp:59-60`. Quoted: `const float clamped = std::clamp(static_cast<float>(image_seq_len), x1, x2);`
- Impact: base>max seq len makes clamp's precondition lo<=hi false (UB); shift<=0/NaN gives sigma outside [0,1] or non-monotonic; exp(mu) overflow gives inf/inf; set_timesteps mutates num_steps_ before resizing (throw leaves step() indexing sigmas_ OOB).
- Fix: validate config in one place; order clamp bounds; resize-then-commit.
- Test: flux_compute_mu with base>max under UBSan; scheduler shift=0/NaN, inspect sigmas monotonic in [0,1].

### F-SPEC-2 — DraftCtx alignment/vocab edges
- `include/basalt/spec/draft_ctx.hpp:49-55`. Quoted: `while ((int64_t) out.size() % align != 0) out.push_back(out[0]);`
- Impact: align=0 is modulo-by-zero; negative align/min unhandled; init with negative n_vocab becomes huge size_t; padding duplicates then truncation can clear in_ for a token whose duplicate remains in used_, allowing re-queue (duplicate spare rows).
- Fix: validate align>0, min>=0, n_vocab>0; make dedupe account for padding copies.
- Test: take(1,0), init(-1), and the pad-then-truncate sequence checking duplicates.

### F-SPEC-4 — draft_vocab unbounded read, chunk<=0 div-zero, silent empty
- `src/spec/draft_vocab.cpp:89`. Quoted: `const int K = (int) rank.size(), chunks = (K + chunk - 1) / chunk;`
- Impact: whole vocab file read unbounded (plus a second copy as lines) — memory DoS from a large file; chunk<=0 divides by zero; negative n_vocab/min_ids cast huge; mismatch with given=false silently returns empty ids with only a note; error string embeds the offending word unsanitized (log injection).
- Fix: cap file size, validate chunk/n_vocab/min_ids, surface mismatch as error or explicit flag.
- Test: chunk=0; 4GB sparse vocab file RSS; mismatched vocab expecting visible failure.

### F-SPEC-5 — draft_policy accounting poisonable by out-of-range/NaN/inf inputs
- `src/spec/draft_policy.cpp`. Impact: observe accepts accepted outside [0,t-1] skewing lookup counts and MTP EMA arbitrarily; observe_cost round_ms=inf poisons scale/base permanently (NaN skipped but round counter still increments); NaN margin/chance propagate into rates; unmeasured/recent/base/mtp_tokens index by t unchecked if public.
- Fix: clamp accepted, reject non-finite cost/margin, bounds-check t.
- Test: observe_cost(inf) then check later cost estimates finite; observe(accepted=1000,t=2).

### F-SPEC-6 — suffix_drafter capacity/history growth
- `src/spec/suffix_drafter.cpp`. Impact: capacity_tokens*2 overflow / huge table allocation; hist_ grows unbounded past nominal capacity (uint32 positions wrap after 4G tokens); position cast to int in match loop; aux tie can replace a main match that has a continuation with an aux match at buffer end (k=0, lost draft); index_prompt_views marks aux_indexed_n_ before encode callbacks (exception leaves stale index); hash-table-full silently drops indexing (by design, degraded proposals only).
- Fix: cap capacity/history, use 64-bit positions or reset, prefer main match on tie, mark indexed after callbacks succeed.
- Test: capacity=2^62; long-history soak checking memory; tie case proposal length.

### F-NGRAM-1 — ple_reader issue() when not open silently zero-fills and completes
- `src/ngram/ple_reader.cpp`. Impact: setup failure is masked as successful zero rows — downstream computes on zeros with no error. Out-of-range rows likewise silently zero-filled; ready(unknown ticket) returns true.
- Fix: fail issue/collect when not open; ready() false/error for unknown ticket.
- Test: issue before open / after failed open; expect error, not completed ticket.

### F-NGRAM-2 — ticket id wrap collision
- `src/ngram/ple_reader.cpp:144`. Quoted: `uint32_t next_ticket = 1;`
- Impact: after 2^32 issues the id wraps and can collide with a live ticket, overwriting its uses vector that in-flight jobs point into (use-after-free shape). pages/parts counts also truncate to uint32_t; n*row_bytes can overflow vs caller buffer.
- Fix: 64-bit ticket ids or refuse issue while wrapped id is live; checked size math.
- Test: seed next_ticket near wrap in a test build with a live ticket, issue once more.

### F-NGRAM-3 — close/duplicate-completion lifecycle
- `src/ngram/ple_reader.cpp`. Impact: close not thread-safe vs issue/collect/stats; queued jobs dropped without decrementing ticket pending; drain spins forever if file.wait returns negative repeatedly; duplicate/late completions push duplicate free slots so one slot is issued twice; RAM mode copies without lock vs concurrent close/open. Cache init sets*WAYS*rb overflow; sentinel EMPTY=0xFFFFFFFF collides with a real row id; set_keepalive(inf)/set_injected_delay_us(inf) UB casts; stats() returns unsynchronized reference.
- Fix: single lifecycle mutex/state machine, completion generation checks, bounded drain with error latch, checked cache sizing.
- Test: TSan close-vs-issue loop; injected duplicate completion; keepalive=inf under UBSan.

### F-VIS-2 — decode_image max_pixels not rechecked after load
- `src/vision/preprocess.cpp:26-38`. Quoted: `if (!stbi_info_from_memory(data, n, &w, &h, &c) …` then `uint8_t* px = stbi_load_from_memory(data, n, &w, &h, &c, keep ? 4 : 3);` with no second w*h check; `const int n = (int) std::min<size_t>(len, 0x7fffffff);` silently truncates longer inputs.
- Impact: any info/load dimension disagreement bypasses the pixel guard (allocation already happened inside stb, bounded only by stb's per-axis 1<<24 and loader guards). Alpha vector is cleared before load can fail.
- Fix: recheck w/h after load and free+fail; reject len>INT_MAX instead of truncating.
- Test: polyglot/truncated headers where info and load disagree (fuzz corpus); len=2^31 input.

### F-VIS-3 — video decode silent truncation and CPU DoS shape
- `src/vision/video.cpp:297-303`. Quoted: `const int rr = F.av_read_frame(fmt, pkt);` … `F.avcodec_send_packet(ctx, pkt);   // a damaged packet is skipped`
- Impact: send_packet errors incl. EAGAIN ignored (packet dropped, sampled indices shift); any read error treated as EOF (silent truncation); metadata duration/frame-count can lie and actual decode has no wall-clock guard — up to max_source_frames (default 100k) frames at up to 64MP decoded sequentially for a few sampled frames. Converters trust linesize (negative/flipped OOB memcpy), sws_scale return unchecked; sample_indices/fit_video/patchify_video range edges; parse_encv locale-dependent, hex floats, partial option mutation on error.
- Fix: propagate send/read errors distinctly from EOF; wall-clock + decoded-frame budget; validate linesize/planes.
- Test: container claiming 10 frames with 100k actual; damaged-packet file comparing sampled indices; flipped-linesize frame under ASan.

### F-VIS-4 — vision kernel launchers validate nothing
- `src/vision/vision_kernels.cu:576-676`. Quoted: `inline unsigned blocks(size_t total, int per) { return (unsigned) ((total + per - 1) / per); }`
- Impact: n<=0 gives grid 0 (invalid launch, unchecked — callers check, but launchers are the last line); blocks() truncates >2^32; cols!=1024 silently 1152, head_dim!=64 silently 72; bias cols=0 modulo; ow=0; gx*gy overflow in launch_embed_cls; patch norm std=0; pool_pos k=0/gx<k division by zero. Attention NaN scores poison m/l.
- Fix: guard in launchers (return bool), 64-bit grid math with limit checks.
- Test: each launcher with 0/negative/oversized args under compute-sanitizer.

### F-DENSE-1 — Geometry::check incomplete; make_model trusts weights/options
- `src/dense/model.cpp:62-79,814-856`. Quoted: `if (n_embd % 256 || n_ff % 256) return "widths must be whole 256-value blocks";`
- Impact: negative widths divisible by 256 pass; n_vocab, eps, context_length, rope theta, moe_ff sign unchecked; make_model does not check weights.layers size vs n_layers, null weight pointers, head rows vs vocab, drafter presence vs Options.drafter (bd.layers[0] dereferenced in window_bytes/block_scratch when Block selected but absent), sessions/max_context/spec ranges. cudaGetDevice unchecked (dev defaults 0).
- Fix: full geometry+weights validation in make_model with named errors.
- Test: make_model matrix of mutated Geometry/Weights/Options expecting clean errors, ASan.

### F-DENSE-2 — scratch size math wraps; only last arena pointer checked
- `src/dense/model.cpp:148-185,680-725,893-966,737-771`. Quoted: `if (!b.h || !b.x) { err = … "the prompt workspaces do not fit their arena"; }` and `if (!b.bounds || !b.btab || !b.attn_kv) { … }`, moe_scratch returns `ms.n_groups != nullptr` only.
- Impact: window_bytes/chunk_bytes/session_bytes/shared_bytes products are unchecked size_t/uint64; a wrap yields an undersized arena where early take()s return nullptr that the last-pointer checks may not catch (alignment/zero-size takes), and kernels then write through null/stale pointers. Arena::take_bytes at+n and used_+255 can overflow; reserve/adopt cudaFree without sync.
- Fix: checked arithmetic in size helpers (fail make_model on overflow); verify every take().
- Test: geometry with n_embd/n_vocab near overflow thresholds; fault-inject arena size -256 and run one window under compute-sanitizer.

### F-DENSE-5 — block draft_batch skips kv_back; tree compaction drops planes
- `src/dense/session.cpp:452-518` (no kv_back vs solo draft_begin :305 and MTP batch :408); `:705-736` add_plane caps at kMaxPlanes silently.
- Impact: with KV pool, batched block drafting can touch unmapped cells. Tree-path compaction silently skips KV planes past the cap and never compacts far (streamed) or peer (split) KV — stale cells survive into the accepted path. spec_tree h_tv path/tokens values are unchecked before use as indices.
- Fix: kv_back in block draft_batch; fail or loop when planes exceed cap; compact far/peer or reject tree+streaming/split; validate h_tv.
- Test: KV-pool model, draft_batch after trim; tree window with many attn layers + kv streaming, compare vs solo.

### F-DENSE-6 — prompt split assumes kChunk scratch; kv format gaps; stopped read state
- `src/dense/stage.cpp:450-456,540-544`; `src/dense/session.cpp:964-1013`.
- Impact: prompt_split_read/chain_read/split_read use T=kChunk chunks while ensure_chunk may have cut m.chunk smaller on a memory-short card — chunk scratch overflow. cell_regions/cell_bytes handle only fp16/int8, not kv_k8v5/kv_fp4 layouts. A stopped prompt-split read leaves stage GDN state unreturned, so the session's later layers are stale for resume. Tail drafter features read cs.dacc even when no main-card tap wrote it (all targets on stage).
- Fix: use m.chunk as the split chunk size (or refuse split when cut); handle/reject k8v5/fp4; copy state back on stop; zero dacc when no main tap.
- Test: force chunk cut via memory pressure + prompt split; k8v5 + prompt split compare cells; stop mid-read then resume and compare vs uninterrupted.

### F-DENSE-7 — graph capture bakes pointers/positions; entry ranges trusted
- `src/dense/forward.cpp:920-968,1449-1499,1506-1532,1777-1789,1921-1946`.
- Quoted: `cudaGraphExec_t& wg = (tree ? st.tree_wg : st.wg)[st.gdn != st.gdn_first ? 1 : 0][T];` and `cudaGraphExec_t& ge = st.mtp_wg[k];`
- Impact: T>kWindow or k out of range indexes graph arrays OOB; captured graphs bake session buffer pointers, tree pointer, and host pos arguments — replay after buffer/tree/weight-form changes (attach_drafter, pooled remap) uses stale addresses. block_draft_batch allows S up to m.rows (128) while gs[] holds kWindowSegsMax=64. Async launch errors are only read at cuda_ok boundaries, so failures attribute to later calls.
- Fix: range-check T/k/S at entry; drop graphs on any pointer/form change (kv_trim already does for pool); document capture invariants.
- Test: forward_window T=33, mtp_step k=32, block_draft_batch S=65 width=1 under ASan; capture, remap pool, replay.

### F-DENSE-8 — session state reset/restore partiality
- `src/dense/session.cpp:1431-1455,1266-1311,1127-1141`.
- Impact: settle(pos=0) clears GDN but not KV cells, drafter rings (dctx_from=0 only), pend/commit_pending, has_tree/n_draft — a new conversation can read stale cells if positions are reused without overwrite. restore_cells applies layers sequentially and returns failure mid-way leaving a mixed conversation; k.cells not checked vs positions; running_restored trusts rope_delta/tail_cell from head. save_cells clears output then can fail partial.
- Fix: full reset on pos=0 or document overwrite invariant and assert it; validate all layers before applying any.
- Test: conversation A, settle(0), conversation B shorter, compare vs fresh session; restore with last layer corrupt, check state unchanged.

## Low

### F-LOG-1 — log write unchecked, atomicity claim vs two calls
- `include/basalt/log.hpp:29-30`. Quoted: `std::fwrite(s.data(), 1, s.size(), stderr); std::fflush(stderr);`
- Impact: silent log loss on error; write+flush are two calls so large lines can interleave/split despite the header's one-call claim. Fix: check returns (best-effort counter), single writev/fwrite. Test: stderr to /dev/full, concurrent large lines.

### F-LOG-2 — log::parse accepts lookalike tags
- `include/basalt/log.hpp`. Impact: tags like `basaltX:...`/`basalt:...` parse as valid — minor spoofing/robustness in log consumers. Fix: require exact tag boundary. Test: parse table of near-miss tags.

### F-PROTO-1 — protocol why string unsanitized
- `include/basalt/protocol.hpp:53-55`. Quoted: `" tokens) exceeds the context the KV pool has room for (" + why + ")\n";`
- Impact: embedded newline in why spoofs extra protocol lines if why ever carries untrusted/model text (callers currently pass pool figures). Fix: strip CR/LF in why. Test: why="x\nFAKE 1".

### F-VIS-5 — stb_image vendored edges
- `src/vision/stb_image.h` v2.30. PNG CRCs never verified (chunk loop skips CRC at :5259); unknown critical chunk writes a shared static buffer (:5247, comment admits not threadsafe) — concurrent decodes race on the failure string; BMP `s->img_y = abs((int) s->img_y);` (:5546) is UB for INT_MIN height; convert_16_to_8/8_to_16 int img_len relies on loader guards; GIF info reports canvas dims while load returns first frame (dims agree, content is first frame only — callers must not expect animation). Per-axis cap 1<<24 with caller max_pixels is the effective guard.
- Fix: none upstream-local except BMP abs guard; document CRC/first-frame behavior; consider defining STBI_MAX_DIMENSIONS to the product limit.
- Test: BMP height=INT_MIN under UBSan; concurrent unknown-chunk PNGs under TSan.

### F-MISC-1 — silent fallbacks inventory (by design or not, all invisible to callers)
- read_draft_vocab mismatch -> empty ids; suffix hash-full -> dropped indexing; SNAC duplicate keys/tensors last-wins, >4096-element arrays dropped to defaults; mmproj duplicate keys/tensors last-wins, fractional metadata truncated; ZImage wrong-size bias/alpha ignored; diffusion launchers no-op (F-DIFF-2); video damaged packets skipped, read error = EOF (F-VIS-3); mel truncated data clamped; kokoro invalid UTF-8 bytes skipped; qwen3 >16 codebooks zero-filled; ple_reader zero rows (F-NGRAM-1); dense decode_planes null experts table accepted, conv silently skips non-Q8 matrices; stage take_cells null layers accepted.
- Fix: log or count each fallback at least once; error where the fallback changes output semantics.
- Test: one crafted input per fallback asserting a log/counter/error surfaces.

### F-MISC-2 — unchecked CUDA/HIP return codes (pattern)
- Dense/vision/diffusion: cudaFree/cudaStreamDestroy/cudaEventDestroy, cudaStreamWaitEvent/EventRecord, cudaMemcpyAsync (host stack sources in commit_window/draft_chain/launch_window bounds), cudaDeviceGetStreamPriorityRange, cudaGetDevice, kernel launches between cuda_ok boundaries, encoder detach/destructor frees, DeviceBuf cudaFree. Most are benign-if-never-fails, but they erase the error state that later cuda_ok checks rely on, misattributing failures.
- Fix: a checked-call macro at lifecycle boundaries; clear-and-report at API exits.
- Test: fault-injection build (LD_PRELOAD shim failing the Nth CUDA call) over make_model/session/window paths.

### F-MISC-3 — HIP/CUDA divergence summary
- Wave32 assumptions (diffusion/vision kernels, dense GDN/attention kernels out of scope), fabricated HIP context (F-VIS-1), hipblasLt descriptor leak on CB failure in encoder gemm_lt, cublas workspace vs HIP arena workspace in attach, implicit-sync-on-free reliance in diffusion DeviceBuf, cross-device event waits in stage send/read, mapped hand-off flag polling across cards. RDNA wave32 is the stated target; CDNA would break silently.
- Fix: build-time wave-size assert; HIP-specific context/video path; descriptor RAII.
- Test: HIP build on wave64 (or static assert trip), NVDEC request, gemm_lt forced-failure leak check.

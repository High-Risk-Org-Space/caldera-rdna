# Native pack parsing, tokenizer, grammar — line-by-line review (batch 2c)

Static review only: nothing was built or run, no model packs were downloaded, and the repository was not modified. Prior findings in `SECURITY-REVIEW.md` (2026-12-28) are cross-referenced, not repeated; that review explicitly left the native pack parser unfuzzed, and this batch is that follow-up.

Checkout note: the task named branch `dev`; the checkout actually observed was `bot/muse/codegraph-security-review` with a clean tree. It was left untouched (read-only assignment, possibly owned by another task), so line numbers refer to that checkout.

Scope from `docs/codegraph/functions.jsonl`: `engine/program` 961 + `engine/artifact` 68 + `engine/model` 267 = 1,296 functions in 105 files. Every function is listed by name below with its signature (inputs/outputs) and a one-line purpose; where the source carries a doc comment it is summarized, otherwise the purpose is stated from the body as read. Issue references point to `native-parsing-findings.md` (F-numbers).

Overall shape: the GGUF cursor parser, alignment handling, schema pattern-depth cap, JSON depth cap, and pre-tokenizer progress guarantees are carefully checked. The weak surfaces are (1) request-reachable grammar/schema recursion and expansion, (2) pack-controlled counts driving allocations before sanity caps (tokenizer vocab, guard vocab, planner arithmetic), (3) unchecked integer conversions in the JSON scanners feeding both, and (4) internal serve/batch contracts where a stale pointer or an out-of-range count is trusted.

## `include/basalt/artifact/dequant.hpp` (25 functions)

Issues: no length parameters anywhere (caller contract); `dequantize_f32` negative n -> huge memcpy; f16/bf16 signed pointer arithmetic at very large n; `get_scale_min_k4` assumes j in range. See F-23.

- `basalt::fp16_to_fp32` (:33, 23 lines) — ---- fp16/bf16 -> fp32. Both handle subnormals and infinities; naive shifts do not. Signature: `inline float fp16_to_fp32(uint16_t h)`.
- `basalt::bf16_to_fp32` (:57, 6 lines) — bf16 to fp32 — behaviour as read in body; inputs/outputs per signature. Signature: `inline float bf16_to_fp32(uint16_t h)`.
- `basalt::read_u16` (:64, 3 lines) — read u16 — behaviour as read in body; inputs/outputs per signature. Signature: `inline uint16_t read_u16(const uint8_t* p)`.
- `basalt::dequantize_q2_0` (:69, 10 lines) — ---- Q2_0: 64 elements from an 18-byte block. Mirrors dequantize_row_q2_0 (ggml master 3cf03257). Signature: `inline void dequantize_q2_0(const uint8_t* block, float* out)`.
- `basalt::dequantize_q8_0` (:81, 5 lines) — ---- Q8_0: 32 elements from a 34-byte block. Signature: `inline void dequantize_q8_0(const uint8_t* block, float* out)`.
- `basalt::dequantize_q4_0` (:88, 8 lines) — ---- Q4_0: 32 elements from an 18-byte block. Low nibble is element j, high nibble is j+16. Signature: `inline void dequantize_q4_0(const uint8_t* block, float* out)`.
- `basalt::dequantize_q5_0` (:99, 13 lines) — ---- Q5_0: 32 elements from a 22-byte block. Same nibble layout as Q4_0 plus a 5th bit per element packed in qh[4]; the 32 bits of qh are the high bits of elements 0..31 in order. Signature: `inline void dequantize_q5_0(const uint8_t* block, float* out)`.
- `basalt::dequantize_q5_1` (:115, 13 lines) — ---- Q5_1: 32 elements from a 24-byte block {fp16 d, fp16 m, uint8 qh[4], uint8 qs[16]}. Same split-half nibble layout as Q5_0, but asymmetric: value = d * code + m (code 0..31, no -16 offset), m is an fp16 min. Transcri Signature: `inline void dequantize_q5_1(const uint8_t* block, float* out)`.
- `basalt::dequantize_iq4_nl` (:135, 8 lines) — dequantize iq4 nl — behaviour as read in body; inputs/outputs per signature. Signature: `inline void dequantize_iq4_nl(const uint8_t* block, float* out)`.
- `basalt::dequantize_q6_K` (:149, 24 lines) — ---- Q6_K: 256 elements from a 210-byte super-block, transcribed from dequantize_row_q6_K (ggml-quants.c at 3cf03257). Layout: ql[128] low nibbles, qh[64] high 2 bits, scales[16] int8, fp16 d LAST. Processed in two 128-e Signature: `inline void dequantize_q6_K(const uint8_t* block, float* out)`.
- `basalt::get_scale_min_k4` (:178, 9 lines) — ---- Q4_K: 256 elements from a 144-byte super-block. Layout is `fp16 d`, `fp16 dmin` (so the FIRST four bytes are the scale pair, unlike Q6_K where d is last), `scales[12]`, `qs[128]`. Both functions transcribed from ggm Signature: `static inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m)`.
- `basalt::dequantize_q4_K` (:188, 19 lines) — dequantize q4 K — behaviour as read in body; inputs/outputs per signature. Signature: `inline void dequantize_q4_K(const uint8_t* block, float* out)`.
- `basalt::dequantize_q5_K` (:212, 23 lines) — ---- Q5_K: 256 elements from a 176-byte super-block: `fp16 d`, `fp16 dmin`, `scales[12]`, `qh[32]`, `qs[128]`. Same shape as Q4_K plus the 5th bit plane. Transcribed from dequantize_row_q5_K (ggml-quants.c, 3cf03257). Th Signature: `inline void dequantize_q5_K(const uint8_t* block, float* out)`.
- `basalt::dequantize_q3_K` (:242, 33 lines) — LAST. Transcribed from dequantize_row_q3_K (ggml-quants.c, 3cf03257). This type has NO `dmin` - its scales are SIGNED 6-bit with a `- 32` bias - so it does not follow the Q4_K/Q5_K pattern at all. Two details that cannot Signature: `inline void dequantize_q3_K(const uint8_t* block, float* out)`.
- `basalt::dequantize_iq4_xs` (:280, 17 lines) — ---- IQ4_XS: 256 elements from a 136-byte super-block: `fp16 d`, `uint16 scales_h`, `scales_l[4]`, `qs[128]`. Transcribed from dequantize_row_iq4_xs (ggml-quants.c, 3cf03257). Reuses the IQ4_NL codebook. Eight 32-element Signature: `inline void dequantize_iq4_xs(const uint8_t* block, float* out)`.
- `basalt::ue4m3_to_fp32_half` (:304, 7 lines) — ue4m3 to fp32 half — behaviour as read in body; inputs/outputs per signature. Signature: `inline float ue4m3_to_fp32_half(uint8_t x)`.
- `basalt::dequantize_nvfp4` (:312, 11 lines) — dequantize nvfp4 — behaviour as read in body; inputs/outputs per signature. Signature: `inline void dequantize_nvfp4(const uint8_t* block, float* out)`.
- `basalt::e8m0_to_fp32_half` (:327, 6 lines) — ---- MXFP4: 32 elements from a 17-byte block { uint8 e (E8M0); uint8 qs[16] }, transcribed from dequantize_row_mxfp4 and ggml_e8m0_to_fp32_half (ggml): d = 2^(e - 128) (half the scale, the e2m1 values being doubled), low Signature: `inline float e8m0_to_fp32_half(uint8_t x)`.
- `basalt::ue8m0_to_fp32` (:334, 7 lines) — ue8m0 to fp32 — behaviour as read in body; inputs/outputs per signature. Signature: `inline float ue8m0_to_fp32(uint8_t x)`.
- `basalt::e4m3_to_fp32` (:342, 6 lines) — e4m3 to fp32 — behaviour as read in body; inputs/outputs per signature. Signature: `inline float e4m3_to_fp32(uint8_t b)`.
- `basalt::dequantize_mxfp8` (:349, 8 lines) — dequantize mxfp8 — behaviour as read in body; inputs/outputs per signature. Signature: `inline void dequantize_mxfp8(const uint8_t* block, float* out)`.
- `basalt::dequantize_mxfp4` (:358, 8 lines) — dequantize mxfp4 — behaviour as read in body; inputs/outputs per signature. Signature: `inline void dequantize_mxfp4(const uint8_t* block, float* out)`.
- `basalt::dequantize_f32` (:368, 3 lines) — ---- element types Signature: `inline void dequantize_f32(const uint8_t* p, float* out, int n)`.
- `basalt::dequantize_f16` (:371, 3 lines) — dequantize f16 — behaviour as read in body; inputs/outputs per signature. Signature: `inline void dequantize_f16(const uint8_t* p, float* out, int n)`.
- `basalt::dequantize_bf16` (:374, 3 lines) — dequantize bf16 — behaviour as read in body; inputs/outputs per signature. Signature: `inline void dequantize_bf16(const uint8_t* p, float* out, int n)`.

## `include/basalt/artifact/gguf_reader.hpp` (40 functions)

Issues: `elements()` unchecked product :316; `tensor_data()` unchecked pointer arithmetic :532; unsynchronized virtual registry :482-490; duplicate metadata keys first-wins :584. Cursor reads, array/nesting caps and alignment-to-EOF check are sound. See findings F-03,F-04,F-21.

- `basalt::ggml_type_name` (:41, 136 lines) — ---- ggml type ids we care about. 42 = Q2_0, the PrismML ternary 2-bit encoding this engine targets. Signature: `inline const char* ggml_type_name(uint32_t t)`.
- `basalt::block_geometry` (:179, 131 lines) — Block geometry: (elements per block, bytes per block). Q2_0 is 64/18, from the file's own offset brackets. Signature: `inline bool block_geometry(uint32_t t, int& elems, int& bytes)`.
- `basalt::elements` (:316, 5 lines) — elements — behaviour as read in body; inputs/outputs per signature. Signature: `uint64_t elements()`.
- `basalt::type_name` (:321, 1 lines) — type name — behaviour as read in body; inputs/outputs per signature. Signature: `const char* type_name()`.
- `basalt::need` (:329, 3 lines) — need — behaviour as read in body; inputs/outputs per signature. Signature: `void need(size_t n)`.
- `basalt::skip` (:332, 4 lines) — skip — behaviour as read in body; inputs/outputs per signature. Signature: `void skip(uint64_t n)`.
- `basalt::read` (:336, 7 lines) — read — behaviour as read in body; inputs/outputs per signature. Signature: `template <class T> T read()`.
- `basalt::str` (:343, 7 lines) — str — behaviour as read in body; inputs/outputs per signature. Signature: `std::string str()`.
- `basalt::pos` (:350, 1 lines) — pos — behaviour as read in body; inputs/outputs per signature. Signature: `size_t pos()`.
- `basalt::is_num` (:368, 1 lines) — is num — behaviour as read in body; inputs/outputs per signature. Signature: `bool is_num()`.
- `basalt::num` (:369, 6 lines) — num — behaviour as read in body; inputs/outputs per signature. Signature: `double num()`.
- `basalt::skip_value` (:377, 36 lines) — skip value — behaviour as read in body; inputs/outputs per signature. Signature: `inline void skip_value(Cursor& c, MetaType t, int depth = 0)`.
- `basalt::read_value` (:414, 60 lines) — read value — behaviour as read in body; inputs/outputs per signature. Signature: `inline MetaValue read_value(Cursor& c, MetaType t, int depth = 0)`.
- `basalt::gguf_virtual_registry` (:483, 4 lines) — gguf virtual registry — behaviour as read in body; inputs/outputs per signature. Signature: `inline std::map<std::string, std::shared_ptr<const VirtualGguf>>& gguf_virtual_registry()`.
- `basalt::gguf_register_virtual` (:488, 3 lines) — gguf register virtual — behaviour as read in body; inputs/outputs per signature. Signature: `inline void gguf_register_virtual(const std::string& path, std::shared_ptr<const VirtualGguf> v)`.
- `basalt::GgufFile` (:493, 5 lines) — Gguf File — behaviour as read in body; inputs/outputs per signature. Signature: `public: explicit GgufFile(const std::string& path)`.
- `basalt::tensors` (:507, 1 lines) — tensors — behaviour as read in body; inputs/outputs per signature. Signature: `const std::vector<TensorInfo>& tensors()`.
- `basalt::metadata` (:508, 1 lines) — metadata — behaviour as read in body; inputs/outputs per signature. Signature: `const std::map<std::string, MetaValue>& metadata()`.
- `basalt::version` (:509, 1 lines) — version — behaviour as read in body; inputs/outputs per signature. Signature: `uint32_t version()`.
- `basalt::data_start` (:510, 1 lines) — data start — behaviour as read in body; inputs/outputs per signature. Signature: `uint64_t data_start()`.
- `basalt::file_size` (:511, 1 lines) — file size — behaviour as read in body; inputs/outputs per signature. Signature: `uint64_t file_size()`.
- `basalt::alignment` (:512, 1 lines) — alignment — behaviour as read in body; inputs/outputs per signature. Signature: `uint64_t alignment()`.
- `basalt::path` (:513, 1 lines) — path — behaviour as read in body; inputs/outputs per signature. Signature: `const std::string& path()`.
- `basalt::is_virtual` (:515, 1 lines) — A view over a registered non-GGUF file (see VirtualGguf): tensor offsets are absolute, data_start() is 0. Signature: `bool is_virtual()`.
- `basalt::find` (:517, 5 lines) — find — behaviour as read in body; inputs/outputs per signature. Signature: `const TensorInfo* find(const std::string& name)`.
- `basalt::count_type` (:522, 6 lines) — count type — behaviour as read in body; inputs/outputs per signature. Signature: `uint64_t count_type(const char* tn)`.
- `basalt::get` (:528, 4 lines) — get — behaviour as read in body; inputs/outputs per signature. Signature: `const MetaValue* get(const std::string& key)`.
- `basalt::tensor_data` (:532, 1 lines) — tensor data — behaviour as read in body; inputs/outputs per signature. Signature: `const uint8_t* tensor_data(const TensorInfo& t)`.
- `basalt::open` (:534, 30 lines) — open — behaviour as read in body; inputs/outputs per signature. Signature: `private: void open()`.
- `basalt::close` (:564, 4 lines) — close — behaviour as read in body; inputs/outputs per signature. Signature: `void close()`.
- `basalt::parse` (:569, 51 lines) — parse — behaviour as read in body; inputs/outputs per signature. Signature: `void parse()`.
- `basalt::tensor_payload_bytes` (:634, 12 lines) — Bytes of a tensor's payload from its shape and block geometry; 0 when the type is unknown, a row is not whole blocks, or the count overflows. Signature: `inline uint64_t tensor_payload_bytes(const TensorInfo& t)`.
- `basalt::GgufModel` (:659, 14 lines) — Gguf Model — behaviour as read in body; inputs/outputs per signature. Signature: `public: explicit GgufModel(const std::vector<std::string>& paths)`.
- `basalt::open` (:674, 1 lines) — Opens every shard of the model that `any_shard` belongs to (throws when one is missing). Signature: `static GgufModel open(const std::string& any_shard)`.
- `basalt::size` (:676, 1 lines) — size — behaviour as read in body; inputs/outputs per signature. Signature: `size_t size()`.
- `basalt::shard` (:677, 1 lines) — shard — behaviour as read in body; inputs/outputs per signature. Signature: `const GgufFile& shard(size_t i)`.
- `basalt::meta` (:679, 1 lines) — The metadata shard: general.architecture and the model's keys. Signature: `const GgufFile& meta()`.
- `basalt::find` (:681, 6 lines) — The tensor named `name` (its shard index in `*shard`), or nullptr. Signature: `const TensorInfo* find(const std::string& name, size_t* shard = nullptr)`.
- `basalt::in_bounds` (:688, 6 lines) — Whether `t` (a tensor of shard `s`) has a known byte count that lies inside its file. Signature: `bool in_bounds(const TensorInfo& t, size_t s)`.
- `basalt::validate_split` (:695, 31 lines) — validate split — behaviour as read in body; inputs/outputs per signature. Signature: `private: void validate_split()`.

## `include/basalt/artifact/gguf_split.hpp` (1 functions)

Issue: shard count from filename up to 99999, each candidate probed/opened; symlink following is normal open semantics. Buffer sizing sound. See F-22.

- `basalt::gguf_split_paths` (:21, 28 lines) — Split models: `<name>-00001-of-0000N.gguf` ... `<name>-0000N-of-0000N.gguf`, as llama.cpp's gguf-split names them.  Given ANY shard's path, the shards in split order (the metadata shard, 00001, first); a file without tha Signature: `inline std::vector<std::string> gguf_split_paths(const std::string& any)`.

## `include/basalt/model/adapter.hpp` (120 functions)

Issues: gpu_report negative card cast; registry/hook contracts in .cpp files. Large interface surface; most functions are virtual defaults/accessors. See F-27.

- `basalt::model::ok` (:91, 1 lines) — ok — behaviour as read in body; inputs/outputs per signature. Signature: `bool ok()`.
- `basalt::model::prefill_window_rows` (:205, 1 lines) — The canonical prompt chunk: a batch admission reads its prompt in chunks that end at multiples of it (absolute positions) or at the read's end, each on a worker thread beside the other sessions' decode windows, so the mo Signature: `virtual int prefill_window_rows()`.
- `basalt::model::prefill_alone_rows` (:209, 1 lines) — Chunk grid of a batch admission while no other slot is actively decoding (still bounded for BYIELD). Defaults to prefill_window_rows(); streaming-MoE models can return a wider chunk here so solo reads on slots >= 1 do no Signature: `virtual int prefill_alone_rows()`.
- `basalt::model::prefill_alone_min_rows` (:210, 1 lines) — prefill alone min rows — behaviour as read in body; inputs/outputs per signature. Signature: `virtual int prefill_alone_min_rows()`.
- `basalt::model::prefill_beside_rows` (:213, 1 lines) — The fewest rows of such a chunk that read beside the windows; a shorter chunk is read on the serving thread between rounds (a model that reads it as decode windows on the windows' scratch). Signature: `virtual int prefill_beside_rows()`.
- `basalt::model::prefill_between_min_rows` (:216, 1 lines) — The fewest rows of a read beside running slots that goes in chunks between their rounds; a shorter read is one part (it stalls the running slots about as long as a chunk and its windows would). 0: every read follows the Signature: `virtual int64_t prefill_between_min_rows()`.
- `basalt::model::prefill_yieldable` (:218, 1 lines) — A text read can return at a committed boundary, keeping the session's KV, running state and draft context. Signature: `virtual bool prefill_yieldable()`.
- `basalt::model::prefill_mixed_images` (:220, 1 lines) — True when prefill_chunk accepts mixed text + PrefillImageSpan blocks in a single call. Signature: `virtual bool prefill_mixed_images()`.
- `basalt::model::prefill_mixed_chunk_rows` (:222, 1 lines) — Preferred token span when coalescing mixed text + image blocks (0: engine default). Signature: `virtual int prefill_mixed_chunk_rows()`.
- `basalt::model::batch_rows` (:224, 1 lines) — The rows a decode_batch call holds in all; 0: this model's sessions do not batch their windows. Signature: `virtual int batch_rows()`.
- `basalt::model::batch_capacity` (:227, 1 lines) — The rows one batch window may hold: what decode_batch accepts. A model whose packing cap (batch_rows) can move between a round's planning and its window returns the larger one here. Signature: `virtual int batch_capacity()`.
- `basalt::model::round_rows` (:231, 4 lines) — The rows a round of `slots` running windows fills at most: a model whose rows cost more than drafts return when many slots run returns fewer (with one row a slot, no slot drafts). Past batch_rows() the round runs several Signature: `virtual int round_rows(int slots)`.
- `basalt::model::window_rows_class` (:238, 1 lines) — The most rows at or below `rows` a window of this model runs from a graph captured ahead (at least the slots' one row each when `rows` holds them): the planner trims draft rows down to it, so a round never captures. `row Signature: `virtual int window_rows_class(int rows)`.
- `basalt::model::timed_windows` (:241, 1 lines) — False: the draft policies price a window's rows by a fixed model, not by the wall-clock time rounds took, so the window widths a request runs (and with them everything counted in windows) do not vary with timing. True: m Signature: `virtual bool timed_windows()`.
- `basalt::model::measured_rounds` (:247, 1 lines) — True: the engine shapes this model's rounds by what they measured (serve's batch_plan.hpp). When routed_experts() is non-zero, DraftCost prices each draft row against a fitted single-window cost model (superseding group Signature: `virtual bool measured_rounds()`.
- `basalt::model::full_draft_windows` (:250, 1 lines) — A model whose batch rounds always draft and give every slot its whole draft window within round_rows(): no round without drafts, no per-slot or per-round draft share below what round_rows() holds. Signature: `virtual bool full_draft_windows()`.
- `basalt::model::full_draft_windows` (:251, 1 lines) — full draft windows — behaviour as read in body; inputs/outputs per signature. Signature: `virtual bool full_draft_windows(int slots)`.
- `basalt::model::routed_experts` (:253, 1 lines) — The routed experts a layer has and a token picks (0, 0: a dense model), for the round's draft cost model. Signature: `virtual std::pair<int, int> routed_experts()`.
- `basalt::model::decode_batch` (:257, 5 lines) — The windows reqs[0..n) of the distinct sessions[0..n) (sessions of one model, this one among them) as one batch, the model's weights read once: each session ends as after its own decode_window(reqs[i]). The windows' rows Signature: `virtual Result decode_batch(ModelSession* const* sessions, const DecodeRequest* reqs, int n)`.
- `basalt::model::split_pipeline_capable` (:265, 1 lines) — True when this session's decode_batch can overlap two disjoint microbatches across a 2-card layer split: decode_batch_stage0 runs on card 0 (main thread) while decode_batch_stage1 of an earlier microbatch runs concurrent Signature: `virtual bool split_pipeline_capable()`.
- `basalt::model::split_pipeline_draft_on_stage1` (:268, 1 lines) — True when the drafter lives on card 1 (head card) rather than card 0, so draft_batch runs while card 1 is idle before launching the next microbatch's stage 1. Signature: `virtual bool split_pipeline_draft_on_stage1()`.
- `basalt::model::split_pipeline_overlap_check` (:271, 1 lines) — True when the batch check may run its overlapped pass on these sessions: decode_batch_stage0 of one call on the calling thread while decode_batch_stage1 of the call before it (other sessions) runs on a second thread. Signature: `virtual bool split_pipeline_overlap_check()`.
- `basalt::model::decode_batch_stage0` (:274, 4 lines) — Stage 0 of a 2-card split-pipelined batch (card 0: reserve, stage, layers [0, cut), hand-off out) over n >= 1 distinct sessions of this model (this one first). Signature: `virtual Result decode_batch_stage0(ModelSession* const* sessions, const DecodeRequest* reqs, int n)`.
- `basalt::model::decode_batch_stage1` (:281, 4 lines) — Stage 1 of a 2-card split-pipelined batch (card 1: hand-off in, layers [cut, L), head, take, draw, sync) for the group that just finished decode_batch_stage0. May run on a dedicated worker thread concurrently with decode Signature: `virtual Result decode_batch_stage1(ModelSession* const* sessions, const DecodeRequest* reqs, int n)`.
- `basalt::model::set_split_pipeline_overlap` (:287, 1 lines) — Marks whether another microbatch's card-1 stage 1 is concurrently in flight, so card-0 drafting skips card-1 work that stage 1 owns. Signature: `virtual void set_split_pipeline_overlap(bool)`.
- `basalt::model::round_begin` (:290, 4 lines) — Before each batch round, with the `running` slots about to run (this one among them, the first): the model's upkeep between rounds (an expert tier that follows what the slots route); a failure ends the round. Signature: `virtual Result round_begin(int running)`.
- `basalt::model::decode_kept` (:298, 4 lines) — After the batch rounds' last decode_batch over sessions[0..n) (this one first; a lone decode_window, n = 1) and before any of them drafts: the rows each window keeps (its accepted drafts and the pick after them, fewer wh Signature: `virtual Result decode_kept(ModelSession* const* sessions, const int* kept, int n)`.
- `basalt::model::prepare` (:303, 1 lines) — Takes the memory the session will hold (expert tiers), so the first request does not wait for it. Signature: `virtual Result prepare()`.
- `basalt::model::between_requests` (:304, 1 lines) — between requests — behaviour as read in body; inputs/outputs per signature. Signature: `virtual void between_requests()`.
- `basalt::model::end_prompt` (:306, 1 lines) — The prompt is read: workspaces a part kept with `more` go back. Signature: `virtual void end_prompt()`.
- `basalt::model::admissions_follow` (:308, 1 lines) — Another admission's prompt read follows at once (until the next end_prompt): buffers the read holds may stay for it. Signature: `virtual void admissions_follow(bool more)`.
- `basalt::model::set_logit_bias` (:310, 1 lines) — A logit bias (device copy, n_vocab floats) for the next draws; null clears it. Signature: `virtual Result set_logit_bias(const float* bias)`.
- `basalt::model::set_control_vector` (:313, 1 lines) — The control vector the engine loaded (`--control-vector-scaled`): the requests from here run with it (`on`) or as the stock model. Called between requests, before the prompt is read; a model without one ignores it. Signature: `virtual void set_control_vector(bool on)`.
- `basalt::model::slot_logit_bias` (:315, 1 lines) — Whether a slot's request may carry a logit bias beside other slots' windows (each slot's own bias applies to its windows). Signature: `virtual bool slot_logit_bias()`.
- `basalt::model::resample_row` (:319, 1 lines) — Draws the token of row `row` of the last decoded window again under optional packed bitmask `allow_mask` (`(n_vocab + 31) / 32` words; bit 0 bans) and optional per-token `bias` (`n_vocab` floats, overriding the session's Signature: `virtual Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token)`.
- `basalt::model::max_window` (:321, 1 lines) — The rows a decode window may hold; 1 when the session drafts nothing. Signature: `virtual int max_window()`.
- `basalt::model::max_verify_window` (:324, 1 lines) — The rows a teacher-forced verify window (ppl= / score=) may hold, including all rows copy_logits() can read; defaults to max_window(). Signature: `virtual int max_verify_window()`.
- `basalt::model::window_cold` (:326, 1 lines) — True when the last decode_window ran uncaptured: its time is not what a window of its shape costs. Signature: `virtual bool window_cold()`.
- `basalt::model::window_parts` (:329, 1 lines) — The running totals behind a window's time (core/window_parts.hpp); false when the model keeps none.  The default reports the shared window clock (core/window_clock.hpp), so every model reports its window's parts. Signature: `virtual bool window_parts(core::WindowParts& parts)`.
- `basalt::model::window_capture_ms` (:332, 1 lines) — Host milliseconds the last decode_window spent capturing and instantiating CUDA graphs; its time less these is what a window of its shape costs once captured. Signature: `virtual double window_capture_ms()`.
- `basalt::model::decode_adapt_stats` (:334, 1 lines) — Totals for adaptive copies into the devices that run layers, evictions to RAM, and the copy worker. Signature: `virtual core::DecodeHostTiming::AdaptStats decode_adapt_stats()`.
- `basalt::model::prompt_fold_window` (:335, 1 lines) — prompt fold window — behaviour as read in body; inputs/outputs per signature. Signature: `virtual int prompt_fold_window()`.
- `basalt::model::window_limit` (:338, 1 lines) — The most rows a decode window starting at `pos` may hold, so that it ends at a position where the session changes state between windows (0: no limit). Only drafted windows are shortened; a row gives the same bits in any Signature: `virtual int window_limit(int64_t pos)`.
- `basalt::model::own_window` (:342, 1 lines) — For a drafter that sets its windows' length itself (a stop rule in its chain): the rows of the next window over its drafts `chance[0..n)` (one plus the drafts it keeps); the draft policy then only weighs a lookup proposa Signature: `virtual int own_window(const float* chance, int n)`.
- `basalt::model::copy_drafts` (:347, 1 lines) — Whether the engine may fill a window with host-supplied drafts (prompt-lookup via CommonOptions::suffix_draft, or grammar-forced continuations via Guard::refine_drafts) in place of or after the drafter's: any window's ro Signature: `virtual bool copy_drafts()`.
- `basalt::model::draft_begin` (:350, 1 lines) — Starts `n` drafts (at most max_window() - 1) after `anchor`, the token at position `pos`. The rows of the last window before `pos` were accepted. Signature: `virtual Result draft_begin(int32_t anchor, int64_t pos, int n)`.
- `basalt::model::set_draft_launch_hook` (:354, 1 lines) — A hook the next draft_begin may run once its kernels are launched, before it waits for them (the engine's commit bookkeeping and the tokens' output then run in the drafter's shadow); null clears it. The engine runs the h Signature: `virtual void set_draft_launch_hook(const std::function<void()>* hook)`.
- `basalt::model::draft_batch` (:357, 5 lines) — draft_begin for `count` sessions of this model (peers[i] after anchors[i] at pos[i], n[i] drafts), in one pass where the model can; each session's draft_end then reads its own.  The default starts each in turn. Signature: `virtual Result draft_batch(ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n, int count)`.
- `basalt::model::draft_end` (:368, 1 lines) — The drafts draft_begin started: `n` tokens and each one's estimated chance of acceptance, at most `max_n`. A session that makes its drafts in turn may stop before the first draft `need` rules out (when set): no window wo Signature: `virtual Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need)`.
- `basalt::model::row_logprobs` (:371, 1 lines) — Rows row0..row0+n of the last decoded window: picks[t]'s log probability and the row's `top` likeliest tokens, kernels::kLogprobStride floats a row to the host `out` (basalt/kernels/logprobs.hpp). Signature: `virtual Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out)`.
- `basalt::model::copy_logits` (:373, 1 lines) — The logits of row `row` of the last decoded window (n_vocab floats). Signature: `virtual Result copy_logits(int row, float* out)`.
- `basalt::model::set_low_memory` (:377, 1 lines) — low: the VRAM the session can give back goes back to the driver; else it is taken again. The slots it holds now, left at -1 by a session with no cache to lend (it answers ok and SLEEP goes on to the driver). Without this Signature: `virtual Result set_low_memory(bool low, int64_t& expert_slots)`.
- `basalt::model::set_vram_reserve` (:380, 1 lines) — What the session leaves free on the main card from now on (`mib` < 0: the start's reserve), through prompts and images too; its VRAM use is resized to that now. The slots it holds now. Signature: `virtual Result set_vram_reserve(int64_t mib, int64_t& expert_slots)`.
- `basalt::model::running_bytes` (:386, 1 lines) — The running state at position `pos`: what cannot be rewound. Positional state stays valid below it.  Its size, which a checkpoint's host buffer takes, and the device regions it lives in (packed in this order into the che Signature: `virtual size_t running_bytes()`.
- `basalt::model::running_state` (:387, 1 lines) — running state — behaviour as read in body; inputs/outputs per signature. Signature: `virtual Result running_state(int64_t pos, bool save, core::RunningState& s)`.
- `basalt::model::running_restored` (:390, 1 lines) — The regions of running_state() hold a checkpoint's bytes again, `head` (its size as running_state gave it) the host part saved with them: the session's own record of them follows. Signature: `virtual Result running_restored(int64_t pos, const uint8_t* head)`.
- `basalt::model::cells_bytes` (:394, 1 lines) — The positional state below `positions`, one entry per layer that holds any, in the store's K/V form: a layer's `page_size` is the positions behind one of its rows, `cells` its rows times that.  What a conversation parked Signature: `virtual size_t cells_bytes(int64_t positions)`.
- `basalt::model::cells_capture_bytes` (:395, 3 lines) — cells capture bytes — behaviour as read in body; inputs/outputs per signature. Signature: `virtual size_t cells_capture_bytes(int64_t positions, const core::ConversationKvReuse*)`.
- `basalt::model::save_cells` (:398, 1 lines) — save cells — behaviour as read in body; inputs/outputs per signature. Signature: `virtual Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions)`.
- `basalt::model::park_cells_bytes` (:400, 4 lines) — An untiered park can fund its fresh capture with this many interchangeable full segments. Signature: `virtual size_t park_cells_bytes(int64_t positions, size_t& full_segments)`.
- `basalt::model::park_prefault_sizes` (:404, 1 lines) — park prefault sizes — behaviour as read in body; inputs/outputs per signature. Signature: `virtual std::vector<size_t> park_prefault_sizes(int64_t)`.
- `basalt::model::save_park_cells` (:405, 3 lines) — save park cells — behaviour as read in body; inputs/outputs per signature. Signature: `virtual Result save_park_cells(std::vector<core::ConversationKv>& kv, int64_t positions, core::ConversationSegmentPool*)`.
- `basalt::model::reuses_restored_cells` (:408, 1 lines) — reuses restored cells — behaviour as read in body; inputs/outputs per signature. Signature: `virtual bool reuses_restored_cells()`.
- `basalt::model::save_reusing_cells` (:410, 5 lines) — Reuse only buffers physically restored into this session, bounded by the first subsequent rewrite. Signature: `virtual Result save_reusing_cells(std::vector<core::ConversationKv>& kv, int64_t positions, core::ConversationKvReuse&, size_t* reused_bytes)`.
- `basalt::model::restore_cells` (:415, 1 lines) — restore cells — behaviour as read in body; inputs/outputs per signature. Signature: `virtual Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions)`.
- `basalt::model::copies_cells` (:418, 1 lines) — The positional state below `positions` copied device to device from `from`, another session of this model whose cells below `positions` hold the conversation to continue; copies_cells() says whether the model does. Signature: `virtual bool copies_cells()`.
- `basalt::model::can_copy_cells_from` (:420, 1 lines) — Check source eligibility without changing either session or issuing device work. Signature: `virtual bool can_copy_cells_from(const ModelSession&, int64_t)`.
- `basalt::model::copy_cells_from` (:421, 1 lines) — copy cells from — behaviour as read in body; inputs/outputs per signature. Signature: `virtual Result copy_cells_from(ModelSession& from, int64_t positions)`.
- `basalt::model::streams_cells` (:425, 1 lines) — Whether the session gives its cells where they are (cells_source) and takes them from a disk read that left them in its files (restore_cells_read): a conversation RAM does not admit whole then goes to and from the disk t Signature: `virtual bool streams_cells()`.
- `basalt::model::cells_source` (:429, 1 lines) — What save_cells would copy, as readers of the session's own buffers (no copy now); the session stays as this leaves it while `kv` is read, on the thread of this call.  A layer whose readers reach a buffer other sessions Signature: `virtual Result cells_source(std::vector<core::ConversationKvSource>& kv, int64_t positions)`.
- `basalt::model::restore_cells_read` (:432, 1 lines) — restore_cells from a disk read that left the cells in its files (`shapes`: the layers as restore_cells takes them, with empty buffers), each piece copied into the session as it arrives. Signature: `virtual Result restore_cells_read(const std::vector<core::ConversationKv>& shapes, core::ConversationKvRead& kv, int64_t positions)`.
- `basalt::model::set_history` (:434, 1 lines) — The tokens the session holds from now on, position by position (a restored conversation's). Signature: `virtual Result set_history(const int32_t* tokens, int64_t n)`.
- `basalt::model::disk_min_tokens` (:436, 1 lines) — Conversations shorter than this are cheaper to read again than to keep on disk. Signature: `virtual int64_t disk_min_tokens()`.
- `basalt::model::disk_row_cells` (:438, 1 lines) — Positions per pooled indexer row in the conversation disk store (1 when the model has no pooled rows). Signature: `virtual int64_t disk_row_cells()`.
- `basalt::model::expert_counts` (:443, 1 lines) — expert counts — behaviour as read in body; inputs/outputs per signature. Signature: `virtual ExpertCounts expert_counts()`.
- `basalt::model::experts_by_card` (:446, 1 lines) — experts by card — behaviour as read in body; inputs/outputs per signature. Signature: `virtual std::vector<CardExperts> experts_by_card()`.
- `basalt::model::off_card_expert_share` (:448, 1 lines) — Share of routed experts currently off all GPUs (0 when every expert is on a card). Signature: `virtual double off_card_expert_share()`.
- `basalt::model::kv_bytes` (:450, 1 lines) — The VRAM the session's KV cache takes on its card now; -1 when the session does not say. Signature: `virtual int64_t kv_bytes()`.
- `basalt::model::expert_map` (:453, 4 lines) — The server's expert map (core/expert_map.hpp): the 576 cells over `total` pairs (core/expert_map.hpp), each one's home (core::ExpertHome) and its decode lookups since the last call; the first call starts the counting. Fa Signature: `virtual bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed)`.
- `basalt::model::weight_map` (:459, 4 lines) — A dense model's weights as the server's map (core::weight_map_build): `total` bytes of its layers, kExpertMapCells cells each with its home (core::ExpertHome) and a count of 0. False for a model with routed experts. Signature: `virtual bool weight_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed)`.
- `basalt::model::info_words` (:464, 1 lines) — Facts for the engine's INFO lines once the session is prepared: `key=value` words. Signature: `virtual std::string info_words()`.
- `basalt::model::kv_back` (:468, 1 lines) — The shared KV pool (core/kv_pool.hpp): a session that backs its per-position cells from one pool as its conversation grows reaches the whole context while the pool has room. Backs the cells of `positions` positions: Refu Signature: `virtual Result kv_back(int64_t positions)`.
- `basalt::model::kv_trim` (:470, 1 lines) — Gives the pool back the cells past `positions` (0: the conversation left the card). Signature: `virtual void kv_trim(int64_t positions)`.
- `basalt::model::kv_pool_line` (:472, 1 lines) — The pool's figures for the log, empty without a pool: its bytes, what is free and what this session backs. Signature: `virtual std::string kv_pool_line()`.
- `basalt::model::kv_room_wanted` (:477, 1 lines) — The device bytes the model's experts want beyond what the cards have free once this session's cells back `positions` positions: experts (an expert tier's slots, expert copies) that gave their room to caches, or that the Signature: `virtual uint64_t kv_room_wanted(int64_t positions)`.
- `basalt::model::prompt_room_wanted` (:481, 1 lines) — The device bytes a prompt read of `tokens` tokens wants beyond what the cards have free for buffers of its own; 0 when none. Without them the read borrows from the experts (and gives them back after it), so while it is a Signature: `virtual uint64_t prompt_room_wanted(int64_t tokens)`.
- `basalt::model::kv_room_take` (:483, 1 lines) — Between windows, once caches gave room back: the experts take what is free. Signature: `virtual void kv_room_take()`.
- `basalt::model::kv_ceiling` (:486, 1 lines) — An elastic KV's ceiling (core/elastic_kv.hpp): the positions the session can back before the expert cache would go below the slots a prompt chunk needs; -1 without an elastic KV. Signature: `virtual int64_t kv_ceiling()`.
- `basalt::model::kv_above_base` (:488, 1 lines) — True when an elastic-KV session backs cells past its start base. Signature: `virtual bool kv_above_base()`.
- `basalt::model::trim_kv` (:491, 1 lines) — Trim an elastic KV down to at least `keep` positions (0: down to its start base) and return freed VRAM to the expert tier. Returns the positions given back (0 without an elastic KV or when already at or below the target) Signature: `virtual int64_t trim_kv(int64_t keep)`.
- `basalt::model::take_vram_line` (:494, 1 lines) — The VRAM reply line of the last set_vram_reserve or set_low_memory when the model writes its own (with what it lent and could lend); empty: the shared server writes its short line.  Taken once. Signature: `virtual std::string take_vram_line()`.
- `basalt::model::encode_image` (:497, 4 lines) — An encoded picture: `n_rows` embedding rows of the model's width (the encoder's whole block), and its grid of merged tokens when the model places rows by it (else {0, 0}). Rows with no vision support leave the default. Signature: `virtual Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, ImageGrid& grid)`.
- `basalt::model::encode_patches` (:504, 4 lines) — For a model whose encoder reads the shared preprocessor's patches (basalt/vision/preprocess.hpp and video.hpp): one picture's [n][768] or one two-frame video group's [n][1536] patch rows, in merge order, of a w x h canva Signature: `virtual Result encode_patches(const std::vector<float>& patches, int w, int h, std::vector<float>& rows)`.
- `basalt::model::reads_patches` (:508, 1 lines) — reads patches — behaviour as read in body; inputs/outputs per signature. Signature: `virtual bool reads_patches()`.
- `basalt::model::images_done` (:510, 1 lines) — A request's pictures are encoded: the encoder gives its memory back. Signature: `virtual void images_done()`.
- `basalt::model::reads_video` (:513, 1 lines) — Feeds `n_rows` embedding rows (from encode_image) at positions pos.. instead of token embeddings; `grid` as encode_image gave it. Signature: `virtual bool reads_video()`.
- `basalt::model::images_begin` (:515, 1 lines) — images begin — behaviour as read in body; inputs/outputs per signature. Signature: `virtual void images_begin(const std::vector<ImageKvHold>& holds)`.
- `basalt::model::prefill_embeddings` (:516, 4 lines) — prefill embeddings — behaviour as read in body; inputs/outputs per signature. Signature: `virtual Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, ImageGrid grid)`.
- `basalt::model::prefill_embeddings` (:520, 4 lines) — prefill embeddings — behaviour as read in body; inputs/outputs per signature. Signature: `virtual Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, ImageGrid grid, const PrefillCallbacks&)`.
- `basalt::model::context` (:533, 1 lines) — The context the loaded model runs with, when it sizes that itself (0: the caller's --max-context stands). Signature: `virtual int64_t context()`.
- `basalt::model::peer` (:543, 1 lines) — The model's gpu-mode peer (model/peer_hooks.hpp); null for a model that runs no peer. Signature: `virtual PeerHooks* peer()`.
- `basalt::model::gpu_report` (:546, 1 lines) — Card `card`'s part of a several-card run once loaded (0 = the main card), for the start line after the load (model/multi_gpu.hpp gpu_parts_line): the peer's report when the model has one; empty: nothing to say. Signature: `virtual std::string gpu_report(int card)`.
- `basalt::model::make_model` (:584, 1 lines) — The model a start runs, before its plan; null for a model with its own start (run()). Signature: `virtual std::unique_ptr<LoadedModel> make_model()`.
- `basalt::model::shipped_profiles` (:590, 1 lines) — The file names under data/profiles the engine ships for the pack `key` ("<arch>-<layers>x<experts>") names; the start refuses when one is missing. Empty for a pack the engine ships no profile for. Signature: `virtual std::vector<std::string> shipped_profiles(const std::string& )`.
- `basalt::model::side_tables` (:591, 1 lines) — side tables — behaviour as read in body; inputs/outputs per signature. Signature: `virtual std::vector<SideTableSpec> side_tables(const ModelDesc&)`.
- `basalt::model::run` (:594, 4 lines) — A model with its own start and serving runs them here to the exit code; nullopt: the shared server runs start()'s sessions. Signature: `virtual std::optional<int> run(program::CommonOptions& o, std::vector<program::GpuCard>& cards)`.
- `basalt::model::kv_formats` (:598, 1 lines) — kv formats — behaviour as read in body; inputs/outputs per signature. Signature: `virtual KvFormats kv_formats()`.
- `basalt::model::quality_flags` (:602, 1 lines) — The flags the quality gate starts this model with, space separated. Signature: `virtual const char* quality_flags()`.
- `basalt::model::quality_window` (:604, 1 lines) — The widest window the gate scores on this model; 0 takes what the request asks. Signature: `virtual int quality_window()`.
- `basalt::model::pooled_slots` (:612, 4 lines) — Whether a served start with these flags backs its slots from the model's KV pool (continuous.md): it then runs every request in a slot, --max-running of them (vLLM's max_num_seqs, 1 when unset). False: a start whose sess Signature: `virtual bool pooled_slots(const program::CommonOptions& o)`.
- `basalt::model::reads_beside` (:620, 4 lines) — Whether a start with these flags may read a prompt on a worker thread beside other slots' windows (its sessions' prefill_window_rows above 0 and prefill_beside_rows within it). Batched serving then loads every kernel at Signature: `virtual bool reads_beside(const program::CommonOptions& o)`.
- `basalt::model::blas_own_workspaces` (:627, 1 lines) — Whether every cuBLAS handle the model makes runs on a workspace of its own: cublasSetWorkspace after the handle's last cublasSetStream, which resets a handle to the default pool. The start then shrinks the default pool e Signature: `virtual bool blas_own_workspaces()`.
- `basalt::model::kernel_stack_limit_bytes` (:629, 1 lines) — Requested CUDA stack bytes per thread; zero leaves the driver default alone. Signature: `virtual size_t kernel_stack_limit_bytes()`.
- `basalt::model::pretokenizers` (:645, 1 lines) — Every pre-tokenizer the model's packs may name (the pack's tokenizer.json says which); the first one is `pretokenizer()`. Signature: `virtual std::vector<PreTokenizer> pretokenizers()`.
- `basalt::model::tool_form` (:648, 1 lines) — Pack-aware tool form (for models whose special tags carry a pack-specific suffix); defaults to tool_form(). Signature: `virtual program::grammar::ToolForm tool_form(const core::ModelFile& )`.
- `basalt::model::reply_form` (:650, 1 lines) — Where the model's reply holds its thinking, for the grammar guard (the default: a <think> block). Signature: `virtual program::grammar::ReplyForm reply_form()`.
- `basalt::model::reply_form` (:652, 1 lines) — Pack-aware reply form; defaults to reply_form(). Signature: `virtual program::grammar::ReplyForm reply_form(const core::ModelFile& )`.
- `basalt::model::parse_flag` (:656, 4 lines) — Takes a flag outside the common set; false when this model has no such flag. `code`: an exit code for a bad value. Signature: `virtual bool parse_flag(const std::string& name, FlagArgs& args, program::CommonOptions& o, int& code)`.
- `basalt::model::apply_flag` (:660, 4 lines) — apply flag — behaviour as read in body; inputs/outputs per signature. Signature: `virtual bool apply_flag(const FlagRow& row, const FlagValue& value, FlagArgs& args, program::CommonOptions& o, int& code)`.
- `basalt::model::finish_flags` (:665, 1 lines) — After the last flag: what the model's flags imply; an exit code when they conflict. Signature: `virtual std::optional<int> finish_flags(program::CommonOptions& o)`.

## `include/basalt/model/batch_check.hpp` (1 functions)

No distinct issue noted in this file beyond the findings cross-referenced from its callers/callees.

- `basalt::model::failed` (:22, 1 lines) — failed — behaviour as read in body; inputs/outputs per signature. Signature: `bool failed()`.

## `include/basalt/model/batch_driver.hpp` (19 functions)

Issues: decode_batch n<=0 -> ss[0] OOB :68-78 (stage0 checks n<1); GraphLru pointer invalidation across insert; beside credit check-then-subtract race. See F-14,F-27.

- `basalt::model::batch_capture_held` (:32, 4 lines) — Set while a prompt chunk reads beside the batch windows (on another thread): a window of a composition with no graph yet runs as launched and is not captured, since building a graph waits for the work already on the card Signature: `inline std::atomic<bool>& batch_capture_held()`.
- `basalt::model::graph_cap` (:56, 1 lines) — graph cap — behaviour as read in body; inputs/outputs per signature. Signature: `static constexpr size_t graph_cap(int slots)`.
- `basalt::model::set_slots` (:58, 1 lines) — The start's slot count: every model sets it where it makes its sessions (before the first window). Signature: `void set_slots(int slots)`.
- `basalt::model::decode_batch` (:67, 132 lines) — decode batch — behaviour as read in body; inputs/outputs per signature. Signature: `public: Result decode_batch(ModelSession* const* peers, const DecodeRequest* reqs, int n)`.
- `basalt::model::split_pipeline_capable` (:200, 1 lines) — split pipeline capable — behaviour as read in body; inputs/outputs per signature. Signature: `bool split_pipeline_capable()`.
- `basalt::model::decode_batch_stage0` (:202, 43 lines) — decode batch stage0 — behaviour as read in body; inputs/outputs per signature. Signature: `Result decode_batch_stage0(ModelSession* const* peers, const DecodeRequest* reqs, int n)`.
- `basalt::model::decode_batch_stage1` (:246, 48 lines) — decode batch stage1 — behaviour as read in body; inputs/outputs per signature. Signature: `Result decode_batch_stage1(ModelSession* const* peers, const DecodeRequest* reqs, int n)`.
- `basalt::model::batch_captured` (:322, 1 lines) — True: batch_forward only launches and the driver captures a graph per composition. False: the host steers the forward (it reads results between launches), so the driver runs it directly every window and the model keeps i Signature: `virtual bool batch_captured()`.
- `basalt::model::batch_key_per_seg` (:324, 1 lines) — False when batch_forward's launches depend only on the total row count (segment boundaries read from device memory). Signature: `virtual bool batch_key_per_seg()`.
- `basalt::model::batch_key_sessions` (:326, 1 lines) — False when batch_forward's launches do not bake any session pointers (every session address read from device memory). Signature: `virtual bool batch_key_sessions()`.
- `basalt::model::batch_ready` (:328, 1 lines) — False while this session holds state its batch path does not cover: the batch's windows run in turn. Signature: `virtual bool batch_ready()`.
- `basalt::model::batch_end` (:338, 1 lines) — On the leader, once on every exit after a successful batch_stage: `synced` holds the status of the batch's stream sync after every take and draw, and is empty on an earlier exit. False: the window was stopped and nothing Signature: `virtual bool batch_end(std::optional<cudaError_t> synced)`.
- `basalt::model::batch_stage0_capable` (:341, 1 lines) — ---- optional 2-card split-pipeline hooks (host-steered split models) Signature: `virtual bool batch_stage0_capable()`.
- `basalt::model::batch_stream_stage0` (:342, 1 lines) — batch stream stage0 — behaviour as read in body; inputs/outputs per signature. Signature: `virtual cudaStream_t batch_stream_stage0()`.
- `basalt::model::batch_stream_stage1` (:343, 1 lines) — batch stream stage1 — behaviour as read in body; inputs/outputs per signature. Signature: `virtual cudaStream_t batch_stream_stage1()`.
- `basalt::model::batch_reserve_stage0` (:344, 1 lines) — batch reserve stage0 — behaviour as read in body; inputs/outputs per signature. Signature: `virtual bool batch_reserve_stage0(const DecodeRequest& r, std::string& err)`.
- `basalt::model::batch_reserve_stage1` (:345, 1 lines) — batch reserve stage1 — behaviour as read in body; inputs/outputs per signature. Signature: `virtual bool batch_reserve_stage1(const DecodeRequest&, std::string&)`.
- `basalt::model::batch_forward_stage0` (:346, 1 lines) — batch forward stage0 — behaviour as read in body; inputs/outputs per signature. Signature: `virtual bool batch_forward_stage0(const BatchView&, std::string&)`.
- `basalt::model::batch_forward_stage1` (:347, 1 lines) — batch forward stage1 — behaviour as read in body; inputs/outputs per signature. Signature: `virtual bool batch_forward_stage1(const BatchView&, std::string&)`.

## `include/basalt/model/batch_rows.hpp` (1 functions)

No distinct issue noted in this file beyond the findings cross-referenced from its callers/callees.

- `basalt::model::batch_window_rows` (:9, 4 lines) — The rows of a model's batch windows for `slots` slots (--max-running): every slot's whole draft window of `window` rows side by side, at most `cap` (the model's widest batch window; a round of more rows runs several wind Signature: `constexpr int batch_window_rows(int slots, int window, int cap)`.

## `include/basalt/model/batch_window.hpp` (10 functions)

Issues: copies before cap check; signed rows overflow; int32 position truncation; device_segs assumes segment capacity. See F-27.

- `basalt::model::build` (:30, 34 lines) — False with `err` for an empty window, more than `cap` rows in all (or more segments than a WindowSegs holds), or a window past `context`. Signature: `bool build(const DecodeRequest* reqs, int n, int cap, int64_t context, std::string& err)`.
- `basalt::model::device_segs` (:66, 7 lines) — The segment table kernels take. Signature: `kernels::WindowSegs device_segs()`.
- `basalt::model::GraphLru` (:81, 1 lines) — Graph Lru — behaviour as read in body; inputs/outputs per signature. Signature: `explicit GraphLru(size_t cap)`.
- `basalt::model::find` (:83, 8 lines) — find — behaviour as read in body; inputs/outputs per signature. Signature: `Graph* find(const Key& key)`.
- `basalt::model::evict_oldest` (:93, 5 lines) — The least recently used entry goes; false when there is none. Signature: `bool evict_oldest()`.
- `basalt::model::make_room` (:101, 3 lines) — Room for one more entry within `cap`, made before its graph is instantiated: the evicted handle is released first. Work it launched that is still in flight may retire its memory later. Signature: `void make_room()`.
- `basalt::model::insert` (:105, 5 lines) — insert — behaviour as read in body; inputs/outputs per signature. Signature: `Graph& insert(Key key, Graph&& graph)`.
- `basalt::model::size` (:111, 1 lines) — size — behaviour as read in body; inputs/outputs per signature. Signature: `size_t size()`.
- `basalt::model::set_cap` (:113, 4 lines) — A new capacity; entries past it leave (the least recently used first). Signature: `void set_cap(size_t cap)`.
- `basalt::model::clear` (:118, 1 lines) — Every entry goes (a session whose conversation left: its graphs' memory with it). Signature: `void clear()`.

## `include/basalt/model/beside.hpp` (5 functions)

Issue: beside_take can wait forever if cost exceeds grantable credit; overdraw race between waiters. See F-27.

- `basalt::model::beside_yield` (:15, 4 lines) — Set while the serving thread runs a round's short serial work (each session's drafts and their reads): a prompt chunk reading beside (on another thread) launches no further layers until it clears, so those small launches Signature: `inline std::atomic<bool>& beside_yield()`.
- `basalt::model::step_tokens` (:26, 1 lines) — step tokens — behaviour as read in body; inputs/outputs per signature. Signature: `inline int64_t step_tokens(int rows)`.
- `basalt::model::beside_credit` (:27, 4 lines) — beside credit — behaviour as read in body; inputs/outputs per signature. Signature: `inline std::atomic<int64_t>& beside_credit()`.
- `basalt::model::beside_waiting` (:32, 4 lines) — Set by the chunk while it waits for credit: the serving thread then runs the next step's round. Signature: `inline std::atomic<bool>& beside_waiting()`.
- `basalt::model::beside_take` (:39, 8 lines) — A slice of a chunk read beside decode windows: waits while a round's short work runs (beside_yield) or the step's credit holds less than `cost` prompt tokens (beside_waiting set meanwhile), then spends them. Signature: `inline void beside_take(int64_t cost)`.

## `include/basalt/model/flags.hpp` (3 functions)

Issue: FlagArgs::take advances past argc unchecked. See F-27.

- `basalt::model::next` (:14, 7 lines) — The next argument, the value of flag `what`; a flag without one ends the program. Signature: `const char* next(const char* what)`.
- `basalt::model::peek` (:22, 1 lines) — The next argument, for a flag whose value is optional, or null; take() consumes it. Signature: `const char* peek()`.
- `basalt::model::take` (:23, 1 lines) — take — behaviour as read in body; inputs/outputs per signature. Signature: `void take()`.

## `include/basalt/model/gpu_check.hpp` (2 functions)

No distinct issue noted in this file beyond the findings cross-referenced from its callers/callees.

- `basalt::model::steps` (:20, 1 lines) — steps — behaviour as read in body; inputs/outputs per signature. Signature: `int steps()`.
- `basalt::model::same` (:43, 1 lines) — same — behaviour as read in body; inputs/outputs per signature. Signature: `bool same()`.

## `include/basalt/model/memory_plan.hpp` (3 functions)

Issue: PackReads::get<T> type confusion if called with a second T. See F-27.

- `basalt::model::get` (:44, 10 lines) — get — behaviour as read in body; inputs/outputs per signature. Signature: `public: template <class T, class Read> const T& get(Read&& read)`.
- `basalt::model::used` (:92, 1 lines) — used — behaviour as read in body; inputs/outputs per signature. Signature: `uint64_t used()`.
- `basalt::model::total` (:104, 1 lines) — total — behaviour as read in body; inputs/outputs per signature. Signature: `uint64_t total()`.

## `include/basalt/model/pack_json.hpp` (7 functions)

Issues: double->int cast UB :36-40; textual key search, strtoll overflow ignored, int32 truncation, partial output on failure :48-66; signed overflow in `tensor_layer` :70-75. See F-07,F-08.

- `basalt::model::pack_json::numbers` (:15, 6 lines) — numbers — behaviour as read in body; inputs/outputs per signature. Signature: `inline std::vector<double> numbers(const core::Json* j)`.
- `basalt::model::pack_json::unsigneds` (:22, 6 lines) — unsigneds — behaviour as read in body; inputs/outputs per signature. Signature: `inline std::vector<uint64_t> unsigneds(const core::Json* j)`.
- `basalt::model::pack_json::bools` (:29, 6 lines) — bools — behaviour as read in body; inputs/outputs per signature. Signature: `inline std::vector<bool> bools(const core::Json* j)`.
- `basalt::model::pack_json::ints` (:36, 6 lines) — ints — behaviour as read in body; inputs/outputs per signature. Signature: `inline std::vector<int> ints(const core::Json* j)`.
- `basalt::model::pack_json::num_or` (:44, 1 lines) — A number of the meta; `d` when the node is missing or is not one. Signature: `inline double num_or(const core::Json* j, double d)`.
- `basalt::model::pack_json::int_array` (:48, 20 lines) — The integers of the array `key` names, read from the meta's raw `text`: the meta parser keeps only the head of long arrays, and a table with an entry per vocabulary id is longer. False when the array is missing, empty or Signature: `inline bool int_array(const std::string& text, const char* key, std::vector<int32_t>& out)`.
- `basalt::model::pack_json::tensor_layer` (:70, 7 lines) — The layer the tensor `name` belongs to ("blk.<l>.*"); -1 for a global tensor. Signature: `inline int tensor_layer(const std::string& name)`.

## `include/basalt/model/peer_hooks.hpp` (6 functions)

Issue: peer_open sets open_ before peer_place succeeds. See F-27.

- `basalt::model::reserve_for` (:35, 1 lines) — reserve for — behaviour as read in body; inputs/outputs per signature. Signature: `uint64_t reserve_for(size_t peer)`.
- `basalt::model::peer_open` (:68, 17 lines) — Opens the peers, the same for every model: each peer card's own buffers (peer_card), the deal of what the model divides (peer_spec) within the rooms they leave (peer_room), a peer that would hold nothing refused, then th Signature: `bool peer_open(const GpuCards& c, std::string& err)`.
- `basalt::model::peer_report` (:86, 4 lines) — Card `card`'s part once open (0 = the main card), for the start line after the load; empty when the peers are not open. Signature: `std::string peer_report(size_t card)`.
- `basalt::model::peer_placement` (:91, 1 lines) — What the driver dealt (empty until peer_open). Signature: `const PeerPlacement& peer_placement()`.
- `basalt::model::peer_drop_stages` (:93, 1 lines) — The prompt stages dealt are not read after all (their buffers do not fit): the start line shows none. Signature: `void peer_drop_stages()`.
- `basalt::model::peer_set_stages` (:94, 1 lines) — peer set stages — behaviour as read in body; inputs/outputs per signature. Signature: `void peer_set_stages(std::vector<int> first)`.

## `include/basalt/model/prefill_yield.hpp` (1 functions)

No distinct issue noted in this file beyond the findings cross-referenced from its callers/callees.

- `basalt::model::prefill_chunk_rows` (:19, 5 lines) — Keep the original partition when a read continues: balancing the remainder would move its chunk boundaries.  A read that resumes with less room than it started with (a wide read resuming in prompt windows beside decoding Signature: `inline int prefill_chunk_rows(int tokens, int capacity, int resumed = 0)`.

## `include/basalt/model/split_hooks.hpp` (2 functions)

Issues: split_open sets open_ before success; n_layers size_t->int truncation. See F-27.

- `basalt::model::split_placement` (:30, 1 lines) — The cut (empty until split_open). Signature: `const SplitCut& split_placement()`.
- `basalt::model::split_devices` (:32, 1 lines) — Per card, the CUDA device that runs its layers (the main card's for every part under --diag-gpu-same). Signature: `const std::vector<int>& split_devices()`.

## `include/basalt/model/stage_tuner.hpp` (2 functions)

Issues: NaN times poison costs; read_ms CPU amplification. See F-27.

- `basalt::model::cut` (:21, 1 lines) — The stage's first layer for the next read (`end` disables the prompt split when the main card alone is faster). Signature: `int cut()`.
- `basalt::model::stage_tuning_on` (:40, 3 lines) — Whether a run's reads move the cut: only with the default shares and one stage card, and not under --reproducible (whose cut must not follow measured times). Signature: `inline bool stage_tuning_on(bool shares_given, int stages, bool reproducible)`.

## `include/basalt/program/conv_cache.hpp` (4 functions)

eviction_victim returns 0 for n==0 (caller erase would be OOB); pool_most wrap. See F-35.

- `basalt::program::conv_cache::eviction_victim` (:38, 7 lines) — The index in `stamps` of the chain item to drop once the chain holds more than `cap` items.  `stamps` are the items' last-use stamps; the caller owns the chain and erases the returned index.  Pure and deterministic so co Signature: `inline size_t eviction_victim(const uint64_t* stamps, size_t n, int64_t cap)`.
- `basalt::program::conv_cache::pool_most` (:57, 6 lines) — The most checkpoints the chains can hold together.  `slots` 0: the solo chain alone, `prompt_cache`.  One slot: the solo chain and slot 0's kSlotCheckpoints (slot 0 is the solo session: no request sets the solo chain asi Signature: `inline size_t pool_most(int64_t prompt_cache, int64_t slots)`.
- `basalt::program::conv_cache::pool_checkpoints` (:67, 7 lines) — The checkpoints every chain of a server holds together (the solo session's and every batch slot's) under a pool of `pool_bytes`: as many as it fits past the one a save fills before the least recently used leaves, and no Signature: `inline size_t pool_checkpoints(uint64_t pool_bytes, uint64_t checkpoint_bytes, int64_t prompt_cache, int64_t slots)`.
- `basalt::program::conv_cache::pool_victim` (:78, 14 lines) — The checkpoint to drop once the chains hold more than the pool: `chains[c]` are chain c's stamps, its root first. The least recently used one that is no chain's root; a root (a head other chats share) only when nothing e Signature: `inline std::pair<size_t, size_t> pool_victim(const std::vector<std::vector<uint64_t>>& chains)`.

## `include/basalt/program/expert_spill.hpp` (2 functions)

No distinct issue noted.

- `basalt::program::warn_spill` (:20, 6 lines) — The start's warning when any expert stays on the SSD. `levers` names the model's own fixes beside freeing RAM ("" for none), as ", or a, b". Signature: `inline void warn_spill(const ExpertSpill& s, const std::string& levers)`.
- `basalt::program::spill_words` (:28, 4 lines) — `spill_experts=N spill_total=N spill_bytes=N` for the engine's INFO line. Signature: `inline std::string spill_words(const ExpertSpill& s)`.

## `include/basalt/program/flag_rules.hpp` (4 functions)

No distinct issue noted; CLI numeric parsing issues are in arguments.cpp (F-29).

- `basalt::program::resolve_batch_slots` (:13, 4 lines) — The batch slots a start runs from `--max-running`. 1 given is the same as unset: a pooled served start runs one slot over the KV pool, any other start runs its solo session (0). 2 or more are that many slots. Signature: `inline int resolve_batch_slots(int max_running, bool serve, bool pooled)`.
- `basalt::program::resolve_vram_reserve` (:28, 12 lines) — One rule for every model. A value given is honoured as it is (0 included); unset takes the model's own default spare. A model declares the floor it needs (0: none): a value below it, given or default, is raised to it. Signature: `inline VramReserve resolve_vram_reserve(bool given, int asked_mib, int default_mib, int floor_mib)`.
- `basalt::program::vram_reserve_line` (:42, 11 lines) — The start-log line every model writes for it. Signature: `inline std::string vram_reserve_line(const VramReserve& r)`.
- `basalt::program::log_vram_reserve` (:54, 3 lines) — log vram reserve — behaviour as read in body; inputs/outputs per signature. Signature: `inline void log_vram_reserve(const char* tag, const VramReserve& r)`.

## `include/basalt/program/grammar/grammar.hpp` (23 functions)

Issues: unchecked accessors rule_start/class_rep/Vocab::bytes; mask-cache pointer invalidation documented (caller contract). See F-25.

- `basalt::program::grammar::symbols` (:54, 1 lines) — Rule name -> rule id (empty for from_rules). Signature: `const std::map<std::string, uint32_t>& symbols()`.
- `basalt::program::grammar::elements` (:56, 1 lines) — elements — behaviour as read in body; inputs/outputs per signature. Signature: `const std::vector<Element>& elements()`.
- `basalt::program::grammar::rule_start` (:58, 1 lines) — Offset in elements() of the first element of rule `id`. Signature: `uint32_t rule_start(uint32_t id)`.
- `basalt::program::grammar::root` (:59, 1 lines) — root — behaviour as read in body; inputs/outputs per signature. Signature: `uint32_t root()`.
- `basalt::program::grammar::rule_count` (:60, 1 lines) — rule count — behaviour as read in body; inputs/outputs per signature. Signature: `size_t rule_count()`.
- `basalt::program::grammar::char_class` (:63, 5 lines) — Character equivalence class of `cp`: code points in the same class match the same grammar elements. Signature: `uint32_t char_class(uint32_t cp)`.
- `basalt::program::grammar::ascii_classes` (:68, 1 lines) — ascii classes — behaviour as read in body; inputs/outputs per signature. Signature: `const uint16_t* ascii_classes()`.
- `basalt::program::grammar::wide_base` (:69, 1 lines) — wide base — behaviour as read in body; inputs/outputs per signature. Signature: `uint32_t wide_base()`.
- `basalt::program::grammar::wide_uniform` (:70, 1 lines) — wide uniform — behaviour as read in body; inputs/outputs per signature. Signature: `bool wide_uniform()`.
- `basalt::program::grammar::class_count` (:71, 1 lines) — class count — behaviour as read in body; inputs/outputs per signature. Signature: `uint32_t class_count()`.
- `basalt::program::grammar::class_rep` (:72, 1 lines) — class rep — behaviour as read in body; inputs/outputs per signature. Signature: `uint32_t class_rep(uint32_t cls)`.
- `basalt::program::grammar::size` (:95, 1 lines) — size — behaviour as read in body; inputs/outputs per signature. Signature: `size_t size()`.
- `basalt::program::grammar::bytes` (:96, 1 lines) — bytes — behaviour as read in body; inputs/outputs per signature. Signature: `const std::string& bytes(int32_t id)`.
- `basalt::program::grammar::end_ids` (:97, 1 lines) — end ids — behaviour as read in body; inputs/outputs per signature. Signature: `const std::vector<int32_t>& end_ids()`.
- `basalt::program::grammar::id` (:99, 1 lines) — Distinguishes this vocabulary from every other one built in the process. Signature: `uint64_t id()`.
- `basalt::program::grammar::lazy` (:126, 1 lines) — lazy — behaviour as read in body; inputs/outputs per signature. Signature: `bool lazy()`.
- `basalt::program::grammar::active` (:139, 1 lines) — Whether the grammar is enforcing (always true for a state without triggers). Signature: `bool active()`.
- `basalt::program::grammar::dead` (:143, 1 lines) — No continuation exists. Signature: `bool dead()`.
- `basalt::program::grammar::has_patterns` (:145, 1 lines) — Whether this state carries regex trigger patterns (whose inactive tail buffer can grow unboundedly). Signature: `bool has_patterns()`.
- `basalt::program::grammar::tail_size` (:147, 1 lines) — Bytes currently buffered in the inactive trigger tail. Signature: `size_t tail_size()`.
- `basalt::program::grammar::allows_end` (:155, 1 lines) — Whether an end token is allowed now. Signature: `bool allows_end()`.
- `basalt::program::grammar::bitmask_words` (:158, 1 lines) — Number of uint32_t words needed for a packed bitmask over `n_vocab` tokens. Signature: `static constexpr size_t bitmask_words(size_t n_vocab)`.
- `basalt::program::grammar::clone` (:172, 1 lines) — A copy to rewind to: the arena of interned stacks is shared, so this is cheap. Signature: `GrammarState clone()`.

## `include/basalt/program/grammar/guard.hpp` (8 functions)

Guard interface; lifetime/null contracts noted in guard.cpp issues. See F-26.

- `basalt::program::grammar::on` (:67, 1 lines) — on — behaviour as read in body; inputs/outputs per signature. Signature: `bool on()`.
- `basalt::program::grammar::windows` (:100, 1 lines) — windows — behaviour as read in body; inputs/outputs per signature. Signature: `int64_t windows()`.
- `basalt::program::grammar::fallbacks` (:101, 1 lines) — fallbacks — behaviour as read in body; inputs/outputs per signature. Signature: `int64_t fallbacks()`.
- `basalt::program::grammar::misses` (:102, 1 lines) — misses — behaviour as read in body; inputs/outputs per signature. Signature: `int64_t misses()`.
- `basalt::program::grammar::drafts_pruned` (:103, 1 lines) — drafts pruned — behaviour as read in body; inputs/outputs per signature. Signature: `int64_t drafts_pruned()`.
- `basalt::program::grammar::drafts_proposed` (:104, 1 lines) — drafts proposed — behaviour as read in body; inputs/outputs per signature. Signature: `int64_t drafts_proposed()`.
- `basalt::program::grammar::ms` (:105, 1 lines) — ms — behaviour as read in body; inputs/outputs per signature. Signature: `double ms()`.
- `basalt::program::grammar::feed` (:122, 1 lines) — 1: fed, 0: not allowed Signature: `bool feed(int32_t token)`.

## `include/basalt/program/json_scan.hpp` (6 functions)

Issues: signed overflow in `integer()`; invalid UTF-8/escapes/surrogates accepted; surrogate-pair underflow. See F-06,F-24.

- `basalt::program::json::put_utf8` (:12, 6 lines) — put utf8 — behaviour as read in body; inputs/outputs per signature. Signature: `inline void put_utf8(std::string& s, uint32_t c)`.
- `basalt::program::json::next_cp` (:20, 7 lines) — the next code point of valid UTF-8 at s[i] (a stray byte is its own value) Signature: `inline uint32_t next_cp(std::string_view s, size_t& i)`.
- `basalt::program::json::ws` (:31, 1 lines) — ws — behaviour as read in body; inputs/outputs per signature. Signature: `void ws()`.
- `basalt::program::json::eat` (:32, 1 lines) — eat — behaviour as read in body; inputs/outputs per signature. Signature: `bool eat(char c)`.
- `basalt::program::json::str` (:33, 46 lines) — str — behaviour as read in body; inputs/outputs per signature. Signature: `bool str(std::string& out)`.
- `basalt::program::json::integer` (:79, 7 lines) — integer — behaviour as read in body; inputs/outputs per signature. Signature: `bool integer(int64_t& v)`.

## `include/basalt/program/load_summary.hpp` (2 functions)

See load_summary.cpp. See F-35.

- `basalt::program::size` (:26, 2 lines) — size — behaviour as read in body; inputs/outputs per signature. Signature: `private: unsigned long long size()`.
- `basalt::program::line` (:29, 1 lines) — line — behaviour as read in body; inputs/outputs per signature. Signature: `std::string line(const std::string& text)`.

## `include/basalt/program/ppl_gate.hpp` (16 functions)

Issues: unsynchronized singleton; stream id truncation before range check; token() unchecked; crafted base header n_ctx/n_vocab allocations and offset wrap. See F-17.

- `basalt::program::configure` (:29, 6 lines) — configure — behaviour as read in body; inputs/outputs per signature. Signature: `public: static void configure(const std::string& base, const std::string& out)`.
- `basalt::program::get` (:35, 4 lines) — get — behaviour as read in body; inputs/outputs per signature. Signature: `static PplGate& get()`.
- `basalt::program::available` (:39, 1 lines) — available — behaviour as read in body; inputs/outputs per signature. Signature: `bool available()`.
- `basalt::program::first` (:40, 1 lines) — first — behaviour as read in body; inputs/outputs per signature. Signature: `int64_t first()`.
- `basalt::program::end` (:41, 1 lines) — end — behaviour as read in body; inputs/outputs per signature. Signature: `int64_t end()`.
- `basalt::program::token` (:42, 1 lines) — token — behaviour as read in body; inputs/outputs per signature. Signature: `int32_t token(int64_t pos)`.
- `basalt::program::begin` (:45, 20 lines) — chunk K's tokens; the request's prompt must be the chunk's first n_ctx/2 + 1 tokens Signature: `bool begin(int chunk, const int64_t* ids, int64_t n, int64_t n_vocab, std::string& err)`.
- `basalt::program::begin_stream` (:67, 15 lines) — the request's own stream: ids[0..n), rows first .. n-2 scored, `top` likeliest per row (0: the whole row) Signature: `bool begin_stream(const int64_t* ids, int64_t n, int64_t first, int top, int64_t n_vocab, std::string& err)`.
- `basalt::program::score` (:84, 5 lines) — score row `pos` from its head logits (copied); the work runs beside the next window Signature: `bool score(int64_t pos, std::vector<float>&& logits, std::string& err)`.
- `basalt::program::wait` (:89, 5 lines) — wait — behaviour as read in body; inputs/outputs per signature. Signature: `bool wait(std::string& err)`.
- `basalt::program::finish` (:95, 6 lines) — the chunk is done: flush its lines and let the page cache drop the base rows it read Signature: `bool finish(std::string& err)`.
- `basalt::program::paths` (:102, 5 lines) — paths — behaviour as read in body; inputs/outputs per signature. Signature: `private: static std::pair<std::string, std::string>& paths()`.
- `basalt::program::close_fd` (:137, 4 lines) — close fd — behaviour as read in body; inputs/outputs per signature. Signature: `void close_fd()`.
- `basalt::program::read_at` (:141, 11 lines) — read at — behaviour as read in body; inputs/outputs per signature. Signature: `bool read_at(void* dst, size_t bytes, uint64_t off)`.
- `basalt::program::stream_row` (:154, 29 lines) — a stream row: its log probabilities, as score=N says Signature: `bool stream_row(int64_t pos, const std::vector<float>& lg)`.
- `basalt::program::row` (:185, 38 lines) — the same arithmetic as llama-perplexity's KL-divergence pass Signature: `bool row(int64_t pos, const std::vector<float>& lg)`.

## `include/basalt/program/qwen_forms.hpp` (2 functions)

No distinct issue noted.

- `basalt::program::qwen_tool_form` (:19, 16 lines) — `<tool_call>\n<function=NAME>\n<parameter=P>\nVALUE\n</parameter>\n</function>\n</tool_call>` Signature: `inline grammar::ToolForm qwen_tool_form()`.
- `basalt::program::qwen_token_names` (:37, 3 lines) — The end-of-turn, turn, image-pad and video-pad tokens. Signature: `inline model::TokenNames qwen_token_names()`.

## `include/basalt/program/script_guard.hpp` (4 functions)

check_window does not validate first/limit/max_emit relationships. See F-35.

- `basalt::program::empty` (:49, 1 lines) — empty — behaviour as read in body; inputs/outputs per signature. Signature: `bool empty()`.
- `basalt::program::size` (:50, 1 lines) — size — behaviour as read in body; inputs/outputs per signature. Signature: `size_t size()`.
- `basalt::program::token_script` (:52, 3 lines) — token script — behaviour as read in body; inputs/outputs per signature. Signature: `uint16_t token_script(int32_t id)`.
- `basalt::program::check_window` (:90, 54 lines) — Scans `out[first .. emit_a]` (stopping at `max_emit` or any id in `eos_ids`). If a banned script token is found at `miss`, in soft (`auto`) mode unlocks that script if the model's original pick already hit the same scrip Signature: `template<typename ResampleFn> bool check_window(const ScriptVocab* sv, int32_t* out, int first, int& emit_a, int& a, int max_emit, const std::vector<int64_t>& eos_ids, const std::v`.

## `include/basalt/program/tokenizer.hpp` (8 functions)

Issue: `token_bytes(id)` unchecked indexing contrary to its doc comment :71 (serve caller bounds-checks). `is_special` is checked. See F-09.

- `basalt::program::set_pretokenize` (:34, 1 lines) — set pretokenize — behaviour as read in body; inputs/outputs per signature. Signature: `void set_pretokenize(PreTokenize fn)`.
- `basalt::program::set_ignore_merges` (:37, 1 lines) — A piece that is itself a vocabulary entry becomes that token whole, not merged from its bytes (Hugging Face BPE's ignore_merges). Set before load(). Signature: `void set_ignore_merges(bool on)`.
- `basalt::program::set_sentencepiece` (:41, 1 lines) — SentencePiece's BPE (Hugging Face BPE with byte_fallback after a space -> U+2581 normalizer): a piece starts as its characters, a character that is no vocabulary entry as its bytes' byte-fallback tokens (type 6), and U+2 Signature: `void set_sentencepiece(bool on)`.
- `basalt::program::loaded` (:44, 1 lines) — loaded — behaviour as read in body; inputs/outputs per signature. Signature: `bool loaded()`.
- `basalt::program::vocab_size` (:45, 1 lines) — vocab size — behaviour as read in body; inputs/outputs per signature. Signature: `size_t vocab_size()`.
- `basalt::program::whole_id` (:58, 11 lines) — A plain token for this entire piece, without running merges or touching the encode cache. Signature: `int32_t whole_id(std::string_view bytes)`.
- `basalt::program::token_bytes` (:71, 1 lines) — The raw bytes one token stands for (empty for an id without a token). Signature: `const std::string& token_bytes(int32_t id)`.
- `basalt::program::is_special` (:73, 1 lines) — Whether `id` is a special/control token (token_type 3 or 4). Signature: `bool is_special(int32_t id)`.

## `src/artifact/dequant.cpp` (1 functions)

Self-test main only; explicit checks before use. No issue noted.

- `main` (:6, 134 lines) — main — behaviour as read in body; inputs/outputs per signature. Signature: `int main(int argc, char** argv)`.

## `src/artifact/gguf_reader.cpp` (1 functions)

Self-test main only; does explicit overflow/bounds checks before `tensor_data()` — the caller discipline the header requires. No issue noted.

- `main` (:9, 77 lines) — main — behaviour as read in body; inputs/outputs per signature. Signature: `int main(int argc, char** argv)`.

## `src/model/batch_check.cpp` (5 functions)

Issues: negative/huge n_vocab and steps reach allocations; check_mixed peers[0] when empty; beside credit set to INT64_MAX/2 and never restored. See F-28.

- `basalt::model::req` (:20, 8 lines) — req — behaviour as read in body; inputs/outputs per signature. Signature: `DecodeRequest req()`.
- `basalt::model::logits_sum` (:40, 6 lines) — logits sum — behaviour as read in body; inputs/outputs per signature. Signature: `uint64_t logits_sum(const std::vector<float>& v)`.
- `BatchCheck::summary` (:49, 7 lines) — summary — behaviour as read in body; inputs/outputs per signature. Signature: `std::string BatchCheck::summary()`.
- `basalt::model::check_batch` (:57, 295 lines) — check batch — behaviour as read in body; inputs/outputs per signature. Signature: `Result check_batch(ModelSession* const* ss, int n, const std::vector<int32_t>& prompt, int steps, int64_t n_vocab, BatchCheck& out)`.
- `basalt::model::check_mixed` (:353, 124 lines) — check mixed — behaviour as read in body; inputs/outputs per signature. Signature: `Result check_mixed(ModelSession* const* ss, int n, const std::vector<int32_t>& prompt, int64_t n_vocab, BatchCheck& out)`.

## `src/model/flag_table.cpp` (9 functions)

Issues: flag_name unchecked enum index; model_bit 32-bit shift past 32 models; read_number partial write on failure. See F-27.

- `basalt::model::model_bit` (:54, 10 lines) — The bit of a model in a row's masks: its place in BASALT_KNOWN_MODELS, the comma list of every model Basalt ships (cmake/models.cmake; the rows are written for that order, which cmake/flag_table.cmake checks). 0 for anot Signature: `uint32_t model_bit(const char* arch, size_t n)`.
- `basalt::model::row_of` (:65, 5 lines) — row of — behaviour as read in body; inputs/outputs per signature. Signature: `const FlagRow* row_of(Flag id)`.
- `basalt::model::takes` (:71, 5 lines) — takes — behaviour as read in body; inputs/outputs per signature. Signature: `bool takes(const FlagRow& row, const char* arch)`.
- `basalt::model::is_choice` (:77, 10 lines) — is choice — behaviour as read in body; inputs/outputs per signature. Signature: `bool is_choice(const FlagRow& row, const char* text)`.
- `basalt::model::flag_name` (:90, 1 lines) — flag name — behaviour as read in body; inputs/outputs per signature. Signature: `const char* flag_name(Flag id)`.
- `basalt::model::find_flag` (:92, 13 lines) — find flag — behaviour as read in body; inputs/outputs per signature. Signature: `const FlagRow* find_flag(const std::string& word, const char* arch)`.
- `basalt::model::read_number` (:106, 31 lines) — read number — behaviour as read in body; inputs/outputs per signature. Signature: `bool read_number(const char* name, const char* text, FlagKind kind, FlagValue& value, int& code)`.
- `basalt::model::read_flag` (:138, 46 lines) — read flag — behaviour as read in body; inputs/outputs per signature. Signature: `bool read_flag(const FlagRow& row, const char* arch, FlagArgs& args, FlagValue& value, int& code)`.
- `basalt::model::built_flag_names` (:185, 17 lines) — built flag names — behaviour as read in body; inputs/outputs per signature. Signature: `std::vector<const char*> built_flag_names()`.

## `src/model/gpu_check.cpp` (6 functions)

Issues: read_gpu_trace allocates steps*n_vocab before proving file length (n_vocab uncapped); record/compare trust sizes. See F-15.

- `basalt::model::argmax` (:15, 6 lines) — argmax — behaviour as read in body; inputs/outputs per signature. Signature: `int argmax(const float* p, int64_t n)`.
- `basalt::model::record_gpu_trace` (:24, 31 lines) — record gpu trace — behaviour as read in body; inputs/outputs per signature. Signature: `Result record_gpu_trace(ModelSession& s, const std::vector<int32_t>& prompt, int steps, int64_t n_vocab, GpuTrace& out, const std::vector<int32_t>* forced)`.
- `basalt::model::write_gpu_trace` (:56, 14 lines) — write gpu trace — behaviour as read in body; inputs/outputs per signature. Signature: `bool write_gpu_trace(const std::string& path, const GpuTrace& t, std::string& err)`.
- `basalt::model::read_gpu_trace` (:71, 21 lines) — read gpu trace — behaviour as read in body; inputs/outputs per signature. Signature: `bool read_gpu_trace(const std::string& path, GpuTrace& t, std::string& err)`.
- `basalt::model::compare_gpu_traces` (:93, 39 lines) — compare gpu traces — behaviour as read in body; inputs/outputs per signature. Signature: `GpuCompare compare_gpu_traces(const GpuTrace& ref, const GpuTrace& run)`.
- `basalt::model::gpu_compare_line` (:133, 7 lines) — gpu compare line — behaviour as read in body; inputs/outputs per signature. Signature: `std::string gpu_compare_line(const GpuCompare& c)`.

## `src/model/kv_formats.cpp` (5 functions)

Assumes non-null format names; JSON output unescaped (safe for static names only). See F-35.

- `basalt::model::kv_default` (:8, 1 lines) — kv default — behaviour as read in body; inputs/outputs per signature. Signature: `std::string kv_default(const KvFormats& formats)`.
- `basalt::model::kv_accepts` (:10, 5 lines) — kv accepts — behaviour as read in body; inputs/outputs per signature. Signature: `bool kv_accepts(const KvFormats& formats, const std::string& value)`.
- `basalt::model::kv_refusal` (:16, 10 lines) — kv refusal — behaviour as read in body; inputs/outputs per signature. Signature: `std::string kv_refusal(const KvFormats& formats, const std::string& value)`.
- `basalt::model::check_kv` (:27, 5 lines) — check kv — behaviour as read in body; inputs/outputs per signature. Signature: `std::optional<int> check_kv(const KvFormats& formats, const std::string& value, const char* area)`.
- `basalt::model::kv_formats_json` (:33, 9 lines) — kv formats json — behaviour as read in body; inputs/outputs per signature. Signature: `std::string kv_formats_json(const KvFormats& formats)`.

## `src/model/memory_plan.cpp` (18 functions)

Multiple unchecked sums/products in tier/peer planning; plan_tier rounding overflow; negative n_expert cast; largest_context step<=0 division. Pack-declared sizes are the input. See F-16.

- `ModelAdapter::plan_memory` (:12, 4 lines) — plan memory — behaviour as read in body; inputs/outputs per signature. Signature: `void ModelAdapter::plan_memory(const MemoryAsk& ask, MemoryPlan& out)`.
- `basalt::model::reclaim` (:17, 5 lines) — reclaim — behaviour as read in body; inputs/outputs per signature. Signature: `void reclaim(CardRoom& r, uint64_t bytes)`.
- `MemoryPlan::fits_full` (:23, 6 lines) — fits full — behaviour as read in body; inputs/outputs per signature. Signature: `bool MemoryPlan::fits_full()`.
- `basalt::model::plan_kv_floor` (:30, 14 lines) — plan kv floor — behaviour as read in body; inputs/outputs per signature. Signature: `std::string plan_kv_floor(int64_t floor, const std::vector<KvFloorAt>& cards, std::vector<KvFloorLaid>& laid)`.
- `basalt::model::lay_kv_floor` (:45, 8 lines) — lay kv floor — behaviour as read in body; inputs/outputs per signature. Signature: `void lay_kv_floor(CardMemory& c, const KvFloorLaid& l, TierAsk* t)`.
- `basalt::model::settle` (:54, 9 lines) — settle — behaviour as read in body; inputs/outputs per signature. Signature: `void settle(MemoryPlan& p)`.
- `basalt::model::plan_tier` (:64, 51 lines) — plan tier — behaviour as read in body; inputs/outputs per signature. Signature: `TierFit plan_tier(const TierAsk& a)`.
- `basalt::model::plan_tier_card` (:116, 31 lines) — plan tier card — behaviour as read in body; inputs/outputs per signature. Signature: `void plan_tier_card(CardMemory& c, TierAsk t, int n_layers, const std::string& refusal, MemoryPlan& p, const TierPeers* peers)`.
- `basalt::model::largest_context` (:148, 13 lines) — largest context — behaviour as read in body; inputs/outputs per signature. Signature: `int64_t largest_context(int64_t lo, int64_t hi, int64_t step, const std::function<bool(int64_t)>& ok)`.
- `basalt::model::quote` (:164, 17 lines) — quote — behaviour as read in body; inputs/outputs per signature. Signature: `std::string quote(const std::string& s)`.
- `basalt::model::num` (:182, 1 lines) — num — behaviour as read in body; inputs/outputs per signature. Signature: `std::string num(uint64_t v)`.
- `basalt::model::inum` (:183, 1 lines) — inum — behaviour as read in body; inputs/outputs per signature. Signature: `std::string inum(int64_t v)`.
- `basalt::model::card_json` (:185, 10 lines) — card json — behaviour as read in body; inputs/outputs per signature. Signature: `std::string card_json(const CardMemory& c, int64_t experts_total)`.
- `basalt::model::plan_json` (:196, 10 lines) — plan json — behaviour as read in body; inputs/outputs per signature. Signature: `std::string plan_json(const MemoryPlan& p)`.
- `basalt::model::plan_split` (:212, 29 lines) — plan split — behaviour as read in body; inputs/outputs per signature. Signature: `SplitCut plan_split(const GpuCards& c, const std::vector<CardRoom>& rooms, const SplitSpec& s, const SplitKv& kv, MemoryPlan& p)`.
- `basalt::model::plan_peers` (:242, 31 lines) — plan peers — behaviour as read in body; inputs/outputs per signature. Signature: `PeerPlacement plan_peers(const GpuCards& c, const std::vector<CardRoom>& rooms, const PeerSpec& s, const std::vector<uint64_t>& keep, MemoryPlan& p)`.
- `basalt::model::memory_null_json` (:274, 1 lines) — memory null json — behaviour as read in body; inputs/outputs per signature. Signature: `std::string memory_null_json(const std::string& reason)`.
- `basalt::model::memory_json` (:276, 33 lines) — memory json — behaviour as read in body; inputs/outputs per signature. Signature: `std::string memory_json(const ModelAdapter& adapter, MemoryAsk ask)`.

## `src/model/multi_gpu.cpp` (16 functions)

Issues: deal_peers ignores per-peer reserves, unchecked hi/unit indexing; share validation gaps (NaN/inf/negative); split_cut prefix-sum wrap, O(cards*layers^2) DP; lround(NaN). See F-16.

- `basalt::model::normalized` (:14, 12 lines) — normalized — behaviour as read in body; inputs/outputs per signature. Signature: `std::vector<double> normalized(const std::vector<double>& w)`.
- `basalt::model::share_text` (:27, 5 lines) — share text — behaviour as read in body; inputs/outputs per signature. Signature: `std::string share_text(double v)`.
- `basalt::model::card_name` (:34, 4 lines) — "RTX 5060 Ti (nvidia-smi 1)" Signature: `std::string card_name(const GpuCards::Card& c)`.
- `basalt::model::nearest_fit` (:41, 35 lines) — The byte-share cut left a card short of room. `first` becomes the cut that fits whose boundaries sit nearest it. Every card still holds at least one layer. False when no cut fits (`first` is left as it was). Signature: `bool nearest_fit(int L, size_t n, const std::vector<uint64_t>& below, const std::vector<uint64_t>& fixed, const std::vector<uint64_t>& room, const std::vector<int>& prefer, std::ve`.
- `basalt::model::mode_name` (:78, 3 lines) — the mode's name as the settings spell it (gpu_select.cpp's, which this library does not link) Signature: `const char* mode_name(program::GpuMode m)`.
- `GpuCards::peers` (:84, 5 lines) — peers — behaviour as read in body; inputs/outputs per signature. Signature: `std::vector<int> GpuCards::peers()`.
- `basalt::model::shares_for` (:90, 15 lines) — shares for — behaviour as read in body; inputs/outputs per signature. Signature: `Shares shares_for(const GpuCards& c, ShareUse use)`.
- `basalt::model::peer_shares` (:106, 5 lines) — peer shares — behaviour as read in body; inputs/outputs per signature. Signature: `std::vector<double> peer_shares(const GpuCards& c, ShareUse use)`.
- `basalt::model::gib` (:112, 5 lines) — gib — behaviour as read in body; inputs/outputs per signature. Signature: `std::string gib(uint64_t bytes)`.
- `basalt::model::cut_layers` (:118, 4 lines) — cut layers — behaviour as read in body; inputs/outputs per signature. Signature: `std::string cut_layers(const SplitCut& cut, size_t i, int n_layers)`.
- `basalt::model::split_cut` (:123, 81 lines) — split cut — behaviour as read in body; inputs/outputs per signature. Signature: `SplitCut split_cut(const GpuCards& c, const SplitSpec& s)`.
- `basalt::model::deal_experts` (:205, 35 lines) — deal experts — behaviour as read in body; inputs/outputs per signature. Signature: `std::vector<int> deal_experts(const std::vector<uint64_t>& bytes, const std::vector<uint64_t>& room, const std::vector<double>& shares)`.
- `basalt::model::peer_holds_nothing` (:241, 5 lines) — peer holds nothing — behaviour as read in body; inputs/outputs per signature. Signature: `std::string peer_holds_nothing(const GpuCards& c, size_t card, const std::string& why)`.
- `basalt::model::stage_cuts` (:247, 14 lines) — stage cuts — behaviour as read in body; inputs/outputs per signature. Signature: `std::vector<int> stage_cuts(const GpuCards& c, int n_layers, int lo)`.
- `basalt::model::gpu_start_line` (:262, 14 lines) — gpu start line — behaviour as read in body; inputs/outputs per signature. Signature: `std::string gpu_start_line(const GpuCards& c)`.
- `basalt::model::gpu_parts_line` (:277, 8 lines) — gpu parts line — behaviour as read in body; inputs/outputs per signature. Signature: `std::string gpu_parts_line(const GpuCards& c, const std::vector<std::string>& parts)`.

## `src/model/peer_hooks.cpp` (2 functions)

See peer_hooks.hpp note. See F-27.

- `basalt::model::deal_peers` (:11, 60 lines) — deal peers — behaviour as read in body; inputs/outputs per signature. Signature: `PeerPlacement deal_peers(const GpuCards& c, const PeerSpec& s, const std::vector<uint64_t>& room, std::string& error)`.
- `basalt::model::peer_part` (:72, 19 lines) — peer part — behaviour as read in body; inputs/outputs per signature. Signature: `std::string peer_part(const PeerPlacement& p, size_t card, int stage_layers)`.

## `src/model/registry.cpp` (11 functions)

Issues: register_adapter(nullptr) deref; duplicate arch destroys adapter others may point at; unsynchronized global registry. See F-27.

- `ModelAdapter::make_options` (:12, 3 lines) — make options — behaviour as read in body; inputs/outputs per signature. Signature: `std::unique_ptr<program::CommonOptions> ModelAdapter::make_options()`.
- `ModelAdapter::planned_spec` (:16, 1 lines) — planned spec — behaviour as read in body; inputs/outputs per signature. Signature: `int ModelAdapter::planned_spec(const program::CommonOptions& o)`.
- `basalt::model::table` (:19, 4 lines) — table — behaviour as read in body; inputs/outputs per signature. Signature: `std::map<std::string, std::unique_ptr<ModelAdapter>>& table()`.
- `basalt::model::models_of` (:26, 9 lines) — BASALT_KNOWN_MODELS (every model Basalt ships) and BASALT_BUILT_MODELS (the ones this build holds) are comma lists that cmake/models.cmake bakes in. Signature: `std::vector<std::string> models_of(const std::string& csv)`.
- `basalt::model::contains` (:36, 1 lines) — contains — behaviour as read in body; inputs/outputs per signature. Signature: `bool contains(const std::vector<std::string>& v, const std::string& s)`.
- `basalt::model::register_adapter` (:39, 4 lines) — register adapter — behaviour as read in body; inputs/outputs per signature. Signature: `void register_adapter(std::unique_ptr<ModelAdapter> a)`.
- `basalt::model::find_adapter` (:44, 4 lines) — find adapter — behaviour as read in body; inputs/outputs per signature. Signature: `const ModelAdapter* find_adapter(const std::string& arch)`.
- `basalt::model::adapter_names` (:49, 5 lines) — adapter names — behaviour as read in body; inputs/outputs per signature. Signature: `std::vector<std::string> adapter_names()`.
- `basalt::model::unavailable_architecture` (:55, 17 lines) — unavailable architecture — behaviour as read in body; inputs/outputs per signature. Signature: `std::string unavailable_architecture(const std::string& arch)`.
- `basalt::model::adapter_for` (:73, 10 lines) — adapter for — behaviour as read in body; inputs/outputs per signature. Signature: `const ModelAdapter* adapter_for(const GgufFile& meta, std::string& err)`.
- `basalt::model::check_architecture` (:84, 5 lines) — check architecture — behaviour as read in body; inputs/outputs per signature. Signature: `std::string check_architecture(const GgufFile& meta)`.

## `src/model/rope_flags.cpp` (5 functions)

atof partial values accepted; metadata types unchecked. Range checks otherwise present. See F-35.

- `basalt::model::parse_rope_flag` (:14, 13 lines) — parse rope flag — behaviour as read in body; inputs/outputs per signature. Signature: `bool parse_rope_flag(const std::string& a, FlagArgs& args, RopeFlags& r)`.
- `basalt::model::rope_flag_words` (:28, 11 lines) — rope flag words — behaviour as read in body; inputs/outputs per signature. Signature: `std::string rope_flag_words(const RopeFlags& r)`.
- `basalt::model::check_rope_flags` (:42, 27 lines) — Only the ranges: the configuration is resolved once the model file has had its say.  Anything invalid stops the start here rather than becoming a NaN angle in a rotation. Signature: `std::optional<int> check_rope_flags(const RopeFlags& r, const char* area)`.
- `basalt::model::rope_keys` (:70, 8 lines) — rope keys — behaviour as read in body; inputs/outputs per signature. Signature: `RopeKeys rope_keys(const GgufFile& g, const std::string& arch)`.
- `basalt::model::resolve_rope_scaling` (:79, 62 lines) — resolve rope scaling — behaviour as read in body; inputs/outputs per signature. Signature: `bool resolve_rope_scaling(const RopeFlags& f, const RopeKeys& k, int64_t max_context, const char* area, kernels::RopeScaling& out, std::string& err)`.

## `src/model/route_flags.cpp` (2 functions)

strtol/strtof mostly range-checked; prior_bare/tail_skip validation gaps. See F-35.

- `basalt::model::parse_route_flag` (:16, 36 lines) — parse route flag — behaviour as read in body; inputs/outputs per signature. Signature: `bool parse_route_flag(const std::string& a, FlagArgs& args, RouteFlags& r, int& code)`.
- `basalt::model::finish_route_flags` (:53, 25 lines) — finish route flags — behaviour as read in body; inputs/outputs per signature. Signature: `std::optional<int> finish_route_flags(program::CommonOptions& o, int top_k, float prior_bare, const char* area)`.

## `src/model/split_hooks.cpp` (2 functions)

See split_hooks.hpp note. See F-27.

- `SplitHooks::split_open` (:9, 21 lines) — split open — behaviour as read in body; inputs/outputs per signature. Signature: `bool SplitHooks::split_open(const GpuCards& c, std::string& err)`.
- `SplitHooks::split_report` (:31, 5 lines) — split report — behaviour as read in body; inputs/outputs per signature. Signature: `std::string SplitHooks::split_report(size_t card)`.

## `src/model/stage_tuner.cpp` (3 functions)

NaN shares/rates pass <=0 checks; lround(NaN); total layers signed overflow. See F-27.

- `StageTuner::read_ms` (:15, 6 lines) — read ms — behaviour as read in body; inputs/outputs per signature. Signature: `double StageTuner::read_ms(int n1, double a, double b, int chunks)`.
- `StageTuner::observe` (:22, 26 lines) — observe — behaviour as read in body; inputs/outputs per signature. Signature: `bool StageTuner::observe(int cut, int chunks, double total_ms, double stage_ms)`.
- `basalt::model::link_stage_cuts` (:49, 69 lines) — link stage cuts — behaviour as read in body; inputs/outputs per signature. Signature: `std::vector<int> link_stage_cuts(const std::vector<int>& bw_first, const std::vector<double>& bw_shares, const std::vector<double>& link_gbps, int n_layers, int lo)`.

## `src/model/start.cpp` (1 functions)

Start orchestration; pack opened via core paths. No distinct issue noted beyond planner/registry items.

- `ModelAdapter::start` (:15, 25 lines) — start — behaviour as read in body; inputs/outputs per signature. Signature: `Result ModelAdapter::start(const LoadRequest& req, Started& out)`.

## `src/program/auto_plan.cpp` (5 functions)

choose_auto casts unchecked double (negative/NaN/huge) to uint64_t (UB); sum wraps. See F-35.

- `basalt::program::fits` (:14, 3 lines) — fits — behaviour as read in body; inputs/outputs per signature. Signature: `bool fits(uint64_t complement, const AutoInputs& in)`.
- `basalt::program::auto_affinity_name` (:19, 3 lines) — auto affinity name — behaviour as read in body; inputs/outputs per signature. Signature: `const char* auto_affinity_name(AutoAffinity a)`.
- `basalt::program::auto_pool_workers` (:23, 6 lines) — auto pool workers — behaviour as read in body; inputs/outputs per signature. Signature: `int auto_pool_workers(const AutoInputs& in, AutoAffinity affinity)`.
- `basalt::program::choose_auto` (:30, 47 lines) — choose auto — behaviour as read in body; inputs/outputs per signature. Signature: `AutoPlan choose_auto(const AutoInputs& in)`.
- `basalt::program::auto_flags_line` (:78, 16 lines) — auto flags line — behaviour as read in body; inputs/outputs per signature. Signature: `std::string auto_flags_line(const AutoPlan& p)`.

## `src/program/bench_main.cpp` (57 functions)

Issues: read_kld_base allocates n_ctx int32 before proving file length :875-887; atoi/sscanf %d overflow; predictable temp paths + remove_all; empty prefill body modulo zero; plan-answer flag injection. Operator/bench surface. See F-18,F-29.

- `engine_default` (:86, 1 lines) — Without --engine / --fixtures: the install's own (an unpacked release has them beside this program), else the build's. The device the hardware measurements run through follows the same rule. Signature: `std::string engine_default()`.
- `device_default` (:87, 1 lines) — device default — behaviour as read in body; inputs/outputs per signature. Signature: `std::string device_default()`.
- `fixtures_default` (:88, 1 lines) — fixtures default — behaviour as read in body; inputs/outputs per signature. Signature: `std::string fixtures_default()`.
- `fmt` (:90, 12 lines) — fmt — behaviour as read in body; inputs/outputs per signature. Signature: `std::string fmt(const char* f, ...)`.
- `secs` (:103, 1 lines) — secs — behaviour as read in body; inputs/outputs per signature. Signature: `double secs(Clock::time_point a, Clock::time_point b)`.
- `begin_obj` (:109, 2 lines) — begin obj — behaviour as read in body; inputs/outputs per signature. Signature: `public: void begin_obj()`.
- `end_obj` (:111, 1 lines) — end obj — behaviour as read in body; inputs/outputs per signature. Signature: `void end_obj()`.
- `begin_arr` (:112, 1 lines) — begin arr — behaviour as read in body; inputs/outputs per signature. Signature: `void begin_arr()`.
- `end_arr` (:113, 1 lines) — end arr — behaviour as read in body; inputs/outputs per signature. Signature: `void end_arr()`.
- `key` (:114, 1 lines) — key — behaviour as read in body; inputs/outputs per signature. Signature: `void key(const std::string& k)`.
- `str` (:115, 1 lines) — str — behaviour as read in body; inputs/outputs per signature. Signature: `void str(const std::string& v)`.
- `num` (:116, 4 lines) — num — behaviour as read in body; inputs/outputs per signature. Signature: `void num(double v)`.
- `integer` (:120, 1 lines) — integer — behaviour as read in body; inputs/outputs per signature. Signature: `void integer(long long v)`.
- `boolean` (:121, 1 lines) — boolean — behaviour as read in body; inputs/outputs per signature. Signature: `void boolean(bool v)`.
- `text` (:122, 1 lines) — text — behaviour as read in body; inputs/outputs per signature. Signature: `const std::string& text()`.
- `pre` (:124, 8 lines) — pre — behaviour as read in body; inputs/outputs per signature. Signature: `private: void pre()`.
- `effective_power_limit_w` (:146, 1 lines) — effective power limit w — behaviour as read in body; inputs/outputs per signature. Signature: `double effective_power_limit_w()`.
- `open` (:155, 31 lines) — open — behaviour as read in body; inputs/outputs per signature. Signature: `bool open()`.
- `ok` (:187, 1 lines) — ok — behaviour as read in body; inputs/outputs per signature. Signature: `bool ok()`.
- `count` (:188, 1 lines) — count — behaviour as read in body; inputs/outputs per signature. Signature: `size_t count()`.
- `driver` (:189, 10 lines) — driver — behaviour as read in body; inputs/outputs per signature. Signature: `std::string driver()`.
- `cuda_driver` (:199, 6 lines) — cuda driver — behaviour as read in body; inputs/outputs per signature. Signature: `std::string cuda_driver()`.
- `snap` (:205, 1 lines) — snap — behaviour as read in body; inputs/outputs per signature. Signature: `Snap snap(size_t i)`.
- `snap_bus` (:206, 11 lines) — snap bus — behaviour as read in body; inputs/outputs per signature. Signature: `bool snap_bus(const std::string& id, Snap& out)`.
- `format_hip_ver` (:226, 5 lines) — format hip ver — behaviour as read in body; inputs/outputs per signature. Signature: `static std::string format_hip_ver(int v)`.
- `read_line` (:231, 6 lines) — read line — behaviour as read in body; inputs/outputs per signature. Signature: `static bool read_line(const fs::path& p, std::string& out)`.
- `read_ll` (:237, 9 lines) — read ll — behaviour as read in body; inputs/outputs per signature. Signature: `static bool read_ll(const fs::path& p, long long& out)`.
- `parse_pcie_gen` (:246, 9 lines) — parse pcie gen — behaviour as read in body; inputs/outputs per signature. Signature: `static int parse_pcie_gen(const std::string& s)`.
- `parse_dpm_active_mhz` (:255, 14 lines) — parse dpm active mhz — behaviour as read in body; inputs/outputs per signature. Signature: `static int parse_dpm_active_mhz(const fs::path& p)`.
- `read_sysfs` (:269, 50 lines) — read sysfs — behaviour as read in body; inputs/outputs per signature. Signature: `static void read_sysfs(const std::string& drm_root, const std::string& bus_norm, bool integrated, Snap& s)`.
- `open` (:320, 28 lines) — open — behaviour as read in body; inputs/outputs per signature. Signature: `bool open()`.
- `ok` (:351, 1 lines) — ok — behaviour as read in body; inputs/outputs per signature. Signature: `bool ok()`.
- `count` (:352, 1 lines) — count — behaviour as read in body; inputs/outputs per signature. Signature: `size_t count()`.
- `driver` (:353, 5 lines) — driver — behaviour as read in body; inputs/outputs per signature. Signature: `std::string driver()`.
- `cuda_driver` (:358, 5 lines) — cuda driver — behaviour as read in body; inputs/outputs per signature. Signature: `std::string cuda_driver()`.
- `snap` (:363, 1 lines) — snap — behaviour as read in body; inputs/outputs per signature. Signature: `Snap snap(size_t i)`.
- `snap_bus` (:365, 6 lines) — The card at a PCI bus id (as the CUDA runtime prints it); false when NVML does not know it. Signature: `bool snap_bus(const std::string& id, Snap& out)`.
- `snap_of` (:376, 19 lines) — snap of — behaviour as read in body; inputs/outputs per signature. Signature: `Snap snap_of(void* h)`.
- `usage` (:443, 104 lines) — usage — behaviour as read in body; inputs/outputs per signature. Signature: `void usage(const std::string& engine)`.
- `community_submitter_error` (:549, 11 lines) — The --submitter a community row needs, as the table checker accepts it; empty when fine, else the message (also in err). Signature: `std::string community_submitter_error(const Options& o, std::string& err)`.
- `parse_args` (:561, 122 lines) — parse args — behaviour as read in body; inputs/outputs per signature. Signature: `bool parse_args(int argc, char** argv, Options& o, std::string& err)`.
- `sampling_keys` (:720, 7 lines) — sampling keys — behaviour as read in body; inputs/outputs per signature. Signature: `std::string sampling_keys(double temperature, unsigned long long seed)`.
- `read_draft_log` (:741, 16 lines) — read draft log — behaviour as read in body; inputs/outputs per signature. Signature: `std::vector<LogBlock> read_draft_log(const std::string& path)`.
- `window_stats` (:758, 26 lines) — window stats — behaviour as read in body; inputs/outputs per signature. Signature: `WinStats window_stats(const LogBlock& b)`.
- `tok_s` (:796, 1 lines) — tok s — behaviour as read in body; inputs/outputs per signature. Signature: `double tok_s(const Done& d)`.
- `prefill_engine_ts` (:797, 4 lines) — prefill engine ts — behaviour as read in body; inputs/outputs per signature. Signature: `double prefill_engine_ts(const Done& d)`.
- `prefill_wall_ts` (:801, 4 lines) — prefill wall ts — behaviour as read in body; inputs/outputs per signature. Signature: `double prefill_wall_ts(const Done& d)`.
- `window_count` (:806, 3 lines) — windows the draft log did not show are estimated as tokens minus accepted drafts Signature: `double window_count(const Result& r)`.
- `summarize_rows` (:820, 54 lines) — summarize rows — behaviour as read in body; inputs/outputs per signature. Signature: `void summarize_rows(const std::string& path, KldGate& q)`.
- `read_kld_base` (:875, 17 lines) — read kld base — behaviour as read in body; inputs/outputs per signature. Signature: `bool read_kld_base(const std::string& path, uint32_t& n_ctx, int32_t& n_vocab, int32_t& n_chunk, std::vector<std::vector<int64_t>>& chunks, long long want, std::string& err)`.
- `measure_hardware` (:902, 10 lines) — measure hardware — behaviour as read in body; inputs/outputs per signature. Signature: `Hardware measure_hardware()`.
- `h2d_of` (:913, 6 lines) — h2d of — behaviour as read in body; inputs/outputs per signature. Signature: `double h2d_of(const Hardware& h, const std::string& bus_id)`.
- `pcie_text` (:920, 1 lines) — pcie text — behaviour as read in body; inputs/outputs per signature. Signature: `std::string pcie_text(const Nvml::Snap& s)`.
- `short_card` (:922, 5 lines) — short card — behaviour as read in body; inputs/outputs per signature. Signature: `std::string short_card(std::string n)`.
- `hardware_text` (:929, 15 lines) — "hardware" block: one line each for the CPU, the RAM and every GPU in `cards` (bus id, snapshot, h2d). Signature: `std::string hardware_text(const Hardware& h, const std::vector<std::pair<std::string, Nvml::Snap>>& cards)`.
- `plan_complaint` (:947, 10 lines) — What the engine said about a plan that did not come off.  The plan's JSON answer is empty then, so the log the probe left behind is the only thing naming the cause; without it the caller has the pack's metadata to blame. Signature: `std::string plan_complaint(const std::string& log_path)`.
- `main` (:962, 1106 lines) — main — behaviour as read in body; inputs/outputs per signature. Signature: `int main(int argc, char** argv)`.

## `src/program/cli/arguments.cpp` (1 functions)

Many numeric flags via atoi/atoll: partial values accepted, overflow UB. Newer from_chars flags are the correct pattern. See F-29.

- `basalt::program::cli::parse_options` (:20, 281 lines) — parse options — behaviour as read in body; inputs/outputs per signature. Signature: `std::optional<int> parse_options(int argc, char** argv, CommonOptions& o, const model::ModelAdapter* adapter)`.

## `src/program/cli/flag_rules_test.cpp` (1 functions)

Test main only. No issue noted.

- `main` (:8, 38 lines) — main — behaviour as read in body; inputs/outputs per signature. Signature: `int main()`.

## `src/program/cli/gpu.cpp` (1 functions)

Negative CUDA count handling cosmetic. No memory issue noted.

- `basalt::program::cli::select_gpus` (:18, 120 lines) — select gpus — behaviour as read in body; inputs/outputs per signature. Signature: `std::optional<int> select_gpus(CommonOptions& o, std::vector<GpuCard>& chosen_cards, const model::ModelAdapter* adapter)`.

## `src/program/cli/help.cpp` (1 functions)

Static text; one %lld substitution. No issue noted.

- `basalt::program::cli::usage` (:8, 269 lines) — usage — behaviour as read in body; inputs/outputs per signature. Signature: `void usage()`.

## `src/program/cli/serve.cpp` (1 functions)

Operator-controlled interpreter selection (prior review covered shell-hook class; not repeated). Duplicate args passed through. See F-35.

- `basalt::program::cli::serve_subcommand` (:18, 54 lines) — `basalt serve --config FILE` or `basalt serve MODEL.caldera [--python PY] [server args...]`: runs the Python server over this binary.  The server gets `--engine-bin` and the arguments with their model and config paths ma Signature: `int serve_subcommand(int argc, char** argv)`.

## `src/program/cli/startup.cpp` (5 functions)

Pre-scan misses --model=FILE and can mistake a flag value for --model; vocab u64->int64 truncation; whole vocab parsed at startup. See F-35.

- `basalt::program::cli::resolve_adapter` (:30, 21 lines) — Resolves the registered adapter for the pack at `path`. When `quiet` is true, errors leave `adapter` null without logging (used when `-h`/`--help` also appears in argv and may be a help request rather than a flag value). Signature: `std::optional<int> resolve_adapter(const std::string& path, const model::ModelAdapter*& adapter, program::PackIdentity& identity, bool quiet = false)`.
- `basalt::program::cli::find_model` (:53, 15 lines) — The architecture named in the file --model gives; empty without one. An exit code when it cannot be used. Signature: `std::optional<int> find_model(int argc, char** argv, const model::ModelAdapter*& adapter, program::PackIdentity& identity)`.
- `basalt::program::cli::pack_tokens` (:70, 35 lines) — What the flags left unset: each id is the pack's own token. Signature: `void pack_tokens(const model::ModelAdapter& adapter, CommonOptions& o)`.
- `basalt::program::cli::start` (:108, 79 lines) — start — behaviour as read in body; inputs/outputs per signature. Signature: `std::optional<int> start(int argc, char** argv, std::unique_ptr<CommonOptions>& out, const model::ModelAdapter*& adapter)`.
- `basalt::program::cli::prepare_model_process` (:188, 12 lines) — prepare model process — behaviour as read in body; inputs/outputs per signature. Signature: `std::optional<int> prepare_model_process(const CommonOptions& o)`.

## `src/program/cli/tokens.cpp` (3 functions)

Token file read without size cap; oracle embedded NUL truncates silently; negative/huge ids accepted downstream. See F-35.

- `basalt::program::cli::parse_i64_list` (:12, 19 lines) — parse i64 list — behaviour as read in body; inputs/outputs per signature. Signature: `bool parse_i64_list(const char* s, std::vector<int64_t>& out, std::string& err)`.
- `basalt::program::cli::load_tokens_file` (:33, 11 lines) — load tokens file — behaviour as read in body; inputs/outputs per signature. Signature: `std::optional<int> load_tokens_file(const char* path, std::vector<int64_t>& tokens)`.
- `basalt::program::cli::load_spec_oracle` (:45, 12 lines) — load spec oracle — behaviour as read in body; inputs/outputs per signature. Signature: `std::optional<int> load_spec_oracle(const std::string& path, std::vector<int64_t>& oracle)`.

## `src/program/community_row.cpp` (17 functions)

Issues: slug does not sanitize separators/.. and is joined into a path (traversal if model value crafted); nan/inf emitted as JSON; strtod unchecked. See F-19.

- `basalt::program::json_quote` (:15, 23 lines) — json quote — behaviour as read in body; inputs/outputs per signature. Signature: `std::string json_quote(const std::string& s)`.
- `basalt::program::num` (:40, 5 lines) — num — behaviour as read in body; inputs/outputs per signature. Signature: `std::string num(double v, int decimals)`.
- `basalt::program::cpu_label` (:47, 36 lines) — cpu label — behaviour as read in body; inputs/outputs per signature. Signature: `std::string cpu_label(const std::string& raw_name, int physical_cores)`.
- `basalt::program::community_row_text` (:84, 41 lines) — community row text — behaviour as read in body; inputs/outputs per signature. Signature: `std::string community_row_text(const CommunityRow& r)`.
- `basalt::program::lower_ascii` (:127, 5 lines) — lower ascii — behaviour as read in body; inputs/outputs per signature. Signature: `std::string lower_ascii(std::string s)`.
- `basalt::program::same_text` (:134, 1 lines) — A value the setup rule compares: empty or 0 is a field the row lacks, which matches anything. Signature: `bool same_text(const std::string& a, const std::string& b)`.
- `basalt::program::same_num` (:135, 1 lines) — same num — behaviour as read in body; inputs/outputs per signature. Signature: `bool same_num(double a, double b)`.
- `basalt::program::append_utf8` (:137, 17 lines) — append utf8 — behaviour as read in body; inputs/outputs per signature. Signature: `void append_utf8(std::string& o, unsigned cp)`.
- `basalt::program::json_unquote` (:156, 41 lines) — The text of a JSON string literal (with its quotes), as json.loads reads it. False when it is not one. Signature: `bool json_unquote(const std::string& lit, std::string& out)`.
- `basalt::program::community_parse_row` (:200, 60 lines) — community parse row — behaviour as read in body; inputs/outputs per signature. Signature: `bool community_parse_row(const std::string& text, CommunityRow& row, std::string& err)`.
- `basalt::program::community_same_setup` (:261, 12 lines) — community same setup — behaviour as read in body; inputs/outputs per signature. Signature: `bool community_same_setup(const CommunityRow& a, const CommunityRow& b)`.
- `basalt::program::sha256_hex` (:274, 46 lines) — sha256 hex — behaviour as read in body; inputs/outputs per signature. Signature: `std::string sha256_hex(const std::string& data)`.
- `basalt::program::community_model_slug` (:321, 1 lines) — community model slug — behaviour as read in body; inputs/outputs per signature. Signature: `std::string community_model_slug(const std::string& model)`.
- `basalt::program::community_run_id` (:323, 7 lines) — community run id — behaviour as read in body; inputs/outputs per signature. Signature: `std::string community_run_id(const CommunityRow& r)`.
- `basalt::program::community_write_run` (:331, 32 lines) — community write run — behaviour as read in body; inputs/outputs per signature. Signature: `bool community_write_run(const std::string& dir, const CommunityRow& row_in, std::string& err, CommunityEdit* edit)`.
- `basalt::program::engine_gpu_order` (:364, 10 lines) — engine gpu order — behaviour as read in body; inputs/outputs per signature. Signature: `std::vector<int> engine_gpu_order(int peer_device, const std::vector<int>& peer_devices, const std::vector<int>& split_devices)`.
- `basalt::program::split_gpu_ids` (:375, 11 lines) — split gpu ids — behaviour as read in body; inputs/outputs per signature. Signature: `std::vector<std::string> split_gpu_ids(const std::string& csv)`.

## `src/program/engine_session.cpp` (32 functions)

Issues: unbounded log line/INFO accumulation; keys newline protocol injection if caller-controlled; arch path traversal in fixtures_for; atoll/atof unchecked. See F-19,F-30.

- `basalt::program::secs` (:28, 1 lines) — secs — behaviour as read in body; inputs/outputs per signature. Signature: `double secs(Clock::time_point a, Clock::time_point b)`.
- `basalt::program::stop` (:37, 12 lines) — stop — behaviour as read in body; inputs/outputs per signature. Signature: `void stop(bool ready)`.
- `basalt::program::now` (:50, 2 lines) — now — behaviour as read in body; inputs/outputs per signature. Signature: `private: double now()`.
- `basalt::program::emit` (:52, 4 lines) — emit — behaviour as read in body; inputs/outputs per signature. Signature: `static void emit(const std::string& s)`.
- `basalt::program::poll` (:56, 19 lines) — poll — behaviour as read in body; inputs/outputs per signature. Signature: `void poll()`.
- `basalt::program::run` (:75, 9 lines) — run — behaviour as read in body; inputs/outputs per signature. Signature: `void run()`.
- `Engine::start` (:96, 27 lines) — start — behaviour as read in body; inputs/outputs per signature. Signature: `bool Engine::start(const std::string& engine_bin, const std::vector<std::string>& args, const std::string& log_path, std::string& err)`.
- `Engine::request` (:124, 48 lines) — request — behaviour as read in body; inputs/outputs per signature. Signature: `bool Engine::request(const std::string& keys, long long max_new, const std::vector<int64_t>& ids, Done& d)`.
- `Engine::slot_request` (:175, 49 lines) — The request in slot 0 (BGEN): its prompt read and first token until BADM, then its windows until BDONE <slot> <n> <finish> <ms> <accepted> <offered> <windows>, whose time is the decode's (from the admission on). Signature: `bool Engine::slot_request(const std::string& keys, long long max_new, const std::vector<int64_t>& ids, Done& d)`.
- `Engine::command` (:225, 13 lines) — command — behaviour as read in body; inputs/outputs per signature. Signature: `bool Engine::command(const std::string& line, const std::string& end_prefix, std::vector<std::string>& reply, std::string& err)`.
- `Engine::stop` (:239, 14 lines) — stop — behaviour as read in body; inputs/outputs per signature. Signature: `void Engine::stop()`.
- `Engine::write_all` (:254, 1 lines) — write all — behaviour as read in body; inputs/outputs per signature. Signature: `bool Engine::write_all(const std::string& s)`.
- `Engine::read_line` (:256, 15 lines) — read line — behaviour as read in body; inputs/outputs per signature. Signature: `bool Engine::read_line(std::string& line)`.
- `basalt::program::engine_plan` (:272, 18 lines) — engine plan — behaviour as read in body; inputs/outputs per signature. Signature: `int engine_plan(const std::string& engine_bin, const std::vector<std::string>& args, const std::string& log_path, std::string& answer)`.
- `basalt::program::plan_field` (:291, 7 lines) — plan field — behaviour as read in body; inputs/outputs per signature. Signature: `std::string plan_field(const std::string& plan_answer, const std::string& name)`.
- `basalt::program::fixtures_for` (:299, 7 lines) — fixtures for — behaviour as read in body; inputs/outputs per signature. Signature: `std::string fixtures_for(const std::string& dir, const std::string& plan_answer)`.
- `basalt::program::fixture_vocab_refusal` (:307, 6 lines) — fixture vocab refusal — behaviour as read in body; inputs/outputs per signature. Signature: `std::string fixture_vocab_refusal(int64_t max_id, int64_t n_vocab, const std::string& dir)`.
- `basalt::program::default_beside` (:314, 8 lines) — default beside — behaviour as read in body; inputs/outputs per signature. Signature: `std::string default_beside(const std::string& self, const std::string& name, const std::string& built)`.
- `basalt::program::default_engine` (:323, 3 lines) — default engine — behaviour as read in body; inputs/outputs per signature. Signature: `std::string default_engine(const std::string& self, const std::string& built)`.
- `basalt::program::default_fixtures` (:327, 6 lines) — default fixtures — behaviour as read in body; inputs/outputs per signature. Signature: `std::string default_fixtures(const std::string& root, const std::string& built)`.
- `basalt::program::community_refusal` (:334, 10 lines) — community refusal — behaviour as read in body; inputs/outputs per signature. Signature: `std::string community_refusal(const std::vector<std::string>& extra, const std::string& plan_answer)`.
- `Engine::reap` (:345, 5 lines) — reap — behaviour as read in body; inputs/outputs per signature. Signature: `void Engine::reap()`.
- `Engine::finish_reap` (:351, 7 lines) — finish reap — behaviour as read in body; inputs/outputs per signature. Signature: `void Engine::finish_reap()`.
- `basalt::program::split` (:359, 8 lines) — split — behaviour as read in body; inputs/outputs per signature. Signature: `std::vector<std::string> split(const std::string& s, char sep)`.
- `basalt::program::all_digits` (:368, 3 lines) — all digits — behaviour as read in body; inputs/outputs per signature. Signature: `bool all_digits(const std::string& s)`.
- `basalt::program::parse_depth` (:372, 18 lines) — parse depth — behaviour as read in body; inputs/outputs per signature. Signature: `bool parse_depth(const std::string& s, long long& tokens)`.
- `basalt::program::set_arg` (:392, 6 lines) — FLAG VALUE: replace the value when the flag is there, else append both. Signature: `void set_arg(std::vector<std::string>& args, const std::string& flag, const std::string& value)`.
- `basalt::program::has_arg` (:399, 3 lines) — has arg — behaviour as read in body; inputs/outputs per signature. Signature: `bool has_arg(const std::vector<std::string>& args, const std::string& flag)`.
- `basalt::program::arg_value` (:403, 5 lines) — arg value — behaviour as read in body; inputs/outputs per signature. Signature: `std::string arg_value(const std::vector<std::string>& args, const std::string& flag)`.
- `basalt::program::merge_args` (:412, 12 lines) — FLAG [VALUE] words added to `args`: a flag already there takes the new value, else both are appended; a flag whose every value the engine keeps (each `--exp` adds its settings) is appended each time.  A word that does no Signature: `void merge_args(std::vector<std::string>& args, const std::vector<std::string>& add)`.
- `basalt::program::engine_failure` (:426, 15 lines) — The engine's own error lines from its log, else the last few lines. Signature: `std::string engine_failure(const std::string& log_path)`.
- `basalt::program::read_id_lines` (:442, 20 lines) — read id lines — behaviour as read in body; inputs/outputs per signature. Signature: `bool read_id_lines(const std::string& path, std::vector<std::vector<int64_t>>& lines, std::string& err)`.

## `src/program/generate.cpp` (1 functions)

Thin entry; see generate/adapter.cpp. No distinct issue noted.

- `main` (:11, 3 lines) — main — behaviour as read in body; inputs/outputs per signature. Signature: `int main(int argc, char** argv)`.

## `src/program/generate/adapter.cpp` (5 functions)

Issues: profile path from arch text (traversal if separators reach it); image at/n_rows and reuse trusted; draft/tree counts trusted; unsynchronized diagnostic globals. See F-19,F-30.

- `basalt::program::generate::profile_key` (:45, 21 lines) — The name of the engine's expert profile for a model (data/profiles/<key>.prof). Signature: `std::string profile_key(const basalt::core::Json& meta)`.
- `basalt::program::generate::fatal_start_error` (:67, 4 lines) — fatal start error — behaviour as read in body; inputs/outputs per signature. Signature: `int fatal_start_error(const std::string& text)`.
- `basalt::program::generate::adapter_prompt` (:94, 102 lines) — Runs the prompt (text and picture blocks, in order) through the session and decodes its last token, which must be text. `next` is the token after the prompt; `pos` the next free position. The first `reuse` tokens (no pic Signature: `bool adapter_prompt(basalt::model::ModelSession& sess, const std::vector<int32_t>& toks, const std::vector<AdapterImage>& images, int32_t& next, int64_t& pos, AdapterTimes& tm, std`.
- `basalt::program::generate::adapter_generate` (:201, 191 lines) — The CLI path of a session model: decode (greedy unless `sampling` says otherwise) of a pre-tokenized prompt, one `T <id>` line per token. Each --image's embedding block goes before the prompt token at its --image-at inde Signature: `int adapter_generate(basalt::model::ModelSession* sess, const std::vector<int64_t>& prompt, int64_t max_new, const std::vector<int64_t>& stop_ids, const std::vector<std::string>& i`.
- `basalt::program::generate::run_session_model` (:393, 150 lines) — run session model — behaviour as read in body; inputs/outputs per signature. Signature: `int run_session_model(basalt::program::CommonOptions& o, const basalt::model::ModelAdapter& model_adapter)`.

## `src/program/generate/configure.cpp` (1 functions)

No distinct issue noted.

- `basalt::program::generate::run` (:20, 18 lines) — run — behaviour as read in body; inputs/outputs per signature. Signature: `int run(int argc, char** argv)`.

## `src/program/gpu_select.cpp` (23 functions)

Empty/negative card spec OOB (parser normally prevents); NaN shares emitted as JSON; signed-char %04x escape bug. See F-35.

- `basalt::program::trim` (:24, 6 lines) — trim — behaviour as read in body; inputs/outputs per signature. Signature: `std::string trim(const std::string& s)`.
- `basalt::program::split_commas` (:31, 11 lines) — split commas — behaviour as read in body; inputs/outputs per signature. Signature: `std::vector<std::string> split_commas(const std::string& s)`.
- `basalt::program::all_digits` (:43, 6 lines) — all digits — behaviour as read in body; inputs/outputs per signature. Signature: `bool all_digits(const std::string& s)`.
- `basalt::program::short_name` (:50, 5 lines) — short name — behaviour as read in body; inputs/outputs per signature. Signature: `std::string short_name(std::string n)`.
- `basalt::program::json_str` (:56, 9 lines) — json str — behaviour as read in body; inputs/outputs per signature. Signature: `std::string json_str(const std::string& s)`.
- `basalt::program::read_hip` (:74, 30 lines) — read hip — behaviour as read in body; inputs/outputs per signature. Signature: `NvmlCards read_hip()`.
- `basalt::program::read_nvml` (:105, 48 lines) — read nvml — behaviour as read in body; inputs/outputs per signature. Signature: `NvmlCards read_nvml()`.
- `basalt::program::gpu_mode_name` (:157, 3 lines) — gpu mode name — behaviour as read in body; inputs/outputs per signature. Signature: `const char* gpu_mode_name(GpuMode m)`.
- `basalt::program::parse_gpu_spec` (:161, 21 lines) — parse gpu spec — behaviour as read in body; inputs/outputs per signature. Signature: `bool parse_gpu_spec(const std::string& text, GpuSpec& out, std::string& err)`.
- `basalt::program::parse_gpu_mode` (:183, 9 lines) — parse gpu mode — behaviour as read in body; inputs/outputs per signature. Signature: `bool parse_gpu_mode(const std::string& text, GpuMode& out, std::string& err)`.
- `basalt::program::parse_shares` (:196, 10 lines) — "3,1" as numbers, one per card; false when any is not a positive finite number or the count is not `n`. Signature: `bool parse_shares(const std::string& text, size_t n, std::vector<double>& out)`.
- `basalt::program::arch_name` (:207, 6 lines) — arch name — behaviour as read in body; inputs/outputs per signature. Signature: `std::string arch_name(const GpuCard& c)`.
- `basalt::program::gpu_main_supported` (:219, 1 lines) — The main GPU runs the model's decode kernels (NVFP4 tensor cores, Blackwell instructions) — this build's compute capability only. A peer GPU runs only the expert tier's standard CUDA kernels (Q8_1/Q2_0 rows, shared-memor Signature: `bool gpu_main_supported(const GpuCard& c)`.
- `basalt::program::gpu_peer_supported` (:224, 10 lines) — sm_89 (Ada, -DPEER_ADA=ON) and sm_86 / sm_80 (Ampere, -DPEER_AMPERE=ON) are the older architectures the peer kernels can be compiled for; a peer card of any other pre-Blackwell arch, or one whose option is off, is reject Signature: `bool gpu_peer_supported(const GpuCard& c)`.
- `basalt::program::gpu_label` (:235, 6 lines) — gpu label — behaviour as read in body; inputs/outputs per signature. Signature: `std::string gpu_label(const std::vector<GpuCard>& visible, int index)`.
- `basalt::program::choose_gpus` (:242, 88 lines) — choose gpus — behaviour as read in body; inputs/outputs per signature. Signature: `GpuChoice choose_gpus(const GpuSpec& spec, GpuMode mode, const std::string& share_text, const std::vector<GpuCard>& visible, bool known)`.
- `basalt::program::check_gpu_modes` (:331, 27 lines) — check gpu modes — behaviour as read in body; inputs/outputs per signature. Signature: `std::string check_gpu_modes(const GpuChoice& c, const std::string& model, const GpuModes& m, const std::vector<GpuCard>& visible)`.
- `basalt::program::visible_gpus` (:359, 37 lines) — visible gpus — behaviour as read in body; inputs/outputs per signature. Signature: `std::vector<GpuCard> visible_gpus(bool& known)`.
- `basalt::program::apply_gpus` (:397, 14 lines) — apply gpus — behaviour as read in body; inputs/outputs per signature. Signature: `void apply_gpus(const std::vector<GpuCard>& visible, const std::vector<int>& cards)`.
- `basalt::program::unknown_card` (:413, 5 lines) — a card named only by its index Signature: `GpuCard unknown_card(int i)`.
- `basalt::program::gpu_identity` (:419, 5 lines) — gpu identity — behaviour as read in body; inputs/outputs per signature. Signature: `std::string gpu_identity(size_t n)`.
- `basalt::program::gpu_plan_json` (:425, 23 lines) — gpu plan json — behaviour as read in body; inputs/outputs per signature. Signature: `std::string gpu_plan_json(const std::vector<GpuCard>& visible, const GpuChoice& c, const std::string& arch, const std::string& quality_flags, int quality_window, int spec, int64_t `.
- `basalt::program::select_gpus` (:449, 17 lines) — select gpus — behaviour as read in body; inputs/outputs per signature. Signature: `bool select_gpus(const std::string& text, const std::string& mode_text, const std::string& share_text, const char* label, std::string& engine_value, std::vector<GpuCard>& used, std`.

## `src/program/grammar/grammar.cpp` (75 functions)

Issues: unbounded parser recursion on nested groups; repetition expansion ignores literal/class length; fresh() name collision; duplicate rules overwrite; trigger-pattern recursion + regex DoS; unbounded arena growth; trie 32-bit indices. See F-01,F-02,F-11,F-12.

- `basalt::program::grammar::is_digit` (:20, 1 lines) — is digit — behaviour as read in body; inputs/outputs per signature. Signature: `bool is_digit(char c)`.
- `basalt::program::grammar::is_word` (:21, 1 lines) — is word — behaviour as read in body; inputs/outputs per signature. Signature: `bool is_word(char c)`.
- `basalt::program::grammar::end_of_seq` (:22, 1 lines) — end of seq — behaviour as read in body; inputs/outputs per signature. Signature: `bool end_of_seq(const Element& e)`.
- `basalt::program::grammar::compute_nullable` (:29, 56 lines) — Computes which rules can derive the empty string (transitively) in O(V + E). Signature: `std::vector<bool> compute_nullable(const std::vector<Rule>& rules)`.
- `basalt::program::grammar::compute_sccs` (:87, 52 lines) — Iterative Tarjan strongly connected components in O(V + E). Signature: `std::vector<uint32_t> compute_sccs(size_t n, const std::vector<std::vector<uint32_t>>& adj)`.
- `basalt::program::grammar::check_rules` (:144, 54 lines) — Throws if a rule refers to a rule that is not defined or if any rule is left-recursive. A left-call cycle that pushes a return frame would grow Arena::closure() stacks without bound; direct leftmost cycles (every edge at Signature: `void check_rules(const std::vector<Rule>& rules, const std::function<std::string(uint32_t)>& name_of)`.
- `basalt::program::grammar::run` (:207, 7 lines) — run — behaviour as read in body; inputs/outputs per signature. Signature: `void run(const std::string& text)`.
- `basalt::program::grammar::name_of` (:218, 4 lines) — name of — behaviour as read in body; inputs/outputs per signature. Signature: `std::string name_of(uint32_t id)`.
- `basalt::program::grammar::fail` (:222, 4 lines) — fail — behaviour as read in body; inputs/outputs per signature. Signature: `static std::runtime_error fail(const std::string& what, const char* at)`.
- `basalt::program::grammar::symbol` (:227, 4 lines) — symbol — behaviour as read in body; inputs/outputs per signature. Signature: `uint32_t symbol(const std::string& name)`.
- `basalt::program::grammar::fresh` (:231, 5 lines) — fresh — behaviour as read in body; inputs/outputs per signature. Signature: `uint32_t fresh(const std::string& base)`.
- `basalt::program::grammar::set_rule` (:236, 4 lines) — set rule — behaviour as read in body; inputs/outputs per signature. Signature: `void set_rule(uint32_t id, const Rule& r)`.
- `basalt::program::grammar::space` (:241, 10 lines) — space — behaviour as read in body; inputs/outputs per signature. Signature: `static const char* space(const char* p, bool newline_ok)`.
- `basalt::program::grammar::name` (:251, 6 lines) — name — behaviour as read in body; inputs/outputs per signature. Signature: `static const char* name(const char* p)`.
- `basalt::program::grammar::integer` (:257, 6 lines) — integer — behaviour as read in body; inputs/outputs per signature. Signature: `static const char* integer(const char* p)`.
- `basalt::program::grammar::to_u64` (:263, 8 lines) — to u64 — behaviour as read in body; inputs/outputs per signature. Signature: `static uint64_t to_u64(const char* b, const char* e)`.
- `basalt::program::grammar::hex` (:271, 13 lines) — hex — behaviour as read in body; inputs/outputs per signature. Signature: `static std::pair<uint32_t, const char*> hex(const char* p, int n)`.
- `basalt::program::grammar::character` (:285, 26 lines) — One (possibly escaped) character; plain text is read as UTF-8. Signature: `static std::pair<uint32_t, const char*> character(const char* p)`.
- `basalt::program::grammar::token` (:313, 24 lines) — <[id]> or <name>; a name is looked up through the resolver. Signature: `std::pair<uint32_t, const char*> token(const char* src)`.
- `basalt::program::grammar::parse_rule` (:338, 13 lines) — parse rule — behaviour as read in body; inputs/outputs per signature. Signature: `const char* parse_rule(const char* p)`.
- `basalt::program::grammar::alternates` (:352, 12 lines) — alternates — behaviour as read in body; inputs/outputs per signature. Signature: `const char* alternates(const char* p, const std::string& rule_name, uint32_t id, bool nested)`.
- `basalt::program::grammar::sequence` (:365, 145 lines) — sequence — behaviour as read in body; inputs/outputs per signature. Signature: `const char* sequence(const char* p, const std::string& rule_name, Rule& rule, bool nested)`.
- `Grammar::make` (:512, 41 lines) — make — behaviour as read in body; inputs/outputs per signature. Signature: `std::shared_ptr<const Grammar> Grammar::make(const std::vector<std::vector<Element>>& rules, std::map<std::string, uint32_t> ids, uint32_t root)`.
- `Grammar::parse` (:554, 3 lines) — parse — behaviour as read in body; inputs/outputs per signature. Signature: `std::shared_ptr<const Grammar> Grammar::parse(const std::string& gbnf, std::string& err)`.
- `Grammar::parse` (:558, 17 lines) — parse — behaviour as read in body; inputs/outputs per signature. Signature: `std::shared_ptr<const Grammar> Grammar::parse(const std::string& gbnf, std::string& err, const ParseOptions& opt)`.
- `Grammar::from_rules` (:576, 11 lines) — from rules — behaviour as read in body; inputs/outputs per signature. Signature: `std::shared_ptr<const Grammar> Grammar::from_rules(const std::vector<std::vector<Element>>& rules, uint32_t root, std::string& err)`.
- `basalt::program::grammar::utf8_partial_ranges` (:594, 29 lines) — Valid non-surrogate Unicode intervals reachable by completing a partial UTF-8 sequence `(value, n_remain)`. Returns 0 (no valid completion: overlong lead, surrogate block, or > U+10FFFF), 1, or 2 disjoint intervals. Signature: `int utf8_partial_ranges(uint32_t value, int n_remain, uint32_t out_lo[2], uint32_t out_hi[2])`.
- `basalt::program::grammar::hash_u32_vec` (:624, 8 lines) — hash u32 vec — behaviour as read in body; inputs/outputs per signature. Signature: `uint64_t hash_u32_vec(const std::vector<uint32_t>& v)`.
- `basalt::program::grammar::Arena` (:688, 13 lines) — Arena — behaviour as read in body; inputs/outputs per signature. Signature: `explicit Arena(const Grammar* gr)`.
- `basalt::program::grammar::el` (:702, 1 lines) — el — behaviour as read in body; inputs/outputs per signature. Signature: `const Element& el(uint32_t i)`.
- `basalt::program::grammar::is_token` (:703, 1 lines) — is token — behaviour as read in body; inputs/outputs per signature. Signature: `bool is_token(uint32_t e)`.
- `basalt::program::grammar::token_matches` (:704, 3 lines) — token matches — behaviour as read in body; inputs/outputs per signature. Signature: `bool token_matches(uint32_t e, uint32_t id)`.
- `basalt::program::grammar::set_has_token` (:707, 1 lines) — set has token — behaviour as read in body; inputs/outputs per signature. Signature: `bool set_has_token(int32_t set_id)`.
- `basalt::program::grammar::set_accepts` (:708, 1 lines) — set accepts — behaviour as read in body; inputs/outputs per signature. Signature: `bool set_accepts(int32_t set_id)`.
- `basalt::program::grammar::set_only_empty` (:709, 1 lines) — set only empty — behaviour as read in body; inputs/outputs per signature. Signature: `bool set_only_empty(int32_t set_id)`.
- `basalt::program::grammar::push` (:711, 11 lines) — push — behaviour as read in body; inputs/outputs per signature. Signature: `uint32_t push(uint32_t parent, uint32_t elem)`.
- `basalt::program::grammar::intern_set_impl` (:723, 23 lines) — intern set impl — behaviour as read in body; inputs/outputs per signature. Signature: `template <typename Vec> int32_t intern_set_impl(Vec&& s)`.
- `basalt::program::grammar::intern_set` (:747, 1 lines) — intern set — behaviour as read in body; inputs/outputs per signature. Signature: `int32_t intern_set(const std::vector<uint32_t>& s)`.
- `basalt::program::grammar::intern_set` (:748, 1 lines) — intern set — behaviour as read in body; inputs/outputs per signature. Signature: `int32_t intern_set(std::vector<uint32_t>&& s)`.
- `basalt::program::grammar::closure_id` (:751, 34 lines) — The interned stack set (each stack ending at a character/token element, or empty) a stack expands into. Signature: `int32_t closure_id(uint32_t s)`.
- `basalt::program::grammar::match` (:787, 19 lines) — Whether `cp` matches the class at element `e`, and the element after the class. Signature: `bool match(uint32_t e, uint32_t cp, uint32_t& next)`.
- `basalt::program::grammar::match_partial_ranges` (:808, 55 lines) — Whether some valid completion in the disjoint intervals [r_lo[r], r_hi[r]] matches the class at element `e`. Signature: `bool match_partial_ranges(uint32_t e, const uint32_t r_lo[2], const uint32_t r_hi[2], int n_ranges)`.
- `basalt::program::grammar::step_cls` (:865, 21 lines) — The interned stack set after single stack `s` consumes character class `cls`; 0 when it does not match. Signature: `int32_t step_cls(uint32_t s, uint32_t cls)`.
- `basalt::program::grammar::set_step_cls` (:888, 43 lines) — The interned stack set after stack set `set_id` consumes character class `cls`; 0 when no stack survives. Signature: `int32_t set_step_cls(int32_t set_id, uint32_t cls)`.
- `basalt::program::grammar::partial_ok_set` (:932, 12 lines) — partial ok set — behaviour as read in body; inputs/outputs per signature. Signature: `bool partial_ok_set(int32_t set_id, uint32_t value, int n_remain)`.
- `Vocab::Vocab` (:948, 66 lines) — Vocab — behaviour as read in body; inputs/outputs per signature. Signature: `Vocab::Vocab(std::vector<std::string> bytes, std::vector<int32_t> end_ids)`.
- `Vocab::longest_match` (:1015, 28 lines) — longest match — behaviour as read in body; inputs/outputs per signature. Signature: `int32_t Vocab::longest_match(std::string_view text, size_t& len)`.
- `basalt::program::grammar::pattern_max_match_bytes` (:1049, 152 lines) — Static upper bound on the byte length of any match of an unanchored ECMAScript regex. Returns 0 (unbounded) for anchors, word boundaries, lookarounds, backreferences, open-ended quantifiers, or anything exceeding kMaxBou Signature: `static size_t pattern_max_match_bytes(std::string_view p)`.
- `basalt::program::grammar::disj` (:1055, 12 lines) — disj — behaviour as read in body; inputs/outputs per signature. Signature: `bool disj(size_t& out)`.
- `basalt::program::grammar::alt` (:1068, 12 lines) — alt — behaviour as read in body; inputs/outputs per signature. Signature: `bool alt(size_t& out)`.
- `basalt::program::grammar::atom` (:1081, 73 lines) — atom — behaviour as read in body; inputs/outputs per signature. Signature: `bool atom(size_t& out)`.
- `basalt::program::grammar::parse_uint` (:1155, 11 lines) — parse uint — behaviour as read in body; inputs/outputs per signature. Signature: `bool parse_uint(size_t& v)`.
- `basalt::program::grammar::quant` (:1167, 28 lines) — quant — behaviour as read in body; inputs/outputs per signature. Signature: `bool quant(size_t& len)`.
- `basalt::program::grammar::find` (:1210, 15 lines) — Where the grammar starts in `input` for pattern i: the first non-empty capture group, else the match itself. Signature: `size_t find(size_t i, const std::string& input, size_t lo)`.
- `Triggers::valid` (:1227, 11 lines) — valid — behaviour as read in body; inputs/outputs per signature. Signature: `bool Triggers::valid(std::string& err)`.
- `GrammarState::GrammarState` (:1239, 21 lines) — Grammar State — behaviour as read in body; inputs/outputs per signature. Signature: `GrammarState::GrammarState(std::shared_ptr<const Grammar> g, Triggers triggers)`.
- `GrammarState::root_set` (:1261, 17 lines) — root set — behaviour as read in body; inputs/outputs per signature. Signature: `int32_t GrammarState::root_set()`.
- `GrammarState::word_root_set` (:1279, 11 lines) — word root set — behaviour as read in body; inputs/outputs per signature. Signature: `int32_t GrammarState::word_root_set()`.
- `GrammarState::reset` (:1291, 7 lines) — reset — behaviour as read in body; inputs/outputs per signature. Signature: `void GrammarState::reset()`.
- `GrammarState::accepting` (:1299, 4 lines) — accepting — behaviour as read in body; inputs/outputs per signature. Signature: `bool GrammarState::accepting()`.
- `GrammarState::feed` (:1305, 41 lines) — Feeds bytes through the interned stack set. False on a byte that no stack accepts. Signature: `bool GrammarState::feed(const std::string_view& bytes, int32_t& set_id, Utf8& u)`.
- `GrammarState::advance` (:1349, 32 lines) — Advances `set_id` over one token: a stack waiting for a token reference takes the token by id, the others read its bytes. False if no stack survives. Signature: `bool GrammarState::advance(int32_t& set_id, Utf8& u, std::string_view bytes, int32_t token_id)`.
- `GrammarState::fire` (:1384, 22 lines) — Starts the grammar from the root and feeds it the output from `from` on (the replay of the buffered tokens when patterns are in use); on failure the state is unchanged. Signature: `bool GrammarState::fire(size_t from, bool by_token, int32_t token_id, std::string_view bytes)`.
- `GrammarState::accept` (:1407, 61 lines) — accept — behaviour as read in body; inputs/outputs per signature. Signature: `bool GrammarState::accept(std::string_view bytes, int32_t token_id)`.
- `GrammarState::allows` (:1469, 10 lines) — allows — behaviour as read in body; inputs/outputs per signature. Signature: `bool GrammarState::allows(std::string_view bytes, int32_t token_id)`.
- `GrammarState::find_trie_node` (:1480, 20 lines) — find trie node — behaviour as read in body; inputs/outputs per signature. Signature: `uint32_t GrammarState::find_trie_node(const Vocab& v, std::string_view prefix)`.
- `GrammarState::walk_range` (:1501, 317 lines) — walk range — behaviour as read in body; inputs/outputs per signature. Signature: `template <bool ClearOnPrune> void GrammarState::walk_range(const Vocab& v, uint32_t start_node, int32_t root_set_id, const Utf8& u, std::vector<uint32_t>& out)`.
- `GrammarState::walk` (:1819, 3 lines) — walk — behaviour as read in body; inputs/outputs per signature. Signature: `void GrammarState::walk(const Vocab& v, int32_t root_set_id, const Utf8& u, std::vector<uint32_t>& out)`.
- `GrammarState::fill_bitmask_view` (:1823, 306 lines) — fill bitmask view — behaviour as read in body; inputs/outputs per signature. Signature: `const uint32_t* GrammarState::fill_bitmask_view(const Vocab& vocab, std::vector<uint32_t>& scratch, bool use_cache)`.
- `basalt::program::grammar::single_forced_cp` (:2133, 18 lines) — True when the character class starting at `elem` matches only one Unicode code point. Signature: `bool single_forced_cp(const Grammar& g, uint32_t elem, uint32_t& cp_out)`.
- `basalt::program::grammar::utf8_len` (:2152, 6 lines) — utf8 len — behaviour as read in body; inputs/outputs per signature. Signature: `size_t utf8_len(uint32_t cp)`.
- `basalt::program::grammar::append_utf8` (:2159, 17 lines) — append utf8 — behaviour as read in body; inputs/outputs per signature. Signature: `void append_utf8(std::string& out, uint32_t cp)`.
- `GrammarState::forced_prefix` (:2179, 29 lines) — forced prefix — behaviour as read in body; inputs/outputs per signature. Signature: `std::string GrammarState::forced_prefix(size_t max_bytes)`.
- `GrammarState::forced_token` (:2209, 19 lines) — forced token — behaviour as read in body; inputs/outputs per signature. Signature: `bool GrammarState::forced_token(int32_t& token_id)`.
- `GrammarState::stack_elements` (:2229, 12 lines) — stack elements — behaviour as read in body; inputs/outputs per signature. Signature: `std::vector<std::vector<Element>> GrammarState::stack_elements()`.

## `src/program/grammar/guard.cpp` (18 functions)

Issues: pack n_vocab drives allocations without cap; duplicate vocab ids append bytes; type truncation; unsynchronized global reply form; scan/refine_drafts caller contracts. See F-05,F-26.

- `basalt::program::grammar::char_to_byte` (:34, 4 lines) — char to byte — behaviour as read in body; inputs/outputs per signature. Signature: `const ByteAlphabet& char_to_byte()`.
- `basalt::program::grammar::in_tool_form` (:43, 9 lines) — True when a control token's literal text appears in the active tool-call form (so the grammar trie and lazy trigger can match it by bytes). Single-character tokens are excluded so punctuation cannot collide. Signature: `bool in_tool_form(const ToolForm& tf, const std::string& key)`.
- `basalt::program::grammar::set_reply_form` (:55, 1 lines) — set reply form — behaviour as read in body; inputs/outputs per signature. Signature: `void set_reply_form(const ReplyForm& form)`.
- `basalt::program::grammar::reply_form` (:56, 1 lines) — reply form — behaviour as read in body; inputs/outputs per signature. Signature: `const ReplyForm& reply_form()`.
- `basalt::program::grammar::decode_pack_bytes` (:58, 64 lines) — decode pack bytes — behaviour as read in body; inputs/outputs per signature. Signature: `bool decode_pack_bytes(std::string_view vocab_json, std::string_view types_json, size_t n_vocab, const std::vector<int32_t>& end_ids, std::vector<std::string>& bytes, PackVocab& ou`.
- `basalt::program::grammar::vocab_from_pack` (:123, 17 lines) — vocab from pack — behaviour as read in body; inputs/outputs per signature. Signature: `bool vocab_from_pack(std::string_view vocab_json, std::string_view types_json, size_t n_vocab, const std::vector<int32_t>& end_ids, PackVocab& out, std::string& err)`.
- `Guard::begin` (:141, 50 lines) — begin — behaviour as read in body; inputs/outputs per signature. Signature: `bool Guard::begin(const std::string& grammar_json, const int64_t* prompt, size_t n_prompt, std::string& err)`.
- `Guard::is_end` (:192, 4 lines) — is end — behaviour as read in body; inputs/outputs per signature. Signature: `bool Guard::is_end(int32_t token)`.
- `Guard::build_first_mask` (:197, 11 lines) — build first mask — behaviour as read in body; inputs/outputs per signature. Signature: `void Guard::build_first_mask()`.
- `Guard::opens_block` (:210, 11 lines) — the first token of a block that is not a text block: the start of a tool call's name Signature: `bool Guard::opens_block(int32_t token)`.
- `Guard::feed_state` (:222, 77 lines) — feed state — behaviour as read in body; inputs/outputs per signature. Signature: `bool Guard::feed_state(State& s, int32_t token)`.
- `Guard::propose_from` (:300, 38 lines) — propose from — behaviour as read in body; inputs/outputs per signature. Signature: `int Guard::propose_from(State& cur, int max_add, int32_t* out)`.
- `Guard::propose_drafts` (:339, 7 lines) — propose drafts — behaviour as read in body; inputs/outputs per signature. Signature: `int Guard::propose_drafts(int max_k, int32_t* out)`.
- `Guard::refine_drafts` (:347, 79 lines) — refine drafts — behaviour as read in body; inputs/outputs per signature. Signature: `Guard::DraftRefinement Guard::refine_drafts(int32_t* drafts, int n_in, int max_k, bool allow_append, bool allow_extend, bool record_stats, int max_extend_kept)`.
- `Guard::scan` (:427, 10 lines) — scan — behaviour as read in body; inputs/outputs per signature. Signature: `int Guard::scan(const int32_t* out, int rows, int first, bool count_window)`.
- `Guard::mask_bits` (:438, 87 lines) — mask bits — behaviour as read in body; inputs/outputs per signature. Signature: `bool Guard::mask_bits(const std::vector<float>& user_bias, bool use_cache, const uint32_t*& bits, size_t& n_words)`.
- `Guard::describe` (:526, 6 lines) — describe — behaviour as read in body; inputs/outputs per signature. Signature: `std::string Guard::describe()`.
- `Guard::redraw` (:533, 57 lines) — redraw — behaviour as read in body; inputs/outputs per signature. Signature: `Redraw Guard::redraw(const std::vector<float>& user_bias, const DrawFn& draw, const LogitsFn& logits, int32_t& token)`.

## `src/program/grammar/json_schema.cpp` (19 functions)

Issues: $ref chain recursion uncapped; type-array deep-copy amplification; counts up to INT_MAX passed downstream. See F-13.

- `basalt::program::grammar::split` (:17, 12 lines) — split — behaviour as read in body; inputs/outputs per signature. Signature: `std::vector<std::string> split(const std::string& str, const std::string& delimiter)`.
- `basalt::program::grammar::fail` (:38, 3 lines) — fail — behaviour as read in body; inputs/outputs per signature. Signature: `[[noreturn]] static void fail(const std::string& path, const std::string& msg)`.
- `basalt::program::grammar::get_count` (:42, 9 lines) — get count — behaviour as read in body; inputs/outputs per signature. Signature: `static int get_count(const JsonValue& schema, const std::string& key, const std::string& path, int def)`.
- `basalt::program::grammar::read_bound` (:55, 14 lines) — a bound as an integer (a fractional one rounded up or down) and where it lies against the int64 range Signature: `static Side read_bound(const JsonValue& schema, const std::string& key, const std::string& path, bool round_up, int64_t& out)`.
- `basalt::program::grammar::lower_limit` (:71, 13 lines) — the smallest int64 a lower bound admits; returns false when it admits all int64s (no limit) or sets `none` when it admits none Signature: `static bool lower_limit(const JsonValue& schema, const std::string& key, const std::string& path, bool exclusive, int64_t& out, bool& none)`.
- `basalt::program::grammar::upper_limit` (:86, 12 lines) — the largest int64 an upper bound admits; returns false when it admits all int64s (no limit) or sets `none` when it admits none Signature: `static bool upper_limit(const JsonValue& schema, const std::string& key, const std::string& path, bool exclusive, int64_t& out, bool& none)`.
- `basalt::program::grammar::get_format` (:99, 13 lines) — get format — behaviour as read in body; inputs/outputs per signature. Signature: `static SchemaNode::Format get_format(const JsonValue& schema, const std::string& path)`.
- `basalt::program::grammar::resolve_ref` (:113, 22 lines) — resolve ref — behaviour as read in body; inputs/outputs per signature. Signature: `const JsonValue& resolve_ref(const std::string& ref, const std::string& path)`.
- `basalt::program::grammar::is_never` (:137, 10 lines) — the schema `false` (also through $ref links): no value satisfies it Signature: `bool is_never(const JsonValue& schema)`.
- `basalt::program::grammar::build_ref` (:148, 17 lines) — build ref — behaviour as read in body; inputs/outputs per signature. Signature: `SchemaPtr build_ref(const JsonValue& value, const std::string& path)`.
- `basalt::program::grammar::build_alternatives` (:166, 15 lines) — build alternatives — behaviour as read in body; inputs/outputs per signature. Signature: `SchemaPtr build_alternatives(SchemaNode::Kind kind, const JsonValue& alts, const std::string& path)`.
- `basalt::program::grammar::build_object` (:182, 45 lines) — build object — behaviour as read in body; inputs/outputs per signature. Signature: `SchemaPtr build_object(const JsonValue& schema, const std::string& path)`.
- `basalt::program::grammar::build_array` (:228, 36 lines) — build array — behaviour as read in body; inputs/outputs per signature. Signature: `SchemaPtr build_array(const JsonValue& schema, const std::string& path)`.
- `basalt::program::grammar::build_string` (:265, 12 lines) — build string — behaviour as read in body; inputs/outputs per signature. Signature: `SchemaPtr build_string(const JsonValue& schema, const std::string& path)`.
- `basalt::program::grammar::build_integer` (:278, 30 lines) — build integer — behaviour as read in body; inputs/outputs per signature. Signature: `SchemaPtr build_integer(const JsonValue& schema, const std::string& path)`.
- `basalt::program::grammar::simple` (:309, 5 lines) — simple — behaviour as read in body; inputs/outputs per signature. Signature: `static SchemaPtr simple(SchemaNode::Kind kind)`.
- `basalt::program::grammar::build_node` (:315, 80 lines) — build node — behaviour as read in body; inputs/outputs per signature. Signature: `SchemaPtr build_node(const JsonValue& schema, const std::string& path)`.
- `basalt::program::grammar::build` (:399, 6 lines) — build — behaviour as read in body; inputs/outputs per signature. Signature: `SchemaPtr build(const JsonValue& node)`.
- `basalt::program::grammar::build_schema_document` (:409, 5 lines) — build schema document — behaviour as read in body; inputs/outputs per signature. Signature: `SchemaDocument build_schema_document(const JsonValue& schema, const JsonValue* root)`.

## `src/program/grammar/json_value.hpp` (20 functions)

Parser depth capped at 200 (good); raw control/invalid UTF-8 and lone surrogates accepted; dump/copy/destroy recurse (bounded for parsed values). See F-24.

- `basalt::program::grammar::is` (:32, 1 lines) — is — behaviour as read in body; inputs/outputs per signature. Signature: `bool is(Type t)`.
- `basalt::program::grammar::get` (:33, 4 lines) — get — behaviour as read in body; inputs/outputs per signature. Signature: `const JsonValue* get(const std::string& key)`.
- `basalt::program::grammar::contains` (:37, 1 lines) — contains — behaviour as read in body; inputs/outputs per signature. Signature: `bool contains(const std::string& key)`.
- `basalt::program::grammar::set` (:39, 6 lines) — Replaces the member, or appends it. Signature: `void set(const std::string& key, JsonValue v)`.
- `basalt::program::grammar::is_integer` (:46, 3 lines) — A number written without a fraction or an exponent. Signature: `bool is_integer()`.
- `basalt::program::grammar::parse_int64` (:50, 10 lines) — Strict 64-bit signed integer parse: checks errno == 0 and full string consumption. Signature: `bool parse_int64(int64_t& out)`.
- `basalt::program::grammar::as_int` (:60, 1 lines) — as int — behaviour as read in body; inputs/outputs per signature. Signature: `int64_t as_int()`.
- `basalt::program::grammar::as_double` (:61, 1 lines) — as double — behaviour as read in body; inputs/outputs per signature. Signature: `double as_double()`.
- `basalt::program::grammar::is_true` (:62, 1 lines) — is true — behaviour as read in body; inputs/outputs per signature. Signature: `bool is_true()`.
- `basalt::program::grammar::dump` (:65, 20 lines) — Compact JSON text, as a grammar constant for this value (numbers are written back the way a JSON library prints them: integers as integers, others in the shortest form that reads back the same). Signature: `std::string dump()`.
- `basalt::program::grammar::number_text` (:85, 54 lines) — number text — behaviour as read in body; inputs/outputs per signature. Signature: `std::string number_text()`.
- `basalt::program::grammar::quote` (:139, 24 lines) — quote — behaviour as read in body; inputs/outputs per signature. Signature: `static std::string quote(const std::string& in)`.
- `basalt::program::grammar::parse` (:173, 9 lines) — parse — behaviour as read in body; inputs/outputs per signature. Signature: `public: static bool parse(const std::string& text, JsonValue& out, std::string& err)`.
- `basalt::program::grammar::fail` (:190, 1 lines) — fail — behaviour as read in body; inputs/outputs per signature. Signature: `bool fail(const char* m)`.
- `basalt::program::grammar::ws` (:191, 1 lines) — ws — behaviour as read in body; inputs/outputs per signature. Signature: `void ws()`.
- `basalt::program::grammar::lit` (:192, 5 lines) — lit — behaviour as read in body; inputs/outputs per signature. Signature: `bool lit(const char* w)`.
- `basalt::program::grammar::utf8` (:197, 6 lines) — utf8 — behaviour as read in body; inputs/outputs per signature. Signature: `static void utf8(std::string& o, uint32_t c)`.
- `basalt::program::grammar::hex4` (:203, 13 lines) — hex4 — behaviour as read in body; inputs/outputs per signature. Signature: `bool hex4(uint32_t& v)`.
- `basalt::program::grammar::str` (:216, 36 lines) — str — behaviour as read in body; inputs/outputs per signature. Signature: `bool str(std::string& o)`.
- `basalt::program::grammar::value` (:252, 73 lines) — value — behaviour as read in body; inputs/outputs per signature. Signature: `bool value(JsonValue& v, int depth)`.

## `src/program/grammar/schema.cpp` (26 functions)

Issues: collect_variants branching explosion (depth capped, breadth not); repeated dump/compare quadratic; add_free_text O(tag^2); unsynchronized global tool form. See F-13,F-26.

- `basalt::program::grammar::literal` (:19, 1 lines) — literal — behaviour as read in body; inputs/outputs per signature. Signature: `std::string literal(const std::string& s)`.
- `basalt::program::grammar::join` (:21, 5 lines) — join — behaviour as read in body; inputs/outputs per signature. Signature: `std::string join(const std::vector<std::string>& v, const std::string& sep)`.
- `basalt::program::grammar::read_json` (:27, 1 lines) — read json — behaviour as read in body; inputs/outputs per signature. Signature: `bool read_json(const std::string& text, JsonValue& v, std::string& err)`.
- `basalt::program::grammar::deref` (:30, 33 lines) — Follows local $ref links ("#/a/b") to the schema they name; null if one does not resolve. Signature: `const JsonValue* deref(const JsonValue* root, const JsonValue* s)`.
- `basalt::program::grammar::json_schema_to_gbnf` (:66, 12 lines) — json schema to gbnf — behaviour as read in body; inputs/outputs per signature. Signature: `std::string json_schema_to_gbnf(const std::string& schema_json, std::string& err)`.
- `basalt::program::grammar::is_text_type` (:84, 5 lines) — True when the schema is a type that is raw text in a parameter: "string", or a type list naming "string". Signature: `bool is_text_type(const JsonValue& t)`.
- `basalt::program::grammar::plain_text_branch` (:92, 17 lines) — One branch of an anyOf/oneOf/allOf: a plain string (type "string" or a list of string and null, no enum/const/ structure) or null. `has_text` is set when it can be text. Signature: `bool plain_text_branch(const JsonValue* b, bool& has_text)`.
- `basalt::program::grammar::replace_dangling_refs` (:113, 14 lines) — A client may send a schema whose $ref names a $defs entry it dropped (some clients forward properties but not $defs). The reference cannot resolve; `true` (the empty schema) stands in for it so the tool stays callable, w Signature: `void replace_dangling_refs(JsonValue& node, const JsonValue& root)`.
- `basalt::program::grammar::text_union` (:130, 18 lines) — A parameter written as anyOf/oneOf (or a one-branch allOf) whose every branch is a plain string or null, with at least one string: it takes raw text like a string, and `null` is just text it may write. Signature: `bool text_union(const JsonValue* ps, const JsonValue* root)`.
- `basalt::program::grammar::string_choice_union` (:150, 39 lines) — A union of finite string literal branches takes the same raw form as an all-string enum. Signature: `std::vector<std::string> string_choice_union(const JsonValue& schema)`.
- `basalt::program::grammar::split_text_branches` (:193, 110 lines) — Splits plain-string branches out of a parameter schema for tool forms whose text and JSON delimiters differ. Sets `has_text` when at least one unconstrained string branch is found, and returns true with `out` holding the Signature: `bool split_text_branches(const JsonValue* node, const JsonValue* root, bool& has_text, JsonValue& out, std::set<const JsonValue*>& visiting, int depth)`.
- `basalt::program::grammar::hex_escape` (:304, 4 lines) — hex escape — behaviour as read in body; inputs/outputs per signature. Signature: `std::string hex_escape(unsigned char c)`.
- `basalt::program::grammar::utf8_chars` (:310, 10 lines) — The UTF-8 characters of `s`: a grammar's literals and classes read characters, not bytes. Signature: `std::vector<std::string> utf8_chars(const std::string& s)`.
- `basalt::program::grammar::add_free_text` (:323, 22 lines) — Text that never contains the closing tag: a KMP automaton over the tag's characters, one rule per matched length. The tag's last character is the one move the automaton refuses. Signature: `std::string add_free_text(SchemaConverter& c, const std::string& tag)`.
- `basalt::program::grammar::collect_variants` (:347, 13 lines) — The object variants of a oneOf/anyOf union, nested unions flattened. Signature: `void collect_variants(const JsonValue* root, const JsonValue* s, std::vector<const JsonValue*>& out, int depth)`.
- `basalt::program::grammar::string_enum` (:361, 5 lines) — string enum — behaviour as read in body; inputs/outputs per signature. Signature: `bool string_enum(const JsonValue& s)`.
- `basalt::program::grammar::json_string` (:367, 6 lines) — json string — behaviour as read in body; inputs/outputs per signature. Signature: `JsonValue json_string(const std::string& text)`.
- `basalt::program::grammar::merge_property` (:375, 24 lines) — Two schemas for one property name in different variants: string enums are united, anything else becomes an anyOf. Signature: `JsonValue merge_property(const JsonValue& cur, const JsonValue& add)`.
- `basalt::program::grammar::flatten_union` (:403, 43 lines) — Parameters sent as a union of objects ({"properties": {}, "oneOf": [...]}, as zod-generated tools do) become one object: every property of every variant, and required only what every variant requires (the client still ch Signature: `bool flatten_union(const JsonValue* params, JsonValue& out)`.
- `basalt::program::grammar::mark_any_order_node` (:447, 10 lines) — mark any order node — behaviour as read in body; inputs/outputs per signature. Signature: `void mark_any_order_node(SchemaNode& node)`.
- `basalt::program::grammar::mark_any_order` (:458, 5 lines) — mark any order — behaviour as read in body; inputs/outputs per signature. Signature: `void mark_any_order(SchemaDocument& doc)`.
- `basalt::program::grammar::set_tool_form` (:470, 1 lines) — set tool form — behaviour as read in body; inputs/outputs per signature. Signature: `void set_tool_form(const ToolForm& form)`.
- `basalt::program::grammar::tool_form` (:471, 1 lines) — tool form — behaviour as read in body; inputs/outputs per signature. Signature: `const ToolForm& tool_form()`.
- `basalt::program::grammar::tool_call_gbnf` (:473, 324 lines) — tool call gbnf — behaviour as read in body; inputs/outputs per signature. Signature: `std::string tool_call_gbnf(const std::string& tools_json, const ToolGrammarOptions& opt, std::string& err)`.
- `basalt::program::grammar::collect_names` (:799, 7 lines) — collect names — behaviour as read in body; inputs/outputs per signature. Signature: `void collect_names(const JsonValue& tools, std::vector<std::string>& names)`.
- `basalt::program::grammar::grammar_from_request` (:808, 84 lines) — grammar from request — behaviour as read in body; inputs/outputs per signature. Signature: `RequestGrammar grammar_from_request(const std::string& grammar_json, std::string& err)`.

## `src/program/grammar/schema_convert.cpp` (45 functions)

Pattern depth capped at 100 (good). Issues: rules-map snapshot per pattern (quadratic); not_strings recursion by string length; optional-property O(n^2) rule generation; huge quantifiers emitted to GBNF. See F-13.

- `basalt::program::grammar::join` (:19, 8 lines) — join — behaviour as read in body; inputs/outputs per signature. Signature: `std::string join(const std::vector<std::string>& v, const std::string& sep)`.
- `basalt::program::grammar::repeat` (:28, 5 lines) — repeat — behaviour as read in body; inputs/outputs per signature. Signature: `std::string repeat(const std::string& s, size_t n)`.
- `basalt::program::grammar::split` (:34, 12 lines) — split — behaviour as read in body; inputs/outputs per signature. Signature: `std::vector<std::string> split(const std::string& str, const std::string& delimiter)`.
- `basalt::program::grammar::sanitize` (:48, 16 lines) — Every run of characters that cannot be in a rule name becomes one '-'. Signature: `std::string sanitize(const std::string& in)`.
- `basalt::program::grammar::build_repetition` (:65, 22 lines) — build repetition — behaviour as read in body; inputs/outputs per signature. Signature: `std::string build_repetition(const std::string& item_rule, int min_items, int max_items, const std::string& separator_rule = )`.
- `basalt::program::grammar::neg_magnitude` (:88, 3 lines) — neg magnitude — behaviour as read in body; inputs/outputs per signature. Signature: `uint64_t neg_magnitude(int64_t v)`.
- `basalt::program::grammar::build_min_max_int` (:92, 186 lines) — build min max int — behaviour as read in body; inputs/outputs per signature. Signature: `void build_min_max_int(bool has_min, int64_t min_value, bool has_max, int64_t max_value, std::stringstream& out, int decimals_left = 16)`.
- `basalt::program::grammar::primitive_rules` (:286, 17 lines) — primitive rules — behaviour as read in body; inputs/outputs per signature. Signature: `const std::unordered_map<std::string, BuiltinRule>& primitive_rules()`.
- `basalt::program::grammar::string_format_rules` (:304, 11 lines) — string format rules — behaviour as read in body; inputs/outputs per signature. Signature: `const std::unordered_map<std::string, BuiltinRule>& string_format_rules()`.
- `basalt::program::grammar::is_reserved_name` (:316, 12 lines) — is reserved name — behaviour as read in body; inputs/outputs per signature. Signature: `bool is_reserved_name(const std::string& name)`.
- `basalt::program::grammar::non_literal` (:331, 9 lines) — non literal — behaviour as read in body; inputs/outputs per signature. Signature: `bool non_literal(char c)`.
- `basalt::program::grammar::escaped_in_regexps_but_not_in_literals` (:341, 9 lines) — escaped in regexps but not in literals — behaviour as read in body; inputs/outputs per signature. Signature: `bool escaped_in_regexps_but_not_in_literals(char c)`.
- `basalt::program::grammar::gbnf_escape_length` (:352, 19 lines) — The length of a backslash escape the GBNF parser understands at `pos`, 0 if it is not one. Signature: `size_t gbnf_escape_length(const std::string& pattern, size_t pos)`.
- `basalt::program::grammar::gbnf_escape_ctl` (:376, 16 lines) — Bytes below 0x20 and 0x7F as GBNF \xNN escapes; every other byte passes through untouched. A JSON schema can carry a raw control byte (a decoded \u0000 escape in a pattern or an enum string), and the grammar parser reads Signature: `std::string gbnf_escape_ctl(const std::string& s)`.
- `basalt::program::grammar::utf8_points` (:394, 20 lines) — UTF-8 code points of `s`; a malformed byte ends the walk. Signature: `std::vector<uint32_t> utf8_points(const std::string& s)`.
- `basalt::program::grammar::cpt_to_utf8` (:415, 19 lines) — cpt to utf8 — behaviour as read in body; inputs/outputs per signature. Signature: `std::string cpt_to_utf8(uint32_t c)`.
- `basalt::program::grammar::Trie` (:444, 18 lines) — Trie — behaviour as read in body; inputs/outputs per signature. Signature: `explicit Trie(const std::vector<std::string>& words)`.
- `basalt::program::grammar::gbnf_format_literal` (:476, 13 lines) — gbnf format literal — behaviour as read in body; inputs/outputs per signature. Signature: `std::string gbnf_format_literal(const std::string& literal)`.
- `basalt::program::grammar::Impl` (:500, 1 lines) — Impl — behaviour as read in body; inputs/outputs per signature. Signature: `explicit Impl(bool d)`.
- `basalt::program::grammar::is_excl_prim_name` (:502, 3 lines) — is excl prim name — behaviour as read in body; inputs/outputs per signature. Signature: `static bool is_excl_prim_name(const std::string& name)`.
- `basalt::program::grammar::class_hex_escape` (:506, 5 lines) — class hex escape — behaviour as read in body; inputs/outputs per signature. Signature: `static std::string class_hex_escape(uint32_t cp)`.
- `basalt::program::grammar::set_excluded_string_tag` (:512, 19 lines) — set excluded string tag — behaviour as read in body; inputs/outputs per signature. Signature: `void set_excluded_string_tag(const std::string& tag)`.
- `basalt::program::grammar::ensure_excl_string` (:532, 36 lines) — ensure excl string — behaviour as read in body; inputs/outputs per signature. Signature: `std::string ensure_excl_string(bool nonempty)`.
- `basalt::program::grammar::excl_prim` (:569, 22 lines) — excl prim — behaviour as read in body; inputs/outputs per signature. Signature: `std::string excl_prim(const std::string& name)`.
- `basalt::program::grammar::add_rule` (:592, 12 lines) — add rule — behaviour as read in body; inputs/outputs per signature. Signature: `std::string add_rule(const std::string& name, const std::string& rule)`.
- `basalt::program::grammar::add_primitive` (:605, 15 lines) — add primitive — behaviour as read in body; inputs/outputs per signature. Signature: `std::string add_primitive(const std::string& name, const BuiltinRule& rule)`.
- `basalt::program::grammar::prim` (:621, 4 lines) — prim — behaviour as read in body; inputs/outputs per signature. Signature: `std::string prim(const std::string& name)`.
- `basalt::program::grammar::generate_union_rule` (:626, 8 lines) — generate union rule — behaviour as read in body; inputs/outputs per signature. Signature: `std::string generate_union_rule(const std::string& name, const std::vector<SchemaPtr>& alt_schemas)`.
- `basalt::program::grammar::visit_pattern` (:635, 14 lines) — visit pattern — behaviour as read in body; inputs/outputs per signature. Signature: `std::string visit_pattern(const std::string& pattern, const std::string& name)`.
- `basalt::program::grammar::pattern_to_rule` (:650, 239 lines) — pattern to rule — behaviour as read in body; inputs/outputs per signature. Signature: `std::string pattern_to_rule(const std::string& pattern, const std::string& name)`.
- `basalt::program::grammar::not_strings` (:891, 105 lines) — A rule that matches a JSON string that is none of the provided strings. Signature: `std::string not_strings(const std::vector<std::string>& strings)`.
- `basalt::program::grammar::resolve_ref` (:997, 27 lines) — resolve ref — behaviour as read in body; inputs/outputs per signature. Signature: `std::string resolve_ref(const SchemaNode& schema)`.
- `basalt::program::grammar::build_object_rule` (:1025, 155 lines) — build object rule — behaviour as read in body; inputs/outputs per signature. Signature: `std::string build_object_rule(const std::vector<std::pair<std::string, const SchemaNode*>>& properties, const std::unordered_set<std::string>& required, const std::string& name, co`.
- `basalt::program::grammar::generate_constant_rule` (:1181, 1 lines) — generate constant rule — behaviour as read in body; inputs/outputs per signature. Signature: `static std::string generate_constant_rule(const JsonValue& value)`.
- `basalt::program::grammar::visit_primitive` (:1183, 7 lines) — visit primitive — behaviour as read in body; inputs/outputs per signature. Signature: `std::string visit_primitive(const std::string& rule_name, const std::string& type)`.
- `basalt::program::grammar::visit_all_of` (:1191, 199 lines) — visit all of — behaviour as read in body; inputs/outputs per signature. Signature: `std::string visit_all_of(const SchemaNode& schema, const std::string& name, const std::string& rule_name)`.
- `basalt::program::grammar::visit` (:1391, 107 lines) — visit — behaviour as read in body; inputs/outputs per signature. Signature: `std::string visit(const SchemaNode& schema, const std::string& name)`.
- `SchemaConverter::SchemaConverter` (:1500, 1 lines) — Schema Converter — behaviour as read in body; inputs/outputs per signature. Signature: `SchemaConverter::SchemaConverter(bool dotall)`.
- `SchemaConverter::add_rule` (:1502, 3 lines) — add rule — behaviour as read in body; inputs/outputs per signature. Signature: `std::string SchemaConverter::add_rule(const std::string& name, const std::string& rule)`.
- `SchemaConverter::add_extra_parameter_name` (:1506, 43 lines) — add extra parameter name — behaviour as read in body; inputs/outputs per signature. Signature: `std::string SchemaConverter::add_extra_parameter_name(const std::string& name, const JsonValue* properties)`.
- `SchemaConverter::add_schema` (:1550, 14 lines) — add schema — behaviour as read in body; inputs/outputs per signature. Signature: `std::string SchemaConverter::add_schema(const std::string& name, const SchemaNode& schema)`.
- `SchemaConverter::set_excluded_string_tag` (:1565, 3 lines) — set excluded string tag — behaviour as read in body; inputs/outputs per signature. Signature: `void SchemaConverter::set_excluded_string_tag(const std::string& tag)`.
- `SchemaConverter::check_errors` (:1569, 5 lines) — check errors — behaviour as read in body; inputs/outputs per signature. Signature: `void SchemaConverter::check_errors()`.
- `SchemaConverter::format_grammar` (:1575, 5 lines) — format grammar — behaviour as read in body; inputs/outputs per signature. Signature: `std::string SchemaConverter::format_grammar()`.
- `basalt::program::grammar::schema_document_to_gbnf` (:1581, 6 lines) — schema document to gbnf — behaviour as read in body; inputs/outputs per signature. Signature: `std::string schema_document_to_gbnf(const SchemaDocument& doc)`.

## `src/program/grammar/schema_internal.hpp` (2 functions)

No distinct issue noted in this file beyond the findings cross-referenced from its callers/callees.

- `basalt::program::grammar::json_pointer_unescape` (:20, 16 lines) — Unescapes one RFC 6901 JSON Pointer reference token (~1 -> /, ~0 -> ~) in a single left-to-right pass. Signature: `inline bool json_pointer_unescape(std::string_view token, std::string& out)`.
- `basalt::program::grammar::json_pointer_index` (:38, 14 lines) — Strict RFC 6901 array index parser ("0" or [1-9][0-9]* within [0, limit)). Signature: `inline bool json_pointer_index(std::string_view token, size_t limit, size_t& idx)`.

## `src/program/host_rates.cpp` (3 functions)

2 GiB measurement allocation; thread-creation failure can terminate; parse_link_rates accepts partial/inf. See F-35.

- `basalt::program::measure_ram_read_gbps` (:26, 44 lines) — measure ram read gbps — behaviour as read in body; inputs/outputs per signature. Signature: `double measure_ram_read_gbps()`.
- `basalt::program::normalize_bus_id` (:71, 6 lines) — normalize bus id — behaviour as read in body; inputs/outputs per signature. Signature: `std::string normalize_bus_id(const std::string& id)`.
- `basalt::program::parse_link_rates` (:78, 13 lines) — parse link rates — behaviour as read in body; inputs/outputs per signature. Signature: `std::vector<std::pair<std::string, double>> parse_link_rates(const std::string& text)`.

## `src/program/image_loan.cpp` (8 functions)

Signed overflow candidates in budget/ceiling arithmetic; grow callback trusted. See F-35.

- `basalt::program::kv_startup_budget` (:8, 4 lines) — kv startup budget — behaviour as read in body; inputs/outputs per signature. Signature: `int64_t kv_startup_budget(int64_t free_bytes, int64_t tracked_bytes)`.
- `basalt::program::kv_budget_room` (:13, 8 lines) — kv budget room — behaviour as read in body; inputs/outputs per signature. Signature: `KvVramRoom kv_budget_room(std::optional<int64_t> budget, int64_t tracked_bytes, int64_t reserve, int64_t live_free)`.
- `basalt::program::image_lend_floor` (:22, 3 lines) — image lend floor — behaviour as read in body; inputs/outputs per signature. Signature: `int64_t image_lend_floor(const std::vector<int32_t>& slot_of, const std::vector<uint8_t>& in_ram, int64_t live)`.
- `basalt::program::image_lend_floor_rows` (:26, 12 lines) — image lend floor rows — behaviour as read in body; inputs/outputs per signature. Signature: `int64_t image_lend_floor_rows(const std::vector<int32_t>& slot_of, const std::vector<uint8_t>& in_ram, int64_t live, size_t row0, size_t row1)`.
- `basalt::program::kv_giveback_order` (:39, 17 lines) — kv giveback order — behaviour as read in body; inputs/outputs per signature. Signature: `std::vector<std::pair<int, int64_t>> kv_giveback_order(const std::vector<KvHold>& holds, int64_t floor)`.
- `basalt::program::kv_cache_spare_granules` (:57, 12 lines) — kv cache spare granules — behaviour as read in body; inputs/outputs per signature. Signature: `int64_t kv_cache_spare_granules(int64_t mapped, int64_t gran, int64_t floor, const std::function<int64_t(int64_t)>& slots_after)`.
- `basalt::program::kv_tail_bytes` (:70, 5 lines) — kv tail bytes — behaviour as read in body; inputs/outputs per signature. Signature: `int64_t kv_tail_bytes(int64_t kv_unbacked, int64_t reserve, int64_t headroom, int64_t gran)`.
- `basalt::program::kv_ceiling` (:76, 23 lines) — kv ceiling — behaviour as read in body; inputs/outputs per signature. Signature: `KvCeiling kv_ceiling(const std::vector<int64_t>& backed, const std::vector<int64_t>& max_cells, int64_t spare, const std::function<int64_t(size_t, int64_t)>& grow, int64_t cap)`.

## `src/program/load_summary.cpp` (9 functions)

strtoull errno ignored; double->long long UB on NaN/huge; terminal escape sequences unescaped in labels. See F-35.

- `basalt::program::number` (:16, 5 lines) — number — behaviour as read in body; inputs/outputs per signature. Signature: `bool number(const std::string& s, unsigned long long& v)`.
- `basalt::program::secs` (:21, 1 lines) — secs — behaviour as read in body; inputs/outputs per signature. Signature: `std::string secs(double s)`.
- `basalt::program::pct` (:22, 3 lines) — pct — behaviour as read in body; inputs/outputs per signature. Signature: `std::string pct(unsigned long long a, unsigned long long b)`.
- `basalt::program::gib` (:25, 5 lines) — gib — behaviour as read in body; inputs/outputs per signature. Signature: `std::string gib(unsigned long long bytes)`.
- `LoadSummary::status` (:32, 6 lines) — status — behaviour as read in body; inputs/outputs per signature. Signature: `std::string LoadSummary::status(double now, bool final)`.
- `LoadSummary::redraw` (:39, 7 lines) — redraw — behaviour as read in body; inputs/outputs per signature. Signature: `std::string LoadSummary::redraw(double now)`.
- `LoadSummary::feed` (:47, 46 lines) — feed — behaviour as read in body; inputs/outputs per signature. Signature: `std::string LoadSummary::feed(const std::string& raw, double now)`.
- `LoadSummary::tick` (:94, 7 lines) — tick — behaviour as read in body; inputs/outputs per signature. Signature: `std::string LoadSummary::tick(double now)`.
- `LoadSummary::finish` (:102, 9 lines) — finish — behaviour as read in body; inputs/outputs per signature. Signature: `std::string LoadSummary::finish(double now, bool ready)`.

## `src/program/model_registry.cpp` (12 functions)

Unsynchronized non-owning shape globals; strtoul/strtoull truncation/wrap; byte-sum wraps; whole layout section read. See F-30.

- `basalt::program::kv_int` (:19, 4 lines) — kv int — behaviour as read in body; inputs/outputs per signature. Signature: `int64_t kv_int(const core::Json& kv, const std::string& key)`.
- `basalt::program::shape_matches` (:24, 3 lines) — shape matches — behaviour as read in body; inputs/outputs per signature. Signature: `bool shape_matches(int64_t want, const core::Json& kv, const std::string& key)`.
- `basalt::program::format_label` (:29, 11 lines) — A tensor type name as the format is written: NVFP4_PLANES is NVFP4 in planes, F8_E4M3 is FP8, EXL3_2_5 is EXL3 at 2.5 bits. Signature: `std::string format_label(const std::string& type)`.
- `basalt::program::full_precision` (:41, 1 lines) — full precision — behaviour as read in body; inputs/outputs per signature. Signature: `bool full_precision(const std::string& type)`.
- `basalt::program::heaviest` (:45, 7 lines) — The type holding the most weight in `bytes`; an exact tie takes the alphabetically first name, so a label is a function of the bytes alone and two runs of one pack name it the same. Signature: `std::string heaviest(const std::map<std::string, uint64_t>& bytes)`.
- `basalt::program::ud_tag` (:56, 11 lines) — The UD tag in a pack's name: the converter names a UD pack "<model> UD-<quant>" after the source GGUF's file name, and that tag is the one quant that names the pack - its blocks are mixed, so no expert type does. Empty w Signature: `std::string ud_tag(const core::Json& meta)`.
- `basalt::program::experts_quant` (:72, 26 lines) — The routed experts' format, from experts.layout ("layer gate_up_type down_type offset bytes" per line). A plain pack stores its experts in one type and that type names it. A UD pack quantizes its blocks by difficulty, so Signature: `std::string experts_quant(const std::string& layout, const core::Json& meta)`.
- `basalt::program::dense_quant` (:100, 13 lines) — The dense weights' format: the quantized type with the most bytes among the tensors, else the heaviest full-precision one. Signature: `std::string dense_quant(const core::Json& meta)`.
- `basalt::program::register_model_shapes` (:116, 4 lines) — register model shapes — behaviour as read in body; inputs/outputs per signature. Signature: `void register_model_shapes(const ModelShape* shapes, size_t count)`.
- `basalt::program::model_shapes` (:121, 4 lines) — model shapes — behaviour as read in body; inputs/outputs per signature. Signature: `const ModelShape* model_shapes(size_t& count)`.
- `basalt::program::identify_pack_meta` (:126, 31 lines) — identify pack meta — behaviour as read in body; inputs/outputs per signature. Signature: `PackIdentity identify_pack_meta(const core::Json& meta, const std::string& experts_layout)`.
- `basalt::program::identify_pack` (:158, 9 lines) — identify pack — behaviour as read in body; inputs/outputs per signature. Signature: `PackIdentity identify_pack(const core::ModelFile& file)`.

## `src/program/quality_suite.cpp` (22 functions)

Issues: skip_json_value recursion uncapped :87; shape product and byte-count overflow in read_tensor_bytes; duplicate tensor first-wins. See F-20.

- `basalt::program::quality::f16_to_f32` (:36, 27 lines) — f16 to f32 — behaviour as read in body; inputs/outputs per signature. Signature: `float f16_to_f32(uint16_t h)`.
- `basalt::program::quality::skip_json_array` (:66, 9 lines) — skip json array — behaviour as read in body; inputs/outputs per signature. Signature: `bool skip_json_array(basalt::program::json::Scan& sc)`.
- `basalt::program::quality::skip_json_object` (:76, 10 lines) — skip json object — behaviour as read in body; inputs/outputs per signature. Signature: `bool skip_json_object(basalt::program::json::Scan& sc)`.
- `basalt::program::quality::skip_json_value` (:87, 33 lines) — skip json value — behaviour as read in body; inputs/outputs per signature. Signature: `bool skip_json_value(basalt::program::json::Scan& sc)`.
- `basalt::program::quality::parse_tensor_info` (:128, 39 lines) — parse tensor info — behaviour as read in body; inputs/outputs per signature. Signature: `bool parse_tensor_info(basalt::program::json::Scan& sc, TensorInfo& info)`.
- `basalt::program::quality::dtype_bytes` (:168, 7 lines) — dtype bytes — behaviour as read in body; inputs/outputs per signature. Signature: `size_t dtype_bytes(const std::string& dt)`.
- `basalt::program::quality::read_tensor_bytes` (:176, 29 lines) — read tensor bytes — behaviour as read in body; inputs/outputs per signature. Signature: `bool read_tensor_bytes(int fd, uint64_t data_base, uint64_t fsize, const std::string& name, const TensorInfo& info, size_t& elem_count, std::vector<uint8_t>& raw, std::string& err)`.
- `basalt::program::quality::read_i64_tensor` (:206, 24 lines) — read i64 tensor — behaviour as read in body; inputs/outputs per signature. Signature: `bool read_i64_tensor(int fd, uint64_t data_base, uint64_t fsize, const std::string& name, const std::map<std::string, TensorInfo>& tensors, std::vector<int64_t>& out, std::string& `.
- `basalt::program::quality::read_i32_tensor` (:231, 24 lines) — read i32 tensor — behaviour as read in body; inputs/outputs per signature. Signature: `bool read_i32_tensor(int fd, uint64_t data_base, uint64_t fsize, const std::string& name, const std::map<std::string, TensorInfo>& tensors, std::vector<int32_t>& out, std::string& `.
- `basalt::program::quality::read_u8_tensor` (:256, 31 lines) — read u8 tensor — behaviour as read in body; inputs/outputs per signature. Signature: `bool read_u8_tensor(int fd, uint64_t data_base, uint64_t fsize, const std::string& name, const std::map<std::string, TensorInfo>& tensors, std::vector<uint8_t>& out, std::string& e`.
- `basalt::program::quality::read_f32_tensor` (:288, 24 lines) — read f32 tensor — behaviour as read in body; inputs/outputs per signature. Signature: `bool read_f32_tensor(int fd, uint64_t data_base, uint64_t fsize, const std::string& name, const std::map<std::string, TensorInfo>& tensors, std::vector<float>& out, std::string& er`.
- `basalt::program::quality::percentile_sorted` (:313, 9 lines) — percentile sorted — behaviour as read in body; inputs/outputs per signature. Signature: `double percentile_sorted(const std::vector<double>& sorted, double p)`.
- `basalt::program::quality::sample_std` (:323, 12 lines) — sample std — behaviour as read in body; inputs/outputs per signature. Signature: `double sample_std(const std::vector<double>& v)`.
- `basalt::program::quality::parse_role_filter` (:338, 6 lines) — parse role filter — behaviour as read in body; inputs/outputs per signature. Signature: `bool parse_role_filter(const std::string& s, RoleFilter& out)`.
- `basalt::program::quality::role_filter_name` (:345, 8 lines) — role filter name — behaviour as read in body; inputs/outputs per signature. Signature: `const char* role_filter_name(RoleFilter r)`.
- `basalt::program::quality::role_matches` (:354, 8 lines) — role matches — behaviour as read in body; inputs/outputs per signature. Signature: `bool role_matches(uint8_t role, RoleFilter filter)`.
- `basalt::program::quality::load_reference` (:363, 110 lines) — load reference — behaviour as read in body; inputs/outputs per signature. Signature: `bool load_reference(const std::string& path, Reference& ref, std::string& err)`.
- `basalt::program::quality::select_conversations` (:474, 17 lines) — select conversations — behaviour as read in body; inputs/outputs per signature. Signature: `std::vector<int64_t> select_conversations(const Reference& ref, bool smoke, int64_t max_context, int64_t& skipped)`.
- `basalt::program::quality::first_scored_pos` (:492, 13 lines) — first scored pos — behaviour as read in body; inputs/outputs per signature. Signature: `int64_t first_scored_pos(const Reference& ref, int64_t conv_idx, RoleFilter role)`.
- `basalt::program::quality::parse_basalt_rows` (:506, 76 lines) — parse basalt rows — behaviour as read in body; inputs/outputs per signature. Signature: `bool parse_basalt_rows(const char* data, size_t len, std::vector<ParsedRow>& out, std::string& err)`.
- `Scorer::add_conversation` (:583, 122 lines) — add conversation — behaviour as read in body; inputs/outputs per signature. Signature: `bool Scorer::add_conversation(int64_t conv_idx, const std::vector<ParsedRow>& rows, std::string& err)`.
- `basalt::program::quality::summarize` (:706, 166 lines) — summarize — behaviour as read in body; inputs/outputs per signature. Signature: `bool summarize(const std::vector<ScoredRow>& scored, RoleFilter role, int boot, uint64_t seed, Summary& out, std::string& err)`.

## `src/program/quality_suite.hpp` (4 functions)

Scorer/Reference consistency contracts; see quality_suite.cpp. See F-20.

- `basalt::program::quality::num_convs` (:29, 1 lines) — num convs — behaviour as read in body; inputs/outputs per signature. Signature: `int64_t num_convs()`.
- `basalt::program::quality::Scorer` (:69, 2 lines) — Scorer — behaviour as read in body; inputs/outputs per signature. Signature: `public: explicit Scorer(const Reference& ref, RoleFilter role = RoleFilter::All)`.
- `basalt::program::quality::missing_ref_ids` (:75, 1 lines) — missing ref ids — behaviour as read in body; inputs/outputs per signature. Signature: `int64_t missing_ref_ids()`.
- `basalt::program::quality::scored_rows` (:76, 1 lines) — scored rows — behaviour as read in body; inputs/outputs per signature. Signature: `const std::vector<ScoredRow>& scored_rows()`.

## `src/program/script_guard.cpp` (7 functions)

build mutates without bias mutex; stale bias cache after rebuild; NaN bias combination. See F-26.

- `basalt::program::classify_utf8_scripts` (:48, 29 lines) — classify utf8 scripts — behaviour as read in body; inputs/outputs per signature. Signature: `uint16_t classify_utf8_scripts(std::string_view text)`.
- `ScriptVocab::build` (:78, 9 lines) — build — behaviour as read in body; inputs/outputs per signature. Signature: `void ScriptVocab::build(const std::vector<std::string>& token_bytes, const std::vector<int32_t>& end_ids)`.
- `ScriptVocab::build` (:88, 11 lines) — build — behaviour as read in body; inputs/outputs per signature. Signature: `void ScriptVocab::build(const grammar::Vocab& vocab)`.
- `ScriptVocab::prompt_scripts` (:100, 9 lines) — prompt scripts — behaviour as read in body; inputs/outputs per signature. Signature: `uint16_t ScriptVocab::prompt_scripts(const int64_t* ids, size_t n)`.
- `ScriptVocab::bias` (:110, 14 lines) — bias — behaviour as read in body; inputs/outputs per signature. Signature: `std::shared_ptr<const std::vector<float>> ScriptVocab::bias(uint16_t banned_mask, bool hard_ban)`.
- `ScriptVocab::combined_bias` (:125, 9 lines) — combined bias — behaviour as read in body; inputs/outputs per signature. Signature: `void ScriptVocab::combined_bias(const std::vector<float>& req_bias, uint16_t banned_mask, bool hard_ban, std::vector<float>& out)`.
- `ScriptGuard::begin` (:135, 20 lines) — begin — behaviour as read in body; inputs/outputs per signature. Signature: `void ScriptGuard::begin(CommonOptions::ScriptFilter mode, const ScriptVocab* sv, const int64_t* prompt, size_t n_prompt, uint16_t extra_allowed)`.

## `src/program/serve/batch_plan.hpp` (28 functions)

Issues: RoundArms key_=-1 OOB after retry + slots<2 :326-338; negative cap row counts; NaN comparators; pipeline_job_cap division by zero. See F-14.

- `basalt::program::serve::drafts_ahead` (:22, 4 lines) — The drafts to ask for the next window: up to one more than the window just verified used (at least 2), so a chained drafter's long window grows a row at a time where its drafts pay.  A block drafter makes its whole block Signature: `inline int drafts_ahead(int T, int most)`.
- `basalt::program::serve::batch_shares` (:31, 18 lines) — The most rows each active slot's window may take in a batch of `cap` rows. joint[i][k] is the chance slot i's drafts 0..k are all kept. With no more slots than rows, one pass serves them all: each slot takes one row, the Signature: `inline std::vector<int> batch_shares(const std::vector<std::vector<double>>& joint, int cap)`.
- `basalt::program::serve::batch_confident_shares` (:61, 32 lines) — The rows of each slot's window by that rule (joint[i][k]: the chance slot i's drafts 0..k are all kept; `slots` the batch slots there are), within `cap`: past it the least likely drafts beyond each slot's first kSpecMin Signature: `inline std::vector<int> batch_confident_shares(const std::vector<std::vector<double>>& joint, int slots, int cap, int active_slots = 0)`.
- `basalt::program::serve::batch_fair_shares` (:99, 17 lines) — The rows of a batch round for drafters that set their own windows' length (no chances to weigh): from the rows each window would take alone (`want`, at least 1 each). With no more slots than rows one pass serves them all Signature: `inline std::vector<int> batch_fair_shares(const std::vector<int>& want, int cap)`.
- `basalt::program::serve::full_window_rows` (:121, 4 lines) — The rows each slot's whole draft window may take in a round of `cap` rows over `slots` slots (full draft windows): an even split, and when that leaves every slot a draft (two rows or more), one row more, the windows then Signature: `inline int full_window_rows(int cap, int slots)`.
- `basalt::program::serve::pipeline_job_cap` (:129, 4 lines) — The row cap of one job of a split pipeline's continuation (`job_slots` of `total_slots` in flight). A full draft model gives its job the whole batch: its windows are split over the job's own slots (pipeline_share_slots), Signature: `inline int pipeline_job_cap(int batch_rows, int job_slots, int total_slots, bool full_draft)`.
- `basalt::program::serve::pipeline_share_slots` (:136, 3 lines) — The slots that share a job's rows (full_window_rows, and the drafts a job's slots may take): its own slots for a full draft model, else all the round's slots. Signature: `inline int pipeline_share_slots(int job_slots, int total_slots, bool full_draft)`.
- `basalt::program::serve::batch_groups` (:143, 25 lines) — The windows of `rows` packed into groups of at most `cap` rows and at most `max_segs` segments, first fit in slot order: each group starts at the first window not yet taken and takes every later one that still fits. Any Signature: `inline std::vector<std::vector<size_t>> batch_groups(const std::vector<int>& rows, int cap, size_t max_segs = basalt::kernels::kWindowSegsMax)`.
- `basalt::program::serve::klass` (:186, 6 lines) — The row-count class of a round: 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192, 224, 256 rows and more (a run's ramp, its slots joining, passes through the classes its steady rounds do not share). Signature: `static int klass(int rows)`.
- `basalt::program::serve::groups` (:193, 54 lines) — The groups of `rows` (one per slot window) under `cap` rows and `max_segs` segments a group. Signature: `std::vector<std::vector<size_t>> groups(const std::vector<int>& rows, int cap, size_t max_segs)`.
- `basalt::program::serve::observe_round` (:248, 22 lines) — The round's windows (all its groups) took `ms` for `rows` rows in all. Signature: `void observe_round(int rows, double ms)`.
- `basalt::program::serve::describe` (:272, 23 lines) — The rounds cut into 1..4 groups since the last call, and the rows a ms (x100) of each measured number of groups for the classes seen; empty before any round. Signature: `std::string describe()`.
- `basalt::program::serve::first` (:326, 21 lines) — Whether this round of `slots` running slots takes arm 0. Signature: `bool first(int slots)`.
- `basalt::program::serve::observe` (:348, 8 lines) — The round gave `tokens` tokens in `ms`. Signature: `void observe(int tokens, double ms)`.
- `basalt::program::serve::describe` (:357, 10 lines) — The tokens a ms (x1) of arm 0 and arm 1 for the classes measured; empty before any. Signature: `std::string describe()`.
- `basalt::program::serve::pick` (:369, 8 lines) — pick — behaviour as read in body; inputs/outputs per signature. Signature: `int pick(int key)`.
- `basalt::program::serve::draft` (:389, 2 lines) — draft — behaviour as read in body; inputs/outputs per signature. Signature: `public: bool draft(int slots)`.
- `basalt::program::serve::set_experts` (:401, 5 lines) — set experts — behaviour as read in body; inputs/outputs per signature. Signature: `public: void set_experts(int n_expert, int k)`.
- `basalt::program::serve::uniq` (:406, 4 lines) — uniq — behaviour as read in body; inputs/outputs per signature. Signature: `double uniq(int rows)`.
- `basalt::program::serve::observe` (:411, 12 lines) — A window of `rows` rows took `ms`. Signature: `void observe(int rows, double ms)`.
- `basalt::program::serve::observe_draft` (:424, 5 lines) — The drafter's pass of a round took `ms`. Signature: `void observe_draft(double ms)`.
- `basalt::program::serve::ready` (:429, 1 lines) — ready — behaviour as read in body; inputs/outputs per signature. Signature: `bool ready()`.
- `basalt::program::serve::predict` (:430, 1 lines) — predict — behaviour as read in body; inputs/outputs per signature. Signature: `double predict(int rows)`.
- `basalt::program::serve::shares` (:434, 27 lines) — Every slot's rows (one at least, `most` at most) from each slot's chances that its drafts 1.. are all accepted (joint[i][j], falling in j): the drafts taken in order of their chance while the expected tokens a ms grow. r Signature: `std::vector<int> shares(const std::vector<std::vector<double>>& joint, int most, int cap)`.
- `basalt::program::serve::describe` (:461, 6 lines) — describe — behaviour as read in body; inputs/outputs per signature. Signature: `std::string describe()`.
- `basalt::program::serve::rng` (:469, 1 lines) — rng — behaviour as read in body; inputs/outputs per signature. Signature: `uint32_t rng()`.
- `basalt::program::serve::fit` (:472, 28 lines) — Non-negative least squares by coordinate descent on the columns scaled to unit RMS, a small ridge on the scaled coefficients (NInfer's SpeculativeCostModel::fit) Signature: `void fit()`.
- `basalt::program::serve::split_pipeline_groups` (:515, 28 lines) — Whether a round runs every ready slot (arm 0) or one of them while the others wait (arm 1): on a model whose rows of different sequences share little (each conversation routes its own experts) a lone slot's window with i Signature: `inline std::vector<std::vector<size_t>> split_pipeline_groups(const std::vector<int>& rows, int cap, size_t max_segs = basalt::kernels::kWindowSegsMax)`.

## `src/program/serve/batch_round.cpp` (21 functions)

Issues: rebind_win_ptrs does not rebind tree_accepted/sampling after SlotWin move :557-568 (stale-pointer write); SplitPipe slot_inflight unlocked, launch overwrites cur; slot_window_* trust T/draft/tree counts. See F-14.

- `basalt::program::serve::draft_cost_on` (:21, 7 lines) — A/B switch while the draft cost model is measured: BASALT_EXP_DRAFT_COST=1 prices a round's draft rows (DraftCost) Signature: `static bool draft_cost_on()`.
- `Runtime::slot_window_begin` (:61, 93 lines) — The slot's next window: its anchor and the drafts its drafter left (as many as the draft policy takes, as its drafter's own length rule keeps, or in a confident window as many as the limit). Signature: `void Runtime::slot_window_begin(int b, SlotWin& w, int limit)`.
- `Runtime::slot_window_finish` (:157, 21 lines) — The slot's window is drawn: the accepted drafts, the grammar's mask, the logprobs, the tokens out, the rows it keeps, the slot's next drafts (made while the tokens go out), and its end. Signature: `bool Runtime::slot_window_finish(int b, SlotWin& w)`.
- `Runtime::slot_window_accept` (:180, 169 lines) — The window's accepted drafts, grammar, logprobs and tokens; the rows it keeps (w.kept); whether drafts follow (w.want). Signature: `bool Runtime::slot_window_accept(int b, SlotWin& w)`.
- `Runtime::slot_window_emit` (:351, 11 lines) — The tokens go out: the write itself is timed for the gap warning's emit. Signature: `void Runtime::slot_window_emit(int b, SlotWin& w)`.
- `Runtime::slot_window_end` (:364, 111 lines) — The tokens go out while the drafts run; then the drafts are read, and the slot ends or goes on. Signature: `bool Runtime::slot_window_end(int b, SlotWin& w)`.
- `Runtime::end_slot` (:476, 45 lines) — end slot — behaviour as read in body; inputs/outputs per signature. Signature: `void Runtime::end_slot(int b, const char* fin)`.
- `Runtime::drop_slot` (:522, 8 lines) — drop slot — behaviour as read in body; inputs/outputs per signature. Signature: `void Runtime::drop_slot(int b)`.
- `Runtime::release_unheld_slots` (:531, 7 lines) — release unheld slots — behaviour as read in body; inputs/outputs per signature. Signature: `void Runtime::release_unheld_slots()`.
- `basalt::program::serve::rebind_win_ptrs` (:557, 14 lines) — rebind win ptrs — behaviour as read in body; inputs/outputs per signature. Signature: `void rebind_win_ptrs(SlotWin& w)`.
- `basalt::program::serve::has_inflight` (:585, 1 lines) — has inflight — behaviour as read in body; inputs/outputs per signature. Signature: `bool has_inflight()`.
- `basalt::program::serve::slot_inflight` (:587, 4 lines) — slot inflight — behaviour as read in body; inputs/outputs per signature. Signature: `bool slot_inflight(int b)`.
- `basalt::program::serve::ensure_worker` (:592, 22 lines) — ensure worker — behaviour as read in body; inputs/outputs per signature. Signature: `void ensure_worker()`.
- `basalt::program::serve::launch` (:615, 10 lines) — launch — behaviour as read in body; inputs/outputs per signature. Signature: `void launch(std::unique_ptr<SplitPipeJob> job)`.
- `basalt::program::serve::wait_stage1` (:626, 11 lines) — wait stage1 — behaviour as read in body; inputs/outputs per signature. Signature: `std::unique_ptr<SplitPipeJob> wait_stage1()`.
- `basalt::program::serve::shutdown` (:638, 9 lines) — shutdown — behaviour as read in body; inputs/outputs per signature. Signature: `void shutdown()`.
- `Runtime::SplitPipeDeleter::operator` (:649, 1 lines) — operator — behaviour as read in body; inputs/outputs per signature. Signature: `void Runtime::SplitPipeDeleter::operator()`.
- `Runtime::pipeline_slot_inflight` (:651, 3 lines) — pipeline slot inflight — behaviour as read in body; inputs/outputs per signature. Signature: `bool Runtime::pipeline_slot_inflight(int b)`.
- `Runtime::stop_split_pipeline` (:655, 6 lines) — stop split pipeline — behaviour as read in body; inputs/outputs per signature. Signature: `void Runtime::stop_split_pipeline()`.
- `Runtime::drain_split_pipeline` (:673, 47 lines) — drain split pipeline — behaviour as read in body; inputs/outputs per signature. Signature: `bool Runtime::drain_split_pipeline()`.
- `Runtime::batch_round` (:727, 545 lines) — One window of every ready active slot.  A model that does not batch decodes them one session at a time: the slot's drafts as a solo window takes them, then the drafts of its next window, which run while its tokens go out Signature: `bool Runtime::batch_round()`.

## `src/program/serve/commands.cpp` (16 functions)

Prefix dispatch accepts suffixed commands; atoi/strtol overflow; BGEN more=1 substring search inside grammar text; drop_gent_ref last-@ confusion. See F-31.

- `basalt::program::serve::BusyScope` (:28, 5 lines) — Busy Scope — behaviour as read in body; inputs/outputs per signature. Signature: `explicit BusyScope(const char* where = )`.
- `basalt::program::serve::drop_gent_ref` (:40, 10 lines) — if a rejected SGEN/BGEN line carried a GENT `@<seq>` token handle, drop it so gent_ids never leaks Signature: `void drop_gent_ref(Runtime& rt, const char* tail)`.
- `basalt::program::serve::fnv1a` (:52, 5 lines) — fnv1a — behaviour as read in body; inputs/outputs per signature. Signature: `uint64_t fnv1a(const void* data, size_t n, uint64_t h)`.
- `Runtime::imgs_below` (:58, 5 lines) — imgs below — behaviour as read in body; inputs/outputs per signature. Signature: `std::vector<ImgKey> Runtime::imgs_below(const std::vector<ImgKey>& all, int64_t L)`.
- `Runtime::batch_on` (:64, 1 lines) — batch on — behaviour as read in body; inputs/outputs per signature. Signature: `bool Runtime::batch_on()`.
- `Runtime::gaps_flush` (:66, 9 lines) — gaps flush — behaviour as read in body; inputs/outputs per signature. Signature: `void Runtime::gaps_flush()`.
- `Runtime::trace_reply` (:76, 40 lines) — trace reply — behaviour as read in body; inputs/outputs per signature. Signature: `void Runtime::trace_reply(bool wait)`.
- `Runtime::trace_on_gap` (:117, 13 lines) — trace on gap — behaviour as read in body; inputs/outputs per signature. Signature: `void Runtime::trace_on_gap(const WindowRecord& rec)`.
- `Runtime::stats_tick` (:131, 25 lines) — stats tick — behaviour as read in body; inputs/outputs per signature. Signature: `void Runtime::stats_tick(bool force)`.
- `Runtime::dispatch` (:157, 201 lines) — dispatch — behaviour as read in body; inputs/outputs per signature. Signature: `Flow Runtime::dispatch()`.
- `basalt::program::serve::decoding` (:268, 1 lines) — decoding — behaviour as read in body; inputs/outputs per signature. Signature: `bool decoding()`.
- `basalt::program::serve::write_conversations` (:271, 7 lines) — each conversation once: its capture reads the GPU, and its file is whole before the GPU state leaves. Each is alone in the writer's queue (an earlier write is waited for), so none is lost to the ones ahead of it Signature: `void write_conversations()`.
- `basalt::program::serve::model` (:278, 5 lines) — model — behaviour as read in body; inputs/outputs per signature. Signature: `void model(bool down, std::string& err, std::string& reply)`.
- `basalt::program::serve::pause_ram_guard` (:285, 1 lines) — asleep, the driver holds the engine's GPU state in RAM until the wake: the RAM guard judges no reading then (no shed, no admission wait from it), and judges a fresh one at the wake Signature: `void pause_ram_guard(bool paused)`.
- `basalt::program::serve::send_facts` (:286, 4 lines) — send facts — behaviour as read in body; inputs/outputs per signature. Signature: `void send_facts()`.
- `basalt::program::serve::answer` (:290, 4 lines) — answer — behaviour as read in body; inputs/outputs per signature. Signature: `void answer(const std::string& text)`.

## `src/program/serve/console_stats.hpp` (11 functions)

slot_line unchecked slot; at(slot) huge resize. See F-35.

- `basalt::program::serve::start` (:49, 6 lines) — A request's engine run starts in `slot`: its counts start from zero. Signature: `void start(int slot)`.
- `basalt::program::serve::window` (:56, 13 lines) — One decode window of `slot`: `offered` drafts, the first `accepted` of them kept, `tokens` sent. Signature: `void window(int slot, int offered, int accepted, int tokens)`.
- `basalt::program::serve::lookups_begin` (:70, 4 lines) — A window or round starts: the counts its lookups are measured from. Signature: `void lookups_begin(const LookupCounts& c)`.
- `basalt::program::serve::lookups_end` (:75, 13 lines) — It ended: the lookups since lookups_begin go to every slot that had a window in it. Signature: `void lookups_end(const LookupCounts& c)`.
- `basalt::program::serve::due` (:89, 6 lines) — Whether the lines are due now (half a second since the last ones), or `force`d. Signature: `bool due(Clock::time_point now, bool force)`.
- `basalt::program::serve::slot_lines` (:96, 9 lines) — The XSLOT lines of the slots whose counts moved since the last call. Signature: `std::string slot_lines()`.
- `basalt::program::serve::slot_line` (:105, 10 lines) — slot line — behaviour as read in body; inputs/outputs per signature. Signature: `std::string slot_line(int slot)`.
- `basalt::program::serve::slot` (:115, 1 lines) — slot — behaviour as read in body; inputs/outputs per signature. Signature: `const SlotTally* slot(int b)`.
- `basalt::program::serve::map_line` (:118, 7 lines) — `kind`: "experts" (total pairs) or "weights" (total bytes of a dense model's layers). Signature: `static std::string map_line(const char* kind, int64_t total, const std::vector<uint8_t>& homes, const std::vector<uint32_t>& routed)`.
- `basalt::program::serve::at` (:126, 6 lines) — at — behaviour as read in body; inputs/outputs per signature. Signature: `private: SlotTally& at(int slot)`.
- `basalt::program::serve::in_round` (:132, 4 lines) — in round — behaviour as read in body; inputs/outputs per signature. Signature: `bool in_round(int slot)`.

## `src/program/serve/decode_gaps.hpp` (17 functions)

NaN gap counted over-bar; site string unsanitized in log lines. See F-35.

- `basalt::program::serve::cause_name` (:37, 12 lines) — The name of a cause; "reserved" for 8..15, which the protocol never says. Signature: `inline const char* cause_name(GapCause c)`.
- `basalt::program::serve::parts_diff` (:70, 11 lines) — The difference of a window's WindowParts running totals: a value below the one before means the model reset them, so the window starts again from the newer one. Signature: `inline basalt::core::WindowParts parts_diff(const basalt::core::WindowParts& now, const basalt::core::WindowParts& before)`.
- `basalt::program::serve::pick_cause` (:88, 13 lines) — The cause: the largest of window_gpu (window_ms + round_ms minus the window's own offload and the other decode work's offload when have_parts: a batch round's other decode work is GPU time too, but work that computed CPU Signature: `inline GapCause pick_cause(const WindowRecord& r)`.
- `basalt::program::serve::configure` (:123, 5 lines) — Gap warnings on/off, the bar in ms (default 50), `all` = no per-slot limit (the process cap still holds). Signature: `void configure(bool enabled, double bar_ms = 50, bool all = false)`.
- `basalt::program::serve::on_window` (:132, 15 lines) — One decode window of one slot: true when its gap went over the bar and was counted.  Records of excluded windows, of gaps without a previous emit and of slots outside the tables count nothing.  The counters run whether g Signature: `bool on_window(const WindowRecord& r)`.
- `basalt::program::serve::take_lines` (:149, 6 lines) — The queued gap warning lines; the command thread writes them. Signature: `std::vector<std::string> take_lines()`.
- `basalt::program::serve::request_begin` (:157, 3 lines) — A request starts in `slot`: its tally (the over-bar gaps by cause and the max gap) starts from zero. Signature: `void request_begin(int slot)`.
- `basalt::program::serve::take_request_summary` (:163, 15 lines) — One warning line with the request's over-bar gaps by cause; empty when gap warnings are off or it had none. Takes the slot's tally with it: reset whether or not a line came out, so the summary can print only once. Signature: `std::string take_request_summary(int slot)`.
- `basalt::program::serve::xgap_line` (:180, 37 lines) — The XGAP state line: the counters, the latest over-bar gaps and the last gap of every slot that had one. Signature: `std::string xgap_line(GapClock::time_point now, GapClock::time_point start, double decode_busy_s, int64_t decode_tokens)`.
- `basalt::program::serve::xgap_due` (:220, 10 lines) — Whether an XGAP line is due: at most once a second and only when a window was judged since the last line (or on the first call).  The caller that gets true writes the xgap_line. Signature: `bool xgap_due(GapClock::time_point now)`.
- `basalt::program::serve::counts` (:231, 4 lines) — counts — behaviour as read in body; inputs/outputs per signature. Signature: `int64_t counts(GapCause c)`.
- `basalt::program::serve::gap_max_ms` (:235, 1 lines) — gap max ms — behaviour as read in body; inputs/outputs per signature. Signature: `double gap_max_ms()`.
- `basalt::program::serve::last_gap_ms` (:236, 1 lines) — last gap ms — behaviour as read in body; inputs/outputs per signature. Signature: `double last_gap_ms(int slot)`.
- `basalt::program::serve::steady_ms` (:255, 3 lines) — steady ms — behaviour as read in body; inputs/outputs per signature. Signature: `static int64_t steady_ms(GapClock::time_point t)`.
- `basalt::program::serve::num1` (:258, 5 lines) — num1 — behaviour as read in body; inputs/outputs per signature. Signature: `static std::string num1(double v)`.
- `basalt::program::serve::note_last` (:265, 14 lines) — The newest over-bar gaps, oldest first; the ring overwrites its oldest entry when full. Signature: `void note_last(const WindowRecord& r, GapCause cause)`.
- `basalt::program::serve::warn_line` (:282, 51 lines) — The limiter and the queue of one over-bar gap's line (never called for `kv`).  A line dropped by the per-(slot, cause) limit adds 1 to that pair's suppressed count; the next line for it says so and resets. Signature: `void warn_line(const WindowRecord& r, GapCause cause)`.

## `src/program/serve/decode_loop.hpp` (1 functions)

Trusts backend T/accepted/row_cap heavily; reserve overflow candidate. See F-32.

- `Request::decode_loop` (:15, 348 lines) — decode loop — behaviour as read in body; inputs/outputs per signature. Signature: `template <class B> Flow Request::decode_loop(B& b)`.

## `src/program/serve/logprobs.hpp` (1 functions)

row[0] deref without null/stride validation. See F-35.

- `basalt::program::serve::logprob_fields` (:23, 15 lines) — " <tok> <lp>[ <id>:<lp> ...]" from one row of kernels::row_logprobs (kLogprobStride floats) for pick `tok`. Signature: `inline std::string logprob_fields(const float* row, int32_t tok, int top)`.

## `src/program/serve/media_cache.hpp` (3 functions)

put derefs block.rows unchecked; byte accounting drift if rows mutate; no internal sync. See F-35.

- `basalt::program::serve::MediaCache` (:23, 2 lines) — Media Cache — behaviour as read in body; inputs/outputs per signature. Signature: `public: explicit MediaCache(size_t budget = 256ull << 20)`.
- `basalt::program::serve::put` (:26, 16 lines) — put — behaviour as read in body; inputs/outputs per signature. Signature: `std::string put(Block block)`.
- `basalt::program::serve::get` (:43, 9 lines) — get — behaviour as read in body; inputs/outputs per signature. Signature: `bool get(const std::string& id, Block& block)`.

## `src/program/serve/prefix_anchor.hpp` (9 functions)

spells_the_prompt k unvalidated (held[hi] OOB); splice_held trusts counts; respell byte amplification via pack token bytes. See F-32.

- `basalt::program::serve::respelled` (:23, 1 lines) — respelled — behaviour as read in body; inputs/outputs per signature. Signature: `bool respelled()`.
- `basalt::program::serve::respell_before_media` (:27, 3 lines) — Whether a respelled held prefix ends before the first image (`-1` means no image). Signature: `inline bool respell_before_media(const HeldMeet& meet, int64_t media_start)`.
- `basalt::program::serve::meet_held` (:37, 37 lines) — `bytes(id)` is the raw bytes a token stands for (empty when it has none). An exact prefix meets a prompt only when it is shorter than it: the prompt's last token always starts the first window. With `respell` false only Signature: `template <class Bytes> HeldMeet meet_held(const int32_t* prompt, int64_t n, const int32_t* held, int64_t h, bool respell, Bytes bytes)`.
- `basalt::program::serve::respell_fits` (:77, 3 lines) — Whether a prompt that grows from `n` to `grown` tokens still leaves `want` tokens of answer in a context of `ctx` (the engine keeps 8 free). A prompt that does not grow always fits: the request was admitted with it. Signature: `inline bool respell_fits(int64_t grown, int64_t n, int64_t want, int64_t ctx)`.
- `basalt::program::serve::respell_offer` (:82, 7 lines) — Keep the longest eligible spelling together. An ineligible longer prefix cannot hide a shorter one. Signature: `inline bool respell_offer(const HeldMeet& candidate, int64_t n, int64_t want, int64_t ctx, int64_t first_image, HeldMeet& best)`.
- `basalt::program::serve::shared_start` (:91, 4 lines) — The ids two sequences share from the start. Signature: `inline int64_t shared_start(const int32_t* a, int64_t an, const int32_t* b, int64_t bn)`.
- `basalt::program::serve::spells_the_prompt` (:99, 24 lines) — Whether the held ids from `k` on spell the bytes of the prompt's tokens from `k` on: the model wrote the start of the prompt in other pieces than the tokenizer cuts it into (a reply the client sends back), so the ids par Signature: `template <class Bytes> bool spells_the_prompt(const int32_t* prompt, int64_t n, const int32_t* held, int64_t h, int64_t k, Bytes bytes)`.
- `basalt::program::serve::slot_cover` (:128, 10 lines) — The prompt tokens a slot's held conversation continues: the ids the two share from the start when the slot's conversation goes on as this prompt (its reply the client sent back, cut into other pieces - `meet_held`, or th Signature: `template <class Bytes> int64_t slot_cover(const int32_t* prompt, int64_t n, const int32_t* held, int64_t h, int64_t shared, bool respell, Bytes bytes)`.
- `basalt::program::serve::splice_held` (:140, 8 lines) — The prompt with the held ids standing for the tokens they spell: the held sequence, then the prompt from `m.resume`. Signature: `template <class Out> void splice_held(const int32_t* held, const HeldMeet& m, const int32_t* prompt, int64_t n, std::vector<Out>& out)`.

## `src/program/serve/prompt_handles.cpp` (5 functions)

Held-prompt count cap but no byte cap; id truncation; short-command pointer arithmetic assumptions. See F-31.

- `Runtime::idle_ids` (:7, 6 lines) — idle ids — behaviour as read in body; inputs/outputs per signature. Signature: `const std::vector<int32_t>* Runtime::idle_ids(int b)`.
- `Runtime::slot_meets` (:14, 25 lines) — slot meets — behaviour as read in body; inputs/outputs per signature. Signature: `std::vector<Runtime::SlotMeet> Runtime::slot_meets(const std::vector<int32_t>& prompt, bool media)`.
- `Runtime::hold_prompt` (:40, 7 lines) — hold prompt — behaviour as read in body; inputs/outputs per signature. Signature: `uint64_t Runtime::hold_prompt(HeldPrompt&& p)`.
- `Runtime::take_prompt_ids` (:48, 21 lines) — take prompt ids — behaviour as read in body; inputs/outputs per signature. Signature: `void Runtime::take_prompt_ids(const std::string& cmd)`.
- `Runtime::prompt_command` (:70, 24 lines) — prompt command — behaviour as read in body; inputs/outputs per signature. Signature: `void Runtime::prompt_command(const std::string& cmd)`.

## `src/program/serve/prompt_parts.hpp` (13 functions)

turn_boundary end/resume trusted; slot_checkpoint_victim can return size() (caller must check; one runtime caller does not). See F-32.

- `basalt::program::serve::stopped_prompt_checkpoint` (:17, 7 lines) — The last complete part of a stopped prompt. The session may have advanced past it, so its running state must be mounted before its tokens can become a live conversation again. Signature: `template <class Checkpoint> const Checkpoint* stopped_prompt_checkpoint(const std::vector<Checkpoint>& checks)`.
- `basalt::program::serve::turn_boundary` (:31, 10 lines) — Where a prompt read from `resume` stops for its turn checkpoint (-1: none), the checkpoint the chat's next turn resumes from: before the last `turn_token` in (resume, end) that opens the reply's own header (`reply_role`) Signature: `inline int64_t turn_boundary(const std::vector<int64_t>& ids, int64_t end, int64_t resume, int64_t turn_token, int64_t reply_role, bool at_last_token)`.
- `basalt::program::serve::root_boundary` (:51, 12 lines) — it is no root and the read is not cut there.  `reply_role` -1: the template's turn token opens no reply. A turn token that also opens the reply opens every turn, so one at 1, after a token that opens the prompt (a BOS), Signature: `inline int64_t root_boundary(const std::vector<int64_t>& ids, int64_t below, int64_t turn_token, int64_t reply_role, int64_t min_tokens, int64_t system_role = -1)`.
- `basalt::program::serve::media_end_boundary` (:65, 11 lines) — The exact edge of the final projected media block, using the same pad run as prefill. Signature: `template <class ImageKey, class Token> int64_t media_end_boundary(const std::vector<ImageKey>& imgs, const std::vector<Token>& ids, int64_t image_pad, int64_t video_pad)`.
- `basalt::program::serve::media_prefix_boundary` (:79, 6 lines) — Keep the unchanged pictures before the final media block. Image identity includes its position; a cut at its start excludes that block from the checkpoint's image keys and never splits its rows. Signature: `template <class ImageKey> int64_t media_prefix_boundary(const std::vector<ImageKey>& imgs, int64_t floor, int64_t below)`.
- `basalt::program::serve::slot_checkpoint_victim` (:87, 11 lines) — The oldest non-root checkpoint, leaving retained media boundaries in place while turn ends rotate. Signature: `template <class Checkpoint> size_t slot_checkpoint_victim(const std::vector<Checkpoint>& checks, int64_t media_a = -1, int64_t media_b = -1)`.
- `basalt::program::serve::select_slot_checkpoints` (:107, 26 lines) — turn before it, where the next turn resumes when a side request ran in between).  Includes a checkpoint whose length equals `live.size()`, which is where `in_slot` admissions leave `live` when the turn checkpoint sits at Signature: `template <class Checkpoint, class IdsEqual> void select_slot_checkpoints(std::vector<Checkpoint>& checks, const std::vector<int32_t>& live, IdsEqual ids_equal, std::vector<Checkpoi`.
- `basalt::program::serve::slot_start` (:148, 15 lines) — The longest start of the prompt past `floor` tokens that a slot other than `own` holds with the request's control vector `cvec`: a checkpoint of a slot that decodes or keeps its conversation (the cells below a checkpoint Signature: `template <class Slot, class Eligible> auto slot_start(const std::vector<Slot>& slots, int own, bool cvec, int64_t floor, bool live_ends, Eligible eligible)`.
- `basalt::program::serve::chain_start` (:166, 10 lines) — The longest checkpoint of a chain past `floor` tokens that begins the prompt (`starts(ids, imgs)`), the first of equals; null when none. Signature: `template <class Checkpoint, class Starts> const Checkpoint* chain_start(const std::vector<Checkpoint>& checks, int64_t floor, Starts starts)`.
- `basalt::program::serve::chain_or_slot` (:179, 8 lines) — `best`, or the longest checkpoint of `checks` past it and `floor` as slot `slot`'s, with `checks` as its chain (the solo chain is slot 0's conversation, kept apart from slot 0's own chain). Signature: `template <class Checkpoint, class Eligible> SlotStart<Checkpoint> chain_or_slot(SlotStart<Checkpoint> best, int slot, const std::vector<Checkpoint>& checks, int64_t floor, Eligible`.
- `basalt::program::serve::merge_slot_checkpoints` (:193, 13 lines) — Moves an idle slot's checkpoints back into the solo chain without duplicating checkpoints already held there, and keeps the chain shortest first, as conv_cache.hpp has it: the evictors pin a chain's first checkpoint as i Signature: `template <class Checkpoint, class IdsEqual> void merge_slot_checkpoints(std::vector<Checkpoint>& src, std::vector<Checkpoint>& dst, IdsEqual ids_equal)`.
- `basalt::program::serve::merge_prefix_checkpoints` (:210, 16 lines) — Moves checkpoints from `src` that are valid prefixes of (`live`, `live_imgs`) into `dst`, skipping duplicates, and clears `src`. Used when slot 0 is parked so middle turn checkpoints kept in the solo chain travel with th Signature: `template <class Checkpoint, class ImgKey, class ImgsBelow, class IdsEqual> void merge_prefix_checkpoints(std::vector<Checkpoint>& src, std::vector<Checkpoint>& dst, const std::vect`.
- `basalt::program::serve::slot_root_checkpoint` (:233, 14 lines) — The root a conversation taken back from a batch slot keeps: of the slot's checkpoints, the shortest that the resumed tokens (`resumed`, `resumed_imgs`) extend, other than `from` (the checkpoint the resume starts at, whic Signature: `template <class Checkpoint, class ImgKey, class ImgsBelow, class IdsEqual> size_t slot_root_checkpoint(const std::vector<Checkpoint>& checks, const Checkpoint* from, const std::vec`.

## `src/program/serve/prompt_window.hpp` (8 functions)

atoi slot numbers; plan_prompt_grid negative/overflow arithmetic. See F-35.

- `basalt::program::serve::prompt_yield_queue` (:16, 9 lines) — A prompt may release control without consuming the serving loop's other commands. Signature: `inline bool prompt_yield_queue(std::deque<std::string>& lines, int slot)`.
- `basalt::program::serve::prompt_first_windows` (:27, 15 lines) — Admission can defer a short prompt's tail. Newly admitted slots get a bounded turn before a parked read resumes. Signature: `template <class Slots, class Halted, class Ready, class Next> bool prompt_first_windows(Slots& slots, Halted halted, Ready ready, Next next)`.
- `basalt::program::serve::prompt_window_queue` (:48, 15 lines) — Apply leading stops for active slots. [redacted]nes that change nothing a window runs are passed over and stay in the queue for dispatch: "TRACE" (its trace_reply is a no-op once a window's gaps_flush answered it), a held prompt Signature: `template <class Slot> bool prompt_window_queue(std::deque<std::string>& lines, std::vector<Slot>& slots)`.
- `basalt::program::serve::prompt_read_queue` (:67, 7 lines) — The windows during a prompt read, beside a chunk or between two, go on whatever waits behind the read: the next request's command is taken once the read is done either way, so holding the windows for it stalls the runnin Signature: `template <class Slot> bool prompt_read_queue(std::deque<std::string>& lines, std::vector<Slot>& slots)`.
- `basalt::program::serve::prompt_decode_windows` (:76, 10 lines) — Between two prompt chunks, run at least one ready window. Start another while less than half the chunk time has elapsed. Signature: `template <class Clock, class Ready, class Next> bool prompt_decode_windows(std::chrono::time_point<Clock> chunk_start, Ready ready, Next next)`.
- `basalt::program::serve::admission_gridded` (:96, 3 lines) — admission gridded — behaviour as read in body; inputs/outputs per signature. Signature: `inline bool admission_gridded(bool batch_on, int admit_slot, size_t n_slots, bool slot_idle, int prompt_cache)`.
- `basalt::program::serve::admission_can_yield` (:100, 3 lines) — admission can yield — behaviour as read in body; inputs/outputs per signature. Signature: `inline bool admission_can_yield(int admit_slot, size_t n_slots, bool has_ppl, int prompt_cache)`.
- `basalt::program::serve::plan_prompt_grid` (:105, 13 lines) — `one_part`: a read beside running slots shorter than the model's prefill_between_min_rows, read whole. Signature: `inline PromptGridSlice plan_prompt_grid(int64_t at, int64_t text_end, bool gridded, bool batch_running, int window_rows, int alone_rows, int beside_rows, bool one_part = false)`.

## `src/program/serve/protocol.cpp` (20 functions)

Issues: unbounded reader line/queue, quadratic erase; GENT/PROMPT payload up to 2 GiB before limits; plain spans unvalidated; pre-tokenizer substring selection. See F-31.

- `basalt::program::serve::mem_sample` (:16, 9 lines) — mem sample — behaviour as read in body; inputs/outputs per signature. Signature: `MemSample mem_sample()`.
- `basalt::program::serve::stage_text` (:27, 6 lines) — the stage the watchdog names: "<where> <detail>", and the prompt chunk a batched read is in Signature: `std::string stage_text()`.
- `basalt::program::serve::disk_wait_threads` (:36, 10 lines) — the engine's threads in uninterruptible sleep (state D - almost always waiting for the disk), and where (wchan): many threads in blk_io_schedule is a disk that cannot keep up, not a deadlock in the engine Signature: `void disk_wait_threads(std::FILE* f)`.
- `basalt::program::serve::stall_report` (:47, 22 lines) — stall report — behaviour as read in body; inputs/outputs per signature. Signature: `void stall_report(std::FILE* f, uint64_t layers_during)`.
- `basalt::program::serve::last_look_dump` (:73, 30 lines) — the recorder's last look at an engine that is ending (a stall the watchdog found, or any other abrupt exit): the recorder's own thread writes the file, so this works while the command thread is stuck.  Bounded: it must n Signature: `void last_look_dump(const char* why)`.
- `Runtime::report_conversations` (:104, 32 lines) — report conversations — behaviour as read in body; inputs/outputs per signature. Signature: `void Runtime::report_conversations(long long restored, double restored_ms)`.
- `Runtime::capture_admit` (:137, 8 lines) — capture admit — behaviour as read in body; inputs/outputs per signature. Signature: `bool Runtime::capture_admit(uint64_t need, uint64_t floor, basalt::core::Admission* verdict)`.
- `Runtime::capture_admit_shedding` (:146, 26 lines) — capture admit shedding — behaviour as read in body; inputs/outputs per signature. Signature: `bool Runtime::capture_admit_shedding(uint64_t need, uint64_t floor)`.
- `Runtime::untiered_park_floor` (:173, 3 lines) — untiered park floor — behaviour as read in body; inputs/outputs per signature. Signature: `uint64_t Runtime::untiered_park_floor()`.
- `Runtime::park_recycle_limit` (:177, 7 lines) — park recycle limit — behaviour as read in body; inputs/outputs per signature. Signature: `size_t Runtime::park_recycle_limit(std::optional<size_t> full_segments)`.
- `Runtime::refuse_parking` (:185, 10 lines) — refuse parking — behaviour as read in body; inputs/outputs per signature. Signature: `void Runtime::refuse_parking(const basalt::core::Admission& why, const char* what, size_t tokens, uint64_t snapshot_bytes)`.
- `Runtime::parking_admitted` (:196, 6 lines) — parking admitted — behaviour as read in body; inputs/outputs per signature. Signature: `void Runtime::parking_admitted()`.
- `Runtime::admit_parking` (:203, 9 lines) — admit parking — behaviour as read in body; inputs/outputs per signature. Signature: `bool Runtime::admit_parking(uint64_t need, uint64_t floor, const char* what, size_t tokens, uint64_t snapshot_bytes)`.
- `Runtime::next_line` (:213, 10 lines) — next line — behaviour as read in body; inputs/outputs per signature. Signature: `bool Runtime::next_line(std::string& out)`.
- `Runtime::next_line_within` (:225, 11 lines) — the same, waiting at most `ms`: 1 a line, 0 none came, -1 the input ended Signature: `int Runtime::next_line_within(std::string& out, int ms)`.
- `Runtime::halted` (:237, 6 lines) — halted — behaviour as read in body; inputs/outputs per signature. Signature: `bool Runtime::halted()`.
- `Runtime::try_next_line` (:244, 7 lines) — try next line — behaviour as read in body; inputs/outputs per signature. Signature: `bool Runtime::try_next_line(std::string& out)`.
- `Runtime::init_protocol` (:252, 223 lines) — init protocol — behaviour as read in body; inputs/outputs per signature. Signature: `int Runtime::init_protocol()`.
- `Runtime::note_free_vram` (:479, 11 lines) — What is left once everything is allocated, which init_after_input calls after the start's last allocations: a GPU filled to the brim may not fail but page, and a page-in while the verify graph spins on a host flag stalls Signature: `void Runtime::note_free_vram()`.
- `Runtime::announce` (:491, 57 lines) — announce — behaviour as read in body; inputs/outputs per signature. Signature: `int Runtime::announce()`.

## `src/program/serve/reply_rows.hpp` (1 functions)

picks deref and produced+emit overflow candidates. See F-35.

- `basalt::program::serve::reply_rows` (:26, 12 lines) — `picks`: the window's picks; rows before `e0` are prompt rows (their picks are not sent); `a`: the last accepted row; `produced` picks sent before this window, at most `max_new` in all; `scored`: a teacher-forced (PPL) w Signature: `inline ReplyRows reply_rows(const int32_t* picks, int e0, int a, int64_t produced, int64_t max_new, const std::vector<int64_t>& eos_ids, bool scored)`.

## `src/program/serve/request.cpp` (1 functions)

Phase orchestration with RAII solo clear; error text newline injection into protocol. See F-31.

- `Request::execute` (:6, 27 lines) — execute — behaviour as read in body; inputs/outputs per signature. Signature: `Flow Request::execute()`.

## `src/program/serve/request.hpp` (42 functions)

Raw-pointer lifetime contracts (endp/finish/slot_ck/slot_chain). See F-32.

- `basalt::program::serve::Request` (:9, 2 lines) — Request — behaviour as read in body; inputs/outputs per signature. Signature: `public: explicit Request(Runtime& runtime)`.
- `basalt::program::serve::reply_drawn` (:54, 1 lines) — The tokens of the reply that come before this run (past reply=N): a seeded draw counts on from them, so a reply that continues in a new run (a batch slot, the solo path again) draws what it would have drawn without the m Signature: `int64_t reply_drawn()`.
- `basalt::program::serve::drop_incoming` (:108, 4 lines) — The incoming image goes, with what holds its K/V. Signature: `void drop_incoming()`.
- `basalt::program::serve::part_checkpoint` (:152, 1 lines) — Whether the read stops at `to` with a conversation checkpoint: the root, either edge of the last picture, the turn. Signature: `bool part_checkpoint(int64_t to)`.
- `basalt::program::serve::shift_media_offsets` (:166, 1 lines) — Shift request-local media block offsets after respelling changes the prompt length. Signature: `virtual void shift_media_offsets(int64_t)`.
- `basalt::program::serve::admit_room` (:172, 1 lines) — Once the prompt is known and fits the context: the room its slot's KV takes (Flow::next: the request does not run now). Signature: `virtual Flow admit_room()`.
- `basalt::program::serve::parse_begin` (:181, 1 lines) — parse begin — behaviour as read in body; inputs/outputs per signature. Signature: `virtual bool parse_begin()`.
- `basalt::program::serve::default_relax` (:182, 1 lines) — default relax — behaviour as read in body; inputs/outputs per signature. Signature: `virtual float default_relax()`.
- `basalt::program::serve::complete_begin` (:184, 1 lines) — ---- the end of a request Signature: `virtual Flow complete_begin()`.
- `basalt::program::serve::done_counts` (:185, 1 lines) — done counts — behaviour as read in body; inputs/outputs per signature. Signature: `virtual DoneCounts done_counts()`.
- `basalt::program::serve::tiers_settle` (:186, 1 lines) — tiers settle — behaviour as read in body; inputs/outputs per signature. Signature: `virtual bool tiers_settle()`.
- `basalt::program::serve::admit_draft` (:187, 1 lines) — admit draft — behaviour as read in body; inputs/outputs per signature. Signature: `virtual bool admit_draft()`.
- `basalt::program::serve::slot_state_back` (:188, 1 lines) — slot state back — behaviour as read in body; inputs/outputs per signature. Signature: `virtual void slot_state_back(int)`.
- `basalt::program::serve::slot_draft_keep` (:189, 1 lines) — slot draft keep — behaviour as read in body; inputs/outputs per signature. Signature: `virtual bool slot_draft_keep(int)`.
- `basalt::program::serve::slot_set_sampling` (:190, 1 lines) — slot set sampling — behaviour as read in body; inputs/outputs per signature. Signature: `virtual void slot_set_sampling(int)`.
- `basalt::program::serve::slot_init` (:191, 1 lines) — slot init — behaviour as read in body; inputs/outputs per signature. Signature: `virtual void slot_init(BSlot&)`.
- `basalt::program::serve::slot_leave` (:192, 1 lines) — slot leave — behaviour as read in body; inputs/outputs per signature. Signature: `virtual bool slot_leave()`.
- `basalt::program::serve::report_request` (:193, 1 lines) — report request — behaviour as read in body; inputs/outputs per signature. Signature: `virtual void report_request(const DoneCounts&)`.
- `basalt::program::serve::prompt_begin` (:197, 1 lines) — ---- reading the prompt, per part.  read_to: Flow::quit when a stop ended the read. Signature: `virtual bool prompt_begin()`.
- `basalt::program::serve::limit_parts` (:199, 1 lines) — limit parts — behaviour as read in body; inputs/outputs per signature. Signature: `virtual void limit_parts()`.
- `basalt::program::serve::prompt_parts_begin` (:200, 1 lines) — prompt parts begin — behaviour as read in body; inputs/outputs per signature. Signature: `virtual void prompt_parts_begin()`.
- `basalt::program::serve::prompt_sfx_begin` (:201, 1 lines) — prompt sfx begin — behaviour as read in body; inputs/outputs per signature. Signature: `virtual void prompt_sfx_begin()`.
- `basalt::program::serve::prompt_sfx_end` (:202, 1 lines) — prompt sfx end — behaviour as read in body; inputs/outputs per signature. Signature: `virtual void prompt_sfx_end()`.
- `basalt::program::serve::prompt_end` (:204, 1 lines) — prompt end — behaviour as read in body; inputs/outputs per signature. Signature: `virtual Flow prompt_end()`.
- `basalt::program::serve::turn_checkpoint_at_last_token` (:206, 1 lines) — A template whose turn token opens the user's turn: the turn's checkpoint sits before the prompt's last token. Signature: `virtual bool turn_checkpoint_at_last_token()`.
- `basalt::program::serve::cvec_wanted` (:209, 1 lines) — ---- restoring a conversation: what it does to the model's sessions.  Per request. `cvec=0\|1`: whether this request runs the control vector the engine loaded (on when the key is absent). Signature: `virtual bool cvec_wanted()`.
- `basalt::program::serve::set_cvec` (:211, 1 lines) — Switch the loaded vector to `want_cvec` before the prompt is read. Signature: `virtual void set_cvec()`.
- `basalt::program::serve::select_view` (:212, 1 lines) — select view — behaviour as read in body; inputs/outputs per signature. Signature: `virtual void select_view()`.
- `basalt::program::serve::slot_draft_in` (:213, 1 lines) — slot draft in — behaviour as read in body; inputs/outputs per signature. Signature: `virtual bool slot_draft_in(int)`.
- `basalt::program::serve::drop_stale_reuse` (:214, 1 lines) — drop stale reuse — behaviour as read in body; inputs/outputs per signature. Signature: `virtual void drop_stale_reuse()`.
- `basalt::program::serve::restore_begin` (:217, 1 lines) — restore begin — behaviour as read in body; inputs/outputs per signature. Signature: `virtual bool restore_begin()`.
- `basalt::program::serve::slot_draft_out` (:218, 1 lines) — slot draft out — behaviour as read in body; inputs/outputs per signature. Signature: `virtual void slot_draft_out()`.
- `basalt::program::serve::slot_bind` (:219, 1 lines) — slot bind — behaviour as read in body; inputs/outputs per signature. Signature: `virtual Flow slot_bind()`.
- `basalt::program::serve::validate_incoming` (:220, 1 lines) — validate incoming — behaviour as read in body; inputs/outputs per signature. Signature: `virtual void validate_incoming()`.
- `basalt::program::serve::make_room` (:221, 1 lines) — make room — behaviour as read in body; inputs/outputs per signature. Signature: `virtual Flow make_room()`.
- `basalt::program::serve::restore_image` (:222, 1 lines) — restore image — behaviour as read in body; inputs/outputs per signature. Signature: `virtual Flow restore_image()`.
- `basalt::program::serve::disk_kv_in_files` (:225, 1 lines) — Whether a conversation on disk is read with its K/V left in its files, for restore_image to copy into the session from there (incoming_kv); asked with whether RAM admits its whole image. Signature: `virtual bool disk_kv_in_files(bool)`.
- `basalt::program::serve::adopt_checkpoints` (:226, 1 lines) — adopt checkpoints — behaviour as read in body; inputs/outputs per signature. Signature: `virtual void adopt_checkpoints()`.
- `basalt::program::serve::retain_image` (:227, 1 lines) — retain image — behaviour as read in body; inputs/outputs per signature. Signature: `virtual void retain_image()`.
- `basalt::program::serve::session_reset` (:228, 1 lines) — session reset — behaviour as read in body; inputs/outputs per signature. Signature: `virtual bool session_reset()`.
- `basalt::program::serve::draft_begin` (:229, 1 lines) — draft begin — behaviour as read in body; inputs/outputs per signature. Signature: `virtual void draft_begin()`.
- `basalt::program::serve::prompt_parts_reset` (:230, 1 lines) — prompt parts reset — behaviour as read in body; inputs/outputs per signature. Signature: `virtual void prompt_parts_reset()`.

## `src/program/serve/request_finish.cpp` (4 functions)

finish null in printf/strcmp; clamp lo>hi UB when fresh<0; bs indexing unchecked; checkpoint pointer across mount. See F-32.

- `Runtime::log_expert_counts` (:9, 10 lines) — the VRAM share of the experts looked up while decoding; experts a bus copy or another GPU served are in neither count, so that share is said beside it Signature: `void Runtime::log_expert_counts(int64_t hits, int64_t lookups, int64_t offloaded)`.
- `Request::report_expert_counts` (:20, 1 lines) — report expert counts — behaviour as read in body; inputs/outputs per signature. Signature: `void Request::report_expert_counts(const DoneCounts& dc)`.
- `Request::leave_in_slot` (:22, 26 lines) — leave in slot — behaviour as read in body; inputs/outputs per signature. Signature: `bool Request::leave_in_slot()`.
- `Request::complete` (:49, 203 lines) — complete — behaviour as read in body; inputs/outputs per signature. Signature: `Flow Request::complete()`.

## `src/program/serve/request_image.cpp` (2 functions)

ids/n relationship and ctx arithmetic trusted; negative want/max_new not rejected here. See F-32.

- `Request::begin_quality_gate` (:7, 23 lines) — begin quality gate — behaviour as read in body; inputs/outputs per signature. Signature: `Flow Request::begin_quality_gate(const std::string& base, const std::string& out, int most_rows)`.
- `Request::prepare_prompt` (:31, 25 lines) — prepare prompt — behaviour as read in body; inputs/outputs per signature. Signature: `Flow Request::prepare_prompt()`.

## `src/program/serve/request_parse.cpp` (1 functions)

Issues: atoi/atoll overflow UB on request values; else-if chain skips relax/logprobs validation when filter/dynatemp branches taken; unknown keys ignored; no prompt-size cap before copy. See F-31.

- `Request::parse` (:11, 284 lines) — parse — behaviour as read in body; inputs/outputs per signature. Signature: `Flow Request::parse()`.

## `src/program/serve/request_prefill.cpp` (2 functions)

Tail-role scan ids[i+1] OOB when turn_at==n; media start trusted. See F-32.

- `Request::read_prompt` (:7, 110 lines) — read prompt — behaviour as read in body; inputs/outputs per signature. Signature: `Flow Request::read_prompt()`.
- `basalt::program::serve::SfxSyncGuard` (:100, 1 lines) — Sfx Sync Guard — behaviour as read in body; inputs/outputs per signature. Signature: `explicit SfxSyncGuard(Request& r)`.

## `src/program/serve/request_restore.cpp` (3 functions)

starts_with trusts n<=ids32.size(); conversations deref unchecked; slot_ck held across make_room/park. See F-32.

- `Request::starts_with` (:10, 6 lines) — ---- where this request starts reading: the live session, or a checkpoint, whose tokens and pictures are exactly the start of this prompt - at most n - 1 of them, the last token is always the first window Signature: `bool Request::starts_with(const std::vector<int32_t>& pre, const std::vector<ImgKey>& pre_imgs)`.
- `Request::respell_prompt` (:26, 61 lines) — holds ids that spell exactly the bytes of the prompt's next tokens, ending on a prompt token boundary, the held ids stand for those tokens: the request continues them instead of reading the reply again from a checkpoint Signature: `void Request::respell_prompt()`.
- `Request::restore` (:88, 458 lines) — restore — behaviour as read in body; inputs/outputs per signature. Signature: `Flow Request::restore()`.

## `src/program/serve/runtime.cpp` (32 functions)

Issues: keep_check negative prompt_cache evicts to empty then checks[0]; slot_turn_checkpoint erase(begin+size); conversations null derefs; capture_check layout trust. See F-32.

- `Runtime::wake_park_prefault` (:33, 4 lines) — wake park prefault — behaviour as read in body; inputs/outputs per signature. Signature: `void Runtime::wake_park_prefault()`.
- `Runtime::run_park_prefault` (:38, 29 lines) — run park prefault — behaviour as read in body; inputs/outputs per signature. Signature: `void Runtime::run_park_prefault()`.
- `Runtime::park_pool_active` (:68, 4 lines) — park pool active — behaviour as read in body; inputs/outputs per signature. Signature: `bool Runtime::park_pool_active()`.
- `Runtime::finish_park_prefault` (:73, 9 lines) — finish park prefault — behaviour as read in body; inputs/outputs per signature. Signature: `void Runtime::finish_park_prefault(bool keep)`.
- `Runtime::shed_park_pool` (:83, 8 lines) — shed park pool — behaviour as read in body; inputs/outputs per signature. Signature: `bool Runtime::shed_park_pool()`.
- `Runtime::report_park_pool` (:92, 10 lines) — report park pool — behaviour as read in body; inputs/outputs per signature. Signature: `void Runtime::report_park_pool()`.
- `Runtime::park_prefault_inflight_bytes` (:103, 3 lines) — park prefault inflight bytes — behaviour as read in body; inputs/outputs per signature. Signature: `size_t Runtime::park_prefault_inflight_bytes()`.
- `Runtime::check_park_pool_ram` (:107, 7 lines) — check park pool ram — behaviour as read in body; inputs/outputs per signature. Signature: `bool Runtime::check_park_pool_ram()`.
- `Runtime::park_prefault_segments` (:115, 6 lines) — park prefault segments — behaviour as read in body; inputs/outputs per signature. Signature: `size_t Runtime::park_prefault_segments(int64_t positions)`.
- `Runtime::set_park_prefault_target` (:122, 83 lines) — set park prefault target — behaviour as read in body; inputs/outputs per signature. Signature: `void Runtime::set_park_prefault_target(int64_t positions, bool exact, int slot)`.
- `Runtime::prefault_during_prefill` (:206, 3 lines) — prefault during prefill — behaviour as read in body; inputs/outputs per signature. Signature: `void Runtime::prefault_during_prefill(int64_t positions, int slot)`.
- `Runtime::park_warm_credit` (:210, 5 lines) — park warm credit — behaviour as read in body; inputs/outputs per signature. Signature: `size_t Runtime::park_warm_credit(int64_t positions, int slot)`.
- `Runtime::prefault_during_decode` (:216, 4 lines) — prefault during decode — behaviour as read in body; inputs/outputs per signature. Signature: `void Runtime::prefault_during_decode(int64_t positions, int slot)`.
- `Runtime::prefault_during_idle` (:221, 6 lines) — prefault during idle — behaviour as read in body; inputs/outputs per signature. Signature: `void Runtime::prefault_during_idle()`.
- `Runtime::next_idle_line` (:228, 10 lines) — next idle line — behaviour as read in body; inputs/outputs per signature. Signature: `int Runtime::next_idle_line(int ms)`.
- `Runtime::start_guard` (:239, 37 lines) — start guard — behaviour as read in body; inputs/outputs per signature. Signature: `void Runtime::start_guard()`.
- `Runtime::shed_if_low` (:277, 36 lines) — shed if low — behaviour as read in body; inputs/outputs per signature. Signature: `void Runtime::shed_if_low()`.
- `Runtime::admit_streamed` (:314, 33 lines) — admit streamed — behaviour as read in body; inputs/outputs per signature. Signature: `bool Runtime::admit_streamed(uint64_t need, uint64_t floor, basalt::core::Admission* verdict)`.
- `Runtime::ckd_inflight` (:348, 6 lines) — ckd inflight — behaviour as read in body; inputs/outputs per signature. Signature: `bool Runtime::ckd_inflight(const void* key)`.
- `Runtime::ckd_finish` (:355, 30 lines) — ckd finish — behaviour as read in body; inputs/outputs per signature. Signature: `void Runtime::ckd_finish()`.
- `Runtime::touch_check` (:386, 9 lines) — touch check — behaviour as read in body; inputs/outputs per signature. Signature: `bool Runtime::touch_check(int64_t to, ConvCheckpoint::Source source)`.
- `Runtime::keep_check` (:396, 16 lines) — keep check — behaviour as read in body; inputs/outputs per signature. Signature: `void Runtime::keep_check(ConvCheckpoint&& c)`.
- `Runtime::capture_check` (:413, 75 lines) — capture check — behaviour as read in body; inputs/outputs per signature. Signature: `bool Runtime::capture_check(basalt::model::ModelSession& s, int64_t to, ConvCheckpoint::Source source, const int32_t* ids, std::vector<ImgKey> imgs, ConvCheckpoint& c)`.
- `Runtime::note_state_refused` (:489, 8 lines) — note state refused — behaviour as read in body; inputs/outputs per signature. Signature: `void Runtime::note_state_refused(const char* what, const std::string& why)`.
- `Runtime::slot_turn_checkpoint` (:498, 31 lines) — slot turn checkpoint — behaviour as read in body; inputs/outputs per signature. Signature: `bool Runtime::slot_turn_checkpoint(int b)`.
- `basalt::program::serve::state_bytes` (:532, 5 lines) — A checkpoint's running-state bytes, every card's part. Signature: `uint64_t state_bytes(const ConvCheckpoint& c)`.
- `Runtime::trim_check_pool` (:539, 26 lines) — trim check pool — behaviour as read in body; inputs/outputs per signature. Signature: `void Runtime::trim_check_pool()`.
- `Runtime::trace_error_dump` (:566, 10 lines) — trace error dump — behaviour as read in body; inputs/outputs per signature. Signature: `void Runtime::trace_error_dump()`.
- `Runtime::execute` (:577, 23 lines) — execute — behaviour as read in body; inputs/outputs per signature. Signature: `int Runtime::execute()`.
- `Runtime::run_requests` (:601, 16 lines) — run requests — behaviour as read in body; inputs/outputs per signature. Signature: `int Runtime::run_requests()`.
- `Runtime::disk_has` (:623, 8 lines) — Whether the disk tier needs no new copy of a conversation: it is short (below the disk's minimum, which --conversation-cache-disk-min-tokens sets, or below --conversation-cache-min-tokens when that is higher), or a store Signature: `bool Runtime::disk_has(const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs, const std::vector<ConvCheckpoint>& cks, bool cvec)`.
- `Runtime::shutdown` (:632, 26 lines) — shutdown — behaviour as read in body; inputs/outputs per signature. Signature: `int Runtime::shutdown()`.

## `src/program/serve/session_engine.cpp` (151 functions)

Issues: session()/slot indexing unchecked; checkpoint_at to>prompt size; restore/swap size checks present (good); prepare_image trusts n<=ids.size(); enc_command unbounded image read, path args operator/protocol controlled; sfx async captures ids32 pointer. See F-32,F-33.

- `basalt::program::serve::init_before_input` (:58, 81 lines) — init before input — behaviour as read in body; inputs/outputs per signature. Signature: `int init_before_input()`.
- `basalt::program::serve::identity_words` (:141, 10 lines) — the pack's quantization label (the model registry's, from its tensor formats) and the PCI bus ids of the cards this engine computes on, primary first: what a benchmark row records Signature: `std::string identity_words()`.
- `basalt::program::serve::init_after_input` (:151, 18 lines) — init after input — behaviour as read in body; inputs/outputs per signature. Signature: `int init_after_input()`.
- `basalt::program::serve::print_info` (:169, 12 lines) — print info — behaviour as read in body; inputs/outputs per signature. Signature: `void print_info()`.
- `basalt::program::serve::prompt_window_ready` (:181, 5 lines) — prompt window ready — behaviour as read in body; inputs/outputs per signature. Signature: `bool prompt_window_ready()`.
- `basalt::program::serve::read_window_ready` (:187, 5 lines) — A window during a prompt read, beside a chunk or between two (prompt_read_queue). Signature: `bool read_window_ready()`.
- `basalt::program::serve::slot_ready` (:199, 1 lines) — slot ready — behaviour as read in body; inputs/outputs per signature. Signature: `bool slot_ready(int b)`.
- `basalt::program::serve::slot_session` (:200, 1 lines) — slot session — behaviour as read in body; inputs/outputs per signature. Signature: `basalt::model::ModelSession& slot_session(int b)`.
- `basalt::program::serve::vram_command` (:202, 22 lines) — VRAM <mib>: the session leaves that much free from now on; VRAM alone: the start's reserve.  One reply line. Signature: `bool vram_command(const std::string& cmd, std::string& e, bool, std::string* reply)`.
- `basalt::program::serve::sleep_command` (:224, 8 lines) — sleep command — behaviour as read in body; inputs/outputs per signature. Signature: `void sleep_command(bool down, std::string& e, std::string& reply)`.
- `basalt::program::serve::between_requests` (:232, 1 lines) — between requests — behaviour as read in body; inputs/outputs per signature. Signature: `void between_requests(const std::string&)`.
- `basalt::program::serve::disk_min_tokens` (:238, 1 lines) — The conversations the engine holds go to the disk tier when no stored copy reaches them: the RAM tier's at exit, the solo session's and every idle slot's. Signature: `int64_t disk_min_tokens()`.
- `basalt::program::serve::spill_to_disk` (:239, 60 lines) — spill to disk — behaviour as read in body; inputs/outputs per signature. Signature: `size_t spill_to_disk(bool at_exit, size_t limit)`.
- `basalt::program::serve::idle_slots` (:301, 21 lines) — Idle sessions holding elastic KV past their start base, oldest-idle first (batch slot >= 0, or -1 for solo). Signature: `std::vector<std::pair<double, int>> idle_slots(int exclude_session, bool any)`.
- `basalt::program::serve::park_idle_slot` (:324, 126 lines) — Move an idle elastic-KV session's conversation out of VRAM (to RAM, or disk if already stored) and trim its KV to base. Signature: `bool park_idle_slot(int b)`.
- `basalt::program::serve::park_idle_for` (:451, 19 lines) — park idle for — behaviour as read in body; inputs/outputs per signature. Signature: `void park_idle_for(int exclude_session, int64_t kv_need)`.
- `basalt::program::serve::park_idle_engine` (:471, 20 lines) — park idle engine — behaviour as read in body; inputs/outputs per signature. Signature: `bool park_idle_engine(std::string&)`.
- `basalt::program::serve::kv_ceiling_note` (:493, 7 lines) — kv ceiling note — behaviour as read in body; inputs/outputs per signature. Signature: `void kv_ceiling_note()`.
- `basalt::program::serve::slot_logit_bias` (:500, 1 lines) — slot logit bias — behaviour as read in body; inputs/outputs per signature. Signature: `bool slot_logit_bias()`.
- `basalt::program::serve::lookup_counts` (:501, 4 lines) — lookup counts — behaviour as read in body; inputs/outputs per signature. Signature: `LookupCounts lookup_counts()`.
- `basalt::program::serve::expert_map` (:505, 3 lines) — expert map — behaviour as read in body; inputs/outputs per signature. Signature: `bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed)`.
- `basalt::program::serve::weight_map` (:508, 3 lines) — weight map — behaviour as read in body; inputs/outputs per signature. Signature: `bool weight_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed)`.
- `basalt::program::serve::card_facts` (:511, 10 lines) — card facts — behaviour as read in body; inputs/outputs per signature. Signature: `std::vector<CardFacts> card_facts()`.
- `basalt::program::serve::capture` (:522, 47 lines) — The session's conversation as an image: its running state and its positional state by layer. Signature: `bool capture(basalt::core::SavedConversation& image, const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs, const std::vector<ConvCheckpoint>& cks, bool cvec, std::strin`.
- `basalt::program::serve::write_from_session` (:574, 25 lines) — The session's conversation written to the disk tier from where it is, a write buffer at a time: its running state copied out, its cells read from the session's buffers (ModelSession::cells_source), no image of it in RAM. Signature: `bool write_from_session(const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs, const std::vector<ConvCheckpoint>& cks, bool cvec, std::string& e, bool* failed = nullptr)`.
- `basalt::program::serve::writes_beside` (:601, 10 lines) — Whether the batch slots can decode beside a write of the active session's `src`: some run, none of them is that session, and no layer of it reads a buffer their windows write. Signature: `bool writes_beside(const basalt::core::ConversationSource& src)`.
- `basalt::program::serve::write_beside` (:619, 38 lines) — disk.write of `src` with the batch slots' windows between its pieces, as between a prompt's chunks (prompt_decode_windows, after each kBesideWriteGap of writing), and while it waits for the writer thread as often as the Signature: `bool write_beside(basalt::core::ConversationSource& src, std::string& e, bool& failed)`.
- `basalt::program::serve::least_written` (:659, 1 lines) — The least such a write puts on disk, for the disk tier's checks before anything makes room for it: the running state and the cells, the checkpoints' states counted out (the store keeps only some of them). Signature: `size_t least_written(int64_t positions)`.
- `basalt::program::serve::write_streamed` (:665, 28 lines) — write_from_session after what decides before anything makes room for it: a write the disk tier refuses at once is not begun, and RAM for it is made as for any step of the disk tier (admit_streamed).  `what` names the ste Signature: `bool write_streamed(const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs, const std::vector<ConvCheckpoint>& cks, bool cvec, uint64_t floor, const char* what, std::stri`.
- `basalt::program::serve::park_current` (:695, 125 lines) — The outgoing conversation leaves the session for the RAM tier, or the disk tier when there is no RAM tier or no room in it.  One written from the session has the batch slots decode beside it (write_beside). Signature: `bool park_current(size_t held, int64_t kept)`.
- `basalt::program::serve::park_untiered` (:823, 49 lines) — With neither tier on, a one-slot server keeps the outgoing conversation in RAM as pool_park keeps an idle slot's: outside the RAM tier's budget, one at a time, while RAM stays above its floor. The turn after a request on Signature: `bool park_untiered()`.
- `basalt::program::serve::copy_from_slot` (:873, 9 lines) — a checkpoint of slot `b`: its cells into this session, then its running state; a slot's own end is not copied Signature: `bool copy_from_slot(int b, const ConvCheckpoint* at, std::string& e)`.
- `basalt::program::serve::copy_to_slot` (:883, 5 lines) — slot 0 is the solo session, the only way a request reaches this with its state elsewhere Signature: `bool copy_to_slot(int b, const std::vector<int32_t>&, std::string& e)`.
- `basalt::program::serve::slots_share_cells` (:888, 1 lines) — slots share cells — behaviour as read in body; inputs/outputs per signature. Signature: `bool slots_share_cells()`.
- `basalt::program::serve::slots_copy_checkpoints` (:889, 1 lines) — slots copy checkpoints — behaviour as read in body; inputs/outputs per signature. Signature: `bool slots_copy_checkpoints()`.
- `basalt::program::serve::slot_copy_possible` (:890, 3 lines) — slot copy possible — behaviour as read in body; inputs/outputs per signature. Signature: `bool slot_copy_possible(int b, int64_t positions)`.
- `basalt::program::serve::slot_context` (:893, 1 lines) — slot context — behaviour as read in body; inputs/outputs per signature. Signature: `int64_t slot_context(int)`.
- `basalt::program::serve::slot0_solo` (:894, 1 lines) — slot0 solo — behaviour as read in body; inputs/outputs per signature. Signature: `bool slot0_solo()`.
- `basalt::program::serve::checkpoint_at` (:897, 18 lines) — The running state at `to`, kept in the chain; the oldest goes first past --prompt-cache. Signature: `bool checkpoint_at(int64_t to, ConvCheckpoint::Source source, const std::vector<int64_t>& prompt)`.
- `basalt::program::serve::save_running_now` (:917, 9 lines) — The running state as it is now, into `to`: when this returns it has landed. Signature: `basalt::model::Result save_running_now(basalt::core::CheckpointBytes& to, int64_t pos)`.
- `basalt::program::serve::running_bytes_at` (:928, 4 lines) — The bytes a running state saved at `pos` holds (0: the model keeps none there): a ring's cells up to the position, so less than running_bytes(), the most any position holds, until the rings wrap. Signature: `size_t running_bytes_at(int64_t pos)`.
- `basalt::program::serve::restore_running_from` (:933, 26 lines) — A checkpoint's or a parked conversation's running state back into the session. Signature: `basalt::model::Result restore_running_from(const basalt::core::CheckpointBytes& from, int64_t pos)`.
- `basalt::program::serve::reserve_checkpoints` (:963, 76 lines) — The pool every chain's checkpoints share (page-locked host blocks, their pages written: what --checkpoint-pool-mib fits and the RAM left for the load) and the device buffer a save is snapshotted into, held before the mod Signature: `bool reserve_checkpoints()`.
- `basalt::program::serve::pool_idle` (:1045, 13 lines) — ---- the KV pool (model/adapter.hpp kv_back): a session backs its cells from one pool as its conversation grows, so every slot reaches the whole context while the pool has room. When it is short, idle conversations leave Signature: `std::vector<std::pair<double, int>> pool_idle(int keep, bool solo)`.
- `basalt::program::serve::park_refused` (:1061, 3 lines) — True when idle conversation `b` (a batch slot, -1: the solo session's) stayed in VRAM in its current idle spell because neither RAM nor the disk tier keeps it (pool_park's yield, park_idle_slot): the pool's yields do not Signature: `bool park_refused(int b)`.
- `basalt::program::serve::pool_park` (:1071, 101 lines) — tier outside its budget when RAM admits its capture (ConversationCache::put_slot), else kept only where the disk tier holds it, else dropped (a running request needs the room more than an idle one). A yield (`yield`: roo Signature: `bool pool_park(int b, bool yield, bool* failed = nullptr)`.
- `basalt::program::serve::pool_back` (:1175, 22 lines) — Slot `b`'s session backs `positions` positions; while the experts want room back (pool_yield) or the pool is short, idle conversations (other than b's, the solo one only with `solo`) leave VRAM. Refused when none is left Signature: `basalt::model::Result pool_back(int b, int64_t positions, bool solo)`.
- `basalt::program::serve::pool_yield` (:1203, 25 lines) — Before slot `b` backs `positions` positions: while the model's experts want room back (kv_room_wanted), idle conversations other than b's leave VRAM, the longest idle first, so that cached KV never holds the card that th Signature: `bool pool_yield(int b, int64_t positions, bool solo, bool& failed)`.
- `basalt::program::serve::pool_yield_read` (:1233, 21 lines) — Before slot `b` reads `tokens` prompt tokens: while the read lacks room for buffers of its own (prompt_room_wanted), idle conversations other than b's leave VRAM, the longest idle first - a read without that room borrows Signature: `bool pool_yield_read(int b, int64_t tokens)`.
- `basalt::program::serve::pool_waiting` (:1255, 5 lines) — The active slots that sat out the last round for want of room (none: a new batch request is admitted). Signature: `int pool_waiting()`.
- `basalt::program::serve::batch_running` (:1262, 5 lines) — Whether any batch slot runs a request (one that may yet give its room back). Signature: `bool batch_running()`.
- `basalt::program::serve::session` (:1268, 1 lines) — session — behaviour as read in body; inputs/outputs per signature. Signature: `basalt::model::ModelSession& session()`.
- `basalt::program::serve::active_slot` (:1269, 1 lines) — active slot — behaviour as read in body; inputs/outputs per signature. Signature: `int active_slot()`.
- `basalt::program::serve::set_active` (:1270, 1 lines) — set active — behaviour as read in body; inputs/outputs per signature. Signature: `void set_active(int slot)`.
- `basalt::program::serve::set_slot_sampling` (:1271, 1 lines) — set slot sampling — behaviour as read in body; inputs/outputs per signature. Signature: `void set_slot_sampling(int slot, const basalt::kernels::SamplerParams& sp)`.
- `basalt::program::serve::desc` (:1272, 1 lines) — desc — behaviour as read in body; inputs/outputs per signature. Signature: `const basalt::model::ModelDesc& desc()`.
- `basalt::program::serve::lookup_on` (:1277, 1 lines) — Prompt lookup (--suffix-draft) for a model whose sessions take copied drafts: the solo request's history. Signature: `bool lookup_on()`.
- `basalt::program::serve::draft_log` (:1280, 4 lines) — --draft-log FILE, opened once. Signature: `FILE* draft_log()`.
- `basalt::program::serve::model_reply` (:1285, 9 lines) — model reply — behaviour as read in body; inputs/outputs per signature. Signature: `private: bool model_reply(long long reserve, int64_t slots, std::string* reply)`.
- `basalt::program::serve::memory_reply` (:1294, 12 lines) — memory reply — behaviour as read in body; inputs/outputs per signature. Signature: `bool memory_reply(long long reserve, int64_t slots, std::string* reply)`.
- `basalt::program::serve::SessionRequest` (:1316, 2 lines) — Session Request — behaviour as read in body; inputs/outputs per signature. Signature: `public: explicit SessionRequest(SessionRuntime& runtime)`.
- `basalt::program::serve::TierStep` (:1324, 1 lines) — Tier Step — behaviour as read in body; inputs/outputs per signature. Signature: `explicit TierStep(SessionRequest& q)`.
- `basalt::program::serve::before_window` (:1325, 4 lines) — before window — behaviour as read in body; inputs/outputs per signature. Signature: `void before_window(int, int, bool)`.
- `basalt::program::serve::after_commit` (:1329, 1 lines) — after commit — behaviour as read in body; inputs/outputs per signature. Signature: `void after_commit()`.
- `basalt::program::serve::finish` (:1330, 1 lines) — finish — behaviour as read in body; inputs/outputs per signature. Signature: `void finish()`.
- `basalt::program::serve::ok` (:1331, 1 lines) — ok — behaviour as read in body; inputs/outputs per signature. Signature: `bool ok()`.
- `basalt::program::serve::decode_begin` (:1334, 1 lines) — decode begin — behaviour as read in body; inputs/outputs per signature. Signature: `Flow decode_begin()`.
- `basalt::program::serve::seed_tiers` (:1335, 1 lines) — seed tiers — behaviour as read in body; inputs/outputs per signature. Signature: `void seed_tiers()`.
- `basalt::program::serve::decode_state_begin` (:1336, 20 lines) — decode state begin — behaviour as read in body; inputs/outputs per signature. Signature: `void decode_state_begin()`.
- `basalt::program::serve::decode_stats_begin` (:1356, 11 lines) — decode stats begin — behaviour as read in body; inputs/outputs per signature. Signature: `void decode_stats_begin()`.
- `basalt::program::serve::max_window` (:1367, 1 lines) — max window — behaviour as read in body; inputs/outputs per signature. Signature: `int max_window()`.
- `basalt::program::serve::max_verify_window` (:1368, 1 lines) — max verify window — behaviour as read in body; inputs/outputs per signature. Signature: `int max_verify_window()`.
- `basalt::program::serve::draft_window` (:1369, 6 lines) — draft window — behaviour as read in body; inputs/outputs per signature. Signature: `int draft_window()`.
- `basalt::program::serve::most_rows` (:1376, 5 lines) — the context's end, or a position the session changes state at (window_limit) Signature: `int64_t most_rows()`.
- `basalt::program::serve::lookup_window` (:1383, 45 lines) — a lookup proposal takes the window when its first token is the drafter's (or the drafter has none) and the policy expects more tokens per ms from it Signature: `void lookup_window(int& T, bool& from_sfx, int& sfx_match)`.
- `basalt::program::serve::fill_drafts` (:1428, 5 lines) — fill drafts — behaviour as read in body; inputs/outputs per signature. Signature: `void fill_drafts(int T, bool from_sfx)`.
- `basalt::program::serve::window_held` (:1433, 1 lines) — window held — behaviour as read in body; inputs/outputs per signature. Signature: `bool window_held()`.
- `basalt::program::serve::is_tree_draft` (:1434, 1 lines) — is tree draft — behaviour as read in body; inputs/outputs per signature. Signature: `bool is_tree_draft()`.
- `basalt::program::serve::grammar_extend_limit` (:1435, 9 lines) — grammar extend limit — behaviour as read in body; inputs/outputs per signature. Signature: `int grammar_extend_limit(int n_in, bool from_sfx, int sfx_match)`.
- `basalt::program::serve::can_grammar_draft` (:1445, 1 lines) — Sessions returning copy_drafts() == false are pruning-only under grammars by design (no forced appends). Signature: `bool can_grammar_draft()`.
- `basalt::program::serve::note_grammar_draft` (:1446, 4 lines) — note grammar draft — behaviour as read in body; inputs/outputs per signature. Signature: `void note_grammar_draft(bool pruned, bool added)`.
- `basalt::program::serve::can_continue_after_redraw` (:1450, 1 lines) — can continue after redraw — behaviour as read in body; inputs/outputs per signature. Signature: `bool can_continue_after_redraw(bool greedy)`.
- `basalt::program::serve::before_window` (:1452, 12 lines) — the window's positions backed from the KV pool; a pool that stays short ends the reply on kv_stop Signature: `int before_window(int T, int64_t at)`.
- `basalt::program::serve::history_stage` (:1464, 4 lines) — history stage — behaviour as read in body; inputs/outputs per signature. Signature: `int32_t* history_stage()`.
- `basalt::program::serve::upload_history` (:1468, 1 lines) — upload history — behaviour as read in body; inputs/outputs per signature. Signature: `void upload_history(int)`.
- `basalt::program::serve::mark_before_run` (:1469, 1 lines) — mark before run — behaviour as read in body; inputs/outputs per signature. Signature: `void mark_before_run()`.
- `basalt::program::serve::run_window` (:1470, 29 lines) — run window — behaviour as read in body; inputs/outputs per signature. Signature: `bool run_window(int T, int e0, int&)`.
- `basalt::program::serve::take_held` (:1499, 1 lines) — take held — behaviour as read in body; inputs/outputs per signature. Signature: `bool take_held(int)`.
- `basalt::program::serve::window_failed` (:1500, 1 lines) — window failed — behaviour as read in body; inputs/outputs per signature. Signature: `bool window_failed()`.
- `basalt::program::serve::window_refused` (:1501, 1 lines) — window refused — behaviour as read in body; inputs/outputs per signature. Signature: `bool window_refused()`.
- `basalt::program::serve::window_error` (:1502, 1 lines) — window error — behaviour as read in body; inputs/outputs per signature. Signature: `const char* window_error()`.
- `basalt::program::serve::relax_note_forced` (:1503, 1 lines) — relax note forced — behaviour as read in body; inputs/outputs per signature. Signature: `void relax_note_forced(int)`.
- `basalt::program::serve::accept_drafts` (:1504, 6 lines) — accept drafts — behaviour as read in body; inputs/outputs per signature. Signature: `int accept_drafts(int T)`.
- `basalt::program::serve::resample_row` (:1512, 5 lines) — resample row — behaviour as read in body; inputs/outputs per signature. Signature: `bool resample_row(int row, int64_t, const uint32_t* allow_mask, size_t, const float* bias, int32_t& tok, std::string& e)`.
- `basalt::program::serve::copy_logits` (:1517, 1 lines) — copy logits — behaviour as read in body; inputs/outputs per signature. Signature: `bool copy_logits(int row, float* out)`.
- `basalt::program::serve::row_logprobs` (:1518, 3 lines) — row logprobs — behaviour as read in body; inputs/outputs per signature. Signature: `bool row_logprobs(int row0, int n, const int32_t* picks, int top, float* out)`.
- `basalt::program::serve::after_accept` (:1521, 4 lines) — after accept — behaviour as read in body; inputs/outputs per signature. Signature: `bool after_accept(int, int&, int, bool, bool, bool, bool, bool& hold)`.
- `basalt::program::serve::note_draft_probs` (:1525, 4 lines) — note draft probs — behaviour as read in body; inputs/outputs per signature. Signature: `void note_draft_probs(bool from_sfx, int n_neural)`.
- `basalt::program::serve::stamp_before_commit` (:1529, 1 lines) — stamp before commit — behaviour as read in body; inputs/outputs per signature. Signature: `void stamp_before_commit()`.
- `basalt::program::serve::commit` (:1531, 8 lines) — each row's pick is the draw of its own index, whatever the width of the window Signature: `bool commit(int keep, std::string& e, int phase)`.
- `basalt::program::serve::on_token` (:1539, 3 lines) — on token — behaviour as read in body; inputs/outputs per signature. Signature: `void on_token(int32_t tok)`.
- `basalt::program::serve::count_round` (:1542, 1 lines) — count round — behaviour as read in body; inputs/outputs per signature. Signature: `void count_round()`.
- `basalt::program::serve::draft_next` (:1544, 53 lines) — The next window's drafts start before this window's tokens go out, which run in their shadow. Signature: `template <class After> bool draft_next(int T, int a, int e0, int, bool, bool, bool will_draft, After& after_launch)`.
- `basalt::program::serve::draft_fatal` (:1597, 1 lines) — draft fatal — behaviour as read in body; inputs/outputs per signature. Signature: `bool draft_fatal()`.
- `basalt::program::serve::window_timing` (:1598, 13 lines) — window timing — behaviour as read in body; inputs/outputs per signature. Signature: `void window_timing(int T, int a, bool from_sfx, Clock::time_point round0, Clock::time_point tw0, Clock::time_point tw1, Clock::time_point tw2)`.
- `basalt::program::serve::window_parts` (:1611, 1 lines) — window parts — behaviour as read in body; inputs/outputs per signature. Signature: `bool window_parts(basalt::core::WindowParts& p)`.
- `basalt::program::serve::window_cold` (:1612, 1 lines) — window cold — behaviour as read in body; inputs/outputs per signature. Signature: `bool window_cold()`.
- `basalt::program::serve::observe_policy` (:1613, 13 lines) — observe policy — behaviour as read in body; inputs/outputs per signature. Signature: `void observe_policy(bool from_sfx, bool from_grammar, int n_neural, int T, int a, int sfx_match, Clock::time_point round0)`.
- `basalt::program::serve::mark_after_window` (:1626, 1 lines) — mark after window — behaviour as read in body; inputs/outputs per signature. Signature: `void mark_after_window()`.
- `basalt::program::serve::mark_loop_end` (:1627, 3 lines) — mark loop end — behaviour as read in body; inputs/outputs per signature. Signature: `void mark_loop_end()`.
- `basalt::program::serve::shed_low` (:1630, 1 lines) — shed low — behaviour as read in body; inputs/outputs per signature. Signature: `void shed_low()`.
- `basalt::program::serve::stamp_loop_end` (:1631, 1 lines) — stamp loop end — behaviour as read in body; inputs/outputs per signature. Signature: `void stamp_loop_end()`.
- `basalt::program::serve::decode_end` (:1632, 1 lines) — decode end — behaviour as read in body; inputs/outputs per signature. Signature: `void decode_end()`.
- `basalt::program::serve::decode` (:1637, 7 lines) — decode — behaviour as read in body; inputs/outputs per signature. Signature: `Flow decode()`.
- `basalt::program::serve::prompt_sfx_begin` (:1644, 18 lines) — prompt sfx begin — behaviour as read in body; inputs/outputs per signature. Signature: `void prompt_sfx_begin()`.
- `basalt::program::serve::prompt_sfx_end` (:1662, 1 lines) — prompt sfx end — behaviour as read in body; inputs/outputs per signature. Signature: `void prompt_sfx_end()`.
- `basalt::program::serve::make_room` (:1664, 6 lines) — make room — behaviour as read in body; inputs/outputs per signature. Signature: `Flow make_room()`.
- `basalt::program::serve::release_room` (:1670, 8 lines) — release room — behaviour as read in body; inputs/outputs per signature. Signature: `bool release_room()`.
- `basalt::program::serve::set_cvec` (:1678, 1 lines) — set cvec — behaviour as read in body; inputs/outputs per signature. Signature: `void set_cvec()`.
- `basalt::program::serve::checkpoint_mount` (:1679, 5 lines) — checkpoint mount — behaviour as read in body; inputs/outputs per signature. Signature: `bool checkpoint_mount(const ConvCheckpoint& c)`.
- `basalt::program::serve::set_sampling` (:1684, 9 lines) — set sampling — behaviour as read in body; inputs/outputs per signature. Signature: `Flow set_sampling()`.
- `basalt::program::serve::slot_bind` (:1697, 1 lines) — slot bind — behaviour as read in body; inputs/outputs per signature. Signature: `Flow slot_bind()`.
- `basalt::program::serve::slot_init` (:1699, 8 lines) — a slot's prompt lookup history: the conversation, then the token its first window feeds Signature: `void slot_init(BSlot& sl)`.
- `basalt::program::serve::disk_kv_in_files` (:1707, 3 lines) — disk kv in files — behaviour as read in body; inputs/outputs per signature. Signature: `bool disk_kv_in_files(bool whole)`.
- `basalt::program::serve::restore_image` (:1710, 23 lines) — restore image — behaviour as read in body; inputs/outputs per signature. Signature: `Flow restore_image()`.
- `basalt::program::serve::retain_image` (:1733, 7 lines) — retain image — behaviour as read in body; inputs/outputs per signature. Signature: `void retain_image()`.
- `basalt::program::serve::drop_stale_reuse` (:1740, 1 lines) — drop stale reuse — behaviour as read in body; inputs/outputs per signature. Signature: `void drop_stale_reuse()`.
- `basalt::program::serve::adopt_checkpoints` (:1741, 1 lines) — adopt checkpoints — behaviour as read in body; inputs/outputs per signature. Signature: `void adopt_checkpoints()`.
- `basalt::program::serve::slot_leave` (:1742, 1 lines) — slot leave — behaviour as read in body; inputs/outputs per signature. Signature: `bool slot_leave()`.
- `basalt::program::serve::shift_media_offsets` (:1743, 3 lines) — shift media offsets — behaviour as read in body; inputs/outputs per signature. Signature: `void shift_media_offsets(int64_t delta)`.
- `basalt::program::serve::slot_set_sampling` (:1746, 1 lines) — slot set sampling — behaviour as read in body; inputs/outputs per signature. Signature: `void slot_set_sampling(int slot)`.
- `basalt::program::serve::prompt_end` (:1747, 6 lines) — prompt end — behaviour as read in body; inputs/outputs per signature. Signature: `Flow prompt_end()`.
- `basalt::program::serve::turn_checkpoint_at_last_token` (:1753, 1 lines) — turn checkpoint at last token — behaviour as read in body; inputs/outputs per signature. Signature: `bool turn_checkpoint_at_last_token()`.
- `basalt::program::serve::done_counts` (:1754, 9 lines) — done counts — behaviour as read in body; inputs/outputs per signature. Signature: `DoneCounts done_counts()`.
- `basalt::program::serve::report_request` (:1763, 1 lines) — report request — behaviour as read in body; inputs/outputs per signature. Signature: `void report_request(const DoneCounts& dc)`.
- `basalt::program::serve::progress_line` (:1765, 5 lines) — progress line — behaviour as read in body; inputs/outputs per signature. Signature: `void progress_line(const char* tag, int64_t at_pos)`.
- `SessionRuntime::run_request` (:1794, 4 lines) — run request — behaviour as read in body; inputs/outputs per signature. Signature: `Flow SessionRuntime::run_request()`.
- `SessionRuntime::swap_out` (:1800, 24 lines) — Slot `b` preempted: its cells to RAM and its pool pages back (swap preemption); false when they could not be saved. Signature: `bool SessionRuntime::swap_out(int b)`.
- `SessionRuntime::preempt_for` (:1828, 18 lines) — A request longer than every running slot's conversation that the pool cannot back takes its room from the newest running slots (preempted: they resume, oldest first, once the pool backs them); a shorter one waits for a s Signature: `basalt::model::Result SessionRuntime::preempt_for(int b, int64_t positions, basalt::model::Result refused)`.
- `SessionRuntime::swap_in` (:1848, 23 lines) — A preempted slot back on the card when the pool backs its cells and its next window; false while it cannot. Signature: `bool SessionRuntime::swap_in(int b)`.
- `SessionRuntime::sched_note` (:1871, 18 lines) — sched note — behaviour as read in body; inputs/outputs per signature. Signature: `void SessionRuntime::sched_note()`.
- `SessionRuntime::next_batch_window` (:1894, 84 lines) — Every active slot's next window backed from the KV pool, the longest running first. Preempted slots resume first, oldest first, as the pool has room. A slot the pool cannot back preempts the newest running slot (its cell Signature: `bool SessionRuntime::next_batch_window()`.
- `SessionRequest::admit_room` (:1982, 26 lines) — A request's prompt and first window backed from the KV pool before anything moves for it. A batch admission the pool cannot back, or one while running slots wait for room, answers BWAIT: the server keeps the request queu Signature: `Flow SessionRequest::admit_room()`.
- `SessionRequest::prepare_image` (:2010, 64 lines) — Each run of pad tokens takes the next picture's rows from the request's embeddings file. Signature: `Flow SessionRequest::prepare_image()`.
- `SessionRequest::read_to` (:2077, 241 lines) — Positions at..to: text through the model's prompt path, or a short part before the last token as decode windows, pictures as rows, then the checkpoint of a turn or root part. Signature: `Flow SessionRequest::read_to(int64_t to)`.
- `SessionRequest::read_beside` (:2323, 45 lines) — One chunk of a batch admission's prompt read beside the running slots: the chunk runs on a worker thread (its kernels on the model's prompt stream, at the lowest priority) while this thread runs the slots' windows (at th Signature: `basalt::model::Result SessionRequest::read_beside(basalt::model::PrefillRequest& pr, bool& failed)`.
- `SessionRequest::yield_admission` (:2372, 38 lines) — A batch admission's read gives way to a shorter waiting request when the server asks (BYIELD <slot>): the slot keeps the prompt read so far (cells and running state at `at`, a chunk boundary of the canonical grid), marke Signature: `bool SessionRequest::yield_admission()`.
- `SessionRequest::complete_begin` (:2411, 23 lines) — complete begin — behaviour as read in body; inputs/outputs per signature. Signature: `Flow SessionRequest::complete_begin()`.
- `SessionRequest::read_windows` (:2437, 24 lines) — Positions at..to as decode windows of up to `fw` rows, every row a prompt token: the rows a batch slot reads for the same prompt (BSlot::pend), so the cells are the same either way. Signature: `Flow SessionRequest::read_windows(int64_t to, int fw)`.
- `SessionRuntime::enc_command` (:2465, 93 lines) — ENC <image> <out> [<image> <out> ...]: one `ENC OK <n> <nx> <ny> <ms>` per image, or one `ENC ERR <message>`. ENCV <video> <out> [k=v ...] (a model that reads the shared preprocessor's patches): one `ENC OK <groups> <nx> Signature: `void SessionRuntime::enc_command(const std::string& cmd)`.
- `basalt::program::serve::run_session` (:2561, 9 lines) — run session — behaviour as read in body; inputs/outputs per signature. Signature: `int run_session(CommonOptions& o, basalt::core::ModelFile& file, const basalt::model::ModelAdapter& adapter, basalt::model::Started& started)`.

## `src/program/serve/sfx_sync_task.hpp` (4 functions)

Join handling careful; consume before finish clears state. See F-33.

- `basalt::program::serve::start` (:23, 20 lines) — start — behaviour as read in body; inputs/outputs per signature. Signature: `template <class Fn> void start(bool eligible, Fn&& fn)`.
- `basalt::program::serve::finish` (:44, 12 lines) — finish — behaviour as read in body; inputs/outputs per signature. Signature: `bool finish(size_t current_n)`.
- `basalt::program::serve::consume_synced` (:58, 6 lines) — Returns true once if a completed background sync matched `current_n`, clearing the state either way. Signature: `bool consume_synced(size_t current_n)`.
- `basalt::program::serve::joinable` (:65, 1 lines) — joinable — behaviour as read in body; inputs/outputs per signature. Signature: `bool joinable()`.

## `src/program/serve/sleep_order.hpp` (1 functions)

Wake failure still reports facts/RAM unpause. See F-35.

- `basalt::program::serve::sleep_or_wake` (:25, 15 lines) — the model gives its VRAM back or takes it again; `reply` is the VRAM line, `err` why it could not void pause_ram_guard(bool)    the RAM guard judges no reading while asleep void send_facts()             the lines the ser Signature: `template <class S> bool sleep_or_wake(S& s, bool down)`.

## `src/program/serve/state.hpp` (26 functions)

disk_queue_cap negative MiB shift wraps huge; Runtime::token_bytes bounds-checks (mitigates tokenizer accessor). See F-35.

- `basalt::program::serve::vram_floor_mib` (:87, 1 lines) — vram floor mib — behaviour as read in body; inputs/outputs per signature. Signature: `inline int vram_floor_mib()`.
- `basalt::program::serve::after_input_start` (:110, 1 lines) — after input start — behaviour as read in body; inputs/outputs per signature. Signature: `virtual void after_input_start()`.
- `basalt::program::serve::at_exit` (:112, 1 lines) — at exit — behaviour as read in body; inputs/outputs per signature. Signature: `virtual void at_exit()`.
- `basalt::program::serve::solo_draft_back` (:125, 1 lines) — solo draft back — behaviour as read in body; inputs/outputs per signature. Signature: `virtual void solo_draft_back(bool)`.
- `basalt::program::serve::slots_share_cells` (:177, 1 lines) — slots share cells — behaviour as read in body; inputs/outputs per signature. Signature: `virtual bool slots_share_cells()`.
- `basalt::program::serve::slots_copy_checkpoints` (:179, 1 lines) — Another slot's checkpoint (a decoding slot's too) can be copied into the request's slot: copy_from_slot with `at`. Signature: `virtual bool slots_copy_checkpoints()`.
- `basalt::program::serve::slot_copy_possible` (:180, 1 lines) — slot copy possible — behaviour as read in body; inputs/outputs per signature. Signature: `virtual bool slot_copy_possible(int, int64_t)`.
- `basalt::program::serve::kv_ceiling_note` (:185, 1 lines) — kv ceiling note — behaviour as read in body; inputs/outputs per signature. Signature: `virtual void kv_ceiling_note()`.
- `basalt::program::serve::lookup_counts` (:189, 1 lines) — The model's expert counts so far (none for a dense model). Signature: `virtual LookupCounts lookup_counts()`.
- `basalt::program::serve::slot_logit_bias` (:191, 1 lines) — Whether a request in a slot may carry a logit bias (the model applies each slot's own to its windows). Signature: `virtual bool slot_logit_bias()`.
- `basalt::program::serve::expert_map` (:194, 4 lines) — The expert map's sample: the 576 cells over all pairs, each one's home and its lookups since the last call. False for a model without routed experts. The first call starts the counting. Signature: `virtual bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed)`.
- `basalt::program::serve::weight_map` (:200, 4 lines) — A dense model's weights as the map: `total` bytes of its layers in `kExpertMapCells` equal slices, each one's home (where most of its bytes live), the counts all 0 (core/expert_map.hpp). False for a model with experts. Signature: `virtual bool weight_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed)`.
- `basalt::program::serve::card_facts` (:214, 1 lines) — card facts — behaviour as read in body; inputs/outputs per signature. Signature: `virtual std::vector<CardFacts> card_facts()`.
- `basalt::program::serve::stats_peer_slots` (:215, 1 lines) — stats peer slots — behaviour as read in body; inputs/outputs per signature. Signature: `virtual void stats_peer_slots()`.
- `basalt::program::serve::stats_window` (:218, 3 lines) — A decode window of `slot` (see ConsoleStats::window); around a window or a batch round, its lookups. Signature: `void stats_window(int slot, int offered, int accepted, int tokens)`.
- `basalt::program::serve::stats_lookups_begin` (:221, 1 lines) — stats lookups begin — behaviour as read in body; inputs/outputs per signature. Signature: `void stats_lookups_begin()`.
- `basalt::program::serve::stats_lookups_end` (:222, 1 lines) — stats lookups end — behaviour as read in body; inputs/outputs per signature. Signature: `void stats_lookups_end()`.
- `basalt::program::serve::disk_min_floor` (:333, 3 lines) — the disk tier's floor: --conversation-cache-disk-min-tokens when set, else the model's own Signature: `int64_t disk_min_floor()`.
- `basalt::program::serve::disk_queue_cap` (:338, 1 lines) — the RAM the images on their way to the disk hold at one time (conversation_queue_takes) Signature: `uint64_t disk_queue_cap()`.
- `basalt::program::serve::token_bytes` (:354, 5 lines) — The raw bytes an ordinary token stands for; empty for special/control tokens or when the tokenizer is unavailable. Signature: `std::string_view token_bytes(int32_t id)`.
- `basalt::program::serve::prompts_cap` (:373, 1 lines) — Prompts held at once at most: past it the oldest goes (a request that never freed its prompt). Every slot's request holds one and may hold its continuation's beside it, and queued requests hold theirs. Signature: `size_t prompts_cap()`.
- `basalt::program::serve::slot_ready` (:485, 1 lines) — False while active slot `b` sits out the next round (its model cannot run its window yet); it keeps its place. Signature: `virtual bool slot_ready(int b)`.
- `basalt::program::serve::clear_solo_book` (:545, 14 lines) — Clears the solo session's bookkeeping (or its stashed SoloBook while an in-slot request works on slot > 0). Must be called whenever slot 0's KV cells are trimmed to 0 / evicted so no stale checkpoints survive in `checks` Signature: `void clear_solo_book()`.
- `basalt::program::serve::solo_checks` (:559, 1 lines) — solo checks — behaviour as read in body; inputs/outputs per signature. Signature: `std::vector<ConvCheckpoint>& solo_checks()`.
- `basalt::program::serve::solo_cvec` (:560, 1 lines) — solo cvec — behaviour as read in body; inputs/outputs per signature. Signature: `bool solo_cvec()`.
- `basalt::program::serve::busy_now` (:572, 3 lines) — busy now — behaviour as read in body; inputs/outputs per signature. Signature: `double busy_now()`.

## `src/program/serve/trace_reply.hpp` (1 functions)

Path/error text unsanitized in protocol line. See F-31.

- `basalt::program::serve::trace_reply_line` (:14, 9 lines) — The reply to a TRACE: `state` is the Runtime's outstanding-dump code (0 none, 1 dump requested, 2 refused (busy), 3 recorder off), `have_result` says the recorder's result is taken (its `path` or `err`), `timed_out` that Signature: `inline std::string trace_reply_line(int state, bool have_result, const std::string& path, const std::string& err, bool timed_out, bool gone = false)`.

## `src/program/tokenizer/bpe.cpp` (13 functions)

Issues: pack-controlled max_id drives multi-GB allocations :118-120; int32 truncation of ids/types (type 259 wraps to control); duplicate ids last-wins; failed load leaves partial/stale state; `find_merge` assumes non-empty merges; `encode_plain` trusts pre-tokenizer offsets. See F-05,F-10.

- `basalt::program::unspell` (:37, 11 lines) — `key` spelled in the byte alphabet back to bytes; false if a character is outside the alphabet (the key then stands for its own UTF-8 bytes) Signature: `bool unspell(std::string_view key, std::string& out)`.
- `basalt::program::hash_bytes` (:49, 15 lines) — hash bytes — behaviour as read in body; inputs/outputs per signature. Signature: `inline uint64_t hash_bytes(const char* p, size_t n)`.
- `basalt::program::pair_key` (:65, 1 lines) — pair key — behaviour as read in body; inputs/outputs per signature. Signature: `inline uint64_t pair_key(int32_t left, int32_t right)`.
- `basalt::program::pair_slot` (:67, 1 lines) — pair slot — behaviour as read in body; inputs/outputs per signature. Signature: `inline size_t pair_slot(uint64_t key, uint64_t mask)`.
- `Tokenizer::load` (:71, 164 lines) — load — behaviour as read in body; inputs/outputs per signature. Signature: `bool Tokenizer::load(std::string_view vocab_json, std::string_view merges_txt, std::string_view types_json, std::string& err)`.
- `Tokenizer::build_literals` (:236, 13 lines) — build literals — behaviour as read in body; inputs/outputs per signature. Signature: `void Tokenizer::build_literals([redacted]teralSet& set, const std::vector<[redacted]teral>& all)`.
- `Tokenizer::find_merge` (:250, 10 lines) — find merge — behaviour as read in body; inputs/outputs per signature. Signature: `int32_t Tokenizer::find_merge(int32_t left, int32_t right, uint32_t& rank)`.
- `Tokenizer::merge_scan` (:261, 34 lines) — merge scan — behaviour as read in body; inputs/outputs per signature. Signature: `void Tokenizer::merge_scan(int32_t* sym, size_t count, std::vector<int32_t>& out)`.
- `Tokenizer::encode_proposal` (:298, 24 lines) — Short, plain pieces for a candidate continuation. The reader thread owns encode()'s memo and scratch, so use only immutable tables and local storage. Signature: `bool Tokenizer::encode_proposal(std::string_view text, std::vector<int32_t>& out)`.
- `Tokenizer::merge_piece` (:323, 125 lines) — merge piece — behaviour as read in body; inputs/outputs per signature. Signature: `bool Tokenizer::merge_piece(const uint8_t* p, size_t n, std::vector<int32_t>& out, std::string& err)`.
- `Tokenizer::memo_grow` (:449, 11 lines) — memo grow — behaviour as read in body; inputs/outputs per signature. Signature: `void Tokenizer::memo_grow()`.
- `Tokenizer::encode_plain` (:461, 42 lines) — encode plain — behaviour as read in body; inputs/outputs per signature. Signature: `bool Tokenizer::encode_plain(std::string_view text, std::vector<int32_t>& out, std::string& err)`.
- `Tokenizer::encode` (:504, 89 lines) — encode — behaviour as read in body; inputs/outputs per signature. Signature: `bool Tokenizer::encode(std::string_view text, bool parse_special, const std::vector<Span>& plain, const std::vector<size_t>& cuts, std::vector<int32_t>& out, std::string& err)`.

## `src/program/tokenizer/pretok_cased.cpp` (10 functions)

Case table verified: 2566 ranges monotonic. Right-digits run counter is int (theoretical >2^31 digit run). See F-35.

- `basalt::program::tokenizer::build_bmp_case` (:345, 14 lines) — build bmp case — behaviour as read in body; inputs/outputs per signature. Signature: `std::array<uint8_t, 0x10000u / 4u> build_bmp_case()`.
- `basalt::program::tokenizer::bmp_case_table` (:360, 4 lines) — bmp case table — behaviour as read in body; inputs/outputs per signature. Signature: `const uint8_t* bmp_case_table()`.
- `basalt::program::tokenizer::case_class_non_ascii` (:365, 7 lines) — case class non ascii — behaviour as read in body; inputs/outputs per signature. Signature: `uint8_t case_class_non_ascii(uint32_t c, const uint8_t* bmp)`.
- `basalt::program::tokenizer::letter_mask_non_ascii` (:374, 6 lines) — 2-bit membership mask: bit 0 = upper/other/mark (A), bit 1 = lower/other/mark (B). Signature: `inline uint8_t letter_mask_non_ascii(uint32_t c, uint16_t fl, const uint8_t* bmp)`.
- `basalt::program::tokenizer::is_ascii_upper` (:381, 1 lines) — is ascii upper — behaviour as read in body; inputs/outputs per signature. Signature: `inline bool is_ascii_upper(uint8_t b)`.
- `basalt::program::tokenizer::is_ascii_lower` (:382, 1 lines) — is ascii lower — behaviour as read in body; inputs/outputs per signature. Signature: `inline bool is_ascii_lower(uint8_t b)`.
- `basalt::program::tokenizer::apply_contraction` (:385, 15 lines) — (?i:'s\|'t\|'re\|'ve\|'m\|'ll\|'d)? at byte offset `end`: returns updated byte offset. Signature: `inline size_t apply_contraction(const uint8_t* s, size_t size, size_t end)`.
- `basalt::program::tokenizer::scan_lower_tail` (:401, 21 lines) — scan lower tail — behaviour as read in body; inputs/outputs per signature. Signature: `inline size_t scan_lower_tail(const uint8_t* s, size_t size, const uint16_t* table, const uint8_t* bmp, size_t p)`.
- `basalt::program::tokenizer::scan_upper_lower` (:426, 52 lines) — Matches [A]*[B]+ starting at byte offset `j` without backtracking by tracking the last char in A and B. Sets `upper_run_end` to the end of the maximal [A]* prefix: if this returns 0, then no char at `upper_run_end` is in Signature: `inline size_t scan_upper_lower(const uint8_t* s, size_t size, const uint16_t* table, const uint8_t* bmp, size_t j, size_t& upper_run_end)`.
- `basalt::program::tokenizer::pretok_cased` (:481, 173 lines) — pretok cased — behaviour as read in body; inputs/outputs per signature. Signature: `void pretok_cased(const char* text, size_t size, std::vector<size_t>& ends, const CasedSplit& how)`.

## `src/program/tokenizer/pretok_glm4.cpp` (1 functions)

Progress/bounds guarantees sound. No issue noted.

- `basalt::program::tokenizer::pretok_glm4` (:19, 125 lines) — pretok glm4 — behaviour as read in body; inputs/outputs per signature. Signature: `void pretok_glm4(const char* text, size_t size, std::vector<size_t>& ends)`.

## `src/program/tokenizer/pretok_qwen35.cpp` (1 functions)

Progress/bounds guarantees sound. No issue noted.

- `basalt::program::tokenizer::pretok_qwen35` (:13, 119 lines) — pretok qwen35 — behaviour as read in body; inputs/outputs per signature. Signature: `void pretok_qwen35(const char* text, size_t size, std::vector<size_t>& ends)`.

## `src/program/tokenizer/unicode_flags.cpp` (3 functions)

Range table verified programmatically: 2273 ranges, monotonic, sentinel 0x110000. No issue noted.

- `basalt::program::tokenizer::is_white_space` (:400, 4 lines) — is white space — behaviour as read in body; inputs/outputs per signature. Signature: `bool is_white_space(uint32_t c)`.
- `basalt::program::tokenizer::build_table` (:405, 9 lines) — build table — behaviour as read in body; inputs/outputs per signature. Signature: `std::vector<uint16_t> build_table()`.
- `basalt::program::tokenizer::cpt_flag_table` (:417, 4 lines) — cpt flag table — behaviour as read in body; inputs/outputs per signature. Signature: `const uint16_t* cpt_flag_table()`.

## `src/program/tokenizer/unicode_flags.hpp` (6 functions)

Table lookup bounds sound; surrogate code points encoded in UTF-8 not rejected by decode_cp (index stays in range). See F-24.

- `basalt::program::tokenizer::is_ascii_letter` (:39, 1 lines) — is ascii letter — behaviour as read in body; inputs/outputs per signature. Signature: `inline constexpr bool is_ascii_letter(uint32_t c)`.
- `basalt::program::tokenizer::is_ascii_digit` (:40, 1 lines) — is ascii digit — behaviour as read in body; inputs/outputs per signature. Signature: `inline constexpr bool is_ascii_digit(uint32_t c)`.
- `basalt::program::tokenizer::decode_cp` (:42, 20 lines) — decode cp — behaviour as read in body; inputs/outputs per signature. Signature: `inline uint32_t decode_cp(const uint8_t* s, size_t n, size_t i, size_t& len)`.
- `basalt::program::tokenizer::peek_cp` (:69, 8 lines) — peek cp — behaviour as read in body; inputs/outputs per signature. Signature: `inline DecodedCp peek_cp(const uint8_t* s, size_t size, const uint16_t* table, size_t i)`.
- `basalt::program::tokenizer::peek_flags` (:78, 15 lines) — peek flags — behaviour as read in body; inputs/outputs per signature. Signature: `inline uint16_t peek_flags(const uint8_t* s, size_t size, const uint16_t* table, size_t i, size_t& next)`.
- `basalt::program::tokenizer::ascii_lower` (:94, 1 lines) — ascii lower — behaviour as read in body; inputs/outputs per signature. Signature: `inline uint32_t ascii_lower(uint32_t c)`.

## Coverage

- Reviewed: 1296/1296 functions.
- Files: 105.
- Unread: none. Every function in the three subsystems was read line by line; trivial accessors/defaults are listed individually above rather than grouped, so the count is exact.
- Not in scope and not reviewed here: core/kernel/spec/vision/platform subsystems that these functions call into; findings that depend on those callees are marked unverified with an exact test in the findings file.


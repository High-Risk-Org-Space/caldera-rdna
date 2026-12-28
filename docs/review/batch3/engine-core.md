# Engine core review — batch 3a

Static line-by-line review of `engine/core`, `engine/platform`, and `engine/gpu` from `docs/codegraph/functions.jsonl`. No build or run was performed. The checkout read was `bot/muse/codegraph-security-review` at `e1ce410`, although the task named `dev`; treat branch-sensitive conclusions accordingly. Prior `SECURITY-REVIEW.md` findings are cross-referenced only and not repeated.

Method: every inventory function below is named once with inputs, output, and side effects. Trivial getters/forwarders are still named individually; their verdict is in the file note. Issue lines are pointers into the reviewed tree; the companion findings file carries severity, quoted lines, impact, and fixes for the material items.

## Summary verdict

- The strongest correctness risks are not isolated unchecked returns; they are state machines that apply residency/completion after a failed sync/copy, and HIP compatibility shims that silently change semantics.
- HIP gfx1200/gfx1201 MMA paths are present and substantive, not empty stubs. The risky HIP areas are runtime semantics: fake `CUDART_VERSION`, device init, stream priority, cache/rounding intrinsics, warp masks, VMM host support, and peer-copy verification.
- KV/expert elasticity has several silent degradations: flat allocation when VMM fails, shrunk-tail admission, max-slot fill clamping, and complement readiness before bytes land.
- Platform file/process/memory code is generally careful, but shared-arena, direct-file concurrency, capture-output limits, and lock page-sharing need explicit contracts/tests.


## `include/basalt/core/alloc_granule.hpp` (1 functions)

Verdict: reviewed line by line; 0 trivial/short functions are named individually below rather than grouped away. 
Issues: HIP sizing uses a CUDA allocator model and addition can overflow near UINT64_MAX (`alloc_granule.hpp:11`).

- `basalt::core::cuda_malloc_bytes` (`include/basalt/core/alloc_granule.hpp:11`) — The device memory a cudaMalloc of bytes maps: an allocation past 1 MiB takes whole 2 MiB pages, a smaller one shares pages with others in 512-byte steps (the CUDA driver's allocator: the addresses of the starts' allocations, traced on sm120; in: uint64_t bytes; out: uint64_t; effects: pure/local computation.

## `include/basalt/core/checkpoint_regions.hpp` (4 functions)

Verdict: reviewed line by line; 1 trivial/short functions are named individually below rather than grouped away. 
Issues: Region byte sums can overflow size_t; null checkpoint pointers are not guarded by the helpers (`checkpoint_regions.hpp:53`).

- `basalt::core::bytes` (`include/basalt/core/checkpoint_regions.hpp:25`) — Bytes in core; in: no args; out: size_t; effects: pure/local computation.
- `basalt::core::sum` (`include/basalt/core/checkpoint_regions.hpp:53`) — Sum in core; in: const std::vector<DeviceRegion>& rs; out: size_t; effects: filesystem.
- `basalt::core::regions_bytes` (`include/basalt/core/checkpoint_regions.hpp:58`) — Regions bytes in core; in: no args; out: size_t; effects: pure/local computation.
- `basalt::core::bytes` (`include/basalt/core/checkpoint_regions.hpp:59`) — Bytes in core; in: no args; out: size_t; effects: pure/local computation.

## `include/basalt/core/checkpoint_transfer.hpp` (2 functions)

Verdict: reviewed line by line; 2 trivial/short functions are named individually below rather than grouped away. 
Issues: Deferred-save lifetime depends on a non-null key; see findings (`checkpoint_transfer.hpp:1`).

- `basalt::core::capacity` (`include/basalt/core/checkpoint_transfer.hpp:59`) — Capacity in core; in: no args; out: size_t; effects: pure/local computation.
- `basalt::core::pending` (`include/basalt/core/checkpoint_transfer.hpp:66`) — The key of the save still in flight (null: none).; in: no args; out: const void*; effects: pure/local computation.

## `include/basalt/core/conversation_buffer.hpp` (24 functions)

Verdict: reviewed line by line; 10 trivial/short functions are named individually below rather than grouped away. 
Issues: Empty `pop_back` underflows; equality can mask broken segment coverage (`conversation_buffer.hpp:1`).

- `basalt::core::size` (`include/basalt/core/conversation_buffer.hpp:43`) — Size in core; in: no args; out: void/ctor; effects: pure/local computation.
- `basalt::core::empty` (`include/basalt/core/conversation_buffer.hpp:44`) — Empty in core; in: no args; out: bool; effects: mutates state.
- `basalt::core::bytes` (`include/basalt/core/conversation_buffer.hpp:45`) — Bytes in core; in: no args; out: size_t; effects: pure/local computation.
- `basalt::core::allocation_peak` (`include/basalt/core/conversation_buffer.hpp:52`) — Allocation peak in core; in: size_t n, bool compact_growth = false; out: size_t; effects: pure/local computation.
- `basalt::core::resize` (`include/basalt/core/conversation_buffer.hpp:67`) — Resize in core; in: size_t n, uint8_t value = 0; out: void; effects: pure/local computation.
- `basalt::core::resize_for_overwrite` (`include/basalt/core/conversation_buffer.hpp:69`) — The same without writing the new bytes: for a caller that overwrites every one of them (a read from a file).; in: size_t n, ConversationSegmentPool* pool = nullptr, bool compact_growth = false; out: void; effects: pure/local computation.
- `basalt::core::pop_back` (`include/basalt/core/conversation_buffer.hpp:72`) — Pop back in core; in: no args; out: void; effects: pure/local computation.
- `basalt::core::visit` (`include/basalt/core/conversation_buffer.hpp:75`) — Visit in core; in: size_t offset, size_t count, Fn fn; out: template<class Fn> bool; effects: pure/local computation.
- `basalt::core::visit` (`include/basalt/core/conversation_buffer.hpp:78`) — Visit in core; in: size_t offset, size_t count, Fn fn; out: template<class Fn> bool; effects: pure/local computation.
- `basalt::core::read` (`include/basalt/core/conversation_buffer.hpp:81`) — Read in core; in: void* target, size_t offset, size_t count; out: bool; effects: data copy/IO, filesystem.
- `basalt::core::NoInit` (`include/basalt/core/conversation_buffer.hpp:108`) — No init in core; in: const NoInit<U>&; out: template <class U>; effects: pure/local computation.
- `basalt::core::construct` (`include/basalt/core/conversation_buffer.hpp:109`) — Construct in core; in: U* p; out: template <class U> void; effects: allocation/free, filesystem.
- `basalt::core::grow_or_shrink` (`include/basalt/core/conversation_buffer.hpp:115`) — Grow or shrink in core; in: size_t n, const uint8_t* value, ConversationSegmentPool* pool = nullptr, bool compact_growth = false; out: void; effects: mutates state.
- `basalt::core::segment_capacity` (`include/basalt/core/conversation_buffer.hpp:150`) — Segment capacity in core; in: size_t count, size_t previous, bool growing, bool compact_growth = false; out: size_t; effects: filesystem.
- `basalt::core::add` (`include/basalt/core/conversation_buffer.hpp:156`) — Add in core; in: size_t& n, size_t extra; out: bool; effects: filesystem, failure path.
- `basalt::core::visit_impl` (`include/basalt/core/conversation_buffer.hpp:161`) — Visit impl in core; in: Self& self, size_t offset, size_t count, Fn fn; out: template<class Self, class Fn>  bool; effects: filesystem, failure path.
- `basalt::core::bytes` (`include/basalt/core/conversation_buffer.hpp:186`) — Bytes in core; in: no args; out: size_t; effects: allocation/free.
- `basalt::core::reusable_bytes` (`include/basalt/core/conversation_buffer.hpp:191`) — Reusable bytes in core; in: const std::vector<size_t>& sizes; out: size_t; effects: allocation/free.
- `basalt::core::retain_for` (`include/basalt/core/conversation_buffer.hpp:207`) — Retain for in core; in: const std::vector<size_t>& sizes; out: std::vector<size_t>; effects: allocation/free, mutates state.
- `basalt::core::clear` (`include/basalt/core/conversation_buffer.hpp:224`) — Clear in core; in: bool reclaim_heap = true; out: void; effects: allocation/free.
- `basalt::core::trim` (`include/basalt/core/conversation_buffer.hpp:229`) — Trim in core; in: size_t segments, bool reclaim_heap = true; out: void; effects: allocation/free.
- `basalt::core::recycle` (`include/basalt/core/conversation_buffer.hpp:238`) — Recycle in core; in: ConversationBuffer& buffer, size_t limit_bytes, bool tails = false; out: void; effects: allocation/free, mutates state.
- `basalt::core::compatible` (`include/basalt/core/conversation_buffer.hpp:256`) — Compatible in core; in: size_t capacity, size_t need; out: bool; effects: filesystem.
- `ConversationBuffer::take_segment` (`include/basalt/core/conversation_buffer.hpp:262`) — Take segment; in: ConversationSegmentPool* pool, size_t capacity; out: ConversationBuffer::Segment ConversationBuffer::; effects: allocation/free, mutates state.

## `include/basalt/core/conversation_cache.hpp` (73 functions)

Verdict: reviewed line by line; 27 trivial/short functions are named individually below rather than grouped away. 
Issues: Allocator exception safety, budget accounting, lock-range keying and unchecked index paths need hardening (`conversation_cache.hpp:1`).

- `basalt::core::conversation_monotonic_ns` (`include/basalt/core/conversation_cache.hpp:36`) — Monotonic nanoseconds for the value policy's idle-time weight (SavedConversation's parkedat / lasthit).; in: no args; out: uint64_t; effects: pure/local computation.
- `basalt::core::PooledAlloc` (`include/basalt/core/conversation_cache.hpp:68`) — Pooled alloc in core; in: const PooledAlloc<U>&; out: template <class U>; effects: pure/local computation.
- `basalt::core::allocate` (`include/basalt/core/conversation_cache.hpp:70`) — Allocate in core; in: size_t n; out: T*; effects: concurrency, filesystem, mutates state.
- `basalt::core::deallocate` (`include/basalt/core/conversation_cache.hpp:114`) — Deallocate in core; in: T* ptr, size_t n; out: void; effects: allocation/free, concurrency, filesystem, mutates state.
- `basalt::core::construct` (`include/basalt/core/conversation_cache.hpp:148`) — Construct in core; in: U* p; out: template <class U> void; effects: allocation/free, filesystem.
- `basalt::core::reserve` (`include/basalt/core/conversation_cache.hpp:156`) — No construct(p, args...): with one, the standard library copies a vector of these element by element (a 112 MiB checkpoint in ~31 ms on the N1X) instead of as one memmove (~4.4 ms); without, allocatortraits constructs from arguments by plac; in: size_t bytes, size_t count, const HostPin* pin = nullptr; out: bool; effects: allocation/free, data copy/IO, concurrency, filesystem.
- `basalt::core::release_pooled` (`include/basalt/core/conversation_cache.hpp:185`) — Frees the blocks the pool keeps beyond the reserved ones; returns their bytes.; in: no args; out: size_t; effects: concurrency, filesystem, mutates state.
- `basalt::core::reserved_bytes` (`include/basalt/core/conversation_cache.hpp:198`) — The bytes of the blocks reserved for checkpoints, in the pool or held by checkpoints.; in: no args; out: size_t; effects: concurrency, filesystem.
- `basalt::core::locked_bytes` (`include/basalt/core/conversation_cache.hpp:206`) — The bytes of the blocks page-locked now, in the pool or held by checkpoints.; in: no args; out: size_t; effects: concurrency, filesystem.
- `basalt::core::in` (`include/basalt/core/conversation_cache.hpp:230`) — The entry of m (a block start -> its bytes) whose block holds ptr, else null.; in: const std::map<void*, V>& m, const void* ptr; out: template <class V>  const std::pair<void* const, V>*; effects: filesystem, failure path.
- `basalt::core::bytes_of` (`include/basalt/core/conversation_cache.hpp:238`) — Bytes of in core; in: size_t b; out: size_t; effects: filesystem.
- `basalt::core::bytes_of` (`include/basalt/core/conversation_cache.hpp:239`) — Bytes of in core; in: const std::pair<const HostPin*, size_t>& v; out: size_t; effects: filesystem.
- `basalt::core::locked_at` (`include/basalt/core/conversation_cache.hpp:240`) — Locked at in core; in: const Pool& p, const void* ptr; out: bool; effects: filesystem.
- `basalt::core::drop` (`include/basalt/core/conversation_cache.hpp:241`) — Drop in core; in: Pool& p, void* ptr; out: void; effects: allocation/free, filesystem, mutates state.
- `basalt::core::pool` (`include/basalt/core/conversation_cache.hpp:249`) — Pool in core; in: no args; out: Pool&; effects: allocation/free, filesystem.
- `basalt::core::bytes` (`include/basalt/core/conversation_cache.hpp:275`) — Bytes in core; in: no args; out: size_t; effects: filesystem.
- `basalt::core::conversation_keeps_latest_turn` (`include/basalt/core/conversation_cache.hpp:285`) — Conversation keeps latest turn in core; in: const std::vector<ConversationCheckpoint>& checkpoints, int64_t kept; out: bool; effects: failure path.
- `basalt::core::bytes` (`include/basalt/core/conversation_cache.hpp:305`) — Bytes in core; in: no args; out: size_t; effects: pure/local computation.
- `basalt::core::bytes` (`include/basalt/core/conversation_cache.hpp:316`) — Bytes in core; in: no args; out: size_t; effects: pure/local computation.
- `basalt::core::conversation_checkpoints_split` (`include/basalt/core/conversation_cache.hpp:336`) — Conversation checkpoints split in core; in: std::vector<ConversationCheckpoint>&& checks, size_t stages; out: ConversationCheckpointSplit; effects: mutates state.
- `basalt::core::conversation_checkpoints_merge` (`include/basalt/core/conversation_cache.hpp:358`) — false (and out empty) when the parts do not line up: a stage with another number of checkpoints, or a part whose ids differ from its checkpoint's.; in: ConversationCheckpointSplit&& split, std::vector<ConversationCheckpoint>& out; out: bool; effects: mutates state, failure path.
- `basalt::core::bytes` (`include/basalt/core/conversation_cache.hpp:398`) — Bytes in core; in: no args; out: size_t; effects: pure/local computation.
- `basalt::core::conversation_ids_equal_linear` (`include/basalt/core/conversation_cache.hpp:410`) — Element-by-element token equality, any token width.; in: const int32_t* ids, size_t n, const Token* prompt; out: template<class Token> bool; effects: failure path.
- `basalt::core::conversation_ids_equal` (`include/basalt/core/conversation_cache.hpp:419`) — The same answer as conversationidsequallinear.; in: const int32_t* ids, size_t n, const Token* prompt; out: template<class Token> bool; effects: pure/local computation.
- `basalt::core::conversation_prefix` (`include/basalt/core/conversation_cache.hpp:425`) — Conversation prefix in core; in: const ConversationCheckpoint& c, const std::vector<Token>& prompt, const std::vector<ConversationImageKey>&...; out: template<class Token> int64_t; effects: pure/local computation.
- `basalt::core::untiered_shares_turn` (`include/basalt/core/conversation_cache.hpp:441`) — Untiered shares turn in core; in: const std::vector<ConversationCheckpoint>& outgoing, const std::vector<ConversationCheckpoint>& incoming, c...; out: bool; effects: failure path.
- `basalt::core::enabled` (`include/basalt/core/conversation_cache.hpp:469`) — Enabled in core; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::bytes` (`include/basalt/core/conversation_cache.hpp:470`) — Bytes in core; in: no args; out: size_t; effects: pure/local computation.
- `basalt::core::prefault_counter` (`include/basalt/core/conversation_cache.hpp:471`) — Prefault counter in core; in: no args; out: std::shared_ptr<std::atomic<size_t>>; effects: concurrency, mutates state.
- `basalt::core::prefault_bytes` (`include/basalt/core/conversation_cache.hpp:475`) — Prefault bytes in core; in: no args; out: size_t; effects: pure/local computation.
- `basalt::core::prefault_room` (`include/basalt/core/conversation_cache.hpp:478`) — Prefault room in core; in: no args; out: size_t; effects: pure/local computation.
- `basalt::core::size` (`include/basalt/core/conversation_cache.hpp:482`) — Size in core; in: no args; out: void/ctor; effects: pure/local computation.
- `basalt::core::slot_size` (`include/basalt/core/conversation_cache.hpp:484`) — the idle slots' conversations among them (putslot) and their bytes; in: no args; out: size_t; effects: pure/local computation.
- `basalt::core::slot_bytes` (`include/basalt/core/conversation_cache.hpp:485`) — Slot bytes in core; in: no args; out: size_t; effects: pure/local computation.
- `basalt::core::evictions` (`include/basalt/core/conversation_cache.hpp:486`) — Evictions in core; in: no args; out: size_t; effects: pure/local computation.
- `basalt::core::segment_pool` (`include/basalt/core/conversation_cache.hpp:487`) — Segment pool in core; in: no args; out: ConversationSegmentPool&; effects: pure/local computation.
- `basalt::core::segment_pool` (`include/basalt/core/conversation_cache.hpp:488`) — Segment pool in core; in: no args; out: const ConversationSegmentPool&; effects: pure/local computation.
- `basalt::core::has_recyclable_slot` (`include/basalt/core/conversation_cache.hpp:489`) — Has recyclable slot in core; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::recycle_slot` (`include/basalt/core/conversation_cache.hpp:493`) — Recycle slot in core; in: SavedConversation&& image, size_t limit, bool replace_pool = true; out: void; effects: mutates state.
- `basalt::core::note_hit` (`include/basalt/core/conversation_cache.hpp:508`) — the entry at index was just taken for a request: it paid for its RAM, so the value policy weighs its reuse.; in: size_t index; out: void; effects: pure/local computation.
- `basalt::core::set_lock` (`include/basalt/core/conversation_cache.hpp:523`) — A parked conversation is the engine's one large host region that nothing else pins: the expert arena and the checkpoint pool are page-locked, the parked K/V is not, so the OS writes it to swap and a restore pays for that back in major fault; in: const HostRangeLock* rl, size_t cap; out: void; effects: mutates state.
- `basalt::core::locked_bytes` (`include/basalt/core/conversation_cache.hpp:532`) — The bytes of parked K/V page-locked now.; in: no args; out: size_t; effects: pure/local computation.
- `basalt::core::retain` (`include/basalt/core/conversation_cache.hpp:538`) — Retain in core; in: std::vector<ConversationKv>&& kv, int64_t tokens, std::vector<std::vector<ConversationKv>>&& stage_kv = {},...; out: void; effects: mutates state.
- `basalt::core::limit_reuse` (`include/basalt/core/conversation_cache.hpp:547`) — Limit reuse in core; in: int64_t first_dirty; out: void; effects: mutates state.
- `basalt::core::drop_reuse_unless` (`include/basalt/core/conversation_cache.hpp:554`) — Drop reuse unless in core; in: const void* owner; out: void; effects: mutates state.
- `basalt::core::take_reuse` (`include/basalt/core/conversation_cache.hpp:557`) — Take reuse in core; in: const void* owner = nullptr; out: ConversationKvReuse; effects: pure/local computation.
- `basalt::core::peek_reuse` (`include/basalt/core/conversation_cache.hpp:561`) — Peek reuse in core; in: const void* owner; out: const ConversationKvReuse*; effects: pure/local computation.
- `basalt::core::retained_bytes` (`include/basalt/core/conversation_cache.hpp:564`) — Retained bytes in core; in: no args; out: size_t; effects: pure/local computation.
- `basalt::core::can_fit` (`include/basalt/core/conversation_cache.hpp:565`) — Can fit in core; in: size_t incoming, size_t held = 0; out: bool; effects: pure/local computation.
- `basalt::core::best` (`include/basalt/core/conversation_cache.hpp:571`) — Best in core; in: const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images, bool cvec; out: template<class Token> Match; effects: filesystem.
- `basalt::core::covers_park` (`include/basalt/core/conversation_cache.hpp:591`) — Index of a budgeted park that can restore the outgoing conversation and its checkpoints.; in: const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images, const std::vector<Convers...; out: std::optional<size_t>; effects: failure path.
- `basalt::core::refresh_park` (`include/basalt/core/conversation_cache.hpp:609`) — Re-park the image found by coverspark without copying its payload or losing its hits.; in: size_t index, const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images, const std::...; out: size_t; effects: pure/local computation.
- `basalt::core::each_live_ids` (`include/basalt/core/conversation_cache.hpp:621`) — Each parked conversation with no pictures and the control-vector state cvec: its live tokens, the model's own pieces.; in: bool cvec, F&& f; out: template <class F> void; effects: pure/local computation.
- `basalt::core::shares_start_only` (`include/basalt/core/conversation_cache.hpp:631`) — m reaches its entry through a checkpoint the entry holds a deeper one than: the prompt shares the conversation's start (a system prompt) and leaves it before its last turn boundary, so it is another conversation by the rule dropsuperseded k; in: const Match& m; out: bool; effects: failure path.
- `basalt::core::take` (`include/basalt/core/conversation_cache.hpp:638`) — Take in core; in: size_t index; out: SavedConversation; effects: mutates state.
- `basalt::core::drop_untiered_park` (`include/basalt/core/conversation_cache.hpp:646`) — Drop untiered park in core; in: size_t recycle_limit = 0; out: bool; effects: failure path.
- `basalt::core::take_oldest` (`include/basalt/core/conversation_cache.hpp:655`) — The longest parked conversation leaves accepts, out of the cache (an idle slot's or a budgeted one alike); none when it accepts no entry.; in: Fn leaves; out: template<class Fn> std::optional<SavedConversation>; effects: failure path.
- `basalt::core::make_room` (`include/basalt/core/conversation_cache.hpp:664`) — Make room in core; in: size_t incoming, size_t held = 0, size_t warm_credit = 0; out: bool; effects: mutates state, failure path.
- `basalt::core::put_slot` (`include/basalt/core/conversation_cache.hpp:680`) — An idle batch slot's conversation, out of VRAM: kept up to keep slots regardless of the byte budget (the caller has admitted its RAM), and when the cache is enabled (conversation-cache-mib > 0) up to max(keep, slots) distinct conversations ; in: SavedConversation&& image, size_t keep, size_t recycle_limit = 0; out: void; effects: mutates state.
- `basalt::core::evict_until_fits` (`include/basalt/core/conversation_cache.hpp:707`) — The caller's own PHYSICAL-RAM admission of a snapshot need it knows and the cache does not: shed the oldest parked conversations, the budgeted ones first and then the idle slots' (a shared KV pool parks only those, and its keep rule counts ; in: Fits fits; out: template <class Fits> size_t; effects: pure/local computation.
- `basalt::core::evict_until_fits` (`include/basalt/core/conversation_cache.hpp:714`) — With spilling on, evictoldest only MOVES the park into spilled (which otherwise waits for the RAM guard to drain it), so the RAM this gate is short of comes back only once drain() hands those parks to the tier below; without that the loop c; in: Fits fits, Drain drain; out: template <class Fits, class Drain> size_t; effects: pure/local computation.
- `basalt::core::set_spill` (`include/basalt/core/conversation_cache.hpp:726`) — With spilling on, what makeroom evicts waits in takespilled() for the tier below (the disk) instead of going.; in: bool on; out: void; effects: mutates state.
- `basalt::core::take_spilled` (`include/basalt/core/conversation_cache.hpp:727`) — Take spilled in core; in: no args; out: std::vector<SavedConversation>; effects: pure/local computation.
- `basalt::core::drop_superseded` (`include/basalt/core/conversation_cache.hpp:736`) — Drop superseded in core; in: const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images, const std::vector<Convers...; out: size_t; effects: mutates state, failure path.
- `basalt::core::superseded` (`include/basalt/core/conversation_cache.hpp:764`) — Superseded in core; in: no args; out: size_t; effects: pure/local computation.
- `basalt::core::clear` (`include/basalt/core/conversation_cache.hpp:768`) — Clear in core; in: no args; out: size_t; effects: allocation/free, mutates state.
- `basalt::core::put` (`include/basalt/core/conversation_cache.hpp:783`) — Put in core; in: SavedConversation&& image, size_t held = 0; out: bool; effects: mutates state, failure path.
- `basalt::core::budgeted_bytes` (`include/basalt/core/conversation_cache.hpp:796`) — Budgeted bytes in core; in: no args; out: private: size_t; effects: pure/local computation.
- `basalt::core::each_kv_range` (`include/basalt/core/conversation_cache.hpp:800`) — Every K/V range of an image, segment by segment: the buffers a restore copies back into the device.; in: const SavedConversation& e, Fn fn; out: template <class Fn>  void; effects: filesystem.
- `basalt::core::lock_image` (`include/basalt/core/conversation_cache.hpp:815`) — Page-locks an image's K/V, up to lockcap in total across the parked set, or releases exactly the bytes that image had locked.; in: const SavedConversation& e, bool on; out: void; effects: mutates state.
- `basalt::core::forget` (`include/basalt/core/conversation_cache.hpp:839`) — Forget in core; in: const SavedConversation& e; out: void; effects: mutates state.
- `basalt::core::evict_oldest` (`include/basalt/core/conversation_cache.hpp:850`) — Evict oldest in core; in: bool from_slot, size_t recycle_limit = 0; out: bool; effects: mutates state, failure path.
- `basalt::core::eviction_score` (`include/basalt/core/conversation_cache.hpp:876`) — the value policy's eviction score: expected prefill tokens saved per MiB of RAM kept, damped by idle time; in: const SavedConversation& e; out: double; effects: filesystem.

## `include/basalt/core/conversation_memory.hpp` (5 functions)

Verdict: reviewed line by line; 1 trivial/short functions are named individually below rather than grouped away. 
Issues: Admission arithmetic must be overflow-checked at call sites (`conversation_memory.hpp:16`).

- `basalt::core::conversation_memory_admit` (`include/basalt/core/conversation_memory.hpp:16`) — Conversation memory admit in core; in: std::optional<uint64_t> available, uint64_t allocation, uint64_t floor; out: bool; effects: pure/local computation.
- `basalt::core::bool` (`include/basalt/core/conversation_memory.hpp:30`) — Bool in core; in: no args; out: operator; effects: pure/local computation.
- `basalt::core::refused` (`include/basalt/core/conversation_memory.hpp:44`) — Refused in core; in: no args; out: public: bool; effects: concurrency, filesystem, mutates state.
- `basalt::core::admitted` (`include/basalt/core/conversation_memory.hpp:52`) — A capture was admitted; the refusals of the episode it ends, 0 when none was open.; in: no args; out: uint64_t; effects: concurrency, mutates state.
- `basalt::core::total` (`include/basalt/core/conversation_memory.hpp:59`) — The refusals since the engine started.; in: no args; out: uint64_t; effects: concurrency.

## `include/basalt/core/conversation_prefault.hpp` (10 functions)

Verdict: reviewed line by line; 6 trivial/short functions are named individually below rather than grouped away. 
Issues: Zero-size touch, target-sum overflow and grow race (`conversation_prefault.hpp:1`).

- `basalt::core::ConversationPrefault` (`include/basalt/core/conversation_prefault.hpp:17`) — Conversation prefault in core; in: size_t base; out: public:; effects: pure/local computation.
- `basalt::core::ConversationPrefault` (`include/basalt/core/conversation_prefault.hpp:19`) — Conversation prefault in core; in: std::vector<size_t> sizes, std::shared_ptr<std::atomic<size_t>> reservation = {}; out: void/ctor; effects: concurrency, mutates state.
- `basalt::core::grow_to` (`include/basalt/core/conversation_prefault.hpp:31`) — Grow to in core; in: size_t target; out: void; effects: pure/local computation.
- `basalt::core::target` (`include/basalt/core/conversation_prefault.hpp:34`) — Target in core; in: no args; out: size_t; effects: pure/local computation.
- `basalt::core::filled_bytes` (`include/basalt/core/conversation_prefault.hpp:35`) — Filled bytes in core; in: no args; out: size_t; effects: pure/local computation.
- `basalt::core::fill_one` (`include/basalt/core/conversation_prefault.hpp:38`) — Fill one in core; in: Admit admit; out: template<class Admit> bool; effects: allocation/free, data copy/IO, filesystem, mutates state.
- `basalt::core::full` (`include/basalt/core/conversation_prefault.hpp:65`) — Full in core; in: no args; out: bool; effects: mutates state.
- `basalt::core::close` (`include/basalt/core/conversation_prefault.hpp:68`) — Close in core; in: ConversationSegmentPool* destination = nullptr; out: size_t; effects: data copy/IO, filesystem, mutates state.
- `basalt::core::open` (`include/basalt/core/conversation_prefault.hpp:88`) — Open in core; in: no args; out: private: bool; effects: data copy/IO, filesystem.
- `basalt::core::touch` (`include/basalt/core/conversation_prefault.hpp:90`) — Touch in core; in: uint8_t* p, size_t n; out: bool; effects: filesystem, failure path.

## `include/basalt/core/conversation_store.hpp` (6 functions)

Verdict: reviewed line by line; 6 trivial/short functions are named individually below rather than grouped away. 
Issues: Store identity/integrity is non-cryptographic; see findings (`conversation_store.hpp:246`).

- `basalt::core::ConversationStoreBuffer` (`include/basalt/core/conversation_store.hpp:49`) — Conversation store buffer in core; in: size_t n; out: void/ctor; effects: allocation/free.
- `basalt::core::data` (`include/basalt/core/conversation_store.hpp:53`) — Data in core; in: no args; out: uint8_t*; effects: filesystem.
- `basalt::core::conversation_queue_takes` (`include/basalt/core/conversation_store.hpp:59`) — Whether the writer's queue takes an image of bytes behind queued bytes of images (waiting or being written): while they stay within cap together.; in: uint64_t queued, uint64_t bytes, uint64_t cap; out: bool; effects: pure/local computation.
- `basalt::core::set_row_cells` (`include/basalt/core/conversation_store.hpp:64`) — Set row cells in core; in: int64_t cells; out: public: void; effects: filesystem, mutates state.
- `basalt::core::enabled` (`include/basalt/core/conversation_store.hpp:92`) — Enabled in core; in: no args; out: bool; effects: filesystem.
- `basalt::core::budget` (`include/basalt/core/conversation_store.hpp:93`) — Budget in core; in: no args; out: uint64_t; effects: pure/local computation.

## `include/basalt/core/conversation_stream.hpp` (1 functions)

Verdict: reviewed line by line; 0 trivial/short functions are named individually below rather than grouped away. 
Issues: Byte sums can overflow and checkpoint pointers are dereferenced without null checks (`conversation_stream.hpp:1`).

- `basalt::core::bytes` (`include/basalt/core/conversation_stream.hpp:50`) — The state it holds: the live running state, the K/V and the checkpoints' states.; in: no args; out: uint64_t; effects: filesystem.

## `include/basalt/core/cuda_cc.hpp` (6 functions)

Verdict: reviewed line by line; 6 trivial/short functions are named individually below rather than grouped away. 
Issues: HIP acceptance is broader than compiled gfx targets; gfx1200/gfx1201 are not distinguished host-side (`cuda_cc.hpp:1`).

- `basalt::core::cuda_cc_is_ours` (`include/basalt/core/cuda_cc.hpp:25`) — Whether a card of compute capability major.minor runs this build's main kernels (RDNA 2 = 10.3+, RDNA 3 = 11.x, RDNA 4 = 12.x).; in: int major, int minor; out: bool; effects: pure/local computation.
- `basalt::core::cuda_cc_name` (`include/basalt/core/cuda_cc.hpp:28`) — "gfx1201;gfx1101", for messages.; in: no args; out: std::string; effects: pure/local computation.
- `basalt::core::cuda_cc_dotted` (`include/basalt/core/cuda_cc.hpp:30`) — "RDNA3/RDNA4 (gfx1201;gfx1101)", for messages.; in: no args; out: std::string; effects: pure/local computation.
- `basalt::core::cuda_cc_is_ours` (`include/basalt/core/cuda_cc.hpp:33`) — Whether a card of compute capability major.minor runs this build's main kernels.; in: int major, int minor; out: bool; effects: pure/local computation.
- `basalt::core::cuda_cc_name` (`include/basalt/core/cuda_cc.hpp:36`) — "sm120" / "sm121", for messages.; in: no args; out: std::string; effects: pure/local computation.
- `basalt::core::cuda_cc_dotted` (`include/basalt/core/cuda_cc.hpp:38`) — "12.0" / "12.1", for messages.; in: no args; out: std::string; effects: pure/local computation.

## `include/basalt/core/decode_host_timing.hpp` (2 functions)

Verdict: reviewed line by line; 1 trivial/short functions are named individually below rather than grouped away. 
Issues: No specific defect found; timing values are only as trustworthy as caller clock pairing (`decode_host_timing.hpp:1`).

- `basalt::core::Scope` (`include/basalt/core/decode_host_timing.hpp:32`) — Scope in core; in: DecodeHostTiming* timing; out: void/ctor; effects: pure/local computation.
- `basalt::core::mark` (`include/basalt/core/decode_host_timing.hpp:38`) — Mark in core; in: int phase; out: void; effects: filesystem.

## `include/basalt/core/device.hpp` (6 functions)

Verdict: reviewed line by line; 6 trivial/short functions are named individually below rather than grouped away. 
Issues: Device selection/restore failures are not consistently propagated (`device.hpp:1`).

- `basalt::core::code` (`include/basalt/core/device.hpp:86`) — Code in core; in: no args; out: int; effects: pure/local computation.
- `basalt::core::capacity` (`include/basalt/core/device.hpp:105`) — Capacity in core; in: no args; out: uint64_t; effects: pure/local computation.
- `basalt::core::used` (`include/basalt/core/device.hpp:106`) — Used in core; in: no args; out: uint64_t; effects: pure/local computation.
- `basalt::core::peak` (`include/basalt/core/device.hpp:107`) — Peak in core; in: no args; out: uint64_t; effects: allocation/free.
- `basalt::core::ordinal` (`include/basalt/core/device.hpp:108`) — Ordinal in core; in: no args; out: int; effects: pure/local computation.
- `basalt::core::base` (`include/basalt/core/device.hpp:109`) — Base in core; in: no args; out: void*; effects: pure/local computation.

## `include/basalt/core/device_copy.hpp` (4 functions)

Verdict: reviewed line by line; 0 trivial/short functions are named individually below rather than grouped away. 
Issues: Integrated-GPU pageable-copy ordering workaround is CUDA-only (`device_copy.hpp:1`).

- `basalt::core::any_integrated_device` (`include/basalt/core/device_copy.hpp:15`) — Whether any CUDA device of this process is an integrated GPU (cudaDevAttrIntegrated), asked once.; in: no args; out: bool; effects: GPU runtime/state, filesystem, failure path.
- `basalt::core::device_copy` (`include/basalt/core/device_copy.hpp:42`) — cudaMemcpy, whose host-to-device copy has landed when this returns.; in: void* dst, const void* src, size_t count, cudaMemcpyKind kind; out: cudaError_t; effects: GPU runtime/state.
- `basalt::core::cuda_drain_error` (`include/basalt/core/device_copy.hpp:56`) — Drains the latched CUDA error and reports it under what: true when the latch was empty.; in: const char* what; out: bool; effects: logging/formatting, failure path.
- `basalt::core::cuda_checkpoint` (`include/basalt/core/device_copy.hpp:65`) — A checkpoint: the whole device synchronized, then the latch drained.; in: const char* what; out: bool; effects: GPU runtime/state, logging/formatting, failure path.

## `include/basalt/core/device_take.hpp` (1 functions)

Verdict: reviewed line by line; 0 trivial/short functions are named individually below rather than grouped away. 
Issues: Direct CUDA header include and allocation leak if ownership vector push throws (`device_take.hpp:1`).

- `basalt::core::device_take` (`include/basalt/core/device_take.hpp:17`) — bytes of device memory (16 at least), listed in owned.; in: std::vector<void*>& owned, size_t bytes, bool& ok; out: void*; effects: GPU runtime/state, mutates state, failure path.

## `include/basalt/core/diag.hpp` (2 functions)

Verdict: reviewed line by line; 0 trivial/short functions are named individually below rather than grouped away. 
Issues: No specific defect found in scope (`diag.hpp:1`).

- `basalt::core::diagnostics` (`include/basalt/core/diag.hpp:26`) — Diagnostics in core; in: no args; out: Diag&; effects: filesystem.
- `basalt::core::exp_flag` (`include/basalt/core/diag.hpp:32`) — Exp flag in core; in: const char* name, double def = 0.0; out: double; effects: pure/local computation.

## `include/basalt/core/draft_cum.hpp` (18 functions)

Verdict: reviewed line by line; 5 trivial/short functions are named individually below rather than grouped away. 
Issues: Unclamped history/probability inputs, negative index and division by zero-cost entries (`draft_cum.hpp:1`).

- `basalt::core::draft_cum_acc` (`include/basalt/core/draft_cum.hpp:35`) — The acceptance rate the rule assigns a sampled draft by its probability bin.; in: DraftCumTable t, float p; out: DRAFT_CUM_HD  float; effects: pure/local computation.
- `basalt::core::draft_keep` (`include/basalt/core/draft_cum.hpp:44`) — Whether draft j stays in the window: prod{i <= j} acc(probs[i]) >= th.; in: DraftCumTable t, const float* probs, int j, float th; out: DRAFT_CUM_HD  bool; effects: pure/local computation.
- `basalt::core::draft_cum_cpu_mb` (`include/basalt/core/draft_cum.hpp:56`) — The CPU-served expert bytes per expert slot, in MB, set once when the expert tiers are final.; in: no args; out: float&; effects: filesystem.
- `basalt::core::draft_cum_scale` (`include/basalt/core/draft_cum.hpp:57`) — Draft cum scale in core; in: no args; out: float; effects: pure/local computation.
- `basalt::core::draft_cum_base` (`include/basalt/core/draft_cum.hpp:62`) — Draft cum base in core; in: no args; out: float; effects: pure/local computation.
- `basalt::core::DraftCumAdapt` (`include/basalt/core/draft_cum.hpp:74`) — Draft cum adapt in core; in: DraftCumTable t; out: void/ctor; effects: pure/local computation.
- `basalt::core::th` (`include/basalt/core/draft_cum.hpp:75`) — Th in core; in: no args; out: float; effects: pure/local computation.
- `basalt::core::keep` (`include/basalt/core/draft_cum.hpp:76`) — Keep in core; in: const float* probs, int j; out: bool; effects: pure/local computation.
- `basalt::core::observe` (`include/basalt/core/draft_cum.hpp:79`) — One verified window of the MTP chain: n drafts were offered with probabilities probs[0..n), acc accepted.; in: const float* probs, int n, int acc; out: void; effects: pure/local computation.
- `basalt::core::observe_expected` (`include/basalt/core/draft_cum.hpp:86`) — A window in which e drafts were expected accepted and acc were.; in: double e, int acc; out: void; effects: pure/local computation.
- `basalt::core::draft_rule_chance` (`include/basalt/core/draft_cum.hpp:112`) — Draft rule chance in core; in: float hist, float p; out: DRAFT_CUM_HD  float; effects: pure/local computation.
- `basalt::core::draft_rule_keep` (`include/basalt/core/draft_cum.hpp:119`) — Whether draft j stays: probs[0..j] are the drafts' own probabilities.; in: const float* probs, int j, const DraftRule& r; out: DRAFT_CUM_HD  bool; effects: failure path.
- `basalt::core::observe` (`include/basalt/core/draft_cum.hpp:142`) — Observe in core; in: int drafts, int accepted; out: void; effects: pure/local computation.
- `basalt::core::observe_ms` (`include/basalt/core/draft_cum.hpp:152`) — Observe ms in core; in: int t, double round_ms; out: void; effects: pure/local computation.
- `basalt::core::cost` (`include/basalt/core/draft_cum.hpp:162`) — A weighted line through the sizes' measured times: the round time is close to linear in the rows, and a size measured dear once (or long ago) moves with the others instead of ruling itself out.; in: int t; out: double; effects: pure/local computation.
- `basalt::core::fill` (`include/basalt/core/draft_cum.hpp:176`) — Fill in core; in: DraftRule& r; out: void; effects: pure/local computation.
- `basalt::core::skip_drafts` (`include/basalt/core/draft_cum.hpp:194`) — Whether a window without drafts pays best before any draft is made: the survival by depth alone (no draft's own probability yet), against the measured round times, up to cap rows.; in: const DraftRule& r, int cap; out: bool; effects: filesystem, failure path.
- `basalt::core::window` (`include/basalt/core/draft_cum.hpp:205`) — The window (1 + up to n drafts) with the most expected tokens per ms.; in: const DraftRule& r, const float* probs, int n, int cap; out: int; effects: filesystem.

## `include/basalt/core/elastic_array.hpp` (5 functions)

Verdict: reviewed line by line; 5 trivial/short functions are named individually below rather than grouped away. 
Issues: Flat-allocation fallback silently removes elasticity (`elastic_array.hpp:1`).

- `basalt::core::usable` (`include/basalt/core/elastic_array.hpp:31`) — False once a new extent's map, clear or release could not be confirmed: the array is not grown or trimmed again.; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::out_of_memory` (`include/basalt/core/elastic_array.hpp:33`) — The last ensure failed only because the device lacked the memory (nothing was mapped).; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::data` (`include/basalt/core/elastic_array.hpp:34`) — Data in core; in: no args; out: uint8_t*; effects: pure/local computation.
- `basalt::core::backed` (`include/basalt/core/elastic_array.hpp:35`) — Backed in core; in: no args; out: uint64_t; effects: pure/local computation.
- `basalt::core::capacity` (`include/basalt/core/elastic_array.hpp:36`) — Capacity in core; in: no args; out: uint64_t; effects: pure/local computation.

## `include/basalt/core/elastic_kv.hpp` (2 functions)

Verdict: reviewed line by line; 1 trivial/short functions are named individually below rather than grouped away. 
Issues: Elasticity depends on VMM/flat fallback below it (`elastic_kv.hpp:1`).

- `basalt::core::log_elastic_kv_ceiling` (`include/basalt/core/elastic_kv.hpp:18`) — The start line: cells fit in sessions sessions (full at full context) before the expert cache reaches the floorslots slots a prompt chunk needs (allcards: the sum over a layer split's cards).; in: int64_t cells, int sessions, int64_t full, int64_t floor_slots, bool all_cards = false; out: void; effects: logging/formatting.
- `basalt::core::kv_room_word` (`include/basalt/core/elastic_kv.hpp:28`) — The INFO word of a session whose state grows with its conversations, said at READY: the VRAM the state on target (LoadProgress::cuda) can still take beyond what the load reported there (basalt load: kv), and the tokens its sessions hold tog; in: const std::string& target, uint64_t bytes, int64_t tokens; out: std::string; effects: pure/local computation.

## `include/basalt/core/exact_slots.hpp` (2 functions)

Verdict: reviewed line by line; 0 trivial/short functions are named individually below rather than grouped away. 
Issues: Negative blob sizes cast huge; padded addition can wrap (`exact_slots.hpp:1`).

- `basalt::core::blobs_within` (`include/basalt/core/exact_slots.hpp:14`) — How many leading blobs fit in cap bytes when each takes its size rounded up to 256 (the slot stride).; in: const std::vector<int64_t>& blob_bytes, uint64_t cap; out: int64_t; effects: pure/local computation.
- `basalt::core::exact_slots_refusal` (`include/basalt/core/exact_slots.hpp:28`) — The one-line refusal of an exact count that does not fit: the flag's value, what fits (per is " per layer" where the count is per layer, else empty), the free VRAM and the reserve.; in: long long value, long long fit, const char* per, uint64_t free_bytes, int reserve_mib; out: std::string; effects: allocation/free, logging/formatting.

## `include/basalt/core/expert_cache.hpp` (21 functions)

Verdict: reviewed line by line; 19 trivial/short functions are named individually below rather than grouped away. 
Issues: Duplicate ranked experts can pass; `replace` is unchecked (`expert_cache.hpp:58`).

- `basalt::core::build_expert_rank` (`include/basalt/core/expert_cache.hpp:58`) — Builds the flat [nlayers][nexpert] rank table (rank -> expert, in the order the profile's pairs come) for the layers [layerlo, layerlo + nlayers) of a full profile's ranked (layer, expert) pairs covering totallayers.; in: const std::vector<std::pair<int32_t, int32_t>>& pairs, int total_layers, int layer_lo, int n_layers, int n_...; out: bool; effects: data copy/IO, mutates state, failure path.
- `basalt::core::slot_offsets` (`include/basalt/core/expert_cache.hpp:123`) — Byte offset of each slot in the arena (null for uniform slots).; in: no args; out: const uint64_t*; effects: pure/local computation.
- `basalt::core::valid` (`include/basalt/core/expert_cache.hpp:126`) — Valid in core; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::slots` (`include/basalt/core/expert_cache.hpp:130`) — The slots usable now: all of them, unless shrink gave the tail's VRAM back - then the ones wholly inside the VRAM still backed, always a prefix.; in: no args; out: int64_t; effects: pure/local computation.
- `basalt::core::full_slots` (`include/basalt/core/expert_cache.hpp:131`) — Full slots in core; in: no args; out: int64_t; effects: pure/local computation.
- `basalt::core::resident` (`include/basalt/core/expert_cache.hpp:134`) — Slots actually claimed.; in: no args; out: int64_t; effects: pure/local computation.
- `basalt::core::bytes` (`include/basalt/core/expert_cache.hpp:136`) — The bytes of slots() (all of the arena unless shrunk); fullbytes(): of every slot.; in: no args; out: int64_t; effects: pure/local computation.
- `basalt::core::full_bytes` (`include/basalt/core/expert_cache.hpp:137`) — Full bytes in core; in: no args; out: int64_t; effects: pure/local computation.
- `basalt::core::gib` (`include/basalt/core/expert_cache.hpp:138`) — Gib in core; in: no args; out: double; effects: pure/local computation.
- `basalt::core::set_segment_bytes` (`include/basalt/core/expert_cache.hpp:146`) — HOT VRAM RESIZE, OPT-IN (--vram-elastic).; in: int64_t seg_bytes; out: void; effects: mutates state.
- `basalt::core::set_elastic_tail` (`include/basalt/core/expert_cache.hpp:150`) — Set elastic tail in core; in: int64_t tail_bytes; out: void; effects: mutates state.
- `basalt::core::segmented` (`include/basalt/core/expert_cache.hpp:153`) — Segmented in core; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::segment_bytes` (`include/basalt/core/expert_cache.hpp:154`) — Segment bytes in core; in: no args; out: int64_t; effects: pure/local computation.
- `basalt::core::bytes_of` (`include/basalt/core/expert_cache.hpp:174`) — The bytes the first n slots span.; in: int64_t n; out: int64_t; effects: pure/local computation.
- `basalt::core::replace` (`include/basalt/core/expert_cache.hpp:185`) — Publish a same-layer replacement after its slot copy has completed.; in: int64_t layer, int32_t old_expert, int32_t new_expert; out: void; effects: pure/local computation.
- `basalt::core::set_per_layer_admission` (`include/basalt/core/expert_cache.hpp:205`) — GIVE EACH LAYER ITS OWN SLOTS.; in: bool on; out: void; effects: mutates state.
- `basalt::core::per_layer_admission` (`include/basalt/core/expert_cache.hpp:206`) — Per layer admission in core; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::fills` (`include/basalt/core/expert_cache.hpp:238`) — Slots filled so far, for the startup report.; in: no args; out: int64_t; effects: pure/local computation.
- `basalt::core::note_filled` (`include/basalt/core/expert_cache.hpp:240`) — n slots were filled from outside (the loader writes the slots itself).; in: int64_t n; out: void; effects: pure/local computation.
- `basalt::core::set_allow_overcommit` (`include/basalt/core/expert_cache.hpp:242`) — Explicit --expert-cache N: warn instead of refusing early on stale/conservative free-VRAM figures (e.g.; in: bool allow; out: void; effects: mutates state.
- `basalt::core::slot_end` (`include/basalt/core/expert_cache.hpp:244`) — Slot end in core; in: int64_t n; out: private: int64_t; effects: pure/local computation.

## `include/basalt/core/expert_map.hpp` (10 functions)

Verdict: reviewed line by line; 3 trivial/short functions are named individually below rather than grouped away. 
Issues: Zero-byte weight parts can stall; tally note is unchecked (`expert_map.hpp:69`).

- `basalt::core::expert_map_cells` (`include/basalt/core/expert_map.hpp:31`) — The cells of a map over total pairs (or bytes): kExpertMapCells, or one per pair when there are fewer.; in: int64_t total; out: int; effects: pure/local computation.
- `basalt::core::expert_map_begin` (`include/basalt/core/expert_map.hpp:34`) — The first pair of cell c (cell c holds [begin(c), begin(c + 1))); begin(cells) is total.; in: int64_t total, int c; out: int64_t; effects: pure/local computation.
- `basalt::core::expert_map_home` (`include/basalt/core/expert_map.hpp:41`) — The cell's home from its lookups and its experts per tier: the slowest tier above a quarter of the lookups, with none, above a quarter of the experts.; in: const uint64_t look[4], const uint64_t held[4]; out: uint8_t; effects: pure/local computation.
- `basalt::core::expert_map_build` (`include/basalt/core/expert_map.hpp:55`) — The map's cells over every pair: pairhome[p] (core::ExpertHome) and lookups[p] (the lookups since the last map; empty: none) give each cell's home and its summed lookups.; in: const std::vector<uint8_t>& pair_home, const std::vector<uint32_t>& lookups, std::vector<uint8_t>& homes, s...; out: void; effects: mutates state.
- `basalt::core::weight_map_build` (`include/basalt/core/expert_map.hpp:78`) — A dense model's weights as the map: bytes[i] and home[i] are the weights of part i (a layer) in order, laid end to end; cell c covers the bytes [c B / cells, (c + 1) B / cells) of B (cells as for pairs) and its home is where most of them li; in: const std::vector<uint64_t>& bytes, const std::vector<uint8_t>& home, std::vector<uint8_t>& homes, std::vec...; out: void; effects: mutates state.
- `basalt::core::open` (`include/basalt/core/expert_map.hpp:105`) — Open in core; in: int n_layers, int n_expert; out: public: void; effects: filesystem, mutates state.
- `basalt::core::is_open` (`include/basalt/core/expert_map.hpp:112`) — Is open in core; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::total` (`include/basalt/core/expert_map.hpp:113`) — Total in core; in: no args; out: int64_t; effects: pure/local computation.
- `basalt::core::note` (`include/basalt/core/expert_map.hpp:115`) — One lookup of (layer, e); nothing before open().; in: int layer, int e; out: void; effects: pure/local computation.
- `basalt::core::take` (`include/basalt/core/expert_map.hpp:120`) — The counts since the last take, per pair; they start again from zero.; in: std::vector<uint32_t>& lookups; out: void; effects: mutates state.

## `include/basalt/core/expert_source.hpp` (42 functions)

Verdict: reviewed line by line; 39 trivial/short functions are named individually below rather than grouped away. 
Issues: Complement readiness/lifetime and spare-place aliasing are the main hazards (`expert_source.hpp:285`).

- `basalt::core::detail::cache_complement_stride` (`include/basalt/core/expert_source.hpp:51`) — Space for one resident expert, including padding before the next registration boundary.; in: uint64_t bytes, uint64_t alignment; out: uint64_t; effects: pure/local computation.
- `basalt::core::from` (`include/basalt/core/expert_source.hpp:119`) — From in core; in: const ModelSources& s; out: ExpertFiles; effects: filesystem.
- `basalt::core::reads` (`include/basalt/core/expert_source.hpp:144`) — Blobs touched, for the driver to report.; in: no args; out: int64_t; effects: data copy/IO.
- `basalt::core::resident_blob` (`include/basalt/core/expert_source.hpp:148`) — The blob of (layer, expert) when it sits in RAM already (no read, no count), else null.; in: int64_t layer, int64_t expert; out: const uint8_t*; effects: failure path.
- `basalt::core::pinned` (`include/basalt/core/expert_source.hpp:152`) — Whether blob(layer, expert) lies in page-locked, CUDA-registered memory, so an asynchronous host-to-device copy can DMA it directly (no staging copy on the CPU).; in: int64_t layer, int64_t expert; out: bool; effects: failure path.
- `basalt::core::device_alias` (`include/basalt/core/expert_source.hpp:155`) — The DEVICE address of a pinned, mapped blob (the GPU can read it over PCIe), or null.; in: int64_t layer, int64_t expert; out: const uint8_t*; effects: failure path.
- `basalt::core::prefetch` (`include/basalt/core/expert_source.hpp:157`) — A file-backed source: start reading this expert's pages now (it will be needed by the CPU); no-op elsewhere.; in: int64_t layer, int64_t expert; out: void; effects: pure/local computation.
- `basalt::core::advise_cpu` (`include/basalt/core/expert_source.hpp:161`) — A file-backed source: queue the read of these experts' file pages now (a helper thread issues it, the caller does not wait), so a layer's CPU experts come off the disk together rather than one page fault at a time; no-op for an expert held ; in: int64_t layer, const int32_t* ids, int64_t n; out: void; effects: pure/local computation.
- `basalt::core::release` (`include/basalt/core/expert_source.hpp:164`) — A file-backed source: this expert lives in VRAM, so its pages need not stay in RAM - hand them back to the kernel (a later read re-reads the file; no result depends on it).; in: int64_t layer, int64_t expert; out: uint64_t; effects: pure/local computation.
- `basalt::core::pcie_layer` (`include/basalt/core/expert_source.hpp:168`) — Whether the verify window may give the GPU a PCIe share of this layer's misses at all (each expert is still checked with pinned).; in: int64_t layer; out: bool; effects: pure/local computation.
- `basalt::core::file_extent` (`include/basalt/core/expert_source.hpp:172`) — Whether blob(layer, expert) is served from the mapped model file (not from a RAM copy): its bytes are at offset of the open file fd, so they can be read with pread.; in: int64_t layer, int64_t expert, int& fd, uint64_t& offset; out: bool; effects: failure path.
- `basalt::core::advise_pairs` (`include/basalt/core/expert_source.hpp:179`) — Asks the OS for these pairs' bytes ahead of the blob calls that read them.; in: const std::pair<int32_t, int32_t>* pairs, int64_t n; out: bool; effects: failure path.
- `basalt::core::mapped` (`include/basalt/core/expert_source.hpp:287`) — Mapped in core; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::blobs` (`include/basalt/core/expert_source.hpp:288`) — Blobs in core; in: no args; out: int64_t; effects: pure/local computation.
- `basalt::core::pinned_bytes` (`include/basalt/core/expert_source.hpp:289`) — Pinned bytes in core; in: no args; out: uint64_t; effects: pure/local computation.
- `basalt::core::resident_bytes` (`include/basalt/core/expert_source.hpp:290`) — Resident bytes in core; in: no args; out: uint64_t; effects: pure/local computation.
- `basalt::core::complement_pinned` (`include/basalt/core/expert_source.hpp:291`) — Complement pinned in core; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::complement_allocation_pinned` (`include/basalt/core/expert_source.hpp:292`) — Complement allocation pinned in core; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::complement_ready` (`include/basalt/core/expert_source.hpp:293`) — Complement ready in core; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::locked_bytes` (`include/basalt/core/expert_source.hpp:294`) — Locked bytes in core; in: no args; out: uint64_t; effects: pure/local computation.
- `basalt::core::complement_unpinned` (`include/basalt/core/expert_source.hpp:301`) — Complement unpinned in core; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::resident_lent_slots` (`include/basalt/core/expert_source.hpp:306`) — Lend-region slots whose experts the compact copy holds (the last ones of the cache).; in: no args; out: int64_t; effects: pure/local computation.
- `basalt::core::exchange_capacity` (`include/basalt/core/expert_source.hpp:319`) — Exchange capacity in core; in: no args; out: int64_t; effects: pure/local computation.
- `basalt::core::exchanges_staged` (`include/basalt/core/expert_source.hpp:329`) — Exchanges staged in core; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::exchanges` (`include/basalt/core/expert_source.hpp:330`) — Exchanges in core; in: no args; out: int64_t; effects: pure/local computation.
- `basalt::core::set_spares` (`include/basalt/core/expert_source.hpp:336`) — Set spares in core; in: int64_t n; out: void; effects: mutates state.
- `basalt::core::spares_free` (`include/basalt/core/expert_source.hpp:337`) — Spares free in core; in: no args; out: int64_t; effects: pure/local computation.
- `basalt::core::set_homes_reserve` (`include/basalt/core/expert_source.hpp:370`) — RAM above the reserve that a take leaves free (the engine's later allocations).; in: uint64_t bytes; out: void; effects: mutates state.
- `basalt::core::set_file_cache` (`include/basalt/core/expert_source.hpp:372`) — The shape of the file cache the experts left in the file read through: the top-up leaves its floor free.; in: const FileCache& c; out: void; effects: mutates state.
- `basalt::core::file_reads` (`include/basalt/core/expert_source.hpp:377`) — With the compact copy ready: blobs read from the mapped file since (what the plain mmap mode may read from the SSD).; in: no args; out: int64_t; effects: pure/local computation.
- `basalt::core::ram_reads` (`include/basalt/core/expert_source.hpp:380`) — CS-T per-tier counters: blobs served from the RAM copy, and the bytes read from the mapped files (the blobs filereads counts, plus the prompt path's copies of them).; in: no args; out: int64_t; effects: pure/local computation.
- `basalt::core::file_read_bytes` (`include/basalt/core/expert_source.hpp:381`) — File read bytes in core; in: no args; out: uint64_t; effects: pure/local computation.
- `basalt::core::reads` (`include/basalt/core/expert_source.hpp:398`) — Blobs touched, for the driver to report.; in: no args; out: int64_t; effects: data copy/IO.
- `basalt::core::blob_bytes_at` (`include/basalt/core/expert_source.hpp:406`) — The blob's exact bytes, and its offset in the mapped section: per expert for a v8 layer, else the slot stride.; in: int64_t layer, int64_t expert; out: uint64_t; effects: pure/local computation.
- `basalt::core::blob_off_at` (`include/basalt/core/expert_source.hpp:410`) — Blob off at in core; in: int64_t layer, int64_t expert; out: uint64_t; effects: pure/local computation.
- `basalt::core::homes_start` (`include/basalt/core/expert_source.hpp:449`) — Homes start in core; in: no args; out: uint64_t; effects: pure/local computation.
- `basalt::core::mapped` (`include/basalt/core/expert_source.hpp:528`) — Mapped in core; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::blobs` (`include/basalt/core/expert_source.hpp:529`) — Blobs in core; in: no args; out: int64_t; effects: pure/local computation.
- `basalt::core::reads` (`include/basalt/core/expert_source.hpp:532`) — Reads in core; in: no args; out: int64_t; effects: data copy/IO.
- `basalt::core::note` (`include/basalt/core/expert_source.hpp:540`) — What backing was obtained and why, for the startup print.; in: no args; out: const std::string&; effects: pure/local computation.
- `basalt::core::ram_warning` (`include/basalt/core/expert_source.hpp:542`) — set by open when the RAM available is less than the arena needs (a recommendation; it still loads); in: no args; out: const std::string&; effects: pure/local computation.
- `basalt::core::load_gib_per_second` (`include/basalt/core/expert_source.hpp:543`) — Load gib per second in core; in: no args; out: double; effects: pure/local computation.

## `include/basalt/core/expert_tier.hpp` (30 functions)

Verdict: reviewed line by line; 28 trivial/short functions are named individually below rather than grouped away. 
Issues: Many accessors assume valid layer/expert/slot and vector sizes (`expert_tier.hpp:456`).

- `basalt::core::has_per_expert` (`include/basalt/core/expert_tier.hpp:58`) — Has per expert in core; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::raise` (`include/basalt/core/expert_tier.hpp:146`) — Raise in core; in: no args; out: void; effects: concurrency.
- `basalt::core::partial_lend` (`include/basalt/core/expert_tier.hpp:226`) — Whether lend() can give up part of the base arena (ExpertTierSpec::lendsegment, copies, a segmented arena).; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::free_floor` (`include/basalt/core/expert_tier.hpp:241`) — Free floor in core; in: no args; out: uint64_t; effects: allocation/free.
- `basalt::core::frozen` (`include/basalt/core/expert_tier.hpp:243`) — diag-tier-frozen: the start's placement holds, so a cache that grows never takes the tier's slots.; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::refills_ram_in_lookup` (`include/basalt/core/expert_tier.hpp:245`) — A lookup can refill an occupied host slot in place; cached host pointers must be idle first.; in: no args; out: bool; effects: data copy/IO.
- `basalt::core::peer` (`include/basalt/core/expert_tier.hpp:318`) — The first second card (null without any): for "is there a second card" questions; per-layer work takes peerfor.; in: no args; out: core::PeerExperts*; effects: pure/local computation.
- `basalt::core::peer_for` (`include/basalt/core/expert_tier.hpp:320`) — The second card that holds layer's second-card homes (each card owns a block of layers), or null.; in: int layer; out: core::PeerExperts*; effects: pure/local computation.
- `basalt::core::peers` (`include/basalt/core/expert_tier.hpp:324`) — Every second card, in block order (for work each card does once, such as loading kernel modules).; in: no args; out: const std::vector<std::unique_ptr<core::PeerExperts>>&; effects: pure/local computation.
- `basalt::core::peer_share` (`include/basalt/core/expert_tier.hpp:326`) — The first second card's share of a prompt chunk's experts; null without a second card.; in: no args; out: prefill::PeerShare*; effects: pure/local computation.
- `basalt::core::share_for` (`include/basalt/core/expert_tier.hpp:328`) — The share of layer's prompt experts, opened on peerfor(layer)'s card; null without a second card.; in: int layer; out: prefill::PeerShare*; effects: pure/local computation.
- `basalt::core::pool` (`include/basalt/core/expert_tier.hpp:337`) — Pool in core; in: no args; out: kernels::cpu::ExpertPool*; effects: pure/local computation.
- `basalt::core::pool_shared` (`include/basalt/core/expert_tier.hpp:340`) — The pool itself, shared: a second tier opens with ExpertTierSpec::sharedpool set to this and joins it (the split's two cards run one CPU worker budget).; in: no args; out: const std::shared_ptr<kernels::cpu::ExpertPool>&; effects: pure/local computation.
- `basalt::core::fmt` (`include/basalt/core/expert_tier.hpp:341`) — Fmt in core; in: int layer; out: const kernels::cpu::NativeFmt&; effects: pure/local computation.
- `basalt::core::slots` (`include/basalt/core/expert_tier.hpp:344`) — The VRAM slots open now, every layer's.; in: no args; out: int64_t; effects: pure/local computation.
- `basalt::core::route_tail_skip` (`include/basalt/core/expert_tier.hpp:355`) — The lossy routing flags (ExpertTierSpec::route) this tier applies: 0 when off, or when every expert is held by a GPU (attach switches them off then, as nothing would be skipped and a bonus for every expert changes a biased choice).; in: no args; out: int; effects: pure/local computation.
- `basalt::core::route_prior` (`include/basalt/core/expert_tier.hpp:356`) — Route prior in core; in: no args; out: float; effects: pure/local computation.
- `basalt::core::route_lossy` (`include/basalt/core/expert_tier.hpp:357`) — Route lossy in core; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::route_counts` (`include/basalt/core/expert_tier.hpp:365`) — The tail skip's counters (basalt/kernels/routelossy.hpp), device; null without routelossy().; in: no args; out: unsigned long long*; effects: pure/local computation.
- `basalt::core::zero_row` (`include/basalt/core/expert_tier.hpp:367`) — nembd zeros on the main card: the output row of a dropped entry.; in: no args; out: const float*; effects: pure/local computation.
- `basalt::core::hits` (`include/basalt/core/expert_tier.hpp:371`) — The routed experts so far: hits of the main card's slots, those plus the CPU's, a bus copy's or the second card's.; in: no args; out: int64_t; effects: pure/local computation.
- `basalt::core::lookups` (`include/basalt/core/expert_tier.hpp:372`) — Lookups in core; in: no args; out: int64_t; effects: pure/local computation.
- `basalt::core::offloaded` (`include/basalt/core/expert_tier.hpp:373`) — Offloaded in core; in: no args; out: int64_t; effects: pure/local computation.
- `basalt::core::file_lookups` (`include/basalt/core/expert_tier.hpp:375`) — Of the CPU's, those read from the file.; in: no args; out: int64_t; effects: pure/local computation.
- `basalt::core::pinned` (`include/basalt/core/expert_tier.hpp:456`) — Pinned in core; in: int layer, int e; out: bool; effects: pure/local computation.
- `basalt::core::slot_total` (`include/basalt/core/expert_tier.hpp:476`) — Slot total in core; in: no args; out: uint64_t; effects: pure/local computation.
- `basalt::core::base_n` (`include/basalt/core/expert_tier.hpp:514`) — Base n in core; in: int layer; out: int64_t; effects: pure/local computation.
- `basalt::core::base_slots` (`include/basalt/core/expert_tier.hpp:515`) — Base slots in core; in: no args; out: int64_t; effects: pure/local computation.
- `basalt::core::live_n` (`include/basalt/core/expert_tier.hpp:525`) — Live n in core; in: int layer; out: int64_t; effects: pure/local computation.
- `ExpertTier::bus_by_rows` (`include/basalt/core/expert_tier.hpp:632`) — Bus by rows; in: const int* rows, const uint8_t* copyable, int n, double cpu_us, double bus_us, bool all_bus, int group_rows...; out: int ExpertTier::; effects: data copy/IO, mutates state.

## `include/basalt/core/file_reads.hpp` (3 functions)

Verdict: reviewed line by line; 3 trivial/short functions are named individually below rather than grouped away. 
Issues: Batch ownership is caller-serialized; started flag is not atomic (`file_reads.hpp:36`).

- `basalt::core::is_open` (`include/basalt/core/file_reads.hpp:35`) — Is open in core; in: no args; out: bool; effects: concurrency.
- `basalt::core::unbuffered` (`include/basalt/core/file_reads.hpp:38`) — Whether the reads go around the file cache: not on Windows, where the file is also mapped, so its reads are cached there too (the reads are asynchronous either way); a file that refused the direct open reads through fd.; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::busy` (`include/basalt/core/file_reads.hpp:42`) — Busy in core; in: no args; out: bool; effects: pure/local computation.

## `include/basalt/core/gpu_mem_info.hpp` (6 functions)

Verdict: reviewed line by line; 0 trivial/short functions are named individually below rather than grouped away. 
Issues: Free-memory readings race other allocations; failure handling varies by caller (`gpu_mem_info.hpp:1`).

- `basalt::core::current_device_integrated` (`include/basalt/core/gpu_mem_info.hpp:20`) — Whether the current device is an integrated GPU (cudaDevAttrIntegrated); false when the runtime cannot say.; in: no args; out: bool; effects: GPU runtime/state, failure path.
- `basalt::core::nvml_device_memory` (`include/basalt/core/gpu_mem_info.hpp:31`) — The current device's memory as NVML reports it; false where NVML gives it no size.; in: size_t& free_bytes, size_t& total_bytes; out: bool; effects: GPU runtime/state, allocation/free, data copy/IO, filesystem.
- `basalt::core::integrated_free_bytes` (`include/basalt/core/gpu_mem_info.hpp:59`) — An integrated GPU's free memory: the RAM this process can get (hostavailable, platform::availablememory), at most the total; the runtime's own reading where the host gives none (0).; in: size_t runtime_free, size_t total, uint64_t host_available; out: size_t; effects: pure/local computation.
- `basalt::core::gpu_mem_info` (`include/basalt/core/gpu_mem_info.hpp:74`) — cudaMemGetInfo, with an integrated GPU's free memory as the host's available memory (integratedfreebytes).; in: size_t* free_bytes, size_t* total_bytes; out: cudaError_t; effects: GPU runtime/state, allocation/free.
- `basalt::core::current_device_unified_memory` (`include/basalt/core/gpu_mem_info.hpp:110`) — Whether the current device shares the host's physical RAM pool (an integrated GPU without a dedicated carve-out reported by NVML, such as GB10 / DGX Spark).; in: no args; out: bool; effects: failure path.
- `basalt::core::uma_auto_pool_worker_cap` (`include/basalt/core/gpu_mem_info.hpp:118`) — Maximum auto-selected CPU pool workers on an AMD integrated APU (UMA), so CPU offload does not saturate shared DRAM bandwidth and starve the iGPU.; in: no args; out: int; effects: pure/local computation.

## `include/basalt/core/graph.hpp` (7 functions)

Verdict: reviewed line by line; 7 trivial/short functions are named individually below rather than grouped away. 
Issues: Shared done-event and no registry mutex (`graph.hpp:1`).

- `basalt::core::to_string` (`include/basalt/core/graph.hpp:43`) — To string in core; in: LayerType t; out: const char*; effects: pure/local computation.
- `basalt::core::nodes` (`include/basalt/core/graph.hpp:72`) — Nodes in core; in: no args; out: size_t; effects: pure/local computation.
- `basalt::core::valid` (`include/basalt/core/graph.hpp:73`) — Valid in core; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::status` (`include/basalt/core/graph.hpp:76`) — The CUDA status of the call begin/end last failed in (cudaSuccess when none did); a failed end has released its partial graph, so what it held is free again.; in: no args; out: cudaError_t; effects: filesystem.
- `basalt::core::GraphRegistry` (`include/basalt/core/graph.hpp:93`) — Graph registry in core; in: void* stream; out: public:; effects: pure/local computation.
- `basalt::core::size` (`include/basalt/core/graph.hpp:106`) — Size in core; in: no args; out: void/ctor; effects: pure/local computation.
- `basalt::core::captures` (`include/basalt/core/graph.hpp:108`) — How many times a BODY was actually captured.; in: no args; out: size_t; effects: pure/local computation.

## `include/basalt/core/head_draws.hpp` (3 functions)

Verdict: reviewed line by line; 2 trivial/short functions are named individually below rather than grouped away. 
Issues: Vocabulary/row validation is largely caller obligation (`head_draws.hpp:31`).

- `basalt::core::init` (`include/basalt/core/head_draws.hpp:36`) — Before the first request: the vocabulary, and how the buffers below are taken (each once, at its first use).; in: int n_vocab, Take take; out: void; effects: mutates state.
- `basalt::core::bias` (`include/basalt/core/head_draws.hpp:44`) — The device copy of the request's bias while one is set, else null: what a window's draw adds to its logits.; in: no args; out: const float*; effects: pure/local computation.
- `basalt::core::bias_on` (`include/basalt/core/head_draws.hpp:45`) — Bias on in core; in: no args; out: bool; effects: pure/local computation.

## `include/basalt/core/kv_floor.hpp` (11 functions)

Verdict: reviewed line by line; 4 trivial/short functions are named individually below rather than grouped away. 
Issues: Slots×context, first-conversation subtraction and page rounding can overflow/underflow (`kv_floor.hpp:38`).

- `basalt::core::parse_kv_floor` (`include/basalt/core/kv_floor.hpp:19`) — A --kv-pool value: "on" -> 0 (elastic, no floor), "full" -> kKvFloorFull, a token count (a plain integer or one with a k or M suffix, x1000 and x1000000) -> that count.; in: const std::string& v, int64_t& floor, std::string& err; out: bool; effects: failure path.
- `basalt::core::kv_floor_size` (`include/basalt/core/kv_floor.hpp:41`) — The bytes of KV a floor holds: bytes(p) is what one conversation of p positions maps (its fixed regions included).; in: int64_t floor, int slots, int64_t context, F bytes; out: template <class F> uint64_t; effects: pure/local computation.
- `basalt::core::kv_floor_text` (`include/basalt/core/kv_floor.hpp:50`) — The floor in words: "on", "full" or "300000 tokens".; in: int64_t floor; out: std::string; effects: pure/local computation.
- `basalt::core::bytes` (`include/basalt/core/kv_floor.hpp:62`) — Bytes in core; in: int64_t floor; out: uint64_t; effects: pure/local computation.
- `basalt::core::fit` (`include/basalt/core/kv_floor.hpp:70`) — The largest floor in tokens (at most every slot at the whole context) whose bytes fit in room: the count a refusal names.; in: uint64_t room; out: int64_t; effects: pure/local computation.
- `basalt::core::kv_pages` (`include/basalt/core/kv_floor.hpp:83`) — The device bytes a pooled range maps to hold bytes (its first bytes, of a range reserved past them): whole allocation granules of gran (ElasticArray::span with one granule a step); bytes itself for gran 0.; in: uint64_t bytes, uint64_t gran; out: uint64_t; effects: pure/local computation.
- `basalt::core::kv_floor_room` (`include/basalt/core/kv_floor.hpp:102`) — The room a floor may take on a card: the pool's budget, and the card's free memory less after, what the start still places on the card once the floor is held (the expert tier's least placement and what is staged before it), whichever is les; in: uint64_t budget, uint64_t free, uint64_t after; out: uint64_t; effects: allocation/free.
- `basalt::core::kv_floor_asked` (`include/basalt/core/kv_floor.hpp:107`) — The floor as a refusal names it: "full (16x1048576)" (slots x context) or the count of tokens.; in: int64_t floor, int slots, int64_t context; out: std::string; effects: pure/local computation.
- `basalt::core::card_prefix` (`include/basalt/core/kv_floor.hpp:113`) — card: before a refusal on one card of several; "" on one card (the server's line names the model).; in: const std::string& card; out: std::string; effects: pure/local computation.
- `basalt::core::kv_floor_refusal` (`include/basalt/core/kv_floor.hpp:124`) — "" when floor fits every card's room; else the refusal: the first card it does not fit, with the numbers, and the largest count of tokens that fits every card (the count a run with it starts with).; in: int64_t floor, const std::vector<KvFloorCard>& cards; out: std::string; effects: pure/local computation.
- `basalt::core::kv_pool_context_refusal` (`include/basalt/core/kv_floor.hpp:144`) — A KV pool's start on one card: its budget must hold one conversation of the whole context (plan.bytes(plan.context), what the first takes from the pool).; in: const std::string& label, const KvFloorPlan& plan, uint64_t budget; out: std::string; effects: pure/local computation.

## `include/basalt/core/kv_pool.hpp` (6 functions)

Verdict: reviewed line by line; 5 trivial/short functions are named individually below rather than grouped away. 
Issues: Over-give is clamped, masking accounting bugs (`kv_pool.hpp:1`).

- `basalt::core::set_budget` (`include/basalt/core/kv_pool.hpp:11`) — Set budget in core; in: uint64_t bytes; out: public: void; effects: mutates state.
- `basalt::core::budget` (`include/basalt/core/kv_pool.hpp:13`) — Budget in core; in: no args; out: uint64_t; effects: pure/local computation.
- `basalt::core::taken` (`include/basalt/core/kv_pool.hpp:14`) — Taken in core; in: no args; out: uint64_t; effects: pure/local computation.
- `basalt::core::free` (`include/basalt/core/kv_pool.hpp:15`) — Free in core; in: no args; out: uint64_t; effects: allocation/free.
- `basalt::core::take` (`include/basalt/core/kv_pool.hpp:17`) — Counts bytes as mapped; false, with nothing counted, when fewer than that are free.; in: uint64_t bytes; out: bool; effects: allocation/free, mutates state, failure path.
- `basalt::core::give` (`include/basalt/core/kv_pool.hpp:23`) — Counts bytes as given back (never more than are taken).; in: uint64_t bytes; out: void; effects: mutates state.

## `include/basalt/core/load_progress.hpp` (15 functions)

Verdict: reviewed line by line; 4 trivial/short functions are named individually below rather than grouped away. 
Issues: Placed/share arithmetic can overflow; null kind would dereference (`load_progress.hpp:71`).

- `basalt::core::announce_total` (`include/basalt/core/load_progress.hpp:46`) — Announce total in core; in: uint64_t bytes; out: public:  void; effects: allocation/free, concurrency, filesystem, logging/formatting.
- `basalt::core::shares` (`include/basalt/core/load_progress.hpp:67`) — Each part of the total, (target, bytes) in the order the pass places them: announced once per start, before the first byte; placed() names a part by its index here.; in: const std::vector<std::pair<std::string, uint64_t>>& parts; out: void; effects: concurrency, filesystem, mutates state.
- `basalt::core::placed` (`include/basalt/core/load_progress.hpp:79`) — Bytes landed in destination share (an index of shares(), -1: none announced), from any thread; outside a start (no total announced) they are not a start's.; in: uint64_t bytes, int share = -1; out: void; effects: concurrency, filesystem.
- `basalt::core::stages` (`include/basalt/core/load_progress.hpp:102`) — Where the pass will place, in order (cuda<N>..., then ram and the named parts): announced once, before the first into.; in: const std::vector<std::string>& targets; out: void; effects: concurrency, filesystem, logging/formatting.
- `basalt::core::into` (`include/basalt/core/load_progress.hpp:110`) — Where the pass places from now on (one of the stages), once per change; the bar keeps its one total.; in: const std::string& target; out: void; effects: concurrency, filesystem, logging/formatting.
- `basalt::core::planning` (`include/basalt/core/load_progress.hpp:118`) — The start begins planning: the first line, before the total.; in: no args; out: void; effects: filesystem, logging/formatting.
- `basalt::core::complete` (`include/basalt/core/load_progress.hpp:120`) — The load is over: the final line, done == total.; in: no args; out: void; effects: concurrency, filesystem.
- `basalt::core::kv` (`include/basalt/core/load_progress.hpp:135`) — Reports the session state backed on a device (not part of the weights) for a context of tokens.; in: const std::string& target, uint64_t bytes, int64_t tokens, const char* kind =; out: void; effects: concurrency, filesystem, logging/formatting.
- `basalt::core::cuda` (`include/basalt/core/load_progress.hpp:141`) — The target of a device ordinal: "cuda<N>".; in: int device; out: std::string; effects: filesystem.
- `basalt::core::weights_mu` (`include/basalt/core/load_progress.hpp:157`) — Weights mu in core; in: no args; out: std::mutex&; effects: concurrency, filesystem.
- `basalt::core::weights` (`include/basalt/core/load_progress.hpp:158`) — Weights in core; in: no args; out: W&; effects: filesystem.
- `basalt::core::due` (`include/basalt/core/load_progress.hpp:159`) — Due in core; in: uint64_t done, uint64_t last_done, uint64_t total, Clock::time_point last; out: bool; effects: filesystem, failure path.
- `basalt::core::miscount_locked` (`include/basalt/core/load_progress.hpp:165`) — Miscount locked in core; in: const char* how; out: void; effects: filesystem, logging/formatting.
- `basalt::core::print_share_locked` (`include/basalt/core/load_progress.hpp:173`) — Print share locked in core; in: const Share& s; out: void; effects: filesystem, logging/formatting.
- `basalt::core::print_weights_locked` (`include/basalt/core/load_progress.hpp:177`) — Print weights locked in core; in: no args; out: void; effects: filesystem, logging/formatting.

## `include/basalt/core/loader.hpp` (4 functions)

Verdict: reviewed line by line; 4 trivial/short functions are named individually below rather than grouped away. 
Issues: LoadPlan item/file indices and ranges are trusted (`loader.hpp:55`).

- `basalt::core::files` (`include/basalt/core/loader.hpp:94`) — Files in core; in: no args; out: const std::vector<File>&; effects: pure/local computation.
- `basalt::core::items` (`include/basalt/core/loader.hpp:95`) — Items in core; in: no args; out: const std::vector<LoadItem>&; effects: pure/local computation.
- `basalt::core::bool` (`include/basalt/core/loader.hpp:96`) — Bool in core; in: std::string&; out: const std::vector<std::function<; effects: pure/local computation.
- `basalt::core::empty` (`include/basalt/core/loader.hpp:97`) — Empty in core; in: no args; out: bool; effects: pure/local computation.

## `include/basalt/core/logit_bias.hpp` (1 functions)

Verdict: reviewed line by line; 0 trivial/short functions are named individually below rather than grouped away. 
Issues: Parser is comparatively strict; strtof accepts hex float spellings (`logit_bias.hpp:13`).

- `basalt::core::parse_logit_bias` (`include/basalt/core/logit_bias.hpp:15`) — Parse logit bias in core; in: const std::string& text, int vocab, std::vector<float>& out, std::string& err; out: bool; effects: mutates state, failure path.

## `include/basalt/core/mapped_table.hpp` (3 functions)

Verdict: reviewed line by line; 1 trivial/short functions are named individually below rather than grouped away. 
Issues: Mapping lifetime is caller-owned (`mapped_table.hpp:1`).

- `basalt::core::in_vram` (`include/basalt/core/mapped_table.hpp:21`) — In vram in core; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::alloc_mapped_or_vram` (`include/basalt/core/mapped_table.hpp:27`) — Allocates bytes for it (caller sets file, off, bytes) in mapped page-locked host memory (it.host), or falls back to allocvram(bytes) on the current device (it.dev, it.device) with a warning under logtag.; in: uint64_t bytes, LoadItem& it, const char* log_tag, const char* what, AllocVram&& alloc_vram, MappedTable& o...; out: template <class AllocVram, class TryPin>  bool; effects: GPU runtime/state, allocation/free, filesystem, logging/formatting.
- `basalt::core::alloc_mapped_or_vram` (`include/basalt/core/mapped_table.hpp:65`) — Alloc mapped or vram in core; in: uint64_t bytes, LoadItem& it, const char* log_tag, const char* what, AllocVram&& alloc_vram, MappedTable& o...; out: template <class AllocVram>  bool; effects: GPU runtime/state, allocation/free, filesystem.

## `include/basalt/core/memcpy_batch.hpp` (2 functions)

Verdict: reviewed line by line; 0 trivial/short functions are named individually below rather than grouped away. 
Issues: HIP fake CUDART_VERSION disables batch path and peer verification (`memcpy_batch.hpp:20`).

- `basalt::core::memcpy_batch_async` (`include/basalt/core/memcpy_batch.hpp:18`) — Queues dsts[i] <- srcs[i], lens[i] bytes each, on stream as one batched copy.; in: [[maybe_unused]] const std::vector<void*>& dsts, [[maybe_unused]] const std::vector<const void*>& srcs, [[m...; out: bool; effects: GPU runtime/state, data copy/IO, failure path.
- `basalt::core::peer_copy_verified` (`include/basalt/core/memcpy_batch.hpp:34`) — Check the actual peer-to-main transfer before trusting the driver's peer access report.; in: int peer, cudaStream_t stream; out: bool; effects: GPU runtime/state, data copy/IO, failure path.

## `include/basalt/core/model_file.hpp` (14 functions)

Verdict: reviewed line by line; 14 trivial/short functions are named individually below rather than grouped away. 
Issues: Duplicate/overlapping sections and weak JSON numeric validation (`model_file.hpp:1`).

- `basalt::core::FileRange` (`include/basalt/core/model_file.hpp:37`) — File range in core; in: std::string p, uint64_t off = 0, uint64_t n = 0; out: void/ctor; effects: pure/local computation.
- `basalt::core::empty` (`include/basalt/core/model_file.hpp:39`) — Empty in core; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::whole` (`include/basalt/core/model_file.hpp:45`) — Whether this is a whole file rather than a section.; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::is_object` (`include/basalt/core/model_file.hpp:68`) — Is object in core; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::is_array` (`include/basalt/core/model_file.hpp:69`) — Is array in core; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::is_string` (`include/basalt/core/model_file.hpp:70`) — Is string in core; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::is_number` (`include/basalt/core/model_file.hpp:71`) — Is number in core; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::u64` (`include/basalt/core/model_file.hpp:76`) — U64 in core; in: no args; out: uint64_t; effects: pure/local computation.
- `basalt::core::path` (`include/basalt/core/model_file.hpp:92`) — Path in core; in: no args; out: const std::string&; effects: pure/local computation.
- `basalt::core::file_bytes` (`include/basalt/core/model_file.hpp:93`) — File bytes in core; in: no args; out: uint64_t; effects: pure/local computation.
- `basalt::core::sections` (`include/basalt/core/model_file.hpp:94`) — Sections in core; in: no args; out: const std::vector<Section>&; effects: pure/local computation.
- `basalt::core::meta` (`include/basalt/core/model_file.hpp:102`) — Meta in core; in: no args; out: const Json&; effects: pure/local computation.
- `basalt::core::q` (`include/basalt/core/model_file.hpp:151`) — Q in core; in: no args; out: const int8_t*; effects: pure/local computation.
- `basalt::core::s` (`include/basalt/core/model_file.hpp:152`) — S in core; in: no args; out: con; effects: pure/local computation.

## `include/basalt/core/on_device.hpp` (1 functions)

Verdict: reviewed line by line; 0 trivial/short functions are named individually below rather than grouped away. 
Issues: Device switch failure is silent (`on_device.hpp:1`).

- `basalt::core::OnDevice` (`include/basalt/core/on_device.hpp:12`) — On device in core; in: int device; out: void/ctor; effects: GPU runtime/state.

## `include/basalt/core/peer_experts.hpp` (22 functions)

Verdict: reviewed line by line; 21 trivial/short functions are named individually below rather than grouped away. 
Issues: Residency accessors index without bounds checks (`peer_experts.hpp:67`).

- `basalt::core::admit` (`include/basalt/core/peer_experts.hpp:67`) — Admit in core; in: int64_t layer, int64_t expert, int32_t slot; out: void; effects: pure/local computation.
- `basalt::core::slot_ptr` (`include/basalt/core/peer_experts.hpp:68`) — Slot ptr in core; in: int32_t slot; out: uint8_t*; effects: pure/local computation.
- `basalt::core::scratch_free` (`include/basalt/core/peer_experts.hpp:95`) — Scratch slots still free for the armed share (all of them again once the next one is armed).; in: no args; out: int; effects: pure/local computation.
- `basalt::core::armed` (`include/basalt/core/peer_experts.hpp:99`) — Whether a share is armed and not raised yet.; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::valid` (`include/basalt/core/peer_experts.hpp:122`) — Valid in core; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::device` (`include/basalt/core/peer_experts.hpp:123`) — Device in core; in: no args; out: int; effects: pure/local computation.
- `basalt::core::has` (`include/basalt/core/peer_experts.hpp:126`) — Whether the peer holds (layer, expert) right now.; in: int64_t layer, int64_t expert; out: bool; effects: pure/local computation.
- `basalt::core::slot_ptr` (`include/basalt/core/peer_experts.hpp:129`) — The device address of (layer, expert)'s blob on the peer, or null when it is not resident.; in: int64_t layer, int64_t expert; out: const uint8_t*; effects: pure/local computation.
- `basalt::core::residency` (`include/basalt/core/peer_experts.hpp:134`) — DECMOE: the residency table ([nlayers nexpert] slot or -1) and a slot's device address.; in: no args; out: const std::vector<int32_t>&; effects: pure/local computation.
- `basalt::core::slot_address` (`include/basalt/core/peer_experts.hpp:135`) — Slot address in core; in: int32_t slot; out: const uint8_t*; effects: pure/local computation.
- `basalt::core::cache` (`include/basalt/core/peer_experts.hpp:137`) — The tier's slots: a prompt-time stage on this card reads its experts there and lends the last ones.; in: no args; out: const ExpertCache&; effects: pure/local computation.
- `basalt::core::asleep` (`include/basalt/core/peer_experts.hpp:155`) — Asleep in core; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::has_pending` (`include/basalt/core/peer_experts.hpp:176`) — Has pending in core; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::set_exclusive` (`include/basalt/core/peer_experts.hpp:183`) — peer-exclusive, once the RAM copy is built: the peer's experts have no RAM place.; in: FileExpertSource* fsrc; out: void; effects: mutates state.
- `basalt::core::exclusive` (`include/basalt/core/peer_experts.hpp:184`) — Exclusive in core; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::hold` (`include/basalt/core/peer_experts.hpp:187`) — Keeps (layer, expert) in its slot (adapt does not evict it) until reassign takes the slot: its bytes are being copied out.; in: int64_t layer, int64_t expert; out: void; effects: pure/local computation.
- `basalt::core::resident` (`include/basalt/core/peer_experts.hpp:199`) — Resident in core; in: no args; out: int64_t; effects: pure/local computation.
- `basalt::core::launched_direct` (`include/basalt/core/peer_experts.hpp:201`) — the last launch writes its rows into the host rows itself (the caller must not touch them); in: no args; out: bool; effects: pure/local computation.
- `basalt::core::gib` (`include/basalt/core/peer_experts.hpp:202`) — Gib in core; in: no args; out: double; effects: pure/local computation.
- `basalt::core::entries` (`include/basalt/core/peer_experts.hpp:203`) — Entries in core; in: no args; out: int64_t; effects: pure/local computation.
- `basalt::core::experts` (`include/basalt/core/peer_experts.hpp:204`) — Experts in core; in: no args; out: int64_t; effects: pure/local computation.
- `basalt::core::swaps` (`include/basalt/core/peer_experts.hpp:205`) — Swaps in core; in: no args; out: int64_t; effects: pure/local computation.

## `include/basalt/core/pinned.hpp` (3 functions)

Verdict: reviewed line by line; 3 trivial/short functions are named individually below rather than grouped away. 
Issues: Pinned allocation fallback must be reported by callers (`pinned.hpp:1`).

- `basalt::core::valid` (`include/basalt/core/pinned.hpp:52`) — Valid in core; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::data` (`include/basalt/core/pinned.hpp:53`) — Data in core; in: no args; out: uint8_t*; effects: pure/local computation.
- `basalt::core::gib_per_second` (`include/basalt/core/pinned.hpp:75`) — Gib per second in core; in: no args; out: double; effects: pure/local computation.

## `include/basalt/core/pooled_kv.hpp` (4 functions)

Verdict: reviewed line by line; 4 trivial/short functions are named individually below rather than grouped away. 
Issues: Cell/stride arithmetic and parallel-vector exception safety (`pooled_kv.hpp:1`).

- `basalt::core::stride` (`include/basalt/core/pooled_kv.hpp:42`) — The stride of the first addcells range (0: none).; in: no args; out: int64_t; effects: pure/local computation.
- `basalt::core::empty` (`include/basalt/core/pooled_kv.hpp:51`) — Empty in core; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::backed` (`include/basalt/core/pooled_kv.hpp:52`) — Backed in core; in: no args; out: int64_t; effects: pure/local computation.
- `basalt::core::set_unmapped` (`include/basalt/core/pooled_kv.hpp:63`) — Bytes the session takes from the pool's budget while it backs anything, beyond what it maps: device memory it allocates otherwise meanwhile (its own window graphs, given back with trim(0)).; in: uint64_t bytes; out: void; effects: mutates state.

## `include/basalt/core/progress.hpp` (15 functions)

Verdict: reviewed line by line; 10 trivial/short functions are named individually below rather than grouped away. 
Issues: Relaxed stage fields can be observed torn; stage string lifetime is caller-owned (`progress.hpp:75`).

- `basalt::core::progress_now_ms` (`include/basalt/core/progress.hpp:31`) — Progress now ms in core; in: no args; out: int64_t; effects: pure/local computation.
- `basalt::core::diag_pool_fn` (`include/basalt/core/progress.hpp:38`) — Diag pool fn in core; in: no args; out: std::atomic<DiagFn>&; effects: concurrency, filesystem.
- `basalt::core::diag_verify_fn` (`include/basalt/core/progress.hpp:39`) — Diag verify fn in core; in: no args; out: std::atomic<DiagFn>&; effects: concurrency, filesystem.
- `basalt::core::release_gpu_fn` (`include/basalt/core/progress.hpp:42`) — What a path that ends the engine runs first - it releases the GPU's spin waits on host flags (the verify window's), so no kernel stays resident while the process goes away (a resident kernel can leave the GPU unusable).; in: no args; out: std::atomic<DiagFn>&; effects: concurrency, filesystem.
- `basalt::core::release_gpu_waits` (`include/basalt/core/progress.hpp:43`) — Release gpu waits in core; in: std::FILE* f; out: void; effects: pure/local computation.
- `basalt::core::gpu_left_running` (`include/basalt/core/progress.hpp:48`) — Set when a release's GPU did not finish: the CUDA teardown of an ending engine would wait for that work forever, so an engine ending on an error leaves without it.; in: no args; out: std::atomic<bool>&; effects: concurrency, filesystem.
- `basalt::core::last_look_fn` (`include/basalt/core/progress.hpp:52`) — Last look fn in core; in: no args; out: std::atomic<LastLookFn>&; effects: concurrency, filesystem.
- `basalt::core::last_look_done` (`include/basalt/core/progress.hpp:53`) — Last look done in core; in: no args; out: std::atomic<bool>&; effects: concurrency, filesystem.
- `basalt::core::take_last_look` (`include/basalt/core/progress.hpp:56`) — Takes the once flag: the winner of the exchange dumps, every other caller (two exits racing, a nested exit) has already lost and returns at once - it never waits for the dump.; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::last_look` (`include/basalt/core/progress.hpp:57`) — Last look in core; in: const char* why; out: void; effects: pure/local computation.
- `basalt::core::progress` (`include/basalt/core/progress.hpp:76`) — Progress in core; in: no args; out: Progress&; effects: filesystem.
- `basalt::core::progress_at` (`include/basalt/core/progress.hpp:81`) — Progress at in core; in: const char* where, int64_t detail = -1, int64_t chunk = -1; out: void; effects: pure/local computation.
- `basalt::core::progress_beat` (`include/basalt/core/progress.hpp:89`) — Progress beat in core; in: no args; out: void; effects: pure/local computation.
- `basalt::core::progress_tick` (`include/basalt/core/progress.hpp:90`) — Progress tick in core; in: no args; out: void; effects: pure/local computation.
- `basalt::core::end_engine` (`include/basalt/core/progress.hpp:99`) — Ends the engine on purpose: the recorder gets its one last look first (bounded by the callee, never waited for by another exit), the GPU's spin waits are released next, so no kernel outlives the process, and the exit is a return, not a faul; in: int code; out: [[noreturn]]  void; effects: logging/formatting.

## `include/basalt/core/ram_load.hpp` (12 functions)

Verdict: reviewed line by line; 8 trivial/short functions are named individually below rather than grouped away. 
Issues: Pin/unpin failures and span accounting need propagation (`ram_load.hpp:1`).

- `basalt::core::data` (`include/basalt/core/ram_load.hpp:54`) — Data in core; in: no args; out: uint8_t*; effects: pure/local computation.
- `basalt::core::bytes` (`include/basalt/core/ram_load.hpp:55`) — Bytes in core; in: no args; out: uint64_t; effects: pure/local computation.
- `basalt::core::capacity` (`include/basalt/core/ram_load.hpp:56`) — Capacity in core; in: no args; out: uint64_t; effects: pure/local computation.
- `basalt::core::allocation_pinned` (`include/basalt/core/ram_load.hpp:57`) — Allocation pinned in core; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::pin_tracking_bytes` (`include/basalt/core/ram_load.hpp:88`) — Kernel memory the GPU driver keeps beside pinned bytes of page-locked host memory (its per-page tracking): a plan that pins counts it with them.; in: uint64_t pinned; out: uint64_t; effects: pure/local computation.
- `basalt::core::pin_mapping_bytes` (`include/basalt/core/ram_load.hpp:92`) — VRAM every card's context keeps for pinned bytes of registered host memory (its page tables: 8 bytes a 4 KiB page), whether the context was made before the registration or after it.; in: uint64_t pinned; out: uint64_t; effects: pure/local computation.
- `basalt::core::plan_reserve` (`include/basalt/core/ram_load.hpp:102`) — The reserve a RAM tier is sized against: the free RAM the user asked for (reserve, the guard's line) and the allowance for what the engine takes after the sizing.; in: uint64_t reserve; out: uint64_t; effects: pure/local computation.
- `basalt::core::ram_tier_room` (`include/basalt/core/ram_load.hpp:108`) — The bytes a RAM tier or copy of experts may take with avail bytes available: everything above reserve, less the driver's tracking of its pages when it is pinned.; in: uint64_t avail, uint64_t reserve, bool pinned; out: uint64_t; effects: pure/local computation.
- `basalt::core::ram_tier_pack_bytes` (`include/basalt/core/ram_load.hpp:119`) — The bytes of experts a tier or copy of experts may pack into roombytes when sparebytes of free places, none larger than maxspareblob, live beside them: budgetbytes when the room has that beside it, so a budget with room to spare keeps every; in: uint64_t budget_bytes, uint64_t room_bytes, uint64_t spare_bytes, uint64_t max_spare_blob; out: uint64_t; effects: pure/local computation.
- `basalt::core::file_cache_floor` (`include/basalt/core/ram_load.hpp:142`) — The file cache's floor while filebytes of wantbytes experts are read from the file: one prompt chunk's reads and the file-held share of two layers (the one computed and the one read ahead), at least kMinFileCacheBytes; 0 when nothing is rea; in: uint64_t file_bytes, uint64_t want_bytes, const FileCache& c; out: uint64_t; effects: pure/local computation.
- `basalt::core::file_cache_keep` (`include/basalt/core/ram_load.hpp:154`) — The RAM a tier sized by ramtierroom(avail, reserve, pinned) also leaves free, toward wantbytes of experts: 0 when they all fit, else the file cache's floor for the ones left in the file.; in: uint64_t avail, uint64_t reserve, bool pinned, uint64_t want_bytes, const FileCache& c; out: uint64_t; effects: pure/local computation.
- `basalt::core::pinned_cache_keep` (`include/basalt/core/ram_load.hpp:169`) — The part of a file-cache keep (filecachekeep) a pinned tier leaves free beside it: the page cache can also sit in the unpinnable RAM (available less pinnable, the CMA pageblocks), so only the rest comes out of the pinnable RAM.; in: uint64_t keep, uint64_t unpinnable; out: uint64_t; effects: pure/local computation.

## `include/basalt/core/ram_table.hpp` (3 functions)

Verdict: reviewed line by line; 3 trivial/short functions are named individually below rather than grouped away. 
Issues: Plan item borrows part string; table reads zero until plan runs (`ram_table.hpp:25`).

- `basalt::core::data` (`include/basalt/core/ram_table.hpp:34`) — Data in core; in: no args; out: const uint8_t*; effects: pure/local computation.
- `basalt::core::bytes` (`include/basalt/core/ram_table.hpp:35`) — Bytes in core; in: no args; out: uint64_t; effects: pure/local computation.
- `basalt::core::held` (`include/basalt/core/ram_table.hpp:37`) — Whether every page of the table is held in physical memory.; in: no args; out: bool; effects: pure/local computation.

## `include/basalt/core/route_report.hpp` (1 functions)

Verdict: reviewed line by line; 0 trivial/short functions are named individually below rather than grouped away. 
Issues: Counters are trusted; percentages can exceed 100 if counters diverge (`route_report.hpp:10`).

- `basalt::core::route_report` (`include/basalt/core/route_report.hpp:13`) — c: [0] entries the tail skip saw, [1] of them no GPU held, [2] dropped; [3] entries a counting biased router picked, [4] picked only because of the bias, [5] held by no GPU.; in: const unsigned long long c[6], int tail_skip, float prior; out: std::vector<std::string>; effects: logging/formatting, mutates state.

## `include/basalt/core/shipped_profiles.hpp` (1 functions)

Verdict: reviewed line by line; 0 trivial/short functions are named individually below rather than grouped away. 
Issues: Profile name is joined without traversal validation (`shipped_profiles.hpp:16`).

- `basalt::core::missing_shipped_profile` (`include/basalt/core/shipped_profiles.hpp:17`) — The error for the first of names (file names under profiledir) that is missing or empty; empty when all are there.; in: const std::string& profile_dir, const std::vector<std::string>& names; out: std::string; effects: data copy/IO.

## `include/basalt/core/spin_wait.hpp` (2 functions)

Verdict: reviewed line by line; 1 trivial/short functions are named individually below rather than grouped away. 
Issues: No timeout; caller must guarantee progress (`spin_wait.hpp:18`).

- `basalt::core::operator` (`include/basalt/core/spin_wait.hpp:22`) — One check: a pause, or a yield once the wait has run past kYieldAfter.; in: no args; out: void; effects: mutates state.
- `basalt::core::yielding` (`include/basalt/core/spin_wait.hpp:32`) — Yielding in core; in: no args; out: bool; effects: pure/local computation.

## `include/basalt/core/staged_copy.hpp` (1 functions)

Verdict: reviewed line by line; 1 trivial/short functions are named individually below rather than grouped away. 
Issues: Use before init can spin or sync default stream (`staged_copy.hpp:1`).

- `basalt::core::ready` (`include/basalt/core/staged_copy.hpp:26`) — Ready in core; in: no args; out: bool; effects: data copy/IO.

## `include/basalt/core/start_refusal.hpp` (3 functions)

Verdict: reviewed line by line; 1 trivial/short functions are named individually below rather than grouped away. 
Issues: Refusal flag is process-global and never cleared (`start_refusal.hpp:15`).

- `basalt::core::settings_refused` (`include/basalt/core/start_refusal.hpp:17`) — Whether this process refused its settings (set once, never cleared: the start ends after a refusal).; in: no args; out: std::atomic<bool>&; effects: concurrency, filesystem.
- `basalt::core::refuse_settings` (`include/basalt/core/start_refusal.hpp:23`) — why as given; a non-empty one marks the start as refused for its settings.; in: std::string why; out: std::string; effects: pure/local computation.
- `basalt::core::start_exit_code` (`include/basalt/core/start_refusal.hpp:29`) — The process's exit code for a run that returned code: a failure after a settings refusal is kExitSettingsRefused.; in: int code; out: int; effects: pure/local computation.

## `include/basalt/core/tier_policy.hpp` (32 functions)

Verdict: reviewed line by line; 11 trivial/short functions are named individually below rather than grouped away. 
Issues: Negative/overflow inputs are mostly trusted (`tier_policy.hpp:18`).

- `basalt::core::policy::count_use` (`include/basalt/core/tier_policy.hpp:20`) — One more CPU use of an expert: true, and the count starts over, when it reaches threshold (1: every use admits).; in: uint16_t& uses, int threshold = kPromoteUses; out: bool; effects: failure path.
- `basalt::core::policy::crosses` (`include/basalt/core/tier_policy.hpp:27`) — Whether the tokens from token to token + n cross a multiple of period (0: never).; in: uint64_t token, uint64_t n, uint64_t period; out: bool; effects: pure/local computation.
- `basalt::core::policy::use_half_life` (`include/basalt/core/tier_policy.hpp:32`) — Whether the tokens from token to token + n cross a kUseHalfLife boundary.; in: uint64_t token, uint64_t n; out: bool; effects: pure/local computation.
- `basalt::core::policy::count_look` (`include/basalt/core/tier_policy.hpp:39`) — One more lookup of an expert, for a tier that picks its main card victims by use; the count stops at kLookCap.; in: uint16_t& looks; out: void; effects: pure/local computation.
- `basalt::core::policy::yields_before` (`include/basalt/core/tier_policy.hpp:45`) — With victims picked by use: whether a slot whose expert has looksa lookups and was last used at stampa gives way before one with looksb and stampb.; in: uint16_t looks_a, uint64_t stamp_a, uint16_t looks_b, uint64_t stamp_b; out: bool; effects: pure/local computation.
- `basalt::core::policy::repeat_miss` (`include/basalt/core/tier_policy.hpp:50`) — last is the token + 1 of the previous miss of an expert (0 = never); true when it falls within window tokens.; in: uint64_t last, uint64_t token, int window; out: bool; effects: pure/local computation.
- `basalt::core::policy::plan_homes` (`include/basalt/core/tier_policy.hpp:70`) — mainslots: what the main card can hold through a prompt at the full context; peerslots: the room on the second card (0 without one); ramslots: the room in RAM above the floor right now; ramcap: the places per layer the machine has for the t; in: int n_expert, int main_slots, int peer_slots, int ram_slots, int ram_cap; out: Homes; effects: pure/local computation.
- `basalt::core::policy::split_ram_share` (`include/basalt/core/tier_policy.hpp:86`) — Host RAM room a tier covering nlayers of the model's totallayers MoE layers counts toward planhomes's ramcap (the whole machine's expert RAM room shared proportionally by layer count).; in: uint64_t whole_room, int n_layers, int total_layers; out: uint64_t; effects: pure/local computation.
- `basalt::core::policy::unified_ram_available` (`include/basalt/core/tier_policy.hpp:94`) — Free host RAM left for the RAM expert tier on a unified-memory GPU (where GPU VRAM and host RAM share one physical pool), after subtracting the main card's planned expert homes and their full-context prompt reserve.; in: uint64_t host_avail, int main_homes, uint64_t one_each_gpu, uint64_t gpu_reserve; out: uint64_t; effects: pure/local computation.
- `basalt::core::policy::unified_file_cache_slots` (`include/basalt/core/tier_policy.hpp:103`) — Target pinned RAM LRU slots per layer to carve from mainhomes on a unified-memory GPU when experts spill to the file (mainhomes + peerslots < nexpert).; in: int n_expert, int main_homes, int peer_slots, int top_k; out: int; effects: pure/local computation.
- `basalt::core::policy::unified_carve_homes` (`include/basalt/core/tier_policy.hpp:119`) — Main-card home slots to yield on a unified-memory GPU so wantram pinned RAM slots (plus one swap spare and the 1/37th pinned-page tracking overhead of ramtierroom) fit above tierreserve in hostavail.; in: uint64_t host_avail, int main_homes, uint64_t one_each_gpu, uint64_t one_each_ram, uint64_t gpu_reserve, ui...; out: int; effects: pure/local computation.
- `basalt::core::policy::place_of_rank` (`include/basalt/core/tier_policy.hpp:136`) — Place of rank in policy; in: const Homes& h, int copies, int r; out: Place; effects: pure/local computation.
- `basalt::core::policy::split_layers` (`include/basalt/core/tier_policy.hpp:149`) — Split layers in policy; in: int n_layers, int n_cards; out: PeerBlocks; effects: mutates state.
- `basalt::core::policy::owner_of` (`include/basalt/core/tier_policy.hpp:159`) — Owner of in policy; in: const PeerBlocks& b, int layer; out: int; effects: failure path.
- `basalt::core::policy::uniform_peer_slots` (`include/basalt/core/tier_policy.hpp:167`) — The second-card homes every layer gets: the fewest any card holds for its own block.; in: const std::vector<uint64_t>& room, const std::vector<uint64_t>& block_bytes, uint64_t reserve, int n_expert; out: int; effects: pure/local computation.
- `basalt::core::policy::split_by_bytes` (`include/basalt/core/tier_policy.hpp:181`) — Blocks sized to each card's room: the contiguous split, in card order and with every card holding at least one layer, that gives every layer the most second-card homes homes such that each card's block fits: homes (one slot in every layer o; in: const std::vector<uint64_t>& layer_bytes, const std::vector<uint64_t>& room, uint64_t reserve, int n_expert...; out: PeerBlocks; effects: mutates state, failure path.
- `basalt::core::policy::local_slot` (`include/basalt/core/tier_policy.hpp:230`) — A second-card slot in its own card's numbering: the card's first layer starts at 0.; in: const PeerBlocks& b, int homes_peer, int layer, int n; out: int32_t; effects: pure/local computation.
- `basalt::core::policy::layer_slots` (`include/basalt/core/tier_policy.hpp:238`) — Slots per layer in proportion to weights (one per layer), perlayer a layer on average: the same total as every layer holding perlayer, each layer within [lo, hi].; in: int64_t per_layer, const std::vector<float>& weights, int64_t lo, int64_t hi; out: std::vector<int64_t>; effects: pure/local computation.
- `basalt::core::policy::bus_count` (`include/basalt/core/tier_policy.hpp:273`) — Misses of a layer go half to the CPU (rounded up) and the rest to the bus; the file-backed ones can only go to the CPU.; in: int pinned, int file; out: int; effects: pure/local computation.
- `basalt::core::policy::adaptive_peer_bus_count` (`include/basalt/core/tier_policy.hpp:287`) — Splits bus PCIe-fetched misses between the main card's link (link0) and the peer card's link (link1), weighted by their measured PCIe link rates.; in: int bus, double link0 = 1.0, double link1 = 1.0; out: int; effects: pure/local computation.
- `basalt::core::policy::peer_bus_count` (`include/basalt/core/tier_policy.hpp:298`) — Of the bus's misses (buscount), how many a second card fetches over its own link and computes, the main card's link taking the rest.; in: int pinned, int file; out: int; effects: pure/local computation.
- `basalt::core::policy::bus_regime` (`include/basalt/core/tier_policy.hpp:312`) — The regime a window of ntokens decodes in: 0 the short windows, 1 the longer ones; their bus fetches and CPU experts overlap differently, so each keeps its own share.; in: int n_tokens; out: int; effects: pure/local computation.
- `basalt::core::policy::adaptive_bus_count` (`include/basalt/core/tier_policy.hpp:318`) — Like buscount, at share instead of the even split: of pinned + file misses, share of them (rounded down) would go to the bus, keeping at least 1 probe fetch whenever pinned > 0 and m >= 2 so small-K single-token windows (e.g.; in: int pinned, int file, float share; out: int; effects: pure/local computation.
- `basalt::core::policy::update_bus_share` (`include/basalt/core/tier_policy.hpp:330`) — One fetch observation (the CPU share joined, the bus not awaited): the share shrinks when the bus was still busy, grows when it was idle, and always stays in [kBusShareMin, kBusShareMax].; in: float share, bool bus_busy; out: float; effects: pure/local computation.
- `basalt::core::policy::peer_groups` (`include/basalt/core/tier_policy.hpp:337`) — The second card's share is queued before its plan, so its grouped kernels run this many groups side by side and stride over the rest: about the experts a window of ntok rows sends it.; in: int n_tok; out: int64_t; effects: pure/local computation.
- `basalt::core::policy::pieces` (`include/basalt/core/tier_policy.hpp:340`) — Copies of at most kPieceBytes needed for bytes.; in: uint64_t bytes; out: int; effects: pure/local computation.
- `basalt::core::policy::slots_beside` (`include/basalt/core/tier_policy.hpp:343`) — Slots per layer that fit in freebytes with keep left free; at most most.; in: uint64_t free_bytes, uint64_t keep, uint64_t one_each, int64_t most; out: int64_t; effects: allocation/free.
- `basalt::core::policy::grow_slots` (`include/basalt/core/tier_policy.hpp:351`) — Extra slots per layer beside perlayer open ones: what freebytes holds above the tier's own room (room) and the reserve (floor), within the expert count and the slot cap (cap < 0: none).; in: uint64_t free_bytes, uint64_t room, uint64_t floor, uint64_t one_each, int64_t per_layer, int n_expert, int...; out: int64_t; effects: allocation/free.
- `basalt::core::policy::holds_exact` (`include/basalt/core/tier_policy.hpp:358`) — Whether a tier of base + ext slots per layer honours an exact count of asked per layer (asked <= 0: auto, anything goes).; in: int64_t asked, int64_t base, int64_t ext; out: bool; effects: pure/local computation.
- `basalt::core::policy::reclaim_slots` (`include/basalt/core/tier_policy.hpp:362`) — Slots per layer a lent arena opens again with: all lent when they fit above the reserve, else what fits above the tier's own room and the reserve.; in: uint64_t free_bytes, uint64_t room, uint64_t floor, uint64_t one_each, int64_t lent; out: int64_t; effects: allocation/free.
- `basalt::core::policy::pick_victim` (`include/basalt/core/tier_policy.hpp:369`) — The pinned expert of a layer to give up: the least recently used one not in busy[0..nbusy); ties to the lowest id.; in: const int32_t* idx, const uint64_t* stamp, int n_expert, const int* busy, int n_busy; out: int; effects: pure/local computation.
- `basalt::core::policy::kv_floor_credit` (`include/basalt/core/tier_policy.hpp:381`) — Kv floor credit in policy; in: uint64_t floor_bytes, uint64_t one_conv, uint64_t caches, uint64_t beside, uint64_t modules; out: uint64_t; effects: pure/local computation.

## `include/basalt/core/trace.hpp` (8 functions)

Verdict: reviewed line by line; 1 trivial/short functions are named individually below rather than grouped away. 
Issues: Ring enable/disable timing and invalid site handling (`trace.hpp:82`).

- `basalt::core::trace::ns_of` (`include/basalt/core/trace.hpp:28`) — steadyclock ns since its epoch, the form the ring events carry their times in; in: Clock::time_point tp; out: uint64_t; effects: pure/local computation.
- `basalt::core::trace::site_name` (`include/basalt/core/trace.hpp:38`) — Site name in trace; in: Site s; out: const char*; effects: pure/local computation.
- `basalt::core::trace::site_strings` (`include/basalt/core/trace.hpp:55`) — Site strings in trace; in: no args; out: nvtxStringHandle_t*; effects: filesystem.
- `basalt::core::trace::domain` (`include/basalt/core/trace.hpp:60`) — Domain in trace; in: no args; out: nvtxDomainHandle_t; effects: filesystem.
- `basalt::core::trace::attrs` (`include/basalt/core/trace.hpp:70`) — Attrs in trace; in: Site s, int64_t payload; out: nvtxEventAttributes_t; effects: data copy/IO.
- `basalt::core::trace::Scope` (`include/basalt/core/trace.hpp:85`) — Scope in trace; in: Site s, double* out_ms = nullptr, int64_t payload = 0, int32_t slot = -1; out: public:; effects: pure/local computation.
- `basalt::core::trace::Range` (`include/basalt/core/trace.hpp:118`) — Range in trace; in: Site s; out: public:; effects: pure/local computation.
- `basalt::core::trace::mark` (`include/basalt/core/trace.hpp:136`) — Mark in trace; in: Site s, int64_t payload = 0, int32_t slot = -1; out: void; effects: pure/local computation.

## `include/basalt/core/trace_ring.hpp` (13 functions)

Verdict: reviewed line by line; 5 trivial/short functions are named individually below rather than grouped away. 
Issues: Replacing rings while producers run is unsafe despite enable comment (`trace_ring.hpp:91`).

- `basalt::core::trace::Ring` (`include/basalt/core/trace_ring.hpp:38`) — Ring in trace; in: size_t entries; out: public:; effects: mutates state.
- `basalt::core::trace::push` (`include/basalt/core/trace_ring.hpp:48`) — producer only; false (and ++dropped) when full; in: const Event& e; out: bool; effects: data copy/IO, failure path.
- `basalt::core::trace::drain` (`include/basalt/core/trace_ring.hpp:57`) — consumer only; copies up to max oldest-first, frees them; in: Event* out, size_t max; out: size_t; effects: allocation/free, data copy/IO.
- `basalt::core::trace::dropped` (`include/basalt/core/trace_ring.hpp:66`) — Dropped in trace; in: no args; out: uint64_t; effects: pure/local computation.
- `basalt::core::trace::capacity` (`include/basalt/core/trace_ring.hpp:67`) — Capacity in trace; in: no args; out: size_t; effects: pure/local computation.
- `basalt::core::trace::rings` (`include/basalt/core/trace_ring.hpp:89`) — the table, never destroyed, for the reason given at Recorder::get(): an exit with the recorder on must not free it under the thread that may still be draining it or under a producer that may still push.; in: no args; out: std::array<std::unique_ptr<Ring>, kLanes>&; effects: allocation/free, filesystem.
- `basalt::core::trace::lane_ring` (`include/basalt/core/trace_ring.hpp:95`) — the lane's ring, or nullptr (no such lane, or the rings are not enabled); in: int lane; out: Ring*; effects: pure/local computation.
- `basalt::core::trace::enable_rings` (`include/basalt/core/trace_ring.hpp:101`) — allocates every lane's ring, then sets ringon with release; once, at any time (the recorder may enable the rings while the producers already run); in: size_t entries = kRingEntries; out: void; effects: pure/local computation.
- `basalt::core::trace::disable_rings` (`include/basalt/core/trace_ring.hpp:107`) — clears ringon and frees the rings; only after every producer AND the consumer are joined (see ringon); in: no args; out: void; effects: pure/local computation.
- `basalt::core::trace::bind_lane` (`include/basalt/core/trace_ring.hpp:113`) — binds the calling thread to a lane; out of [0, kLanes) it unbinds (kUnbound); in: int lane; out: void; effects: concurrency.
- `basalt::core::trace::now_ns` (`include/basalt/core/trace_ring.hpp:118`) — steadyclock ns since its epoch (CLOCKMONOTONIC, the clock nsys uses); in: no args; out: uint64_t; effects: pure/local computation.
- `basalt::core::trace::unbound_dropped` (`include/basalt/core/trace_ring.hpp:124`) — events dropped because their thread bound no lane (or bound one out of range); in: no args; out: uint64_t; effects: pure/local computation.
- `basalt::core::trace::push_event` (`include/basalt/core/trace_ring.hpp:128`) — builds the event with lane = threadlane and pushes it to that lane's ring; a no-op with ringon false; an unbound thread's event is dropped and counted in unbounddropped(); in: uint8_t kind, uint64_t t0_ns, uint64_t t1_ns, uint8_t site, int64_t payload, int32_t slot = -1; out: void; effects: concurrency.

## `include/basalt/core/weights.hpp` (4 functions)

Verdict: reviewed line by line; 4 trivial/short functions are named individually below rather than grouped away. 
Issues: WeightRef pointers are borrowed; resident flag must be honoured (`weights.hpp:43`).

- `basalt::core::wants_q8k` (`include/basalt/core/weights.hpp:85`) — Wants q8k in core; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::quantized` (`include/basalt/core/weights.hpp:87`) — Quantized in core; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::all` (`include/basalt/core/weights.hpp:165`) — All in core; in: no args; out: const std::map<std::string, WeightRef>&; effects: pure/local computation.
- `basalt::core::report` (`include/basalt/core/weights.hpp:166`) — Report in core; in: no args; out: const LoadReport&; effects: pure/local computation.

## `include/basalt/core/window_clock.hpp` (6 functions)

Verdict: reviewed line by line; 2 trivial/short functions are named individually below rather than grouped away. 
Issues: Totals can overflow over long runs; owner thread discipline is contractual (`window_clock.hpp:45`).

- `basalt::core::window_clock::Owner` (`include/basalt/core/window_clock.hpp:50`) — Owner in window_clock; in: no args; out: public:; effects: pure/local computation.
- `basalt::core::window_clock::add` (`include/basalt/core/window_clock.hpp:63`) — an open Owner adds to its thread's own part, no Owner adds to the process-wide side totals whichever thread runs it (the owner thread's own work outside its Owner scope is side work too): gpuwait on the side stays gpuwait, offloaded work an; in: Part p, int64_t ns; out: void; effects: pure/local computation.
- `basalt::core::window_clock::Timer` (`include/basalt/core/window_clock.hpp:81`) — Timer in window_clock; in: Part p; out: public:; effects: pure/local computation.
- `basalt::core::window_clock::site_of` (`include/basalt/core/window_clock.hpp:93`) — Site of in window_clock; in: Part p; out: private:  trace::Site; effects: filesystem.
- `basalt::core::window_clock::read` (`include/basalt/core/window_clock.hpp:112`) — the calling thread's own part totals plus the process-wide side totals; the parts are only meaningful on the thread that owns a window; in: no args; out: Totals; effects: data copy/IO.
- `basalt::core::window_clock::fill` (`include/basalt/core/window_clock.hpp:119`) — this thread's part totals and the process-wide side totals in milliseconds; hostms is left alone (nothing times it yet).; in: basalt::core::WindowParts& p; out: void; effects: pure/local computation.

## `include/basalt/core/window_sync.hpp` (3 functions)

Verdict: reviewed line by line; 0 trivial/short functions are named individually below rather than grouped away. 
Issues: Sync wrappers return status; callers must not ignore it (`window_sync.hpp:16`).

- `basalt::core::window_sync::host_sync` (`include/basalt/core/window_sync.hpp:16`) — a stream synchronize, timed as gpuwait; in: cudaStream_t s; out: cudaError_t; effects: GPU runtime/state.
- `basalt::core::window_sync::host_sync` (`include/basalt/core/window_sync.hpp:22`) — an event synchronize, timed as gpuwait; in: cudaEvent_t e; out: cudaError_t; effects: GPU runtime/state.
- `basalt::core::window_sync::timed_graph_launch` (`include/basalt/core/window_sync.hpp:39`) — a graph replay, timed as launch; in: cudaGraphExec_t g, cudaStream_t s; out: cudaError_t; effects: GPU runtime/state.

## `include/basalt/gpu/hip_mma.cuh` (44 functions)

Verdict: reviewed line by line; 4 trivial/short functions are named individually below rather than grouped away. 
Issues: gfx1200/gfx1201 WMMA paths exist; mbarrier expected=0 divides by zero (`hip_mma.cuh:1130`).

- `basalt::gpu::e2m1_nibble_to_f16_bits` (`include/basalt/gpu/hip_mma.cuh:17`) — E2m1 nibble to f16 bits in gpu; in: uint32_t nib; out: uint16_t; effects: filesystem.
- `basalt::gpu::e2m1_nibble_to_bf16_bits` (`include/basalt/gpu/hip_mma.cuh:22`) — E2m1 nibble to bf16 bits in gpu; in: uint32_t nib; out: uint16_t; effects: filesystem.
- `basalt::gpu::e2m1x2_byte_to_f16x2` (`include/basalt/gpu/hip_mma.cuh:27`) — E2m1x2 byte to f16x2 in gpu; in: uint32_t byte; out: uint32_t; effects: pure/local computation.
- `basalt::gpu::e2m1x2_byte_to_bf16x2` (`include/basalt/gpu/hip_mma.cuh:33`) — E2m1x2 byte to bf16x2 in gpu; in: uint32_t byte; out: uint32_t; effects: pure/local computation.
- `basalt::gpu::f16x2_to_bf16x2_bits` (`include/basalt/gpu/hip_mma.cuh:38`) — F16x2 to bf16x2 bits in gpu; in: uint32_t f; out: uint32_t; effects: pure/local computation.
- `basalt::gpu::e4m3x2_to_f16x2_bits` (`include/basalt/gpu/hip_mma.cuh:45`) — E4m3x2 to f16x2 bits in gpu; in: uint32_t x; out: uint32_t; effects: filesystem.
- `basalt::gpu::e4m3x2_to_bf16x2_bits` (`include/basalt/gpu/hip_mma.cuh:62`) — E4m3x2 to bf16x2 bits in gpu; in: uint32_t x; out: uint32_t; effects: pure/local computation.
- `basalt::gpu::bf16x2_mul_bits` (`include/basalt/gpu/hip_mma.cuh:66`) — Bf16x2 mul bits in gpu; in: uint32_t a, uint32_t b; out: uint32_t; effects: pure/local computation.
- `basalt::gpu::f32x2_to_bf16x2_bits` (`include/basalt/gpu/hip_mma.cuh:73`) — F32x2 to bf16x2 bits in gpu; in: float hi, float lo; out: uint32_t; effects: pure/local computation.
- `basalt::gpu::cp_sync_16` (`include/basalt/gpu/hip_mma.cuh:80`) — Cp sync 16 in gpu; in: void* dst, const void* src; out: void; effects: pure/local computation.
- `basalt::gpu::cp_sync_8` (`include/basalt/gpu/hip_mma.cuh:84`) — Cp sync 8 in gpu; in: void* dst, const void* src; out: void; effects: pure/local computation.
- `basalt::gpu::cp_sync_4` (`include/basalt/gpu/hip_mma.cuh:88`) — Cp sync 4 in gpu; in: void* dst, const void* src; out: void; effects: pure/local computation.
- `basalt::gpu::cp_sync_masked_16` (`include/basalt/gpu/hip_mma.cuh:92`) — Cp sync masked 16 in gpu; in: void* dst, const void* src, int bytes; out: void; effects: pure/local computation.
- `basalt::gpu::cp_sync_masked_8` (`include/basalt/gpu/hip_mma.cuh:105`) — Cp sync masked 8 in gpu; in: void* dst, const void* src, int bytes; out: void; effects: pure/local computation.
- `basalt::gpu::shfl_ptr_w32` (`include/basalt/gpu/hip_mma.cuh:120`) — Shfl ptr w32 in gpu; in: const void* p, int src_lane; out: const void*; effects: filesystem.
- `basalt::gpu::ldmatrix_x2` (`include/basalt/gpu/hip_mma.cuh:127`) — Ldmatrix x2 in gpu; in: uint32_t& r0, uint32_t& r1, const void* p; out: void; effects: filesystem.
- `basalt::gpu::ldmatrix_x4` (`include/basalt/gpu/hip_mma.cuh:135`) — Ldmatrix x4 in gpu; in: uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p; out: void; effects: filesystem.
- `basalt::gpu::ldmatrix_x2_trans` (`include/basalt/gpu/hip_mma.cuh:145`) — Ldmatrix x2 trans in gpu; in: uint32_t& r0, uint32_t& r1, const void* p; out: void; effects: filesystem.
- `basalt::gpu::ldmatrix_x4_trans` (`include/basalt/gpu/hip_mma.cuh:157`) — Ldmatrix x4 trans in gpu; in: uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p; out: void; effects: filesystem.
- `basalt::gpu::wmma_unpack_f32_m16n8_gfx11` (`include/basalt/gpu/hip_mma.cuh:193`) — Wmma unpack f32 m16n8 gfx11 in gpu; in: const wmma_v8f32& acc, float& d0, float& d1, float& d2, float& d3; out: void; effects: filesystem.
- `basalt::gpu::wmma_unpack_f32_m16n16_gfx11` (`include/basalt/gpu/hip_mma.cuh:216`) — Wmma unpack f32 m16n16 gfx11 in gpu; in: const wmma_v8f32& acc, float& d0_0, float& d1_0, float& d2_0, float& d3_0, float& d0_1, float& d1_1, float&...; out: void; effects: filesystem.
- `basalt::gpu::wmma_pack_a_m16k16_f16_gfx11` (`include/basalt/gpu/hip_mma.cuh:250`) — Wmma pack a m16k16 f16 gfx11 in gpu; in: uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3; out: wmma_v16f16; effects: filesystem.
- `basalt::gpu::wmma_unpack_i32_m16n8_gfx11` (`include/basalt/gpu/hip_mma.cuh:272`) — Wmma unpack i32 m16n8 gfx11 in gpu; in: const wmma_v8i32& acc, int& d0, int& d1, int& d2, int& d3; out: void; effects: filesystem.
- `basalt::gpu::wmma_unpack_f32_m16n8` (`include/basalt/gpu/hip_mma.cuh:304`) — Wmma unpack f32 m16n8 in gpu; in: const wmma_v8f32& acc, float& d0, float& d1, float& d2, float& d3; out: void; effects: filesystem.
- `basalt::gpu::wmma_unpack_f32_m16n16` (`include/basalt/gpu/hip_mma.cuh:324`) — Wmma unpack f32 m16n16 in gpu; in: const wmma_v8f32& acc, float& d0_0, float& d1_0, float& d2_0, float& d3_0, float& d0_1, float& d1_1, float&...; out: void; effects: filesystem.
- `basalt::gpu::wmma_pack_a_m16k16_f16` (`include/basalt/gpu/hip_mma.cuh:355`) — Wmma pack a m16k16 f16 in gpu; in: uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3; out: wmma_v8f16; effects: filesystem.
- `basalt::gpu::wmma_unpack_i32_m16n8` (`include/basalt/gpu/hip_mma.cuh:377`) — Wmma unpack i32 m16n8 in gpu; in: const wmma_v8i32& acc, int& d0, int& d1, int& d2, int& d3; out: void; effects: filesystem.
- `basalt::gpu::mma_m16n8k16_f32_f16` (`include/basalt/gpu/hip_mma.cuh:400`) — Mma m16n8k16 f32 f16 in gpu; in: float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0...; out: void; effects: filesystem.
- `basalt::gpu::mma_m16n16k16_f32_f16` (`include/basalt/gpu/hip_mma.cuh:561`) — Mma m16n16k16 f32 f16 in gpu; in: float& d0_0, float& d1_0, float& d2_0, float& d3_0, float& d0_1, float& d1_1, float& d2_1, float& d3_1, uin...; out: void; effects: filesystem.
- `basalt::gpu::mma_m16n8k16_f16_f16` (`include/basalt/gpu/hip_mma.cuh:627`) — Mma m16n8k16 f16 f16 in gpu; in: uint32_t& d0, uint32_t& d1, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1; out: void; effects: pure/local computation.
- `basalt::gpu::mma_m16n8k16_f32_bf16` (`include/basalt/gpu/hip_mma.cuh:640`) — Mma m16n8k16 f32 bf16 in gpu; in: float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0...; out: void; effects: filesystem.
- `basalt::gpu::mma_m16n8k8_f32_tf32` (`include/basalt/gpu/hip_mma.cuh:731`) — Mma m16n8k8 f32 tf32 in gpu; in: float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0...; out: void; effects: filesystem.
- `basalt::gpu::mma_m16n8k32_s32_s8_s8` (`include/basalt/gpu/hip_mma.cuh:763`) — Mma m16n8k32 s32 s8 s8 in gpu; in: int& d0, int& d1, int& d2, int& d3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32...; out: void; effects: filesystem.
- `basalt::gpu::mma_m16n8k32_s32_s8` (`include/basalt/gpu/hip_mma.cuh:841`) — Mma m16n8k32 s32 s8 in gpu; in: int& d0, int& d1, int& d2, int& d3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32...; out: void; effects: pure/local computation.
- `basalt::gpu::mma_m16n8k16_s32_s8` (`include/basalt/gpu/hip_mma.cuh:848`) — Mma m16n8k16 s32 s8 in gpu; in: int& d0, int& d1, int& d2, int& d3, uint32_t a0, uint32_t a1, uint32_t b0; out: void; effects: pure/local computation.
- `basalt::gpu::e4m3_byte_to_f32` (`include/basalt/gpu/hip_mma.cuh:854`) — E4m3 byte to f32 in gpu; in: uint32_t b; out: float; effects: filesystem.
- `basalt::gpu::dot4_e4m3` (`include/basalt/gpu/hip_mma.cuh:868`) — Dot4 e4m3 in gpu; in: uint32_t a, uint32_t b, float acc; out: float; effects: pure/local computation.
- `basalt::gpu::mma_m16n8k32_f32_e4m3` (`include/basalt/gpu/hip_mma.cuh:876`) — Mma m16n8k32 f32 e4m3 in gpu; in: float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0...; out: void; effects: filesystem.
- `basalt::gpu::mma_m16n8k32_s32_u8_s8` (`include/basalt/gpu/hip_mma.cuh:934`) — Mma m16n8k32 s32 u8 s8 in gpu; in: int& d0, int& d1, int& d2, int& d3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32...; out: void; effects: filesystem.
- `basalt::gpu::mma_m16n8k16_s32_s8_s8` (`include/basalt/gpu/hip_mma.cuh:1048`) — Mma m16n8k16 s32 s8 s8 in gpu; in: int& d0, int& d1, int& d2, int& d3, uint32_t a0, uint32_t a1, uint32_t b0; out: void; effects: filesystem.
- `basalt::gpu::movmatrix_m8n8_trans_b16` (`include/basalt/gpu/hip_mma.cuh:1104`) — Movmatrix m8n8 trans b16 in gpu; in: uint32_t pair; out: uint32_t; effects: pure/local computation.
- `basalt::gpu::mbar_init` (`include/basalt/gpu/hip_mma.cuh:1119`) — Mbar init in gpu; in: uint64_t* b, uint32_t expected; out: void; effects: pure/local computation.
- `basalt::gpu::mbar_arrive` (`include/basalt/gpu/hip_mma.cuh:1125`) — Mbar arrive in gpu; in: uint64_t* b; out: void; effects: pure/local computation.
- `basalt::gpu::mbar_wait` (`include/basalt/gpu/hip_mma.cuh:1130`) — Mbar wait in gpu; in: uint64_t* b, uint32_t phase; out: void; effects: pure/local computation.

## `include/basalt/gpu/hip_shim/cublas_v2.h` (9 functions)

Verdict: reviewed line by line; 6 trivial/short functions are named individually below rather than grouped away. 
Issues: Math-mode setter is a success stub (`cublas_v2.h:18`).

- `cublasSetMathMode` (`include/basalt/gpu/hip_shim/cublas_v2.h:18`) — Cublas set math mode; in: cublasHandle_t, int; out: cublasStatus_t; effects: pure/local computation.
- `cublasSetPointerMode` (`include/basalt/gpu/hip_shim/cublas_v2.h:19`) — Cublas set pointer mode; in: cublasHandle_t h, cublasPointerMode_t m; out: cublasStatus_t; effects: pure/local computation.
- `cublasCreate` (`include/basalt/gpu/hip_shim/cublas_v2.h:23`) — Cublas create; in: cublasHandle_t* h; out: cublasStatus_t; effects: pure/local computation.
- `cublasDestroy` (`include/basalt/gpu/hip_shim/cublas_v2.h:24`) — Cublas destroy; in: cublasHandle_t h; out: cublasStatus_t; effects: pure/local computation.
- `cublasSetStream` (`include/basalt/gpu/hip_shim/cublas_v2.h:25`) — Cublas set stream; in: cublasHandle_t h, cudaStream_t s; out: cublasStatus_t; effects: GPU runtime/state.
- `cublasSetWorkspace` (`include/basalt/gpu/hip_shim/cublas_v2.h:26`) — Cublas set workspace; in: cublasHandle_t h, void* ws, size_t bytes; out: cublasStatus_t; effects: pure/local computation.
- `cublasSgemm` (`include/basalt/gpu/hip_shim/cublas_v2.h:29`) — Cublas sgemm; in: cublasHandle_t h, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const float* alp...; out: cublasStatus_t; effects: pure/local computation.
- `cublasGemmEx` (`include/basalt/gpu/hip_shim/cublas_v2.h:34`) — Cublas gemm ex; in: no args; out: cublasStatus_t; effects: pure/local computation.
- `cublasGemmStridedBatchedEx` (`include/basalt/gpu/hip_shim/cublas_v2.h:44`) — Cublas gemm strided batched ex; in: no args; out: cublasStatus_t; effects: pure/local computation.

## `include/basalt/gpu/hip_shim/cuda_bf16.h` (1 functions)

Verdict: reviewed line by line; 1 trivial/short functions are named individually below rather than grouped away. 
Issues: No specific defect found; conversion semantics should be device-tested (`cuda_bf16.h:1`).

- `__float2bfloat16_rn` (`include/basalt/gpu/hip_shim/cuda_bf16.h:5`) — Float2bfloat16 rn; in: float x; out: __hip_bfloat16; effects: pure/local computation.

## `include/basalt/gpu/hip_shim/cuda_fp16.h` (2 functions)

Verdict: reviewed line by line; 0 trivial/short functions are named individually below rather than grouped away. 
Issues: No specific defect found; conversion semantics should be device-tested (`cuda_fp16.h:1`).

- `__half_as_ushort` (`include/basalt/gpu/hip_shim/cuda_fp16.h:6`) — Half as ushort; in: __half h; out: unsigned short; effects: data copy/IO.
- `__ushort_as_half` (`include/basalt/gpu/hip_shim/cuda_fp16.h:11`) — Ushort as half; in: unsigned short u; out: __half; effects: data copy/IO, filesystem.

## `include/basalt/gpu/hip_shim/cuda_fp8.h` (5 functions)

Verdict: reviewed line by line; 0 trivial/short functions are named individually below rather than grouped away. 
Issues: No specific defect found; NaN/saturation semantics should be device-tested (`cuda_fp8.h:1`).

- `__nv_cvt_double_to_fp8` (`include/basalt/gpu/hip_shim/cuda_fp8.h:28`) — Nv cvt double to fp8; in: double x, __hip_saturation_t sat, __hip_fp8_interpretation_t interp; out: __nv_fp8_storage_t; effects: pure/local computation.
- `__nv_cvt_float_to_fp8` (`include/basalt/gpu/hip_shim/cuda_fp8.h:33`) — Nv cvt float to fp8; in: float x, __hip_saturation_t sat, __hip_fp8_interpretation_t interp; out: __nv_fp8_storage_t; effects: pure/local computation.
- `__nv_cvt_float2_to_fp8x2` (`include/basalt/gpu/hip_shim/cuda_fp8.h:37`) — Nv cvt float2 to fp8x2; in: float2 x, __hip_saturation_t sat, __hip_fp8_interpretation_t interp; out: __nv_fp8x2_storage_t; effects: pure/local computation.
- `__nv_cvt_fp8_to_halfraw` (`include/basalt/gpu/hip_shim/cuda_fp8.h:41`) — Nv cvt fp8 to halfraw; in: __nv_fp8_storage_t x, __hip_fp8_interpretation_t interp; out: __half_raw; effects: pure/local computation.
- `__nv_cvt_fp8x2_to_halfraw2` (`include/basalt/gpu/hip_shim/cuda_fp8.h:45`) — Nv cvt fp8x2 to halfraw2; in: __nv_fp8x2_storage_t x, __hip_fp8_interpretation_t interp; out: __half2_raw; effects: pure/local computation.

## `include/basalt/gpu/host_alias.hpp` (9 functions)

Verdict: reviewed line by line; 1 trivial/short functions are named individually below rather than grouped away. 
Issues: Re-registration leaks reservations and corrupts accounting; copy synchronizes (`host_alias.hpp:1`).

- `basalt::gpu::get` (`include/basalt/gpu/host_alias.hpp:38`) — Get in gpu; in: no args; out: HostAlias&; effects: allocation/free, concurrency, filesystem.
- `basalt::gpu::added` (`include/basalt/gpu/host_alias.hpp:43`) — Added in gpu; in: void* host, size_t bytes; out: void; effects: concurrency.
- `basalt::gpu::removed` (`include/basalt/gpu/host_alias.hpp:54`) — Removed in gpu; in: void* host; out: void; effects: concurrency, filesystem, mutates state.
- `basalt::gpu::shares` (`include/basalt/gpu/host_alias.hpp:64`) — Shares in gpu; in: const void* p, size_t n; out: bool; effects: concurrency, failure path.
- `basalt::gpu::reroute` (`include/basalt/gpu/host_alias.hpp:73`) — Reroute in gpu; in: const void* p, size_t n; out: bool; effects: concurrency, failure path.
- `basalt::gpu::copy` (`include/basalt/gpu/host_alias.hpp:83`) — Copy in gpu; in: void* dst, const void* src, size_t n, hipMemcpyKind kind, hipStream_t st; out: hipError_t; effects: GPU runtime/state, data copy/IO.
- `basalt::gpu::stats` (`include/basalt/gpu/host_alias.hpp:98`) — Stats in gpu; in: no args; out: Stats; effects: concurrency, filesystem.
- `basalt::gpu::on` (`include/basalt/gpu/host_alias.hpp:112`) — On in gpu; in: no args; out: bool; effects: pure/local computation.
- `basalt::gpu::reserve` (`include/basalt/gpu/host_alias.hpp:127`) — Reserve in gpu; in: uint64_t lo, uint64_t hi, Range& r; out: void; effects: mutates state.

## `include/basalt/gpu/runtime.hpp` (121 functions)

Verdict: reviewed line by line; 70 trivial/short functions are named individually below rather than grouped away. 
Issues: Several CUDA semantics are approximated or dropped on HIP; see findings (`runtime.hpp:55`).

- `cudaGetErrorString` (`include/basalt/gpu/runtime.hpp:168`) — Cuda get error string; in: cudaError_t e; out: const char*; effects: pure/local computation.
- `cudaGetErrorName` (`include/basalt/gpu/runtime.hpp:169`) — Cuda get error name; in: cudaError_t e; out: const char*; effects: pure/local computation.
- `cudaGetLastError` (`include/basalt/gpu/runtime.hpp:170`) — Cuda get last error; in: no args; out: cudaError_t; effects: pure/local computation.
- `cudaPeekAtLastError` (`include/basalt/gpu/runtime.hpp:171`) — Cuda peek at last error; in: no args; out: cudaError_t; effects: pure/local computation.
- `cudaGetDeviceCount` (`include/basalt/gpu/runtime.hpp:174`) — Cuda get device count; in: int* count; out: cudaError_t; effects: GPU runtime/state.
- `cudaGetDevice` (`include/basalt/gpu/runtime.hpp:175`) — Cuda get device; in: int* device; out: cudaError_t; effects: GPU runtime/state.
- `cudaSetDevice` (`include/basalt/gpu/runtime.hpp:176`) — Cuda set device; in: int device; out: cudaError_t; effects: GPU runtime/state.
- `cudaDeviceSynchronize` (`include/basalt/gpu/runtime.hpp:177`) — Cuda device synchronize; in: no args; out: cudaError_t; effects: GPU runtime/state.
- `cudaDeviceReset` (`include/basalt/gpu/runtime.hpp:178`) — Cuda device reset; in: no args; out: cudaError_t; effects: GPU runtime/state.
- `cudaDriverGetVersion` (`include/basalt/gpu/runtime.hpp:179`) — Cuda driver get version; in: int* v; out: cudaError_t; effects: pure/local computation.
- `cudaRuntimeGetVersion` (`include/basalt/gpu/runtime.hpp:180`) — Cuda runtime get version; in: int* v; out: cudaError_t; effects: pure/local computation.
- `cudaGetDeviceProperties` (`include/basalt/gpu/runtime.hpp:182`) — Cuda get device properties; in: cudaDeviceProp* prop, int device; out: cudaError_t; effects: GPU runtime/state.
- `cudaDeviceGetAttribute` (`include/basalt/gpu/runtime.hpp:185`) — Cuda device get attribute; in: int* value, cudaDeviceAttr attr, int device; out: cudaError_t; effects: GPU runtime/state.
- `cudaDeviceGetPCIBusId` (`include/basalt/gpu/runtime.hpp:188`) — Cuda device get pcibus id; in: char* pciBusId, int len, int device; out: cudaError_t; effects: GPU runtime/state.
- `cudaDeviceCanAccessPeer` (`include/basalt/gpu/runtime.hpp:191`) — Cuda device can access peer; in: int* canAccessPeer, int device, int peerDevice; out: cudaError_t; effects: GPU runtime/state.
- `cudaDeviceEnablePeerAccess` (`include/basalt/gpu/runtime.hpp:194`) — Cuda device enable peer access; in: int peerDevice, unsigned int flags; out: cudaError_t; effects: GPU runtime/state.
- `cudaDeviceDisablePeerAccess` (`include/basalt/gpu/runtime.hpp:197`) — Cuda device disable peer access; in: int peerDevice; out: cudaError_t; effects: GPU runtime/state.
- `cudaDeviceGetStreamPriorityRange` (`include/basalt/gpu/runtime.hpp:200`) — Cuda device get stream priority range; in: int* leastPriority, int* greatestPriority; out: cudaError_t; effects: GPU runtime/state.
- `cudaInitDevice` (`include/basalt/gpu/runtime.hpp:203`) — Cuda init device; in: int device, unsigned int = 0, unsigned int = 0; out: cudaError_t; effects: GPU runtime/state.
- `cudaMemGetInfo` (`include/basalt/gpu/runtime.hpp:212`) — Cuda mem get info; in: size_t* free_bytes, size_t* total_bytes; out: cudaError_t; effects: allocation/free.
- `cudaMalloc` (`include/basalt/gpu/runtime.hpp:215`) — Cuda malloc; in: void** devPtr, size_t size; out: cudaError_t; effects: GPU runtime/state.
- `cudaMalloc` (`include/basalt/gpu/runtime.hpp:218`) — Cuda malloc; in: T** devPtr, size_t size; out: template <typename T>  cudaError_t; effects: GPU runtime/state.
- `cudaFree` (`include/basalt/gpu/runtime.hpp:222`) — Cuda free; in: void* devPtr; out: cudaError_t; effects: GPU runtime/state.
- `cudaHostAlloc` (`include/basalt/gpu/runtime.hpp:225`) — Cuda host alloc; in: void** pHost, size_t size, unsigned int flags; out: cudaError_t; effects: GPU runtime/state.
- `cudaHostAlloc` (`include/basalt/gpu/runtime.hpp:228`) — Cuda host alloc; in: T** pHost, size_t size, unsigned int flags; out: template <typename T>  cudaError_t; effects: GPU runtime/state.
- `cudaMallocHost` (`include/basalt/gpu/runtime.hpp:232`) — Cuda malloc host; in: void** ptr, size_t size; out: cudaError_t; effects: GPU runtime/state.
- `cudaMallocHost` (`include/basalt/gpu/runtime.hpp:235`) — Cuda malloc host; in: T** ptr, size_t size; out: template <typename T>  cudaError_t; effects: GPU runtime/state.
- `cudaFreeHost` (`include/basalt/gpu/runtime.hpp:239`) — Cuda free host; in: void* ptr; out: cudaError_t; effects: GPU runtime/state.
- `cudaHostRegister` (`include/basalt/gpu/runtime.hpp:242`) — Cuda host register; in: void* ptr, size_t size, unsigned int flags; out: cudaError_t; effects: pure/local computation.
- `cudaHostUnregister` (`include/basalt/gpu/runtime.hpp:249`) — Cuda host unregister; in: void* ptr; out: cudaError_t; effects: filesystem.
- `cudaHostGetDevicePointer` (`include/basalt/gpu/runtime.hpp:256`) — Cuda host get device pointer; in: void** pDevice, void* pHost, unsigned int flags; out: cudaError_t; effects: pure/local computation.
- `cudaHostGetDevicePointer` (`include/basalt/gpu/runtime.hpp:259`) — Cuda host get device pointer; in: T** pDevice, void* pHost, unsigned int flags; out: template <typename T>  cudaError_t; effects: pure/local computation.
- `cudaPointerGetAttributes` (`include/basalt/gpu/runtime.hpp:263`) — Cuda pointer get attributes; in: cudaPointerAttributes* attributes, const void* ptr; out: cudaError_t; effects: pure/local computation.
- `host_alias_reroute` (`include/basalt/gpu/runtime.hpp:270`) — Host alias reroute; in: const void* dst, const void* src, size_t count, cudaMemcpyKind kind; out: bool; effects: GPU runtime/state.
- `cudaMemcpy` (`include/basalt/gpu/runtime.hpp:275`) — Cuda memcpy; in: void* dst, const void* src, size_t count, cudaMemcpyKind kind; out: cudaError_t; effects: GPU runtime/state, data copy/IO.
- `cudaMemcpyAsync` (`include/basalt/gpu/runtime.hpp:283`) — Cuda memcpy async; in: void* dst, const void* src, size_t count, cudaMemcpyKind kind, cudaStream_t stream = nullptr; out: cudaError_t; effects: GPU runtime/state, data copy/IO.
- `cudaMemcpy2D` (`include/basalt/gpu/runtime.hpp:292`) — Cuda memcpy2 d; in: void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, cudaMemcpyKind kind; out: cudaError_t; effects: GPU runtime/state.
- `cudaMemcpy2DAsync` (`include/basalt/gpu/runtime.hpp:296`) — Cuda memcpy2 dasync; in: void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, cudaMemcpyKind kind,...; out: cudaError_t; effects: GPU runtime/state.
- `cudaMemcpyPeerAsync` (`include/basalt/gpu/runtime.hpp:301`) — Cuda memcpy peer async; in: void* dst, int dstDevice, const void* src, int srcDevice, size_t count, cudaStream_t stream = nullptr; out: cudaError_t; effects: GPU runtime/state.
- `cudaMemset` (`include/basalt/gpu/runtime.hpp:305`) — Cuda memset; in: void* devPtr, int value, size_t count; out: cudaError_t; effects: GPU runtime/state.
- `cudaMemsetAsync` (`include/basalt/gpu/runtime.hpp:308`) — Cuda memset async; in: void* devPtr, int value, size_t count, cudaStream_t stream = nullptr; out: cudaError_t; effects: GPU runtime/state.
- `cudaStreamCreate` (`include/basalt/gpu/runtime.hpp:313`) — Cuda stream create; in: cudaStream_t* pStream; out: cudaError_t; effects: GPU runtime/state.
- `cudaStreamCreateWithFlags` (`include/basalt/gpu/runtime.hpp:316`) — Cuda stream create with flags; in: cudaStream_t* pStream, unsigned int flags; out: cudaError_t; effects: GPU runtime/state.
- `cudaStreamCreateWithPriority` (`include/basalt/gpu/runtime.hpp:319`) — Cuda stream create with priority; in: cudaStream_t* pStream, unsigned int flags, int priority; out: cudaError_t; effects: GPU runtime/state.
- `cudaStreamDestroy` (`include/basalt/gpu/runtime.hpp:326`) — Cuda stream destroy; in: cudaStream_t stream; out: cudaError_t; effects: GPU runtime/state.
- `cudaStreamSynchronize` (`include/basalt/gpu/runtime.hpp:329`) — Cuda stream synchronize; in: cudaStream_t stream; out: cudaError_t; effects: GPU runtime/state.
- `cudaStreamQuery` (`include/basalt/gpu/runtime.hpp:332`) — Cuda stream query; in: cudaStream_t stream; out: cudaError_t; effects: GPU runtime/state.
- `cudaStreamWaitEvent` (`include/basalt/gpu/runtime.hpp:335`) — Cuda stream wait event; in: cudaStream_t stream, cudaEvent_t event, unsigned int flags = 0; out: cudaError_t; effects: GPU runtime/state.
- `cudaEventCreate` (`include/basalt/gpu/runtime.hpp:340`) — Cuda event create; in: cudaEvent_t* event; out: cudaError_t; effects: GPU runtime/state.
- `cudaEventCreateWithFlags` (`include/basalt/gpu/runtime.hpp:343`) — Cuda event create with flags; in: cudaEvent_t* event, unsigned int flags; out: cudaError_t; effects: GPU runtime/state.
- `cudaEventDestroy` (`include/basalt/gpu/runtime.hpp:346`) — Cuda event destroy; in: cudaEvent_t event; out: cudaError_t; effects: GPU runtime/state.
- `cudaEventRecord` (`include/basalt/gpu/runtime.hpp:349`) — Cuda event record; in: cudaEvent_t event, cudaStream_t stream = nullptr; out: cudaError_t; effects: GPU runtime/state.
- `cudaEventRecordWithFlags` (`include/basalt/gpu/runtime.hpp:352`) — Cuda event record with flags; in: cudaEvent_t event, cudaStream_t stream = nullptr, unsigned int flags = 0; out: cudaError_t; effects: GPU runtime/state.
- `cudaEventSynchronize` (`include/basalt/gpu/runtime.hpp:355`) — Cuda event synchronize; in: cudaEvent_t event; out: cudaError_t; effects: GPU runtime/state.
- `cudaEventQuery` (`include/basalt/gpu/runtime.hpp:358`) — Cuda event query; in: cudaEvent_t event; out: cudaError_t; effects: GPU runtime/state.
- `cudaEventElapsedTime` (`include/basalt/gpu/runtime.hpp:361`) — Cuda event elapsed time; in: float* ms, cudaEvent_t start, cudaEvent_t end; out: cudaError_t; effects: GPU runtime/state.
- `cudaStreamBeginCapture` (`include/basalt/gpu/runtime.hpp:366`) — Cuda stream begin capture; in: cudaStream_t stream, cudaStreamCaptureMode mode; out: cudaError_t; effects: GPU runtime/state.
- `cudaStreamEndCapture` (`include/basalt/gpu/runtime.hpp:369`) — Cuda stream end capture; in: cudaStream_t stream, cudaGraph_t* pGraph; out: cudaError_t; effects: GPU runtime/state.
- `cudaStreamIsCapturing` (`include/basalt/gpu/runtime.hpp:372`) — Cuda stream is capturing; in: cudaStream_t stream, cudaStreamCaptureStatus* pCaptureStatus; out: cudaError_t; effects: GPU runtime/state.
- `cudaGraphGetNodes` (`include/basalt/gpu/runtime.hpp:375`) — Cuda graph get nodes; in: cudaGraph_t graph, cudaGraphNode_t* nodes, size_t* numNodes; out: cudaError_t; effects: GPU runtime/state.
- `cudaGraphInstantiate` (`include/basalt/gpu/runtime.hpp:378`) — Cuda graph instantiate; in: cudaGraphExec_t* pGraphExec, cudaGraph_t graph, cudaGraphNode_t* pErrorNode, char* pLogBuffer, size_t buffe...; out: cudaError_t; effects: GPU runtime/state.
- `cudaGraphInstantiate` (`include/basalt/gpu/runtime.hpp:382`) — Cuda graph instantiate; in: cudaGraphExec_t* pGraphExec, cudaGraph_t graph, unsigned long long flags = 0; out: cudaError_t; effects: GPU runtime/state.
- `cudaGraphLaunch` (`include/basalt/gpu/runtime.hpp:386`) — Cuda graph launch; in: cudaGraphExec_t graphExec, cudaStream_t stream; out: cudaError_t; effects: GPU runtime/state.
- `cudaGraphExecDestroy` (`include/basalt/gpu/runtime.hpp:389`) — Cuda graph exec destroy; in: cudaGraphExec_t graphExec; out: cudaError_t; effects: GPU runtime/state.
- `cudaGraphDestroy` (`include/basalt/gpu/runtime.hpp:392`) — Cuda graph destroy; in: cudaGraph_t graph; out: cudaError_t; effects: GPU runtime/state.
- `cudaFuncGetAttributes` (`include/basalt/gpu/runtime.hpp:397`) — Cuda func get attributes; in: cudaFuncAttributes* attr, const void* func; out: cudaError_t; effects: pure/local computation.
- `cudaFuncGetAttributes` (`include/basalt/gpu/runtime.hpp:400`) — Cuda func get attributes; in: cudaFuncAttributes* attr, T* func; out: template <typename T>  cudaError_t; effects: pure/local computation.
- `cudaFuncSetAttribute` (`include/basalt/gpu/runtime.hpp:404`) — Cuda func set attribute; in: const void* func, cudaFuncAttribute attr, int value; out: cudaError_t; effects: pure/local computation.
- `cudaFuncSetAttribute` (`include/basalt/gpu/runtime.hpp:407`) — Cuda func set attribute; in: T* func, cudaFuncAttribute attr, int value; out: template <typename T>  cudaError_t; effects: pure/local computation.
- `cudaOccupancyMaxActiveBlocksPerMultiprocessor` (`include/basalt/gpu/runtime.hpp:411`) — Cuda occupancy max active blocks per multiprocessor; in: int* numBlocks, T* func, int blockSize, size_t dynamicSMemSize; out: template <typename T>  cudaError_t; effects: pure/local computation.
- `cudaLaunchHostFunc` (`include/basalt/gpu/runtime.hpp:418`) — Cuda launch host func; in: cudaStream_t stream, cudaHostFn_t fn, void* userData; out: cudaError_t; effects: GPU runtime/state.
- `__nv_cvt_float_to_fp8` (`include/basalt/gpu/runtime.hpp:436`) — Nv cvt float to fp8; in: float x, __hip_saturation_t sat, __hip_fp8_interpretation_t interp; out: __nv_fp8_storage_t; effects: pure/local computation.
- `__nv_cvt_float2_to_fp8x2` (`include/basalt/gpu/runtime.hpp:440`) — Nv cvt float2 to fp8x2; in: float2 x, __hip_saturation_t sat, __hip_fp8_interpretation_t interp; out: __nv_fp8x2_storage_t; effects: pure/local computation.
- `__nv_cvt_fp8_to_halfraw` (`include/basalt/gpu/runtime.hpp:444`) — Nv cvt fp8 to halfraw; in: __nv_fp8_storage_t x, __hip_fp8_interpretation_t interp; out: __half_raw; effects: pure/local computation.
- `__nv_cvt_fp8x2_to_halfraw2` (`include/basalt/gpu/runtime.hpp:448`) — Nv cvt fp8x2 to halfraw2; in: __nv_fp8x2_storage_t x, __hip_fp8_interpretation_t interp; out: __half2_raw; effects: pure/local computation.
- `__ldcs` (`include/basalt/gpu/runtime.hpp:454`) — Ldcs; in: const T* ptr; out: template <typename T>   T; effects: pure/local computation.
- `__ldcg` (`include/basalt/gpu/runtime.hpp:458`) — Ldcg; in: const T* ptr; out: template <typename T>   T; effects: pure/local computation.
- `__vsubss4` (`include/basalt/gpu/runtime.hpp:463`) — Vsubss4; in: int a, int b; out: int; effects: filesystem.
- `__float2bfloat16_rn` (`include/basalt/gpu/runtime.hpp:477`) — Float2bfloat16 rn; in: float a; out: __nv_bfloat16; effects: pure/local computation.
- `__floats2bfloat162_rn` (`include/basalt/gpu/runtime.hpp:481`) — Floats2bfloat162 rn; in: float a, float b; out: __nv_bfloat162; effects: pure/local computation.
- `__trap` (`include/basalt/gpu/runtime.hpp:485`) — Trap; in: no args; out: void; effects: pure/local computation.
- `__vcmpne4` (`include/basalt/gpu/runtime.hpp:489`) — Vcmpne4; in: unsigned int a, unsigned int b; out: unsigned int; effects: pure/local computation.
- `__vsub4` (`include/basalt/gpu/runtime.hpp:498`) — Vsub4; in: unsigned int a, unsigned int b; out: unsigned int; effects: pure/local computation.
- `basalt_hip_warp::shfl_sync` (`include/basalt/gpu/runtime.hpp:511`) — Shfl sync; in: uint64_t mask, T var, int srcLane, int width = 32; out: template <typename T>   T; effects: pure/local computation.
- `basalt_hip_warp::shfl_down_sync` (`include/basalt/gpu/runtime.hpp:515`) — Shfl down sync; in: uint64_t mask, T var, unsigned int delta, int width = 32; out: template <typename T>   T; effects: pure/local computation.
- `basalt_hip_warp::shfl_up_sync` (`include/basalt/gpu/runtime.hpp:519`) — Shfl up sync; in: uint64_t mask, T var, unsigned int delta, int width = 32; out: template <typename T>   T; effects: pure/local computation.
- `basalt_hip_warp::dpp_xor32` (`include/basalt/gpu/runtime.hpp:524`) — Dpp xor32; in: uint32_t bits, int laneMask; out: uint32_t; effects: filesystem.
- `basalt_hip_warp::shfl_xor_sync` (`include/basalt/gpu/runtime.hpp:535`) — Shfl xor sync; in: uint64_t mask, T var, int laneMask, int width = 32; out: template <typename T>   T; effects: pure/local computation.
- `basalt_hip_warp::ballot_sync` (`include/basalt/gpu/runtime.hpp:554`) — Ballot sync; in: uint64_t mask, int predicate; out: uint64_t; effects: pure/local computation.
- `basalt_hip_warp::any_sync` (`include/basalt/gpu/runtime.hpp:557`) — Any sync; in: uint64_t mask, int predicate; out: int; effects: pure/local computation.
- `basalt_hip_warp::all_sync` (`include/basalt/gpu/runtime.hpp:560`) — All sync; in: uint64_t mask, int predicate; out: int; effects: pure/local computation.
- `basalt_hip_warp::match_any_sync` (`include/basalt/gpu/runtime.hpp:563`) — Match any sync; in: uint64_t mask, T value; out: template <typename T>   uint64_t; effects: pure/local computation.
- `basalt_hip_warp::reduce_add_sync` (`include/basalt/gpu/runtime.hpp:567`) — Reduce add sync; in: uint64_t mask, T value; out: template <typename T>   T; effects: pure/local computation.
- `basalt_hip_warp::reduce_max_sync` (`include/basalt/gpu/runtime.hpp:575`) — Reduce max sync; in: uint64_t mask, T value; out: template <typename T>   T; effects: pure/local computation.
- `basalt_hip_warp::reduce_min_sync` (`include/basalt/gpu/runtime.hpp:584`) — Reduce min sync; in: uint64_t mask, T value; out: template <typename T>   T; effects: pure/local computation.
- `basalt_hip_warp::reduce_and_sync` (`include/basalt/gpu/runtime.hpp:593`) — Reduce and sync; in: uint64_t mask, T value; out: template <typename T>   T; effects: pure/local computation.
- `basalt_hip_warp::reduce_or_sync` (`include/basalt/gpu/runtime.hpp:601`) — Reduce or sync; in: uint64_t mask, T value; out: template <typename T>   T; effects: pure/local computation.
- `basalt_hip_warp::reduce_xor_sync` (`include/basalt/gpu/runtime.hpp:609`) — Reduce xor sync; in: uint64_t mask, T value; out: template <typename T>   T; effects: pure/local computation.
- `basalt_hip_warp::syncwarp` (`include/basalt/gpu/runtime.hpp:617`) — Syncwarp; in: uint64_t = 0xFFFFFFFFull; out: void; effects: pure/local computation.
- `basalt_hip_warp::byte_perm` (`include/basalt/gpu/runtime.hpp:623`) — Byte perm; in: uint32_t x, uint32_t y, uint32_t s; out: uint32_t; effects: pure/local computation.
- `basalt_hip_gfx103::wmma_f32_16x16x16_f16_w32` (`include/basalt/gpu/runtime.hpp:668`) — Wmma f32 16x16x16 f16 w32; in: VecA a, VecB b, v8f32 c; out: template <typename VecA, typename VecB>   v8f32; effects: filesystem.
- `basalt_hip_gfx103::wmma_f32_16x16x16_bf16_w32` (`include/basalt/gpu/runtime.hpp:692`) — Wmma f32 16x16x16 bf16 w32; in: VecA a, VecB b, v8f32 c; out: template <typename VecA, typename VecB>   v8f32; effects: filesystem.
- `basalt_hip_gfx103::wmma_i32_16x16x16_iu8_w32` (`include/basalt/gpu/runtime.hpp:720`) — Wmma i32 16x16x16 iu8 w32; in: bool sign_a, VecA a_in, bool sign_b, VecB b_in, v8i32 c; out: template <typename VecA, typename VecB>   v8i32; effects: filesystem.
- `basalt_hip_gfx103::wmma_f32_16x16x16_f16_w32` (`include/basalt/gpu/runtime.hpp:796`) — Wmma f32 16x16x16 f16 w32; in: (a), (b), (c); out: basalt_hip_gfx103::; effects: pure/local computation.
- `__dp4a` (`include/basalt/gpu/runtime.hpp:810`) — Dp4a; in: uint32_t a, uint32_t b, uint32_t c; out: uint32_t; effects: filesystem.
- `__hmax2` (`include/basalt/gpu/runtime.hpp:817`) — Hmax2; in: __half2 a, __half2 b; out: __half2; effects: pure/local computation.
- `__hmin2` (`include/basalt/gpu/runtime.hpp:820`) — Hmin2; in: __half2 a, __half2 b; out: __half2; effects: pure/local computation.
- `__nanosleep` (`include/basalt/gpu/runtime.hpp:823`) — Nanosleep; in: unsigned int ns; out: void; effects: pure/local computation.
- `__ldcv` (`include/basalt/gpu/runtime.hpp:827`) — Ldcv; in: const T* ptr; out: template <typename T>   T; effects: pure/local computation.
- `__stcs` (`include/basalt/gpu/runtime.hpp:831`) — Stcs; in: T* ptr, T val; out: template <typename T>   void; effects: pure/local computation.
- `__fmaf_ru` (`include/basalt/gpu/runtime.hpp:835`) — Fmaf ru; in: float a, float b, float c; out: float; effects: pure/local computation.
- `__fsub_rd` (`include/basalt/gpu/runtime.hpp:836`) — Fsub rd; in: float a, float b; out: float; effects: pure/local computation.
- `__fadd_ru` (`include/basalt/gpu/runtime.hpp:837`) — Fadd ru; in: float a, float b; out: float; effects: pure/local computation.
- `__dmul_ru` (`include/basalt/gpu/runtime.hpp:838`) — Dmul ru; in: double a, double b; out: double; effects: pure/local computation.
- `__dadd_ru` (`include/basalt/gpu/runtime.hpp:839`) — Dadd ru; in: double a, double b; out: double; effects: pure/local computation.
- `__dsqrt_ru` (`include/basalt/gpu/runtime.hpp:840`) — Dsqrt ru; in: double a; out: double; effects: pure/local computation.
- `__vadd4` (`include/basalt/gpu/runtime.hpp:841`) — Vadd4; in: int a, int b; out: int; effects: filesystem.
- `__vabs4` (`include/basalt/gpu/runtime.hpp:850`) — Vabs4; in: unsigned int a; out: unsigned int; effects: filesystem.
- `__vabs4` (`include/basalt/gpu/runtime.hpp:857`) — Vabs4; in: int a; out: int; effects: filesystem.
- `cublasLtCreate` (`include/basalt/gpu/runtime.hpp:982`) — Cublas lt create; in: cublasLtHandle_t* h; out: cublasStatus_t; effects: pure/local computation.
- `cublasLtDestroy` (`include/basalt/gpu/runtime.hpp:983`) — Cublas lt destroy; in: cublasLtHandle_t h; out: cublasStatus_t; effects: pure/local computation.

## `include/basalt/platform/compiler.hpp` (9 functions)

Verdict: reviewed line by line; 0 trivial/short functions are named individually below rather than grouped away. 
Issues: ctz32(0) is undefined; feature probes need OS-state checks (`compiler.hpp:86`).

- `basalt::platform::cpuid` (`include/basalt/platform/compiler.hpp:57`) — CPUID leaf leaf, subleaf sub: r[0..3] = EAX, EBX, ECX, EDX.; in: unsigned leaf, unsigned sub, unsigned (&r)[4]; out: void; effects: pure/local computation.
- `basalt::platform::xgetbv0` (`include/basalt/platform/compiler.hpp:72`) — XCR0, which says which register state the OS saves (read only after CPUID reports OSXSAVE).; in: no args; out: unsigned long long; effects: pure/local computation.
- `basalt::platform::ctz32` (`include/basalt/platform/compiler.hpp:85`) — The index of the lowest set bit of a nonzero mask.; in: unsigned m; out: int; effects: pure/local computation.
- `basalt::platform::cpu_relax` (`include/basalt/platform/compiler.hpp:98`) — One iteration of a spin wait.; in: no args; out: void; effects: pure/local computation.
- `basalt::platform::store_fence` (`include/basalt/platform/compiler.hpp:111`) — After the host's stores to memory another agent reads (a GPU kernel polling page-locked RAM, a pool worker), before the store that publishes them.; in: no args; out: void; effects: pure/local computation.
- `basalt::platform::load_fence` (`include/basalt/platform/compiler.hpp:124`) — After the load that saw another agent's flag, before the loads of what the flag covers.; in: no args; out: void; effects: pure/local computation.
- `basalt::platform::prefetch` (`include/basalt/platform/compiler.hpp:135`) — A read prefetch of the line at p into every cache level (tol1) or into L2 and beyond.; in: const void* p, bool to_l1 = true; out: void; effects: pure/local computation.
- `basalt::platform::f16_round` (`include/basalt/platform/compiler.hpp:150`) — The fp32 -> half -> fp32 round trip, round to nearest even.; in: float x; out: float; effects: pure/local computation.
- `basalt::platform::cpu_has_avx512_bf16` (`include/basalt/platform/compiler.hpp:162`) — Whether this CPU, and the OS saving its AVX-512 state, can run AVX512BF16 with AVX512F/BW/VL and FMA.; in: no args; out: bool; effects: failure path.

## `include/basalt/platform/direct_file.hpp` (1 functions)

Verdict: reviewed line by line; 1 trivial/short functions are named individually below rather than grouped away. 
Issues: Queued-read completion guarantee depends on backend close/submit discipline (`direct_file.hpp:57`).

- `basalt::platform::alignment` (`include/basalt/platform/direct_file.hpp:65`) — Alignment in platform; in: no args; out: uint32_t; effects: filesystem.

## `include/basalt/platform/dynlib.hpp` (2 functions)

Verdict: reviewed line by line; 2 trivial/short functions are named individually below rather than grouped away. 
Issues: Libraries are intentionally never unloaded (`dynlib.hpp:47`).

- `basalt::platform::bool` (`include/basalt/platform/dynlib.hpp:42`) — Bool in platform; in: no args; out: operator; effects: pure/local computation.
- `basalt::platform::sym` (`include/basalt/platform/dynlib.hpp:45`) — The function name, or null when the library has no such symbol.; in: const char* name; out: template <class F> F; effects: pure/local computation.

## `include/basalt/platform/mapped_file.hpp` (5 functions)

Verdict: reviewed line by line; 4 trivial/short functions are named individually below rather than grouped away. 
Issues: Windows maps whole file; prefetch/release are no-ops there (`mapped_file.hpp:18`).

- `basalt::platform::data` (`include/basalt/platform/mapped_file.hpp:39`) — Data in platform; in: no args; out: const uint8_t*; effects: pure/local computation.
- `basalt::platform::size` (`include/basalt/platform/mapped_file.hpp:40`) — Size in platform; in: no args; out: uint64_t; effects: pure/local computation.
- `basalt::platform::file_size` (`include/basalt/platform/mapped_file.hpp:42`) — The size of the whole file when it was mapped (size() is the exposed part of it).; in: no args; out: uint64_t; effects: pure/local computation.
- `basalt::platform::bool` (`include/basalt/platform/mapped_file.hpp:43`) — Bool in platform; in: no args; out: operator; effects: pure/local computation.
- `basalt::platform::take` (`include/basalt/platform/mapped_file.hpp:57`) — Take in platform; in: MappedFile& o; out: private: void; effects: mutates state.

## `include/basalt/platform/memory.hpp` (9 functions)

Verdict: reviewed line by line; 4 trivial/short functions are named individually below rather than grouped away. 
Issues: Budget unknown can look infinite if known flag ignored (`memory.hpp:1`).

- `basalt::platform::pin_reserve` (`include/basalt/platform/memory.hpp:169`) — Pin reserve in platform; in: uint64_t budget; out: uint64_t; effects: pure/local computation.
- `basalt::platform::ram_below_floor` (`include/basalt/platform/memory.hpp:263`) — Whether an available-RAM reading of avail is below floor (a reading of 0, unknown, is not).; in: uint64_t avail, uint64_t floor; out: bool; effects: pure/local computation.
- `basalt::platform::reclaim_due` (`include/basalt/platform/memory.hpp:269`) — Whether the guard gives the mapped view back now.; in: uint64_t avail, uint64_t floor, uint64_t lead, uint64_t after, uint64_t since_ms, uint64_t refill = 256ull ...; out: bool; effects: failure path.
- `basalt::platform::ram_hard_floor` (`include/basalt/platform/memory.hpp:286`) — The hard floor paired with a serving guard floor: kRamHardFloor for reserves of 2 GiB and above, and floor / 2 below that so an explicit smaller --ram-reserve-mib (such as 1024) still keeps a Low grace window between the guard and the hard ; in: uint64_t floor; out: uint64_t; effects: pure/local computation.
- `basalt::platform::ram_continues_live` (`include/basalt/platform/memory.hpp:303`) — Whether a request that reads fresh tokens past the live conversation (fromlive: it continues that conversation) skips the admission wait: it adds little RAM and is part of a reply already streaming.; in: bool from_live, int64_t fresh; out: bool; effects: pure/local computation.
- `basalt::platform::update` (`include/basalt/platform/memory.hpp:326`) — Feeds one sample (below: the reading is under the floor) and returns the ms the run has lasted (0 when not below).; in: int64_t now_ms, bool below; out: uint64_t; effects: pure/local computation.
- `basalt::platform::ram_level` (`include/basalt/platform/memory.hpp:339`) — The guard's level for an available-RAM reading avail (0 = unknown) against floor, the hard floor hard and the stall reading.; in: uint64_t avail, uint64_t floor, uint64_t hard, const MemoryStalls& stalls, uint64_t below_ms; out: RamLevel; effects: pure/local computation.
- `basalt::platform::ram_admit_waits` (`include/basalt/platform/memory.hpp:348`) — Whether a request that has waited waitedms at admission keeps waiting at level.; in: RamLevel level, uint64_t waited_ms, uint64_t limit_ms = kRamAdmitWaitMs; out: bool; effects: concurrency.
- `basalt::platform::file_cache_keeps` (`include/basalt/platform/memory.hpp:386`) — Whether the OS file cache could keep the readbytes the expert file is read for, beside arenabytes of RAM held by the engine's own copy of the experts and margin for everything else, with avail bytes of RAM available.; in: uint64_t avail, uint64_t arena_bytes, uint64_t read_bytes, uint64_t margin = 4ull << 30; out: bool; effects: data copy/IO.

## `include/basalt/platform/working_set.hpp` (7 functions)

Verdict: reviewed line by line; 5 trivial/short functions are named individually below rather than grouped away. 
Issues: Ledger arithmetic can overflow; release clamps double-release (`working_set.hpp:24`).

- `basalt::platform::WorkingSetLedger` (`include/basalt/platform/working_set.hpp:19`) — base is the minimum the process had before any region was held.; in: uint64_t base = 0; out: void/ctor; effects: pure/local computation.
- `basalt::platform::hold` (`include/basalt/platform/working_set.hpp:25`) — The process minimum is base until a region is held, then at least base plus the bytes held, with kSlack to spare.; in: uint64_t bytes; out: bool; effects: mutates state, failure path.
- `basalt::platform::release` (`include/basalt/platform/working_set.hpp:32`) — bytes are no longer held; releasing more than is held releases what is.; in: uint64_t bytes; out: bool; effects: mutates state, failure path.
- `basalt::platform::refused` (`include/basalt/platform/working_set.hpp:41`) — The OS refused the minimum minimum() last returned: previous is what stays in force.; in: uint64_t previous; out: void; effects: mutates state.
- `basalt::platform::minimum` (`include/basalt/platform/working_set.hpp:43`) — Minimum in platform; in: no args; out: uint64_t; effects: pure/local computation.
- `basalt::platform::held` (`include/basalt/platform/working_set.hpp:44`) — Held in platform; in: no args; out: uint64_t; effects: pure/local computation.
- `basalt::platform::base` (`include/basalt/platform/working_set.hpp:45`) — Base in platform; in: no args; out: uint64_t; effects: pure/local computation.

## `src/core/card_link.cpp` (3 functions)

Verdict: reviewed line by line; 0 trivial/short functions are named individually below rather than grouped away. 
Issues: Peer-access restore/probe cleanup failures ignored (`card_link.cpp:1`).

- `basalt::core::enable_peer_access` (`src/core/card_link.cpp:14`) — Enable peer access in core; in: int n, int& tried; out: int; effects: GPU runtime/state.
- `basalt::core::probe_h2d_gbps` (`src/core/card_link.cpp:41`) — Probe h2d gbps in core; in: std::string* samples; out: double; effects: GPU runtime/state, data copy/IO, logging/formatting, mutates state.
- `basalt::core::card_free_bytes` (`src/core/card_link.cpp:93`) — Card free bytes in core; in: int device; out: uint64_t; effects: allocation/free.

## `src/core/checkpoint_transfer.cpp` (14 functions)

Verdict: reviewed line by line; 1 trivial/short functions are named individually below rather than grouped away. 
Issues: Null key makes deferred copy invisible to finish (`checkpoint_transfer.cpp:252`).

- `basalt::core::lock_block` (`src/core/checkpoint_transfer.cpp:14`) — Lock block in core; in: void* p, size_t bytes; out: bool; effects: failure path.
- `basalt::core::unlock_block` (`src/core/checkpoint_transfer.cpp:23`) — Unlock block in core; in: void* p; out: void; effects: pure/local computation.
- `basalt::core::fail` (`src/core/checkpoint_transfer.cpp:27`) — Fail in core; in: std::string& error, const char* what, cudaError_t status; out: bool; effects: filesystem, failure path.
- `basalt::core::validate_segments` (`src/core/checkpoint_transfer.cpp:32`) — Validate segments in core; in: const std::vector<Segment>& segments, std::string& error; out: template <typename Segment> bool; effects: filesystem, failure path.
- `basalt::core::host_range_pinned` (`src/core/checkpoint_transfer.cpp:56`) — Host range pinned in core; in: const void* p; out: bool; effects: failure path.
- `basalt::core::checkpoint_copy_out` (`src/core/checkpoint_transfer.cpp:65`) — Checkpoint copy out in core; in: const std::vector<SaveSegment>& segments, cudaStream_t stream, std::string& error; out: bool; effects: GPU runtime/state, data copy/IO, failure path.
- `basalt::core::checkpoint_copy_in` (`src/core/checkpoint_transfer.cpp:84`) — Checkpoint copy in in core; in: const std::vector<RestoreSegment>& segments, cudaStream_t stream, std::string& error; out: bool; effects: GPU runtime/state, allocation/free, data copy/IO, failure path.
- `basalt::core::running_copy_out` (`src/core/checkpoint_transfer.cpp:104`) — Running copy out in core; in: const RunningState& rs, uint8_t* host, std::string& error; out: bool; effects: GPU runtime/state, failure path.
- `basalt::core::running_copy_in` (`src/core/checkpoint_transfer.cpp:122`) — Running copy in in core; in: const RunningState& rs, const uint8_t* host, std::string& error; out: bool; effects: GPU runtime/state, failure path.
- `CheckpointDeferral::release` (`src/core/checkpoint_transfer.cpp:142`) — Release; in: no args; out: void CheckpointDeferral::; effects: GPU runtime/state, mutates state.
- `CheckpointDeferral::reserve` (`src/core/checkpoint_transfer.cpp:160`) — Reserve; in: size_t bytes, std::string& error; out: bool CheckpointDeferral::; effects: GPU runtime/state, concurrency, mutates state, failure path.
- `CheckpointDeferral::save` (`src/core/checkpoint_transfer.cpp:191`) — Save; in: const std::vector<SaveSegment>& segments, cudaStream_t stream, const void* key, std::string& error; out: bool CheckpointDeferral::; effects: GPU runtime/state, data copy/IO, concurrency, mutates state.
- `CheckpointDeferral::restore` (`src/core/checkpoint_transfer.cpp:257`) — Restore; in: const std::vector<RestoreSegment>& segments, cudaStream_t stream, std::string& error; out: bool CheckpointDeferral::; effects: GPU runtime/state, allocation/free, data copy/IO, failure path.
- `CheckpointDeferral::finish` (`src/core/checkpoint_transfer.cpp:294`) — Finish; in: std::string& error; out: bool CheckpointDeferral::; effects: GPU runtime/state, data copy/IO, mutates state, failure path.

## `src/core/conversation_memory.cpp` (4 functions)

Verdict: reviewed line by line; 0 trivial/short functions are named individually below rather than grouped away. 
Issues: Meminfo parser is not used as fallback when host probe fails (`conversation_memory.cpp:30`).

- `basalt::core::conversation_mem_available` (`src/core/conversation_memory.cpp:14`) — Conversation mem available in core; in: std::istream& meminfo; out: std::optional<uint64_t>; effects: pure/local computation.
- `basalt::core::conversation_available_memory` (`src/core/conversation_memory.cpp:32`) — Conversation available memory in core; in: no args; out: std::optional<uint64_t>; effects: data copy/IO, filesystem.
- `basalt::core::conversation_admission` (`src/core/conversation_memory.cpp:46`) — Conversation admission in core; in: bool guard_ok, uint64_t guard_floor, std::optional<uint64_t> available, uint64_t need, uint64_t floor; out: Admission; effects: pure/local computation.
- `basalt::core::conversation_refusal` (`src/core/conversation_memory.cpp:59`) — Conversation refusal in core; in: const Admission& a; out: std::string; effects: allocation/free.

## `src/core/conversation_store.cpp` (90 functions)

Verdict: reviewed line by line; 23 trivial/short functions are named individually below rather than grouped away. 
Issues: Crafted-cache integrity, multi-process GC and partial-state paths (`conversation_store.cpp:1`).

- `basalt::core::align_up` (`src/core/conversation_store.cpp:83`) — Align up in core; in: uint64_t v, uint64_t a; out: uint64_t; effects: pure/local computation.
- `basalt::core::blocks_of` (`src/core/conversation_store.cpp:84`) — Blocks of in core; in: uint64_t bytes; out: uint64_t; effects: pure/local computation.
- `basalt::core::add_u64` (`src/core/conversation_store.cpp:86`) — Add u64 in core; in: uint64_t a, uint64_t b, uint64_t& out; out: bool; effects: failure path.
- `basalt::core::mul_u64` (`src/core/conversation_store.cpp:92`) — Mul u64 in core; in: uint64_t a, uint64_t b, uint64_t& out; out: bool; effects: failure path.
- `basalt::core::rotl` (`src/core/conversation_store.cpp:100`) — Rotl in core; in: uint64_t x, int r; out: uint64_t; effects: pure/local computation.
- `basalt::core::round1` (`src/core/conversation_store.cpp:101`) — Round1 in core; in: uint64_t acc, uint64_t in; out: uint64_t; effects: pure/local computation.
- `basalt::core::merge` (`src/core/conversation_store.cpp:102`) — Merge in core; in: uint64_t acc, uint64_t v; out: uint64_t; effects: pure/local computation.
- `basalt::core::load64` (`src/core/conversation_store.cpp:103`) — Load64 in core; in: const uint8_t* p; out: uint64_t; effects: data copy/IO.
- `basalt::core::load32` (`src/core/conversation_store.cpp:104`) — Load32 in core; in: const uint8_t* p; out: uint32_t; effects: data copy/IO.
- `basalt::core::hex16` (`src/core/conversation_store.cpp:106`) — Hex16 in core; in: uint64_t v; out: std::string; effects: pure/local computation.
- `basalt::core::ReadFd` (`src/core/conversation_store.cpp:118`) — Read fd in core; in: const std::string& path; out: void/ctor; effects: filesystem.
- `basalt::core::close` (`src/core/conversation_store.cpp:123`) — Close in core; in: no args; out: void; effects: allocation/free, filesystem.
- `basalt::core::key_of` (`src/core/conversation_store.cpp:131`) — Key of in core; in: const int32_t* ids, size_t n, const std::vector<ConversationImageKey>& imgs, bool cvec; out: uint64_t; effects: pure/local computation.
- `basalt::core::key_of` (`src/core/conversation_store.cpp:141`) — Key of in core; in: const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs, bool cvec; out: uint64_t; effects: pure/local computation.
- `basalt::core::imgs_below` (`src/core/conversation_store.cpp:146`) — Imgs below in core; in: const std::vector<ConversationImageKey>& all, int64_t tokens; out: std::vector<ConversationImageKey>; effects: mutates state.
- `basalt::core::count_imgs_below` (`src/core/conversation_store.cpp:152`) — Count imgs below in core; in: const std::vector<ConversationImageKey>& all, int64_t tokens; out: size_t; effects: pure/local computation.
- `basalt::core::conversation_name` (`src/core/conversation_store.cpp:159`) — Conversation name in core; in: uint64_t identity, uint64_t key; out: std::string; effects: pure/local computation.
- `basalt::core::part_name` (`src/core/conversation_store.cpp:160`) — Part name in core; in: uint64_t identity, char kind, uint64_t key; out: std::string; effects: pure/local computation.
- `basalt::core::content_key` (`src/core/conversation_store.cpp:165`) — Content key in core; in: const std::vector<Section>& table, const std::vector<uint64_t>& hashes, uint64_t prefix_key; out: uint64_t; effects: pure/local computation.
- `basalt::core::copy` (`src/core/conversation_store.cpp:180`) — Copy in core; in: uint64_t o, uint8_t* d, uint64_t n; out: bool; effects: data copy/IO.
- `basalt::core::view` (`src/core/conversation_store.cpp:181`) — View in core; in: uint64_t o, uint64_t n; out: const uint8_t*; effects: pure/local computation.
- `basalt::core::add` (`src/core/conversation_store.cpp:185`) — Add in core; in: Srcs& v, uint32_t kind, uint32_t index, uint64_t n, ConversationBytes from = {}, uint64_t base = 0; out: Section&; effects: data copy/IO, mutates state.
- `basalt::core::host_bytes` (`src/core/conversation_store.cpp:198`) — Host bytes in core; in: const void* data, uint64_t n; out: ConversationBytes; effects: data copy/IO, filesystem.
- `basalt::core::buffer_bytes` (`src/core/conversation_store.cpp:211`) — Buffer bytes in core; in: const ConversationBuffer& buf; out: ConversationBytes; effects: data copy/IO, failure path.
- `basalt::core::state_bytes` (`src/core/conversation_store.cpp:226`) — State bytes in core; in: const ConversationCheckpoint& c; out: std::array<ConversationBytes, 5>; effects: filesystem.
- `basalt::core::state_size` (`src/core/conversation_store.cpp:232`) — State size in core; in: const ConversationCheckpoint& c; out: uint64_t; effects: filesystem.
- `basalt::core::image_source` (`src/core/conversation_store.cpp:237`) — Image source in core; in: const SavedConversation& img; out: ConversationSource; effects: filesystem, mutates state.
- `basalt::core::add_state` (`src/core/conversation_store.cpp:264`) — Add state in core; in: Srcs& v, const std::array<ConversationBytes, 5>& state, uint32_t index; out: void; effects: filesystem.
- `basalt::core::number_blocks` (`src/core/conversation_store.cpp:269`) — Number blocks in core; in: Srcs& srcs; out: uint64_t; effects: pure/local computation.
- `basalt::core::table_of` (`src/core/conversation_store.cpp:275`) — Table of in core; in: const Srcs& srcs; out: std::vector<Section>; effects: mutates state.
- `basalt::core::hash_srcs` (`src/core/conversation_store.cpp:283`) — Hash srcs in core; in: const Srcs& srcs, Aligned& stage, std::vector<uint64_t>& hashes; out: bool; effects: data copy/IO, mutates state, failure path.
- `basalt::core::temp_path` (`src/core/conversation_store.cpp:301`) — Temp path in core; in: const std::string& path; out: std::string; effects: pure/local computation.
- `basalt::core::place` (`src/core/conversation_store.cpp:306`) — Place in core; in: const std::string& tmp, const std::string& path, std::string& error; out: bool; effects: data copy/IO, filesystem, failure path.
- `basalt::core::write_container` (`src/core/conversation_store.cpp:316`) — Write container in core; in: const std::string& tmp, Header h, Srcs& srcs, std::vector<uint64_t>* known, Aligned& stage, uint64_t& file_...; out: bool; effects: data copy/IO, filesystem, mutates state, failure path.
- `basalt::core::conversation_store_hash` (`src/core/conversation_store.cpp:386`) — Conversation store hash in core; in: const void* data, size_t n, uint64_t seed; out: uint64_t; effects: filesystem.
- `basalt::core::read_exact` (`src/core/conversation_store.cpp:443`) — Read exact in core; in: int fd, void* dst, uint64_t n, uint64_t off; out: bool; effects: data copy/IO.
- `basalt::core::read_index` (`src/core/conversation_store.cpp:448`) — Read index in core; in: int fd, uint64_t file_bytes, Header& h, std::vector<Section>& table, std::vector<uint64_t>& hashes, std::st...; out: bool; effects: data copy/IO, failure path.
- `basalt::core::read_parts` (`src/core/conversation_store.cpp:533`) — Read parts in core; in: const std::vector<Source>& files, const std::vector<Part>& parts, uint64_t& bytes_read, std::string& error,...; out: Read; effects: data copy/IO, concurrency, mutates state.
- `basalt::core::name_kind` (`src/core/conversation_store.cpp:600`) — Name kind in core; in: const std::string& name, const std::string& prefix; out: NameKind; effects: pure/local computation.
- `ConversationStore::open` (`src/core/conversation_store.cpp:624`) — Open; in: const std::string& dir, uint64_t identity, uint64_t budget, std::string& error; out: bool ConversationStore::; effects: data copy/IO, concurrency, filesystem, logging/formatting.
- `ConversationStore::each_live_ids` (`src/core/conversation_store.cpp:757`) — Each live ids; in: bool cvec, const std::function<void(const std::vector<int32_t>&)>& f; out: void ConversationStore::; effects: concurrency, filesystem.
- `ConversationStore::best` (`src/core/conversation_store.cpp:764`) — Best; in: const int32_t* prompt, size_t n, const std::vector<ConversationImageKey>& images, bool cvec; out: ConversationStore::Match ConversationStore::; effects: concurrency, filesystem, failure path.
- `ConversationStore::holds` (`src/core/conversation_store.cpp:801`) — Holds; in: const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images, bool cvec; out: bool ConversationStore::; effects: concurrency, filesystem, failure path.
- `basalt::core::plan_cut` (`src/core/conversation_store.cpp:823`) — Plan cut in core; in: const std::vector<int64_t>& checks, int64_t tokens; out: Cut; effects: pure/local computation.
- `basalt::core::kv_part_bytes` (`src/core/conversation_store.cpp:834`) — Kv part bytes in core; in: uint32_t kind, uint64_t stored, int64_t stored_cells, int64_t stored_rows, int64_t cells, int64_t rows; out: uint64_t; effects: pure/local computation.
- `ConversationStore::find_entry_locked` (`src/core/conversation_store.cpp:843`) — Find entry locked; in: const Match& m; out: ConversationStore::Entry* ConversationStore::; effects: failure path.
- `ConversationStore::touch` (`src/core/conversation_store.cpp:851`) — Touch; in: const Match& m; out: void ConversationStore::; effects: concurrency.
- `ConversationStore::load_bytes` (`src/core/conversation_store.cpp:856`) — Load bytes; in: const Match& m, bool kv; out: uint64_t ConversationStore::; effects: data copy/IO, concurrency, filesystem.
- `basalt::core::kv_size` (`src/core/conversation_store.cpp:906`) — Kv size in core; in: const KvSizes& sizes, size_t layer, int part; out: uint64_t; effects: pure/local computation.
- `basalt::core::layers` (`src/core/conversation_store.cpp:923`) — Layers in core; in: no args; out: size_t; effects: pure/local computation.
- `basalt::core::bytes` (`src/core/conversation_store.cpp:924`) — Bytes in core; in: size_t layer, int part; out: uint64_t; effects: pure/local computation.
- `basalt::core::read` (`src/core/conversation_store.cpp:925`) — Read in core; in: const ConversationKvSink& sink, std::string& error; out: bool; effects: data copy/IO, concurrency, filesystem, mutates state.
- `basalt::core::release` (`src/core/conversation_store.cpp:950`) — Release in core; in: no args; out: private: void; effects: data copy/IO, concurrency, filesystem, mutates state.
- `basalt::core::layers` (`src/core/conversation_store.cpp:982`) — Layers in core; in: no args; out: size_t; effects: pure/local computation.
- `basalt::core::bytes` (`src/core/conversation_store.cpp:983`) — Bytes in core; in: size_t layer, int part; out: uint64_t; effects: pure/local computation.
- `basalt::core::read` (`src/core/conversation_store.cpp:984`) — Read in core; in: const ConversationKvSink& sink, std::string& error; out: bool; effects: data copy/IO, failure path.
- `ConversationStore::drop_read` (`src/core/conversation_store.cpp:1008`) — Drop read; in: const std::string& name, uint64_t entry_id, const std::string& part, std::string& error; out: void ConversationStore::; effects: concurrency, filesystem, mutates state.
- `ConversationStore::load` (`src/core/conversation_store.cpp:1033`) — Load; in: const Match& m, SavedConversation& out, std::string& error, std::unique_ptr<ConversationKvRead>* kv_read; out: bool ConversationStore::; effects: allocation/free, data copy/IO, concurrency, filesystem.
- `basalt::core::stored_checkpoints` (`src/core/conversation_store.cpp:1420`) — Stored checkpoints in core; in: const Checks& v; out: std::vector<size_t>; effects: mutates state.
- `basalt::core::refs_of` (`src/core/conversation_store.cpp:1433`) — Refs of in core; in: const std::vector<ConversationCheckpoint>& v; out: Checks; effects: mutates state.
- `basalt::core::storable` (`src/core/conversation_store.cpp:1440`) — Storable in core; in: const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs, const Checks& checks; out: bool; effects: failure path.
- `basalt::core::stored_end` (`src/core/conversation_store.cpp:1452`) — Stored end in core; in: const std::vector<int32_t>& ids, const Checks& checks; out: size_t; effects: pure/local computation.
- `ConversationStore::entry_of` (`src/core/conversation_store.cpp:1461`) — Entry of; in: const ConversationSource& c, uint64_t bytes; out: std::unique_ptr<ConversationStore::Entry> ConversationStore::; effects: mutates state.
- `ConversationStore::superseded_locked` (`src/core/conversation_store.cpp:1477`) — Superseded locked; in: const Entry& e; out: std::vector<const ConversationStore::Entry*> ConversationStore::; effects: mutates state, failure path.
- `ConversationStore::place_locked` (`src/core/conversation_store.cpp:1498`) — Place locked; in: std::unique_ptr<Entry> e; out: ConversationStore::Entry& ConversationStore::; effects: mutates state.
- `ConversationStore::supersede_locked` (`src/core/conversation_store.cpp:1508`) — Supersede locked; in: std::vector<const Entry*>& superseded, const Entry& e, bool own_file; out: void ConversationStore::; effects: filesystem.
- `ConversationStore::put` (`src/core/conversation_store.cpp:1520`) — Put; in: SavedConversation&& image, uint64_t queue_cap; out: bool ConversationStore::; effects: data copy/IO, concurrency, filesystem, logging/formatting.
- `ConversationStore::write_bytes` (`src/core/conversation_store.cpp:1566`) — Write bytes; in: size_t tokens; out: uint64_t ConversationStore::; effects: data copy/IO.
- `ConversationStore::may_take` (`src/core/conversation_store.cpp:1571`) — May take; in: uint64_t bytes; out: bool ConversationStore::; effects: data copy/IO.
- `ConversationStore::writing_here` (`src/core/conversation_store.cpp:1580`) — Writing here; in: no args; out: bool ConversationStore::; effects: pure/local computation.
- `ConversationStore::write` (`src/core/conversation_store.cpp:1584`) — Write; in: const ConversationSource& src, std::string& error, const std::function<void()>& progress; out: bool ConversationStore::; effects: data copy/IO, concurrency, filesystem, logging/formatting.
- `ConversationStore::release_locked` (`src/core/conversation_store.cpp:1751`) — Release locked; in: const std::vector<std::string>& refs; out: void ConversationStore::; effects: pure/local computation.
- `ConversationStore::drop_locked` (`src/core/conversation_store.cpp:1758`) — Drop locked; in: size_t index, bool keep_file; out: void ConversationStore::; effects: data copy/IO, filesystem, mutates state.
- `ConversationStore::unlink_unread_locked` (`src/core/conversation_store.cpp:1778`) — Unlink unread locked; in: no args; out: void ConversationStore::; effects: data copy/IO, filesystem, mutates state.
- `ConversationStore::gc_locked` (`src/core/conversation_store.cpp:1790`) — Gc locked; in: int64_t min_age; out: void ConversationStore::; effects: data copy/IO, filesystem, mutates state.
- `ConversationStore::evict_locked` (`src/core/conversation_store.cpp:1804`) — Evict locked; in: no args; out: void ConversationStore::; effects: filesystem.
- `ConversationStore::writer` (`src/core/conversation_store.cpp:1823`) — Writer; in: no args; out: void ConversationStore::; effects: allocation/free, data copy/IO, concurrency, filesystem.
- `ConversationStore::write_now` (`src/core/conversation_store.cpp:1902`) — Write now; in: Job& job, const ConversationSource& src, uint64_t& wrote, uint64_t& whole, std::string& why, std::string* s...; out: bool ConversationStore::; effects: allocation/free, data copy/IO, logging/formatting, failure path.
- `ConversationStore::write_job` (`src/core/conversation_store.cpp:1916`) — Write job; in: Job& job, const ConversationSource& img, uint64_t& wrote, uint64_t& whole, std::string& error, std::string*...; out: bool ConversationStore::; effects: data copy/IO, concurrency, filesystem, mutates state.
- `ConversationStore::flush` (`src/core/conversation_store.cpp:2104`) — Flush; in: const std::function<void()>& waiting; out: void ConversationStore::; effects: concurrency.
- `ConversationStore::stats` (`src/core/conversation_store.cpp:2114`) — Stats; in: no args; out: ConversationStore::Stats ConversationStore::; effects: concurrency, filesystem.
- `ConversationStore::counted_bytes_locked` (`src/core/conversation_store.cpp:2130`) — Counted bytes locked; in: no args; out: uint64_t ConversationStore::; effects: data copy/IO, filesystem.
- `ConversationStore::queued_bytes` (`src/core/conversation_store.cpp:2139`) — Queued bytes; in: no args; out: uint64_t ConversationStore::; effects: concurrency.
- `ConversationStore::takes` (`src/core/conversation_store.cpp:2144`) — Takes; in: uint64_t bytes, uint64_t queue_cap; out: bool ConversationStore::; effects: filesystem, failure path.
- `ConversationStore::within_budget` (`src/core/conversation_store.cpp:2153`) — Within budget; in: uint64_t bytes; out: bool ConversationStore::; effects: logging/formatting, failure path.
- `ConversationStore::within_queue` (`src/core/conversation_store.cpp:2163`) — Within queue; in: uint64_t bytes, uint64_t queue_cap; out: bool ConversationStore::; effects: data copy/IO, logging/formatting, failure path.
- `ConversationStore::fits` (`src/core/conversation_store.cpp:2172`) — Fits; in: uint64_t bytes, uint64_t queue_cap; out: bool ConversationStore::; effects: allocation/free, filesystem, logging/formatting, failure path.
- `basalt::core::conversation_image_source` (`src/core/conversation_store.cpp:2187`) — Conversation image source in core; in: const SavedConversation& image; out: ConversationSource; effects: pure/local computation.
- `basalt::core::conversation_cache_to_store` (`src/core/conversation_store.cpp:2189`) — Conversation cache to store in core; in: ConversationCache& cache, ConversationStore& store, int64_t shortest, const std::function<bool(const SavedC...; out: ConversationsToStore; effects: data copy/IO, concurrency, logging/formatting.
- `basalt::core::conversation_store_hash_file` (`src/core/conversation_store.cpp:2224`) — Conversation store hash file in core; in: const std::string& path, uint64_t seed; out: uint64_t; effects: data copy/IO, filesystem.

## `src/core/device.cu` (16 functions)

Verdict: reviewed line by line; 1 trivial/short functions are named individually below rather than grouped away. 
Issues: Benchmark/device-restore errors ignored; ordinal ≥64 maps to device 0 (`device.cu:1`).

- `basalt::core::check` (`src/core/device.cu:21`) — Check in core; in: cudaError_t e, const char* what; out: void; effects: failure path.
- `basalt::core::poison_kernel` (`src/core/device.cu:30`) — Poison kernel in core; in: float* p, uint64_t n_floats; out: __global__ void; effects: concurrency.
- `basalt::core::plan_sms_device` (`src/core/device.cu:43`) — Plan sms device in core; in: int ordinal; out: void; effects: pure/local computation.
- `basalt::core::plan_sms` (`src/core/device.cu:45`) — Plan sms in core; in: int ordinal; out: int; effects: GPU runtime/state.
- `basalt::core::device_count` (`src/core/device.cu:64`) — Device count in core; in: no args; out: int; effects: GPU runtime/state.
- `basalt::core::device_summary` (`src/core/device.cu:73`) — Device summary in core; in: int ordinal, std::string& name, std::string& detail; out: bool; effects: GPU runtime/state, logging/formatting, failure path.
- `basalt::core::device_pci_bus_id` (`src/core/device.cu:87`) — Device pci bus id in core; in: int ordinal, std::string& id; out: bool; effects: GPU runtime/state, failure path.
- `basalt::core::device_rates` (`src/core/device.cu:97`) — Device rates in core; in: int ordinal; out: DeviceRates; effects: GPU runtime/state, data copy/IO, filesystem.
- `basalt::core::device_fault` (`src/core/device.cu:163`) — Device fault in core; in: const char* call, cudaError_t e, int ordinal; out: std::string; effects: pure/local computation.
- `basalt::core::device_memory` (`src/core/device.cu:170`) — Device memory in core; in: int ordinal, uint64_t& free_bytes, uint64_t& total_bytes, std::string& why; out: bool; effects: GPU runtime/state, allocation/free, failure path.
- `basalt::core::devices_allocate` (`src/core/device.cu:195`) — Devices allocate in core; in: const std::vector<int>& ordinals, std::string& why; out: bool; effects: GPU runtime/state, failure path.
- `basalt::core::device_h2d_gbps` (`src/core/device.cu:218`) — Device h2d gbps in core; in: int ordinal; out: double; effects: GPU runtime/state, data copy/IO.
- `basalt::core::device_code_error` (`src/core/device.cu:264`) — Device code error in core; in: no args; out: std::string; effects: pure/local computation.
- `basalt::core::device_info` (`src/core/device.cu:273`) — Device info in core; in: int ordinal; out: DeviceInfo; effects: GPU runtime/state, allocation/free, failure path.
- `DeviceArena::DeviceArena` (`src/core/device.cu:314`) — Device arena; in: uint64_t bytes, int ordinal, bool poison; out: void/ctor; effects: GPU runtime/state, concurrency, mutates state, failure path.
- `DeviceArena::alloc` (`src/core/device.cu:350`) — Alloc; in: uint64_t bytes, uint64_t align; out: void* DeviceArena::; effects: filesystem, logging/formatting, mutates state, failure path.

## `src/core/elastic_array.cpp` (5 functions)

Verdict: reviewed line by line; 0 trivial/short functions are named individually below rather than grouped away. 
Issues: Silent flat fallback, reopen leak, extent push exception safety (`elastic_array.cpp:123`).

- `basalt::core::clear_extent` (`src/core/elastic_array.cpp:17`) — Clear extent in core; in: void* data, uint64_t bytes, bool& idle, cudaStream_t stream = nullptr; out: bool; effects: GPU runtime/state.
- `ElasticArray::open` (`src/core/elastic_array.cpp:36`) — Open; in: uint64_t bytes, std::string& err, uint32_t step_granules; out: bool ElasticArray::; effects: GPU runtime/state, filesystem, mutates state, failure path.
- `ElasticArray::growth` (`src/core/elastic_array.cpp:80`) — Growth; in: uint64_t bytes; out: uint64_t ElasticArray::; effects: mutates state.
- `ElasticArray::ensure` (`src/core/elastic_array.cpp:88`) — Ensure; in: uint64_t bytes, uint64_t keep_free, std::string& err, void* stream; out: bool ElasticArray::; effects: GPU runtime/state, allocation/free, data copy/IO, mutates state.
- `ElasticArray::trim` (`src/core/elastic_array.cpp:133`) — Trim; in: uint64_t bytes; out: void ElasticArray::; effects: GPU runtime/state, data copy/IO, mutates state.

## `src/core/expert_cache.cpp` (25 functions)

Verdict: reviewed line by line; 1 trivial/short functions are named individually below rather than grouped away. 
Issues: Admit can use shrunk tail; fill clamps to max slot not slot capacity (`expert_cache.cpp:445`).

- `basalt::core::read_expert_profile` (`src/core/expert_cache.cpp:18`) — Read expert profile in core; in: const FileRange& range, int64_t n_layers, int64_t n_expert, std::vector<std::pair<int32_t, int32_t>>& ranke...; out: bool; effects: data copy/IO, filesystem, logging/formatting, mutates state.
- `basalt::core::rank_learned_profile` (`src/core/expert_cache.cpp:73`) — Rank learned profile in core; in: int64_t n_layers, int64_t n_expert, const std::vector<uint8_t>& resident, const std::vector<double>& heat, ...; out: std::vector<std::pair<int32_t, int32_t>>; effects: pure/local computation.
- `basalt::core::write_expert_profile` (`src/core/expert_cache.cpp:102`) — Write expert profile in core; in: const std::string& path, int64_t n_layers, int64_t n_expert, const std::vector<std::pair<int32_t, int32_t>>...; out: bool; effects: data copy/IO, filesystem, mutates state, failure path.
- `ExpertCache::open_segmented` (`src/core/expert_cache.cpp:149`) — Open segmented; in: uint64_t want, std::string& err; out: bool ExpertCache::; effects: GPU runtime/state, data copy/IO, filesystem, logging/formatting.
- `ExpertCache::release_segmented` (`src/core/expert_cache.cpp:197`) — Release segmented; in: no args; out: void ExpertCache::; effects: GPU runtime/state, mutates state.
- `ExpertCache::mapped_bytes` (`src/core/expert_cache.cpp:210`) — Mapped bytes; in: no args; out: int64_t ExpertCache::; effects: pure/local computation.
- `ExpertCache::slots_within` (`src/core/expert_cache.cpp:215`) — Slots within; in: int64_t bytes; out: int64_t ExpertCache::; effects: pure/local computation.
- `ExpertCache::slots_after_shrink` (`src/core/expert_cache.cpp:223`) — Slots after shrink; in: int64_t keep_bytes; out: int64_t ExpertCache::; effects: pure/local computation.
- `ExpertCache::seg_start_below` (`src/core/expert_cache.cpp:235`) — Seg start below; in: int64_t pos; out: int64_t ExpertCache::; effects: filesystem, failure path.
- `ExpertCache::shrink` (`src/core/expert_cache.cpp:247`) — Shrink; in: int64_t keep_bytes, std::string& err; out: bool ExpertCache::; effects: GPU runtime/state, mutates state, failure path.
- `ExpertCache::grow` (`src/core/expert_cache.cpp:274`) — Grow; in: int64_t want_bytes, std::string& err; out: bool ExpertCache::; effects: mutates state, failure path.
- `ExpertCache::elastic_bytes` (`src/core/expert_cache.cpp:295`) — Elastic bytes; in: no args; out: int64_t ExpertCache::; effects: pure/local computation.
- `ExpertCache::open` (`src/core/expert_cache.cpp:299`) — Open; in: int64_t n_slots, int64_t n_layers, int64_t n_expert, int64_t blob_bytes, std::string& err; out: bool ExpertCache::; effects: GPU runtime/state, allocation/free, data copy/IO, filesystem.
- `ExpertCache::open_sized` (`src/core/expert_cache.cpp:380`) — Open sized; in: const std::vector<int64_t>& slot_bytes, int64_t n_layers, int64_t n_expert, std::string& err; out: bool ExpertCache::; effects: data copy/IO, filesystem, mutates state, failure path.
- `ExpertCache::close` (`src/core/expert_cache.cpp:409`) — Close; in: no args; out: void ExpertCache::; effects: GPU runtime/state, filesystem, mutates state.
- `ExpertCache::layer_slot_range` (`src/core/expert_cache.cpp:431`) — Layer l owns [lq, (l+1)q) with q = slots / nlayers; the LAST layer takes whatever is left over, so the ranges always cover 0..slots exactly and no slot is orphaned by the division.; in: int64_t layer, int64_t& lo, int64_t& hi; out: void ExpertCache::; effects: pure/local computation.
- `ExpertCache::slot_of` (`src/core/expert_cache.cpp:440`) — Slot of; in: int64_t layer, int64_t expert; out: int32_t ExpertCache::; effects: pure/local computation.
- `ExpertCache::admit` (`src/core/expert_cache.cpp:445`) — Admit; in: int64_t layer, int64_t expert; out: int32_t ExpertCache::; effects: mutates state.
- `ExpertCache::device_slot` (`src/core/expert_cache.cpp:465`) — Device slot; in: int32_t slot; out: uint8_t* ExpertCache::; effects: failure path.
- `ExpertCache::device_slot` (`src/core/expert_cache.cpp:471`) — Device slot; in: int32_t slot; out: const uint8_t* ExpertCache::; effects: failure path.
- `ExpertCache::fill_slot` (`src/core/expert_cache.cpp:477`) — Fill slot; in: int32_t slot, const uint8_t* host_blob, void* stream, std::string& err, int64_t bytes; out: bool ExpertCache::; effects: GPU runtime/state, failure path.
- `ExpertCache::fill_slot_blocking` (`src/core/expert_cache.cpp:499`) — Fill slot blocking; in: int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes; out: bool ExpertCache::; effects: GPU runtime/state, failure path.
- `ExpertCache::fill_slot_queued` (`src/core/expert_cache.cpp:519`) — Fill slot queued; in: int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes; out: bool ExpertCache::; effects: GPU runtime/state, failure path.
- `ExpertCache::sync_queued` (`src/core/expert_cache.cpp:536`) — Sync queued; in: std::string& err; out: bool ExpertCache::; effects: GPU runtime/state, failure path.
- `ExpertCache::verify_slot` (`src/core/expert_cache.cpp:545`) — Verify slot; in: int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes; out: bool ExpertCache::; effects: GPU runtime/state, data copy/IO, logging/formatting, failure path.

## `src/core/expert_source.cpp` (72 functions)

Verdict: reviewed line by line; 5 trivial/short functions are named individually below rather than grouped away. 
Issues: Close/open races advise worker; complement/spare/shared-arena hazards (`expert_source.cpp:334`).

- `basalt::core::detail::make_cache_complement_plan` (`src/core/expert_source.cpp:42`) — Make cache complement plan in detail; in: no args; out: bool; effects: mutates state, failure path.
- `basalt::core::detail::cache_complement_blob_or_fallback` (`src/core/expert_source.cpp:124`) — Cache complement blob or fallback in detail; in: size_t index, const std::vector<uint64_t>& offsets, const uint8_t* complement_host, const uint8_t* mapped_f...; out: const uint8_t*; effects: pure/local computation.
- `basalt::core::detail::choose_resident_keep_from` (`src/core/expert_source.cpp:132`) — Choose resident keep from in detail; in: const std::vector<uint64_t>& slot_bytes, uint64_t base_bytes, uint64_t budget, int64_t lend_from; out: int64_t; effects: failure path.
- `basalt::core::detail::choose_resident_room` (`src/core/expert_source.cpp:148`) — Choose resident room in detail; in: const std::vector<uint64_t>& slot_bytes, uint64_t base_bytes, uint64_t budget, int64_t lend_from, uint64_t ...; out: int64_t; effects: pure/local computation.
- `basalt::core::detail::budget_lend_room` (`src/core/expert_source.cpp:154`) — Budget lend room in detail; in: uint64_t budget_bytes, uint64_t complement_bytes; out: uint64_t; effects: pure/local computation.
- `basalt::core::detail::exchange_cache_complement` (`src/core/expert_source.cpp:158`) — Exchange cache complement in detail; in: std::vector<uint64_t>& offsets, size_t in, size_t out; out: bool; effects: failure path.
- `basalt::core::detail::home_region_find` (`src/core/expert_source.cpp:166`) — Home region find in detail; in: const std::vector<HomeRegion>& regions, uint64_t off, uint64_t bytes; out: int; effects: failure path.
- `basalt::core::detail::home_region_used` (`src/core/expert_source.cpp:174`) — Home region used in detail; in: const HomeRegion& r, const std::vector<uint64_t>& offsets; out: bool; effects: failure path.
- `basalt::core::available_memory_bytes` (`src/core/expert_source.cpp:185`) — Available memory bytes in core; in: uint64_t& bytes, bool pinned; out: bool; effects: failure path.
- `FileExpertSource::open` (`src/core/expert_source.cpp:199`) — Open; in: const FileRange& experts, int64_t n_layers, int64_t n_expert, std::string& err; out: bool FileExpertSource::; effects: data copy/IO, filesystem, logging/formatting, mutates state.
- `FileExpertSource::close` (`src/core/expert_source.cpp:334`) — Close; in: no args; out: void FileExpertSource::; effects: GPU runtime/state, allocation/free, data copy/IO, filesystem.
- `ExpertSource::copy_blob` (`src/core/expert_source.cpp:421`) — Copy blob; in: int64_t layer, int64_t expert, uint8_t* dst; out: bool ExpertSource::; effects: data copy/IO, failure path.
- `FileExpertSource::copy_from_files` (`src/core/expert_source.cpp:428`) — Copy from files; in: int64_t layer, int64_t expert, uint8_t* dst; out: bool FileExpertSource::; effects: data copy/IO, failure path.
- `basalt::core::plan_cache_slots` (`src/core/expert_source.cpp:436`) — Plan cache slots in core; in: LoadPlan& plan, ExpertSource& src, ExpertCache& cache, int device, const std::pair<int32_t, int32_t>* pairs...; out: bool; effects: data copy/IO, failure path.
- `FileExpertSource::advise_pairs` (`src/core/expert_source.cpp:468`) — Advise pairs; in: const std::pair<int32_t, int32_t>* pairs, int64_t n; out: bool FileExpertSource::; effects: data copy/IO, mutates state, failure path.
- `FileExpertSource::expert_bytes` (`src/core/expert_source.cpp:481`) — Expert bytes; in: no args; out: uint64_t FileExpertSource::; effects: pure/local computation.
- `FileExpertSource::copy_blob` (`src/core/expert_source.cpp:491`) — Copy blob; in: int64_t layer, int64_t expert, uint8_t* dst; out: bool FileExpertSource::; effects: data copy/IO, mutates state, failure path.
- `FileExpertSource::file_extent` (`src/core/expert_source.cpp:513`) — File extent; in: int64_t layer, int64_t expert, int& fd, uint64_t& offset; out: bool FileExpertSource::; effects: data copy/IO, failure path.
- `FileExpertSource::mapped_blob` (`src/core/expert_source.cpp:525`) — Mapped blob; in: int64_t layer, int64_t expert; out: const uint8_t* FileExpertSource::; effects: mutates state, failure path.
- `FileExpertSource::pin_cache_complement` (`src/core/expert_source.cpp:535`) — Pin cache complement; in: const ExpertCache& cache, std::string& err, bool pin, const std::vector<std::pair<int32_t, int32_t>>& addit...; out: bool FileExpertSource::; effects: data copy/IO, failure path.
- `FileExpertSource::plan_cache_complement` (`src/core/expert_source.cpp:550`) — Plan cache complement; in: no args; out: bool FileExpertSource::; effects: GPU runtime/state, allocation/free, data copy/IO, filesystem.
- `FileExpertSource::pin_landed_complement` (`src/core/expert_source.cpp:909`) — Pin landed complement; in: no args; out: void FileExpertSource::; effects: data copy/IO, mutates state.
- `FileExpertSource::pin_pending` (`src/core/expert_source.cpp:962`) — Pin pending; in: no args; out: uint64_t FileExpertSource::; effects: pure/local computation.
- `FileExpertSource::release_complement` (`src/core/expert_source.cpp:968`) — Release complement; in: no args; out: void FileExpertSource::; effects: GPU runtime/state, allocation/free, data copy/IO, mutates state.
- `FileExpertSource::finish_complement` (`src/core/expert_source.cpp:986`) — Finish complement; in: bool unbuffered, std::string& err; out: bool FileExpertSource::; effects: allocation/free, data copy/IO, logging/formatting, mutates state.
- `FileExpertSource::host_at` (`src/core/expert_source.cpp:1016`) — Host at; in: uint64_t off, uint64_t bytes; out: const uint8_t* FileExpertSource::; effects: pure/local computation.
- `FileExpertSource::homes_take` (`src/core/expert_source.cpp:1030`) — Homes take; in: const std::vector<std::pair<int32_t, int32_t>>& experts, std::string& err, std::vector<uint8_t*>& dst; out: bool FileExpertSource::; effects: GPU runtime/state, allocation/free, data copy/IO, mutates state.
- `FileExpertSource::homes_commit` (`src/core/expert_source.cpp:1103`) — Homes commit; in: no args; out: void FileExpertSource::; effects: mutates state.
- `FileExpertSource::homes_abort` (`src/core/expert_source.cpp:1109`) — Homes abort; in: no args; out: void FileExpertSource::; effects: mutates state.
- `FileExpertSource::home_release` (`src/core/expert_source.cpp:1114`) — Home release; in: int64_t layer, int64_t expert; out: bool FileExpertSource::; effects: mutates state, failure path.
- `FileExpertSource::homes_reclaim` (`src/core/expert_source.cpp:1130`) — Homes reclaim; in: no args; out: uint64_t FileExpertSource::; effects: GPU runtime/state, allocation/free, filesystem, mutates state.
- `FileExpertSource::homes_compact` (`src/core/expert_source.cpp:1158`) — Homes compact; in: no args; out: uint64_t FileExpertSource::; effects: data copy/IO, mutates state.
- `FileExpertSource::exchange_live` (`src/core/expert_source.cpp:1189`) — Exchange live; in: no args; out: bool FileExpertSource::; effects: pure/local computation.
- `FileExpertSource::homes_bytes` (`src/core/expert_source.cpp:1193`) — Homes bytes; in: no args; out: uint64_t FileExpertSource::; effects: pure/local computation.
- `FileExpertSource::top_up` (`src/core/expert_source.cpp:1199`) — Top up; in: const std::vector<std::pair<int32_t, int32_t>>& rank, const std::function<bool(int32_t, int32_t)>& skip, bo...; out: uint64_t FileExpertSource::; effects: GPU runtime/state, allocation/free, data copy/IO, mutates state.
- `FileExpertSource::has_resident` (`src/core/expert_source.cpp:1291`) — Has resident; in: int64_t layer, int64_t expert; out: bool FileExpertSource::; effects: failure path.
- `FileExpertSource::resident_in_top_up` (`src/core/expert_source.cpp:1297`) — Resident in top up; in: int64_t layer, int64_t expert; out: bool FileExpertSource::; effects: failure path.
- `FileExpertSource::reserve_exchanges` (`src/core/expert_source.cpp:1303`) — Reserve exchanges; in: int64_t n, std::string& err; out: bool FileExpertSource::; effects: GPU runtime/state, allocation/free, mutates state, failure path.
- `FileExpertSource::spare_take` (`src/core/expert_source.cpp:1337`) — Spare take; in: int64_t layer, uint64_t& off, int64_t expert; out: uint8_t* FileExpertSource::; effects: failure path.
- `FileExpertSource::spare_land` (`src/core/expert_source.cpp:1368`) — Spare land; in: int64_t layer, int64_t out, uint64_t off; out: bool FileExpertSource::; effects: failure path.
- `FileExpertSource::spare_release` (`src/core/expert_source.cpp:1380`) — Spare release; in: int64_t layer, int64_t in; out: bool FileExpertSource::; effects: mutates state, failure path.
- `FileExpertSource::equals_file` (`src/core/expert_source.cpp:1395`) — Equals file; in: int64_t layer, int64_t expert, const uint8_t* bytes; out: bool FileExpertSource::; effects: data copy/IO, failure path.
- `FileExpertSource::spare_return` (`src/core/expert_source.cpp:1401`) — Spare return; in: int64_t layer, uint64_t off; out: void FileExpertSource::; effects: mutates state.
- `FileExpertSource::exchange_buffer` (`src/core/expert_source.cpp:1411`) — Exchange buffer; in: int64_t q; out: uint8_t* FileExpertSource::; effects: mutates state, failure path.
- `FileExpertSource::stage_exchange` (`src/core/expert_source.cpp:1416`) — Stage exchange; in: int64_t layer, int64_t in, int64_t out, int64_t q; out: bool FileExpertSource::; effects: mutates state, failure path.
- `FileExpertSource::copy_exchanges` (`src/core/expert_source.cpp:1433`) — Copy exchanges; in: uint64_t max_bytes; out: bool FileExpertSource::; effects: data copy/IO, mutates state.
- `FileExpertSource::commit_exchanges` (`src/core/expert_source.cpp:1450`) — Commit exchanges; in: no args; out: int64_t FileExpertSource::; effects: data copy/IO, mutates state.
- `FileExpertSource::blob` (`src/core/expert_source.cpp:1480`) — Blob; in: int64_t layer, int64_t expert; out: const uint8_t* FileExpertSource::; effects: data copy/IO, mutates state, failure path.
- `FileExpertSource::resident_blob` (`src/core/expert_source.cpp:1507`) — Resident blob; in: int64_t layer, int64_t expert; out: const uint8_t* FileExpertSource::; effects: failure path.
- `basalt::core::AdviseWorker` (`src/core/expert_source.cpp:1518`) — Advise worker in core; in: const FileExpertSource* s; out: void/ctor; effects: pure/local computation.
- `basalt::core::run` (`src/core/expert_source.cpp:1524`) — Run in core; in: no args; out: void; effects: concurrency, mutates state.
- `FileExpertSource::advise_cpu` (`src/core/expert_source.cpp:1546`) — Advise cpu; in: int64_t layer, const int32_t* ids, int64_t n; out: void FileExpertSource::; effects: allocation/free, data copy/IO, concurrency, mutates state.
- `FileExpertSource::pinned` (`src/core/expert_source.cpp:1558`) — Pinned; in: int64_t layer, int64_t expert; out: bool FileExpertSource::; effects: mutates state, failure path.
- `FileExpertSource::repin_join` (`src/core/expert_source.cpp:1574`) — Repin join; in: no args; out: void FileExpertSource::; effects: concurrency, mutates state.
- `FileExpertSource::unregister_complement` (`src/core/expert_source.cpp:1580`) — Unregister complement; in: no args; out: void FileExpertSource::; effects: mutates state.
- `FileExpertSource::unpin_complement` (`src/core/expert_source.cpp:1594`) — Unpin complement; in: std::string& err; out: bool FileExpertSource::; effects: data copy/IO, mutates state, failure path.
- `FileExpertSource::repin_start` (`src/core/expert_source.cpp:1619`) — Repin start; in: int threads; out: void FileExpertSource::; effects: allocation/free, data copy/IO, concurrency, mutates state.
- `FileExpertSource::repin_wait` (`src/core/expert_source.cpp:1653`) — Repin wait; in: const void* p, uint64_t n; out: bool FileExpertSource::; effects: data copy/IO, failure path.
- `FileExpertSource::repin_finish` (`src/core/expert_source.cpp:1668`) — Repin finish; in: std::string& err; out: bool FileExpertSource::; effects: data copy/IO, mutates state, failure path.
- `FileExpertSource::device_alias` (`src/core/expert_source.cpp:1681`) — Device alias; in: int64_t layer, int64_t expert; out: const uint8_t* FileExpertSource::; effects: mutates state, failure path.
- `FileExpertSource::pcie_layer` (`src/core/expert_source.cpp:1695`) — Pcie layer; in: int64_t layer; out: bool FileExpertSource::; effects: pure/local computation.
- `basalt::core::hash_u64` (`src/core/expert_source.cpp:1703`) — Hash u64 in core; in: uint64_t& h, uint64_t v; out: void; effects: pure/local computation.
- `basalt::core::hash_text` (`src/core/expert_source.cpp:1707`) — Hash text in core; in: uint64_t& h, const std::string& s; out: void; effects: pure/local computation.
- `basalt::core::shared_arena_range_hash` (`src/core/expert_source.cpp:1712`) — Shared arena range hash in core; in: const ExpertFiles& files, const basalt::kernels::cpu::ExpertLayout& lay, uint64_t& out, std::string& err; out: bool; effects: data copy/IO, failure path.
- `ArenaExpertSource::open` (`src/core/expert_source.cpp:1754`) — Open; in: const ExpertFiles& files_in, int64_t n_layers, int64_t n_expert, int threads, std::string& err, const std::...; out: bool ArenaExpertSource::; effects: allocation/free, data copy/IO, concurrency, filesystem.
- `ArenaExpertSource::close` (`src/core/expert_source.cpp:1895`) — Close; in: no args; out: void ArenaExpertSource::; effects: allocation/free, filesystem, mutates state.
- `ArenaExpertSource::prefetch` (`src/core/expert_source.cpp:1906`) — Prefetch; in: int64_t layer, int64_t expert; out: void ArenaExpertSource::; effects: pure/local computation.
- `ArenaExpertSource::release` (`src/core/expert_source.cpp:1914`) — Release; in: int64_t layer, int64_t expert; out: uint64_t ArenaExpertSource::; effects: pure/local computation.
- `ArenaExpertSource::pinned` (`src/core/expert_source.cpp:1920`) — Pinned; in: int64_t layer, int64_t expert; out: bool ArenaExpertSource::; effects: mutates state, failure path.
- `ArenaExpertSource::device_alias` (`src/core/expert_source.cpp:1926`) — Device alias; in: int64_t layer, int64_t expert; out: const uint8_t* ArenaExpertSource::; effects: mutates state, failure path.
- `ArenaExpertSource::resident_blob` (`src/core/expert_source.cpp:1935`) — Resident blob; in: int64_t layer, int64_t expert; out: const uint8_t* ArenaExpertSource::; effects: mutates state, failure path.
- `ArenaExpertSource::blob` (`src/core/expert_source.cpp:1941`) — Blob; in: int64_t layer, int64_t expert; out: const uint8_t* ArenaExpertSource::; effects: data copy/IO, mutates state, failure path.

## `src/core/expert_tier.cpp` (98 functions)

Verdict: reviewed line by line; 11 trivial/short functions are named individually below rather than grouped away. 
Issues: Failed sync/copy still applies residency in several paths (`expert_tier.cpp:1128`).

- `ExpertTier::ExpertTier` (`src/core/expert_tier.cpp:44`) — Expert tier; in: ExpertTierSpec spec; out: void/ctor; effects: pure/local computation.
- `ExpertTier::open` (`src/core/expert_tier.cpp:83`) — Open; in: const Reserve& reserve, float* h_rows, core::LoadPlan& reads, std::string& err; out: bool ExpertTier::; effects: GPU runtime/state, allocation/free, data copy/IO, concurrency.
- `ExpertTier::peer_card` (`src/core/expert_tier.cpp:443`) — Peer card; in: size_t card, int device, std::string& err; out: bool ExpertTier::; effects: filesystem, mutates state, failure path.
- `ExpertTier::peer_room` (`src/core/expert_tier.cpp:472`) — Peer room; in: size_t card; out: uint64_t ExpertTier::; effects: pure/local computation.
- `ExpertTier::peer_spec` (`src/core/expert_tier.cpp:475`) — Peer spec; in: no args; out: model::PeerSpec ExpertTier::; effects: mutates state.
- `ExpertTier::peer_place` (`src/core/expert_tier.cpp:486`) — Peer place; in: const model::PeerPlacement& p, std::string&; out: bool ExpertTier::; effects: mutates state.
- `ExpertTier::peer_main` (`src/core/expert_tier.cpp:497`) — Peer main; in: no args; out: std::string ExpertTier::; effects: logging/formatting.
- `ExpertTier::peer_take` (`src/core/expert_tier.cpp:503`) — Peer take; in: int layer, const std::vector<int64_t>& ram_rows, int64_t main_rows, double main_bytes, int64_t peer_rows, i...; out: int ExpertTier::; effects: pure/local computation.
- `ExpertTier::open_share` (`src/core/expert_tier.cpp:514`) — Open share; in: size_t card, std::string& err; out: bool ExpertTier::; effects: GPU runtime/state, data copy/IO, filesystem, mutates state.
- `ExpertTier::fill_share_rates` (`src/core/expert_tier.cpp:537`) — Fill share rates; in: no args; out: void ExpertTier::; effects: GPU runtime/state, mutates state.
- `ExpertTier::spill` (`src/core/expert_tier.cpp:550`) — Spill; in: no args; out: program::ExpertSpill ExpertTier::; effects: pure/local computation.
- `ExpertTier::has_per_expert` (`src/core/expert_tier.cpp:556`) — Has per expert; in: int layer; out: bool ExpertTier::; effects: pure/local computation.
- `ExpertTier::layer_bytes` (`src/core/expert_tier.cpp:562`) — Layer bytes; in: int layer; out: uint64_t ExpertTier::; effects: pure/local computation.
- `ExpertTier::blob_bytes_at` (`src/core/expert_tier.cpp:575`) — Blob bytes at; in: int layer, int e; out: uint64_t ExpertTier::; effects: pure/local computation.
- `ExpertTier::blob_rel_off_at` (`src/core/expert_tier.cpp:584`) — Blob rel off at; in: int layer, int e; out: uint64_t ExpertTier::; effects: pure/local computation.
- `ExpertTier::blob_off_at` (`src/core/expert_tier.cpp:593`) — Blob off at; in: int layer, int e; out: uint64_t ExpertTier::; effects: pure/local computation.
- `ExpertTier::ram_ptr` (`src/core/expert_tier.cpp:597`) — Ram ptr; in: int layer, int e; out: uint8_t* ExpertTier::; effects: pure/local computation.
- `ExpertTier::load_ram` (`src/core/expert_tier.cpp:604`) — Load ram; in: core::LoadPlan& plan, std::string& err; out: bool ExpertTier::; effects: GPU runtime/state, data copy/IO, filesystem, logging/formatting.
- `ExpertTier::attach` (`src/core/expert_tier.cpp:742`) — Attach; in: std::string& err; out: bool ExpertTier::; effects: filesystem, mutates state, failure path.
- `ExpertTier::open_fetch_scratch` (`src/core/expert_tier.cpp:756`) — Open fetch scratch; in: bool after_reclaim; out: void ExpertTier::; effects: GPU runtime/state, allocation/free, filesystem, mutates state.
- `ExpertTier::close_fetch_scratch` (`src/core/expert_tier.cpp:810`) — Close fetch scratch; in: no args; out: void ExpertTier::; effects: GPU runtime/state, filesystem, mutates state.
- `ExpertTier::held` (`src/core/expert_tier.cpp:830`) — Held; in: int layer, int e; out: bool ExpertTier::; effects: pure/local computation.
- `ExpertTier::open_route` (`src/core/expert_tier.cpp:835`) — Open route; in: std::string& err; out: bool ExpertTier::; effects: GPU runtime/state, filesystem, logging/formatting, mutates state.
- `ExpertTier::publish_held` (`src/core/expert_tier.cpp:860`) — Publish held; in: cudaStream_t stream; out: void ExpertTier::; effects: GPU runtime/state, data copy/IO, mutates state.
- `ExpertTier::held_tabs` (`src/core/expert_tier.cpp:889`) — Held tabs; in: int layer; out: kernels::ResidentTabs ExpertTier::; effects: pure/local computation.
- `ExpertTier::land_ram` (`src/core/expert_tier.cpp:896`) — Land ram; in: std::string& err; out: bool ExpertTier::; effects: logging/formatting, mutates state, failure path.
- `ExpertTier::ranked` (`src/core/expert_tier.cpp:934`) — Ranked; in: int layer, int r; out: int ExpertTier::; effects: pure/local computation.
- `ExpertTier::load_rank` (`src/core/expert_tier.cpp:941`) — Load rank; in: std::string& err; out: bool ExpertTier::; effects: data copy/IO, failure path.
- `ExpertTier::slot_cap` (`src/core/expert_tier.cpp:956`) — Slot cap; in: int layer, int32_t slot; out: uint64_t ExpertTier::; effects: pure/local computation.
- `ExpertTier::base_counts_for` (`src/core/expert_tier.cpp:961`) — Base counts for; in: int64_t per_layer, bool allow_weighted; out: std::vector<int64_t> ExpertTier::; effects: pure/local computation.
- `ExpertTier::plan_layer_classes` (`src/core/expert_tier.cpp:967`) — Plan layer classes; in: int layer, int64_t N, std::vector<SlotClass>& out; out: void ExpertTier::; effects: mutates state.
- `ExpertTier::any_per_expert` (`src/core/expert_tier.cpp:1016`) — Any per expert; in: no args; out: bool ExpertTier::; effects: failure path.
- `ExpertTier::fit_tiered_slots` (`src/core/expert_tier.cpp:1022`) — Fit tiered slots; in: uint64_t free_b, uint64_t room_reserve, uint64_t floor_b, int64_t cap; out: int64_t ExpertTier::; effects: allocation/free.
- `ExpertTier::tiered_base_bytes` (`src/core/expert_tier.cpp:1037`) — Tiered base bytes; in: int64_t per_layer; out: uint64_t ExpertTier::; effects: pure/local computation.
- `ExpertTier::set_base` (`src/core/expert_tier.cpp:1049`) — Set base; in: int64_t per_layer; out: void ExpertTier::; effects: mutates state.
- `ExpertTier::seed_copies` (`src/core/expert_tier.cpp:1056`) — Seed copies; in: int64_t n_each, bool base_shares; out: void ExpertTier::; effects: GPU runtime/state, data copy/IO, logging/formatting, failure path.
- `ExpertTier::blob_of` (`src/core/expert_tier.cpp:1092`) — Blob of; in: int layer, int e; out: const uint8_t* ExpertTier::; effects: pure/local computation.
- `ExpertTier::slot_ptr` (`src/core/expert_tier.cpp:1098`) — Slot ptr; in: int32_t slot; out: const uint8_t* ExpertTier::; effects: pure/local computation.
- `ExpertTier::apply` (`src/core/expert_tier.cpp:1104`) — Apply; in: const Pending& p; out: void ExpertTier::; effects: allocation/free, mutates state.
- `ExpertTier::apply` (`src/core/expert_tier.cpp:1116`) — Apply; in: const PeerMove& m; out: void ExpertTier::; effects: pure/local computation.
- `ExpertTier::land` (`src/core/expert_tier.cpp:1128`) — Land; in: int layer; out: void ExpertTier::; effects: GPU runtime/state, data copy/IO, logging/formatting.
- `ExpertTier::land_all` (`src/core/expert_tier.cpp:1157`) — Land all; in: no args; out: void ExpertTier::; effects: GPU runtime/state, data copy/IO, concurrency, logging/formatting.
- `ExpertTier::settle` (`src/core/expert_tier.cpp:1178`) — Settle; in: no args; out: void ExpertTier::; effects: GPU runtime/state, data copy/IO, logging/formatting.
- `ExpertTier::begin_token` (`src/core/expert_tier.cpp:1189`) — Begin token; in: int n_tokens; out: void ExpertTier::; effects: mutates state.
- `ExpertTier::forget_use` (`src/core/expert_tier.cpp:1200`) — Forget use; in: no args; out: void ExpertTier::; effects: pure/local computation.
- `ExpertTier::lookup` (`src/core/expert_tier.cpp:1202`) — Lookup; in: int layer, const int32_t* ids, int k, Lookup& lk, std::string& err; out: bool ExpertTier::; effects: data copy/IO, failure path.
- `ExpertTier::slots_by_card` (`src/core/expert_tier.cpp:1249`) — Slots by card; in: no args; out: std::vector<ExpertTier::CardSlots> ExpertTier::; effects: GPU runtime/state, mutates state.
- `ExpertTier::ram_bytes` (`src/core/expert_tier.cpp:1258`) — Ram bytes; in: no args; out: uint64_t ExpertTier::; effects: pure/local computation.
- `ExpertTier::gpu_slots` (`src/core/expert_tier.cpp:1268`) — Gpu slots; in: no args; out: int64_t ExpertTier::; effects: pure/local computation.
- `ExpertTier::expert_pairs` (`src/core/expert_tier.cpp:1275`) — Expert pairs; in: std::vector<uint8_t>& pair_home, std::vector<uint32_t>& lookups; out: void ExpertTier::; effects: filesystem, mutates state.
- `ExpertTier::expert_map` (`src/core/expert_tier.cpp:1286`) — Expert map; in: int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed; out: void ExpertTier::; effects: pure/local computation.
- `ExpertTier::locate` (`src/core/expert_tier.cpp:1294`) — Locate; in: int layer, int e; out: ExpertTier::Source ExpertTier::; effects: pure/local computation.
- `ExpertTier::host_blob` (`src/core/expert_tier.cpp:1306`) — Host blob; in: int layer, int e; out: const uint8_t* ExpertTier::; effects: failure path.
- `ExpertTier::all_on_main` (`src/core/expert_tier.cpp:1311`) — All on main; in: no args; out: bool ExpertTier::; effects: failure path.
- `ExpertTier::start_cpu` (`src/core/expert_tier.cpp:1320`) — Start cpu; in: int layer, const float* x, const Lookup& lk, float* rows, bool reading; out: void ExpertTier::; effects: data copy/IO, mutates state.
- `ExpertTier::start_cpu_window` (`src/core/expert_tier.cpp:1344`) — Start cpu window; in: int layer, const float* x, const Lookup& lk, const Use* use, float* rows, bool reading; out: void ExpertTier::; effects: data copy/IO.
- `ExpertTier::start_cpu_rows` (`src/core/expert_tier.cpp:1358`) — Start cpu rows; in: int layer, const float* x, const Lookup& lk, const int* start, const int* tok, const int* row, float* rows,...; out: void ExpertTier::; effects: data copy/IO, mutates state.
- `ExpertTier::cpu_start_grouped` (`src/core/expert_tier.cpp:1394`) — Cpu start grouped; in: int layer, const float* x, const Lookup& lk, const int* start, const int* tok, const int* row, float* rows,...; out: void ExpertTier::; effects: data copy/IO, mutates state.
- `ExpertTier::finish_cpu` (`src/core/expert_tier.cpp:1451`) — Finish cpu; in: no args; out: void ExpertTier::; effects: GPU runtime/state, data copy/IO, concurrency, mutates state.
- `ExpertTier::oldest_slot` (`src/core/expert_tier.cpp:1468`) — Oldest slot; in: int layer, bool homes_too, uint64_t& best, uint64_t need_bytes; out: int32_t ExpertTier::; effects: pure/local computation.
- `ExpertTier::move_to_peer` (`src/core/expert_tier.cpp:1524`) — Move to peer; in: int layer, int e, const uint8_t* src; out: bool ExpertTier::; effects: mutates state, failure path.
- `ExpertTier::claim` (`src/core/expert_tier.cpp:1556`) — Claim; in: int layer, int e, const uint8_t* src, cudaStream_t stream, bool homes_too, bool whole, bool later; out: int32_t ExpertTier::; effects: GPU runtime/state, allocation/free, mutates state, failure path.
- `ExpertTier::mark_gap` (`src/core/expert_tier.cpp:1602`) — Mark gap; in: cudaStream_t main; out: void ExpertTier::; effects: GPU runtime/state, mutates state.
- `ExpertTier::issue_peer` (`src/core/expert_tier.cpp:1608`) — Issue peer; in: int layer, int pieces; out: void ExpertTier::; effects: pure/local computation.
- `ExpertTier::issue` (`src/core/expert_tier.cpp:1628`) — Issue; in: int layer, int pieces; out: void ExpertTier::; effects: GPU runtime/state, data copy/IO, concurrency, filesystem.
- `ExpertTier::issue_after` (`src/core/expert_tier.cpp:1693`) — Issue after; in: int layer, cudaEvent_t ev; out: void ExpertTier::; effects: GPU runtime/state, data copy/IO, concurrency, mutates state.
- `ExpertTier::pump` (`src/core/expert_tier.cpp:1708`) — Pump; in: int layer, int pieces; out: void ExpertTier::; effects: pure/local computation.
- `ExpertTier::fetch` (`src/core/expert_tier.cpp:1713`) — Fetch; in: int layer, Lookup& lk, const Use* use; out: int ExpertTier::; effects: pure/local computation.
- `ExpertTier::fetch_rows` (`src/core/expert_tier.cpp:1715`) — Fetch rows; in: int layer, Lookup& lk, const int* start; out: int ExpertTier::; effects: pure/local computation.
- `ExpertTier::fetch_impl` (`src/core/expert_tier.cpp:1717`) — Fetch impl; in: int layer, Lookup& lk, const Use* use, const int* start; out: int ExpertTier::; effects: GPU runtime/state, data copy/IO, concurrency, mutates state.
- `ExpertTier::await_fetch` (`src/core/expert_tier.cpp:1852`) — Await fetch; in: cudaStream_t main; out: void ExpertTier::; effects: GPU runtime/state.
- `ExpertTier::release_fetch` (`src/core/expert_tier.cpp:1854`) — Release fetch; in: cudaStream_t main; out: void ExpertTier::; effects: GPU runtime/state, mutates state.
- `ExpertTier::promote` (`src/core/expert_tier.cpp:1863`) — Promote; in: int layer, const Lookup& lk; out: void ExpertTier::; effects: data copy/IO.
- `ExpertTier::recall` (`src/core/expert_tier.cpp:1887`) — Recall; in: int layer, int64_t lo, int64_t n; out: void ExpertTier::; effects: mutates state.
- `ExpertTier::recalled` (`src/core/expert_tier.cpp:1898`) — Recalled; in: no args; out: bool ExpertTier::; effects: failure path.
- `ExpertTier::restore` (`src/core/expert_tier.cpp:1904`) — Restore; in: bool ranked_too; out: void ExpertTier::; effects: GPU runtime/state, data copy/IO, filesystem, logging/formatting.
- `ExpertTier::shrink` (`src/core/expert_tier.cpp:1971`) — Shrink; in: no args; out: void ExpertTier::; effects: filesystem, mutates state.
- `ExpertTier::lend_all` (`src/core/expert_tier.cpp:1986`) — Lend all; in: no args; out: void ExpertTier::; effects: filesystem, mutates state.
- `ExpertTier::reopen_base` (`src/core/expert_tier.cpp:2005`) — Reopen base; in: int64_t n, std::string& err; out: bool ExpertTier::; effects: filesystem, mutates state, failure path.
- `ExpertTier::open_base` (`src/core/expert_tier.cpp:2022`) — Open base; in: int64_t per_layer, std::string& err; out: bool ExpertTier::; effects: filesystem, mutates state, failure path.
- `ExpertTier::count_live` (`src/core/expert_tier.cpp:2091`) — Count live; in: no args; out: void ExpertTier::; effects: mutates state.
- `ExpertTier::live_base` (`src/core/expert_tier.cpp:2101`) — Live base; in: no args; out: int64_t ExpertTier::; effects: pure/local computation.
- `ExpertTier::keep_hottest` (`src/core/expert_tier.cpp:2108`) — Keep hottest; in: const std::vector<int64_t>& keep; out: void ExpertTier::; effects: GPU runtime/state, allocation/free, data copy/IO, logging/formatting.
- `ExpertTier::lend` (`src/core/expert_tier.cpp:2263`) — Lend; in: uint64_t bytes; out: bool ExpertTier::; effects: allocation/free, logging/formatting, failure path.
- `ExpertTier::reclaim` (`src/core/expert_tier.cpp:2306`) — Reclaim; in: std::string& err, bool restore_lent; out: bool ExpertTier::; effects: allocation/free, filesystem, logging/formatting, mutates state.
- `ExpertTier::plan_ext` (`src/core/expert_tier.cpp:2379`) — Plan ext; in: std::string& err; out: bool ExpertTier::; effects: allocation/free, mutates state, failure path.
- `ExpertTier::replan` (`src/core/expert_tier.cpp:2399`) — Replan; in: int64_t mib, std::string& err; out: bool ExpertTier::; effects: allocation/free, filesystem, mutates state, failure path.
- `ExpertTier::grow` (`src/core/expert_tier.cpp:2427`) — Grow; in: no args; out: void ExpertTier::; effects: GPU runtime/state, data copy/IO, filesystem, logging/formatting.
- `ExpertTier::read_misses` (`src/core/expert_tier.cpp:2454`) — Read misses; in: int layer, const int32_t* ids, int k, bool* reading, std::string& err; out: bool ExpertTier::; effects: data copy/IO, mutates state, failure path.
- `ExpertTier::await_reads` (`src/core/expert_tier.cpp:2480`) — Await reads; in: std::string& err; out: bool ExpertTier::; effects: data copy/IO, concurrency.
- `ExpertTier::closed_wanted` (`src/core/expert_tier.cpp:2482`) — Closed wanted; in: uint64_t free_bytes; out: uint64_t ExpertTier::; effects: allocation/free, filesystem, mutates state.
- `ExpertTier::set_free_floor` (`src/core/expert_tier.cpp:2499`) — Set free floor; in: int64_t mib; out: void ExpertTier::; effects: allocation/free, mutates state.
- `ExpertTier::report` (`src/core/expert_tier.cpp:2501`) — Report; in: const char* tag; out: void ExpertTier::; effects: GPU runtime/state, data copy/IO, logging/formatting.
- `ExpertTier::enable_usage_prior` (`src/core/expert_tier.cpp:2531`) — Enable usage prior; in: bool on; out: void ExpertTier::; effects: mutates state.
- `ExpertTier::load_usage_prior` (`src/core/expert_tier.cpp:2540`) — Load usage prior; in: const std::string& path, std::string& err; out: bool ExpertTier::; effects: data copy/IO, filesystem, mutates state, failure path.
- `ExpertTier::save_usage_prior` (`src/core/expert_tier.cpp:2579`) — Save usage prior; in: const std::string& path, std::string& err; out: bool ExpertTier::; effects: data copy/IO, filesystem, mutates state, failure path.
- `ExpertTier::usage_prior` (`src/core/expert_tier.cpp:2619`) — Usage prior; in: int layer, int e; out: uint32_t ExpertTier::; effects: pure/local computation.
- `ExpertTier::score_with_hint` (`src/core/expert_tier.cpp:2627`) — Score with hint; in: int layer, int e, float hint_score; out: float ExpertTier::; effects: pure/local computation.

## `src/core/file_reads.cpp` (6 functions)

Verdict: reviewed line by line; 0 trivial/short functions are named individually below rather than grouped away. 
Issues: Reopen/start overwrite hazards; blob range arithmetic trusted (`file_reads.cpp:37`).

- `FileReads::open` (`src/core/file_reads.cpp:37`) — Open; in: const std::string& path, int fd, std::string& err; out: bool FileReads::; effects: allocation/free, data copy/IO, concurrency, filesystem.
- `FileReads::start` (`src/core/file_reads.cpp:58`) — Start; in: const std::vector<Blob>& blobs; out: void FileReads::; effects: data copy/IO, concurrency, mutates state.
- `FileReads::wait` (`src/core/file_reads.cpp:69`) — Wait; in: std::string& err; out: bool FileReads::; effects: data copy/IO, concurrency, mutates state, failure path.
- `FileReads::run` (`src/core/file_reads.cpp:80`) — Run; in: no args; out: void FileReads::; effects: data copy/IO, concurrency, mutates state.
- `FileReads::read_buffered` (`src/core/file_reads.cpp:95`) — Read buffered; in: const std::vector<Blob>& blobs; out: bool FileReads::; effects: data copy/IO.
- `FileReads::read_direct` (`src/core/file_reads.cpp:103`) — Read direct; in: const std::vector<Blob>& blobs; out: bool FileReads::; effects: data copy/IO, concurrency, filesystem, mutates state.

## `src/core/graph.cpp` (9 functions)

Verdict: reviewed line by line; 0 trivial/short functions are named individually below rather than grouped away. 
Issues: Capture exception leaves stream capturing; destroy failures ignored (`graph.cpp:1`).

- `basalt::core::fail` (`src/core/graph.cpp:15`) — Fills err from the CUDA runtime, naming the call that failed.; in: std::string& err, const char* what, cudaError_t e; out: bool; effects: failure path.
- `CapturedGraph::reset` (`src/core/graph.cpp:38`) — Reset; in: no args; out: void CapturedGraph::; effects: GPU runtime/state, mutates state.
- `CapturedGraph::begin` (`src/core/graph.cpp:49`) — Begin; in: void* stream, std::string& err; out: bool CapturedGraph::; effects: GPU runtime/state, filesystem, mutates state, failure path.
- `CapturedGraph::end` (`src/core/graph.cpp:56`) — End; in: void* stream, std::string& err; out: bool CapturedGraph::; effects: GPU runtime/state, concurrency, filesystem, mutates state.
- `CapturedGraph::launch` (`src/core/graph.cpp:77`) — Launch; in: void* stream, std::string& err; out: bool CapturedGraph::; effects: GPU runtime/state, failure path.
- `CapturedGraph::wait_ms` (`src/core/graph.cpp:88`) — Wait ms; in: int timeout_ms; out: bool CapturedGraph::; effects: GPU runtime/state, concurrency, failure path.
- `GraphRegistry::record` (`src/core/graph.cpp:110`) — Record; in: LayerType type, int n_tokens, const std::function<void()>& body, std::string& err; out: bool GraphRegistry::; effects: GPU runtime/state, filesystem, mutates state, failure path.
- `GraphRegistry::find` (`src/core/graph.cpp:134`) — Find; in: LayerType type, int n_tokens; out: const CapturedGraph* GraphRegistry::; effects: pure/local computation.
- `GraphRegistry::launch` (`src/core/graph.cpp:139`) — Launch; in: LayerType type, int n_tokens, int timeout_ms, std::string& err; out: bool GraphRegistry::; effects: concurrency, logging/formatting, failure path.

## `src/core/head_draws.cpp` (5 functions)

Verdict: reviewed line by line; 0 trivial/short functions are named individually below rather than grouped away. 
Issues: Negative vocab/row/count can become huge sizes (`head_draws.cpp:1`).

- `HeadDraws::device_bias` (`src/core/head_draws.cpp:8`) — Device bias; in: float*& dev, const float* host, cudaStream_t stream, std::string& err; out: bool HeadDraws::; effects: GPU runtime/state, data copy/IO, failure path.
- `HeadDraws::device_mask` (`src/core/head_draws.cpp:25`) — Device mask; in: const uint32_t* host, cudaStream_t stream, std::string& err; out: bool HeadDraws::; effects: GPU runtime/state, mutates state, failure path.
- `HeadDraws::set_bias` (`src/core/head_draws.cpp:41`) — Set bias; in: const float* host, cudaStream_t stream, std::string& err; out: bool HeadDraws::; effects: GPU runtime/state, mutates state.
- `HeadDraws::redraw` (`src/core/head_draws.cpp:47`) — Redraw; in: const HeadRows& h, int row, kernels::SamplerParams sp, const uint32_t* mask, const float* bias, bool reserv...; out: bool HeadDraws::; effects: GPU runtime/state, failure path.
- `HeadDraws::logprobs` (`src/core/head_draws.cpp:72`) — Logprobs; in: const HeadRows& h, int row0, int n, const int32_t* picks, int top, float* d_scratch, float* d_out, int32_t*...; out: HeadDraws::Logprobs HeadDraws::; effects: GPU runtime/state.

## `src/core/host_plan.cpp` (4 functions)

Verdict: reviewed line by line; 0 trivial/short functions are named individually below rather than grouped away. 
Issues: Held allocation can leak on emplace throw; host_alloc frees held block before success (`host_plan.cpp:18`).

- `basalt::core::host_plan` (`src/core/host_plan.cpp:18`) — Host plan in core; in: size_t bytes; out: bool; effects: allocation/free, data copy/IO, concurrency, mutates state.
- `basalt::core::host_alloc` (`src/core/host_plan.cpp:28`) — Host alloc in core; in: void** p, size_t bytes, unsigned flags; out: cudaError_t; effects: GPU runtime/state, allocation/free, concurrency, mutates state.
- `basalt::core::host_plan_bytes` (`src/core/host_plan.cpp:46`) — Host plan bytes in core; in: no args; out: uint64_t; effects: concurrency.
- `basalt::core::host_plan_release` (`src/core/host_plan.cpp:53`) — Host plan release in core; in: no args; out: uint64_t; effects: allocation/free, concurrency, mutates state.

## `src/core/host_range_lock.cpp` (4 functions)

Verdict: reviewed line by line; 0 trivial/short functions are named individually below rather than grouped away. 
Issues: Partial lock is reported only by byte count; page sharing remains (`host_range_lock.cpp:26`).

- `basalt::core::note_short_lock` (`src/core/host_range_lock.cpp:15`) — A short lock is not an error - the bytes stay ordinary memory - but it is the one thing that makes a parked conversation refault, so the reason the OS said no is worth reading in the log.; in: size_t asked, size_t got, const std::string& note; out: void; effects: concurrency, filesystem, logging/formatting.
- `basalt::core::lock_range` (`src/core/host_range_lock.cpp:25`) — Lock range in core; in: const void* p, size_t bytes; out: size_t; effects: pure/local computation.
- `basalt::core::unlock_range` (`src/core/host_range_lock.cpp:32`) — Unlock range in core; in: const void* p, size_t bytes; out: void; effects: pure/local computation.
- `ConversationCache::enable_default_lock` (`src/core/host_range_lock.cpp:41`) — Enable default lock; in: no args; out: void ConversationCache::; effects: data copy/IO, filesystem.

## `src/core/loader.cpp` (34 functions)

Verdict: reviewed line by line; 8 trivial/short functions are named individually below rather than grouped away. 
Issues: Staging slot event sync/record unchecked (`loader.cpp:698`).

- `basalt::core::round_up` (`src/core/loader.cpp:28`) — Round up in core; in: uint64_t v; out: uint64_t; effects: pure/local computation.
- `basalt::core::scaled` (`src/core/loader.cpp:31`) — out bytes of destination for the file bytes [0, x) of an item of bytes whose bar count is count; exact at both ends.; in: uint64_t count, uint64_t x, uint64_t bytes; out: uint64_t; effects: pure/local computation.
- `basalt::core::convert` (`src/core/loader.cpp:36`) — Convert in core; in: Conv conv, const uint8_t* src, uint64_t n, uint8_t* out; out: void; effects: data copy/IO.
- `basalt::core::conv_unit` (`src/core/loader.cpp:85`) — Conv unit in core; in: Conv c; out: uint64_t; effects: pure/local computation.
- `basalt::core::conv_out_bytes` (`src/core/loader.cpp:99`) — Conv out bytes in core; in: Conv conv, uint64_t in; out: uint64_t; effects: pure/local computation.
- `basalt::core::quantize_bf16_q8_0` (`src/core/loader.cpp:111`) — Quantize bf16 q8 0 in core; in: const uint16_t* bf16, uint64_t n, uint8_t* blocks; out: void; effects: data copy/IO.
- `basalt::core::quantize_bf16_q4_0` (`src/core/loader.cpp:128`) — Quantize bf16 q4 0 in core; in: const uint16_t* bf16, uint64_t n, uint8_t* blocks; out: void; effects: data copy/IO.
- `LoadPlan::file` (`src/core/loader.cpp:152`) — File; in: const std::string& path; out: int LoadPlan::; effects: mutates state.
- `LoadPlan::file_fd` (`src/core/loader.cpp:159`) — File fd; in: int fd; out: int LoadPlan::; effects: mutates state.
- `LoadPlan::add` (`src/core/loader.cpp:166`) — Add; in: LoadItem it; out: void LoadPlan::; effects: data copy/IO, concurrency, mutates state.
- `LoadPlan::after_reads` (`src/core/loader.cpp:184`) — After reads; in: std::function<bool(std::string&)> step; out: void LoadPlan::; effects: mutates state.
- `LoadPlan::append` (`src/core/loader.cpp:186`) — Append; in: const LoadPlan& other; out: void LoadPlan::; effects: mutates state.
- `LoadPlan::append_reusing` (`src/core/loader.cpp:197`) — Append reusing; in: const LoadPlan& other; out: void LoadPlan::; effects: data copy/IO, mutates state.
- `LoadPlan::to_host` (`src/core/loader.cpp:226`) — To host; in: const void* dev_base, uint64_t bytes, uint8_t* host; out: void LoadPlan::; effects: pure/local computation.
- `basalt::core::part_of` (`src/core/loader.cpp:237`) — Part of in core; in: const LoadItem& it; out: std::string; effects: filesystem.
- `LoadPlan::counted` (`src/core/loader.cpp:241`) — Counted; in: no args; out: uint64_t LoadPlan::; effects: pure/local computation.
- `LoadPlan::counted_by_target` (`src/core/loader.cpp:247`) — Counted by target; in: int main_card; out: std::vector<std::pair<std::string, uint64_t>> LoadPlan::; effects: mutates state.
- `basalt::core::Impl` (`src/core/loader.cpp:312`) — Impl in core; in: int t; out: void/ctor; effects: concurrency.
- `basalt::core::stream` (`src/core/loader.cpp:315`) — Stream in core; in: int wi, int d; out: DevState*; effects: GPU runtime/state, mutates state, failure path.
- `basalt::core::free_staging` (`src/core/loader.cpp:349`) — Free staging in core; in: no args; out: void; effects: allocation/free, mutates state.
- `basalt::core::release` (`src/core/loader.cpp:362`) — Release in core; in: uint8_t* p; out: void; effects: GPU runtime/state, allocation/free.
- `basalt::core::alloc` (`src/core/loader.cpp:368`) — Alloc in core; in: uint8_t*& alloc, uint8_t*& aligned, uint64_t bytes; out: bool; effects: GPU runtime/state, allocation/free, failure path.
- `basalt::core::staging` (`src/core/loader.cpp:385`) — Staging in core; in: int n, uint64_t piece, uint64_t out_piece, bool want_pinned, std::string& err; out: bool; effects: allocation/free, data copy/IO, logging/formatting, mutates state.
- `basalt::core::open` (`src/core/loader.cpp:427`) — Open in core; in: const LoadPlan::File& file, FileHandle*& out, std::string& err; out: bool; effects: filesystem, mutates state, failure path.
- `Loader::Loader` (`src/core/loader.cpp:452`) — Loader; in: int threads; out: void/ctor; effects: allocation/free, concurrency.
- `Loader::prepare` (`src/core/loader.cpp:454`) — Prepare; in: const std::vector<int>& devices, std::string& err; out: bool Loader::; effects: GPU runtime/state, data copy/IO, concurrency, failure path.
- `Loader::release_staging` (`src/core/loader.cpp:468`) — Release staging; in: no args; out: void Loader::; effects: allocation/free.
- `Loader::unbuffered` (`src/core/loader.cpp:472`) — Unbuffered; in: no args; out: bool Loader::; effects: pure/local computation.
- `Loader::staging_pinned` (`src/core/loader.cpp:473`) — Staging pinned; in: no args; out: bool Loader::; effects: pure/local computation.
- `Loader::set_fail_pinned_staging` (`src/core/loader.cpp:474`) — Set fail pinned staging; in: bool fail; out: void Loader::; effects: pure/local computation.
- `basalt::core::read_staged` (`src/core/loader.cpp:479`) — Read staged in core; in: const FileHandle& f, uint8_t* buf, uint64_t pos, uint64_t n, std::atomic<uint64_t>& buffered; out: const uint8_t*; effects: data copy/IO, concurrency, failure path.
- `basalt::core::read_direct` (`src/core/loader.cpp:499`) — Read direct in core; in: const FileHandle& f, uint8_t* dst, uint64_t pos, uint64_t n, std::atomic<uint64_t>& buffered; out: bool; effects: data copy/IO, concurrency, failure path.
- `Loader::run` (`src/core/loader.cpp:519`) — Run; in: const LoadPlan& plan, std::string& err; out: bool Loader::; effects: GPU runtime/state, allocation/free, data copy/IO, concurrency.
- `basalt::core::place_start` (`src/core/loader.cpp:801`) — Place start in core; in: Loader& loader, const LoadPlan& plan, std::string& err; out: bool; effects: GPU runtime/state.

## `src/core/model_file.cpp` (33 functions)

Verdict: reviewed line by line; 4 trivial/short functions are named individually below rather than grouped away. 
Issues: JSON/model-section validation gaps (`model_file.cpp:1`).

- `FileRange::exists` (`src/core/model_file.cpp:22`) — Exists; in: no args; out: bool FileRange::; effects: failure path.
- `FileRange::size` (`src/core/model_file.cpp:28`) — Size; in: no args; out: uint64_t FileRange::; effects: pure/local computation.
- `basalt::core::pread_direct` (`src/core/model_file.cpp:38`) — Pread direct in core; in: const std::string& path, void* dst, uint64_t n, uint64_t off; out: bool; effects: allocation/free, data copy/IO, filesystem, failure path.
- `basalt::core::read_range_at` (`src/core/model_file.cpp:68`) — Read range at in core; in: const FileRange& r, uint64_t off, void* dst, uint64_t n, std::string& err; out: bool; effects: data copy/IO, filesystem, failure path.
- `basalt::core::read_range` (`src/core/model_file.cpp:82`) — Read range in core; in: const FileRange& r, std::vector<uint8_t>& out, std::string& err; out: bool; effects: data copy/IO, filesystem, failure path.
- `Json::get` (`src/core/model_file.cpp:96`) — Get; in: const std::string& key; out: const Json* Json::; effects: pure/local computation.
- `Json::num` (`src/core/model_file.cpp:101`) — Num; in: no args; out: double Json::; effects: pure/local computation.
- `Json::i64` (`src/core/model_file.cpp:107`) — I64; in: no args; out: int64_t Json::; effects: pure/local computation.
- `basalt::core::fail` (`src/core/model_file.cpp:120`) — Fail in core; in: const char* what; out: bool; effects: failure path.
- `basalt::core::ws` (`src/core/model_file.cpp:124`) — Ws in core; in: no args; out: void; effects: pure/local computation.
- `basalt::core::utf8` (`src/core/model_file.cpp:126`) — Utf8 in core; in: std::string& s, uint32_t c; out: void; effects: filesystem.
- `basalt::core::hex4` (`src/core/model_file.cpp:136`) — Hex4 in core; in: uint32_t& v; out: bool; effects: pure/local computation.
- `basalt::core::str` (`src/core/model_file.cpp:149`) — Str in core; in: std::string& out; out: bool; effects: filesystem, mutates state, failure path.
- `basalt::core::number` (`src/core/model_file.cpp:185`) — Number in core; in: Json& v; out: bool; effects: pure/local computation.
- `basalt::core::value` (`src/core/model_file.cpp:226`) — Value in core; in: Json& v, int depth; out: bool; effects: mutates state, failure path.
- `basalt::core::parse_json` (`src/core/model_file.cpp:280`) — Parse json in core; in: const char* text, size_t n, Json& out, std::string& err; out: bool; effects: failure path.
- `ModelFile::open` (`src/core/model_file.cpp:291`) — Open; in: const std::string& path, std::string& err; out: bool ModelFile::; effects: data copy/IO, filesystem, mutates state, failure path.
- `ModelFile::find` (`src/core/model_file.cpp:342`) — Find; in: const std::string& name; out: const ModelFile::Section* ModelFile::; effects: failure path.
- `ModelFile::range` (`src/core/model_file.cpp:348`) — Range; in: const std::string& name; out: FileRange ModelFile::; effects: data copy/IO.
- `ModelFile::read` (`src/core/model_file.cpp:355`) — Read; in: const std::string& name, std::vector<uint8_t>& out, std::string& err; out: bool ModelFile::; effects: data copy/IO, failure path.
- `ModelFile::load_meta` (`src/core/model_file.cpp:363`) — Load meta; in: std::string& err; out: bool ModelFile::; effects: data copy/IO, mutates state, failure path.
- `basalt::core::meta_value` (`src/core/model_file.cpp:375`) — Meta value in core; in: const Json& j; out: MetaValue; effects: mutates state.
- `ModelFile::register_gguf_view` (`src/core/model_file.cpp:399`) — Register gguf view; in: std::string& err; out: bool ModelFile::; effects: mutates state, failure path.
- `basalt::core::model_sources` (`src/core/model_file.cpp:458`) — Model sources in core; in: const ModelFile& m, ModelSources& s; out: void; effects: pure/local computation.
- `basalt::core::hc8_table` (`src/core/model_file.cpp:477`) — Hc8 table in core; in: no args; out: std::map<std::string, Hc8Copy>&; effects: filesystem.
- `basalt::core::hc8_set_table` (`src/core/model_file.cpp:483`) — Hc8 set table in core; in: std::map<std::string, Hc8Copy> table; out: void; effects: pure/local computation.
- `basalt::core::hc8_find` (`src/core/model_file.cpp:485`) — Hc8 find in core; in: const std::string& name, int rows, int cols; out: const Hc8Copy*; effects: failure path.
- `basalt::core::hc8_read` (`src/core/model_file.cpp:491`) — Hc8 read in core; in: const FileRange& r, std::map<std::string, Hc8Copy>& out, std::string& err; out: bool; effects: data copy/IO, mutates state, failure path.
- `basalt::core::hc_fp8_table` (`src/core/model_file.cpp:531`) — Hc fp8 table in core; in: no args; out: std::map<std::string, HcFp8Copy>&; effects: filesystem.
- `basalt::core::hc_fp8_read` (`src/core/model_file.cpp:537`) — Hc fp8 read in core; in: const ModelFile& mf, std::string& err; out: bool; effects: mutates state, failure path.
- `basalt::core::hc_fp8_find` (`src/core/model_file.cpp:574`) — Hc fp8 find in core; in: const std::string& name, int rows, int cols; out: const HcFp8Copy*; effects: failure path.
- `basalt::core::hc_fp8_loaded` (`src/core/model_file.cpp:580`) — Hc fp8 loaded in core; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::hc_fp8_all` (`src/core/model_file.cpp:581`) — Hc fp8 all in core; in: no args; out: const std::map<std::string, HcFp8Copy>&; effects: pure/local computation.

## `src/core/peer_experts.cpp` (57 functions)

Verdict: reviewed line by line; 9 trivial/short functions are named individually below rather than grouped away. 
Issues: Raise releases armed kernel even when planning failed (`peer_experts.cpp:505`).

- `basalt::core::set_peer_portable` (`src/core/peer_experts.cpp:29`) — Set peer portable in core; in: bool on; out: void; effects: pure/local computation.
- `basalt::core::peer_portable` (`src/core/peer_experts.cpp:30`) — Peer portable in core; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::On` (`src/core/peer_experts.cpp:49`) — On in core; in: int dev; out: void/ctor; effects: GPU runtime/state.
- `basalt::core::act_row_bytes` (`src/core/peer_experts.cpp:54`) — Bytes of one token's activation row on the card: the q81 blocks, or the tile products' f16 / bf16 values (the wider).; in: int64_t n_embd; out: size_t; effects: pure/local computation.
- `basalt::core::tile_layer` (`src/core/peer_experts.cpp:59`) — Whether the current device runs the tile products for L: the tiles are built for Blackwell (an Ada peer keeps q81).; in: const basalt::kernels::NativeExpertLayout& L; out: bool; effects: GPU runtime/state, failure path.
- `basalt::core::tile_experts` (`src/core/peer_experts.cpp:72`) — A layer's experts for the plan block dm (device): the tile products on rows in xh, h in scratch, rows into out.; in: const basalt::kernels::NativeExpertLayout& L, int n_expert, const Meta* dm, int pairs, const void* xh, void...; out: void; effects: GPU runtime/state, filesystem.
- `basalt::core::ck` (`src/core/peer_experts.cpp:80`) — Ck in core; in: cudaError_t e, const char* what, std::string& err; out: bool; effects: failure path.
- `PeerExperts::close` (`src/core/peer_experts.cpp:90`) — Close; in: no args; out: void PeerExperts::; effects: GPU runtime/state, concurrency, filesystem, mutates state.
- `basalt::core::scratch_bytes` (`src/core/peer_experts.cpp:155`) — Scratch bytes in core; in: int64_t n_ff; out: size_t; effects: pure/local computation.
- `PeerExperts::set_min_scratch` (`src/core/peer_experts.cpp:161`) — Set min scratch; in: size_t bytes; out: void PeerExperts::; effects: pure/local computation.
- `PeerExperts::set_capacity` (`src/core/peer_experts.cpp:162`) — Set capacity; in: int64_t entries; out: void PeerExperts::; effects: pure/local computation.
- `PeerExperts::capacity` (`src/core/peer_experts.cpp:163`) — Capacity; in: no args; out: int64_t PeerExperts::; effects: pure/local computation.
- `PeerExperts::device_overhead_bytes` (`src/core/peer_experts.cpp:165`) — Device overhead bytes; in: int64_t n_embd, int64_t n_ff; out: uint64_t PeerExperts::; effects: pure/local computation.
- `PeerExperts::open` (`src/core/peer_experts.cpp:170`) — Open; in: int device, const std::vector<std::pair<int32_t, int32_t>>& ranked, const ExpertCache& primary, ExpertSourc...; out: bool PeerExperts::; effects: allocation/free, data copy/IO, filesystem, mutates state.
- `PeerExperts::slot_bytes` (`src/core/peer_experts.cpp:193`) — Slot bytes; in: int64_t layer; out: uint64_t PeerExperts::; effects: pure/local computation.
- `PeerExperts::prepare` (`src/core/peer_experts.cpp:199`) — Prepare; in: int device, ExpertSource& src, int64_t n_layers, int64_t n_expert, int64_t n_embd, int64_t n_ff, std::strin...; out: bool PeerExperts::; effects: GPU runtime/state, allocation/free, filesystem, mutates state.
- `PeerExperts::open_plain` (`src/core/peer_experts.cpp:243`) — Open plain; in: int device, int64_t n_layers, int64_t n_expert, int64_t n_embd, int64_t n_ff, float* rows, std::string& err; out: bool PeerExperts::; effects: GPU runtime/state, data copy/IO, filesystem, mutates state.
- `PeerExperts::room` (`src/core/peer_experts.cpp:280`) — Room; in: no args; out: uint64_t PeerExperts::; effects: allocation/free.
- `PeerExperts::open_slots` (`src/core/peer_experts.cpp:286`) — Open slots; in: const std::vector<int64_t>& slot_bytes, std::string& err; out: bool PeerExperts::; effects: GPU runtime/state, filesystem, failure path.
- `PeerExperts::exchange_slot` (`src/core/peer_experts.cpp:292`) — Exchange slot; in: int32_t slot, uint8_t* out, const uint8_t* in, uint64_t bytes; out: void PeerExperts::; effects: pure/local computation.
- `PeerExperts::slot_out` (`src/core/peer_experts.cpp:297`) — Slot out; in: int32_t slot, uint8_t* out, uint64_t off, uint64_t n; out: void PeerExperts::; effects: GPU runtime/state.
- `PeerExperts::slot_in` (`src/core/peer_experts.cpp:302`) — Slot in; in: int32_t slot, const uint8_t* in, uint64_t off, uint64_t n; out: void PeerExperts::; effects: GPU runtime/state.
- `PeerExperts::mark_in` (`src/core/peer_experts.cpp:307`) — Mark in; in: no args; out: int64_t PeerExperts::; effects: GPU runtime/state, mutates state, failure path.
- `PeerExperts::copies_after` (`src/core/peer_experts.cpp:314`) — Copies after; in: cudaEvent_t ev; out: void PeerExperts::; effects: GPU runtime/state.
- `PeerExperts::read_wait` (`src/core/peer_experts.cpp:319`) — Read wait; in: std::string& err; out: bool PeerExperts::; effects: GPU runtime/state, data copy/IO.
- `PeerExperts::read_until` (`src/core/peer_experts.cpp:325`) — Read until; in: int64_t m, std::string& err; out: bool PeerExperts::; effects: GPU runtime/state, data copy/IO.
- `PeerExperts::prepare_for_copy_pump` (`src/core/peer_experts.cpp:332`) — Prepare for copy pump; in: std::string& err; out: bool PeerExperts::; effects: data copy/IO, failure path.
- `PeerExperts::fill` (`src/core/peer_experts.cpp:337`) — Fill; in: const std::vector<std::pair<int32_t, int32_t>>& pick, LoadPlan& reads, std::string& err; out: bool PeerExperts::; effects: GPU runtime/state, data copy/IO, concurrency, filesystem.
- `PeerExperts::verify_fill` (`src/core/peer_experts.cpp:376`) — Verify fill; in: std::string& err; out: bool PeerExperts::; effects: failure path.
- `PeerExperts::launch` (`src/core/peer_experts.cpp:387`) — Launch; in: int64_t layer, const float* x, const int32_t* ids, int64_t n_tok, int64_t k, const int32_t* kind, std::stri...; out: bool PeerExperts::; effects: failure path.
- `PeerExperts::plan` (`src/core/peer_experts.cpp:402`) — Plan; in: int64_t layer, const int32_t* ids, int64_t n_tok, int64_t k, const int32_t* kind, int& groups, int& rows, s...; out: bool PeerExperts::; effects: mutates state.
- `basalt::core::same_kernels` (`src/core/peer_experts.cpp:448`) — Whether two layouts run the same grouped kernels.; in: const basalt::kernels::NativeExpertLayout& a, const basalt::kernels::NativeExpertLayout& b; out: bool; effects: pure/local computation.
- `PeerExperts::arm` (`src/core/peer_experts.cpp:456`) — Arm; in: const kernels::NativeExpertLayout& L, const float* x, int64_t n_tok, int64_t k, int64_t grid_groups, std::s...; out: bool PeerExperts::; effects: GPU runtime/state, data copy/IO, concurrency, mutates state.
- `PeerExperts::raise` (`src/core/peer_experts.cpp:505`) — Raise; in: int64_t layer, const int32_t* ids, const int32_t* kind, std::string& err; out: bool PeerExperts::; effects: concurrency, mutates state.
- `PeerExperts::open_scratch` (`src/core/peer_experts.cpp:518`) — Open scratch; in: int n, uint64_t bytes, std::string& err; out: bool PeerExperts::; effects: GPU runtime/state, allocation/free, filesystem, mutates state.
- `PeerExperts::fetch` (`src/core/peer_experts.cpp:533`) — Fetch; in: int64_t expert, const uint8_t* src, uint64_t bytes; out: const uint8_t* PeerExperts::; effects: GPU runtime/state, mutates state, failure path.
- `PeerExperts::fetched` (`src/core/peer_experts.cpp:544`) — Fetched; in: int64_t expert; out: bool PeerExperts::; effects: failure path.
- `PeerExperts::fetch_busy` (`src/core/peer_experts.cpp:550`) — Fetch busy; in: no args; out: bool PeerExperts::; effects: GPU runtime/state.
- `PeerExperts::plan_fetched` (`src/core/peer_experts.cpp:554`) — Plan fetched; in: const int32_t* ids, int64_t n, const int32_t* kind, std::string& err; out: bool PeerExperts::; effects: mutates state, failure path.
- `PeerExperts::run_fetched` (`src/core/peer_experts.cpp:589`) — Run fetched; in: std::string& err; out: bool PeerExperts::; effects: GPU runtime/state, data copy/IO, mutates state, failure path.
- `PeerExperts::launch_layout` (`src/core/peer_experts.cpp:611`) — Launch layout; in: int64_t layer, const kernels::NativeExpertLayout& L, const float* x, const int32_t* ids, int64_t n_tok, int...; out: bool PeerExperts::; effects: GPU runtime/state, data copy/IO, mutates state, failure path.
- `PeerExperts::idle` (`src/core/peer_experts.cpp:649`) — Idle; in: std::string& err; out: bool PeerExperts::; effects: GPU runtime/state, concurrency, mutates state, failure path.
- `PeerExperts::finish` (`src/core/peer_experts.cpp:664`) — Finish; in: float* out, std::string& err; out: bool PeerExperts::; effects: data copy/IO, mutates state, failure path.
- `PeerExperts::adapt` (`src/core/peer_experts.cpp:675`) — Adapt; in: const float* usage, const int32_t* res0, int max_swaps, std::string& err; out: bool PeerExperts::; effects: GPU runtime/state, allocation/free, data copy/IO, mutates state.
- `PeerExperts::incoming` (`src/core/peer_experts.cpp:751`) — Incoming; in: no args; out: std::vector<size_t> PeerExperts::; effects: mutates state.
- `PeerExperts::slot_stats` (`src/core/peer_experts.cpp:759`) — Slot stats; in: no args; out: PeerExperts::SlotStats PeerExperts::; effects: pure/local computation.
- `PeerExperts::reassign` (`src/core/peer_experts.cpp:774`) — Reassign; in: int64_t layer, int32_t in, int64_t lout, int32_t out, const uint8_t* blob, std::string& err; out: bool PeerExperts::; effects: GPU runtime/state, data copy/IO, mutates state, failure path.
- `PeerExperts::copy_to` (`src/core/peer_experts.cpp:806`) — Copy to; in: int64_t layer, int64_t expert, uint8_t* dst, cudaStream_t stream, std::string& err; out: bool PeerExperts::; effects: GPU runtime/state, data copy/IO, failure path.
- `PeerExperts::lend` (`src/core/peer_experts.cpp:813`) — Lend; in: int32_t first, std::vector<std::pair<int32_t, int32_t>>& lent, std::string& err; out: bool PeerExperts::; effects: mutates state, failure path.
- `PeerExperts::give_back` (`src/core/peer_experts.cpp:826`) — Give back; in: const std::vector<std::pair<int32_t, int32_t>>& lent, std::string& err; out: bool PeerExperts::; effects: GPU runtime/state, data copy/IO, failure path.
- `PeerExperts::give_back_wait` (`src/core/peer_experts.cpp:841`) — Give back wait; in: std::vector<std::pair<int32_t, int32_t>>& lent, std::string& err; out: bool PeerExperts::; effects: GPU runtime/state, mutates state, failure path.
- `PeerExperts::place` (`src/core/peer_experts.cpp:853`) — Place; in: const std::vector<std::pair<int32_t, int32_t>>& want, int64_t& moved, std::string& err; out: bool PeerExperts::; effects: GPU runtime/state, data copy/IO, mutates state, failure path.
- `PeerExperts::sleep` (`src/core/peer_experts.cpp:888`) — Sleep; in: std::string& err; out: bool PeerExperts::; effects: data copy/IO, failure path.
- `PeerExperts::wake` (`src/core/peer_experts.cpp:901`) — Wake; in: std::string& err, std::function<bool(const void*, uint64_t)> ready; out: bool PeerExperts::; effects: GPU runtime/state, data copy/IO, concurrency, mutates state.
- `PeerExperts::wake_wait` (`src/core/peer_experts.cpp:938`) — Wake wait; in: std::string& err; out: bool PeerExperts::; effects: data copy/IO, concurrency, failure path.
- `PeerExperts::issue_pending` (`src/core/peer_experts.cpp:949`) — Issue pending; in: bool wait; out: bool PeerExperts::; effects: GPU runtime/state, concurrency, logging/formatting, mutates state.
- `PeerExperts::apply_pending` (`src/core/peer_experts.cpp:983`) — Apply pending; in: bool wait; out: void PeerExperts::; effects: GPU runtime/state, concurrency, mutates state.

## `src/core/pinned.cu` (5 functions)

Verdict: reviewed line by line; 1 trivial/short functions are named individually below rather than grouped away. 
Issues: Bandwidth probe ignores most GPU errors; zero chunk can loop (`pinned.cu:1`).

- `basalt::core::fnv1a64` (`src/core/pinned.cu:21`) — Fnv1a64 in core; in: const uint8_t* p, uint64_t n, uint64_t seed; out: uint64_t; effects: pure/local computation.
- `basalt::core::uniform_bounds` (`src/core/pinned.cu:31`) — Uniform bounds in core; in: uint64_t bytes, uint64_t slice; out: std::vector<uint64_t>; effects: mutates state.
- `PinnedArena::PinnedArena` (`src/core/pinned.cu:45`) — Pinned arena; in: uint64_t bytes, uint64_t slice; out: void/ctor; effects: pure/local computation.
- `PinnedArena::PinnedArena` (`src/core/pinned.cu:49`) — Pinned arena; in: uint64_t bytes, const std::vector<uint64_t>& bounds, const std::string& shared_file, uint64_t shared_hash; out: void/ctor; effects: allocation/free, logging/formatting.
- `basalt::core::stream_bandwidth` (`src/core/pinned.cu:101`) — Stream bandwidth in core; in: const uint8_t* src, uint64_t bytes, uint64_t chunk, int iters; out: StreamStats; effects: GPU runtime/state, logging/formatting.

## `src/core/pooled_kv.cpp` (15 functions)

Verdict: reviewed line by line; 1 trivial/short functions are named individually below rather than grouped away. 
Issues: Row/cell arithmetic and partial backing state (`pooled_kv.cpp:1`).

- `basalt::core::cells_copy` (`src/core/pooled_kv.cpp:11`) — Cells copy in core; in: uint8_t* host, uint8_t* dev, size_t at, size_t n, size_t row, int64_t cs, bool to_host; out: bool; effects: GPU runtime/state, data copy/IO, failure path.
- `PooledKv::add` (`src/core/pooled_kv.cpp:73`) — Add; in: uint64_t per_cell, int64_t cells, std::string& err; out: void* PooledKv::; effects: filesystem, mutates state, failure path.
- `PooledKv::add_cells` (`src/core/pooled_kv.cpp:83`) — Add cells; in: const std::vector<uint64_t>& per_cell, int64_t cells, std::vector<void*>& at, std::string& err; out: int64_t PooledKv::; effects: filesystem, mutates state.
- `PooledKv::add_fixed` (`src/core/pooled_kv.cpp:99`) — Add fixed; in: uint64_t bytes, std::string& err; out: void* PooledKv::; effects: filesystem, mutates state, failure path.
- `basalt::core::want_bytes` (`src/core/pooled_kv.cpp:111`) — Want bytes in core; in: uint64_t per_cell, uint64_t fixed, int64_t positions, uint64_t capacity; out: uint64_t; effects: pure/local computation.
- `PooledKv::back` (`src/core/pooled_kv.cpp:116`) — Back; in: int64_t positions, SharedKvPool& shared, void* stream, bool& refused, std::string& err, uint64_t keep_free; out: bool PooledKv::; effects: allocation/free, concurrency, mutates state, failure path.
- `PooledKv::trim` (`src/core/pooled_kv.cpp:147`) — Trim; in: int64_t positions, SharedKvPool& shared; out: void PooledKv::; effects: allocation/free, concurrency, mutates state.
- `PooledKv::backing` (`src/core/pooled_kv.cpp:161`) — Backing; in: no args; out: uint64_t PooledKv::; effects: pure/local computation.
- `PooledKv::cell_backing` (`src/core/pooled_kv.cpp:167`) — Cell backing; in: no args; out: uint64_t PooledKv::; effects: pure/local computation.
- `PooledKv::fixed_bytes` (`src/core/pooled_kv.cpp:174`) — Fixed bytes; in: no args; out: uint64_t PooledKv::; effects: pure/local computation.
- `PooledKv::least_backing` (`src/core/pooled_kv.cpp:180`) — Least backing; in: no args; out: uint64_t PooledKv::; effects: pure/local computation.
- `PooledKv::growth` (`src/core/pooled_kv.cpp:186`) — Growth; in: int64_t positions; out: uint64_t PooledKv::; effects: mutates state.
- `PooledKv::usable` (`src/core/pooled_kv.cpp:192`) — Usable; in: no args; out: bool PooledKv::; effects: failure path.
- `PooledKv::out_of_memory` (`src/core/pooled_kv.cpp:198`) — Out of memory; in: no args; out: bool PooledKv::; effects: failure path.
- `PooledKv::position_bytes` (`src/core/pooled_kv.cpp:204`) — Position bytes; in: no args; out: uint64_t PooledKv::; effects: pure/local computation.

## `src/core/prompt_stage.cpp` (2 functions)

Verdict: reviewed line by line; 0 trivial/short functions are named individually below rather than grouped away. 
Issues: Log-only; hi=lo prints hi-1 (`prompt_stage.cpp:9`).

- `basalt::core::log_prompt_split` (`src/core/prompt_stage.cpp:10`) — Log prompt split in core; in: const char* area, const std::vector<PromptStage>& stages; out: void; effects: logging/formatting.
- `basalt::core::log_prompt_split_off` (`src/core/prompt_stage.cpp:21`) — Log prompt split off in core; in: const char* area, const std::string& why, bool lost; out: void; effects: logging/formatting.

## `src/core/ram_load.cpp` (24 functions)

Verdict: reviewed line by line; 2 trivial/short functions are named individually below rather than grouped away. 
Issues: Pin accounting/failure propagation and HIP host-VMM fallback (`ram_load.cpp:110`).

- `basalt::core::device_ctx_active` (`src/core/ram_load.cpp:27`) — Device ctx active in core; in: int ordinal; out: [[maybe_unused]] bool; effects: GPU runtime/state.
- `basalt::core::driver_entry` (`src/core/ram_load.cpp:39`) — Driver entry in core; in: const char* name, F& f; out: template <class F> bool; effects: failure path.
- `basalt::core::primary_ctx_fns` (`src/core/ram_load.cpp:55`) — Primary ctx fns in core; in: no args; out: [[maybe_unused]] const PrimaryCtxFns&; effects: filesystem.
- `basalt::core::device_ctx_active` (`src/core/ram_load.cpp:65`) — Device ctx active in core; in: int ordinal; out: [[maybe_unused]] bool; effects: failure path.
- `basalt::core::query_host_pin_budget` (`src/core/ram_load.cpp:76`) — Query host pin budget in core; in: uint64_t& limit, std::string& why, bool current_only; out: bool; effects: GPU runtime/state, mutates state, failure path.
- `basalt::core::host_pin_budget` (`src/core/ram_load.cpp:138`) — Host pin budget in core; in: uint64_t& limit, std::string& why; out: bool; effects: pure/local computation.
- `basalt::core::ram_pin_slices` (`src/core/ram_load.cpp:142`) — Ram pin slices in core; in: std::vector<uint64_t> starts, uint64_t end, uint64_t page, uint64_t target; out: std::vector<uint64_t>; effects: mutates state.
- `basalt::core::ram_pin_alias` (`src/core/ram_load.cpp:154`) — Ram pin alias in core; in: const std::vector<uint64_t>& starts, const std::vector<const uint8_t*>& devices, uint64_t off; out: const uint8_t*; effects: failure path.
- `basalt::core::pin_ram_bounded` (`src/core/ram_load.cpp:164`) — Pin ram bounded in core; in: void* base, uint64_t bytes, uint64_t lock_bytes, const std::vector<uint64_t>& bounds, bool mapped, const ui...; out: RamPin; effects: logging/formatting, mutates state, failure path.
- `basalt::core::pin_ram` (`src/core/ram_load.cpp:242`) — Pin ram in core; in: void* base, uint64_t register_bytes, uint64_t lock_bytes, const std::vector<uint64_t>& bounds, bool mapped,...; out: RamPin; effects: data copy/IO.
- `basalt::core::unpin_ram` (`src/core/ram_load.cpp:286`) — Unpin ram in core; in: void* base, const RamPin& p; out: void; effects: pure/local computation.
- `basalt::core::hold_ram` (`src/core/ram_load.cpp:296`) — Hold ram in core; in: void* base, uint64_t bytes, std::string& note; out: bool; effects: data copy/IO, failure path.
- `basalt::core::release_ram` (`src/core/ram_load.cpp:315`) — Release ram in core; in: void* base, uint64_t bytes; out: void; effects: pure/local computation.
- `basalt::core::held_ram_device` (`src/core/ram_load.cpp:324`) — Held ram device in core; in: const void* base; out: const uint8_t*; effects: failure path.
- `basalt::core::ram_padded` (`src/core/ram_load.cpp:336`) — Ram padded in core; in: uint64_t bytes; out: uint64_t; effects: pure/local computation.
- `basalt::core::alloc_ram` (`src/core/ram_load.cpp:341`) — Alloc ram in core; in: uint64_t bytes, bool huge; out: uint8_t*; effects: allocation/free.
- `basalt::core::pin_reaches_cma` (`src/core/ram_load.cpp:348`) — Pin reaches cma in core; in: uint64_t bytes, const platform::HostMemory& m; out: bool; effects: allocation/free, failure path.
- `basalt::core::pin_reaches_cma` (`src/core/ram_load.cpp:361`) — Pin reaches cma in core; in: uint64_t bytes; out: bool; effects: pure/local computation.
- `RamAllocation::RamAllocation` (`src/core/ram_load.cpp:369`) — Ram allocation; in: RamAllocation&& other; out: void/ctor; effects: pure/local computation.
- `RamAllocation::allocate` (`src/core/ram_load.cpp:381`) — Allocate; in: uint64_t bytes, bool pin, bool huge; out: bool RamAllocation::; effects: allocation/free, mutates state, failure path.
- `RamAllocation::reset` (`src/core/ram_load.cpp:405`) — Reset; in: no args; out: void RamAllocation::; effects: allocation/free, mutates state.
- `basalt::core::pin_ram` (`src/core/ram_load.cpp:413`) — Pin ram in core; in: const RamAllocation& allocation, const std::vector<uint64_t>& bounds, bool mapped, const uint8_t** device; out: RamPin; effects: pure/local computation.
- `basalt::core::pin_ram_spans` (`src/core/ram_load.cpp:427`) — Pin ram spans in core; in: const std::vector<RamAllocation>& allocations, bool mapped; out: std::vector<RamPin>; effects: mutates state.
- `basalt::core::pin_ram_spans` (`src/core/ram_load.cpp:442`) — Pin ram spans in core; in: const std::vector<uint8_t*>& spans, const std::vector<uint64_t>& bytes, bool mapped; out: std::vector<RamPin>; effects: pure/local computation.

## `src/core/ram_table.cpp` (5 functions)

Verdict: reviewed line by line; 2 trivial/short functions are named individually below rather than grouped away. 
Issues: Back-pages thread creation exception path (`ram_table.cpp:44`).

- `basalt::core::back_pages` (`src/core/ram_table.cpp:20`) — Back pages in core; in: uint8_t* p, uint64_t bytes; out: void; effects: concurrency, mutates state.
- `basalt::core::seconds_since` (`src/core/ram_table.cpp:36`) — Seconds since in core; in: std::chrono::steady_clock::time_point t0; out: double; effects: pure/local computation.
- `RamTable::open` (`src/core/ram_table.cpp:42`) — Open; in: const std::string& path, uint64_t offset, uint64_t bytes, const char* part, LoadPlan& plan, std::string& err; out: bool RamTable::; effects: allocation/free, data copy/IO, filesystem, logging/formatting.
- `RamTable::close` (`src/core/ram_table.cpp:102`) — Close; in: no args; out: void RamTable::; effects: allocation/free, filesystem, mutates state.
- `RamTable::device` (`src/core/ram_table.cpp:113`) — Device; in: no args; out: const uint8_t* RamTable::; effects: pure/local computation.

## `src/core/region_copy.cu` (4 functions)

Verdict: reviewed line by line; 2 trivial/short functions are named individually below rather than grouped away. 
Issues: Launch/copy status must be checked by caller paths (`region_copy.cu:1`).

- `basalt::core::region_copy_kernel` (`src/core/region_copy.cu:22`) — Region copy kernel in core; in: kThreads) region_copy_kernel(Batch b, uint8_t* packed; out: template<bool GATHER> __global__ void __launch_bounds__(kThreads); effects: concurrency.
- `basalt::core::region_copy` (`src/core/region_copy.cu:41`) — Region copy in core; in: const std::vector<DeviceRegion>& regions, uint8_t* packed, cudaStream_t stream; out: template<bool GATHER> cudaError_t; effects: GPU runtime/state, filesystem.
- `basalt::core::regions_gather` (`src/core/region_copy.cu:69`) — Regions gather in core; in: const std::vector<DeviceRegion>& regions, uint8_t* dst, cudaStream_t stream; out: cudaError_t; effects: GPU runtime/state.
- `basalt::core::regions_scatter` (`src/core/region_copy.cu:73`) — Regions scatter in core; in: const std::vector<DeviceRegion>& regions, const uint8_t* src, cudaStream_t stream; out: cudaError_t; effects: GPU runtime/state.

## `src/core/staged_copy.cpp` (7 functions)

Verdict: reviewed line by line; 1 trivial/short functions are named individually below rather than grouped away. 
Issues: Init-state and cleanup failure handling (`staged_copy.cpp:1`).

- `StagedCopy::release` (`src/core/staged_copy.cpp:13`) — Release; in: no args; out: void StagedCopy::; effects: GPU runtime/state, mutates state.
- `StagedCopy::init` (`src/core/staged_copy.cpp:43`) — Init; in: int src_dev, int dst_dev, size_t piece_bytes, std::string& err; out: bool StagedCopy::; effects: GPU runtime/state, data copy/IO, mutates state, failure path.
- `basalt::core::is_host` (`src/core/staged_copy.cpp:70`) — Is host in core; in: const void* p; out: bool; effects: failure path.
- `StagedCopy::copy` (`src/core/staged_copy.cpp:80`) — Copy; in: void* dst, const void* src, uint64_t bytes, std::string& err; out: bool StagedCopy::; effects: GPU runtime/state, data copy/IO, mutates state, failure path.
- `StagedCopy::copy_rows` (`src/core/staged_copy.cpp:130`) — Copy rows; in: void* dst, const void* src, size_t width, size_t rows, size_t src_pitch, std::string& err; out: bool StagedCopy::; effects: data copy/IO.
- `StagedCopy::copy_2d` (`src/core/staged_copy.cpp:134`) — Copy 2d; in: void* dst, size_t dst_pitch, const void* src, size_t src_pitch, size_t width, size_t rows, std::string& err; out: bool StagedCopy::; effects: GPU runtime/state, data copy/IO, mutates state, failure path.
- `StagedCopy::wait` (`src/core/staged_copy.cpp:201`) — Wait; in: std::string& err; out: bool StagedCopy::; effects: GPU runtime/state, data copy/IO, concurrency, failure path.

## `src/core/tier_reports.cpp` (4 functions)

Verdict: reviewed line by line; 0 trivial/short functions are named individually below rather than grouped away. 
Issues: Counter sums can overflow; tier pointers trusted (`tier_reports.cpp:10`).

- `basalt::core::tier_counts` (`src/core/tier_reports.cpp:9`) — Tier counts in core; in: Tiers tiers; out: model::ModelSession::ExpertCounts; effects: pure/local computation.
- `basalt::core::tier_cards` (`src/core/tier_reports.cpp:21`) — Tier cards in core; in: Tiers tiers; out: std::vector<model::ModelSession::CardExperts>; effects: mutates state.
- `basalt::core::tier_map` (`src/core/tier_reports.cpp:30`) — Tier map in core; in: Tiers tiers, int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed; out: bool; effects: mutates state.
- `basalt::core::tier_info_words` (`src/core/tier_reports.cpp:48`) — Tier info words in core; in: Tiers tiers, const std::string& kv; out: std::string; effects: pure/local computation.

## `src/core/trace_recorder.cpp` (15 functions)

Verdict: reviewed line by line; 1 trivial/short functions are named individually below rather than grouped away. 
Issues: JSON escaping, dump_now concurrency and predictable tmp name (`trace_recorder.cpp:41`).

- `basalt::core::trace::us3` (`src/core/trace_recorder.cpp:24`) — us with 3 decimals, from steady ns, printed without floating point so no value loses digits; in: uint64_t ns; out: std::string; effects: pure/local computation.
- `basalt::core::trace::dump_reason` (`src/core/trace_recorder.cpp:30`) — The reason a dump name carries (basalt-trace-<epoch ms>-<pid>-<seq>-<reason>.json), "" when it is not one.; in: const std::string& name; out: std::string; effects: pure/local computation.
- `basalt::core::trace::chrome_json` (`src/core/trace_recorder.cpp:44`) — Chrome json in trace; in: const Event* ev, size_t n, int pid, const char* reason, double window_s, uint64_t dropped; out: std::string; effects: concurrency, logging/formatting.
- `Recorder::get` (`src/core/trace_recorder.cpp:100`) — Get; in: no args; out: Recorder& Recorder::; effects: allocation/free, filesystem.
- `Recorder::clean_reason` (`src/core/trace_recorder.cpp:105`) — Clean reason; in: const char* reason; out: std::string Recorder::; effects: mutates state.
- `Recorder::start` (`src/core/trace_recorder.cpp:115`) — Start; in: double window_s, const std::string& dir, std::string& err; out: bool Recorder::; effects: allocation/free, concurrency, mutates state, failure path.
- `Recorder::stop` (`src/core/trace_recorder.cpp:152`) — Stop; in: no args; out: void Recorder::; effects: concurrency, mutates state.
- `Recorder::running` (`src/core/trace_recorder.cpp:164`) — Running; in: no args; out: bool Recorder::; effects: pure/local computation.
- `Recorder::request_dump` (`src/core/trace_recorder.cpp:166`) — Request dump; in: const char* reason; out: uint64_t Recorder::; effects: concurrency, mutates state.
- `Recorder::take_result` (`src/core/trace_recorder.cpp:178`) — Take result; in: uint64_t ticket, std::string& path, std::string& err; out: DumpState Recorder::; effects: concurrency, mutates state.
- `Recorder::dump_now` (`src/core/trace_recorder.cpp:192`) — Dump now; in: const char* reason, std::string& path, std::string& err; out: bool Recorder::; effects: data copy/IO, concurrency, mutates state, failure path.
- `Recorder::dropped` (`src/core/trace_recorder.cpp:201`) — Dropped; in: no args; out: uint64_t Recorder::; effects: pure/local computation.
- `Recorder::thread_main` (`src/core/trace_recorder.cpp:209`) — Thread main; in: no args; out: void Recorder::; effects: data copy/IO, concurrency, mutates state.
- `Recorder::drain_all` (`src/core/trace_recorder.cpp:235`) — Drain all; in: no args; out: void Recorder::; effects: mutates state.
- `Recorder::write_dump` (`src/core/trace_recorder.cpp:258`) — Write dump; in: const std::string& reason, std::string& path, std::string& err; out: void Recorder::; effects: data copy/IO, filesystem, logging/formatting, mutates state.

## `src/core/vmm.cpp` (41 functions)

Verdict: reviewed line by line; 4 trivial/short functions are named individually below rather than grouped away. 
Issues: HIP host VMM stub, current-device fallback, release failure returns success (`vmm.cpp:61`).

- `basalt::core::vmm::track_reserve` (`src/core/vmm.cpp:21`) — Track reserve in vmm; in: uint8_t* va, uint64_t bytes; out: void; effects: concurrency.
- `basalt::core::vmm::untrack_reserve` (`src/core/vmm.cpp:26`) — Untrack reserve in vmm; in: uint8_t* va; out: void; effects: concurrency, mutates state.
- `basalt::core::vmm::find_reserved_base` (`src/core/vmm.cpp:31`) — Find reserved base in vmm; in: uint8_t* va, uint64_t bytes; out: uint8_t*; effects: concurrency, failure path.
- `basalt::core::vmm::set_rw_access` (`src/core/vmm.cpp:43`) — Set rw access in vmm; in: uint8_t* va, uint64_t bytes, int dev; out: hipError_t; effects: filesystem.
- `basalt::core::vmm::current_device` (`src/core/vmm.cpp:61`) — Current device in vmm; in: no args; out: int; effects: GPU runtime/state.
- `basalt::core::vmm::device_prop` (`src/core/vmm.cpp:67`) — Device prop in vmm; in: int dev; out: hipMemAllocationProp; effects: pure/local computation.
- `basalt::core::vmm::supported` (`src/core/vmm.cpp:77`) — Supported in vmm; in: no args; out: bool; effects: GPU runtime/state, failure path.
- `basalt::core::vmm::granularity` (`src/core/vmm.cpp:91`) — Granularity in vmm; in: no args; out: uint64_t; effects: pure/local computation.
- `basalt::core::vmm::host_granularity` (`src/core/vmm.cpp:107`) — Host granularity in vmm; in: no args; out: uint64_t; effects: pure/local computation.
- `basalt::core::vmm::host_mappable` (`src/core/vmm.cpp:108`) — Host mappable in vmm; in: int; out: bool; effects: failure path.
- `basalt::core::vmm::alloc_host` (`src/core/vmm.cpp:109`) — Alloc host in vmm; in: uint64_t , uint64_t& mapped; out: uint8_t*; effects: allocation/free, failure path.
- `basalt::core::vmm::free_host` (`src/core/vmm.cpp:110`) — Free host in vmm; in: uint8_t* , uint64_t; out: void; effects: allocation/free.
- `basalt::core::vmm::reserve` (`src/core/vmm.cpp:112`) — Reserve in vmm; in: uint64_t bytes; out: uint8_t*; effects: filesystem, failure path.
- `basalt::core::vmm::release_range` (`src/core/vmm.cpp:124`) — Release range in vmm; in: uint8_t* va, uint64_t bytes; out: bool; effects: logging/formatting, failure path.
- `basalt::core::vmm::map` (`src/core/vmm.cpp:136`) — Map in vmm; in: uint8_t* va, uint64_t bytes, bool* out_of_memory; out: unsigned long long; effects: logging/formatting.
- `basalt::core::vmm::unmap` (`src/core/vmm.cpp:165`) — Unmap in vmm; in: uint8_t* va, uint64_t bytes, unsigned long long handle; out: bool; effects: filesystem, logging/formatting, failure path.
- `basalt::core::vmm::create` (`src/core/vmm.cpp:181`) — Create in vmm; in: uint64_t bytes; out: unsigned long long; effects: pure/local computation.
- `basalt::core::vmm::map_handle` (`src/core/vmm.cpp:191`) — Map handle in vmm; in: uint8_t* va, uint64_t bytes, unsigned long long handle; out: bool; effects: filesystem, logging/formatting, failure path.
- `basalt::core::vmm::unmap_only` (`src/core/vmm.cpp:207`) — Unmap only in vmm; in: uint8_t* va, uint64_t bytes; out: bool; effects: logging/formatting, failure path.
- `basalt::core::vmm::release` (`src/core/vmm.cpp:216`) — Release in vmm; in: unsigned long long handle; out: bool; effects: filesystem, logging/formatting, failure path.
- `basalt::core::vmm::entry` (`src/core/vmm.cpp:251`) — Entry in vmm; in: const char* name, F& f; out: template <class F> bool; effects: failure path.
- `basalt::core::vmm::fns` (`src/core/vmm.cpp:267`) — Fns in vmm; in: no args; out: const Fns&; effects: filesystem.
- `basalt::core::vmm::error_name` (`src/core/vmm.cpp:282`) — The driver's name for r (CUDAERROROUTOFMEMORY), or "unknown" when the driver gives none.; in: CUresult r; out: const char*; effects: pure/local computation.
- `basalt::core::vmm::current_device` (`src/core/vmm.cpp:288`) — Current device in vmm; in: no args; out: int; effects: GPU runtime/state.
- `basalt::core::vmm::device_prop` (`src/core/vmm.cpp:294`) — Device prop in vmm; in: int dev; out: CUmemAllocationProp; effects: pure/local computation.
- `basalt::core::vmm::supported` (`src/core/vmm.cpp:303`) — Supported in vmm; in: no args; out: bool; effects: pure/local computation.
- `basalt::core::vmm::granularity` (`src/core/vmm.cpp:312`) — Granularity in vmm; in: no args; out: uint64_t; effects: pure/local computation.
- `basalt::core::vmm::host_prop` (`src/core/vmm.cpp:325`) — Host prop in vmm; in: CUmemAllocationProp& prop, size_t& g; out: bool; effects: GPU runtime/state, failure path.
- `basalt::core::vmm::host_granularity` (`src/core/vmm.cpp:338`) — Host granularity in vmm; in: no args; out: uint64_t; effects: pure/local computation.
- `basalt::core::vmm::host_mappable` (`src/core/vmm.cpp:344`) — Host mappable in vmm; in: int dev; out: bool; effects: pure/local computation.
- `basalt::core::vmm::host_access` (`src/core/vmm.cpp:358`) — Host access in vmm; in: const CUmemLocation& host, int dev; out: std::vector<CUmemAccessDesc>; effects: GPU runtime/state, mutates state.
- `basalt::core::vmm::alloc_host` (`src/core/vmm.cpp:370`) — Alloc host in vmm; in: uint64_t bytes, uint64_t& mapped; out: uint8_t*; effects: allocation/free, logging/formatting, failure path.
- `basalt::core::vmm::free_host` (`src/core/vmm.cpp:414`) — Free host in vmm; in: uint8_t* ptr, uint64_t mapped; out: void; effects: allocation/free.
- `basalt::core::vmm::reserve` (`src/core/vmm.cpp:422`) — Reserve in vmm; in: uint64_t bytes; out: uint8_t*; effects: failure path.
- `basalt::core::vmm::release_range` (`src/core/vmm.cpp:429`) — Release range in vmm; in: uint8_t* va, uint64_t bytes; out: bool; effects: logging/formatting, failure path.
- `basalt::core::vmm::map` (`src/core/vmm.cpp:440`) — Map in vmm; in: uint8_t* va, uint64_t bytes, bool* out_of_memory; out: unsigned long long; effects: logging/formatting.
- `basalt::core::vmm::unmap` (`src/core/vmm.cpp:474`) — Unmap in vmm; in: uint8_t* va, uint64_t bytes, unsigned long long handle; out: bool; effects: logging/formatting, failure path.
- `basalt::core::vmm::create` (`src/core/vmm.cpp:491`) — Create in vmm; in: uint64_t bytes; out: unsigned long long; effects: pure/local computation.
- `basalt::core::vmm::map_handle` (`src/core/vmm.cpp:499`) — Map handle in vmm; in: uint8_t* va, uint64_t bytes, unsigned long long handle; out: bool; effects: failure path.
- `basalt::core::vmm::unmap_only` (`src/core/vmm.cpp:513`) — Unmap only in vmm; in: uint8_t* va, uint64_t bytes; out: bool; effects: logging/formatting, failure path.
- `basalt::core::vmm::release` (`src/core/vmm.cpp:524`) — Release in vmm; in: unsigned long long handle; out: bool; effects: logging/formatting, failure path.

## `src/core/weights.cpp` (16 functions)

Verdict: reviewed line by line; 0 trivial/short functions are named individually below rather than grouped away. 
Issues: Index validation differs between sizing and loading (`weights.cpp:1`).

- `basalt::core::add_u64` (`src/core/weights.cpp:22`) — Add u64 in core; in: uint64_t a, uint64_t b, uint64_t& out; out: bool; effects: failure path.
- `basalt::core::mul_u64` (`src/core/weights.cpp:28`) — Mul u64 in core; in: uint64_t a, uint64_t b, uint64_t& out; out: bool; effects: failure path.
- `basalt::core::align_up_u64` (`src/core/weights.cpp:34`) — Align up u64 in core; in: uint64_t v, uint64_t align, uint64_t& out; out: bool; effects: failure path.
- `basalt::core::now_ms` (`src/core/weights.cpp:40`) — Now ms in core; in: no args; out: double; effects: pure/local computation.
- `basalt::core::open` (`src/core/weights.cpp:75`) — Open in core; in: const FileRange& r, std::string& err; out: bool; effects: data copy/IO, filesystem, failure path.
- `basalt::core::next` (`src/core/weights.cpp:80`) — The next line into line (NUL-terminated, at most cap - 1 bytes); false at the end.; in: char* line, size_t cap; out: bool; effects: failure path.
- `PackFiles::from` (`src/core/weights.cpp:92`) — From; in: const ModelSources& s; out: PackFiles PackFiles::; effects: pure/local computation.
- `WeightTable::pool_bytes` (`src/core/weights.cpp:99`) — Pool bytes; in: const PackFiles& pack, uint64_t& out, std::string& err, const std::set<std::string>* skip; out: bool WeightTable::; effects: filesystem, failure path.
- `WeightTable::pool_bytes_by_layer` (`src/core/weights.cpp:134`) — Pool bytes by layer; in: const PackFiles& pack, int64_t n_layers, std::vector<uint64_t>& per_layer, uint64_t& shared, std::string& e...; out: bool WeightTable::; effects: filesystem, mutates state, failure path.
- `WeightTable::index_code_bits` (`src/core/weights.cpp:172`) — Index code bits; in: const PackFiles& pack, const std::string& name, int& code_bits, std::string& err; out: bool WeightTable::; effects: filesystem, failure path.
- `WeightTable::load` (`src/core/weights.cpp:193`) — Load; in: const PackFiles& pack, void* arena_base, uint64_t arena_bytes, std::string& err, const std::set<std::string...; out: bool WeightTable::; effects: GPU runtime/state, data copy/IO, concurrency, filesystem.
- `WeightTable::find` (`src/core/weights.cpp:472`) — Find; in: const std::string& name; out: const WeightRef* WeightTable::; effects: pure/local computation.
- `WeightTable::rebind` (`src/core/weights.cpp:477`) — Rebind; in: const std::string& name, const void* data; out: bool WeightTable::; effects: failure path.
- `WeightTable::add_fp8` (`src/core/weights.cpp:485`) — Add fp8; in: const std::string& name, int64_t ne0, int64_t ne1, const void* codes, const void* scales; out: bool WeightTable::; effects: failure path.
- `WeightTable::set_i8` (`src/core/weights.cpp:498`) — Set i8; in: const std::string& name, const void* codes, const void* scales; out: bool WeightTable::; effects: failure path.
- `WeightTable::set_native` (`src/core/weights.cpp:506`) — Set native; in: const std::string& name, const void* data, int type, void* q8_1_scratch; out: bool WeightTable::; effects: failure path.

## `src/platform/affinity_linux.hpp` (2 functions)

Verdict: reviewed line by line; 0 trivial/short functions are named individually below rather than grouped away. 
Issues: Affinity mask byte truncation when bytes not multiple of unsigned long (`affinity_linux.hpp:29`).

- `basalt::platform::detail::LinuxCpuSet` (`src/platform/affinity_linux.hpp:16`) — Linux cpu set in detail; in: int cpus; out: public:; effects: pure/local computation.
- `basalt::platform::detail::get_thread_affinity` (`src/platform/affinity_linux.hpp:30`) — Get thread affinity in detail; in: std::vector<unsigned long>& mask, std::vector<int>* cpus = nullptr; out: int; effects: data copy/IO, mutates state.

## `src/platform/cpu.cpp` (21 functions)

Verdict: reviewed line by line; 7 trivial/short functions are named individually below rather than grouped away. 
Issues: Topology record Size=0 / negative CPU hazards; Linux pin CPU_SET unchecked (`cpu.cpp:81`).

- `basalt::platform::arm_cpu_name` (`src/platform/cpu.cpp:30`) — Arm cpu name in platform; in: const std::string& cpuinfo; out: std::string; effects: filesystem, logging/formatting, mutates state.
- `basalt::platform::detail::core_owners` (`src/platform/cpu.cpp:74`) — Core owners in detail; in: const std::vector<CpuIdentity>& cpus; out: std::vector<int>; effects: concurrency, mutates state.
- `basalt::platform::detect_cpu_topology` (`src/platform/cpu.cpp:119`) — Detect cpu topology in platform; in: bool skip_first, CpuAffinity affinity; out: CpuTopology; effects: data copy/IO, concurrency, mutates state.
- `basalt::platform::cpu_info` (`src/platform/cpu.cpp:232`) — Cpu info in platform; in: no args; out: CpuInfo; effects: pure/local computation.
- `basalt::platform::cpu_l3_groups` (`src/platform/cpu.cpp:254`) — Cpu l3 groups in platform; in: no args; out: std::vector<std::vector<int>>; effects: mutates state.
- `basalt::platform::pin_thread_to_cpus` (`src/platform/cpu.cpp:277`) — Pin thread to cpus in platform; in: std::thread& th, const std::vector<int>& cpus; out: bool; effects: concurrency, filesystem, failure path.
- `basalt::platform::lower_thread_priority` (`src/platform/cpu.cpp:290`) — Lower thread priority in platform; in: no args; out: bool; effects: pure/local computation.
- `basalt::platform::current_cpu` (`src/platform/cpu.cpp:294`) — Current cpu in platform; in: no args; out: int; effects: pure/local computation.
- `basalt::platform::read_cpu_list` (`src/platform/cpu.cpp:306`) — Read cpu list in platform; in: const char* path, std::vector<char>& mark; out: bool; effects: data copy/IO, filesystem, mutates state, failure path.
- `basalt::platform::detect_cpu_topology` (`src/platform/cpu.cpp:339`) — Detect cpu topology in platform; in: bool skip_first, CpuAffinity affinity; out: CpuTopology; effects: data copy/IO, concurrency, filesystem, logging/formatting.
- `basalt::platform::cpu_info` (`src/platform/cpu.cpp:500`) — Cpu info in platform; in: no args; out: CpuInfo; effects: filesystem, mutates state.
- `basalt::platform::cpu_l3_groups` (`src/platform/cpu.cpp:533`) — Cpu l3 groups in platform; in: no args; out: std::vector<std::vector<int>>; effects: data copy/IO, filesystem, mutates state.
- `basalt::platform::pin_thread_to_cpus` (`src/platform/cpu.cpp:557`) — Pin thread to cpus in platform; in: std::thread& th, const std::vector<int>& cpus; out: bool; effects: concurrency, failure path.
- `basalt::platform::lower_thread_priority` (`src/platform/cpu.cpp:565`) — Lower thread priority in platform; in: no args; out: bool; effects: pure/local computation.
- `basalt::platform::current_cpu` (`src/platform/cpu.cpp:570`) — Current cpu in platform; in: no args; out: int; effects: pure/local computation.
- `basalt::platform::cpu_has_arm_dotprod` (`src/platform/cpu.cpp:576`) — Cpu has arm dotprod in platform; in: no args; out: bool; effects: pure/local computation.
- `basalt::platform::cpu_has_arm_i8mm` (`src/platform/cpu.cpp:577`) — Cpu has arm i8mm in platform; in: no args; out: bool; effects: failure path.
- `basalt::platform::cpu_has_arm_dotprod` (`src/platform/cpu.cpp:585`) — Cpu has arm dotprod in platform; in: no args; out: bool; effects: pure/local computation.
- `basalt::platform::cpu_has_arm_i8mm` (`src/platform/cpu.cpp:586`) — Cpu has arm i8mm in platform; in: no args; out: bool; effects: pure/local computation.
- `basalt::platform::cpu_has_arm_dotprod` (`src/platform/cpu.cpp:589`) — Cpu has arm dotprod in platform; in: no args; out: bool; effects: failure path.
- `basalt::platform::cpu_has_arm_i8mm` (`src/platform/cpu.cpp:590`) — Cpu has arm i8mm in platform; in: no args; out: bool; effects: failure path.

## `src/platform/direct_file.cpp` (27 functions)

Verdict: reviewed line by line; 7 trivial/short functions are named individually below rather than grouped away. 
Issues: Windows drain/close/submit concurrency and unbounded queue (`direct_file.cpp:103`).

- `basalt::platform::now_us` (`src/platform/direct_file.cpp:26`) — Now us in platform; in: no args; out: double; effects: pure/local computation.
- `basalt::platform::os_error_text` (`src/platform/direct_file.cpp:31`) — Os error text in platform; in: uint32_t code; out: std::string; effects: pure/local computation.
- `DirectFile::alloc_aligned` (`src/platform/direct_file.cpp:53`) — Alloc aligned; in: size_t bytes; out: void* DirectFile::; effects: allocation/free.
- `DirectFile::free_aligned` (`src/platform/direct_file.cpp:62`) — Free aligned; in: void* p; out: void DirectFile::; effects: allocation/free.
- `basalt::platform::get` (`src/platform/direct_file.cpp:90`) — Get in platform; in: no args; out: HANDLE; effects: pure/local computation.
- `basalt::platform::take` (`src/platform/direct_file.cpp:118`) — Take in platform; in: no args; out: Req*; effects: allocation/free, mutates state.
- `basalt::platform::issue` (`src/platform/direct_file.cpp:129`) — Issue in platform; in: const Pending& p; out: void; effects: allocation/free, data copy/IO, concurrency, mutates state.
- `basalt::platform::drain` (`src/platform/direct_file.cpp:153`) — Drain in platform; in: no args; out: void; effects: allocation/free, concurrency, mutates state.
- `basalt::platform::worker` (`src/platform/direct_file.cpp:175`) — Worker in platform; in: no args; out: void; effects: concurrency.
- `basalt::platform::stop_pool` (`src/platform/direct_file.cpp:188`) — Stop pool in platform; in: no args; out: void; effects: concurrency, mutates state.
- `DirectFile::DirectFile` (`src/platform/direct_file.cpp:200`) — Direct file; in: no args; out: void/ctor; effects: allocation/free.
- `DirectFile::open` (`src/platform/direct_file.cpp:207`) — Open; in: const std::string& path, std::string& err, int workers, bool mapped_elsewhere; out: bool DirectFile::; effects: filesystem, failure path.
- `DirectFile::create_rw` (`src/platform/direct_file.cpp:223`) — Create rw; in: const std::string& path, std::string& err, int workers; out: bool DirectFile::; effects: pure/local computation.
- `DirectFile::create_rw_exclusive` (`src/platform/direct_file.cpp:227`) — Create rw exclusive; in: const std::string& path, std::string& err, int workers; out: bool DirectFile::; effects: pure/local computation.
- `DirectFile::create_rw_body` (`src/platform/direct_file.cpp:234`) — Create rw body; in: const std::string& path, std::string& err, int workers, bool exclusive; out: bool DirectFile::; effects: filesystem, logging/formatting, failure path.
- `DirectFile::finish_open` (`src/platform/direct_file.cpp:284`) — Finish open; in: const std::string& path, std::string& err, int workers; out: bool DirectFile::; effects: concurrency, filesystem, mutates state, failure path.
- `DirectFile::close` (`src/platform/direct_file.cpp:310`) — Close; in: no args; out: void DirectFile::; effects: concurrency, filesystem, mutates state.
- `DirectFile::is_open` (`src/platform/direct_file.cpp:326`) — Is open; in: no args; out: bool DirectFile::; effects: pure/local computation.
- `DirectFile::bypasses_cache` (`src/platform/direct_file.cpp:327`) — Bypasses cache; in: no args; out: bool DirectFile::; effects: pure/local computation.
- `DirectFile::size` (`src/platform/direct_file.cpp:328`) — Size; in: no args; out: uint64_t DirectFile::; effects: pure/local computation.
- `DirectFile::submit` (`src/platform/direct_file.cpp:330`) — Submit; in: uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err; out: bool DirectFile::; effects: concurrency, filesystem, mutates state, failure path.
- `DirectFile::submit_batch` (`src/platform/direct_file.cpp:344`) — Submit batch; in: const ReadRequest* reqs, size_t count, std::string& err; out: size_t DirectFile::; effects: concurrency, filesystem, mutates state.
- `DirectFile::write_all` (`src/platform/direct_file.cpp:364`) — Write all; in: uint64_t offset, const void* buffer, uint64_t length, std::string& err; out: bool DirectFile::; effects: data copy/IO, filesystem, failure path.
- `DirectFile::read_all` (`src/platform/direct_file.cpp:408`) — Read all; in: uint64_t offset, void* buffer, uint64_t length, std::string& err; out: bool DirectFile::; effects: data copy/IO, filesystem, failure path.
- `DirectFile::truncate` (`src/platform/direct_file.cpp:457`) — Truncate; in: uint64_t bytes, std::string& err; out: bool DirectFile::; effects: filesystem, failure path.
- `DirectFile::wait` (`src/platform/direct_file.cpp:470`) — Wait; in: Completion* out, int max, int timeout_ms; out: int DirectFile::; effects: allocation/free, concurrency, filesystem, mutates state.
- `DirectFile::wake` (`src/platform/direct_file.cpp:519`) — Wake; in: no args; out: void DirectFile::; effects: pure/local computation.

## `src/platform/direct_file_internal.hpp` (4 functions)

Verdict: reviewed line by line; 1 trivial/short functions are named individually below rather than grouped away. 
Issues: Alignment validation does not check offset+length overflow (`direct_file_internal.hpp:25`).

- `basalt::platform::direct_file_detail::valid_workers` (`src/platform/direct_file_internal.hpp:20`) — Valid workers in direct_file_detail; in: int workers, std::string& err; out: bool; effects: failure path.
- `basalt::platform::direct_file_detail::valid_aligned_io` (`src/platform/direct_file_internal.hpp:26`) — Valid aligned io in direct_file_detail; in: uint64_t offset, const void* buffer, uint64_t length; out: bool; effects: pure/local computation.
- `basalt::platform::direct_file_detail::valid_request` (`src/platform/direct_file_internal.hpp:31`) — Valid request in direct_file_detail; in: const ReadRequest& r; out: bool; effects: pure/local computation.
- `basalt::platform::direct_file_detail::update_size` (`src/platform/direct_file_internal.hpp:35`) — Update size in direct_file_detail; in: std::atomic<uint64_t>& sz, uint64_t end_off; out: void; effects: concurrency.

## `src/platform/direct_file_posix.cpp` (30 functions)

Verdict: reviewed line by line; 6 trivial/short functions are named individually below rather than grouped away. 
Issues: io_uring submit/wait/close are not internally synchronized (`direct_file_posix.cpp:495`).

- `basalt::platform::init` (`src/platform/direct_file_posix.cpp:97`) — Init in platform; in: uint32_t entries; out: bool; effects: filesystem, failure path.
- `basalt::platform::sq_space` (`src/platform/direct_file_posix.cpp:160`) — Sq space in platform; in: no args; out: uint32_t; effects: pure/local computation.
- `basalt::platform::push_read_sqe` (`src/platform/direct_file_posix.cpp:165`) — Push read sqe in platform; in: int fd, uint32_t id; out: void; effects: data copy/IO, filesystem.
- `basalt::platform::fail` (`src/platform/direct_file_posix.cpp:182`) — Fail in platform; in: uint32_t id; out: void; effects: allocation/free, data copy/IO, mutates state.
- `basalt::platform::withdraw_pending` (`src/platform/direct_file_posix.cpp:190`) — Withdraw pending in platform; in: bool closing = false; out: void; effects: mutates state.
- `basalt::platform::submit_pending` (`src/platform/direct_file_posix.cpp:205`) — Submit pending in platform; in: no args; out: void; effects: data copy/IO, concurrency.
- `basalt::platform::drain_evfd` (`src/platform/direct_file_posix.cpp:223`) — Drain evfd in platform; in: no args; out: void; effects: data copy/IO, mutates state.
- `basalt::platform::pump_overflow` (`src/platform/direct_file_posix.cpp:234`) — Pump overflow in platform; in: int fd; out: void; effects: data copy/IO.
- `basalt::platform::reap_cqes` (`src/platform/direct_file_posix.cpp:243`) — Reap cqes in platform; in: bool no_buffering, bool closing; out: void; effects: allocation/free, data copy/IO, mutates state.
- `basalt::platform::close_ring` (`src/platform/direct_file_posix.cpp:282`) — Close ring in platform; in: bool no_buffering; out: void; effects: data copy/IO, filesystem.
- `basalt::platform::cleanup_resources` (`src/platform/direct_file_posix.cpp:297`) — Cleanup resources in platform; in: no args; out: void; effects: allocation/free, data copy/IO, concurrency, filesystem.
- `basalt::platform::worker` (`src/platform/direct_file_posix.cpp:324`) — Worker in platform; in: no args; out: void; effects: data copy/IO, concurrency, filesystem, mutates state.
- `basalt::platform::stop_pool` (`src/platform/direct_file_posix.cpp:357`) — Stop pool in platform; in: no args; out: void; effects: concurrency, mutates state.
- `DirectFile::DirectFile` (`src/platform/direct_file_posix.cpp:370`) — Direct file; in: no args; out: void/ctor; effects: allocation/free.
- `DirectFile::open` (`src/platform/direct_file_posix.cpp:373`) — Open; in: const std::string& path, std::string& err, int workers, bool mapped_elsewhere; out: bool DirectFile::; effects: data copy/IO, filesystem, failure path.
- `DirectFile::create_rw` (`src/platform/direct_file_posix.cpp:394`) — Create rw; in: const std::string& path, std::string& err, int workers; out: bool DirectFile::; effects: pure/local computation.
- `DirectFile::create_rw_exclusive` (`src/platform/direct_file_posix.cpp:398`) — Create rw exclusive; in: const std::string& path, std::string& err, int workers; out: bool DirectFile::; effects: pure/local computation.
- `DirectFile::create_rw_body` (`src/platform/direct_file_posix.cpp:404`) — Create rw body; in: const std::string& path, std::string& err, int workers, bool exclusive; out: bool DirectFile::; effects: filesystem, failure path.
- `DirectFile::finish_open` (`src/platform/direct_file_posix.cpp:431`) — Finish open; in: const std::string& path, std::string& err, int workers; out: bool DirectFile::; effects: data copy/IO, concurrency, filesystem, mutates state.
- `DirectFile::close` (`src/platform/direct_file_posix.cpp:451`) — Close; in: no args; out: void DirectFile::; effects: filesystem, mutates state.
- `DirectFile::is_open` (`src/platform/direct_file_posix.cpp:465`) — Is open; in: no args; out: bool DirectFile::; effects: pure/local computation.
- `DirectFile::bypasses_cache` (`src/platform/direct_file_posix.cpp:466`) — Bypasses cache; in: no args; out: bool DirectFile::; effects: pure/local computation.
- `DirectFile::size` (`src/platform/direct_file_posix.cpp:467`) — Size; in: no args; out: uint64_t DirectFile::; effects: pure/local computation.
- `DirectFile::submit` (`src/platform/direct_file_posix.cpp:469`) — Submit; in: uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err; out: bool DirectFile::; effects: pure/local computation.
- `DirectFile::submit_batch` (`src/platform/direct_file_posix.cpp:474`) — Submit batch; in: const ReadRequest* reqs, size_t count, std::string& err; out: size_t DirectFile::; effects: allocation/free, concurrency, filesystem, mutates state.
- `DirectFile::write_all` (`src/platform/direct_file_posix.cpp:516`) — Write all; in: uint64_t offset, const void* buffer, uint64_t length, std::string& err; out: bool DirectFile::; effects: data copy/IO, filesystem, failure path.
- `DirectFile::read_all` (`src/platform/direct_file_posix.cpp:530`) — Read all; in: uint64_t offset, void* buffer, uint64_t length, std::string& err; out: bool DirectFile::; effects: data copy/IO, filesystem, failure path.
- `DirectFile::truncate` (`src/platform/direct_file_posix.cpp:542`) — Truncate; in: uint64_t bytes, std::string& err; out: bool DirectFile::; effects: filesystem, failure path.
- `DirectFile::wake` (`src/platform/direct_file_posix.cpp:553`) — Wake; in: no args; out: void DirectFile::; effects: data copy/IO, concurrency, mutates state.
- `DirectFile::wait` (`src/platform/direct_file_posix.cpp:570`) — Wait; in: Completion* out, int max, int timeout_ms; out: int DirectFile::; effects: data copy/IO, concurrency.

## `src/platform/dynlib.cpp` (15 functions)

Verdict: reviewed line by line; 7 trivial/short functions are named individually below rather than grouped away. 
Issues: App-library search includes PATH/prefer dir; file name traversal not rejected (`dynlib.cpp:47`).

- `basalt::platform::load_nvsmi` (`src/platform/dynlib.cpp:24`) — A driver that keeps nvml.dll outside System32: its NVSMI directory under one of the program-file roots.; in: no args; out: HMODULE; effects: filesystem, failure path.
- `DynLib::open_nvml` (`src/platform/dynlib.cpp:39`) — Open nvml; in: no args; out: DynLib DynLib::; effects: filesystem, mutates state.
- `DynLib::open_app` (`src/platform/dynlib.cpp:49`) — Open app; in: const std::string& file; out: DynLib DynLib::; effects: filesystem.
- `DynLib::open_app` (`src/platform/dynlib.cpp:51`) — Open app; in: const std::string& file, const std::string& prefer_dir; out: DynLib DynLib::; effects: filesystem, mutates state.
- `DynLib::versioned_name` (`src/platform/dynlib.cpp:91`) — Versioned name; in: const char* name, int major; out: std::string DynLib::; effects: pure/local computation.
- `DynLib::path` (`src/platform/dynlib.cpp:93`) — Path; in: no args; out: std::string DynLib::; effects: mutates state.
- `DynLib::address` (`src/platform/dynlib.cpp:103`) — Address; in: const char* name; out: void* DynLib::; effects: mutates state.
- `DynLib::reset` (`src/platform/dynlib.cpp:107`) — Reset; in: no args; out: void DynLib::; effects: concurrency, mutates state.
- `DynLib::open_nvml` (`src/platform/dynlib.cpp:113`) — Open nvml; in: no args; out: DynLib DynLib::; effects: filesystem, mutates state.
- `DynLib::open_app` (`src/platform/dynlib.cpp:119`) — Open app; in: const std::string& file; out: DynLib DynLib::; effects: filesystem.
- `DynLib::open_app` (`src/platform/dynlib.cpp:121`) — Open app; in: const std::string& file, const std::string& prefer_dir; out: DynLib DynLib::; effects: filesystem, mutates state.
- `DynLib::versioned_name` (`src/platform/dynlib.cpp:132`) — Versioned name; in: const char* name, int major; out: std::string DynLib::; effects: pure/local computation.
- `DynLib::path` (`src/platform/dynlib.cpp:134`) — Path; in: no args; out: std::string DynLib::; effects: mutates state.
- `DynLib::address` (`src/platform/dynlib.cpp:140`) — Address; in: const char* name; out: void* DynLib::; effects: mutates state.
- `DynLib::reset` (`src/platform/dynlib.cpp:142`) — Reset; in: no args; out: void DynLib::; effects: mutates state.

## `src/platform/file.cpp` (59 functions)

Verdict: reviewed line by line; 20 trivial/short functions are named individually below rather than grouped away. 
Issues: Windows fd registry races, symlink/TOCTOU and offset casts (`file.cpp:1`).

- `basalt::platform::to_wide` (`src/platform/file.cpp:34`) — To wide in platform; in: const std::string& utf8; out: std::wstring; effects: filesystem.
- `basalt::platform::to_wide_path` (`src/platform/file.cpp:46`) — To wide path in platform; in: const std::string& utf8; out: std::wstring; effects: pure/local computation.
- `basalt::platform::to_utf8` (`src/platform/file.cpp:62`) — To utf8 in platform; in: const wchar_t* w; out: std::string; effects: pure/local computation.
- `basalt::platform::get` (`src/platform/file.cpp:83`) — Get in platform; in: no args; out: HANDLE; effects: pure/local computation.
- `basalt::platform::is_overlapped_fd` (`src/platform/file.cpp:90`) — Is overlapped fd in platform; in: int fd; out: bool; effects: concurrency.
- `basalt::platform::overlapped_descriptor` (`src/platform/file.cpp:98`) — The CRT owns the handle once it has a descriptor.; in: HANDLE h; out: int; effects: concurrency, mutates state, failure path.
- `basalt::platform::read_handle` (`src/platform/file.cpp:116`) — This thread's handle for reading fd, valid until the read that asked for it is done.; in: HANDLE cur; out: HANDLE; effects: data copy/IO.
- `basalt::platform::open_file_utf8` (`src/platform/file.cpp:128`) — Open file utf8 in platform; in: const std::string& path, const std::string& mode; out: std::FILE*; effects: filesystem.
- `basalt::platform::open_fd_utf8` (`src/platform/file.cpp:132`) — Open fd utf8 in platform; in: const std::string& path; out: int; effects: filesystem.
- `basalt::platform::close_fd` (`src/platform/file.cpp:138`) — Close fd in platform; in: int fd; out: void; effects: concurrency, filesystem, mutates state.
- `basalt::platform::absolute_path` (`src/platform/file.cpp:149`) — Absolute path in platform; in: const std::string& path, std::string& out; out: bool; effects: failure path.
- `basalt::platform::set_working_dir` (`src/platform/file.cpp:158`) — Set working dir in platform; in: const std::string& path; out: int; effects: pure/local computation.
- `basalt::platform::path_executable` (`src/platform/file.cpp:162`) — Path executable in platform; in: const std::string& path; out: bool; effects: pure/local computation.
- `basalt::platform::module_path` (`src/platform/file.cpp:167`) — Module path in platform; in: no args; out: std::string; effects: pure/local computation.
- `basalt::platform::temp_dir` (`src/platform/file.cpp:176`) — Temp dir in platform; in: no args; out: std::string; effects: concurrency.
- `basalt::platform::pread` (`src/platform/file.cpp:188`) — Pread in platform; in: int fd, void* dst, size_t n, uint64_t off; out: int64_t; effects: data copy/IO, filesystem, failure path.
- `basalt::platform::file_size` (`src/platform/file.cpp:222`) — File size in platform; in: const std::string& path, uint64_t& out; out: bool; effects: filesystem, failure path.
- `basalt::platform::fseek64` (`src/platform/file.cpp:233`) — Fseek64 in platform; in: std::FILE* f, int64_t off, int whence; out: int; effects: pure/local computation.
- `basalt::platform::file_fd` (`src/platform/file.cpp:237`) — File fd in platform; in: std::FILE* f; out: int; effects: pure/local computation.
- `basalt::platform::advise_dontneed` (`src/platform/file.cpp:241`) — Advise dontneed in platform; in: int fd, uint64_t off, uint64_t bytes; out: void; effects: data copy/IO.
- `basalt::platform::open_unbuffered` (`src/platform/file.cpp:247`) — Open unbuffered in platform; in: int fd; out: int; effects: filesystem, failure path.
- `basalt::platform::open_unbuffered` (`src/platform/file.cpp:254`) — Open unbuffered in platform; in: const std::string& path; out: int; effects: filesystem.
- `basalt::platform::open_write_utf8` (`src/platform/file.cpp:260`) — Open write utf8 in platform; in: const std::string& path; out: int; effects: filesystem.
- `basalt::platform::open_write_unbuffered` (`src/platform/file.cpp:264`) — Open write unbuffered in platform; in: const std::string& path; out: int; effects: data copy/IO, filesystem, failure path.
- `basalt::platform::pwrite_all` (`src/platform/file.cpp:270`) — Pwrite all in platform; in: int fd, const void* src, uint64_t n, uint64_t off; out: bool; effects: data copy/IO, failure path.
- `basalt::platform::sync_fd` (`src/platform/file.cpp:292`) — Sync fd in platform; in: int fd; out: bool; effects: failure path.
- `basalt::platform::fs_path` (`src/platform/file.cpp:299`) — Fs path in platform; in: const std::string& utf8; out: std::filesystem::path; effects: pure/local computation.
- `basalt::platform::fs_name` (`src/platform/file.cpp:300`) — Fs name in platform; in: const std::filesystem::path& p; out: std::string; effects: pure/local computation.
- `basalt::platform::make_dirs` (`src/platform/file.cpp:303`) — Make dirs in platform; in: const std::string& path; out: bool; effects: allocation/free.
- `basalt::platform::open_file_utf8` (`src/platform/file.cpp:313`) — Open file utf8 in platform; in: const std::string& path, const std::string& mode; out: std::FILE*; effects: filesystem.
- `basalt::platform::open_fd_utf8` (`src/platform/file.cpp:317`) — Open fd utf8 in platform; in: const std::string& path; out: int; effects: filesystem.
- `basalt::platform::close_fd` (`src/platform/file.cpp:321`) — Close fd in platform; in: int fd; out: void; effects: filesystem.
- `basalt::platform::absolute_path` (`src/platform/file.cpp:325`) — Absolute path in platform; in: const std::string& path, std::string& out; out: bool; effects: failure path.
- `basalt::platform::set_working_dir` (`src/platform/file.cpp:339`) — Set working dir in platform; in: const std::string& path; out: int; effects: pure/local computation.
- `basalt::platform::path_executable` (`src/platform/file.cpp:343`) — Path executable in platform; in: const std::string& path; out: bool; effects: pure/local computation.
- `basalt::platform::module_path` (`src/platform/file.cpp:347`) — Module path in platform; in: no args; out: std::string; effects: data copy/IO.
- `basalt::platform::temp_dir` (`src/platform/file.cpp:355`) — Temp dir in platform; in: no args; out: std::string; effects: pure/local computation.
- `basalt::platform::pread` (`src/platform/file.cpp:359`) — Pread in platform; in: int fd, void* dst, size_t n, uint64_t off; out: int64_t; effects: data copy/IO.
- `basalt::platform::file_size` (`src/platform/file.cpp:363`) — File size in platform; in: const std::string& path, uint64_t& out; out: bool; effects: filesystem, failure path.
- `basalt::platform::fseek64` (`src/platform/file.cpp:370`) — Fseek64 in platform; in: std::FILE* f, int64_t off, int whence; out: int; effects: pure/local computation.
- `basalt::platform::file_fd` (`src/platform/file.cpp:374`) — File fd in platform; in: std::FILE* f; out: int; effects: pure/local computation.
- `basalt::platform::advise_dontneed` (`src/platform/file.cpp:378`) — Advise dontneed in platform; in: int fd, uint64_t off, uint64_t bytes; out: void; effects: pure/local computation.
- `basalt::platform::open_unbuffered` (`src/platform/file.cpp:384`) — Open unbuffered in platform; in: int fd; out: int; effects: data copy/IO, filesystem, failure path.
- `basalt::platform::open_unbuffered` (`src/platform/file.cpp:392`) — Open unbuffered in platform; in: const std::string& path; out: int; effects: data copy/IO, filesystem.
- `basalt::platform::open_write_utf8` (`src/platform/file.cpp:398`) — Open write utf8 in platform; in: const std::string& path; out: int; effects: filesystem.
- `basalt::platform::open_write_unbuffered` (`src/platform/file.cpp:402`) — Open write unbuffered in platform; in: const std::string& path; out: int; effects: data copy/IO, filesystem.
- `basalt::platform::pwrite_all` (`src/platform/file.cpp:407`) — Pwrite all in platform; in: int fd, const void* src, uint64_t n, uint64_t off; out: bool; effects: data copy/IO, failure path.
- `basalt::platform::sync_fd` (`src/platform/file.cpp:422`) — Sync fd in platform; in: int fd; out: bool; effects: pure/local computation.
- `basalt::platform::fs_path` (`src/platform/file.cpp:427`) — Fs path in platform; in: const std::string& utf8; out: std::filesystem::path; effects: pure/local computation.
- `basalt::platform::fs_name` (`src/platform/file.cpp:428`) — Fs name in platform; in: const std::filesystem::path& p; out: std::string; effects: pure/local computation.
- `basalt::platform::make_dirs` (`src/platform/file.cpp:431`) — Make dirs in platform; in: const std::string& path; out: bool; effects: filesystem, failure path.
- `basalt::platform::list_files` (`src/platform/file.cpp:445`) — List files in platform; in: const std::string& dir, std::vector<DirFile>& out; out: bool; effects: mutates state, failure path.
- `basalt::platform::rename_replace` (`src/platform/file.cpp:466`) — Rename replace in platform; in: const std::string& from, const std::string& to; out: bool; effects: filesystem.
- `basalt::platform::remove_file` (`src/platform/file.cpp:472`) — Remove file in platform; in: const std::string& path; out: bool; effects: filesystem.
- `basalt::platform::touch_file` (`src/platform/file.cpp:478`) — Touch file in platform; in: const std::string& path; out: bool; effects: pure/local computation.
- `basalt::platform::file_time_now` (`src/platform/file.cpp:484`) — File time now in platform; in: no args; out: int64_t; effects: pure/local computation.
- `basalt::platform::disk_free_bytes` (`src/platform/file.cpp:489`) — Disk free bytes in platform; in: const std::string& path; out: uint64_t; effects: pure/local computation.
- `basalt::platform::pread_all` (`src/platform/file.cpp:495`) — Pread all in platform; in: int fd, void* dst, uint64_t n, uint64_t off; out: bool; effects: data copy/IO, failure path.
- `basalt::platform::install_root` (`src/platform/file.cpp:513`) — Install root in platform; in: no args; out: std::string; effects: pure/local computation.

## `src/platform/mapped_file.cpp` (10 functions)

Verdict: reviewed line by line; 2 trivial/short functions are named individually below rather than grouped away. 
Issues: Windows whole-file map and silent prefetch/release no-ops (`mapped_file.cpp:20`).

- `MappedFile::open_ro` (`src/platform/mapped_file.cpp:19`) — Open ro; in: const std::string& path, std::string* err, const MapOptions& opt; out: std::optional<MappedFile> MappedFile::; effects: filesystem, mutates state, failure path.
- `MappedFile::reset` (`src/platform/mapped_file.cpp:64`) — Reset; in: no args; out: void MappedFile::; effects: mutates state.
- `MappedFile::prefetch` (`src/platform/mapped_file.cpp:71`) — Prefetch; in: uint64_t, uint64_t; out: void MappedFile::; effects: data copy/IO.
- `MappedFile::release` (`src/platform/mapped_file.cpp:73`) — Release; in: uint64_t, uint64_t; out: uint64_t MappedFile::; effects: pure/local computation.
- `basalt::platform::lock_view` (`src/platform/mapped_file.cpp:75`) — Lock view in platform; in: void* p, uint64_t bytes, const LockProgress& progress; out: LockResult; effects: pure/local computation.
- `MappedFile::open_ro` (`src/platform/mapped_file.cpp:84`) — Open ro; in: const std::string& path, std::string* err, const MapOptions& opt; out: std::optional<MappedFile> MappedFile::; effects: filesystem, mutates state, failure path.
- `MappedFile::reset` (`src/platform/mapped_file.cpp:131`) — Reset; in: no args; out: void MappedFile::; effects: mutates state.
- `MappedFile::prefetch` (`src/platform/mapped_file.cpp:138`) — Prefetch; in: uint64_t off, uint64_t len; out: void MappedFile::; effects: mutates state.
- `MappedFile::release` (`src/platform/mapped_file.cpp:155`) — Release; in: uint64_t off, uint64_t len; out: uint64_t MappedFile::; effects: mutates state.
- `basalt::platform::lock_view` (`src/platform/mapped_file.cpp:172`) — Lock view in platform; in: void* p, uint64_t bytes, const LockProgress& progress; out: LockResult; effects: pure/local computation.

## `src/platform/memory.cpp` (94 functions)

Verdict: reviewed line by line; 17 trivial/short functions are named individually below rather than grouped away. 
Issues: Shared arena race/permissions, lock page-sharing, cgroup parsing and watchdog hard exit (`memory.cpp:1`).

- `basalt::platform::enable_privilege` (`src/platform/memory.cpp:45`) — Enables one privilege in this process's token.; in: LPCWSTR name; out: void; effects: pure/local computation.
- `basalt::platform::working_set_quota` (`src/platform/memory.cpp:72`) — Working set quota in platform; in: no args; out: WorkingSetQuota&; effects: allocation/free, filesystem.
- `basalt::platform::apply_working_set` (`src/platform/memory.cpp:81`) — Sets the process minimum the ledger says is due.; in: WorkingSetQuota& q, uint64_t previous; out: std::string; effects: pure/local computation.
- `basalt::platform::hold_working_set` (`src/platform/memory.cpp:93`) — Makes room in the minimum for bytes about to be locked.; in: uint64_t bytes; out: std::string; effects: data copy/IO, concurrency.
- `basalt::platform::release_working_set` (`src/platform/memory.cpp:111`) — Gives back the room of bytes that were reserved by holdworkingset or locked since.; in: uint64_t bytes; out: void; effects: concurrency.
- `basalt::platform::lock_resident` (`src/platform/memory.cpp:122`) — Lock resident in platform; in: void* p, uint64_t bytes, const LockProgress& progress; out: LockResult; effects: pure/local computation.
- `basalt::platform::unlock_resident` (`src/platform/memory.cpp:190`) — Unlock resident in platform; in: void* p, uint64_t bytes; out: void; effects: pure/local computation.
- `basalt::platform::total_physical_memory` (`src/platform/memory.cpp:202`) — Total physical memory in platform; in: no args; out: uint64_t; effects: pure/local computation.
- `basalt::platform::less_cma` (`src/platform/memory.cpp:215`) — Less cma in platform; in: uint64_t avail, uint64_t cma_free, uint64_t cma_total; out: uint64_t; effects: pure/local computation.
- `basalt::platform::memory_status` (`src/platform/memory.cpp:224`) — The two figures the sizing reads, from one query: available and total physical RAM in bytes.; in: uint64_t& avail, uint64_t& total; out: void; effects: pure/local computation.
- `basalt::platform::os_available_memory` (`src/platform/memory.cpp:233`) — Os available memory in platform; in: no args; out: uint64_t; effects: pure/local computation.
- `basalt::platform::os_pinnable_memory` (`src/platform/memory.cpp:238`) — Os pinnable memory in platform; in: no args; out: uint64_t; effects: pure/local computation.
- `basalt::platform::meminfo_bytes` (`src/platform/memory.cpp:243`) — Meminfo bytes in platform; in: const char* key; out: uint64_t; effects: filesystem.
- `basalt::platform::os_available_memory` (`src/platform/memory.cpp:253`) — Os available memory in platform; in: no args; out: uint64_t; effects: pure/local computation.
- `basalt::platform::os_pinnable_memory` (`src/platform/memory.cpp:254`) — Os pinnable memory in platform; in: no args; out: uint64_t; effects: pure/local computation.
- `basalt::platform::read_cgroup_memory_stat` (`src/platform/memory.cpp:262`) — Read cgroup memory stat in platform; in: const std::filesystem::path& path, uint64_t current, CgroupMemoryStat& stat; out: bool; effects: data copy/IO, filesystem, failure path.
- `basalt::platform::read_cgroup_v1_memory_stat` (`src/platform/memory.cpp:273`) — Read cgroup v1 memory stat in platform; in: const std::filesystem::path& path, uint64_t usage, CgroupMemoryStat& stat; out: bool; effects: data copy/IO, filesystem, failure path.
- `basalt::platform::parse_cgroup_memory_stat` (`src/platform/memory.cpp:294`) — Parse cgroup memory stat in platform; in: const std::string& text, uint64_t current, CgroupMemoryStat& stat; out: bool; effects: filesystem, failure path.
- `basalt::platform::cgroup_available_bytes` (`src/platform/memory.cpp:325`) — Cgroup available bytes in platform; in: uint64_t limit, const CgroupMemoryStat& stat, uint64_t& bytes; out: bool; effects: allocation/free, data copy/IO, filesystem, failure path.
- `basalt::platform::limited_by` (`src/platform/memory.cpp:353`) — Limited by in platform; in: uint64_t room, uint64_t available, const char* metric, const std::filesystem::path& path; out: void; effects: pure/local computation.
- `basalt::platform::read_host_available_memory` (`src/platform/memory.cpp:360`) — Read host available memory in platform; in: HostMemory& m, const std::string& meminfo_arg, const std::string& self_cgroup_arg, const std::string& cgrou...; out: bool; effects: allocation/free, data copy/IO, filesystem, failure path.
- `basalt::platform::sample_available_memory` (`src/platform/memory.cpp:485`) — Sample available memory in platform; in: LoadMemorySample* sample = nullptr; out: uint64_t; effects: data copy/IO.
- `basalt::platform::host_available_memory` (`src/platform/memory.cpp:494`) — Host available memory in platform; in: HostMemory& m, const std::string& meminfo_arg, const std::string& self_cgroup_arg, const std::string& cgrou...; out: bool; effects: data copy/IO.
- `basalt::platform::cgroup_vram_available` (`src/platform/memory.cpp:499`) — Cgroup vram available in platform; in: std::string_view pci, const std::string& self_cgroup, const std::string& cgroup_root; out: std::optional<uint64_t>; effects: filesystem, failure path.
- `basalt::platform::available_memory` (`src/platform/memory.cpp:541`) — Available memory in platform; in: no args; out: uint64_t; effects: pure/local computation.
- `basalt::platform::pinnable_memory` (`src/platform/memory.cpp:543`) — Pinnable memory in platform; in: no args; out: uint64_t; effects: pure/local computation.
- `basalt::platform::ram_reserve` (`src/platform/memory.cpp:552`) — Ram reserve in platform; in: no args; out: uint64_t; effects: pure/local computation.
- `basalt::platform::set_ram_reserve` (`src/platform/memory.cpp:554`) — Set ram reserve in platform; in: uint64_t bytes; out: void; effects: pure/local computation.
- `basalt::platform::ram_budget` (`src/platform/memory.cpp:556`) — Ram budget in platform; in: bool* known, bool pinned; out: uint64_t; effects: data copy/IO.
- `basalt::platform::start` (`src/platform/memory.cpp:579`) — Start in platform; in: uint64_t floor_bytes; out: void; effects: concurrency, logging/formatting.
- `basalt::platform::shutdown` (`src/platform/memory.cpp:614`) — Shutdown in platform; in: no args; out: void; effects: concurrency.
- `basalt::platform::memory_watchdog` (`src/platform/memory.cpp:628`) — Memory watchdog in platform; in: no args; out: MemoryWatchdog&; effects: filesystem.
- `basalt::platform::ram_exhausted_message` (`src/platform/memory.cpp:634`) — Ram exhausted message in platform; in: uint64_t avail, bool resident, uint64_t copy_bytes, uint64_t reserve; out: std::string; effects: allocation/free, data copy/IO, logging/formatting.
- `basalt::platform::watch_resident_ram` (`src/platform/memory.cpp:654`) — Watch resident ram in platform; in: bool resident, uint64_t copy_bytes; out: void; effects: data copy/IO.
- `basalt::platform::start_memory_watchdog` (`src/platform/memory.cpp:659`) — Start memory watchdog in platform; in: uint64_t floor_bytes; out: void; effects: pure/local computation.
- `basalt::platform::stop_memory_watchdog` (`src/platform/memory.cpp:661`) — Stop memory watchdog in platform; in: no args; out: void; effects: pure/local computation.
- `basalt::platform::parse_memory_stalls` (`src/platform/memory.cpp:663`) — Parse memory stalls in platform; in: const std::string& text; out: MemoryStalls; effects: pure/local computation.
- `basalt::platform::memory_stalls` (`src/platform/memory.cpp:682`) — Memory stalls in platform; in: no args; out: MemoryStalls; effects: filesystem.
- `basalt::platform::ram_stop_message` (`src/platform/memory.cpp:694`) — Ram stop message in platform; in: uint64_t avail, uint64_t floor, uint64_t hard, const MemoryStalls& stalls, uint64_t others, uint64_t own; out: std::string; effects: allocation/free, data copy/IO, logging/formatting.
- `basalt::platform::release_free_heap` (`src/platform/memory.cpp:717`) — Release free heap in platform; in: no args; out: void; effects: allocation/free.
- `basalt::platform::guard_judge` (`src/platform/memory.cpp:739`) — Guard judge in platform; in: uint64_t avail; out: void; effects: allocation/free, data copy/IO, concurrency, logging/formatting.
- `basalt::platform::reclaim_view_now` (`src/platform/memory.cpp:779`) — Reclaim view now in platform; in: no args; out: void; effects: concurrency.
- `basalt::platform::ram_guard_reclaim_view` (`src/platform/memory.cpp:796`) — Ram guard reclaim view in platform; in: const void* base, uint64_t bytes; out: void; effects: concurrency.
- `basalt::platform::ram_guard_reclaim_now` (`src/platform/memory.cpp:806`) — Ram guard reclaim now in platform; in: no args; out: void; effects: pure/local computation.
- `basalt::platform::start_ram_guard` (`src/platform/memory.cpp:812`) — Start ram guard in platform; in: uint64_t floor_bytes; out: void; effects: allocation/free, data copy/IO, concurrency, logging/formatting.
- `basalt::platform::ram_guard_level` (`src/platform/memory.cpp:857`) — Ram guard level in platform; in: uint64_t* avail, uint64_t* floor, MemoryStalls* stalls; out: RamLevel; effects: concurrency.
- `basalt::platform::ram_guard_drops` (`src/platform/memory.cpp:867`) — Ram guard drops in platform; in: no args; out: uint64_t; effects: pure/local computation.
- `basalt::platform::ram_guard_pause` (`src/platform/memory.cpp:869`) — Ram guard pause in platform; in: bool paused; out: void; effects: concurrency.
- `basalt::platform::page_bytes` (`src/platform/memory.cpp:888`) — The page size, so a prefetch window starts on a page boundary.; in: no args; out: uintptr_t; effects: filesystem.
- `basalt::platform::read_ahead_enabled` (`src/platform/memory.cpp:898`) — Read ahead enabled in platform; in: no args; out: bool; effects: data copy/IO.
- `basalt::platform::advise_willneed` (`src/platform/memory.cpp:900`) — Advise willneed in platform; in: const void* p, uint64_t bytes; out: void; effects: pure/local computation.
- `basalt::platform::advise_willneed` (`src/platform/memory.cpp:905`) — Advise willneed in platform; in: const void* const* addrs, const uint64_t* sizes, size_t n; out: void; effects: data copy/IO, mutates state.
- `basalt::platform::advise_willneed` (`src/platform/memory.cpp:933`) — Advise willneed in platform; in: int fd, uint64_t offset, uint64_t bytes; out: void; effects: data copy/IO, filesystem.
- `basalt::platform::read_ahead_enabled` (`src/platform/memory.cpp:946`) — Read ahead enabled in platform; in: no args; out: bool; effects: data copy/IO.
- `basalt::platform::advise_willneed` (`src/platform/memory.cpp:948`) — Advise willneed in platform; in: const void* p, uint64_t bytes; out: void; effects: data copy/IO.
- `basalt::platform::advise_willneed` (`src/platform/memory.cpp:956`) — Advise willneed in platform; in: const void* const* addrs, const uint64_t* sizes, size_t n; out: void; effects: data copy/IO.
- `basalt::platform::advise_willneed` (`src/platform/memory.cpp:961`) — Advise willneed in platform; in: int fd, uint64_t offset, uint64_t bytes; out: void; effects: data copy/IO.
- `basalt::platform::alloc_aligned` (`src/platform/memory.cpp:968`) — Alloc aligned in platform; in: size_t bytes, size_t alignment; out: void*; effects: allocation/free, failure path.
- `basalt::platform::free_aligned` (`src/platform/memory.cpp:979`) — Free aligned in platform; in: void* p; out: void; effects: allocation/free.
- `basalt::platform::thp_defrag_mode` (`src/platform/memory.cpp:988`) — Thp defrag mode in platform; in: std::string_view line; out: std::string; effects: filesystem.
- `basalt::platform::thp_defrag_stalls` (`src/platform/memory.cpp:996`) — Thp defrag stalls in platform; in: std::string_view mode; out: bool; effects: allocation/free.
- `basalt::platform::thp_default_faults_stall` (`src/platform/memory.cpp:1002`) — Thp default faults stall in platform; in: std::string_view enabled, std::string_view defrag; out: bool; effects: pure/local computation.
- `basalt::platform::thp_ready_huge_bytes` (`src/platform/memory.cpp:1006`) — Thp ready huge bytes in platform; in: std::string_view buddyinfo, uint64_t page_size, uint64_t huge_size; out: uint64_t; effects: mutates state.
- `basalt::platform::thp_safe_huge_bytes` (`src/platform/memory.cpp:1085`) — Thp safe huge bytes in platform; in: const ThpBudgetInput& in; out: uint64_t; effects: allocation/free, data copy/IO.
- `ThpBudgetTracker::reserve` (`src/platform/memory.cpp:1112`) — Reserve; in: ThpBudgetInput in, uint64_t rss_bytes, uint64_t vsize_bytes; out: uint64_t ThpBudgetTracker::; effects: pure/local computation.
- `ThpBudgetTracker::release` (`src/platform/memory.cpp:1136`) — Release; in: uint64_t bytes; out: void ThpBudgetTracker::; effects: pure/local computation.
- `basalt::platform::read_thp_mode_file` (`src/platform/memory.cpp:1150`) — Read thp mode file in platform; in: const char* path; out: std::string; effects: data copy/IO, filesystem.
- `basalt::platform::read_thp_pmd_size` (`src/platform/memory.cpp:1160`) — Read thp pmd size in platform; in: no args; out: uint64_t; effects: data copy/IO, filesystem.
- `basalt::platform::thp_policy` (`src/platform/memory.cpp:1169`) — Thp policy in platform; in: no args; out: const ThpPolicy&; effects: data copy/IO, filesystem.
- `basalt::platform::read_self_statm` (`src/platform/memory.cpp:1182`) — Read self statm in platform; in: uint64_t page_size, uint64_t& rss_bytes, uint64_t& vsize_bytes; out: void; effects: data copy/IO, filesystem.
- `basalt::platform::read_buddyinfo_ready_huge` (`src/platform/memory.cpp:1193`) — Read buddyinfo ready huge in platform; in: uint64_t page_size, uint64_t huge_size; out: uint64_t; effects: data copy/IO, filesystem.
- `basalt::platform::apply_thp_advice` (`src/platform/memory.cpp:1211`) — Apply thp advice in platform; in: void* p, uint64_t bytes; out: ThpAdviceResult; effects: allocation/free, data copy/IO, concurrency.
- `basalt::platform::hugepage_hint_withheld` (`src/platform/memory.cpp:1264`) — Hugepage hint withheld in platform; in: no args; out: bool; effects: failure path.
- `basalt::platform::collapse_hugepages` (`src/platform/memory.cpp:1272`) — Collapse hugepages in platform; in: void* p, uint64_t bytes; out: Collapse; effects: pure/local computation.
- `basalt::platform::advise_hugepages` (`src/platform/memory.cpp:1292`) — Advise hugepages in platform; in: void* p, uint64_t bytes; out: void; effects: pure/local computation.
- `basalt::platform::advise_no_hugepages` (`src/platform/memory.cpp:1303`) — Advise no hugepages in platform; in: void* p, uint64_t bytes; out: void; effects: pure/local computation.
- `basalt::platform::drop_mapped_view` (`src/platform/memory.cpp:1312`) — Drop mapped view in platform; in: const void* base, uint64_t view_bytes, uint64_t off, uint64_t bytes; out: bool; effects: data copy/IO, concurrency, failure path.
- `basalt::platform::commit_headroom_note` (`src/platform/memory.cpp:1351`) — Commit headroom note in platform; in: no args; out: std::string; effects: pure/local computation.
- `basalt::platform::available_commit` (`src/platform/memory.cpp:1352`) — Available commit in platform; in: no args; out: std::optional<uint64_t>; effects: failure path.
- `basalt::platform::gib_size` (`src/platform/memory.cpp:1358`) — Gib size in platform; in: uint64_t bytes; out: std::string; effects: logging/formatting.
- `basalt::platform::commit_headroom_note` (`src/platform/memory.cpp:1368`) — Commit headroom note in platform; in: no args; out: std::string; effects: allocation/free.
- `basalt::platform::available_commit` (`src/platform/memory.cpp:1377`) — Available commit in platform; in: no args; out: std::optional<uint64_t>; effects: failure path.
- `basalt::platform::alloc_region_raw` (`src/platform/memory.cpp:1385`) — Alloc region raw in platform; in: uint64_t bytes, RegionBacking& got, std::string& note, const std::string& shared_file, uint64_t shared_hash...; out: void*; effects: allocation/free, filesystem, failure path.
- `basalt::platform::free_region` (`src/platform/memory.cpp:1453`) — Free region in platform; in: void* p, uint64_t bytes; out: void; effects: allocation/free.
- `basalt::platform::pin_budget` (`src/platform/memory.cpp:1459`) — Pin budget in platform; in: uint64_t& limit, std::string& why, const char* luid, uint32_t node_mask, bool shared_mapping; out: bool; effects: allocation/free, logging/formatting, mutates state, failure path.
- `basalt::platform::pwrite_all` (`src/platform/memory.cpp:1528`) — Pwrite all in platform; in: int fd, const void* buf, size_t n, off_t off, int& err_out; out: bool; effects: data copy/IO, failure path.
- `basalt::platform::pread_exact` (`src/platform/memory.cpp:1547`) — Pread exact in platform; in: int fd, void* buf, size_t n, off_t off; out: bool; effects: data copy/IO, failure path.
- `basalt::platform::alloc_region_raw` (`src/platform/memory.cpp:1563`) — Alloc region raw in platform; in: uint64_t bytes, RegionBacking& got, std::string& note, const std::string& shared_file, uint64_t shared_hash...; out: void*; effects: allocation/free, data copy/IO, filesystem, logging/formatting.
- `basalt::platform::free_region` (`src/platform/memory.cpp:1740`) — Free region in platform; in: void* p, uint64_t bytes; out: void; effects: allocation/free.
- `basalt::platform::pin_budget` (`src/platform/memory.cpp:1745`) — Pin budget in platform; in: uint64_t&, std::string&, const char*, uint32_t, bool; out: bool; effects: failure path.
- `basalt::platform::alloc_region` (`src/platform/memory.cpp:1748`) — Alloc region in platform; in: uint64_t bytes, RegionBacking& got, std::string& note, const std::string& shared_file, uint64_t shared_hash...; out: void*; effects: allocation/free.
- `basalt::platform::system_page_size` (`src/platform/memory.cpp:1759`) — System page size in platform; in: no args; out: uint64_t; effects: pure/local computation.
- `basalt::platform::reserve_noaccess` (`src/platform/memory.cpp:1768`) — Reserve noaccess in platform; in: void* addr, size_t bytes; out: void*; effects: failure path.
- `basalt::platform::release_noaccess` (`src/platform/memory.cpp:1778`) — Release noaccess in platform; in: void* addr; out: void; effects: pure/local computation.

## `src/platform/process.cpp` (38 functions)

Verdict: reviewed line by line; 4 trivial/short functions are named individually below rather than grouped away. 
Issues: Stop-child global race; terminate only direct child (`process.cpp:396`).

- `basalt::platform::quote_arg` (`src/platform/process.cpp:36`) — Quote arg in platform; in: const std::string& s; out: std::string; effects: pure/local computation.
- `basalt::platform::replacement_interrupt` (`src/platform/process.cpp:58`) — Replacement interrupt in platform; in: DWORD event; out: BOOL WINAPI; effects: pure/local computation.
- `basalt::platform::command_line` (`src/platform/process.cpp:61`) — The command line CreateProcessW wants: UTF-16, in a buffer it is allowed to write into.; in: const std::vector<std::string>& argv; out: std::vector<wchar_t>; effects: mutates state.
- `basalt::platform::kill_on_close_job` (`src/platform/process.cpp:78`) — One job for every child this process starts, set to kill its members when the last handle to it closes (when this process ends, however it ends): a child's own children belong to it too, so a killed or crashed launcher leaves no engine or s; in: no args; out: HANDLE; effects: filesystem.
- `basalt::platform::start` (`src/platform/process.cpp:96`) — Starts the child and hands back its handle.; in: const std::vector<std::string>& argv, const HANDLE* std_handles = nullptr; out: HANDLE; effects: failure path.
- `basalt::platform::c_argv` (`src/platform/process.cpp:122`) — argv as the exec and spawn calls want it: writable elements, terminated by a null.; in: std::vector<std::string>& args; out: std::vector<char*>; effects: mutates state.
- `basalt::platform::exited` (`src/platform/process.cpp:130`) — Exited in platform; in: int status; out: int; effects: filesystem, failure path.
- `basalt::platform::spawn_piped` (`src/platform/process.cpp:138`) — Spawn piped in platform; in: const std::vector<std::string>& argv, const std::string& stderr_path, PipedChild& out, std::string& err; out: bool; effects: data copy/IO, filesystem, failure path.
- `basalt::platform::pipe_write_all` (`src/platform/process.cpp:270`) — Pipe write all in platform; in: int fd, const void* data, size_t n; out: bool; effects: data copy/IO, failure path.
- `basalt::platform::pipe_read` (`src/platform/process.cpp:291`) — Pipe read in platform; in: int fd, void* dst, size_t n; out: int64_t; effects: data copy/IO, failure path.
- `basalt::platform::pipe_wait_readable` (`src/platform/process.cpp:306`) — Pipe wait readable in platform; in: int fd, int timeout_ms; out: bool; effects: data copy/IO, concurrency, failure path.
- `basalt::platform::child_wait` (`src/platform/process.cpp:350`) — Child wait in platform; in: Child& c, int timeout_ms; out: int; effects: concurrency, filesystem, failure path.
- `basalt::platform::child_terminate` (`src/platform/process.cpp:381`) — Child terminate in platform; in: Child& c; out: void; effects: pure/local computation.
- `basalt::platform::child_close` (`src/platform/process.cpp:389`) — Child close in platform; in: Child& c; out: void; effects: pure/local computation.
- `basalt::platform::hard_exit` (`src/platform/process.cpp:397`) — Hard exit in platform; in: int code; out: [[noreturn]] void; effects: filesystem.
- `basalt::platform::on_stop_signal` (`src/platform/process.cpp:409`) — On stop signal in platform; in: int; out: void; effects: concurrency.
- `basalt::platform::set_stop_child` (`src/platform/process.cpp:416`) — Set stop child in platform; in: const Child& c; out: void; effects: pure/local computation.
- `basalt::platform::clear_stop_child` (`src/platform/process.cpp:417`) — Clear stop child in platform; in: no args; out: void; effects: pure/local computation.
- `basalt::platform::install_child_stop_signals` (`src/platform/process.cpp:419`) — Install child stop signals in platform; in: no args; out: void; effects: pure/local computation.
- `basalt::platform::ignore_broken_pipe` (`src/platform/process.cpp:424`) — Ignore broken pipe in platform; in: no args; out: void; effects: pure/local computation.
- `basalt::platform::putc` (`src/platform/process.cpp:437`) — Putc in platform; in: char c; out: void; effects: pure/local computation.
- `basalt::platform::puts` (`src/platform/process.cpp:440`) — Puts in platform; in: const char* s; out: void; effects: pure/local computation.
- `basalt::platform::put_u64` (`src/platform/process.cpp:444`) — Put u64 in platform; in: uint64_t v; out: void; effects: pure/local computation.
- `basalt::platform::put_i64` (`src/platform/process.cpp:453`) — Put i64 in platform; in: int64_t v; out: void; effects: pure/local computation.
- `basalt::platform::put_hex` (`src/platform/process.cpp:461`) — Put hex in platform; in: uint64_t v, int min_digits = 1; out: void; effects: filesystem.
- `basalt::platform::append_crash_stage` (`src/platform/process.cpp:476`) — Append crash stage in platform; in: CrashBuf& b, bool with_memory; out: void; effects: allocation/free.
- `basalt::platform::write_crash_line` (`src/platform/process.cpp:503`) — Write crash line in platform; in: const CrashBuf& b; out: void; effects: data copy/IO.
- `basalt::platform::write_crash_backtrace` (`src/platform/process.cpp:516`) — Write crash backtrace in platform; in: no args; out: void; effects: data copy/IO.
- `basalt::platform::on_terminate` (`src/platform/process.cpp:536`) — On terminate in platform; in: no args; out: void; effects: data copy/IO.
- `basalt::platform::win_exception_name` (`src/platform/process.cpp:558`) — Win exception name in platform; in: DWORD code; out: const char*; effects: pure/local computation.
- `basalt::platform::on_win_exception` (`src/platform/process.cpp:572`) — On win exception in platform; in: EXCEPTION_POINTERS* ep; out: LONG WINAPI; effects: data copy/IO, filesystem.
- `basalt::platform::on_win_abort` (`src/platform/process.cpp:597`) — On win abort in platform; in: int; out: void; effects: data copy/IO.
- `basalt::platform::posix_signal_name` (`src/platform/process.cpp:608`) — Posix signal name in platform; in: int sig; out: const char*; effects: pure/local computation.
- `basalt::platform::on_crash_signal` (`src/platform/process.cpp:619`) — On crash signal in platform; in: int sig, siginfo_t* info, void*; out: void; effects: data copy/IO.
- `basalt::platform::install_crash_handler` (`src/platform/process.cpp:638`) — Install crash handler in platform; in: no args; out: void; effects: concurrency, filesystem.
- `basalt::platform::set_env` (`src/platform/process.cpp:661`) — Set env in platform; in: const std::string& name, const std::string& value; out: void; effects: pure/local computation.
- `basalt::platform::spawn_and_wait` (`src/platform/process.cpp:669`) — Spawn and wait in platform; in: const std::vector<std::string>& argv; out: int; effects: failure path.
- `basalt::platform::exec_replacing` (`src/platform/process.cpp:694`) — Exec replacing in platform; in: const std::vector<std::string>& argv; out: int; effects: failure path.

## `src/platform/system.cpp` (37 functions)

Verdict: reviewed line by line; 24 trivial/short functions are named individually below rather than grouped away. 
Issues: capture_output has no timeout/output cap and ignores exit status (`system.cpp:28`).

- `basalt::platform::capture_output` (`src/platform/system.cpp:33`) — Capture output in platform; in: const std::vector<std::string>& argv, bool include_stderr; out: std::optional<std::string>; effects: data copy/IO, concurrency, filesystem, mutates state.
- `basalt::platform::process_id` (`src/platform/system.cpp:155`) — Process id in platform; in: no args; out: int64_t; effects: pure/local computation.
- `basalt::platform::is_windows` (`src/platform/system.cpp:157`) — Is windows in platform; in: no args; out: bool; effects: pure/local computation.
- `basalt::platform::host_os_name` (`src/platform/system.cpp:159`) — Host os name in platform; in: no args; out: std::string; effects: pure/local computation.
- `basalt::platform::python_interpreter` (`src/platform/system.cpp:161`) — Python interpreter in platform; in: const std::string& root; out: std::string; effects: pure/local computation.
- `basalt::platform::prefer_oom_victim` (`src/platform/system.cpp:166`) — Prefer oom victim in platform; in: no args; out: void; effects: pure/local computation.
- `basalt::platform::keep_full_speed` (`src/platform/system.cpp:168`) — Keep full speed in platform; in: no args; out: bool; effects: pure/local computation.
- `basalt::platform::gpu_memory_pages` (`src/platform/system.cpp:176`) — Gpu memory pages in platform; in: no args; out: bool; effects: pure/local computation.
- `basalt::platform::stderr_is_terminal` (`src/platform/system.cpp:178`) — Stderr is terminal in platform; in: no args; out: bool; effects: failure path.
- `basalt::platform::set_stdio_binary` (`src/platform/system.cpp:186`) — Set stdio binary in platform; in: no args; out: void; effects: pure/local computation.
- `basalt::platform::meminfo_path` (`src/platform/system.cpp:192`) — Meminfo path in platform; in: no args; out: std::string; effects: pure/local computation.
- `basalt::platform::self_cgroup_path` (`src/platform/system.cpp:193`) — Self cgroup path in platform; in: no args; out: std::string; effects: pure/local computation.
- `basalt::platform::cgroup_root` (`src/platform/system.cpp:194`) — Cgroup root in platform; in: no args; out: std::string; effects: pure/local computation.
- `basalt::platform::amdgpu_version_path` (`src/platform/system.cpp:195`) — Amdgpu version path in platform; in: no args; out: std::string; effects: pure/local computation.
- `basalt::platform::drm_sysfs_root` (`src/platform/system.cpp:196`) — Drm sysfs root in platform; in: no args; out: std::string; effects: pure/local computation.
- `basalt::platform::process_memory` (`src/platform/system.cpp:198`) — Process memory in platform; in: no args; out: ProcessMemory; effects: pure/local computation.
- `basalt::platform::disk_rotational` (`src/platform/system.cpp:213`) — Disk rotational in platform; in: const std::string&, std::string&; out: int; effects: failure path.
- `basalt::platform::threads_in_disk_wait` (`src/platform/system.cpp:217`) — Threads in disk wait in platform; in: no args; out: ThreadWaits; effects: data copy/IO, concurrency, filesystem.
- `basalt::platform::pcie_link_info` (`src/platform/system.cpp:221`) — Pcie link info in platform; in: const std::string&, PcieLinkInfo& out; out: bool; effects: failure path.
- `basalt::platform::process_id` (`src/platform/system.cpp:229`) — Process id in platform; in: no args; out: int64_t; effects: pure/local computation.
- `basalt::platform::is_windows` (`src/platform/system.cpp:231`) — Is windows in platform; in: no args; out: bool; effects: failure path.
- `basalt::platform::host_os_name` (`src/platform/system.cpp:233`) — Host os name in platform; in: no args; out: std::string; effects: filesystem.
- `basalt::platform::python_interpreter` (`src/platform/system.cpp:241`) — Python interpreter in platform; in: const std::string& root; out: std::string; effects: pure/local computation.
- `basalt::platform::prefer_oom_victim` (`src/platform/system.cpp:246`) — Prefer oom victim in platform; in: no args; out: void; effects: filesystem.
- `basalt::platform::keep_full_speed` (`src/platform/system.cpp:250`) — Keep full speed in platform; in: no args; out: bool; effects: filesystem.
- `basalt::platform::gpu_memory_pages` (`src/platform/system.cpp:253`) — Gpu memory pages in platform; in: no args; out: bool; effects: pure/local computation.
- `basalt::platform::stderr_is_terminal` (`src/platform/system.cpp:255`) — Stderr is terminal in platform; in: no args; out: bool; effects: pure/local computation.
- `basalt::platform::set_stdio_binary` (`src/platform/system.cpp:257`) — Set stdio binary in platform; in: no args; out: void; effects: pure/local computation.
- `basalt::platform::meminfo_path` (`src/platform/system.cpp:259`) — Meminfo path in platform; in: no args; out: std::string; effects: pure/local computation.
- `basalt::platform::self_cgroup_path` (`src/platform/system.cpp:260`) — Self cgroup path in platform; in: no args; out: std::string; effects: pure/local computation.
- `basalt::platform::cgroup_root` (`src/platform/system.cpp:261`) — Cgroup root in platform; in: no args; out: std::string; effects: pure/local computation.
- `basalt::platform::amdgpu_version_path` (`src/platform/system.cpp:262`) — Amdgpu version path in platform; in: no args; out: std::string; effects: pure/local computation.
- `basalt::platform::drm_sysfs_root` (`src/platform/system.cpp:263`) — Drm sysfs root in platform; in: no args; out: std::string; effects: pure/local computation.
- `basalt::platform::process_memory` (`src/platform/system.cpp:265`) — Process memory in platform; in: no args; out: ProcessMemory; effects: filesystem.
- `basalt::platform::disk_rotational` (`src/platform/system.cpp:293`) — Disk rotational in platform; in: const std::string& path, std::string& dev; out: int; effects: filesystem, logging/formatting, failure path.
- `basalt::platform::threads_in_disk_wait` (`src/platform/system.cpp:311`) — Threads in disk wait in platform; in: no args; out: ThreadWaits; effects: concurrency, filesystem.
- `basalt::platform::pcie_link_info` (`src/platform/system.cpp:330`) — Pcie link info in platform; in: const std::string& pci_bus_id, PcieLinkInfo& out; out: bool; effects: filesystem, mutates state, failure path.

## Coverage footer

- Reviewed: 1664/1664 inventory functions.
- Files: 105 inventory files (engine/core 81, engine/platform 17, engine/gpu 7).
- Unread: no inventory functions unread. Declaration/context files with zero inventory functions were not counted as reviewed: `include/basalt/core/card_link.hpp`, `include/basalt/core/hit_hook.hpp`, `include/basalt/core/host_plan.hpp`, `include/basalt/core/model_format.hpp`, `include/basalt/core/prompt_stage.hpp`, `include/basalt/core/region_copy.hpp`, `include/basalt/core/tier_reports.hpp`, `include/basalt/core/trace_recorder.hpp`, `include/basalt/core/vmm.hpp`, `include/basalt/core/window_parts.hpp`, `include/basalt/gpu/hip_shim/cooperative_groups.h`, `include/basalt/gpu/hip_shim/cuda_runtime.h`, `include/basalt/platform/cpu.hpp`, `include/basalt/platform/file.hpp`, `include/basalt/platform/format_check.hpp`, `include/basalt/platform/process.hpp`, `include/basalt/platform/system.hpp`, `include/basalt/platform/win.hpp`, `src/platform/basalt.exe.manifest`.
- Static only: no build, no run, no device test. HIP/gfx1200 behaviour that needs hardware is marked unverified in the findings file with exact tests.

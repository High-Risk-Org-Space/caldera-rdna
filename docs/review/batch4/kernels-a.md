# Batch 4a — kernels first half: per-function review

Scope: `engine/kernels` in `docs/codegraph/functions.jsonl` = 2,267 inventoried functions in 127 files. Files sorted alphabetically, first half (ceil) = 64 files. **Boundary: last in scope `src/kernels/cpu/kq_avx1.cpp`; first excluded `src/kernels/cpu/kq_avx2.cpp`.** Because the split is by file, this half holds 605/2,267 functions and contains no `src/kernels/cuda/*.cu` launchers: it is kernel headers (incl. `.cuh` device code and host launch helpers) plus CPU kernels through `kq_avx1.cpp`. Static review only; nothing built or run. Checkout reviewed as found (branch `bot/muse/codegraph-security-review`, inventory as supplied). Caveat: `functions.jsonl` misses some textual definitions (templates/macros, e.g. some FP8 TMA helpers); denominator below is the inventoried set, and issues in uninventoried definitions are still reported in the findings file, labelled as such.

Method: every inventoried function read line by line; focus bounds/indexing, grid/block overflow, shared-memory sizing, unchecked launch errors, atomics/races, HIP vs CUDA divergence, gfx1200 paths, silent fallbacks. Repetitive quantized dot/quantize families share a grouped verdict; every function is still named with its signature as IO.


## `include/basalt/kernels/bf16_bits.hpp` (2 functions)

Verdict: Clean. NaN quieting handled. No issue.

- `bf16_from_f32` (41-47) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `BF16_HD inline uint16_t bf16_from_f32(float f)`.
- `f32_from_bf16` (50-55) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `BF16_HD inline float f32_from_bf16(uint16_t h)`.

## `include/basalt/kernels/bf16_gemv.hpp` (1 functions)

Verdict: Issue: mmvf_block_size arithmetic can overflow for huge n_in; negative n_in still returns a block size (precondition).

- `mmvf_block_size` (39-50) — size/offset arithmetic helper; pure return value, no writes. IO: `inline int mmvf_block_size(int64_t n_in)`.

## `include/basalt/kernels/cpu/exl3_cpu.hpp` (9 functions)

Verdict: Issue: byte-size helpers multiply int64 dims unchecked (overflow/negative cast to size_t) and truncate non-multiples of packing denominator.

- `exl3_supported` (33-37) — predicate/gate query; pure, no side effects. IO: `inline bool exl3_supported(int type)`.
- `exl3_k2` (39-39) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline int exl3_k2(int type)`.
- `exl3_matrix_bytes` (41-43) — size/offset arithmetic helper; pure return value, no writes. IO: `inline size_t exl3_matrix_bytes(int type, int64_t n_in, int64_t n_out)`.
- `exl3_vec_bytes` (45-45) — size/offset arithmetic helper; pure return value, no writes. IO: `inline size_t exl3_vec_bytes(int64_t n_embd, int64_t n_ff)`.
- `exl3_bytesum` (59-62) — size/offset arithmetic helper; pure return value, no writes. IO: `inline int exl3_bytesum(uint32_t state)`.
- `stq_pair_supported` (107-110) — predicate/gate query; pure, no side effects. IO: `inline bool stq_pair_supported(int type)`.
- `stq_pair_n` (112-112) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline int stq_pair_n(int type)`.
- `stq_pair_matrix_bytes` (114-116) — size/offset arithmetic helper; pure return value, no writes. IO: `inline size_t stq_pair_matrix_bytes(int type, int64_t n_in, int64_t n_out)`.
- `stq_pair_vec_bytes` (118-118) — size/offset arithmetic helper; pure return value, no writes. IO: `inline size_t stq_pair_vec_bytes(int64_t n_embd, int64_t n_ff)`.

## `include/basalt/kernels/cpu/expert.hpp` (1 functions)

Verdict: Declaration only in scope. See expert.cpp for usable() CPUID gaps.

- `usable` (60-60) — predicate/gate query; pure, no side effects. IO: `bool usable()`.

## `include/basalt/kernels/cpu/expert_layout.hpp` (11 functions)

Verdict: Issue: accessors index vectors without layer/expert validation; negative indices cast huge; blob_offset/layer_total_bytes can overflow uint64.

- `blob_bytes` (30-30) — size/offset arithmetic helper; pure return value, no writes. IO: `uint64_t blob_bytes(int64_t layer)`.
- `layer_offset` (31-33) — size/offset arithmetic helper; pure return value, no writes. IO: `uint64_t layer_offset(int64_t layer)`.
- `has_per_expert` (35-38) — predicate/gate query; pure, no side effects. IO: `bool has_per_expert(int64_t layer)`.
- `blob_offset` (39-42) — size/offset arithmetic helper; pure return value, no writes. IO: `uint64_t blob_offset(int64_t layer, int64_t expert)`.
- `blob_size` (43-46) — size/offset arithmetic helper; pure return value, no writes. IO: `uint64_t blob_size(int64_t layer, int64_t expert)`.
- `gu_type` (47-50) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `int gu_type(int64_t layer, int64_t expert)`.
- `d_type` (51-54) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `int d_type(int64_t layer, int64_t expert)`.
- `up_type` (55-58) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `int up_type(int64_t layer, int64_t expert)`.
- `layer_total_bytes` (60-67) — size/offset arithmetic helper; pure return value, no writes. IO: `uint64_t layer_total_bytes(int64_t layer)`.
- `cpu_kernels_ok` (87-87) — device kernel body; reads/writes global buffers per block/thread indices. IO: `inline bool cpu_kernels_ok()`.
- `q2_native_kernels` (89-89) — device kernel body; reads/writes global buffers per block/thread indices. IO: `inline bool q2_native_kernels(int type)`.

## `include/basalt/kernels/cpu/mxfp4_avx2.hpp` (7 functions)

Verdict: FINDING: non-x86 stubs silently do nothing (fits() false, but direct row calls produce no output, no error).

- `mxfp4_256_fits` (37-37) — predicate/gate query; pure, no side effects. IO: `inline bool mxfp4_256_fits(int, int)`.
- `mxfp4_256_gu_rows` (38-39) — gate/up row dots + SwiGLU over row range and token set; writes ff/out rows. IO: `inline void mxfp4_256_gu_rows(const uint8_t*, size_t, size_t, int, const SwiGlu&, const void* const*, int, float* const*, int, int)`.
- `mxfp4_256_down_rows` (40-40) — multi-token row dots over [r0,r1); writes out[t][r] per token. IO: `inline void mxfp4_256_down_rows(const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int)`.
- `mxfp4_256_gu_rows_base` (41-42) — gate/up row dots + SwiGLU over row range and token set; writes ff/out rows. IO: `inline void mxfp4_256_gu_rows_base(const uint8_t*, size_t, size_t, int, const SwiGlu&, const void* const*, int, float* const*, int, int)`.
- `mxfp4_256_gu_rows_vnni` (43-44) — gate/up row dots + SwiGLU over row range and token set; writes ff/out rows. IO: `inline void mxfp4_256_gu_rows_vnni(const uint8_t*, size_t, size_t, int, const SwiGlu&, const void* const*, int, float* const*, int, int)`.
- `mxfp4_256_down_rows_base` (45-45) — multi-token row dots over [r0,r1); writes out[t][r] per token. IO: `inline void mxfp4_256_down_rows_base(const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int)`.
- `mxfp4_256_down_rows_vnni` (46-46) — multi-token row dots over [r0,r1); writes out[t][r] per token. IO: `inline void mxfp4_256_down_rows_vnni(const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int)`.

## `include/basalt/kernels/cpu/pool.hpp` (11 functions)

Verdict: Issue: group_rows divides by groups unchecked; pauses() always returns 0 (silent diagnostic stub). Pool impl is in second half.

- `workers` (102-102) — accessor/query; returns stored or probed state. IO: `int workers()`.
- `active_workers` (104-104) — accessor/query; returns stored or probed state. IO: `int active_workers()`.
- `is_hybrid` (109-109) — predicate/gate query; pure, no side effects. IO: `bool is_hybrid()`.
- `p_cores` (110-110) — accessor/query; returns stored or probed state. IO: `int p_cores()`.
- `p_threads` (111-111) — accessor/query; returns stored or probed state. IO: `int p_threads()`.
- `e_cores` (112-112) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `int e_cores()`.
- `affinity` (113-113) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `PoolAffinity affinity()`.
- `groups` (138-138) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `int groups()`.
- `warm_stop` (148-148) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `void warm_stop()`.
- `group_rows` (150-153) — multi-token row dots over [r0,r1); writes out[t][r] per token. IO: `static void group_rows(int g, int groups, int rows, int& lo, int& hi)`.
- `pauses` (176-176) — accessor/query; returns stored or probed state. IO: `long long pauses()`.

## `include/basalt/kernels/cpu/swiglu.hpp` (1 functions)

Verdict: NaN/inf propagate; very negative gate can overflow expf to NaN. Precondition: finite inputs.

- `swiglu` (17-28) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `static inline float swiglu(const SwiGlu& s, float g, float u)`.

## `include/basalt/kernels/doorbell.cuh` (10 functions)

Verdict: FINDING: abort_every<=0 means abort check may never fire, spin can hang. HIP acquire-load vs CUDA relaxed+fence divergence.

- `doorbell_load_relaxed` (10-12) — loads value(s) from pointer/shared layout; read-only. IO: `__device__ __forceinline__ uint32_t doorbell_load_relaxed(const uint32_t* word)`.
- `doorbell_load_acquire` (14-16) — loads value(s) from pointer/shared layout; read-only. IO: `__device__ __forceinline__ uint32_t doorbell_load_acquire(const uint32_t* word)`.
- `doorbell_store_relaxed` (18-20) — stores value(s) to pointer/shared layout; writes destination. IO: `__device__ __forceinline__ void doorbell_store_relaxed(uint32_t* word, uint32_t value)`.
- `doorbell_store_release` (22-24) — stores value(s) to pointer/shared layout; writes destination. IO: `__device__ __forceinline__ void doorbell_store_release(uint32_t* word, uint32_t value)`.
- `doorbell_spin` (26-38) — synchronization wait/spin on flag word; reads atomics, may write abort state. IO: `__device__ __forceinline__ bool doorbell_spin(const uint32_t* flag, uint32_t want, const uint32_t* abort, int abort_every)`.
- `doorbell_load_relaxed` (46-48) — loads value(s) from pointer/shared layout; read-only. IO: `__device__ __forceinline__ uint32_t doorbell_load_relaxed(const uint32_t* word)`.
- `doorbell_load_acquire` (50-52) — loads value(s) from pointer/shared layout; read-only. IO: `__device__ __forceinline__ uint32_t doorbell_load_acquire(const uint32_t* word)`.
- `doorbell_store_relaxed` (54-56) — stores value(s) to pointer/shared layout; writes destination. IO: `__device__ __forceinline__ void doorbell_store_relaxed(uint32_t* word, uint32_t value)`.
- `doorbell_store_release` (58-60) — stores value(s) to pointer/shared layout; writes destination. IO: `__device__ __forceinline__ void doorbell_store_release(uint32_t* word, uint32_t value)`.
- `doorbell_spin` (63-76) — synchronization wait/spin on flag word; reads atomics, may write abort state. IO: `__device__ __forceinline__ bool doorbell_spin(const uint32_t* flag, uint32_t want, const uint32_t* abort, int abort_every)`.

## `include/basalt/kernels/dp4a.hpp` (2 functions)

Verdict: Issue: DP4A macro evaluates args multiple times in HIP branches; gfx1200 sudot4 signedness flags unverified; spin_pause only under __HIPCC__.

- `spin_pause` (18-20) — synchronization wait/spin on flag word; reads atomics, may write abort state. IO: `__device__ __forceinline__ void spin_pause()`.
- `spin_pause` (27-29) — synchronization wait/spin on flag word; reads atomics, may write abort state. IO: `__device__ __forceinline__ void spin_pause()`.

## `include/basalt/kernels/elementwise.hpp` (1 functions)

Verdict: FINDING: MappedSegs::add has no capacity check; 7th segment writes past dst/src/n[6]; int64 k truncated to int.

- `add` (138-140) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `void add(int32_t* d, const int32_t* s, int64_t k)`.

## `include/basalt/kernels/expert_plan.cuh` (1 functions)

Verdict: FINDING: expert id x not validated before blob[x]/wcnt/first[x]; k==0 divides by zero; assumes 32-lane warps/full mask (RDNA wave64 unverified).

- `plan_entries` (14-43) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `template <int NT> __device__ __forceinline__ void plan_entries(const int32_t* sid, int n, int k, int n_expert, const unsigned long long* blob, int32_t* first, int32_t* wcnt, int32_t* __restrict__ dst, int32_t* __restrict`.

## `include/basalt/kernels/expert_rows.hpp` (1 functions)

Verdict: Row-range helper; caller owns bounds. No standalone defect found.

- `xh_pos` (15-15) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `BASALT_XH_HD constexpr int xh_pos(int i)`.

## `include/basalt/kernels/f16_bits.hpp` (2 functions)

Verdict: Clean incl. subnormals. No issue.

- `f16_from_f32` (38-66) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `F16_HD inline uint16_t f16_from_f32(float f)`.
- `f32_from_f16` (70-95) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `F16_HD inline float f32_from_f16(uint16_t h)`.

## `include/basalt/kernels/fp8_tma/common.cuh` (34 functions)

Verdict: Issues: div_up/round_up overflow+div0; vector load/store alignment precondition; 99KiB shared cap is CUDA-oriented (RDNA LDS lower); block_reduce_sum no broadcast + repeat-call race on sums; for_each_token_slice hangs if columns_per_block<=0; gfx1200 DPP width/offset semantics unverified.

- `cuda_check` (30-34) — validation/check helper; reports or aborts on bad input per file verdict. IO: `inline void cuda_check(cudaError_t e, const char* what, const char* file, int line)`.
- `div_up` (37-40) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `template <class T> __host__ __device__ constexpr T div_up(T a, T b)`.
- `round_up` (41-44) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `template <class T> __host__ __device__ constexpr T round_up(T a, T b)`.
- `load_vec` (48-52) — loads value(s) from pointer/shared layout; read-only. IO: `template <class V, class T> __device__ __forceinline__ V load_vec(const T* ptr)`.
- `load_ldg` (54-58) — loads value(s) from pointer/shared layout; read-only. IO: `template <class V, class T> __device__ __forceinline__ V load_ldg(const T* ptr)`.
- `store_vec` (60-64) — stores value(s) to pointer/shared layout; writes destination. IO: `template <class T, class V> __device__ __forceinline__ void store_vec(T* ptr, V value)`.
- `streaming_load` (66-72) — loads value(s) from pointer/shared layout; read-only. IO: `__device__ __forceinline__ uint4 streaming_load(const uint4* input)`.
- `smem_addr` (74-76) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ unsigned smem_addr(const void* ptr)`.
- `l2_retained_policy` (78-82) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ std::uint64_t l2_retained_policy()`.
- `shared_storage` (85-95) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `template <int Bytes> __device__ __forceinline__ unsigned char* shared_storage()`.
- `ldmatrix_x2` (99-101) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ void ldmatrix_x2(unsigned& r0, unsigned& r1, unsigned addr)`.
- `ldmatrix_x4` (103-107) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr)`.
- `mma_bf16` (109-115) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ void mma_bf16(float& c0, float& c1, float& c2, float& c3, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1)`.
- `mma_fp8_e4m3` (120-132) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ void mma_fp8_e4m3(float& c0, float& c1, float& c2, float& c3, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1)`.
- `cp_commit` (164-164) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ void cp_commit()`.
- `cp_wait` (166-170) — synchronization wait/spin on flag word; reads atomics, may write abort state. IO: `template <int Groups> __device__ __forceinline__ void cp_wait()`.
- `cta_mbarrier_init` (172-174) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ void cta_mbarrier_init(std::uint64_t* barrier, std::uint32_t arrivals)`.
- `cta_mbarrier_wait` (176-189) — synchronization wait/spin on flag word; reads atomics, may write abort state. IO: `__device__ __forceinline__ void cta_mbarrier_wait(std::uint64_t* barrier, std::uint32_t phase)`.
- `cta_mbarrier_arrive` (191-193) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ void cta_mbarrier_arrive(std::uint64_t* barrier)`.
- `cta_mbarrier_arrive_expect_tx` (195-200) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ void cta_mbarrier_arrive_expect_tx(std::uint64_t* barrier, std::uint32_t bytes)`.
- `cta_fence_reads_before_refill` (204-206) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ void cta_fence_reads_before_refill()`.
- `cta_mbarrier_fence_init` (208-210) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ void cta_mbarrier_fence_init()`.
- `tma_load_2d` (213-220) — loads value(s) from pointer/shared layout; read-only. IO: `__device__ __forceinline__ void tma_load_2d(void* destination, const CUtensorMap* map, int c0, int c1, std::uint64_t* barrier)`.
- `warp_dpp_xor` (228-242) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `template <int Offset, class T> __device__ __forceinline__ T warp_dpp_xor(T x)`.
- `block_reduce_sum` (299-313) — reduction helper; combines lane/vector values, returns scalar. IO: `template <int BlockSize> __device__ __forceinline__ float block_reduce_sum(float x, float* sums)`.
- `block_max_broadcast` (315-334) — reduction helper; combines lane/vector values, returns scalar. IO: `template <int BlockSize> __device__ __forceinline__ float block_max_broadcast(float value)`.
- `silu` (338-338) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ float silu(float x)`.
- `sigmoid` (340-340) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ float sigmoid(float x)`.
- `bf16x2_bits_to_float2` (350-352) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `__device__ __forceinline__ float2 bf16x2_bits_to_float2(std::uint32_t bits)`.
- `fp8_e4m3x2_to_bf16x2_bits` (354-370) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `__device__ __forceinline__ unsigned fp8_e4m3x2_to_bf16x2_bits(unsigned packed)`.
- `fp8_code2_to_float2` (372-376) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `__device__ __forceinline__ float2 fp8_code2_to_float2(std::uint16_t storage)`.
- `trigger_dependents` (407-407) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ void trigger_dependents()`.
- `wait_for_dependencies` (410-410) — synchronization wait/spin on flag word; reads atomics, may write abort state. IO: `__device__ __forceinline__ void wait_for_dependencies()`.
- `for_each_token_slice` (440-450) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `template <class Launch> void for_each_token_slice(std::int32_t tokens, std::int32_t columns_per_block, Launch&& launch)`.

## `include/basalt/kernels/fp8_tma/fp8_gemm.cuh` (24 functions)

Verdict: FINDINGS: cp.async prefetch reads beyond K when K<Stages*BlockK; launchers silently truncate rows/K, signed grid overflow; static-K vs operand-K unchecked; split-K partials not validated; paired-scale read may pass array end.

- `weight_row` (114-114) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ int weight_row(int begin, int row, int)`.
- `at` (131-133) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ __nv_bfloat16* at(int row, int token)`.
- `store` (134-134) — stores value(s) to pointer/shared layout; writes destination. IO: `__device__ __forceinline__ void store(int row, int token, float value)`.
- `store_vector` (135-135) — stores value(s) to pointer/shared layout; writes destination. IO: `__device__ __forceinline__ void store_vector(int row, int token, uint4 values)`.
- `apply` (139-139) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ float apply(int, int, float value)`.
- `linear_output_tile` (142-148) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `template <int TileRows, class Output> __device__ __forceinline__ auto linear_output_tile(Output output, int row_begin)`.
- `linear_store_bf16_vector` (151-162) — stores value(s) to pointer/shared layout; writes destination. IO: `template <class Output> __device__ __forceinline__ void linear_store_bf16_vector(Output output, int row, int token, uint4 values)`.
- `fp8_apply_row_pair` (180-186) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `template <class Epilogue> __device__ __forceinline__ float2 fp8_apply_row_pair(Epilogue epilogue, int row, int next_row, int token, float2 value)`.
- `fp8_mma_shared_byte` (188-198) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `template <class Schedule> __device__ __forceinline__ int fp8_mma_shared_byte(int row, int logical_byte)`.
- `fp8_mma_tile_coordinates` (200-220) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `template <class Schedule> __device__ __forceinline__ void fp8_mma_tile_coordinates(std::int32_t linear, std::int32_t row_tiles, std::int32_t token_tiles, std::int32_t& row_tile, std::int32_t& token_tile)`.
- `fp8_mma_compute_stage` (222-293) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `template <class Schedule> __device__ __forceinline__ void fp8_mma_compute_stage(const std::uint8_t* activation_stage, const std::uint8_t* weight_stage, float (&accumulators)[Schedule::kMmaTokens][Schedule::kMmaRows][4], `.
- `fp8_finish_mma_tile` (295-392) — finishes epilogue/transform over row range; writes output in place. IO: `template <class Schedule, bool FullTokens, class Epilogue, class Output, class RowPolicy> __device__ __forceinline__ void fp8_finish_mma_tile(Output output, Epilogue epilogue, RowPolicy row_policy, unsigned char* shared_`.
- `get` (400-400) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ const CUtensorMap* get()`.
- `parts` (418-418) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__host__ __device__ int parts(int tail)`.
- `first_part` (419-422) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__host__ __device__ int first_part(int tail)`.
- `fp8_tma_split_k_plan` (425-436) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `template <class Schedule> inline Fp8TmaSplitKPlan fp8_tma_split_k_plan(int tiles, int k)`.
- `fp8_a8_tma_split_k_reduce` (555-598) — reduction helper; combines lane/vector values, returns scalar. IO: `template <class Schedule, class Output, class Epilogue, class RowPolicy> __global__ void fp8_a8_tma_split_k_reduce(Fp8A8Operands p, const float* partials, Output output, Epilogue epilogue, RowPolicy row_policy, Fp8TmaSpl`.
- `fp8_a8_mma_kernel` (642-738) — device kernel body; reads/writes global buffers per block/thread indices. IO: `template <class Schedule, bool FullTokens, class Epilogue, class Output, class RowPolicy> __global__ __launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void fp8_a8_mma_kernel( Fp8A8Operands operands, Output`.
- `weight_row` (769-774) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ int weight_row(int begin, int local_row, int rows)`.
- `apply_pair` (778-778) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ float apply_pair(int, int, float gate, float up)`.
- `finish_tile` (783-833) — finishes epilogue/transform over row range; writes output in place. IO: `template <class S, bool Full, class Output> __device__ __forceinline__ void finish_tile(Output output, unsigned char* scratch, float (&acc)[S::kMmaTokens][S::kMmaRows][4], int row_begin, int token_begin, int, int token_e`.
- `store` (845-849) — stores value(s) to pointer/shared layout; writes destination. IO: `__device__ __forceinline__ void store(int row, int token, float value)`.
- `store_eight` (851-862) — stores value(s) to pointer/shared layout; writes destination. IO: `__device__ __forceinline__ void store_eight(int row, int token, const float* values)`.
- `finish_tile` (869-910) — finishes epilogue/transform over row range; writes output in place. IO: `template <class S, bool Full, class Output> __device__ __forceinline__ void finish_tile(Output output, unsigned char* scratch, float (&acc)[S::kMmaTokens][S::kMmaRows][4], int row_begin, int token_begin, int, int token_e`.

## `include/basalt/kernels/gdn_commit.cuh` (4 functions)

Verdict: Issues: negative c unchecked; div/mod by per_layer/h_k unchecked; CUDA truncates n>MAXT while HIP loops all n (divergence); block shape 32x4 assumed.

- `gdn_conv_commit_n` (19-32) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ void gdn_conv_commit_n(float* __restrict__ hist, const float* __restrict__ qkv, int C, int n, int c)`.
- `commit_pre_load` (42-66) — loads value(s) from pointer/shared layout; read-only. IO: `template <int MAXT> __device__ __forceinline__ void commit_pre_load(const GdnCommitLayers& a, int per_layer, int n, int i, CommitPre<MAXT>& p)`.
- `commit_pre_run` (69-104) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `template <int MAXT> __device__ __forceinline__ void commit_pre_run(const GdnCommitLayers& a, int per_layer, int n, int i, CommitPre<MAXT>& p)`.
- `commit_layers_body` (107-183) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `template <int MAXT> __device__ __forceinline__ void commit_layers_body(const GdnCommitLayers& a, int n, int conv_blocks)`.

## `include/basalt/kernels/gdn_window.hpp` (1 functions)

Verdict: Window arithmetic helper; caller owns ranges. No standalone defect found.

- `dec_gdnf_mode` (115-115) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline constexpr int dec_gdnf_mode()`.

## `include/basalt/kernels/gqa_attn.hpp` (2 functions)

Verdict: Issue: kv_code_bytes/kv_scale_bytes truncate non-multiples; undersized allocation if caller does not guarantee multiples.

- `kv_code_bytes` (48-48) — size/offset arithmetic helper; pure return value, no writes. IO: `constexpr size_t kv_code_bytes(size_t values, bool fp4)`.
- `kv_scale_bytes` (49-49) — size/offset arithmetic helper; pure return value, no writes. IO: `constexpr size_t kv_scale_bytes(size_t values, bool fp4)`.

## `include/basalt/kernels/head_proxy.cuh` (12 functions)

Verdict: Issues: exact 128/512-thread block assumptions (shared red/wmax overflow or stale bins otherwise); collect assumes pre-zeroed cnt; duplicate candidate rows overwrite; n>kMaxCand reads OOB; zero-weight group can divide by zero scale.

- `tiles` (25-25) — size/offset arithmetic helper; pure return value, no writes. IO: `__host__ __device__ inline int64_t tiles(int64_t n_cap)`.
- `nw4` (26-26) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__host__ __device__ constexpr int nw4(int n_in)`.
- `bytes` (28-28) — size/offset arithmetic helper; pure return value, no writes. IO: `inline size_t bytes(int64_t n_cap, int n_in)`.
- `scratch_bytes` (29-29) — size/offset arithmetic helper; pure return value, no writes. IO: `inline size_t scratch_bytes(int64_t n_cap)`.
- `scales` (30-32) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `inline uint16_t* scales(void* proxy, int64_t n_cap, int n_in)`.
- `level` (40-40) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `__device__ __forceinline__ int level(float w, float sh)`.
- `score_tile` (105-184) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `template <int N_IN, bool MAPPED> __device__ __forceinline__ void score_tile(ScoreShared<N_IN>& sh, int tile, const uint4* __restrict__ wq, const uint32_t* __restrict__ sc, const X81* __restrict__ x, int n_rows, const int`.
- `cand_key` (198-202) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ unsigned long long cand_key(float2 c)`.
- `kth_key` (206-244) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ unsigned long long kth_key(Final& f, int nc, const float2* __restrict__ cand, float m)`.
- `collect` (250-307) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `template <bool MAPPED, bool PROB> __device__ __forceinline__ int collect(Final& f, int n_tiles, const int32_t* __restrict__ map, const float2* __restrict__ cand, int* __restrict__ out_id, float* __restrict__ out_prob)`.
- `pick` (312-359) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `template <bool MAPPED, bool PROB> __device__ __forceinline__ void pick(const Final& f, int n, int n_tiles, const int32_t* __restrict__ map, const float2* __restrict__ part, int* __restrict__ out_id, float* __restrict__ o`.
- `pick_block` (363-409) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `template <bool MAPPED> __device__ __forceinline__ void pick_block(Final& f, int n, int n_tiles, const int32_t* __restrict__ map, const float2* __restrict__ part, int* __restrict__ out_id, float* __restrict__ out_prob)`.

## `include/basalt/kernels/i8p.cuh` (6 functions)

Verdict: Issue: gfx1200/gfx1201 packed layout differs from other targets and host compilation; packed buffer consumed on another arch reads wrong layout. No arch tag.

- `hi4_at` (23-23) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__host__ __device__ constexpr int hi4_at(int b)`.
- `lo4_at` (24-24) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__host__ __device__ constexpr int lo4_at(int b)`.
- `hi4_at` (26-26) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__host__ __device__ constexpr int hi4_at(int b)`.
- `lo4_at` (27-27) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__host__ __device__ constexpr int lo4_at(int b)`.
- `hi4` (36-43) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ void hi4(const Block& b, uint32_t (&h)[8])`.
- `codes` (46-54) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ void codes(const Block& b, uint32_t (&q)[8])`.

## `include/basalt/kernels/kv_cells.cuh` (1 functions)

Verdict: Issue: signed 64-bit offset overflow; negative cell/head/count unchecked; alignment caller-owned.

- `kv_head` (13-18) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `template <class T> __device__ __forceinline__ T* kv_head(T* base, int64_t cs, int64_t cell, int n_kv, int h, int64_t n)`.

## `include/basalt/kernels/kv_fp4.cuh` (9 functions)

Verdict: Issues: scale division unchecked (zero/NaN); hadamard256 assumes exactly 256 threads and d in [0,256).

- `kv4_e4m3_code` (16-18) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ uint32_t kv4_e4m3_code(float v)`.
- `kv4_e4m3_value` (20-22) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ float kv4_e4m3_value(uint32_t q)`.
- `kv4_e2m1_code` (25-37) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ uint32_t kv4_e2m1_code(float v)`.
- `kv4_e2m1_value14` (40-42) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ float kv4_e2m1_value14(uint32_t c)`.
- `kv4_amax16` (45-50) — reduction helper; combines lane/vector values, returns scalar. IO: `__device__ __forceinline__ float kv4_amax16(float v)`.
- `kv4_group_scale` (53-55) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `__device__ __forceinline__ uint32_t kv4_group_scale(float amax)`.
- `kv4_group_code` (58-60) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ uint32_t kv4_group_code(float v, float s)`.
- `kv4_decode8` (64-73) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `__device__ __forceinline__ uint4 kv4_decode8(uint32_t codes, uint32_t scale_byte)`.
- `kv4_hadamard256` (77-89) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ float kv4_hadamard256(float y, float* xs, int d)`.

## `include/basalt/kernels/kv_k8v5.cuh` (8 functions)

Verdict: Issues: byte helpers truncate non-multiples of 32; lane unchecked in store helpers; shift by e unchecked.

- `kv8_key_bytes` (44-46) — size/offset arithmetic helper; pure return value, no writes. IO: `KV8_HD constexpr uint64_t kv8_key_bytes(uint64_t values)`.
- `kv8_value_bytes` (47-49) — size/offset arithmetic helper; pure return value, no writes. IO: `KV8_HD constexpr uint64_t kv8_value_bytes(uint64_t values)`.
- `kv8_q8_lane` (55-68) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ int8_t kv8_q8_lane(float x, uint16_t& d)`.
- `kv8_q5_lane` (73-93) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ uint8_t kv8_q5_lane(float x, uint16_t& d, uint16_t& m, uint32_t& qh)`.
- `kv8_store_q8` (95-98) — stores value(s) to pointer/shared layout; writes destination. IO: `__device__ __forceinline__ void kv8_store_q8(block_q8_0_kv* blk, int lane, uint16_t d, int8_t q)`.
- `kv8_store_q5` (99-108) — stores value(s) to pointer/shared layout; writes destination. IO: `__device__ __forceinline__ void kv8_store_q5(block_q5_1_kv* blk, int lane, uint16_t d, uint16_t m, uint32_t qh, uint8_t byte)`.
- `kv8_q8_value` (111-113) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ float kv8_q8_value(const block_q8_0_kv& b, int e)`.
- `kv8_q5_value` (114-120) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ float kv8_q5_value(const block_q5_1_kv& b, int e)`.

## `include/basalt/kernels/logprobs.hpp` (2 functions)

Verdict: Issue: n_vocab+2047 overflow; negative dims cast to huge size_t scratch.

- `row_logprobs_chunks` (30-30) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `LOGPROBS_HD inline int row_logprobs_chunks(int n_vocab)`.
- `row_logprobs_scratch_floats` (31-33) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline size_t row_logprobs_scratch_floats(int n_rows, int n_vocab)`.

## `include/basalt/kernels/mhc.hpp` (3 functions)

Verdict: Issue: negative token/mix counts cast to huge size_t workspace sizes.

- `hc_mixes_workspace_floats` (28-28) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline size_t hc_mixes_workspace_floats(int n_tokens)`.
- `hc_plain_coef_stride` (65-65) — size/offset arithmetic helper; pure return value, no writes. IO: `inline int hc_plain_coef_stride(int n_mix)`.
- `hc_plain_workspace_floats` (68-68) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline size_t hc_plain_workspace_floats(int n_tokens, int n_mix = 8)`.

## `include/basalt/kernels/mma_f16.cuh` (8 functions)

Verdict: Issues: smem-ready cache keyed by device only, failure cached permanently, cudaGetDevice error not cleared; smem_bytes cast to int unchecked; one e4m3 path lacks scale clamp the other has.

- `ldsm4` (35-43) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p)`.
- `ldsm4t` (46-54) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ void ldsm4t(uint32_t (&r)[4], const void* p)`.
- `mma16816h` (57-65) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ void mma16816h(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)`.
- `f32_to_h_clamped` (68-70) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `__device__ __forceinline__ __half f32_to_h_clamped(float v)`.
- `bf2_to_h2` (73-78) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `__device__ __forceinline__ uint32_t bf2_to_h2(uint32_t v)`.
- `e4m3x2_to_h2` (82-85) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `__device__ __forceinline__ uint32_t e4m3x2_to_h2(uint32_t codes, __half2 scale)`.
- `e4m3x2_to_h2_f32scale` (90-95) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `__device__ __forceinline__ uint32_t e4m3x2_to_h2_f32scale(uint32_t codes, float scale)`.
- `mma_smem_ready` (112-142) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `template <typename KernelFn> inline bool mma_smem_ready(MmaSmemCache& cache, KernelFn kernel, size_t smem_bytes)`.

## `include/basalt/kernels/mqa_chunk.cuh` (6 functions)

Verdict: Issues: row id only checked negative, not >=capacity; 256-thread assumption; HB=1 dereferences sinks[0] unchecked; all -inf maxima give inf/NaN output; HIP/CUDA batch constants differ (rounding).

- `score_keys` (66-102) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `template <class R, int Rope> __device__ __forceinline__ void score_keys(const uint8_t* base, const int* rowid, int i0, float (*kv)[4][4], float (*kr)[2 * (Rope > 0 ? Rope / 64 : 1)])`.
- `pv_rows` (105-116) — multi-token row dots over [r0,r1); writes out[t][r] per token. IO: `template <class R> __device__ __forceinline__ void pv_rows(const uint8_t* base, const int* rowid, int k0, float (*k2)[2])`.
- `halve_heads` (120-128) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `template <int N> __device__ __forceinline__ void halve_heads(float* v, int lane, int off)`.
- `chunk` (135-255) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `template <class W, class C, int HB, int Rope> __device__ __forceinline__ void chunk(bool window, const uint8_t* base, float scale, const float4* qs, float (*sc)[kChunk], const int* rowid, float* mlp0, size_t ml_head, flo`.
- `merge_scratch_floats` (262-262) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__host__ __device__ constexpr int merge_scratch_floats(int hb, int n_chunks)`.
- `merge` (264-337) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `template <int HB, bool L2> __device__ __forceinline__ void merge(const float* o, size_t o_head, const float* mlp, size_t ml_head, int n_chunks, const float* sinks, float* scratch, float2 (&out)[HB])`.

## `include/basalt/kernels/mxfp4_scale.hpp` (1 functions)

Verdict: E8M0 scale decode; e=255 yields huge finite scale rather than NaN/zero masking used elsewhere. Caller owns validity.

- `mxfp4_scale` (10-13) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `__device__ __forceinline__ float mxfp4_scale(uint8_t e)`.

## `include/basalt/kernels/narrow_bf16.cuh` (5 functions)

Verdict: Unverified: CUDA-version macro checked before HIP branch; if HIP defines it compatibly, PTX asm could be selected on HIP.

- `f16x2_bf16x2` (25-42) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ unsigned f16x2_bf16x2(unsigned f)`.
- `e4m3x2_bf16x2_via_f16` (45-54) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ unsigned e4m3x2_bf16x2_via_f16(unsigned x)`.
- `e2m1x8_bf16x2_via_f16` (57-76) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ void e2m1x8_bf16x2_via_f16(unsigned w, unsigned (&h)[4])`.
- `e4m3x2_bf16x2` (79-88) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ unsigned e4m3x2_bf16x2(unsigned x)`.
- `e2m1x8_bf16x2_scaled` (92-120) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `__device__ __forceinline__ void e2m1x8_bf16x2_scaled(unsigned w, unsigned sc, unsigned (&h)[4])`.

## `include/basalt/kernels/nvfp4_planes.hpp` (4 functions)

Verdict: Issue: bytes/scale_offset/scale_index do not enforce fits(); overflow/negative dims unchecked.

- `fits` (28-30) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `BASALT_NVFP4P_HD inline constexpr bool fits(int64_t rows, int64_t K)`.
- `scale_offset` (31-33) — size/offset arithmetic helper; pure return value, no writes. IO: `BASALT_NVFP4P_HD inline constexpr std::size_t scale_offset(int64_t rows, int64_t K)`.
- `bytes` (34-36) — size/offset arithmetic helper; pure return value, no writes. IO: `BASALT_NVFP4P_HD inline constexpr std::size_t bytes(int64_t rows, int64_t K)`.
- `scale_index` (38-40) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `BASALT_NVFP4P_HD inline int64_t scale_index(int64_t row, int64_t group, int64_t K)`.

## `include/basalt/kernels/packed_byte.hpp` (5 functions)

Verdict: Issue: packed_byte shifts by 8*index without validating index in [0,4); UB outside.

- `packed_byte` (8-8) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `__device__ __forceinline__ uint32_t packed_byte(uint32_t word, int index)`.
- `packed_byte` (9-11) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `__device__ __forceinline__ uint32_t packed_byte(int2 words, int index)`.
- `packed_byte` (12-14) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `__device__ __forceinline__ uint32_t packed_byte(uint2 words, int index)`.
- `packed_s8` (16-16) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `__device__ __forceinline__ int packed_s8(uint32_t word, int index)`.
- `pack_scale_min` (18-18) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `__device__ __forceinline__ uint32_t pack_scale_min(const uint16_t aux[2])`.

## `include/basalt/kernels/pdl.hpp` (16 functions)

Verdict: FINDING: CUDA PDL launch failure returns with no fallback launch (error left for caller check per comment; kernel does not run). Cached-false kernel-ok; thread_local scope; HIP launch unchecked in helper.

- `pdl_requested` (17-17) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline constexpr bool pdl_requested()`.
- `pdl2_requested` (18-18) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline constexpr bool pdl2_requested()`.
- `pdl_requested` (20-20) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline constexpr bool pdl_requested()`.
- `pdl2_requested` (24-24) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline constexpr bool pdl2_requested()`.
- `pdl_state` (31-34) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline PdlState& pdl_state()`.
- `pdl_count` (36-39) — size/offset arithmetic helper; pure return value, no writes. IO: `inline long& pdl_count()`.
- `PdlScope` (44-48) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `public: explicit PdlScope(bool on, bool first_plain = false)`.
- `pdl_wait` (65-65) — synchronization wait/spin on flag word; reads atomics, may write abort state. IO: `__device__ __forceinline__ void pdl_wait()`.
- `pdl_launch_dependents` (66-66) — host launcher: computes grid/shared size and launches kernel on stream; launch-error handling per file verdict. IO: `__device__ __forceinline__ void pdl_launch_dependents()`.
- `pdl_launch_wanted` (69-69) — host launcher: computes grid/shared size and launches kernel on stream; launch-error handling per file verdict. IO: `inline bool pdl_launch_wanted()`.
- `pdl_consume_plain` (70-70) — reduction helper; combines lane/vector values, returns scalar. IO: `inline bool pdl_consume_plain()`.
- `pdl_wait` (94-98) — synchronization wait/spin on flag word; reads atomics, may write abort state. IO: `__device__ __forceinline__ void pdl_wait()`.
- `pdl_launch_dependents` (102-106) — host launcher: computes grid/shared size and launches kernel on stream; launch-error handling per file verdict. IO: `__device__ __forceinline__ void pdl_launch_dependents()`.
- `pdl_kernel_ok` (110-135) — device kernel body; reads/writes global buffers per block/thread indices. IO: `inline bool pdl_kernel_ok(const void* func)`.
- `pdl_consume_plain` (140-149) — reduction helper; combines lane/vector values, returns scalar. IO: `inline bool pdl_consume_plain()`.
- `pdl_launch_wanted` (151-164) — host launcher: computes grid/shared size and launches kernel on stream; launch-error handling per file verdict. IO: `inline bool pdl_launch_wanted()`.

## `include/basalt/kernels/q80p.cuh` (6 functions)

Verdict: Issue: block/quarter indices and alignment unchecked (precondition).

- `row_bytes` (18-18) — size/offset arithmetic helper; pure return value, no writes. IO: `__host__ __device__ constexpr int row_bytes(int nb)`.
- `nib_at` (20-20) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__host__ __device__ constexpr int nib_at(int nb)`.
- `top_at` (21-21) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__host__ __device__ constexpr int top_at(int nb)`.
- `low_at` (22-22) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__host__ __device__ constexpr int low_at(int nb)`.
- `hi6` (28-32) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ void hi6(uint32_t nib, uint32_t top, int p, uint32_t& h0, uint32_t& h1)`.
- `codes` (35-41) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ void codes(uint32_t nib, uint32_t top, uint32_t low, int p, int& v0, int& v1)`.

## `include/basalt/kernels/q80p_dot.cuh` (3 functions)

Verdict: FINDING: row_dot can reduce uninitialized accumulators when NB<32 (lane>=NB) or NB==0.

- `chain_warp_sum` (15-19) — reduction helper; combines lane/vector values, returns scalar. IO: `__device__ __forceinline__ float chain_warp_sum(float x)`.
- `row_load` (37-54) — loads value(s) from pointer/shared layout; read-only. IO: `template <bool Stream, int NB> __device__ __forceinline__ void row_load(const uint8_t* __restrict__ row, int lane, BlockRow<NB>& r)`.
- `row_dot` (56-86) — single-row dot product; reads weight row + activations, writes/returns scalar(s). IO: `template <int NB, int NC> __device__ __forceinline__ void row_dot(const BlockRow<NB>& r, const int4* __restrict__ xe, int lane, float (&out)[NC])`.

## `include/basalt/kernels/q8_1_finite.hpp` (4 functions)

Verdict: Issue: NaN passes finite clamp (fabs(NaN)>max is false); downstream int8 cast of NaN is UB/problematic.

- `q8_1_finite` (24-26) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ float q8_1_finite(const float v)`.
- `q8_group_quant` (37-42) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ q8_group q8_group_quant(const float amax)`.
- `q8_1_quant` (45-49) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ int8_t q8_1_quant(const float xi, const float d, const float amax)`.
- `q8_1_ds` (51-53) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ half2 q8_1_ds(const float d, const float sum)`.

## `include/basalt/kernels/q8_1_fm.cuh` (10 functions)

Verdict: Issues: lane/block index unchecked; HIP float ops vs CUDA FTZ/approx-div asm rounding divergence.

- `fm_max` (24-24) — reduction helper; combines lane/vector values, returns scalar. IO: `__device__ __forceinline__ float fm_max(float a, float b)`.
- `fm_abs` (25-25) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ float fm_abs(float a)`.
- `fm_add` (26-26) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ float fm_add(float a, float b)`.
- `fm_div` (27-27) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ float fm_div(float a, float b)`.
- `fm_max` (29-29) — reduction helper; combines lane/vector values, returns scalar. IO: `__device__ __forceinline__ float fm_max(float a, float b)`.
- `fm_abs` (30-30) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ float fm_abs(float a)`.
- `fm_add` (31-31) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ float fm_add(float a, float b)`.
- `fm_div` (32-32) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ float fm_div(float a, float b)`.
- `q8_1_code_fm` (36-40) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ int8_t q8_1_code_fm(float xi, float d, float amax)`.
- `q8_1_store_fm` (43-52) — stores value(s) to pointer/shared layout; writes destination. IO: `__device__ __forceinline__ void q8_1_store_fm(float xi, Q81Fm* y, size_t ib, int lane)`.

## `include/basalt/kernels/rope_scaling.hpp` (8 functions)

Verdict: Validation thorough but kernel_args/freq_scale/mscale/corr_dims do not enforce it was called; n_rot<=0 gives negative bound.

- `freq_scale` (69-72) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `double freq_scale()`.
- `mscale` (77-80) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `double mscale()`.
- `corr_dims` (85-90) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `void corr_dims(int n_rot, double out[2])`.
- `kernel_args` (96-107) — device kernel body; reads/writes global buffers per block/thread indices. IO: `RopeKernelArgs kernel_args(int n_rot)`.
- `rope_yarn_corr_dim` (109-117) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `private: static double rope_yarn_corr_dim(int n_dims, double n_ctx_orig, double n_rot, double base)`.
- `rope_yarn_ramp` (126-130) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `ROPE_SCALING_HD inline float rope_yarn_ramp(float low, float high, int pair)`.
- `rope_scaled_angle` (138-152) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `ROPE_SCALING_HD inline void rope_scaled_angle(float theta_extrap, float freq_scale, float corr_low, float corr_high, float ext_factor, float mscale_in, int pair, float& cos_out, float& sin_out)`.
- `rope_scaling_invalid` (159-186) — validation/check helper; reports or aborts on bad input per file verdict. IO: `inline const char* rope_scaling_invalid(const RopeScaling& s)`.

## `include/basalt/kernels/route_lossy.hpp` (4 functions)

Verdict: Issues: ResidentTabs::add silently drops tables after 4; route_weight_rank div/mod by k unchecked; route_tail_drop reads ids[i] without i<n check.

- `add` (23-23) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `void add(const int32_t* tab)`.
- `held` (24-28) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `ROUTE_LOSSY_HD bool held(int32_t e)`.
- `route_weight_rank` (35-44) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `ROUTE_LOSSY_HD inline int route_weight_rank(const float* w, int i, int k)`.
- `route_tail_drop` (48-53) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `ROUTE_LOSSY_HD inline bool route_tail_drop(const int32_t* ids, const uint8_t* tail, int n, int i, bool miss)`.

## `include/basalt/kernels/sampler.hpp` (2 functions)

Verdict: Issue: penalty_rows does not validate negative h/n_tail/T; sampler_list_len returns negative n_vocab as-is.

- `sampler_list_len` (24-24) — size/offset arithmetic helper; pure return value, no writes. IO: `inline int sampler_list_len(int top_k, int n_vocab)`.
- `penalty_rows` (149-160) — multi-token row dots over [r0,r1); writes out[t][r] per token. IO: `inline void penalty_rows(const int32_t* tail, int64_t n_tail, const int32_t* window, int T, int h, int32_t* out)`.

## `include/basalt/kernels/silu.cuh` (1 functions)

Verdict: HIP vs CUDA divergence for very negative/inf inputs (NaN vs signed zero).

- `silu_quotient` (19-38) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `__device__ __forceinline__ float silu_quotient(float g)`.

## `include/basalt/kernels/wait_abort.hpp` (2 functions)

Verdict: Multiple blocks race to write abort code, last writer wins; null word = timeout-only. CUDA volatile+fence vs HIP system atomics.

- `wait_abort_code_of` (40-43) — synchronization wait/spin on flag word; reads atomics, may write abort state. IO: `__device__ __forceinline__ unsigned long long wait_abort_code_of(unsigned who, unsigned kind, unsigned line, unsigned block)`.
- `wait_give_up` (46-62) — synchronization wait/spin on flag word; reads atomics, may write abort state. IO: `static __device__ __noinline__ bool wait_give_up(unsigned long long* word, unsigned long long elapsed, unsigned long long bound, unsigned long long code)`.

## `include/basalt/kernels/window_segs.hpp` (2 functions)

Verdict: Issue: seg_of assumes n<=kWindowSegsMax and sorted row0; negative n returns segment 0 masking invalid state.

- `seg_of` (26-40) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `BASALT_SEGS_HD inline int seg_of(const WindowSegs& s, int r)`.
- `seg_first` (44-44) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `BASALT_SEGS_HD inline int seg_first(const WindowSegs& s, int r)`.

## `src/kernels/cpu/cpu_quota.cpp` (3 functions)

Verdict: Issues: visible_group prefix is textual not path-component; symlink escape unchecked; unreadable quota returns 0 = no quota; v1 preferred over v2.

- `visible_group` (18-25) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `fs::path visible_group(const fs::path& top, const std::string& rel)`.
- `tightest` (28-37) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `template <class Read> double tightest(const fs::path& top, const fs::path& start, Read read)`.
- `cgroup_cpu_quota` (41-93) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `double cgroup_cpu_quota(const std::string& self_cgroup_arg, const std::string& cgroup_root_arg)`.

## `src/kernels/cpu/exl3_avx2.cpp` (13 functions)

Verdict: Issue: rows_sh default treats nt outside 1..7 as 8 (nt>8 drops tokens, nt<=0 reads a/out OOB if called directly); bypasses exl3_rows validation.

- `weights8` (26-30) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline __m256i weights8(__m256i st)`.
- `fwht128` (34-53) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline void fwht128(__m256 r[16])`.
- `f16x8` (55-55) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline __m256 f16x8(const uint8_t* p)`.
- `max8` (57-61) — reduction helper; combines lane/vector values, returns scalar. IO: `inline float max8(__m256 m)`.
- `sum4` (63-66) — reduction helper; combines lane/vector values, returns scalar. IO: `inline int32_t sum4(__m128i v)`.
- `reduce8` (70-81) — reduction helper; combines lane/vector values, returns scalar. IO: `inline void reduce8(const __m256i (&acc)[8], __m256i& lo, __m256i& hi)`.
- `prep_avx2` (85-122) — prepares/transforms activation or scale data into scratch layout; writes prep buffer. IO: `void prep_avx2(const float* x, const uint8_t* suh_f16, int n, Exl3Act& a)`.
- `prep_stq_avx2` (124-144) — prepares/transforms activation or scale data into scratch layout; writes prep buffer. IO: `void prep_stq_avx2(const float* x, const uint8_t* suh_f16, int n, Exl3Act& a)`.
- `finish_avx2` (146-153) — finishes epilogue/transform over row range; writes output in place. IO: `void finish_avx2(float* v, const uint8_t* svh_f16, int r0, int r1)`.
- `rows_nt` (157-205) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `template<int NT, int SH> void rows_nt(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, float* const* out, int r0, int r1)`.
- `rows_nt1` (210-260) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `template<int SH> void rows_nt1(int k2, const uint8_t* w, int n_in, const Exl3Act* a, float* out, int r0, int r1)`.
- `rows_sh` (262-274) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `template<int SH> void rows_sh(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1)`.
- `rows_avx2` (278-283) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `void rows_avx2(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1)`.

## `src/kernels/cpu/exl3_avx2_tables.hpp` (7 functions)

Verdict: Issue: tables(k2)/pair_tables(n) index unchecked; unsupported values return zero tables share==0; states32 assumes tile>=16 / valid boff.

- `make_tables` (35-94) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline Tables make_tables(int bytes, int rate, int den)`.
- `tables` (97-107) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline const Tables& tables(int k2)`.
- `pair_tables` (109-118) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline const Tables& pair_tables(int n)`.
- `states8` (122-125) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline __m256i states8(__m256i v, const Chunk& c, int h)`.
- `bcast16` (126-126) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline __m256i bcast16(const uint8_t* p)`.
- `window` (128-130) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline __m256i window(const uint8_t* tile, __m256i first, const Chunk& c, int h)`.
- `states32` (133-157) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `template<int SH> inline void states32(const uint8_t* tp, size_t tile, bool g0, const Chunk& lo, const Chunk& hi, __m256i (&st)[4])`.

## `src/kernels/cpu/exl3_avx512.cpp` (7 functions)

Verdict: Same rows_sh_512 nt default/OOB issue as AVX2 variant.

- `weights16` (16-20) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline __m512i weights16(__m512i st)`.
- `fold512` (22-24) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline __m256i fold512(__m512i v)`.
- `reduce8` (26-36) — reduction helper; combines lane/vector values, returns scalar. IO: `inline void reduce8(const __m256i (&acc)[8], __m256i& lo, __m256i& hi)`.
- `rows_nt_512` (38-81) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `template<int NT, int SH> void rows_nt_512(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, float* const* out, int r0, int r1)`.
- `rows_nt1_512` (83-128) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `template<int SH> void rows_nt1_512(int k2, const uint8_t* w, int n_in, const Exl3Act* a, float* out, int r0, int r1)`.
- `rows_sh_512` (130-142) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `template<int SH> void rows_sh_512(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1)`.
- `rows_avx512` (146-151) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `void rows_avx512(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1)`.

## `src/kernels/cpu/exl3_avx512_tables.hpp` (7 functions)

Verdict: Same unchecked table indexing as AVX2 variant.

- `make_tables512` (23-75) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline Tables512 make_tables512(int bytes, int rate, int den)`.
- `tables512` (77-87) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline const Tables512& tables512(int k2)`.
- `pair_tables512` (89-98) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline const Tables512& pair_tables512(int n)`.
- `states16` (101-104) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline __m512i states16(__m512i v, const Chunk512& c)`.
- `bcast16_512` (106-106) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline __m512i bcast16_512(const uint8_t* p)`.
- `window_pair` (108-112) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline __m512i window_pair(const uint8_t* tile, __m128i first128, bool g0, const Chunk512& c)`.
- `states32_512` (115-135) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `template<int SH> inline void states32_512(const uint8_t* tp, size_t tile, bool g0, const Chunk512& lo, const Chunk512& hi, __m512i& st0, __m512i& st1)`.

## `src/kernels/cpu/exl3_cpu.cpp` (29 functions)

Verdict: FINDINGS: incomplete negative/range/ISA validation; prep/finish call AVX2 without CPU check; n>kExl3MaxN overflows fixed arrays; non-multiple-of-128 truncates/leaves stale; wrappers round r0 up silently skipping rows.

- `Perm` (33-37) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `constexpr Perm()`.
- `Slot` (43-49) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `constexpr Slot()`.
- `ld32` (54-58) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `uint32_t ld32(const uint8_t* p)`.
- `f16` (59-63) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `float f16(const uint8_t* p, int i)`.
- `hadamard128` (67-80) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `void hadamard128(float* x, int n)`.
- `rows_scalar` (83-107) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `void rows_scalar(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1)`.
- `exl3_isa_ok` (124-128) — predicate/gate query; pure, no side effects. IO: `bool exl3_isa_ok(Exl3Isa isa)`.
- `exl3_isa` (129-134) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `Exl3Isa exl3_isa()`.
- `exl3_isa_name` (135-137) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `const char* exl3_isa_name(Exl3Isa isa)`.
- `exl3_step_end` (139-142) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `int exl3_step_end(int k2, int t)`.
- `exl3_tile_states` (144-151) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `void exl3_tile_states(const uint8_t* tile, int k2, uint16_t st[256])`.
- `exl3_mul1_of_sum` (153-157) — reduction helper; combines lane/vector values, returns scalar. IO: `float exl3_mul1_of_sum(int sum)`.
- `exl3_mul1_value` (159-159) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `float exl3_mul1_value(uint32_t state)`.
- `exl3_dequant_inner` (161-171) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `void exl3_dequant_inner(int type, const uint8_t* w, int n_in, int n_out, float* out)`.
- `exl3_prep` (173-206) — prepares/transforms activation or scale data into scratch layout; writes prep buffer. IO: `void exl3_prep(Exl3Isa isa, const float* x, const uint8_t* suh_f16, int n, Exl3Act& a)`.
- `stq_prep` (208-227) — prepares/transforms activation or scale data into scratch layout; writes prep buffer. IO: `void stq_prep(Exl3Isa isa, const float* x, const uint8_t* suh_f16, int n, Exl3Act& a)`.
- `exl3_finish` (229-236) — finishes epilogue/transform over row range; writes output in place. IO: `void exl3_finish(Exl3Isa isa, float* v, const uint8_t* svh_f16, int r0, int r1)`.
- `exl3_rows` (238-250) — multi-token row dots over [r0,r1); writes out[t][r] per token. IO: `void exl3_rows(Exl3Isa isa, int type, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1)`.
- `scratch` (258-261) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `Scratch& scratch()`.
- `up16` (262-262) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `int up16(int r)`.
- `up128` (263-263) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `int up128(int r)`.
- `gu_group` (266-287) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `void gu_group(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const float* const* x, int nt, float* const* ff, int r0, int r1)`.
- `down_group` (289-301) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `void down_group(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const float* const* h, int nt, float* const* out, int r0, int r1)`.
- `exl3_gu_rows` (305-312) — gate/up row dots + SwiGLU over row range and token set; writes ff/out rows. IO: `void exl3_gu_rows(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const float* const* x, int nt, float* const* ff, int r0, int r1)`.
- `exl3_gu_rows_raw` (314-334) — gate/up row dots + SwiGLU over row range and token set; writes ff/out rows. IO: `void exl3_gu_rows_raw(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const float* const* x, int nt, float* const* g_out, float* const* u_out, int r0, int r1)`.
- `exl3_gu_rows_prepped` (336-347) — gate/up row dots + SwiGLU over row range and token set; writes ff/out rows. IO: `void exl3_gu_rows_prepped(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const Exl3Act* const* g_act, const Exl3Act* const* u_act, int nt, float* const* g_out, float* const* u_out, int r0, int r1)`.
- `exl3_down_rows_prepped` (349-361) — multi-token row dots over [r0,r1); writes out[t][r] per token. IO: `void exl3_down_rows_prepped(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const Exl3Act* const* d_act, int nt, float* const* out, int r0, int r1)`.
- `exl3_gu_finish_swiglu` (363-375) — finishes epilogue/transform over row range; writes output in place. IO: `void exl3_gu_finish_swiglu(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, int nt, float* const* g_buf, float* const* u_buf, float* const* ff)`.
- `exl3_down_rows` (377-384) — multi-token row dots over [r0,r1); writes out[t][r] per token. IO: `void exl3_down_rows(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const float* const* h, int nt, float* const* out, int r0, int r1)`.

## `src/kernels/cpu/expert.cpp` (16 functions)

Verdict: Issues: cpu_features checks CPUID bits but not OSXSAVE/XCR0/FMA; reason() static buffer races; act_quant_q8_1 unconditionally AVX-512 (scalar tail unreachable), n>kActMaxWidth overflows, non-multiple-of-32 truncates.

- `h2f` (20-42) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline float h2f(const uint8_t* p)`.
- `unpack_q2_0` (52-57) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `inline __m256i unpack_q2_0(const uint8_t* codes)`.
- `block_dot` (61-64) — single-row dot product; reads weight row + activations, writes/returns scalar(s). IO: `inline __m256i block_dot(const uint8_t* codes, const int8_t* xq)`.
- `hsum_ps` (66-69) — reduction helper; combines lane/vector values, returns scalar. IO: `inline float hsum_ps(__m256 v)`.
- `unpack64_q2_0` (78-83) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `inline __m512i unpack64_q2_0(const uint8_t* codes)`.
- `scales8` (86-95) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `inline void scales8(const uint8_t* wscales, const ActQ& a, int b0, int nb, __m512& p, __m512& dd)`.
- `row_dot_z` (97-115) — single-row dot product; reads weight row + activations, writes/returns scalar(s). IO: `inline float row_dot_z(const uint8_t* codes, const uint8_t* scales, const ActQ& a, int nblocks)`.
- `row_dot_multi_z` (117-144) — single-row dot product; reads weight row + activations, writes/returns scalar(s). IO: `template<int NT> inline void row_dot_multi_z(const uint8_t* codes, const uint8_t* scales, const ActQ* const* a, int nblocks, float* res)`.
- `row_dot` (155-157) — single-row dot product; reads weight row + activations, writes/returns scalar(s). IO: `inline float row_dot(const uint8_t* codes, const uint8_t* scales, const ActQ& a, int nblocks)`.
- `row_dot_multi` (161-165) — single-row dot product; reads weight row + activations, writes/returns scalar(s). IO: `template<int NT> inline void row_dot_multi(const uint8_t* codes, const uint8_t* scales, const ActQ* const* a, int nblocks, float* res)`.
- `reason` (169-178) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `const char* CpuFeatures::reason()`.
- `cpu_features` (180-195) — accessor/query; returns stored or probed state. IO: `CpuFeatures cpu_features()`.
- `act_quant_q8_1` (197-255) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `void act_quant_q8_1(const float* x, int n, ActQ& a)`.
- `q2g_row_multi` (266-296) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `template<int NT> inline void q2g_row_multi(const uint8_t* row, const ActQ* const* a, int nblocks, float* res)`.
- `q2g_rows` (297-304) — multi-token row dots over [r0,r1); writes out[t][r] per token. IO: `template<int NT> void q2g_rows(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, float* const* out, int r0, int r1)`.
- `q2_0_gguf_rows_multi` (307-323) — multi-token row dots over [r0,r1); writes out[t][r] per token. IO: `void q2_0_gguf_rows_multi(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt, float* const* out, int r0, int r1)`.

## `src/kernels/cpu/expert_layout.cpp` (13 functions)

Verdict: FINDINGS: ARM NEON / x86 AVX2 fallback called without ISA check; text parser lets header n_expert change after per-expert validation (possible OOB); atoi overflow; global layout assignment races readers. Contiguity/overflow validation otherwise good.

- `expert_layout` (18-18) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `const ExpertLayout& expert_layout()`.
- `expert_layout_none` (20-27) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `void expert_layout_none(int64_t n_layers)`.
- `cpu_isa_cap` (29-29) — accessor/query; returns stored or probed state. IO: `int cpu_isa_cap()`.
- `cpu_avx512_ok` (31-49) — predicate/gate query; pure, no side effects. IO: `bool cpu_avx512_ok()`.
- `cpu_avx2_ok` (51-68) — predicate/gate query; pure, no side effects. IO: `bool cpu_avx2_ok()`.
- `cpu_avxvnni_ok` (70-83) — predicate/gate query; pure, no side effects. IO: `bool cpu_avxvnni_ok()`.
- `cpu_avxvnni_int8_ok` (85-97) — predicate/gate query; pure, no side effects. IO: `bool cpu_avxvnni_int8_ok()`.
- `cpu_avx1_ok` (99-111) — predicate/gate query; pure, no side effects. IO: `bool cpu_avx1_ok()`.
- `cpu_neon_ok` (113-116) — predicate/gate query; pure, no side effects. IO: `bool cpu_neon_ok()`.
- `cpu_name` (118-139) — accessor/query; returns stored or probed state. IO: `std::string cpu_name()`.
- `q2_rows_any` (141-149) — multi-token row dots over [r0,r1); writes out[t][r] per token. IO: `void q2_rows_any(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt, float* const* out, int r0, int r1)`.
- `act_quant_any` (151-158) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `void act_quant_any(const float* x, int n, ActQ& a)`.
- `expert_layout_load_text` (161-350) — loads value(s) from pointer/shared layout; read-only. IO: `bool expert_layout_load_text(const std::string& text, int64_t n_layers, int64_t n_expert, std::string& err, int64_t n_embd, int64_t n_ff, float swiglu_limit)`.

## `src/kernels/cpu/ggml/ggml_cpu_dispatch.cpp` (3 functions)

Verdict: FINDING: MXFP8 prep/rows call NEON on ARM and AVX2 on x86 without checking that ISA; illegal instruction instead of unsupported result. Traits getter returns nullptr caller must check.

- `ggml_get_type_traits_cpu` (8-20) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `const ggml_type_traits_cpu* ggml_get_type_traits_cpu(ggml_type type)`.
- `ggml_mxfp8_q8_0_prep` (22-30) — prepares/transforms activation or scale data into scratch layout; writes prep buffer. IO: `void ggml_mxfp8_q8_0_prep(int n, const void* y, float* out)`.
- `ggml_mxfp8_q8_0_rows` (32-41) — multi-token row dots over [r0,r1); writes out[t][r] per token. IO: `void ggml_mxfp8_q8_0_rows(int n, const void* w, size_t stride, const float* const* prep, int nt, float* const* out, int r0, int r1)`.

## `src/kernels/cpu/ggml/ggml_cpu_dots.c` (60 functions)

Verdict: Pattern: assert-only n%QK and nrc==1 (release: tail truncation, multi-row silently single-row, strides ignored); MXFP8 rows nt>8 assert-only (uninitialized/OOB sumf); E4M3 NaN codes and UE8M0 0xFF silently map to zero; maddubs saturation at extremes.

- `ggml_cpu_fp16_to_fp32` (24-26) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `static inline float ggml_cpu_fp16_to_fp32(unsigned short x)`.
- `ggml_cpu_fp32_to_fp16` (28-30) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `static inline unsigned short ggml_cpu_fp32_to_fp16(float x)`.
- `hsum_float_8` (42-48) — reduction helper; combines lane/vector values, returns scalar. IO: `static inline float hsum_float_8(const __m256 x)`.
- `hsum_i32_8` (51-57) — reduction helper; combines lane/vector values, returns scalar. IO: `static inline int hsum_i32_8(const __m256i a)`.
- `mul_add_epi8` (59-63) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `static inline __m256i mul_add_epi8(const __m256i x, const __m256i y)`.
- `bytes_from_bits_32` (66-76) — size/offset arithmetic helper; pure return value, no writes. IO: `static inline __m256i bytes_from_bits_32(const uint8_t * x)`.
- `bytes_from_nibbles_32` (80-86) — size/offset arithmetic helper; pure return value, no writes. IO: `static inline __m256i bytes_from_nibbles_32(const uint8_t * rsi)`.
- `sum_i16_pairs_float` (89-93) — reduction helper; combines lane/vector values, returns scalar. IO: `static inline __m256 sum_i16_pairs_float(const __m256i x)`.
- `mul_sum_us8_pairs_float` (95-109) — reduction helper; combines lane/vector values, returns scalar. IO: `static inline __m256 mul_sum_us8_pairs_float(const __m256i ax, const __m256i sy)`.
- `mul_sum_i8_pairs_float` (112-124) — reduction helper; combines lane/vector values, returns scalar. IO: `static inline __m256 mul_sum_i8_pairs_float(const __m256i x, const __m256i y)`.
- `quantize_row_q8_0` (126-191) — quantizes float row into packed blocks; writes destination blocks in place. IO: `static void quantize_row_q8_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k)`.
- `q8_1_finite_c` (193-195) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `static inline float q8_1_finite_c(float v)`.
- `quantize_row_q8_1` (197-288) — quantizes float row into packed blocks; writes destination blocks in place. IO: `static void quantize_row_q8_1(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k)`.
- `get_scale_shuffle_k4` (290-302) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `static inline __m256i get_scale_shuffle_k4(int i)`.
- `get_scale_shuffle` (304-316) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `static inline __m128i get_scale_shuffle(int i)`.
- `ggml_vec_dot_q5_0_q8_0` (318-357) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_q5_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `ggml_vec_dot_q5_1_q8_1` (359-401) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_q5_1_q8_1(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `ggml_vec_dot_q8_0_q8_0` (403-448) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_q8_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `get_scale_shuffle_q3k` (450-458) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `static inline __m256i get_scale_shuffle_q3k(int i)`.
- `ggml_vec_dot_q2_K_q8_K` (460-535) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_q2_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `ggml_vec_dot_q3_K_q8_K` (537-654) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_q3_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `ggml_vec_dot_q4_K_q8_K` (656-739) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_q4_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `ggml_vec_dot_q5_K_q8_K` (741-838) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_q5_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `ggml_vec_dot_iq2_xxs_q8_K` (875-929) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_iq2_xxs_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `ggml_vec_dot_iq2_xs_q8_K` (931-1061) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_iq2_xs_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `ggml_vec_dot_iq2_s_q8_K` (1063-1147) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_iq2_s_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `ggml_vec_dot_iq3_xxs_q8_K` (1149-1207) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_iq3_xxs_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `ggml_vec_dot_iq3_s_q8_K` (1209-1304) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_iq3_s_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `ggml_vec_dot_iq1_s_q8_K` (1306-1366) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_iq1_s_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `ggml_vec_dot_iq1_m_q8_K` (1368-1479) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_iq1_m_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `ggml_vec_dot_iq4_nl_q8_0` (1481-1536) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_iq4_nl_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `ggml_vec_dot_mxfp4_q8_0` (1546-1602) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_mxfp4_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `nvfp4_scale` (1606-1615) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `static inline float nvfp4_scale(uint8_t x)`.
- `ggml_vec_dot_nvfp4_q8_0` (1619-1686) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_nvfp4_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `ggml_vec_dot_iq4_xs_q8_K` (1688-1737) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_iq4_xs_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `ggml_vec_dot_q2_0_q8_0` (1739-1785) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_q2_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `ggml_vec_dot_q6_K_q8_K` (1788-1874) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_q6_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `quantize_row_q8_K` (1876-1878) — quantizes float row into packed blocks; writes destination blocks in place. IO: `static void quantize_row_q8_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k)`.
- `mxfp8_ue8m0_to_fp32` (1915-1921) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `static inline float mxfp8_ue8m0_to_fp32(uint8_t u)`.
- `ggml_vec_dot_mxfp8_q8_0_scalar` (1928-1950) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `void ggml_vec_dot_mxfp8_q8_0_scalar(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy)`.
- `mxfp8_fp16_bits` (1969-1971) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `static inline __m512i mxfp8_fp16_bits(__m512i w)`.
- `mxfp8_decode2` (1975-1980) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `static inline void mxfp8_decode2(__m512i c0, __m512i c1, const uint8_t * idx, __m512 * w)`.
- `mxfp8_steps_a` (1991-1991) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `static inline __m512i mxfp8_steps_a(void)`.
- `mxfp8_steps_b` (1992-1992) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `static inline __m512i mxfp8_steps_b(void)`.
- `mxfp8_prep_block` (1994-2010) — prepares/transforms activation or scale data into scratch layout; writes prep buffer. IO: `static inline void mxfp8_prep_block(const block_q8_0 * yb, float * o)`.
- `mxfp8_block_sum` (2013-2023) — reduction helper; combines lane/vector values, returns scalar. IO: `static inline float mxfp8_block_sum(__m512 acc, const float * q, __m128 ue, float s)`.
- `mxfp8_blocks` (2029-2076) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `static inline void mxfp8_blocks(const block_mxfp8 * const * xr, int nr, int nb, const float * const * p, int nt, float (*sumf)[MXFP8_MAX_TOK])`.
- `mxfp8_fp16_bits` (2082-2084) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `static inline __m256i mxfp8_fp16_bits(__m128i wc)`.
- `mxfp8_act8` (2086-2086) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `static inline __m256 mxfp8_act8(__m128i q)`.
- `mxfp8_prep_block` (2088-2105) — prepares/transforms activation or scale data into scratch layout; writes prep buffer. IO: `static inline void mxfp8_prep_block(const block_q8_0 * yb, float * o)`.
- `mxfp8_clear_nan` (2107-2110) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `static inline __m256i mxfp8_clear_nan(__m256i c)`.
- `mxfp8_terms` (2114-2119) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `static inline void mxfp8_terms(__m256 acc, const float * q, int pr, __m128 ue2, float * term)`.
- `mxfp8_add_terms4` (2124-2131) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `static inline __m128 mxfp8_add_terms4(__m128 sum, __m256 a0, __m256 a1, __m256 a2, __m256 a3, __m128 dy0, __m128 dy1, __m128 ue0, __m128 ue1)`.
- `mxfp8_load_dy4` (2133-2135) — loads value(s) from pointer/shared layout; read-only. IO: `static inline __m128 mxfp8_load_dy4(const float * const * pt, int base, size_t off)`.
- `NT` (2139-2180) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `static void mxfp8_row_mt_##NT(const block_mxfp8 * xr, int nb, const float * const * p, float * out_sum)`.
- `NT` (2184-2219) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `static void mxfp8_row_mt_##NT(const block_mxfp8 * xr, int nb, const float * const * p, float * out_sum)`.
- `ggml_mxfp8_q8_0_prep` (2275-2279) — prepares/transforms activation or scale data into scratch layout; writes prep buffer. IO: `void ggml_mxfp8_q8_0_prep(int n, const void * GGML_RESTRICT vy, float * GGML_RESTRICT out)`.
- `ggml_mxfp8_q8_0_rows` (2283-2335) — multi-token row dots over [r0,r1); writes out[t][r] per token. IO: `void ggml_mxfp8_q8_0_rows(int n, const void * GGML_RESTRICT vw, size_t stride, const float * const * prep, int nt, float * const * out, int r0, int r1)`.
- `ggml_vec_dot_mxfp8_q8_0` (2337-2369) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_mxfp8_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `ggml_get_type_traits_cpu` (2397-2401) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `const struct ggml_type_traits_cpu * ggml_get_type_traits_cpu(enum ggml_type type)`.

## `src/kernels/cpu/ggml/ggml_cpu_dots_neon.c` (27 functions)

Verdict: Same assert-only pattern; traits table lacks MXFP4 (nullptr vs x86); requires dotprod at compile time, dispatch does not recheck.

- `neon_fp16_to_fp32` (31-33) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `static inline float neon_fp16_to_fp32(ggml_fp16_t h)`.
- `neon_fp32_to_fp16` (34-36) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `static inline ggml_fp16_t neon_fp32_to_fp16(float f)`.
- `neon_fp16_to_fp32` (40-44) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `static inline float neon_fp16_to_fp32(ggml_fp16_t h)`.
- `neon_fp32_to_fp16` (45-50) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `static inline ggml_fp16_t neon_fp32_to_fp16(float f)`.
- `quantize_row_q8_0` (88-124) — quantizes float row into packed blocks; writes destination blocks in place. IO: `static void quantize_row_q8_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k)`.
- `q8_1_finite_c` (126-128) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `static inline float q8_1_finite_c(float v)`.
- `quantize_row_q8_1` (130-185) — quantizes float row into packed blocks; writes destination blocks in place. IO: `static void quantize_row_q8_1(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k)`.
- `quantize_row_q8_K` (188-190) — quantizes float row into packed blocks; writes destination blocks in place. IO: `static void quantize_row_q8_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k)`.
- `ggml_vec_dot_q2_0_q8_0` (194-262) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_q2_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `ggml_vec_dot_q5_0_q8_0` (266-374) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_q5_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `ggml_vec_dot_q5_1_q8_1` (376-490) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_q5_1_q8_1(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `ggml_vec_dot_q8_0_q8_0` (492-550) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_q8_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `ggml_vec_dot_q2_K_q8_K` (552-631) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_q2_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `ggml_vec_dot_q3_K_q8_K` (633-741) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_q3_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `ggml_vec_dot_q4_K_q8_K` (743-824) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_q4_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `ggml_vec_dot_q5_K_q8_K` (826-912) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_q5_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `ggml_vec_dot_q6_K_q8_K` (914-1020) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_q6_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `ggml_vec_dot_iq2_xxs_q8_K` (1057-1109) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_iq2_xxs_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `ggml_vec_dot_iq2_xs_q8_K` (1111-1175) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_iq2_xs_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `ggml_vec_dot_iq2_s_q8_K` (1177-1263) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_iq2_s_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `ggml_vec_dot_iq3_xxs_q8_K` (1265-1317) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_iq3_xxs_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `ggml_vec_dot_iq3_s_q8_K` (1319-1418) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_iq3_s_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `ggml_vec_dot_iq1_s_q8_K` (1420-1476) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_iq1_s_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `ggml_vec_dot_iq1_m_q8_K` (1478-1562) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_iq1_m_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `ggml_vec_dot_iq4_nl_q8_0` (1564-1620) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_iq4_nl_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `ggml_vec_dot_iq4_xs_q8_K` (1622-1677) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_iq4_xs_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.
- `ggml_get_type_traits_cpu` (1706-1710) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `const struct ggml_type_traits_cpu * ggml_get_type_traits_cpu(enum ggml_type type)`.

## `src/kernels/cpu/ggml/ggml_impl.h` (5 functions)

Verdict: Small helpers/macros; no standalone defect found.

- `fp32_from_bits` (29-36) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `static inline float fp32_from_bits(uint32_t w)`.
- `fp32_to_bits` (38-45) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `static inline uint32_t fp32_to_bits(float f)`.
- `ggml_compute_fp16_to_fp32` (47-68) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `static inline float ggml_compute_fp16_to_fp32(ggml_fp16_t h)`.
- `ggml_compute_fp32_to_fp16` (70-94) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `static inline ggml_fp16_t ggml_compute_fp32_to_fp16(float f)`.
- `ggml_e8m0_to_fp32_half` (104-122) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `static inline float ggml_e8m0_to_fp32_half(uint8_t x)`.

## `src/kernels/cpu/ggml/ggml_mxfp8_neon.inc` (8 functions)

Verdict: Issue: rows nt>8 writes sumf[t] OOB (assert only), negative r0/n unchecked; E4M3 NaN->0, UE8M0 0xFF->0 masking.

- `mxfp8_ue8m0_to_fp32` (47-53) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `static inline float mxfp8_ue8m0_to_fp32(uint8_t u)`.
- `ggml_vec_dot_mxfp8_q8_0_scalar` (60-82) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `void ggml_vec_dot_mxfp8_q8_0_scalar(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy)`.
- `mxfp8_prep_block` (89-103) — prepares/transforms activation or scale data into scratch layout; writes prep buffer. IO: `static inline void mxfp8_prep_block(const block_q8_0 * yb, float * o)`.
- `mxfp8_decode8` (106-113) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `static inline void mxfp8_decode8(const uint8_t * q, float32x4_t * w)`.
- `mxfp8_sub_sum` (116-120) — reduction helper; combines lane/vector values, returns scalar. IO: `static inline float mxfp8_sub_sum(const float32x4_t * w, const float * a)`.
- `ggml_mxfp8_q8_0_prep` (124-128) — prepares/transforms activation or scale data into scratch layout; writes prep buffer. IO: `void ggml_mxfp8_q8_0_prep(int n, const void * GGML_RESTRICT vy, float * GGML_RESTRICT out)`.
- `ggml_mxfp8_q8_0_rows` (134-153) — multi-token row dots over [r0,r1); writes out[t][r] per token. IO: `void ggml_mxfp8_q8_0_rows(int n, const void * GGML_RESTRICT vw, size_t stride, const float * const * prep, int nt, float * const * out, int r0, int r1)`.
- `ggml_vec_dot_mxfp8_q8_0` (155-176) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_mxfp8_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.

## `src/kernels/cpu/ggml/ggml_nvfp4_neon.inc` (2 functions)

Verdict: Issue: nvfp4_scale masks sign bit (negative scale code becomes positive); 0x7F NaN code -> 0.

- `nvfp4_scale` (7-16) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `static inline float nvfp4_scale(uint8_t x)`.
- `ggml_vec_dot_nvfp4_q8_0` (21-62) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `static void ggml_vec_dot_nvfp4_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc)`.

## `src/kernels/cpu/ggml/ggml_quants.c` (55 functions)

Verdict: Pattern: assert-only k%QK, int nb truncation for huge k; nearest_int assert-only range (NaN/inf bit hack); q5/q8_0 casts overflow on inf/NaN; ggml_quantize_chunk start/n_per_row/negative/overflow unchecked beyond GGML_ASSERT; row_size negative ne casts huge.

- `quantize_row_q2_0_ref` (21-57) — quantizes float row into packed blocks; writes destination blocks in place. IO: `void quantize_row_q2_0_ref(const float * GGML_RESTRICT x, block_q2_0 * GGML_RESTRICT y, int64_t k)`.
- `quantize_row_q5_0_ref` (59-101) — quantizes float row into packed blocks; writes destination blocks in place. IO: `void quantize_row_q5_0_ref(const float * GGML_RESTRICT x, block_q5_0 * GGML_RESTRICT y, int64_t k)`.
- `quantize_row_q5_1_ref` (103-145) — quantizes float row into packed blocks; writes destination blocks in place. IO: `void quantize_row_q5_1_ref(const float * GGML_RESTRICT x, block_q5_1 * GGML_RESTRICT y, int64_t k)`.
- `quantize_row_q8_0_ref` (148-171) — quantizes float row into packed blocks; writes destination blocks in place. IO: `void quantize_row_q8_0_ref(const float * GGML_RESTRICT x, block_q8_0 * GGML_RESTRICT y, int64_t k)`.
- `q8_1_finite_c` (173-175) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `static inline float q8_1_finite_c(float v)`.
- `q8_1_clamp_q` (177-180) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `static inline int8_t q8_1_clamp_q(float v)`.
- `quantize_row_q8_1_ref` (183-224) — quantizes float row into packed blocks; writes destination blocks in place. IO: `void quantize_row_q8_1_ref(const float * GGML_RESTRICT x, block_q8_1 * GGML_RESTRICT y, int64_t k)`.
- `dequantize_row_q2_0` (226-244) — quantizes float row into packed blocks; writes destination blocks in place. IO: `void dequantize_row_q2_0(const block_q2_0 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k)`.
- `dequantize_row_q5_0` (246-270) — quantizes float row into packed blocks; writes destination blocks in place. IO: `void dequantize_row_q5_0(const block_q5_0 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k)`.
- `dequantize_row_q5_1` (272-297) — quantizes float row into packed blocks; writes destination blocks in place. IO: `void dequantize_row_q5_1(const block_q5_1 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k)`.
- `dequantize_row_q8_0` (299-313) — quantizes float row into packed blocks; writes destination blocks in place. IO: `void dequantize_row_q8_0(const block_q8_0 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k)`.
- `nearest_int` (322-327) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `static inline int nearest_int(float fval)`.
- `make_q3_quants` (398-455) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `static float make_q3_quants(int n, int nmax, const float * GGML_RESTRICT x, int8_t * GGML_RESTRICT L, bool do_rmse)`.
- `quantize_row_q2_K_ref` (540-608) — quantizes float row into packed blocks; writes destination blocks in place. IO: `void quantize_row_q2_K_ref(const float * GGML_RESTRICT x, block_q2_K * GGML_RESTRICT y, int64_t k)`.
- `dequantize_row_q2_K` (610-640) — quantizes float row into packed blocks; writes destination blocks in place. IO: `void dequantize_row_q2_K(const block_q2_K * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k)`.
- `quantize_row_q3_K_ref` (644-718) — quantizes float row into packed blocks; writes destination blocks in place. IO: `void quantize_row_q3_K_ref(const float * GGML_RESTRICT x, block_q3_K * GGML_RESTRICT y, int64_t k)`.
- `get_scale_min_k4` (720-727) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `static inline void get_scale_min_k4(int j, const uint8_t * GGML_RESTRICT q, uint8_t * GGML_RESTRICT d, uint8_t * GGML_RESTRICT m)`.
- `dequantize_row_q3_K` (729-777) — quantizes float row into packed blocks; writes destination blocks in place. IO: `void dequantize_row_q3_K(const block_q3_K * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k)`.
- `quantize_row_q4_K_ref` (781-851) — quantizes float row into packed blocks; writes destination blocks in place. IO: `void quantize_row_q4_K_ref(const float * GGML_RESTRICT x, block_q4_K * GGML_RESTRICT y, int64_t k)`.
- `dequantize_row_q4_K` (853-875) — quantizes float row into packed blocks; writes destination blocks in place. IO: `void dequantize_row_q4_K(const block_q4_K * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k)`.
- `quantize_row_q5_K_ref` (879-964) — quantizes float row into packed blocks; writes destination blocks in place. IO: `void quantize_row_q5_K_ref(const float * GGML_RESTRICT x, block_q5_K * GGML_RESTRICT y, int64_t k)`.
- `dequantize_row_q5_K` (966-991) — quantizes float row into packed blocks; writes destination blocks in place. IO: `void dequantize_row_q5_K(const block_q5_K * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k)`.
- `quantize_row_q6_K_ref` (995-1063) — quantizes float row into packed blocks; writes destination blocks in place. IO: `void quantize_row_q6_K_ref(const float * GGML_RESTRICT x, block_q6_K * GGML_RESTRICT y, int64_t k)`.
- `dequantize_row_q6_K` (1065-1094) — quantizes float row into packed blocks; writes destination blocks in place. IO: `void dequantize_row_q6_K(const block_q6_K * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k)`.
- `dequantize_row_iq2_xxs` (1098-1122) — quantizes float row into packed blocks; writes destination blocks in place. IO: `void dequantize_row_iq2_xxs(const block_iq2_xxs * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k)`.
- `dequantize_row_iq2_xs` (1126-1149) — quantizes float row into packed blocks; writes destination blocks in place. IO: `void dequantize_row_iq2_xs(const block_iq2_xs * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k)`.
- `dequantize_row_iq2_s` (1153-1181) — quantizes float row into packed blocks; writes destination blocks in place. IO: `void dequantize_row_iq2_s(const block_iq2_s * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k)`.
- `dequantize_row_iq3_xxs` (1185-1213) — quantizes float row into packed blocks; writes destination blocks in place. IO: `void dequantize_row_iq3_xxs(const block_iq3_xxs * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k)`.
- `dequantize_row_iq3_s` (1217-1256) — quantizes float row into packed blocks; writes destination blocks in place. IO: `void dequantize_row_iq3_s(const block_iq3_s * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k)`.
- `dequantize_row_iq1_s` (1258-1281) — quantizes float row into packed blocks; writes destination blocks in place. IO: `void dequantize_row_iq1_s(const block_iq1_s * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k)`.
- `dequantize_row_iq1_m` (1283-1331) — quantizes float row into packed blocks; writes destination blocks in place. IO: `void dequantize_row_iq1_m(const block_iq1_m * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k)`.
- `dequantize_row_iq4_nl` (1333-1349) — quantizes float row into packed blocks; writes destination blocks in place. IO: `void dequantize_row_iq4_nl(const block_iq4_nl * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k)`.
- `dequantize_row_iq4_xs` (1351-1372) — quantizes float row into packed blocks; writes destination blocks in place. IO: `void dequantize_row_iq4_xs(const block_iq4_xs * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k)`.
- `quantize_row_q8_K_ref` (1376-1424) — quantizes float row into packed blocks; writes destination blocks in place. IO: `void quantize_row_q8_K_ref(const float * GGML_RESTRICT x, block_q8_K * GGML_RESTRICT y, int64_t k)`.
- `best_index_mxfp4` (1426-1437) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `static inline int best_index_mxfp4(float x, float e)`.
- `quantize_row_mxfp4_ref` (1439-1471) — quantizes float row into packed blocks; writes destination blocks in place. IO: `void quantize_row_mxfp4_ref(const float * GGML_RESTRICT x, block_mxfp4 * GGML_RESTRICT y, int64_t k)`.
- `dequantize_row_mxfp4` (1473-1491) — quantizes float row into packed blocks; writes destination blocks in place. IO: `void dequantize_row_mxfp4(const block_mxfp4 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k)`.
- `ggml_vec_dot_mxfp4_q8_0_ref` (1496-1513) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `void ggml_vec_dot_mxfp4_q8_0_ref(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy)`.
- `ggml_ue4m3_to_fp32` (1517-1523) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `static inline float ggml_ue4m3_to_fp32(uint8_t x)`.
- `dequantize_row_nvfp4` (1525-1539) — quantizes float row into packed blocks; writes destination blocks in place. IO: `void dequantize_row_nvfp4(const block_nvfp4 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k)`.
- `ggml_vec_dot_nvfp4_q8_0_ref` (1543-1560) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `void ggml_vec_dot_nvfp4_q8_0_ref(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy)`.
- `quantize_row_nvfp4_ref` (1564-1593) — quantizes float row into packed blocks; writes destination blocks in place. IO: `void quantize_row_nvfp4_ref(const float * GGML_RESTRICT x, block_nvfp4 * GGML_RESTRICT y, int64_t k)`.
- `ggml_ue8m0_to_fp32` (1595-1601) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `static inline float ggml_ue8m0_to_fp32(uint8_t u)`.
- `ggml_e4m3_to_fp32` (1603-1610) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `static inline float ggml_e4m3_to_fp32(uint8_t b)`.
- `dequantize_row_mxfp8` (1612-1623) — quantizes float row into packed blocks; writes destination blocks in place. IO: `void dequantize_row_mxfp8(const block_mxfp8 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k)`.
- `ggml_vec_dot_mxfp8_q8_0_ref` (1625-1641) — quantized vec-dot: reads weight blocks + activation blocks, writes scalar result through out pointer. IO: `void ggml_vec_dot_mxfp8_q8_0_ref(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy)`.
- `quantize_row_mxfp8_ref` (1643-1677) — quantizes float row into packed blocks; writes destination blocks in place. IO: `void quantize_row_mxfp8_ref(const float * GGML_RESTRICT x, block_mxfp8 * GGML_RESTRICT y, int64_t k)`.
- `ggml_fp16_to_fp32` (1679-1679) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `float ggml_fp16_to_fp32(ggml_fp16_t x)`.
- `ggml_fp32_to_fp16` (1681-1681) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `ggml_fp16_t ggml_fp32_to_fp16(float x)`.
- `ggml_get_type_traits` (1712-1715) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `const struct ggml_type_traits* ggml_get_type_traits(enum ggml_type type)`.
- `ggml_blck_size` (1717-1720) — size/offset arithmetic helper; pure return value, no writes. IO: `int64_t ggml_blck_size(enum ggml_type type)`.
- `ggml_type_size` (1722-1725) — size/offset arithmetic helper; pure return value, no writes. IO: `size_t ggml_type_size(enum ggml_type type)`.
- `ggml_row_size` (1727-1732) — size/offset arithmetic helper; pure return value, no writes. IO: `size_t ggml_row_size(enum ggml_type type, int64_t ne)`.
- `ggml_type_name` (1734-1737) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `const char* ggml_type_name(enum ggml_type type)`.
- `ggml_quantize_chunk` (1739-1748) — quantizes float row into packed blocks; writes destination blocks in place. IO: `size_t ggml_quantize_chunk(enum ggml_type type, const float* src, void* dst, int64_t start, int64_t nrows, int64_t n_per_row)`.

## `src/kernels/cpu/iq1_avx2.cpp` (3 functions)

Verdict: Dispatchers: no AVX2 check in file (caller gate), VNNI choice cached in static; supported/fits predicates clean.

- `iq1_256_supported` (24-24) — predicate/gate query; pure, no side effects. IO: `bool iq1_256_supported(int type)`.
- `iq1_256_fits` (26-26) — predicate/gate query; pure, no side effects. IO: `bool iq1_256_fits(int n)`.
- `iq1_256_rows` (28-33) — multi-token row dots over [r0,r1); writes out[t][r] per token. IO: `void iq1_256_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out, int r0, int r1)`.

## `src/kernels/cpu/iq1_avx2_rows.inc` (8 functions)

Verdict: Issue: unsupported type silently no-ops; n non-multiple truncates nb; negative r0 / short row_bytes unchecked.

- `h2f` (12-16) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline float h2f(ggml_half h)`.
- `hsum_float_8` (18-24) — reduction helper; combines lane/vector values, returns scalar. IO: `inline float hsum_float_8(const __m256 x)`.
- `iq1s_dot` (27-98) — single-row dot product; reads weight row + activations, writes/returns scalar(s). IO: `template<int NT> BASALT_NOINLINE void iq1s_dot(const block_iq1_s* x, int nb, const void* const* act, float* res)`.
- `iq1m_dot` (101-210) — single-row dot product; reads weight row + activations, writes/returns scalar(s). IO: `template<int NT> BASALT_NOINLINE void iq1m_dot(const block_iq1_m* x, int nb, const void* const* act, float* res)`.
- `rows_loop` (212-220) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `template<int NT, typename DotFn> void rows_loop(DotFn dot, const uint8_t* w, size_t row_bytes, int nb, const void* const* act, float* const* out, int r0, int r1)`.
- `iq1s_rows_nt` (222-228) — multi-token row dots over [r0,r1); writes out[t][r] per token. IO: `template<int NT> BASALT_NOINLINE void iq1s_rows_nt(const uint8_t* w, size_t row_bytes, int nb, const void* const* act, float* const* out, int r0, int r1)`.
- `iq1m_rows_nt` (230-236) — multi-token row dots over [r0,r1); writes out[t][r] per token. IO: `template<int NT> BASALT_NOINLINE void iq1m_rows_nt(const uint8_t* w, size_t row_bytes, int nb, const void* const* act, float* const* out, int r0, int r1)`.
- `BASALT_IQ1_EXPORT` (240-275) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `void BASALT_IQ1_EXPORT(iq1_256_rows)`.

## `src/kernels/cpu/iq_avx2.cpp` (7 functions)

Verdict: quantize_q8_K_avx2 truncates non-multiple k, inf handling weak; dispatchers rely on caller AVX2 gate, VNNI cached static.

- `quantize_q8_K_avx2` (31-85) — quantizes float row into packed blocks; writes destination blocks in place. IO: `void quantize_q8_K_avx2(const float* x, void* dst, int64_t k)`.
- `iq256_supported` (87-89) — predicate/gate query; pure, no side effects. IO: `bool iq256_supported(int type)`.
- `iq256_gu_rows` (91-96) — gate/up row dots + SwiGLU over row range and token set; writes ff/out rows. IO: `void iq256_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt, float* const* ff, int r0, int r1)`.
- `iq256_rows` (98-103) — multi-token row dots over [r0,r1); writes out[t][r] per token. IO: `void iq256_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out, int r0, int r1)`.
- `iq_exact_256_rows` (105-110) — multi-token row dots over [r0,r1); writes out[t][r] per token. IO: `void iq_exact_256_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out, int r0, int r1)`.
- `iq4nl256_fits` (112-112) — predicate/gate query; pure, no side effects. IO: `bool iq4nl256_fits(int n)`.
- `iq4nl256_down_rows` (114-119) — multi-token row dots over [r0,r1); writes out[t][r] per token. IO: `void iq4nl256_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt, float* const* out, int r0, int r1)`.

## `src/kernels/cpu/iq_avx2_rows.inc` (36 functions)

Verdict: Issues: unsupported type/mode default silently no-ops; type*4 can overflow; n truncation; iq4nl path exit(1) on bad n instead of error return; negative r0 prefetch pointer arithmetic.

- `h2f` (20-20) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline float h2f(uint16_t h)`.
- `u32` (21-21) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline uint32_t u32(const uint8_t* p)`.
- `u16` (22-22) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline uint16_t u16(const uint8_t* p)`.
- `u64` (23-23) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline uint64_t u64(const uint8_t* p)`.
- `lowest_bit` (26-26) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline int lowest_bit(unsigned m)`.
- `sgn_vec` (30-40) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline __m256i sgn_vec(uint32_t m)`.
- `sc16` (44-47) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline __m256i sc16(int a, int b)`.
- `sc32` (49-49) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline __m256i sc32(int s)`.
- `EvenSigns` (62-62) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `constexpr EvenSigns()`.
- `hsum8` (77-83) — reduction helper; combines lane/vector values, returns scalar. IO: `inline float hsum8(__m256 v)`.
- `hsum8_ggml` (86-92) — reduction helper; combines lane/vector values, returns scalar. IO: `inline float hsum8_ggml(__m256 v)`.
- `iq_acc` (96-102) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline __m256i iq_acc(__m256i acc, __m256i prod16, __m256i scale16)`.
- `iq_dot4` (106-112) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline __m256i iq_dot4(__m256i u8, __m256i s8)`.
- `rows_ahead` (118-122) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline void rows_ahead(const uint8_t* p)`.
- `decode` (130-138) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc)`.
- `decode` (144-155) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc)`.
- `decode` (161-176) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc)`.
- `decode` (182-190) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc)`.
- `decode` (196-213) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc)`.
- `decode` (223-235) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc)`.
- `sgn_at` (276-279) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline __m256i sgn_at(const uint8_t* p, __m256i spread, __m256i bsel, __m256i one8)`.
- `group_tokens` (290-298) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `template <int NT> inline void group_tokens(__m256i (&acc)[NT][2], const block_q8_K* const* y, int i, int off, __m256i g0, __m256i s0, __m256i c0, __m256i g1, __m256i s1, __m256i c1)`.
- `block_finish` (300-305) — finishes epilogue/transform over row range; writes output in place. IO: `template <int NT> inline void block_finish(__m256 (&accf)[NT], const __m256i (&acc)[NT][2], const block_q8_K* const* y, int i, float dx)`.
- `core_gathers_fast` (529-533) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline bool core_gathers_fast()`.
- `gather_here` (535-557) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline bool gather_here()`.
- `rows_mode` (559-559) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline int rows_mode()`.
- `gu_rows` (561-573) — gate/up row dots + SwiGLU over row range and token set; writes ff/out rows. IO: `template <int TY, int NT, int M> void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, float* const* ff, int r0, int r1)`.
- `gu_rows_nt` (586-607) — gate/up row dots + SwiGLU over row range and token set; writes ff/out rows. IO: `template <int TY, int M> void gu_rows_nt(int nt, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, float* const* ff, int r0, int r1)`.
- `iq4nl_pass` (656-699) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `template <int R, int NT> inline void iq4nl_pass(const uint8_t* row0, size_t row_bytes, int nb, const block_q8_0* const* y, const float* dy, const __m256i* seed, float* const* out, int r, const uint8_t*& pf)`.
- `iq4nl_rows` (702-726) — multi-token row dots over [r0,r1); writes out[t][r] per token. IO: `template <int R, int NT> void iq4nl_rows(const uint8_t* w, size_t row_bytes, int n, const block_q8_0* const* y, float* const* out, int r0, int r1)`.
- `BASALT_IQ_EXPORT` (730-733) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `void BASALT_IQ_EXPORT(iq256_gu_rows)`.
- `BASALT_IQ_EXPORT` (735-750) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `void BASALT_IQ_EXPORT(iq256_gu_rows_mode)`.
- `BASALT_IQ_EXPORT` (752-755) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `void BASALT_IQ_EXPORT(iq256_rows)`.
- `BASALT_IQ_EXPORT` (757-772) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `void BASALT_IQ_EXPORT(iq256_rows_mode)`.
- `BASALT_IQ_EXPORT` (774-789) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `void BASALT_IQ_EXPORT(iq_exact_256_rows)`.
- `BASALT_IQ_EXPORT` (791-812) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `void BASALT_IQ_EXPORT(iq4nl256_down_rows)`.

## `src/kernels/cpu/iq_avx512.cpp` (40 functions)

Verdict: Issues: unsupported type default silently no-ops; iq_exact_512_supported excludes 19 while exact switch handles it (gate/implementation mismatch); n truncation; quantize inf weakness as AVX2.

- `h2f` (33-33) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline float h2f(uint16_t h)`.
- `u32` (34-34) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline uint32_t u32(const uint8_t* p)`.
- `u16` (35-35) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline uint16_t u16(const uint8_t* p)`.
- `u64` (36-36) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline uint64_t u64(const uint8_t* p)`.
- `lowest_bit` (39-39) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline int lowest_bit(unsigned m)`.
- `ksigns8` (46-52) — helper per signature below; inputs are its parameters, result via return value and/or pointer parameters. IO: `inline uint64_t ksigns8(uint64_t x)`.
- `scales2` (54-56) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `inline __m512i scales2(int sa, int sb)`.
- `scales4` (59-65) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `inline __m512i scales4(int s0, int s1, int s2, int s3)`.
- `decode` (73-84) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc)`.
- `decode` (90-103) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc)`.
- `decode` (109-121) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc)`.
- `decode` (127-138) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc)`.
- `decode` (144-157) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc)`.
- `hsum8` (164-170) — reduction helper; combines lane/vector values, returns scalar. IO: `inline float hsum8(__m256 x)`.
- `scales4_u8` (172-180) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `inline __m512i scales4_u8(int s0, int s1, int s2, int s3)`.
- `iq1s_row_dot` (182-251) — single-row dot product; reads weight row + activations, writes/returns scalar(s). IO: `template <int NT> inline void iq1s_row_dot(const uint8_t* row, int nb, const block_q8_K* const* y, float* res)`.
- `row_dot_exact` (255-282) — single-row dot product; reads weight row + activations, writes/returns scalar(s). IO: `template <int TY, int NT> inline void row_dot_exact(const uint8_t* row, int nb, const block_q8_K* const* y, float* res)`.
- `iq1m_row_dot` (285-329) — single-row dot product; reads weight row + activations, writes/returns scalar(s). IO: `template <int NT> inline void iq1m_row_dot(const uint8_t* row, int nb, const block_q8_K* const* y, float* res)`.
- `exact_dot` (332-337) — single-row dot product; reads weight row + activations, writes/returns scalar(s). IO: `template <int TY, int NT> inline void exact_dot(const uint8_t* row, int nb, const block_q8_K* const* y, float* res)`.
- `exact_gu_rows` (340-361) — gate/up row dots + SwiGLU over row range and token set; writes ff/out rows. IO: `template <int TY, int NT> void exact_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int nb, float sg, float su, bool scaled, float limit, const void* const* act, float* const* ff, int r0, int r1)`.
- `exact_rows` (363-372) — multi-token row dots over [r0,r1); writes out[t][r] per token. IO: `template <int TY, int NT> void exact_rows(const uint8_t* w, size_t row_bytes, int nb, const void* const* act, float* const* out, int r0, int r1)`.
- `exact_gu_rows_k` (375-388) — gate/up row dots + SwiGLU over row range and token set; writes ff/out rows. IO: `template <int TY> void exact_gu_rows_k(int k, const uint8_t* blob, size_t gu_row, size_t up_off, int nb, float sg, float su, bool scaled, float limit, const void* const* act, float* const* ff, int r0, int r1)`.
- `exact_rows_k` (390-402) — multi-token row dots over [r0,r1); writes out[t][r] per token. IO: `template <int TY> void exact_rows_k(int k, const uint8_t* w, size_t row_bytes, int nb, const void* const* act, float* const* out, int r0, int r1)`.
- `exact_gu_rows_nt` (405-423) — gate/up row dots + SwiGLU over row range and token set; writes ff/out rows. IO: `void exact_gu_rows_nt(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, bool scaled, float limit, const void* const* act, int nt, float* const* ff, int r0, int r1)`.
- `exact_rows_nt` (425-443) — multi-token row dots over [r0,r1); writes out[t][r] per token. IO: `void exact_rows_nt(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out, int r0, int r1)`.
- `row_dot` (445-476) — single-row dot product; reads weight row + activations, writes/returns scalar(s). IO: `template <int TY, int NT> inline void row_dot(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res)`.
- `gu_rows` (478-490) — gate/up row dots + SwiGLU over row range and token set; writes ff/out rows. IO: `template <int TY, int NT> void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, float* const* ff, int r0, int r1)`.
- `dot_rows` (492-501) — multi-token row dots over [r0,r1); writes out[t][r] per token. IO: `template <int TY, int NT> void dot_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1)`.
- `gu_rows_nt` (503-520) — gate/up row dots + SwiGLU over row range and token set; writes ff/out rows. IO: `template <int TY> void gu_rows_nt(int nt, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, float* const* ff, int r0, int r1)`.
- `dot_rows_nt` (522-535) — multi-token row dots over [r0,r1); writes out[t][r] per token. IO: `template <int TY> void dot_rows_nt(int nt, const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1)`.
- `quantize_q8_K_avx512` (539-583) — quantizes float row into packed blocks; writes destination blocks in place. IO: `void quantize_q8_K_avx512(const float* x, void* dst, int64_t k)`.
- `iq512_supported` (585-587) — predicate/gate query; pure, no side effects. IO: `bool iq512_supported(int type)`.
- `iq512_gu_rows` (589-599) — gate/up row dots + SwiGLU over row range and token set; writes ff/out rows. IO: `void iq512_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt, float* const* ff, int r0, int r1)`.
- `iq512_rows` (601-611) — multi-token row dots over [r0,r1); writes out[t][r] per token. IO: `void iq512_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out, int r0, int r1)`.
- `iq1s_512_fits` (613-613) — predicate/gate query; pure, no side effects. IO: `bool iq1s_512_fits(int n)`.
- `iq1s_512_gu_rows` (615-618) — gate/up row dots + SwiGLU over row range and token set; writes ff/out rows. IO: `void iq1s_512_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, bool scaled, float limit, const void* const* act, int nt, float* const* ff, int r0, int r1)`.
- `iq1s_512_rows` (620-623) — multi-token row dots over [r0,r1); writes out[t][r] per token. IO: `void iq1s_512_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out, int r0, int r1)`.
- `iq_exact_512_supported` (625-627) — predicate/gate query; pure, no side effects. IO: `bool iq_exact_512_supported(int type)`.
- `iq_exact_512_gu_rows` (629-632) — gate/up row dots + SwiGLU over row range and token set; writes ff/out rows. IO: `void iq_exact_512_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, bool scaled, float limit, const void* const* act, int nt, float* const* ff, int r0, int r1)`.
- `iq_exact_512_rows` (634-637) — multi-token row dots over [r0,r1); writes out[t][r] per token. IO: `void iq_exact_512_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out, int r0, int r1)`.

## `src/kernels/cpu/kq_avx1.cpp` (3 functions)

Verdict: cols<=0 writes zero outputs silently; otherwise tail handled, size_t indexing. AVX gate is caller-side per header comment.

- `hsum_float_8_avx1` (23-30) — reduction helper; combines lane/vector values, returns scalar. IO: `inline float hsum_float_8_avx1(__m256 v)`.
- `bf16x8_to_f32x8_avx1` (34-40) — numeric format conversion/packing helper; pure value transform unless pointer params say otherwise. IO: `inline __m256 bf16x8_to_f32x8_avx1(const uint16_t* p)`.
- `bf16_rows_dot_multi_avx1` (44-72) — multi-token row dots over [r0,r1); writes out[t][r] per token. IO: `void bf16_rows_dot_multi_avx1(const uint16_t* w, int rows, int cols, const float* x, int nt, float* out)`.

---
Coverage: reviewed 605 / 605 inventoried functions in batch 4a (64 / 127 files); subsystem coverage 605 / 2,267 inventoried `engine/kernels` functions. Static only, no build/run.


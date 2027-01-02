// include/basalt/kernels/fp8_prefetch.hpp - the cp.async pipeline arithmetic of the FP8 GEMM
// (include/basalt/kernels/fp8_tma/fp8_gemm.cuh), kept free of CUDA headers so a cpu test can
// prove it for every stage/tile combination (review kernels-a F1).
#pragma once

namespace basalt::kernels {

/// How many K tiles the cp.async kernel may prefetch before its main loop: one group per
/// stage, but never a tile past K. Prefetching all `stages` unconditionally read past both
/// operands whenever K held fewer tiles than stages (K = one block, stages = 2, is a shape
/// the public entry accepts).
constexpr int fp8_cpasync_prefetch_stages(int stages, int tiles_k) {
    if (stages <= 0 || tiles_k <= 0) return 0;
    return stages < tiles_k ? stages : tiles_k;
}

/// The cp.async.wait_group allowance before computing K tile `k_tile`: the groups issued by
/// then are the prefetch plus one refill per earlier tile whose successor exists, and tile
/// `k_tile`'s own group must be complete, so at most (issued - k_tile - 1) groups may still
/// be in flight. That is min(stages - 1, tiles_k - k_tile - 1) for a tile inside K, and 0
/// (wait for everything) outside it.
constexpr int fp8_cpasync_wait_allowance(int stages, int tiles_k, int k_tile) {
    if (stages <= 1 || k_tile < 0 || k_tile >= tiles_k) return 0;
    const int by_stage = stages - 1;
    const int by_tail = tiles_k - k_tile - 1;
    return by_stage < by_tail ? by_stage : by_tail;
}

}  // namespace basalt::kernels

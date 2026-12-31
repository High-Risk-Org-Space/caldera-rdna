// include/basalt/core/memcpy_batch.hpp - a list of copies queued on a stream with one runtime call.
//
// Header-only, so the model libraries and the test programs that do not link `core` use it too.
#pragma once

#include "basalt/gpu/runtime.hpp"

#include <cstddef>
#include <vector>

namespace basalt::core {

/// Queues dsts[i] <- srcs[i], lens[i] bytes each, on `stream` as one batched copy. A call for each copy costs the host
/// about as long as the link takes to move a layer's worth of them, which leaves the launches of the kernels behind it
/// waiting; one call for the list does not. The sources are a card's memory or page-locked host memory, the destinations a
/// card's memory or page-locked host memory (a copy out of a card on that card's own stream included). Returns false,
/// with nothing queued, when the runtime has no batched copy or refuses this one: the caller copies one by one.
inline bool memcpy_batch_async(const std::vector<void*>& dsts, const std::vector<const void*>& srcs,
                               const std::vector<size_t>& lens, cudaStream_t stream) {
    if (dsts.size() != srcs.size() || dsts.size() != lens.size()) return false;   // nothing queued
    if (dsts.empty()) return true;
#if defined(BASALT_BACKEND_HIP)
    // HIP has no cudaMemcpyBatchAsync, and the fake CUDART_VERSION (12000)
    // made this always return false, so peer_copy_verified could never pass
    // on HIP (engine-core 11). Queue the copies individually with
    // hipMemcpyDefault (direction inferred, as the CUDA batch API does):
    // same bytes, same stream order; only the host-call count differs, and
    // peer verification now actually checks this path. On a mid-list
    // failure some copies are queued and false is returned; the caller's
    // one-by-one fallback re-queues the same copies, which is idempotent.
    for (size_t i = 0; i < dsts.size(); ++i) {
        if (lens[i] == 0) continue;
        if (cudaMemcpyAsync(dsts[i], srcs[i], lens[i], cudaMemcpyDefault, stream) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    return true;
#elif CUDART_VERSION >= 13000
    cudaMemcpyAttributes attrs{};
    attrs.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    size_t attrs_from = 0;
    if (cudaMemcpyBatchAsync(dsts.data(), srcs.data(), lens.data(), dsts.size(), &attrs, &attrs_from, 1, stream) == cudaSuccess)
        return true;
    (void) cudaGetLastError();
#endif
    return false;
}

/// Check the actual peer-to-main transfer before trusting the driver's peer access report.
/// Some links accept the copy but return zeros. Check both the batch and its single-copy fallback.
inline bool peer_copy_verified(int peer, cudaStream_t stream) {
    int main = 0;
    if (cudaGetDevice(&main) != cudaSuccess || cudaSetDevice(peer) != cudaSuccess) return false;
    constexpr size_t bytes = 4096;
    void *src = nullptr, *dst = nullptr;
    bool ok = cudaMalloc(&src, bytes) == cudaSuccess && cudaMemset(src, 0xa5, bytes) == cudaSuccess &&
              cudaStreamSynchronize(nullptr) == cudaSuccess;
    ok = cudaSetDevice(main) == cudaSuccess && ok && cudaMalloc(&dst, bytes) == cudaSuccess;
    unsigned char data[bytes]{};
    const auto check = [&](bool batch) {
        if (cudaMemsetAsync(dst, 0, bytes, stream) != cudaSuccess) return false;
        if (batch) {
            if (!memcpy_batch_async({dst}, {src}, {bytes}, stream)) return false;
        } else if (cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            return false;
        }
        if (cudaMemcpyAsync(data, dst, bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) return false;
        for (unsigned char b : data)
            if (b != 0xa5) return false;
        return true;
    };
    ok = ok && check(false) && check(true);
    if (dst) cudaFree(dst);
    if (src && cudaSetDevice(peer) == cudaSuccess) cudaFree(src);
    if (cudaSetDevice(main) != cudaSuccess) ok = false;
    if (!ok) (void) cudaGetLastError();
    return ok;
}

}  // namespace basalt::core

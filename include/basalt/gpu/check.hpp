// include/basalt/gpu/check.hpp - one shared checked-result helper for GPU runtime calls and kernel launches,
// CUDA and HIP alike (docs/review/FINDINGS.md theme 2: bare cuda/hip statements left stale buffers that then
// passed A/B tests or were served as results; HIP branches were systematically less checked than CUDA twins).
//
// The shim in basalt/gpu/runtime.hpp already maps every cuda* name onto its hip* twin, so call sites keep
// writing cuda* and this helper checks the returned code the same way on both backends. This header does not
// include the runtime header itself: the macros name cudaGetErrorString/cudaGetLastError at the call site,
// where the runtime header is already included, which keeps the pure checking logic testable on CPU with fake
// error codes (tests/core/gpu_check_helper_test.cpp).
//
// Success path cost: one compare of the returned code against zero and a predictable branch. The expression
// string, file and line are compile-time constants; the message is only built on failure. No allocation, no
// extra runtime call on success (BASALT_GPU_CHECK_LAUNCH is the one exception: it must call
// cudaGetLastError() because a <<<>>> launch returns nothing).
#pragma once

#include <cstdio>
#include <stdexcept>
#include <string>

namespace basalt::gpu {

/// Thrown by BASALT_GPU_CHECK / BASALT_GPU_CHECK_LAUNCH on a non-success GPU result.
class GpuError : public std::runtime_error {
public:
    GpuError(const std::string& what, int code) : std::runtime_error(what), code_(code) {}
    int code() const { return code_; }

private:
    int code_;
};

namespace detail {

inline std::string gpu_error_message(const char* expr, const char* file, int line, int code, const char* text) {
    return std::string("GPU call failed: ") + expr + " -> " + (text ? text : "unknown error") + " (code " +
           std::to_string(code) + ") at " + file + ":" + std::to_string(line);
}

/// Core check, backend-agnostic: `code` is the runtime result (0 == success on CUDA and HIP alike) and
/// `describe` maps a code to text. Kept free of runtime headers so CPU tests can drive it with fake codes.
template <typename Describe>
inline void check_code(int code, const char* expr, const char* file, int line, Describe&& describe) {
    if (code != 0) throw GpuError(gpu_error_message(expr, file, line, code, describe(code)), code);
}

/// Non-throwing variant for destructors and cleanup paths, where throwing would terminate the process or
/// mask the original failure. Logs the failure and returns false instead of discarding it silently.
template <typename Describe>
inline bool check_code_quiet(int code, const char* expr, const char* file, int line, Describe&& describe) noexcept {
    if (code == 0) return true;
    std::fprintf(stderr, "%s (cleanup path, not thrown)\n",
                 gpu_error_message(expr, file, line, code, describe(code)).c_str());
    return false;
}

}  // namespace detail
}  // namespace basalt::gpu

/// Check a GPU runtime call that returns an error code: BASALT_GPU_CHECK(cudaMemcpy(...));
/// Throws basalt::gpu::GpuError naming the call, the backend's error text, and the source location.
#define BASALT_GPU_CHECK(expr)                                                                 \
    ::basalt::gpu::detail::check_code((int) (expr), #expr, __FILE__, __LINE__,                 \
                                      [](int code_) { return cudaGetErrorString((cudaError_t) code_); })

/// Non-throwing check for destructors/cleanup (free/destroy/unregister/reset): logs on failure, never throws.
#define BASALT_GPU_CHECK_QUIET(expr)                                                           \
    ::basalt::gpu::detail::check_code_quiet((int) (expr), #expr, __FILE__, __LINE__,           \
                                            [](int code_) { return cudaGetErrorString((cudaError_t) code_); })

/// Check the launch that just happened: kernel<<<...>>>(...); BASALT_GPU_CHECK_LAUNCH();
/// A failed launch (bad config, no kernel image, capture misuse) otherwise surfaces later as stale output.
#define BASALT_GPU_CHECK_LAUNCH()                                                              \
    ::basalt::gpu::detail::check_code((int) cudaGetLastError(), "kernel launch", __FILE__, __LINE__, \
                                      [](int code_) { return cudaGetErrorString((cudaError_t) code_); })

/// Check a BLAS call (cublas*/hipblas*): BASALT_BLAS_CHECK(cublasSetStream(...));
/// BLAS status codes are not cudaError_t, so the message carries the numeric status
/// instead of feeding it to cudaGetErrorString (which would print unrelated text).
#define BASALT_BLAS_CHECK(expr)                                                                \
    ::basalt::gpu::detail::check_code((int) (expr), #expr, __FILE__, __LINE__,                 \
                                      [](int) { return "BLAS status"; })

/// Non-throwing BLAS variant for destructors/cleanup: logs on failure, never throws.
#define BASALT_BLAS_CHECK_QUIET(expr)                                                          \
    ::basalt::gpu::detail::check_code_quiet((int) (expr), #expr, __FILE__, __LINE__,           \
                                            [](int) { return "BLAS status"; })

/// Explicit intentional ignore, with the reason at the call site. This is the allowlist mechanism for a single
/// site: the lint (scripts/check_gpu_calls.py) treats BASALT_GPU_IGNORE as checked-by-decision, and the reason
/// string is mandatory so the decision is reviewable. Prefer BASALT_GPU_CHECK_QUIET for cleanup calls.
#define BASALT_GPU_IGNORE(expr, reason)                                                        \
    do {                                                                                       \
        (void) (reason);                                                                       \
        (void) (expr);                                                                         \
    } while (0)

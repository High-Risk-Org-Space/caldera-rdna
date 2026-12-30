// tests/core/gpu_check_helper_test.cpp - the shared checked-GPU-call helper (basalt/gpu/check.hpp) driven with
// fake error codes on CPU: success passes silently, an injected failure surfaces as basalt::gpu::GpuError naming
// the call, code and location, and the non-throwing cleanup variant reports instead of throwing. No GPU touched.
#include "basalt/gpu/check.hpp"

#include <cstdio>
#include <string>

static int g_fail = 0;
#define CHECK(c)                                                                  \
    do {                                                                          \
        if (!(c)) {                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);     \
            ++g_fail;                                                             \
        }                                                                         \
    } while (0)

namespace {

const char* fake_describe(int code) {
    return code == 0 ? "fake success" : code == 2 ? "fake out of memory" : "fake unknown";
}

}  // namespace

int main() {
    using namespace basalt::gpu::detail;

    // Success: no throw, quiet variant reports true.
    bool threw = false;
    try {
        check_code(0, "cudaMemcpy(dst, src, n, kind)", __FILE__, __LINE__, fake_describe);
    } catch (...) {
        threw = true;
    }
    CHECK(!threw);
    CHECK(check_code_quiet(0, "cudaFree(p)", __FILE__, __LINE__, fake_describe));

    // Injected failure: surfaces, with the call, backend text, code and location in the message.
    threw = false;
    try {
        check_code(2, "cudaMalloc(&p, bytes)", "some/file.cpp", 123, fake_describe);
    } catch (const basalt::gpu::GpuError& e) {
        threw = true;
        CHECK(e.code() == 2);
        const std::string msg = e.what();
        CHECK(msg.find("cudaMalloc(&p, bytes)") != std::string::npos);
        CHECK(msg.find("fake out of memory") != std::string::npos);
        CHECK(msg.find("code 2") != std::string::npos);
        CHECK(msg.find("some/file.cpp:123") != std::string::npos);
    }
    CHECK(threw);

    // Cleanup variant: never throws, reports false (and logs to stderr).
    threw = false;
    bool ok = true;
    try {
        ok = check_code_quiet(7, "cudaFree(p)", __FILE__, __LINE__, fake_describe);
    } catch (...) {
        threw = true;
    }
    CHECK(!threw);
    CHECK(!ok);

    // A null description does not crash the message builder.
    threw = false;
    try {
        check_code(9, "kernel launch", __FILE__, __LINE__, [](int) { return (const char*) nullptr; });
    } catch (const basalt::gpu::GpuError& e) {
        threw = true;
        CHECK(std::string(e.what()).find("unknown error") != std::string::npos);
    }
    CHECK(threw);

    // BLAS variant: numeric status in the message, no cuda error text involved.
    threw = false;
    try {
        BASALT_BLAS_CHECK(3);
    } catch (const basalt::gpu::GpuError& e) {
        threw = true;
        CHECK(e.code() == 3);
        CHECK(std::string(e.what()).find("BLAS status") != std::string::npos);
        CHECK(std::string(e.what()).find("code 3") != std::string::npos);
    }
    CHECK(threw);
    BASALT_BLAS_CHECK(0);
    CHECK(!BASALT_BLAS_CHECK_QUIET(5));

    if (g_fail == 0) std::printf("gpu_check_helper_test: all checks passed\n");
    return g_fail == 0 ? 0 : 1;
}

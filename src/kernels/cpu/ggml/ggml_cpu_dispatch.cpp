// Picks the build of the extracted ggml dot products for this CPU: AVX-512 or AVX2 on x86-64 (ggml_cpu_dots.c),
// NEON with the dot product on Arm64 (ggml_cpu_dots_neon.c). Every branch goes through the one
// cpu_kernel_isa selector, so a CPU with none of them gets nullptr / a loud abort instead of
// executing an instruction set it does not have (review kernels-a F6).
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/platform/compiler.hpp"

extern "C" {
const ggml_type_traits_cpu* ggml_get_type_traits_cpu(ggml_type type) {
    namespace cpu = basalt::kernels::cpu;
    switch (cpu::cpu_kernel_isa()) {
        case cpu::CpuKernelIsa::neon:
            if constexpr (basalt::platform::kArm64) return ggml_get_type_traits_cpu_neon(type);
            return nullptr;
        case cpu::CpuKernelIsa::avx512:
            if constexpr (!basalt::platform::kArm64) return ggml_get_type_traits_cpu_avx512(type);
            return nullptr;
        case cpu::CpuKernelIsa::avx2:
            if constexpr (!basalt::platform::kArm64) return ggml_get_type_traits_cpu_avx2(type);
            return nullptr;
        case cpu::CpuKernelIsa::none: return nullptr;
    }
    return nullptr;
}

void ggml_mxfp8_q8_0_prep(int n, const void* y, float* out) {
    namespace cpu = basalt::kernels::cpu;
    switch (cpu::cpu_kernel_isa_or_abort("ggml_mxfp8_q8_0_prep")) {
        case cpu::CpuKernelIsa::neon:
            if constexpr (basalt::platform::kArm64) ggml_mxfp8_q8_0_prep_neon(n, y, out);
            return;
        case cpu::CpuKernelIsa::avx512:
            if constexpr (!basalt::platform::kArm64) ggml_mxfp8_q8_0_prep_avx512(n, y, out);
            return;
        case cpu::CpuKernelIsa::avx2:
            if constexpr (!basalt::platform::kArm64) ggml_mxfp8_q8_0_prep_avx2(n, y, out);
            return;
        case cpu::CpuKernelIsa::none: return;   // unreachable: the selector above aborts
    }
}

void ggml_mxfp8_q8_0_rows(int n, const void* w, size_t stride, const float* const* prep, int nt, float* const* out,
                          int r0, int r1) {
    namespace cpu = basalt::kernels::cpu;
    switch (cpu::cpu_kernel_isa_or_abort("ggml_mxfp8_q8_0_rows")) {
        case cpu::CpuKernelIsa::neon:
            if constexpr (basalt::platform::kArm64) ggml_mxfp8_q8_0_rows_neon(n, w, stride, prep, nt, out, r0, r1);
            return;
        case cpu::CpuKernelIsa::avx512:
            if constexpr (!basalt::platform::kArm64) ggml_mxfp8_q8_0_rows_avx512(n, w, stride, prep, nt, out, r0, r1);
            return;
        case cpu::CpuKernelIsa::avx2:
            if constexpr (!basalt::platform::kArm64) ggml_mxfp8_q8_0_rows_avx2(n, w, stride, prep, nt, out, r0, r1);
            return;
        case cpu::CpuKernelIsa::none: return;   // unreachable: the selector above aborts
    }
}
}

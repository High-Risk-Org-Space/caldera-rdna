#pragma once
// Multi-GPU: make `device` current for a scope and restore the caller's device after it.  An object that owns CUDA
// streams, graphs and buffers on one device (a verify stage, the drafter) wraps its public calls in this, so the
// caller's thread may be on any device.  A negative device, or the device already current, does nothing.
// A failed device query/switch throws (basalt::gpu::GpuError): proceeding on the wrong device silently
// corrupts another card's buffers, which is worse than failing the call (review engine-core 13).

#include "basalt/gpu/check.hpp"
#include "basalt/gpu/runtime.hpp"

namespace basalt::core {

struct OnDevice {
    int previous = -1;
    explicit OnDevice(int device) {
        if (device < 0) return;
        int cur = 0;
        BASALT_GPU_CHECK(cudaGetDevice(&cur));
        if (cur == device) return;
        BASALT_GPU_CHECK(cudaSetDevice(device));
        previous = cur;
    }
    ~OnDevice() { if (previous >= 0) BASALT_GPU_CHECK_QUIET(cudaSetDevice(previous)); }
    OnDevice(const OnDevice&) = delete;
    OnDevice& operator=(const OnDevice&) = delete;
};

}  // namespace basalt::core

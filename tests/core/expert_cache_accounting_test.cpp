// tests/core/expert_cache_accounting_test.cpp - admission never hands out a slot in the shrunk (unmapped)
// tail, and a fill never writes past the capacity of the slot it was given. Host fake for the device arena
// and the virtual-memory calls (GNU --wrap, as in file_expert_landed_test): the segmented arena is host
// memory, shrink/grow only move the live-slot accounting, so the admission/capacity logic runs without a GPU.
// The real unmap/remap behaviour stays with the gpu-labelled expert_cache_segmented_test.
#include "basalt/core/expert_cache.hpp"
#include "basalt/gpu/runtime.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
uintptr_t g_next_handle = 0x1000;
}  // namespace

#if defined(BASALT_BACKEND_HIP)
#define BASALT_WRAP(name) __wrap_hip##name
#else
#define BASALT_WRAP(name) __wrap_cuda##name
#endif
extern "C" {
cudaError_t BASALT_WRAP(Malloc)(void** p, size_t n) {
    *p = std::malloc(n);
    return *p == nullptr ? cudaErrorMemoryAllocation : cudaSuccess;
}
cudaError_t BASALT_WRAP(Free)(void* p) { std::free(p); return cudaSuccess; }
cudaError_t BASALT_WRAP(Memset)(void* p, int v, size_t n) { std::memset(p, v, n); return cudaSuccess; }
cudaError_t BASALT_WRAP(Memcpy)(void* dst, const void* src, size_t n, cudaMemcpyKind) {
    std::memcpy(dst, src, n);
    return cudaSuccess;
}
cudaError_t BASALT_WRAP(MemcpyAsync)(void* dst, const void* src, size_t n, cudaMemcpyKind, cudaStream_t) {
    std::memcpy(dst, src, n);
    return cudaSuccess;
}
cudaError_t BASALT_WRAP(DeviceSynchronize)() { return cudaSuccess; }
cudaError_t BASALT_WRAP(GetLastError)() { return cudaSuccess; }
const char* BASALT_WRAP(GetErrorString)(cudaError_t) { return "host fake"; }
cudaError_t BASALT_WRAP(GetDevice)(int* dev) { *dev = 0; return cudaSuccess; }
}  // extern "C"

#if defined(BASALT_BACKEND_HIP)
extern "C" {
// The HIP virtual-memory entry points vmm.cpp calls, faked over host memory. Signatures use generic
// pointer types: the wrap is by symbol name and the argument registers are the same.
cudaError_t __wrap_hipDeviceGetAttribute(int* value, int, int) { *value = 1; return cudaSuccess; }
cudaError_t __wrap_hipMemGetAllocationGranularity(size_t* g, const void*, int) {
    *g = 4096;   // vmm.cpp rounds this up to its 2 MiB floor
    return cudaSuccess;
}
cudaError_t __wrap_hipMemAddressReserve(void** va, size_t n, size_t, void*, unsigned long long) {
    *va = std::malloc(n);
    return *va == nullptr ? cudaErrorMemoryAllocation : cudaSuccess;
}
cudaError_t __wrap_hipMemAddressFree(void* va, size_t) { std::free(va); return cudaSuccess; }
cudaError_t __wrap_hipMemCreate(void* handle, size_t, const void*, unsigned long long) {
    *static_cast<uintptr_t*>(handle) = ++g_next_handle;
    return cudaSuccess;
}
cudaError_t __wrap_hipMemMap(void*, size_t, size_t, uintptr_t, unsigned long long) { return cudaSuccess; }
cudaError_t __wrap_hipMemUnmap(void*, size_t) { return cudaSuccess; }
cudaError_t __wrap_hipMemRelease(uintptr_t) { return cudaSuccess; }
cudaError_t __wrap_hipMemSetAccess(void*, size_t, const void*, size_t) { return cudaSuccess; }
}  // extern "C"
#else
namespace {
// The CUDA driver entry points vmm.cpp resolves by name, faked over host memory.
int fake_cu_device_get(int* cu, int dev) { *cu = dev; return 0; }
int fake_cu_attribute(int* value, int, int) { *value = 1; return 0; }
int fake_cu_granularity(size_t* g, const void*, int) { *g = 2ull << 20; return 0; }
int fake_cu_reserve(uintptr_t* va, size_t n, size_t, uintptr_t, unsigned long long) {
    void* p = std::malloc(n);
    *va = reinterpret_cast<uintptr_t>(p);
    return p == nullptr ? 2 : 0;
}
int fake_cu_address_free(uintptr_t va, size_t) {
    std::free(reinterpret_cast<void*>(va));
    return 0;
}
int fake_cu_create(uintptr_t* handle, size_t, const void*, unsigned long long) {
    *handle = ++g_next_handle;
    return 0;
}
int fake_cu_release(uintptr_t) { return 0; }
int fake_cu_map(uintptr_t, size_t, size_t, uintptr_t, unsigned long long) { return 0; }
int fake_cu_unmap(uintptr_t, size_t) { return 0; }
int fake_cu_set_access(uintptr_t, size_t, const void*, size_t) { return 0; }
int fake_cu_error_name(int, const char** name) { *name = "host fake"; return 0; }

void* fake_entry(const char* name) {
    const std::string n = name;
    if (n == "cuDeviceGet") return reinterpret_cast<void*>(&fake_cu_device_get);
    if (n == "cuDeviceGetAttribute") return reinterpret_cast<void*>(&fake_cu_attribute);
    if (n == "cuMemGetAllocationGranularity") return reinterpret_cast<void*>(&fake_cu_granularity);
    if (n == "cuMemAddressReserve") return reinterpret_cast<void*>(&fake_cu_reserve);
    if (n == "cuMemAddressFree") return reinterpret_cast<void*>(&fake_cu_address_free);
    if (n == "cuMemCreate") return reinterpret_cast<void*>(&fake_cu_create);
    if (n == "cuMemRelease") return reinterpret_cast<void*>(&fake_cu_release);
    if (n == "cuMemMap") return reinterpret_cast<void*>(&fake_cu_map);
    if (n == "cuMemUnmap") return reinterpret_cast<void*>(&fake_cu_unmap);
    if (n == "cuMemSetAccess") return reinterpret_cast<void*>(&fake_cu_set_access);
    if (n == "cuGetErrorName") return reinterpret_cast<void*>(&fake_cu_error_name);
    return nullptr;
}
}  // namespace
extern "C" {
cudaError_t __wrap_cudaGetDriverEntryPoint(const char* name, void** p, unsigned long long,
                                           enum cudaDriverEntryPointQueryResult* q) {
    *p = fake_entry(name);
    if (q != nullptr) *q = *p != nullptr ? cudaDriverEntryPointSuccess : cudaDriverEntryPointSymbolNotFound;
    return *p != nullptr ? cudaSuccess : cudaErrorSymbolNotFound;
}
cudaError_t __wrap_cudaGetDriverEntryPointByVersion(const char* name, void** p, unsigned int,
                                                    unsigned long long,
                                                    enum cudaDriverEntryPointQueryResult* q) {
    return __wrap_cudaGetDriverEntryPoint(name, p, 0, q);
}
}  // extern "C"
#endif

namespace {

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

using basalt::core::ExpertCache;
using basalt::core::kNotResident;

constexpr int64_t kBlob = 512 << 10;   // 8 slots x 512 KiB = 4 MiB, two 2 MiB segments of 4 slots
constexpr int64_t kSlots = 8;

// Shrink-then-admit, shared counter: after the tail is unmapped, admission stops at the live count even
// though the full slot count is larger; a resident of the tail is not handed out again; grow restores both.
void test_shrink_then_admit() {
    ExpertCache c;
    c.set_segment_bytes(2 << 20);
    std::string err;
    require(c.open(kSlots, 2, 16, kBlob, err), "segmented open failed: " + err);
    require(c.segmented() && c.slots() == kSlots, "segmented cache must start with every slot live");
    for (int64_t e = 0; e < 6; ++e)
        require(c.admit(0, e) == e, "admission before shrink must hand out slots in order");
    require(c.shrink(2 << 20, err), "shrink failed: " + err);
    require(c.slots() == 4 && c.full_slots() == kSlots, "shrink must leave the first segment's 4 slots live");
    require(c.device_slot(3) != nullptr && c.device_slot(4) == nullptr, "live bound after shrink");
    // a new expert must not be admitted into the unmapped tail (slots 4..7), however often it asks
    require(c.admit(0, 6) == kNotResident, "admit after shrink handed out an unmapped tail slot");
    require(c.admit(1, 0) == kNotResident, "admit after shrink handed out an unmapped tail slot (layer 1)");
    // an expert already resident in the tail must not be handed its unmapped slot again
    require(c.admit(0, 5) == kNotResident, "admit returned a resident slot in the unmapped tail");
    require(c.admit(0, 3) == 3, "admit must still return a live resident slot");
    // grow maps the tail again: the refused experts and the tail resident are admissible once more
    require(c.grow(4 << 20, err), "grow failed: " + err);
    require(c.slots() == kSlots, "grow must restore every slot");
    require(c.admit(0, 5) == 5, "tail resident must be handed out again after grow");
    require(c.admit(0, 6) == 6, "admission after grow must resume where it stopped");
    c.close();
}

// Shrink-then-admit, per-layer ranges: each layer's range is clamped to the live slots, so a layer whose
// range lies in the tail admits nothing until a grow, and a partly-live range admits only its live part.
void test_shrink_then_admit_per_layer() {
    ExpertCache c;
    c.set_segment_bytes(2 << 20);
    c.set_per_layer_admission(true);
    std::string err;
    require(c.open(kSlots, 2, 16, kBlob, err), "per-layer segmented open failed: " + err);
    int64_t lo = -1, hi = -1;
    c.layer_slot_range(1, lo, hi);
    require(lo == 4 && hi == 8, "layer 1 range before shrink must be [4, 8)");
    require(c.shrink(2 << 20, err), "shrink failed: " + err);
    require(c.slots() == 4, "shrink must leave 4 live slots");
    c.layer_slot_range(0, lo, hi);
    require(lo == 0 && hi == 4, "layer 0 range after shrink must be [0, 4)");
    c.layer_slot_range(1, lo, hi);
    require(hi <= 4 && lo >= hi, "layer 1 range after shrink must be empty within the live slots");
    require(c.admit(1, 0) == kNotResident, "per-layer admit handed out a tail slot after shrink");
    for (int64_t e = 0; e < 4; ++e)
        require(c.admit(0, e) == e, "per-layer admit within the live range must succeed");
    require(c.admit(0, 4) == kNotResident, "per-layer admit past the live range must refuse");
    require(c.grow(4 << 20, err), "grow failed: " + err);
    require(c.admit(1, 0) == 4, "per-layer admit after grow must use the restored range");
    c.close();
}

// Sized slots: a fill/verify is bounded by THIS slot's capacity, not the largest slot's. Oversize is
// refused (never silently truncated or spilled into the next slot); bytes == 0 means this slot.
void test_sized_slot_capacity() {
    ExpertCache c;
    std::string err;
    require(c.open_sized({256, 4096, 256}, 1, 4, err), "open_sized failed: " + err);
    require(c.slots() == 3, "sized cache must hold 3 slots");
    std::vector<uint8_t> big(4096, 0xAB), small(256, 0xCD);
    // mark the middle slot; an oversize fill of slot 0 must neither succeed nor touch it
    require(c.fill_slot(1, big.data(), nullptr, err, 4096), "fill of the large slot failed: " + err);
    require(!c.fill_slot(0, big.data(), nullptr, err, 4096) && !err.empty(),
            "oversize fill_slot into a 256-byte slot was accepted");
    require(!c.fill_slot_blocking(0, big.data(), err, 4096) && !err.empty(),
            "oversize fill_slot_blocking into a 256-byte slot was accepted");
    require(!c.fill_slot_queued(2, big.data(), err, 4096) && !err.empty(),
            "oversize fill_slot_queued into a 256-byte slot was accepted");
    require(!c.verify_slot(0, big.data(), err, 4096) && !err.empty(),
            "oversize verify_slot of a 256-byte slot was accepted");
    const uint8_t* mid = c.device_slot(1);
    require(mid != nullptr && mid[0] == 0xAB && mid[4095] == 0xAB,
            "an oversize fill spilled into the neighbouring slot");
    // exact capacity and bytes == 0 (this slot) both work, and write only this slot
    require(c.fill_slot(0, small.data(), nullptr, err, 256), "exact-capacity fill failed: " + err);
    require(c.verify_slot(0, small.data(), err, 256), "exact-capacity verify failed: " + err);
    require(c.fill_slot(2, small.data(), nullptr, err, 0), "bytes==0 fill of a small slot failed: " + err);
    require(c.device_slot(2)[0] == 0xCD && c.device_slot(2)[255] == 0xCD, "bytes==0 fill wrote wrong bytes");
    require(c.verify_slot(2, small.data(), err, 0), "bytes==0 verify of a small slot failed: " + err);
    // a negative byte count is refused, not treated as the whole (largest) slot
    require(!c.fill_slot(0, small.data(), nullptr, err, -1) && !err.empty(),
            "negative fill size was accepted");
    c.close();

    // uniform slots keep the old contract: bytes == 0 is the blob, oversize is refused
    ExpertCache u;
    require(u.open(2, 1, 4, 1024, err), "uniform open failed: " + err);
    std::vector<uint8_t> blob(1024, 0x5A), over(2048, 0x5A);
    require(u.fill_slot(0, blob.data(), nullptr, err, 0), "uniform bytes==0 fill failed: " + err);
    require(u.verify_slot(0, blob.data(), err, 0), "uniform bytes==0 verify failed: " + err);
    require(!u.fill_slot(1, over.data(), nullptr, err, 2048) && !err.empty(),
            "oversize uniform fill was accepted");
    u.close();
}

}  // namespace

int main() {
    try {
        test_shrink_then_admit();
        test_shrink_then_admit_per_layer();
        test_sized_slot_capacity();
        std::cout << "expert_cache_accounting_test: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "expert_cache_accounting_test: " << error.what() << '\n';
        return 1;
    }
}

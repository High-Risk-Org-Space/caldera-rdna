// tests/core/checkpoint_deferral_test.cpp - a deferred checkpoint save is never invisible to finish().
//
// Host-backend fault injection (GNU --wrap of the runtime symbols, as in conversation_transfer_test): async copies
// queue without landing until a stream/event synchronize flushes them, so "the bytes are not there yet" is observable
// without a GPU. The regression: a save issued with a null key used to report pending() == nullptr and finish() as a
// no-op while its copy was still queued, so the caller could free/reuse the destination under it. A null-key save
// must land before save() returns; a keyed save must stay pending until finish() waits for it.
#include "basalt/core/checkpoint_transfer.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(BASALT_BACKEND_HIP)
#define BASALT_WRAP(name) __wrap_hip##name
#define BASALT_WRAP_HOST_ALLOC __wrap_hipHostMalloc   // the shim's cudaHostAlloc calls hipHostMalloc
#define BASALT_WRAP_HOST_FREE __wrap_hipHostFree
#else
#define BASALT_WRAP(name) __wrap_cuda##name
#define BASALT_WRAP_HOST_ALLOC __wrap_cudaHostAlloc
#define BASALT_WRAP_HOST_FREE __wrap_cudaFreeHost
#endif

namespace {
struct QueuedCopy { void* dst; const void* src; size_t n; };
std::vector<QueuedCopy> queued;
int event_syncs = 0;
void flush() {
    for (const QueuedCopy& c : queued) std::memcpy(c.dst, c.src, c.n);
    queued.clear();
}
int checks = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}
}  // namespace

extern "C" {
cudaError_t BASALT_WRAP(GetDevice)(int* d) { *d = 0; return cudaSuccess; }
cudaError_t BASALT_WRAP(SetDevice)(int) { return cudaSuccess; }
cudaError_t BASALT_WRAP(GetLastError)() { return cudaSuccess; }
cudaError_t BASALT_WRAP(StreamCreateWithFlags)(cudaStream_t* s, unsigned int) {
    *s = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(0x1001));
    return cudaSuccess;
}
cudaError_t BASALT_WRAP(EventCreateWithFlags)(cudaEvent_t* e, unsigned int) {
    *e = reinterpret_cast<cudaEvent_t>(static_cast<uintptr_t>(0x2001));
    return cudaSuccess;
}
cudaError_t BASALT_WRAP(StreamDestroy)(cudaStream_t) { return cudaSuccess; }
cudaError_t BASALT_WRAP(EventDestroy)(cudaEvent_t) { return cudaSuccess; }
cudaError_t BASALT_WRAP(Malloc)(void** p, size_t n) {
    *p = std::malloc(n);
    if (*p == nullptr) return cudaErrorMemoryAllocation;
    std::memset(*p, 0xAB, n);   // the spare's known contents (the gather kernel does not run on the host fake)
    return cudaSuccess;
}
cudaError_t BASALT_WRAP_HOST_ALLOC(void** p, size_t n, unsigned int) {
    *p = std::malloc(n);
    return *p == nullptr ? cudaErrorMemoryAllocation : cudaSuccess;
}
cudaError_t BASALT_WRAP(Free)(void* p) { std::free(p); return cudaSuccess; }
cudaError_t BASALT_WRAP_HOST_FREE(void* p) { std::free(p); return cudaSuccess; }
cudaError_t BASALT_WRAP(PointerGetAttributes)(cudaPointerAttributes*, const void*) {
    return cudaErrorInvalidValue;   // nothing is page-locked on the host fake: ordinary segments take the bounce buffer
}
cudaError_t BASALT_WRAP(MemcpyAsync)(void* dst, const void* src, size_t n, cudaMemcpyKind, cudaStream_t) {
    queued.push_back({dst, src, n});   // queued, not landed
    return cudaSuccess;
}
cudaError_t BASALT_WRAP(EventRecord)(cudaEvent_t, cudaStream_t) { return cudaSuccess; }
cudaError_t BASALT_WRAP(StreamWaitEvent)(cudaStream_t, cudaEvent_t, unsigned int) { return cudaSuccess; }
cudaError_t BASALT_WRAP(StreamSynchronize)(cudaStream_t) { flush(); return cudaSuccess; }
cudaError_t BASALT_WRAP(EventSynchronize)(cudaEvent_t) { ++event_syncs; flush(); return cudaSuccess; }
}  // extern "C"

using namespace basalt::core;

int main() {
    std::string err;
    std::vector<uint8_t> device(4096, 0x5A), host(4096, 0xEE);
    CheckpointDeferral deferral;
    check(deferral.reserve(host.size(), err), "reserve the spare on the host fake");

    {   // null key: never deferred — the bytes have landed when save() returns, nothing is pending
        check(deferral.save({{host.data(), {{device.data(), device.size()}}}}, nullptr, nullptr, err),
              "null-key save");
        check(deferral.pending() == nullptr, "null-key save leaves nothing pending");
        check(host == device, "null-key save landed before returning (not queued invisibly)");
        check(deferral.finish(err), "finish after a null-key save is a no-op");
    }
    {   // keyed save: pending until finish() waits for the landed event, then the bytes are there
        std::fill(host.begin(), host.end(), 0xEE);
        const int syncs_before = event_syncs;
        check(deferral.save({{host.data(), {{device.data(), device.size()}}}}, nullptr, host.data(), err),
              "keyed deferred save");
        check(deferral.pending() == host.data(), "keyed save is pending");
        check(host[0] == 0xEE && host.back() == 0xEE, "deferred bytes have not landed before finish");
        check(deferral.finish(err), "finish the keyed save");
        check(event_syncs == syncs_before + 1, "finish waited on the landed event");
        check(deferral.pending() == nullptr, "nothing pending after finish");
        // through the bounce buffer from the spare (0xAB on the fake): the copy finish waited for is the one that landed
        check(host[0] == 0xAB && host.back() == 0xAB, "deferred bytes landed at finish");
    }
    std::printf("checkpoint_deferral_test: %d checks passed\n", checks);
    return 0;
}

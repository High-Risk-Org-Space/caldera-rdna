// tests/core/loader_staging_test.cpp - a loader staging slot is never reused under a copy that may still read it.
//
// Host-backend fault injection (GNU --wrap of the runtime symbols, as in conversation_transfer_test): device copies
// queue on the fake, and the event guarding a staging slot can be made to fail its synchronize or its record. The
// regression: take_slot discarded the event-synchronize result and cleared pending, so the next read overwrote the
// staging slot while the H2D copy could still be reading it; the event record that marks a slot pending was likewise
// unchecked. Either failure must fail the run and queue no further copy from the unguarded slot.
#include "basalt/core/loader.hpp"

#include "basalt/gpu/runtime.hpp"
#include "basalt/platform/file.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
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
int copies = 0, event_records = 0, event_syncs = 0;
bool fail_event_sync = false, fail_event_record = false;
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
cudaError_t BASALT_WRAP_HOST_ALLOC(void** p, size_t n, unsigned int) {
    *p = std::malloc(n);
    return *p == nullptr ? cudaErrorMemoryAllocation : cudaSuccess;
}
cudaError_t BASALT_WRAP_HOST_FREE(void* p) { std::free(p); return cudaSuccess; }
cudaError_t BASALT_WRAP(MemcpyAsync)(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t) {
    ++copies;
    return cudaSuccess;
}
cudaError_t BASALT_WRAP(EventRecord)(cudaEvent_t, cudaStream_t) {
    ++event_records;
    return fail_event_record ? cudaErrorUnknown : cudaSuccess;
}
cudaError_t BASALT_WRAP(EventSynchronize)(cudaEvent_t) {
    ++event_syncs;
    return fail_event_sync ? cudaErrorUnknown : cudaSuccess;
}
cudaError_t BASALT_WRAP(StreamSynchronize)(cudaStream_t) { return cudaSuccess; }
cudaError_t BASALT_WRAP(DeviceSynchronize)() { return cudaSuccess; }
}  // extern "C"

using namespace basalt::core;

namespace {
// Three device items on one worker alternate staging slots 0, 1, 0: the third must wait on the first copy's event.
bool run_three(const std::string& path, std::string& err) {
    alignas(16) static uint8_t dev[3][8192];   // destinations a stride apart, so the plan cannot coalesce the items
    LoadPlan plan;
    const int file = plan.file(path);
    for (int i = 0; i < 3; ++i) {
        LoadItem it;
        it.file = file;
        it.off = (uint64_t) i * 4096;
        it.bytes = 4096;
        it.dev = dev[i];
        it.device = 0;
        plan.add(it);
    }
    Loader loader(1);
    return loader.run(plan, err);
}
}  // namespace

int main() {
    const std::string path = (std::filesystem::current_path() / "loader_staging_test.bin").string();
    {
        std::FILE* f = basalt::platform::open_file_utf8(path, "wb");
        check(f != nullptr, "open test file");
        std::vector<uint8_t> bytes(3 * 4096, 0xA5);
        check(std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size(), "write test file");
        std::fclose(f);
    }
    std::string err;

    {   // baseline: every copy queues, the third waits on the first slot's event, the run succeeds
        copies = event_records = event_syncs = 0;
        check(run_three(path, err), ("three device items load: " + err).c_str());
        check(copies == 3 && event_records == 3, "each copy recorded its staging event");
        check(event_syncs >= 1, "slot reuse waited on the previous copy's event");
    }
    {   // the guarding event cannot be waited on: the run fails and the slot is not reused
        copies = event_records = event_syncs = 0;
        fail_event_sync = true;
        err.clear();
        check(!run_three(path, err) && !err.empty(), "failed staging-event sync fails the run");
        check(copies == 2, "no copy queued from the slot whose guard failed");
        fail_event_sync = false;
    }
    {   // the guarding event cannot be recorded: the run fails instead of marking the slot pending on a stale event
        copies = event_records = event_syncs = 0;
        fail_event_record = true;
        err.clear();
        check(!run_three(path, err) && !err.empty(), "failed staging-event record fails the run");
        check(copies == 1, "no further copy after the unguarded one");
        fail_event_record = false;
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
    std::printf("loader_staging_test: %d checks passed\n", checks);
    return 0;
}

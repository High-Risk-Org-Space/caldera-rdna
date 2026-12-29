// tests/core/land_failure_test.cpp - a failed plan/land never releases work or residency it did not prove.
//
// Host-backend fault injection (GNU --wrap of the runtime symbols, as in loader_staging_test): device
// memory is host memory, copies memcpy, kernel launches are no-ops that capture the plan staging, and an
// event synchronize can be made to fail. Two regressions (batch3 engine-core criticals #4 and #6):
//  #4 PeerExperts::raise wrote the go word with the direct plan still in the staging when plan_fetched
//     failed, so the armed kernel ran a share the caller was told had failed. A failed raise must release
//     an explicit empty (abort) plan instead: counts zero, nothing counted as launched, not left armed,
//     and the next share still works.
//  #6 ExpertTier::land logged a failed land-event synchronize and applied residency anyway, so an expert
//     whose copy may not have landed was served from its slot. A failed land must not apply residency:
//     the expert keeps its RAM place, and the failure surfaces to the next lookup instead of being
//     swallowed.
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/peer_experts.hpp"

#include "basalt/gpu/runtime.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/file.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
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
bool fail_event_sync = false;
const void* plan_staging = nullptr;   // the meta block quantize_q8_1_rows_copy would copy to the card
int checks = 0, failures = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what.c_str()); ++failures; }   // keep going: both criticals report
}
uintptr_t next_handle = 0x1000;
}  // namespace

extern "C" {
cudaError_t BASALT_WRAP(GetDevice)(int* d) { *d = 0; return cudaSuccess; }
cudaError_t BASALT_WRAP(SetDevice)(int) { return cudaSuccess; }
cudaError_t BASALT_WRAP(GetDeviceCount)(int* n) { *n = 2; return cudaSuccess; }
cudaError_t BASALT_WRAP(DeviceGetAttribute)(int* v, int, int) { *v = 0; return cudaSuccess; }
cudaError_t BASALT_WRAP(DeviceGetPCIBusId)(char* bus, int len, int) {
    std::snprintf(bus, (size_t) len, "0000:00:00.0");
    return cudaSuccess;
}
cudaError_t BASALT_WRAP(DeviceGetStreamPriorityRange)(int* lo, int* hi) { *lo = 0; *hi = -1; return cudaSuccess; }
cudaError_t BASALT_WRAP(MemGetInfo)(size_t* free_b, size_t* total_b) {
    *free_b = *total_b = size_t{64} << 30;
    return cudaSuccess;
}
cudaError_t BASALT_WRAP(GetLastError)() { return cudaSuccess; }
const char* BASALT_WRAP(GetErrorString)(cudaError_t) { return "host fake error"; }
cudaError_t BASALT_WRAP(Malloc)(void** p, size_t n) {
    *p = std::malloc(n == 0 ? 1 : n);
    return *p == nullptr ? cudaErrorMemoryAllocation : cudaSuccess;
}
cudaError_t BASALT_WRAP(Free)(void* p) { std::free(p); return cudaSuccess; }
cudaError_t BASALT_WRAP(Memset)(void* p, int v, size_t n) { std::memset(p, v, n); return cudaSuccess; }
cudaError_t BASALT_WRAP(MemsetAsync)(void* p, int v, size_t n, cudaStream_t) {
    std::memset(p, v, n);
    return cudaSuccess;
}
cudaError_t BASALT_WRAP(Memcpy)(void* dst, const void* src, size_t n, cudaMemcpyKind) {
    std::memcpy(dst, src, n);
    return cudaSuccess;
}
cudaError_t BASALT_WRAP(MemcpyAsync)(void* dst, const void* src, size_t n, cudaMemcpyKind, cudaStream_t) {
    std::memcpy(dst, src, n);
    return cudaSuccess;
}
cudaError_t BASALT_WRAP_HOST_ALLOC(void** p, size_t n, unsigned int) {
    *p = std::malloc(n == 0 ? 1 : n);
    return *p == nullptr ? cudaErrorMemoryAllocation : cudaSuccess;
}
cudaError_t BASALT_WRAP_HOST_FREE(void* p) { std::free(p); return cudaSuccess; }
cudaError_t BASALT_WRAP(HostRegister)(void*, size_t, unsigned int) { return cudaSuccess; }
cudaError_t BASALT_WRAP(HostUnregister)(void*) { return cudaSuccess; }
cudaError_t BASALT_WRAP(HostGetDevicePointer)(void** dev, void* host, unsigned int) {
    *dev = host;   // mapped host memory is itself, on the host fake
    return cudaSuccess;
}
cudaError_t BASALT_WRAP(StreamCreateWithFlags)(cudaStream_t* s, unsigned int) {
    *s = reinterpret_cast<cudaStream_t>(next_handle += 0x10);
    return cudaSuccess;
}
cudaError_t BASALT_WRAP(StreamCreateWithPriority)(cudaStream_t* s, unsigned int, int) {
    *s = reinterpret_cast<cudaStream_t>(next_handle += 0x10);
    return cudaSuccess;
}
cudaError_t BASALT_WRAP(StreamDestroy)(cudaStream_t) { return cudaSuccess; }
cudaError_t BASALT_WRAP(StreamSynchronize)(cudaStream_t) { return cudaSuccess; }
cudaError_t BASALT_WRAP(StreamQuery)(cudaStream_t) { return cudaSuccess; }
cudaError_t BASALT_WRAP(StreamWaitEvent)(cudaStream_t, cudaEvent_t, unsigned int) { return cudaSuccess; }
cudaError_t BASALT_WRAP(EventCreateWithFlags)(cudaEvent_t* e, unsigned int) {
    *e = reinterpret_cast<cudaEvent_t>(next_handle += 0x10);
    return cudaSuccess;
}
cudaError_t BASALT_WRAP(EventDestroy)(cudaEvent_t) { return cudaSuccess; }
cudaError_t BASALT_WRAP(EventRecord)(cudaEvent_t, cudaStream_t) { return cudaSuccess; }
cudaError_t BASALT_WRAP(EventSynchronize)(cudaEvent_t) {
    return fail_event_sync ? cudaErrorUnknown : cudaSuccess;
}
cudaError_t BASALT_WRAP(EventQuery)(cudaEvent_t) { return cudaSuccess; }
cudaError_t BASALT_WRAP(DeviceSynchronize)() { return cudaSuccess; }

// The armed share's kernel launches (basalt::kernels, wrapped by mangled name): no-ops on the host fake.
// quantize_q8_1_rows_copy captures the plan staging it would copy, so the test can read the counts the
// armed kernel would see when the go word releases it.
void __wrap__ZN6basalt7kernels9wait_wordEPKjjPv(const uint32_t*, uint32_t, void*) {}
void __wrap__ZN6basalt7kernels23quantize_q8_1_rows_copyEPKfllPvPKvS3_iS3_(const float*, int64_t, int64_t, void*,
                                                                          const void* src, void*, int, void*) {
    if (src != nullptr) plan_staging = src;
}
void __wrap__ZN6basalt7kernels21native_expert_groupedERKNS0_18NativeExpertLayoutEPKyPKiS7_S7_S7_llPKvPvPfSA_l(
    const void*, const unsigned long long*, const int32_t*, const int32_t*, const int32_t*, const int32_t*, int64_t,
    int64_t, const void*, void*, float*, void*, int64_t) {}
void __wrap__ZN6basalt7kernels16scatter_rows_f32EPKfPfPKillPvS5_(const float*, float*, const int32_t*, int64_t,
                                                                  int64_t, void*, const int32_t*) {}
}  // extern "C"

using namespace basalt;

namespace {
// PeerExperts' plan staging (Meta in peer_experts.cpp): ptr[1024] u64, start[1025], dst[1024], tok[1024],
// then count[4] = {groups, entries, ...}. The armed kernels read those counts on the card.
constexpr size_t kCountOff = 1024 * 8 + 1025 * 4 + 1024 * 4 + 1024 * 4;
int32_t plan_count(int i) {
    int32_t v = -1;
    std::memcpy(&v, static_cast<const uint8_t*>(plan_staging) + kCountOff + (size_t) i * 4, 4);
    return v;
}

void test_peer_raise_abort() {
    constexpr int64_t kDim = 256;
    std::vector<float> rows(64 * kDim, 0.f), x(kDim, 0.f);
    core::PeerExperts peer;
    std::string err;
    check(peer.open_plain(1, 1, 4, kDim, kDim, rows.data(), err), "open_plain: " + err);
    check(peer.open_scratch(2, 4096, err), "open_scratch: " + err);
    peer.admit(0, 0, 0);   // expert 0 resident in slot 0; experts 1..3 are not
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(12, 12, (int) kDim, (int) kDim);
    std::vector<uint8_t> blob(1024, 0x5A);

    // The fetched plan fails (kind 3 names expert 2, which no scratch slot holds) after the direct plan
    // succeeded with one group/row: the release must be an empty abort plan, not that direct plan.
    check(peer.arm(L, x.data(), 1, 2, 0, err), "arm: " + err);
    check(peer.fetch(1, blob.data(), blob.size()) != nullptr, "fetch expert 1 into scratch");
    const int32_t ids_bad[2] = {0, 2};
    const int32_t kind_bad[2] = {2, 3};
    err.clear();
    check(!peer.raise(0, ids_bad, kind_bad, err) && !err.empty(), "raise with an unfetched kind-3 entry fails");
    check(!peer.armed(), "a failed raise releases the armed share (abort), it does not leave it armed");
    check(plan_staging != nullptr && plan_count(0) == 0 && plan_count(1) == 0,
          "a failed raise released the armed kernel with a non-empty plan (groups/rows not zeroed)");
    check(peer.entries() == 0 && peer.experts() == 0, "a failed raise counted entries as computed");
    check(peer.finish(rows.data(), err), "finish after an aborted raise: " + err);

    // The next share still works: direct expert 0 plus fetched expert 1.
    check(peer.arm(L, x.data(), 1, 2, 0, err), "arm after abort: " + err);
    check(peer.fetch(1, blob.data(), blob.size()) != nullptr, "fetch expert 1 again");
    const int32_t ids_ok[2] = {0, 1};
    const int32_t kind_ok[2] = {2, 3};
    check(peer.raise(0, ids_ok, kind_ok, err), "raise after abort: " + err);
    check(plan_count(0) == 1 && plan_count(1) == 1, "a successful raise stages its direct plan");
    check(peer.run_fetched(err), "run_fetched: " + err);
    check(peer.finish(rows.data(), err), "finish: " + err);
    check(peer.entries() == 2 && peer.experts() == 2, "the successful share counted its two entries");

    // A direct-plan failure (kind 2 names a non-resident expert) also releases only an empty plan.
    check(peer.arm(L, x.data(), 1, 2, 0, err), "arm for plan failure: " + err);
    const int32_t ids_nr[2] = {3, 3};
    const int32_t kind_nr[2] = {2, 2};
    err.clear();
    check(!peer.raise(0, ids_nr, kind_nr, err) && !err.empty(), "raise naming a non-resident expert fails");
    check(plan_count(0) == 0 && plan_count(1) == 0, "a plan failure released a non-empty plan");
    check(peer.entries() == 2, "a plan failure counted entries as computed");
    check(peer.finish(rows.data(), err), "finish after plan failure: " + err);
    peer.close();
}

void test_tier_land_failure() {
    constexpr int kExperts = 8, kSlots = 2, kDim = 256, kQ4K = 12;
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim);
    const uint64_t blob = L.bytes;
    const std::string path = (std::filesystem::current_path() / "land_failure_test.bin").string();
    {
        std::vector<uint8_t> data((size_t) kExperts * blob);
        for (size_t i = 0; i < data.size(); ++i) data[i] = (uint8_t) (i * 131 + 7);
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write((const char*) data.data(), (std::streamsize) data.size());
    }
    const int fd = platform::open_fd_utf8(path);
    check(fd >= 0, "open synthetic pack");

    core::ExpertTierSpec spec;
    spec.area = "basalt test";
    spec.name = "test";
    spec.n_layers = 1;
    spec.n_expert = kExperts;
    spec.top_k = 1;
    spec.n_embd = kDim;
    spec.n_ff = kDim;
    spec.layers.push_back({kQ4K, kQ4K, 0, blob, 0.f});
    spec.path = path;
    spec.fd = fd;
    spec.range = core::FileRange(path, 0, (uint64_t) kExperts * blob);
    spec.diag_tier_ram = kExperts;   // every expert in RAM: the slots are copies the stream moves
    spec.diag_tier_vram = kSlots;
    spec.admit_uses = 1;
    spec.pool_workers = 1;
    core::ExpertTier tier(spec);
    std::vector<float> h_rows(128 * kDim, 0.f);
    core::LoadPlan plan;
    std::string err;
    core::ExpertTier::Reserve reserve;
    bool ok = tier.open(reserve, h_rows.data(), plan, err);
    if (ok) {
        core::Loader loader;
        ok = loader.run(plan, err) && tier.attach(err);
    }
    check(ok, "tier open/attach: " + err);

    const auto promote_and_land = [&](int32_t e) {
        tier.begin_token(1);
        core::ExpertTier::Lookup lk;
        check(tier.lookup(0, &e, 1, lk, err), "lookup: " + err);
        tier.promote(0, lk);
        tier.pump(0, core::ExpertTier::kAllPieces);
    };

    // Baseline: a promotion whose land sync succeeds becomes resident.
    int miss = -1;
    for (int e = 0; e < kExperts; ++e)
        if (tier.locate(0, e).dev == nullptr) { miss = e; break; }
    check(miss >= 0, "a non-resident expert to promote");
    promote_and_land(miss);
    check(tier.locate(0, miss).dev != nullptr, "a landed promotion is resident");

    // The land sync fails: residency must not be applied, the RAM place is kept, and the next lookup
    // surfaces the failure instead of serving the slot.
    int miss2 = -1;
    for (int e = 0; e < kExperts; ++e)
        if (e != miss && tier.locate(0, e).dev == nullptr) { miss2 = e; break; }
    check(miss2 >= 0, "a second non-resident expert to promote");
    fail_event_sync = true;
    promote_and_land(miss2);
    fail_event_sync = false;
    check(tier.locate(0, miss2).dev == nullptr,
          "residency was applied after a failed land sync (expert served from an unproven slot)");
    check(tier.locate(0, miss2).pinned != nullptr, "the expert kept its RAM place after a failed land");
    tier.begin_token(1);
    core::ExpertTier::Lookup lk;
    const int32_t id = miss2;
    err.clear();
    check(!tier.lookup(0, &id, 1, lk, err) && !err.empty(),
          "a failed land was swallowed instead of surfacing to the next lookup");
    tier.settle();
    std::error_code ec;
    std::filesystem::remove(path, ec);
}
}  // namespace

int main() {
    test_peer_raise_abort();
    test_tier_land_failure();
    std::printf("land_failure_test: %d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}

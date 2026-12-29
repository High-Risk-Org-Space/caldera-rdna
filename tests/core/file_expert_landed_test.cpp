// tests/core/file_expert_landed_test.cpp - a planned RAM complement serves no bytes before its reads land, its
// queued after-reads step fails safely after close/destruction, and the read-ahead worker follows the open/close
// cycle. Its own process: it opens an ExpertCache, and a second cache open in the file_expert_source_test process
// fails on a GPU-less HIP runner (sticky runtime state), which would mask the behaviour under test.
#include "basalt/core/expert_source.hpp"
#include "basalt/gpu/runtime.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

// Host fake for the ExpertCache's device arena (GNU --wrap, as in checkpoint_deferral_test): the cache allocation,
// its zeroing and the slot fill land in host memory, so the complement logic runs without a GPU.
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
cudaError_t BASALT_WRAP(MemcpyAsync)(void* dst, const void* src, size_t n, cudaMemcpyKind, cudaStream_t) {
    std::memcpy(dst, src, n);
    return cudaSuccess;
}
cudaError_t BASALT_WRAP(DeviceSynchronize)() { return cudaSuccess; }
cudaError_t BASALT_WRAP(GetLastError)() { return cudaSuccess; }
}  // extern "C"

namespace {

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

struct TempDirectory {
    fs::path path;
    TempDirectory() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() / ("basalt-file-landed-test-" + std::to_string(stamp));
        fs::create_directories(path);
    }
    ~TempDirectory() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

void create_experts(const fs::path& dir, uint64_t bytes, const std::vector<std::pair<uint64_t, char>>& markers) {
    const fs::path file = dir / "experts.bin";
    {
        std::ofstream out(file, std::ios::binary | std::ios::trunc);
        require((bool) out, "could not create synthetic experts file");
        if (bytes > 0) {
            out.seekp((std::streamoff) (bytes - 1));
            out.put('\0');
        }
        require((bool) out, "could not size synthetic experts file");
    }
    for (const auto& [offset, marker] : markers) {
        require(offset < bytes, "synthetic marker lies beyond experts.bin");
        std::fstream file_out(file, std::ios::binary | std::ios::in | std::ios::out);
        require((bool) file_out, "could not open synthetic experts file for markers");
        file_out.seekp((std::streamoff) offset);
        file_out.put(marker);
        require((bool) file_out, "could not write synthetic expert marker");
    }
}

// A planned complement is laid out before its reads land: blob()/resident_blob() must not serve the arena until
// then, the queued after-reads step must fail (not dereference the source) after close/destruction, and the
// read-ahead worker's lifetime follows the open/close cycle (a fresh worker after each reopen).
void test_complement_landed_and_advise_lifecycle() {
    using namespace basalt::core;
    using namespace basalt::kernels::cpu;
    constexpr int64_t layers = 1, experts = 3;
    constexpr int64_t embedding = 2048, feed_forward = 512;
    TempDirectory dir;
    const int t40 = kStqPairTypeBase + (40 - 24) / 2;
    const int t32 = kStqPairTypeBase + (32 - 24) / 2;
    const int t24 = kStqPairTypeBase + (24 - 24) / 2;
    NativeFmt f40, f32_24, f24;
    std::string err;
    require(native_fmt(t40, t40, embedding, feed_forward, f40, err) &&
                native_fmt(t32, t24, embedding, feed_forward, f32_24, err) &&
                native_fmt(t24, t24, embedding, feed_forward, f24, err),
            "native_fmt unavailable for complement-landed test: " + err);
    const uint64_t total = (uint64_t) f40.bytes + f32_24.bytes + f24.bytes;
    std::ostringstream os;
    os << "# experts v8: layer gu_type d_type offset max_blob_bytes up_type (n_expert " << experts
       << ", total " << total << ")\n";
    os << "0 " << t40 << ' ' << t40 << " 0 " << f40.bytes << ' ' << t40 << '\n';
    os << "e 0 0 " << t40 << ' ' << t40 << ' ' << t40 << ' ' << f40.bytes << '\n';
    os << "e 0 1 " << t32 << ' ' << t24 << ' ' << t32 << ' ' << f32_24.bytes << '\n';
    os << "e 0 2 " << t24 << ' ' << t24 << ' ' << t24 << ' ' << f24.bytes << '\n';
    require(expert_layout_load_text(os.str(), layers, experts, err, embedding, feed_forward),
            "could not load synthetic v8 layout for complement-landed test: " + err);
    create_experts(dir.path, total, {{0, 'L'}, {(uint64_t) f40.bytes, 'M'}, {(uint64_t) f40.bytes + f32_24.bytes, 'S'}});
    const std::string path = (dir.path / "experts.bin").string();

    FileExpertSource src;
    require(src.open(FileRange(path), layers, experts, err), "open failed: " + err);
    ExpertCache cache;
    require(cache.open(1, layers, experts, (int64_t) f40.bytes, err), "ExpertCache::open failed: " + err);
    const int32_t sl = cache.admit(0, 0);
    require(sl == 0 && cache.fill_slot(sl, src.blob(0, 0), nullptr, err, (int64_t) f40.bytes),
            "ExpertCache::fill_slot failed: " + err);

    LoadPlan reads;
    require(src.plan_cache_complement(reads, cache, err, /*pin=*/false, {}, -1, 0),
            "plan_cache_complement failed: " + err);
    require(src.complement_ready() && !src.complement_landed(), "planned complement must not claim landed bytes");
    require(src.has_resident(0, 1), "planned complement layout must name its experts");
    require(src.resident_blob(0, 1) == nullptr, "resident_blob served the arena before its reads landed");
    const uint8_t* before = src.blob(0, 1);
    require(before != nullptr && before[0] == 'M', "blob before landing must serve the file bytes");
    const uint8_t* landing = src.landing_blob(0, 1);
    require(landing != nullptr && landing != before, "landing_blob must name where the expert lands");
    Loader loader;
    require(loader.run(reads, err), "loader run failed: " + err);
    require(src.finish_complement(loader.unbuffered(), err), "finish_complement failed: " + err);
    require(src.complement_landed(), "complement must be landed after its reads");
    require(src.resident_blob(0, 1) == landing && landing[0] == 'M', "landed complement must serve its bytes");
    require(src.blob(0, 1) == landing, "blob after landing must serve the RAM copy");

    // advise worker lifecycle: queue work, close (worker stopped/joined), reopen and queue again, repeatedly
    const int32_t ids[3] = {0, 1, 2};
    for (int cycle = 0; cycle < 20; ++cycle) {
        for (int i = 0; i < 50; ++i) src.advise_cpu(0, ids, 3);
        src.close();
        require(src.open(FileRange(path), layers, experts, err), "reopen failed: " + err);
        const uint8_t* b = src.blob(0, 1);
        require(b != nullptr && b[0] == 'M', "reopened source served wrong bytes");
    }

    // the after-reads step of a plan whose source closed first fails instead of touching the dead copy
    {
        LoadPlan stale;
        require(src.plan_cache_complement(stale, cache, err, /*pin=*/false, {}, -1, 0),
                "second plan_cache_complement failed: " + err);
        require(stale.steps().size() == 1, "plan must queue exactly its after-reads step");
        src.close();
        std::string step_err;
        require(!stale.steps()[0](step_err) && !step_err.empty(),
                "after-reads step ran on a closed source");
    }
    // ... and of a plan whose source was destroyed first
    {
        LoadPlan stale;
        {
            auto heap_src = std::make_unique<FileExpertSource>();
            require(heap_src->open(FileRange(path), layers, experts, err), "heap open failed: " + err);
            require(heap_src->plan_cache_complement(stale, cache, err, /*pin=*/false, {}, -1, 0),
                    "heap plan_cache_complement failed: " + err);
        }   // source destroyed with the plan still queued
        std::string step_err;
        require(!stale.steps()[0](step_err) && !step_err.empty(),
                "after-reads step ran on a destroyed source");
    }
    cache.close();
}

}  // namespace

int main() {
    try {
        test_complement_landed_and_advise_lifecycle();
        std::cout << "file_expert_landed_test: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "file_expert_landed_test: " << error.what() << '\n';
        return 1;
    }
}

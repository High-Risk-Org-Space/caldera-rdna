// include/basalt/core/cuda_cc.hpp - the GPU target architecture this build's kernels are compiled for.
//
// On CUDA: 12.0 is a discrete Blackwell card; 12.1 is the integrated Blackwell GPU of a system-on-chip.
// On HIP: targets the RDNA architectures listed in BASALT_HIP_ARCHES (e.g. gfx1201;gfx1101). A card is
// accepted only when its exact gfx arch is in that compiled list (engine-core 37): major/minor alone
// cannot tell gfx1200 from gfx1201, so paths that know the arch name check it exactly, and the
// major/minor check accepts only the families the compiled list covers.
#pragma once

#include <cstddef>
#include <string>

#ifndef BASALT_CUDA_CC
#define BASALT_CUDA_CC 120
#endif

#ifndef BASALT_HIP_ARCHES_STR
#define BASALT_HIP_ARCHES_STR "gfx1201;gfx1101"
#endif

namespace basalt::core {

inline constexpr int kCudaCC = BASALT_CUDA_CC;          ///< 120 or 121 on CUDA
inline constexpr int kCudaCCMajor = kCudaCC / 10;
inline constexpr int kCudaCCMinor = kCudaCC % 10;

namespace detail {
// One arch name with any ":xnack+"/":sramecc+" feature suffix stripped,
// compared against a compiled-list entry of the same form.
inline bool hip_arch_name_eq(const char* a, size_t an, const char* b, size_t bn) {
    size_t i = 0, j = 0;
    while (i < an && a[i] != ':' && j < bn && b[j] != ':') {
        if (a[i] != b[j]) return false;
        ++i;
        ++j;
    }
    return (i == an || a[i] == ':') && (j == bn || b[j] == ':');
}
inline size_t cstr_len(const char* s) {
    size_t n = 0;
    while (s != nullptr && s[n] != '\0') ++n;
    return n;
}
}  // namespace detail

/// Whether the exact HIP arch `arch` (e.g. "gfx1200", suffix allowed) is in
/// the compiled list `list` ("gfx1201,gfx1101" or "gfx1201;gfx1101").
/// Pure and list-parameterized so a CPU test can drive it with injected
/// lists; the build's own list is BASALT_HIP_ARCHES_STR.
inline bool hip_arch_in_list(const char* arch, const char* list) {
    if (arch == nullptr || list == nullptr || arch[0] == '\0') return false;
    const size_t an = detail::cstr_len(arch);
    size_t at = 0;
    const size_t ln = detail::cstr_len(list);
    while (at <= ln) {
        size_t end = at;
        while (end < ln && list[end] != ',' && list[end] != ';') ++end;
        if (end > at && detail::hip_arch_name_eq(arch, an, list + at, end - at)) return true;
        if (end == ln) break;
        at = end + 1;
    }
    return false;
}

/// Whether the exact HIP arch is one this build compiled kernels for.
inline bool hip_arch_compiled(const char* arch) { return hip_arch_in_list(arch, BASALT_HIP_ARCHES_STR); }

/// The compute-capability family of a gfx arch name: gfx1030 -> 10.3,
/// gfx1101 -> 11.0, gfx1151 -> 11.5, gfx1201 -> 12.0 (the variant digit is
/// the last one). False when the name is not gfx + four digits.
inline bool hip_arch_family(const char* arch, int& major, int& minor) {
    if (arch == nullptr || arch[0] != 'g' || arch[1] != 'f' || arch[2] != 'x') return false;
    for (int i = 3; i < 7; ++i)
        if (arch[i] < '0' || arch[i] > '9') return false;
    major = (arch[3] - '0') * 10 + (arch[4] - '0');
    minor = arch[5] - '0';
    return true;
}

/// Whether any arch in `list` is in the major.minor family. This is the
/// strongest check major/minor alone supports: gfx1200 and gfx1201 share
/// 12.0, so a family match still needs the exact check where the arch name
/// is known.
inline bool hip_family_in_list(int major, int minor, const char* list) {
    if (list == nullptr) return false;
    const size_t ln = detail::cstr_len(list);
    size_t at = 0;
    while (at <= ln) {
        size_t end = at;
        while (end < ln && list[end] != ',' && list[end] != ';') ++end;
        if (end > at) {
            char entry[16] = {};
            const size_t n = end - at < sizeof entry - 1 ? end - at : sizeof entry - 1;
            for (size_t i = 0; i < n; ++i) entry[i] = list[at + i];
            int ma = 0, mi = 0;
            if (hip_arch_family(entry, ma, mi) && ma == major && mi == minor) return true;
        }
        if (end == ln) break;
        at = end + 1;
    }
    return false;
}

#if defined(BASALT_BACKEND_HIP)
/// Whether a card of compute capability major.minor is in a family this
/// build compiled for. Exact-arch paths use hip_arch_compiled instead.
inline bool cuda_cc_is_ours(int major, int minor) { return hip_family_in_list(major, minor, BASALT_HIP_ARCHES_STR); }

/// Whether the exact arch name is one this build compiled for.
inline bool cuda_cc_is_ours_arch(const char* arch) { return hip_arch_compiled(arch); }

/// "gfx1201;gfx1101", for messages.
inline std::string cuda_cc_name() { return BASALT_HIP_ARCHES_STR; }
/// "AMD RDNA (gfx1201;gfx1101)", for messages.
inline std::string cuda_cc_dotted() { return std::string("AMD RDNA (") + BASALT_HIP_ARCHES_STR + ")"; }
#else
/// Whether a card of compute capability major.minor runs this build's main kernels.
inline constexpr bool cuda_cc_is_ours(int major, int minor) { return major == kCudaCCMajor && minor == kCudaCCMinor; }

/// On CUDA there is no arch name to check beyond the compute capability.
inline constexpr bool cuda_cc_is_ours_arch(const char*) { return true; }

/// "sm_120" / "sm_121", for messages.
inline std::string cuda_cc_name() { return "sm_" + std::to_string(kCudaCC); }
/// "12.0" / "12.1", for messages.
inline std::string cuda_cc_dotted() { return std::to_string(kCudaCCMajor) + "." + std::to_string(kCudaCCMinor); }
#endif

}  // namespace basalt::core

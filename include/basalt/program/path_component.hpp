// include/basalt/program/path_component.hpp - one path component from an untrusted string (a model name, a plan
// answer's arch, a pack's architecture): the general mechanism against traversal (F-19). A component that is
// joined into a path is either proven to be a single safe component or sanitized into one; separators, ".."
// and control characters can never survive.
#pragma once

#include <string>

namespace basalt::program {

/// True when `s` is exactly one safe path component: [A-Za-z0-9._-], not empty, not "."/"..", no leading dot.
inline bool valid_path_component(const std::string& s) {
    if (s.empty() || s.size() > 128 || s[0] == '.') return false;
    for (unsigned char c : s) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-';
        if (!ok) return false;
    }
    return s != "." && s != "..";
}

/// `s` as one safe path component: every unsafe character becomes '-', leading dots become '-', trailing dots
/// are dropped, length capped. Empty (or all-dots) input becomes "model".
inline std::string sanitize_path_component(const std::string& s) {
    std::string o;
    for (unsigned char c : s) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-';
        o += ok ? (char) c : '-';
        if (o.size() >= 128) break;
    }
    for (size_t i = 0; i < o.size() && o[i] == '.'; ++i) o[i] = '-';
    while (!o.empty() && o.back() == '.') o.pop_back();
    if (o.empty() || o.find_first_not_of('-') == std::string::npos) return "model";
    return o;
}

}  // namespace basalt::program

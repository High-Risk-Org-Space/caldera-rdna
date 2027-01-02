// basalt/model/pack_json.hpp - the small readers every model's pack shares: a meta JSON array as a vector (a missing or
// non-array node reads as empty), a number with its default, a long integer array out of the meta's raw text, the
// layer a tensor's name says, and the pack-bounds validation every family applies to the offsets, sizes and counts a
// pack states (the deepseek41 pattern, shared so a family cannot drift back to trusting them).
#pragma once

#include "basalt/core/model_file.hpp"

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace basalt::model::pack_json {

inline std::vector<double> numbers(const core::Json* j) {
    std::vector<double> v;
    if (j && j->is_array())
        for (const core::Json& x : j->items) v.push_back(x.num());
    return v;
}

inline std::vector<uint64_t> unsigneds(const core::Json* j) {
    std::vector<uint64_t> v;
    if (j && j->is_array())
        for (const core::Json& x : j->items) v.push_back(x.u64());
    return v;
}

inline std::vector<bool> bools(const core::Json* j) {
    std::vector<bool> v;
    if (j && j->is_array())
        for (const core::Json& x : j->items) v.push_back(x.is_number() ? x.num() != 0 : x.b);
    return v;
}

/// One JSON number as an int, exactly: an integer node in range, or a finite integral float in range.
/// False (out untouched) for anything else - a bare (int) cast of an out-of-range or NaN double is UB,
/// and pack metadata is attacker-shaped input to every loader that reads it.
inline bool int_value(const core::Json& x, int& out) {
    if (x.type == core::Json::Type::Int) {
        if (x.neg) {
            if (x.u > (uint64_t) std::numeric_limits<int>::max() + 1) return false;
            out = x.u == (uint64_t) std::numeric_limits<int>::max() + 1 ? std::numeric_limits<int>::min()
                                                                          : -(int) x.u;
        } else {
            if (x.u > (uint64_t) std::numeric_limits<int>::max()) return false;
            out = (int) x.u;
        }
        return true;
    }
    if (x.type != core::Json::Type::Float || !std::isfinite(x.f) || std::trunc(x.f) != x.f ||
        x.f < (double) std::numeric_limits<int>::min() || x.f > (double) std::numeric_limits<int>::max())
        return false;
    out = (int) x.f;
    return true;
}

/// Saturating variant for readers with no error channel: out-of-range clamps, NaN/non-number reads 0,
/// so no input can reach an undefined cast. Readers that can refuse use int_value instead.
inline int int_saturating(const core::Json& x) {
    int v = 0;
    if (int_value(x, v)) return v;
    if (x.type == core::Json::Type::Int) return x.neg ? std::numeric_limits<int>::min()
                                                      : std::numeric_limits<int>::max();
    if (x.type != core::Json::Type::Float || !(x.f == x.f)) return 0;
    return x.f < 0 ? std::numeric_limits<int>::min() : std::numeric_limits<int>::max();
}

inline std::vector<int> ints(const core::Json* j) {
    std::vector<int> v;
    if (j && j->is_array())
        for (const core::Json& x : j->items) v.push_back(int_saturating(x));
    return v;
}

/// A number of the meta; `d` when the node is missing or is not one.
inline double num_or(const core::Json* j, double d) { return j && j->is_number() ? j->num() : d; }

/// The integers of the array `key` names, read from the meta's raw `text`: the meta parser keeps only the head of long
/// arrays, and a table with an entry per vocabulary id is longer. False when the array is missing, empty or malformed.
inline bool int_array(const std::string& text, const char* key, std::vector<int32_t>& out) {
    out.clear();
    const std::string needle = std::string("\"") + key + "\"";
    // Anchor on a real object member: the key must be followed by ':' then '[', and the match must not
    // sit inside a string literal (an even count of unescaped quotes before it on its line is not proof,
    // so scan string state from the start). A nested object holding the same key first is still found
    // first - callers name keys that are unique in the meta - but a mention inside a string is not.
    size_t p = 0;
    for (;;) {
        p = text.find(needle, p);
        if (p == std::string::npos) return false;
        bool in_string = false;
        for (size_t i = 0; i < p; ++i) {
            if (text[i] == '\\') { ++i; continue; }
            if (text[i] == '"') in_string = !in_string;
        }
        size_t q = p + needle.size();
        while (q < text.size() && (text[q] == ' ' || text[q] == '\t' || text[q] == '\n' || text[q] == '\r')) ++q;
        if (!in_string && q < text.size() && text[q] == ':') {
            ++q;
            while (q < text.size() && (text[q] == ' ' || text[q] == '\t' || text[q] == '\n' || text[q] == '\r')) ++q;
            if (q < text.size() && text[q] == '[') { p = q + 1; break; }
        }
        p += needle.size();
    }
    std::vector<int32_t> vals;
    const char* s = text.c_str();
    bool first = true;
    while (p < text.size()) {
        while (p < text.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p;
        if (p < text.size() && s[p] == ']') { out = std::move(vals); return !out.empty(); }
        if (!first) {
            if (p >= text.size() || s[p] != ',') return false;
            ++p;
            while (p < text.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p;
        }
        first = false;
        errno = 0;
        char* end = nullptr;
        const long long v = std::strtoll(s + p, &end, 10);
        if (errno == ERANGE || end == s + p || v < INT32_MIN || v > INT32_MAX) return false;
        vals.push_back((int32_t) v);
        p = (size_t) (end - s);
    }
    return false;
}

/// The layer the tensor `name` belongs to ("blk.<l>.*"); -1 for a global tensor.
inline int tensor_layer(const std::string& name) {
    if (name.compare(0, 4, "blk.") != 0) return -1;
    size_t i = 4;
    int64_t l = 0;
    // Cap while accumulating: blk.9999999999.x must read as no layer, not signed-overflow UB.
    while (i < name.size() && name[i] >= '0' && name[i] <= '9') {
        l = l * 10 + (name[i++] - '0');
        if (l > 1000000) return -1;
    }
    return i < name.size() && name[i] == '.' && i > 4 ? (int) l : -1;
}

/// A non-negative integer node (exact JSON integer, no sign, no fraction); false for anything else. Json::u64()
/// alone ignores the sign and reads a string/float as its magnitude, so offsets and sizes go through here.
inline bool nonneg_int(const core::Json* j, uint64_t& out) {
    if (!j || j->type != core::Json::Type::Int || j->neg) return false;
    out = j->u;
    return true;
}

/// Checked a*b; false on overflow.
inline bool mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

/// Whether [off, off+bytes) lies inside a section of `section_bytes`, without wrapping.
inline bool range_in_section(uint64_t off, uint64_t bytes, uint64_t section_bytes) {
    return off <= section_bytes && bytes <= section_bytes - off;
}

/// One tensor record of meta.tensors, validated against the section it names: the offset is a required
/// non-negative integer, `bytes` (when stated) likewise, offset+bytes inside the section, the shape (when
/// stated) positive integer dimensions whose element count neither overflows nor claims more elements than
/// 16 per stated byte (no stored format packs denser; a shape beside a tiny byte count is a lie either way),
/// and type_id (when stated) a non-negative integer that fits an int. `section` is the record's own section
/// name or `default_section`; a non-string section is refused rather than silently defaulted.
struct TensorRange {
    int type = 0;
    std::vector<uint64_t> shape;
    uint64_t offset = 0;   ///< absolute file offset
    uint64_t bytes = 0;
    std::string section;
};
inline bool tensor_range(const core::ModelFile& file, const std::string& path, const std::string& name,
                         const core::Json& t, const char* default_section, TensorRange& out, std::string& err) {
    if (!t.is_object()) {
        err = path + ": tensor " + name + " is not an object";
        return false;
    }
    out = TensorRange{};
    uint64_t type_id = 0;
    if (const core::Json* tj = t.get("type_id")) {
        if (!nonneg_int(tj, type_id) || type_id > (uint64_t) std::numeric_limits<int>::max()) {
            err = path + ": tensor " + name + " has no valid type_id";
            return false;
        }
        out.type = (int) type_id;
    }
    if (const core::Json* sh = t.get("shape")) {
        if (!sh->is_array() || sh->count != sh->items.size() || sh->items.empty() || sh->items.size() > 8) {
            err = path + ": tensor " + name + " has no valid shape";
            return false;
        }
        uint64_t elements = 1;
        for (const core::Json& d : sh->items) {
            uint64_t dim = 0;
            if (!nonneg_int(&d, dim) || dim == 0 || !mul_u64(elements, dim, elements)) {
                err = path + ": tensor " + name + " has an invalid shape";
                return false;
            }
            out.shape.push_back(dim);
        }
        uint64_t bytes = 0;
        if (const core::Json* bj = t.get("bytes"); bj && nonneg_int(bj, bytes)) {
            uint64_t cap = 0;
            if (!mul_u64(bytes, 16, cap) || elements > cap) {
                err = path + ": tensor " + name + "'s shape claims more elements than its bytes hold";
                return false;
            }
        }
    }
    uint64_t rel = 0;
    if (!nonneg_int(t.get("offset"), rel)) {
        err = path + ": tensor " + name + " has no valid offset";
        return false;
    }
    if (const core::Json* bj = t.get("bytes")) {
        if (!nonneg_int(bj, out.bytes)) {
            err = path + ": tensor " + name + " has an invalid byte size";
            return false;
        }
    }
    out.section = default_section;
    if (const core::Json* s = t.get("section")) {
        if (!s->is_string()) {
            err = path + ": tensor " + name + " names a non-string section";
            return false;
        }
        out.section = s->s;
    }
    const core::ModelFile::Section* sec = file.find(out.section);
    if (!sec) {
        err = path + ": tensor " + name + " names a missing section " + out.section;
        return false;
    }
    if (!range_in_section(rel, out.bytes, sec->bytes)) {
        err = path + ": tensor " + name + " runs past the end of section " + out.section;
        return false;
    }
    out.offset = sec->offset + rel;
    return true;
}

/// Whether one experts.layout layer region - `n_expert` blobs of `blob` bytes at `off` - lies inside the
/// experts section, without the multiplication or the addition wrapping.
inline bool expert_region_in_section(uint64_t off, uint64_t blob, uint64_t n_expert, uint64_t section_bytes) {
    uint64_t region = 0;
    return blob != 0 && n_expert != 0 && mul_u64(blob, n_expert, region) &&
           range_in_section(off, region, section_bytes);
}

}  // namespace basalt::model::pack_json

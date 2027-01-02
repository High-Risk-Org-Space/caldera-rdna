// tests/artifact/gguf_reader_test.cpp - the reader refuses what it cannot arbitrate (synthetic GGUF, no model,
// no GPU).
//
//   1. two tensors with distinct names: the file opens and find() sees both;
//   2. the same name twice: refused at open, and the error names the tensor and the file - GGUF has no
//      index to say which of the two a name means, and find() is first-match, so the alternative is a
//      lookup that silently picks by position.
//
// The fixture is a minimal GGUF v3 written here (header, no metadata, two F32[8] tensors, 32-byte
// alignment), so the test needs neither gguf-py nor a shard.  The file is closed before it is removed.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/model/pack_json.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <thread>
#include <string>
#include <vector>

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

template <class T> void put(std::vector<uint8_t>& b, T v) {
    const auto n = b.size();
    b.resize(n + sizeof(T));
    std::memcpy(b.data() + n, &v, sizeof(T));
}
void put_str(std::vector<uint8_t>& b, const std::string& s) {
    put<uint64_t>(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

// A GGUF v3 file of F32[8] tensors named `names`, laid out 32 bytes apart from a 32-byte-aligned data start.
std::filesystem::path write_gguf(const std::vector<std::string>& names) {
    std::vector<uint8_t> b;
    put<uint32_t>(b, 0x46554747u);   // "GGUF"
    put<uint32_t>(b, 3);
    put<uint64_t>(b, names.size());  // n_tensors
    put<uint64_t>(b, 0);             // n_kv
    for (size_t i = 0; i < names.size(); ++i) {
        put_str(b, names[i]);
        put<uint32_t>(b, 1);         // n_dims
        put<uint64_t>(b, 8);
        put<uint32_t>(b, 0);         // F32
        put<uint64_t>(b, 32 * i);    // offset from data_start
    }
    b.resize((b.size() + 31) / 32 * 32 + 32 * names.size(), 0);
    const auto path = std::filesystem::temp_directory_path() / "gguf_reader_test.gguf";
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(b.data()), (std::streamsize)b.size());
    return path;
}
}  // namespace

int main() {
    std::printf("gguf_reader_test\n");
    {
        const auto path = write_gguf({"blk.0.attn_q.weight", "blk.0.attn_k.weight"});
        std::string err;
        size_t n = 0;
        bool both = false;
        try {
            basalt::GgufFile g(path.string());
            n = g.tensors().size();
            both = g.find("blk.0.attn_q.weight") && g.find("blk.0.attn_k.weight");
        } catch (const std::exception& e) {
            err = e.what();
        }
        std::filesystem::remove(path);
        check(err.empty() && n == 2 && both, "distinct names: the file opens and find() sees both tensors");
    }
    {
        const auto path = write_gguf({"blk.0.attn_q.weight", "blk.0.attn_q.weight"});
        std::string err;
        try {
            basalt::GgufFile g(path.string());
        } catch (const std::exception& e) {
            err = e.what();
        }
        std::filesystem::remove(path);
        check(!err.empty(), "the same name twice: refused at open");
        check(err.find("blk.0.attn_q.weight") != std::string::npos, "  the error names the tensor");
        check(err.find(path.filename().string()) != std::string::npos, "  the error names the file");
        if (!err.empty()) std::printf("  (%s)\n", err.c_str());
    }
    {
        // Type names & block geometry: MXFP4 (39), IQ1_M (29), IQ1_S (19), Q8_K (15)
        int be = 0, bb = 0;
        check(std::strcmp(basalt::ggml_type_name(29), "IQ1_M") == 0, "ggml_type_name(29) is IQ1_M");
        check(std::strcmp(basalt::ggml_type_name(39), "MXFP4") == 0, "ggml_type_name(39) is MXFP4");
        check(basalt::block_geometry(39, be, bb) && be == 32 && bb == 17, "block_geometry(MXFP4) is 32 elems / 17 bytes");
        check(basalt::block_geometry(19, be, bb) && be == 256 && bb == 50, "block_geometry(IQ1_S) is 256 elems / 50 bytes");
        check(basalt::block_geometry(15, be, bb) && be == 256 && bb == 292, "block_geometry(Q8_K) is 256 elems / 292 bytes");
        basalt::TensorInfo mx;
        mx.name = "blk.0.ffn_gate.weight";
        mx.shape = {64, 4};
        mx.type = 39;
        mx.offset = 0;
        check(basalt::tensor_payload_bytes(mx) == 8 * 17, "tensor_payload_bytes computes MXFP4 byte size");
    }
    {
        // Signed MetaValue::num() and large string array (>64 entries skipped without allocating)
        std::vector<uint8_t> b;
        put<uint32_t>(b, 0x46554747u);
        put<uint32_t>(b, 3);
        put<uint64_t>(b, 1);  // n_tensors
        put<uint64_t>(b, 5);  // n_kv
        put_str(b, "s.i8");  put<uint32_t>(b, (uint32_t) basalt::MetaType::I8);  put<int8_t>(b, -1);
        put_str(b, "s.i16"); put<uint32_t>(b, (uint32_t) basalt::MetaType::I16); put<int16_t>(b, -2);
        put_str(b, "s.i32"); put<uint32_t>(b, (uint32_t) basalt::MetaType::I32); put<int32_t>(b, -3);
        put_str(b, "s.i64"); put<uint32_t>(b, (uint32_t) basalt::MetaType::I64); put<int64_t>(b, -4);
        put_str(b, "s.arr"); put<uint32_t>(b, (uint32_t) basalt::MetaType::ARRAY);
        put<uint32_t>(b, (uint32_t) basalt::MetaType::STRING);
        put<uint64_t>(b, 100);
        for (int i = 0; i < 100; ++i) put_str(b, "tok_" + std::to_string(i));
        // 1 MXFP4 tensor [32, 2] = 34 bytes
        put_str(b, "blk.0.mx.weight");
        put<uint32_t>(b, 2);
        put<uint64_t>(b, 32);
        put<uint64_t>(b, 2);
        put<uint32_t>(b, 39);
        put<uint64_t>(b, 0);
        b.resize((b.size() + 31) / 32 * 32 + 34, 0);
        const auto path = std::filesystem::temp_directory_path() / "gguf_reader_meta_test.gguf";
        std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(b.data()), (std::streamsize) b.size());
        bool ok = false;
        try {
            basalt::GgufModel gm({path.string()});
            const basalt::GgufFile& g = gm.meta();
            const basalt::TensorInfo* t = gm.find("blk.0.mx.weight");
            ok = g.get("s.i8")->num() == -1.0 && g.get("s.i16")->num() == -2.0 &&
                 g.get("s.i32")->num() == -3.0 && g.get("s.i64")->num() == -4.0 &&
                 g.get("s.arr")->count == 100 && g.get("s.arr")->items.size() == 64 &&
                 g.get("s.arr")->items[63].s == "tok_63" && t != nullptr && gm.in_bounds(*t, 0);
        } catch (...) {
            ok = false;
        }
        std::filesystem::remove(path);
        check(ok, "signed MetaValue::num(), >64 string array skip, and MXFP4 in_bounds");
    }
    {
        // Overflow/corruption guards: Cursor::str wraparound, huge n_tensors, huge/negative alignment
        auto expect_reject = [&](const std::vector<uint8_t>& raw, const char* label) {
            const auto path = std::filesystem::temp_directory_path() / "gguf_reader_bad_test.gguf";
            std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(raw.data()), (std::streamsize) raw.size());
            bool rejected = false;
            try {
                basalt::GgufFile g(path.string());
            } catch (const std::runtime_error&) {
                rejected = true;
            }
            std::filesystem::remove(path);
            check(rejected, label);
        };
        {   // Cursor::str() 64-bit wraparound (length = UINT64_MAX)
            std::vector<uint8_t> b;
            put<uint32_t>(b, 0x46554747u); put<uint32_t>(b, 3);
            put<uint64_t>(b, 0); put<uint64_t>(b, 1);
            put<uint64_t>(b, ~0ull);
            b.resize(64, 0);
            expect_reject(b, "Cursor::str rejects UINT64_MAX wraparound length");
        }
        {   // Implausible n_tensors rejected before reserve()
            std::vector<uint8_t> b;
            put<uint32_t>(b, 0x46554747u); put<uint32_t>(b, 3);
            put<uint64_t>(b, 1ull << 50); put<uint64_t>(b, 0);
            expect_reject(b, "implausible n_tensors rejected before reserve()");
        }
        {   // general.alignment = UINT64_MAX wraparound
            std::vector<uint8_t> b;
            put<uint32_t>(b, 0x46554747u); put<uint32_t>(b, 3);
            put<uint64_t>(b, 0); put<uint64_t>(b, 1);
            put_str(b, "general.alignment");
            put<uint32_t>(b, (uint32_t) basalt::MetaType::U64);
            put<uint64_t>(b, ~0ull);
            b.resize(128, 0);
            expect_reject(b, "general.alignment = UINT64_MAX wraparound rejected");
        }
        {   // Negative signed general.alignment rejected
            std::vector<uint8_t> b;
            put<uint32_t>(b, 0x46554747u); put<uint32_t>(b, 3);
            put<uint64_t>(b, 0); put<uint64_t>(b, 1);
            put_str(b, "general.alignment");
            put<uint32_t>(b, (uint32_t) basalt::MetaType::I32);
            put<int32_t>(b, -32);
            b.resize(128, 0);
            expect_reject(b, "negative signed general.alignment rejected");
        }
    }
    {
        // Pack bounds: a tensor's stated extent must lie in the data section, duplicate keys are refused,
        // and a wrapping shape reports no elements instead of a small count.
        auto expect_reject = [&](const std::vector<uint8_t>& raw, const char* label) {
            const auto path = std::filesystem::temp_directory_path() / "gguf_reader_bad_test.gguf";
            std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(raw.data()), (std::streamsize) raw.size());
            bool rejected = false;
            try {
                basalt::GgufFile g(path.string());
            } catch (const std::runtime_error&) {
                rejected = true;
            }
            std::filesystem::remove(path);
            check(rejected, label);
        };
        auto one_tensor = [&](uint64_t dim0, uint64_t dim1, uint64_t offset) {
            std::vector<uint8_t> b;
            put<uint32_t>(b, 0x46554747u); put<uint32_t>(b, 3);
            put<uint64_t>(b, 1); put<uint64_t>(b, 0);
            put_str(b, "blk.0.w");
            put<uint32_t>(b, 2); put<uint64_t>(b, dim0); put<uint64_t>(b, dim1);
            put<uint32_t>(b, 0);  // F32
            put<uint64_t>(b, offset);
            b.resize((b.size() + 31) / 32 * 32 + 64, 0);
            return b;
        };
        expect_reject(one_tensor(8, 1, 4096), "tensor offset past the data section rejected");
        expect_reject(one_tensor(1ull << 32, 1ull << 32, 0), "tensor shape [2^32, 2^32] (wrapping elements) rejected");
        expect_reject(one_tensor(0, 8, 0), "tensor shape with a zero dimension rejected");
        expect_reject(one_tensor(8, 1, ~0ull), "tensor offset 2^64-1 rejected");
        {   // duplicate metadata key: first-match would silently win
            std::vector<uint8_t> b;
            put<uint32_t>(b, 0x46554747u); put<uint32_t>(b, 3);
            put<uint64_t>(b, 0); put<uint64_t>(b, 2);
            put_str(b, "general.architecture"); put<uint32_t>(b, (uint32_t) basalt::MetaType::STRING); put_str(b, "llama");
            put_str(b, "general.architecture"); put<uint32_t>(b, (uint32_t) basalt::MetaType::STRING); put_str(b, "qwen3");
            b.resize((b.size() + 31) / 32 * 32, 0);
            expect_reject(b, "duplicate metadata key rejected");
        }
        basalt::TensorInfo wrap;
        wrap.shape = {1ull << 32, 1ull << 32};
        check(wrap.elements() == 0, "elements() of [2^32, 2^32] is 0, not a wrapped 0-size copy");
        basalt::TensorInfo ok;
        ok.shape = {8, 4};
        check(ok.elements() == 32, "elements() of [8, 4] is 32");
    }
    {
        // F-03 residual: tensor_data() itself is checked, and a virtual view is bound at open.
        const auto path = write_gguf({"blk.0.attn_q.weight"});
        bool legit = false, crafted = false, past_end = false;
        try {
            basalt::GgufFile g(path.string());
            const basalt::TensorInfo* t = g.find("blk.0.attn_q.weight");
            legit = t != nullptr && g.tensor_data(*t) != nullptr;
            basalt::TensorInfo bad = *t;
            bad.offset = ~0ull;
            try { (void) g.tensor_data(bad); } catch (const std::runtime_error&) { crafted = true; }
            bad.offset = g.file_size();   // payload would run past the mapping
            try { (void) g.tensor_data(bad); } catch (const std::runtime_error&) { past_end = true; }
        } catch (...) {
        }
        std::filesystem::remove(path);
        check(legit, "tensor_data of a real tensor returns its payload");
        check(crafted, "tensor_data with offset 2^64-1 refused, no unchecked pointer");
        check(past_end, "tensor_data with payload past EOF refused");
    }
    {
        // A registered virtual view whose tensor lies outside the file is refused at open;
        // the same view with the tensor inside opens and reads.
        const auto path = std::filesystem::temp_directory_path() / "gguf_reader_virtual_test.bin";
        { std::ofstream(path, std::ios::binary).write(std::string(256, '\x07').data(), 256); }
        auto view = [](uint64_t offset) {
            auto v = std::make_shared<basalt::VirtualGguf>();
            basalt::TensorInfo t;
            t.name = "blk.0.w";
            t.shape = {8};
            t.type = 0;   // F32, 32 bytes
            t.offset = offset;
            v->tensors.push_back(t);
            return v;
        };
        basalt::gguf_register_virtual(path.string(), view(4096));
        bool rejected = false;
        try { basalt::GgufFile g(path.string()); } catch (const std::runtime_error&) { rejected = true; }
        check(rejected, "virtual view with tensor past EOF refused at open");
        basalt::gguf_register_virtual(path.string(), view(64));
        bool opened = false;
        try {
            basalt::GgufFile g(path.string());
            const basalt::TensorInfo* t = g.find("blk.0.w");
            opened = t != nullptr && g.tensor_data(*t)[0] == 0x07;
        } catch (...) {
        }
        check(opened, "virtual view with tensor inside the file opens and reads");
        std::filesystem::remove(path);
    }
    {
        // Virtual registry (F-04): a differently-spelled path finds the view, concurrent
        // register/open does not race, and a file changed after registration is refused
        // as stale instead of read through the old offsets.
        const auto path = std::filesystem::temp_directory_path() / "gguf_reader_virtual_stale.bin";
        { std::ofstream(path, std::ios::binary).write(std::string(256, '\x07').data(), 256); }
        auto v = std::make_shared<basalt::VirtualGguf>();
        basalt::TensorInfo t;
        t.name = "blk.0.w"; t.shape = {8}; t.type = 0; t.offset = 64;
        v->tensors.push_back(t);
        basalt::gguf_register_virtual(path.string(), v);
        bool spelled = false;
        try {
            basalt::GgufFile g((path.parent_path() / "." / path.filename()).string());
            spelled = g.is_virtual() && g.find("blk.0.w") != nullptr;
        } catch (...) {}
        check(spelled, "virtual view found via a differently-spelled path");
        std::atomic<int> opened{0};
        {
            std::thread reg([&] {
                for (int i = 0; i < 50; ++i) basalt::gguf_register_virtual(path.string(), v);
            });
            std::thread opn([&] {
                for (int i = 0; i < 50; ++i) {
                    try { basalt::GgufFile g(path.string()); ++opened; } catch (...) {}
                }
            });
            reg.join(); opn.join();
        }
        check(opened == 50, "concurrent virtual register/open all succeed");
        { std::ofstream(path, std::ios::binary | std::ios::app).put('\x08'); }
        bool stale = false;
        try { basalt::GgufFile g(path.string()); } catch (const std::runtime_error&) { stale = true; }
        check(stale, "file changed after registration: stale virtual view refused");
        std::filesystem::remove(path);
    }
    {
        // pack_json (F-07/F-08): checked casts, anchored int_array, capped tensor_layer.
        using namespace basalt::model::pack_json;
        basalt::core::Json j;
        int out = 7;
        j.type = basalt::core::Json::Type::Float; j.f = 3.0;
        check(int_value(j, out) && out == 3, "pack_json int_value: integral float");
        j.f = 1e30; check(!int_value(j, out), "pack_json int_value: out-of-range float refused");
        j.f = std::numeric_limits<double>::quiet_NaN();
        check(!int_value(j, out) && int_saturating(j) == 0, "pack_json: NaN refused / saturates to 0");
        j.type = basalt::core::Json::Type::Int; j.neg = true; j.u = 2147483648ull;
        check(int_value(j, out) && out == std::numeric_limits<int>::min(), "pack_json int_value: INT_MIN exact");
        j.neg = false; j.u = 9999999999ull;
        check(!int_value(j, out) && int_saturating(j) == std::numeric_limits<int>::max(),
              "pack_json: huge int refused / saturates");
        std::vector<int32_t> arr{9, 9};
        check(int_array("{\"note\":\"\\\"k\\\":[7]\",\"k\":[1,-2,3]}", "k", arr) &&
                  (arr == std::vector<int32_t>{1, -2, 3}),
              "pack_json int_array: string mention skipped, real member read");
        check(!int_array("{\"k\":[1,99999999999999999999]}", "k", arr) && arr.empty(),
              "pack_json int_array: overflow refused, output cleared");
        check(!int_array("{\"k\":[1 2]}", "k", arr) && arr.empty(),
              "pack_json int_array: missing comma refused, output cleared");
        check(tensor_layer("blk.12.attn.weight") == 12 && tensor_layer("blk.9999999999.x") == -1 &&
                  tensor_layer("token_embd.weight") == -1,
              "pack_json tensor_layer: normal layer, overflow name is no layer");
    }
    std::printf(g_fail ? "gguf_reader_test: %d FAILED\n" : "gguf_reader_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}

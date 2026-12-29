// tests/models/hy4flash/malformed_pack_test.cpp - malformed packs against the hy4flash reader
// (tests/common/malformed_pack.hpp): tensor/expert offsets bound; Engram rows bound by section.
// Every case runs the real open_pack in a bounded child process. No GPU, no real pack.
#include "common/malformed_pack.hpp"
#include "models/hy4flash/pack.hpp"

#include <string>
#include <vector>

namespace {
using namespace malformed_pack;
using O = Outcome;

PackSpec legit() {
    const std::string meta =
        R"({"arch":"hy4flash","geometry":{)"
        R"("block_count":3,"nextn_predict_layers":1,"embedding_length":256,)"
        R"("feed_forward_length":256,"leading_dense_block_count":1,"attention.q_lora_rank":32,)"
        R"("attention.kv_lora_rank":512,"attention.key_length_mla":256,)"
        R"("attention.value_length_mla":256,"rope.dimension_count":64,"expert_count":4,)"
        R"("expert_used_count":2,"expert_feed_forward_length":1536,"expert_shared_count":1,)"
        R"("expert_latent_length":1536,"hyper_connection.count":4,"attention.sliding_window":512,)"
        R"("attention.indexer.head_count":2,"attention.indexer.key_length":128,)"
        R"("attention.indexer.top_k":8,"attention.indexer.kpool":4,"context_length":4096,)"
        R"("attention.head_count":[8,8],"attention.sliding_window_pattern":[1,0],)"
        R"("attention.indexer.types":[0,1],"vocab_size":8},)"
        R"("tensors":{"a.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":0,"section":"gguf"},)"
        R"("b.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":4096,"section":"gguf"}}})";
    PackSpec s;
    s.sections = {{"meta", meta},
                  {"gguf", std::string(8192, '\0')},
                  {"experts", std::string(8192, '\0')},
                  {"experts.layout", "# experts v6\n1 16 18 0 64\n"}};
    return s;
}

auto meta_mut(std::string from, std::string to) {
    return [from = std::move(from), to = std::move(to)](PackSpec& s) {
        return mutate_section(s, "meta", from, to);
    };
}
auto layout_mut(std::string from, std::string to) {
    return [from = std::move(from), to = std::move(to)](PackSpec& s) {
        return mutate_section(s, "experts.layout", from, to);
    };
}

std::vector<Case> cases() {
    std::vector<Case> c = container_cases();
    const std::string a = R"("a.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":0)";
    c.insert(c.end(), {
        {"tensor_offset_past_section", O::Reject, O::Reject, "offset+bytes bound against the section",
         meta_mut(a, R"("a.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":1099511627776)")},
        {"tensor_bytes_past_section", O::Reject, O::Reject, "bytes bound against the section",
         meta_mut(a, R"("a.weight":{"type_id":0,"shape":[4],"bytes":1099511627776,"offset":0)")},
        {"tensor_offset_wrap", O::Reject, O::Reject, "2^64-1 is past the section, no wrap to a small offset",
         meta_mut(a, R"("a.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":18446744073709551615)")},
        {"tensor_missing_offset", O::Reject, O::Reject, "a missing offset is refused, not dereferenced",
         meta_mut(R"(,"offset":0)", "")},
        {"tensor_offset_negative", O::Reject, O::Reject, "-16 must not read as 16",
         meta_mut(a, R"("a.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":-16)")},
        {"tensor_offset_string", O::Reject, O::Reject, "a string offset must not read as 0",
         meta_mut(a, R"("a.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":"0")")},
        {"tensor_shape_huge", O::Reject, O::Reject, "shape product overflows any byte count",
         meta_mut(R"("shape":[4],"bytes":16,"offset":0)",
                  R"("shape":[18446744073709551615,18446744073709551615],"bytes":16,"offset":0)")},
        {"tensor_shape_negative", O::Reject, O::Reject, "a -4 dimension must not read as 4",
         meta_mut(R"("shape":[4],"bytes":16,"offset":0)", R"("shape":[-4],"bytes":16,"offset":0)")},
        {"duplicate_tensor_name", O::Reject, O::Reject, "duplicate JSON keys are refused, not overwritten",
         meta_mut(R"("b.weight")", R"("a.weight")")},

        {"geometry_vocab_huge", O::Reject, O::Reject, "vocab_size 2^31-1 refused",
         meta_mut(R"("vocab_size":8)", R"("vocab_size":2147483647)")},
        {"expert_layout_offset_past_section", O::Reject, O::Reject, "layout region bound against experts",
         layout_mut("1 16 18 0 64", "1 16 18 1099511627776 64")},
        {"expert_layout_blob_wrap", O::Reject, O::Reject, "blob 2^64-1 must not wrap",
         layout_mut("1 16 18 0 64", "1 16 18 0 18446744073709551615")},
        {"expert_layout_duplicate_layer", O::Reject, O::Reject, "a layer listed twice is refused",
         layout_mut("1 16 18 0 64\n", "1 16 18 0 64\n1 16 18 256 64\n")},
    });
    return c;
}
}  // namespace

int main(int argc, char** argv) {
    return test_main(argc, argv, "hy4flash", legit(), cases(),
                     [](const std::string& path, std::string& err) {
                         basalt::models::hy4flash::Pack p;
                         return basalt::models::hy4flash::open_pack(path, p, err);
                     });
}

// tests/models/mistral5/malformed_pack_test.cpp - malformed packs against the mistral5 reader
// (tests/common/malformed_pack.hpp): tensor/expert offsets bound, negative geometry refused.
// Every case runs the real open_pack in a bounded child process. No GPU, no real pack.
#include "common/malformed_pack.hpp"
#include "models/mistral5/pack.hpp"

#include <string>
#include <vector>

namespace {
using namespace malformed_pack;
using O = Outcome;

PackSpec legit() {
    const std::string meta =
        R"({"arch":"mistral5","gguf_kv":{)"
        R"("mistral5.layer_pattern":"ME-","mistral5.embedding_length":256,)"
        R"("mistral5.feed_forward_length":256,"mistral5.vocab_size":8,"mistral5.context_length":4096,)"
        R"("mistral5.attention.layer_norm_rms_epsilon":0.00001,"mistral5.attention.head_count":2,)"
        R"("mistral5.attention.key_length":256,"mistral5.attention.indexer.head_count":2,)"
        R"("mistral5.attention.indexer.key_length":128,"mistral5.attention.indexer.top_k":128,)"
        R"("mistral5.attention.indexer.layer_norm_epsilon":0.000001,"mistral5.gdp.head_count":2,)"
        R"("mistral5.gdp.householder_count":2,"mistral5.gdp.conv_kernel":4,)"
        R"("mistral5.gdp.key_length":128,"mistral5.gdp.value_length":64,)"
        R"("mistral5.residual.stream_count":3,"mistral5.residual.max_forget":0.1,)"
        R"("mistral5.expert_count":4,"mistral5.expert_used_count":2,)"
        R"("mistral5.expert_feed_forward_length":256,"mistral5.expert_latent_length":256,)"
        R"("mistral5.expert_weights_scale":1.0,"mistral5.activation_clamp":16.0},)"
        R"("tensors":{"a.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":0,"section":"gguf"},)"
        R"("b.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":4096,"section":"gguf"}}})";
    PackSpec s;
    s.sections = {{"meta", meta},
                  {"gguf", std::string(8192, '\0')},
                  {"experts", std::string(8192, '\0')},
                  {"experts.layout", "0 39 39 0 64\n"}};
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

        {"geometry_embedding_negative", O::Reject, O::Reject, "-256 is divisible by 256 but not a width",
         meta_mut(R"("mistral5.embedding_length":256)", R"("mistral5.embedding_length":-256)")},
        {"geometry_vocab_huge", O::Reject, O::Reject, "vocab_size 2^31-1 refused",
         meta_mut(R"("mistral5.vocab_size":8)", R"("mistral5.vocab_size":2147483647)")},
        {"geometry_head_count_zero", O::Reject, O::Reject, "0 heads refused",
         meta_mut(R"("mistral5.attention.head_count":2)", R"("mistral5.attention.head_count":0)")},
        {"expert_layout_offset_past_section", O::Reject, O::Reject, "layout region bound against experts",
         layout_mut("0 39 39 0 64", "0 39 39 1099511627776 64")},
        {"expert_layout_blob_wrap", O::Reject, O::Reject, "blob 2^64-1 must not wrap",
         layout_mut("0 39 39 0 64", "0 39 39 0 18446744073709551615")},
        {"expert_layout_duplicate_layer", O::Reject, O::Reject, "a layer listed twice is refused",
         layout_mut("0 39 39 0 64\n", "0 39 39 0 64\n0 39 39 256 64\n")},
    });
    return c;
}
}  // namespace

int main(int argc, char** argv) {
    return test_main(argc, argv, "mistral5", legit(), cases(),
                     [](const std::string& path, std::string& err) {
                         basalt::models::mistral5::Pack p;
                         return basalt::models::mistral5::open_pack(path, p, err);
                     });
}

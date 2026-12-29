// tests/models/glm5next/malformed_pack_test.cpp - malformed-pack characterization for the glm5next reader
// (tests/common/malformed_pack.hpp): a legitimate minimal pack must load, and each malformation's current
// outcome (accept / reject / crash) is pinned so the pack-bounds step can flip it to a clean rejection.
// Every case runs the real open_pack in a bounded child process. No GPU, no real pack.
#include "common/malformed_pack.hpp"
#include "models/glm5next/pack.hpp"

#include <string>
#include <vector>

namespace {
using namespace malformed_pack;
using O = Outcome;

PackSpec legit() {
    const std::string meta =
        R"({"arch":"glm5next","geometry":{)"
        R"("block_count":2,"nextn_predict_layers":0,"leading_dense_block_count":1,"embedding_length":256,)"
        R"("vocab_size":3,"attention.head_count":2,"attention.key_length":16,"attention.value_length":16,)"
        R"("attention.q_lora_rank":32,"attention.kv_lora_rank":32,"kda.head_dim":16,"ssm.conv_kernel":4,)"
        R"("kda.gate_lower_bound":-5.0,"attention.indexer.head_count":2,"attention.indexer.key_length":16,)"
        R"("attention.indexer.top_k":1,"attention.indexer.kpool":2,"expert_count":4,"expert_used_count":2,)"
        R"("expert_shared_count":1,"expert_feed_forward_length":16,"feed_forward_length":32,)"
        R"("expert_weights_scale":2.5,"hyper_connection.count":4,"hyper_connection.epsilon":0.000001,)"
        R"("hyper_connection.sinkhorn_iterations":20,"attention.layer_norm_rms_epsilon":0.00001,)"
        R"("context_length":4096,"attention.head_count_kv":[0,1]},)"
        R"("tensors":{"a.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":0,"section":"gguf"},)"
        R"("b.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":4096,"section":"gguf"}}})";
    PackSpec s;
    s.sections = {{"meta", meta},
                  {"gguf", std::string(8192, '\0')},
                  {"experts", std::string(1024, '\0')},
                  {"experts.layout", "# experts v6: layer gu_type d_type offset blob_bytes\n1 16 18 0 64\n"}};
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
        {"tensor_offset_past_section", O::Reject, O::Reject, "offset+bytes never checked against the section",
         meta_mut(a, R"("a.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":1099511627776)")},
        {"tensor_bytes_past_section", O::Reject, O::Reject, "bytes never checked against the section",
         meta_mut(a, R"("a.weight":{"type_id":0,"shape":[4],"bytes":1099511627776,"offset":0)")},
        {"tensor_offset_wrap", O::Reject, O::Reject, "section offset + 2^64-1 wraps to a small absolute offset",
         meta_mut(a, R"("a.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":18446744073709551615)")},
        {"tensor_missing_offset", O::Reject, O::Reject, "t.get(\"offset\")->u64() dereferences null",
         meta_mut(R"(,"offset":0,"section":"gguf")", R"(,"section":"gguf")")},
        {"tensor_offset_negative", O::Reject, O::Reject, "Json::u64() ignores the sign, -16 reads as 16",
         meta_mut(a, R"("a.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":-16)")},
        {"tensor_offset_string", O::Reject, O::Reject, "a string offset reads as u64 0",
         meta_mut(a, R"("a.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":"0")")},
        {"tensor_shape_huge", O::Reject, O::Reject, "shape product would overflow any byte count",
         meta_mut(R"("shape":[4],"bytes":16,"offset":0)",
                  R"("shape":[18446744073709551615,18446744073709551615],"bytes":16,"offset":0)")},
        {"tensor_shape_negative", O::Reject, O::Reject, "a -4 dimension reads as 4",
         meta_mut(R"("shape":[4],"bytes":16,"offset":0)", R"("shape":[-4],"bytes":16,"offset":0)")},
        {"duplicate_tensor_name", O::Reject, O::Reject, "the JSON object map keeps only the second a.weight",
         meta_mut(R"("b.weight")", R"("a.weight")")},
        {"tensor_missing_section", O::Reject, O::Reject, "already refused by name",
         meta_mut(R"("offset":0,"section":"gguf")", R"("offset":0,"section":"nope")")},
        {"geometry_block_count_zero", O::Reject, O::Reject, "",
         meta_mut(R"("block_count":2)", R"("block_count":0)")},
        {"geometry_block_count_huge", O::Reject, O::Reject,
         "2^40 through a double->int cast; refused on x86_64/aarch64 conversion, not by a stated bound",
         meta_mut(R"("block_count":2)", R"("block_count":1099511627776)")},
        {"geometry_block_count_string", O::Reject, O::Reject, "wrong-typed geometry is a missing key",
         meta_mut(R"("block_count":2)", R"("block_count":"2")")},
        {"geometry_vocab_huge", O::Reject, O::Reject, "vocab_size 2^31-1 with no token list to disagree",
         meta_mut(R"("vocab_size":3)", R"("vocab_size":2147483647)")},
        {"geometry_expert_count_huge", O::Reject, O::Reject, "expert_count 2^30; the layout check only wants >= 1",
         meta_mut(R"("expert_count":4)", R"("expert_count":1073741824)")},
        {"geometry_kinds_wrong_length", O::Reject, O::Reject, "",
         meta_mut(R"("attention.head_count_kv":[0,1])", R"("attention.head_count_kv":[0])")},
        {"geometry_kind_huge_value", O::Reject, O::Reject, "a 2^64-1 kind casts to -1 and reads as MLA",
         meta_mut(R"("attention.head_count_kv":[0,1])",
                  R"("attention.head_count_kv":[0,18446744073709551615])")},
        {"clamp_array_wrong_length", O::Reject, O::Reject, "already refused: exactly n_layers values",
         meta_mut(R"("context_length":4096)", R"("context_length":4096,"swiglu_clamp_exp":[1,2,3])")},
        {"expert_layout_offset_past_section", O::Reject, O::Reject,
         "layout offset never checked against the experts section",
         layout_mut("1 16 18 0 64", "1 16 18 1099511627776 64")},
        {"expert_layout_blob_wrap", O::Reject, O::Reject, "blob 2^64-1; blob*n_expert wraps downstream",
         layout_mut("1 16 18 0 64", "1 16 18 0 18446744073709551615")},
        {"expert_layout_duplicate_layer", O::Reject, O::Reject, "the second layer-1 line silently overwrites",
         layout_mut("1 16 18 0 64\n", "1 16 18 0 64\n1 16 18 256 64\n")},
        {"expert_layout_layer_out_of_range", O::Reject, O::Reject, "",
         layout_mut("1 16 18 0 64", "9 16 18 0 64")},
        {"expert_layout_missing_section", O::Reject, O::Reject, "",
         [](PackSpec& s) {
             s.sections.erase(std::remove_if(s.sections.begin(), s.sections.end(),
                                             [](const Section& x) { return x.name == "experts.layout"; }),
                              s.sections.end());
             return true;
         }},
    });
    return c;
}
}  // namespace

int main(int argc, char** argv) {
    return test_main(argc, argv, "glm5next", legit(), cases(),
                     [](const std::string& path, std::string& err) {
                         basalt::models::glm5next::Pack p;
                         return basalt::models::glm5next::open_pack(path, p, err);
                     });
}

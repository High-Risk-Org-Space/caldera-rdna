// tests/models/ernie55/malformed_pack_test.cpp - malformed packs against the ernie55 reader
// (tests/common/malformed_pack.hpp): offset arithmetic checked without wrap (tensor, expert, dspark).
// Every case runs the real open_pack in a bounded child process. No GPU, no real pack.
#include "common/malformed_pack.hpp"
#include "models/ernie55/pack.hpp"

#include <string>
#include <vector>

namespace {
using namespace malformed_pack;
using O = Outcome;

PackSpec legit() {
    const std::string meta =
        R"({"arch":"ernie55","gguf_kv":{)"
        R"("ernie55.block_count":2,"ernie55.first_k_dense_replace":1,)"
        R"("ernie55.embedding_length":4096,"ernie55.feed_forward_length":12288,)"
        R"("ernie55.context_length":1048576,"ernie55.attention.layer_norm_rms_epsilon":0.000001,)"
        R"("ernie55.attention.sliding_window":128,"ernie55.attention.compress_ratios":[128,0],)"
        R"("ernie55.attention.head_count":64,"ernie55.attention.head_count_kv":1,)"
        R"("ernie55.attention.key_length":512,"ernie55.attention.value_length":512,)"
        R"("ernie55.attention.q_lora_rank":1024,"ernie55.attention.kv_lora_rank":512,)"
        R"("ernie55.attention.output_group_count":8,"ernie55.attention.output_lora_rank":1024,)"
        R"("ernie55.rope.dimension_count":64,"ernie55.rope.freq_base":8000000.0,)"
        R"("ernie55.attention.compress_rope_freq_base":160000.0,"ernie55.rope.scaling.factor":16.0,)"
        R"("ernie55.rope.scaling.original_context_length":65536,"ernie55.rope.scaling.beta_fast":32.0,)"
        R"("ernie55.rope.scaling.beta_slow":1.0,"ernie55.mla.head_count":64,)"
        R"("ernie55.mla.q_lora_rank":1024,"ernie55.mla.kv_lora_rank":512,)"
        R"("ernie55.mla.qk_nope_head_dim":192,"ernie55.mla.qk_rope_head_dim":64,)"
        R"("ernie55.mla.v_head_dim":256,"ernie55.attention.indexer.head_count":64,)"
        R"("ernie55.attention.indexer.key_length":128,"ernie55.attention.indexer.top_k":2048,)"
        R"("ernie55.expert_count":512,"ernie55.expert_used_count":10,)"
        R"("ernie55.expert_shared_count":1,"ernie55.expert_feed_forward_length":2048,)"
        R"("ernie55.expert_latent_length":2048,"ernie55.expert_weights_norm":true,)"
        R"("ernie55.expert_gate_softcap":4.0,"ernie55.expert_up_softcap":25.0,)"
        R"("ernie55.hyper_connection.count":4,"ernie55.hyper_connection.sinkhorn_iterations":20,)"
        R"("ernie55.hyper_connection.epsilon":0.000001,"ernie55.has_flashindexer":true,)"
        R"("ernie55.vocab_size":256000},)"
        R"("tensors":{"a.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":0,"section":"gguf"},)"
        R"("b.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":4096,"section":"gguf"}}})";
    PackSpec s;
    s.sections = {{"meta", meta},
                  {"gguf", std::string(8192, '\0')},
                  {"experts", std::string(65536, '\0')},
                  {"experts.layout", "1 39 39 0 64\n"}};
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

        {"tensor_offset_fractional", O::Reject, O::Reject, "1.5 must not read as an offset",
         meta_mut(a, R"("a.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":1.5)")},
        {"geometry_embedding_huge", O::Reject, O::Reject, "embedding_length 2^30 refused",
         meta_mut(R"("ernie55.embedding_length":4096)", R"("ernie55.embedding_length":1073741824)")},
        {"expert_layout_offset_past_section", O::Reject, O::Reject, "layout region bound against experts",
         layout_mut("1 39 39 0 64", "1 39 39 1099511627776 64")},
        {"expert_layout_blob_wrap", O::Reject, O::Reject, "blob*n_expert must not wrap past the check",
         layout_mut("1 39 39 0 64", "1 39 39 0 36028797018963968")},
        {"expert_layout_duplicate_layer", O::Reject, O::Reject, "a layer listed twice is refused",
         layout_mut("1 39 39 0 64\n", "1 39 39 0 64\n1 39 39 32768 64\n")},
    });
    return c;
}
}  // namespace

int main(int argc, char** argv) {
    return test_main(argc, argv, "ernie55", legit(), cases(),
                     [](const std::string& path, std::string& err) {
                         basalt::models::ernie55::Pack p;
                         return basalt::models::ernie55::open_pack(path, p, err);
                     });
}

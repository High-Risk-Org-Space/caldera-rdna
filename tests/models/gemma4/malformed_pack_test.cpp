// tests/models/gemma4/malformed_pack_test.cpp - malformed packs against the gemma4 reader
// (tests/common/malformed_pack.hpp): tensor/expert offsets bound against their section, geometry capped.
// Every case runs the real open_pack in a bounded child process. No GPU, no real pack.
#include "common/malformed_pack.hpp"
#include "models/gemma4/pack.hpp"

#include <string>
#include <vector>

namespace {
using namespace malformed_pack;
using O = Outcome;

PackSpec legit() {
    const std::string meta =
        R"({"arch":"gemma4","gguf_kv":{)"
        R"("gemma4.block_count":2,"gemma4.embedding_length":256,"gemma4.feed_forward_length":256,)"
        R"("gemma4.attention.head_count":2,"gemma4.attention.head_count_kv":1,)"
        R"("gemma4.attention.head_count_kv_full":1,"gemma4.attention.key_length":256,)"
        R"("gemma4.attention.key_length_full":512,"gemma4.attention.sliding_window":128,)"
        R"("gemma4.attention.k_eq_v":true,"gemma4.attention.sliding_window_pattern":[1,0],)"
        R"("gemma4.attention.layer_norm_rms_epsilon":0.00001,"gemma4.rope.freq_base":1000000.0,)"
        R"("gemma4.rope.freq_base_swa":10000.0,"gemma4.rope.partial_rotary_factor":0.25,)"
        R"("gemma4.final_logit_softcapping":30.0,"gemma4.embedding_scale":16.0,)"
        R"("gemma4.image_token_id":7,"gemma4.context_length":4096,"gemma4.expert_count":4,)"
        R"("gemma4.expert_used_count":2,"gemma4.expert_feed_forward_length":64,)"
        R"("tokenizer.ggml.tokens":["a","b","c","d","e","f","g","h"]},)"
        R"("tensors":{"a.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":0,"section":"gguf"},)"
        R"("b.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":4096,"section":"gguf"}}})";
    PackSpec s;
    s.sections = {{"meta", meta},
                  {"gguf", std::string(8192, '\0')},
                  {"experts", std::string(8192, '\0')},
                  {"experts.layout", "0 16 18 0 64\n1 16 18 1024 64\n"}};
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

        {"geometry_embedding_huge", O::Reject, O::Reject, "embedding_length 2^30 refused",
         meta_mut(R"("gemma4.embedding_length":256)", R"("gemma4.embedding_length":1073741824)")},
        {"geometry_head_count_zero", O::Reject, O::Reject, "0 heads refused",
         meta_mut(R"("gemma4.attention.head_count":2)", R"("gemma4.attention.head_count":0)")},
        {"geometry_partial_rotary_over_one", O::Reject, O::Reject, "rot would exceed hd/2",
         meta_mut(R"("gemma4.rope.partial_rotary_factor":0.25)", R"("gemma4.rope.partial_rotary_factor":1.5)")},
        {"geometry_partial_rotary_negative", O::Reject, O::Reject, "negative rot refused",
         meta_mut(R"("gemma4.rope.partial_rotary_factor":0.25)", R"("gemma4.rope.partial_rotary_factor":-0.25)")},
        {"geometry_eps_negative", O::Reject, O::Reject, "rms eps must be positive",
         meta_mut(R"("gemma4.attention.layer_norm_rms_epsilon":0.00001)",
                  R"("gemma4.attention.layer_norm_rms_epsilon":-0.00001)")},
        {"geometry_rope_base_zero", O::Reject, O::Reject, "rope base must be positive",
         meta_mut(R"("gemma4.rope.freq_base":1000000.0)", R"("gemma4.rope.freq_base":0.0)")},
        {"geometry_rope_base_string", O::Reject, O::Reject, "a string rope base must not read as 0",
         meta_mut(R"("gemma4.rope.freq_base":1000000.0)", R"("gemma4.rope.freq_base":"1000000")")},
        {"geometry_rope_base_infinite", O::Reject, O::Reject, "1e999 is not a finite rope base",
         meta_mut(R"("gemma4.rope.freq_base":1000000.0)", R"("gemma4.rope.freq_base":1e999)")},
        {"geometry_softcap_string", O::Reject, O::Reject, "a string softcap must not read as 0",
         meta_mut(R"("gemma4.final_logit_softcapping":30.0)", R"("gemma4.final_logit_softcapping":"30")")},
        {"geometry_block_count_fractional", O::Reject, O::Reject, "2.5 layers must not truncate to 2",
         meta_mut(R"("gemma4.block_count":2)", R"("gemma4.block_count":2.5)")},
        {"geometry_embedding_past_int", O::Reject, O::Reject, "past int range is refused, not UB in a cast",
         meta_mut(R"("gemma4.embedding_length":256)", R"("gemma4.embedding_length":1099511627776)")},
        {"geometry_context_negative", O::Reject, O::Reject, "negative context refused",
         meta_mut(R"("gemma4.context_length":4096)", R"("gemma4.context_length":-4096)")},
        {"geometry_image_token_past_vocab", O::Reject, O::Reject, "image token id must be inside the vocab",
         meta_mut(R"("gemma4.image_token_id":7)", R"("gemma4.image_token_id":8)")},
        {"geometry_expert_count_negative", O::Reject, O::Reject, "a stated expert_count below 1 is not a dense model",
         meta_mut(R"("gemma4.expert_count":4)", R"("gemma4.expert_count":-4)")},
        {"geometry_window_huge", O::Reject, O::Reject, "sliding window capped before it sizes caches",
         meta_mut(R"("gemma4.attention.sliding_window":128)", R"("gemma4.attention.sliding_window":1073741824)")},
        {"drafter_incomplete", O::Reject, O::Reject, "an assistant block_count alone is incomplete",
         meta_mut(R"("gemma4.context_length":4096)",
                  R"("gemma4.context_length":4096,"gemma4.assistant.block_count":1)")},
        {"expert_layout_offset_past_section", O::Reject, O::Reject, "layout region bound against experts",
         layout_mut("0 16 18 0 64", "0 16 18 1099511627776 64")},
        {"expert_layout_blob_wrap", O::Reject, O::Reject, "blob 2^64-1 must not wrap blob*n_expert",
         layout_mut("0 16 18 0 64", "0 16 18 0 18446744073709551615")},
        {"expert_layout_duplicate_layer", O::Reject, O::Reject, "a layer listed twice is refused",
         layout_mut("1 16 18 1024 64\n", "1 16 18 1024 64\n1 16 18 0 64\n")},
    });
    return c;
}
}  // namespace

int main(int argc, char** argv) {
    return test_main(argc, argv, "gemma4", legit(), cases(),
                     [](const std::string& path, std::string& err) {
                         basalt::models::gemma4::Pack p;
                         return basalt::models::gemma4::open_pack(path, p, err);
                     });
}

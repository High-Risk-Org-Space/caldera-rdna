// tests/models/nemotron_h/malformed_pack_test.cpp - malformed packs against the nemotron_h reader
// (tests/common/malformed_pack.hpp): tensor offsets and the meta experts_layout bound.
// Every case runs the real open_pack in a bounded child process. No GPU, no real pack.
#include "common/malformed_pack.hpp"
#include "models/nemotron_h/pack.hpp"

#include <string>
#include <vector>

namespace {
using namespace malformed_pack;
using O = Outcome;

PackSpec legit() {
    const std::string meta =
        R"({"arch":"nemotron_h","gguf_kv":{)"
        R"("nemotron_h.hybrid_override_pattern":"ME","nemotron_h.block_count":2,)"
        R"("nemotron_h.embedding_length":256,"nemotron_h.feed_forward_length":256,)"
        R"("nemotron_h.vocab_size":8,"nemotron_h.attention.head_count":2,)"
        R"("nemotron_h.attention.head_count_kv":1,"nemotron_h.ssm.state_size":128,)"
        R"("nemotron_h.ssm.group_count":2,"nemotron_h.ssm.conv_kernel":4,)"
        R"("nemotron_h.ssm.inner_size":256,"nemotron_h.ssm.time_step_rank":2,)"
        R"("nemotron_h.expert_count":4,"nemotron_h.expert_used_count":2,)"
        R"("nemotron_h.expert_feed_forward_length":256},)"
        R"("experts_layout":[{"gu_type":39,"d_type":39,"offset":0,"blob_bytes":64}],)"
        R"("tensors":{"a.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":0,"section":"gguf"},)"
        R"("b.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":4096,"section":"gguf"}}})";
    PackSpec s;
    s.sections = {{"meta", meta},
                  {"gguf", std::string(8192, '\0')},
                  {"experts", std::string(8192, '\0')}};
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
         meta_mut(R"("nemotron_h.embedding_length":256)", R"("nemotron_h.embedding_length":1073741824)")},
        {"experts_layout_missing", O::Reject, O::Reject, "a MoE pack without experts_layout is incomplete",
         meta_mut(R"("experts_layout":[{"gu_type":39,"d_type":39,"offset":0,"blob_bytes":64}],)", "")},
        {"experts_layout_offset_past_section", O::Reject, O::Reject, "layout region bound against experts",
         meta_mut(R"("offset":0,"blob_bytes":64)", R"("offset":1099511627776,"blob_bytes":64)")},
        {"experts_layout_blob_wrap", O::Reject, O::Reject, "blob 2^64-1 must not wrap",
         meta_mut(R"("blob_bytes":64)", R"("blob_bytes":18446744073709551615)")},
        {"experts_layout_negative_offset", O::Reject, O::Reject, "-16 must not read as 16",
         meta_mut(R"("offset":0,"blob_bytes":64)", R"("offset":-16,"blob_bytes":64)")},
    });
    return c;
}
}  // namespace

int main(int argc, char** argv) {
    return test_main(argc, argv, "nemotron_h", legit(), cases(),
                     [](const std::string& path, std::string& err) {
                         basalt::models::nemotron_h::Pack p;
                         return basalt::models::nemotron_h::open_pack(path, p, err);
                     });
}

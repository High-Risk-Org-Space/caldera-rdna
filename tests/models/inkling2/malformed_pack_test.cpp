// tests/models/inkling2/malformed_pack_test.cpp - malformed-pack characterization for the inkling2 reader
// (tests/common/malformed_pack.hpp): a legitimate minimal pack must load, and each malformation's current
// outcome (accept / reject / crash) is pinned so the pack-bounds step can flip it to a clean rejection.
// This reader already refuses a missing/negative/fractional tensor offset and a duplicate layout layer;
// those refusals are pinned beside the bounds it lacks. Every case runs the real open_pack in a bounded
// child process. No GPU, no real pack.
#include "common/malformed_pack.hpp"
#include "models/inkling2/pack.hpp"

#include <string>
#include <vector>

namespace {
using namespace malformed_pack;
using O = Outcome;

PackSpec legit() {
    const std::string meta =
        R"({"arch":"inkling2","gguf_kv":{)"
        R"("inkling2.block_count":4,"inkling2.embedding_length":2304,"inkling2.attention.head_count":24,)"
        R"("inkling2.attention.head_count_kv":8,"inkling2.attention.key_length":128,)"
        R"("inkling2.attention.sliding_window":1024,"inkling2.attention.sliding_window_pattern":[1,0,1,0],)"
        R"("inkling2.attention.relative_length":16,"inkling2.attention.relative_extent":1024,)"
        R"("inkling2.shortconv.l_cache":4,"inkling2.attn_res.block_size":2,"inkling2.expert_count":32,)"
        R"("inkling2.expert_used_count":4,"inkling2.expert_feed_forward_length":256,)"
        R"("inkling2.loop.start":2,"inkling2.loop.end":4,"inkling2.loop.count":1,)"
        R"("inkling2.loop.gate_rank":8,"inkling2.context_length":4096,)"
        R"("tokenizer.ggml.tokens":["a","b","c","d","e","f","g","h"]},)"
        R"("tensors":{"a.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":0,"section":"gguf"},)"
        R"("b.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":4096,"section":"gguf"}}})";
    PackSpec s;
    s.sections = {{"meta", meta},
                  {"gguf", std::string(8192, '\0')},
                  {"experts", std::string(8192, '\0')},
                  {"experts.layout",
                   "# experts v6: layer gu_type d_type offset blob_bytes\n"
                   "0 16 18 0 64\n1 16 18 1024 64\n2 16 18 2048 64\n3 16 18 3072 64\n"}};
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
        {"tensor_missing_offset", O::Reject, O::Reject, "already refused: no valid offset",
         meta_mut(R"(,"offset":0,"section":"gguf")", R"(,"section":"gguf")")},
        {"tensor_offset_negative", O::Reject, O::Reject, "already refused: negative offset",
         meta_mut(a, R"("a.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":-16)")},
        {"tensor_offset_fractional", O::Reject, O::Reject, "already refused: offset is not an integer",
         meta_mut(a, R"("a.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":1.5)")},
        {"tensor_shape_huge", O::Reject, O::Reject, "shape product would overflow any byte count",
         meta_mut(R"("shape":[4],"bytes":16,"offset":0)",
                  R"("shape":[18446744073709551615,18446744073709551615],"bytes":16,"offset":0)")},
        {"duplicate_tensor_name", O::Reject, O::Reject, "the JSON object map keeps only the second a.weight",
         meta_mut(R"("b.weight")", R"("a.weight")")},
        {"geometry_block_count_zero", O::Reject, O::Reject, "",
         meta_mut(R"("inkling2.block_count":4)", R"("inkling2.block_count":0)")},
        {"geometry_block_count_huge", O::Reject, O::Reject,
         "2^40 through a double->int cast; refused on x86_64/aarch64 conversion, not by a stated bound",
         meta_mut(R"("inkling2.block_count":4)", R"("inkling2.block_count":1099511627776)")},
        {"geometry_expert_count_not_multiple", O::Reject, O::Reject, "already refused: experts in 32s",
         meta_mut(R"("inkling2.expert_count":32)", R"("inkling2.expert_count":33)")},
        {"geometry_loop_count_huge", O::Reject, O::Reject,
         "loop.count 10^8 sizes the visits vector (~2.4 GB) before any bound; dies on the child's memory cap",
         meta_mut(R"("inkling2.loop.count":1)", R"("inkling2.loop.count":100000000)")},
        {"geometry_loop_count_negative", O::Reject, O::Reject, "",
         meta_mut(R"("inkling2.loop.count":1)", R"("inkling2.loop.count":-1)")},
        {"geometry_gate_rank_zero", O::Reject, O::Reject, "",
         meta_mut(R"("inkling2.loop.gate_rank":8)", R"("inkling2.loop.gate_rank":0)")},
        {"dspark_incomplete", O::Reject, O::Reject,
         "a dspark block_count alone is accepted with every other drafter field zero",
         meta_mut(R"("inkling2.context_length":4096)",
                  R"("inkling2.context_length":4096,"inkling2.dspark.block_count":1)")},
        {"dflash2_incomplete", O::Reject, O::Reject,
         "a dflash2 block_count alone is accepted with every other drafter field zero",
         meta_mut(R"("inkling2.context_length":4096)",
                  R"("inkling2.context_length":4096,"inkling2.dflash2.block_count":1)")},
        {"expert_layout_offset_past_section", O::Reject, O::Reject,
         "layout offset never checked against the experts section",
         layout_mut("0 16 18 0 64", "0 16 18 1099511627776 64")},
        {"expert_layout_blob_wrap", O::Reject, O::Reject, "blob 2^64-1; blob*n_expert wraps downstream",
         layout_mut("0 16 18 0 64", "0 16 18 0 18446744073709551615")},
        {"expert_layout_duplicate_layer", O::Reject, O::Reject, "already refused: a layer listed twice",
         layout_mut("3 16 18 3072 64\n", "3 16 18 3072 64\n3 16 18 0 64\n")},
        {"expert_layout_missing_layer", O::Reject, O::Reject, "already refused: every layer listed",
         layout_mut("3 16 18 3072 64\n", "")},
        {"expert_layout_blob_zero", O::Reject, O::Reject, "already refused: zero blob",
         layout_mut("0 16 18 0 64", "0 16 18 0 0")},
    });
    return c;
}
}  // namespace

int main(int argc, char** argv) {
    return test_main(argc, argv, "inkling2", legit(), cases(),
                     [](const std::string& path, std::string& err) {
                         basalt::models::inkling2::Pack p;
                         return basalt::models::inkling2::open_pack(path, p, err);
                     });
}

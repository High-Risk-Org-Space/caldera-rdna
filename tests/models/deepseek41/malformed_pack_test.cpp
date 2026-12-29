// tests/models/deepseek41/malformed_pack_test.cpp - malformed packs against the deepseek41 reader
// (tests/common/malformed_pack.hpp): the validated pattern itself, pinned as regression cases.
// Every case runs the real open_pack in a bounded child process. No GPU, no real pack.
#include "common/malformed_pack.hpp"
#include "models/deepseek41/pack.hpp"

#include <string>
#include <vector>

namespace {
using namespace malformed_pack;
using O = Outcome;

PackSpec legit() {
    const std::string meta =
        R"({"arch":"deepseek41","geometry":{)"
        R"("block_count":2,"embedding_length":256,"expert_count":4,"expert_used_count":2,)"
        R"("expert_feed_forward_length":256,"expert_shared_count":1,)"
        R"("attention.compress_ratios":[0,2]},)"
        R"("gguf_kv":{"tokenizer.ggml.tokens":["a","b","c","d"],)"
        R"("deepseek41.engram.token_map":[0,1,2,3]},)"
        R"("engram":{"section":"engram","rows":5,"row_values":256,"row_bytes":144,"type_id":20,)"
        R"("ple.layers":[1],"ple.ngram_size":3,"ple.heads_per_ngram":1,"engram.pad_token_id":2,)"
        R"("ple.layer_multipliers":[7,11,13],"ple.head_vocab_sizes":[2,3],"ple.head_offsets":[0,2]},)"
        R"("tensors":{"a.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":0,"section":"gguf"},)"
        R"("b.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":4096,"section":"gguf"}}})";
    PackSpec s;
    s.sections = {{"meta", meta},
                  {"gguf", std::string(8192, '\0')},
                  {"experts", std::string(8192, '\0')},
                  {"experts.layout", "# experts v5\n0 19 16 0 32\n1 19 16 128 32\n"},
                  {"engram", std::string(720, '\0')}};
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

        {"geometry_expert_count_huge", O::Reject, O::Reject, "expert_count 2^30 refused",
         meta_mut(R"("expert_count":4)", R"("expert_count":1073741824)")},
        {"engram_rows_past_section", O::Reject, O::Reject, "Engram rows bound by their section",
         meta_mut(R"("rows":5)", R"("rows":1099511627776)")},
        {"engram_token_map_short", O::Reject, O::Reject, "token map shorter than the vocabulary refused",
         meta_mut(R"("deepseek41.engram.token_map":[0,1,2,3])", R"("deepseek41.engram.token_map":[0,1])")},
        {"expert_layout_offset_past_section", O::Reject, O::Reject, "layout region bound against experts",
         layout_mut("0 19 16 0 32", "0 19 16 1099511627776 32")},
        {"expert_layout_blob_wrap", O::Reject, O::Reject, "blob 2^64-1 must not wrap",
         layout_mut("0 19 16 0 32", "0 19 16 0 18446744073709551615")},
        {"expert_layout_duplicate_layer", O::Reject, O::Reject, "a layer listed twice is refused",
         layout_mut("1 19 16 128 32\n", "1 19 16 128 32\n1 19 16 256 32\n")},
    });
    return c;
}
}  // namespace

int main(int argc, char** argv) {
    return test_main(argc, argv, "deepseek41", legit(), cases(),
                     [](const std::string& path, std::string& err) {
                         basalt::models::deepseek41::Pack p;
                         return basalt::models::deepseek41::open_pack(path, p, err);
                     });
}

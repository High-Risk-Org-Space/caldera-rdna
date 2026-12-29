// tests/models/museglimmer/malformed_pack_test.cpp - malformed-pack characterization for the museglimmer
// reader (tests/common/malformed_pack.hpp): a legitimate minimal pack must load, and each malformation's
// current outcome (accept / reject / crash) is pinned so the pack-bounds step can flip it to a clean
// rejection. STQ_PAIR1 tensors already get section bounds; the plain gguf tensors beside them do not -
// both sides are pinned here. Every case runs the real open_pack in a bounded child process. No GPU.
#include "common/malformed_pack.hpp"
#include "models/museglimmer/pack.hpp"

#include <string>
#include <vector>

namespace {
using namespace malformed_pack;
using O = Outcome;

PackSpec legit() {
    const std::string meta =
        R"({"arch":"museglimmer","gguf_kv":{)"
        R"("museglimmer.block_count":2,"museglimmer.embedding_length":256,)"
        R"("museglimmer.feed_forward_length":256,"museglimmer.attention.head_count":2,)"
        R"("museglimmer.attention.head_count_kv":1,"museglimmer.attention.key_length":128,)"
        R"("museglimmer.attention.sliding_window":128,"museglimmer.attention.sliding_window_pattern":[1,0],)"
        R"("museglimmer.attention.layer_norm_rms_epsilon":0.00001,)"
        R"("museglimmer.attention.post_norm_epsilon":0.00000001,"museglimmer.attention.q_scale":1.0,)"
        R"("museglimmer.rope.freq_base":500000.0,"museglimmer.output_multiplier":1.0,)"
        R"("museglimmer.final_logit_softcapping":30.0,"museglimmer.image_token_id":7,)"
        R"("museglimmer.context_length":4096,)"
        R"("tokenizer.ggml.tokens":["a","b","c","d","e","f","g","h"]},)"
        R"("tensors":{"a.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":0,"section":"gguf"},)"
        R"("b.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":4096,"section":"gguf"}}})";
    PackSpec s;
    s.sections = {{"meta", meta},
                  {"gguf", std::string(8192, '\0')},
                  {"stq", std::string(8192, '\0')},
                  {"stq.layout",
                   "# stq dense pair1 v1 codebook=pair1-w16-v1 tile_order=pair_major digest=c089b4eb\n"}};
    return s;
}

auto meta_mut(std::string from, std::string to) {
    return [from = std::move(from), to = std::move(to)](PackSpec& s) {
        return mutate_section(s, "meta", from, to);
    };
}

std::vector<Case> cases() {
    std::vector<Case> c = container_cases();
    const std::string a = R"("a.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":0)";
    // A whole STQ pack in miniature: type 192 (rate 24), [K=128, rows=128], blob 3072 + 512 = 3584 bytes.
    const std::string stq_tensor =
        R"("a.weight":{"type_id":192,"shape":[128,128],"bytes":3584,"offset":0,"section":"stq")";
    const std::string stq_meta =
        R"("offset":4096,"section":"gguf"}},"stq":{"format":"stq dense pair1 v1",)"
        R"("codebook":"pair1-w16-v1","codebook_digest":"c089b4eb","tile_order":"pair_major","hadamard":128}})";
    c.insert(c.end(), {
        {"tensor_offset_past_section", O::Reject, O::Reject,
         "plain tensors get no section bound (STQ tensors do)",
         meta_mut(a, R"("a.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":1099511627776)")},
        {"tensor_bytes_past_section", O::Reject, O::Reject, "bytes never checked against the section",
         meta_mut(a, R"("a.weight":{"type_id":0,"shape":[4],"bytes":1099511627776,"offset":0)")},
        {"tensor_offset_wrap", O::Reject, O::Reject, "section offset + 2^64-1 wraps to a small absolute offset",
         meta_mut(a, R"("a.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":18446744073709551615)")},
        {"tensor_missing_offset", O::Reject, O::Reject, "t.get(\"offset\")->u64() dereferences null",
         meta_mut(R"(,"offset":0,"section":"gguf")", R"(,"section":"gguf")")},
        {"tensor_offset_negative", O::Reject, O::Reject, "Json::u64() ignores the sign, -16 reads as 16",
         meta_mut(a, R"("a.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":-16)")},
        {"tensor_shape_huge", O::Reject, O::Reject, "shape product would overflow any byte count",
         meta_mut(R"("shape":[4],"bytes":16,"offset":0)",
                  R"("shape":[18446744073709551615,18446744073709551615],"bytes":16,"offset":0)")},
        {"duplicate_tensor_name", O::Reject, O::Reject, "the JSON object map keeps only the second a.weight",
         meta_mut(R"("b.weight")", R"("a.weight")")},
        {"geometry_block_count_zero", O::Reject, O::Reject, "",
         meta_mut(R"("museglimmer.block_count":2)", R"("museglimmer.block_count":0)")},
        {"geometry_block_count_huge", O::Reject, O::Reject,
         "2^40 through a double->int cast; refused on x86_64/aarch64 conversion, not by a stated bound",
         meta_mut(R"("museglimmer.block_count":2)", R"("museglimmer.block_count":1099511627776)")},
        {"geometry_block_count_string", O::Reject, O::Reject, "wrong-typed geometry reads as 0 / missing",
         meta_mut(R"("museglimmer.block_count":2)", R"("museglimmer.block_count":"2")")},
        {"geometry_swa_wrong_length", O::Reject, O::Reject, "",
         meta_mut(R"(sliding_window_pattern":[1,0])", R"(sliding_window_pattern":[1])")},
        {"geometry_vocab_empty", O::Reject, O::Reject, "no tokens, no vocab",
         meta_mut(R"("tokenizer.ggml.tokens":["a","b","c","d","e","f","g","h"])",
                  R"("tokenizer.ggml.tokens":[])")},
        {"geometry_embedding_huge", O::Reject, O::Reject,
         "embedding_length 2^30 is a whole number of 256-blocks, so it passes",
         meta_mut(R"("museglimmer.embedding_length":256)", R"("museglimmer.embedding_length":1073741824)")},
        {"geometry_head_count_zero", O::Reject, O::Reject,
         "0 heads passes every grouping check (0 % kv, 0 & -1, 0 * hd % 256)",
         meta_mut(R"("museglimmer.attention.head_count":2)", R"("museglimmer.attention.head_count":0)")},
        {"geometry_window_negative", O::Reject, O::Reject, "",
         meta_mut(R"("museglimmer.attention.sliding_window":128)",
                  R"("museglimmer.attention.sliding_window":-128)")},
        {"dflash_incomplete", O::Reject, O::Reject, "a drafter block_count alone names its missing keys",
         meta_mut(R"("museglimmer.context_length":4096)",
                  R"("museglimmer.context_length":4096,"museglimmer.dflash.block_count":1)")},
        {"stq_legitimate", O::Accept, O::Accept, "the STQ path itself loads when whole",
         [stq_tensor, stq_meta](PackSpec& s) {
             return mutate_section(s, "meta", R"("a.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":0,"section":"gguf")",
                                   stq_tensor) &&
                    mutate_section(s, "meta", R"("offset":4096,"section":"gguf"}}})", stq_meta);
         }},
        {"stq_tensor_wrong_section", O::Reject, O::Reject, "already refused: STQ lives in stq",
         meta_mut(a, R"("a.weight":{"type_id":192,"shape":[128,128],"bytes":3584,"offset":0)")},
        {"stq_tensor_bytes_wrong", O::Reject, O::Reject, "already refused: blob bytes follow the rate",
         meta_mut(R"("a.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":0,"section":"gguf")",
                  R"("a.weight":{"type_id":192,"shape":[128,128],"bytes":16,"offset":0,"section":"stq")")},
        {"stq_tensor_offset_past_section", O::Reject, O::Reject,
         "already refused: the STQ bound the plain tensors lack",
         meta_mut(R"("a.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":0,"section":"gguf")",
                  R"("a.weight":{"type_id":192,"shape":[128,128],"bytes":3584,"offset":1099511627776,"section":"stq")")},
        {"stq_tensor_missing_meta", O::Reject, O::Reject, "already refused: no meta.stq",
         [stq_tensor](PackSpec& s) {
             return mutate_section(s, "meta",
                                   R"("a.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":0,"section":"gguf")",
                                   stq_tensor);
         }},
    });
    return c;
}
}  // namespace

int main(int argc, char** argv) {
    return test_main(argc, argv, "museglimmer", legit(), cases(),
                     [](const std::string& path, std::string& err) {
                         basalt::models::museglimmer::Pack p;
                         return basalt::models::museglimmer::open_pack(path, p, err);
                     });
}

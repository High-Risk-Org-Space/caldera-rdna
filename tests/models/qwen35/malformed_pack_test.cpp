// tests/models/qwen35/malformed_pack_test.cpp - malformed-pack characterization for the qwen35 reader
// (tests/common/malformed_pack.hpp): a legitimate minimal pack must load, and each malformation's current
// outcome (accept / reject / crash) is pinned so the pack-bounds step can flip it to a clean rejection.
//
// qwen35 has no pack.cpp of its own: its reader is the .basalt container plus the GGUF view registration
// (core::ModelFile::register_gguf_view, which already bounds tensor offsets/bytes against their section)
// plus the metadata checks in models/qwen35/meta.hpp (validate_meta / describe_meta). That is the surface
// exercised here, in a bounded child process. dense::Geometry construction is not linked: the dense stack
// is not HIP-ported (docs/testing-amd.md), and linking it would make this cpu test unbuildable in HIP CI.
// No GPU, no real pack.
#include "common/malformed_pack.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "models/qwen35/meta.hpp"

#include <string>
#include <vector>

namespace {
using namespace malformed_pack;
using O = Outcome;

PackSpec legit() {
    const std::string meta =
        R"({"arch":"qwen35","gguf_kv":{)"
        R"("general.architecture":"qwen35","qwen35.block_count":2,"qwen35.embedding_length":256,)"
        R"("qwen35.feed_forward_length":256,"qwen35.attention.head_count":2,)"
        R"("qwen35.attention.head_count_kv":1,"qwen35.attention.key_length":128,)"
        R"("qwen35.rope.dimension_count":64,"qwen35.ssm.state_size":128,"qwen35.ssm.group_count":16,)"
        R"("qwen35.ssm.time_step_rank":48,"qwen35.ssm.conv_kernel":4,"qwen35.full_attention_interval":2,)"
        R"("qwen35.context_length":4096,)"
        R"("tokenizer.ggml.tokens":["a","b","c","d","e","f","g","h"]},)"
        R"("tensors":{"a.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":0,"section":"gguf"},)"
        R"("b.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":4096,"section":"gguf"}}})";
    PackSpec s;
    s.sections = {{"meta", meta}, {"gguf", std::string(8192, '\0')}};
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
    c.insert(c.end(), {
        {"tensor_offset_past_section", O::Reject, O::Reject,
         "already refused: register_gguf_view bounds the offset",
         meta_mut(a, R"("a.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":1099511627776)")},
        {"tensor_bytes_past_section", O::Reject, O::Reject, "already refused: bytes bound against the section",
         meta_mut(a, R"("a.weight":{"type_id":0,"shape":[4],"bytes":1099511627776,"offset":0)")},
        {"tensor_offset_wrap", O::Reject, O::Reject, "already refused: 2^64-1 is past the section, no wrap",
         meta_mut(a, R"("a.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":18446744073709551615)")},
        {"tensor_missing_offset", O::Reject, O::Reject, "already refused: malformed tensor record",
         meta_mut(R"(,"offset":0,"section":"gguf")", R"(,"section":"gguf")")},
        {"tensor_offset_negative", O::Reject, O::Reject, "already refused: negative offset",
         meta_mut(a, R"("a.weight":{"type_id":0,"shape":[4],"bytes":16,"offset":-16)")},
        {"tensor_shape_negative", O::Reject, O::Reject, "already refused: negative dimension",
         meta_mut(R"("shape":[4],"bytes":16,"offset":0)", R"("shape":[-4],"bytes":16,"offset":0)")},
        {"tensor_shape_huge", O::Reject, O::Reject,
         "a 2^64-1 dimension beside 16 stated bytes: shape and bytes are never reconciled",
         meta_mut(R"("shape":[4],"bytes":16,"offset":0)",
                  R"("shape":[18446744073709551615],"bytes":16,"offset":0)")},
        {"tensor_type_id_huge", O::Reject, O::Reject, "already refused: type_id past uint32",
         meta_mut(R"("a.weight":{"type_id":0)", R"("a.weight":{"type_id":4294967296)")},
        {"duplicate_tensor_name", O::Reject, O::Reject, "the JSON object map keeps only the second a.weight",
         meta_mut(R"("b.weight")", R"("a.weight")")},
        {"duplicate_kv_key", O::Reject, O::Reject, "the JSON object map keeps only the second block_count",
         meta_mut(R"("qwen35.embedding_length":256)",
                  R"("qwen35.block_count":2,"qwen35.embedding_length":256)")},
        {"geometry_block_count_zero", O::Reject, O::Reject, "already refused: missing or zero",
         meta_mut(R"("qwen35.block_count":2)", R"("qwen35.block_count":0)")},
        {"geometry_block_count_huge", O::Reject, O::Reject,
         "block_count 2^63-1: validate_meta wants only nonzero, describe_meta casts it unchecked",
         meta_mut(R"("qwen35.block_count":2)", R"("qwen35.block_count":9223372036854775807)")},
        {"geometry_block_count_string", O::Reject, O::Reject, "wrong-typed count reads as zero",
         meta_mut(R"("qwen35.block_count":2)", R"("qwen35.block_count":"2")")},
        {"geometry_embedding_huge", O::Reject, O::Reject, "embedding_length 2^40 passes the metadata checks",
         meta_mut(R"("qwen35.embedding_length":256)", R"("qwen35.embedding_length":1099511627776)")},
        {"tokens_missing", O::Reject, O::Reject, "already refused: no tokenizer.ggml.tokens",
         meta_mut(R"(,"tokenizer.ggml.tokens":["a","b","c","d","e","f","g","h"])", "")},
        {"arch_wrong", O::Reject, O::Reject, "already refused: not a qwen35 architecture",
         meta_mut(R"("general.architecture":"qwen35")", R"("general.architecture":"qwen4exp")")},
        {"moe_without_expert_keys", O::Reject, O::Reject, "already refused: qwen35moe names its expert keys",
         meta_mut(R"("general.architecture":"qwen35")", R"("general.architecture":"qwen35moe")")},
        {"gguf_section_missing", O::Reject, O::Reject, "already refused: tensors with no gguf section",
         [](PackSpec& s) {
             s.sections.erase(std::remove_if(s.sections.begin(), s.sections.end(),
                                             [](const Section& x) { return x.name == "gguf"; }),
                              s.sections.end());
             return true;
         }},
    });
    return c;
}

/// The qwen35 reader surface: container, GGUF view, metadata validation. GgufFile throws by design on a
/// malformed file, so its exception is a clean rejection here, unlike an exception escaping open_pack.
bool read_pack(const std::string& path, std::string& err) {
    basalt::core::ModelFile file;
    if (!file.open(path, err) || !file.load_meta(err) || !file.register_gguf_view(err)) return false;
    try {
        const basalt::GgufFile gg(path);
        err = basalt::models::qwen35::validate_meta(gg);
        if (!err.empty()) return false;
        const auto desc = basalt::models::qwen35::describe_meta(gg);
        (void) desc;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}
}  // namespace

int main(int argc, char** argv) {
    return test_main(argc, argv, "qwen35", legit(), cases(), read_pack);
}

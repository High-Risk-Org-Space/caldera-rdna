// src/models/nemotron_h/model.cpp - Nemotron-H / Nemotron-3 model loader and ModelAdapter registration.
#include "models/nemotron_h/model.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/program/options.hpp"
#include "models/nemotron_h/meta.hpp"

#include <algorithm>
#include <memory>
#include <string>

namespace basalt::models::nemotron_h {
namespace {

constexpr int64_t kDefaultContext = 32768;

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<NemotronHModel>(); }
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "nemotron_h"}; }

    program::grammar::ReplyForm reply_form() const override {
        program::grammar::ReplyForm f;
        f.think_open = "<think>";
        f.think_close = "</think>";
        return f;
    }

    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "<tool_call>";
        f.call_close = "</tool_call>";
        f.fn_open = "<function=";
        f.fn_mid = ">";
        f.fn_close = "</function>";
        f.param_open = "<parameter=";
        f.param_mid_text = ">";
        f.param_mid_value = ">";
        f.param_close = "</parameter>";
        f.trigger = "<tool_call>";
        return f;
    }

    int max_slots() const override { return 64; }
    program::GpuModes gpu_modes() const override { return {1, 0, 0, false}; }
    PreTokenizer pretokenizer() const override { return {"nemotron_h", nullptr, false}; }

    model::KvFormats kv_formats() const override { return {{"fp16"}, {"int8"}}; }

    model::TokenNames token_names() const override { return {{"<|im_end|>", "</s>"}, "<|im_start|>", "", "", "", ""}; }
};

}  // namespace

NemotronHModel::NemotronHModel() = default;
NemotronHModel::~NemotronHModel() = default;

model::Result NemotronHModel::plan(const model::LoadRequest&, core::LoadPlan&,
                                   std::vector<std::unique_ptr<model::ModelSession>>&) {
    // Fail at plan, not after reserving VRAM: attach() cannot serve yet, so a
    // successful plan would advertise a runnable model that is not
    // (review models-b nemotron_h). validate() still checks pack metadata.
    // When the forward is wired, plan() opens the pack and fills desc_/ctx_
    // from its geometry before returning success.
    return {model::Status::NotImplemented, "nemotron_h: runtime session forward is not wired yet"};
}

model::Result NemotronHModel::attach(const model::LoadRequest&,
                                     std::vector<std::unique_ptr<model::ModelSession>>&) {
    return {model::Status::NotImplemented, "nemotron_h: runtime session forward is not wired yet"};
}

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::nemotron_h

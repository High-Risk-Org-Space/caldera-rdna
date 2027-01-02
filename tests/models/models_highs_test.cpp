// tests/models/models_highs_test.cpp - phase-5 models theme-6 highs: the pure predicates behind the
// qwen3_moe optional shared expert, the glm5next row-logits guard and the ernie55 embedding requirement.
// Crafted inputs refused, legitimate ones beside them. No GPU, no real pack. (gemma4's geometry checks run
// through gemma4_malformed_pack_test against the real open_pack.)
#include "basalt/dense/model.hpp"
#include "models/ernie55/pack.hpp"
#include "models/glm5next/forward.hpp"

#include <cstdio>
#include <string>

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++fails;
    }
}

// A dense-stack geometry the kernels take, mutated one field at a time.
basalt::dense::Geometry geo() {
    basalt::dense::Geometry g;
    g.n_layers = 2;
    g.n_embd = 2048;
    g.n_ff = 1024;
    g.n_vocab = 32000;
    g.n_head = 16;
    g.n_kv = 4;
    g.head_dim = 128;
    g.gated_attn = false;
    g.rope.rot = 128;
    g.kinds.assign(2, basalt::dense::Mixer::Attention);
    return g;
}
}  // namespace

int main() {
    // qwen3_moe: a routed-expert geometry with no shared expert (n_ff == 0) is legitimate; the same zero
    // width without routed experts, a negative width, or zero-width routed experts are not.
    {
        auto g = geo();
        check(g.check().empty(), "dense geometry accepted");
        g.moe_experts = 128;
        g.moe_used = 8;
        g.moe_ff = 768;
        g.n_ff = 0;
        check(g.check().empty(), "routed experts without a shared expert accepted");
        g.n_ff = 1024;
        check(g.check().empty(), "routed experts with a shared expert accepted");
        g.n_ff = -256;
        check(!g.check().empty(), "negative shared-expert width refused");
        g.n_ff = 0;
        g.moe_ff = 0;
        check(!g.check().empty(), "zero-width routed experts refused");
        g = geo();
        g.n_ff = 0;
        check(!g.check().empty(), "dense geometry with no FFN refused");
    }

    // glm5next: copy_row_logits may read only a multi-row buffer sized for the rows it claims.
    {
        using basalt::models::glm5next::row_logits_copyable;
        float buf[8] = {};
        check(row_logits_copyable(2, buf, 2 * 32000 * sizeof(float), 32000), "two rows in a two-row buffer");
        check(row_logits_copyable(2, buf, 8 * 32000 * sizeof(float), 32000), "two rows in a larger buffer");
        check(!row_logits_copyable(0, buf, 8 * 32000 * sizeof(float), 32000), "no window yet refused");
        check(!row_logits_copyable(1, buf, 8 * 32000 * sizeof(float), 32000),
              "one row lives in the session buffer, not here");
        check(!row_logits_copyable(2, nullptr, 8 * 32000 * sizeof(float), 32000), "null buffer refused");
        check(!row_logits_copyable(2, buf, 32000 * sizeof(float), 32000), "buffer short of the rows refused");
        check(!row_logits_copyable(2, buf, 8 * 32000 * sizeof(float), 0), "zero vocab refused");
        check(!row_logits_copyable(-2, buf, 8 * 32000 * sizeof(float), 32000), "negative rows refused");
    }

    // ernie55: token_embd must exist, be BF16 [n_embd][rows >= vocab], with bytes covering the shape.
    {
        using basalt::models::ernie55::embedding_tensor_ok;
        using basalt::models::ernie55::TensorRef;
        std::string why;
        TensorRef t;
        t.type = 30;
        t.shape = {2048, 32000};
        t.bytes = 2048ull * 32000 * 2;
        check(embedding_tensor_ok(&t, 2048, 32000, why), "exact embedding accepted");
        t.shape = {2048, 32001};
        t.bytes = 2048ull * 32001 * 2;
        check(embedding_tensor_ok(&t, 2048, 32000, why), "embedding rows past vocab accepted");
        check(!embedding_tensor_ok(nullptr, 2048, 32000, why), "missing token_embd refused");
        t.shape = {2048, 31999};
        t.bytes = 2048ull * 31999 * 2;
        check(!embedding_tensor_ok(&t, 2048, 32000, why), "embedding rows below vocab refused");
        t.shape = {2048, 32000};
        t.bytes = 2048ull * 32000 * 2 - 2;
        check(!embedding_tensor_ok(&t, 2048, 32000, why), "embedding bytes short of the shape refused");
        t.bytes = 2048ull * 32000 * 2;
        t.type = 0;
        check(!embedding_tensor_ok(&t, 2048, 32000, why), "non-BF16 embedding refused");
        t.type = 30;
        t.shape = {1024, 32000};
        check(!embedding_tensor_ok(&t, 2048, 32000, why), "embedding width mismatch refused");
        t.shape = {2048};
        check(!embedding_tensor_ok(&t, 2048, 32000, why), "rank-1 embedding refused");
    }

    if (fails) return 1;
    std::printf("models_highs_test: all checks passed\n");
    return 0;
}

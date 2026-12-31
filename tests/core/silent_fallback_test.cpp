// tests/core/silent_fallback_test.cpp - falsifiers for phase 4 theme 1
// (silent no-op/truncate fallbacks, docs/review/HIGHS-LEDGER.md): each case
// was silently wrong/truncated/accepted before the fix and must now fail
// loudly, while the legitimate path stays unchanged. CPU only: no GPU, no
// real pack (the zimage pack is synthetic, built below).
#include "basalt/core/on_device.hpp"
#include "basalt/diffusion/zimage.hpp"
#include "basalt/gpu/check.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/prefill/peer_share.hpp"
#include "common/malformed_pack.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {
int g_fail = 0;
void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

// ---- EXL3/STQ shape predicates (kernels-a F7) --------------------------------
void test_exl3_shapes() {
    using namespace basalt::kernels::cpu;
    check(exl3_rows_shape_ok(1, 128, 0, 128), "exl3 legit rows shape");
    check(!exl3_rows_shape_ok(0, 128, 0, 128), "exl3 nt=0 rejected");
    check(!exl3_rows_shape_ok(-1, 128, 0, 128), "exl3 nt<0 rejected");
    check(!exl3_rows_shape_ok(9, 128, 0, 128), "exl3 nt>max rejected");
    check(!exl3_rows_shape_ok(1, 0, 0, 128), "exl3 n_in=0 rejected");
    check(!exl3_rows_shape_ok(1, -128, 0, 128), "exl3 n_in<0 rejected");
    check(!exl3_rows_shape_ok(1, 8192 + 128, 0, 128), "exl3 n_in>max rejected");
    check(!exl3_rows_shape_ok(1, 192, 0, 128), "exl3 n_in tail rejected");
    check(!exl3_rows_shape_ok(1, 128, -16, 128), "exl3 negative r0 rejected");
    check(!exl3_rows_shape_ok(1, 128, 128, 0), "exl3 inverted range rejected");
    check(exl3_prep_shape_ok(128) && !exl3_prep_shape_ok(0) && !exl3_prep_shape_ok(-128) &&
              !exl3_prep_shape_ok(8192 + 128) && !exl3_prep_shape_ok(192),
          "exl3 prep shape");
    check(exl3_finish_shape_ok(0, 256) && !exl3_finish_shape_ok(-128, 0) && !exl3_finish_shape_ok(0, 192),
          "exl3 finish shape");
    check(exl3_wrapper_range_ok(1, 0, 256, 256, 128), "wrapper legit range");
    check(!exl3_wrapper_range_ok(-1, 0, 256, 256, 128), "wrapper nt<0 rejected");
    check(!exl3_wrapper_range_ok(1, 0, 384, 256, 128), "wrapper past matrix rejected");
    check(!exl3_wrapper_range_ok(1, 0, 200, 256, 128), "wrapper rounding past matrix rejected");
#if !defined(_WIN32)
    // The entry point itself aborts on the bad shape (was: silent no-op /
    // OOB index). Child process so the abort is the evidence.
    const pid_t pid = fork();
    if (pid == 0) {
        Exl3Act act;
        const Exl3Act* ap[1] = {&act};
        float out_buf[128] = {};
        float* out[1] = {out_buf};
        const uint8_t w[64] = {};
        exl3_rows(Exl3Isa::scalar, 162, w, 128, ap, -1, out, 0, 128);
        _exit(0);   // reached only if the bad shape was silently accepted
    }
    int status = 0;
    waitpid(pid, &status, 0);
    check(WIFSIGNALED(status), "exl3_rows aborts on nt<0");
#endif
}

// ---- moe_fp4 contracts (kernels-b F07) ---------------------------------------
void test_moe_fp4_contracts() {
    using namespace basalt::prefill::fp4;
    Group g;
    g.n = 2;
    const int32_t bounds[3] = {0, 5, 9};
    g.bounds_host = bounds;
    check(group_run_ok(g, 0, 2), "group legit run");
    check(!group_run_ok(g, 0, 3), "group run past n rejected");
    check(!group_run_ok(g, -1, 1), "group negative i0 rejected");
    check(!group_run_ok(g, 0, 0), "group empty run rejected");
    check(!group_run_ok(g, 0, kMaxExperts + 1), "group run past blob array rejected");
    const int32_t shrinking[3] = {0, 9, 5};
    g.bounds_host = shrinking;
    check(!group_run_ok(g, 0, 2), "group shrinking bounds rejected");
    const int32_t negative[3] = {-1, 5, 9};
    g.bounds_host = negative;
    check(!group_run_ok(g, 0, 2), "group negative bound rejected");

    Batch b;
    check(batch_ok(b), "empty batch is a legitimate no-op");
    b.n = kMaxBatch + 1;
    b.total_rows = 16;
    check(!batch_ok(b), "batch past kMaxBatch rejected");
    b.n = -1;
    check(!batch_ok(b), "batch negative n rejected");
}

// ---- PeerShare entry validation (kernels-b F05) ------------------------------
void test_peer_share() {
    using basalt::prefill::PeerShare;
    PeerShare ps;
    std::string err;
    PeerShare::Dims d;
    d.n_embd = 128;
    d.n_ff = 256;
    d.group_bytes = 1024;
    d.act_bytes = 1024;
    d.max_tokens = 16;
    d.max_rows = 128;
    d.n_expert = 4;
    check(!ps.open(0, 0, d, err) && !err.empty(), "peer share main==peer rejected");
    d.launch_rows = 0;
    check(!ps.open(0, 1, d, err), "peer share launch_rows=0 rejected (was div-by-zero)");
    d.launch_rows = 1024;
    d.n_expert = 0;
    check(!ps.open(0, 1, d, err), "peer share n_expert=0 rejected");
    // Before open: run/join fail with an error, prepare throws (was null deref).
    PeerShare::Layer layer;
    check(!ps.run(layer, nullptr, 0, {}, nullptr, nullptr, err) && !err.empty(), "peer share run before open");
    check(!ps.join(nullptr, err) && !err.empty(), "peer share join before open");
    bool threw = false;
    try {
        ps.prepare(layer, {});
    } catch (const std::logic_error&) {
        threw = true;
    }
    check(threw, "peer share prepare before open throws");
}

// ---- OnDevice (engine-core 13) -----------------------------------------------
void test_on_device() {
    { const basalt::core::OnDevice none(-1); }   // negative: documented no-op
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        // No device here: selecting one must throw, not silently proceed on
        // whatever device happens to be current.
        bool threw = false;
        try {
            const basalt::core::OnDevice on(0);
        } catch (const basalt::gpu::GpuError&) {
            threw = true;
        }
        check(threw, "OnDevice throws when the device cannot be selected");
        (void) cudaGetLastError();
    }
}

// ---- ZImage pack validation (F-DIFF-1) ---------------------------------------
// Tiny config; every required tensor at its exact size, F32 zeros.
struct ZPack {
    std::string meta;
    std::string weights;
};

ZPack make_zpack(int n_heads, bool drop_one, bool truncate_one) {
    // dim 8, heads 2 (kv 1), head_dim 4, ffn 16, patch 2, cap 6, t_emb 8,
    // 1 layer + 1 refiner, vae base 8 mult {1,2}, latent 4, res blocks 1.
    const int D = 8, QD = 8, KVD = 4, F = 16, PD = 16, CAP = 6, TE = 8;
    std::vector<std::pair<std::string, size_t>> tensors;
    auto add = [&](const std::string& name, size_t n) { tensors.emplace_back(name, n); };
    add("dit.t_mlp_w1", D * TE); add("dit.t_mlp_b1", D); add("dit.t_mlp_w2", D * D); add("dit.t_mlp_b2", D);
    add("dit.x_emb_w", D * PD); add("dit.x_emb_b", D); add("dit.cap_norm_w", CAP);
    add("dit.cap_emb_w", D * CAP); add("dit.cap_emb_b", D); add("dit.final_norm_w", D);
    add("dit.final_proj_w", PD * D); add("dit.final_proj_b", PD);
    for (const char* pfx : {"dit.noise_refiner.0", "dit.context_refiner.0", "dit.layers.0"}) {
        const std::string p = pfx;
        add(p + ".attn_norm1", D); add(p + ".ffn_norm1", D);
        add(p + ".w_q", QD * D); add(p + ".w_k", KVD * D); add(p + ".w_v", KVD * D); add(p + ".w_o", D * QD);
        add(p + ".w_gate", F * D); add(p + ".w_up", F * D); add(p + ".w_down", D * F);
    }
    const int MC = 16, LC = 4, FC = 8;   // mid, latent, final channels
    add("vae.conv_in_w", MC * LC * 9); add("vae.conv_in_b", MC);
    add("vae.conv_norm_out_w", FC); add("vae.conv_norm_out_b", FC);
    add("vae.conv_out_w", 3 * FC * 9); add("vae.conv_out_b", 3);
    auto res = [&](const std::string& p, int ic, int oc) {
        add(p + ".norm1_w", ic); add(p + ".norm1_b", ic);
        add(p + ".conv1_w", (size_t) oc * ic * 9); add(p + ".conv1_b", oc);
        add(p + ".norm2_w", oc); add(p + ".norm2_b", oc);
        add(p + ".conv2_w", (size_t) oc * oc * 9); add(p + ".conv2_b", oc);
        if (ic != oc) { add(p + ".skip_w", (size_t) oc * ic); add(p + ".skip_b", oc); }
    };
    res("vae.mid.res1", MC, MC);
    res("vae.mid.res2", MC, MC);
    int prev = MC;
    for (int i = 0; i < 2; ++i) {
        const int oc = i == 0 ? MC : FC;
        for (int r = 0; r <= 1; ++r) {
            res("vae.up." + std::to_string(i) + ".res." + std::to_string(r), prev, oc);
            prev = oc;
        }
        if (i == 0) { add("vae.up.0.upsample_w", (size_t) oc * oc * 9); add("vae.up.0.upsample_b", oc); }
    }
    ZPack zp;
    size_t off = 0;
    std::string tj;
    for (size_t i = 0; i < tensors.size(); ++i) {
        if (drop_one && tensors[i].first == "dit.layers.0.w_q") continue;
        size_t n = tensors[i].second;
        if (truncate_one && tensors[i].first == "dit.layers.0.w_q") n -= 1;
        if (!tj.empty()) tj += ",";
        tj += "\"" + tensors[i].first + "\":{\"offset\":" + std::to_string(off) +
              ",\"bytes\":" + std::to_string(n * 4) + ",\"type\":\"F32\"}";
        off += n * 4;
    }
    zp.weights.assign(off, '\0');
    zp.meta = "{\"zimage_config\":{\"in_channels\":4,\"dim\":8,\"n_layers\":1,\"n_refiner_layers\":1,"
              "\"n_heads\":" + std::to_string(n_heads) +
              ",\"n_kv_heads\":1,\"head_dim\":4,\"ffn_dim\":16,\"patch_size\":2,\"cap_feat_dim\":6,"
              "\"t_emb_dim\":8,\"axes_dims\":[0,2,2],\"vae_latent_channels\":4,\"vae_base_channels\":8,"
              "\"vae_ch_mult\":[1,2],\"vae_num_res_blocks\":1,\"vae_num_groups\":4},\"tensors\":{" + tj + "}}";
    return zp;
}

bool zpack_loads(const ZPack& zp, std::string& err) {
    malformed_pack::PackSpec spec;
    spec.sections = {{"meta", zp.meta}, {"weights", zp.weights}};
    const std::string path = "silent_fallback_zimage_test.basalt";
    if (!malformed_pack::write_pack(path, spec)) return false;
    basalt::diffusion::ZImagePipeline pipe;
    const bool ok = pipe.load_pack(path, err);
    std::remove(path.c_str());
    return ok;
}

void test_zimage_pack() {
    std::string err;
    check(zpack_loads(make_zpack(2, false, false), err), "zimage legitimate tiny pack loads");
    check(!zpack_loads(make_zpack(0, false, false), err) && !err.empty(),
          "zimage n_heads=0 rejected cleanly (was SIGFPE)");
    check(!zpack_loads(make_zpack(2, true, false), err) && err.find("w_q") != std::string::npos,
          "zimage missing tensor rejected naming it (was silent accept)");
    check(!zpack_loads(make_zpack(2, false, true), err) && err.find("w_q") != std::string::npos,
          "zimage truncated tensor rejected naming it (was silent accept)");
}
}  // namespace

int main() {
    test_exl3_shapes();
    test_moe_fp4_contracts();
    test_peer_share();
    test_on_device();
    test_zimage_pack();
    if (g_fail) std::fprintf(stderr, "silent_fallback_test: %d failures\n", g_fail);
    return g_fail ? 1 : 0;
}

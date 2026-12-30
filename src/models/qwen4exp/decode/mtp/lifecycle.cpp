// src/models/qwen4exp/decode/mtp/lifecycle.cpp - see include/basalt/models/qwen4exp/decode/mtp.hpp.
#include "common.hpp"
#include "basalt/gpu/check.hpp"

namespace basalt::core {

using namespace mtp_detail;

MtpDrafter::~MtpDrafter() {
    const OnDevice on_device(device_);
    if (cs_) BASALT_GPU_CHECK_QUIET(cudaStreamSynchronize(cs_));
    if (cs2_) BASALT_GPU_CHECK_QUIET(cudaStreamSynchronize(cs2_));
    if (cs3_) BASALT_GPU_CHECK_QUIET(cudaStreamSynchronize(cs3_));
    if (ev_done_) BASALT_GPU_CHECK_QUIET(cudaEventDestroy(ev_done_));
    for (auto& e : prefill_exec_) if (e) BASALT_GPU_CHECK_QUIET(cudaGraphExecDestroy(e));
    for (auto& e : prefill_dev_exec_) if (e) BASALT_GPU_CHECK_QUIET(cudaGraphExecDestroy(e));
    if (pf_dev_) BASALT_GPU_CHECK_QUIET(cudaFree(pf_dev_));
    for (KvArena* a : store_arena_) delete a;
    if (rstage_) BASALT_GPU_CHECK_QUIET(cudaFree(rstage_));
    if (rkeep_) BASALT_GPU_CHECK_QUIET(cudaFree(rkeep_));
    if (own_R_) BASALT_GPU_CHECK_QUIET(cudaFree(own_R_));
    if (relay_) BASALT_GPU_CHECK_QUIET(cudaFree(relay_));
    for (float* r : pend_R_) if (r) BASALT_GPU_CHECK_QUIET(cudaFree(r));
    for (auto& row : round_exec_)
        for (auto& e : row) if (e) BASALT_GPU_CHECK_QUIET(cudaGraphExecDestroy(e));
    for (auto& row : step_exec_)
        for (auto& e : row) if (e) BASALT_GPU_CHECK_QUIET(cudaGraphExecDestroy(e));
    for (auto& row : cond_exec_)
        for (auto& e : row) if (e) BASALT_GPU_CHECK_QUIET(cudaGraphExecDestroy(e));
    if (cs_) BASALT_GPU_CHECK_QUIET(cudaStreamDestroy(cs_));
    if (cs2_) BASALT_GPU_CHECK_QUIET(cudaStreamDestroy(cs2_));
    if (cs3_) BASALT_GPU_CHECK_QUIET(cudaStreamDestroy(cs3_));
    if (ev_pf_) BASALT_GPU_CHECK_QUIET(cudaEventDestroy(ev_pf_));
    if (ev_pfj_) BASALT_GPU_CHECK_QUIET(cudaEventDestroy(ev_pfj_));
    if (ev_fork_) BASALT_GPU_CHECK_QUIET(cudaEventDestroy(ev_fork_));
    if (ev_join_) BASALT_GPU_CHECK_QUIET(cudaEventDestroy(ev_join_));
    if (dense_) BASALT_GPU_CHECK_QUIET(cudaFree(dense_));
    if (experts_) BASALT_GPU_CHECK_QUIET(cudaFree(experts_));
    qsa_state_release(st_);
    if (state_arena_) BASALT_GPU_CHECK_QUIET(cudaFree(state_arena_));
    if (arena_) BASALT_GPU_CHECK_QUIET(cudaFree(arena_));
    if (head_logits_) BASALT_GPU_CHECK_QUIET(cudaFree(head_logits_));
    if (dhead_) BASALT_GPU_CHECK_QUIET(cudaFree(dhead_));
    if (q4_) BASALT_GPU_CHECK_QUIET(cudaFree(q4_));
    if (screen_) BASALT_GPU_CHECK_QUIET(cudaFree(screen_));
    if (screen_scr_) BASALT_GPU_CHECK_QUIET(cudaFree(screen_scr_));
    if (dvocab_) BASALT_GPU_CHECK_QUIET(cudaFree(dvocab_));
    if (dxids_) BASALT_GPU_CHECK_QUIET(cudaFree(dxids_));
    if (top_scratch_) BASALT_GPU_CHECK_QUIET(cudaFree(top_scratch_));
    if (proxy_) BASALT_GPU_CHECK_QUIET(cudaFree(proxy_));
    if (proxy_scratch_) BASALT_GPU_CHECK_QUIET(cudaFree(proxy_scratch_));
    if (gstamp_) BASALT_GPU_CHECK_QUIET(cudaFree(gstamp_));
    void* hosts[] = {h_tok_, h_step_, h_pos_, h_row_, h_out_, h_prob_, diag_};
    for (void* h : hosts) if (h) BASALT_GPU_CHECK_QUIET(cudaFreeHost(h));
}


}

// src/prefill/prefill_attn.cpp - GDN and QSA attention prefill layer execution helpers.
// Peeled verbatim from src/prefill/prefill.cpp (run_impl and lm_run); zero logic edits.
#include "prefill_internal.hpp"

#include "strata/core/kv_host_dma.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/layout.hpp"
#include "strata/core/progress.hpp"
#include "strata/kernels/kv_nvfp4.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/loop_adapter.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_pattn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/qsa_two_pass.hpp"
#include "strata/kernels/qsa_two_pass_status.hpp"
#include "strata/prefill/kernels.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

namespace strata::prefill {

namespace {

void pf_step_log(bool step_sync, cudaStream_t cs, cudaStream_t copy, int64_t p0, const char* what, int64_t layer) {
    if (!step_sync) return;
    core::progress_at(what, layer, p0);
    const auto ts = Clock::now();
    const cudaError_t a = cudaStreamSynchronize(cs), b = cudaStreamSynchronize(copy);
    const double ms = ms_since(ts);
    if (ms > 250.0 || a != cudaSuccess || b != cudaSuccess)
        std::fprintf(stderr, "strata pf-step: chunk from token %lld, layer %lld: %s took %.0f ms (%s / %s)\n",
                     (long long) p0, (long long) layer, what, ms, cudaGetErrorString(a), cudaGetErrorString(b));
}

}  // namespace

// ======================= GDN (run_impl) =======================
bool Prefill::Impl::run_gdn_layer(const GdnLayerCtx& ctx, std::string& err) {
    Prefill::Impl& m = *this;
    const core::ModelGeometry& g = ctx.g;
    core::SessionState& ss = ctx.ss;
    const core::LayerView& v = ctx.v;
    PfTimer& pt = ctx.pt;
    const cudaStream_t cs = ctx.cs;
    const int64_t l = ctx.l;
    const int pass = ctx.pass;
    const int64_t gi = ctx.gi;
    const uint64_t gdn_floats = ctx.gdn_floats;
    const int64_t conv_stride_C = ctx.conv_stride_C;
    const int64_t T = ctx.T;
    const bool loop_on = ctx.loop_on;
    const bool kva_state_only = ctx.kva_state_only;
    const std::vector<int64_t>* fork_off = ctx.fork_off;
    const std::vector<int64_t>* fork_len = ctx.fork_len;
    const core::WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                          *wo = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                          *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                          *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                          *wsa = need(v, "ssm_a", err);
    if (!wqkv || !wg || !wo || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
    pt.mark(kPfGdn, cs);
    float* state = ss.gdn_state + (size_t) (gi - ss.gdn_ord0) * gdn_floats;
    float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
    const int64_t ld_y = pf_pad() && T >= std::max<int64_t>(pf_switch_min_t(), 64) ? ZV + ZV_PAD : 0;
    const bool try_qkv_f16 = !loop_on && !gdn_conv_fused_active(T, ld_y);
    m.gemm.arm_raw_f16(try_qkv_f16);
    if (!native_proj(m.gemm, wqkv, m.mixed_h, m.qkv, T, v.name("attn_qkv.weight"), err)) return false;
    const bool qkv_f16 = m.gemm.take_raw_f16();
    if (loop_on) strata::kernels::loop_lora_add(m.mixed, (int) N, m.qkv, (int) C, pass, l, strata::kernels::LoopTarget::kGdnQkv, (int) T, m.cs);
    // ext seam S2 (prefill_lora_after_proj): the GDN qkv projection's output, for whatever extension is attached
    // (ext/system-one: its dSA LoRA delta). The same spot the loop-side LoRA above takes; folds to nothing when OFF.
    if (!strata::ext::lora_add(strata::ext::LoraTarget::kGdnQkv, {l, ctx.p0, T, m.mixed_h, N, m.qkv, C, qkv_f16, N, C}, m.cs, err)) return false;
    // KVA: the gate projection feeds only the output normalization, which a state-only layer skips
    // (STRATA_KVA_GDN_NORM=1 keeps the full recurrence as the A/B control for the state-only one)
    static const bool kva_gdn_norm = [] {
        const char* v = std::getenv("STRATA_KVA_GDN_NORM");
        return v != nullptr && std::atoi(v) != 0;
    }();
    bool z_f16 = false;
    if (!kva_state_only || kva_gdn_norm) {
        m.gemm.arm_raw_f16(!loop_on && !gdn_conv_fused_active(T, ld_y) && !gdn_rec_wmma_active(T, ld_y));
        if (!native_proj(m.gemm, wg, m.mixed_h, m.z, T, v.name("attn_gate.weight"), err)) return false;
        z_f16 = m.gemm.take_raw_f16();
    }
    if (loop_on && (!kva_state_only || kva_gdn_norm))
        strata::kernels::loop_lora_add(m.mixed, (int) N, m.z, (int) ZV, pass, l, strata::kernels::LoopTarget::kGdnZ, (int) T, m.cs);
    if (!kva_state_only || kva_gdn_norm)   // ext seam S2: the GDN gate projection (same guard as the projection)
        if (!strata::ext::lora_add(strata::ext::LoraTarget::kGdnGate, {l, ctx.p0, T, m.mixed_h, N, m.z, ZV, z_f16, N, ZV}, m.cs, err)) return false;
    if (!bf16_proj(m.gemm, wa, m.mixed_bf, m.ab, T, v.name("ssm_alpha.weight"), err, 2 * HV, m.mixed_bf_lo)) return false;
    if (loop_on) strata::kernels::loop_lora_add(m.mixed, (int) N, m.ab, (int) (2 * HV), pass, l, strata::kernels::LoopTarget::kGdnA, (int) T, m.cs);
    if (!bf16_proj(m.gemm, wb, m.mixed_bf, m.ab + HV, T, v.name("ssm_beta.weight"), err, 2 * HV, m.mixed_bf_lo)) return false;
    if (loop_on) strata::kernels::loop_lora_add(m.mixed, (int) N, m.ab + HV, (int) (2 * HV), pass, l, strata::kernels::LoopTarget::kGdnB, (int) T, m.cs);
    pt.mark(kPfGdnConv, cs);   // "gdn" is the projections in; the rest on their own lines
    gdn_gates(m.ab, (const float*) wdt->data, (const float*) wsa->data, m.gate, m.beta, T, m.cs);
    if (fork_off != nullptr && fork_len != nullptr) {
        if (m.fork_gdn_floats < gdn_floats) {
            float* buf = nullptr;
            if (cudaMalloc((void**) &buf, (size_t) gdn_floats * sizeof(float)) != cudaSuccess) {
                err = "prefill (fork): no VRAM for GDN branch scratch";
                return false;
            }
            m.owned.push_back(buf);
            m.fork_gdn = buf;
            m.fork_gdn_floats = gdn_floats;
        }
        const size_t state_off = (size_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
        const int64_t y_stride = ld_y > 0 ? ld_y : ZV;
        for (size_t bi = 0; bi < (*fork_off).size(); ++bi) {
            const int64_t off = (*fork_off)[bi], len = (*fork_len)[bi];
            cudaMemcpyAsync(m.fork_gdn, state, (size_t) gdn_floats * sizeof(float), cudaMemcpyDeviceToDevice, m.cs);
            float* f_conv = m.fork_gdn + state_off;
            // #879 fix: stride by the global conv width (conv_stride_C), NOT the chunk-size C this scope shadows;
            // f16 arms advance the float pointer FIRST, then cast to uint16_t (half-unit advance was 2x short).
            const float* qkv_k = qkv_f16 ? (const float*) ((const uint16_t*) (m.qkv + off * conv_stride_C)) : (m.qkv + off * conv_stride_C);
            const float* z_k = z_f16 ? (const float*) ((const uint16_t*) (m.z + off * ZV)) : (m.z + off * ZV);
            pt.mark(kPfGdnConv, cs);
            gdn_conv(f_conv, qkv_k, (const float*) wc->data, m.hbuf + off * conv_stride_C, len, EPS, m.cs, qkv_f16);
            pt.mark(kPfGdnRec, cs);
            if (kva_state_only && !kva_gdn_norm)
                gdn_recurrence_state_only(m.fork_gdn, m.hbuf + off * conv_stride_C, m.gate + off * HV, m.beta + off * HV, m.y + off * ZV, len, m.cs);
            else
                gdn_recurrence(m.fork_gdn, m.hbuf + off * conv_stride_C, m.gate + off * HV, m.beta + off * HV, z_k, (const float*) wnm->data,
                               EPS, m.y + off * ZV, m.y_h + off * y_stride, len, m.cs, ld_y, z_f16);
        }
    } else {
        bool fused_gdn = false;
#if defined(STRATA_USE_HIP)
        // gfx12, STRATA_GDN_CHUNKED=1: conv and recurrence together, the conv output as FP16 (their time then shows in "gdn conv+gates")
        if (!kva_state_only && !qkv_f16 && !z_f16)
            fused_gdn = gdn_conv_recurrence_fused(conv, m.qkv, (const float*) wc->data, m.hbuf, state, m.gate, m.beta, m.z,
                                                  (const float*) wnm->data, EPS, EPS, m.y, m.y_h, T, m.cs, ld_y);
#endif
        if (!fused_gdn) gdn_conv(conv, m.qkv, (const float*) wc->data, m.hbuf, T, EPS, m.cs, qkv_f16);
        pt.mark(kPfGdnRec, cs);
        if (fused_gdn) {
        } else if (kva_state_only && !kva_gdn_norm)   // KVA: the recurrence without the output normalization
            gdn_recurrence_state_only(state, m.hbuf, m.gate, m.beta, m.y, T, m.cs);
        else
            gdn_recurrence(state, m.hbuf, m.gate, m.beta, m.z, (const float*) wnm->data, EPS, m.y, m.y_h, T, m.cs,
                           ld_y, z_f16);
    }
    pt.mark(kPfGdnOut, cs);
    if (!kva_state_only) {   // KVA: the out projection feeds only the residual write and the MoE half
        if (!native_proj(m.gemm, wo, m.y_h, m.bo, T, v.name("ssm_out.weight"), err, 0, ld_y)) return false;
        if (loop_on) strata::kernels::loop_lora_add_f16(m.y_h, (int) (ld_y ? ld_y : ZV), m.bo, (int) N, pass, l, strata::kernels::LoopTarget::kGdnOut, (int) T, m.cs);
    }
    return true;
}

// ======================= QSA (run_impl) =======================
bool Prefill::Impl::run_qsa_layer(const QsaLayerCtx& ctx, std::string& err) {
    Prefill::Impl& m = *this;
    const core::ModelGeometry& g = ctx.g;
    core::SessionState& ss = ctx.ss;
    const strata::kernels::QsaShapes& s = ctx.s;
    const core::LayerView& v = ctx.v;
    PfTimer& pt = ctx.pt;
    const cudaStream_t cs = ctx.cs;
    const int64_t l = ctx.l;
    const int pass = ctx.pass;
    const int64_t qi = ctx.qi;
    const int64_t qsa_index = ctx.qsa_index;
    int64_t& kv_pending = ctx.kv_pending;
    const int64_t p0 = ctx.p0;
    const int64_t pos0 = ctx.pos0;
    const int64_t n = ctx.n;
    const int64_t T = ctx.T;
    const bool loop_on = ctx.loop_on;
    const bool kva_state_only = ctx.kva_state_only;
    const bool step_sync = ctx.step_sync;
    const std::vector<int64_t>* fork_off = ctx.fork_off;
    const std::vector<int64_t>* fork_len = ctx.fork_len;
    const core::QsaState& st = ss.qsa_states[qi];
    const core::WeightRef *wq = need(v, "attn_q.weight", err), *wk = need(v, "attn_k.weight", err),
                          *wv = need(v, "attn_v.weight", err), *wo = need(v, "attn_output.weight", err),
                          *wik = need(v, "indexer.k_proj.weight", err),
                          *wiq = need(v, "indexer.q_proj.weight", err),
                          *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                          *wiqn = need(v, "indexer.q_norm.weight", err),
                          *wikn = need(v, "indexer.k_norm.weight", err);
    if (!wq || !wk || !wv || !wo || !wik || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
    pt.mark(kPfQsa, cs);
    if (!native_proj(m.gemm, wk, m.mixed_h, m.Kc, T, v.name("attn_k.weight"), err)) return false;
    if (loop_on) strata::kernels::loop_lora_add(m.mixed, (int) N, m.Kc, kKvW, pass, l, strata::kernels::LoopTarget::kQsaK, (int) T, m.cs);
    if (!native_proj(m.gemm, wv, m.mixed_h, m.Vc, T, v.name("attn_v.weight"), err)) return false;
    if (loop_on) strata::kernels::loop_lora_add(m.mixed, (int) N, m.Vc, kKvW, pass, l, strata::kernels::LoopTarget::kQsaV, (int) T, m.cs);
    // KVA: the query projections have no consumer when only the KV/indexer state advances
    if (!kva_state_only && !native_proj(m.gemm, wq, m.mixed_h, m.Qf, T, v.name("attn_q.weight"), err)) return false;
    if (loop_on && !kva_state_only) strata::kernels::loop_lora_add(m.mixed, (int) N, m.Qf, kQFull, pass, l, strata::kernels::LoopTarget::kQsaQ, (int) T, m.cs);
    pt.mark(kPfQsaIdxG, cs);   // STRATA_PREFILL_TIMING: "qsa proj" is the k, v and q projections
    if (!bf16_proj(m.gemm, wik, m.mixed_bf, m.idx_raw, T, v.name("indexer.k_proj.weight"), err, 0, m.mixed_bf_lo)) return false;
    if (!kva_state_only && !bf16_proj(m.gemm, wiq, m.mixed_bf, m.q_idx, T, v.name("indexer.q_proj.weight"), err, 0, m.mixed_bf_lo)) return false;
    pt.mark(kPfQsaPrep, cs);
    // KV streaming: this layer's cells [0, p0) come in from the host copy to the staging pool, and the
    // chunk's cells go to the host copy, the staging pool, and the VRAM slots of resident blocks
    const bool staged = st.kv_mode == 1;
    if (staged) {
        pt.mark(kPfKvStage, cs);
        if (kv_pending == qsa_index) {
            if (cudaStreamWaitEvent(cs, m.kv_ready, 0) != cudaSuccess) {
                err = "prefill: waiting for KV prefetch";
                return false;
            }
            kv_pending = -1;
        } else strata::kernels::kv_stage_from_host(pools_of(m.stage, m.ident_table), st.host,
                                            core::qsa_kv_format(st),
                                            (p0 + s.page_size - 1) / s.page_size, s, m.cs);
        pt.mark(kPfQsa, cs);
        pf_step_log(step_sync, m.cs, m.copy, p0, "reading the prompt (batched, step sync): the K/V staged from RAM at layer", l);
    }
#if defined(STRATA_USE_HIP)
    static const bool kv_host_dma = [] { const char* e = std::getenv("STRATA_KV_HOST_DMA"); return e && e[0] == '1'; }();
#else
    static const bool kv_host_dma = core::kv_host_dma_on(std::getenv("STRATA_KV_HOST_DMA"), true);
#endif
    const int64_t ld_a = pf_pad() && T >= std::max<int64_t>(pf_switch_min_t(), 64) ? ZV + ZV_PAD : 0;
    const int64_t attn_h_stride = ld_a > 0 ? ld_a : ZV;
    auto qsa_branch = [&](int64_t b_off, int64_t b_len, bool write_host) -> bool {
        float* Kc_b = m.Kc + b_off * kKvW;
        float* Vc_b = m.Vc + b_off * kKvW;
        float* Qf_b = m.Qf + b_off * kQFull;
        float* q_b = m.q + b_off * kQW;
        float* q_idx_b = m.q_idx + b_off * kIdxQW;
        float* idx_raw_b = m.idx_raw + b_off * 128;
        float* attn_b = m.attn + b_off * kQW;
        uint16_t* attn_h_b = m.attn_h + b_off * attn_h_stride;
        const int32_t* steps_b = m.steps_dev + b_off * strata::kernels::kStepCount;

        if (qsa_fuse_nr()) {
            rms_rope_rows(Kc_b, kKvW, kHeadDim, Kc_b, kKvW, (const float*) wkn->data, b_len, kNKv, kHeadDim, EPS, p0, strata::kernels::rope_scaling(), m.cs);
        } else {
            rms_rows(Kc_b, (const float*) wkn->data, b_len * 2, 256, 256, EPS, m.cs);
            rope(Kc_b, b_len, kNKv, kHeadDim, kKvW, p0, strata::kernels::rope_scaling(), m.cs);
        }
        const bool host_by_dma = write_host && core::kv_host_dma_use(kv_host_dma, staged, m.stage.present());
        const strata::kernels::KvHostPools* host_w = (!write_host || host_by_dma) ? nullptr : &st.host;
        if (st.kv_hybrid) {   // K8V4: K INT8 unrotated, V rotated Q4_0 (only V and the output rotate)
            strata::kernels::fwht256_inplace_cuda(Vc_b, b_len * 2, m.cs);
            const strata::kernels::KvHostPools hk = strata::kernels::kv_hybrid_k_half(st.host),
                                               hv = strata::kernels::kv_hybrid_v_half(st.host),
                                               sk = strata::kernels::kv_hybrid_k_half(m.stage),
                                               sv = strata::kernels::kv_hybrid_v_half(m.stage);
            const bool mirror = write_host && st.host.present();
            kv_append(Kc_b, Kc_b, b_len, p0, st.page_table, s.page_size, nullptr, nullptr,
                      st.k_q, st.k_q, st.k_scale, st.k_scale, m.cs, mirror ? &hk : nullptr,
                      staged ? &sk : nullptr);
            strata::kernels::kv_append_q4(st.v_q4, st.v_q4, st.page_table, p0, b_len, Vc_b, Vc_b, s, m.cs,
                                          mirror ? &hv : nullptr, staged ? &sv : nullptr);
        } else {
            if (st.kv_rot) {   // rotated K and V (kv_q4.hpp), the queries below too, the output back
                strata::kernels::fwht256_inplace_cuda(Kc_b, b_len * 2, m.cs);
                strata::kernels::fwht256_inplace_cuda(Vc_b, b_len * 2, m.cs);
            }
            if (st.kv_nvfp4)
                strata::kernels::kv_append_nvfp4(st.k_nvfp4, st.v_nvfp4, st.page_table, p0, b_len, Kc_b, Vc_b, s, m.cs,
                                                 host_w, staged ? &m.stage : nullptr);
            else if (st.kv_q4)
                strata::kernels::kv_append_q4(st.k_q4, st.v_q4, st.page_table, p0, b_len, Kc_b, Vc_b, s, m.cs,
                                              host_w, staged ? &m.stage : nullptr);
            else
                kv_append(Kc_b, Vc_b, b_len, p0, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool,
                          st.kv_int8 ? nullptr : st.v_pool, st.k_q, st.v_q, st.k_scale, st.v_scale, m.cs,
                          host_w, staged ? &m.stage : nullptr);
            if (host_by_dma)
                strata::kernels::kv_unstage_to_host(pools_of(m.stage, m.ident_table), st.host,
                                                    core::qsa_kv_format(st), p0 / s.page_size,
                                                    (p0 + b_len + s.page_size - 1) / s.page_size, s, m.cs);
        }
        if (staged) pf_step_log(step_sync, m.cs, m.copy, p0, "reading the prompt (batched, step sync): the K/V append at layer", l);
        if (qsa_fuse_nr()) {
            rms_rope_rows(Qf_b, kNHead * 2 * kHeadDim, 2 * kHeadDim, q_b, kQW, (const float*) wqn->data, b_len, kNHead, kHeadDim, EPS, p0, strata::kernels::rope_scaling(), m.cs);
        } else {
            split_q(Qf_b, q_b, b_len, m.cs);
            rms_rows(q_b, (const float*) wqn->data, b_len * kNHead, kHeadDim, kHeadDim, EPS, m.cs);
            rope(q_b, b_len, kNHead, kHeadDim, kQW, p0, strata::kernels::rope_scaling(), m.cs);
        }
        if (st.kv_rot) strata::kernels::fwht256_inplace_cuda(q_b, b_len * kNHead, m.cs);
        if (qsa_fuse_nr()) {
            rms_rope_rows(q_idx_b, kIdxQW, kIdxK, q_idx_b, kIdxQW, (const float*) wiqn->data, b_len, kIdxQHeads, kIdxK, EPS, p0, strata::kernels::rope_scaling(), m.cs);
        } else {
            rms_rows(q_idx_b, (const float*) wiqn->data, b_len * 4, 128, 128, EPS, m.cs);
            rope(q_idx_b, b_len, kIdxQHeads, kIdxK, kIdxQW, p0, strata::kernels::rope_scaling(), m.cs);
        }
        const strata::kernels::QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
        pt.mark(kPfQsaIdx, cs);
        try {
            static const bool per_token = std::getenv("STRATA_INDEXER_PER_TOKEN") != nullptr;
            if (!per_token) {
                strata::kernels::native_qsa_indexer_append_batch(idx_raw_b, b_len, p0, 0, (const float*) wikn->data,
                                                                 EPS, ib, s, st.max_cells,
                                                                 strata::kernels::rope_scaling(), m.cs);
            }
            for (int64_t t = 0; per_token && t < b_len; ++t) {
                const int32_t* step_t = steps_b + t * strata::kernels::kStepCount;
                strata::kernels::native_qsa_indexer_append(idx_raw_b + t * 128, step_t + strata::kernels::kStepPos, 0,
                                                           (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                           strata::kernels::rope_scaling(), m.cs);
            }
        } catch (const std::exception& e) { err = std::string("prefill indexer: ") + e.what(); return false; }
        if (kva_state_only) return true;
        pt.mark(kPfQsaSel, cs);
#if !defined(STRATA_GPU_METAL)
        static const bool tp_on = strata::kernels::qsa_two_pass_on();
        static const bool tp_check = tp_on && strata::kernels::qsa_two_pass_check_on();
        static const int64_t tp_min = strata::kernels::qsa_two_pass_min_blocks();
        const uint64_t tp_bytes = (uint64_t) m.T * ZV * sizeof(float);
        const int64_t tp_nbid = b_len > 0 ? (int64_t) m.steps_host[(size_t) ((b_off + b_len - 1) * strata::kernels::kStepCount +
                                                                             strata::kernels::kStepNBid)] : 0;
        const bool tp_ok = tp_on && tp_nbid + 1 >= tp_min &&
                           strata::kernels::qsa_two_pass_keys(st.idx_pooled, tp_nbid, m.sel_batch, m.max_blocks,
                                                              m.attn, tp_bytes, m.cs);
#endif
        for (int64_t t0 = 0; t0 < b_len; t0 += m.sel_batch) {
            const int64_t nb = std::min(m.sel_batch, b_len - t0);
            const int32_t* steps0 = steps_b + t0 * strata::kernels::kStepCount;
            const int64_t active = (int64_t) m.steps_host[(size_t) ((b_off + t0 + nb - 1) * strata::kernels::kStepCount +
                                                                    strata::kernels::kStepNBid)] + 1;
            static const bool old_sel = std::getenv("STRATA_SELECT_OLD") != nullptr;
            bool tp_call = false;
#if !defined(STRATA_GPU_METAL)
            tp_call = tp_ok && !old_sel && active >= tp_min &&
                      strata::kernels::qsa_block_scores_two_pass(st.idx_pooled, st.idx_dead, q_idx_b + t0 * kIdxQW,
                                                                 steps0, nb, m.sel_batch, m.max_blocks, s,
                                                                 m.sel_scores, m.attn, tp_bytes, m.cs, active);
#endif
            if (!tp_call && (old_sel || !strata::kernels::qsa_block_scores_tc(st.idx_pooled, st.idx_dead, q_idx_b + t0 * kIdxQW,
                                                                 steps0, nb, m.max_blocks, s, m.sel_scores,
                                                                 m.cs, active)))
                strata::kernels::qsa_block_scores(st.idx_pooled, st.idx_dead, q_idx_b + t0 * kIdxQW, steps0, nb,
                                                  m.max_blocks, s, m.sel_scores, m.cs, active);
            strata::kernels::qsa_block_topk(m.sel_scores, steps0, nb, m.max_blocks, m.cap, s,
                                            m.sel_ids + t0 * m.cap, m.cs, active);
#if !defined(STRATA_GPU_METAL)
            if (tp_call && tp_check) {
                const size_t want_sc = (size_t) m.sel_batch * (size_t) m.max_blocks, want_ids = (size_t) m.sel_batch * (size_t) m.cap;
                const uint64_t at = (strata::kernels::qsa_two_pass_scratch_bytes(m.sel_batch, m.max_blocks) + 255u) & ~uint64_t(255u);
                const uint64_t at_ids = at + (((uint64_t) want_sc * 4u + 255u) & ~uint64_t(255u));
                float* ref_sc = nullptr;
                int32_t* ref_ids = nullptr;
                if (at_ids + (uint64_t) want_ids * 4u <= tp_bytes) {
                    ref_sc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(m.attn) + at);
                    ref_ids = reinterpret_cast<int32_t*>(reinterpret_cast<uint8_t*>(m.attn) + at_ids);
                } else {
                    if (want_sc > m.tp_ref_sc_n || want_ids > m.tp_ref_ids_n) {
                        float* own_sc = nullptr;
                        int32_t* own_ids = nullptr;
                        const bool ok = cudaMalloc((void**) &own_sc, want_sc * 4) == cudaSuccess &&
                                        cudaMalloc((void**) &own_ids, want_ids * 4) == cudaSuccess;
                        if (own_sc) m.owned.push_back(own_sc);
                        if (own_ids) m.owned.push_back(own_ids);
                        if (!ok) {
                            err = "STRATA_SELECT_TWO_PASS_CHECK: no room for its buffers";
                            return false;
                        }
                        m.tp_ref_sc = own_sc;
                        m.tp_ref_ids = own_ids;
                        m.tp_ref_sc_n = want_sc;
                        m.tp_ref_ids_n = want_ids;
                    }
                    ref_sc = m.tp_ref_sc;
                    ref_ids = m.tp_ref_ids;
                }
                if (!strata::kernels::qsa_block_scores_tc(st.idx_pooled, st.idx_dead, q_idx_b + t0 * kIdxQW, steps0, nb,
                                                          m.max_blocks, s, ref_sc, m.cs, active)) {
                    err = "STRATA_SELECT_TWO_PASS_CHECK: the tensor-core scorer did not run";
                    return false;
                }
                strata::kernels::qsa_block_topk(ref_sc, steps0, nb, m.max_blocks, m.cap, s, ref_ids, m.cs, active);
                strata::kernels::qsa_two_pass_check(m.sel_scores, m.sel_ids + t0 * m.cap, ref_sc, ref_ids, steps0, nb,
                                                    m.sel_batch, m.max_blocks, m.cap, m.attn, m.cs);
            }
#endif
        }
        if (fork_off == nullptr) {
            if (static const bool ovl = std::getenv("STRATA_SEL_OVERLAP") != nullptr; ovl && qsa_index == 0) {
                std::vector<int32_t> ids((size_t) (b_len * m.cap));
                cudaMemcpyAsync(ids.data(), m.sel_ids, ids.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                cudaStreamSynchronize(m.cs);
                double sum_w = 0, sum_u = 0;
                for (int64_t t0 = 0; t0 + 16 <= b_len; t0 += 16) {
                    std::vector<int32_t> u;
                    for (int64_t t = t0; t < t0 + 16; ++t) {
                        const int64_t w = m.steps_host[(size_t) (t * strata::kernels::kStepCount + strata::kernels::kStepWidth)];
                        sum_w += (double) w;
                        u.insert(u.end(), ids.begin() + t * m.cap, ids.begin() + t * m.cap + w);
                    }
                    std::sort(u.begin(), u.end());
                    sum_u += (double) (std::unique(u.begin(), u.end()) - u.begin());
                }
                std::fprintf(stderr, "strata prefill: selection overlap at %lld: 16-query tiles read %.1f%% of the "
                                     "cells one query at a time does\n", (long long) p0, sum_w > 0 ? 100.0 * sum_u / sum_w : 0.0);
            }
            if (static const bool f16chk = std::getenv("STRATA_IDX_FP16_CHECK") != nullptr; f16chk) {
                static float *pooled16 = nullptr, *dead16 = nullptr;
                static int32_t* ids16 = nullptr;
                static double shared = 0, cells = 0;
                static long long queries = 0, same = 0, sel_queries = 0;
                const int64_t rows = st.idx_pooled_rows;
                if (pooled16 == nullptr &&
                    (cudaMalloc((void**) &pooled16, (size_t) rows * s.idx_dim * 4) != cudaSuccess ||
                     cudaMalloc((void**) &dead16, (size_t) s.idx_dim * 4) != cudaSuccess ||
                     cudaMalloc((void**) &ids16, (size_t) (m.T * m.cap) * 4) != cudaSuccess)) {
                    err = "STRATA_IDX_FP16_CHECK: no room for its buffers";
                    return false;
                }
                round_f16(st.idx_pooled, pooled16, rows * s.idx_dim, m.cs);
                round_f16(st.idx_dead, dead16, s.idx_dim, m.cs);
                for (int64_t t0 = 0; t0 < b_len; t0 += m.sel_batch) {
                    const int64_t nb = std::min(m.sel_batch, b_len - t0);
                    const int32_t* steps0 = steps_b + t0 * strata::kernels::kStepCount;
                    strata::kernels::qsa_block_scores(pooled16, dead16, q_idx_b + t0 * kIdxQW, steps0, nb,
                                                      m.max_blocks, s, m.sel_scores, m.cs);
                    strata::kernels::qsa_block_topk(m.sel_scores, steps0, nb, m.max_blocks, m.cap, s,
                                                    ids16 + t0 * m.cap, m.cs);
                }
                std::vector<int32_t> a((size_t) (b_len * m.cap)), b((size_t) (b_len * m.cap));
                cudaMemcpyAsync(a.data(), m.sel_ids, a.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                cudaMemcpyAsync(b.data(), ids16, b.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                cudaStreamSynchronize(m.cs);
                for (int64_t t = 0; t < b_len; ++t) {
                    const int64_t w = m.steps_host[(size_t) (t * strata::kernels::kStepCount + strata::kernels::kStepWidth)];
                    const int32_t *x = a.data() + t * m.cap, *y = b.data() + t * m.cap;
                    int64_t i = 0, j = 0, c = 0;
                    while (i < w && j < w) {
                        if (x[i] == y[j]) { ++c; ++i; ++j; } else if (x[i] < y[j]) ++i; else ++j;
                    }
                    ++queries;
                    same += c == w;
                    if (p0 + t + 1 > m.cap) { ++sel_queries; shared += (double) c; cells += (double) w; }
                }
                if (qsa_index + 1 == g.n_qsa_layers())
                    std::fprintf(stderr, "strata prefill: FP16 indexer keys: %lld of %lld selections identical; "
                                         "where the selection is sparse, %.4f%% of cells shared (%lld queries)\n",
                                 same, queries, cells > 0 ? 100.0 * shared / cells : 100.0, sel_queries);
            }
            if (static const char* dump = std::getenv("STRATA_QSA_DUMP"); dump != nullptr) {
                static const long long last = std::getenv("STRATA_QSA_DUMP_LAST")
                                                  ? std::atoll(std::getenv("STRATA_QSA_DUMP_LAST")) : 4096;
                static const int only = std::getenv("STRATA_QSA_DUMP_LAYER") ? std::atoi(std::getenv("STRATA_QSA_DUMP_LAYER")) : -1;
                if (p0 + b_len > pos0 + n - last && (only < 0 || only == (int) qsa_index)) {
                    std::vector<int32_t> h((size_t) (b_len * m.cap));
                    cudaMemcpyAsync(h.data(), m.sel_ids, h.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                    cudaStreamSynchronize(m.cs);
                    if (std::FILE* f = std::fopen(dump, "ab")) {
                        const int32_t hdr[4] = {(int32_t) qsa_index, (int32_t) p0, (int32_t) b_len, (int32_t) m.cap};
                        std::fwrite(hdr, 4, 4, f);
                        std::fwrite(h.data(), 4, h.size(), f);
                        if (std::getenv("STRATA_QSA_DUMP_STEPS")) {
                            std::vector<int32_t> sv((size_t) (b_len * strata::kernels::kStepCount));
                            cudaMemcpy(sv.data(), steps_b, sv.size() * 4, cudaMemcpyDeviceToHost);
                            std::fwrite(sv.data(), 4, sv.size(), f);
                        }
                        std::fclose(f);
                    }
                }
            }
        }
        const strata::kernels::QsaAttnPools pools = staged ? pools_of(m.stage, m.ident_table)
                                                           : core::qsa_attn_pools(st);
        pt.mark(kPfQsaAttn, cs);
        static const bool old_attn = std::getenv("STRATA_PROMPT_ATTN_OLD") != nullptr;
        const bool gated = !old_attn && !st.kv_rot && !st.kv_hybrid && qsa_fuse_gate() &&
                           strata::kernels::qsa_prompt_attn_batch_gated(q_b, pools, m.sel_ids, steps_b, m.cap, s, Qf_b,
                                                                        attn_h_b, attn_h_stride, b_len, m.cs);
        {
            static bool told = false;
            if (!told) {
                told = true;
                std::fprintf(stderr, "strata prefill: QSA layers: norm + rope in one pass %s, attention gate in the attention epilogue %s\n",
                             qsa_fuse_nr() ? "on" : "off", gated ? "on" : "off");
            }
        }
        if (!gated && (old_attn || !strata::kernels::qsa_prompt_attn_batch(q_b, pools, m.sel_ids, steps_b, m.cap, s,
                                                                            attn_b, b_len, m.cs)))
#if !defined(STRATA_GPU_METAL)
            if (!(strata::kernels::pattn_mode() != 0 &&
                  strata::kernels::qsa_pattn_batch(q_b, pools, m.sel_ids, steps_b, m.cap, s, m.attn_scratch,
                                                   (uint64_t) m.attn_batch *
                                                       strata::kernels::qsa_decode_attn_scratch_floats(m.cap, s),
                                                   attn_b, b_len, m.cs)))
#endif
            for (int64_t t0 = 0; t0 < b_len; t0 += m.attn_batch) {
                const int64_t nb = std::min(m.attn_batch, b_len - t0);
                strata::kernels::qsa_decode_attn_batch(q_b + t0 * kQW, pools, m.sel_ids + t0 * m.cap,
                                                       steps_b + t0 * strata::kernels::kStepCount, m.cap,
                                                       s, m.attn_scratch, attn_b + t0 * kQW, nb, m.cs);
            }
        if (st.kv_rot || st.kv_hybrid) strata::kernels::fwht256_inplace_cuda(attn_b, b_len * kNHead, m.cs);
        pt.mark(kPfQsa, cs);
        if (!gated) gate_attn(attn_b, Qf_b, attn_h_b, b_len, m.cs, ld_a);
        return true;
    };

    if (fork_off != nullptr && fork_len != nullptr) {
        const size_t tail_bytes = (size_t) (s.idx_block - 1) * (size_t) s.idx_dim * sizeof(float);
        const size_t dead_bytes = (size_t) s.idx_dim * sizeof(float);
        const size_t idx_bytes = tail_bytes + dead_bytes + sizeof(int32_t);
        if (st.idx_tail && st.idx_dead && st.idx_block_pos) {
            if (m.fork_idx_bytes < idx_bytes) {
                uint8_t* buf = nullptr;
                if (cudaMalloc((void**) &buf, idx_bytes) != cudaSuccess) {
                    err = "prefill (fork): no VRAM for QSA indexer save";
                    return false;
                }
                m.owned.push_back(buf);
                m.fork_idx = buf;
                m.fork_idx_bytes = idx_bytes;
            }
            cudaMemcpyAsync(m.fork_idx, st.idx_tail, tail_bytes, cudaMemcpyDeviceToDevice, m.cs);
            cudaMemcpyAsync(m.fork_idx + tail_bytes, st.idx_dead, dead_bytes, cudaMemcpyDeviceToDevice, m.cs);
            cudaMemcpyAsync(m.fork_idx + tail_bytes + dead_bytes, st.idx_block_pos, sizeof(int32_t), cudaMemcpyDeviceToDevice, m.cs);
        }
        auto restore_idx = [&]() {
            if (!(st.idx_tail && st.idx_dead && st.idx_block_pos)) return;
            cudaMemcpyAsync(st.idx_tail, m.fork_idx, tail_bytes, cudaMemcpyDeviceToDevice, m.cs);
            cudaMemcpyAsync(st.idx_dead, m.fork_idx + tail_bytes, dead_bytes, cudaMemcpyDeviceToDevice, m.cs);
            cudaMemcpyAsync(st.idx_block_pos, m.fork_idx + tail_bytes + dead_bytes, sizeof(int32_t), cudaMemcpyDeviceToDevice, m.cs);
            if (p0 > 0 && st.idx_pooled != nullptr && (p0 / s.idx_block) < st.idx_pooled_rows)
                cudaMemcpyAsync(st.idx_pooled + (size_t) (p0 / s.idx_block) * s.idx_dim,
                                m.fork_idx + tail_bytes, dead_bytes, cudaMemcpyDeviceToDevice, m.cs);
        };
        for (size_t bi = 0; bi < (*fork_off).size(); ++bi) {
            if (bi > 0) restore_idx();
            if (!qsa_branch((*fork_off)[bi], (*fork_len)[bi], false)) return false;
        }
        restore_idx();
    } else {
        if (!qsa_branch(0, T, true)) return false;
    }
    if (kva_state_only) return true;
    if (!native_proj(m.gemm, wo, m.attn_h, m.bo, T, v.name("attn_output.weight"), err, 0, ld_a)) return false;
    if (loop_on) strata::kernels::loop_lora_add_f16(m.attn_h, (int) (ld_a ? ld_a : kQW), m.bo, (int) N, pass, l, strata::kernels::LoopTarget::kQsaO, (int) T, m.cs);
    // ext seam S2 (prefill_lora_after_proj): the QSA output projection (FP32 rows: y_f16 false here)
    if (!strata::ext::lora_add(strata::ext::LoraTarget::kQsaOut, {l, ctx.p0, T, m.attn_h, kQW, m.bo, ld_a ? ld_a : N, false, kQW, N}, m.cs, err)) return false;
    return true;
}

// ======================= GDN (lm_run) =======================
bool Prefill::Impl::run_gdn_layer_lm(const GdnLmCtx& ctx, std::string& err) {
    Prefill::Impl& m = *this;
    const core::ModelGeometry& g = ctx.g;
    core::SessionState* ssp = ctx.ssp;
    const core::LayerView& v = ctx.v;
    PfTimer& pt = ctx.pt;
    const cudaStream_t cs = ctx.cs;
    const int64_t gdn_index = ctx.gdn_index;
    const uint64_t gdn_floats = ctx.gdn_floats;
    const int64_t T = ctx.T;
    const core::WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                          *wo = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                          *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                          *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                          *wsa = need(v, "ssm_a", err);
    if (!wqkv || !wg || !wo || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
    pt.mark(kPfGdn, cs);
    float* state = ssp->gdn_state + (size_t) (gdn_index - ssp->gdn_ord0) * gdn_floats;
    float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
    m.gemm.arm_raw_f16(!gdn_conv_fused_active(T, 0));
    if (!native_proj(m.gemm, wqkv, m.mixed_h, m.qkv, T, v.name("attn_qkv.weight"), err)) return false;
    const bool qkv_f16 = m.gemm.take_raw_f16();
    m.gemm.arm_raw_f16(!gdn_conv_fused_active(T, 0) && !gdn_rec_wmma_active(T, 0));
    if (!native_proj(m.gemm, wg, m.mixed_h, m.z, T, v.name("attn_gate.weight"), err)) return false;
    const bool z_f16 = m.gemm.take_raw_f16();
    if (!bf16_proj(m.gemm, wa, m.mixed_bf, m.ab, T, v.name("ssm_alpha.weight"), err, 2 * HV, m.mixed_bf_lo)) return false;
    if (!bf16_proj(m.gemm, wb, m.mixed_bf, m.ab + HV, T, v.name("ssm_beta.weight"), err, 2 * HV, m.mixed_bf_lo)) return false;
    pt.mark(kPfGdnConv, cs);
    gdn_gates(m.ab, (const float*) wdt->data, (const float*) wsa->data, m.gate, m.beta, T, cs);
    bool fused_gdn = false;
#if defined(STRATA_USE_HIP)
    if (!qkv_f16 && !z_f16)
        fused_gdn = gdn_conv_recurrence_fused(conv, m.qkv, (const float*) wc->data, m.hbuf, state, m.gate, m.beta, m.z,
                                              (const float*) wnm->data, EPS, EPS, m.y, m.y_h, T, cs, 0);
#endif
    if (!fused_gdn) gdn_conv(conv, m.qkv, (const float*) wc->data, m.hbuf, T, EPS, cs, qkv_f16);
    pt.mark(kPfGdnRec, cs);
    if (!fused_gdn)
        gdn_recurrence(state, m.hbuf, m.gate, m.beta, m.z, (const float*) wnm->data, EPS, m.y, m.y_h, T, cs, 0, z_f16);
    pt.mark(kPfGdnOut, cs);
    if (!native_proj(m.gemm, wo, m.y_h, m.bo, T, v.name("ssm_out.weight"), err)) return false;
    return true;
}

// ======================= QSA (lm_run) =======================
bool Prefill::Impl::run_qsa_layer_lm(const QsaLmCtx& ctx, std::string& err) {
    Prefill::Impl& m = *this;
    core::SessionState* ssp = ctx.ssp;
    const strata::kernels::QsaShapes& s = ctx.s;
    const core::LayerView& v = ctx.v;
    PfTimer& pt = ctx.pt;
    const cudaStream_t cs = ctx.cs;
    const int64_t qsa_index = ctx.qsa_index;
    const int64_t p0 = ctx.p0;
    const int64_t T = ctx.T;
    const core::QsaState& st = ssp->qsa_states[qsa_index];
    const core::WeightRef *wq = need(v, "attn_q.weight", err), *wk = need(v, "attn_k.weight", err),
                          *wv = need(v, "attn_v.weight", err), *wo = need(v, "attn_output.weight", err),
                          *wik = need(v, "indexer.k_proj.weight", err),
                          *wiq = need(v, "indexer.q_proj.weight", err),
                          *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                          *wiqn = need(v, "indexer.q_norm.weight", err),
                          *wikn = need(v, "indexer.k_norm.weight", err);
    if (!wq || !wk || !wv || !wo || !wik || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
    pt.mark(kPfQsa, cs);
    if (!native_proj(m.gemm, wk, m.mixed_h, m.Kc, T, v.name("attn_k.weight"), err)) return false;
    if (!native_proj(m.gemm, wv, m.mixed_h, m.Vc, T, v.name("attn_v.weight"), err)) return false;
    if (!native_proj(m.gemm, wq, m.mixed_h, m.Qf, T, v.name("attn_q.weight"), err)) return false;
    if (!bf16_proj(m.gemm, wik, m.mixed_bf, m.idx_raw, T, v.name("indexer.k_proj.weight"), err, 0, m.mixed_bf_lo)) return false;
    if (!bf16_proj(m.gemm, wiq, m.mixed_bf, m.q_idx, T, v.name("indexer.q_proj.weight"), err, 0, m.mixed_bf_lo)) return false;
    if (qsa_fuse_nr()) {
        rms_rope_rows(m.Kc, 512, 256, m.Kc, 512, (const float*) wkn->data, T, 2, 256, EPS, p0, strata::kernels::rope_scaling(), cs);
    } else {
        rms_rows(m.Kc, (const float*) wkn->data, T * 2, 256, 256, EPS, cs);
        rope(m.Kc, T, 2, 256, 512, p0, strata::kernels::rope_scaling(), cs);
    }
    const bool staged = st.kv_mode == 1;
    if (staged) {
        pt.mark(kPfKvStage, cs);
        strata::kernels::kv_stage_from_host(pools_of(m.stage, m.ident_table), st.host,
                                            core::qsa_kv_format(st),
                                            (p0 + s.page_size - 1) / s.page_size, s, cs);
        pt.mark(kPfQsa, cs);
    }
#if defined(STRATA_USE_HIP)
    static const bool kv_host_dma = [] { const char* e = std::getenv("STRATA_KV_HOST_DMA"); return e && e[0] == '1'; }();
#else
    static const bool kv_host_dma = core::kv_host_dma_on(std::getenv("STRATA_KV_HOST_DMA"), true);
#endif
    const bool host_by_dma = core::kv_host_dma_use(kv_host_dma, staged, m.stage.present());
    const strata::kernels::KvHostPools* host_w = host_by_dma ? nullptr : &st.host;
    if (st.kv_hybrid) {
        // streamed: each half writes its part of the host copy and of the staging pool
        strata::kernels::fwht256_inplace_cuda(m.Vc, T * 2, cs);
        const strata::kernels::KvHostPools hk = strata::kernels::kv_hybrid_k_half(st.host),
                                           hv = strata::kernels::kv_hybrid_v_half(st.host),
                                           sk = strata::kernels::kv_hybrid_k_half(m.stage),
                                           sv = strata::kernels::kv_hybrid_v_half(m.stage);
        const bool mirror = st.host.present();
        kv_append(m.Kc, m.Kc, T, p0, st.page_table, s.page_size, nullptr, nullptr,
                  st.k_q, st.k_q, st.k_scale, st.k_scale, cs, mirror ? &hk : nullptr,
                  staged ? &sk : nullptr);
        strata::kernels::kv_append_q4(st.v_q4, st.v_q4, st.page_table, p0, T, m.Vc, m.Vc, s, cs,
                                      mirror ? &hv : nullptr, staged ? &sv : nullptr);
    } else {
        if (st.kv_rot) {
            strata::kernels::fwht256_inplace_cuda(m.Kc, T * 2, cs);
            strata::kernels::fwht256_inplace_cuda(m.Vc, T * 2, cs);
        }
        if (st.kv_nvfp4)
            strata::kernels::kv_append_nvfp4(st.k_nvfp4, st.v_nvfp4, st.page_table, p0, T, m.Kc, m.Vc, s, cs,
                                            host_w, staged ? &m.stage : nullptr);
        else if (st.kv_q4)
            strata::kernels::kv_append_q4(st.k_q4, st.v_q4, st.page_table, p0, T, m.Kc, m.Vc, s, cs,
                                          host_w, staged ? &m.stage : nullptr);
        else
            kv_append(m.Kc, m.Vc, T, p0, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool,
                      st.kv_int8 ? nullptr : st.v_pool, st.k_q, st.v_q, st.k_scale, st.v_scale, cs,
                      host_w, staged ? &m.stage : nullptr);
        if (host_by_dma)
            strata::kernels::kv_unstage_to_host(pools_of(m.stage, m.ident_table), st.host,
                                                core::qsa_kv_format(st), p0 / s.page_size,
                                                (p0 + T + s.page_size - 1) / s.page_size, s, cs);
    }
    if (qsa_fuse_nr()) {
        rms_rope_rows(m.Qf, kQFull, 2 * kHeadDim, m.q, kQW, (const float*) wqn->data, T, kNHead, kHeadDim, EPS, p0, strata::kernels::rope_scaling(), cs);
    } else {
        split_q(m.Qf, m.q, T, cs);
        rms_rows(m.q, (const float*) wqn->data, T * kNHead, kHeadDim, kHeadDim, EPS, cs);
        rope(m.q, T, kNHead, kHeadDim, kQW, p0, strata::kernels::rope_scaling(), cs);
    }
    if (st.kv_rot) strata::kernels::fwht256_inplace_cuda(m.q, T * kNHead, cs);
    if (qsa_fuse_nr()) {
        rms_rope_rows(m.q_idx, 512, 128, m.q_idx, 512, (const float*) wiqn->data, T, 4, 128, EPS, p0, strata::kernels::rope_scaling(), cs);
    } else {
        rms_rows(m.q_idx, (const float*) wiqn->data, T * 4, 128, 128, EPS, cs);
        rope(m.q_idx, T, 4, 128, 512, p0, strata::kernels::rope_scaling(), cs);
    }
    const strata::kernels::QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
    pt.mark(kPfQsaIdx, cs);
    try {
        static const bool per_token = std::getenv("STRATA_INDEXER_PER_TOKEN") != nullptr;
        if (!per_token) {
            strata::kernels::native_qsa_indexer_append_batch(m.idx_raw, T, p0, 0, (const float*) wikn->data,
                                                             EPS, ib, s, st.max_cells,
                                                             strata::kernels::rope_scaling(), cs);
        }
        for (int64_t t = 0; per_token && t < T; ++t) {
            const int32_t* step_t = m.steps_dev + t * strata::kernels::kStepCount;
            strata::kernels::native_qsa_indexer_append(m.idx_raw + t * 128, step_t + strata::kernels::kStepPos, 0,
                                                       (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                       strata::kernels::rope_scaling(), cs);
        }
    } catch (const std::exception& e) { err = std::string("prefill indexer: ") + e.what(); return false; }
    pt.mark(kPfQsaSel, cs);
    for (int64_t q0 = 0; q0 < T; q0 += m.sel_batch) {
        const int64_t nb = std::min(m.sel_batch, T - q0);
        const int32_t* steps0 = m.steps_dev + q0 * strata::kernels::kStepCount;
        const int64_t active = (int64_t) m.steps_host[(size_t) ((q0 + nb - 1) * strata::kernels::kStepCount +
                                                                strata::kernels::kStepNBid)] + 1;
        static const bool old_sel = std::getenv("STRATA_SELECT_OLD") != nullptr;
        if (old_sel || !strata::kernels::qsa_block_scores_tc(st.idx_pooled, st.idx_dead, m.q_idx + q0 * 512,
                                                             steps0, nb, m.max_blocks, s, m.sel_scores,
                                                             cs, active))
            strata::kernels::qsa_block_scores(st.idx_pooled, st.idx_dead, m.q_idx + q0 * 512, steps0, nb,
                                              m.max_blocks, s, m.sel_scores, cs, active);
        strata::kernels::qsa_block_topk(m.sel_scores, steps0, nb, m.max_blocks, m.cap, s,
                                        m.sel_ids + q0 * m.cap, cs, active);
    }
    const strata::kernels::QsaAttnPools pools = staged ? pools_of(m.stage, m.ident_table)
                                                       : core::qsa_attn_pools(st);
    pt.mark(kPfQsaAttn, cs);
    static const bool old_attn = std::getenv("STRATA_PROMPT_ATTN_OLD") != nullptr;
    const bool gated = !old_attn && !st.kv_rot && !st.kv_hybrid && qsa_fuse_gate() &&
                       strata::kernels::qsa_prompt_attn_batch_gated(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s,
                                                                    m.Qf, m.attn_h, ZV, T, cs);
    if (!gated && (old_attn || !strata::kernels::qsa_prompt_attn_batch(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s,
                                                                        m.attn, T, cs)))
        for (int64_t q0 = 0; q0 < T; q0 += m.attn_batch) {
            const int64_t nb = std::min(m.attn_batch, T - q0);
            strata::kernels::qsa_decode_attn_batch(m.q + q0 * kQW, pools, m.sel_ids + q0 * m.cap,
                                                   m.steps_dev + q0 * strata::kernels::kStepCount, m.cap,
                                                   s, m.attn_scratch, m.attn + q0 * kQW, nb, cs);
        }
    if (st.kv_rot || st.kv_hybrid) strata::kernels::fwht256_inplace_cuda(m.attn, T * kNHead, cs);
    pt.mark(kPfQsa, cs);
    if (!gated) gate_attn(m.attn, m.Qf, m.attn_h, T, cs);
    if (!native_proj(m.gemm, wo, m.attn_h, m.bo, T, v.name("attn_output.weight"), err)) return false;
    return true;
}

}  // namespace strata::prefill

// src/inkling2mini/model.cpp - M2e slice 5a: whole-model loading + walk plan.
#include "strata/inkling2/model.hpp"
#include "inkling2mini_env.hpp"
#include "strata/inkling2/moe.hpp"
namespace strata::inkling2 { struct ChunkScratch; void chunk_free(ChunkScratch* c); }

#include "ggml.h"

#include <cuda_runtime.h>

#include "strata/kernels/bf16_bits.hpp"

#include <cstring>
#include <numeric>

namespace strata::inkling2 {
namespace {
bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e != cudaSuccess) { err = std::string(what) + ": " + cudaGetErrorString(e); return false; }
    return true;
}
}  // namespace

Inkling2Model::~Inkling2Model() {
    for (auto& lw : layers_) {
        free_dense_attn(&lw.attn);
        free_post_attn(&lw.post);
        if (lw.has_ctrl) free_ctrl(&lw.ctrl);
        free_router(&lw.router);
    }
    for (uint16_t* t : rel_tables_) cudaFree(t);
    free_quant_w(&head_);
    cudaFree(msg_q_);
    cudaFree(out_q_);
    cudaFree(out_norm_);
    cudaFree(experts_dev_);
    for (auto& ex : experts_) cudaFree(ex.tails_dev);
}

bool Inkling2Model::load(const std::string& pack_dir, void* stream, std::string& err) {
    if (!pack_.load(pack_dir, err)) return false;
    const int n = pack_.geo().n_layers;
    layers_.resize(n);
    for (int l = 0; l < n; ++l) {
        LayerWeights& lw = layers_[(size_t)l];
        lw.layer = l;
        lw.full = (l % 6 == 5);
        if (!load_dense_attn(pack_, l, &lw.attn, stream, err)) return false;
        if (!load_post_attn(pack_, l, &lw.post, stream, err)) return false;
        lw.has_ctrl = pack_.geo().looped(l);
        if (lw.has_ctrl && !load_ctrl(pack_, l, &lw.ctrl, stream, err)) return false;
        if (!load_router(pack_, l, &lw.router, stream, err)) return false;
    }
    // the message-mix queries from the two inkling2_loop globals (stack formula above)
    {
        const int E = pack_.geo().n_embd;
        const int core = pack_.geo().loop_end - pack_.geo().loop_start;
        loop0_ = pack_.geo().loop_start;
        E_ = E;
        const TensorRef* tq = pack_.find("loop_res_query.weight");
        const TensorRef* tkv = pack_.find("loop_kv_res_query.weight");
        if (!tq || !tkv || tq->ne[0] != (uint64_t)E || tq->ne[1] != (uint64_t)(2 * core) ||
            tkv->ne[0] != (uint64_t)E || tkv->ne[1] != (uint64_t)(2 * core)) { err = "loop query globals shape"; return false; }
        std::vector<float> q2, kv;
        if (!pack_.dense_f32(*tq, q2, err) || !pack_.dense_f32(*tkv, kv, err)) return false;
        std::vector<float> mq((size_t)core * 4 * E);
        for (int i = 0; i < core; ++i)
            for (int e = 0; e < E; ++e) {
                mq[((size_t)i * 4 + 0) * E + e] = q2[(size_t)(2 * i) * E + e];
                mq[((size_t)i * 4 + 1) * E + e] = kv[(size_t)(2 * i) * E + e];
                mq[((size_t)i * 4 + 2) * E + e] = kv[(size_t)(2 * i + 1) * E + e];
                mq[((size_t)i * 4 + 3) * E + e] = q2[(size_t)(2 * i + 1) * E + e];
            }
        if (!ck(cudaMalloc(&msg_q_, mq.size() * 4), "msg queries", err)) return false;
        if (!ck(cudaMemcpy(msg_q_, mq.data(), mq.size() * 4, cudaMemcpyHostToDevice), "msg queries up", err)) return false;
    }
    // the rel-bias tables in the kernels' layout, the output mix's query and norm
    {
        rel_tables_.resize(n);
        for (int l = 0; l < n; ++l) {
            const std::vector<uint16_t> t = rel_table_fp16(pack_, l);
            if (t.empty()) { err = "rel table " + std::to_string(l); return false; }
            if (!ck(cudaMalloc(&rel_tables_[(size_t)l], t.size() * 2), "rel table", err)) return false;
            if (!ck(cudaMemcpy(rel_tables_[(size_t)l], t.data(), t.size() * 2, cudaMemcpyHostToDevice), "rel table up", err)) return false;
        }
        std::vector<float> q, nm;
        if (!pack_.dense_f32(*pack_.find("output_res_query.weight"), q, err) || !pack_.dense_f32(*pack_.find("output_norm.weight"), nm, err)) return false;
        if (!ck(cudaMalloc(&out_q_, q.size() * 4), "output query", err)) return false;
        if (!ck(cudaMalloc(&out_norm_, nm.size() * 4), "output norm", err)) return false;
        if (!ck(cudaMemcpy(out_q_, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "output query up", err)) return false;
        if (!ck(cudaMemcpy(out_norm_, nm.data(), nm.size() * 4, cudaMemcpyHostToDevice), "output norm up", err)) return false;
    }
    // the head: output.weight as the pack holds it (Q4_K blocks), for native_mmvq
    {
        const TensorRef* t = pack_.find("output.weight");
        const int E = pack_.geo().n_embd;
        if (!t || t->ne[0] != (uint64_t)E) { err = "head shape"; return false; }
        if (!load_quant_w(pack_, *t, E, (int)t->ne[1], &head_, nullptr, err)) return false;
    }
    // the experts resident: experts.bin rebuilt into padded slots, every layer's blob geometry checked
    // against its record before a kernel reads a blob.  A slot is a whole number of blocks of each of
    // the expert types (and 8 bytes): the grouped MMQ addresses experts by a stride of type-size
    // blocks, and the raw blob stride mixes the gate/up and down block sizes (66 and 9 here), so its
    // division would truncate and every expert past 0 would read shifted weights (the sibling
    // engine's slot rule, engine.cpp: the same lcm unit).
    {
        const int E = pack_.geo().n_embd, n_ff = pack_.geo().n_ff;
        const auto lcm = [](size_t a, size_t b) { size_t x = a / std::gcd(a, b); return x * b; };
        const auto& els = pack_.experts();
        std::vector<size_t> slot(n);
        size_t all = 0;
        for (int l = 0; l < n; ++l) {
            const size_t unit = std::lcm(std::lcm(ggml_type_size((ggml_type) els[(size_t) l].gu_type),
                                                  ggml_type_size((ggml_type) els[(size_t) l].d_type)), (size_t) 8);
            slot[(size_t) l] = (els[(size_t) l].blob_bytes + unit - 1) / unit * unit;
            all += (size_t) pack_.geo().n_expert * slot[(size_t) l];
        }
        std::vector<uint8_t> host(all, 0);
        size_t at = 0;
        std::vector<size_t> off(n);
        for (int l = 0; l < n; ++l) {
            off[(size_t) l] = at;
            const size_t blob = els[(size_t) l].blob_bytes, slot_b = slot[(size_t) l];
            for (int e = 0; e < pack_.geo().n_expert; ++e)
                std::memcpy(host.data() + at + (size_t) e * slot_b,
                            static_cast<const uint8_t*>(pack_.experts_data()) + els[(size_t) l].offset + (size_t) e * blob, blob);
            at += (size_t) pack_.geo().n_expert * slot_b;
        }
        if (!ck(cudaMalloc(&experts_dev_, all), "experts resident (VRAM cap?)", err)) return false;
        if (!ck(cudaMemcpy(experts_dev_, host.data(), all, cudaMemcpyHostToDevice), "experts upload", err)) return false;
        padded_expert_slots_.assign(slot.begin(), slot.end());
        padded_expert_off_.assign(off.begin(), off.end());
        experts_.resize(n);
        for (int l = 0; l < n; ++l) {
            const ExpertLayer& el = pack_.experts()[(size_t)l];
            ResidentExperts& ex = experts_[(size_t)l];
            ex.gu_type = el.gu_type; ex.d_type = el.d_type;
            ex.n_expert = pack_.geo().n_expert;
            if (!kernels::ink2_expert_layer(&ex.geo, experts_dev_ + padded_expert_off_[(size_t) l], padded_expert_slots_[(size_t) l],
                                            el.gu_type, el.d_type, E, n_ff, pack_.geo().n_expert, stream)) {
                err = "layer " + std::to_string(l) + ": expert geometry (gate/up type " + std::to_string(el.gu_type) +
                      ", down type " + std::to_string(el.d_type) + ", blob " + std::to_string(el.blob_bytes) + " B) is not one the expert kernels take";
                return false;
            }
            ex.tails_dev = nullptr;
            if (!ck(cudaMalloc(&ex.tails_dev, (size_t)pack_.geo().n_expert * 16), "expert tails", err)) return false;
            for (int e = 0; e < pack_.geo().n_expert; ++e) {   // the per-expert scale tails, compacted
                const uint8_t* src = ex.geo.blobs + (size_t)e * ex.geo.blob_bytes + ex.geo.tail_off;
                if (!ck(cudaMemcpyAsync(ex.tails_dev + (size_t)e * 4, src, 16, cudaMemcpyDeviceToDevice, (cudaStream_t)stream), "tail copy", err)) return false;
            }
            if (!ck(cudaStreamSynchronize((cudaStream_t)stream), "tails sync", err)) return false;
        }
    }
    return true;
}

void ForwardState::reset(void* stream) {
    // the bisect switch: STRATA_RESET_SKIP=pages,rings,amrings,banks,msgs,xq8,graphs skips stages
    static const std::string skip = [] { const char* v = INKLING2MINI_GETENV("STRATA_INKLING2MINI_RESET_SKIP", "STRATA_RESET_SKIP"); return v ? std::string(v) : std::string(); }();
    const auto sk = [](const char* what) { return skip.find(what) != std::string::npos; };
    if (!sk("pages")) sess.reset(stream);
    if (!sk("amrings")) {
        if (a_rings) cudaMemsetAsync(a_rings, 0, (size_t)48 * 3 * n_embd * 4, (cudaStream_t)stream);
        if (m_rings) cudaMemsetAsync(m_rings, 0, (size_t)48 * 3 * n_embd * 4, (cudaStream_t)stream);
    }
    if (!sk("msgs")) chain_reset(chain, stream);
    if (!sk("banks") || !sk("xq8")) chunk_reset(chunk, n_embd, stream, sk("banks"), sk("xq8"));
    pos = 0;
    // the captured decode graphs bake the KV page range of the context they were captured in
    // (host loop bounds): replaying one across a reset makes the attention read a stale page
    // window - drop them and let the next decode re-capture at this request's context
    if (graphs) {
        for (cudaGraphExec_t g : *graphs) if (g) cudaGraphExecDestroy(g);
        std::fill(graphs->begin(), graphs->end(), nullptr);
    }
}

ForwardState::~ForwardState() {
    if (graphs) {
        for (cudaGraphExec_t g : *graphs) if (g) cudaGraphExecDestroy(g);
        delete graphs;
    }
    for (int i = 0; i < 8; ++i) cudaFree(buf[i]);
    cudaFree(a_rings);
    cudaFree(m_rings);
    chain_free(chain);
    chunk_free(chunk);
    moe_scratch_free(moe);
    verify_free(verify);
    dense_plan_free(plan);
}

bool ForwardState::init(const SessionConfig& cfg, const Geometry& g, std::string& err) {
    if (!sess.init(cfg, err)) return false;
    const int E = g.n_embd;
    n_embd = E;
    for (int i = 0; i < 8; ++i)
        if (!ck(cudaMalloc(&buf[i], (size_t)E * 4), "row buffer", err)) return false;
    if (!ck(cudaMalloc(&a_rings, (size_t)48 * 3 * E * 4), "a rings", err)) return false;
    if (!ck(cudaMalloc(&m_rings, (size_t)48 * 3 * E * 4), "m rings", err)) return false;
    cudaMemset(a_rings, 0, (size_t)48 * 3 * E * 4);
    cudaMemset(m_rings, 0, (size_t)48 * 3 * E * 4);
    if (!(plan = dense_plan_create(nullptr, err))) return false;
    if (!(moe = moe_scratch_create(E, g.n_used, err))) return false;
    if (!chain_alloc(chain, E, g.n_vocab, err)) return false;
    pos = 0;
    init_ok = true;
    return true;
}

std::vector<VisitStep> walk_plan(const Geometry& g) {
    // basalt walk.cpp: prelude 0..5, loop 6..17 x3 passes, coda 18..23; blocks accumulate at
    // boundaries l%6==0 (the layer's INPUT joins); a pass restarts from the prelude's blocks;
    // the visit before layer 6 writes Pre (pass 0) or BankOut (passes 1,2); before layer 12
    // the mid buffer I12a/I12b of that pass; before layer 18 the I18 buffer; loop passes >0
    // mix messages from {mid(pass-1), BankOut}.
    std::vector<VisitStep> plan((size_t)g.n_visits());
    int blocks[8] = {}, n_blocks = 0;
    int pre_blocks[8] = {}, n_pre = 0;
    int hid = ForwardState::X0;
    auto mid = [](int p) { return p % 2 ? ForwardState::I12B : ForwardState::I12A; };
    for (size_t i = 0; i < plan.size(); ++i) {
        const Visit& v = g.visits[i];
        const int l = v.layer;
        if (l == g.loop_start) {
            if (v.pass_ == 0) { memcpy(pre_blocks, blocks, sizeof(blocks)); n_pre = n_blocks; }
            else { memcpy(blocks, pre_blocks, sizeof(blocks)); n_blocks = n_pre; }
        }
        VisitStep s;
        s.visit = (int)i;
        s.layer = l;
        s.pass_ = v.pass_;
        s.slot = v.slot;
        s.hid_buf = hid;
        memcpy(s.blocks, blocks, sizeof(blocks));
        s.n_blocks = n_blocks;
        if (v.pass_ > 0) {
            s.msgs = true;
            s.bank[0] = mid(v.pass_ - 1);
            s.bank[1] = ForwardState::BANK;
        }
        const Visit* nx = i + 1 < g.visits.size() ? &g.visits[i + 1] : nullptr;
        if (nx && nx->layer == g.loop_start) s.out_buf = nx->pass_ == 0 ? ForwardState::PRE : ForwardState::BANK;
        else if (nx && nx->layer == g.loop_start + 6) s.out_buf = mid(nx->pass_);
        else if (nx && nx->layer == g.loop_end) s.out_buf = ForwardState::I18;
        else s.out_buf = hid == ForwardState::H0 ? ForwardState::H1 : ForwardState::H0;
        plan[i] = s;
        if (l % 6 == 0) { blocks[n_blocks++] = hid; }
        // every pass restarts from the prelude output: the visit before layer 6 reads Pre, whatever
        // the pass (basalt's rule, from the Unsloth runtime that runs the UD files). The mainline
        // inkling2_loop graph differs (cur flows on through the passes); tried in efcb38bc - the
        // parity gate fails hard (200001 at -9.2 instead of -0.1), so the UD weights want this rule.
        hid = (nx && nx->layer == g.loop_start) ? ForwardState::PRE : s.out_buf;
    }
    return plan;
}

}  // namespace strata::inkling2

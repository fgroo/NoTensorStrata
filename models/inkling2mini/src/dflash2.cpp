// src/inkling2mini/dflash2.cpp - the DFlash2 drafter: mini-pack loading, the tap consumer (the
// encoder's fused features into the drafter's own K/V ring), the noise-block decode and the
// selector's CPU walk. The mechanism per SPEC.md; the reference is llama.cpp's dflash.cpp
// (0280b55a) + common/speculative.cpp's greedy lattice walk.

#include "strata/inkling2/dflash2.hpp"
#include "inkling2mini_env.hpp"
#include "../../../primitives/draft/dflash2/dflash2.hpp"

#include "strata/inkling2/dflash2_kernels.hpp"
#include "strata/inkling2/minijson.hpp"
#include "strata/inkling2/model.hpp"
#include "strata/inkling2/forward.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "strata/inkling2/filemap.hpp"

namespace strata::inkling2 {

namespace {

bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e != cudaSuccess) { err = std::string(what) + ": " + cudaGetErrorString(e); return false; }
    return true;
}

// the CPU walk's bf16 loads (the codebooks stay in the mmap): the same bit shift the kernels do
float bf16_host(uint16_t h) {
    return strata::primitives::dflash2::bf16_to_f32(h);
}

// STRATA_INKLING_DFLASH_DUMP=<dir>: raw stage artifacts for the host fidelity harness
void dump_buf(const char* what, const float* d, int n, cudaStream_t s) {
    static const char* dir = INKLING2MINI_GETENV("STRATA_INKLING2MINI_DFLASH_DUMP", "STRATA_INKLING_DFLASH_DUMP");
    if (!dir) return;
    static int seq = 0;
    char path[512];
    std::snprintf(path, sizeof(path), "%s/%03d-%s.f32", dir, seq++, what);
    static std::vector<float> h;
    h.resize(n);
    cudaMemcpyAsync(h.data(), d, (size_t) n * 4, cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);
    if (FILE* f = fopen(path, "wb")) { fwrite(h.data(), 4, n, f); fclose(f); }
}

// STRATA_INKLING_DFLASH_DEBUG=1: the buffer's top-5 values with their indices
void dbg_top(const char* what, const float* d, int n, cudaStream_t s) {
    static const bool on = INKLING2MINI_GETENV("STRATA_INKLING2MINI_DFLASH_DEBUG", "STRATA_INKLING_DFLASH_DEBUG") != nullptr;
    if (!on) return;
    static std::vector<float> h;
    h.resize(n);
    cudaMemcpyAsync(h.data(), d, (size_t) n * 4, cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);
    int top[5] = {0, 0, 0, 0, 0};
    for (int i = 1; i < n; ++i)
        for (int j = 0; j < 5; ++j)
            if (h[i] > h[top[j]]) {
                for (int k2 = 4; k2 > j; --k2) top[k2] = top[k2 - 1];
                top[j] = i;
                break;
            }
    std::fprintf(stderr, "  [df5] %-12s", what);
    for (int j = 0; j < 5; ++j) std::fprintf(stderr, " %d:%.3f", top[j], h[top[j]]);
    std::fprintf(stderr, "\n");
}

// STRATA_INKLING_DFLASH_DEBUG=1: per-stage checksums (nan count, rms) of the named buffer
void dbg_buf(const char* what, const float* d, int n, cudaStream_t s) {
    static const bool on = INKLING2MINI_GETENV("STRATA_INKLING2MINI_DFLASH_DEBUG", "STRATA_INKLING_DFLASH_DEBUG") != nullptr;
    if (!on) return;
    static std::vector<float> h;
    h.resize(n);
    cudaMemcpyAsync(h.data(), d, (size_t) n * 4, cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);
    double sum = 0, sq = 0, am = 0;
    int nan = 0;
    for (int i = 0; i < n; ++i) {
        if (std::isnan(h[i])) ++nan;
        else { sum += h[i]; sq += (double) h[i] * h[i]; am = std::max(am, (double) std::fabs(h[i])); }
    }
    std::fprintf(stderr, "  [df2] %-14s n=%d nan=%d sum=%.4f rms=%.4f absmax=%.2f first=%.5f %.5f\n",
                 what, n, nan, sum, std::sqrt(sq / std::max(1, n)), am, h[0], n > 1 ? h[1] : 0.f);
}

}  // namespace


DFlash2Drafter::~DFlash2Drafter() {
#ifdef _WIN32
    if (map_) unmap_file_readonly(map_, w32_section_);
#else
    if (map_) munmap(map_, blob_bytes_);
#endif
    for (auto* p : w_) cudaFree(p);
    for (auto* p : conv_base_) cudaFree(p);
    for (auto* p : norm_) cudaFree(p);
    cudaFree(fc_); cudaFree(hidden_norm_); cudaFree(out_norm_);
    cudaFree(sel_hidden_); cudaFree(freq_);
    cudaFree(kv_);
    cudaFree(feats_); cudaFree(feat_pos_); cudaFree(enc_g_); cudaFree(enc_kv_);
    cudaFree(x_); cudaFree(n1_); cudaFree(dyn_); cudaFree(q_); cudaFree(bk_); cudaFree(bv_);
    cudaFree(attn_); cudaFree(ffn_h_); cudaFree(up_); cudaFree(proj_);
    cudaFree(logits_); cudaFree(cand_); cudaFree(unary_); cudaFree(gate_);
    cudaFree(topk_part_); cudaFree(topk_part_id_);
    cudaFree(embd_rows_); cudaFree(scores_); cudaFree(ml_);
    cudaFree(pos_blk_); cudaFree(q8_scratch_);
    cudaFreeHost(embd_pin_);
    cudaFreeHost(pos_pin_);
    cudaFreeHost(gate_pin_);
    cudaFreeHost(unary_pin_);
    cudaFreeHost(cand_pin_);
    cudaFree(q8_lin_);
    if (draft_graph_) cudaGraphExecDestroy((cudaGraphExec_t) draft_graph_);
}

bool DFlash2Drafter::load(const std::string& dir, std::string& err) {
    const std::string mp = dir + "/manifest.json";
#ifdef _WIN32
    std::string text;
    if (!read_whole_file(mp, text, err)) { err = "dflash2: cannot read " + mp; return false; }
#else
    int fd = open(mp.c_str(), O_RDONLY);
    if (fd < 0) { err = "dflash2: cannot open " + mp; return false; }
    std::string text;
    struct stat st{};
    if (fstat(fd, &st) == 0 && st.st_size > 0) text.resize((size_t) st.st_size);
    if (text.empty() || read(fd, text.data(), text.size()) != (ssize_t) text.size()) {
        close(fd);
        err = "dflash2: cannot read " + mp;
        return false;
    }
    close(fd);
#endif
    JParser jp{text.data(), text.data() + text.size()};
    JVal root;
    if (!jp.val(root) || root.kind != JVal::Obj) { err = "dflash2: bad manifest.json: " + jp.err; return false; }
    const JVal* geo = root.get("geometry");
    const JVal* blob = root.get("blob");
    const JVal* ts = root.get("tensors");
    if (!geo || !blob || !ts || ts->kind != JVal::Arr) { err = "dflash2: manifest lacks geometry/blob/tensors"; return false; }

    auto inum = [&](const char* key, int dflt) {
        const JVal* v = geo->get(key);
        return v && v->kind == JVal::Num ? (int) v->num : dflt;
    };
    geo_.n_layers = inum("n_layers", 0);
    geo_.width = inum("width", 0);
    geo_.n_heads = inum("n_heads", 0);
    geo_.n_kv_heads = inum("n_kv_heads", 0);
    geo_.head_dim = inum("head_dim", 0);
    geo_.n_ff = inum("n_ff", 0);
    geo_.window = inum("window", 0);
    geo_.block_size = inum("block_size", 0);
    geo_.top_k = inum("top_k", 0);
    geo_.rank = inum("rank", 0);
    geo_.conv_kernel = inum("conv_kernel", 0);
    geo_.conv_group = inum("conv_group", 0);
    geo_.softcap = inum("softcap", 0);
    geo_.softcap_after_correction = jbool(geo->get("softcap_after_correction"), false);
    geo_.rope_theta = inum("rope_theta", 0);
    if (const JVal* v = geo->get("rms_eps"); v && v->kind == JVal::Num) geo_.rms_eps = (float) v->num;
    geo_.mask_id = inum("mask_id", -1);
    geo_.n_vocab = inum("n_vocab", 0);
    geo_.n_vocab_padded = inum("n_vocab_padded", 0);
    geo_.is_causal = jbool(geo->get("is_causal"), true);
    if (const JVal* taps = geo->get("taps"); taps && taps->kind == JVal::Arr)
        for (const JVal& t : taps->arr) geo_.taps.push_back((int) t.num);

    if (geo_.n_layers != 5 || geo_.width != 2304 || geo_.n_heads != 32 || geo_.n_kv_heads != 8 ||
        geo_.head_dim != 128 || geo_.n_ff != 6912 || geo_.window != 2048 || geo_.block_size != 8 ||
        geo_.top_k != 16 || geo_.rank != 256 || geo_.conv_kernel != 2 || geo_.conv_group != 16 ||
        geo_.mask_id != 200056 || geo_.n_vocab != 200058 || geo_.n_vocab_padded != 201024 ||
        geo_.taps != std::vector<int>{5, 23, 41, 48}) {
        err = "dflash2: the pack's geometry drifted from the verified census (Inkling-2-Mini-DFlash2)";
        return false;
    }
    if (geo_.head_dim != 128) { err = "dflash2: the kernels assume head_dim 128"; return false; }
    if (geo_.is_causal) { err = "dflash2: the pack says causal attention"; return false; }

    const JVal* bfile = blob->get("file");
    const JVal* bbytes = blob->get("bytes");
    if (!bfile || bfile->kind != JVal::Str || !bbytes || bbytes->kind != JVal::Num) {
        err = "dflash2: blob entry malformed";
        return false;
    }
    blob_bytes_ = (uint64_t) bbytes->num;
    const std::string bp = dir + "/" + bfile->str;
#ifdef _WIN32
    void* m = map_file_readonly(bp, blob_bytes_, nullptr, err, &w32_section_);
    if (!m) { err = "dflash2: " + err; return false; }
#else
    fd = open(bp.c_str(), O_RDONLY);
    if (fd < 0) { err = "dflash2: cannot open " + bp; return false; }
    struct stat bs{};
    if (fstat(fd, &bs) != 0 || (uint64_t) bs.st_size != blob_bytes_) {
        close(fd);
        err = "dflash2: " + bp + " is not the manifest's blob size";
        return false;
    }
    void* m = mmap(nullptr, blob_bytes_, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m == MAP_FAILED) { err = "dflash2: mmap failed for " + bp; return false; }
#endif
    map_ = m;
    blob_ = (const uint8_t*) m;

    // tensor table
    for (const JVal& t : ts->arr) {
        const JVal* name = t.get("name");
        const JVal* dims = t.get("dims");
        const JVal* off = t.get("offset");
        const JVal* bytes = t.get("bytes");
        if (!name || !dims || !off || !bytes || name->kind != JVal::Str) { err = "dflash2: tensor entry malformed"; return false; }
        rows_.push_back({name->str, (uint64_t) off->num, (uint64_t) bytes->num, {}, 0});
        if (const JVal* qt = t.get("type"); qt && qt->kind == JVal::Str && qt->str == "Q4_K") rows_.back().quant_type = 12;
        if (dims->kind == JVal::Arr)
            for (const JVal& d : dims->arr) rows_.back().dims.push_back((int) d.num);
    }
    if (rows_.size() != 81) { err = "dflash2: expected 81 tensors, found " + std::to_string(rows_.size()); return false; }
    auto find = [&](const std::string& n) -> const Row* {
        for (const auto& r : rows_) if (r.name == n) return &r;
        return nullptr;
    };
    const int E = geo_.width, KV = geo_.n_kv_heads * geo_.head_dim, HD = geo_.n_heads * geo_.head_dim;
    const int FF = geo_.n_ff, G = E / geo_.conv_group, PROJ = 2 * geo_.conv_kernel * G;
    // shape census (torch [out, in] row-major; base_kernel [side, tap, E])
    bool ok = true;
    auto check = [&](const char* n, std::initializer_list<int> want) {
        const Row* r = find(n);
        // torch shapes verbatim: [out, in] matrices, [n] vectors, [side, tap, E] conv bases
        const bool pass = r && r->dims.size() == want.size() &&
                          std::equal(r->dims.begin(), r->dims.end(), want.begin());
        if (!pass) { err = std::string("dflash2: ") + n + " shape drifted"; ok = false; return false; }
        return true;
    };
    ok = check("fc.weight", {E, 4 * E}) && check("hidden_norm.weight", {E}) && check("norm.weight", {E}) &&
         check("candidate_selector.predecessor_codebook", {geo_.n_vocab, geo_.rank}) &&
         check("candidate_selector.successor_codebook", {geo_.n_vocab, geo_.rank}) &&
         check("candidate_selector.hidden_projection.weight", {geo_.rank, E});
    for (int l = 0; ok && l < geo_.n_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        ok = check((p + "self_attn.q_proj.weight").c_str(), {HD, E}) &&
             check((p + "self_attn.k_proj.weight").c_str(), {KV, E}) &&
             check((p + "self_attn.v_proj.weight").c_str(), {KV, E}) &&
             check((p + "self_attn.o_proj.weight").c_str(), {E, HD}) &&
             check((p + "self_attn.q_norm.weight").c_str(), {geo_.head_dim}) &&
             check((p + "self_attn.k_norm.weight").c_str(), {geo_.head_dim}) &&
             check((p + "input_layernorm.weight").c_str(), {E}) &&
             check((p + "post_attention_layernorm.weight").c_str(), {E}) &&
             check((p + "mlp.gate_proj.weight").c_str(), {FF, E}) &&
             check((p + "mlp.up_proj.weight").c_str(), {FF, E}) &&
             check((p + "mlp.down_proj.weight").c_str(), {E, FF}) &&
             check((p + "attention_conv.kernel_projection.weight").c_str(), {PROJ, E}) &&
             check((p + "mlp_conv.kernel_projection.weight").c_str(), {PROJ, E}) &&
             check((p + "attention_conv.base_kernel").c_str(), {geo_.conv_kernel, 2, E}) &&
             check((p + "mlp_conv.base_kernel").c_str(), {geo_.conv_kernel, 2, E});
    }
    if (!ok) return false;

    // upload: bf16 bytes verbatim
    auto put = [&](const Row* r, void** dst, const char* what) -> bool {
        if (!r) { err = std::string("dflash2: ") + what + " missing at upload"; return false; }
        if (!ck(cudaMalloc(dst, r->bytes), (std::string("alloc ") + what).c_str(), err)) return false;
        if (!ck(cudaMemcpy(*dst, blob_ + r->offset, r->bytes, cudaMemcpyHostToDevice),
                (std::string("upload ") + what).c_str(), err)) return false;
        bytes_ += r->bytes;
        return true;
    };
    w_.resize((size_t) geo_.n_layers * 9, nullptr);
    w_type_.assign((size_t) geo_.n_layers * 9, 0);
    conv_base_.resize((size_t) geo_.n_layers * 2, nullptr);
    norm_.resize((size_t) geo_.n_layers * 4, nullptr);
    for (int l = 0; l < geo_.n_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        struct S { std::string n; void** d; };
        const S ws[] = {
            {(p + "self_attn.q_proj.weight").c_str(), (void**) &w_[(size_t) l * 9 + 0]},
            {(p + "self_attn.k_proj.weight").c_str(), (void**) &w_[(size_t) l * 9 + 1]},
            {(p + "self_attn.v_proj.weight").c_str(), (void**) &w_[(size_t) l * 9 + 2]},
            {(p + "self_attn.o_proj.weight").c_str(), (void**) &w_[(size_t) l * 9 + 3]},
            {(p + "mlp.gate_proj.weight").c_str(),    (void**) &w_[(size_t) l * 9 + 4]},
            {(p + "mlp.up_proj.weight").c_str(),      (void**) &w_[(size_t) l * 9 + 5]},
            {(p + "mlp.down_proj.weight").c_str(),    (void**) &w_[(size_t) l * 9 + 6]},
            {(p + "attention_conv.kernel_projection.weight").c_str(), (void**) &w_[(size_t) l * 9 + 7]},
            {(p + "mlp_conv.kernel_projection.weight").c_str(),       (void**) &w_[(size_t) l * 9 + 8]},
            {(p + "attention_conv.base_kernel").c_str(), (void**) &conv_base_[(size_t) l * 2 + 0]},
            {(p + "mlp_conv.base_kernel").c_str(),       (void**) &conv_base_[(size_t) l * 2 + 1]},
            {(p + "input_layernorm.weight").c_str(),        (void**) &norm_[(size_t) l * 4 + 0]},
            {(p + "self_attn.k_norm.weight").c_str(),       (void**) &norm_[(size_t) l * 4 + 1]},
            {(p + "self_attn.q_norm.weight").c_str(),       (void**) &norm_[(size_t) l * 4 + 2]},
            {(p + "post_attention_layernorm.weight").c_str(), (void**) &norm_[(size_t) l * 4 + 3]},
        };
        for (const S& s : ws) {
            const Row* r = find(s.n);
            if (!put(r, s.d, s.n.c_str())) return false;
            w_type_[(size_t) l * 9 + (s.d == (void**) &w_[(size_t) l * 9 + 0] ? 0 :
                     s.d == (void**) &w_[(size_t) l * 9 + 1] ? 1 : s.d == (void**) &w_[(size_t) l * 9 + 2] ? 2 :
                     s.d == (void**) &w_[(size_t) l * 9 + 3] ? 3 : s.d == (void**) &w_[(size_t) l * 9 + 4] ? 4 :
                     s.d == (void**) &w_[(size_t) l * 9 + 5] ? 5 : s.d == (void**) &w_[(size_t) l * 9 + 6] ? 6 :
                     s.d == (void**) &w_[(size_t) l * 9 + 7] ? 7 : 8)] = r ? r->quant_type : 0;
        }
    }
    fc_type_ = find("fc.weight") ? find("fc.weight")->quant_type : 0;
    if (!put(find("fc.weight"), (void**) &fc_, "fc") || !put(find("hidden_norm.weight"), (void**) &hidden_norm_, "hidden_norm") ||
        !put(find("norm.weight"), (void**) &out_norm_, "norm") ||
        !put(find("candidate_selector.hidden_projection.weight"), (void**) &sel_hidden_, "sel_hidden")) return false;
    // the selector's codebooks stay in the mmap (host pages, 0 B VRAM): the CPU walk needs only
    // the 16 dot products along the walked path per slot (7 x 16 x 256 FMAs, ~15 us on the 5800X3D)
    {
        const Row* rp = find("candidate_selector.predecessor_codebook");
        const Row* rn = find("candidate_selector.successor_codebook");
        if (!rp || !rn || (rp->offset & 1) || (rn->offset & 1)) { err = "dflash2: the selector codebooks are missing or misaligned"; return false; }
        sel_prev_host_ = (const uint16_t*) (blob_ + rp->offset);
        sel_next_host_ = (const uint16_t*) (blob_ + rn->offset);
    }
    std::fprintf(stderr, "dflash2: pack ready (%.0f MiB device, %d layers, top_k %d, taps [%d %d %d %d])\n",
                 bytes_ / 1048576.0, geo_.n_layers, geo_.top_k,
                 geo_.taps[0], geo_.taps[1], geo_.taps[2], geo_.taps[3]);
    return true;
}

bool DFlash2Drafter::attach(const Inkling2Model* target, int max_ctx, std::string& err) {
    if (!loaded()) { err = "dflash2: attach before load"; return false; }
    if (attached()) { err = "dflash2: already attached"; return false; }
    target_ = target;
    const int E = geo_.width, KV = geo_.n_kv_heads * geo_.head_dim;
    const int B = geo_.block_size, HD = geo_.n_heads * geo_.head_dim;
    const int G = E / geo_.conv_group, PROJ = 2 * geo_.conv_kernel * G;
    if (target->pack().geo().n_vocab != geo_.n_vocab ||
        target->pack().geo().n_embd != E) {
        err = "dflash2: the target's vocab/width disagree with the drafter pack";
        return false;
    }
    tok_norm_dev_ = target->layer(0).post.embd_norm;
    head_ = target->head().data;
    head_type_ = target->head().type;
    if (!head_ || head_type_ == 0 || !kernels::native_mmvq_supported(head_type_)) {
        err = "dflash2: the target head has no native_mmvq path";
        return false;
    }

    // the ring: the SWA window plus the block's own rows, position-keyed
    cap_ = geo_.window + 4 * B;
    const size_t kv_elems = (size_t) geo_.n_layers * 2 * cap_ * KV;
    if (!ck(cudaMalloc(&kv_, kv_elems * 4), "dflash2 kv ring", err)) return false;
    if (!ck(cudaMemset(kv_, 0, kv_elems * 4), "dflash2 kv zero", err)) return false;

    // the staging holds one full chunk (the walk chunks at 1024, the SWA page ring tops at 2048)
    feats_cap_ = 2560;
    struct A { void** p; size_t bytes; const char* what; };
    const A allocs[] = {
        {(void**) &feats_, (size_t) feats_cap_ * (size_t) geo_.n_inp() * 4, "feats"},
        {(void**) &feat_pos_, (size_t) feats_cap_ * 4, "feat_pos"},
        {(void**) &enc_g_, (size_t) feats_cap_ * E * 4, "enc_g"},
        {(void**) &enc_kv_, (size_t) feats_cap_ * KV * 4, "enc_kv"},
        {(void**) &x_, (size_t) B * E * 4, "x"},
        {(void**) &n1_, (size_t) B * E * 4, "n1"},
        {(void**) &dyn_, (size_t) B * 2 * PROJ * 4, "dyn"},
        {(void**) &q_, (size_t) B * HD * 4, "q"},
        {(void**) &bk_, (size_t) B * KV * 4, "bk"},
        {(void**) &bv_, (size_t) B * KV * 4, "bv"},
        {(void**) &attn_, (size_t) B * HD * 4, "attn"},
        {(void**) &ffn_h_, (size_t) B * geo_.n_ff * 4, "ffn_h"},
        {(void**) &up_, (size_t) B * geo_.n_ff * 4, "up"},
        {(void**) &proj_, (size_t) B * E * 4, "proj"},
        {(void**) &logits_, (size_t) B * geo_.n_vocab_padded * 4, "logits"},
        {(void**) &cand_, (size_t) B * geo_.top_k * 4, "cand"},
        {(void**) &unary_, (size_t) B * geo_.top_k * 4, "unary"},
        {(void**) &gate_, (size_t) B * geo_.rank * 4, "gate"},
        {(void**) &topk_part_, (size_t) B * 98 * geo_.top_k * 4, "topk part vals"},
        {(void**) &topk_part_id_, (size_t) B * 98 * geo_.top_k * 4, "topk part ids"},
        {(void**) &embd_rows_, (size_t) B * E * 4, "embd_rows"},
        {(void**) &scores_, (size_t) B * geo_.n_heads * cap_ * 4, "attn scores"},
        {(void**) &ml_, 2 * (size_t) B * geo_.n_heads * 4, "attn ml"},
        {(void**) &pos_blk_, (size_t) B * 4, "pos_blk"},
    };
    for (const A& a : allocs)
        if (!ck(cudaMalloc(a.p, a.bytes), (std::string("dflash2 ") + a.what).c_str(), err)) return false;
    if (!ck(cudaMalloc(&q8_scratch_, forward_q8_bytes(E, B)), "dflash2 q8", err)) return false;
    if (!ck(cudaHostAlloc(&embd_pin_, (size_t) B * E * 4, cudaHostAllocDefault), "dflash2 embd pin", err)) return false;
    if (!ck(cudaHostAlloc(&pos_pin_, ((size_t) feats_cap_ + B) * 4, cudaHostAllocDefault), "dflash2 pos pin", err)) return false;
    if (!ck(cudaHostAlloc(&gate_pin_, (size_t) B * geo_.rank * 4, cudaHostAllocDefault), "dflash2 gate pin", err)) return false;
    if (!ck(cudaHostAlloc(&unary_pin_, (size_t) B * geo_.top_k * 4, cudaHostAllocDefault), "dflash2 unary pin", err)) return false;
    if (!ck(cudaHostAlloc(&cand_pin_, (size_t) B * geo_.top_k * 4, cudaHostAllocDefault), "dflash2 cand pin", err)) return false;
    if (!ck(cudaMalloc(&q8_lin_, forward_q8_bytes(4 * E, B)), "dflash2 q8 lin", err)) return false;
    draftev_mode_ = INKLING2MINI_GETENV("STRATA_INKLING2MINI_DRAFT_EV", "STRATA_DRAFT_EV") ? (INKLING2MINI_GETENV("STRATA_INKLING2MINI_DRAFT_EV_NOREAD", "STRATA_DRAFT_EV_NOREAD") ? 1 : 2) : 0;
    for (int l = 0; l < 5; ++l) for (int k = 0; k < 7; ++k) { cudaEventCreate(&dev_ev[l][0][k]); cudaEventCreate(&dev_ev[l][1][k]); }
    harvest_dir = INKLING2MINI_GETENV("STRATA_INKLING2MINI_DFLASH_HARVEST", "STRATA_DFLASH_HARVEST");
    cand_host_.assign((size_t) B * geo_.top_k, 0);
    pos_host_.assign((size_t) feats_cap_, 0);

    // the rope frequency table: powf in double on the host (the kernel-side __powf drifted the
    // angles by up to ~4e-3 rad at these positions - enough to flip the lattice's near ties)
    {
        std::vector<float> freq(geo_.head_dim / 2);
        for (int d = 0; d < geo_.head_dim / 2; ++d)
            freq[(size_t) d] = (float) std::pow((double) geo_.rope_theta, -2.0 * d / (double) geo_.head_dim);
        if (!ck(cudaMalloc(&freq_, freq.size() * 4), "dflash2 freq table", err)) return false;
        if (!ck(cudaMemcpy(freq_, freq.data(), freq.size() * 4, cudaMemcpyHostToDevice), "dflash2 freq up", err)) return false;
        bytes_ += freq.size() * 4;
    }
    hooks_.ctx = this;
    hooks_.begin = &DFlash2Drafter::begin_thunk;
    hooks_.tap = &DFlash2Drafter::tap_thunk;
    attached_ = true;
    (void) max_ctx;
    return true;
}

void DFlash2Drafter::begin_thunk(void* ctx, int n_tokens, int pos0, void* stream) {
    auto* d = (DFlash2Drafter*) ctx;
    // pending rows reach the ring before this forward's taps could overflow the staging; rows
    // otherwise carry across forwards (positions are keyed, one big flush beats T small ones)
    if (d->slot_count_[0] > 0 && d->slot_count_[0] + n_tokens > d->feats_cap_) {
        if (!d->flush(stream)) std::fprintf(stderr, "dflash2: flush failed: %s\n", d->err_.c_str());
    }
    d->feed_stream_ = stream;
    (void) pos0;
}

void DFlash2Drafter::tap_thunk(void* ctx, int visit, const float* row_dev, int pos, void* stream) {
    static const bool notap = INKLING2MINI_GETENV("STRATA_INKLING2MINI_DFLASH_NOTAP", "STRATA_INKLING_DFLASH_NOTAP") != nullptr;
    if (notap) return;
    auto* d = (DFlash2Drafter*) ctx;
    int slot = -1;
    for (size_t k = 0; k < d->geo_.taps.size(); ++k)
        if (d->geo_.taps[k] == visit) { slot = (int) k; break; }
    if (slot < 0) return;
    if (d->slot_count_[slot] >= d->feats_cap_) {
        // a slot overflowing before its peers means one forward exceeded feats_cap_ - the
        // partial groups are dropped whole (alignment) and loudly (never at T <= 2048)
        if (!d->flush(stream)) std::fprintf(stderr, "dflash2: flush failed: %s\n", d->err_.c_str());
        for (int k = 0; k < 4; ++k) d->slot_count_[k] = 0;
        std::fprintf(stderr, "dflash2: tap staging overflow (cap %d) - the forward's rows dropped\n", d->feats_cap_);
        return;
    }
    float* dst = d->feats_ + (size_t) d->slot_count_[slot] * d->geo_.n_inp() + (size_t) slot * d->geo_.width;
    cudaMemcpyAsync(dst, row_dev, (size_t) d->geo_.width * 4, cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
    if (slot == 0) d->pos_host_[(size_t) d->slot_count_[0]] = pos;
    ++d->slot_count_[slot];
}



static void harvest_rows(const char* dir, const char* name, const float* dev, int rows, int width, cudaStream_t s) {
    static std::vector<float> h;
    h.resize((size_t) rows * width);
    cudaMemcpyAsync(h.data(), dev, h.size() * 4, cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);
    char path[512];
    std::snprintf(path, sizeof(path), "%s/%s.f32", dir, name);
    FILE* f = fopen(path, "ab");
    if (f) { fwrite(h.data(), 4, h.size(), f); fclose(f); }
}

bool DFlash2Drafter::flush(void* stream) {
    int n = slot_count_[0];
    for (int k = 1; k < 4; ++k) n = std::min(n, slot_count_[k]);
    if (n == 0) return true;
    cudaStream_t s = stream ? (cudaStream_t) stream : explicit_stream(nullptr);
    const int E = geo_.width, KV = geo_.n_kv_heads * geo_.head_dim, HD = geo_.n_heads * geo_.head_dim;
    std::memcpy(pos_pin_, pos_host_.data(), (size_t) n * 4);
    if (!ck(cudaMemcpyAsync(feat_pos_, pos_pin_, (size_t) n * 4, cudaMemcpyHostToDevice, s), "dflash2 feat pos", err_) ||
        !ck(cudaGetLastError(), "dflash2 feats", err_)) return false;
    // encoder: fc -> RMS(hidden_norm) -> per-layer K (k_norm RMS + rope) / V into the ring
    if (harvest_dir && !forward_capturing()) harvest_rows(harvest_dir, "linear.fc", feats_, n, geo_.n_inp(), s);
    if (!linear(fc_, fc_type_, feats_, enc_g_, E, geo_.n_inp(), n, s)) { err_ = "dflash2 flush linear: " + err_; return false; }
    df2k::rms_bf16w(enc_g_, hidden_norm_, enc_g_, n, E, geo_.rms_eps, s);
    dbg_buf("enc_g", enc_g_, std::min(n, 4) * E, s);
    dump_buf("feat0", feats_, geo_.n_inp(), s);
    dump_buf("encg0", enc_g_, E, s);
    dump_buf("featpos", (const float*) feat_pos_, n, s);
    for (int l = 0; l < geo_.n_layers; ++l) {
        if (!linear(w_[(size_t) l * 9 + 1], w_type_[(size_t) l * 9 + 1], enc_g_, enc_kv_, KV, E, n, s)) { err_ = "dflash2 flush linear: " + err_; return false; }
        df2k::rms_heads(enc_kv_, norm_[(size_t) l * 4 + 1], n, geo_.n_kv_heads, geo_.head_dim, geo_.rms_eps, s);
        df2k::rope_rows_at(enc_kv_, feat_pos_, n, geo_.n_kv_heads, geo_.head_dim, freq_, s);
        df2k::scatter_rows(enc_kv_, feat_pos_, kv_ + (size_t) l * 2 * cap_ * KV, n, KV, cap_, s);
        if (l == 0) dump_buf("ringk_at_featpos", kv_ + (size_t) l * 2 * cap_ * KV + (size_t)(((pos_host_[0] % cap_) + cap_) % cap_) * KV, KV, s);
        if (!linear(w_[(size_t) l * 9 + 2], w_type_[(size_t) l * 9 + 2], enc_g_, enc_kv_, KV, E, n, s)) { err_ = "dflash2 flush linear: " + err_; return false; }
        df2k::scatter_rows(enc_kv_, feat_pos_, kv_ + ((size_t) l * 2 + 1) * cap_ * KV, n, KV, cap_, s);
    }
    for (int k = 0; k < 4; ++k) slot_count_[k] = 0;
    last_enc_pos_ = pos_host_[(size_t) n - 1];
    (void) HD;
    return true;
}

bool DFlash2Drafter::sync(std::string& err) {
    err_ = "";
    if (!flush(feed_stream_)) { err = err_; return false; }
    return true;
}

bool DFlash2Drafter::ingest_taps(const float* taps_dev, int n_rows, int pos0, void* stream) {
    if (n_rows <= 0) return true;
    cudaStream_t s = stream ? (cudaStream_t) stream : explicit_stream(nullptr);
    // pending rows reach the ring first if this ingest would overflow the staging (the slots
    // advance in lockstep; slot 0's count is the group's)
    if (slot_count_[0] > 0 && slot_count_[0] + n_rows > feats_cap_) {
        if (!flush(s)) std::fprintf(stderr, "dflash2: flush failed: %s\n", err_.c_str());
    }
    if (slot_count_[0] + n_rows > feats_cap_) {
        std::fprintf(stderr, "dflash2: ingest staging overflow (cap %d) - rows dropped\n", feats_cap_);
        return false;
    }
    const int E = geo_.width;
    for (int slot = 0; slot < 4; ++slot)
        for (int i = 0; i < n_rows; ++i)
            cudaMemcpyAsync(feats_ + (size_t)(slot_count_[slot] + i) * geo_.n_inp() + (size_t) slot * E,
                            taps_dev + ((size_t) slot * geo_.block_size + i) * E, (size_t) E * 4,
                            cudaMemcpyDeviceToDevice, s);
    for (int i = 0; i < n_rows; ++i) pos_host_[(size_t)(slot_count_[0] + i)] = pos0 + i;
    for (int k = 0; k < 4; ++k) slot_count_[k] += n_rows;
    return true;
}

bool DFlash2Drafter::linear(const void* w, int type, const float* x, float* y, int n_out, int n_in, int rows,
                            cudaStream_t s) {
    if (type == 0) { df2k::gemv_bf16((const uint16_t*) w, x, y, n_out, n_in, rows, s); return true; }
    if (type != 12) { err_ = "dflash2: linear type " + std::to_string(type) + " not taken"; return false; }
    for (int t8 = 0; t8 < rows; t8 += 8) {   // native_mmvq packs at most 8 activation columns
        const int n = std::min(8, rows - t8);
        kernels::native_quantize_q8_1(x + (size_t) t8 * n_in, q8_lin_, n_in, n, s);
        kernels::native_mmvq(type, (const uint8_t*) w, q8_lin_, y + (size_t) t8 * n_out, n_in, n_out, n, s);
    }
    return true;
}

bool DFlash2Drafter::decode_block_body(std::string& err) {
    const int E = geo_.width, KV = geo_.n_kv_heads * geo_.head_dim, HD = geo_.n_heads * geo_.head_dim;
    const int B = geo_.block_size, G = E / geo_.conv_group, PROJ = 2 * geo_.conv_kernel * G;
    const int K = geo_.top_k;
    cudaStream_t s = explicit_stream(nullptr);

    // STRATA_DRAFT_EV=1 (eager only): the per-op hipEvent pairs (the relay's unsynced split)
    const bool draftev = draftev_mode_ == 2 && !forward_capturing();
    auto draft_mark = [&](int l, int k) {
        if (!draftev) return;
        cudaEventRecord(dev_ev[l][0][k], s);   // the op's start; its end = the next mark's start
    };

    // the noise block's embeddings (the pinned rows: slot 0 the anchor, 1..B-1 the mask) -> x
    if (!ck(cudaMemcpyAsync(embd_rows_, embd_pin_, (size_t) B * E * 4, cudaMemcpyHostToDevice, s), "dflash2 embd up", err)) return false;
draft_mark(0, 0);
    df2k::rms_f32w(embd_rows_, tok_norm_dev_, x_, B, E, geo_.rms_eps, s);
    dbg_buf("x0", x_, B * E, s);
    dump_buf("x0", x_, B * E, s);

    // the block's positions ride the pinned pos_pin_ cell (the wrapper wrote them) into pos_blk_
    if (!ck(cudaMemcpyAsync(pos_blk_, pos_pin_ + feats_cap_, (size_t) B * 4, cudaMemcpyHostToDevice, s), "dflash2 blk pos", err)) return false;

    for (int l = 0; l < geo_.n_layers; ++l) {
        const uint16_t* const* w = w_.data() + (size_t) l * 9;
        const uint16_t* const* nm = norm_.data() + (size_t) l * 4;
        const uint16_t* const* cb = conv_base_.data() + (size_t) l * 2;
        draft_mark(l, 1);   // the attention-side conv + projections
        // attention input: RMS -> conv(side 0)
        df2k::rms_bf16w(x_, nm[0], n1_, B, E, geo_.rms_eps, s);
        if (l == 0) { dbg_buf("n1", n1_, B * E, s); dump_buf("n1", n1_, B * E, s); }
draft_mark(l, 1);
        df2k::gemv_bf16(w[7], n1_, dyn_, PROJ, E, B, s);
        if (l == 0) { dbg_buf("adyn", dyn_, B * PROJ, s); dump_buf("adyn", dyn_, B * PROJ, s); }
        df2k::conv_block(n1_, dyn_, cb[0], proj_, B, E, geo_.conv_kernel, G, geo_.conv_group, 0, nullptr, s);
        if (l == 0) { dbg_buf("n1c", proj_, B * E, s); dump_buf("n1c", proj_, B * E, s); }
        // q/k/v (+ the per-head norms + rope), the block's K/V into the ring
        if (harvest_dir && !forward_capturing()) harvest_rows(harvest_dir, ("linear.qkv.l" + std::to_string(l)).c_str(), proj_, B, E, s);
        draft_mark(l, 2);   // q/k/v + rope + ring + attention
        if (!linear(w[0], w_type_[(size_t) l * 9 + 0], proj_, q_, HD, E, B, s)) return false;
        if (!linear(w[1], w_type_[(size_t) l * 9 + 1], proj_, bk_, KV, E, B, s)) return false;
        if (!linear(w[2], w_type_[(size_t) l * 9 + 2], proj_, bv_, KV, E, B, s)) return false;
        if (l == 0) { dbg_buf("q_raw", q_, B * HD, s); dump_buf("q_raw", q_, B * HD, s); }
draft_mark(l, 2);
        df2k::rms_heads(q_, nm[2], B, geo_.n_heads, geo_.head_dim, geo_.rms_eps, s);
        df2k::rms_heads(bk_, nm[1], B, geo_.n_kv_heads, geo_.head_dim, geo_.rms_eps, s);
        // the block's rows sit at pos_blk_[t] = pos0 + t (the device cell the wrapper updates)
        df2k::rope_rows_at(q_, pos_blk_, B, geo_.n_heads, geo_.head_dim, freq_, s);
        df2k::rope_rows_at(bk_, pos_blk_, B, geo_.n_kv_heads, geo_.head_dim, freq_, s);
        if (l == 0) { dump_buf("q_roped", q_, B * HD, s); dump_buf("k_roped", bk_, B * KV, s); dump_buf("v_blk", bv_, B * KV, s);
                      dump_buf("posinfo", nullptr, 0, s); }
        df2k::scatter_rows(bk_, pos_blk_, kv_ + (size_t) l * 2 * cap_ * KV, B, KV, cap_, s);
        df2k::scatter_rows(bv_, pos_blk_, kv_ + ((size_t) l * 2 + 1) * cap_ * KV, B, KV, cap_, s);
        // non-causal SWA attention over the ring, o projection, conv(side 1) + residual
draft_mark(l, 3);
        df2k::block_attn_pos(q_, kv_ + (size_t) l * 2 * cap_ * KV, kv_ + ((size_t) l * 2 + 1) * cap_ * KV,
                             scores_, ml_, attn_, B, geo_.n_heads, geo_.n_kv_heads, geo_.head_dim, cap_,
                             pos_blk_, geo_.window, s);
        dump_buf("scores_t0", scores_, (size_t) geo_.n_heads * cap_, s);
        dump_buf("scores_all", scores_, (size_t) geo_.block_size * geo_.n_heads * cap_, s);
        dump_buf("ringk_full", kv_ + (size_t) l * 2 * cap_ * KV, cap_ * KV, s);
        dump_buf("ringv_full", kv_ + ((size_t) l * 2 + 1) * cap_ * KV, cap_ * KV, s);
        dump_buf("attn_l", attn_, B * HD, s);
        if (l == 0) { dbg_buf("attn_out", attn_, B * HD, s); dump_buf("attn_out", attn_, B * HD, s); }
        if (harvest_dir && !forward_capturing()) harvest_rows(harvest_dir, ("linear.o.l" + std::to_string(l)).c_str(), attn_, B, HD, s);
        draft_mark(l, 3);   // o + conv + gate/up
        if (!linear(w[3], w_type_[(size_t) l * 9 + 3], attn_, proj_, E, HD, B, s)) return false;
        dump_buf("o_proj", proj_, B * E, s);
        df2k::conv_block(proj_, dyn_, cb[0], n1_, B, E, geo_.conv_kernel, G, geo_.conv_group, 1, x_, s);
        dump_buf("resid1", n1_, B * E, s);
        if (l == 0) dbg_buf("resid1", n1_, B * E, s);
        // ffn: RMS -> conv(side 0) -> silu(gate)*up -> down -> conv(side 1) + residual.
        // The conv'd ffn input goes to attn_ (free since the o gemv): n1_ still holds the
        // attention block's residual, which the final conv adds - writing f1c into n1_ made the
        // whole residual stream wrong (the fidelity harness caught it: o/resid/f1c exact, x_out
        // off by ~1400).
        df2k::rms_bf16w(n1_, nm[3], proj_, B, E, geo_.rms_eps, s);
        df2k::gemv_bf16(w[8], proj_, dyn_ + (size_t) B * PROJ, PROJ, E, B, s);
        df2k::conv_block(proj_, dyn_ + (size_t) B * PROJ, cb[1], attn_, B, E, geo_.conv_kernel, G, geo_.conv_group, 0, nullptr, s);
        dump_buf("f1c", attn_, B * E, s);
        if (harvest_dir && !forward_capturing()) harvest_rows(harvest_dir, ("linear.gu.l" + std::to_string(l)).c_str(), attn_, B, E, s);
        if (!linear(w[4], w_type_[(size_t) l * 9 + 4], attn_, ffn_h_, geo_.n_ff, E, B, s)) return false;
        if (!linear(w[5], w_type_[(size_t) l * 9 + 5], attn_, up_, geo_.n_ff, E, B, s)) return false;
        draft_mark(l, 4);   // silu + down
        df2k::silu_mul(ffn_h_, up_, ffn_h_, B, geo_.n_ff, s);
        if (harvest_dir && !forward_capturing()) harvest_rows(harvest_dir, ("linear.down.l" + std::to_string(l)).c_str(), ffn_h_, B, geo_.n_ff, s);
        if (!linear(w[6], w_type_[(size_t) l * 9 + 6], ffn_h_, proj_, E, geo_.n_ff, B, s)) return false;
        df2k::conv_block(proj_, dyn_ + (size_t) B * PROJ, cb[1], x_, B, E, geo_.conv_kernel, G, geo_.conv_group, 1, n1_, s);
        dump_buf("xlayer", x_, B * E, s);
        draft_mark(l, 5);   // the layer ends: op 4's end == this boundary
    }
    // the shared head on the final-normed rows (raw logits: after_correction skips the softcap)
    df2k::rms_bf16w(x_, out_norm_, n1_, B, E, geo_.rms_eps, s);
    dbg_buf("hn", n1_, B * E, s);
    dump_buf("hn", n1_, B * E, s);
    kernels::native_quantize_q8_1(n1_, q8_scratch_, E, B, s);
    kernels::native_mmvq(head_type_, (const uint8_t*) head_, q8_scratch_, logits_, E, target_->head().n_out, B, s);
    dbg_buf("logits", logits_, (int) std::min<size_t>((size_t) B * geo_.n_vocab_padded, 8 * 4096), s);
    dbg_top("logits1", logits_ + (size_t) geo_.n_vocab_padded, (int) geo_.n_vocab, s);
    // the selector over the real vocab only
    dump_buf("logits_full", logits_, B * geo_.n_vocab_padded, s);
    df2k::topk16(logits_, topk_part_, topk_part_id_, cand_, unary_, B, geo_.n_vocab_padded, geo_.n_vocab, K, s);
    df2k::gemv_bf16(sel_hidden_, n1_, gate_, geo_.rank, E, B, s);
    if (!ck(cudaMemcpyAsync(cand_pin_, cand_, (size_t) B * K * 4, cudaMemcpyDeviceToHost, s),
            "dflash2 cand host", err)) return false;
    if (!ck(cudaMemcpyAsync(unary_pin_, unary_, (size_t) B * K * 4, cudaMemcpyDeviceToHost, s),
            "dflash2 unary host", err)) return false;
    if (!ck(cudaMemcpyAsync(gate_pin_, gate_, (size_t) B * geo_.rank * 4, cudaMemcpyDeviceToHost, s),
            "dflash2 gate host", err)) return false;
    dbg_buf("unary", unary_, B * K, s);
    dump_buf("cand", (const float*) cand_, B * geo_.top_k, s);
    dump_buf("unary", unary_, B * geo_.top_k, s);
    dump_buf("gate", gate_, B * geo_.rank, s);
    if (!ck(cudaGetLastError(), "dflash2 decode", err)) return false;
    return true;
}

bool DFlash2Drafter::decode_block(int id_last, int pos0, std::string& err) {
    const int E = geo_.width, B = geo_.block_size;
    cudaStream_t s = explicit_stream(nullptr);
    // slot 0 = the anchor; slots 1..B-1 stay the mask embedding (filled once at the first round)
    if (!target_->pack().embedding_row_f32(id_last, embd_pin_, err)) { err = "dflash2 embed: " + err; return false; }
    if (!mask_embd_ready_) {
        for (int t = 1; t < B; ++t)
            if (!target_->pack().embedding_row_f32(geo_.mask_id, embd_pin_ + (size_t) t * E, err)) { err = "dflash2 embed: " + err; return false; }
        mask_embd_ready_ = true;
    }
    for (int t = 0; t < B; ++t) pos_pin_[feats_cap_ + t] = pos0 + t;
    static const bool no_graph = [] {
        return INKLING2MINI_GETENV("STRATA_INKLING2MINI_DFLASH_NO_GRAPH", "STRATA_INKLING_DFLASH_NO_GRAPH") != nullptr || INKLING2MINI_GETENV("STRATA_INKLING2MINI_DFLASH_DBG", "STRATA_INKLING_DFLASH_DBG") != nullptr ||
               INKLING2MINI_GETENV("STRATA_INKLING2MINI_DFLASH_DUMP", "STRATA_INKLING_DFLASH_DUMP") != nullptr;
    }();
    bool ok = true;
    if (no_graph) {
        ok = decode_block_body(err);
    } else {
        if (!draft_graph_) {
            // capture once (forward_token's discipline: drain, pre-alloc, ThreadLocal, instantiate)
            if (!ck(cudaStreamSynchronize(s), "draft capture sync", err)) return false;
            forward_set_capturing(true);
            const bool started = ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "draft capture begin", err);
            bool body = false;
            if (started) body = decode_block_body(err);
            cudaGraph_t graph = nullptr;
            const cudaError_t ce = cudaStreamEndCapture(s, &graph);
            forward_set_capturing(false);
            if (!started || !body || ce != cudaSuccess) {
                if (graph) cudaGraphDestroy(graph);
                if (err.empty()) err = std::string("draft capture: ") + cudaGetErrorString(ce);
                return false;
            }
            cudaGraphExec_t ge = nullptr;
            const cudaError_t ie = cudaGraphInstantiate(&ge, graph, 0);
            cudaGraphDestroy(graph);
            if (!ck(ie, "draft instantiate", err)) return false;
            draft_graph_ = ge;
        }
        ok = ck(cudaGraphLaunch((cudaGraphExec_t) draft_graph_, s), "draft launch", err);
    }
    if (!ok) return false;
    if (!ck(cudaStreamSynchronize(s), "dflash2 sync", err)) return false;
    std::memcpy(cand_host_.data(), cand_pin_, (size_t) B * geo_.top_k * 4);
    return true;
}

void DFlash2Drafter::profile_report() {
    if (draftev_mode_ != 2) return;
    cudaStream_t ps = explicit_stream(nullptr);
    cudaEventRecord(dev_ev[4][1][5], ps);
    cudaEventRecord(dev_ev[4][0][6], ps);   // the final norm + head
    cudaEventRecord(dev_ev[4][1][6], ps);
    cudaEventSynchronize(dev_ev[4][1][6]);
    static const char* dnames[6] = {"embd+rms", "attn-conv+proj", "qkv+rope+ring+attn", "o+conv+gate/up", "silu+down", "final+head"};
    float tot = 0;
    std::fprintf(stderr, "    [draft-profile]");
    for (int k = 0; k < 5; ++k) {
        float ms = 0;
        for (int l = 0; l < 5; ++l) {
            float seg = 0;
            cudaEventElapsedTime(&seg, dev_ev[l][0][k], dev_ev[l][0][k + 1]);
            ms += seg;
        }
        tot += ms;
        std::fprintf(stderr, " %s %.2f", dnames[k], ms);
    }
    {
        float ms = 0;
        cudaEventElapsedTime(&ms, dev_ev[4][0][6], dev_ev[4][1][6]);
        tot += ms;
        std::fprintf(stderr, " %s %.2f", dnames[5], ms);
    }
    std::fprintf(stderr, " | sum %.2f ms\n", tot);
}

int DFlash2Drafter::sampled_verify(const float* lall, int ld_vocab, int v_real, int nd,
                                   const std::vector<int>& block, int& acc, int& bonus) {
    acc = 0;
    bonus = -1;
    std::vector<float> p((size_t) v_real);
    auto softmax_row = [&](int row) {
        const float* r = lall + (size_t) row * ld_vocab;
        float mx = -INFINITY;
        for (int v = 0; v < v_real; ++v) mx = std::fmax(mx, r[v]);
        double z = 0;
        for (int v = 0; v < v_real; ++v) { p[(size_t) v] = std::exp(r[v] - mx); z += p[(size_t) v]; }
        for (int v = 0; v < v_real; ++v) p[(size_t) v] = (float) (p[(size_t) v] / z);
    };
    auto draw_cand = [&](const float* dist, const int32_t* ids) {   // the 16 candidates' ids
        const float u = u01();
        float c = 0.f;
        for (int k = 0; k < geo_.top_k; ++k) { c += dist[k]; if (u < c) return (int) ids[k]; }
        return (int) ids[geo_.top_k - 1];
    };
    for (int j = 0; j < nd; ++j) {
        softmax_row(j);
        const int draft = block[(size_t) j + 1];
        float qx = 0.f;
        for (int k = 0; k < geo_.top_k; ++k)
            if (cand_host_[(size_t)(j + 1) * geo_.top_k + k] == draft) qx = std::fmax(cand_q_[j][k], 1e-30f);
        if (qx <= 0.f) return -1;   // the draft left its candidate list
        const float px = p[(size_t) draft];
        if (u01() < std::fmin(1.f, px / qx)) { ++acc; continue; }
        // rejected at j: the residual norm(max(0, p - q)) over the 16 candidates
        float resid[16], sum = 0.f;
        for (int k = 0; k < geo_.top_k; ++k) {
            const int32_t cid = cand_host_[(size_t)(j + 1) * geo_.top_k + k];
            resid[k] = std::fmax(0.f, p[(size_t) cid] - std::fmax(cand_q_[j][k], 1e-30f));
            sum += resid[k];
        }
        if (sum <= 0.f) {   // q dominates the candidate set: draw p restricted to it
            for (int k = 0; k < geo_.top_k; ++k) { resid[k] = p[(size_t) cand_host_[(size_t)(j + 1) * geo_.top_k + k]]; sum += resid[k]; }
        }
        if (sum <= 0.f) return -1;
        for (int k = 0; k < geo_.top_k; ++k) resid[k] /= sum;
        int32_t ids[16];
        for (int k = 0; k < geo_.top_k; ++k) ids[k] = cand_host_[(size_t)(j + 1) * geo_.top_k + k];
        bonus = draw_cand(resid, ids);
        return j + 1;
    }
    softmax_row(nd);
    {
        const float u = u01();
        float c = 0.f;
        int picked = 0;
        for (int v = 0; v < v_real; ++v) { c += p[(size_t) v]; if (u < c) { picked = v; break; } }
        bonus = picked;
    }
    return nd + 1;
}

void DFlash2Drafter::set_walk_temp(float t, uint64_t seed) {
    walk_temp_ = t;
    rng_state_ = seed ? seed : 2026;
    for (int i = 0; i < 8; ++i) rng_state_ ^= rng_state_ << 13, rng_state_ ^= rng_state_ >> 7, rng_state_ ^= rng_state_ << 17;   // warm up
}

float DFlash2Drafter::u01() {
    // xorshift64*: [0, 1)
    rng_state_ ^= rng_state_ >> 12;
    rng_state_ ^= rng_state_ << 25;
    rng_state_ ^= rng_state_ >> 27;
    const uint64_t r = rng_state_ * 2685821657736338717ull;
    return (float) ((r >> 40) * (1.0 / 16777216.0));
}

int DFlash2Drafter::draft(int id_last, int pos0, int* drafts, std::string& err) {
    if (!sync(err)) return -1;
    static const bool diag = INKLING2MINI_GETENV("STRATA_INKLING2MINI_DFLASH_DIAG", "STRATA_INKLING_DFLASH_DIAG") != nullptr;
    if (diag && last_enc_pos_ != pos0 - 1)
        std::fprintf(stderr, "  [dfdiag] ring sync: last enc pos %d, draft pos0 %d (gap %d)\n",
                     last_enc_pos_, pos0, pos0 - 1 - last_enc_pos_);
    if (!decode_block(id_last, pos0, err)) return -1;
    const int K = geo_.top_k;
    static const bool unary_only = INKLING2MINI_GETENV("STRATA_INKLING2MINI_DFLASH_UNARY", "STRATA_INKLING_DFLASH_UNARY") != nullptr;
    if (unary_only) {   // the isolation probe: argmax(U_t) per draft row (rows 1..block-1, the
                        // walk's mapping), no selector, no walk
        for (int i = 0; i < geo_.block_size - 1; ++i) drafts[i] = cand_host(i + 1, 0);
        return geo_.block_size - 1;
    }
    int n = 0;
    int32_t prev = id_last;
    float margin = INFINITY;
    const int R = geo_.rank;
    const float cap = geo_.softcap;
    // the CPU walk over the mmap-resident codebooks: only the 16 corrections along the walked
    // path per slot (the GPU tile form computed all K*K pairs it never read). The gate row for
    // slot i is gate_pin_[i] (the slot's own final-normed drafter row through sel_hidden).
    for (int i = 1; i < geo_.block_size; ++i) {
        const int32_t* cids = &cand_host_[(size_t) i * K];
        const float* uv = unary_pin_ + (size_t) i * K;
        const float* gt = gate_pin_ + (size_t) i * R;
        float ah[256];
        const int rank = std::min(R, 256);
        if (geo_.n_vocab > 0 && strata::primitives::dflash2::token_id_valid(prev, geo_.n_vocab)) {
            const uint16_t* pr = sel_prev_host_ + (size_t) prev * R;
            for (int d = 0; d < rank; ++d) ah[d] = bf16_host(pr[d]) * gt[d];
        }
        float scores[16];
        int best = 0;
        for (int k = 0; k < K; ++k) {
            float corr = 0.f;
            const int32_t cid = cids[k];
            if (geo_.n_vocab > 0 && strata::primitives::dflash2::token_id_valid(prev, geo_.n_vocab) &&
                strata::primitives::dflash2::token_id_valid(cid, geo_.n_vocab)) {
                const uint16_t* nr = sel_next_host_ + (size_t) cid * R;
                float dot = 0.f;
                for (int d = 0; d < rank; ++d) dot = std::fma(ah[d], bf16_host(nr[d]), dot);
                corr = dot;
            }
            const float s = uv[k] + corr;
            scores[k] = cap > 0.f && geo_.softcap_after_correction ? strata::primitives::dflash2::softcap_f32(s, cap) : s;
            if (k > 0 && scores[k] > scores[best]) best = k;
        }
        float second = -INFINITY;
        for (int k = 0; k < K; ++k) if (k != best && scores[k] > second) second = scores[k];
        margin = std::min(margin, scores[best] - second);
        // the proposal distribution per slot: temperature walk_temp_ (greedy 0 collapses one-hot
        // on best - the sampler's q_t is 1.0 then, per the relay's pitfall (2))
        const float q_t = walk_temp_ > 0.f ? walk_temp_ : 1.0f;
        double sum = 0;
        for (int k = 0; k < K; ++k) { cand_q_[i - 1][k] = std::exp((scores[k] - scores[best]) / q_t); sum += cand_q_[i - 1][k]; }
        for (int k = 0; k < K; ++k) cand_q_[i - 1][k] = (float) (cand_q_[i - 1][k] / sum);
        // greedy picks best; a sampling walk draws the pick from cand_q_
        int pick = best;
        if (walk_temp_ > 0.f) {
            const float u = u01();
            float c = 0.f;
            pick = K - 1;
            for (int k = 0; k < K; ++k) { c += cand_q_[i - 1][k]; if (u < c) { pick = k; break; } }
            margin = std::min(margin, scores[pick] - scores[best]);
        }
        prev = cids[pick];
        draft_q_[i - 1] = cand_q_[i - 1][pick];
        drafts[n++] = (int) prev;
    }
    // the survival truncation: E[reach slot j] = prod draft_q_[0..j-1]; keep the largest prefix
    // count in {2, 4, n} whose survival clears the threshold (the verify's T = nd + 1 then snaps
    // to {3, 5, 8} - the captured graphs' shapes)
    const float thresh = survival_thresh_ >= 0.f ? survival_thresh_ : [] {
        const char* e = INKLING2MINI_GETENV("STRATA_INKLING2MINI_SURVIVAL_THRESH", "STRATA_INKLING_SURVIVAL_THRESH");
        return e ? (float) atof(e) : 0.0f;
    }();
    last_k_verify_ = n;
    if (thresh > 0.f) {
        float surv = 1.f;
        int need = n;
        for (int j = 0; j < n; ++j) {
            surv *= draft_q_[j];
            if (surv < thresh) { need = j; break; }
        }
        last_k_verify_ = need <= 2 ? std::min(n, 2) : need <= 4 ? std::min(n, 4) : n;
    }
    last_margin = margin;
    return n;
}

}  // namespace strata::inkling2

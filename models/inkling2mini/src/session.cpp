// src/inkling2mini/session.cpp - see include/strata/inkling2/session.hpp.
#include "strata/kernels/inkling2_attn.hpp"
#include "strata/inkling2/session.hpp"

#include <cstdio>
#include <vector>

#include <cuda_runtime.h>

namespace k = strata::kernels;

namespace strata::inkling2 {
namespace {
bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e != cudaSuccess) { err = std::string(what) + ": " + cudaGetErrorString(e); return false; }
    return true;
}
}  // namespace

Session::~Session() {
    if (tables_) cudaFree(tables_);
    if (tables_pp_) cudaFree((void*)tables_pp_);
    if (full_pages_) cudaFree(full_pages_);
    if (ring_pages_) cudaFree(ring_pages_);
    if (conv4_k_) cudaFree(conv4_k_);
    if (conv4_v_) cudaFree(conv4_v_);
    if (parts_) cudaFree(parts_);
    if (profiles_) cudaFree(profiles_);
    if (bias_) cudaFree(bias_);
}

bool Session::init(const SessionConfig& cfg, std::string& err) {
    auto bail = [&](const char* what) { err = what; return false; };
    cfg_ = cfg;
    const int visits = k::INK2_VISITS;
    full_pages_per_visit_ = (cfg.max_ctx + 63) / 64 + 1;

    if (!ck(cudaMalloc(&full_pages_, (size_t)8 * full_pages_per_visit_ * sizeof(k::KvPageQ8SoA)), "full pages", err)) return false;
    if (!ck(cudaMalloc(&ring_pages_, (size_t)40 * k::INK2_SWA_PAGES * sizeof(k::KvPageQ8SoA)), "ring pages", err)) return false;
    if (!ck(cudaMemset(full_pages_, 0, (size_t)8 * full_pages_per_visit_ * sizeof(k::KvPageQ8SoA)), "clear full", err)) return false;
    if (!ck(cudaMemset(ring_pages_, 0, (size_t)40 * k::INK2_SWA_PAGES * sizeof(k::KvPageQ8SoA)), "clear ring", err)) return false;

    // per-visit pointer tables, back to back in one device array; tables_pp_ holds each visit's
    // device base. Full visits: pages 0..full_pages_per_visit_; SWA visits: the 16 ring slots.
    std::vector<k::KvPageQ8SoA*> host_ptrs;
    visit_start_.resize(visits);
    int full_used = 0, ring_used = 0;
    for (int v = 0; v < visits; ++v) {
        visit_start_[v] = host_ptrs.size();
        if (k::inkling2_visit_is_full(v)) {
            for (int p = 0; p < full_pages_per_visit_; ++p)
                host_ptrs.push_back(full_pages_ + (size_t)full_used * full_pages_per_visit_ + p);
            ++full_used;
        } else {
            for (int p = 0; p < k::INK2_SWA_PAGES; ++p)
                host_ptrs.push_back(ring_pages_ + (size_t)ring_used * k::INK2_SWA_PAGES + p);
            ++ring_used;
        }
    }
    if (!ck(cudaMalloc(&tables_, host_ptrs.size() * sizeof(void*)), "tables", err)) return false;
    if (!ck(cudaMemcpy(tables_, host_ptrs.data(), host_ptrs.size() * sizeof(void*), cudaMemcpyHostToDevice), "tables up", err)) return false;
    std::vector<k::KvPageQ8SoA*> pp_host(visits);
    for (int v = 0; v < visits; ++v) pp_host[v] = reinterpret_cast<k::KvPageQ8SoA*>(tables_ + visit_start_[v]);
    if (!ck(cudaMalloc(&tables_pp_, visits * sizeof(void*)), "tables_pp", err)) return false;
    if (!ck(cudaMemcpy((void*)tables_pp_, pp_host.data(), visits * sizeof(void*), cudaMemcpyHostToDevice), "pp up", err)) return false;

    const size_t ring_floats = (size_t)visits * k::INK2_CONV_STATE * 8 * 128;
    if (!ck(cudaMalloc(&conv4_k_, ring_floats * 4), "conv4 k", err)) return false;
    if (!ck(cudaMalloc(&conv4_v_, ring_floats * 4), "conv4 v", err)) return false;
    if (!ck(cudaMemset(conv4_k_, 0, ring_floats * 4), "conv4 k clear", err)) return false;
    if (!ck(cudaMemset(conv4_v_, 0, ring_floats * 4), "conv4 v clear", err)) return false;
    if (!ck(cudaMalloc(&profiles_, (size_t)visits * 24 * 1024 * 2), "profiles", err)) return false;
    if (!ck(cudaMalloc(&bias_, (size_t)24 * 1024 * 4), "bias row", err)) return false;
    (void)bail;
    return true;
}

float* Session::parts_scratch(int splits) {
    const uint64_t need = (uint64_t)48 * 24 * splits * (2 + 128);
    if (need > parts_floats_) {
        if (parts_) cudaFree(parts_);
        cudaMalloc(&parts_, need * 4);
        parts_floats_ = need;
    }
    return parts_;
}

void Session::reset(void* stream) {
    // a fresh conversation on the same allocations: the KV pages start zeroed at init and the prep
    // only ever overwrites positions it has written the conv rings for, so zeroing restores the
    // exact start-of-conversation state the next prompt's prep expects.  Ordered on the engine's
    // stream (cudaStreamNonBlocking work does not sync the legacy default stream).
    cudaStream_t s = (cudaStream_t)stream;
    if (full_pages_) cudaMemsetAsync(full_pages_, 0, (size_t)8 * full_pages_per_visit_ * sizeof(strata::kernels::KvPageQ8SoA), s);
    if (ring_pages_) cudaMemsetAsync(ring_pages_, 0, (size_t)40 * k::INK2_SWA_PAGES * sizeof(strata::kernels::KvPageQ8SoA), s);
    const size_t ring_floats = (size_t)48 * k::INK2_CONV_STATE * 8 * 128;
    if (conv4_k_) cudaMemsetAsync(conv4_k_, 0, ring_floats * 4, s);
    if (conv4_v_) cudaMemsetAsync(conv4_v_, 0, ring_floats * 4, s);
}

}  // namespace strata::inkling2

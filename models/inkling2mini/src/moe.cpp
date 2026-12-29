// src/inkling2mini/moe.cpp - the routed experts of one visit (see moe.hpp).
#include "strata/inkling2/moe.hpp"
#include "inkling2mini_env.hpp"
#include "strata/inkling2/forward.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/prefill/moe_mmq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata::inkling2 {
namespace {

constexpr int NFF = 1152;   // expert_feed_forward_length

bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e != cudaSuccess) { err = std::string(what) + ": " + cudaGetErrorString(e); return false; }
    return true;
}

// The visit's route tables on the card (the sibling engine's route_rows then a counting sort, one
// launch): a shared-memory histogram over the experts, an exclusive scan for the grouped rows'
// bounds, and a per-expert cursor scatter.  No host round-trip: the scatter quantizer, the products,
// situ and the combine all read these tables straight off the card.  A route with an out-of-range id
// clamps to expert 0 - the same clamp the host sort did.  Row order within an expert is whatever the
// cursors race to; the rows are per-route independent, so the bits do not depend on the order.
__global__ void ink2_moe_tables_kernel(const int32_t* __restrict__ ids, int n_expert, int k, int routes,
                                       int32_t* __restrict__ slot, int32_t* __restrict__ src,
                                       int32_t* __restrict__ row_expert, int32_t* __restrict__ bounds) {
    __shared__ int cnt[129];   // NEXP (128) + 1
    __shared__ int cur[128];
    const int t = threadIdx.x;
    if (t < n_expert + 1) cnt[t] = 0;
    __syncthreads();
    for (int i = t; i < routes; i += blockDim.x) {
        const int e = ids[i];
        atomicAdd(&cnt[e < 0 || e >= n_expert ? 0 : e], 1);
    }
    __syncthreads();
    if (t == 0) {
        int c = 0;
        for (int e = 0; e < n_expert; ++e) { cur[e] = c; bounds[e] = c; c += cnt[e]; }
        bounds[n_expert] = c;
    }
    __syncthreads();
    for (int i = t; i < routes; i += blockDim.x) {
        int e = ids[i];
        if (e < 0 || e >= n_expert) e = 0;
        const int p = atomicAdd(&cur[e], 1);
        slot[i] = p;
        src[p] = i / k;
        row_expert[p] = e;
    }
}

}  // namespace

MoeScratch* moe_scratch_create(int n_embd, int k, std::string& err) {
    MoeScratch* s = new MoeScratch();
    s->n_embd = n_embd; s->k = k;
    const bool ok = ck(cudaMalloc(&s->x_q8, kernels::native_q8_1_bytes(n_embd)), "moe x q8", err) &&
                    ck(cudaMalloc(&s->h, (size_t)k * NFF * 4), "moe h", err) &&
                    ck(cudaMalloc(&s->h_q8, kernels::native_q8_1_bytes(NFF, k)), "moe h q8", err);
    if (!ok) { moe_scratch_free(s); return nullptr; }
    return s;
}

void moe_scratch_free(MoeScratch* s) {
    if (!s) return;
    cudaFree(s->x_q8); cudaFree(s->h); cudaFree(s->h_q8);
    delete s;
}

namespace {
// STRATA_INKLING_TIMING=1: the four launches of a visit, timed with events (read after the token's sync)
bool g_timing = INKLING2MINI_GETENV("STRATA_INKLING2MINI_TIMING", "STRATA_INKLING_TIMING") != nullptr;
constexpr int kStages = 4, kMaxVisits = 48;
cudaEvent_t g_ev[2 * kStages * kMaxVisits];
int g_visits = 0;
double g_ms[kStages] = {};
}  // namespace

bool forward_moe(const ResidentExperts& ex, const float* x_f32, const int32_t* ids_dev, const float* weights_dev,
                 int k, float* out_dev, MoeScratch* ms, void* stream, std::string& err) {
    const int E = ms->n_embd;
    void* st = explicit_stream(stream);
    const bool rec = g_timing && !forward_capturing();   // a ring of kMaxVisits visits: the report shows the LAST token's
    const int v = g_visits % kMaxVisits;
    if (rec) {
        if (g_visits == 0)
            for (cudaEvent_t& e : g_ev) ck(cudaEventCreate(&e), "moe timing events", err);
        cudaEventRecord(g_ev[2 * kStages * v], (cudaStream_t)st);
    }
    kernels::native_quantize_q8_1(x_f32, ms->x_q8, E, 1, st);
    if (rec) cudaEventRecord(g_ev[2 * kStages * v + 1], (cudaStream_t)st);
    kernels::ink2_moe_gu(ex.gu_type, ex.geo, ids_dev, k, ms->x_q8, ms->h, E, NFF, st);
    if (rec) cudaEventRecord(g_ev[2 * kStages * v + 3], (cudaStream_t)st);
    kernels::native_quantize_q8_1(ms->h, ms->h_q8, NFF, k, st);
    if (rec) cudaEventRecord(g_ev[2 * kStages * v + 5], (cudaStream_t)st);
    kernels::ink2_moe_down(ex.d_type, ex.geo, ids_dev, weights_dev, k, ms->h_q8, out_dev, E, NFF, st);
    if (rec) cudaEventRecord(g_ev[2 * kStages * v + 7], (cudaStream_t)st);
    if (rec) ++g_visits;
    return ck(cudaGetLastError(), "moe", err);
}

// ---- the chunked path's grouped experts ----
namespace {
constexpr int NEXP = 128;

__global__ void ink2_situ_scale_rows_kernel(const float* __restrict__ gu,      // [rows][2*NFF] (gate | up)
                                            const int32_t* __restrict__ row_expert,  // [rows]
                                            const float* __restrict__ tails,   // [128][4]
                                            float* __restrict__ h,             // [rows][NFF]
                                            int nff) {
    // one block per grouped row, the row's columns across the block: the old (row, col-pair)
    // launch was routes * nff/2 blocks of 64 threads - 9.4M micro-blocks whose scheduling
    // dominated the span (the ctrl gf-gemv pattern)
    const int r = blockIdx.x;
    const int e = row_expert[r];
    // the pack's blob tail is {s_gu, pad, s_down, pad}: ONE gate/up scale (ink2_gu_kernel applies it
    // to both halves), slot 1 is not s_up
    const float sg = tails[(size_t)e * 4 + 0];
    // gu rows are [2 * nff] wide (gate [0,nff), up [nff,2nff)): the row stride is 2 * nff, not nff -
    // at half stride every row past 0 read the wrong offsets (garbage floats -> NaN through situ)
    const float* gro = gu + (size_t)r * 2 * nff;
    float* ho = h + (size_t)r * nff;
    for (int j = threadIdx.x; j < nff; j += blockDim.x) {
        const float g = sg * gro[j], u = sg * gro[j + nff];
        ho[j] = (4.0f * tanhf(g * 0.25f) / (1.0f + expf(-g))) * (25.0f * tanhf(u * 0.04f));
    }
}

__global__ void ink2_combine_rows_kernel(const float* __restrict__ dm,          // [rows][E]
                                         const int32_t* __restrict__ slot,      // [T*k] (i -> its grouped row)
                                         const float* __restrict__ weights,     // [T*k]
                                         const int32_t* __restrict__ row_expert,
                                         const float* __restrict__ tails,       // [128][4] (s_down at +2)
                                         float* __restrict__ out,               // [T][E]
                                         int k, int E) {
    const int t = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= E) return;
    float acc = 0.0f;
    for (int kk = 0; kk < k; ++kk) {
        const int i = t * k + kk;
        const int r = slot[i];
        acc += weights[i] * tails[(size_t)row_expert[r] * 4 + 2] * dm[(size_t)r * E + c];
    }
    out[(size_t)t * E + c] = acc;
}
}  // namespace

struct MoeChunkScratch {
    int cap = 0, k = 0, E = 0, n_expert = NEXP;
    int32_t *slot_dev = nullptr, *src_dev = nullptr, *bounds_dev = nullptr, *row_expert_dev = nullptr, *ident_dev = nullptr, *pair_dev = nullptr;
    float *gu_out = nullptr, *h = nullptr;
    void *xq = nullptr, *hq = nullptr;
    // the OOB canaries: 1 KB after each data buffer, a known pattern, checked on demand
    unsigned int* guards[4] = {};
    const char* guard_names[4] = {"gu_out", "h", "xq", "hq"};
    std::vector<int32_t> slot_h, bounds_h, rexp_h;
    size_t rb_h = 0;
    int32_t mr_h = 0;   // the most rows one expert has (the launches' grid; the card tables leave it the worst case)
    std::vector<int32_t> ids_h;
};

int moe_chunk_cap(const MoeChunkScratch* m) { return m->cap; }

MoeChunkScratch* moe_chunk_create(int tokens, int k, int E, int n_expert, std::string& err) {
    MoeChunkScratch* m = new MoeChunkScratch();
    m->cap = tokens; m->k = k; m->E = E; m->n_expert = n_expert;
    const long long rows = (long long)tokens * k;
    struct A { void** p; size_t bytes; const char* what; };
    const A allocs[] = {
        {(void**)&m->slot_dev, (size_t)rows * 4, "chunk moe slot"}, {(void**)&m->src_dev, (size_t)rows * 4, "chunk moe src"},
        {(void**)&m->bounds_dev, (size_t)(n_expert + 1) * 4, "chunk moe bounds"}, {(void**)&m->pair_dev, 8, "chunk moe pair"},
        {(void**)&m->row_expert_dev, (size_t)rows * 4, "chunk moe row expert"},
        {(void**)&m->ident_dev, ((size_t)rows + 2176) * 4, "chunk moe ident"},   // + the kernel's over-read pad
        {(void**)&m->gu_out, (size_t)rows * 2 * NFF * 4 + 1024, "chunk moe gu"}, {(void**)&m->h, (size_t)rows * NFF * 4 + 1024, "chunk moe h"},
        {(void**)&m->hq, strata::prefill::mmq::q8_bytes(rows, NFF) + 165632 + 1024, "chunk moe hq"},
        {(void**)&m->xq, strata::prefill::mmq::q8_bytes(rows, E) + 331264 + 1024, "chunk moe xq"},
    };
    for (const auto& a : allocs)
        if (!ck(cudaMalloc(a.p, a.bytes), a.what, err)) { moe_chunk_free(m); return nullptr; }
    {
        void** data[4] = {(void**)&m->gu_out, (void**)&m->h, &m->xq, &m->hq};
        const size_t data_bytes[4] = {(size_t)rows * 2 * NFF * 4, (size_t)rows * NFF * 4,
                                      strata::prefill::mmq::q8_bytes(rows, E) + 331264, strata::prefill::mmq::q8_bytes(rows, NFF) + 165632};
        const size_t zero_tail[4] = {0, 0, 331264, 165632};   // the quantized buffers' tile over-read
        for (int i = 0; i < 4; ++i) {
            m->guards[i] = (unsigned int*)((uint8_t*)*data[i] + data_bytes[i]);   // data_bytes includes xq/hq's zero tail
            if (!ck(cudaMemset(m->guards[i], 0xAB, 1024), "guard fill", err)) { moe_chunk_free(m); return nullptr; }
            if (zero_tail[i])
                if (!ck(cudaMemset((uint8_t*)*data[i] + data_bytes[i] - zero_tail[i], 0,
                                   zero_tail[i]), "overread zero", err)) { moe_chunk_free(m); return nullptr; }
        }
    }
    {   // the Products' dst-row table: row p writes dst row p (the pad keeps the fixup's over-read on the table)
        const size_t ip = (size_t)rows + 2176;
        std::vector<int32_t> ident(ip);
        for (size_t i = 0; i < ip; ++i) ident[i] = (int32_t)i;
        if (!ck(cudaMemcpy(m->ident_dev, ident.data(), ip * 4, cudaMemcpyHostToDevice), "ident up", err)) { moe_chunk_free(m); return nullptr; }
    }
    return m;
}

void moe_chunk_free(MoeChunkScratch* m) {
    if (!m) return;
    cudaFree(m->slot_dev); cudaFree(m->src_dev); cudaFree(m->bounds_dev); cudaFree(m->row_expert_dev); cudaFree(m->pair_dev); cudaFree(m->ident_dev);
    cudaFree(m->gu_out); cudaFree(m->h); cudaFree(m->xq); cudaFree(m->hq);
    delete m;
}

bool forward_moe_chunk(const ResidentExperts& ex, const float* mlp_rows, const int32_t* ids_rows,
                       const float* weights_rows, int T, int k, float* out_rows, MoeChunkScratch* ms,
                       MoeScratch* ms_tok, int E, void* stream_, std::string& err,
                       strata::prefill::mmq::Context& mmq_ctx) {
    cudaStream_t s = explicit_stream(stream_);
    namespace mmq = strata::prefill::mmq;
    // opt-in (STRATA_INKLING_MOE_CHUNK=1): the grouped form NaNs end-to-end on the current binary
    // (worked on the 25.11.-07:00 binary; the inputs are verified correct, the per-token form gates
    // clean on the same inputs) - needs a row-for-row bisect before it can be the default.
    // the grouped chunk form is the default for the covered expert shapes (both products on MMQ);
    // STRATA_INKLING_MOE_CHUNK=0 forces the per-token fallback: the 25.11 form NaNed end-to-end -
    // that binary predates the HIP NVFP4 W4A8 MMQ this path needs for the NVFP4 down products
    static const bool want_grouped = [] {
        const char* e = INKLING2MINI_GETENV("STRATA_INKLING2MINI_MOE_CHUNK", "STRATA_INKLING_MOE_CHUNK");
        return !e || e[0] != '0';
    }();
    // Q5_0 (type 6, the Coda layers' down) is not covered by the mmq dispatch switch
    // (STRATA_ORCA_Q4KS_MMQ guards its case): those layers stay on the per-token path
    // the fast path defaults on for the shape family it was verified end-to-end on (the UD-IQ* packs'
    // fused gate/up i-quants with the NVFP4/Q8_0 down and no Q5_0); IQ1_S gate/up stays per-token by
    // default - its chunk path still NaNs end-to-end (the kernels and the scatter pass the standalone
    // the fast path defaults on only for the shape family verified end-to-end on UD-IQ3_XXS
    // (fused gate/up IQ2_XXS..IQ3_S with the NVFP4 down).  The Q8_0-down layers of the mixed-quant
    // UD-Q2_K_XL pack NaN'd through the grouped form - ROOT-CAUSED (docs/dev-log/
    // prefill-port-notes.md, "The Q8-down NaN SOLVED": the MMQ K-tile over-read past the last down
    // row hit the blob tail's fp32 scales misread as q8_0 scales; ink2_expert_layer now relocates
    // the tail and zeros the gap at load) - per-token stays their default,
    // STRATA_INKLING_MOE_Q8DOWN=0 opts out (the per-token fallback) - the default is the
    // grouped form since the slot-tail relocation fix (the over-read NaN root cause) and the
    // lead's park check (both postures park-free, 45/47 parity, +43% on the Q2_K_XL layers).
    static const bool q8_down_fast = [] {
        const char* e = INKLING2MINI_GETENV("STRATA_INKLING2MINI_MOE_Q8DOWN", "STRATA_INKLING_MOE_Q8DOWN");
        return !e || e[0] != '0';
    }();
    // d_type 40: the verified NVFP4 family.  d_type 6 (Q5_0): admitted only when the ORCA Q5_0
    // instance is built (STRATA_ORCA_Q4KS_MMQ) - the supported() probe below is the runtime truth.
    // d_type 8 (Q8_0): only via q8_down_fast (root-caused and fixed; the default flip pending the
    // lead's park check).
    // d_type 20 (the IQ1_S-class down) probed supported+fits but its grouped form read
    // 43/47 KL 0.046 - parked pending a value-hunt (mmq_tile_probe.cpp)
    const bool grouped = want_grouped &&
                         (ex.d_type == 40 || (q8_down_fast && ex.d_type == 8) ||
                          (ex.d_type == 6 && mmq::supported(ex.d_type)) ||
                          (ex.d_type == 20 && mmq::supported(ex.d_type)) ||
                          (ex.d_type == 39 && mmq::supported(ex.d_type))) &&
                         mmq::supported(ex.gu_type) && mmq::fits(ex.gu_type, 2 * NFF) &&
                         mmq::supported(ex.d_type) && mmq::fits(ex.d_type, E);
    {
        static int said_types = -1;
        const int key = ex.gu_type * 64 + ex.d_type;
        if (said_types != key) {
            said_types = key;
            if (grouped) {
                std::fprintf(stderr, "  [moe-chunk] grouped ON (gu %d, down %d)\n", ex.gu_type, ex.d_type);
            } else {
                // name the failing clause: a silent off hides the per-token fallback's ~1M-launch
                // grind (8192 tokens x 24 layers x ~5 launches at ~1 ms dispatch = ~13 min host-bound)
                const char* why = !want_grouped ? "CHUNK=0"
                    : !(ex.d_type == 40 || (q8_down_fast && ex.d_type == 8) || (ex.d_type == 6 && mmq::supported(ex.d_type))) ? "down-type not admitted"
                    : !mmq::supported(ex.gu_type) ? "gu supported() false"
                    : !mmq::fits(ex.gu_type, 2 * NFF) ? "gu fits() false"
                    : !mmq::supported(ex.d_type) ? "down supported() false"
                    : "down fits() false";
                std::fprintf(stderr, "  [moe-chunk] grouped off (gu %d, down %d): %s\n", ex.gu_type, ex.d_type, why);
            }
        }
    }
    if (!grouped) {   // the per-token kernels (NVFP4 down has no MMQ on HIP)
        for (int t = 0; t < T; ++t)
            if (!forward_moe(ex, mlp_rows + (size_t)t * E, ids_rows + (size_t)t * k, weights_rows + (size_t)t * k,
                             k, out_rows + (size_t)t * E, ms_tok, s, err)) return false;
        return true;
    }
    const long long routes = (long long)T * k;
    // STRATA_INKLING_MOE_SUB=1: per-call event spans of the grouped path's five stages (the
    // sub-table behind the experts stage mark; a diagnostic, it syncs once per call at the end)
    static const bool mosub = INKLING2MINI_GETENV("STRATA_INKLING2MINI_MOE_SUB", "STRATA_INKLING_MOE_SUB") != nullptr;
    static cudaEvent_t mev[7] = {};
    if (mosub && !mev[0]) for (auto& e : mev) cudaEventCreate(&e);
    if (mosub) cudaEventRecord(mev[0], s);
    if (INKLING2MINI_GETENV("STRATA_INKLING2MINI_MOE_INCHK", "STRATA_INKLING_MOE_INCHK")) {   // is the MoE's input already NaN?
        std::vector<float> in(E);
        if (!ck(cudaStreamSynchronize(s), "inchk sync", err)) return false;
        if (!ck(cudaMemcpyAsync(in.data(), mlp_rows, E * 4, cudaMemcpyDeviceToHost, s), "inchk", err)) return false;
        if (!ck(cudaStreamSynchronize(s), "inchk sync2", err)) return false;
        int nn = 0;
        for (float v : in) if (std::isnan(v)) ++nn;
        std::fprintf(stderr, "  [inchk] v%d mlp_rows[0..4]: %g %g %g %g nan %d/%d\n",
                     g_visits, in[0], in[1], in[2], in[3], nn, E);
    }
    if (INKLING2MINI_GETENV("STRATA_INKLING2MINI_MOE_IDSCHK", "STRATA_INKLING_MOE_IDSCHK")) std::fprintf(stderr, "  [idschk] enter routes=%lld\n", routes);
    // STRATA_INKLING_MOE_HOST_TABLES=1: the host counting sort + sync copies (the pre-port path,
    // kept for the bisect).  The card tables above are the default: no D2H, no H2D, no per-visit sync.
    static const bool host_tables = [] {
        const char* e = INKLING2MINI_GETENV("STRATA_INKLING2MINI_MOE_HOST_TABLES", "STRATA_INKLING_MOE_HOST_TABLES");
        return e && e[0] == '1';
    }();
    int32_t mr = (int32_t) std::min<long long>(routes, 1 << 24);
    if (host_tables) {
        ms->ids_h.resize((size_t)routes);
        // the copy must ride the work stream and THEN sync: a legacy null-stream cudaMemcpy does not
        // order against a cudaStreamNonBlocking stream, so it raced the router's writes and read the
        // fresh allocation (0x7f bytes) - all routes mapped to expert 127, the host tables garbage,
        // the later free() aborting the heap.
        if (!ck(cudaMemcpyAsync(ms->ids_h.data(), ids_rows, (size_t)routes * 4, cudaMemcpyDeviceToHost, s), "chunk moe ids", err)) return false;
        if (!ck(cudaStreamSynchronize(s), "chunk moe ids sync", err)) return false;
        if (INKLING2MINI_GETENV("STRATA_INKLING2MINI_MOE_IDSCHK", "STRATA_INKLING_MOE_IDSCHK"))
            std::fprintf(stderr, "  [idschk] v%lld ids0-7: %d %d %d %d %d %d %d %d\n", g_visits,
                        ms->ids_h[0], ms->ids_h[1], ms->ids_h[2], ms->ids_h[3],
                        ms->ids_h[4], ms->ids_h[5], ms->ids_h[6], ms->ids_h[7]);
        std::vector<int32_t> count((size_t)ms->n_expert, 0);
        for (long long i = 0; i < routes; ++i) {
            const int32_t e = ms->ids_h[(size_t)i];
            if (e < 0 || e >= ms->n_expert) { ms->ids_h[(size_t)i] = 0; continue; }   // a bad id must not walk the tables
            count[(size_t) e]++;
        }
        std::vector<int32_t> off((size_t)ms->n_expert + 1, 0), order((size_t)ms->n_expert);
        for (int e = 0; e < ms->n_expert; ++e) order[(size_t)e] = e;
        std::vector<int32_t> slot((size_t)routes), src((size_t)routes), row_expert((size_t)routes);
        int32_t cursor = 0;
        for (int e = 0; e < ms->n_expert; ++e) { off[(size_t)e] = cursor; cursor += count[(size_t)e]; }
        off[(size_t)ms->n_expert] = cursor;
        {   // token-major traversal preserved: slot[i] = the grouped row, src[row] = the token
            std::vector<int32_t> fill(off.begin(), off.end() - 1);
            for (long long i = 0; i < routes; ++i) {
                const int32_t e = ms->ids_h[(size_t)i];
                const int32_t p = fill[(size_t)e]++;
                slot[(size_t)i] = p;
                src[(size_t)p] = (int32_t)(i / k);
                row_expert[(size_t)p] = e;
            }
        }
        ms->slot_h.assign(slot.begin(), slot.end());
        ms->rexp_h.assign(row_expert.begin(), row_expert.end());
        ms->bounds_h.assign(off.begin(), off.end());
        mr = 0;
        for (int e = 0; e < ms->n_expert; ++e) mr = std::max(mr, ms->bounds_h[(size_t)e + 1] - ms->bounds_h[(size_t)e]);
        // these four must be SYNCHRONOUS copies: the source vectors die at the end of this call, and an
        // async copy still pending then reads freed heap - the tables arrive as garbage at a random later
        // visit (the routes scatter to wrong rows, the router then sees the NaN cascade and -1 ids, whose
        // count[(size_t)-1]++ smashes the heap header: the "double free or corruption" abort).
        if (!ck(cudaMemcpy(ms->slot_dev, slot.data(), (size_t)routes * 4, cudaMemcpyHostToDevice), "slot up", err)) return false;
        if (!ck(cudaMemcpy(ms->src_dev, src.data(), (size_t)routes * 4, cudaMemcpyHostToDevice), "src up", err)) return false;
        if (!ck(cudaMemcpy(ms->row_expert_dev, row_expert.data(), (size_t)routes * 4, cudaMemcpyHostToDevice), "row expert up", err)) return false;
        if (!ck(cudaMemcpy(ms->bounds_dev, ms->bounds_h.data(), ms->bounds_h.size() * 4, cudaMemcpyHostToDevice), "bounds up", err)) return false;
    } else {
        ink2_moe_tables_kernel<<<1, 256, 0, s>>>(ids_rows, ms->n_expert, k, (int)routes,
                                                 ms->slot_dev, ms->src_dev, ms->row_expert_dev, ms->bounds_dev);
        if (!ck(cudaGetLastError(), "moe tables", err)) return false;
        ms->bounds_h.assign((size_t)ms->n_expert + 1, -1);   // the tables live on the card now
    }
    ms->mr_h = mr;   // the launches' grid: on the card path the worst case before the bounds are known
    ms->rb_h = mmq::q8_bytes(2, E) - mmq::q8_bytes(1, E);
    mmq::quantize_scatter(mlp_rows, ms->slot_dev, ms->src_dev, ms->xq, ex.gu_type, E, E, T, k, s);
    if (INKLING2MINI_GETENV("STRATA_INKLING2MINI_MOE_STAGECHK", "STRATA_INKLING_MOE_STAGECHK")) {   // the xq health after the scatter
        const size_t xq_rb = mmq::q8_bytes(2, E) - mmq::q8_bytes(1, E);   // the padded row stride
        std::vector<uint8_t> xq_row(xq_rb);
        if (!ck(cudaMemcpyAsync(xq_row.data(), (uint8_t*)ms->xq + (size_t) ms->slot_h[0] * xq_rb, xq_rb, cudaMemcpyDeviceToHost, s), "xqchk", err)) return false;
        if (!ck(cudaStreamSynchronize(s), "xqchk sync", err)) return false;
        // the q8_1_mmq block: check the d (scale) field for NaN
        const float* d_ptr = (const float*)(xq_row.data() + 64);   // after the 64 int8 qs
        std::fprintf(stderr, "  [xqchk] visit %lld slot0 %d: d[0] %.4f d[1] %.4f d[2] %.4f d[3] %.4f\n",
                     (long long) g_visits, ms->slot_h[0], d_ptr[0], d_ptr[1], d_ptr[2], d_ptr[3]);
    }
    static const bool dbg = INKLING2MINI_GETENV("STRATA_INKLING2MINI_MOE_CHUNK_DEBUG", "STRATA_INKLING_MOE_CHUNK_DEBUG") != nullptr;
    if (dbg) {
        // stage check: the scattered q8_1 row of route 0 must equal a direct quantization of its token
        const int i0 = 0, tk = ms->ids_h[0];
        std::vector<uint8_t> a(strata::kernels::native_q8_1_bytes(E)), b(strata::kernels::native_q8_1_bytes(E));
        const size_t row_b = mmq::q8_bytes(1, E);
        if (!ck(cudaMemcpyAsync(a.data(), ms->xq, a.size(), cudaMemcpyDeviceToHost, s), "dbg xq", err)) return false;
        strata::kernels::native_quantize_q8_1(mlp_rows + (size_t)(i0 / k) * E, b.data(), E, 1, s);
        ck(cudaStreamSynchronize(s), "dbg sync", err);
        std::printf("  [moe-chunk] xq row0 %s direct-quant (slot0=%d tok=%d)\n",
                    memcmp(a.data(), b.data(), a.size()) == 0 ? "==" : "!=", ms->slot_h[0], tk);
    }
    {
        // per-expert n=1 products: the n>1 grouped path still NaNs at some shapes (the test's part 5),
        // this form is the one the test proves bit-exact against the ungrouped product
        // grouped gu: one launch for all experts.  dst row = ids[row]: the identity table keeps
        // the expert-order rows situ/combine expect (row_expert_dev was the kernel's dst map by
        // mistake once - rows >= 128 then never got written).  Bisect with STRATA_INKLING_MOE_GU_GROUPED=0.
        static const bool gu_grouped = [] {
            const char* e = INKLING2MINI_GETENV("STRATA_INKLING2MINI_MOE_GU_GROUPED", "STRATA_INKLING_MOE_GU_GROUPED");
            return !e || e[0] != '0';
        }();
        if (INKLING2MINI_GETENV("STRATA_INKLING2MINI_MOE_XQCHK2", "STRATA_INKLING_MOE_XQCHK2")) {   // does the gu product corrupt xq?
            static std::vector<uint8_t> pre;
            const size_t rbytes = mmq::q8_bytes(2, E) - mmq::q8_bytes(1, E);
            pre.resize(rbytes);
            if (!ck(cudaMemcpyAsync(pre.data(), (const char*) ms->xq + (size_t) ms->slot_h[0] * rbytes, rbytes,
                                    cudaMemcpyDeviceToHost, s), "xq2 pre", err)) return false;
            if (!ck(cudaStreamSynchronize(s), "xq2 pre sync", err)) return false;
            mmq::Product pchk;
            pchk.w = ex.geo.blobs; pchk.type = ex.gu_type;
            pchk.w_rows = 2 * NFF; pchk.w_cols = E; pchk.expert_bytes = ex.geo.blob_bytes;
            pchk.n = ms->n_expert; pchk.xq = ms->xq; pchk.bounds = ms->bounds_dev; pchk.ids = ms->ident_dev;
            pchk.total_rows = routes; pchk.max_rows = std::max<int32_t>(1, 128);
            pchk.dst = ms->gu_out; pchk.ld_dst = 2 * NFF;
            mmq_ctx.run(pchk, s);
            std::vector<uint8_t> post(rbytes);
            if (!ck(cudaMemcpyAsync(post.data(), (const char*) ms->xq + (size_t) ms->slot_h[0] * rbytes, rbytes,
                                    cudaMemcpyDeviceToHost, s), "xq2 post", err)) return false;
            if (!ck(cudaStreamSynchronize(s), "xq2 post sync", err)) return false;
            std::printf("  [xq2] v%d slot0 %d: xq %s across the grouped gu product\n",
                        g_visits, ms->slot_h[0], pre == post ? "==" : "CHANGED");
        }
        if (gu_grouped) {
                       // it bit-exact per expert; bisect with STRATA_INKLING_MOE_GROUPED=0: the
                       // per-expert n=1 launches)
            // the true grouped product: one launch for all experts, the weight offset per row from
            // row_expert_dev (the scattered rows' expert).  The tab test's per-expert truth check
            // (prefill_mmq_tab_test, the STRATA_MMQ_TAB build) proves this form bit-exact against
            // the ungrouped product at every expert of every covered shape; measured 64 vs 89
            // ms/visit.  The per-expert form stays the fallback (STRATA_INKLING_MOE_GROUPED unset).
            const int32_t mr = ms->mr_h;
            mmq::Product p;
            p.w = ex.geo.blobs; p.type = ex.gu_type;
            p.w_rows = 2 * NFF; p.w_cols = E; p.expert_bytes = ex.geo.blob_bytes;
            p.n = ms->n_expert; p.xq = ms->xq; p.bounds = ms->bounds_dev; p.ids = ms->ident_dev;
            p.total_rows = routes; p.max_rows = std::max<int32_t>(1, mr);
            p.dst = ms->gu_out; p.ld_dst = 2 * NFF;
            p.force_fallback = true;   // the grouped ids form NaNs through the stream-k fixup

            if (mosub) cudaEventRecord(mev[1], s);
            mmq_ctx.run(p, s);
            if (mosub) cudaEventRecord(mev[2], s);
        } else         for (int e = 0; e < ms->n_expert; ++e) {
            const int32_t lo = host_tables ? ms->bounds_h[(size_t)e] : 0, hi = host_tables ? ms->bounds_h[(size_t)e + 1] : ms->mr_h;
            if (host_tables && hi <= lo) continue;
            mmq::Product p;
            p.w = ex.geo.blobs + (size_t) e * ex.geo.blob_bytes; p.type = ex.gu_type;
            p.w_rows = 2 * NFF; p.w_cols = E; p.expert_bytes = 0;
            p.n = 1; p.xq = ms->xq; p.bounds = ms->bounds_dev + e; p.ids = ms->ident_dev;
            p.total_rows = routes; p.max_rows = hi - lo;
            p.dst = ms->gu_out; p.ld_dst = 2 * NFF;
            mmq_ctx.run(p, s);
        }
        if (host_tables && INKLING2MINI_GETENV("STRATA_INKLING2MINI_MOE_GLUE", "STRATA_INKLING_MOE_GLUE")) {
            const int slot0 = ms->slot_h[0];   // route 0: the scatter and the gu row vs an ungrouped product
            const int e0 = ms->ids_h[0];
            static float* chk = nullptr;
            if (!chk && !ck(cudaMalloc(&chk, (size_t) routes * 2 * NFF * 4), "glue chk", err)) return false;
            {
                mmq::Product pc;
                pc.w = ex.geo.blobs + (size_t) e0 * ex.geo.blob_bytes; pc.type = ex.gu_type;
                pc.w_rows = 2 * NFF; pc.w_cols = E; pc.expert_bytes = ex.geo.blob_bytes;
                pc.n = 1; pc.xq = ms->xq; pc.bounds = ms->pair_dev; pc.ids = ms->ident_dev;
                pc.total_rows = routes; pc.max_rows = routes;
                pc.dst = chk; pc.ld_dst = 2 * NFF;
                const int32_t all[2] = {0, (int32_t) routes};
                if (!ck(cudaMemcpyAsync(ms->pair_dev, all, 8, cudaMemcpyHostToDevice, s), "glue pair", err)) return false;
                mmq_ctx.run(pc, s);
            }
            const size_t rb = mmq::q8_bytes(2, E) - mmq::q8_bytes(1, E);   // the padded row stride
            std::vector<uint8_t> xa(rb), xb(rb);
            static uint8_t* xb_dev = nullptr;
            if (!xb_dev && !ck(cudaMalloc(&xb_dev, rb), "glue xb", err)) return false;
            if (!ck(cudaMemcpyAsync(xa.data(), (const char*) ms->xq + (size_t) slot0 * rb, rb, cudaMemcpyDeviceToHost, s), "glue xq", err)) return false;
            // the same mmq quantize the scatter uses: the native q8_1 layout differs byte-wise
            int32_t tok_of_slot0 = 0;   // the token of slot0: walk the host slot table back
            for (long long i = 0; i < routes; ++i)
                if (ms->slot_h[(size_t)i] == slot0) { tok_of_slot0 = (int32_t)(i / k); break; }
            mmq::quantize(mlp_rows + (size_t) tok_of_slot0 * E, nullptr, xb_dev, ex.gu_type, E, E, 1, s);
            if (!ck(cudaMemcpyAsync(xb.data(), xb_dev, rb, cudaMemcpyDeviceToHost, s), "glue xb d2h", err)) return false;
            std::vector<float> ga(2 * NFF), gc(2 * NFF);
            if (!ck(cudaMemcpyAsync(ga.data(), ms->gu_out + (size_t) slot0 * 2 * NFF, 2 * NFF * 4, cudaMemcpyDeviceToHost, s), "glue ga", err)) return false;
            if (!ck(cudaMemcpyAsync(gc.data(), chk + (size_t) slot0 * 2 * NFF, 2 * NFF * 4, cudaMemcpyDeviceToHost, s), "glue gc", err)) return false;
            if (!ck(cudaStreamSynchronize(s), "glue sync", err)) return false;
            const bool xe = memcmp(xa.data(), xb.data(), rb) == 0;
            double dg = 0;
            long long ng = 0;
            for (int i = 0; i < 2 * NFF; ++i) {
                ng += std::isnan(ga[i]);
                if (!std::isnan(ga[i]) && !std::isnan(gc[i])) dg = std::max(dg, (double) std::fabs(ga[i] - gc[i]));
            }
            std::printf("  [glue] v%d route0 e=%d slot=%d: scatter %s, gu vs ungrouped max|diff| %.6f nan %lld\n",
                        g_visits, e0, slot0, xe ? "==" : "!=", dg, ng);
    {
        const uint32_t* ha = (const uint32_t*) xa.data(), *hb = (const uint32_t*) xb.data();
        {
        const _Float16* da = (const _Float16*)(xa.data() + rb - 36);
        const _Float16* db = (const _Float16*)(xb.data() + rb - 36);
        std::printf("  [glue-d] v%d slot=%d: xa d[last4] %.3f %.3f %.3f %.3f | xb %.3f %.3f %.3f %.3f\n",
                    g_visits, slot0, (float) da[0], (float) da[1], (float) da[2], (float) da[3],
                    (float) db[0], (float) db[1], (float) db[2], (float) db[3]);
    }
    std::printf("  [glue-dump] v%d route0 slot=%d rb=%zu: xa %08x %08x %08x %08x | xb %08x %08x %08x %08x\n",
                    g_visits, slot0, rb, ha[0], ha[1], ha[2], ha[3], hb[0], hb[1], hb[2], hb[3]);
    }
        }
    }
    if (dbg) {
        std::vector<float> g(2 * NFF);
        if (!ck(cudaMemcpyAsync(g.data(), ms->gu_out + (size_t)ms->slot_h[0] * 2 * NFF, 2 * NFF * 4, cudaMemcpyDeviceToHost, s), "dbg gu", err)) return false;
        ck(cudaStreamSynchronize(s), "dbg sync", err);
        double sm = 0; for (float x : g) sm += (double)x * x;
        std::printf("  [moe-chunk] gu_out row0 rms %.4f first %.4f %.4f %.4f %.4f\n", std::sqrt(sm / (2 * NFF)), g[0], g[1], g[NFF], g[NFF + 1]);
    }
    {
        ink2_situ_scale_rows_kernel<<<(unsigned)routes, 256, 0, s>>>(ms->gu_out, ms->row_expert_dev, ex.tails_dev, ms->h, NFF);
    }
    if (mosub) cudaEventRecord(mev[6], s);
    mmq::quantize(ms->h, nullptr, ms->hq, ex.d_type, NFF, NFF, routes, s);
    if (mosub) cudaEventRecord(mev[3], s);
    {
        // the gu per-expert n=1 and the down per-expert n=1: the grouped n=128 form measured
        // faster (64 vs 89 ms/visit) but NaNs end-to-end even at the down shape [E, NFF] (the
        // grouped-ids kernel bug is not shape-gated the way the test suggested). Parked until
        // the kernel bug is fixed.
        // grouped down: one launch for all experts (outputs stay in expert order: the combine reads
        // them by slot).  Bisect with STRATA_INKLING_MOE_DOWN_GROUPED=0.
        static const bool down_grouped = [] {
            const char* e = INKLING2MINI_GETENV("STRATA_INKLING2MINI_MOE_DOWN_GROUPED", "STRATA_INKLING_MOE_DOWN_GROUPED");
            return !e || e[0] != '0';
        }();
        const size_t hq_row = mmq::q8_bytes(1, NFF);
        // DOWNDST=1: the down product into a fresh plane instead of the gu_out reuse (the bisect:
        // is the dst-overlap the trigger, or the inputs?), copied back before the combine
        static float* dm_alt = nullptr;
        if (!dm_alt && INKLING2MINI_GETENV("STRATA_INKLING2MINI_MOE_DOWNDST", "STRATA_INKLING_MOE_DOWNDST")) {
            if (!ck(cudaMalloc(&dm_alt, (size_t) routes * E * 4 + 1024), "dm alt", err)) return false;
        }
        float* dm_dst = dm_alt ? dm_alt : ms->gu_out;
        if (dm_alt && !ck(cudaMemsetAsync(dm_alt, 0, (size_t) routes * E * 4, s), "dm alt zero", err)) return false;
        if (down_grouped && mmq::fits(ex.d_type, E)) {
            const int32_t mr_d = ms->mr_h;
            mmq::Product pd;
            pd.w = ex.geo.blobs + ex.geo.down_off; pd.type = ex.d_type;
            pd.w_rows = E; pd.w_cols = NFF; pd.expert_bytes = ex.geo.blob_bytes;
            pd.n = ms->n_expert; pd.xq = ms->hq; pd.bounds = ms->bounds_dev; pd.ids = ms->ident_dev;
            pd.total_rows = routes; pd.max_rows = std::max<int32_t>(1, mr_d);
            pd.force_fallback = true;   // the same stream-k avoidance for the down product

            pd.dst = dm_dst;   // the gu rows are dead after situ: the down product reuses the plane
            pd.ld_dst = E;
            mmq_ctx.run(pd, s);
            if (mosub) cudaEventRecord(mev[4], s);
            if (dm_alt && !ck(cudaMemcpyAsync(ms->gu_out, dm_alt, (size_t) routes * E * 4, cudaMemcpyDeviceToDevice, s), "dm copyback", err)) return false;
            // DOWNRERUN=1: a second identical product from a fresh D2D copy of hq into a fresh dst;
            // NaN here too => the inputs genuinely poison the kernel in this context
            // DOWNFRESH=1: the same but ALL buffers fresh D2D copies (slots image too): content vs address
            if (INKLING2MINI_GETENV("STRATA_INKLING2MINI_MOE_HQSCAN", "STRATA_INKLING_MOE_HQSCAN")) {   // the hq scale fields: inf/NaN halves + the rows that carry them
                const size_t hqb = strata::prefill::mmq::q8_bytes(routes, NFF);
                std::vector<uint8_t> hqb2(hqb);
                if (!ck(cudaMemcpyAsync(hqb2.data(), ms->hq, hqb, cudaMemcpyDeviceToHost, s), "hqscan", err)) return false;
                if (!ck(cudaStreamSynchronize(s), "hqscan sync", err)) return false;
                const int nblocks = (int) ((strata::prefill::mmq::q8_bytes(2, NFF) - strata::prefill::mmq::q8_bytes(1, NFF)) / 144);   // the padded row's MMQ-block count
                long long bad_d = 0, inf_d = 0, nan_d = 0;
                int first_bad_row = -1, first_bad_blk = -1;
                for (int blk = 0; blk < nblocks; ++blk) {
                    for (int r = 0; r < routes; ++r) {
                        // the transposed layout: block-major, 144-B records (16 B scales FIRST, then 128 B qs);
                        // D4 (Q8_0's layout): 4 float scales per 128-value block at record offset 0
                        const size_t rec = (size_t) blk * routes + r;
                        const uint8_t* p = hqb2.data() + rec * 144;
                        for (int k = 0; k < 4; ++k) {
                            float d;
                            std::memcpy(&d, p + 4 * k, 4);
                            if (std::isnan(d) || std::isinf(d)) {
                                ++bad_d;
                                if (std::isinf(d)) ++inf_d; else ++nan_d;
                                if (first_bad_row < 0) { first_bad_row = r; first_bad_blk = blk; }
                            }
                        }
                    }
                }
                std::printf("  [hqscan] blocks=%d routes=%lld: d4 scales nan/inf: %lld (inf %lld, nan %lld), first row %d blk %d\n",
                            nblocks, routes, bad_d, inf_d, nan_d, first_bad_row, first_bad_blk);
            }
            static float* hq_copy = nullptr;
            static float* dm_alt2 = nullptr;
            static uint8_t* slots_copy = nullptr;
            static int32_t* ident_copy = nullptr;
            static int32_t* bounds_copy = nullptr;
            static bool fresh_init = false;
            const bool fresh = INKLING2MINI_GETENV("STRATA_INKLING2MINI_MOE_DOWNFRESH", "STRATA_INKLING_MOE_DOWNFRESH") != nullptr;
            if (INKLING2MINI_GETENV("STRATA_INKLING2MINI_MOE_DOWNRERUN", "STRATA_INKLING_MOE_DOWNRERUN") || fresh) {
                if (!hq_copy) {
                    if (!ck(cudaMalloc(&hq_copy, strata::prefill::mmq::q8_bytes(routes, NFF) + 165632 + 1024), "hq copy", err)) return false;
                    if (!ck(cudaMalloc(&dm_alt2, (size_t) routes * E * 4 + 1024), "dm alt2", err)) return false;
                    if (!ck(cudaMalloc(&ident_copy, ((size_t) routes + 2176) * 4), "ident copy", err)) return false;
                    if (!ck(cudaMalloc(&bounds_copy, (ms->n_expert + 1) * 4), "bounds copy", err)) return false;
                }
                if (fresh && !fresh_init && INKLING2MINI_GETENV("STRATA_INKLING2MINI_MOE_DOWNFRESH_SLOTS", "STRATA_INKLING_MOE_DOWNFRESH_SLOTS")) {
                    fresh_init = true;
                    if (!ck(cudaMalloc(&slots_copy, (size_t) ms->n_expert * ex.geo.blob_bytes), "slots copy", err)) return false;
                    if (!ck(cudaMemcpyAsync(slots_copy, ex.geo.blobs, (size_t) ms->n_expert * ex.geo.blob_bytes, cudaMemcpyDeviceToDevice, s), "slots copy", err)) return false;
                }
                const size_t hqb = strata::prefill::mmq::q8_bytes(routes, NFF);
                if (!ck(cudaMemcpyAsync(hq_copy, ms->hq, hqb, cudaMemcpyDeviceToDevice, s), "hq copy", err)) return false;
                if (!ck(cudaMemcpyAsync(ident_copy, ms->ident_dev, ((size_t) routes + 2176) * 4, cudaMemcpyDeviceToDevice, s), "ident copy", err)) return false;
                if (!ck(cudaMemcpyAsync(bounds_copy, ms->bounds_dev, (ms->n_expert + 1) * 4, cudaMemcpyDeviceToDevice, s), "bounds copy", err)) return false;
                if (!ck(cudaMemsetAsync(dm_alt2, 0, (size_t) routes * E * 4, s), "dm alt2 zero", err)) return false;
                mmq::Product p2 = pd;
                p2.xq = hq_copy;
                p2.dst = dm_alt2;
                p2.ids = ident_copy;
                p2.bounds = bounds_copy;
                if (slots_copy) p2.w = slots_copy + ex.geo.down_off;
                mmq_ctx.run(p2, s);
                std::vector<float> col2((size_t) routes);
                if (!ck(cudaMemcpy2DAsync(col2.data(), 4, (const char*)dm_alt2 + (E - 1) * 4, E * 4, 4, (size_t) routes,
                                          cudaMemcpyDeviceToHost, s), "dm2 col", err)) return false;
                if (!ck(cudaStreamSynchronize(s), "dm2 sync", err)) return false;
                long long cnan2 = 0;
                for (long long r = 0; r < routes; ++r) cnan2 += std::isnan(col2[(size_t) r]);
                {   // the first NaN row's FULL column range + total NaNs in that row
                    std::vector<float> row0(E);
                    int first_nan_row = -1;
                    for (long long r = 0; r < routes && first_nan_row < 0; ++r) first_nan_row = std::isnan(col2[(size_t) r]) ? (int) r : -1;
                    if (first_nan_row >= 0) {
                        if (!ck(cudaMemcpyAsync(row0.data(), (const char*)dm_alt2 + (size_t) first_nan_row * E * 4, E * 4, cudaMemcpyDeviceToHost, s), "dm2 row", err)) return false;
                        if (!ck(cudaStreamSynchronize(s), "dm2 row sync", err)) return false;
                        int rnan = 0, rlo = -1, rhi = -1;
                        for (int c = 0; c < E; ++c)
                            if (std::isnan(row0[(size_t) c])) { ++rnan; if (rlo < 0) rlo = c; rhi = c; }
                        std::printf("  [rerun] dm col2303: %lld nan%s | row %d: %d nan, cols %d..%d\n", cnan2, fresh ? " (fresh slots)" : "", first_nan_row, rnan, rlo, rhi);
                    } else
                        std::printf("  [rerun] dm col2303: %lld nan%s\n", cnan2, fresh ? " (fresh slots)" : "");
                }
            }
        } else for (int e = 0; e < ms->n_expert; ++e) {
            const int32_t lo = host_tables ? ms->bounds_h[(size_t)e] : 0, hi = host_tables ? ms->bounds_h[(size_t)e + 1] : ms->mr_h;
            if (hi <= lo) continue;
            mmq::Product p;
            p.w = ex.geo.blobs + ex.geo.down_off + (size_t) e * ex.geo.blob_bytes; p.type = ex.d_type;
            p.w_rows = E; p.w_cols = NFF; p.expert_bytes = 0;
            p.n = 1; p.xq = ms->hq; p.bounds = ms->bounds_dev + e; p.ids = ms->ident_dev;
            p.total_rows = routes; p.max_rows = hi - lo;
            p.dst = ms->gu_out;   // the same reuse on the per-expert path
            p.ld_dst = E;
            mmq_ctx.run(p, s);
        }
    }
    {
        const dim3 grid((E + 255) / 256, (unsigned)T);
        ink2_combine_rows_kernel<<<grid, 256, 0, s>>>(ms->gu_out, ms->slot_dev, weights_rows, ms->row_expert_dev,
                                                      ex.tails_dev, out_rows, k, E);
    }
    if (mosub) {
        cudaEventRecord(mev[5], s);
        cudaEventSynchronize(mev[5]);
        float p0 = 0, gu = 0, st = 0, sq = 0, dn = 0, cb = 0;
        cudaEventElapsedTime(&p0, mev[0], mev[1]);
        cudaEventElapsedTime(&gu, mev[1], mev[2]);
        cudaEventElapsedTime(&st, mev[2], mev[6]);
        cudaEventElapsedTime(&sq, mev[6], mev[3]);
        cudaEventElapsedTime(&dn, mev[3], mev[4]);
        cudaEventElapsedTime(&cb, mev[4], mev[5]);
        std::fprintf(stderr, "[moesub] prep %.3f gu %.3f situ %.3f hq %.3f down %.3f combine %.3f\n", p0, gu, st, sq, dn, cb);
    }
    // the grouped form's outputs must be complete before the next visit's host-side reads: without
    // a sync here the next visit's router saw NaN cascades (the probe syncs had masked it)
    if (INKLING2MINI_GETENV("STRATA_INKLING2MINI_MOE_DRAIN", "STRATA_INKLING_MOE_DRAIN")) {   // the pre-port per-visit drain (the walk syncs per chunk anyway)
        if (!ck(cudaStreamSynchronize(s), "chunk moe drain", err)) return false;
    }
    // The in-process repro attempts abort the walk with a glibc heap corruption ("double free or
    // corruption (out)") the moment a second mmq::Context (or an n=1-with-ids Product) runs inside
    // this call - the ggml backend context lifecycle is the suspect. The bisect needs a STANDALONE
    // test binary (its own process): scatter the rows, run Product n=128 once vs n=1 per expert on
    // the same bytes, compare. Kept out of the walk on purpose.
    if (INKLING2MINI_GETENV("STRATA_INKLING2MINI_MOE_STAGECHK", "STRATA_INKLING_MOE_STAGECHK")) {
        const size_t r0 = (size_t)ms->slot_h[0] ;
        std::vector<float> sx(E), sg(2 * NFF), sh(NFF), sd(E);
        if (!ck(cudaMemcpy(sx.data(), ms->xq, 4, cudaMemcpyDeviceToHost), "p1", err)) return false;   // touch xq
        if (!ck(cudaMemcpy(sg.data(), ms->gu_out + r0 * 2 * NFF, 2 * NFF * 4, cudaMemcpyDeviceToHost), "p2", err)) return false;
        if (!ck(cudaMemcpy(sh.data(), ms->h + r0 * NFF, NFF * 4, cudaMemcpyDeviceToHost), "p3", err)) return false;
        if (!ck(cudaMemcpy(sd.data(), ms->gu_out + r0 * E, E * 4, cudaMemcpyDeviceToHost), "p4", err)) return false;
        auto st = [](const std::vector<float>& v) { double m = 0; int nan = 0; for (float x : v) { if (std::isnan(x)) ++nan; m = std::max(m, (double)std::fabs(x)); } return std::to_string(nan) + " nan, max " + std::to_string(m).substr(0, 6); };
        std::printf("  [stage] slot0=%d gu: %s | h: %s | dm: %s\n", (int)r0, st(sg).c_str(), st(sh).c_str(), st(sd).c_str());
        {   // the down product's LAST weight row (dm col E-1) across all slots: which experts' row-2303 dots NaN
            std::vector<float> col((size_t) routes);
            if (!ck(cudaMemcpy2DAsync(col.data(), 4, (const char*)ms->gu_out + (E - 1) * 4, E * 4, 4, (size_t) routes,
                                      cudaMemcpyDeviceToHost, s), "dm col", err)) return false;
            if (!ck(cudaStreamSynchronize(s), "dm col sync", err)) return false;
            long long cnan = 0; int cfirst = -1, cexp = -1;
            for (long long r = 0; r < routes; ++r)
                if (std::isnan(col[(size_t) r])) { ++cnan; if (cfirst < 0) { cfirst = (int) r; cexp = ms->rexp_h.empty() ? -1 : ms->rexp_h[(size_t) r]; } }
            std::printf("  [stage] dm col2303: %lld nan, first slot %d (expert %d)\n", cnan, cfirst, cexp);
            {   // raw bits of the first NaN cell + its neighbors
                uint32_t bits = 0;
                if (!ck(cudaMemcpy(&bits, (const char*)ms->gu_out + ((size_t) cfirst * E + (E - 1)) * 4, 4, cudaMemcpyDeviceToHost), "dm bits", err)) return false;
                std::vector<uint32_t> nb(6);
                for (int k = 0; k < 6; ++k) {   // cols 2298..2303 of the same row
                    if (!ck(cudaMemcpy(&nb[(size_t) k], (const char*)ms->gu_out + ((size_t) cfirst * E + (E - 6 + k)) * 4, 4, cudaMemcpyDeviceToHost), "dm nb", err)) return false;
                }
                std::printf("  [stage] dm[%d][2298..2303] bits: %08x %08x %08x %08x %08x %08x\n", cfirst,
                            nb[0], nb[1], nb[2], nb[3], nb[4], nb[5]);
            }
            if (!ms->bounds_h.empty() && ms->bounds_h[1] >= 0) {   // per-expert NaN counts + bounds (host tables)
                std::string per;
                for (int e = 0; e + 1 < (int) ms->bounds_h.size(); ++e) {
                    long long enan = 0;
                    for (int r = ms->bounds_h[(size_t) e]; r < ms->bounds_h[(size_t) e + 1]; ++r)
                        enan += std::isnan(col[(size_t) r]);
                    const int cd = ms->bounds_h[(size_t) e + 1] - ms->bounds_h[(size_t) e];
                    if (enan > 0) per += " e" + std::to_string(e) + ":" + std::to_string(enan) + "/" + std::to_string(cd);
                }
                std::printf("  [stage] per-expert: %s\n", per.c_str());
            }
        }
    }
    if (INKLING2MINI_GETENV("STRATA_INKLING2MINI_MOE_NANHUNT", "STRATA_INKLING_MOE_NANHUNT")) {   // first NaN row: which stage, which route
        static std::vector<float> hx((size_t)routes * NFF), dm_(routes * E);
        const int row0 = ms->slot_h.empty() ? -1 : ms->slot_h[0];
        // scan h rows for the first NaN
        if (!ck(cudaMemcpyAsync(hx.data(), ms->h, hx.size() * 4, cudaMemcpyDeviceToHost, s), "hunt h", err)) return false;
        if (!ck(cudaStreamSynchronize(s), "hunt sync", err)) return false;
        int nbad = 0; long long first_h = -1;
        for (long long r = 0; r < routes && nbad < 3; ++r) {
            bool bad = false;
            for (int j = 0; j < NFF; ++j) if (std::isnan(hx[(size_t)r * NFF + j])) { bad = true; break; }
            if (bad) {
                ++nbad;
                if (first_h < 0) first_h = r;
            }
        }
        if (first_h >= 0) {
            const int r0 = (int)first_h;
            (void)row0;
            // the token and route of that row: find the route i with slot[i] == r0 (only scan the token-major table on host: ids_h)
            int tok = -1, kth = -1;
            for (int i = 0; i < (int)routes; ++i)
                if (ms->slot_h[(size_t)i] == r0) { tok = i / k; kth = i % k; break; }
            {
                const int exid = ms->rexp_h.empty() ? -1 : ms->rexp_h[(size_t)r0];
                const auto gprobe = [&]() -> double {
                    std::vector<float> gr(2 * NFF);
                    if (!ck(cudaMemcpyAsync(gr.data(), (const char*)ms->gu_out + (size_t)r0 * 2 * NFF, 2 * NFF * 4,
                                            cudaMemcpyDeviceToHost, s), "hunt gu", err)) return 0.0;
                    if (!ck(cudaStreamSynchronize(s), "hunt gu sync", err)) return 0.0;
                    int ng = 0; int j1 = -1;
                    double m = 0;
                    for (int j = 0; j < NFF; ++j) {
                        const float a = gr[j], b = gr[NFF + j];
                        const bool bad = std::isnan(a) || std::isnan(b) || std::isnan(hx[(size_t)r0 * NFF + j] * 0.f + gr[j] * 0.f);
                        if (std::isnan(a)) { ++ng; if (j1 < 0) j1 = j; }
                        if (std::isnan(b)) { ++ng; if (j1 < 0) j1 = NFF + j; }
                        if (!std::isnan(a)) m = std::max(m, (double)std::fabs(a));
                        if (!std::isnan(b)) m = std::max(m, (double)std::fabs(b));
                    }
                    std::fprintf(stderr, "    [hunt] gu row r0=%d: nan %d first_nan_col %d (h gate %.3e up %.3e | gu absmax %.3e)\n",
                                 r0, ng, j1,
                                 j1 >= 0 ? (double)hx[(size_t)r0 * NFF + (j1 % NFF)] : 0.0,
                                 j1 >= NFF ? (double)hx[(size_t)r0 * NFF + (j1 % NFF)] : 0.0, m);
                    return m;
                }();
                {
                    const int ex4 = ms->rexp_h.empty() ? -1 : ms->rexp_h[(size_t)r0];
                    std::vector<float> tl(4);
                    if (!ck(cudaMemcpyAsync(tl.data(), (const char*)ex.tails_dev + (size_t)ex4 * 16, 16,
                                            cudaMemcpyDeviceToHost, s), "hunt tails", err)) return false;
                    if (!ck(cudaStreamSynchronize(s), "hunt tails sync", err)) return false;
                    {   // the input side: the xq row's scales and the token's raw floats
                        const int sl0 = ms->slot_h.empty() ? -1 : ms->slot_h[0];
                        int tok0 = -1;
                        for (int i = 0; i < (int)ms->slot_h.size(); ++i)
                            if (ms->slot_h[(size_t)i] == sl0) { tok0 = i / k; break; }
                        std::vector<uint8_t> xr(ms->rb_h);
                        std::vector<float> fr(E);
                        if (!ck(cudaMemcpyAsync(xr.data(), (const char*)ms->xq + (size_t)sl0 * ms->rb_h, ms->rb_h,
                                                cudaMemcpyDeviceToHost, s), "hunt xq", err)) return false;
                        if (!ck(cudaMemcpyAsync(fr.data(), mlp_rows + (size_t)tok0 * E, E * 4,
                                                cudaMemcpyDeviceToHost, s), "hunt tok", err)) return false;
                        if (!ck(cudaStreamSynchronize(s), "hunt in sync", err)) return false;
                        uint16_t d16, s16;
                        std::memcpy(&d16, xr.data() + ms->rb_h - 4, 2);
                        std::memcpy(&s16, xr.data() + ms->rb_h - 2, 2);
                        auto f16 = [](uint16_t h) { const uint32_t b = (uint32_t)(h & 0x8000) << 16 |
                                            ((h & 0x7c00) + 0x1c000) << 13 | (h & 0x3ff) << 13; float f; std::memcpy(&f, &b, 4); return f; };
                        std::fprintf(stderr, "    [hunt] tok %d row: %g %g %g %g | xq d %g s %g\n",
                                     tok0, fr[0], fr[1], fr[2], fr[3], f16(d16), f16(s16));
                    }
                    uint32_t bits = 0;
                    std::memcpy(&bits, &hx[(size_t)r0 * NFF], 4);
                    int jj = -1;
                    for (int j = 0; j < NFF; ++j)
                        if (std::isnan(hx[(size_t)r0 * NFF + j])) { jj = j; break; }
                    const float hnan = jj >= 0 ? hx[(size_t)r0 * NFF + jj] : hx[(size_t)r0 * NFF];
                    std::memcpy(&bits, &hnan, 4);
                    std::fprintf(stderr, "    [hunt] tails[%d]: %.4f %.4f %.4f %.4f | h[%d] bits %08x (%.4g)\n",
                                 ex4, tl[0], tl[1], tl[2], tl[3], jj, bits, hnan);
                }
                (void)gprobe;
            }
            std::printf("  [hunt] v%d first nan h row %d (token %d kth %d, expert %d) bad_rows %d\n",
                        g_visits, r0, tok, kth, ms->rexp_h.empty() ? -1 : ms->rexp_h[(size_t)r0], nbad);
        }
        if (INKLING2MINI_GETENV("STRATA_INKLING2MINI_MOE_NANHUNT", "STRATA_INKLING_MOE_NANHUNT") && first_h < 0)
            std::printf("  [hunt] v%d h clean\n", g_visits);
    }
    if (INKLING2MINI_GETENV("STRATA_INKLING2MINI_MOE_DUMPBISECT", "STRATA_INKLING_MOE_DUMPBISECT")) {   // the repro replay dump: bounds + hq of the first grouped visit
        static int dumped = 0;
        if (dumped == 0 && ms->bounds_h.size() == (size_t) ms->n_expert + 1) {
            dumped = 1;
            FILE* fb = std::fopen("/tmp/walk-bounds.bin", "wb");
            if (fb) { std::fwrite(ms->bounds_h.data(), 4, ms->bounds_h.size(), fb); std::fclose(fb); }
            const size_t hqb = strata::prefill::mmq::q8_bytes(routes, NFF);
            std::vector<uint8_t> hq(hqb);
            // the copy MUST ride the work stream (a legacy memcpy does not order against the
            // non-blocking stream: the dump would read the pre-quantize bytes - moe.cpp:287)
            if (ck(cudaMemcpyAsync(hq.data(), ms->hq, hqb, cudaMemcpyDeviceToHost, s), "hq dump", err) &&
                ck(cudaStreamSynchronize(s), "hq dump sync", err)) {
                FILE* fh = std::fopen("/tmp/walk-hq.bin", "wb");
                if (fh) { std::fwrite(hq.data(), 1, hqb, fh); std::fclose(fh); }
            }
            std::fprintf(stderr, "  [dump] bounds (%zu) + hq (%zu B) written for the repro replay\n", ms->bounds_h.size(), hqb);
            {   // the staged slots' bytes vs the pack file: slots 0/50/95 (the NaN experts' down region + pad)
                const size_t span = ex.geo.blob_bytes + 4096;   // blob + tail + pad, plus slack
                std::vector<uint8_t> slotbuf(span);
                for (int e : {0, 50, 95}) {
                    if (!ck(cudaMemcpyAsync(slotbuf.data(), ex.geo.blobs + (size_t) e * ex.geo.blob_bytes, span, cudaMemcpyDeviceToHost, s), "slot dump", err)) return false;
                    if (!ck(cudaStreamSynchronize(s), "slot dump sync", err)) return false;
                    char path[64];
                    std::snprintf(path, sizeof path, "/tmp/walk-slot%d.bin", e);
                    FILE* fs = std::fopen(path, "wb");
                    if (fs) { std::fwrite(slotbuf.data(), 1, span, fs); std::fclose(fs); }
                }
                std::fprintf(stderr, "  [dump] staged slots 0/50/95 (%zu B each) written\n", span);
            }
        }
    }
    return ck(cudaGetLastError(), "chunk moe", err);
}

/// STRATA_INKLING_TIMING=1: the expert launches' GPU time per token (the four stages), against the token time.
int32_t moe_chunk_route(const MoeChunkScratch* m, int64_t route) {
    return m && route >= 0 && route < (int64_t) m->ids_h.size() ? m->ids_h[(size_t) route] : -1;
}

bool moe_chunk_check_guards(MoeChunkScratch* m, int* which, const char** name, void* stream, std::string& err) {
    unsigned int host[256];
    for (int i = 0; i < 4; ++i) {
        if (!ck(cudaMemcpyAsync(host, m->guards[i], 1024, cudaMemcpyDeviceToHost, (cudaStream_t)stream), "guard d2h", err)) return false;
        if (!ck(cudaStreamSynchronize((cudaStream_t)stream), "guard sync", err)) return false;
        bool bad = false;
        for (int j = 0; j < 256; ++j) if (host[j] != 0xABABABABu) { bad = true; break; }
        if (bad) { *which = i; *name = m->guard_names[i]; return false; }
    }
    *which = -1;
    return true;
}

void moe_timing_report(double token_ms, int tokens) {
    if (!g_timing || tokens == 0) return;
    if (g_visits == 0) {   // a captured graph records no events: the token time and the stream span only
        std::printf("  TIMING: per token %.1f ms (last token on the stream %.1f ms) | experts: not timed under graph capture (STRATA_INKLING_NO_GRAPH=1)\n",
                    token_ms / tokens, forward_stream_ms());
        return;
    }
    static const char* names[kStages] = {"quant x", "gate/up", "quant h", "down"};
    double total = 0;
    const int n_visits = std::min(g_visits, kMaxVisits);
    for (int v = 0; v < n_visits; ++v)
        for (int s = 0; s < kStages; ++s) {
            float ms = 0;
            cudaEventElapsedTime(&ms, g_ev[(2 * kStages) * v + 2 * s], g_ev[(2 * kStages) * v + 2 * s + 1]);
            g_ms[s] += ms;
        }
    for (int s = 0; s < kStages; ++s) total += g_ms[s];
    const double per_tok = total * 48.0 / n_visits;   // the experts' share of ONE token
    std::printf("  TIMING: per token %.1f ms (last token on the stream %.1f ms) | experts %.1f ms (%s) | rest of the chain %.1f ms  [%d tokens; %d visits of the last one timed]\n",
                token_ms / tokens, forward_stream_ms(), per_tok,
                [&] { std::string t; char b[64]; for (int s = 0; s < kStages; ++s) { std::snprintf(b, 64, "%s %s %.1f", s ? "+" : "", names[s], g_ms[s] / tokens); t += b; } return t; }().c_str(),
                token_ms / tokens - per_tok, tokens, n_visits);
    g_visits = 0;
    for (double& m : g_ms) m = 0;
}

}  // namespace strata::inkling2

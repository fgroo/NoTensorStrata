// src/inkling2mini/dspark_hook.cpp - M3c-3: the hook's host state + the CPU reference of the Markov
// recurrence. Device kernels follow in dspark_kernels.cu (M3c-4); everything here is CPU-side.

#include "strata/inkling2/dspark_hook.hpp"

#include <cmath>
#include <cstring>

namespace strata::inkling2 {

namespace {
float bf16_to_f32(uint16_t h) {
    uint32_t f = (uint32_t) h << 16;
    float v;
    std::memcpy(&v, &f, 4);
    return v;
}
} // namespace

void dspark_markov_step_host(const float* ctx_h, const float* ctx_f, const float* bias,
                             const uint16_t* w_sp, const uint16_t* w1_row_bf16,
                             const float* state_in, float* state_out, float* latent) {
    // xs = [state (rank); w1_row dequantized (rank)], exactly the kernel's shared buffer.
    float xs[2 * kDsRank];
    for (int i = 0; i < kDsRank; ++i) {
        xs[i] = state_in[i];
        xs[kDsRank + i] = bf16_to_f32(w1_row_bf16[i]);
    }
    for (int j = 0; j < kDsRank; ++j) {
        float raw[3];
        for (int g = 0; g < 3; ++g) {
            const int o = g * kDsRank + j;
            // The w_sp row as BF16 pairs: uint32 k's high half weights xs[2k], its low half
            // xs[2k + 1] (markov_step_stage's __uint_as_float(u << 16) / (u & 0xffff0000u)).
            const uint32_t* row = reinterpret_cast<const uint32_t*>(w_sp + (size_t) o * 2 * kDsRank);
            float acc = 0.f;
            for (int k = 0; k < kDsRank; ++k) {
                const uint32_t u = row[k];
                acc += bf16_to_f32((uint16_t) (u >> 16)) * xs[2 * k] +
                       bf16_to_f32((uint16_t) (u & 0xFFFFu)) * xs[2 * k + 1];
            }
            raw[g] = acc + ctx_h[o] + ctx_f[o] + bias[o];
        }
        const float gate = 1.f / (1.f + std::exp(-raw[0]));
        state_out[j] = gate * xs[j] + (1.f - gate) * std::tanh(raw[1]);
        latent[j] = std::tanh(raw[2]);
    }
}

bool DsparkHookState::init(int64_t context, int tap_rows, std::string& err) {
    if (context <= 0 || tap_rows <= 0) { err = "dspark hook: context and tap_rows must be positive"; return false; }
    context_ = context;
    tap_rows_ = tap_rows;
    lo_ = hi_ = 0;
    // The census pattern [True, False, True]: layers 0 and 2 ring at the 1024 window, layer 1 full.
    caches_.resize(kDsLayers);
    const bool swa[kDsLayers] = {true, false, true};
    for (int l = 0; l < kDsLayers; ++l) {
        caches_[l].ring = swa[l];
        caches_[l].cap = swa[l] ? 1024 : context;
    }
    tap_.assign((size_t) kDsTargets * tap_rows_ * kDsWidth, 0.f);
    return true;
}

void DsparkHookState::note(int64_t pos0, int rows) {
    // Basalt's record: one committed range; a gap or a jump back restarts the record at this run.
    if (pos0 > hi_ || pos0 + rows < lo_) lo_ = pos0;
    else lo_ = std::min(lo_, pos0);
    hi_ = pos0 + rows;
}

// ---- the device-side tap capture ----------------------------------------------------------------------------------------

bool DsparkTapCapture::init(int tap_rows_, int n_visits_, strata::core::PoolDeviceOps* device_ops, std::string& err) {
    if (tap_rows_ <= 0 || !device_ops) { err = "dspark tap: tap_rows and device ops required"; return false; }
    tap_dev = (float*) device_ops->device_alloc((size_t) kDsTargets * tap_rows_ * kDsWidth * 4);
    if (!tap_dev) { err = "dspark tap: device alloc failed"; return false; }
    ops = device_ops;
    tap_rows = tap_rows_;
    n_visits_marker = n_visits_;
    filled = 0;
    return true;
}

void DsparkTapCapture::free(strata::core::PoolDeviceOps* device_ops) {
    if (device_ops && tap_dev) device_ops->device_free((uint8_t*) tap_dev);
    tap_dev = nullptr;
    ops = nullptr;
    tap_rows = 0;
    filled = 0;
}

void DsparkTapCapture::hook(void* ctx, int visit, const float* row_dev, int pos, void* stream) {
    DsparkTapCapture* self = (DsparkTapCapture*) ctx;
    if (!self || !self->tap_dev || !self->ops) return;
    int slot = dspark_slot_of_visit(visit);
    if (slot < 0 && visit == self->n_visits_marker) slot = 3;  // the final normed state
    if (slot < 0) return;
    const int64_t row = ((int64_t) pos % self->tap_rows + self->tap_rows) % self->tap_rows;
    // D2D on the forward's stream: the row pointer is only valid for this call
    self->ops->device_copy_async((uint8_t*) (self->tap_dev + (size_t) slot * self->tap_rows * kDsWidth + (size_t) row * kDsWidth),
                                 (const uint8_t*) row_dev, (size_t) kDsWidth * 4, stream);
    ++self->filled;
}

} // namespace strata::inkling2

// engine/include/strata/core/rad_qwen4_loader.hpp
// End-to-end Radiance (.rad) loader for Qwen4-35B-A3B (Stage 2c/3, ZERO WMMA):
//   - RadDenseRuntime: populates WeightTable directly from RadWeightSource (BF16/F32/F16/FP8-HC
//     widened dense arena + native MAD-IQR u5 trellis + IQ8R-128 GPU descriptors).
//   - RadExpertSource: lock-free lazy repacker over routed u4 trellis experts (drops 64 KiB LUTs,
//     1.512 MiB/expert slab) feeding Strata's VRAM ExpertCache and CPU miss pool.
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "strata/artifact/rad_source.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/pinned.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/rad_native_types.hpp"

namespace strata::core {

class RadDenseRuntime {
public:
    RadDenseRuntime() = default;
    ~RadDenseRuntime();
    RadDenseRuntime(const RadDenseRuntime&) = delete;
    RadDenseRuntime& operator=(const RadDenseRuntime&) = delete;

    // Load all dense trunk weights (layers 0..g.n_layers-1 + output_hc + ple) into VRAM
    // and populate `wt`. Applies the exact HF/GGUF wadd convention from pack metadata.
    bool load(const strata::artifact::RadWeightSource& rad, const ModelGeometry& g,
              WeightTable& wt, std::string& err);

    void unload();

    uint64_t arena_bytes() const { return arena_bytes_; }
    uint64_t native_bytes() const { return native_bytes_; }
    size_t native_count() const { return trellis_descs_.size() + iq8r_descs_.size(); }

    // Read blk.1.ple_{mult,vocab_sizes,offsets} from pack.rad into host arrays (if present).
    static bool read_ple_consts(const strata::artifact::RadWeightSource& rad,
                                std::vector<uint64_t>& mult,
                                std::vector<uint64_t>& vocab_sizes,
                                std::vector<uint64_t>& offsets,
                                std::string& err);

private:
    void* dense_arena_ = nullptr;
    uint64_t arena_bytes_ = 0;
    void* q8_1_scratch_ = nullptr;
    uint64_t native_bytes_ = 0;
    std::vector<void*> device_allocs_;
    std::vector<std::unique_ptr<strata::kernels::RadTrellisLinearDesc>> trellis_descs_;
    std::vector<std::unique_ptr<strata::kernels::RadIq8rLinearDesc>> iq8r_descs_;
};

class RadExpertSource final : public ExpertSource {
public:
    RadExpertSource() = default;
    ~RadExpertSource() override;
    RadExpertSource(const RadExpertSource&) = delete;
    RadExpertSource& operator=(const RadExpertSource&) = delete;

    bool open(std::shared_ptr<strata::artifact::RadWeightSource> rad,
              int64_t n_layers, int64_t n_expert, int64_t n_embd, int64_t n_ff,
              std::string& err);
    void close();

    uint64_t blob_bytes(int64_t layer) const;
    const uint8_t* blob(int64_t layer, int64_t expert) override;
    bool copy_blob(int64_t layer, int64_t expert, uint8_t* dst) override;
    bool pinned(int64_t layer, int64_t expert) const override;
    const uint8_t* device_alias(int64_t layer, int64_t expert) const override;
    bool pcie_layer(int64_t layer) const override;
    int64_t reads() const override { return reads_.load(std::memory_order_relaxed); }

private:
    void ensure_repacked(int64_t layer, int64_t expert);

    std::shared_ptr<strata::artifact::RadWeightSource> rad_;
    int64_t n_layers_ = 0;
    int64_t n_expert_ = 0;
    int64_t n_embd_ = 0;
    int64_t n_ff_ = 0;
    uint64_t gu_bytes_ = 0;
    uint64_t down_bytes_ = 0;
    uint64_t slab_bytes_ = 0;
    std::vector<uint64_t> gu_idx_;
    std::vector<uint64_t> down_idx_;
    std::unique_ptr<PinnedArena> pinned_arena_;
    uint8_t* arena_ = nullptr;
    size_t arena_size_ = 0;
    int64_t registered_slices_ = 0;
    std::vector<const uint8_t*> dev_slices_;
    std::unique_ptr<std::atomic<uint8_t>[]> state_;  // 0=empty, 1=building, 2=ready
    std::atomic<int64_t> reads_{0};
};

}  // namespace strata::core

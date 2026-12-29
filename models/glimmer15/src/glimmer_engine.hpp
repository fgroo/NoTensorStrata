#pragma once
// engine/src/glimmer15/glimmer_engine.hpp - Inference engine interface for Muse-Glimmer 1.5 GGUF

#include "glimmer_model.hpp"
#include "glimmer_draft_policy.hpp"
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace strata::glimmer {

struct SampleOptions {
    float temperature = 0.0f;
    int top_k = 0;
    float top_p = 1.0f;
    float min_p = 0.0f;
    uint64_t seed = 0;
};

struct RunStats {
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int generated_tokens = 0;
    int rounds = 0;
    double setup_s = 0.0;
    double pp_s = 0.0;
    double decode_s = 0.0;
    double wall_s = 0.0;
    double tok_s = 0.0;
    // Draft bookkeeping (rung 1, 22.12.2026; always on - it changes no numerics).  Zero on the solo path (no --draft / --no-draft).
    // Qwen4's words (generate.cpp "drafts accepted a of b"): drafts_accepted = a, drafts_verified = b = sum over rounds of T-1.
    int64_t draft_rounds = 0;     // rounds that verified a draft window (= rounds - 1 on the draft path)
    int64_t window_rows = 0;      // sum of the verify window T over the draft rounds: the mean window = window_rows / draft_rounds
    int64_t drafts_verified = 0;  // draft rows offered to the target (T - 1 per round)
    int64_t drafts_accepted = 0;  // draft rows the target confirmed (a, 0..T-1 per round)
    int accept_hist[16] = {};     // rounds by accepted count a = 0..15
    int64_t slot_offered[15] = {};   // rounds in which draft row j was verified (j < T-1)
    int64_t slot_accepted[15] = {};  // rounds in which draft row j was accepted (j < a): slot_accepted[j] / slot_offered[j] per slot
    int64_t solo_rounds = 0;     // --draft-adaptive: solo steps taken on the draft path while the drafter was paused
    int64_t draft_pauses = 0;    // --draft-adaptive: the times the drafter was paused (EMA(accepted) < min_acc)
    double tau() const { return draft_rounds > 0 ? static_cast<double>(drafts_accepted) / static_cast<double>(draft_rounds) : 0.0; }
    double mean_window() const { return draft_rounds > 0 ? static_cast<double>(window_rows) / static_cast<double>(draft_rounds) : 0.0; }
};

enum class KvMode { Fp16, Q8_0, Q5_0, Q4_0 };

class GlimmerEngine {
public:
    GlimmerEngine(const std::string& target_gguf, const std::string& draft_gguf,
                  int gpus, int max_context, KvMode kv_mode = KvMode::Fp16,
                  bool elastic = false, int kv_init_tokens = 4096,
                  const std::string& mmproj_path = "", bool mmproj_keep_ram = true,
                  int image_cache_mib = 512,
                  const std::string& image_cache_dir = "",
                  int image_cache_disk_mib = 2048,
                  int image_cache_disk_days = 30,
                  int split_layer = 0);
    ~GlimmerEngine();

    const GlimmerConfig& config() const;
    const DFlashConfig& draft_config() const;
    size_t device_bytes(int dev) const;
    bool has_mmproj() const;
    const std::string& mmproj_path() const;

    // --spec N / --draft-conf X (glimmer_draft_policy.hpp).  Call before the first generate(): max_window is clamped to
    // [1, draft_config().block_size] when a drafter is loaded (to [1, 16] otherwise), draft_conf to [0, 1].  The defaults keep
    // today's fixed window; the effective values are what draft_policy() returns (the start line prints them).
    void set_draft_policy(const DraftPolicy& p);
    const DraftPolicy& draft_policy() const;

    // Prefill token IDs into the target KV cache starting at pos0 (no generation).
    void prefill_tokens(const int32_t* token_ids, int T, int pos0);

    // Inject projected [T, n_embd] float32 embeddings (e.g. from an external mtmd CPU vision reader)
    // directly into the target KV cache starting at pos0.
    void ingest_embeddings(const float* emb_f32, int T, int pos0);

    // Encode a PNG/JPEG/BMP image file on CPU/RAM using --mmproj and inject it into the KV cache.
    bool encode_and_ingest_image(const std::string& image_path, int pos0, int& out_tokens, std::string& err);

    // Generate tokens from prompt_ids. If on_delta is provided, called with newly committed token IDs;
    // returning false from on_delta stops generation early.
    std::vector<int32_t> generate(const std::vector<int32_t>& prompt_ids, int max_tokens,
                                  const SampleOptions& opts, bool reuse_prefix,
                                  RunStats& stats,
                                  const std::function<bool(const std::vector<int32_t>&)>& on_delta = nullptr,
                                  int pos0_override = -1);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace strata::glimmer

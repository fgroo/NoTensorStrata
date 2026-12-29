// include/strata/artifact/model_family.hpp - which model family a GGUF holds, from its general.architecture.
//
// Strata was written for one model (Qwen3.8-Flash-Next, `qwen4exp`).  Qwen3.6-35B-A3B (`qwen35moe`) is a close
// cousin (same tokenizer, the same Gated-DeltaNet + gated-attention 3:1 layer pattern, the same head dims), so the
// reader, the geometry and the layout tables know both.  The ENGINE runs only the families `model_family_runs`
// names; a recognised family it does not run yet is refused with `model_family_not_supported`, not mis-run.
//
// No dependencies: the GGUF reader (the architecture guard) and the core geometry both include this.
#pragma once

#include <string>

namespace strata {

enum class ModelFamily {
    Unknown = 0,
    Qwen4Exp,    ///< Qwen3.8-Flash-Next and its fine-tunes / pruned variants (Swift 1.5, the Coder)
    Qwen35Moe,   ///< Qwen3.6-35B-A3B (Unsloth's MTP GGUFs): plain pre-norm residual, dense attention, nextn MTP block
    Inkling2,     ///< Inkling-2-Mini (architecture inkling2 / inkling2_loop): the fork's engine (src/inkling2mini), nextn MTP block
    Hy4Flash,     ///< Tencent Hy4-Flash 220B-A12B (LatentMoE + Hybrid MLA/IndexPool + 4-Module Engram + 5L DFly2)
    Inkling2Loop, ///< Thinking Machines Inkling 2 Mini 26.4B-A3.4B/5.4B (24->48 Looped MoE + SITU + AttnRes + ShortConv + DSpark): upstream's engine

};

/// The Flash-Next architecture names (same engine path; a fine-tune renamed the arch).
/// A file with one of these archs has its metadata keys prefixed with ITS OWN arch string.
inline bool is_flash_next_arch(const std::string& arch) {
    return arch == "qwen4exp" || arch == "qwen38fn";
}

inline ModelFamily model_family_from_arch(const std::string& arch) {
    if (arch == "qwen4exp") return ModelFamily::Qwen4Exp;
    // qwen38fn: a Qwen3.8-Flash-Next fine-tune whose GGUF renames general.architecture -
    // SAME architecture (the hybrid GDN+QSA MoE the kernels compile for), so it maps to the
    // same family and the same engine path. Metadata keys inside such a file are prefixed
    // "qwen38fn." - key prefixes must always come from the FILE's arch, never from
    // model_family_arch(family).
    if (arch == "qwen38fn") return ModelFamily::Qwen4Exp;
    if (arch == "qwen35moe") return ModelFamily::Qwen35Moe;
    if (arch == "inkling2" || arch == "inkling2_loop") return ModelFamily::Inkling2;
    if (arch == "hy_v4_flash") return ModelFamily::Hy4Flash;
    if (arch == "inkling2" || arch == "inkling2_loop") return ModelFamily::Inkling2;   // the fork's engine (the measured gfx1030 path)
    if (arch == "inkling2_loop_text") return ModelFamily::Inkling2Loop;           // upstream's engine (reconcile: measure both)

    return ModelFamily::Unknown;
}

/// The GGUF architecture string (canonical for messages/new files). NOTE: metadata key
/// prefixes must come from the FILE's own general.architecture (a fine-tune may rename the
/// arch - qwen38fn keys are "qwen38fn.block_count" etc.), never from this function.
inline const char* model_family_arch(ModelFamily f) {
    switch (f) {
    case ModelFamily::Qwen4Exp:
        return "qwen4exp";
    case ModelFamily::Qwen35Moe:
        return "qwen35moe";
    case ModelFamily::Inkling2:
        return "inkling2_loop";
    case ModelFamily::Hy4Flash:
        return "hy_v4_flash";
    case ModelFamily::Inkling2Loop:
        return "inkling2_loop_text";

    default:
        return "";
    }
}

/// The model's name for messages.
inline const char* model_family_title(ModelFamily f) {
    switch (f) {
    case ModelFamily::Qwen4Exp:
        return "Qwen3.8-Flash-Next";
    case ModelFamily::Qwen35Moe:
        return "Qwen3.6-35B-A3B";
    case ModelFamily::Inkling2:
        return "Inkling-2-Mini";
    case ModelFamily::Hy4Flash:
        return "Tencent Hy4-Flash";
    case ModelFamily::Inkling2Loop:
        return "Thinking Machines Inkling 2 Mini (upstream engine)";

    default:
        return "an unknown model";
    }
}

/// Whether Flash-Next's engine path runs the family.  Qwen3.6 has an engine path of its own (engine/src/qwen35moe), which the
/// CUDA and HIP builds of `strata` switch to at the top of main(); the Intel Arc (SYCL) build has none yet, so there
/// (and on Flash-Next's path) the family is refused with `model_family_not_supported`.
inline bool model_family_runs(ModelFamily f) { return f == ModelFamily::Qwen4Exp; }

/// The refusal for a recognised family the engine does not run (empty when it runs it).
inline std::string model_family_not_supported(ModelFamily f) {
    if (model_family_runs(f)) return {};
    if (f == ModelFamily::Unknown) return "this is not a model family Strata knows";
    return std::string(model_family_title(f)) + " (architecture '" + model_family_arch(f) +
           "') runs on the NVIDIA (CUDA) and AMD (HIP) builds of Strata; this build does not run it yet (the Intel "
           "Arc / SYCL port is in development). Use a CUDA or HIP build, or a Qwen3.8-Flash-Next model file";
}

}  // namespace strata

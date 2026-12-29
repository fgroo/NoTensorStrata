// include/strata/kernels/i8_expert_rule.hpp - thin forwarding shim delegating pure policy rules to
// primitives/gemm/i8_expert_rule/i8_expert_rule.hpp and re-exporting all symbols into strata::kernels.
#pragma once

#include "../../../../primitives/gemm/i8_expert_rule/i8_expert_rule.hpp"
#include "strata/kernels/gfx_arch.hpp"

namespace strata::kernels {

using strata::primitives::i8_expert_rule::kI8MinGroupEntries;
using strata::primitives::i8_expert_rule::kI8FewRowsDefault;
using strata::primitives::i8_expert_rule::kI8FewRowsSm60;
using strata::primitives::i8_expert_rule::kI8hMinAvg;

using strata::primitives::i8_expert_rule::i8_switch_parse;
using strata::primitives::i8_expert_rule::i8_switch_effective;
using strata::primitives::i8_expert_rule::i8_order_allows;
using strata::primitives::i8_expert_rule::i8_fewrows_limit;
using strata::primitives::i8_expert_rule::i8_fewrows_class_default;
using strata::primitives::i8_expert_rule::i8_fewrows_takes;
using strata::primitives::i8_expert_rule::i8_n8_takes;
using strata::primitives::i8_expert_rule::i8_tile_two_blocks;
using strata::primitives::i8_expert_rule::i8_tile_volta;
using strata::primitives::i8_expert_rule::i8_volta_rule_on;
using strata::primitives::i8_expert_rule::i8_chunk_default_allows;

/// The RDNA2 parts that take the int8 kernels by default.  `gcn` is hipDeviceProp_t::gcnArchName (a CUDA card has none: nullptr or "").
inline bool gfx_arch_is_gfx103x_i8(const char* gcn) {
    return gfx_arch_is(gcn, "gfx1030") || gfx_arch_is(gcn, "gfx1031") || gfx_arch_is(gcn, "gfx1032");
}

/// Does the build / card class alone (switch not set) take the int8 kernels: the RDNA2 class, or any card in a build without MMQ.
inline bool i8_expert_class_default(int state, const char* gcn, bool mmq_free = false) {
    return strata::primitives::i8_expert_rule::i8_expert_class_default(state, gfx_arch_is_gfx103x_i8(gcn), mmq_free);
}

/// Do the expert groups of a layer take `native_expert_i8`?  `state` = i8_switch_parse(getenv), `gcn` the device's gcnArchName, `group_entries` the entries
/// of one launch on average, `supported` = native_expert_i8_supported(layout) (formats, sizes, the device's shared memory).
inline bool i8_expert_takes(int state, const char* gcn, int64_t group_entries, bool supported) {
    return strata::primitives::i8_expert_rule::i8_expert_takes(state, gfx_arch_is_gfx103x_i8(gcn), group_entries, supported);
}

/// The whole question for one layer of one chunk, as the pure rule (the engine asks the two halves where it has them: i8_order_allows in prefill.cpp, i8_expert_takes in iq_kernels.cu).
inline bool i8_layer_takes(int raw_state, bool mmq_free, const char* gcn, int64_t group_entries, bool supported, bool fused_takes, bool staged_takes) {
    return strata::primitives::i8_expert_rule::i8_layer_takes(raw_state, mmq_free, gfx_arch_is_gfx103x_i8(gcn), group_entries, supported, fused_takes, staged_takes);
}

}  // namespace strata::kernels

// engine/include/strata/kernels/rad_native_perm.hpp
#pragma once
#include <cstdint>

namespace strata::kernels {
// Register a RadTrellisLinearDesc whose output needs the GDN 32-head V-head permutation
// (HF/rad [kh=16, sub=2] -> GGUF/Strata [sub=2, kh=16]) starting at `row0` (0 for attn_gate, 4096 for attn_qkv).
void rad_native_register_gdn_v_perm(const void* desc, uint32_t row0);
void rad_native_clear_gdn_v_perms();
}  // namespace strata::kernels

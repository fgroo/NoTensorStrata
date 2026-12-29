// Forwarding shim — canonical W8 HSACOs live in quant/kernels/arch/gfx1030/w8_sdot4_hsaco.hpp.
// Note: NemoChonk TUs include this header inside `namespace nemochonk` after including
// `rdna2_sdot4_128t_hsaco.hpp` at global scope (`#pragma once` avoids re-entering
// `strata::quant::arch::gfx1030` inside `namespace nemochonk`).
#pragma once
#include <cstddef>
#include "../../../quant/kernels/arch/gfx1030/w8_sdot4_hsaco.hpp"

namespace w8_sdot4_hsaco {

inline constexpr auto& k_w8_sdot4_q8_32_pad_hsaco =
    ::strata::quant::arch::gfx1030::k_w8_sdot4_q8_32_128x128_pad_hsaco;
inline constexpr std::size_t k_w8_sdot4_q8_32_pad_hsaco_size =
    sizeof(k_w8_sdot4_q8_32_pad_hsaco);

}  // namespace w8_sdot4_hsaco

namespace w8px_hsaco = w8_sdot4_hsaco;  // 1-release compat alias

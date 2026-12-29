// Forwarding shim — canonical W8 HSACOs live in quant/kernels/arch/gfx1030/w8_sdot4_hsaco.hpp.
#pragma once
#include <cstddef>
#include "../../../../quant/kernels/arch/gfx1030/w8_sdot4_hsaco.hpp"

namespace strata::kernels {

inline constexpr auto& k_w8_sdot4_q8_64_pad_hsaco =
    ::strata::quant::arch::gfx1030::k_w8_sdot4_q8_64_128x128_pad_hsaco;
inline constexpr std::size_t k_w8_sdot4_q8_64_pad_hsaco_size =
    sizeof(k_w8_sdot4_q8_64_pad_hsaco);

inline constexpr auto& k_w8_sdot4_q8_128_pad_hsaco =
    ::strata::quant::arch::gfx1030::k_w8_sdot4_q8_128_128x128_pad_hsaco;
inline constexpr std::size_t k_w8_sdot4_q8_128_pad_hsaco_size =
    sizeof(k_w8_sdot4_q8_128_pad_hsaco);

inline constexpr auto& k_w8_sdot4_q8_256_pad_hsaco =
    ::strata::quant::arch::gfx1030::k_w8_sdot4_q8_256_128x128_pad_hsaco;
inline constexpr std::size_t k_w8_sdot4_q8_256_pad_hsaco_size =
    sizeof(k_w8_sdot4_q8_256_pad_hsaco);

}  // namespace strata::kernels

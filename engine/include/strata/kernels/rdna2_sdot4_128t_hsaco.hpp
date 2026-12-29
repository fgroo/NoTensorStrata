// Forwarding shim — canonical W8 HSACOs live in quant/kernels/arch/gfx1030/w8_sdot4_hsaco.hpp.
#pragma once
#include "../../../../quant/kernels/arch/gfx1030/w8_sdot4_hsaco.hpp"

namespace strata::kernels {

using ::strata::quant::arch::gfx1030::k_w8_sdot4_q8_32_128x128_pad_hsaco;
using ::strata::quant::arch::gfx1030::k_w8_sdot4_q8_32_128x128_pad_hsaco_size;
using ::strata::quant::arch::gfx1030::k_w8_sdot4_q8_32_128t_pad_hsaco;
using ::strata::quant::arch::gfx1030::k_w8_sdot4_q8_32_128t_pad_hsaco_size;
using ::strata::quant::arch::gfx1030::k_w8_sdot4_q8_64_128t_pad_hsaco;
using ::strata::quant::arch::gfx1030::k_w8_sdot4_q8_64_128t_pad_hsaco_size;
using ::strata::quant::arch::gfx1030::k_w8_sdot4_q8_128_128t_pad_hsaco;
using ::strata::quant::arch::gfx1030::k_w8_sdot4_q8_128_128t_pad_hsaco_size;
using ::strata::quant::arch::gfx1030::k_w8_sdot4_q8_256_128t_pad_hsaco;
using ::strata::quant::arch::gfx1030::k_w8_sdot4_q8_256_128t_pad_hsaco_size;

}  // namespace strata::kernels

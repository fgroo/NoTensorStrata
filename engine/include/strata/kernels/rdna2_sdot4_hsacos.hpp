// Canonical per-architecture padded W8 sdot4 HSACO image sets.
// Include at global scope: the payload headers declare their own namespaces.
#pragma once

#include "../../../../primitives/gemm/rdna2_w8_sdot4/w8_sdot4_launch.hpp"
#include "../../../../quant/kernels/arch/gfx1030/w8_sdot4_hsaco.hpp"
#include "../../../../quant/kernels/arch/gfx1031/w8_sdot4_hsaco.hpp"
#include "../../../../quant/kernels/arch/gfx1032/w8_sdot4_hsaco.hpp"

namespace strata::kernels {

namespace w8_prim = strata::primitives::rdna2_w8_sdot4;

inline w8_prim::KernelImages make_rdna2_w8_kernel_images(
    const uint8_t* p32, const uint8_t* p64, const uint8_t* p128, const uint8_t* p256,
    const uint8_t* t32, const uint8_t* t64, const uint8_t* t128, const uint8_t* t256) noexcept {
    return w8_prim::KernelImages{
        {p32, p64, p128, p256},
        {t32, t64, t128, t256},
    };
}

// The base image set is gfx1030.  The optional sets are selected by device
// architecture in w8_sdot4_launch.hpp.  A missing set (including RDNA1) is a
// clean fallback request; callers must not try to load gfx1030 images there.
inline const w8_prim::KernelImages& rdna2_w8_sdot4_kernel_images() noexcept {
    static const w8_prim::KernelImages gfx1031 = make_rdna2_w8_kernel_images(
        ::strata::quant::arch::gfx1031::k_w8_sdot4_q8_32_128x128_pad_hsaco,
        ::strata::quant::arch::gfx1031::k_w8_sdot4_q8_64_128x128_pad_hsaco,
        ::strata::quant::arch::gfx1031::k_w8_sdot4_q8_128_128x128_pad_hsaco,
        ::strata::quant::arch::gfx1031::k_w8_sdot4_q8_256_128x128_pad_hsaco,
        ::strata::quant::arch::gfx1031::k_w8_sdot4_q8_32_128t_pad_hsaco,
        ::strata::quant::arch::gfx1031::k_w8_sdot4_q8_64_128t_pad_hsaco,
        ::strata::quant::arch::gfx1031::k_w8_sdot4_q8_128_128t_pad_hsaco,
        ::strata::quant::arch::gfx1031::k_w8_sdot4_q8_256_128t_pad_hsaco);
    static const w8_prim::KernelImages gfx1032 = make_rdna2_w8_kernel_images(
        ::strata::quant::arch::gfx1032::k_w8_sdot4_q8_32_128x128_pad_hsaco,
        ::strata::quant::arch::gfx1032::k_w8_sdot4_q8_64_128x128_pad_hsaco,
        ::strata::quant::arch::gfx1032::k_w8_sdot4_q8_128_128x128_pad_hsaco,
        ::strata::quant::arch::gfx1032::k_w8_sdot4_q8_256_128x128_pad_hsaco,
        ::strata::quant::arch::gfx1032::k_w8_sdot4_q8_32_128t_pad_hsaco,
        ::strata::quant::arch::gfx1032::k_w8_sdot4_q8_64_128t_pad_hsaco,
        ::strata::quant::arch::gfx1032::k_w8_sdot4_q8_128_128t_pad_hsaco,
        ::strata::quant::arch::gfx1032::k_w8_sdot4_q8_256_128t_pad_hsaco);

    static const w8_prim::KernelImages imgs = [&] {
        w8_prim::KernelImages base = make_rdna2_w8_kernel_images(
            ::strata::quant::arch::gfx1030::k_w8_sdot4_q8_32_128x128_pad_hsaco,
            ::strata::quant::arch::gfx1030::k_w8_sdot4_q8_64_128x128_pad_hsaco,
            ::strata::quant::arch::gfx1030::k_w8_sdot4_q8_128_128x128_pad_hsaco,
            ::strata::quant::arch::gfx1030::k_w8_sdot4_q8_256_128x128_pad_hsaco,
            ::strata::quant::arch::gfx1030::k_w8_sdot4_q8_32_128t_pad_hsaco,
            ::strata::quant::arch::gfx1030::k_w8_sdot4_q8_64_128t_pad_hsaco,
            ::strata::quant::arch::gfx1030::k_w8_sdot4_q8_128_128t_pad_hsaco,
            ::strata::quant::arch::gfx1030::k_w8_sdot4_q8_256_128t_pad_hsaco);
        base.images_gfx1031 = &gfx1031;
        base.images_gfx1032 = &gfx1032;
        return base;
    }();
    return imgs;
}

}  // namespace strata::kernels

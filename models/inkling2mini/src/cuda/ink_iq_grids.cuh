// models/inkling2mini/src/cuda/ink_iq_grids.cuh - forwarding header into canonical quant/codecs/iq_grids.h.
// Global (L1/L2 cached) tables: the lanes of a warp index them with different values, which a __constant__ table would serialise.
// All 7 tables (32,896 bytes) are verified bit-exact against quant/codecs/iq_grids.h (+ iq1_grid.h).
#pragma once

#ifndef STRATA_IQ_INCLUDE_HOST_TABLES
#  define STRATA_IQ_INCLUDE_HOST_TABLES 1
#  define STRATA_INK_IQ_UNDEF_HOST_TABLES 1
#endif
#include "../../../../quant/codecs/iq_grids.h"
#ifdef STRATA_INK_IQ_UNDEF_HOST_TABLES
#  undef STRATA_IQ_INCLUDE_HOST_TABLES
#  undef STRATA_INK_IQ_UNDEF_HOST_TABLES
#endif

#if defined(__HIPCC__) || defined(__CUDACC__)
#  define STRATA_INK_IQ_REF_ATTR __device__
#else
#  define STRATA_INK_IQ_REF_ATTR
#endif

namespace strata::ink {

static STRATA_INK_IQ_REF_ATTR constexpr const uint8_t  (&kInkKmaskIq2)[8]     = strata::quant::kmask_iq2xs;
static STRATA_INK_IQ_REF_ATTR constexpr const uint8_t  (&kInkKsignsIq2)[128]  = strata::quant::ksigns_iq2xs;
static STRATA_INK_IQ_REF_ATTR constexpr const uint64_t (&kInkIq2XxsGrid)[256] = strata::quant::iq2xxs_grid;
static STRATA_INK_IQ_REF_ATTR constexpr const uint64_t (&kInkIq2XsGrid)[512]  = strata::quant::iq2xs_grid;
static STRATA_INK_IQ_REF_ATTR constexpr const uint64_t (&kInkIq2SGrid)[1024]  = strata::quant::iq2s_grid;
static STRATA_INK_IQ_REF_ATTR constexpr const uint32_t (&kInkIq3SGrid)[512]   = strata::quant::iq3s_grid;
static STRATA_INK_IQ_REF_ATTR constexpr const uint64_t (&kInkIq1SGrid)[2048]  = strata::quant::iq1s_grid;

}  // namespace strata::ink

#undef STRATA_INK_IQ_REF_ATTR

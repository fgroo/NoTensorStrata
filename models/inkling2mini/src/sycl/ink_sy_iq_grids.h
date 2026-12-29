// ink_sy_iq_grids.h - Native GGUF IQ codebooks for Intel Arc SYCL (GSQ-RCO IQ3_S / IQ2 / IQ1_S / IQ3_XXS)
// Thin forwarding header into canonical quant/codecs/iq_grids.h (+ iq1_grid.h); all 8 tables (33,920 bytes) verified bit-exact.
// Stored once in global device USM (L1/L2 cached) so IGC produces zero private-memory spills on Battlemage bmg-g31.
#pragma once

#include <cstdint>

#ifndef STRATA_IQ_INCLUDE_HOST_TABLES
#  define STRATA_IQ_INCLUDE_HOST_TABLES 1
#  define STRATA_INK_SY_IQ_UNDEF_HOST_TABLES 1
#endif
#include "../../../../quant/codecs/iq_grids.h"
#ifdef STRATA_INK_SY_IQ_UNDEF_HOST_TABLES
#  undef STRATA_IQ_INCLUDE_HOST_TABLES
#  undef STRATA_INK_SY_IQ_UNDEF_HOST_TABLES
#endif

namespace ink_sycl {
namespace iq_host_tables {

static constexpr const uint8_t  (&kInkKmaskIq2)[8]     = ::strata::quant::kmask_iq2xs;
static constexpr const uint8_t  (&kInkKsignsIq2)[128]  = ::strata::quant::ksigns_iq2xs;
static constexpr const uint64_t (&kInkIq2XxsGrid)[256] = ::strata::quant::iq2xxs_grid;
static constexpr const uint64_t (&kInkIq2XsGrid)[512]  = ::strata::quant::iq2xs_grid;
static constexpr const uint64_t (&kInkIq2SGrid)[1024]  = ::strata::quant::iq2s_grid;
static constexpr const uint32_t (&kInkIq3SGrid)[512]   = ::strata::quant::iq3s_grid;
static constexpr const uint64_t (&kInkIq1SGrid)[2048]  = ::strata::quant::iq1s_grid;
static constexpr const uint32_t (&kInkIq3XxsGrid)[256] = ::strata::quant::iq3xxs_grid;

}  // namespace iq_host_tables

struct InkSyIqGridTable {
    uint8_t  kmask_iq2[8];
    uint8_t  ksigns_iq2[128];
    uint32_t iq3xxs_grid[256];
    uint32_t iq3s_grid[512];
    uint64_t iq2xxs_grid[256];
    uint64_t iq2xs_grid[512];
    uint64_t iq2s_grid[1024];
    uint64_t iq1s_grid[2048];
};

inline void fill_iq_grid_table(InkSyIqGridTable& t) {
    for (int i = 0; i < 8; ++i)    t.kmask_iq2[i]   = iq_host_tables::kInkKmaskIq2[i];
    for (int i = 0; i < 128; ++i)  t.ksigns_iq2[i]  = iq_host_tables::kInkKsignsIq2[i];
    for (int i = 0; i < 256; ++i)  t.iq3xxs_grid[i] = iq_host_tables::kInkIq3XxsGrid[i];
    for (int i = 0; i < 512; ++i)  t.iq3s_grid[i]   = iq_host_tables::kInkIq3SGrid[i];
    for (int i = 0; i < 256; ++i)  t.iq2xxs_grid[i] = iq_host_tables::kInkIq2XxsGrid[i];
    for (int i = 0; i < 512; ++i)  t.iq2xs_grid[i]  = iq_host_tables::kInkIq2XsGrid[i];
    for (int i = 0; i < 1024; ++i) t.iq2s_grid[i]   = iq_host_tables::kInkIq2SGrid[i];
    for (int i = 0; i < 2048; ++i) t.iq1s_grid[i]   = iq_host_tables::kInkIq1SGrid[i];
}

}  // namespace ink_sycl

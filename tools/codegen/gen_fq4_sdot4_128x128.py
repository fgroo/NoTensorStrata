#!/usr/bin/env python3
"""Generate zero-error Wave32 gfx1030 AMDGPU ISA microkernel:
  fq4_sdot4_micro_128x128_f32(W, X, Y, n_in, n_out, T)

Upgraded conflict-free K-major LDS (stride 136 dwords = 544 B, 21.0 KiB total),
register double-buffered k_dw=0..7 (lgkmcnt(4)), hoisted dw[0..7]/s1_acc[0..7]/doff[0..7]
(saves 448 FMAs/kbx), WGM=4 swizzle, and 208 VGPRs (down from 228), 0 spills, 0 scratch.
"""
import argparse
from pathlib import Path

DEFAULT_OUT = Path("models/glimmer15/src/asm/fq4_sdot4_micro_128x128_gfx1030.s")

# Double-buffered 128x128x32 K-major LDS layout (total 21,504 B = 21.0 KiB, 256-B aligned):
STRIDE_B = 136 * 4         # 544 B
BUF_B = 8 * STRIDE_B       # 4352 B
LDS_W0, LDS_W1 = 0, 4352
LDS_X0, LDS_X1 = 8704, 13056
LDS_DX0, LDS_DX1 = 17408, 17920
LDS_DW0, LDS_DW1 = 19456, 19968
LDS_TOTAL = 21504

# VGPR map (208 VGPRs total, 0 spills):
#   v[0:63]    c_acc[8][8]
#   v[64:127]  ci[8][8]
#   v[128:135] a0[8], v[136:143] b0[8]
#   v[144:151] a1[8], v[152:159] b1[8]
#   v[160:167] dw[8] (loaded once per kbx)
#   v[168:175] s1_acc[8] (applied once per kbx)
#   v[176:177] w_ptr0, v[178:179] w_ptr1, v[180:181] x_ptr0, v[182:183] x_ptr1, v[184:185] dm_ptr
#   v186 lds_w_wr, v187 lds_x_wr, v188 lds_w_rd, v189 lds_x_rd
#   v190 lds_dx_wr, v191 lds_dx_rd, v192 lds_dw_rd, v193 tid_bak
#   v194..202 p_q0, p_q1, p_x0a, p_x0b, p_x1a, p_x1b, p_dx0, p_dx1, p_dm
#   v203..207 tmp0..tmp4
N_VGPR = 208
N_SGPR = 40
SYM = "fq4_sdot4_micro_128x128_f32"


def generate(out_path: Path) -> Path:
    lines = []
    e = lines.append

    def prefetch_sb(tag: str):
        for reg in range(194, 202):
            e(f"    v_mov_b32_e32 v{reg}, 0")
        e("    s_and_saveexec_b32 s26, s20")
        e(f"    s_cbranch_execz .L_pw0_{tag}")
        e("    global_load_dword v194, v[176:177], off slc")
        e(f".L_pw0_{tag}:")
        e("    s_mov_b32 exec_lo, s26")
        e("    s_and_saveexec_b32 s26, s21")
        e(f"    s_cbranch_execz .L_pw1_{tag}")
        e("    global_load_dword v195, v[178:179], off slc")
        e(f".L_pw1_{tag}:")
        e("    s_mov_b32 exec_lo, s26")
        e("    s_and_saveexec_b32 s26, s22")
        e(f"    s_cbranch_execz .L_px0_{tag}")
        e("    s_clause 0x1")
        e("    global_load_dword v196, v[180:181], off offset:4")
        e("    global_load_dword v197, v[180:181], off offset:20")
        e(f".L_px0_{tag}:")
        e("    s_mov_b32 exec_lo, s26")
        e("    s_and_saveexec_b32 s26, s24")
        e(f"    s_cbranch_execz .L_pdx0_{tag}")
        e("    global_load_dword v200, v[180:181], off offset:0")
        e(f".L_pdx0_{tag}:")
        e("    s_mov_b32 exec_lo, s26")
        e("    s_and_saveexec_b32 s26, s23")
        e(f"    s_cbranch_execz .L_px1_{tag}")
        e("    s_clause 0x1")
        e("    global_load_dword v198, v[182:183], off offset:4")
        e("    global_load_dword v199, v[182:183], off offset:20")
        e(f".L_px1_{tag}:")
        e("    s_mov_b32 exec_lo, s26")
        e("    s_and_saveexec_b32 s26, s25")
        e(f"    s_cbranch_execz .L_pdx1_{tag}")
        e("    global_load_dword v201, v[182:183], off offset:0")
        e(f".L_pdx1_{tag}:")
        e("    s_mov_b32 exec_lo, s26")

    def commit_sb(tag: str):
        # v203 = w_wr_base, v204 = x_wr_base, v205 = dx_wr_base; v206..207 = scratch
        e("    v_and_b32_e32 v206, 0x0f0f0f0f, v194")
        e("    v_lshrrev_b32_e32 v207, 4, v194")
        e("    v_and_b32_e32 v207, 0x0f0f0f0f, v207")
        e("    ds_write_b32 v203, v206")
        e(f"    ds_write_b32 v203, v207 offset:{4 * STRIDE_B}")
        e("    v_and_b32_e32 v206, 0x0f0f0f0f, v195")
        e("    v_lshrrev_b32_e32 v207, 4, v195")
        e("    v_and_b32_e32 v207, 0x0f0f0f0f, v207")
        e("    ds_write_b32 v203, v206 offset:256")
        e(f"    ds_write_b32 v203, v207 offset:{4 * STRIDE_B + 256}")
        # X col0
        e("    ds_write_b32 v204, v196")
        e(f"    ds_write_b32 v204, v197 offset:{4 * STRIDE_B}")
        e("    v_mov_b32_e32 v206, 0")
        e("    v_dot4c_i32_i8 v206, 0x01010101, v196")
        e("    v_dot4c_i32_i8 v206, 0x01010101, v197")
        e("    v_add_nc_u32_dpp v206, v206, v206 row_xmask:2 row_mask:0xf bank_mask:0xf bound_ctrl:1")
        e("    v_mov_b32_dpp v207, v206 row_xmask:1 row_mask:0xf bank_mask:0xf")
        e("    s_and_saveexec_b32 s26, s24")
        e(f"    s_cbranch_execz .L_cdx0_{tag}")
        e("    v_cvt_f32_f16_e32 v200, v200")
        e("    v_add_nc_u32_e32 v206, v206, v207")
        e("    v_cvt_f32_i32_e32 v206, v206")
        e("    v_mul_f32_e32 v206, v200, v206")
        e("    ds_write_b32 v205, v200")
        e("    ds_write_b32 v205, v206 offset:1024")
        e(f".L_cdx0_{tag}:")
        e("    s_mov_b32 exec_lo, s26")
        # X col1
        e("    ds_write_b32 v204, v198 offset:256")
        e(f"    ds_write_b32 v204, v199 offset:{4 * STRIDE_B + 256}")
        e("    v_mov_b32_e32 v206, 0")
        e("    v_dot4c_i32_i8 v206, 0x01010101, v198")
        e("    v_dot4c_i32_i8 v206, 0x01010101, v199")
        e("    v_add_nc_u32_dpp v206, v206, v206 row_xmask:2 row_mask:0xf bank_mask:0xf bound_ctrl:1")
        e("    v_mov_b32_dpp v207, v206 row_xmask:1 row_mask:0xf bank_mask:0xf")
        e("    s_and_saveexec_b32 s26, s25")
        e(f"    s_cbranch_execz .L_cdx1_{tag}")
        e("    v_cvt_f32_f16_e32 v201, v201")
        e("    v_add_nc_u32_e32 v206, v206, v207")
        e("    v_cvt_f32_i32_e32 v206, v206")
        e("    v_mul_f32_e32 v206, v201, v206")
        e("    ds_write_b32 v205, v201 offset:256")
        e("    ds_write_b32 v205, v206 offset:1280")
        e(f".L_cdx1_{tag}:")
        e("    s_mov_b32 exec_lo, s26")

    def commit_dm(tag: str):
        e("    s_and_saveexec_b32 s26, s27")
        e(f"    s_cbranch_execz .L_cdm_{tag}")
        e("    v_and_b32_e32 v206, 0x0000ffff, v202")
        e("    v_lshrrev_b32_e32 v207, 16, v202")
        e("    v_cvt_f32_f16_e32 v206, v206")
        e("    v_cvt_f32_f16_e32 v207, v207")
        e("    v_mul_f32_e32 v207, v206, v207")
        e("    ds_write_b32 v205, v206")
        e("    ds_write_b32 v205, v207 offset:1024")
        e(f".L_cdm_{tag}:")
        e("    s_mov_b32 exec_lo, s26")

    def issue_k(k_dw: int, a_base: int, b_base: int):
        off = k_dw * STRIDE_B
        e(f"    ds_read_b128 v[{a_base}:{a_base+3}], v203 offset:{off}")
        e(f"    ds_read_b128 v[{a_base+4}:{a_base+7}], v203 offset:{off + 16}")
        e(f"    ds_read_b128 v[{b_base}:{b_base+3}], v204 offset:{off}")
        e(f"    ds_read_b128 v[{b_base+4}:{b_base+7}], v204 offset:{off + 16}")

    def emit_dots(a_base: int, b_base: int):
        for r in range(8):
            for c in range(8):
                e(f"    v_dot4c_i32_i8 v{64 + r*8 + c}, v{a_base + r}, v{b_base + c}")

    e("// AUTO-GENERATED by tools/gen_fq4_sdot4_128x128.py — do not edit manually.")
    e("// Conflict-free K-major Wave32 gfx1030 AMDGPU ISA microkernel: 128x128x32 (8x8 tile, 208 VGPR, 21 KiB LDS, WGM=4)")
    e(".text")
    e('.amdgcn_target "amdgcn-amd-amdhsa--gfx1030"')
    e(".p2align 8")
    e(f".globl {SYM}")
    e(f".type {SYM},@function")
    e(f"{SYM}:")
    e("    s_load_dwordx4 s[4:7], s[0:1], 0x0")
    e("    s_load_dwordx4 s[8:11], s[0:1], 0x10")
    e("    s_load_dword   s12, s[0:1], 0x20")
    e("    v_mov_b32_e32  v193, v0")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_ashr_i32     s10, s10, 8")
    e("    s_cmp_le_i32   s10, 0")
    e("    s_cbranch_scc1 .L_done")
    e("    s_cmp_le_i32   s11, 0")
    e("    s_cbranch_scc1 .L_done")
    e("    s_cmp_le_i32   s12, 0")
    e("    s_cbranch_scc1 .L_done")
    # 2D WorkGroup Swizzling (WGM=4)
    e("    s_add_i32      s17, s11, 127")
    e("    s_lshr_b32     s17, s17, 7")
    e("    s_add_i32      s18, s12, 127")
    e("    s_lshr_b32     s18, s18, 7")
    e("    s_mul_i32      s19, s3, s17")
    e("    s_add_i32      s19, s19, s2")
    e("    s_lshl_b32     s36, s17, 2")
    e("    s_mov_b32      s37, 0")
    e(".L_swz_grp:")
    e("    s_cmp_lt_u32   s19, s36")
    e("    s_cbranch_scc1 .L_swz_found")
    e("    s_sub_u32      s19, s19, s36")
    e("    s_add_u32      s37, s37, 4")
    e("    s_branch       .L_swz_grp")
    e(".L_swz_found:")
    e("    s_sub_u32      s38, s18, s37")
    e("    s_min_u32      s38, s38, 4")
    e("    s_cmp_eq_u32   s38, 4")
    e("    s_cbranch_scc1 .L_swz_w4")
    e("    s_cmp_eq_u32   s38, 2")
    e("    s_cbranch_scc1 .L_swz_w2")
    e("    s_cmp_eq_u32   s38, 1")
    e("    s_cbranch_scc1 .L_swz_w1")
    e("    s_mul_hi_u32   s39, s19, 0xAAAAAAAB")
    e("    s_lshr_b32     s2, s39, 1")
    e("    s_mul_i32      s39, s2, 3")
    e("    s_sub_u32      s3, s19, s39")
    e("    s_branch       .L_swz_done")
    e(".L_swz_w4:")
    e("    s_lshr_b32     s2, s19, 2")
    e("    s_and_b32      s3, s19, 3")
    e("    s_branch       .L_swz_done")
    e(".L_swz_w2:")
    e("    s_lshr_b32     s2, s19, 1")
    e("    s_and_b32      s3, s19, 1")
    e("    s_branch       .L_swz_done")
    e(".L_swz_w1:")
    e("    s_mov_b32      s2, s19")
    e("    s_mov_b32      s3, 0")
    e(".L_swz_done:")
    e("    s_add_u32      s3, s3, s37")
    e("    s_lshl_b32     s2, s2, 7")
    e("    s_lshl_b32     s3, s3, 7")
    e("    s_mul_i32      s13, s10, 132")
    e("    s_lshl_b32     s14, s10, 3")
    e("    s_mul_i32      s14, s14, 36")
    # Predicate masks
    e("    v_lshrrev_b32_e32 v203, 2, v193")      # ld_idx
    e("    v_and_b32_e32     v204, 3, v193")      # ld_j
    e("    v_add_nc_u32_e32  v205, s2, v203")     # w_row0
    e("    v_add_nc_u32_e32  v206, 64, v205")     # w_row1
    e("    v_cmp_lt_i32_e64  s20, v205, s11")
    e("    v_cmp_lt_i32_e64  s21, v206, s11")
    e("    v_add_nc_u32_e32  v207, s3, v203")     # x_col0
    e("    v_add_nc_u32_e32  v194, 64, v207")     # x_col1
    e("    v_cmp_lt_i32_e64  s22, v207, s12")
    e("    v_cmp_lt_i32_e64  s23, v194, s12")
    e("    v_cmp_eq_u32_e64  s24, v204, 0")
    e("    s_and_b32         s25, s24, s23")
    e("    s_and_b32         s24, s24, s22")
    e("    v_cmp_lt_u32_e64  s27, v193, 128")
    e("    v_add_nc_u32_e32  v202, s2, v193")     # dm_row
    e("    v_cmp_lt_i32_e64  s26, v202, s11")
    e("    s_and_b32         s27, s27, s26")
    # 64-bit global pointers
    e("    v_lshlrev_b32_e32 v195, 2, v204")      # ld_j * 4
    e("    v_add_nc_u32_e32  v196, 4, v195")
    e("    v_mad_u64_u32 v[176:177], s28, v205, s13, s[4:5]")
    e("    v_add_co_u32 v176, s28, v176, v196")
    e("    v_add_co_ci_u32_e64 v177, s28, 0, v177, s28")
    e("    v_mad_u64_u32 v[178:179], s28, v206, s13, s[4:5]")
    e("    v_add_co_u32 v178, s28, v178, v196")
    e("    v_add_co_ci_u32_e64 v179, s28, 0, v179, s28")
    e("    v_mad_u64_u32 v[180:181], s28, v207, s14, s[6:7]")
    e("    v_add_co_u32 v180, s28, v180, v195")
    e("    v_add_co_ci_u32_e64 v181, s28, 0, v181, s28")
    e("    v_mad_u64_u32 v[182:183], s28, v194, s14, s[6:7]")
    e("    v_add_co_u32 v182, s28, v182, v195")
    e("    v_add_co_ci_u32_e64 v183, s28, 0, v183, s28")
    e("    v_mad_u64_u32 v[184:185], s28, v202, s13, s[4:5]")
    # K-major LDS offsets
    e(f"    v_mul_lo_u32      v186, v204, {STRIDE_B}")
    e("    v_lshlrev_b32_e32 v205, 2, v203")      # ld_idx * 4
    e("    v_add_nc_u32_e32  v186, v205, v186")   # lds_w_wr
    e(f"    v_add_nc_u32_e32  v187, {LDS_X0}, v186") # lds_x_wr
    e(f"    v_add_nc_u32_e32  v190, {LDS_DX0}, v205") # lds_dx_wr
    e("    v_lshrrev_b32_e32 v203, 4, v193")      # ty
    e("    v_and_b32_e32     v204, 15, v193")     # tx
    e("    v_lshlrev_b32_e32 v188, 5, v203")      # lds_w_rd = ty * 32
    e("    v_lshlrev_b32_e32 v189, 5, v204")
    e(f"    v_add_nc_u32_e32  v189, {LDS_X0}, v189") # lds_x_rd = LDS_X0 + tx * 32
    e("    v_lshlrev_b32_e32 v191, 5, v204")
    e(f"    v_add_nc_u32_e32  v191, {LDS_DX0}, v191") # lds_dx_rd = LDS_DX0 + tx * 32
    e("    v_lshlrev_b32_e32 v192, 5, v203")
    e(f"    v_add_nc_u32_e32  v192, {LDS_DW0}, v192") # lds_dw_rd = LDS_DW0 + ty * 32
    for r in range(64):
        e(f"    v_mov_b32_e32 v{r}, 0")
    # Prologue
    e("    v_mov_b32_e32 v202, 0")
    e("    s_and_saveexec_b32 s26, s27")
    e("    s_cbranch_execz .L_skip_dm0")
    e("    global_load_dword v202, v[184:185], off slc")
    e(".L_skip_dm0:")
    e("    s_mov_b32 exec_lo, s26")
    prefetch_sb("p0")
    e("    s_waitcnt vmcnt(0)")
    e("    v_mov_b32_e32 v203, v186")
    e("    v_mov_b32_e32 v204, v187")
    e("    v_mov_b32_e32 v205, v190")
    commit_sb("p0")
    e("    v_lshlrev_b32_e32 v205, 2, v193")
    e(f"    v_add_nc_u32_e32 v205, {LDS_DW0}, v205")
    commit_dm("p0")
    for p_lo, p_hi, inc in [(176,177,16),(178,179,16),(180,181,36),(182,183,36),(184,185,132)]:
        e(f"    v_add_co_u32 v{p_lo}, s28, v{p_lo}, {inc}")
        e(f"    v_add_co_ci_u32_e64 v{p_hi}, s28, 0, v{p_hi}, s28")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_barrier")
    e("    s_mov_b32 s15, 0")
    e("    s_mov_b32 s29, 0")
    e("    s_mov_b32 s30, 0")
    e("    s_mov_b32 s31, 0")
    # Outer loop: kbx
    e(".L_kbx_loop:")
    e("    v_add_nc_u32_e32 v203, s31, v192")
    e("    ds_read_b128 v[160:163], v203")
    e("    ds_read_b128 v[164:167], v203 offset:16")
    for c in range(8):
        e(f"    v_mov_b32_e32 v{168+c}, 0")
    e("    s_mov_b32 s16, 0")
    e(".L_sb_loop:")
    e(f"    s_xor_b32 s32, s29, {LDS_W1}")
    e("    s_xor_b32 s33, s30, 512")
    e("    s_mov_b32 s34, 0")
    e("    s_cmp_lt_u32 s16, 7")
    e("    s_cbranch_scc1 .L_do_pf")
    e("    s_add_i32 s35, s15, 1")
    e("    s_cmp_lt_i32 s35, s10")
    e("    s_cbranch_scc0 .L_no_pf")
    e("    v_add_co_u32 v176, s28, v176, 4")
    e("    v_add_co_ci_u32_e64 v177, s28, 0, v177, s28")
    e("    v_add_co_u32 v178, s28, v178, 4")
    e("    v_add_co_ci_u32_e64 v179, s28, 0, v179, s28")
    e("    v_mov_b32_e32 v202, 0")
    e("    s_and_saveexec_b32 s26, s27")
    e("    s_cbranch_execz .L_skip_dmn")
    e("    global_load_dword v202, v[184:185], off slc")
    e(".L_skip_dmn:")
    e("    s_mov_b32 exec_lo, s26")
    e(".L_do_pf:")
    e("    s_mov_b32 s34, 1")
    prefetch_sb("lp")
    e(".L_no_pf:")
    for r in range(64, 128):
        e(f"    v_mov_b32_e32 v{r}, 0")
    e("    v_add_nc_u32_e32 v203, s29, v188")
    e("    v_add_nc_u32_e32 v204, s29, v189")
    # Register double-buffered k_dw=0..7
    issue_k(0, 128, 136)
    for k_dw in range(7):
        cur_a, cur_b = (128, 136) if (k_dw % 2 == 0) else (144, 152)
        nxt_a, nxt_b = (144, 152) if (k_dw % 2 == 0) else (128, 136)
        issue_k(k_dw + 1, nxt_a, nxt_b)
        e("    s_waitcnt lgkmcnt(4)")
        emit_dots(cur_a, cur_b)
    e("    s_waitcnt lgkmcnt(0)")
    emit_dots(144, 152)
    # Overlap dx/s1 reads into dead a0/b0 with ci -> fp32 conversion
    e("    v_add_nc_u32_e32 v203, s30, v191")
    e("    ds_read_b128 v[128:131], v203")
    e("    ds_read_b128 v[132:135], v203 offset:16")
    e("    ds_read_b128 v[136:139], v203 offset:1024")
    e("    ds_read_b128 v[140:143], v203 offset:1040")
    for r in range(64, 128):
        e(f"    v_cvt_f32_i32_e32 v{r}, v{r}")
    e("    s_waitcnt lgkmcnt(0)")
    for c in range(8):
        e(f"    v_add_f32_e32 v{168+c}, v{168+c}, v{136+c}")
    for r in range(8):
        for c in range(8):
            e(f"    v_mul_f32_e32 v{144+c}, v{160+r}, v{128+c}")
        for c in range(8):
            e(f"    v_fmac_f32_e32 v{r*8+c}, v{144+c}, v{64+r*8+c}")
    e("    s_cmp_eq_u32 s34, 0")
    e("    s_cbranch_scc1 .L_skip_cm")
    e("    s_waitcnt vmcnt(0)")
    e("    v_add_nc_u32_e32 v203, s32, v186")
    e("    v_add_nc_u32_e32 v204, s32, v187")
    e("    v_add_nc_u32_e32 v205, s33, v190")
    commit_sb("lp")
    e("    s_cmp_eq_u32 s16, 7")
    e("    s_cbranch_scc0 .L_skip_cm")
    e("    s_xor_b32 s35, s31, 512")
    e("    v_lshlrev_b32_e32 v205, 2, v193")
    e(f"    v_add_nc_u32_e32 v205, {LDS_DW0}, v205")
    e("    v_add_nc_u32_e32 v205, s35, v205")
    commit_dm("lp")
    e(".L_skip_cm:")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_barrier")
    e("    s_mov_b32 s29, s32")
    e("    s_mov_b32 s30, s33")
    e("    s_cmp_eq_u32 s34, 0")
    e("    s_cbranch_scc1 .L_adv_done")
    for p_lo, p_hi, inc in [(176,177,16),(178,179,16),(180,181,36),(182,183,36)]:
        e(f"    v_add_co_u32 v{p_lo}, s28, v{p_lo}, {inc}")
        e(f"    v_add_co_ci_u32_e64 v{p_hi}, s28, 0, v{p_hi}, s28")
    e(".L_adv_done:")
    e("    s_add_i32 s16, s16, 1")
    e("    s_cmp_lt_u32 s16, 8")
    e("    s_cbranch_scc1 .L_sb_loop")
    # Once-per-kbx doff * s1_acc
    e("    v_add_nc_u32_e32 v203, s31, v192")
    e("    ds_read_b128 v[128:131], v203 offset:1024")
    e("    ds_read_b128 v[132:135], v203 offset:1040")
    e("    s_waitcnt lgkmcnt(0)")
    for r in range(8):
        for c in range(8):
            e(f"    v_fmac_f32_e32 v{r*8+c}, v{128+r}, v{168+c}")
    e("    s_xor_b32 s31, s31, 512")
    e("    v_add_co_u32 v184, s28, v184, 132")
    e("    v_add_co_ci_u32_e64 v185, s28, 0, v185, s28")
    e("    s_add_i32 s15, s15, 1")
    e("    s_cmp_lt_i32 s15, s10")
    e("    s_cbranch_scc1 .L_kbx_loop")
    # Epilogue store
    e("    v_lshrrev_b32_e32 v203, 4, v193")
    e("    v_and_b32_e32     v204, 15, v193")
    e("    v_lshlrev_b32_e32 v203, 3, v203")
    e("    v_add_nc_u32_e32  v203, s2, v203")
    e("    v_lshlrev_b32_e32 v204, 3, v204")
    e("    v_add_nc_u32_e32  v204, s3, v204")
    for c in range(8):
        e(f"    v_add_nc_u32_e32 v205, {c}, v204")
        e("    v_cmp_lt_i32_e64 s20, v205, s12")
        e("    v_mad_u64_u32 v[176:177], s28, v205, s11, 0")
        e("    v_lshlrev_b64 v[176:177], 2, v[176:177]")
        e("    v_add_co_u32 v176, s28, v176, s8")
        e("    v_add_co_ci_u32_e64 v177, s28, s9, v177, s28")
        e("    v_lshlrev_b32_e32 v206, 2, v203")
        e("    v_add_co_u32 v176, s28, v176, v206")
        e("    v_add_co_ci_u32_e64 v177, s28, 0, v177, s28")
        for r in range(8):
            e(f"    v_add_nc_u32_e32 v207, {r}, v203")
            e("    v_cmp_lt_i32_e64 s21, v207, s11")
            e("    s_and_b32 s21, s21, s20")
            e("    s_and_saveexec_b32 s26, s21")
            e(f"    global_store_dword v[176:177], v{r*8+c}, off offset:{r*4}")
            e("    s_mov_b32 exec_lo, s26")
    e(".L_done:")
    e("    s_endpgm")
    e(".Lfunc_end0:")
    e(f"    .size {SYM}, .Lfunc_end0 - {SYM}")
    e(".rodata")
    e(".p2align 6")
    e(f".amdhsa_kernel {SYM}")
    e(f"    .amdhsa_group_segment_fixed_size {LDS_TOTAL}")
    e("    .amdhsa_private_segment_fixed_size 0")
    e("    .amdhsa_user_sgpr_kernarg_segment_ptr 1")
    e("    .amdhsa_system_sgpr_workgroup_id_x 1")
    e("    .amdhsa_system_sgpr_workgroup_id_y 1")
    e("    .amdhsa_system_vgpr_workitem_id 0")
    e(f"    .amdhsa_next_free_vgpr {N_VGPR}")
    e(f"    .amdhsa_next_free_sgpr {N_SGPR}")
    e("    .amdhsa_reserve_vcc 1")
    e("    .amdhsa_wavefront_size32 1")
    e("    .amdhsa_workgroup_processor_mode 1")
    e("    .amdhsa_float_round_mode_32 0")
    e("    .amdhsa_float_round_mode_16_64 0")
    e("    .amdhsa_float_denorm_mode_32 3")
    e("    .amdhsa_float_denorm_mode_16_64 3")
    e("    .amdhsa_dx10_clamp 1")
    e("    .amdhsa_ieee_mode 1")
    e(".end_amdhsa_kernel")
    e(".amdgpu_metadata")
    e("---")
    e("amdhsa.kernels:")
    e("  - .args:")
    for off, sz, kind, acc in [
        (0, 8, "global_buffer", "read_only"),
        (8, 8, "global_buffer", "read_only"),
        (16, 8, "global_buffer", "write_only"),
        (24, 4, "by_value", None),
        (28, 4, "by_value", None),
        (32, 4, "by_value", None),
    ]:
        if acc:
            e(f"      - .actual_access: {acc}")
            e("        .address_space: global")
            e(f"        .offset: {off}")
        else:
            e(f"      - .offset: {off}")
        e(f"        .size: {sz}")
        e(f"        .value_kind: {kind}")
    e(f"    .group_segment_fixed_size: {LDS_TOTAL}")
    e("    .kernarg_segment_align: 8")
    e("    .kernarg_segment_size: 36")
    e("    .language: OpenCL C")
    e("    .language_version:")
    e("      - 2")
    e("      - 0")
    e("    .max_flat_workgroup_size: 256")
    e(f"    .name: {SYM}")
    e("    .private_segment_fixed_size: 0")
    e(f"    .sgpr_count: {N_SGPR}")
    e("    .sgpr_spill_count: 0")
    e(f"    .symbol: {SYM}.kd")
    e("    .uniform_work_group_size: 1")
    e("    .uses_dynamic_stack: false")
    e(f"    .vgpr_count: {N_VGPR}")
    e("    .vgpr_spill_count: 0")
    e("    .wavefront_size: 32")
    e("    .workgroup_processor_mode: 1")
    e("amdhsa.target: amdgcn-amd-amdhsa--gfx1030")
    e("amdhsa.version:")
    e("  - 1")
    e("  - 2")
    e("...")
    e(".end_amdgpu_metadata")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default=str(DEFAULT_OUT))
    p = generate(Path(ap.parse_args().out))
    print(f"Wrote {p} ({len(p.read_text().splitlines())} lines)")

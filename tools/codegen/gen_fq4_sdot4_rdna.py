#!/usr/bin/env python3
"""Generate zero-error Wave32 AMDGPU ISA microkernels (FQ4_256 x Q8_1 -> FP32, 64x64x32)
across ALL RDNA2 and RDNA1 architectures:

  - RDNA2 (gfx1030, gfx1031, gfx1032, gfx1034, gfx1035, gfx1036): native v_dot4c_i32_i8
  - RDNA1.1/1.2 (gfx1011, gfx1012): native v_dot4c_i32_i8 (FeatureDot1Insts)
  - RDNA1.0 (gfx1010 / Navi 10): exact 6-insn SDWA v_mul_i32_i24 + v_add3_u32 emulation

Upgraded K-major conflict-free LDS (stride 72 dwords = 288 B, 11.0 KiB total),
register double-buffered k_dw=0..7 (lgkmcnt(2)), hoisted dw/s1_acc/doff, WGM=4 swizzle,
and 80 VGPRs (84 on gfx1010 SDWA), 0 spills, 0 scratch.
"""
import argparse
from pathlib import Path

NATIVE_DOT_ARCHES = ("gfx1030", "gfx1031", "gfx1032", "gfx1034", "gfx1035", "gfx1036", "gfx1011", "gfx1012")
SDWA_DOT_ARCHES = ("gfx1010",)
ALL_ARCHES = NATIVE_DOT_ARCHES + SDWA_DOT_ARCHES

# Double-buffered 64x64x32 K-major LDS layout (total 11,264 B = 11.0 KiB, 256-B aligned):
STRIDE_B = 72 * 4          # 288 B
BUF_B = 8 * STRIDE_B       # 2304 B
LDS_W0, LDS_W1 = 0, 2304
LDS_X0, LDS_X1 = 4608, 6912
LDS_DX0, LDS_DX1 = 9216, 9472
LDS_DW0, LDS_DW1 = 10240, 10496
LDS_TOTAL = 11264

# VGPR map (80 VGPRs native, 84 VGPRs SDWA):
#   v[0:15]   c_acc[4][4]
#   v[16:31]  ci[4][4]
#   v[32:35]  a0[4], v[36:39] b0[4]
#   v[40:43]  a1[4], v[44:47] b1[4]
#   v[48:51]  dw[4] (loaded once per kbx)
#   v[52:55]  s1_acc[4] (applied once per kbx)
#   v[56:57]  w_ptr, v[58:59] x_ptr, v[60:61] dm_ptr
#   v62       lds_w_wr (ld_j*288 + ld_idx*4)
#   v63       lds_x_wr (LDS_X0 + ld_j*288 + ld_idx*4)
#   v64       lds_w_rd (ty*16)
#   v65       lds_x_rd (LDS_X0 + tx*16)
#   v66       lds_dx_wr (LDS_DX0 + ld_idx*4)
#   v67       lds_dx_rd (LDS_DX0 + tx*16)
#   v68       lds_dw_rd (LDS_DW0 + ty*16)
#   v69       tid_bak
#   v70..74   p_q, p_x0, p_x1, p_dx, p_dm
#   v75..79   tmp0..tmp4
#   v80..82   SDWA dot4 scratch (gfx1010 only)


def generate_for_arch(arch: str, out_dir: Path) -> Path:
    use_sdwa = arch in SDWA_DOT_ARCHES
    has_s_clause = arch.startswith("gfx103")
    n_vgpr = 84 if use_sdwa else 80
    n_sgpr = 40
    sym = "fq4_sdot4_micro_64x64_f32"
    out_path = out_dir / f"fq4_sdot4_micro_64x64_{arch}.s"

    lines = []
    e = lines.append

    def dot4(vdst: int, src0, src1: int):
        if not use_sdwa:
            s0 = f"v{src0}" if isinstance(src0, int) else src0
            e(f"    v_dot4c_i32_i8 v{vdst}, {s0}, v{src1}")
        else:
            if isinstance(src0, str):
                e(f"    v_mov_b32_e32 v82, {src0}")
                s0 = "v82"
            else:
                s0 = f"v{src0}"
            s1 = f"v{src1}"
            e(f"    v_mul_i32_i24_sdwa v80, sext({s0}), sext({s1}) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0 src1_sel:BYTE_0")
            e(f"    v_mul_i32_i24_sdwa v81, sext({s0}), sext({s1}) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_1 src1_sel:BYTE_1")
            e(f"    v_add3_u32 v{vdst}, v80, v81, v{vdst}")
            e(f"    v_mul_i32_i24_sdwa v80, sext({s0}), sext({s1}) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_2 src1_sel:BYTE_2")
            e(f"    v_mul_i32_i24_sdwa v81, sext({s0}), sext({s1}) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_3 src1_sel:BYTE_3")
            e(f"    v_add3_u32 v{vdst}, v80, v81, v{vdst}")

    def issue_k(k_dw: int, a_base: int, b_base: int):
        off = k_dw * STRIDE_B
        e(f"    ds_read_b128 v[{a_base}:{a_base+3}], v75 offset:{off}")
        e(f"    ds_read_b128 v[{b_base}:{b_base+3}], v76 offset:{off}")

    def emit_dots(a_base: int, b_base: int):
        for r in range(4):
            for c in range(4):
                dot4(16 + r * 4 + c, a_base + r, b_base + c)

    def prefetch_sb(tag: str):
        for reg in range(70, 74):
            e(f"    v_mov_b32_e32 v{reg}, 0")
        e("    s_and_saveexec_b32 s24, s20")
        e(f"    s_cbranch_execz .L_pw_{tag}")
        e("    global_load_dword v70, v[56:57], off slc")
        e(f".L_pw_{tag}:")
        e("    s_mov_b32 exec_lo, s24")
        e("    s_and_saveexec_b32 s24, s21")
        e(f"    s_cbranch_execz .L_px_{tag}")
        if has_s_clause:
            e("    s_clause 0x1")
        e("    global_load_dword v71, v[58:59], off offset:4")
        e("    global_load_dword v72, v[58:59], off offset:20")
        e(f".L_px_{tag}:")
        e("    s_mov_b32 exec_lo, s24")
        e("    s_and_saveexec_b32 s24, s22")
        e(f"    s_cbranch_execz .L_pdx_{tag}")
        e("    global_load_dword v73, v[58:59], off offset:0")
        e(f".L_pdx_{tag}:")
        e("    s_mov_b32 exec_lo, s24")

    def commit_sb(tag: str):
        # v75 = w_wr_base, v76 = x_wr_base, v77 = dx_wr_base; v78..79 = scratch
        e("    v_and_b32_e32 v78, 0x0f0f0f0f, v70")
        e("    v_lshrrev_b32_e32 v79, 4, v70")
        e("    v_and_b32_e32 v79, 0x0f0f0f0f, v79")
        e("    ds_write_b32 v75, v78")
        e(f"    ds_write_b32 v75, v79 offset:{4 * STRIDE_B}")
        e("    ds_write_b32 v76, v71")
        e(f"    ds_write_b32 v76, v72 offset:{4 * STRIDE_B}")
        e("    v_mov_b32_e32 v78, 0")
        dot4(78, "0x01010101", 71)
        dot4(78, "0x01010101", 72)
        e("    v_add_nc_u32_dpp v78, v78, v78 row_xmask:2 row_mask:0xf bank_mask:0xf bound_ctrl:1")
        e("    v_mov_b32_dpp v79, v78 row_xmask:1 row_mask:0xf bank_mask:0xf")
        e("    s_and_saveexec_b32 s24, s22")
        e(f"    s_cbranch_execz .L_cdx_{tag}")
        e("    v_cvt_f32_f16_e32 v73, v73")
        e("    v_add_nc_u32_e32 v78, v78, v79")
        e("    v_cvt_f32_i32_e32 v78, v78")
        e("    v_mul_f32_e32 v78, v73, v78")
        e("    ds_write_b32 v77, v73")
        e("    ds_write_b32 v77, v78 offset:512")
        e(f".L_cdx_{tag}:")
        e("    s_mov_b32 exec_lo, s24")

    def commit_dm(tag: str):
        e("    s_and_saveexec_b32 s24, s23")
        e(f"    s_cbranch_execz .L_cdm_{tag}")
        e("    v_and_b32_e32 v78, 0x0000ffff, v74")
        e("    v_lshrrev_b32_e32 v79, 16, v74")
        e("    v_cvt_f32_f16_e32 v78, v78")
        e("    v_cvt_f32_f16_e32 v79, v79")
        e("    v_mul_f32_e32 v79, v78, v79")
        e("    ds_write_b32 v77, v78")
        e("    ds_write_b32 v77, v79 offset:512")
        e(f".L_cdm_{tag}:")
        e("    s_mov_b32 exec_lo, s24")

    dot_desc = "SDWA v_mul_i32_i24+v_add3_u32 (exact mod 2^32, no dot1-insts)" if use_sdwa else "native v_dot4c_i32_i8"
    e(f"// AUTO-GENERATED by tools/gen_fq4_sdot4_rdna.py for {arch} ({dot_desc})")
    e(f"// Conflict-free K-major 64x64x32 Wave32 microkernel ({n_vgpr} VGPR, 11 KiB LDS, WGM=4)")
    e(".text")
    e(f'.amdgcn_target "amdgcn-amd-amdhsa--{arch}"')
    e(".p2align 8")
    e(f".globl {sym}")
    e(f".type {sym},@function")
    e(f"{sym}:")
    e("    s_load_dwordx4 s[4:7], s[0:1], 0x0")
    e("    s_load_dwordx4 s[8:11], s[0:1], 0x10")
    e("    s_load_dword   s12, s[0:1], 0x20")
    e("    v_mov_b32_e32  v69, v0")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_ashr_i32     s10, s10, 8")
    e("    s_cmp_le_i32   s10, 0")
    e("    s_cbranch_scc1 .L_done")
    e("    s_cmp_le_i32   s11, 0")
    e("    s_cbranch_scc1 .L_done")
    e("    s_cmp_le_i32   s12, 0")
    e("    s_cbranch_scc1 .L_done")
    # 2D WorkGroup Swizzling (WGM=4)
    e("    s_add_i32      s17, s11, 63")
    e("    s_lshr_b32     s17, s17, 6")
    e("    s_add_i32      s18, s12, 63")
    e("    s_lshr_b32     s18, s18, 6")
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
    e("    s_lshl_b32     s2, s2, 6")
    e("    s_lshl_b32     s3, s3, 6")
    e("    s_mul_i32      s13, s10, 132")
    e("    s_lshl_b32     s14, s10, 3")
    e("    s_mul_i32      s14, s14, 36")
    # Masks & global pointers
    e("    v_lshrrev_b32_e32 v75, 2, v69")       # ld_idx
    e("    v_and_b32_e32     v76, 3, v69")       # ld_j
    e("    v_add_nc_u32_e32  v77, s2, v75")      # w_row
    e("    v_cmp_lt_i32_e64  s20, v77, s11")
    e("    v_add_nc_u32_e32  v78, s3, v75")      # x_col
    e("    v_cmp_lt_i32_e64  s21, v78, s12")
    e("    v_cmp_eq_u32_e64  s22, v76, 0")
    e("    s_and_b32         s22, s22, s21")
    e("    v_cmp_lt_u32_e64  s23, v69, 64")
    e("    v_add_nc_u32_e32  v79, s2, v69")      # dm_row
    e("    v_cmp_lt_i32_e64  s24, v79, s11")
    e("    s_and_b32         s23, s23, s24")
    e("    v_lshlrev_b32_e32 v70, 2, v76")       # ld_j * 4
    e("    v_add_nc_u32_e32  v71, 4, v70")
    e("    v_mad_u64_u32 v[56:57], s25, v77, s13, s[4:5]")
    e("    v_add_co_u32 v56, s25, v56, v71")
    e("    v_add_co_ci_u32_e64 v57, s25, 0, v57, s25")
    e("    v_mad_u64_u32 v[58:59], s25, v78, s14, s[6:7]")
    e("    v_add_co_u32 v58, s25, v58, v70")
    e("    v_add_co_ci_u32_e64 v59, s25, 0, v59, s25")
    e("    v_mad_u64_u32 v[60:61], s25, v79, s13, s[4:5]")
    # K-major LDS offsets
    e(f"    v_mul_lo_u32      v62, v76, {STRIDE_B}")
    e("    v_lshlrev_b32_e32 v77, 2, v75")       # ld_idx * 4
    e("    v_add_nc_u32_e32  v62, v77, v62")     # lds_w_wr
    e(f"    v_add_nc_u32_e32  v63, {LDS_X0}, v62") # lds_x_wr
    e(f"    v_add_nc_u32_e32  v66, {LDS_DX0}, v77") # lds_dx_wr
    e("    v_lshrrev_b32_e32 v75, 4, v69")       # ty
    e("    v_and_b32_e32     v76, 15, v69")      # tx
    e("    v_lshlrev_b32_e32 v64, 4, v75")       # lds_w_rd = ty * 16
    e("    v_lshlrev_b32_e32 v65, 4, v76")
    e(f"    v_add_nc_u32_e32  v65, {LDS_X0}, v65") # lds_x_rd = LDS_X0 + tx * 16
    e("    v_lshlrev_b32_e32 v67, 4, v76")
    e(f"    v_add_nc_u32_e32  v67, {LDS_DX0}, v67") # lds_dx_rd = LDS_DX0 + tx * 16
    e("    v_lshlrev_b32_e32 v68, 4, v75")
    e(f"    v_add_nc_u32_e32  v68, {LDS_DW0}, v68") # lds_dw_rd = LDS_DW0 + ty * 16
    for r in range(16):
        e(f"    v_mov_b32_e32 v{r}, 0")
    # Prologue
    e("    v_mov_b32_e32 v74, 0")
    e("    s_and_saveexec_b32 s24, s23")
    e("    s_cbranch_execz .L_skip_dm0")
    e("    global_load_dword v74, v[60:61], off slc")
    e(".L_skip_dm0:")
    e("    s_mov_b32 exec_lo, s24")
    prefetch_sb("p0")
    e("    s_waitcnt vmcnt(0)")
    e("    v_mov_b32_e32 v75, v62")
    e("    v_mov_b32_e32 v76, v63")
    e("    v_mov_b32_e32 v77, v66")
    commit_sb("p0")
    e("    v_lshlrev_b32_e32 v77, 2, v69")
    e(f"    v_add_nc_u32_e32 v77, {LDS_DW0}, v77")
    commit_dm("p0")
    for p_lo, p_hi, inc in [(56,57,16), (58,59,36), (60,61,132)]:
        e(f"    v_add_co_u32 v{p_lo}, s25, v{p_lo}, {inc}")
        e(f"    v_add_co_ci_u32_e64 v{p_hi}, s25, 0, v{p_hi}, s25")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_barrier")
    e("    s_mov_b32 s15, 0")
    e("    s_mov_b32 s29, 0")
    e("    s_mov_b32 s30, 0")
    e("    s_mov_b32 s26, 0")
    # Outer loop: kbx
    e(".L_kbx_loop:")
    e("    v_add_nc_u32_e32 v75, s26, v68")
    e("    ds_read_b128 v[48:51], v75")
    for c in range(4):
        e(f"    v_mov_b32_e32 v{52+c}, 0")
    e("    s_mov_b32 s16, 0")
    e(".L_sb_loop:")
    e(f"    s_xor_b32 s31, s29, {LDS_W1}")
    e("    s_xor_b32 s32, s30, 256")
    e("    s_mov_b32 s27, 0")
    e("    s_cmp_lt_u32 s16, 7")
    e("    s_cbranch_scc1 .L_do_pf")
    e("    s_add_i32 s28, s15, 1")
    e("    s_cmp_lt_i32 s28, s10")
    e("    s_cbranch_scc0 .L_no_pf")
    e("    v_add_co_u32 v56, s25, v56, 4")
    e("    v_add_co_ci_u32_e64 v57, s25, 0, v57, s25")
    e("    v_mov_b32_e32 v74, 0")
    e("    s_and_saveexec_b32 s24, s23")
    e("    s_cbranch_execz .L_skip_dmn")
    e("    global_load_dword v74, v[60:61], off slc")
    e(".L_skip_dmn:")
    e("    s_mov_b32 exec_lo, s24")
    e(".L_do_pf:")
    e("    s_mov_b32 s27, 1")
    prefetch_sb("lp")
    e(".L_no_pf:")
    for r in range(16, 32):
        e(f"    v_mov_b32_e32 v{r}, 0")
    e("    v_add_nc_u32_e32 v75, s29, v64")
    e("    v_add_nc_u32_e32 v76, s29, v65")
    # Register double-buffered k_dw=0..7
    issue_k(0, 32, 36)
    for k_dw in range(7):
        cur_a, cur_b = (32, 36) if (k_dw % 2 == 0) else (40, 44)
        nxt_a, nxt_b = (40, 44) if (k_dw % 2 == 0) else (32, 36)
        issue_k(k_dw + 1, nxt_a, nxt_b)
        e("    s_waitcnt lgkmcnt(2)")
        emit_dots(cur_a, cur_b)
    e("    s_waitcnt lgkmcnt(0)")
    emit_dots(40, 44)
    # Overlap dx/s1 LDS read with ci -> fp32 conversion
    e("    v_add_nc_u32_e32 v75, s30, v67")
    e("    ds_read_b128 v[32:35], v75")
    e("    ds_read_b128 v[36:39], v75 offset:512")
    for r in range(16, 32):
        e(f"    v_cvt_f32_i32_e32 v{r}, v{r}")
    e("    s_waitcnt lgkmcnt(0)")
    for c in range(4):
        e(f"    v_add_f32_e32 v{52+c}, v{52+c}, v{36+c}")
    for r in range(4):
        for c in range(4):
            e(f"    v_mul_f32_e32 v{40+c}, v{48+r}, v{32+c}")
        for c in range(4):
            e(f"    v_fmac_f32_e32 v{r*4+c}, v{40+c}, v{16+r*4+c}")
    e("    s_cmp_eq_u32 s27, 0")
    e("    s_cbranch_scc1 .L_skip_cm")
    e("    s_waitcnt vmcnt(0)")
    e("    v_add_nc_u32_e32 v75, s31, v62")
    e("    v_add_nc_u32_e32 v76, s31, v63")
    e("    v_add_nc_u32_e32 v77, s32, v66")
    commit_sb("lp")
    e("    s_cmp_eq_u32 s16, 7")
    e("    s_cbranch_scc0 .L_skip_cm")
    e("    s_xor_b32 s28, s26, 256")
    e("    v_lshlrev_b32_e32 v77, 2, v69")
    e(f"    v_add_nc_u32_e32 v77, {LDS_DW0}, v77")
    e("    v_add_nc_u32_e32 v77, s28, v77")
    commit_dm("lp")
    e(".L_skip_cm:")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_barrier")
    e("    s_mov_b32 s29, s31")
    e("    s_mov_b32 s30, s32")
    e("    s_cmp_eq_u32 s27, 0")
    e("    s_cbranch_scc1 .L_adv_done")
    for p_lo, p_hi, inc in [(56,57,16), (58,59,36)]:
        e(f"    v_add_co_u32 v{p_lo}, s25, v{p_lo}, {inc}")
        e(f"    v_add_co_ci_u32_e64 v{p_hi}, s25, 0, v{p_hi}, s25")
    e(".L_adv_done:")
    e("    s_add_i32 s16, s16, 1")
    e("    s_cmp_lt_u32 s16, 8")
    e("    s_cbranch_scc1 .L_sb_loop")
    # Once-per-kbx doff * s1_acc
    e("    v_add_nc_u32_e32 v75, s26, v68")
    e("    ds_read_b128 v[32:35], v75 offset:512")
    e("    s_waitcnt lgkmcnt(0)")
    for r in range(4):
        for c in range(4):
            e(f"    v_fmac_f32_e32 v{r*4+c}, v{32+r}, v{52+c}")
    e("    s_xor_b32 s26, s26, 256")
    e("    v_add_co_u32 v60, s25, v60, 132")
    e("    v_add_co_ci_u32_e64 v61, s25, 0, v61, s25")
    e("    s_add_i32 s15, s15, 1")
    e("    s_cmp_lt_i32 s15, s10")
    e("    s_cbranch_scc1 .L_kbx_loop")
    # Epilogue store Y[col * n_out + row]
    e("    v_lshrrev_b32_e32 v75, 4, v69")
    e("    v_and_b32_e32     v76, 15, v69")
    e("    v_lshlrev_b32_e32 v75, 2, v75")
    e("    v_add_nc_u32_e32  v75, s2, v75")
    e("    v_lshlrev_b32_e32 v76, 2, v76")
    e("    v_add_nc_u32_e32  v76, s3, v76")
    for c in range(4):
        e(f"    v_add_nc_u32_e32 v77, {c}, v76")
        e("    v_cmp_lt_i32_e64 s20, v77, s12")
        e("    v_mad_u64_u32 v[56:57], s25, v77, s11, 0")
        e("    v_lshlrev_b64 v[56:57], 2, v[56:57]")
        e("    v_add_co_u32 v56, s25, v56, s8")
        e("    v_add_co_ci_u32_e64 v57, s25, s9, v57, s25")
        e("    v_lshlrev_b32_e32 v78, 2, v75")
        e("    v_add_co_u32 v56, s25, v56, v78")
        e("    v_add_co_ci_u32_e64 v57, s25, 0, v57, s25")
        for r in range(4):
            e(f"    v_add_nc_u32_e32 v79, {r}, v75")
            e("    v_cmp_lt_i32_e64 s21, v79, s11")
            e("    s_and_b32 s21, s21, s20")
            e("    s_and_saveexec_b32 s24, s21")
            e(f"    global_store_dword v[56:57], v{r*4+c}, off offset:{r*4}")
            e("    s_mov_b32 exec_lo, s24")
    e(".L_done:")
    e("    s_endpgm")
    e(".Lfunc_end0:")
    e(f"    .size {sym}, .Lfunc_end0 - {sym}")
    e(".rodata")
    e(".p2align 6")
    e(f".amdhsa_kernel {sym}")
    e(f"    .amdhsa_group_segment_fixed_size {LDS_TOTAL}")
    e("    .amdhsa_private_segment_fixed_size 0")
    e("    .amdhsa_user_sgpr_kernarg_segment_ptr 1")
    e("    .amdhsa_system_sgpr_workgroup_id_x 1")
    e("    .amdhsa_system_sgpr_workgroup_id_y 1")
    e("    .amdhsa_system_vgpr_workitem_id 0")
    e(f"    .amdhsa_next_free_vgpr {n_vgpr}")
    e(f"    .amdhsa_next_free_sgpr {n_sgpr}")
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
        (0,8,"global_buffer","read_only"),(8,8,"global_buffer","read_only"),
        (16,8,"global_buffer","write_only"),(24,4,"by_value",None),(28,4,"by_value",None),(32,4,"by_value",None)]:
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
    e(f"    .name: {sym}")
    e("    .private_segment_fixed_size: 0")
    e(f"    .sgpr_count: {n_sgpr}")
    e("    .sgpr_spill_count: 0")
    e(f"    .symbol: {sym}.kd")
    e("    .uniform_work_group_size: 1")
    e("    .uses_dynamic_stack: false")
    e(f"    .vgpr_count: {n_vgpr}")
    e("    .vgpr_spill_count: 0")
    e("    .wavefront_size: 32")
    e("    .workgroup_processor_mode: 1")
    e(f"amdhsa.target: amdgcn-amd-amdhsa--{arch}")
    e("amdhsa.version:")
    e("  - 1")
    e("  - 2")
    e("...")
    e(".end_amdgpu_metadata")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="models/glimmer15/src/asm/rdna")
    ap.add_argument("--arches", default=",".join(ALL_ARCHES))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    for arch in [x.strip() for x in args.arches.split(",") if x.strip()]:
        p = generate_for_arch(arch, out_dir)
        print(f"generated {p}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate zero-error Wave32 gfx1030 AMDGPU ISA microkernel:
  fq4_sdot4_micro_128x64_f32(W, X, Y, n_in, n_out, T)

Design:
  - 128x64x32 tile (16x16 threads x 8x4 output tile = 32 outputs/thread, 256 v_dot4c/sb)
  - <= 128 VGPRs (>= 2 WG/CU on gfx1030), 16.0 KiB double-buffered LDS, 0 spills, 0 scratch
  - Conflict-free K-major LDS: s_w[buf][k_dw][row] stride 136 dwords (544 B),
    s_x[buf][k_dw][col] stride 72 dwords (288 B) -> 0 write/read LDS bank conflicts
  - Register double-buffered k_dw=0..7 ds_read_b128 (lgkmcnt(3))
  - Hoisted dw[0..7] & s1_acc[0..3] / doff[0..7] (saves 224 FMAs/kbx)
  - 2D WorkGroup Swizzling (WGM=4) for Infinity Cache reuse
  - Exact FQ4_256 x Q8_1 -> FP32 math (0.0000 weight error, 0 deq_f16, 0 INT32 HBM)
"""
import argparse
from pathlib import Path

DEFAULT_OUT = Path("models/glimmer15/src/asm/fq4_sdot4_micro_128x64_gfx1030.s")

# Double-buffered 128x64x32 K-major LDS layout (total 16,384 B = 16.0 KiB, 256-B aligned):
#   s_w[0/1]:    8 * 136 * 4 = 4352 B each -> 0, 4352  (total 8704)
#   s_x[0/1]:    8 *  72 * 4 = 2304 B each -> 8704, 11008  (total 4608)
#   s_dx[0/1]:   64 * 4      =  256 B each -> 13312, 13568
#   s_s1[0/1]:   64 * 4      =  256 B each -> 13824, 14080  (== LDS_DX + 512)
#   s_dw[0/1]:   128 * 4     =  512 B each -> 14336, 14848
#   s_doff[0/1]: 128 * 4     =  512 B each -> 15360, 15872  (== LDS_DW + 1024)
W_STRIDE_B = 136 * 4       # 544 B
X_STRIDE_B = 72 * 4        # 288 B
LDS_W0, LDS_W1 = 0, 4352
LDS_X0, LDS_X1 = 8704, 11008
LDS_DX0, LDS_DX1 = 13312, 13568
LDS_DW0, LDS_DW1 = 14336, 14848
LDS_TOTAL = 16384

# VGPR map (128 VGPRs total, 0 spills):
#   v[0:31]    c_acc[8][4]  (r*4 + c)
#   v[32:63]   ci[8][4]     (r*4 + c)
#   v[64:71]   a0[8]        (2 x ds_read_b128)
#   v[72:75]   b0[4]        (1 x ds_read_b128)
#   v[76:83]   a1[8]
#   v[84:87]   b1[4]
#   v[88:95]   dw[8]        (loaded once per kbx)
#   v[96:99]   s1_acc[4]    (accumulated across sb=0..7, applied once per kbx)
#   v[100:101] w_ptr0,  v[102:103] w_ptr1,  v[104:105] x_ptr,  v[106:107] dm_ptr
#   v108       lds_w_wr (ld_j*544 + ld_idx*4)
#   v109       lds_x_wr (LDS_X0 + ld_j*288 + ld_idx*4)
#   v110       lds_w_rd (ty*32)
#   v111       lds_x_rd (LDS_X0 + tx*16)
#   v112       lds_dx_wr (LDS_DX0 + ld_idx*4)
#   v113       lds_dx_rd (LDS_DX0 + tx*16)
#   v114       lds_dw_rd (LDS_DW0 + ty*32)
#   v115       tid_bak
#   v116..121  p_q0, p_q1, p_x0, p_x1, p_dx, p_dm
#   v122..126  tmp0..tmp4
N_VGPR = 128
N_SGPR = 40
SYM = "fq4_sdot4_micro_128x64_f32"


def generate(out_path: Path) -> Path:
    lines = []
    e = lines.append

    def prefetch_sb(tag: str):
        for reg in range(116, 121):
            e(f"    v_mov_b32_e32 v{reg}, 0")
        e("    s_and_saveexec_b32 s25, s20")
        e(f"    s_cbranch_execz .L_pw0_{tag}")
        e("    global_load_dword v116, v[100:101], off slc")
        e(f".L_pw0_{tag}:")
        e("    s_mov_b32 exec_lo, s25")
        e("    s_and_saveexec_b32 s25, s21")
        e(f"    s_cbranch_execz .L_pw1_{tag}")
        e("    global_load_dword v117, v[102:103], off slc")
        e(f".L_pw1_{tag}:")
        e("    s_mov_b32 exec_lo, s25")
        e("    s_and_saveexec_b32 s25, s22")
        e(f"    s_cbranch_execz .L_px_{tag}")
        e("    s_clause 0x1")
        e("    global_load_dword v118, v[104:105], off offset:4")
        e("    global_load_dword v119, v[104:105], off offset:20")
        e(f".L_px_{tag}:")
        e("    s_mov_b32 exec_lo, s25")
        e("    s_and_saveexec_b32 s25, s23")
        e(f"    s_cbranch_execz .L_pdx_{tag}")
        e("    global_load_dword v120, v[104:105], off offset:0")
        e(f".L_pdx_{tag}:")
        e("    s_mov_b32 exec_lo, s25")

    def commit_sb(tag: str):
        # v122 = w_wr_base, v123 = x_wr_base, v124 = dx_wr_base; v125..126 = scratch
        # W row0 (k_dw = ld_j, ld_j+4)
        e("    v_and_b32_e32 v125, 0x0f0f0f0f, v116")
        e("    v_lshrrev_b32_e32 v126, 4, v116")
        e("    v_and_b32_e32 v126, 0x0f0f0f0f, v126")
        e("    ds_write_b32 v122, v125")
        e(f"    ds_write_b32 v122, v126 offset:{4 * W_STRIDE_B}")
        # W row1 (+64 dwords = +256 B)
        e("    v_and_b32_e32 v125, 0x0f0f0f0f, v117")
        e("    v_lshrrev_b32_e32 v126, 4, v117")
        e("    v_and_b32_e32 v126, 0x0f0f0f0f, v126")
        e("    ds_write_b32 v122, v125 offset:256")
        e(f"    ds_write_b32 v122, v126 offset:{4 * W_STRIDE_B + 256}")
        # X (k_dw = ld_j, ld_j+4)
        e("    ds_write_b32 v123, v118")
        e(f"    ds_write_b32 v123, v119 offset:{4 * X_STRIDE_B}")
        # s1 reduction across ld_j=0..3 via DPP row_xmask
        e("    v_mov_b32_e32 v125, 0")
        e("    v_dot4c_i32_i8 v125, 0x01010101, v118")
        e("    v_dot4c_i32_i8 v125, 0x01010101, v119")
        e("    v_add_nc_u32_dpp v125, v125, v125 row_xmask:2 row_mask:0xf bank_mask:0xf bound_ctrl:1")
        e("    v_mov_b32_dpp v126, v125 row_xmask:1 row_mask:0xf bank_mask:0xf")
        e("    s_and_saveexec_b32 s25, s23")
        e(f"    s_cbranch_execz .L_cdx_{tag}")
        e("    v_cvt_f32_f16_e32 v120, v120")
        e("    v_add_nc_u32_e32 v125, v125, v126")
        e("    v_cvt_f32_i32_e32 v125, v125")
        e("    v_mul_f32_e32 v125, v120, v125")
        e("    ds_write_b32 v124, v120")
        e("    ds_write_b32 v124, v125 offset:512")
        e(f".L_cdx_{tag}:")
        e("    s_mov_b32 exec_lo, s25")

    def commit_dm(tag: str):
        # v124 = LDS_DW[nxt] + tid*4 (s_doff is +1024)
        e("    s_and_saveexec_b32 s25, s24")
        e(f"    s_cbranch_execz .L_cdm_{tag}")
        e("    v_and_b32_e32 v125, 0x0000ffff, v121")
        e("    v_lshrrev_b32_e32 v126, 16, v121")
        e("    v_cvt_f32_f16_e32 v125, v125")
        e("    v_cvt_f32_f16_e32 v126, v126")
        e("    v_mul_f32_e32 v126, v125, v126")
        e("    ds_write_b32 v124, v125")
        e("    ds_write_b32 v124, v126 offset:1024")
        e(f".L_cdm_{tag}:")
        e("    s_mov_b32 exec_lo, s25")

    def issue_k(k_dw: int, a_base: int, b_base: int):
        w_off = k_dw * W_STRIDE_B
        x_off = k_dw * X_STRIDE_B
        e(f"    ds_read_b128 v[{a_base}:{a_base+3}], v122 offset:{w_off}")
        e(f"    ds_read_b128 v[{a_base+4}:{a_base+7}], v122 offset:{w_off + 16}")
        e(f"    ds_read_b128 v[{b_base}:{b_base+3}], v123 offset:{x_off}")

    def emit_dots(a_base: int, b_base: int):
        for r in range(8):
            for c in range(4):
                e(f"    v_dot4c_i32_i8 v{32 + r*4 + c}, v{a_base + r}, v{b_base + c}")

    e("// AUTO-GENERATED by tools/gen_fq4_sdot4_128x64.py — do not edit manually.")
    e("// Conflict-free K-major Wave32 gfx1030 AMDGPU ISA microkernel: 128x64x32 (8x4 tile, 128 VGPR, 16 KiB LDS, WGM=4)")
    e(".text")
    e('.amdgcn_target "amdgcn-amd-amdhsa--gfx1030"')
    e(".p2align 8")
    e(f".globl {SYM}")
    e(f".type {SYM},@function")
    e(f"{SYM}:")
    e("    s_load_dwordx4 s[4:7], s[0:1], 0x0")
    e("    s_load_dwordx4 s[8:11], s[0:1], 0x10")
    e("    s_load_dword   s12, s[0:1], 0x20")
    e("    v_mov_b32_e32  v115, v0")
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
    e("    s_lshl_b32     s2, s2, 7")
    e("    s_lshl_b32     s3, s3, 6")
    # Row/col byte strides
    e("    s_mul_i32      s13, s10, 132")
    e("    s_lshl_b32     s14, s10, 3")
    e("    s_mul_i32      s14, s14, 36")
    # Predicate masks & indices
    e("    v_lshrrev_b32_e32 v122, 2, v115")      # ld_idx (0..63)
    e("    v_and_b32_e32     v123, 3, v115")      # ld_j   (0..3)
    e("    v_add_nc_u32_e32  v124, s2, v122")     # w_row0
    e("    v_add_nc_u32_e32  v125, 64, v124")     # w_row1
    e("    v_cmp_lt_i32_e64  s20, v124, s11")     # w0_ok
    e("    v_cmp_lt_i32_e64  s21, v125, s11")     # w1_ok
    e("    v_add_nc_u32_e32  v126, s3, v122")     # x_col
    e("    v_cmp_lt_i32_e64  s22, v126, s12")     # x_ok
    e("    v_cmp_eq_u32_e64  s23, v123, 0")       # ld_j == 0
    e("    s_and_b32         s23, s23, s22")      # x_j0
    e("    v_cmp_lt_u32_e64  s24, v115, 128")     # tid < 128
    e("    v_add_nc_u32_e32  v121, s2, v115")     # dm_row = row0 + tid
    e("    v_cmp_lt_i32_e64  s25, v121, s11")
    e("    s_and_b32         s24, s24, s25")      # dm_ok
    # 64-bit global pointers
    e("    v_lshlrev_b32_e32 v116, 2, v123")      # ld_j * 4
    e("    v_add_nc_u32_e32  v117, 4, v116")      # 4 + ld_j * 4
    e("    v_mad_u64_u32 v[100:101], s26, v124, s13, s[4:5]")
    e("    v_add_co_u32 v100, s26, v100, v117")
    e("    v_add_co_ci_u32_e64 v101, s26, 0, v101, s26")
    e("    v_mad_u64_u32 v[102:103], s26, v125, s13, s[4:5]")
    e("    v_add_co_u32 v102, s26, v102, v117")
    e("    v_add_co_ci_u32_e64 v103, s26, 0, v103, s26")
    e("    v_mad_u64_u32 v[104:105], s26, v126, s14, s[6:7]")
    e("    v_add_co_u32 v104, s26, v104, v116")
    e("    v_add_co_ci_u32_e64 v105, s26, 0, v105, s26")
    e("    v_mad_u64_u32 v[106:107], s26, v121, s13, s[4:5]")
    # Persistent K-major LDS offsets
    e(f"    v_mul_lo_u32      v108, v123, {W_STRIDE_B}")
    e("    v_lshlrev_b32_e32 v124, 2, v122")
    e("    v_add_nc_u32_e32  v108, v124, v108")     # lds_w_wr = ld_j*544 + ld_idx*4
    e(f"    v_mul_lo_u32      v109, v123, {X_STRIDE_B}")
    e("    v_add_nc_u32_e32  v109, v124, v109")
    e(f"    v_add_nc_u32_e32  v109, {LDS_X0}, v109")  # lds_x_wr = LDS_X0 + ld_j*288 + ld_idx*4
    e(f"    v_add_nc_u32_e32  v112, {LDS_DX0}, v124") # lds_dx_wr = LDS_DX0 + ld_idx*4
    e("    v_lshrrev_b32_e32 v122, 4, v115")          # ty (0..15)
    e("    v_and_b32_e32     v123, 15, v115")         # tx (0..15)
    e("    v_lshlrev_b32_e32 v110, 5, v122")          # lds_w_rd = ty * 32
    e("    v_lshlrev_b32_e32 v111, 4, v123")
    e(f"    v_add_nc_u32_e32  v111, {LDS_X0}, v111")  # lds_x_rd = LDS_X0 + tx * 16
    e("    v_lshlrev_b32_e32 v113, 4, v123")
    e(f"    v_add_nc_u32_e32  v113, {LDS_DX0}, v113") # lds_dx_rd = LDS_DX0 + tx * 16
    e("    v_lshlrev_b32_e32 v114, 5, v122")
    e(f"    v_add_nc_u32_e32  v114, {LDS_DW0}, v114") # lds_dw_rd = LDS_DW0 + ty * 32
    # Zero c_acc[0..31]
    for r in range(32):
        e(f"    v_mov_b32_e32 v{r}, 0")
    # Prologue: load kbx=0, sb=0 and dm[0]
    e("    v_mov_b32_e32 v121, 0")
    e("    s_and_saveexec_b32 s25, s24")
    e("    s_cbranch_execz .L_skip_dm0")
    e("    global_load_dword v121, v[106:107], off slc")
    e(".L_skip_dm0:")
    e("    s_mov_b32 exec_lo, s25")
    prefetch_sb("p0")
    e("    s_waitcnt vmcnt(0)")
    e("    v_mov_b32_e32 v122, v108")
    e("    v_mov_b32_e32 v123, v109")
    e("    v_mov_b32_e32 v124, v112")
    commit_sb("p0")
    e("    v_lshlrev_b32_e32 v124, 2, v115")
    e(f"    v_add_nc_u32_e32 v124, {LDS_DW0}, v124")
    commit_dm("p0")
    for p_lo, p_hi, inc in [(100,101,16), (102,103,16), (104,105,36), (106,107,132)]:
        e(f"    v_add_co_u32 v{p_lo}, s26, v{p_lo}, {inc}")
        e(f"    v_add_co_ci_u32_e64 v{p_hi}, s26, 0, v{p_hi}, s26")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_barrier")
    e("    s_mov_b32 s15, 0")
    e("    s_mov_b32 s28, 0")
    e("    s_mov_b32 s29, 0")
    e("    s_mov_b32 s30, 0")
    e("    s_mov_b32 s31, 0")

    # Outer loop: kbx
    e(".L_kbx_loop:")
    e("    v_add_nc_u32_e32 v122, s31, v114")
    e("    ds_read_b128 v[88:91], v122")
    e("    ds_read_b128 v[92:95], v122 offset:16")
    for c in range(4):
        e(f"    v_mov_b32_e32 v{96+c}, 0")
    e("    s_mov_b32 s16, 0")

    e(".L_sb_loop:")
    e(f"    s_xor_b32 s32, s28, {LDS_W1}")
    e(f"    s_xor_b32 s33, s29, {LDS_X1 - LDS_X0}")
    e("    s_xor_b32 s34, s30, 256")
    e("    s_mov_b32 s27, 0")
    e("    s_cmp_lt_u32 s16, 7")
    e("    s_cbranch_scc1 .L_do_pf")
    e("    s_add_i32 s35, s15, 1")
    e("    s_cmp_lt_i32 s35, s10")
    e("    s_cbranch_scc0 .L_no_pf")
    e("    v_add_co_u32 v100, s26, v100, 4")
    e("    v_add_co_ci_u32_e64 v101, s26, 0, v101, s26")
    e("    v_add_co_u32 v102, s26, v102, 4")
    e("    v_add_co_ci_u32_e64 v103, s26, 0, v103, s26")
    e("    v_mov_b32_e32 v121, 0")
    e("    s_and_saveexec_b32 s25, s24")
    e("    s_cbranch_execz .L_skip_dmn")
    e("    global_load_dword v121, v[106:107], off slc")
    e(".L_skip_dmn:")
    e("    s_mov_b32 exec_lo, s25")
    e(".L_do_pf:")
    e("    s_mov_b32 s27, 1")
    prefetch_sb("lp")
    e(".L_no_pf:")
    for r in range(32, 64):
        e(f"    v_mov_b32_e32 v{r}, 0")
    e("    v_add_nc_u32_e32 v122, s28, v110")
    e("    v_add_nc_u32_e32 v123, s29, v111")
    # Register double-buffered k_dw=0..7
    issue_k(0, 64, 72)
    for k_dw in range(7):
        cur_a, cur_b = (64, 72) if (k_dw % 2 == 0) else (76, 84)
        nxt_a, nxt_b = (76, 84) if (k_dw % 2 == 0) else (64, 72)
        issue_k(k_dw + 1, nxt_a, nxt_b)
        e("    s_waitcnt lgkmcnt(3)")
        emit_dots(cur_a, cur_b)
    e("    s_waitcnt lgkmcnt(0)")
    emit_dots(76, 84)
    # Issue dx/s1 LDS reads into dead a0[0..7] while converting ci[0..31] to FP32
    e("    v_add_nc_u32_e32 v122, s30, v113")
    e("    ds_read_b128 v[64:67], v122")
    e("    ds_read_b128 v[68:71], v122 offset:512")
    for r in range(32, 64):
        e(f"    v_cvt_f32_i32_e32 v{r}, v{r}")
    e("    s_waitcnt lgkmcnt(0)")
    for c in range(4):
        e(f"    v_add_f32_e32 v{96+c}, v{96+c}, v{68+c}")
    for r in range(8):
        for c in range(4):
            e(f"    v_mul_f32_e32 v{72+c}, v{88+r}, v{64+c}")
        for c in range(4):
            e(f"    v_fmac_f32_e32 v{r*4+c}, v{72+c}, v{32+r*4+c}")
    # Commit prefetched next sb
    e("    s_cmp_eq_u32 s27, 0")
    e("    s_cbranch_scc1 .L_skip_cm")
    e("    s_waitcnt vmcnt(0)")
    e("    v_add_nc_u32_e32 v122, s32, v108")
    e("    v_add_nc_u32_e32 v123, s33, v109")
    e("    v_add_nc_u32_e32 v124, s34, v112")
    commit_sb("lp")
    e("    s_cmp_eq_u32 s16, 7")
    e("    s_cbranch_scc0 .L_skip_cm")
    e("    s_xor_b32 s35, s31, 512")
    e("    v_lshlrev_b32_e32 v124, 2, v115")
    e(f"    v_add_nc_u32_e32 v124, {LDS_DW0}, v124")
    e("    v_add_nc_u32_e32 v124, s35, v124")
    commit_dm("lp")
    e(".L_skip_cm:")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_barrier")
    e("    s_mov_b32 s28, s32")
    e("    s_mov_b32 s29, s33")
    e("    s_mov_b32 s30, s34")
    e("    s_cmp_eq_u32 s27, 0")
    e("    s_cbranch_scc1 .L_adv_done")
    for p_lo, p_hi, inc in [(100,101,16), (102,103,16), (104,105,36)]:
        e(f"    v_add_co_u32 v{p_lo}, s26, v{p_lo}, {inc}")
        e(f"    v_add_co_ci_u32_e64 v{p_hi}, s26, 0, v{p_hi}, s26")
    e(".L_adv_done:")
    e("    s_add_i32 s16, s16, 1")
    e("    s_cmp_lt_u32 s16, 8")
    e("    s_cbranch_scc1 .L_sb_loop")
    # Once-per-kbx doff * s1_acc epilogue
    e("    v_add_nc_u32_e32 v122, s31, v114")
    e("    ds_read_b128 v[64:67], v122 offset:1024")
    e("    ds_read_b128 v[68:71], v122 offset:1040")
    e("    s_waitcnt lgkmcnt(0)")
    for r in range(8):
        for c in range(4):
            e(f"    v_fmac_f32_e32 v{r*4+c}, v{64+r}, v{96+c}")
    e("    s_xor_b32 s31, s31, 512")
    e("    v_add_co_u32 v106, s26, v106, 132")
    e("    v_add_co_ci_u32_e64 v107, s26, 0, v107, s26")
    e("    s_add_i32 s15, s15, 1")
    e("    s_cmp_lt_i32 s15, s10")
    e("    s_cbranch_scc1 .L_kbx_loop")
    # Store Y[col * n_out + row] = c_acc[r][c]
    e("    v_lshrrev_b32_e32 v122, 4, v115")      # ty
    e("    v_and_b32_e32     v123, 15, v115")     # tx
    e("    v_lshlrev_b32_e32 v122, 3, v122")      # ty * 8
    e("    v_add_nc_u32_e32  v122, s2, v122")     # base_row
    e("    v_lshlrev_b32_e32 v123, 2, v123")      # tx * 4
    e("    v_add_nc_u32_e32  v123, s3, v123")     # base_col
    for c in range(4):
        e(f"    v_add_nc_u32_e32 v124, {c}, v123")
        e("    v_cmp_lt_i32_e64 s20, v124, s12")
        e("    v_mad_u64_u32 v[100:101], s26, v124, s11, 0")
        e("    v_lshlrev_b64 v[100:101], 2, v[100:101]")
        e("    v_add_co_u32 v100, s26, v100, s8")
        e("    v_add_co_ci_u32_e64 v101, s26, s9, v101, s26")
        e("    v_lshlrev_b32_e32 v125, 2, v122")
        e("    v_add_co_u32 v100, s26, v100, v125")
        e("    v_add_co_ci_u32_e64 v101, s26, 0, v101, s26")
        for r in range(8):
            e(f"    v_add_nc_u32_e32 v126, {r}, v122")
            e("    v_cmp_lt_i32_e64 s21, v126, s11")
            e("    s_and_b32 s21, s21, s20")
            e("    s_and_saveexec_b32 s25, s21")
            e(f"    global_store_dword v[100:101], v{r*4+c}, off offset:{r*4}")
            e("    s_mov_b32 exec_lo, s25")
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
    print(f"generated {p} ({len(p.read_text().splitlines())} lines)")

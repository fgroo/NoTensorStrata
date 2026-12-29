#!/usr/bin/env python3
"""Generate W4A4 Wave32 gfx1030 INT4 v_dot8_i32_i4 (129.2 TOPS peak) AMDGPU ISA microkernels:
  fq4_sdot8_q4_256_128x64_f32(W_fq4, X_q4_256, Y, n_in, n_out, T)
  fq4_sdot8_q4_256_128x128_f32(W_fq4, X_q4_256, Y, n_in, n_out, T)

Zero-unpacking W4A4:
  - FQ4_256 uint4 codes convert to signed 4-bit (q - 8) via 1-cycle v_xor_b32 0x88888888
  - doff = d_w * (off_w + 8.0f) applied ONCE per kbx=256
  - BlockQ4_256 (136 B / 256 elems):
      [0..3]   float   d_x
      [4..7]   float   s_x = d_x * sum(q4[0..255])  (signed 4-bit sum)
      [8..135] uint8_t qs[128] (split-half signed 4-bit matching FQ4_256 byte-for-byte)
  - K_STEP = 64 (only 4 barriers per kbx=256!), conflict-free K-major LDS, WGM=4 swizzle, 0 spills.
"""
import argparse
from pathlib import Path

from gen_fq4_sdot4_q8_256 import emit_metadata, emit_swizzle


def gen_128x64(out_path: Path) -> Path:
    sym = "fq4_sdot8_q4_256_128x64_f32"
    w_stride_b = 136 * 4   # 544 B
    x_stride_b = 72 * 4    # 288 B
    lds_w1 = 4352
    lds_x0, lds_x1 = 8704, 11008
    lds_dx0 = 13312        # s_sx = +512
    lds_dw0 = 14336        # s_doff = +1024
    lds_total = 16384
    n_vgpr, n_sgpr = 124, 44

    # VGPR map (124 VGPRs):
    #  v[0:31] c_acc[8][4], v[32:63] ci[8][4]
    #  v[64:71] a0[8], v[72:75] b0[4], v[76:83] a1[8], v[84:87] b1[4]
    #  v[88:89] w_ptr0, v[90:91] w_ptr1, v[92:93] x_ptr, v[94:95] dm_ptr, v[96:97] dxs_ptr
    #  v98 lds_w_wr, v99 lds_x_wr, v100 lds_w_rd, v101 lds_x_rd, v102 lds_dw_rd, v103 lds_dx_rd, v104 tid_bak
    #  v105 p_q0a, v106 p_q0b, v107 p_q1a, v108 p_q1b, v109 p_x0a, v110 p_x0b, v111 p_dm, v[112:113] p_dxs
    #  v114..121 tmp0..tmp7
    lines = []
    e = lines.append

    def prefetch_p(tag: str):
        for r in range(105, 111):
            e(f"    v_mov_b32_e32 v{r}, 0")
        e("    s_and_saveexec_b32 s25, s20")
        e(f"    s_cbranch_execz .L_pw0_{tag}")
        e("    s_clause 0x1")
        e("    global_load_dword v105, v[88:89], off offset:0 slc")
        e("    global_load_dword v106, v[88:89], off offset:16 slc")
        e(f".L_pw0_{tag}:")
        e("    s_mov_b32 exec_lo, s25")
        e("    s_and_saveexec_b32 s25, s21")
        e(f"    s_cbranch_execz .L_pw1_{tag}")
        e("    s_clause 0x1")
        e("    global_load_dword v107, v[90:91], off offset:0 slc")
        e("    global_load_dword v108, v[90:91], off offset:16 slc")
        e(f".L_pw1_{tag}:")
        e("    s_mov_b32 exec_lo, s25")
        e("    s_and_saveexec_b32 s25, s22")
        e(f"    s_cbranch_execz .L_px_{tag}")
        e("    s_clause 0x1")
        e("    global_load_dword v109, v[92:93], off offset:0")
        e("    global_load_dword v110, v[92:93], off offset:16")
        e(f".L_px_{tag}:")
        e("    s_mov_b32 exec_lo, s25")

    def commit_p():
        # Zero-unpacking: 1-cycle XOR 0x88888888 converts uint4 [0..15] -> int4 [-8..+7]!
        e("    v_xor_b32_e32 v116, 0x88888888, v105")
        e("    v_xor_b32_e32 v117, 0x88888888, v106")
        e("    ds_write_b32 v114, v116")
        e(f"    ds_write_b32 v114, v117 offset:{4 * w_stride_b}")
        e("    v_xor_b32_e32 v116, 0x88888888, v107")
        e("    v_xor_b32_e32 v117, 0x88888888, v108")
        e("    ds_write_b32 v114, v116 offset:256")
        e(f"    ds_write_b32 v114, v117 offset:{4 * w_stride_b + 256}")
        e("    ds_write_b32 v115, v109")
        e(f"    ds_write_b32 v115, v110 offset:{4 * x_stride_b}")

    def commit_scales(tag: str, dw_off_expr: str, dx_off_expr: str):
        e("    s_and_saveexec_b32 s25, s23")
        e(f"    s_cbranch_execz .L_cdm_{tag}")
        e("    v_and_b32_e32 v116, 0x0000ffff, v111")
        e("    v_lshrrev_b32_e32 v117, 16, v111")
        e("    v_cvt_f32_f16_e32 v116, v116")
        e("    v_cvt_f32_f16_e32 v117, v117")
        e("    v_add_f32_e32 v117, 0x41000000, v117")   # off + 8.0f
        e("    v_mul_f32_e32 v117, v116, v117")         # d * (off + 8.0f)
        e("    v_lshlrev_b32_e32 v118, 2, v104")
        e(f"    v_add_nc_u32_e32 v118, {lds_dw0}, v118")
        if dw_off_expr:
            e(f"    v_add_nc_u32_e32 v118, {dw_off_expr}, v118")
        e("    ds_write_b32 v118, v116")
        e("    ds_write_b32 v118, v117 offset:1024")
        e(f".L_cdm_{tag}:")
        e("    s_mov_b32 exec_lo, s25")
        e("    s_and_saveexec_b32 s25, s24")
        e(f"    s_cbranch_execz .L_cdx_{tag}")
        e("    v_lshlrev_b32_e32 v118, 2, v104")
        e(f"    v_add_nc_u32_e32 v118, {lds_dx0}, v118")
        if dx_off_expr:
            e(f"    v_add_nc_u32_e32 v118, {dx_off_expr}, v118")
        e("    ds_write_b32 v118, v112")
        e("    ds_write_b32 v118, v113 offset:512")
        e(f".L_cdx_{tag}:")
        e("    s_mov_b32 exec_lo, s25")

    def issue_k(k_dw: int, a_base: int, b_base: int):
        e(f"    ds_read_b128 v[{a_base}:{a_base+3}], v114 offset:{k_dw * w_stride_b}")
        e(f"    ds_read_b128 v[{a_base+4}:{a_base+7}], v114 offset:{k_dw * w_stride_b + 16}")
        e(f"    ds_read_b128 v[{b_base}:{b_base+3}], v115 offset:{k_dw * x_stride_b}")

    def emit_dots(a_base: int, b_base: int):
        for r in range(8):
            for c in range(4):
                ci = 32 + r * 4 + c
                e(f"    v_dot8_i32_i4 v{ci}, v{a_base + r}, v{b_base + c}, v{ci}")

    e("// AUTO-GENERATED by tools/gen_fq4_sdot8_q4_256.py — do not edit manually.")
    e("// W4A4 FQ4_256 x Q4_256 -> FP32 128x64x64 (v_dot8_i32_i4 129.2T peak, 124 VGPR, 16 KiB LDS, WGM=4)")
    e(".text")
    e('.amdgcn_target "amdgcn-amd-amdhsa--gfx1030"')
    e(".p2align 8")
    e(f".globl {sym}")
    e(f".type {sym},@function")
    e(f"{sym}:")
    e("    s_load_dwordx4 s[4:7], s[0:1], 0x0")
    e("    s_load_dwordx4 s[8:11], s[0:1], 0x10")
    e("    s_load_dword   s12, s[0:1], 0x20")
    e("    v_mov_b32_e32  v104, v0")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_ashr_i32     s10, s10, 8")
    e("    s_cmp_le_i32   s10, 0")
    e("    s_cbranch_scc1 .L_done")
    e("    s_cmp_le_i32   s11, 0")
    e("    s_cbranch_scc1 .L_done")
    e("    s_cmp_le_i32   s12, 0")
    e("    s_cbranch_scc1 .L_done")
    emit_swizzle(e, 128, 64, 7, 6)
    e("    s_mul_i32      s13, s10, 132")
    e("    s_mul_i32      s14, s10, 136")
    # Masks
    e("    v_lshrrev_b32_e32 v114, 2, v104")
    e("    v_and_b32_e32     v115, 3, v104")
    e("    v_add_nc_u32_e32  v116, s2, v114")
    e("    v_add_nc_u32_e32  v117, 64, v116")
    e("    v_cmp_lt_i32_e64  s20, v116, s11")
    e("    v_cmp_lt_i32_e64  s21, v117, s11")
    e("    v_add_nc_u32_e32  v118, s3, v114")
    e("    v_cmp_lt_i32_e64  s22, v118, s12")
    e("    v_cmp_lt_u32_e64  s23, v104, 128")
    e("    v_add_nc_u32_e32  v119, s2, v104")
    e("    v_cmp_lt_i32_e64  s25, v119, s11")
    e("    s_and_b32         s23, s23, s25")
    e("    v_cmp_lt_u32_e64  s24, v104, 64")
    e("    v_add_nc_u32_e32  v120, s3, v104")
    e("    v_cmp_lt_i32_e64  s25, v120, s12")
    e("    s_and_b32         s24, s24, s25")
    # Global pointers
    e("    v_lshlrev_b32_e32 v105, 2, v115")
    e("    v_add_nc_u32_e32  v106, 4, v105")
    e("    v_add_nc_u32_e32  v107, 8, v105")
    e("    v_mad_u64_u32 v[88:89], s26, v116, s13, s[4:5]")
    e("    v_add_co_u32 v88, s26, v88, v106")
    e("    v_add_co_ci_u32_e64 v89, s26, 0, v89, s26")
    e("    v_mad_u64_u32 v[90:91], s26, v117, s13, s[4:5]")
    e("    v_add_co_u32 v90, s26, v90, v106")
    e("    v_add_co_ci_u32_e64 v91, s26, 0, v91, s26")
    e("    v_mad_u64_u32 v[92:93], s26, v118, s14, s[6:7]")
    e("    v_add_co_u32 v92, s26, v92, v107")
    e("    v_add_co_ci_u32_e64 v93, s26, 0, v93, s26")
    e("    v_mad_u64_u32 v[94:95], s26, v119, s13, s[4:5]")
    e("    v_mad_u64_u32 v[96:97], s26, v120, s14, s[6:7]")
    # K-major LDS offsets
    e(f"    v_mul_lo_u32      v98, v115, {w_stride_b}")
    e("    v_lshlrev_b32_e32 v121, 2, v114")
    e("    v_add_nc_u32_e32  v98, v121, v98")
    e(f"    v_mul_lo_u32      v99, v115, {x_stride_b}")
    e("    v_add_nc_u32_e32  v99, v121, v99")
    e(f"    v_add_nc_u32_e32  v99, {lds_x0}, v99")
    e("    v_lshrrev_b32_e32 v114, 4, v104")
    e("    v_and_b32_e32     v115, 15, v104")
    e("    v_lshlrev_b32_e32 v100, 5, v114")
    e("    v_lshlrev_b32_e32 v101, 4, v115")
    e(f"    v_add_nc_u32_e32  v101, {lds_x0}, v101")
    e("    v_lshlrev_b32_e32 v102, 5, v114")
    e(f"    v_add_nc_u32_e32  v102, {lds_dw0}, v102")
    e("    v_lshlrev_b32_e32 v103, 4, v115")
    e(f"    v_add_nc_u32_e32  v103, {lds_dx0}, v103")
    for r in range(32):
        e(f"    v_mov_b32_e32 v{r}, 0")
    # Prologue
    e("    v_mov_b32_e32 v111, 0")
    e("    s_and_saveexec_b32 s25, s23")
    e("    s_cbranch_execz .L_skip_dm0")
    e("    global_load_dword v111, v[94:95], off slc")
    e(".L_skip_dm0:")
    e("    s_mov_b32 exec_lo, s25")
    e("    v_mov_b32_e32 v112, 0")
    e("    v_mov_b32_e32 v113, 0")
    e("    s_and_saveexec_b32 s25, s24")
    e("    s_cbranch_execz .L_skip_dxs0")
    e("    global_load_dwordx2 v[112:113], v[96:97], off")
    e(".L_skip_dxs0:")
    e("    s_mov_b32 exec_lo, s25")
    prefetch_p("p0")
    e("    s_waitcnt vmcnt(0)")
    e("    v_mov_b32_e32 v114, v98")
    e("    v_mov_b32_e32 v115, v99")
    commit_p()
    commit_scales("p0", "", "")
    for p_lo, p_hi, inc in [(88,89,32), (90,91,32), (92,93,32), (94,95,132), (96,97,136)]:
        e(f"    v_add_co_u32 v{p_lo}, s26, v{p_lo}, {inc}")
        e(f"    v_add_co_ci_u32_e64 v{p_hi}, s26, 0, v{p_hi}, s26")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_barrier")
    e("    s_mov_b32 s15, 0")
    e("    s_mov_b32 s28, 0")
    e("    s_mov_b32 s29, 0")
    e("    s_mov_b32 s30, 0")
    e("    s_mov_b32 s31, 0")
    # Outer loop: kbx (256 elems = 4 x K_STEP=64)
    e(".L_kbx_loop:")
    for r in range(32, 64):
        e(f"    v_mov_b32_e32 v{r}, 0")
    e("    s_mov_b32 s16, 0")
    e(".L_p_loop:")
    e(f"    s_xor_b32 s32, s28, {lds_w1}")
    e(f"    s_xor_b32 s33, s29, {lds_x1 - lds_x0}")
    e("    s_mov_b32 s27, 0")
    e("    s_cmp_lt_u32 s16, 3")
    e("    s_cbranch_scc1 .L_do_pf")
    e("    s_add_i32 s36, s15, 1")
    e("    s_cmp_lt_i32 s36, s10")
    e("    s_cbranch_scc0 .L_no_pf")
    e("    v_add_co_u32 v88, s26, v88, 4")
    e("    v_add_co_ci_u32_e64 v89, s26, 0, v89, s26")
    e("    v_add_co_u32 v90, s26, v90, 4")
    e("    v_add_co_ci_u32_e64 v91, s26, 0, v91, s26")
    e("    v_add_co_u32 v92, s26, v92, 8")
    e("    v_add_co_ci_u32_e64 v93, s26, 0, v93, s26")
    e("    v_mov_b32_e32 v111, 0")
    e("    s_and_saveexec_b32 s25, s23")
    e("    s_cbranch_execz .L_skip_dmn")
    e("    global_load_dword v111, v[94:95], off slc")
    e(".L_skip_dmn:")
    e("    s_mov_b32 exec_lo, s25")
    e("    v_mov_b32_e32 v112, 0")
    e("    v_mov_b32_e32 v113, 0")
    e("    s_and_saveexec_b32 s25, s24")
    e("    s_cbranch_execz .L_skip_dxsn")
    e("    global_load_dwordx2 v[112:113], v[96:97], off")
    e(".L_skip_dxsn:")
    e("    s_mov_b32 exec_lo, s25")
    e(".L_do_pf:")
    e("    s_mov_b32 s27, 1")
    prefetch_p("lp")
    e(".L_no_pf:")
    e("    v_add_nc_u32_e32 v114, s28, v100")
    e("    v_add_nc_u32_e32 v115, s29, v101")
    issue_k(0, 64, 72)
    for k_dw in range(7):
        cur_a, cur_b = (64, 72) if (k_dw % 2 == 0) else (76, 84)
        nxt_a, nxt_b = (76, 84) if (k_dw % 2 == 0) else (64, 72)
        issue_k(k_dw + 1, nxt_a, nxt_b)
        e("    s_waitcnt lgkmcnt(3)")
        emit_dots(cur_a, cur_b)
    e("    s_waitcnt lgkmcnt(0)")
    emit_dots(76, 84)
    e("    s_cmp_eq_u32 s27, 0")
    e("    s_cbranch_scc1 .L_skip_cm")
    e("    s_waitcnt vmcnt(0)")
    e("    v_add_nc_u32_e32 v114, s32, v98")
    e("    v_add_nc_u32_e32 v115, s33, v99")
    commit_p()
    e("    s_cmp_eq_u32 s16, 3")
    e("    s_cbranch_scc0 .L_skip_cm")
    e("    s_xor_b32 s34, s30, 512")
    e("    s_xor_b32 s35, s31, 256")
    commit_scales("lp", "s34", "s35")
    e(".L_skip_cm:")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_barrier")
    e("    s_mov_b32 s28, s32")
    e("    s_mov_b32 s29, s33")
    e("    s_cmp_eq_u32 s27, 0")
    e("    s_cbranch_scc1 .L_adv_done")
    for p_lo, p_hi, inc in [(88,89,32), (90,91,32), (92,93,32)]:
        e(f"    v_add_co_u32 v{p_lo}, s26, v{p_lo}, {inc}")
        e(f"    v_add_co_ci_u32_e64 v{p_hi}, s26, 0, v{p_hi}, s26")
    e(".L_adv_done:")
    e("    s_add_i32 s16, s16, 1")
    e("    s_cmp_lt_u32 s16, 4")
    e("    s_cbranch_scc1 .L_p_loop")
    # Once-per-kbx rescale
    e("    v_add_nc_u32_e32 v114, s30, v102")
    e("    v_add_nc_u32_e32 v115, s31, v103")
    e("    ds_read_b128 v[64:67], v114")
    e("    ds_read_b128 v[68:71], v114 offset:16")
    e("    ds_read_b128 v[76:79], v114 offset:1024")
    e("    ds_read_b128 v[80:83], v114 offset:1040")
    e("    ds_read_b128 v[72:75], v115")
    e("    ds_read_b128 v[84:87], v115 offset:512")
    for r in range(32, 64):
        e(f"    v_cvt_f32_i32_e32 v{r}, v{r}")
    e("    s_waitcnt lgkmcnt(0)")
    for r in range(8):
        for c in range(4):
            e(f"    v_mul_f32_e32 v{114+c}, v{64+r}, v{72+c}")
        for c in range(4):
            e(f"    v_fmac_f32_e32 v{r*4+c}, v{114+c}, v{32+r*4+c}")
            e(f"    v_fmac_f32_e32 v{r*4+c}, v{76+r}, v{84+c}")
    e("    s_xor_b32 s30, s30, 512")
    e("    s_xor_b32 s31, s31, 256")
    for p_lo, p_hi, inc in [(94,95,132), (96,97,136)]:
        e(f"    v_add_co_u32 v{p_lo}, s26, v{p_lo}, {inc}")
        e(f"    v_add_co_ci_u32_e64 v{p_hi}, s26, 0, v{p_hi}, s26")
    e("    s_add_i32 s15, s15, 1")
    e("    s_cmp_lt_i32 s15, s10")
    e("    s_cbranch_scc1 .L_kbx_loop")
    # Epilogue store
    e("    v_lshrrev_b32_e32 v114, 4, v104")
    e("    v_and_b32_e32     v115, 15, v104")
    e("    v_lshlrev_b32_e32 v114, 3, v114")
    e("    v_add_nc_u32_e32  v114, s2, v114")
    e("    v_lshlrev_b32_e32 v115, 2, v115")
    e("    v_add_nc_u32_e32  v115, s3, v115")
    for c in range(4):
        e(f"    v_add_nc_u32_e32 v116, {c}, v115")
        e("    v_cmp_lt_i32_e64 s20, v116, s12")
        e("    v_mad_u64_u32 v[88:89], s26, v116, s11, 0")
        e("    v_lshlrev_b64 v[88:89], 2, v[88:89]")
        e("    v_add_co_u32 v88, s26, v88, s8")
        e("    v_add_co_ci_u32_e64 v89, s26, s9, v89, s26")
        e("    v_lshlrev_b32_e32 v117, 2, v114")
        e("    v_add_co_u32 v88, s26, v88, v117")
        e("    v_add_co_ci_u32_e64 v89, s26, 0, v89, s26")
        for r in range(8):
            e(f"    v_add_nc_u32_e32 v118, {r}, v114")
            e("    v_cmp_lt_i32_e64 s21, v118, s11")
            e("    s_and_b32 s21, s21, s20")
            e("    s_and_saveexec_b32 s25, s21")
            e(f"    global_store_dword v[88:89], v{r*4+c}, off offset:{r*4}")
            e("    s_mov_b32 exec_lo, s25")
    emit_metadata(e, sym, lds_total, n_vgpr, n_sgpr)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")
    return out_path


def gen_128x128(out_path: Path) -> Path:
    sym = "fq4_sdot8_q4_256_128x128_f32"
    stride_b = 136 * 4     # 544 B
    lds_w1 = 4352
    lds_x0, lds_x1 = 8704, 13056
    lds_dx0 = 17408        # s_sx = +1024
    lds_dw0 = 19456        # s_doff = +1024
    lds_total = 21504
    n_vgpr, n_sgpr = 200, 44

    # VGPR map (200 VGPRs):
    #  v[0:63] c_acc[8][8], v[64:127] ci[8][8]
    #  v[128:135] a0[8], v[136:143] b0[8], v[144:151] a1[8], v[152:159] b1[8]
    #  v[160:161] w_ptr0, v[162:163] w_ptr1, v[164:165] x_ptr0, v[166:167] x_ptr1
    #  v[168:169] dm_ptr, v[170:171] dxs_ptr
    #  v172 lds_w_wr, v173 lds_x_wr, v174 lds_w_rd, v175 lds_x_rd, v176 lds_dw_rd, v177 lds_dx_rd, v178 tid_bak
    #  v179 p_q0a, v180 p_q0b, v181 p_q1a, v182 p_q1b
    #  v183 p_x0a, v184 p_x0b, v185 p_x1a, v186 p_x1b
    #  v187 p_dm, v[188:189] p_dxs
    #  v190..199 tmp0..tmp9
    lines = []
    e = lines.append

    def prefetch_p(tag: str):
        for r in range(179, 187):
            e(f"    v_mov_b32_e32 v{r}, 0")
        e("    s_and_saveexec_b32 s26, s20")
        e(f"    s_cbranch_execz .L_pw0_{tag}")
        e("    s_clause 0x1")
        e("    global_load_dword v179, v[160:161], off offset:0 slc")
        e("    global_load_dword v180, v[160:161], off offset:16 slc")
        e(f".L_pw0_{tag}:")
        e("    s_mov_b32 exec_lo, s26")
        e("    s_and_saveexec_b32 s26, s21")
        e(f"    s_cbranch_execz .L_pw1_{tag}")
        e("    s_clause 0x1")
        e("    global_load_dword v181, v[162:163], off offset:0 slc")
        e("    global_load_dword v182, v[162:163], off offset:16 slc")
        e(f".L_pw1_{tag}:")
        e("    s_mov_b32 exec_lo, s26")
        e("    s_and_saveexec_b32 s26, s22")
        e(f"    s_cbranch_execz .L_px0_{tag}")
        e("    s_clause 0x1")
        e("    global_load_dword v183, v[164:165], off offset:0")
        e("    global_load_dword v184, v[164:165], off offset:16")
        e(f".L_px0_{tag}:")
        e("    s_mov_b32 exec_lo, s26")
        e("    s_and_saveexec_b32 s26, s23")
        e(f"    s_cbranch_execz .L_px1_{tag}")
        e("    s_clause 0x1")
        e("    global_load_dword v185, v[166:167], off offset:0")
        e("    global_load_dword v186, v[166:167], off offset:16")
        e(f".L_px1_{tag}:")
        e("    s_mov_b32 exec_lo, s26")

    def commit_p():
        e("    v_xor_b32_e32 v192, 0x88888888, v179")
        e("    v_xor_b32_e32 v193, 0x88888888, v180")
        e("    ds_write_b32 v190, v192")
        e(f"    ds_write_b32 v190, v193 offset:{4 * stride_b}")
        e("    v_xor_b32_e32 v192, 0x88888888, v181")
        e("    v_xor_b32_e32 v193, 0x88888888, v182")
        e("    ds_write_b32 v190, v192 offset:256")
        e(f"    ds_write_b32 v190, v193 offset:{4 * stride_b + 256}")
        e("    ds_write_b32 v191, v183")
        e(f"    ds_write_b32 v191, v184 offset:{4 * stride_b}")
        e("    ds_write_b32 v191, v185 offset:256")
        e(f"    ds_write_b32 v191, v186 offset:{4 * stride_b + 256}")

    def commit_scales(tag: str, dw_off_expr: str, dx_off_expr: str):
        e("    s_and_saveexec_b32 s26, s24")
        e(f"    s_cbranch_execz .L_cdm_{tag}")
        e("    v_and_b32_e32 v192, 0x0000ffff, v187")
        e("    v_lshrrev_b32_e32 v193, 16, v187")
        e("    v_cvt_f32_f16_e32 v192, v192")
        e("    v_cvt_f32_f16_e32 v193, v193")
        e("    v_add_f32_e32 v193, 0x41000000, v193")   # off + 8.0f
        e("    v_mul_f32_e32 v193, v192, v193")         # d * (off + 8.0f)
        e("    v_lshlrev_b32_e32 v194, 2, v178")
        e(f"    v_add_nc_u32_e32 v194, {lds_dw0}, v194")
        if dw_off_expr:
            e(f"    v_add_nc_u32_e32 v194, {dw_off_expr}, v194")
        e("    ds_write_b32 v194, v192")
        e("    ds_write_b32 v194, v193 offset:1024")
        e(f".L_cdm_{tag}:")
        e("    s_mov_b32 exec_lo, s26")
        e("    s_and_saveexec_b32 s26, s25")
        e(f"    s_cbranch_execz .L_cdx_{tag}")
        e("    v_lshlrev_b32_e32 v194, 2, v178")
        e(f"    v_add_nc_u32_e32 v194, {lds_dx0}, v194")
        if dx_off_expr:
            e(f"    v_add_nc_u32_e32 v194, {dx_off_expr}, v194")
        e("    ds_write_b32 v194, v188")
        e("    ds_write_b32 v194, v189 offset:1024")
        e(f".L_cdx_{tag}:")
        e("    s_mov_b32 exec_lo, s26")

    def issue_k(k_dw: int, a_base: int, b_base: int):
        off = k_dw * stride_b
        e(f"    ds_read_b128 v[{a_base}:{a_base+3}], v190 offset:{off}")
        e(f"    ds_read_b128 v[{a_base+4}:{a_base+7}], v190 offset:{off + 16}")
        # Strided B tile: col_lo = tx*4..+3, col_hi = tx*4+64..+67 -> cuts 4-way bank conflict to 2-way
        e(f"    ds_read_b128 v[{b_base}:{b_base+3}], v191 offset:{off}")
        e(f"    ds_read_b128 v[{b_base+4}:{b_base+7}], v191 offset:{off + 256}")

    def emit_dots(a_base: int, b_base: int):
        for r in range(8):
            for c in range(8):
                ci = 64 + r * 8 + c
                e(f"    v_dot8_i32_i4 v{ci}, v{a_base + r}, v{b_base + c}, v{ci}")

    e("// AUTO-GENERATED by tools/gen_fq4_sdot8_q4_256.py — do not edit manually.")
    e("// W4A4 FQ4_256 x Q4_256 -> FP32 128x128x64 (v_dot8_i32_i4 129.2T peak, 200 VGPR, 21 KiB LDS, WGM=4)")
    e(".text")
    e('.amdgcn_target "amdgcn-amd-amdhsa--gfx1030"')
    e(".p2align 8")
    e(f".globl {sym}")
    e(f".type {sym},@function")
    e(f"{sym}:")
    e("    s_load_dwordx4 s[4:7], s[0:1], 0x0")
    e("    s_load_dwordx4 s[8:11], s[0:1], 0x10")
    e("    s_load_dword   s12, s[0:1], 0x20")
    e("    v_mov_b32_e32  v178, v0")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_ashr_i32     s10, s10, 8")
    e("    s_cmp_le_i32   s10, 0")
    e("    s_cbranch_scc1 .L_done")
    e("    s_cmp_le_i32   s11, 0")
    e("    s_cbranch_scc1 .L_done")
    e("    s_cmp_le_i32   s12, 0")
    e("    s_cbranch_scc1 .L_done")
    emit_swizzle(e, 128, 128, 7, 7)
    e("    s_mul_i32      s13, s10, 132")
    e("    s_mul_i32      s14, s10, 136")
    # Masks
    e("    v_lshrrev_b32_e32 v190, 2, v178")
    e("    v_and_b32_e32     v191, 3, v178")
    e("    v_add_nc_u32_e32  v192, s2, v190")
    e("    v_add_nc_u32_e32  v193, 64, v192")
    e("    v_cmp_lt_i32_e64  s20, v192, s11")
    e("    v_cmp_lt_i32_e64  s21, v193, s11")
    e("    v_add_nc_u32_e32  v194, s3, v190")
    e("    v_add_nc_u32_e32  v195, 64, v194")
    e("    v_cmp_lt_i32_e64  s22, v194, s12")
    e("    v_cmp_lt_i32_e64  s23, v195, s12")
    e("    v_cmp_lt_u32_e64  s24, v178, 128")
    e("    v_add_nc_u32_e32  v196, s2, v178")
    e("    v_cmp_lt_i32_e64  s26, v196, s11")
    e("    s_and_b32         s24, s24, s26")
    e("    v_cmp_lt_u32_e64  s25, v178, 128")
    e("    v_add_nc_u32_e32  v197, s3, v178")
    e("    v_cmp_lt_i32_e64  s26, v197, s12")
    e("    s_and_b32         s25, s25, s26")
    # Global pointers
    e("    v_lshlrev_b32_e32 v179, 2, v191")
    e("    v_add_nc_u32_e32  v180, 4, v179")
    e("    v_add_nc_u32_e32  v181, 8, v179")
    e("    v_mad_u64_u32 v[160:161], s28, v192, s13, s[4:5]")
    e("    v_add_co_u32 v160, s28, v160, v180")
    e("    v_add_co_ci_u32_e64 v161, s28, 0, v161, s28")
    e("    v_mad_u64_u32 v[162:163], s28, v193, s13, s[4:5]")
    e("    v_add_co_u32 v162, s28, v162, v180")
    e("    v_add_co_ci_u32_e64 v163, s28, 0, v163, s28")
    e("    v_mad_u64_u32 v[164:165], s28, v194, s14, s[6:7]")
    e("    v_add_co_u32 v164, s28, v164, v181")
    e("    v_add_co_ci_u32_e64 v165, s28, 0, v165, s28")
    e("    v_mad_u64_u32 v[166:167], s28, v195, s14, s[6:7]")
    e("    v_add_co_u32 v166, s28, v166, v181")
    e("    v_add_co_ci_u32_e64 v167, s28, 0, v167, s28")
    e("    v_mad_u64_u32 v[168:169], s28, v196, s13, s[4:5]")
    e("    v_mad_u64_u32 v[170:171], s28, v197, s14, s[6:7]")
    # K-major LDS offsets
    e(f"    v_mul_lo_u32      v172, v191, {stride_b}")
    e("    v_lshlrev_b32_e32 v198, 2, v190")
    e("    v_add_nc_u32_e32  v172, v198, v172")
    e(f"    v_add_nc_u32_e32  v173, {lds_x0}, v172")
    e("    v_lshrrev_b32_e32 v190, 4, v178")
    e("    v_and_b32_e32     v191, 15, v178")
    e("    v_lshlrev_b32_e32 v174, 5, v190")
    e("    v_lshlrev_b32_e32 v175, 4, v191")
    e(f"    v_add_nc_u32_e32  v175, {lds_x0}, v175")
    e("    v_lshlrev_b32_e32 v176, 5, v190")
    e(f"    v_add_nc_u32_e32  v176, {lds_dw0}, v176")
    e("    v_lshlrev_b32_e32 v177, 4, v191")
    e(f"    v_add_nc_u32_e32  v177, {lds_dx0}, v177")
    for r in range(64):
        e(f"    v_mov_b32_e32 v{r}, 0")
    # Prologue
    e("    v_mov_b32_e32 v187, 0")
    e("    s_and_saveexec_b32 s26, s24")
    e("    s_cbranch_execz .L_skip_dm0")
    e("    global_load_dword v187, v[168:169], off slc")
    e(".L_skip_dm0:")
    e("    s_mov_b32 exec_lo, s26")
    e("    v_mov_b32_e32 v188, 0")
    e("    v_mov_b32_e32 v189, 0")
    e("    s_and_saveexec_b32 s26, s25")
    e("    s_cbranch_execz .L_skip_dxs0")
    e("    global_load_dwordx2 v[188:189], v[170:171], off")
    e(".L_skip_dxs0:")
    e("    s_mov_b32 exec_lo, s26")
    prefetch_p("p0")
    e("    s_waitcnt vmcnt(0)")
    e("    v_mov_b32_e32 v190, v172")
    e("    v_mov_b32_e32 v191, v173")
    commit_p()
    commit_scales("p0", "", "")
    for p_lo, p_hi, inc in [(160,161,32),(162,163,32),(164,165,32),(166,167,32),(168,169,132),(170,171,136)]:
        e(f"    v_add_co_u32 v{p_lo}, s28, v{p_lo}, {inc}")
        e(f"    v_add_co_ci_u32_e64 v{p_hi}, s28, 0, v{p_hi}, s28")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_barrier")
    e("    s_mov_b32 s15, 0")
    e("    s_mov_b32 s29, 0")
    e("    s_mov_b32 s30, 0")
    # Outer loop: kbx
    e(".L_kbx_loop:")
    for r in range(64, 128):
        e(f"    v_mov_b32_e32 v{r}, 0")
    e("    s_mov_b32 s16, 0")
    e(".L_p_loop:")
    e(f"    s_xor_b32 s32, s29, {lds_w1}")
    e("    s_mov_b32 s34, 0")
    e("    s_cmp_lt_u32 s16, 3")
    e("    s_cbranch_scc1 .L_do_pf")
    e("    s_add_i32 s35, s15, 1")
    e("    s_cmp_lt_i32 s35, s10")
    e("    s_cbranch_scc0 .L_no_pf")
    for p_lo, p_hi, inc in [(160,161,4),(162,163,4),(164,165,8),(166,167,8)]:
        e(f"    v_add_co_u32 v{p_lo}, s28, v{p_lo}, {inc}")
        e(f"    v_add_co_ci_u32_e64 v{p_hi}, s28, 0, v{p_hi}, s28")
    e("    v_mov_b32_e32 v187, 0")
    e("    s_and_saveexec_b32 s26, s24")
    e("    s_cbranch_execz .L_skip_dmn")
    e("    global_load_dword v187, v[168:169], off slc")
    e(".L_skip_dmn:")
    e("    s_mov_b32 exec_lo, s26")
    e("    v_mov_b32_e32 v188, 0")
    e("    v_mov_b32_e32 v189, 0")
    e("    s_and_saveexec_b32 s26, s25")
    e("    s_cbranch_execz .L_skip_dxsn")
    e("    global_load_dwordx2 v[188:189], v[170:171], off")
    e(".L_skip_dxsn:")
    e("    s_mov_b32 exec_lo, s26")
    e(".L_do_pf:")
    e("    s_mov_b32 s34, 1")
    prefetch_p("lp")
    e(".L_no_pf:")
    e("    v_add_nc_u32_e32 v190, s29, v174")
    e("    v_add_nc_u32_e32 v191, s29, v175")
    issue_k(0, 128, 136)
    for k_dw in range(7):
        cur_a, cur_b = (128, 136) if (k_dw % 2 == 0) else (144, 152)
        nxt_a, nxt_b = (144, 152) if (k_dw % 2 == 0) else (128, 136)
        issue_k(k_dw + 1, nxt_a, nxt_b)
        e("    s_waitcnt lgkmcnt(4)")
        emit_dots(cur_a, cur_b)
    e("    s_waitcnt lgkmcnt(0)")
    emit_dots(144, 152)
    e("    s_cmp_eq_u32 s34, 0")
    e("    s_cbranch_scc1 .L_skip_cm")
    e("    s_waitcnt vmcnt(0)")
    e("    v_add_nc_u32_e32 v190, s32, v172")
    e("    v_add_nc_u32_e32 v191, s32, v173")
    commit_p()
    e("    s_cmp_eq_u32 s16, 3")
    e("    s_cbranch_scc0 .L_skip_cm")
    e("    s_xor_b32 s35, s30, 512")
    commit_scales("lp", "s35", "s35")
    e(".L_skip_cm:")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_barrier")
    e("    s_mov_b32 s29, s32")
    e("    s_cmp_eq_u32 s34, 0")
    e("    s_cbranch_scc1 .L_adv_done")
    for p_lo, p_hi, inc in [(160,161,32),(162,163,32),(164,165,32),(166,167,32)]:
        e(f"    v_add_co_u32 v{p_lo}, s28, v{p_lo}, {inc}")
        e(f"    v_add_co_ci_u32_e64 v{p_hi}, s28, 0, v{p_hi}, s28")
    e(".L_adv_done:")
    e("    s_add_i32 s16, s16, 1")
    e("    s_cmp_lt_u32 s16, 4")
    e("    s_cbranch_scc1 .L_p_loop")
    # Once-per-kbx rescale
    e("    v_add_nc_u32_e32 v190, s30, v176")
    e("    v_add_nc_u32_e32 v191, s30, v177")
    e("    ds_read_b128 v[128:131], v190")
    e("    ds_read_b128 v[132:135], v190 offset:16")
    e("    ds_read_b128 v[144:147], v190 offset:1024")
    e("    ds_read_b128 v[148:151], v190 offset:1040")
    e("    ds_read_b128 v[136:139], v191")
    e("    ds_read_b128 v[140:143], v191 offset:256")
    e("    ds_read_b128 v[152:155], v191 offset:1024")
    e("    ds_read_b128 v[156:159], v191 offset:1280")
    for r in range(64, 128):
        e(f"    v_cvt_f32_i32_e32 v{r}, v{r}")
    e("    s_waitcnt lgkmcnt(0)")
    for r in range(8):
        for c in range(8):
            e(f"    v_mul_f32_e32 v{190+c}, v{128+r}, v{136+c}")
        for c in range(8):
            e(f"    v_fmac_f32_e32 v{r*8+c}, v{190+c}, v{64+r*8+c}")
            e(f"    v_fmac_f32_e32 v{r*8+c}, v{144+r}, v{152+c}")
    e("    s_xor_b32 s30, s30, 512")
    for p_lo, p_hi, inc in [(168,169,132),(170,171,136)]:
        e(f"    v_add_co_u32 v{p_lo}, s28, v{p_lo}, {inc}")
        e(f"    v_add_co_ci_u32_e64 v{p_hi}, s28, 0, v{p_hi}, s28")
    e("    s_add_i32 s15, s15, 1")
    e("    s_cmp_lt_i32 s15, s10")
    e("    s_cbranch_scc1 .L_kbx_loop")
    # Epilogue store
    e("    v_lshrrev_b32_e32 v190, 4, v178")
    e("    v_and_b32_e32     v191, 15, v178")
    e("    v_lshlrev_b32_e32 v190, 3, v190")
    e("    v_add_nc_u32_e32  v190, s2, v190")
    e("    v_lshlrev_b32_e32 v191, 2, v191")
    e("    v_add_nc_u32_e32  v191, s3, v191")
    for c in range(8):
        coff = c if c < 4 else (64 + (c - 4))
        e(f"    v_add_nc_u32_e32 v192, {coff}, v191")
        e("    v_cmp_lt_i32_e64 s20, v192, s12")
        e("    v_mad_u64_u32 v[160:161], s28, v192, s11, 0")
        e("    v_lshlrev_b64 v[160:161], 2, v[160:161]")
        e("    v_add_co_u32 v160, s28, v160, s8")
        e("    v_add_co_ci_u32_e64 v161, s28, s9, v161, s28")
        e("    v_lshlrev_b32_e32 v193, 2, v190")
        e("    v_add_co_u32 v160, s28, v160, v193")
        e("    v_add_co_ci_u32_e64 v161, s28, 0, v161, s28")
        for r in range(8):
            e(f"    v_add_nc_u32_e32 v194, {r}, v190")
            e("    v_cmp_lt_i32_e64 s21, v194, s11")
            e("    s_and_b32 s21, s21, s20")
            e("    s_and_saveexec_b32 s26, s21")
            e(f"    global_store_dword v[160:161], v{r*8+c}, off offset:{r*4}")
            e("    s_mov_b32 exec_lo, s26")
    emit_metadata(e, sym, lds_total, n_vgpr, n_sgpr)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="models/glimmer15/src/asm/archive")
    d = Path(ap.parse_args().out_dir)
    p1 = gen_128x64(d / "fq4_sdot8_q4_256_128x64_gfx1030.s")
    p2 = gen_128x128(d / "fq4_sdot8_q4_256_128x128_gfx1030.s")
    print(f"generated {p1} and {p2}")


if __name__ == "__main__":
    main()

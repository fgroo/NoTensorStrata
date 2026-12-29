#!/usr/bin/env python3
"""Generate zero-regression Wave32 gfx1030 AMDGPU ISA microkernels:
  fq4_sdot4_q8_256_128x64_f32(W_fq4, X_q8_256, Y, n_in, n_out, T)
  fq4_sdot4_q8_256_128x128_f32(W_fq4, X_q8_256, Y, n_in, n_out, T)

Eliminates the 50% per-32 Q8_1 rescaling tax by accumulating INT32 across all
256 elements (sb=0..7) and rescaling ONCE per kbx=256!
  BlockQ8_256 (264 B / 256 elems):
    [0..3]   float  d_x
    [4..7]   float  s_x = d_x * sum(qs[0..255])
    [8..263] int8_t qs[256]
Conflict-free K-major LDS, register double-buffered k_dw=0..7, WGM=4 swizzle, 0 spills.
"""
import argparse
from pathlib import Path


def emit_swizzle(e, bm: int, bn: int, bm_sh: int, bn_sh: int):
    e(f"    s_add_i32      s17, s11, {bm - 1}")
    e(f"    s_lshr_b32     s17, s17, {bm_sh}")
    e(f"    s_add_i32      s18, s12, {bn - 1}")
    e(f"    s_lshr_b32     s18, s18, {bn_sh}")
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
    e(f"    s_lshl_b32     s2, s2, {bm_sh}")
    e(f"    s_lshl_b32     s3, s3, {bn_sh}")


def emit_metadata(e, sym: str, lds_total: int, n_vgpr: int, n_sgpr: int):
    e(".L_done:")
    e("    s_endpgm")
    e(".Lfunc_end0:")
    e(f"    .size {sym}, .Lfunc_end0 - {sym}")
    e(".rodata")
    e(".p2align 6")
    e(f".amdhsa_kernel {sym}")
    e(f"    .amdhsa_group_segment_fixed_size {lds_total}")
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
    e(f"    .group_segment_fixed_size: {lds_total}")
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
    e("amdhsa.target: amdgcn-amd-amdhsa--gfx1030")
    e("amdhsa.version:")
    e("  - 1")
    e("  - 2")
    e("...")
    e(".end_amdgpu_metadata")


def gen_128x64(out_path: Path) -> Path:
    sym = "fq4_sdot4_q8_256_128x64_f32"
    w_stride_b = 136 * 4   # 544 B
    x_stride_b = 72 * 4    # 288 B
    lds_w1 = 4352
    lds_x0, lds_x1 = 8704, 11008
    lds_dx0 = 13312        # s_sx = +512
    lds_dw0 = 14336        # s_doff = +1024
    lds_total = 16384
    n_vgpr, n_sgpr = 120, 44

    # VGPR map:
    #  v[0:31] c_acc[8][4], v[32:63] ci[8][4]
    #  v[64:71] a0[8], v[72:75] b0[4], v[76:83] a1[8], v[84:87] b1[4]
    #  v[88:89] w_ptr0, v[90:91] w_ptr1, v[92:93] x_ptr, v[94:95] dm_ptr, v[96:97] dxs_ptr
    #  v98 lds_w_wr, v99 lds_x_wr, v100 lds_w_rd, v101 lds_x_rd, v102 lds_dw_rd, v103 lds_dx_rd, v104 tid_bak
    #  v105 p_q0, v106 p_q1, v107 p_x0, v108 p_x1, v109 p_dm, v[110:111] p_dxs
    #  v112..119 tmp0..tmp7
    lines = []
    e = lines.append

    def prefetch_sb(tag: str):
        for r in (105, 106, 107, 108):
            e(f"    v_mov_b32_e32 v{r}, 0")
        e("    s_and_saveexec_b32 s25, s20")
        e(f"    s_cbranch_execz .L_pw0_{tag}")
        e("    global_load_dword v105, v[88:89], off slc")
        e(f".L_pw0_{tag}:")
        e("    s_mov_b32 exec_lo, s25")
        e("    s_and_saveexec_b32 s25, s21")
        e(f"    s_cbranch_execz .L_pw1_{tag}")
        e("    global_load_dword v106, v[90:91], off slc")
        e(f".L_pw1_{tag}:")
        e("    s_mov_b32 exec_lo, s25")
        e("    s_and_saveexec_b32 s25, s22")
        e(f"    s_cbranch_execz .L_px_{tag}")
        e("    s_clause 0x1")
        e("    global_load_dword v107, v[92:93], off offset:0")
        e("    global_load_dword v108, v[92:93], off offset:16")
        e(f".L_px_{tag}:")
        e("    s_mov_b32 exec_lo, s25")

    def commit_sb():
        e("    v_and_b32_e32 v114, 0x0f0f0f0f, v105")
        e("    v_lshrrev_b32_e32 v115, 4, v105")
        e("    v_and_b32_e32 v115, 0x0f0f0f0f, v115")
        e("    ds_write_b32 v112, v114")
        e(f"    ds_write_b32 v112, v115 offset:{4 * w_stride_b}")
        e("    v_and_b32_e32 v114, 0x0f0f0f0f, v106")
        e("    v_lshrrev_b32_e32 v115, 4, v106")
        e("    v_and_b32_e32 v115, 0x0f0f0f0f, v115")
        e("    ds_write_b32 v112, v114 offset:256")
        e(f"    ds_write_b32 v112, v115 offset:{4 * w_stride_b + 256}")
        e("    ds_write_b32 v113, v107")
        e(f"    ds_write_b32 v113, v108 offset:{4 * x_stride_b}")

    def commit_scales(tag: str, dw_off_expr: str, dx_off_expr: str):
        e("    s_and_saveexec_b32 s25, s23")
        e(f"    s_cbranch_execz .L_cdm_{tag}")
        e("    v_and_b32_e32 v114, 0x0000ffff, v109")
        e("    v_lshrrev_b32_e32 v115, 16, v109")
        e("    v_cvt_f32_f16_e32 v114, v114")
        e("    v_cvt_f32_f16_e32 v115, v115")
        e("    v_mul_f32_e32 v115, v114, v115")
        e(f"    v_lshlrev_b32_e32 v116, 2, v104")
        e(f"    v_add_nc_u32_e32 v116, {lds_dw0}, v116")
        if dw_off_expr:
            e(f"    v_add_nc_u32_e32 v116, {dw_off_expr}, v116")
        e("    ds_write_b32 v116, v114")
        e("    ds_write_b32 v116, v115 offset:1024")
        e(f".L_cdm_{tag}:")
        e("    s_mov_b32 exec_lo, s25")
        e("    s_and_saveexec_b32 s25, s24")
        e(f"    s_cbranch_execz .L_cdx_{tag}")
        e("    v_lshlrev_b32_e32 v116, 2, v104")
        e(f"    v_add_nc_u32_e32 v116, {lds_dx0}, v116")
        if dx_off_expr:
            e(f"    v_add_nc_u32_e32 v116, {dx_off_expr}, v116")
        e("    ds_write_b32 v116, v110")
        e("    ds_write_b32 v116, v111 offset:512")
        e(f".L_cdx_{tag}:")
        e("    s_mov_b32 exec_lo, s25")

    def issue_k(k_dw: int, a_base: int, b_base: int):
        e(f"    ds_read_b128 v[{a_base}:{a_base+3}], v112 offset:{k_dw * w_stride_b}")
        e(f"    ds_read_b128 v[{a_base+4}:{a_base+7}], v112 offset:{k_dw * w_stride_b + 16}")
        e(f"    ds_read_b128 v[{b_base}:{b_base+3}], v113 offset:{k_dw * x_stride_b}")

    def emit_dots(a_base: int, b_base: int):
        for r in range(8):
            for c in range(4):
                e(f"    v_dot4c_i32_i8 v{32 + r*4 + c}, v{a_base + r}, v{b_base + c}")

    e("// AUTO-GENERATED by tools/gen_fq4_sdot4_q8_256.py — do not edit manually.")
    e("// Zero-regression FQ4_256 x Q8_256 -> FP32 128x64x32 (once-per-256 rescale, 120 VGPR, 16 KiB LDS, WGM=4)")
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
    e("    s_mul_i32      s14, s10, 264")
    # Masks
    e("    v_lshrrev_b32_e32 v112, 2, v104")       # ld_idx
    e("    v_and_b32_e32     v113, 3, v104")       # ld_j
    e("    v_add_nc_u32_e32  v114, s2, v112")      # w_row0
    e("    v_add_nc_u32_e32  v115, 64, v114")      # w_row1
    e("    v_cmp_lt_i32_e64  s20, v114, s11")
    e("    v_cmp_lt_i32_e64  s21, v115, s11")
    e("    v_add_nc_u32_e32  v116, s3, v112")      # x_col
    e("    v_cmp_lt_i32_e64  s22, v116, s12")
    e("    v_cmp_lt_u32_e64  s23, v104, 128")      # tid < 128
    e("    v_add_nc_u32_e32  v117, s2, v104")      # dm_row
    e("    v_cmp_lt_i32_e64  s25, v117, s11")
    e("    s_and_b32         s23, s23, s25")
    e("    v_cmp_lt_u32_e64  s24, v104, 64")       # tid < 64
    e("    v_add_nc_u32_e32  v118, s3, v104")      # dxs_col
    e("    v_cmp_lt_i32_e64  s25, v118, s12")
    e("    s_and_b32         s24, s24, s25")
    # Global pointers
    e("    v_lshlrev_b32_e32 v105, 2, v113")       # ld_j * 4
    e("    v_add_nc_u32_e32  v106, 4, v105")
    e("    v_add_nc_u32_e32  v107, 8, v105")
    e("    v_mad_u64_u32 v[88:89], s26, v114, s13, s[4:5]")
    e("    v_add_co_u32 v88, s26, v88, v106")
    e("    v_add_co_ci_u32_e64 v89, s26, 0, v89, s26")
    e("    v_mad_u64_u32 v[90:91], s26, v115, s13, s[4:5]")
    e("    v_add_co_u32 v90, s26, v90, v106")
    e("    v_add_co_ci_u32_e64 v91, s26, 0, v91, s26")
    e("    v_mad_u64_u32 v[92:93], s26, v116, s14, s[6:7]")
    e("    v_add_co_u32 v92, s26, v92, v107")
    e("    v_add_co_ci_u32_e64 v93, s26, 0, v93, s26")
    e("    v_mad_u64_u32 v[94:95], s26, v117, s13, s[4:5]")
    e("    v_mad_u64_u32 v[96:97], s26, v118, s14, s[6:7]")
    # K-major LDS offsets
    e(f"    v_mul_lo_u32      v98, v113, {w_stride_b}")
    e("    v_lshlrev_b32_e32 v119, 2, v112")
    e("    v_add_nc_u32_e32  v98, v119, v98")
    e(f"    v_mul_lo_u32      v99, v113, {x_stride_b}")
    e("    v_add_nc_u32_e32  v99, v119, v99")
    e(f"    v_add_nc_u32_e32  v99, {lds_x0}, v99")
    e("    v_lshrrev_b32_e32 v112, 4, v104")       # ty
    e("    v_and_b32_e32     v113, 15, v104")      # tx
    e("    v_lshlrev_b32_e32 v100, 5, v112")       # ty * 32
    e("    v_lshlrev_b32_e32 v101, 4, v113")
    e(f"    v_add_nc_u32_e32  v101, {lds_x0}, v101")
    e("    v_lshlrev_b32_e32 v102, 5, v112")
    e(f"    v_add_nc_u32_e32  v102, {lds_dw0}, v102")
    e("    v_lshlrev_b32_e32 v103, 4, v113")
    e(f"    v_add_nc_u32_e32  v103, {lds_dx0}, v103")
    for r in range(32):
        e(f"    v_mov_b32_e32 v{r}, 0")
    # Prologue: load dm[0], dxs[0], sb[0]
    e("    v_mov_b32_e32 v109, 0")
    e("    s_and_saveexec_b32 s25, s23")
    e("    s_cbranch_execz .L_skip_dm0")
    e("    global_load_dword v109, v[94:95], off slc")
    e(".L_skip_dm0:")
    e("    s_mov_b32 exec_lo, s25")
    e("    v_mov_b32_e32 v110, 0")
    e("    v_mov_b32_e32 v111, 0")
    e("    s_and_saveexec_b32 s25, s24")
    e("    s_cbranch_execz .L_skip_dxs0")
    e("    global_load_dwordx2 v[110:111], v[96:97], off")
    e(".L_skip_dxs0:")
    e("    s_mov_b32 exec_lo, s25")
    prefetch_sb("p0")
    e("    s_waitcnt vmcnt(0)")
    e("    v_mov_b32_e32 v112, v98")
    e("    v_mov_b32_e32 v113, v99")
    commit_sb()
    commit_scales("p0", "", "")
    for p_lo, p_hi, inc in [(88,89,16), (90,91,16), (92,93,32), (94,95,132), (96,97,264)]:
        e(f"    v_add_co_u32 v{p_lo}, s26, v{p_lo}, {inc}")
        e(f"    v_add_co_ci_u32_e64 v{p_hi}, s26, 0, v{p_hi}, s26")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_barrier")
    e("    s_mov_b32 s15, 0")     # kbx
    e("    s_mov_b32 s28, 0")     # w_cur (0 or 4352)
    e("    s_mov_b32 s29, 0")     # x_cur (0 or 2304)
    e("    s_mov_b32 s30, 0")     # dw_cur (0 or 512)
    e("    s_mov_b32 s31, 0")     # dx_cur (0 or 256)
    # Outer loop: kbx (256 elems)
    e(".L_kbx_loop:")
    for r in range(32, 64):
        e(f"    v_mov_b32_e32 v{r}, 0")
    e("    s_mov_b32 s16, 0")
    e(".L_sb_loop:")
    e(f"    s_xor_b32 s32, s28, {lds_w1}")
    e(f"    s_xor_b32 s33, s29, {lds_x1 - lds_x0}")
    e("    s_mov_b32 s27, 0")
    e("    s_cmp_lt_u32 s16, 7")
    e("    s_cbranch_scc1 .L_do_pf")
    e("    s_add_i32 s36, s15, 1")
    e("    s_cmp_lt_i32 s36, s10")
    e("    s_cbranch_scc0 .L_no_pf")
    # Skip next block headers (W: +4, X: +8) and prefetch next block's dm + dxs
    e("    v_add_co_u32 v88, s26, v88, 4")
    e("    v_add_co_ci_u32_e64 v89, s26, 0, v89, s26")
    e("    v_add_co_u32 v90, s26, v90, 4")
    e("    v_add_co_ci_u32_e64 v91, s26, 0, v91, s26")
    e("    v_add_co_u32 v92, s26, v92, 8")
    e("    v_add_co_ci_u32_e64 v93, s26, 0, v93, s26")
    e("    v_mov_b32_e32 v109, 0")
    e("    s_and_saveexec_b32 s25, s23")
    e("    s_cbranch_execz .L_skip_dmn")
    e("    global_load_dword v109, v[94:95], off slc")
    e(".L_skip_dmn:")
    e("    s_mov_b32 exec_lo, s25")
    e("    v_mov_b32_e32 v110, 0")
    e("    v_mov_b32_e32 v111, 0")
    e("    s_and_saveexec_b32 s25, s24")
    e("    s_cbranch_execz .L_skip_dxsn")
    e("    global_load_dwordx2 v[110:111], v[96:97], off")
    e(".L_skip_dxsn:")
    e("    s_mov_b32 exec_lo, s25")
    e(".L_do_pf:")
    e("    s_mov_b32 s27, 1")
    prefetch_sb("lp")
    e(".L_no_pf:")
    # Pure INT32 inner compute (ZERO rescaling, ZERO DPP!)
    e("    v_add_nc_u32_e32 v112, s28, v100")
    e("    v_add_nc_u32_e32 v113, s29, v101")
    issue_k(0, 64, 72)
    for k_dw in range(7):
        cur_a, cur_b = (64, 72) if (k_dw % 2 == 0) else (76, 84)
        nxt_a, nxt_b = (76, 84) if (k_dw % 2 == 0) else (64, 72)
        issue_k(k_dw + 1, nxt_a, nxt_b)
        e("    s_waitcnt lgkmcnt(3)")
        emit_dots(cur_a, cur_b)
    e("    s_waitcnt lgkmcnt(0)")
    emit_dots(76, 84)
    # Commit next sb (+ scales if sb == 7)
    e("    s_cmp_eq_u32 s27, 0")
    e("    s_cbranch_scc1 .L_skip_cm")
    e("    s_waitcnt vmcnt(0)")
    e("    v_add_nc_u32_e32 v112, s32, v98")
    e("    v_add_nc_u32_e32 v113, s33, v99")
    commit_sb()
    e("    s_cmp_eq_u32 s16, 7")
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
    for p_lo, p_hi, inc in [(88,89,16), (90,91,16), (92,93,32)]:
        e(f"    v_add_co_u32 v{p_lo}, s26, v{p_lo}, {inc}")
        e(f"    v_add_co_ci_u32_e64 v{p_hi}, s26, 0, v{p_hi}, s26")
    e(".L_adv_done:")
    e("    s_add_i32 s16, s16, 1")
    e("    s_cmp_lt_u32 s16, 8")
    e("    s_cbranch_scc1 .L_sb_loop")
    # Once-per-kbx rescale: read dw[0..7], dx[0..3], doff[0..7], sx[0..3] into dead a0/b0/a1/b1
    e("    v_add_nc_u32_e32 v112, s30, v102")
    e("    v_add_nc_u32_e32 v113, s31, v103")
    e("    ds_read_b128 v[64:67], v112")
    e("    ds_read_b128 v[68:71], v112 offset:16")
    e("    ds_read_b128 v[76:79], v112 offset:1024")
    e("    ds_read_b128 v[80:83], v112 offset:1040")
    e("    ds_read_b128 v[72:75], v113")
    e("    ds_read_b128 v[84:87], v113 offset:512")
    for r in range(32, 64):
        e(f"    v_cvt_f32_i32_e32 v{r}, v{r}")
    e("    s_waitcnt lgkmcnt(0)")
    for r in range(8):
        for c in range(4):
            e(f"    v_mul_f32_e32 v{112+c}, v{64+r}, v{72+c}")
        for c in range(4):
            e(f"    v_fmac_f32_e32 v{r*4+c}, v{112+c}, v{32+r*4+c}")
            e(f"    v_fmac_f32_e32 v{r*4+c}, v{76+r}, v{84+c}")
    e("    s_xor_b32 s30, s30, 512")
    e("    s_xor_b32 s31, s31, 256")
    for p_lo, p_hi, inc in [(94,95,132), (96,97,264)]:
        e(f"    v_add_co_u32 v{p_lo}, s26, v{p_lo}, {inc}")
        e(f"    v_add_co_ci_u32_e64 v{p_hi}, s26, 0, v{p_hi}, s26")
    e("    s_add_i32 s15, s15, 1")
    e("    s_cmp_lt_i32 s15, s10")
    e("    s_cbranch_scc1 .L_kbx_loop")
    # Epilogue store
    e("    v_lshrrev_b32_e32 v112, 4, v104")
    e("    v_and_b32_e32     v113, 15, v104")
    e("    v_lshlrev_b32_e32 v112, 3, v112")
    e("    v_add_nc_u32_e32  v112, s2, v112")
    e("    v_lshlrev_b32_e32 v113, 2, v113")
    e("    v_add_nc_u32_e32  v113, s3, v113")
    for c in range(4):
        e(f"    v_add_nc_u32_e32 v114, {c}, v113")
        e("    v_cmp_lt_i32_e64 s20, v114, s12")
        e("    v_mad_u64_u32 v[88:89], s26, v114, s11, 0")
        e("    v_lshlrev_b64 v[88:89], 2, v[88:89]")
        e("    v_add_co_u32 v88, s26, v88, s8")
        e("    v_add_co_ci_u32_e64 v89, s26, s9, v89, s26")
        e("    v_lshlrev_b32_e32 v115, 2, v112")
        e("    v_add_co_u32 v88, s26, v88, v115")
        e("    v_add_co_ci_u32_e64 v89, s26, 0, v89, s26")
        for r in range(8):
            e(f"    v_add_nc_u32_e32 v116, {r}, v112")
            e("    v_cmp_lt_i32_e64 s21, v116, s11")
            e("    s_and_b32 s21, s21, s20")
            e("    s_and_saveexec_b32 s25, s21")
            e(f"    global_store_dword v[88:89], v{r*4+c}, off offset:{r*4}")
            e("    s_mov_b32 exec_lo, s25")
    emit_metadata(e, sym, lds_total, n_vgpr, n_sgpr)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")
    return out_path


def gen_128x128(out_path: Path) -> Path:
    sym = "fq4_sdot4_q8_256_128x128_f32"
    stride_b = 136 * 4     # 544 B
    lds_w1 = 4352
    lds_x0, lds_x1 = 8704, 13056
    lds_dx0 = 17408        # s_sx = +1024
    lds_dw0 = 19456        # s_doff = +1024
    lds_total = 21504
    n_vgpr, n_sgpr = 200, 44

    # VGPR map:
    #  v[0:63] c_acc[8][8], v[64:127] ci[8][8]
    #  v[128:135] a0[8], v[136:143] b0[8], v[144:151] a1[8], v[152:159] b1[8]
    #  v[160:161] w_ptr0, v[162:163] w_ptr1, v[164:165] x_ptr0, v[166:167] x_ptr1
    #  v[168:169] dm_ptr, v[170:171] dxs_ptr
    #  v172 lds_w_wr, v173 lds_x_wr, v174 lds_w_rd, v175 lds_x_rd, v176 lds_dw_rd, v177 lds_dx_rd, v178 tid_bak
    #  v179 p_q0, v180 p_q1, v181 p_x0a, v182 p_x0b, v183 p_x1a, v184 p_x1b, v185 p_dm, v[186:187] p_dxs
    #  v188..199 tmp0..tmp11
    lines = []
    e = lines.append

    def prefetch_sb(tag: str):
        for r in range(179, 185):
            e(f"    v_mov_b32_e32 v{r}, 0")
        e("    s_and_saveexec_b32 s26, s20")
        e(f"    s_cbranch_execz .L_pw0_{tag}")
        e("    global_load_dword v179, v[160:161], off slc")
        e(f".L_pw0_{tag}:")
        e("    s_mov_b32 exec_lo, s26")
        e("    s_and_saveexec_b32 s26, s21")
        e(f"    s_cbranch_execz .L_pw1_{tag}")
        e("    global_load_dword v180, v[162:163], off slc")
        e(f".L_pw1_{tag}:")
        e("    s_mov_b32 exec_lo, s26")
        e("    s_and_saveexec_b32 s26, s22")
        e(f"    s_cbranch_execz .L_px0_{tag}")
        e("    s_clause 0x1")
        e("    global_load_dword v181, v[164:165], off offset:0")
        e("    global_load_dword v182, v[164:165], off offset:16")
        e(f".L_px0_{tag}:")
        e("    s_mov_b32 exec_lo, s26")
        e("    s_and_saveexec_b32 s26, s23")
        e(f"    s_cbranch_execz .L_px1_{tag}")
        e("    s_clause 0x1")
        e("    global_load_dword v183, v[166:167], off offset:0")
        e("    global_load_dword v184, v[166:167], off offset:16")
        e(f".L_px1_{tag}:")
        e("    s_mov_b32 exec_lo, s26")

    def commit_sb():
        e("    v_and_b32_e32 v190, 0x0f0f0f0f, v179")
        e("    v_lshrrev_b32_e32 v191, 4, v179")
        e("    v_and_b32_e32 v191, 0x0f0f0f0f, v191")
        e("    ds_write_b32 v188, v190")
        e(f"    ds_write_b32 v188, v191 offset:{4 * stride_b}")
        e("    v_and_b32_e32 v190, 0x0f0f0f0f, v180")
        e("    v_lshrrev_b32_e32 v191, 4, v180")
        e("    v_and_b32_e32 v191, 0x0f0f0f0f, v191")
        e("    ds_write_b32 v188, v190 offset:256")
        e(f"    ds_write_b32 v188, v191 offset:{4 * stride_b + 256}")
        e("    ds_write_b32 v189, v181")
        e(f"    ds_write_b32 v189, v182 offset:{4 * stride_b}")
        e("    ds_write_b32 v189, v183 offset:256")
        e(f"    ds_write_b32 v189, v184 offset:{4 * stride_b + 256}")

    def commit_scales(tag: str, dw_off_expr: str, dx_off_expr: str):
        e("    s_and_saveexec_b32 s26, s24")
        e(f"    s_cbranch_execz .L_cdm_{tag}")
        e("    v_and_b32_e32 v190, 0x0000ffff, v185")
        e("    v_lshrrev_b32_e32 v191, 16, v185")
        e("    v_cvt_f32_f16_e32 v190, v190")
        e("    v_cvt_f32_f16_e32 v191, v191")
        e("    v_mul_f32_e32 v191, v190, v191")
        e("    v_lshlrev_b32_e32 v192, 2, v178")
        e(f"    v_add_nc_u32_e32 v192, {lds_dw0}, v192")
        if dw_off_expr:
            e(f"    v_add_nc_u32_e32 v192, {dw_off_expr}, v192")
        e("    ds_write_b32 v192, v190")
        e("    ds_write_b32 v192, v191 offset:1024")
        e(f".L_cdm_{tag}:")
        e("    s_mov_b32 exec_lo, s26")
        e("    s_and_saveexec_b32 s26, s25")
        e(f"    s_cbranch_execz .L_cdx_{tag}")
        e("    v_lshlrev_b32_e32 v192, 2, v178")
        e(f"    v_add_nc_u32_e32 v192, {lds_dx0}, v192")
        if dx_off_expr:
            e(f"    v_add_nc_u32_e32 v192, {dx_off_expr}, v192")
        e("    ds_write_b32 v192, v186")
        e("    ds_write_b32 v192, v187 offset:1024")
        e(f".L_cdx_{tag}:")
        e("    s_mov_b32 exec_lo, s26")

    def issue_k(k_dw: int, a_base: int, b_base: int):
        off = k_dw * stride_b
        e(f"    ds_read_b128 v[{a_base}:{a_base+3}], v188 offset:{off}")
        e(f"    ds_read_b128 v[{a_base+4}:{a_base+7}], v188 offset:{off + 16}")
        # Strided B tile: col_lo = tx*4..+3, col_hi = tx*4+64..+67 -> cuts 4-way bank conflict to 2-way
        e(f"    ds_read_b128 v[{b_base}:{b_base+3}], v189 offset:{off}")
        e(f"    ds_read_b128 v[{b_base+4}:{b_base+7}], v189 offset:{off + 256}")

    def emit_dots(a_base: int, b_base: int):
        for r in range(8):
            for c in range(8):
                e(f"    v_dot4c_i32_i8 v{64 + r*8 + c}, v{a_base + r}, v{b_base + c}")

    e("// AUTO-GENERATED by tools/gen_fq4_sdot4_q8_256.py — do not edit manually.")
    e("// Zero-regression FQ4_256 x Q8_256 -> FP32 128x128x32 (once-per-256 rescale, 200 VGPR, 21 KiB LDS, WGM=4)")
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
    e("    s_mul_i32      s14, s10, 264")
    # Masks
    e("    v_lshrrev_b32_e32 v188, 2, v178")       # ld_idx
    e("    v_and_b32_e32     v189, 3, v178")       # ld_j
    e("    v_add_nc_u32_e32  v190, s2, v188")      # w_row0
    e("    v_add_nc_u32_e32  v191, 64, v190")      # w_row1
    e("    v_cmp_lt_i32_e64  s20, v190, s11")
    e("    v_cmp_lt_i32_e64  s21, v191, s11")
    e("    v_add_nc_u32_e32  v192, s3, v188")      # x_col0
    e("    v_add_nc_u32_e32  v193, 64, v192")      # x_col1
    e("    v_cmp_lt_i32_e64  s22, v192, s12")
    e("    v_cmp_lt_i32_e64  s23, v193, s12")
    e("    v_cmp_lt_u32_e64  s24, v178, 128")
    e("    v_add_nc_u32_e32  v194, s2, v178")      # dm_row
    e("    v_cmp_lt_i32_e64  s26, v194, s11")
    e("    s_and_b32         s24, s24, s26")
    e("    v_cmp_lt_u32_e64  s25, v178, 128")
    e("    v_add_nc_u32_e32  v195, s3, v178")      # dxs_col
    e("    v_cmp_lt_i32_e64  s26, v195, s12")
    e("    s_and_b32         s25, s25, s26")
    # Global pointers
    e("    v_lshlrev_b32_e32 v179, 2, v189")
    e("    v_add_nc_u32_e32  v180, 4, v179")
    e("    v_add_nc_u32_e32  v181, 8, v179")
    e("    v_mad_u64_u32 v[160:161], s28, v190, s13, s[4:5]")
    e("    v_add_co_u32 v160, s28, v160, v180")
    e("    v_add_co_ci_u32_e64 v161, s28, 0, v161, s28")
    e("    v_mad_u64_u32 v[162:163], s28, v191, s13, s[4:5]")
    e("    v_add_co_u32 v162, s28, v162, v180")
    e("    v_add_co_ci_u32_e64 v163, s28, 0, v163, s28")
    e("    v_mad_u64_u32 v[164:165], s28, v192, s14, s[6:7]")
    e("    v_add_co_u32 v164, s28, v164, v181")
    e("    v_add_co_ci_u32_e64 v165, s28, 0, v165, s28")
    e("    v_mad_u64_u32 v[166:167], s28, v193, s14, s[6:7]")
    e("    v_add_co_u32 v166, s28, v166, v181")
    e("    v_add_co_ci_u32_e64 v167, s28, 0, v167, s28")
    e("    v_mad_u64_u32 v[168:169], s28, v194, s13, s[4:5]")
    e("    v_mad_u64_u32 v[170:171], s28, v195, s14, s[6:7]")
    # K-major LDS offsets
    e(f"    v_mul_lo_u32      v172, v189, {stride_b}")
    e("    v_lshlrev_b32_e32 v196, 2, v188")
    e("    v_add_nc_u32_e32  v172, v196, v172")
    e(f"    v_add_nc_u32_e32  v173, {lds_x0}, v172")
    e("    v_lshrrev_b32_e32 v188, 4, v178")       # ty
    e("    v_and_b32_e32     v189, 15, v178")      # tx
    e("    v_lshlrev_b32_e32 v174, 5, v188")       # ty * 32
    e("    v_lshlrev_b32_e32 v175, 4, v189")       # tx * 16 (strided col_lo / col_hi = +256B)
    e(f"    v_add_nc_u32_e32  v175, {lds_x0}, v175")
    e("    v_lshlrev_b32_e32 v176, 5, v188")
    e(f"    v_add_nc_u32_e32  v176, {lds_dw0}, v176")
    e("    v_lshlrev_b32_e32 v177, 4, v189")       # tx * 16 (strided dx_lo / dx_hi = +256B)
    e(f"    v_add_nc_u32_e32  v177, {lds_dx0}, v177")
    for r in range(64):
        e(f"    v_mov_b32_e32 v{r}, 0")
    # Prologue
    e("    v_mov_b32_e32 v185, 0")
    e("    s_and_saveexec_b32 s26, s24")
    e("    s_cbranch_execz .L_skip_dm0")
    e("    global_load_dword v185, v[168:169], off slc")
    e(".L_skip_dm0:")
    e("    s_mov_b32 exec_lo, s26")
    e("    v_mov_b32_e32 v186, 0")
    e("    v_mov_b32_e32 v187, 0")
    e("    s_and_saveexec_b32 s26, s25")
    e("    s_cbranch_execz .L_skip_dxs0")
    e("    global_load_dwordx2 v[186:187], v[170:171], off")
    e(".L_skip_dxs0:")
    e("    s_mov_b32 exec_lo, s26")
    prefetch_sb("p0")
    e("    s_waitcnt vmcnt(0)")
    e("    v_mov_b32_e32 v188, v172")
    e("    v_mov_b32_e32 v189, v173")
    commit_sb()
    commit_scales("p0", "", "")
    for p_lo, p_hi, inc in [(160,161,16),(162,163,16),(164,165,32),(166,167,32),(168,169,132),(170,171,264)]:
        e(f"    v_add_co_u32 v{p_lo}, s28, v{p_lo}, {inc}")
        e(f"    v_add_co_ci_u32_e64 v{p_hi}, s28, 0, v{p_hi}, s28")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_barrier")
    e("    s_mov_b32 s15, 0")
    e("    s_mov_b32 s29, 0")     # wx_cur (0 or 4352)
    e("    s_mov_b32 s30, 0")     # kb_cur (0 or 512)
    # Outer loop: kbx
    e(".L_kbx_loop:")
    for r in range(64, 128):
        e(f"    v_mov_b32_e32 v{r}, 0")
    e("    s_mov_b32 s16, 0")
    e(".L_sb_loop:")
    e(f"    s_xor_b32 s32, s29, {lds_w1}")
    e("    s_mov_b32 s34, 0")
    e("    s_cmp_lt_u32 s16, 7")
    e("    s_cbranch_scc1 .L_do_pf")
    e("    s_add_i32 s35, s15, 1")
    e("    s_cmp_lt_i32 s35, s10")
    e("    s_cbranch_scc0 .L_no_pf")
    for p_lo, p_hi, inc in [(160,161,4),(162,163,4),(164,165,8),(166,167,8)]:
        e(f"    v_add_co_u32 v{p_lo}, s28, v{p_lo}, {inc}")
        e(f"    v_add_co_ci_u32_e64 v{p_hi}, s28, 0, v{p_hi}, s28")
    e("    v_mov_b32_e32 v185, 0")
    e("    s_and_saveexec_b32 s26, s24")
    e("    s_cbranch_execz .L_skip_dmn")
    e("    global_load_dword v185, v[168:169], off slc")
    e(".L_skip_dmn:")
    e("    s_mov_b32 exec_lo, s26")
    e("    v_mov_b32_e32 v186, 0")
    e("    v_mov_b32_e32 v187, 0")
    e("    s_and_saveexec_b32 s26, s25")
    e("    s_cbranch_execz .L_skip_dxsn")
    e("    global_load_dwordx2 v[186:187], v[170:171], off")
    e(".L_skip_dxsn:")
    e("    s_mov_b32 exec_lo, s26")
    e(".L_do_pf:")
    e("    s_mov_b32 s34, 1")
    prefetch_sb("lp")
    e(".L_no_pf:")
    e("    v_add_nc_u32_e32 v188, s29, v174")
    e("    v_add_nc_u32_e32 v189, s29, v175")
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
    e("    v_add_nc_u32_e32 v188, s32, v172")
    e("    v_add_nc_u32_e32 v189, s32, v173")
    commit_sb()
    e("    s_cmp_eq_u32 s16, 7")
    e("    s_cbranch_scc0 .L_skip_cm")
    e("    s_xor_b32 s35, s30, 512")
    commit_scales("lp", "s35", "s35")
    e(".L_skip_cm:")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_barrier")
    e("    s_mov_b32 s29, s32")
    e("    s_cmp_eq_u32 s34, 0")
    e("    s_cbranch_scc1 .L_adv_done")
    for p_lo, p_hi, inc in [(160,161,16),(162,163,16),(164,165,32),(166,167,32)]:
        e(f"    v_add_co_u32 v{p_lo}, s28, v{p_lo}, {inc}")
        e(f"    v_add_co_ci_u32_e64 v{p_hi}, s28, 0, v{p_hi}, s28")
    e(".L_adv_done:")
    e("    s_add_i32 s16, s16, 1")
    e("    s_cmp_lt_u32 s16, 8")
    e("    s_cbranch_scc1 .L_sb_loop")
    # Once-per-kbx rescale into dead a0/b0/a1/b1
    e("    v_add_nc_u32_e32 v188, s30, v176")
    e("    v_add_nc_u32_e32 v189, s30, v177")
    e("    ds_read_b128 v[128:131], v188")
    e("    ds_read_b128 v[132:135], v188 offset:16")
    e("    ds_read_b128 v[144:147], v188 offset:1024")
    e("    ds_read_b128 v[148:151], v188 offset:1040")
    e("    ds_read_b128 v[136:139], v189")
    e("    ds_read_b128 v[140:143], v189 offset:256")
    e("    ds_read_b128 v[152:155], v189 offset:1024")
    e("    ds_read_b128 v[156:159], v189 offset:1280")
    for r in range(64, 128):
        e(f"    v_cvt_f32_i32_e32 v{r}, v{r}")
    e("    s_waitcnt lgkmcnt(0)")
    for r in range(8):
        for c in range(8):
            e(f"    v_mul_f32_e32 v{188+c}, v{128+r}, v{136+c}")
        for c in range(8):
            e(f"    v_fmac_f32_e32 v{r*8+c}, v{188+c}, v{64+r*8+c}")
            e(f"    v_fmac_f32_e32 v{r*8+c}, v{144+r}, v{152+c}")
    e("    s_xor_b32 s30, s30, 512")
    for p_lo, p_hi, inc in [(168,169,132),(170,171,264)]:
        e(f"    v_add_co_u32 v{p_lo}, s28, v{p_lo}, {inc}")
        e(f"    v_add_co_ci_u32_e64 v{p_hi}, s28, 0, v{p_hi}, s28")
    e("    s_add_i32 s15, s15, 1")
    e("    s_cmp_lt_i32 s15, s10")
    e("    s_cbranch_scc1 .L_kbx_loop")
    # Epilogue store
    e("    v_lshrrev_b32_e32 v188, 4, v178")
    e("    v_and_b32_e32     v189, 15, v178")
    e("    v_lshlrev_b32_e32 v188, 3, v188")
    e("    v_add_nc_u32_e32  v188, s2, v188")
    e("    v_lshlrev_b32_e32 v189, 2, v189")       # tx * 4 (strided cols)
    e("    v_add_nc_u32_e32  v189, s3, v189")
    for c in range(8):
        coff = c if c < 4 else (64 + (c - 4))
        e(f"    v_add_nc_u32_e32 v190, {coff}, v189")
        e("    v_cmp_lt_i32_e64 s20, v190, s12")
        e("    v_mad_u64_u32 v[160:161], s28, v190, s11, 0")
        e("    v_lshlrev_b64 v[160:161], 2, v[160:161]")
        e("    v_add_co_u32 v160, s28, v160, s8")
        e("    v_add_co_ci_u32_e64 v161, s28, s9, v161, s28")
        e("    v_lshlrev_b32_e32 v191, 2, v188")
        e("    v_add_co_u32 v160, s28, v160, v191")
        e("    v_add_co_ci_u32_e64 v161, s28, 0, v161, s28")
        for r in range(8):
            e(f"    v_add_nc_u32_e32 v192, {r}, v188")
            e("    v_cmp_lt_i32_e64 s21, v192, s11")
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
    ap.add_argument("--out-dir", default="models/glimmer15/src/asm")
    d = Path(ap.parse_args().out_dir)
    p1 = gen_128x64(d / "fq4_sdot4_q8_256_128x64_gfx1030.s")
    p2 = gen_128x128(d / "fq4_sdot4_q8_256_128x128_gfx1030.s")
    print(f"generated {p1} and {p2}")


if __name__ == "__main__":
    main()

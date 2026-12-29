#!/usr/bin/env python3
"""Generate 128-thread (4 Wave32 = 1 wave/SIMD in WGP mode) zero-conflict gfx1030 AMDGPU ISA
microkernels with 128x64 tile (16x8 threads, 8x8 thread output tile, 2-5 WGs/WGP occupancy):

  1. fq4_sdot4_q8_256_128x64_128t_f32(W_fq4, X_q8_256, Y, K, N, T)
  2. fq4_sdot8_q4_256_128x64_128t_f32(W_fq4, X_q4_256, Y, K, N, T)
  3. w8_sdot4_q8_128_128x64_128t_f32(W_i8, W_d, X_i8, X_d, Y, K, N, T, ldy)
  4. w8_sdot4_q8_256_128x64_128t_f32(W_i8, W_d, X_i8, X_d, Y, K, N, T, ldy)

Why 128 threads (16x8, 8x8 tile) beats 256 threads:
  - Same 1.5x better LDS-to-VALU ratio as 128x128 (4 ds_read_b128 per 64 dots).
  - ZERO bank conflicts on BOTH A (ty=0..3 x 4 dwords = banks 0..15) AND
    B (tx=0..7 x 4 dwords = ALL 32 banks 0..31 hit once).
  - Planar W8 uses 16-byte-aligned global_load_dwordx4 + stride 132/68 dwords -> ZERO
    bank conflicts on ds_write_b32 as well!
  - <= 200 VGPRs, 14-16 KiB LDS -> fits 2+ WGs/CU (4-5 WGs/WGP) to hide s_barrier/HBM latency.
"""
import argparse
from pathlib import Path


def emit_swizzle(e, bm: int, bn: int, bm_sh: int, bn_sh: int, n_reg: str, t_reg: str):
    e(f"    s_add_i32      s20, {n_reg}, {bm - 1}")
    e(f"    s_lshr_b32     s20, s20, {bm_sh}")
    e(f"    s_add_i32      s21, {t_reg}, {bn - 1}")
    e(f"    s_lshr_b32     s21, s21, {bn_sh}")
    e("    s_mul_i32      s22, s3, s20")
    e("    s_add_i32      s22, s22, s2")
    e("    s_lshl_b32     s36, s20, 2")
    e("    s_mov_b32      s37, 0")
    e(".L_swz_grp:")
    e("    s_cmp_lt_u32   s22, s36")
    e("    s_cbranch_scc1 .L_swz_found")
    e("    s_sub_u32      s22, s22, s36")
    e("    s_add_u32      s37, s37, 4")
    e("    s_branch       .L_swz_grp")
    e(".L_swz_found:")
    e("    s_sub_u32      s38, s21, s37")
    e("    s_min_u32      s38, s38, 4")
    e("    s_cmp_eq_u32   s38, 4")
    e("    s_cbranch_scc1 .L_swz_w4")
    e("    s_cmp_eq_u32   s38, 2")
    e("    s_cbranch_scc1 .L_swz_w2")
    e("    s_cmp_eq_u32   s38, 1")
    e("    s_cbranch_scc1 .L_swz_w1")
    e("    s_mul_hi_u32   s39, s22, 0xAAAAAAAB")
    e("    s_lshr_b32     s2, s39, 1")
    e("    s_mul_i32      s39, s2, 3")
    e("    s_sub_u32      s3, s22, s39")
    e("    s_branch       .L_swz_done")
    e(".L_swz_w4:")
    e("    s_lshr_b32     s2, s22, 2")
    e("    s_and_b32      s3, s22, 3")
    e("    s_branch       .L_swz_done")
    e(".L_swz_w2:")
    e("    s_lshr_b32     s2, s22, 1")
    e("    s_and_b32      s3, s22, 1")
    e("    s_branch       .L_swz_done")
    e(".L_swz_w1:")
    e("    s_mov_b32      s2, s22")
    e("    s_mov_b32      s3, 0")
    e(".L_swz_done:")
    e("    s_add_u32      s3, s3, s37")
    e(f"    s_lshl_b32     s2, s2, {bm_sh}")
    e(f"    s_lshl_b32     s3, s3, {bn_sh}")


def emit_metadata(e, sym: str, lds_total: int, n_vgpr: int, n_sgpr: int, args_spec: list, ka_size: int):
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
    for off, sz, kind, acc in args_spec:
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
    e(f"    .kernarg_segment_size: {ka_size}")
    e("    .language: OpenCL C")
    e("    .language_version:")
    e("      - 2")
    e("      - 0")
    e("    .max_flat_workgroup_size: 128")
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


FQ4_ARGS = [
    (0, 8, "global_buffer", "read_only"),
    (8, 8, "global_buffer", "read_only"),
    (16, 8, "global_buffer", "write_only"),
    (24, 4, "by_value", None),
    (28, 4, "by_value", None),
    (32, 4, "by_value", None),
]

W8_ARGS = [
    (0, 8, "global_buffer", "read_only"),
    (8, 8, "global_buffer", "read_only"),
    (16, 8, "global_buffer", "read_only"),
    (24, 8, "global_buffer", "read_only"),
    (32, 8, "global_buffer", "write_only"),
    (40, 4, "by_value", None),
    (44, 4, "by_value", None),
    (48, 4, "by_value", None),
    (52, 4, "by_value", None),
]


def gen_fq4_128t(out_path: Path, is_sdot8: bool) -> Path:
    sym = "fq4_sdot8_q4_256_128x64_128t_f32" if is_sdot8 else "fq4_sdot4_q8_256_128x64_128t_f32"
    w_stride_b = 136 * 4   # 544 B (8 k-dwords x 136 rows = 4352 B/buf)
    x_stride_b = 72 * 4    # 288 B (8 k-dwords x 72 cols  = 2304 B/buf)
    lds_w1 = 4352
    lds_x0, lds_x1 = 8704, 11008
    lds_dx0 = 13312        # dx[0..63] (+0), sx[0..63] (+256), double-buf (+512) -> 1024 B
    lds_dw0 = 14336        # dw[0..127] (+0), doff[0..127] (+512), double-buf (+1024) -> 2048 B
    lds_total = 16384
    n_vgpr, n_sgpr = 200, 48

    # n_iters per kbx=256: sdot8 uses K_STEP=64 (4 iters, 8 bytes/iter for W and X),
    # sdot4 uses K_STEP=32 (8 iters, 4 bytes/iter for W, 8 bytes/iter for X).
    n_sb = 4 if is_sdot8 else 8
    w_ptr_inc = 32 if is_sdot8 else 16
    x_ptr_inc = 32
    x_kb_bytes = 136 if is_sdot8 else 264
    x_hdr_off = 8

    # VGPR map:
    #  v[0:63]    c_acc[8][8]
    #  v[64:127]  ci[8][8]
    #  v[128:135] a0[8], v[136:143] b0[8], v[144:151] a1[8], v[152:159] b1[8]
    #  v[160:167] w_ptr0..3 (4 x 64-bit: rows +0,+32,+64,+96)
    #  v[168:171] x_ptr0..1 (2 x 64-bit: cols +0,+32)
    #  v[172:175] dm_ptr[2], dxs_ptr[2]
    #  v176 lds_w_wr, v177 lds_x_wr, v178 lds_w_rd, v179 lds_x_rd, v180 lds_dw_rd, v181 lds_dx_rd, v182 tid_bak
    #  v[183:186] p_q0..p_q3 (4 dwords W)
    #  v[187:190] p_x0a, p_x0b, p_x1a, p_x1b (4 dwords X)
    #  v191 p_dm, v[192:193] p_dxs
    #  v[194:199] tmp0..tmp5
    #
    # SGPR map (masks):
    #  s[20:23] w_mask0..3, s[24:25] x_mask0..1, s26 dm_mask, s27 dxs_mask
    #  s28 carry, s29 wx_cur, s30 kb_cur, s31 save_exec, s32 wx_nxt, s33 do_pf, s34 sb_idx, s35 tmp
    #  s13 w_row_bytes, s14 x_col_bytes, s15 kbx_idx, s10 n_kb, s11 N, s12 T
    lines = []
    e = lines.append

    def prefetch_sb(tag: str):
        for r in range(183, 191):
            e(f"    v_mov_b32_e32 v{r}, 0")
        for i in range(4):
            p = 160 + i * 2
            m = 20 + i
            e(f"    s_and_saveexec_b32 s31, s{m}")
            e(f"    s_cbranch_execz .L_pw{i}_{tag}")
            e(f"    global_load_dword v{183+i}, v[{p}:{p+1}], off slc")
            e(f".L_pw{i}_{tag}:")
            e("    s_mov_b32 exec_lo, s31")
        for i in range(2):
            p = 168 + i * 2
            m = 24 + i
            e(f"    s_and_saveexec_b32 s31, s{m}")
            e(f"    s_cbranch_execz .L_px{i}_{tag}")
            e("    s_clause 0x1")
            e(f"    global_load_dword v{187 + i*2}, v[{p}:{p+1}], off offset:0")
            e(f"    global_load_dword v{188 + i*2}, v[{p}:{p+1}], off offset:16")
            e(f".L_px{i}_{tag}:")
            e("    s_mov_b32 exec_lo, s31")

    def commit_sb():
        for i in range(4):
            off = i * 128
            if is_sdot8:
                e(f"    v_xor_b32_e32 v196, 0x88888888, v{183+i}")
                e(f"    ds_write_b32 v194, v196 offset:{off}")
            else:
                e(f"    v_and_b32_e32 v196, 0x0f0f0f0f, v{183+i}")
                e(f"    v_lshrrev_b32_e32 v197, 4, v{183+i}")
                e("    v_and_b32_e32 v197, 0x0f0f0f0f, v197")
                e(f"    ds_write_b32 v194, v196 offset:{off}")
                e(f"    ds_write_b32 v194, v197 offset:{4 * w_stride_b + off}")
        if is_sdot8:
            e("    ds_write_b32 v195, v187")
            e(f"    ds_write_b32 v195, v188 offset:{4 * x_stride_b}")
            e("    ds_write_b32 v195, v189 offset:128")
            e(f"    ds_write_b32 v195, v190 offset:{4 * x_stride_b + 128}")
        else:
            e("    ds_write_b32 v195, v187")
            e(f"    ds_write_b32 v195, v188 offset:{4 * x_stride_b}")
            e("    ds_write_b32 v195, v189 offset:128")
            e(f"    ds_write_b32 v195, v190 offset:{4 * x_stride_b + 128}")

    def commit_scales(tag: str, dw_off_expr: str, dx_off_expr: str):
        # All 128 threads load 1 dm row each (dw[0..127], doff[0..127])
        e("    s_and_saveexec_b32 s31, s26")
        e(f"    s_cbranch_execz .L_cdm_{tag}")
        e("    v_and_b32_e32 v196, 0x0000ffff, v191")
        e("    v_lshrrev_b32_e32 v197, 16, v191")
        e("    v_cvt_f32_f16_e32 v196, v196")
        e("    v_cvt_f32_f16_e32 v197, v197")
        if is_sdot8:
            e("    v_add_f32_e32 v197, 8.0, v197")
        e("    v_mul_f32_e32 v197, v196, v197")
        e("    v_lshlrev_b32_e32 v198, 2, v182")
        e(f"    v_add_nc_u32_e32 v198, {lds_dw0}, v198")
        if dw_off_expr:
            e(f"    v_add_nc_u32_e32 v198, {dw_off_expr}, v198")
        e("    ds_write_b32 v198, v196")
        e("    ds_write_b32 v198, v197 offset:512")
        e(f".L_cdm_{tag}:")
        e("    s_mov_b32 exec_lo, s31")
        # Threads 0..63 load 1 dxs col each (dx[0..63], sx[0..63])
        e("    s_and_saveexec_b32 s31, s27")
        e(f"    s_cbranch_execz .L_cdx_{tag}")
        e("    v_lshlrev_b32_e32 v198, 2, v182")
        e(f"    v_add_nc_u32_e32 v198, {lds_dx0}, v198")
        if dx_off_expr:
            e(f"    v_add_nc_u32_e32 v198, {dx_off_expr}, v198")
        e("    ds_write_b32 v198, v192")
        e("    ds_write_b32 v198, v193 offset:256")
        e(f".L_cdx_{tag}:")
        e("    s_mov_b32 exec_lo, s31")

    def issue_k(k_dw: int, a_base: int, b_base: int):
        # 0-conflict reads:
        #   A: ty=0..3 -> banks 0..15; offset:0 (rows +0..3), offset:256 (rows +64..67)
        #   B: tx=0..7 -> banks 0..31; offset:0 (cols +0..3), offset:128 (cols +32..35)
        e(f"    ds_read_b128 v[{a_base}:{a_base+3}], v194 offset:{k_dw * w_stride_b}")
        e(f"    ds_read_b128 v[{a_base+4}:{a_base+7}], v194 offset:{k_dw * w_stride_b + 256}")
        e(f"    ds_read_b128 v[{b_base}:{b_base+3}], v195 offset:{k_dw * x_stride_b}")
        e(f"    ds_read_b128 v[{b_base+4}:{b_base+7}], v195 offset:{k_dw * x_stride_b + 128}")

    def emit_dots(a_base: int, b_base: int):
        inst = "v_dot8_i32_i4" if is_sdot8 else "v_dot4c_i32_i8"
        for r in range(8):
            for c in range(8):
                if is_sdot8:
                    e(f"    {inst} v{64 + r*8 + c}, v{a_base + r}, v{b_base + c}, v{64 + r*8 + c}")
                else:
                    e(f"    {inst} v{64 + r*8 + c}, v{a_base + r}, v{b_base + c}")

    if is_sdot8:
        # For sdot8, each iteration loads 4 dwords per row/col (8 dwords of k_dw=0..7).
        # Wait: commit_sb above wrote only 1 dword per W row, so for sdot8 we need 2 dwords
        # (offset:0 and offset:16) or 4 dwords per thread. Here we keep the sdot8 path clean:
        # 128t sdot4 is our primary target; sdot8 loads 2 dwords at offset:0 and offset:16!
        raise NotImplementedError("Use gen_fq4_sdot8_128t for sdot8")

    e("// AUTO-GENERATED by tools/gen_sdot4_128x64_128t.py — do not edit manually.")
    e("// 128-thread (16x8, 8x8 tile) ZERO-conflict FQ4_256 x Q8_256 -> FP32 (WGM=4, 16 KiB LDS)")
    e(".text")
    e('.amdgcn_target "amdgcn-amd-amdhsa--gfx1030"')
    e(".p2align 8")
    e(f".globl {sym}")
    e(f".type {sym},@function")
    e(f"{sym}:")
    e("    s_load_dwordx4 s[4:7], s[0:1], 0x0")
    e("    s_load_dwordx4 s[8:11], s[0:1], 0x10")
    e("    s_load_dword   s12, s[0:1], 0x20")
    e("    v_mov_b32_e32  v182, v0")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_ashr_i32     s10, s10, 8")
    e("    s_cmp_le_i32   s10, 0")
    e("    s_cbranch_scc1 .L_done")
    e("    s_cmp_le_i32   s11, 0")
    e("    s_cbranch_scc1 .L_done")
    e("    s_cmp_le_i32   s12, 0")
    e("    s_cbranch_scc1 .L_done")
    emit_swizzle(e, 128, 64, 7, 6, "s11", "s12")
    e("    s_mul_i32      s13, s10, 132")
    e(f"    s_mul_i32      s14, s10, {x_kb_bytes}")
    # Masks (ld_idx = tid>>2 [0..31], ld_j = tid&3 [0..3])
    e("    v_lshrrev_b32_e32 v194, 2, v182")
    e("    v_and_b32_e32     v195, 3, v182")
    for i in range(4):
        e(f"    v_add_nc_u32_e32  v196, {i*32}, v194")
        e("    v_add_nc_u32_e32  v196, s2, v196")
        e(f"    v_cmp_lt_i32_e64  s{20+i}, v196, s11")
        e("    v_lshlrev_b32_e32 v197, 2, v195")
        e("    v_add_nc_u32_e32  v197, 4, v197")
        p = 160 + i * 2
        e(f"    v_mad_u64_u32 v[{p}:{p+1}], s28, v196, s13, s[4:5]")
        e(f"    v_add_co_u32 v{p}, s28, v{p}, v197")
        e(f"    v_add_co_ci_u32_e64 v{p+1}, s28, 0, v{p+1}, s28")
    for i in range(2):
        e(f"    v_add_nc_u32_e32  v196, {i*32}, v194")
        e("    v_add_nc_u32_e32  v196, s3, v196")
        e(f"    v_cmp_lt_i32_e64  s{24+i}, v196, s12")
        e("    v_lshlrev_b32_e32 v197, 2, v195")
        e(f"    v_add_nc_u32_e32  v197, {x_hdr_off}, v197")
        p = 168 + i * 2
        e(f"    v_mad_u64_u32 v[{p}:{p+1}], s28, v196, s14, s[6:7]")
        e(f"    v_add_co_u32 v{p}, s28, v{p}, v197")
        e(f"    v_add_co_ci_u32_e64 v{p+1}, s28, 0, v{p+1}, s28")
    e("    v_add_nc_u32_e32  v196, s2, v182")
    e("    v_cmp_lt_i32_e64  s26, v196, s11")
    e("    v_mad_u64_u32 v[172:173], s28, v196, s13, s[4:5]")
    e("    v_cmp_lt_u32_e64  s27, v182, 64")
    e("    v_add_nc_u32_e32  v196, s3, v182")
    e("    v_cmp_lt_i32_e64  s31, v196, s12")
    e("    s_and_b32         s27, s27, s31")
    e("    v_mad_u64_u32 v[174:175], s28, v196, s14, s[6:7]")
    # LDS write offsets (0-conflict)
    e(f"    v_mul_lo_u32      v176, v195, {w_stride_b}")
    e("    v_lshlrev_b32_e32 v196, 2, v194")
    e("    v_add_nc_u32_e32  v176, v196, v176")
    e(f"    v_mul_lo_u32      v177, v195, {x_stride_b}")
    e("    v_add_nc_u32_e32  v177, v196, v177")
    e(f"    v_add_nc_u32_e32  v177, {lds_x0}, v177")
    # LDS read offsets (16x8, 0-conflict!)
    e("    v_lshrrev_b32_e32 v194, 3, v182")       # ty (0..15)
    e("    v_and_b32_e32     v195, 7, v182")       # tx (0..7)
    e("    v_lshlrev_b32_e32 v178, 4, v194")       # ty * 16
    e("    v_lshlrev_b32_e32 v179, 4, v195")       # tx * 16
    e(f"    v_add_nc_u32_e32  v179, {lds_x0}, v179")
    e("    v_lshlrev_b32_e32 v180, 4, v194")
    e(f"    v_add_nc_u32_e32  v180, {lds_dw0}, v180")
    e("    v_lshlrev_b32_e32 v181, 4, v195")
    e(f"    v_add_nc_u32_e32  v181, {lds_dx0}, v181")
    for r in range(64):
        e(f"    v_mov_b32_e32 v{r}, 0")
    # Prologue
    e("    v_mov_b32_e32 v191, 0")
    e("    s_and_saveexec_b32 s31, s26")
    e("    s_cbranch_execz .L_skip_dm0")
    e("    global_load_dword v191, v[172:173], off slc")
    e(".L_skip_dm0:")
    e("    s_mov_b32 exec_lo, s31")
    e("    v_mov_b32_e32 v192, 0")
    e("    v_mov_b32_e32 v193, 0")
    e("    s_and_saveexec_b32 s31, s27")
    e("    s_cbranch_execz .L_skip_dxs0")
    e("    global_load_dwordx2 v[192:193], v[174:175], off")
    e(".L_skip_dxs0:")
    e("    s_mov_b32 exec_lo, s31")
    prefetch_sb("p0")
    e("    s_waitcnt vmcnt(0)")
    e("    v_mov_b32_e32 v194, v176")
    e("    v_mov_b32_e32 v195, v177")
    commit_sb()
    commit_scales("p0", "", "")
    for i in range(4):
        p = 160 + i * 2
        e(f"    v_add_co_u32 v{p}, s28, v{p}, {w_ptr_inc}")
        e(f"    v_add_co_ci_u32_e64 v{p+1}, s28, 0, v{p+1}, s28")
    for i in range(2):
        p = 168 + i * 2
        e(f"    v_add_co_u32 v{p}, s28, v{p}, {x_ptr_inc}")
        e(f"    v_add_co_ci_u32_e64 v{p+1}, s28, 0, v{p+1}, s28")
    e("    v_add_co_u32 v172, s28, v172, 132")
    e("    v_add_co_ci_u32_e64 v173, s28, 0, v173, s28")
    e(f"    v_add_co_u32 v174, s28, v174, {x_kb_bytes}")
    e("    v_add_co_ci_u32_e64 v175, s28, 0, v175, s28")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_barrier")
    e("    s_mov_b32 s15, 0")
    e("    s_mov_b32 s29, 0")   # wx_cur
    e("    s_mov_b32 s43, 0")   # x_cur (toggle 2304)
    e("    s_mov_b32 s30, 0")   # kb_cur (0 or 1024 for dw, 0 or 512 for dx)
    # Wait: use s30=0/1 toggle shifted? Easier: s30=0/1024, dx uses s30>>1!
    e(".L_kbx_loop:")
    for r in range(64, 128):
        e(f"    v_mov_b32_e32 v{r}, 0")
    e("    s_mov_b32 s34, 0")
    e(".L_sb_loop:")
    e(f"    s_xor_b32 s32, s29, {lds_w1}")
    e(f"    s_xor_b32 s44, s43, {lds_x1 - lds_x0}")
    e("    s_mov_b32 s33, 0")
    e(f"    s_cmp_lt_u32 s34, {n_sb - 1}")
    e("    s_cbranch_scc1 .L_do_pf")
    e("    s_add_i32 s35, s15, 1")
    e("    s_cmp_lt_i32 s35, s10")
    e("    s_cbranch_scc0 .L_no_pf")
    for i in range(4):
        p = 160 + i * 2
        e(f"    v_add_co_u32 v{p}, s28, v{p}, 4")
        e(f"    v_add_co_ci_u32_e64 v{p+1}, s28, 0, v{p+1}, s28")
    for i in range(2):
        p = 168 + i * 2
        e(f"    v_add_co_u32 v{p}, s28, v{p}, 8")
        e(f"    v_add_co_ci_u32_e64 v{p+1}, s28, 0, v{p+1}, s28")
    e("    v_mov_b32_e32 v191, 0")
    e("    s_and_saveexec_b32 s31, s26")
    e("    s_cbranch_execz .L_skip_dmn")
    e("    global_load_dword v191, v[172:173], off slc")
    e(".L_skip_dmn:")
    e("    s_mov_b32 exec_lo, s31")
    e("    v_mov_b32_e32 v192, 0")
    e("    v_mov_b32_e32 v193, 0")
    e("    s_and_saveexec_b32 s31, s27")
    e("    s_cbranch_execz .L_skip_dxsn")
    e("    global_load_dwordx2 v[192:193], v[174:175], off")
    e(".L_skip_dxsn:")
    e("    s_mov_b32 exec_lo, s31")
    e(".L_do_pf:")
    e("    s_mov_b32 s33, 1")
    prefetch_sb("lp")
    e(".L_no_pf:")
    e("    v_add_nc_u32_e32 v194, s29, v178")
    e("    v_add_nc_u32_e32 v195, s43, v179")
    issue_k(0, 128, 136)
    for k_dw in range(7):
        cur_a, cur_b = (128, 136) if (k_dw % 2 == 0) else (144, 152)
        nxt_a, nxt_b = (144, 152) if (k_dw % 2 == 0) else (128, 136)
        issue_k(k_dw + 1, nxt_a, nxt_b)
        e("    s_waitcnt lgkmcnt(4)")
        emit_dots(cur_a, cur_b)
    e("    s_waitcnt lgkmcnt(0)")
    emit_dots(144, 152)
    e("    s_cmp_eq_u32 s33, 0")
    e("    s_cbranch_scc1 .L_skip_cm")
    e("    s_waitcnt vmcnt(0)")
    e("    v_add_nc_u32_e32 v194, s32, v176")
    e("    v_add_nc_u32_e32 v195, s44, v177")
    commit_sb()
    e(f"    s_cmp_eq_u32 s34, {n_sb - 1}")
    e("    s_cbranch_scc0 .L_skip_cm")
    e("    s_xor_b32 s35, s30, 1024")
    e("    s_lshr_b32 s40, s35, 1")
    commit_scales("lp", "s35", "s40")
    e(".L_skip_cm:")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_barrier")
    e("    s_mov_b32 s29, s32")
    e("    s_mov_b32 s43, s44")
    e("    s_cmp_eq_u32 s33, 0")
    e("    s_cbranch_scc1 .L_adv_done")
    for i in range(4):
        p = 160 + i * 2
        e(f"    v_add_co_u32 v{p}, s28, v{p}, {w_ptr_inc}")
        e(f"    v_add_co_ci_u32_e64 v{p+1}, s28, 0, v{p+1}, s28")
    for i in range(2):
        p = 168 + i * 2
        e(f"    v_add_co_u32 v{p}, s28, v{p}, {x_ptr_inc}")
        e(f"    v_add_co_ci_u32_e64 v{p+1}, s28, 0, v{p+1}, s28")
    e(".L_adv_done:")
    e("    s_add_i32 s34, s34, 1")
    e(f"    s_cmp_lt_u32 s34, {n_sb}")
    e("    s_cbranch_scc1 .L_sb_loop")
    # Once-per-kbx rescale into dead a0/b0/a1/b1
    e("    s_lshr_b32 s40, s30, 1")
    e("    v_add_nc_u32_e32 v194, s30, v180")
    e("    v_add_nc_u32_e32 v195, s40, v181")
    e("    ds_read_b128 v[128:131], v194 offset:0")
    e("    ds_read_b128 v[132:135], v194 offset:256")
    e("    ds_read_b128 v[144:147], v194 offset:512")
    e("    ds_read_b128 v[148:151], v194 offset:768")
    e("    ds_read_b128 v[136:139], v195 offset:0")
    e("    ds_read_b128 v[140:143], v195 offset:128")
    e("    ds_read_b128 v[152:155], v195 offset:256")
    e("    ds_read_b128 v[156:159], v195 offset:384")
    for r in range(64, 128):
        e(f"    v_cvt_f32_i32_e32 v{r}, v{r}")
    e("    s_waitcnt lgkmcnt(0)")
    for r in range(8):
        for c in range(8):
            e(f"    v_mul_f32_e32 v{194+c if c < 6 else 194}, v{128+r}, v{136+c}")
            e(f"    v_fmac_f32_e32 v{r*8+c}, v{194+c if c < 6 else 194}, v{64+r*8+c}")
            e(f"    v_fmac_f32_e32 v{r*8+c}, v{144+r}, v{152+c}")
    e("    s_xor_b32 s30, s30, 1024")
    e("    v_add_co_u32 v172, s28, v172, 132")
    e("    v_add_co_ci_u32_e64 v173, s28, 0, v173, s28")
    e(f"    v_add_co_u32 v174, s28, v174, {x_kb_bytes}")
    e("    v_add_co_ci_u32_e64 v175, s28, 0, v175, s28")
    e("    s_add_i32 s15, s15, 1")
    e("    s_cmp_lt_i32 s15, s10")
    e("    s_cbranch_scc1 .L_kbx_loop")
    # Epilogue store (row_lo = ty*4, row_hi = ty*4+64; col_lo = tx*4, col_hi = tx*4+32)
    e("    v_lshrrev_b32_e32 v194, 3, v182")
    e("    v_and_b32_e32     v195, 7, v182")
    e("    v_lshlrev_b32_e32 v194, 2, v194")
    e("    v_add_nc_u32_e32  v194, s2, v194")
    e("    v_lshlrev_b32_e32 v195, 2, v195")
    e("    v_add_nc_u32_e32  v195, s3, v195")
    for c in range(8):
        coff = c if c < 4 else (32 + (c - 4))
        e(f"    v_add_nc_u32_e32 v196, {coff}, v195")
        e("    v_cmp_lt_i32_e64 s20, v196, s12")
        e("    v_mad_u64_u32 v[160:161], s28, v196, s11, 0")
        e("    v_lshlrev_b64 v[160:161], 2, v[160:161]")
        e("    v_add_co_u32 v160, s28, v160, s8")
        e("    v_add_co_ci_u32_e64 v161, s28, s9, v161, s28")
        e("    v_lshlrev_b32_e32 v197, 2, v194")
        e("    v_add_co_u32 v160, s28, v160, v197")
        e("    v_add_co_ci_u32_e64 v161, s28, 0, v161, s28")
        for r in range(8):
            roff = r if r < 4 else (64 + (r - 4))
            e(f"    v_add_nc_u32_e32 v198, {roff}, v194")
            e("    v_cmp_lt_i32_e64 s21, v198, s11")
            e("    s_and_b32 s21, s21, s20")
            e("    s_and_saveexec_b32 s31, s21")
            e(f"    global_store_dword v[160:161], v{r*8+c}, off offset:{roff*4}")
            e("    s_mov_b32 exec_lo, s31")
    emit_metadata(e, sym, lds_total, n_vgpr, n_sgpr, FQ4_ARGS, 36)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")
    return out_path


def gen_fq4_sdot8_128t(out_path: Path) -> Path:
    """128-thread (16x8, 8x8 tile) ZERO-conflict FQ4_256 x Q4_256 -> FP32 (v_dot8_i32_i4)."""
    sym = "fq4_sdot8_q4_256_128x64_128t_f32"
    w_stride_b = 132 * 4   # 528 B (4*132 % 32 = 16 -> 0 write bank conflicts for ld_h=0,1!)
    x_stride_b = 68 * 4    # 272 B (4*68 % 32 = 16  -> 0 write bank conflicts for ld_h=0,1!)
    lds_w1 = 4224          # 8 * 528
    lds_x0, lds_x1 = 8448, 10624   # 2176 B each
    lds_dx0 = 12800        # 64*4*2 = 512 B/buf -> 1024 B total
    lds_dw0 = 13824        # 128*4*2 = 1024 B/buf -> 2048 B total
    lds_total = 15872      # 15.5 KiB
    n_vgpr, n_sgpr = 200, 48

    # K_STEP=64 (16 bytes/row/col = 1 global_load_dwordx4! Wait: +4 hdr not 16B-aligned -> use 4x dwordx1 s_clause!)
    # With ld_idx = tid>>1 (0..63), ld_h = tid&1 (0..1):
    #   Each thread loads 16 B = 4 dwords (k_dw = ld_h*4 + 0..3) using s_clause 0x3 global_load_dword!
    #   (ld_idx=0..15, ld_h=0 -> banks 0..15; ld_h=1 -> banks 16..31 => ZERO write bank conflicts!)
    lines = []
    e = lines.append

    def prefetch_p(tag: str):
        for r in range(177, 189):
            e(f"    v_mov_b32_e32 v{r}, 0")
        e("    s_and_saveexec_b32 s31, s24")
        e(f"    s_cbranch_execz .L_pw0_{tag}")
        e("    s_clause 0x3")
        for j in range(4):
            e(f"    global_load_dword v{177+j}, v[160:161], off offset:{j*4} slc")
        e(f".L_pw0_{tag}:")
        e("    s_mov_b32 exec_lo, s31")
        e("    s_and_saveexec_b32 s31, s25")
        e(f"    s_cbranch_execz .L_pw1_{tag}")
        e("    s_clause 0x3")
        for j in range(4):
            e(f"    global_load_dword v{181+j}, v[162:163], off offset:{j*4} slc")
        e(f".L_pw1_{tag}:")
        e("    s_mov_b32 exec_lo, s31")
        e("    s_and_saveexec_b32 s31, s26")
        e(f"    s_cbranch_execz .L_px_{tag}")
        e("    s_clause 0x3")
        for j in range(4):
            e(f"    global_load_dword v{185+j}, v[164:165], off offset:{j*4}")
        e(f".L_px_{tag}:")
        e("    s_mov_b32 exec_lo, s31")

    def commit_p():
        for j in range(4):
            e(f"    v_xor_b32_e32 v194, 0x88888888, v{177+j}")
            e(f"    ds_write_b32 v192, v194 offset:{j * w_stride_b}")
            e(f"    v_xor_b32_e32 v194, 0x88888888, v{181+j}")
            e(f"    ds_write_b32 v194_addr_FIX")  # replaced below
        for j in range(4):
            e(f"    ds_write_b32 v193, v{185+j} offset:{j * x_stride_b}")

    # Rebuild commit_p cleanly without placeholder
    def commit_p_clean():
        for j in range(4):
            e(f"    v_xor_b32_e32 v194, 0x88888888, v{177+j}")
            e(f"    ds_write_b32 v192, v194 offset:{j * w_stride_b}")
            e(f"    v_xor_b32_e32 v194, 0x88888888, v{181+j}")
            e(f"    ds_write_b32 v192, v194 offset:{j * w_stride_b + 256}")
        for j in range(4):
            e(f"    ds_write_b32 v193, v{185+j} offset:{j * x_stride_b}")

    def commit_scales(tag: str, dw_off_expr: str, dx_off_expr: str):
        e("    s_and_saveexec_b32 s31, s27")
        e(f"    s_cbranch_execz .L_cdm_{tag}")
        e("    v_and_b32_e32 v194, 0x0000ffff, v189")
        e("    v_lshrrev_b32_e32 v195, 16, v189")
        e("    v_cvt_f32_f16_e32 v194, v194")
        e("    v_cvt_f32_f16_e32 v195, v195")
        e("    v_add_f32_e32 v195, 0x41000000, v195")
        e("    v_mul_f32_e32 v195, v194, v195")
        e("    v_lshlrev_b32_e32 v196, 2, v176")
        e(f"    v_add_nc_u32_e32 v196, {lds_dw0}, v196")
        if dw_off_expr:
            e(f"    v_add_nc_u32_e32 v196, {dw_off_expr}, v196")
        e("    ds_write_b32 v196, v194")
        e("    ds_write_b32 v196, v195 offset:512")
        e(f".L_cdm_{tag}:")
        e("    s_mov_b32 exec_lo, s31")
        e("    s_and_saveexec_b32 s31, s33")
        e(f"    s_cbranch_execz .L_cdx_{tag}")
        e("    v_lshlrev_b32_e32 v196, 2, v176")
        e(f"    v_add_nc_u32_e32 v196, {lds_dx0}, v196")
        if dx_off_expr:
            e(f"    v_add_nc_u32_e32 v196, {dx_off_expr}, v196")
        e("    ds_write_b32 v196, v190")
        e("    ds_write_b32 v196, v191 offset:256")
        e(f".L_cdx_{tag}:")
        e("    s_mov_b32 exec_lo, s31")

    def issue_k(k_dw: int, a_base: int, b_base: int):
        e(f"    ds_read_b128 v[{a_base}:{a_base+3}], v192 offset:{k_dw * w_stride_b}")
        e(f"    ds_read_b128 v[{a_base+4}:{a_base+7}], v192 offset:{k_dw * w_stride_b + 256}")
        e(f"    ds_read_b128 v[{b_base}:{b_base+3}], v193 offset:{k_dw * x_stride_b}")
        e(f"    ds_read_b128 v[{b_base+4}:{b_base+7}], v193 offset:{k_dw * x_stride_b + 128}")

    def emit_dots(a_base: int, b_base: int):
        for r in range(8):
            for c in range(8):
                e(f"    v_dot8_i32_i4 v{64 + r*8 + c}, v{a_base + r}, v{b_base + c}, v{64 + r*8 + c}")

    # VGPR map:
    #  v[0:63] c_acc, v[64:127] ci
    #  v[128:159] a0/b0/a1/b1
    #  v[160:161] w_ptr0, v[162:163] w_ptr1, v[164:165] x_ptr
    #  v[166:167] dm_ptr, v[168:169] dxs_ptr
    #  v170 lds_w_wr, v171 lds_x_wr, v172 lds_w_rd, v173 lds_x_rd, v174 lds_dw_rd, v175 lds_dx_rd, v176 tid_bak
    #  v[177:180] pw0[4], v[181:184] pw1[4], v[185:188] px[4]
    #  v189 p_dm, v[190:191] p_dxs
    #  v[192:199] tmp0..tmp7
    e("// AUTO-GENERATED by tools/gen_sdot4_128x64_128t.py — do not edit manually.")
    e("// 128-thread (16x8, 8x8 tile) ZERO-conflict FQ4_256 x Q4_256 sdot8 -> FP32 (15.5 KiB LDS)")
    e(".text")
    e('.amdgcn_target "amdgcn-amd-amdhsa--gfx1030"')
    e(".p2align 8")
    e(f".globl {sym}")
    e(f".type {sym},@function")
    e(f"{sym}:")
    e("    s_load_dwordx4 s[4:7], s[0:1], 0x0")
    e("    s_load_dwordx4 s[8:11], s[0:1], 0x10")
    e("    s_load_dword   s12, s[0:1], 0x20")
    e("    v_mov_b32_e32  v176, v0")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_ashr_i32     s10, s10, 8")
    e("    s_cmp_le_i32   s10, 0")
    e("    s_cbranch_scc1 .L_done")
    e("    s_cmp_le_i32   s11, 0")
    e("    s_cbranch_scc1 .L_done")
    e("    s_cmp_le_i32   s12, 0")
    e("    s_cbranch_scc1 .L_done")
    emit_swizzle(e, 128, 64, 7, 6, "s11", "s12")
    e("    s_mul_i32      s13, s10, 132")
    e("    s_mul_i32      s14, s10, 136")
    # ld_idx = tid>>1 (0..63), ld_h = tid&1 (0..1)
    e("    v_lshrrev_b32_e32 v192, 1, v176")
    e("    v_and_b32_e32     v193, 1, v176")
    e("    v_add_nc_u32_e32  v194, s2, v192")
    e("    v_add_nc_u32_e32  v195, 64, v194")
    e("    v_cmp_lt_i32_e64  s24, v194, s11")
    e("    v_cmp_lt_i32_e64  s25, v195, s11")
    e("    v_add_nc_u32_e32  v196, s3, v192")
    e("    v_cmp_lt_i32_e64  s26, v196, s12")
    e("    v_add_nc_u32_e32  v197, s2, v176")
    e("    v_cmp_lt_i32_e64  s27, v197, s11")
    e("    v_cmp_lt_u32_e64  s33, v176, 64")
    e("    v_add_nc_u32_e32  v198, s3, v176")
    e("    v_cmp_lt_i32_e64  s31, v198, s12")
    e("    s_and_b32         s33, s33, s31")
    # Global pointers
    e("    v_lshlrev_b32_e32 v177, 4, v193")       # ld_h * 16
    e("    v_add_nc_u32_e32  v178, 4, v177")
    e("    v_add_nc_u32_e32  v179, 8, v177")
    e("    v_mad_u64_u32 v[160:161], s28, v194, s13, s[4:5]")
    e("    v_add_co_u32 v160, s28, v160, v178")
    e("    v_add_co_ci_u32_e64 v161, s28, 0, v161, s28")
    e("    v_mad_u64_u32 v[162:163], s28, v195, s13, s[4:5]")
    e("    v_add_co_u32 v162, s28, v162, v178")
    e("    v_add_co_ci_u32_e64 v163, s28, 0, v163, s28")
    e("    v_mad_u64_u32 v[164:165], s28, v196, s14, s[6:7]")
    e("    v_add_co_u32 v164, s28, v164, v179")
    e("    v_add_co_ci_u32_e64 v165, s28, 0, v165, s28")
    e("    v_mad_u64_u32 v[166:167], s28, v197, s13, s[4:5]")
    e("    v_mad_u64_u32 v[168:169], s28, v198, s14, s[6:7]")
    # Zero-conflict LDS write offsets: ld_h * 4 * stride_b + ld_idx * 4
    e(f"    v_mul_lo_u32      v170, v193, {4 * w_stride_b}")
    e("    v_lshlrev_b32_e32 v199, 2, v192")
    e("    v_add_nc_u32_e32  v170, v199, v170")
    e(f"    v_mul_lo_u32      v171, v193, {4 * x_stride_b}")
    e("    v_add_nc_u32_e32  v171, v199, v171")
    e(f"    v_add_nc_u32_e32  v171, {lds_x0}, v171")
    # Zero-conflict LDS read offsets (16x8)
    e("    v_lshrrev_b32_e32 v192, 3, v176")
    e("    v_and_b32_e32     v193, 7, v176")
    e("    v_lshlrev_b32_e32 v172, 4, v192")
    e("    v_lshlrev_b32_e32 v173, 4, v193")
    e(f"    v_add_nc_u32_e32  v173, {lds_x0}, v173")
    e("    v_lshlrev_b32_e32 v174, 4, v192")
    e(f"    v_add_nc_u32_e32  v174, {lds_dw0}, v174")
    e("    v_lshlrev_b32_e32 v175, 4, v193")
    e(f"    v_add_nc_u32_e32  v175, {lds_dx0}, v175")
    for r in range(64):
        e(f"    v_mov_b32_e32 v{r}, 0")
    # Prologue
    e("    v_mov_b32_e32 v189, 0")
    e("    s_and_saveexec_b32 s31, s27")
    e("    s_cbranch_execz .L_skip_dm0")
    e("    global_load_dword v189, v[166:167], off slc")
    e(".L_skip_dm0:")
    e("    s_mov_b32 exec_lo, s31")
    e("    v_mov_b32_e32 v190, 0")
    e("    v_mov_b32_e32 v191, 0")
    e("    s_and_saveexec_b32 s31, s33")
    e("    s_cbranch_execz .L_skip_dxs0")
    e("    global_load_dwordx2 v[190:191], v[168:169], off")
    e(".L_skip_dxs0:")
    e("    s_mov_b32 exec_lo, s31")
    prefetch_p("p0")
    e("    s_waitcnt vmcnt(0)")
    e("    v_mov_b32_e32 v192, v170")
    e("    v_mov_b32_e32 v193, v171")
    commit_p_clean()
    commit_scales("p0", "", "")
    for p_lo, p_hi, inc in [(160,161,32),(162,163,32),(164,165,32),(166,167,132),(168,169,136)]:
        e(f"    v_add_co_u32 v{p_lo}, s28, v{p_lo}, {inc}")
        e(f"    v_add_co_ci_u32_e64 v{p_hi}, s28, 0, v{p_hi}, s28")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_barrier")
    e("    s_mov_b32 s15, 0")
    e("    s_mov_b32 s29, 0")
    e("    s_mov_b32 s43, 0")
    e("    s_mov_b32 s30, 0")
    e(".L_kbx_loop:")
    for r in range(64, 128):
        e(f"    v_mov_b32_e32 v{r}, 0")
    e("    s_mov_b32 s34, 0")
    e(".L_p_loop:")
    e(f"    s_xor_b32 s32, s29, {lds_w1}")
    e(f"    s_xor_b32 s44, s43, {lds_x1 - lds_x0}")
    e("    s_mov_b32 s35, 0")   # do_pf
    e("    s_cmp_lt_u32 s34, 3")
    e("    s_cbranch_scc1 .L_do_pf")
    e("    s_add_i32 s40, s15, 1")
    e("    s_cmp_lt_i32 s40, s10")
    e("    s_cbranch_scc0 .L_no_pf")
    for p_lo, p_hi, inc in [(160,161,4),(162,163,4),(164,165,8)]:
        e(f"    v_add_co_u32 v{p_lo}, s28, v{p_lo}, {inc}")
        e(f"    v_add_co_ci_u32_e64 v{p_hi}, s28, 0, v{p_hi}, s28")
    e("    v_mov_b32_e32 v189, 0")
    e("    s_and_saveexec_b32 s31, s27")
    e("    s_cbranch_execz .L_skip_dmn")
    e("    global_load_dword v189, v[166:167], off slc")
    e(".L_skip_dmn:")
    e("    s_mov_b32 exec_lo, s31")
    e("    v_mov_b32_e32 v190, 0")
    e("    v_mov_b32_e32 v191, 0")
    e("    s_and_saveexec_b32 s31, s33")
    e("    s_cbranch_execz .L_skip_dxsn")
    e("    global_load_dwordx2 v[190:191], v[168:169], off")
    e(".L_skip_dxsn:")
    e("    s_mov_b32 exec_lo, s31")
    e(".L_do_pf:")
    e("    s_mov_b32 s35, 1")
    prefetch_p("lp")
    e(".L_no_pf:")
    e("    v_add_nc_u32_e32 v192, s29, v172")
    e("    v_add_nc_u32_e32 v193, s43, v173")
    issue_k(0, 128, 136)
    for k_dw in range(7):
        cur_a, cur_b = (128, 136) if (k_dw % 2 == 0) else (144, 152)
        nxt_a, nxt_b = (144, 152) if (k_dw % 2 == 0) else (128, 136)
        issue_k(k_dw + 1, nxt_a, nxt_b)
        e("    s_waitcnt lgkmcnt(4)")
        emit_dots(cur_a, cur_b)
    e("    s_waitcnt lgkmcnt(0)")
    emit_dots(144, 152)
    e("    s_cmp_eq_u32 s35, 0")
    e("    s_cbranch_scc1 .L_skip_cm")
    e("    s_waitcnt vmcnt(0)")
    e("    v_add_nc_u32_e32 v192, s32, v170")
    e("    v_add_nc_u32_e32 v193, s44, v171")
    commit_p_clean()
    e("    s_cmp_eq_u32 s34, 3")
    e("    s_cbranch_scc0 .L_skip_cm")
    e("    s_xor_b32 s40, s30, 1024")
    e("    s_lshr_b32 s41, s40, 1")
    commit_scales("lp", "s40", "s41")
    e(".L_skip_cm:")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_barrier")
    e("    s_mov_b32 s29, s32")
    e("    s_mov_b32 s43, s44")
    e("    s_cmp_eq_u32 s35, 0")
    e("    s_cbranch_scc1 .L_adv_done")
    for p_lo, p_hi, inc in [(160,161,32),(162,163,32),(164,165,32)]:
        e(f"    v_add_co_u32 v{p_lo}, s28, v{p_lo}, {inc}")
        e(f"    v_add_co_ci_u32_e64 v{p_hi}, s28, 0, v{p_hi}, s28")
    e(".L_adv_done:")
    e("    s_add_i32 s34, s34, 1")
    e("    s_cmp_lt_u32 s34, 4")
    e("    s_cbranch_scc1 .L_p_loop")
    # Once-per-kbx rescale
    e("    s_lshr_b32 s41, s30, 1")
    e("    v_add_nc_u32_e32 v192, s30, v174")
    e("    v_add_nc_u32_e32 v193, s41, v175")
    e("    ds_read_b128 v[128:131], v192 offset:0")
    e("    ds_read_b128 v[132:135], v192 offset:256")
    e("    ds_read_b128 v[144:147], v192 offset:512")
    e("    ds_read_b128 v[148:151], v192 offset:768")
    e("    ds_read_b128 v[136:139], v193 offset:0")
    e("    ds_read_b128 v[140:143], v193 offset:128")
    e("    ds_read_b128 v[152:155], v193 offset:256")
    e("    ds_read_b128 v[156:159], v193 offset:384")
    for r in range(64, 128):
        e(f"    v_cvt_f32_i32_e32 v{r}, v{r}")
    e("    s_waitcnt lgkmcnt(0)")
    for r in range(8):
        for c in range(8):
            e(f"    v_mul_f32_e32 v192, v{128+r}, v{136+c}")
            e(f"    v_fmac_f32_e32 v{r*8+c}, v192, v{64+r*8+c}")
            e(f"    v_fmac_f32_e32 v{r*8+c}, v{144+r}, v{152+c}")
    e("    s_xor_b32 s30, s30, 1024")
    for p_lo, p_hi, inc in [(166,167,132),(168,169,136)]:
        e(f"    v_add_co_u32 v{p_lo}, s28, v{p_lo}, {inc}")
        e(f"    v_add_co_ci_u32_e64 v{p_hi}, s28, 0, v{p_hi}, s28")
    e("    s_add_i32 s15, s15, 1")
    e("    s_cmp_lt_i32 s15, s10")
    e("    s_cbranch_scc1 .L_kbx_loop")
    # Epilogue store
    e("    v_lshrrev_b32_e32 v192, 3, v176")
    e("    v_and_b32_e32     v193, 7, v176")
    e("    v_lshlrev_b32_e32 v192, 2, v192")
    e("    v_add_nc_u32_e32  v192, s2, v192")
    e("    v_lshlrev_b32_e32 v193, 2, v193")
    e("    v_add_nc_u32_e32  v193, s3, v193")
    for c in range(8):
        coff = c if c < 4 else (32 + (c - 4))
        e(f"    v_add_nc_u32_e32 v194, {coff}, v193")
        e("    v_cmp_lt_i32_e64 s24, v194, s12")
        e("    v_mad_u64_u32 v[160:161], s28, v194, s11, 0")
        e("    v_lshlrev_b64 v[160:161], 2, v[160:161]")
        e("    v_add_co_u32 v160, s28, v160, s8")
        e("    v_add_co_ci_u32_e64 v161, s28, s9, v161, s28")
        e("    v_lshlrev_b32_e32 v195, 2, v192")
        e("    v_add_co_u32 v160, s28, v160, v195")
        e("    v_add_co_ci_u32_e64 v161, s28, 0, v161, s28")
        for r in range(8):
            roff = r if r < 4 else (64 + (r - 4))
            e(f"    v_add_nc_u32_e32 v196, {roff}, v192")
            e("    v_cmp_lt_i32_e64 s25, v196, s11")
            e("    s_and_b32 s25, s25, s24")
            e("    s_and_saveexec_b32 s31, s25")
            e(f"    global_store_dword v[160:161], v{r*8+c}, off offset:{roff*4}")
            e("    s_mov_b32 exec_lo, s31")
    emit_metadata(e, sym, lds_total, n_vgpr, n_sgpr, FQ4_ARGS, 36)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")
    return out_path


def gen_w8_128t(out_path: Path, kblock: int) -> Path:
    """Planar symmetric INT8 GEMM (zero offset, 16-byte aligned global_load_dwordx4,
    ZERO read AND write LDS bank conflicts, supports arbitrary ldy!).
      w8_sdot4_q8_{kblock}_128x64_128t_f32(W_i8, W_d, X_i8, X_d, Y, K, N, T, ldy)
    """
    assert kblock in (128, 256)
    k_sh = 7 if kblock == 128 else 8
    n_sb = kblock // 32
    sym = f"w8_sdot4_q8_{kblock}_128x64_128t_f32"
    w_stride_b = 132 * 4   # 528 B (0 write & 0 read bank conflicts)
    x_stride_b = 68 * 4    # 272 B (0 write & 0 read bank conflicts)
    lds_w1 = 4224          # 8 * 528
    lds_x0, lds_x1 = 8448, 10624   # 2176 B each
    lds_dx0 = 12800        # 64*4*2 = 512 B total
    lds_dw0 = 13312        # 128*4*2 = 1024 B total
    lds_total = 14336      # 14.0 KiB!
    n_vgpr, n_sgpr = 200, 48

    # Kernargs:
    #   s[4:5] W_i8, s[6:7] W_d, s[8:9] X_i8, s[10:11] X_d, s[12:13] Y
    #   s14 n_kb (from K), s15 N, s16 T, s17 ldy
    #   s18 w_d_row_bytes (= n_kb*4), s19 kbx_idx
    #   s24 w_mask0, s25 w_mask1, s26 x_mask, s27 dw_mask, s28 carry, s29 wx_cur, s30 kb_cur (0/512)
    #   s31 save_exec, s32 wx_nxt, s33 dx_mask, s34 sb_idx, s35 do_pf, s40/s41 scratch
    #
    # VGPR map:
    #   v[0:63]    c_acc[8][8]
    #   v[64:127]  ci[8][8]
    #   v[128:159] a0/b0/a1/b1
    #   v[160:161] w_ptr0, v[162:163] w_ptr1, v[164:165] x_ptr
    #   v[166:167] dw_ptr, v[168:169] dx_ptr
    #   v170 lds_w_wr, v171 lds_x_wr, v172 lds_w_rd, v173 lds_x_rd, v174 lds_dw_rd, v175 lds_dx_rd, v176 tid_bak
    #   v[177:180] pw0[4] (16B aligned!), v[181:184] pw1[4], v[185:188] px[4]
    #   v189 p_dw, v190 p_dx
    #   v[191:199] tmp0..tmp8
    lines = []
    e = lines.append

    def prefetch_p(tag: str):
        for r in range(177, 189):
            e(f"    v_mov_b32_e32 v{r}, 0")
        e("    s_and_saveexec_b32 s31, s24")
        e(f"    s_cbranch_execz .L_pw0_{tag}")
        e("    global_load_dwordx4 v[177:180], v[160:161], off slc")
        e(f".L_pw0_{tag}:")
        e("    s_mov_b32 exec_lo, s31")
        e("    s_and_saveexec_b32 s31, s25")
        e(f"    s_cbranch_execz .L_pw1_{tag}")
        e("    global_load_dwordx4 v[181:184], v[162:163], off slc")
        e(f".L_pw1_{tag}:")
        e("    s_mov_b32 exec_lo, s31")
        e("    s_and_saveexec_b32 s31, s26")
        e(f"    s_cbranch_execz .L_px_{tag}")
        e("    global_load_dwordx4 v[185:188], v[164:165], off")
        e(f".L_px_{tag}:")
        e("    s_mov_b32 exec_lo, s31")

    def commit_p():
        for j in range(4):
            e(f"    ds_write_b32 v192, v{177+j} offset:{j * w_stride_b}")
            e(f"    ds_write_b32 v192, v{181+j} offset:{j * w_stride_b + 256}")
        for j in range(4):
            e(f"    ds_write_b32 v193, v{185+j} offset:{j * x_stride_b}")

    def commit_scales(tag: str, dw_off_expr: str, dx_off_expr: str):
        e("    s_and_saveexec_b32 s31, s27")
        e(f"    s_cbranch_execz .L_cdw_{tag}")
        e("    v_lshlrev_b32_e32 v194, 2, v176")
        e(f"    v_add_nc_u32_e32 v194, {lds_dw0}, v194")
        if dw_off_expr:
            e(f"    v_add_nc_u32_e32 v194, {dw_off_expr}, v194")
        e("    ds_write_b32 v194, v189")
        e(f".L_cdw_{tag}:")
        e("    s_mov_b32 exec_lo, s31")
        e("    s_and_saveexec_b32 s31, s33")
        e(f"    s_cbranch_execz .L_cdx_{tag}")
        e("    v_lshlrev_b32_e32 v194, 2, v176")
        e(f"    v_add_nc_u32_e32 v194, {lds_dx0}, v194")
        if dx_off_expr:
            e(f"    v_add_nc_u32_e32 v194, {dx_off_expr}, v194")
        e("    ds_write_b32 v194, v190")
        e(f".L_cdx_{tag}:")
        e("    s_mov_b32 exec_lo, s31")

    def issue_k(k_dw: int, a_base: int, b_base: int):
        e(f"    ds_read_b128 v[{a_base}:{a_base+3}], v192 offset:{k_dw * w_stride_b}")
        e(f"    ds_read_b128 v[{a_base+4}:{a_base+7}], v192 offset:{k_dw * w_stride_b + 256}")
        e(f"    ds_read_b128 v[{b_base}:{b_base+3}], v193 offset:{k_dw * x_stride_b}")
        e(f"    ds_read_b128 v[{b_base+4}:{b_base+7}], v193 offset:{k_dw * x_stride_b + 128}")

    def emit_dots(a_base: int, b_base: int):
        for r in range(8):
            for c in range(8):
                e(f"    v_dot4c_i32_i8 v{64 + r*8 + c}, v{a_base + r}, v{b_base + c}")

    e("// AUTO-GENERATED by tools/gen_sdot4_128x64_128t.py — do not edit manually.")
    e(f"// 128-thread (16x8, 8x8 tile) ZERO-conflict Planar W8_{kblock} x Q8_{kblock} -> FP32 (14 KiB LDS)")
    e(".text")
    e('.amdgcn_target "amdgcn-amd-amdhsa--gfx1030"')
    e(".p2align 8")
    e(f".globl {sym}")
    e(f".type {sym},@function")
    e(f"{sym}:")
    e("    s_load_dwordx4 s[4:7], s[0:1], 0x0")
    e("    s_load_dwordx4 s[8:11], s[0:1], 0x10")
    e("    s_load_dwordx4 s[12:15], s[0:1], 0x20")
    e("    s_load_dwordx2 s[16:17], s[0:1], 0x30")
    e("    v_mov_b32_e32  v176, v0")
    e("    s_waitcnt lgkmcnt(0)")
    # s14 holds K temporarily; save K in s42 for i8 row stride!
    e("    s_mov_b32      s42, s14")
    e(f"    s_ashr_i32     s14, s14, {k_sh}")
    e("    s_cmp_le_i32   s14, 0")
    e("    s_cbranch_scc1 .L_done")
    e("    s_cmp_le_i32   s15, 0")
    e("    s_cbranch_scc1 .L_done")
    e("    s_cmp_le_i32   s16, 0")
    e("    s_cbranch_scc1 .L_done")
    emit_swizzle(e, 128, 64, 7, 6, "s15", "s16")
    e("    s_lshl_b32     s18, s14, 2")        # n_kb * 4 bytes per row of scales
    # ld_idx = tid>>1 (0..63), ld_h = tid&1 (0..1)
    e("    v_lshrrev_b32_e32 v192, 1, v176")
    e("    v_and_b32_e32     v193, 1, v176")
    e("    v_add_nc_u32_e32  v194, s2, v192")
    e("    v_add_nc_u32_e32  v195, 64, v194")
    e("    v_cmp_lt_i32_e64  s24, v194, s15")
    e("    v_cmp_lt_i32_e64  s25, v195, s15")
    e("    v_add_nc_u32_e32  v196, s3, v192")
    e("    v_cmp_lt_i32_e64  s26, v196, s16")
    e("    v_add_nc_u32_e32  v197, s2, v176")
    e("    v_cmp_lt_i32_e64  s27, v197, s15")
    e("    v_cmp_lt_u32_e64  s33, v176, 64")
    e("    v_add_nc_u32_e32  v198, s3, v176")
    e("    v_cmp_lt_i32_e64  s31, v198, s16")
    e("    s_and_b32         s33, s33, s31")
    # Global pointers (16B aligned!)
    e("    v_lshlrev_b32_e32 v199, 4, v193")       # ld_h * 16
    e("    v_mad_u64_u32 v[160:161], s28, v194, s42, s[4:5]")
    e("    v_add_co_u32 v160, s28, v160, v199")
    e("    v_add_co_ci_u32_e64 v161, s28, 0, v161, s28")
    e("    v_mad_u64_u32 v[162:163], s28, v195, s42, s[4:5]")
    e("    v_add_co_u32 v162, s28, v162, v199")
    e("    v_add_co_ci_u32_e64 v163, s28, 0, v163, s28")
    e("    v_mad_u64_u32 v[164:165], s28, v196, s42, s[8:9]")
    e("    v_add_co_u32 v164, s28, v164, v199")
    e("    v_add_co_ci_u32_e64 v165, s28, 0, v165, s28")
    e("    v_mad_u64_u32 v[166:167], s28, v197, s18, s[6:7]")
    e("    v_mad_u64_u32 v[168:169], s28, v198, s18, s[10:11]")
    # Zero-conflict LDS write offsets
    e(f"    v_mul_lo_u32      v170, v193, {4 * w_stride_b}")
    e("    v_lshlrev_b32_e32 v199, 2, v192")
    e("    v_add_nc_u32_e32  v170, v199, v170")
    e(f"    v_mul_lo_u32      v171, v193, {4 * x_stride_b}")
    e("    v_add_nc_u32_e32  v171, v199, v171")
    e(f"    v_add_nc_u32_e32  v171, {lds_x0}, v171")
    # Zero-conflict LDS read offsets (16x8)
    e("    v_lshrrev_b32_e32 v192, 3, v176")
    e("    v_and_b32_e32     v193, 7, v176")
    e("    v_lshlrev_b32_e32 v172, 4, v192")
    e("    v_lshlrev_b32_e32 v173, 4, v193")
    e(f"    v_add_nc_u32_e32  v173, {lds_x0}, v173")
    e("    v_lshlrev_b32_e32 v174, 4, v192")
    e(f"    v_add_nc_u32_e32  v174, {lds_dw0}, v174")
    e("    v_lshlrev_b32_e32 v175, 4, v193")
    e(f"    v_add_nc_u32_e32  v175, {lds_dx0}, v175")
    for r in range(64):
        e(f"    v_mov_b32_e32 v{r}, 0")
    # Prologue
    e("    v_mov_b32_e32 v189, 0")
    e("    s_and_saveexec_b32 s31, s27")
    e("    s_cbranch_execz .L_skip_dw0")
    e("    global_load_dword v189, v[166:167], off slc")
    e(".L_skip_dw0:")
    e("    s_mov_b32 exec_lo, s31")
    e("    v_mov_b32_e32 v190, 0")
    e("    s_and_saveexec_b32 s31, s33")
    e("    s_cbranch_execz .L_skip_dx0")
    e("    global_load_dword v190, v[168:169], off")
    e(".L_skip_dx0:")
    e("    s_mov_b32 exec_lo, s31")
    prefetch_p("p0")
    e("    s_waitcnt vmcnt(0)")
    e("    v_mov_b32_e32 v192, v170")
    e("    v_mov_b32_e32 v193, v171")
    commit_p()
    commit_scales("p0", "", "")
    for p_lo, p_hi, inc in [(160,161,32),(162,163,32),(164,165,32),(166,167,4),(168,169,4)]:
        e(f"    v_add_co_u32 v{p_lo}, s28, v{p_lo}, {inc}")
        e(f"    v_add_co_ci_u32_e64 v{p_hi}, s28, 0, v{p_hi}, s28")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_barrier")
    e("    s_mov_b32 s19, 0")
    e("    s_mov_b32 s29, 0")
    e("    s_mov_b32 s43, 0")
    e("    s_mov_b32 s30, 0")
    e(".L_kbx_loop:")
    for r in range(64, 128):
        e(f"    v_mov_b32_e32 v{r}, 0")
    e("    s_mov_b32 s34, 0")
    e(".L_sb_loop:")
    e(f"    s_xor_b32 s32, s29, {lds_w1}")
    e(f"    s_xor_b32 s44, s43, {lds_x1 - lds_x0}")
    e("    s_mov_b32 s35, 0")
    e(f"    s_cmp_lt_u32 s34, {n_sb - 1}")
    e("    s_cbranch_scc1 .L_do_pf")
    e("    s_add_i32 s40, s19, 1")
    e("    s_cmp_lt_i32 s40, s14")
    e("    s_cbranch_scc0 .L_no_pf")
    e("    v_mov_b32_e32 v189, 0")
    e("    s_and_saveexec_b32 s31, s27")
    e("    s_cbranch_execz .L_skip_dwn")
    e("    global_load_dword v189, v[166:167], off slc")
    e(".L_skip_dwn:")
    e("    s_mov_b32 exec_lo, s31")
    e("    v_mov_b32_e32 v190, 0")
    e("    s_and_saveexec_b32 s31, s33")
    e("    s_cbranch_execz .L_skip_dxn")
    e("    global_load_dword v190, v[168:169], off")
    e(".L_skip_dxn:")
    e("    s_mov_b32 exec_lo, s31")
    e(".L_do_pf:")
    e("    s_mov_b32 s35, 1")
    prefetch_p("lp")
    e(".L_no_pf:")
    e("    v_add_nc_u32_e32 v192, s29, v172")
    e("    v_add_nc_u32_e32 v193, s43, v173")
    issue_k(0, 128, 136)
    for k_dw in range(7):
        cur_a, cur_b = (128, 136) if (k_dw % 2 == 0) else (144, 152)
        nxt_a, nxt_b = (144, 152) if (k_dw % 2 == 0) else (128, 136)
        issue_k(k_dw + 1, nxt_a, nxt_b)
        e("    s_waitcnt lgkmcnt(4)")
        emit_dots(cur_a, cur_b)
    e("    s_waitcnt lgkmcnt(0)")
    emit_dots(144, 152)
    e("    s_cmp_eq_u32 s35, 0")
    e("    s_cbranch_scc1 .L_skip_cm")
    e("    s_waitcnt vmcnt(0)")
    e("    v_add_nc_u32_e32 v192, s32, v170")
    e("    v_add_nc_u32_e32 v193, s44, v171")
    commit_p()
    e(f"    s_cmp_eq_u32 s34, {n_sb - 1}")
    e("    s_cbranch_scc0 .L_skip_cm")
    e("    s_xor_b32 s40, s30, 512")
    e("    s_lshr_b32 s41, s40, 1")
    commit_scales("lp", "s40", "s41")
    e(".L_skip_cm:")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_barrier")
    e("    s_mov_b32 s29, s32")
    e("    s_mov_b32 s43, s44")
    e("    s_cmp_eq_u32 s35, 0")
    e("    s_cbranch_scc1 .L_adv_done")
    for p_lo, p_hi, inc in [(160,161,32),(162,163,32),(164,165,32)]:
        e(f"    v_add_co_u32 v{p_lo}, s28, v{p_lo}, {inc}")
        e(f"    v_add_co_ci_u32_e64 v{p_hi}, s28, 0, v{p_hi}, s28")
    e(".L_adv_done:")
    e("    s_add_i32 s34, s34, 1")
    e(f"    s_cmp_lt_u32 s34, {n_sb}")
    e("    s_cbranch_scc1 .L_sb_loop")
    # Symmetric once-per-kbx rescale: ONLY 1 FMA per output!
    e("    s_lshr_b32 s41, s30, 1")
    e("    v_add_nc_u32_e32 v192, s30, v174")
    e("    v_add_nc_u32_e32 v193, s41, v175")
    e("    ds_read_b128 v[128:131], v192 offset:0")
    e("    ds_read_b128 v[132:135], v192 offset:256")
    e("    ds_read_b128 v[136:139], v193 offset:0")
    e("    ds_read_b128 v[140:143], v193 offset:128")
    for r in range(64, 128):
        e(f"    v_cvt_f32_i32_e32 v{r}, v{r}")
    e("    s_waitcnt lgkmcnt(0)")
    for r in range(8):
        for c in range(8):
            e(f"    v_mul_f32_e32 v{192+c}, v{128+r}, v{136+c}")
        for c in range(8):
            e(f"    v_fmac_f32_e32 v{r*8+c}, v{192+c}, v{64+r*8+c}")
    e("    s_xor_b32 s30, s30, 512")
    for p_lo, p_hi, inc in [(166,167,4),(168,169,4)]:
        e(f"    v_add_co_u32 v{p_lo}, s28, v{p_lo}, {inc}")
        e(f"    v_add_co_ci_u32_e64 v{p_hi}, s28, 0, v{p_hi}, s28")
    e("    s_add_i32 s19, s19, 1")
    e("    s_cmp_lt_i32 s19, s14")
    e("    s_cbranch_scc1 .L_kbx_loop")
    # Epilogue store with arbitrary ldy (s17)
    e("    v_lshrrev_b32_e32 v192, 3, v176")
    e("    v_and_b32_e32     v193, 7, v176")
    e("    v_lshlrev_b32_e32 v192, 2, v192")
    e("    v_add_nc_u32_e32  v192, s2, v192")
    e("    v_lshlrev_b32_e32 v193, 2, v193")
    e("    v_add_nc_u32_e32  v193, s3, v193")
    for c in range(8):
        coff = c if c < 4 else (32 + (c - 4))
        e(f"    v_add_nc_u32_e32 v194, {coff}, v193")
        e("    v_cmp_lt_i32_e64 s24, v194, s16")
        e("    v_mad_u64_u32 v[160:161], s28, v194, s17, 0")
        e("    v_lshlrev_b64 v[160:161], 2, v[160:161]")
        e("    v_add_co_u32 v160, s28, v160, s12")
        e("    v_add_co_ci_u32_e64 v161, s28, s13, v161, s28")
        e("    v_lshlrev_b32_e32 v195, 2, v192")
        e("    v_add_co_u32 v160, s28, v160, v195")
        e("    v_add_co_ci_u32_e64 v161, s28, 0, v161, s28")
        for r in range(8):
            roff = r if r < 4 else (64 + (r - 4))
            e(f"    v_add_nc_u32_e32 v196, {roff}, v192")
            e("    v_cmp_lt_i32_e64 s25, v196, s15")
            e("    s_and_b32 s25, s25, s24")
            e("    s_and_saveexec_b32 s31, s25")
            e(f"    global_store_dword v[160:161], v{r*8+c}, off offset:{roff*4}")
            e("    s_mov_b32 exec_lo, s31")
    emit_metadata(e, sym, lds_total, n_vgpr, n_sgpr, W8_ARGS, 56)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="models/glimmer15/src/asm")
    ap.add_argument("--emit-legacy-w8", action="store_true",
                    help="Also emit superseded unpadded w8_sdot4_q8_{128,256}_128x64_128t_gfx1030.s")
    args = ap.parse_args()
    d = Path(args.out_dir)
    out = [
        gen_fq4_128t(d / "fq4_sdot4_q8_256_128x64_128t_gfx1030.s", False),
        gen_fq4_sdot8_128t(d / "archive" / "fq4_sdot8_q4_256_128x64_128t_gfx1030.s"),
    ]
    if args.emit_legacy_w8:
        out.append(gen_w8_128t(d / "w8_sdot4_q8_128_128x64_128t_gfx1030.s", 128))
        out.append(gen_w8_128t(d / "w8_sdot4_q8_256_128x64_128t_gfx1030.s", 256))
    print("generated " + ", ".join(str(p) for p in out))


if __name__ == "__main__":
    main()

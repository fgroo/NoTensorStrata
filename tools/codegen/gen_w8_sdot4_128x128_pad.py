#!/usr/bin/env python3
"""Generate padded-stride 256-thread 128x128 strided-B gfx1030 Wave32 AMDGPU ISA
microkernels for planar symmetric INT8 dense prefill (Qwen4 + Qwen3.8 + shared Gemm::native()):

  w8_sdot4_q8_64_128x128_pad_f32(W_i8, W_d, X_i8, X_d, Y, K, N, T, ldy, ldk)
  w8_sdot4_q8_128_128x128_pad_f32(W_i8, W_d, X_i8, X_d, Y, K, N, T, ldy, ldk)
  w8_sdot4_q8_256_128x128_pad_f32(W_i8, W_d, X_i8, X_d, Y, K, N, T, ldy, ldk)

Combines ALL proven wins from q8b128 (46.0T kernel / 71.2% of 64.6T peak):
  - 256 threads (8 Wave32 warps), BM=128, BN=128, K_STEP=32 (128 ops/byte)
  - 4x global_load_dwordx2 (8B aligned, 0 nibble unpack)
  - Zero-conflict LDS writes (stride_b = 132*4 = 528B: 2*132 % 32 == 8 -> all 32 banks hit once!)
  - Strided-B LDS reads (col_lo = tx*4, col_hi = tx*4+64 -> 2-way theoretical min)
  - Symmetric once-per-kblock rescale (ONLY 1 FMA per output!)
  - Padded row stride ldk (e.g. K + 64) eliminates ALL power-of-2 L2/HBM channel aliasing!
  - 18.5 KiB LDS, 200 VGPR, 48 SGPR, 0 spills, WGM=4 swizzle.
"""
import argparse
from pathlib import Path


def emit_swizzle(e):
    e("    s_add_i32      s20, s15, 127")
    e("    s_lshr_b32     s20, s20, 7")
    e("    s_add_i32      s21, s16, 127")
    e("    s_lshr_b32     s21, s21, 7")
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
    e("    s_lshl_b32     s2, s2, 7")
    e("    s_lshl_b32     s3, s3, 7")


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
        (16, 8, "global_buffer", "read_only"),
        (24, 8, "global_buffer", "read_only"),
        (32, 8, "global_buffer", "write_only"),
        (40, 4, "by_value", None),
        (44, 4, "by_value", None),
        (48, 4, "by_value", None),
        (52, 4, "by_value", None),
        (56, 4, "by_value", None),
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
    e("    .kernarg_segment_size: 60")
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


def gen_w8_128x128_pad(out_path: Path, kblock: int) -> Path:
    assert kblock in (32, 64, 128, 256)
    k_sh = {32: 5, 64: 6, 128: 7, 256: 8}[kblock]
    n_sb = kblock // 32
    sym = f"w8_sdot4_q8_{kblock}_128x128_pad_f32"
    stride_b = 132 * 4     # 528 B (8 k-dwords x 132 rows = 4224 B/buf; 2*132 % 32 = 8 -> 0 write conflict!)
    lds_w1 = 4224
    lds_x0, lds_x1 = 8448, 12672
    lds_dx0 = 16896        # 128*4*2 = 1024 B (toggle 512)
    lds_dw0 = 17920        # 128*4*2 = 1024 B (toggle 512)
    lds_total = 18944      # 18.5 KiB
    n_vgpr, n_sgpr = 200, 48

    # Kernargs (60 B):
    #   s[4:5] W_i8, s[6:7] W_d, s[8:9] X_i8, s[10:11] X_d, s[12:13] Y
    #   s14 K -> n_kb (after saving nothing needed; ldk is in s18!)
    #   s15 N, s16 T, s17 ldy, s18 ldk (bytes per row of W_i8 & X_i8)
    #   s19 d_stride_b (= n_kb * 4), s20 w_mask0, s21 w_mask1, s22 x_mask0, s23 x_mask1
    #   s24 dw_mask, s25 dx_mask, s26 save_exec, s27 kbx_idx, s28 carry
    #   s29 wx_cur (0 / 4224), s30 kb_cur (0 / 512), s31 sb_idx, s32 wx_nxt, s33 do_pf, s34 tmp
    #
    # VGPR map:
    #   v[0:63]    c_acc[8][8]
    #   v[64:127]  ci[8][8]
    #   v[128:135] a0[8], v[136:143] b0[8], v[144:151] a1[8], v[152:159] b1[8]
    #   v[160:161] w_ptr0, v[162:163] w_ptr1, v[164:165] x_ptr0, v[166:167] x_ptr1
    #   v[168:169] dw_ptr, v[170:171] dx_ptr
    #   v172 lds_w_wr, v173 lds_x_wr, v174 lds_w_rd, v175 lds_x_rd, v176 lds_dw_rd, v177 lds_dx_rd, v178 tid_bak
    #   v[179:180] pw0[2], v[181:182] pw1[2], v[183:184] px0[2], v[185:186] px1[2]
    #   v187 p_dw, v188 p_dx
    #   v[189:199] tmp0..tmp10
    lines = []
    e = lines.append

    def prefetch_p(tag: str):
        for r in range(179, 187):
            e(f"    v_mov_b32_e32 v{r}, 0")
        for idx, (m, p_lo, dst, slc) in enumerate([
            (20, 160, 179, " slc"),
            (21, 162, 181, " slc"),
            (22, 164, 183, ""),
            (23, 166, 185, ""),
        ]):
            e(f"    s_and_saveexec_b32 s26, s{m}")
            e(f"    s_cbranch_execz .L_pf{idx}_{tag}")
            e(f"    global_load_dwordx2 v[{dst}:{dst+1}], v[{p_lo}:{p_lo+1}], off{slc}")
            e(f".L_pf{idx}_{tag}:")
            e("    s_mov_b32 exec_lo, s26")

    def commit_p():
        # ld_j = 0..3 -> writes k_dw = ld_j*2 and ld_j*2 + 1 (0 bank conflicts!)
        e("    ds_write_b32 v189, v179 offset:0")
        e(f"    ds_write_b32 v189, v180 offset:{stride_b}")
        e("    ds_write_b32 v189, v181 offset:256")
        e(f"    ds_write_b32 v189, v182 offset:{stride_b + 256}")
        e("    ds_write_b32 v190, v183 offset:0")
        e(f"    ds_write_b32 v190, v184 offset:{stride_b}")
        e("    ds_write_b32 v190, v185 offset:256")
        e(f"    ds_write_b32 v190, v186 offset:{stride_b + 256}")

    def commit_scales(tag: str, off_expr: str):
        e("    s_and_saveexec_b32 s26, s24")
        e(f"    s_cbranch_execz .L_cdw_{tag}")
        e("    v_lshlrev_b32_e32 v191, 2, v178")
        e(f"    v_add_nc_u32_e32 v191, {lds_dw0}, v191")
        if off_expr:
            e(f"    v_add_nc_u32_e32 v191, {off_expr}, v191")
        e("    ds_write_b32 v191, v187")
        e(f".L_cdw_{tag}:")
        e("    s_mov_b32 exec_lo, s26")
        e("    s_and_saveexec_b32 s26, s25")
        e(f"    s_cbranch_execz .L_cdx_{tag}")
        e("    v_lshlrev_b32_e32 v191, 2, v178")
        e(f"    v_add_nc_u32_e32 v191, {lds_dx0}, v191")
        if off_expr:
            e(f"    v_add_nc_u32_e32 v191, {off_expr}, v191")
        e("    ds_write_b32 v191, v188")
        e(f".L_cdx_{tag}:")
        e("    s_mov_b32 exec_lo, s26")

    def issue_k(k_dw: int, a_base: int, b_base: int):
        off = k_dw * stride_b
        e(f"    ds_read_b128 v[{a_base}:{a_base+3}], v189 offset:{off}")
        e(f"    ds_read_b128 v[{a_base+4}:{a_base+7}], v189 offset:{off + 16}")
        # Strided B tile: col_lo = tx*4..+3, col_hi = tx*4+64..+67 -> 2-way min (same as 46.0T q8b128!)
        e(f"    ds_read_b128 v[{b_base}:{b_base+3}], v190 offset:{off}")
        e(f"    ds_read_b128 v[{b_base+4}:{b_base+7}], v190 offset:{off + 256}")

    def emit_dots(a_base: int, b_base: int):
        for r in range(8):
            for c in range(8):
                e(f"    v_dot4c_i32_i8 v{64 + r*8 + c}, v{a_base + r}, v{b_base + c}")

    e("// AUTO-GENERATED by tools/gen_w8_sdot4_128x128_pad.py — do not edit manually.")
    e(f"// Padded-stride Planar W8_{kblock} x Q8_{kblock} -> FP32 128x128x32 (strided-B, 0 write conflict, 18.5 KiB LDS)")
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
    e("    s_load_dword   s18, s[0:1], 0x38")
    e("    v_mov_b32_e32  v178, v0")
    e("    s_waitcnt lgkmcnt(0)")
    e(f"    s_ashr_i32     s14, s14, {k_sh}")
    e("    s_cmp_le_i32   s14, 0")
    e("    s_cbranch_scc1 .L_done")
    e("    s_cmp_le_i32   s15, 0")
    e("    s_cbranch_scc1 .L_done")
    e("    s_cmp_le_i32   s16, 0")
    e("    s_cbranch_scc1 .L_done")
    emit_swizzle(e)
    e("    s_lshl_b32     s19, s14, 2")        # n_kb * 4 bytes per row of scales
    # ld_idx = tid>>2 (0..63), ld_j = tid&3 (0..3)
    e("    v_lshrrev_b32_e32 v189, 2, v178")
    e("    v_and_b32_e32     v190, 3, v178")
    e("    v_add_nc_u32_e32  v191, s2, v189")      # w_row0
    e("    v_add_nc_u32_e32  v192, 64, v191")      # w_row1
    e("    v_cmp_lt_i32_e64  s20, v191, s15")
    e("    v_cmp_lt_i32_e64  s21, v192, s15")
    e("    v_add_nc_u32_e32  v193, s3, v189")      # x_col0
    e("    v_add_nc_u32_e32  v194, 64, v193")      # x_col1
    e("    v_cmp_lt_i32_e64  s22, v193, s16")
    e("    v_cmp_lt_i32_e64  s23, v194, s16")
    e("    v_cmp_lt_u32_e64  s24, v178, 128")
    e("    v_add_nc_u32_e32  v195, s2, v178")      # dw_row
    e("    v_cmp_lt_i32_e64  s26, v195, s15")
    e("    s_and_b32         s24, s24, s26")
    e("    v_cmp_lt_u32_e64  s25, v178, 128")
    e("    v_add_nc_u32_e32  v196, s3, v178")      # dx_col
    e("    v_cmp_lt_i32_e64  s26, v196, s16")
    e("    s_and_b32         s25, s25, s26")
    # Global pointers (row stride = s18 = ldk, 8-byte aligned!)
    e("    v_lshlrev_b32_e32 v197, 3, v190")       # ld_j * 8 bytes
    e("    v_mad_u64_u32 v[160:161], s28, v191, s18, s[4:5]")
    e("    v_add_co_u32 v160, s28, v160, v197")
    e("    v_add_co_ci_u32_e64 v161, s28, 0, v161, s28")
    e("    v_mad_u64_u32 v[162:163], s28, v192, s18, s[4:5]")
    e("    v_add_co_u32 v162, s28, v162, v197")
    e("    v_add_co_ci_u32_e64 v163, s28, 0, v163, s28")
    e("    v_mad_u64_u32 v[164:165], s28, v193, s18, s[8:9]")
    e("    v_add_co_u32 v164, s28, v164, v197")
    e("    v_add_co_ci_u32_e64 v165, s28, 0, v165, s28")
    e("    v_mad_u64_u32 v[166:167], s28, v194, s18, s[8:9]")
    e("    v_add_co_u32 v166, s28, v166, v197")
    e("    v_add_co_ci_u32_e64 v167, s28, 0, v167, s28")
    e("    v_mad_u64_u32 v[168:169], s28, v195, s19, s[6:7]")
    e("    v_mad_u64_u32 v[170:171], s28, v196, s19, s[10:11]")
    # Zero-conflict LDS write offsets: ld_j * (2 * stride_b) + ld_idx * 4
    e(f"    v_mul_lo_u32      v172, v190, {2 * stride_b}")
    e("    v_lshlrev_b32_e32 v198, 2, v189")
    e("    v_add_nc_u32_e32  v172, v198, v172")
    e(f"    v_add_nc_u32_e32  v173, {lds_x0}, v172")
    # Strided-B LDS read offsets (matching 46.0T q8b128!)
    e("    v_lshrrev_b32_e32 v189, 4, v178")       # ty (0..15)
    e("    v_and_b32_e32     v190, 15, v178")      # tx (0..15)
    e("    v_lshlrev_b32_e32 v174, 5, v189")       # ty * 32
    e("    v_lshlrev_b32_e32 v175, 4, v190")       # tx * 16 (strided col_lo / col_hi = +256B)
    e(f"    v_add_nc_u32_e32  v175, {lds_x0}, v175")
    e("    v_lshlrev_b32_e32 v176, 5, v189")
    e(f"    v_add_nc_u32_e32  v176, {lds_dw0}, v176")
    e("    v_lshlrev_b32_e32 v177, 4, v190")       # tx * 16 (strided dx_lo / dx_hi = +256B)
    e(f"    v_add_nc_u32_e32  v177, {lds_dx0}, v177")
    for r in range(64):
        e(f"    v_mov_b32_e32 v{r}, 0")
    # Prologue
    e("    v_mov_b32_e32 v187, 0")
    e("    s_and_saveexec_b32 s26, s24")
    e("    s_cbranch_execz .L_skip_dw0")
    e("    global_load_dword v187, v[168:169], off slc")
    e(".L_skip_dw0:")
    e("    s_mov_b32 exec_lo, s26")
    e("    v_mov_b32_e32 v188, 0")
    e("    s_and_saveexec_b32 s26, s25")
    e("    s_cbranch_execz .L_skip_dx0")
    e("    global_load_dword v188, v[170:171], off")
    e(".L_skip_dx0:")
    e("    s_mov_b32 exec_lo, s26")
    prefetch_p("p0")
    e("    s_waitcnt vmcnt(0)")
    e("    v_mov_b32_e32 v189, v172")
    e("    v_mov_b32_e32 v190, v173")
    commit_p()
    commit_scales("p0", "")
    for p_lo, p_hi, inc in [(160,161,32),(162,163,32),(164,165,32),(166,167,32),(168,169,4),(170,171,4)]:
        e(f"    v_add_co_u32 v{p_lo}, s28, v{p_lo}, {inc}")
        e(f"    v_add_co_ci_u32_e64 v{p_hi}, s28, 0, v{p_hi}, s28")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_barrier")
    e("    s_mov_b32 s27, 0")
    e("    s_mov_b32 s29, 0")     # wx_cur (0 or 4224; same for BOTH W and X!)
    e("    s_mov_b32 s30, 0")     # kb_cur (0 or 512; same for BOTH dw and dx!)
    # Outer loop: kbx
    e(".L_kbx_loop:")
    for r in range(64, 128):
        e(f"    v_mov_b32_e32 v{r}, 0")
    e("    s_mov_b32 s31, 0")
    e(".L_sb_loop:")
    e(f"    s_xor_b32 s32, s29, {lds_w1}")
    e("    s_mov_b32 s33, 0")
    e(f"    s_cmp_lt_u32 s31, {n_sb - 1}")
    e("    s_cbranch_scc1 .L_do_pf")
    e("    s_add_i32 s34, s27, 1")
    e("    s_cmp_lt_i32 s34, s14")
    e("    s_cbranch_scc0 .L_no_pf")
    e("    v_mov_b32_e32 v187, 0")
    e("    s_and_saveexec_b32 s26, s24")
    e("    s_cbranch_execz .L_skip_dwn")
    e("    global_load_dword v187, v[168:169], off slc")
    e(".L_skip_dwn:")
    e("    s_mov_b32 exec_lo, s26")
    e("    v_mov_b32_e32 v188, 0")
    e("    s_and_saveexec_b32 s26, s25")
    e("    s_cbranch_execz .L_skip_dxn")
    e("    global_load_dword v188, v[170:171], off")
    e(".L_skip_dxn:")
    e("    s_mov_b32 exec_lo, s26")
    e(".L_do_pf:")
    e("    s_mov_b32 s33, 1")
    prefetch_p("lp")
    e(".L_no_pf:")
    e("    v_add_nc_u32_e32 v189, s29, v174")
    e("    v_add_nc_u32_e32 v190, s29, v175")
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
    e("    v_add_nc_u32_e32 v189, s32, v172")
    e("    v_add_nc_u32_e32 v190, s32, v173")
    commit_p()
    e(f"    s_cmp_eq_u32 s31, {n_sb - 1}")
    e("    s_cbranch_scc0 .L_skip_cm")
    e("    s_xor_b32 s34, s30, 512")
    commit_scales("lp", "s34")
    e(".L_skip_cm:")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_barrier")
    e("    s_mov_b32 s29, s32")
    e("    s_cmp_eq_u32 s33, 0")
    e("    s_cbranch_scc1 .L_adv_done")
    for p_lo, p_hi, inc in [(160,161,32),(162,163,32),(164,165,32),(166,167,32)]:
        e(f"    v_add_co_u32 v{p_lo}, s28, v{p_lo}, {inc}")
        e(f"    v_add_co_ci_u32_e64 v{p_hi}, s28, 0, v{p_hi}, s28")
    e(".L_adv_done:")
    e("    s_add_i32 s31, s31, 1")
    e(f"    s_cmp_lt_u32 s31, {n_sb}")
    e("    s_cbranch_scc1 .L_sb_loop")
    # Symmetric once-per-kbx rescale: ONLY 1 FMA per output!
    e("    v_add_nc_u32_e32 v189, s30, v176")
    e("    v_add_nc_u32_e32 v190, s30, v177")
    e("    ds_read_b128 v[128:131], v189 offset:0")
    e("    ds_read_b128 v[132:135], v189 offset:16")
    e("    ds_read_b128 v[136:139], v190 offset:0")
    e("    ds_read_b128 v[140:143], v190 offset:256")
    for r in range(64, 128):
        e(f"    v_cvt_f32_i32_e32 v{r}, v{r}")
    e("    s_waitcnt lgkmcnt(0)")
    for r in range(8):
        for c in range(8):
            e(f"    v_mul_f32_e32 v{189+c}, v{128+r}, v{136+c}")
        for c in range(8):
            e(f"    v_fmac_f32_e32 v{r*8+c}, v{189+c}, v{64+r*8+c}")
    e("    s_xor_b32 s30, s30, 512")
    for p_lo, p_hi, inc in [(168,169,4),(170,171,4)]:
        e(f"    v_add_co_u32 v{p_lo}, s28, v{p_lo}, {inc}")
        e(f"    v_add_co_ci_u32_e64 v{p_hi}, s28, 0, v{p_hi}, s28")
    e("    s_add_i32 s27, s27, 1")
    e("    s_cmp_lt_i32 s27, s14")
    e("    s_cbranch_scc1 .L_kbx_loop")
    # Epilogue store with strided cols & arbitrary ldy (s17)
    e("    v_lshrrev_b32_e32 v189, 4, v178")
    e("    v_and_b32_e32     v190, 15, v178")
    e("    v_lshlrev_b32_e32 v189, 3, v189")       # ty * 8
    e("    v_add_nc_u32_e32  v189, s2, v189")
    e("    v_lshlrev_b32_e32 v190, 2, v190")       # tx * 4 (strided cols)
    e("    v_add_nc_u32_e32  v190, s3, v190")
    for c in range(8):
        coff = c if c < 4 else (64 + (c - 4))
        e(f"    v_add_nc_u32_e32 v191, {coff}, v190")
        e("    v_cmp_lt_i32_e64 s20, v191, s16")
        e("    v_mad_u64_u32 v[160:161], s28, v191, s17, 0")
        e("    v_lshlrev_b64 v[160:161], 2, v[160:161]")
        e("    v_add_co_u32 v160, s28, v160, s12")
        e("    v_add_co_ci_u32_e64 v161, s28, s13, v161, s28")
        e("    v_lshlrev_b32_e32 v192, 2, v189")
        e("    v_add_co_u32 v160, s28, v160, v192")
        e("    v_add_co_ci_u32_e64 v161, s28, 0, v161, s28")
        for r in range(8):
            e(f"    v_add_nc_u32_e32 v193, {r}, v189")
            e("    v_cmp_lt_i32_e64 s21, v193, s15")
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
    ap.add_argument("--out-dir", default="quant/kernels/arch/gfx1030/asm")
    ap.add_argument("--kblocks", default="64,128,256", help="comma-separated kblock sizes (32,64,128,256)")
    args = ap.parse_args()
    d = Path(args.out_dir)
    kbs = [int(x.strip()) for x in args.kblocks.split(",") if x.strip()]
    out = [gen_w8_128x128_pad(d / f"w8_sdot4_q8_{kb}_128x128_pad_gfx1030.s", kb) for kb in kbs]
    print("generated " + ", ".join(str(p) for p in out))


if __name__ == "__main__":
    main()

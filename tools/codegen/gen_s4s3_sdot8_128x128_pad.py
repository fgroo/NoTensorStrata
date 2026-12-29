#!/usr/bin/env python3
"""Generate padded-stride 256-thread 128x128 strided-B gfx1030 Wave32 W4A4 sdot8 ISA microkernels
for NemoChonk S4_K (exact 4-bit weights w4 = q - 8, offset 0.5*W_d) and S3_K (exact 3-bit weights
w4 = 2q - 7 in [-7, +7], zero offset):

  s4s3_sdot8_q4_64_128x128_pad_f32(W_q4, W_d, X_q4, X_d, X_s, Y, K, N, T, ldy, ldk_b)
  s4s3_sdot8_q4_256_128x128_pad_f32(W_q4, W_d, X_q4, X_d, X_s, Y, K, N, T, ldy, ldk_b)

Exact arithmetic:
  - S4_K: W_d = 2 * eff_w, w4 = q - 8 in [-8, +7], X_d = d_x, X_s = d_x * sum(x4)
          => Y += W_d * (X_d * ci + 0.5 * X_s)  (caller passes X_s = d_x * sum(x4) for S4_K)
  - S3_K: W_d = eff_w, w4 = 2q - 7 in [-7, +7], X_s = 0  (zero-bias symmetric!)
          => Y += W_d * (X_d * ci)
  - Padded byte row stride ldk_b (e.g. K/2 + 32 when (K/2) % 256 == 0) eliminates L2/HBM aliasing!
  - K_STEP = 64 elements (32 bytes = 8 dwords) per loop iteration -> v_dot8_i32_i4 (129.2 TOPS peak!).
  - 200 VGPR, 48 SGPR, 19.0 KiB LDS, 0 spills, 0 scratch, WGM=4 swizzle.
"""
import argparse
from pathlib import Path

from gen_w8_sdot4_128x128_pad import emit_swizzle


def emit_metadata_s8(e, sym: str, lds_total: int, n_vgpr: int, n_sgpr: int):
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
    # 68 bytes: 6 pointers (48 B) + 5 int32 (20 B)
    args = [
        (0, 8, "global_buffer", "read_only"),   # W_q4
        (8, 8, "global_buffer", "read_only"),   # W_d
        (16, 8, "global_buffer", "read_only"),  # X_q4
        (24, 8, "global_buffer", "read_only"),  # X_d
        (32, 8, "global_buffer", "read_only"),  # X_s (0.5 * sum_x * d_x, or 0 for S3_K)
        (40, 8, "global_buffer", "write_only"), # Y_f32
        (48, 4, "by_value", None),              # K
        (52, 4, "by_value", None),              # N
        (56, 4, "by_value", None),              # T
        (60, 4, "by_value", None),              # ldy
        (64, 4, "by_value", None),              # ldk_b
    ]
    for off, sz, kind, acc in args:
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
    e("    .kernarg_segment_size: 68")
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


def gen_sdot8_128x128_pad(out_path: Path, kblock: int) -> Path:
    assert kblock in (64, 256)
    k_sh = {64: 6, 256: 8}[kblock]
    n_sb = kblock // 64
    sym = f"s4s3_sdot8_q4_{kblock}_128x128_pad_f32"

    stride_b = 132 * 4     # 528 B/k_dw (8 k_dw x 132 rows = 4224 B/buf; 2*132 % 32 == 8 -> 0 write conflict)
    lds_w1 = 4224
    lds_x0, lds_x1 = 8448, 12672
    lds_dx0 = 16896        # 128*4*2 = 1024 B (toggle 512)
    lds_xs0 = 17920        # 128*4*2 = 1024 B (toggle 512)
    lds_dw0 = 18944        # 128*4*2 = 1024 B (toggle 512)
    lds_total = 19968      # 19.5 KiB
    n_vgpr, n_sgpr = 204, 52

    # SGPR map (after loading 68 B kernarg):
    #   s[4:5]   W_q4     s[6:7]   W_d      s[8:9]   X_q4    s[10:11] X_d
    #   s[12:13] X_s      s[14:15] Y_f32    s16 K->n_kb      s17 N      s18 T
    #   s19 ldy           s20 ldk_b         s21 d_stride_b
    #   s22 w_mask0       s23 w_mask1       s24 x_mask0      s25 x_mask1
    #   s26 dw_mask       s27 dx_mask       s28 save_exec    s29 kbx_idx
    #   s30 carry         s31 wx_cur        s32 kb_cur       s33 sb_idx
    #   s34 wx_nxt        s35 do_pf         s36..41 swz/tmp  s[42:43] Y_base_tmp
    #
    # Note: emit_swizzle clobbers s2/s3 (reads s15/s16 -> we swap into s15/s16 before calling, or emit inline!)
    # Let's emit swizzle cleanly using s17 (N) and s18 (T).
    lines = []
    e = lines.append

    def emit_swz():
        e("    s_add_i32      s36, s17, 127")
        e("    s_lshr_b32     s36, s36, 7")
        e("    s_add_i32      s37, s18, 127")
        e("    s_lshr_b32     s37, s37, 7")
        e("    s_mul_i32      s38, s3, s36")
        e("    s_add_i32      s38, s38, s2")
        e("    s_lshl_b32     s39, s36, 2")
        e("    s_mov_b32      s40, 0")
        e(".L_swz_grp:")
        e("    s_cmp_lt_u32   s38, s39")
        e("    s_cbranch_scc1 .L_swz_found")
        e("    s_sub_u32      s38, s38, s39")
        e("    s_add_u32      s40, s40, 4")
        e("    s_branch       .L_swz_grp")
        e(".L_swz_found:")
        e("    s_sub_u32      s41, s37, s40")
        e("    s_min_u32      s41, s41, 4")
        e("    s_cmp_eq_u32   s41, 4")
        e("    s_cbranch_scc1 .L_swz_w4")
        e("    s_cmp_eq_u32   s41, 2")
        e("    s_cbranch_scc1 .L_swz_w2")
        e("    s_cmp_eq_u32   s41, 1")
        e("    s_cbranch_scc1 .L_swz_w1")
        e("    s_mul_hi_u32   s42, s38, 0xAAAAAAAB")
        e("    s_lshr_b32     s2, s42, 1")
        e("    s_mul_i32      s42, s2, 3")
        e("    s_sub_u32      s3, s38, s42")
        e("    s_branch       .L_swz_done")
        e(".L_swz_w4:")
        e("    s_lshr_b32     s2, s38, 2")
        e("    s_and_b32      s3, s38, 3")
        e("    s_branch       .L_swz_done")
        e(".L_swz_w2:")
        e("    s_lshr_b32     s2, s38, 1")
        e("    s_and_b32      s3, s38, 1")
        e("    s_branch       .L_swz_done")
        e(".L_swz_w1:")
        e("    s_mov_b32      s2, s38")
        e("    s_mov_b32      s3, 0")
        e(".L_swz_done:")
        e("    s_add_u32      s3, s3, s40")
        e("    s_lshl_b32     s2, s2, 7")
        e("    s_lshl_b32     s3, s3, 7")

    # VGPR map:
    #   v[0:63]    c_acc[8][8]
    #   v[64:127]  ci[8][8]
    #   v[128:135] a0[8], v[136:143] b0[8], v[144:151] a1[8], v[152:159] b1[8]
    #   v[160:161] w_ptr0, v[162:163] w_ptr1, v[164:165] x_ptr0, v[166:167] x_ptr1
    #   v[168:169] dw_ptr, v[170:171] dx_ptr, v[172:173] xs_ptr
    #   v174 lds_w_wr, v175 lds_x_wr, v176 lds_w_rd, v177 lds_x_rd
    #   v178 lds_dw_rd, v179 lds_dx_rd, v180 lds_xs_rd, v181 tid_bak
    #   v[182:183] pw0, v[184:185] pw1, v[186:187] px0, v[188:189] px1
    #   v190 p_dw, v191 p_dx, v192 p_xs
    #   v[193:203] tmp
    def prefetch_p(tag: str):
        for r in range(182, 190):
            e(f"    v_mov_b32_e32 v{r}, 0")
        for idx, (m, p_lo, dst, slc) in enumerate([
            (22, 160, 182, " slc"),
            (23, 162, 184, " slc"),
            (24, 164, 186, ""),
            (25, 166, 188, ""),
        ]):
            e(f"    s_and_saveexec_b32 s28, s{m}")
            e(f"    s_cbranch_execz .L_pf{idx}_{tag}")
            e(f"    global_load_dwordx2 v[{dst}:{dst+1}], v[{p_lo}:{p_lo+1}], off{slc}")
            e(f".L_pf{idx}_{tag}:")
            e("    s_mov_b32 exec_lo, s28")

    def commit_p():
        e("    ds_write_b32 v193, v182 offset:0")
        e(f"    ds_write_b32 v193, v183 offset:{stride_b}")
        e("    ds_write_b32 v193, v184 offset:256")
        e(f"    ds_write_b32 v193, v185 offset:{stride_b + 256}")
        e("    ds_write_b32 v194, v186 offset:0")
        e(f"    ds_write_b32 v194, v187 offset:{stride_b}")
        e("    ds_write_b32 v194, v188 offset:256")
        e(f"    ds_write_b32 v194, v189 offset:{stride_b + 256}")

    def commit_scales(tag: str, off_expr: str):
        e("    s_and_saveexec_b32 s28, s26")
        e(f"    s_cbranch_execz .L_cdw_{tag}")
        e("    v_lshlrev_b32_e32 v195, 2, v181")
        e(f"    v_add_nc_u32_e32 v195, {lds_dw0}, v195")
        if off_expr:
            e(f"    v_add_nc_u32_e32 v195, {off_expr}, v195")
        e("    ds_write_b32 v195, v190")
        e(f".L_cdw_{tag}:")
        e("    s_mov_b32 exec_lo, s28")
        e("    s_and_saveexec_b32 s28, s27")
        e(f"    s_cbranch_execz .L_cdx_{tag}")
        e("    v_lshlrev_b32_e32 v195, 2, v181")
        e(f"    v_add_nc_u32_e32 v195, {lds_dx0}, v195")
        if off_expr:
            e(f"    v_add_nc_u32_e32 v195, {off_expr}, v195")
        e("    ds_write_b32 v195, v191")
        e(f"    ds_write_b32 v195, v192 offset:{lds_xs0 - lds_dx0}")
        e(f".L_cdx_{tag}:")
        e("    s_mov_b32 exec_lo, s28")

    def issue_k(k_dw: int, a_base: int, b_base: int):
        off = k_dw * stride_b
        e(f"    ds_read_b128 v[{a_base}:{a_base+3}], v193 offset:{off}")
        e(f"    ds_read_b128 v[{a_base+4}:{a_base+7}], v193 offset:{off + 16}")
        e(f"    ds_read_b128 v[{b_base}:{b_base+3}], v194 offset:{off}")
        e(f"    ds_read_b128 v[{b_base+4}:{b_base+7}], v194 offset:{off + 256}")

    def emit_dots(a_base: int, b_base: int):
        for r in range(8):
            for c in range(8):
                ci = 64 + r * 8 + c
                e(f"    v_dot8_i32_i4 v{ci}, v{a_base + r}, v{b_base + c}, v{ci}")

    e("// AUTO-GENERATED by tools/gen_s4s3_sdot8_128x128_pad.py — do not edit manually.")
    e(f"// Padded-stride W4A4 Q4_{kblock} x Q4_{kblock} -> FP32 128x128x64 (v_dot8_i32_i4 129.2T peak, 19.5 KiB LDS)")
    e(".text")
    e('.amdgcn_target "amdgcn-amd-amdhsa--gfx1030"')
    e(".p2align 8")
    e(f".globl {sym}")
    e(f".type {sym},@function")
    e(f"{sym}:")
    e("    s_load_dwordx4 s[4:7], s[0:1], 0x0")
    e("    s_load_dwordx4 s[8:11], s[0:1], 0x10")
    e("    s_load_dwordx4 s[12:15], s[0:1], 0x20")
    e("    s_load_dwordx4 s[16:19], s[0:1], 0x30")
    e("    s_load_dword   s20, s[0:1], 0x40")
    e("    v_mov_b32_e32  v181, v0")
    e("    s_waitcnt lgkmcnt(0)")
    e(f"    s_ashr_i32     s16, s16, {k_sh}")
    e("    s_cmp_le_i32   s16, 0")
    e("    s_cbranch_scc1 .L_done")
    e("    s_cmp_le_i32   s17, 0")
    e("    s_cbranch_scc1 .L_done")
    e("    s_cmp_le_i32   s18, 0")
    e("    s_cbranch_scc1 .L_done")
    emit_swz()
    e("    s_lshl_b32     s21, s16, 2")
    e("    v_lshrrev_b32_e32 v193, 2, v181")
    e("    v_and_b32_e32     v194, 3, v181")
    e("    v_add_nc_u32_e32  v195, s2, v193")
    e("    v_add_nc_u32_e32  v196, 64, v195")
    e("    v_cmp_lt_i32_e64  s22, v195, s17")
    e("    v_cmp_lt_i32_e64  s23, v196, s17")
    e("    v_add_nc_u32_e32  v197, s3, v193")
    e("    v_add_nc_u32_e32  v198, 64, v197")
    e("    v_cmp_lt_i32_e64  s24, v197, s18")
    e("    v_cmp_lt_i32_e64  s25, v198, s18")
    e("    v_cmp_lt_u32_e64  s26, v181, 128")
    e("    v_add_nc_u32_e32  v199, s2, v181")
    e("    v_cmp_lt_i32_e64  s28, v199, s17")
    e("    s_and_b32         s26, s26, s28")
    e("    v_cmp_lt_u32_e64  s27, v181, 128")
    e("    v_add_nc_u32_e32  v200, s3, v181")
    e("    v_cmp_lt_i32_e64  s28, v200, s18")
    e("    s_and_b32         s27, s27, s28")
    # Global pointers (row stride = s20 = ldk_b bytes!)
    e("    v_lshlrev_b32_e32 v201, 3, v194")
    e("    v_mad_u64_u32 v[160:161], s30, v195, s20, s[4:5]")
    e("    v_add_co_u32 v160, s30, v160, v201")
    e("    v_add_co_ci_u32_e64 v161, s30, 0, v161, s30")
    e("    v_mad_u64_u32 v[162:163], s30, v196, s20, s[4:5]")
    e("    v_add_co_u32 v162, s30, v162, v201")
    e("    v_add_co_ci_u32_e64 v163, s30, 0, v163, s30")
    e("    v_mad_u64_u32 v[164:165], s30, v197, s20, s[8:9]")
    e("    v_add_co_u32 v164, s30, v164, v201")
    e("    v_add_co_ci_u32_e64 v165, s30, 0, v165, s30")
    e("    v_mad_u64_u32 v[166:167], s30, v198, s20, s[8:9]")
    e("    v_add_co_u32 v166, s30, v166, v201")
    e("    v_add_co_ci_u32_e64 v167, s30, 0, v167, s30")
    e("    v_mad_u64_u32 v[168:169], s30, v199, s21, s[6:7]")
    e("    v_mad_u64_u32 v[170:171], s30, v200, s21, s[10:11]")
    e("    v_mad_u64_u32 v[172:173], s30, v200, s21, s[12:13]")
    # LDS write/read offsets (zero write conflict, strided-B read)
    e(f"    v_mul_lo_u32      v174, v194, {2 * stride_b}")
    e("    v_lshlrev_b32_e32 v202, 2, v193")
    e("    v_add_nc_u32_e32  v174, v202, v174")
    e(f"    v_add_nc_u32_e32  v175, {lds_x0}, v174")
    e("    v_lshrrev_b32_e32 v193, 4, v181")
    e("    v_and_b32_e32     v194, 15, v181")
    e("    v_lshlrev_b32_e32 v176, 5, v193")
    e("    v_lshlrev_b32_e32 v177, 4, v194")
    e(f"    v_add_nc_u32_e32  v177, {lds_x0}, v177")
    e("    v_lshlrev_b32_e32 v178, 5, v193")
    e(f"    v_add_nc_u32_e32  v178, {lds_dw0}, v178")
    e("    v_lshlrev_b32_e32 v179, 4, v194")
    e(f"    v_add_nc_u32_e32  v179, {lds_dx0}, v179")
    e("    v_lshlrev_b32_e32 v180, 4, v194")
    e(f"    v_add_nc_u32_e32  v180, {lds_xs0}, v180")
    for r in range(64):
        e(f"    v_mov_b32_e32 v{r}, 0")
    # Prologue
    e("    v_mov_b32_e32 v190, 0")
    e("    s_and_saveexec_b32 s28, s26")
    e("    s_cbranch_execz .L_skip_dw0")
    e("    global_load_dword v190, v[168:169], off slc")
    e(".L_skip_dw0:")
    e("    s_mov_b32 exec_lo, s28")
    e("    v_mov_b32_e32 v191, 0")
    e("    v_mov_b32_e32 v192, 0")
    e("    s_and_saveexec_b32 s28, s27")
    e("    s_cbranch_execz .L_skip_dx0")
    e("    global_load_dword v191, v[170:171], off")
    e("    global_load_dword v192, v[172:173], off")
    e(".L_skip_dx0:")
    e("    s_mov_b32 exec_lo, s28")
    prefetch_p("p0")
    e("    s_waitcnt vmcnt(0)")
    e("    v_mov_b32_e32 v193, v174")
    e("    v_mov_b32_e32 v194, v175")
    commit_p()
    commit_scales("p0", "")
    for p_lo, p_hi, inc in [(160,161,32),(162,163,32),(164,165,32),(166,167,32),(168,169,4),(170,171,4),(172,173,4)]:
        e(f"    v_add_co_u32 v{p_lo}, s30, v{p_lo}, {inc}")
        e(f"    v_add_co_ci_u32_e64 v{p_hi}, s30, 0, v{p_hi}, s30")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_barrier")
    e("    s_mov_b32 s29, 0")
    e("    s_mov_b32 s31, 0")
    e("    s_mov_b32 s32, 0")
    # Outer loop: kbx
    e(".L_kbx_loop:")
    for r in range(64, 128):
        e(f"    v_mov_b32_e32 v{r}, 0")
    e("    s_mov_b32 s33, 0")
    e(".L_sb_loop:")
    e(f"    s_xor_b32 s34, s31, {lds_w1}")
    e("    s_mov_b32 s35, 0")
    e(f"    s_cmp_lt_u32 s33, {n_sb - 1}")
    e("    s_cbranch_scc1 .L_do_pf")
    e("    s_add_i32 s36, s29, 1")
    e("    s_cmp_lt_i32 s36, s16")
    e("    s_cbranch_scc0 .L_no_pf")
    e("    v_mov_b32_e32 v190, 0")
    e("    s_and_saveexec_b32 s28, s26")
    e("    s_cbranch_execz .L_skip_dwn")
    e("    global_load_dword v190, v[168:169], off slc")
    e(".L_skip_dwn:")
    e("    s_mov_b32 exec_lo, s28")
    e("    v_mov_b32_e32 v191, 0")
    e("    v_mov_b32_e32 v192, 0")
    e("    s_and_saveexec_b32 s28, s27")
    e("    s_cbranch_execz .L_skip_dxn")
    e("    global_load_dword v191, v[170:171], off")
    e("    global_load_dword v192, v[172:173], off")
    e(".L_skip_dxn:")
    e("    s_mov_b32 exec_lo, s28")
    e(".L_do_pf:")
    e("    s_mov_b32 s35, 1")
    prefetch_p("lp")
    e(".L_no_pf:")
    e("    v_add_nc_u32_e32 v193, s31, v176")
    e("    v_add_nc_u32_e32 v194, s31, v177")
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
    e("    v_add_nc_u32_e32 v193, s34, v174")
    e("    v_add_nc_u32_e32 v194, s34, v175")
    commit_p()
    e(f"    s_cmp_eq_u32 s33, {n_sb - 1}")
    e("    s_cbranch_scc0 .L_skip_cm")
    e("    s_xor_b32 s36, s32, 512")
    commit_scales("lp", "s36")
    e(".L_skip_cm:")
    e("    s_waitcnt lgkmcnt(0)")
    e("    s_barrier")
    e("    s_mov_b32 s31, s34")
    e("    s_cmp_eq_u32 s35, 0")
    e("    s_cbranch_scc1 .L_adv_done")
    for p_lo, p_hi, inc in [(160,161,32),(162,163,32),(164,165,32),(166,167,32)]:
        e(f"    v_add_co_u32 v{p_lo}, s30, v{p_lo}, {inc}")
        e(f"    v_add_co_ci_u32_e64 v{p_hi}, s30, 0, v{p_hi}, s30")
    e(".L_adv_done:")
    e("    s_add_i32 s33, s33, 1")
    e(f"    s_cmp_lt_u32 s33, {n_sb}")
    e("    s_cbranch_scc1 .L_sb_loop")
    # Rescale: c_acc[r][c] += W_d[r] * (X_d[c] * ci[r][c] + X_s[c])
    # (For S4_K: W_d = 2*eff_w, X_s = 0.5 * d_x * sum_x4 -> exact! For S3_K: W_d = eff_w, X_s = 0!)
    e("    v_add_nc_u32_e32 v193, s32, v178")
    e("    v_add_nc_u32_e32 v194, s32, v179")
    e("    v_add_nc_u32_e32 v195, s32, v180")
    e("    ds_read_b128 v[128:131], v193 offset:0")
    e("    ds_read_b128 v[132:135], v193 offset:16")
    e("    ds_read_b128 v[136:139], v194 offset:0")
    e("    ds_read_b128 v[140:143], v194 offset:256")
    e("    ds_read_b128 v[144:147], v195 offset:0")
    e("    ds_read_b128 v[148:151], v195 offset:256")
    for r in range(64, 128):
        e(f"    v_cvt_f32_i32_e32 v{r}, v{r}")
    e("    s_waitcnt lgkmcnt(0)")
    for r in range(8):
        for c in range(8):
            e(f"    v_fma_f32 v{64+r*8+c}, v{64+r*8+c}, v{136+c}, v{144+c}")
        for c in range(8):
            e(f"    v_fmac_f32_e32 v{r*8+c}, v{128+r}, v{64+r*8+c}")
    e("    s_xor_b32 s32, s32, 512")
    for p_lo, p_hi, inc in [(168,169,4),(170,171,4),(172,173,4)]:
        e(f"    v_add_co_u32 v{p_lo}, s30, v{p_lo}, {inc}")
        e(f"    v_add_co_ci_u32_e64 v{p_hi}, s30, 0, v{p_hi}, s30")
    e("    s_add_i32 s29, s29, 1")
    e("    s_cmp_lt_i32 s29, s16")
    e("    s_cbranch_scc1 .L_kbx_loop")
    # Epilogue store
    e("    v_lshrrev_b32_e32 v193, 4, v181")
    e("    v_and_b32_e32     v194, 15, v181")
    e("    v_lshlrev_b32_e32 v193, 3, v193")
    e("    v_add_nc_u32_e32  v193, s2, v193")
    e("    v_lshlrev_b32_e32 v194, 2, v194")
    e("    v_add_nc_u32_e32  v194, s3, v194")
    for c in range(8):
        coff = c if c < 4 else (64 + (c - 4))
        e(f"    v_add_nc_u32_e32 v195, {coff}, v194")
        e("    v_cmp_lt_i32_e64 s22, v195, s18")
        e("    v_mad_u64_u32 v[160:161], s30, v195, s19, 0")
        e("    v_lshlrev_b64 v[160:161], 2, v[160:161]")
        e("    v_add_co_u32 v160, s30, v160, s14")
        e("    v_add_co_ci_u32_e64 v161, s30, s15, v161, s30")
        e("    v_lshlrev_b32_e32 v196, 2, v193")
        e("    v_add_co_u32 v160, s30, v160, v196")
        e("    v_add_co_ci_u32_e64 v161, s30, 0, v161, s30")
        for r in range(8):
            e(f"    v_add_nc_u32_e32 v197, {r}, v193")
            e("    v_cmp_lt_i32_e64 s23, v197, s17")
            e("    s_and_b32 s23, s23, s22")
            e("    s_and_saveexec_b32 s28, s23")
            e(f"    global_store_dword v[160:161], v{r*8+c}, off offset:{r*4}")
            e("    s_mov_b32 exec_lo, s28")
    emit_metadata_s8(e, sym, lds_total, n_vgpr, n_sgpr)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="models/nemochonk/runtime/asm")
    ap.add_argument("--kblocks", default="64,256")
    args = ap.parse_args()
    d = Path(args.out_dir)
    kbs = [int(x.strip()) for x in args.kblocks.split(",") if x.strip()]
    out = [gen_sdot8_128x128_pad(d / f"s4s3_sdot8_q4_{kb}_128x128_pad_gfx1030.s", kb) for kb in kbs]
    print("generated " + ", ".join(str(p) for p in out))


if __name__ == "__main__":
    main()


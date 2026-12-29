// engine/src/glimmer15/asm/fq4_sdot4_micro_gfx1030.s
// Zero-error Wave32 AMDGPU ISA microkernel for RDNA2 (gfx1030, RX 6800):
//   fq4_sdot4_micro_64x64_f32(const uint8_t* W, const Fq4Q8_1* X, float* Y,
//                             int n_in, int n_out, int T)
//
// Exact FQ4_256 x Q8_1 -> FP32 math (0.0000 weight error vs native FQ4_256;
// zero dequant_f16 DRAM traffic, zero dequant_i8 buffer, zero INT32 HBM traffic).
//
// 4 ISA upgrades over compiler-generated k_fq4_sdot4_gemm_f32 (fq4_sdot4_dis.asm):
//   1. Double-buffered LDS (14,336 B = 14.0 KiB, 256-B aligned regions) for
//      s_w[2], s_x[2], s_dx[2], s_s1[2], s_dw[2], s_doff[2].
//   2. Software-pipelined global_load_dword for sb+1 (and d|off for kbx+1)
//      issued BEFORE the 128-instruction v_dot4c_i32_i8 burst.
//   3. Clean 2-stage ds_read_b128 scheduling (lgkmcnt(2)/lgkmcnt(0) instead of
//      the compiler's lgkmcnt(7/6/5/4/3/2/1/0) serial waterfall).
//   4. Hoisted d and d*off outside the sb=0..7 loop: cuts per-subblock FP32
//      epilogue from 64 ops (16 cvt + 16 mul + 32 fmac) to 36 ops
//      (16 cvt + 16 fmac + 4 add), multiplying by d/doff once per 256 weights.
//
// Status: 0-GPU ASSEMBLED & ELF/ISA AUDITED ONLY — NOT YET SILICON-VERIFIED.
// Assemble + link (hermetic TheRock LLVM toolchain — no /opt/rocm):
//   $THEROCK_BIN/llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1030 -mattr=-wavefrontsize64 \
//     -filetype=obj fq4_sdot4_micro_gfx1030.s -o fq4_sdot4_micro_gfx1030.o
//   $THEROCK_BIN/ld.lld -shared fq4_sdot4_micro_gfx1030.o -o fq4_sdot4_micro_gfx1030.hsaco

.text
.amdgcn_target "amdgcn-amd-amdhsa--gfx1030"
.p2align 8
.globl fq4_sdot4_micro_64x64_f32
.type fq4_sdot4_micro_64x64_f32,@function

// LDS byte offsets (total 14,336 B, every region 256-B aligned, row stride 48 B = 16-B aligned):
.set LDS_W0,    0       // 64 * 48 = 3072 B
.set LDS_W1,    3072    // 3072 B
.set LDS_X0,    6144    // 3072 B
.set LDS_X1,    9216    // 3072 B
.set LDS_DX0,   12288   // 64 * 4  = 256 B
.set LDS_DX1,   12544   // 256 B
.set LDS_S1_0,  12800   // 256 B  (== LDS_DX0 + 512)
.set LDS_S1_1,  13056   // 256 B  (== LDS_DX1 + 512)
.set LDS_DW0,   13312   // 256 B
.set LDS_DW1,   13568   // 256 B
.set LDS_DOFF0, 13824   // 256 B  (== LDS_DW0 + 512)
.set LDS_DOFF1, 14080   // 256 B  (== LDS_DW1 + 512)
.set LDS_TOTAL, 14336

// Helper macro: issue 4x A (s_w) + 4x B (s_x) ds_read_b128 for kk=0 or kk=16,
// wait lgkmcnt(2), run c=0..1 dots (32 sdot4), wait lgkmcnt(0), run c=2..3 dots (32 sdot4).
// a[0..3]=v[52..67], b[0..1]=v[68..75], b[2..3]=v[76..83], ci[r][c]=v[36 + r*4 + c]
.macro SDOT4_KK_STEP k, o0, o1, o2, o3, o4, o5, o6, o7
    ds_read_b128 v[52:55], v100 offset:\o0
    ds_read_b128 v[56:59], v100 offset:\o1
    ds_read_b128 v[60:63], v100 offset:\o2
    ds_read_b128 v[64:67], v100 offset:\o3
    ds_read_b128 v[68:71], v101 offset:\o4
    ds_read_b128 v[72:75], v101 offset:\o5
    ds_read_b128 v[76:79], v101 offset:\o6
    ds_read_b128 v[80:83], v101 offset:\o7
    s_waitcnt lgkmcnt(2)
    // c = 0, 1 (a[0..3] and b[0..1] ready)
    v_dot4c_i32_i8 v36, v52, v68
    v_dot4c_i32_i8 v37, v52, v72
    v_dot4c_i32_i8 v40, v56, v68
    v_dot4c_i32_i8 v41, v56, v72
    v_dot4c_i32_i8 v44, v60, v68
    v_dot4c_i32_i8 v45, v60, v72
    v_dot4c_i32_i8 v48, v64, v68
    v_dot4c_i32_i8 v49, v64, v72
    v_dot4c_i32_i8 v36, v53, v69
    v_dot4c_i32_i8 v37, v53, v73
    v_dot4c_i32_i8 v40, v57, v69
    v_dot4c_i32_i8 v41, v57, v73
    v_dot4c_i32_i8 v44, v61, v69
    v_dot4c_i32_i8 v45, v61, v73
    v_dot4c_i32_i8 v48, v65, v69
    v_dot4c_i32_i8 v49, v65, v73
    v_dot4c_i32_i8 v36, v54, v70
    v_dot4c_i32_i8 v37, v54, v74
    v_dot4c_i32_i8 v40, v58, v70
    v_dot4c_i32_i8 v41, v58, v74
    v_dot4c_i32_i8 v44, v62, v70
    v_dot4c_i32_i8 v45, v62, v74
    v_dot4c_i32_i8 v48, v66, v70
    v_dot4c_i32_i8 v49, v66, v74
    v_dot4c_i32_i8 v36, v55, v71
    v_dot4c_i32_i8 v37, v55, v75
    v_dot4c_i32_i8 v40, v59, v71
    v_dot4c_i32_i8 v41, v59, v75
    v_dot4c_i32_i8 v44, v63, v71
    v_dot4c_i32_i8 v45, v63, v75
    v_dot4c_i32_i8 v48, v67, v71
    v_dot4c_i32_i8 v49, v67, v75
    s_waitcnt lgkmcnt(0)
    // c = 2, 3 (b[2..3] ready)
    v_dot4c_i32_i8 v38, v52, v76
    v_dot4c_i32_i8 v39, v52, v80
    v_dot4c_i32_i8 v42, v56, v76
    v_dot4c_i32_i8 v43, v56, v80
    v_dot4c_i32_i8 v46, v60, v76
    v_dot4c_i32_i8 v47, v60, v80
    v_dot4c_i32_i8 v50, v64, v76
    v_dot4c_i32_i8 v51, v64, v80
    v_dot4c_i32_i8 v38, v53, v77
    v_dot4c_i32_i8 v39, v53, v81
    v_dot4c_i32_i8 v42, v57, v77
    v_dot4c_i32_i8 v43, v57, v81
    v_dot4c_i32_i8 v46, v61, v77
    v_dot4c_i32_i8 v47, v61, v81
    v_dot4c_i32_i8 v50, v65, v77
    v_dot4c_i32_i8 v51, v65, v81
    v_dot4c_i32_i8 v38, v54, v78
    v_dot4c_i32_i8 v39, v54, v82
    v_dot4c_i32_i8 v42, v58, v78
    v_dot4c_i32_i8 v43, v58, v82
    v_dot4c_i32_i8 v46, v62, v78
    v_dot4c_i32_i8 v47, v62, v82
    v_dot4c_i32_i8 v50, v66, v78
    v_dot4c_i32_i8 v51, v66, v82
    v_dot4c_i32_i8 v38, v55, v79
    v_dot4c_i32_i8 v39, v55, v83
    v_dot4c_i32_i8 v42, v59, v79
    v_dot4c_i32_i8 v43, v59, v83
    v_dot4c_i32_i8 v46, v63, v79
    v_dot4c_i32_i8 v47, v63, v83
    v_dot4c_i32_i8 v50, v67, v79
    v_dot4c_i32_i8 v51, v67, v83
.endm

// Helper macro: issue prefetched global loads for one sb sub-block into v96..v99
// (p_q=v96, p_x0=v97, p_x1=v98, p_dx=v99). Zeroes them first for OOB lanes.
.macro PREFETCH_SB_TILE
    v_mov_b32_e32 v96, 0
    v_mov_b32_e32 v97, 0
    v_mov_b32_e32 v98, 0
    v_mov_b32_e32 v99, 0
    s_and_saveexec_b32 s24, s20
    s_cbranch_execz 1f
    global_load_dword v96, v[84:85], off slc
1:
    s_mov_b32 exec_lo, s24
    s_and_saveexec_b32 s24, s21
    s_cbranch_execz 2f
    s_clause 0x1
    global_load_dword v97, v[86:87], off offset:4
    global_load_dword v98, v[86:87], off offset:20
2:
    s_mov_b32 exec_lo, s24
    s_and_saveexec_b32 s24, s22
    s_cbranch_execz 3f
    global_load_dword v99, v[86:87], off offset:0
3:
    s_mov_b32 exec_lo, s24
.endm

// Helper macro: unpack v96..v99 and write to LDS buffer (w_off=v104, x_off=v105, dx_off=v103).
.macro COMMIT_SB_TILE_TO_LDS
    // Unpack FQ4_256 split-half uint4 -> lo & hi bytes (zero v_perm_b32!)
    v_and_b32_e32 v100, 0x0f0f0f0f, v96
    v_lshrrev_b32_e32 v101, 4, v96
    v_and_b32_e32 v101, 0x0f0f0f0f, v101
    ds_write2_b32 v104, v100, v101 offset1:4
    // Write Q8_1 qs[ld_j] and qs[ld_j+4]
    ds_write2_b32 v105, v97, v98 offset1:4
    // Compute s1_part = dp4a(0x01010101, x0, dp4a(0x01010101, x1, 0)) via Wave32 DPP butterfly
    v_mov_b32_e32 v100, 0
    v_dot4c_i32_i8 v100, 0x01010101, v97
    v_dot4c_i32_i8 v100, 0x01010101, v98
    v_add_nc_u32_dpp v100, v100, v100 row_xmask:2 row_mask:0xf bank_mask:0xf bound_ctrl:1
    v_mov_b32_dpp v101, v100 row_xmask:1 row_mask:0xf bank_mask:0xf
    s_and_saveexec_b32 s24, s22
    s_cbranch_execz 4f
    v_cvt_f32_f16_e32 v99, v99
    v_add_nc_u32_e32 v100, v100, v101
    v_cvt_f32_i32_e32 v100, v100
    v_mul_f32_e32 v100, v99, v100
    ds_write_b32 v103, v99
    ds_write_b32 v103, v100 offset:512
4:
    s_mov_b32 exec_lo, s24
.endm

// Helper macro: unpack packed fp16 (d | off<<16) in v106 and write s_dw / s_doff at v102.
.macro COMMIT_DM_TO_LDS
    s_and_saveexec_b32 s24, s23
    s_cbranch_execz 5f
    v_and_b32_e32 v100, 0x0000ffff, v106
    v_lshrrev_b32_e32 v101, 16, v106
    v_cvt_f32_f16_e32 v100, v100
    v_cvt_f32_f16_e32 v101, v101
    v_mul_f32_e32 v101, v100, v101
    ds_write_b32 v102, v100
    ds_write_b32 v102, v101 offset:512
5:
    s_mov_b32 exec_lo, s24
.endm

fq4_sdot4_micro_64x64_f32:
    // Load kernargs: W(s[4:5]), X(s[6:7]), Y(s[8:9]), n_in(s10), n_out(s11), T(s12)
    s_load_dwordx4 s[4:7], s[0:1], 0x0
    s_load_dwordx4 s[8:11], s[0:1], 0x10
    s_load_dword   s12, s[0:1], 0x20
    v_mov_b32_e32  v107, v0              // save tid (0..255)
    s_lshl_b32     s2, s2, 6             // row0 = blockIdx.x * 64
    s_lshl_b32     s3, s3, 6             // col0 = blockIdx.y * 64
    s_waitcnt lgkmcnt(0)

    s_ashr_i32     s10, s10, 8           // s10 = n_kb = n_in >> 8
    s_cmp_le_i32   s10, 0
    s_cbranch_scc1 .L_done               // early exit if n_kb <= 0

    s_mul_i32      s13, s10, 132         // s13 = w_rb = n_kb * 132
    s_lshl_b32     s14, s10, 3           // n_q8 = n_kb * 8
    s_mul_i32      s14, s14, 36          // s14 = x_rb = n_q8 * 36

    // Compute per-thread indices & Wave32 predicate masks
    v_lshrrev_b32_e32 v100, 2, v107      // ld_idx = tid >> 2 (0..63)
    v_and_b32_e32     v101, 3, v107      // ld_j   = tid & 3  (0..3)

    v_add_nc_u32_e32  v102, s2, v100     // w_row_g = row0 + ld_idx
    v_cmp_lt_i32_e64  s20, v102, s11     // s20 = w_ok

    v_add_nc_u32_e32  v103, s3, v100     // x_tok_g = col0 + ld_idx
    v_cmp_lt_i32_e64  s21, v103, s12     // s21 = x_ok
    v_cmp_eq_u32_e64  s22, v101, 0       // ld_j == 0
    s_and_b32         s22, s22, s21      // s22 = x_ok && (ld_j == 0)

    v_cmp_lt_u32_e64  s23, v107, 64      // tid < 64
    v_add_nc_u32_e32  v104, s2, v107     // row0 + tid
    v_cmp_lt_i32_e64  s24, v104, s11     // row0 + tid < n_out
    s_and_b32         s23, s23, s24      // s23 = (tid < 64) && (row0 + tid < n_out)

    // Persistent 64-bit global pointers:
    // w_ptr (v[84:85]) = W + uint64(w_row_g) * w_rb + 4 + ld_j * 4
    v_mad_u64_u32 v[84:85], s25, v102, s13, s[4:5]
    v_lshlrev_b32_e32 v105, 2, v101      // ld_j * 4
    v_add_nc_u32_e32  v105, 4, v105      // 4 + ld_j * 4
    v_add_co_u32 v84, s25, v84, v105
    v_add_co_ci_u32_e64 v85, s25, 0, v85, s25

    // x_ptr (v[86:87]) = X + uint64(x_tok_g) * x_rb + ld_j * 4
    v_mad_u64_u32 v[86:87], s25, v103, s14, s[6:7]
    v_lshlrev_b32_e32 v105, 2, v101      // ld_j * 4
    v_add_co_u32 v86, s25, v86, v105
    v_add_co_ci_u32_e64 v87, s25, 0, v87, s25

    // dm_ptr (v[94:95]) = W + uint64(row0 + tid) * w_rb
    v_mad_u64_u32 v[94:95], s25, v104, s13, s[4:5]

    // Persistent LDS base offsets (buf0)
    // lds_w_wr (v88) = ld_idx * 48 + ld_j * 4
    v_mul_lo_u32      v88, v100, 48
    v_add_nc_u32_e32  v88, v105, v88
    // lds_dx_wr (v91) = LDS_DX0 + ld_idx * 4
    v_lshlrev_b32_e32 v91, 2, v100
    v_add_nc_u32_e32  v91, LDS_DX0, v91

    // ty = tid >> 4, tx = tid & 15
    v_lshrrev_b32_e32 v100, 4, v107      // ty (0..15)
    v_and_b32_e32     v101, 15, v107     // tx (0..15)
    v_mul_lo_u32      v89, v100, 192     // lds_w_rd = ty * 4 * 48
    v_mul_lo_u32      v90, v101, 192
    v_add_nc_u32_e32  v90, LDS_X0, v90   // lds_x_rd = LDS_X0 + tx * 4 * 48
    v_lshlrev_b32_e32 v92, 4, v101
    v_add_nc_u32_e32  v92, LDS_DX0, v92  // lds_dx_rd = LDS_DX0 + tx * 16
    v_lshlrev_b32_e32 v93, 4, v100
    v_add_nc_u32_e32  v93, LDS_DW0, v93  // lds_dw_rd = LDS_DW0 + ty * 16

    // Zero c_acc[0..15] (v[0..15])
    .irp r, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        v_mov_b32_e32 v\r, 0
    .endr

    // ---- Prologue: load kbx=0, sb=0 and dm[kbx=0] into LDS buf 0 ----
    v_mov_b32_e32 v106, 0
    s_and_saveexec_b32 s24, s23
    s_cbranch_execz .L_skip_dm0
    global_load_dword v106, v[94:95], off slc
.L_skip_dm0:
    s_mov_b32 exec_lo, s24
    PREFETCH_SB_TILE
    s_waitcnt vmcnt(0)

    v_mov_b32_e32    v104, v88           // LDS_W0 write
    v_add_nc_u32_e32 v105, LDS_X0, v88   // LDS_X0 write
    v_mov_b32_e32    v103, v91           // LDS_DX0 write
    v_lshlrev_b32_e32 v102, 2, v107
    v_add_nc_u32_e32 v102, LDS_DW0, v102 // LDS_DW0 write
    COMMIT_SB_TILE_TO_LDS
    COMMIT_DM_TO_LDS

    // Advance w_ptr/x_ptr/dm_ptr past (kbx=0, sb=0) -> (kbx=0, sb=1) and dm[kbx=1]
    v_add_co_u32 v84, s25, v84, 16
    v_add_co_ci_u32_e64 v85, s25, 0, v85, s25
    v_add_co_u32 v86, s25, v86, 36
    v_add_co_ci_u32_e64 v87, s25, 0, v87, s25
    v_add_co_u32 v94, s25, v94, 132
    v_add_co_ci_u32_e64 v95, s25, 0, v95, s25

    s_waitcnt lgkmcnt(0)
    s_barrier

    s_mov_b32 s15, 0                     // kbx = 0
    s_mov_b32 s29, 0                     // w_cur = 0 (or 3072)
    s_mov_b32 s30, 0                     // sc_cur = 0 (or 256)
    s_mov_b32 s26, 0                     // kb_cur = 0 (or 256)

.L_kbx_loop:
    // Zero per-kbx accumulators: acc_dq[0..15] (v16..v31) and acc_s1[0..3] (v32..v35)
    .irp r, 16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35
        v_mov_b32_e32 v\r, 0
    .endr
    s_mov_b32 s16, 0                     // sb = 0

.L_sb_loop:
    s_xor_b32 s31, s29, 3072             // w_nxt
    s_xor_b32 s32, s30, 256              // sc_nxt

    // Check if there is a next tile to prefetch: (sb < 7) || (kbx + 1 < n_kb)
    s_mov_b32 s27, 0                     // s27 = has_next
    s_cmp_lt_u32 s16, 7
    s_cbranch_scc1 .L_do_prefetch_sb
    // sb == 7: only prefetch if kbx + 1 < n_kb; skip next block's 4-byte d|off header
    s_add_i32 s28, s15, 1
    s_cmp_lt_i32 s28, s10
    s_cbranch_scc0 .L_no_prefetch
    // Advance w_ptr past kbx+1's 4-byte (d|off) header and prefetch next dm
    v_add_co_u32 v84, s25, v84, 4
    v_add_co_ci_u32_e64 v85, s25, 0, v85, s25
    v_mov_b32_e32 v106, 0
    s_and_saveexec_b32 s24, s23
    s_cbranch_execz .L_skip_dm_nxt
    global_load_dword v106, v[94:95], off slc
.L_skip_dm_nxt:
    s_mov_b32 exec_lo, s24
.L_do_prefetch_sb:
    s_mov_b32 s27, 1
    PREFETCH_SB_TILE
.L_no_prefetch:

    // Zero ci[0..15] (v36..v51)
    .irp r, 36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51
        v_mov_b32_e32 v\r, 0
    .endr

    // Compute read addresses for current LDS buffer
    v_add_nc_u32_e32 v100, s29, v89      // s_w[cur] read addr
    v_add_nc_u32_e32 v101, s29, v90      // s_x[cur] read addr

    // 128 v_dot4c_i32_i8 completely overlapped with in-flight global loads for sb+1!
    SDOT4_KK_STEP 0, 0, 48, 96, 144, 0, 48, 96, 144
    SDOT4_KK_STEP 4, 16, 64, 112, 160, 16, 64, 112, 160

    // Load dx[0..3] (v52..v55) and s1[0..3] (v56..v59) for cur buffer
    v_add_nc_u32_e32 v100, s30, v92
    ds_read_b128 v[52:55], v100
    ds_read_b128 v[56:59], v100 offset:512
    s_waitcnt lgkmcnt(0)

    // Accumulate acc_dq[r][c] += dx[c] * float(ci[r][c])  (16 cvt + 16 fmac; NO d/off here!)
    v_cvt_f32_i32_e32 v36, v36
    v_cvt_f32_i32_e32 v37, v37
    v_cvt_f32_i32_e32 v38, v38
    v_cvt_f32_i32_e32 v39, v39
    v_cvt_f32_i32_e32 v40, v40
    v_cvt_f32_i32_e32 v41, v41
    v_cvt_f32_i32_e32 v42, v42
    v_cvt_f32_i32_e32 v43, v43
    v_cvt_f32_i32_e32 v44, v44
    v_cvt_f32_i32_e32 v45, v45
    v_cvt_f32_i32_e32 v46, v46
    v_cvt_f32_i32_e32 v47, v47
    v_cvt_f32_i32_e32 v48, v48
    v_cvt_f32_i32_e32 v49, v49
    v_cvt_f32_i32_e32 v50, v50
    v_cvt_f32_i32_e32 v51, v51
    v_fmac_f32_e32 v16, v52, v36
    v_fmac_f32_e32 v17, v53, v37
    v_fmac_f32_e32 v18, v54, v38
    v_fmac_f32_e32 v19, v55, v39
    v_fmac_f32_e32 v20, v52, v40
    v_fmac_f32_e32 v21, v53, v41
    v_fmac_f32_e32 v22, v54, v42
    v_fmac_f32_e32 v23, v55, v43
    v_fmac_f32_e32 v24, v52, v44
    v_fmac_f32_e32 v25, v53, v45
    v_fmac_f32_e32 v26, v54, v46
    v_fmac_f32_e32 v27, v55, v47
    v_fmac_f32_e32 v28, v52, v48
    v_fmac_f32_e32 v29, v53, v49
    v_fmac_f32_e32 v30, v54, v50
    v_fmac_f32_e32 v31, v55, v51
    // acc_s1[c] += s1[c]
    v_add_f32_e32 v32, v32, v56
    v_add_f32_e32 v33, v33, v57
    v_add_f32_e32 v34, v34, v58
    v_add_f32_e32 v35, v35, v59

    // Commit prefetched sb+1 (and next kbx dm if sb==7) into LDS nxt buffer
    s_cmp_eq_u32 s27, 0
    s_cbranch_scc1 .L_skip_commit
    s_waitcnt vmcnt(0)
    v_add_nc_u32_e32 v104, s31, v88      // s_w[nxt] write
    v_add_nc_u32_e32 v105, LDS_X0, v88
    v_add_nc_u32_e32 v105, s31, v105     // s_x[nxt] write
    v_add_nc_u32_e32 v103, s32, v91      // s_dx[nxt] write
    COMMIT_SB_TILE_TO_LDS
    s_cmp_eq_u32 s16, 7
    s_cbranch_scc0 .L_skip_commit
    s_xor_b32 s28, s26, 256              // kb_nxt = kb_cur ^ 256
    v_lshlrev_b32_e32 v102, 2, v107
    v_add_nc_u32_e32 v102, LDS_DW0, v102
    v_add_nc_u32_e32 v102, s28, v102     // s_dw[kb_nxt] write
    COMMIT_DM_TO_LDS
.L_skip_commit:

    s_waitcnt lgkmcnt(0)
    s_barrier

    // Flip double buffers
    s_mov_b32 s29, s31
    s_mov_b32 s30, s32

    // Advance pointers past prefetched tile (for sb < 7, next iteration reads sb+2)
    s_cmp_eq_u32 s27, 0
    s_cbranch_scc1 .L_adv_done
    v_add_co_u32 v84, s25, v84, 16
    v_add_co_ci_u32_e64 v85, s25, 0, v85, s25
    v_add_co_u32 v86, s25, v86, 36
    v_add_co_ci_u32_e64 v87, s25, 0, v87, s25
.L_adv_done:

    s_add_i32 s16, s16, 1
    s_cmp_lt_u32 s16, 8
    s_cbranch_scc1 .L_sb_loop

    // ---- End of kbx: flush acc_dq/acc_s1 once per 256 weights (exact d & d*off!) ----
    v_add_nc_u32_e32 v100, s26, v93
    ds_read_b128 v[52:55], v100             // dw[0..3]
    ds_read_b128 v[56:59], v100 offset:512  // doff[0..3]
    s_waitcnt lgkmcnt(0)
    v_fmac_f32_e32 v0,  v52, v16
    v_fmac_f32_e32 v0,  v56, v32
    v_fmac_f32_e32 v1,  v52, v17
    v_fmac_f32_e32 v1,  v56, v33
    v_fmac_f32_e32 v2,  v52, v18
    v_fmac_f32_e32 v2,  v56, v34
    v_fmac_f32_e32 v3,  v52, v19
    v_fmac_f32_e32 v3,  v56, v35
    v_fmac_f32_e32 v4,  v53, v20
    v_fmac_f32_e32 v4,  v57, v32
    v_fmac_f32_e32 v5,  v53, v21
    v_fmac_f32_e32 v5,  v57, v33
    v_fmac_f32_e32 v6,  v53, v22
    v_fmac_f32_e32 v6,  v57, v34
    v_fmac_f32_e32 v7,  v53, v23
    v_fmac_f32_e32 v7,  v57, v35
    v_fmac_f32_e32 v8,  v54, v24
    v_fmac_f32_e32 v8,  v58, v32
    v_fmac_f32_e32 v9,  v54, v25
    v_fmac_f32_e32 v9,  v58, v33
    v_fmac_f32_e32 v10, v54, v26
    v_fmac_f32_e32 v10, v58, v34
    v_fmac_f32_e32 v11, v54, v27
    v_fmac_f32_e32 v11, v58, v35
    v_fmac_f32_e32 v12, v55, v28
    v_fmac_f32_e32 v12, v59, v32
    v_fmac_f32_e32 v13, v55, v29
    v_fmac_f32_e32 v13, v59, v33
    v_fmac_f32_e32 v14, v55, v30
    v_fmac_f32_e32 v14, v59, v34
    v_fmac_f32_e32 v15, v55, v31
    v_fmac_f32_e32 v15, v59, v35

    // Flip kb_cur and advance dm_ptr to kbx+2
    s_xor_b32 s26, s26, 256
    v_add_co_u32 v94, s25, v94, 132
    v_add_co_ci_u32_e64 v95, s25, 0, v95, s25

    s_add_i32 s15, s15, 1
    s_cmp_lt_i32 s15, s10
    s_cbranch_scc1 .L_kbx_loop

    // ---- Epilogue: store Y[col * n_out + row] = c_acc[r][c] ----
    v_lshrrev_b32_e32 v100, 4, v107      // ty (0..15)
    v_and_b32_e32     v101, 15, v107     // tx (0..15)
    v_lshlrev_b32_e32 v100, 2, v100      // ty * 4
    v_add_nc_u32_e32  v100, s2, v100     // base_row = row0 + ty * 4
    v_lshlrev_b32_e32 v101, 2, v101      // tx * 4
    v_add_nc_u32_e32  v101, s3, v101     // base_col = col0 + tx * 4

.macro STORE_COL c, v0_r, v1_r, v2_r, v3_r
    v_add_nc_u32_e32 v102, \c, v101
    v_cmp_lt_i32_e64 s20, v102, s12
    v_mad_u64_u32 v[84:85], s25, v102, s11, 0
    v_lshlrev_b64 v[84:85], 2, v[84:85]
    v_add_co_u32 v84, s25, v84, s8
    v_add_co_ci_u32_e64 v85, s25, s9, v85, s25
    v_lshlrev_b32_e32 v103, 2, v100
    v_add_co_u32 v84, s25, v84, v103
    v_add_co_ci_u32_e64 v85, s25, 0, v85, s25
    v_add_nc_u32_e32 v104, 0, v100
    v_cmp_lt_i32_e64 s21, v104, s11
    s_and_b32 s21, s21, s20
    s_and_saveexec_b32 s24, s21
    global_store_dword v[84:85], \v0_r, off offset:0
    s_mov_b32 exec_lo, s24
    v_add_nc_u32_e32 v104, 1, v100
    v_cmp_lt_i32_e64 s21, v104, s11
    s_and_b32 s21, s21, s20
    s_and_saveexec_b32 s24, s21
    global_store_dword v[84:85], \v1_r, off offset:4
    s_mov_b32 exec_lo, s24
    v_add_nc_u32_e32 v104, 2, v100
    v_cmp_lt_i32_e64 s21, v104, s11
    s_and_b32 s21, s21, s20
    s_and_saveexec_b32 s24, s21
    global_store_dword v[84:85], \v2_r, off offset:8
    s_mov_b32 exec_lo, s24
    v_add_nc_u32_e32 v104, 3, v100
    v_cmp_lt_i32_e64 s21, v104, s11
    s_and_b32 s21, s21, s20
    s_and_saveexec_b32 s24, s21
    global_store_dword v[84:85], \v3_r, off offset:12
    s_mov_b32 exec_lo, s24
.endm

    STORE_COL 0, v0, v4, v8, v12
    STORE_COL 1, v1, v5, v9, v13
    STORE_COL 2, v2, v6, v10, v14
    STORE_COL 3, v3, v7, v11, v15

.L_done:
    s_endpgm
.Lfunc_end0:
    .size fq4_sdot4_micro_64x64_f32, .Lfunc_end0 - fq4_sdot4_micro_64x64_f32

.rodata
.p2align 6
.amdhsa_kernel fq4_sdot4_micro_64x64_f32
    .amdhsa_group_segment_fixed_size 14336
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_sgpr_workgroup_id_y 1
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_next_free_vgpr 108
    .amdhsa_next_free_sgpr 40
    .amdhsa_reserve_vcc 1
    .amdhsa_wavefront_size32 1
    .amdhsa_workgroup_processor_mode 1
    .amdhsa_float_round_mode_32 0
    .amdhsa_float_round_mode_16_64 0
    .amdhsa_float_denorm_mode_32 3
    .amdhsa_float_denorm_mode_16_64 3
    .amdhsa_dx10_clamp 1
    .amdhsa_ieee_mode 1
.end_amdhsa_kernel

.amdgpu_metadata
---
amdhsa.kernels:
  - .args:
      - .actual_access: read_only
        .address_space: global
        .offset: 0
        .size: 8
        .value_kind: global_buffer
      - .actual_access: read_only
        .address_space: global
        .offset: 8
        .size: 8
        .value_kind: global_buffer
      - .actual_access: write_only
        .address_space: global
        .offset: 16
        .size: 8
        .value_kind: global_buffer
      - .offset: 24
        .size: 4
        .value_kind: by_value
      - .offset: 28
        .size: 4
        .value_kind: by_value
      - .offset: 32
        .size: 4
        .value_kind: by_value
    .group_segment_fixed_size: 14336
    .kernarg_segment_align: 8
    .kernarg_segment_size: 36
    .language: OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name: fq4_sdot4_micro_64x64_f32
    .private_segment_fixed_size: 0
    .sgpr_count: 40
    .sgpr_spill_count: 0
    .symbol: fq4_sdot4_micro_64x64_f32.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count: 108
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
amdhsa.target: amdgcn-amd-amdhsa--gfx1030
amdhsa.version:
  - 1
  - 2
...
.end_amdgpu_metadata

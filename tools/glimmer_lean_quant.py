#!/usr/bin/env python3
"""tools/glimmer_lean_quant.py — Custom lean INT4 + IQ3 quant planner & FQ4_256 lossless repacker
for Muse-Glimmer 1.5 (30B) + DFlash-2 on 16 GiB RDNA2 (RX 6800) + Ryzen 7 5800X3D.

Modes:
  --plan                      Print exact VRAM budgets, KV headroom, and sensitivity-ranked recipes.
  --self-test                 Run 0-GPU lossless bijection tests (Meta fractional_q4 <-> FQ4_256,
                              rotate_half <-> interleaved NORM unpermute, VRAM math).
  --repack-fq4 IN_DIR OUT_DIR Repack Meta fractional_q4 safetensors directory into a compact
                              FQ4_256 container (.fq4bin + manifest.json) preserving exact QAT
                              gs=256 codes/scales/offsets bit-for-bit (-8.3% vs Q4_K).
                              Pass --assistant for DFlash-2 INT4-assistant, --unpermute-rope
                              to convert HF rotate_half Q/K rows to ggml NORM order.
  --emit-gguf-recipe PRESET   Emit llama-quantize --tensor-type flags for a single-checkpoint
                              lean INT4-Q4_K.gguf (zero cross-checkpoint splicing!).

FQ4_256 block layout (132 bytes per 256 weights = 4.125 bpw; exact match to glimmer_int4_rdna2.cuh
and fq4_cpu_avx2.hpp):
  [0..1]   fp16 d   (weight_scale)
  [2..3]   fp16 off (fractional weight_offset)
  [4..131] 8 sub-blocks x 16 B split-half uint4:
           lo nibble = w[sb*32 + j], hi nibble = w[sb*32 + j + 16]  (j in 0..15)
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

# Muse-Glimmer 1.5 30B exact architecture constants
N_LAYERS = 52
H = 6656
I = 19968
Q_DIM = 4096
KV_DIM = 256
VOCAB = 202048
N_GLOBAL_LAYERS = 13  # indices 3, 7, 11, ..., 51 (NoPE)
N_SWA_LAYERS = 39
SWA_WINDOW = 2048

# Bytes per weight (exact block geometries)
BPW = {
    "Q4_K": 144.0 / 256.0,      # 0.5625 B/w (4.500 bpw)
    "FQ4_256": 132.0 / 256.0,   # 0.515625 B/w (4.125 bpw) — exact Meta QAT INT4
    "IQ4_XS": 136.0 / 256.0,    # 0.53125 B/w (4.250 bpw)
    "Q5_K": 176.0 / 256.0,      # 0.6875 B/w (5.500 bpw)
    "IQ3_S": 110.0 / 256.0,     # 0.4296875 B/w (3.4375 bpw)
    "IQ3_XXS": 98.0 / 256.0,    # 0.3828125 B/w (3.0625 bpw)
    "IQ2_S": 82.0 / 256.0,      # 0.3203125 B/w (2.5625 bpw)
}

# Parameter counts per layer
ATTN_QKVGO_PARAMS = H * (Q_DIM + KV_DIM + KV_DIM + Q_DIM + Q_DIM)  # 85,196,800 (q+k+v+gate+o)
FFN_GU_PARAMS = 2 * H * I                                           # 265,814,016
FFN_DOWN_PARAMS = I * H                                             # 132,907,008
FFN_PARAMS = FFN_GU_PARAMS + FFN_DOWN_PARAMS                        # 398,721,024
LM_HEAD_PARAMS = H * VOCAB                                          # 1,344,831,488
NORM_BYTES = 6_000_000

# Drafter (DFlash-2 INT4, 5 layers): 36 quantized matrices (~2.47B) + 13 BF16 + 32 F32
DRAFT_FQ4_BYTES = int(1.68 * (1024 ** 3))
DRAFT_Q4K_BYTES = int(1.77 * (1024 ** 3))
WORKSPACE_BYTES = int(0.95 * (1024 ** 3))  # HIP workspace (excl. cublasLt/nc_act_img)
VRAM_16G_BUDGET = 16 * (1024 ** 3)


def repack_meta_block_to_fq4(meta_packed_128: bytes, scale_u16: int, off_u16: int) -> bytes:
    """Lossless bijection: 128 B low_nibble_even_col + fp16 scale/off -> 132 B FQ4_256."""
    assert len(meta_packed_128) == 128
    out = bytearray(132)
    struct.pack_into("<HH", out, 0, scale_u16 & 0xFFFF, off_u16 & 0xFFFF)
    for sb in range(8):
        s_off = sb * 16
        d_off = 4 + sb * 16
        for j in range(8):
            p0 = meta_packed_128[s_off + j]
            p1 = meta_packed_128[s_off + j + 8]
            out[d_off + 2 * j] = (p0 & 0x0F) | ((p1 & 0x0F) << 4)
            out[d_off + 2 * j + 1] = (p0 >> 4) | (p1 & 0xF0)
    return bytes(out)


def unpack_fq4_block_to_meta(fq4_132: bytes) -> tuple[bytes, int, int]:
    """Exact inverse of repack_meta_block_to_fq4."""
    assert len(fq4_132) == 132
    scale_u16, off_u16 = struct.unpack_from("<HH", fq4_132, 0)
    out = bytearray(128)
    for sb in range(8):
        s_off = 4 + sb * 16
        d_off = sb * 16
        for j in range(8):
            a = fq4_132[s_off + 2 * j]
            c = fq4_132[s_off + 2 * j + 1]
            out[d_off + j] = (a & 0x0F) | ((c & 0x0F) << 4)
            out[d_off + j + 8] = (a >> 4) | (c & 0xF0)
    return bytes(out), scale_u16, off_u16


def unpermute_rope_rows(rows: list[bytes], n_heads: int) -> list[bytes]:
    """Invert HF rotate_half row ordering to ggml interleaved NORM ordering (works on raw byte rows)."""
    n_out = len(rows)
    assert n_out % n_heads == 0
    hd = n_out // n_heads
    assert hd % 2 == 0
    half = hd // 2
    out = []
    for h in range(n_heads):
        base = h * hd
        for i in range(half):
            out.append(rows[base + i])
            out.append(rows[base + half + i])
    return out


def protected_layer_order() -> list[int]:
    """Return layer indices sorted from LEAST sensitive (drop first) to MOST sensitive (protect last).
    Edge layers (0..3, 48..51) and global NoPE attention layers (3,7,...,51) are protected longest;
    interior local-attention layers are ranked middle-out for FFN compression.
    """
    edge = {0, 1, 2, 3, 48, 49, 50, 51}
    glob = {l for l in range(N_LAYERS) if l % 4 == 3}
    # Middle local layers first, then outer local, then global interior, then edge
    interior_local = [l for l in range(N_LAYERS) if l not in edge and l not in glob]
    interior_local.sort(key=lambda l: abs(l - 25.5))
    interior_global = [l for l in range(N_LAYERS) if l in glob and l not in edge]
    interior_global.sort(key=lambda l: abs(l - 25.5))
    edges = sorted(edge, key=lambda l: abs(l - 25.5))
    return interior_local + interior_global + edges


@dataclass
class Preset:
    name: str
    attn_type: str
    head_type: str
    ffn_keep_type: str
    ffn_gu_drop_type: str
    ffn_dn_drop_type: str
    n_gu_drop: int
    n_dn_drop: int
    draft_bytes: int
    note: str


PRESETS: dict[str, Preset] = {
    "all-fq4": Preset(
        "all-fq4", "FQ4_256", "FQ4_256", "FQ4_256", "FQ4_256", "FQ4_256", 0, 0,
        DRAFT_FQ4_BYTES, "100% lossless Meta QAT INT4 (zero re-quantization; tight on 16 GiB)"
    ),
    "all-q4k": Preset(
        "all-q4k", "Q4_K", "Q4_K", "Q4_K", "Q4_K", "Q4_K", 0, 0,
        DRAFT_Q4K_BYTES, "Stock Meta INT4-Q4_K.gguf (overflows 16 GiB with drafter)"
    ),
    "fq4-lean-12g": Preset(
        "fq4-lean-12g", "FQ4_256", "FQ4_256", "FQ4_256", "IQ3_S", "IQ3_S", 36, 20,
        DRAFT_FQ4_BYTES, "All attn+lm_head exact FQ4_256; 36 interior gate/up + 20 down -> IQ3_S"
    ),
    "fq4-lean-11g": Preset(
        "fq4-lean-11g", "FQ4_256", "FQ4_256", "FQ4_256", "IQ3_XXS", "IQ3_S", 40, 32,
        DRAFT_FQ4_BYTES, "All attn+lm_head exact FQ4_256; 40 gate/up -> IQ3_XXS, 32 down -> IQ3_S"
    ),
    "fq4-ultra-10g": Preset(
        "fq4-ultra-10g", "FQ4_256", "FQ4_256", "FQ4_256", "IQ2_S", "IQ3_S", 32, 36,
        DRAFT_FQ4_BYTES, "All attn+lm_head exact FQ4_256; 32 gate/up -> IQ2_S, 36 down -> IQ3_S (32K+ KV)"
    ),
    "q4k-lean-12g": Preset(
        "q4k-lean-12g", "Q4_K", "Q4_K", "Q4_K", "IQ3_S", "IQ3_S", 44, 32,
        DRAFT_Q4K_BYTES, "100% GGUF single-checkpoint from INT4-Q4_K.gguf (ready for llama-quantize today)"
    ),
    "q4k-lean-11g": Preset(
        "q4k-lean-11g", "Q4_K", "Q4_K", "Q4_K", "IQ3_XXS", "IQ3_S", 44, 36,
        DRAFT_Q4K_BYTES, "100% GGUF single-checkpoint from INT4-Q4_K.gguf (ample KV headroom on 16 GiB)"
    ),
}


def preset_target_bytes(p: Preset) -> int:
    b = N_LAYERS * ATTN_QKVGO_PARAMS * BPW[p.attn_type]
    b += LM_HEAD_PARAMS * BPW[p.head_type]
    b += p.n_gu_drop * FFN_GU_PARAMS * BPW[p.ffn_gu_drop_type]
    b += (N_LAYERS - p.n_gu_drop) * FFN_GU_PARAMS * BPW[p.ffn_keep_type]
    b += p.n_dn_drop * FFN_DOWN_PARAMS * BPW[p.ffn_dn_drop_type]
    b += (N_LAYERS - p.n_dn_drop) * FFN_DOWN_PARAMS * BPW[p.ffn_keep_type]
    b += NORM_BYTES
    return int(b)


def kv_bytes(ctx_tokens: int, kv_bpt_per_layer: int) -> int:
    # 13 global layers grow with ctx; 39 SWA layers capped at min(ctx, 2048)
    global_b = N_GLOBAL_LAYERS * ctx_tokens * kv_bpt_per_layer
    swa_b = N_SWA_LAYERS * min(ctx_tokens, SWA_WINDOW) * kv_bpt_per_layer
    return global_b + swa_b


def cmd_plan() -> int:
    print("=== Muse-Glimmer 1.5 (30B) Custom Lean INT4 VRAM Budget (RX 6800 16 GiB) ===")
    print("Assumes token_embd stays in host RAM (~0.70 GiB saved), workspace ~0.95 GiB.\n")
    print(f"{'Preset':<15} {'Target':>7} {'Draft':>6} {'Weights':>8} {'FreeKV':>7} {'MaxQ4_0':>8} {'MaxQ8_0':>8}  Note")
    print("-" * 112)
    # KV bytes/token/layer for n_kv=2, head_dim=128 (K+V = 512 elems):
    # Q4_0: 16 blocks * 18 B * 2 = 288 B? Wait: 256/32=8 blocks * 18 B * 2 (K+V) = 288 B/tok/layer.
    # Q8_0: 8 blocks * 34 B * 2 = 544 B/tok/layer.
    # FP16: 256 * 2 B * 2 = 1024 B/tok/layer.
    q4_bpt = 8 * 18 * 2   # 288 B
    q8_bpt = 8 * 34 * 2   # 544 B
    for p in PRESETS.values():
        tb = preset_target_bytes(p)
        tot_w = tb + p.draft_bytes
        free_kv = VRAM_16G_BUDGET - tot_w - WORKSPACE_BYTES
        swa_q4 = N_SWA_LAYERS * SWA_WINDOW * q4_bpt
        swa_q8 = N_SWA_LAYERS * SWA_WINDOW * q8_bpt
        max_q4 = max(0, (free_kv - swa_q4) // (N_GLOBAL_LAYERS * q4_bpt)) if free_kv > swa_q4 else 0
        max_q8 = max(0, (free_kv - swa_q8) // (N_GLOBAL_LAYERS * q8_bpt)) if free_kv > swa_q8 else 0
        gib = 1024 ** 3
        print(f"{p.name:<15} {tb/gib:6.2f}G {p.draft_bytes/gib:5.2f}G {tot_w/gib:7.2f}G {free_kv/gib:6.2f}G "
              f"{max_q4//1024:6d}K {max_q8//1024:6d}K  {p.note}")
    return 0


def cmd_emit_recipe(preset_name: str) -> int:
    if preset_name not in PRESETS:
        print(f"Unknown preset: {preset_name}. Valid: {', '.join(PRESETS)}", file=sys.stderr)
        return 1
    p = PRESETS[preset_name]
    order = protected_layer_order()
    gu_drop = set(order[:p.n_gu_drop])
    dn_drop = set(order[:p.n_dn_drop])
    print(f"# Recipe for preset '{p.name}' ({p.note})")
    print(f"# Source checkpoint: SINGLE Meta INT4 checkpoint (NO splicing with BF16 UD-IQ3_XXS!)")
    print(f"# Protected edge/global layers kept in {p.ffn_keep_type}; dropped gate/up={len(gu_drop)}, down={len(dn_drop)}")
    print(f"# Estimated target VRAM (excl. token_embd): {preset_target_bytes(p)/(1024**3):.2f} GiB\n")
    flags = []
    for l in sorted(gu_drop):
        flags.append(f"--tensor-type blk\\.{l}\\.ffn_(gate|up)\\.weight={p.ffn_gu_drop_type}")
    for l in sorted(dn_drop):
        flags.append(f"--tensor-type blk\\.{l}\\.ffn_down\\.weight={p.ffn_dn_drop_type}")
    print(" \\\n  ".join(flags))
    return 0


def repack_meta_matrix_to_fq4_fast(packed: bytes, scale: bytes, off: bytes, n_out: int, n_in: int,
                                   unpermute_nh: int = 0) -> bytes:
    """Lossless repack of [n_out, n_in] Meta fractional_q4 -> FQ4_256 bytes (uses NumPy when available)."""
    n_kb = n_in // 256
    try:
        import numpy as np
        p = np.frombuffer(packed, dtype=np.uint8).reshape(n_out, n_kb, 8, 16)
        s = np.frombuffer(scale, dtype="<u2").reshape(n_out, n_kb)
        o = np.frombuffer(off, dtype="<u2").reshape(n_out, n_kb)
        if unpermute_nh > 0:
            hd = n_out // unpermute_nh
            half = hd // 2
            p = p.reshape(unpermute_nh, 2, half, n_kb, 8, 16).transpose(0, 2, 1, 3, 4, 5).reshape(n_out, n_kb, 8, 16)
            s = s.reshape(unpermute_nh, 2, half, n_kb).transpose(0, 2, 1, 3).reshape(n_out, n_kb)
            o = o.reshape(unpermute_nh, 2, half, n_kb).transpose(0, 2, 1, 3).reshape(n_out, n_kb)
        out = np.empty((n_out, n_kb, 132), dtype=np.uint8)
        out[:, :, 0:2] = s[:, :, None].view(np.uint8)
        out[:, :, 2:4] = o[:, :, None].view(np.uint8)
        p0 = p[:, :, :, 0:8]
        p1 = p[:, :, :, 8:16]
        qs = out[:, :, 4:132].reshape(n_out, n_kb, 8, 16)
        qs[:, :, :, 0:16:2] = (p0 & 0x0F) | ((p1 & 0x0F) << 4)
        qs[:, :, :, 1:16:2] = (p0 >> 4) | (p1 & 0xF0)
        return out.tobytes()
    except ImportError:
        k2 = n_in // 2
        rows_p = [packed[r * k2:(r + 1) * k2] for r in range(n_out)]
        rows_s = [scale[r * n_kb * 2:(r + 1) * n_kb * 2] for r in range(n_out)]
        rows_o = [off[r * n_kb * 2:(r + 1) * n_kb * 2] for r in range(n_out)]
        if unpermute_nh > 0:
            rows_p = unpermute_rope_rows(rows_p, unpermute_nh)
            rows_s = unpermute_rope_rows(rows_s, unpermute_nh)
            rows_o = unpermute_rope_rows(rows_o, unpermute_nh)
        chunks = []
        for r in range(n_out):
            rp, rs, ro = rows_p[r], rows_s[r], rows_o[r]
            for kb in range(n_kb):
                sc_u16 = struct.unpack_from("<H", rs, kb * 2)[0]
                of_u16 = struct.unpack_from("<H", ro, kb * 2)[0]
                chunks.append(repack_meta_block_to_fq4(rp[kb * 128:(kb + 1) * 128], sc_u16, of_u16))
        return b"".join(chunks)


def _bf16_bytes_to_f32_shift(raw: bytes, shift: float) -> bytes:
    """Convert BF16 little-endian bytes to F32 with optional additive shift (e.g. Gemma +1.0)."""
    try:
        import numpy as np
        u16 = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
        f32 = (u16 << 16).view(np.float32)
        if shift != 0.0:
            f32 = f32 + np.float32(shift)
        return f32.astype("<f4").tobytes()
    except ImportError:
        out = bytearray(len(raw) * 2)
        for i, (u,) in enumerate(struct.iter_unpack("<H", raw)):
            v = struct.unpack("<f", struct.pack("<I", u << 16))[0] + shift
            struct.pack_into("<f", out, i * 4, v)
        return bytes(out)


def _target_fq4_name(hf_base: str) -> str | None:
    if hf_base == "model.language_model.embed_tokens":
        return "token_embd.weight"
    if hf_base == "lm_head":
        return "output.weight"
    prefix = "model.language_model.layers."
    if not hf_base.startswith(prefix):
        return None
    rest = hf_base[len(prefix):]
    bid, _, sub = rest.partition(".")
    mapping = {
        "self_attn.q_proj": "attn_q.weight",
        "self_attn.k_proj": "attn_k.weight",
        "self_attn.v_proj": "attn_v.weight",
        "self_attn.gate_proj": "attn_gate.weight",
        "self_attn.o_proj": "attn_output.weight",
        "mlp.gate_proj": "ffn_gate.weight",
        "mlp.up_proj": "ffn_up.weight",
        "mlp.down_proj": "ffn_down.weight",
    }
    return f"blk.{bid}.{mapping[sub]}" if sub in mapping else None


def _target_norm_name(hf_name: str) -> tuple[str, float] | None:
    if hf_name == "model.language_model.norm.weight":
        return ("output_norm.weight", 0.0)
    prefix = "model.language_model.layers."
    if not hf_name.startswith(prefix):
        return None
    rest = hf_name[len(prefix):]
    bid, _, sub = rest.partition(".")
    mapping = {
        "input_layernorm.weight": "attn_norm.weight",
        "post_attention_layernorm.weight": "post_attention_norm.weight",
        "pre_feedforward_layernorm.weight": "ffn_norm.weight",
        "post_feedforward_layernorm.weight": "post_ffw_norm.weight",
    }
    if sub in mapping:
        return (f"blk.{bid}.{mapping[sub]}", 1.0)
    return None


def _assistant_fq4_name(hf_base: str) -> str | None:
    if hf_base == "fc":
        return "fc.weight"
    if not hf_base.startswith("layers."):
        return None
    rest = hf_base[len("layers."):]
    bid, _, sub = rest.partition(".")
    mapping = {
        "self_attn.q_proj": "attn_q.weight",
        "self_attn.k_proj": "attn_k.weight",
        "self_attn.v_proj": "attn_v.weight",
        "self_attn.o_proj": "attn_output.weight",
        "mlp.gate_proj": "ffn_gate.weight",
        "mlp.up_proj": "ffn_up.weight",
        "mlp.down_proj": "ffn_down.weight",
    }
    return f"blk.{bid}.{mapping[sub]}" if sub in mapping else None


def _assistant_raw_name(hf_name: str) -> str | None:
    top = {
        "hidden_norm.weight": "enc.output_norm.weight",
        "norm.weight": "output_norm.weight",
        "candidate_selector.hidden_projection.weight": "selector_hidden.weight",
        "candidate_selector.predecessor_codebook": "selector_predecessor.weight",
        "candidate_selector.successor_codebook": "selector_successor.weight",
    }
    if hf_name in top:
        return top[hf_name]
    if not hf_name.startswith("layers."):
        return None
    rest = hf_name[len("layers."):]
    bid, _, sub = rest.partition(".")
    mapping = {
        "input_layernorm.weight": "attn_norm.weight",
        "post_attention_layernorm.weight": "ffn_norm.weight",
        "self_attn.q_norm.weight": "attn_q_norm.weight",
        "self_attn.k_norm.weight": "attn_k_norm.weight",
        "attention_conv.base_kernel": "attn_conv_base",
        "attention_conv.kernel_projection.weight": "attn_conv_proj.weight",
        "mlp_conv.base_kernel": "ffn_conv_base",
        "mlp_conv.kernel_projection.weight": "ffn_conv_proj.weight",
    }
    return f"blk.{bid}.{mapping[sub]}" if sub in mapping else None


def cmd_repack_fq4(in_dir: str, out_dir: str, assistant: bool, unpermute_rope: bool) -> int:
    in_p = Path(in_dir)
    out_p = Path(out_dir)
    idx_path = in_p / "model.safetensors.index.json"
    cfg_path = in_p / "config.json"
    if not idx_path.exists() or not cfg_path.exists():
        print(f"Missing {idx_path} or {cfg_path}", file=sys.stderr)
        return 1
    out_p.mkdir(parents=True, exist_ok=True)
    idx = json.loads(idx_path.read_text())
    cfg = json.loads(cfg_path.read_text())
    wm: dict[str, str] = idx["weight_map"]

    shard_cache: dict[str, tuple[int, dict, object]] = {}

    def open_shard(fname: str):
        if fname not in shard_cache:
            f = open(in_p / fname, "rb")
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
            shard_cache[fname] = (8 + hlen, hdr, f)
        return shard_cache[fname]

    def read_tensor(name: str) -> tuple[bytes, list[int], str]:
        data_start, hdr, f = open_shard(wm[name])
        meta = hdr[name]
        b0, b1 = meta["data_offsets"]
        f.seek(data_start + b0)
        return f.read(b1 - b0), meta["shape"], meta["dtype"]

    bin_name = "drafter.fq4bin" if assistant else "target.fq4bin"
    json_name = "drafter.fq4.json" if assistant else "target.fq4.json"
    bin_path = out_p / bin_name

    if assistant:
        dc = cfg["dflash_config"]
        n_heads = int(cfg["num_attention_heads"])
        n_kv = int(cfg["num_key_value_heads"])
        manifest: dict = {
            "format": "FQ4_256",
            "block_bytes": 132,
            "group_size": 256,
            "assistant": True,
            "bin_file": bin_name,
            "unpermute_rope": unpermute_rope,
            "interleaved_rope": unpermute_rope,
            "n_layers": int(cfg["num_hidden_layers"]),
            "n_embd": int(cfg["hidden_size"]),
            "n_ff": int(cfg["intermediate_size"]),
            "n_head": n_heads,
            "n_kv": n_kv,
            "head_dim": int(cfg["head_dim"]),
            "sliding_window": int(cfg["sliding_window"]),
            "block_size": int(dc["block_size"]),
            "conv_kernel": int(dc["conv_kernel_size"]),
            "conv_groups": int(dc["conv_group_size"]),
            "selector_rank": int(dc["selector_rank"]),
            "selector_topk": int(dc["selector_top_k"]),
            "mask_id": int(dc["mask_token_id"]),
            "rms_eps": float(cfg["rms_norm_eps"]),
            "rope_base": float(cfg["rope_parameters"]["rope_theta"]),
            "logit_scale": 1.0,
            "logit_softcap": 0.0,
            "target_layers": [int(x) + 1 for x in dc["target_layer_ids"]],
            "tensors": [],
        }
    else:
        tc = cfg["text_config"]
        n_heads = int(tc["num_attention_heads"])
        n_kv = int(tc["num_key_value_heads"])
        eot_id = 200008
        tok_path = in_p / "tokenizer.json"
        if tok_path.exists():
            tok = json.loads(tok_path.read_text())
            for a in tok.get("added_tokens", []):
                if a.get("content") == "<|eot|>":
                    eot_id = int(a["id"])
                    break
        manifest = {
            "format": "FQ4_256",
            "block_bytes": 132,
            "group_size": 256,
            "assistant": False,
            "bin_file": bin_name,
            "unpermute_rope": unpermute_rope,
            "interleaved_rope": unpermute_rope,
            "n_layers": int(tc["num_hidden_layers"]),
            "n_embd": int(tc["hidden_size"]),
            "n_ff": int(tc["intermediate_size"]),
            "n_head": n_heads,
            "n_kv": n_kv,
            "head_dim": int(tc["head_dim"]),
            "vocab_size": int(tc["vocab_size"]),
            "sliding_window": int(tc["sliding_window"]),
            "rms_eps": float(tc["rms_norm_eps"]),
            "rope_base": float(tc["rope_parameters"]["rope_theta"]),
            "logit_softcap": float(tc["final_logit_softcapping"]),
            "logit_scale": float(tc["output_multiplier"]),
            "bos_id": int(tc["bos_token_id"]),
            "eos_id": int(tc["eos_token_id"]),
            "eot_id": eot_id,
            "sw_pattern": [1 if t == "sliding_attention" else 0 for t in tc["layer_types"]],
            "tensors": [],
        }

    bases = sorted(
        k[:-len(".weight_packed")] for k in wm
        if k.endswith(".weight_packed") and not k.startswith("model.vision_")
    )
    print(f"[fq4] Repacking {in_p} -> {bin_path} ({len(bases)} FQ4 matrices, assistant={assistant}, unpermute_rope={unpermute_rope})")

    offset = 0
    with open(bin_path, "wb") as bf:
        def write_aligned(name: str, ty: str, n_in: int, n_out: int, blob: bytes) -> None:
            nonlocal offset
            pad = (-offset) & 255
            if pad:
                bf.write(b"\x00" * pad)
                offset += pad
            bf.write(blob)
            manifest["tensors"].append({
                "name": name, "type": ty, "n_in": n_in, "n_out": n_out,
                "offset": offset, "bytes": len(blob),
            })
            offset += len(blob)

        # 1. Quantized fractional_q4 -> FQ4_256 matrices
        for base in bases:
            gname = _assistant_fq4_name(base) if assistant else _target_fq4_name(base)
            if gname is None:
                continue
            packed, p_shape, _ = read_tensor(base + ".weight_packed")
            scale, s_shape, _ = read_tensor(base + ".weight_scale")
            off, o_shape, _ = read_tensor(base + ".weight_offset")
            N, K2 = p_shape
            K = K2 * 2
            assert K % 256 == 0 and s_shape == [N, K // 256] and o_shape == [N, K // 256]
            unp_nh = 0
            if unpermute_rope and (".self_attn.q_proj" in base or ".self_attn.k_proj" in base):
                unp_nh = n_heads if ".q_proj" in base else n_kv
            blob = repack_meta_matrix_to_fq4_fast(packed, scale, off, N, K, unp_nh)
            write_aligned(gname, "FQ4_256", K, N, blob)

        # 2. Unquantized norms, convs, selector codebooks (+ target synthesized q_norm/k_norm)
        if assistant:
            for k in sorted(wm):
                gname = _assistant_raw_name(k)
                if gname is None:
                    continue
                raw, shape, dtype = read_tensor(k)
                assert dtype in ("BF16", "F32", "F16"), f"unexpected dtype {dtype} for {k}"
                if len(shape) == 2:
                    n_out, n_in = int(shape[0]), int(shape[1])
                else:
                    n_in, n_out = 1, 1
                    for d in shape:
                        n_in *= int(d)
                write_aligned(gname, dtype, n_in, n_out, raw)
        else:
            tc = cfg["text_config"]
            hd = int(tc["head_dim"])
            q_scale = float(tc["qk_scale_factor"])
            q_norm_blob = struct.pack(f"<{hd}f", *([q_scale] * hd))
            k_norm_blob = struct.pack(f"<{hd}f", *([1.0] * hd))
            for l in range(int(tc["num_hidden_layers"])):
                write_aligned(f"blk.{l}.attn_q_norm.weight", "F32", hd, 1, q_norm_blob)
                write_aligned(f"blk.{l}.attn_k_norm.weight", "F32", hd, 1, k_norm_blob)
            for k in sorted(wm):
                hit = _target_norm_name(k)
                if hit is None:
                    continue
                gname, shift = hit
                raw, shape, dtype = read_tensor(k)
                assert len(shape) == 1 and dtype == "BF16", f"unexpected norm {k}: {dtype} {shape}"
                f32_blob = _bf16_bytes_to_f32_shift(raw, shift)
                write_aligned(gname, "F32", int(shape[0]), 1, f32_blob)

    for _, _, f in shard_cache.values():
        f.close()
    (out_p / json_name).write_text(json.dumps(manifest, indent=2))
    print(f"[fq4] Wrote {bin_path} ({offset / (1024**3):.3f} GiB) + {out_p / json_name} ({len(manifest['tensors'])} tensors)")
    return 0


def cmd_self_test() -> int:
    import random
    rng = random.Random(20261221)
    # 1. Exact round-trip & element-by-element bijection for 64 random blocks
    for _ in range(64):
        raw = bytes(rng.getrandbits(8) for _ in range(128))
        sc = rng.getrandbits(16)
        of = rng.getrandbits(16)
        fq4 = repack_meta_block_to_fq4(raw, sc, of)
        assert len(fq4) == 132
        for sb in range(8):
            for j in range(32):
                mb = raw[sb * 16 + (j >> 1)]
                qm = (mb >> 4) if (j & 1) else (mb & 0x0F)
                fb = fq4[4 + sb * 16 + (j & 15)]
                qf = (fb >> 4) if (j >= 16) else (fb & 0x0F)
                assert qm == qf, f"mismatch sb={sb} j={j}: {qm} != {qf}"
        rt, sc2, of2 = unpack_fq4_block_to_meta(fq4)
        assert rt == raw and sc2 == sc and of2 == of

    # 2. RoPE row unpermute involution check (on Muse-Glimmer head_dim=128)
    n_heads, hd = 4, 128
    rows = [bytes([h, i]) for h in range(n_heads) for i in range(hd)]
    unp = unpermute_rope_rows(rows, n_heads)
    assert len(unp) == len(rows)
    assert unp[0] == bytes([0, 0]) and unp[1] == bytes([0, 64])
    assert unp[2] == bytes([0, 1]) and unp[3] == bytes([0, 65])
    assert unp[126] == bytes([0, 63]) and unp[127] == bytes([0, 127])

    # 2b. Fast matrix repacker matches pure-Python block repacker (both unpermuted and RoPE-unpermuted)
    n_out, n_in = 8, 512
    p_mat = bytes(rng.getrandbits(8) for _ in range(n_out * n_in // 2))
    s_mat = bytes(rng.getrandbits(8) for _ in range(n_out * (n_in // 256) * 2))
    o_mat = bytes(rng.getrandbits(8) for _ in range(n_out * (n_in // 256) * 2))
    for nh in (0, 2):
        fast = repack_meta_matrix_to_fq4_fast(p_mat, s_mat, o_mat, n_out, n_in, nh)
        k2, n_kb = n_in // 2, n_in // 256
        rp = [p_mat[r * k2:(r + 1) * k2] for r in range(n_out)]
        rs = [s_mat[r * n_kb * 2:(r + 1) * n_kb * 2] for r in range(n_out)]
        ro = [o_mat[r * n_kb * 2:(r + 1) * n_kb * 2] for r in range(n_out)]
        if nh > 0:
            rp = unpermute_rope_rows(rp, nh)
            rs = unpermute_rope_rows(rs, nh)
            ro = unpermute_rope_rows(ro, nh)
        slow = b"".join(
            repack_meta_block_to_fq4(rp[r][kb * 128:(kb + 1) * 128],
                                     struct.unpack_from("<H", rs[r], kb * 2)[0],
                                     struct.unpack_from("<H", ro[r], kb * 2)[0])
            for r in range(n_out) for kb in range(n_kb)
        )
        assert fast == slow, f"fast repacker mismatch for nh={nh}"

    # 3. Sanity check VRAM budgets
    b_fq4 = preset_target_bytes(PRESETS["all-fq4"]) / (1024 ** 3)
    b_q4k = preset_target_bytes(PRESETS["all-q4k"]) / (1024 ** 3)
    assert 12.6 < b_fq4 < 12.9, f"unexpected all-fq4 GiB: {b_fq4}"
    assert 13.7 < b_q4k < 14.1, f"unexpected all-q4k GiB: {b_q4k}"
    assert preset_target_bytes(PRESETS["fq4-lean-12g"]) < preset_target_bytes(PRESETS["all-fq4"])
    assert len(protected_layer_order()) == N_LAYERS
    assert set(protected_layer_order()) == set(range(N_LAYERS))
    print(f"glimmer_lean_quant self-test PASS: 64-block FQ4_256 bijection OK, RoPE unpermute OK, "
          f"all-fq4={b_fq4:.2f} GiB, all-q4k={b_q4k:.2f} GiB")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Muse-Glimmer 1.5 lean INT4 quant planner & FQ4_256 repacker")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--emit-gguf-recipe", metavar="PRESET")
    ap.add_argument("--repack-fq4", nargs=2, metavar=("IN_DIR", "OUT_DIR"))
    ap.add_argument("--assistant", action="store_true")
    ap.add_argument("--unpermute-rope", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return cmd_self_test()
    if args.plan:
        return cmd_plan()
    if args.emit_gguf_recipe:
        return cmd_emit_recipe(args.emit_gguf_recipe)
    if args.repack_fq4:
        return cmd_repack_fq4(args.repack_fq4[0], args.repack_fq4[1], args.assistant, args.unpermute_rope)
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


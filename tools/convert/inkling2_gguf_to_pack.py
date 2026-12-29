#!/usr/bin/env python3
"""tools/convert/inkling2_gguf_to_pack.py - Strata M1a: an Inkling-2-Mini UD-GGUF into the experiment pack.

    python3 tools/convert/inkling2_gguf_to_pack.py --gguf Inkling-2-Mini-UD-Q2_K_XL.gguf --out pack/ud-q2k-xl
        [--verify-census docs/dev-log/tensor-census-UD-Q2_K_XL.txt] [--limit-layers N] [--no-source-sha]

The GGUF (arch `inkling2`, Unsloth UD) carries **24 physical weight blocks**; the metadata's
`inkling2.block_count = 48` counts the **logical layer visits** (prelude 0-5, core 6-17 three times, coda
18-23; loop.core_start/core_end/num_loops). No tensor fold is needed - this tool records the visit table
from the loop metadata instead (the earlier "48 unrolled blocks" reading of the census was wrong; the
census header "Physische Bloecke: 0..23 (Anzahl: 24)" is literal).

Pack layout (directory, M1a; the engine-side loader is M2):

  experts.bin          per layer 128 blobs, one per expert, at a uniform per-layer stride:
                       [gate_up raw bytes | down bytes | 16-byte tail {s_gu, s_gu, s_down, 0.0} f32le].
                       gate_up keeps the GGUF's merged form byte for byte: rows 0..1151 gate, 1152..2303
                       up (verified against llama.cpp src/llama-graph.cpp build_moe_ffn: the merged path
                       views the first n_ff result rows as gate, the rest as up - contiguous halves, not
                       interleaved). down is the raw GGUF bytes, except Q1_0/Q2_0 which are dequantized
                       to F32 through the mainline reference formulas (below). The tail's scales are the
                       per-expert `.scale` sidecar values (1.0 when the layer has none); kernels apply
                       them on top of the block dequant, exactly as llama.cpp's mul_mat_id does with the
                       *_exps_s scale tensors - the converter never folds them into stored values.
  native_experts.txt   one line per layer: layer gu_type d_type offset blob_bytes gu_bytes down_bytes
                       (types are ggml type ids; d_type 0 = the F32 dequant).
  dense.bin            every non-expert tensor in its GGUF form, byte for byte (quantized types stay
                       quantized; loop controllers stay F32; the four BF16 conv/sink tensors stay BF16).
  index.txt            one line per dense tensor: name file kind src_off src_bytes dst_off dst_bytes ne0 ne1
                       (kind 0 = raw passthrough in M1a; M2 assigns the loader kinds).
  meta.json           the full GGUF metadata under gguf_kv, plus the derived geometry: 24 layers, the
                       48-visit table (layer/pass/slot, basalt loop_visits semantics), per-layer swa flags
                       (full attention = layers 5/11/17/23), and the pack's layout description.
  manifest.json       the inventory: every source tensor with type, dims, bytes, sha256 and destination -
                       the acceptance reference against the census files.
  conversions.json    one record per Q1_0/Q2_0 dequant (method, reference, exact = true).

Mainline dequant references (llama.cpp @ 29b52d398, ggml/src/ggml-quants.c):
  Q1_0 (block_q1_0: f16 d + 16 bytes for 128 values): y[j] = bit_j ? +d : -d            (line 422)
  Q2_0 (block_q2_0: f16 d + 16 bytes for  64 values): y[j] = ((qs >> 2*(j%4)) & 3 - 1) * d   (line 442)
Both are exact given the stored fp16 scales; no rounding enters the F32 blobs.

Size note: UD-Q2_K_XL has 12 down tensors in Q2_0 (1,073 MiB raw). Lead decision of 2026-11-22: the
default requantizes the dequantized F32 values to Q8_0 (ggml quantize_row_q8_0_ref, ~8.5 bpw against
a 2.25 bpw source - practically lossless, dp4a-servable, the deviation recorded in conversions.json);
--keep-f32 stores the F32 values instead (15.2 GiB, the reference form).

M1b SoA repack (kernel-spec-iq3xxs-rdna2.md, lead corrections 2026-11-22): the gate_up IQ family is
stored as three 64-byte-aligned planes per expert - qs first, then aux, then the fp16 d - in the
GGUF's block order (which is the spec's [rows, n_sb, x] view: rows 0..1151 are gate, 1152..2303 up,
PAIRED BY ROW STRIDE 1152, not interleaved). Plane split per block (ggml-common.h, QK_K = 256):
  IQ3_XXS 98 B = d 2 + qs 64 + aux 32   IQ2_XS 74 B = d 2 + qs 64 (32 x u16) + aux 8
  IQ2_S   82 B = d 2 + qs 64 + aux 16   IQ2_XXS 66 B = d 2 + qs 64 + aux 0
  IQ1_S   50 B = d 2 + qs 32 + aux 16
off_qs = 0; off_aux = align64(n * qs_b); off_d = align64(off_aux + n * aux_b); total = align64(off_d
+ n * 2). At gate_up's shape (n = 2304 * 9 = 20736) every plane boundary lands on 64, so the SoA blob
is byte-count-identical to the raw tensor (0 padding). --no-soa keeps the raw GGUF bytes.

GPU is not needed. Needs numpy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import struct
import time

import numpy as np

GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1",
    10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS",
    17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S",
    23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
    30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4", 40: "NVFP4", 41: "Q1_0", 42: "Q2_0",
}
TYPE_IDS = {v: k for k, v in GGML_TYPES.items()}
# (values per block, bytes per block) for the types whose geometry this tool asserts. The IQ/K
# values are strata's own reader table (tools/gguf_reader.py BLOCK_GEOMETRY - the fork's packs are
# built on it); Q1_0/Q2_0 from ggml-common.h via docs/dev-log/quant-checks.md §1.
GEOMETRY = {
    "F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "Q8_0": (32, 34),
    "Q2_K": (256, 84), "Q3_K": (256, 110), "Q4_K": (256, 144), "Q5_K": (256, 176), "Q6_K": (256, 210),
    "IQ2_XXS": (256, 66), "IQ2_XS": (256, 74), "IQ3_XXS": (256, 98), "IQ2_S": (256, 82),
    "IQ1_S": (256, 50), "IQ4_NL": (32, 18), "IQ4_XS": (256, 136),
    "Q1_0": (128, 18), "Q2_0": (64, 18), "NVFP4": (64, 36), "MXFP4": (32, 17),
}
DEQUANT_TO_F32 = {"Q1_0", "Q2_0"}
# M1b SoA plane split per IQ block: (qs bytes, aux bytes) after the leading 2-byte fp16 d.
SOA_PLANES = {
    "IQ3_XXS": (64, 32), "IQ2_XS": (64, 8), "IQ2_S": (64, 16), "IQ2_XXS": (64, 0), "IQ1_S": (32, 16),
}


def align64(n: int) -> int:
    return (n + 63) & ~63


def soa_layout(type_name: str, n_blocks: int) -> dict:
    qs_b, aux_b = SOA_PLANES[type_name]
    off_aux = align64(n_blocks * qs_b)
    off_d = align64(off_aux + n_blocks * aux_b)
    return {"type": type_name, "n_blocks": n_blocks, "qs_b": qs_b, "aux_b": aux_b, "d_b": 2,
            "off_qs": 0, "off_aux": off_aux, "off_d": off_d, "total": align64(off_d + n_blocks * 2)}


def soa_repack(raw: bytes, lay: dict) -> bytes:
    """The three planes of one expert's gate_up, block order preserved (the kernel-spec formula)."""
    block_b = 2 + lay["qs_b"] + lay["aux_b"]
    arr = np.frombuffer(raw, dtype=np.uint8, count=lay["n_blocks"] * block_b).reshape(lay["n_blocks"], block_b)
    qs = np.ascontiguousarray(arr[:, 2:2 + lay["qs_b"]])
    aux = np.ascontiguousarray(arr[:, 2 + lay["qs_b"]:])
    d = np.ascontiguousarray(arr[:, :2])
    out = bytearray(lay["total"])
    out[0:qs.nbytes] = qs.tobytes()
    out[lay["off_aux"]:lay["off_aux"] + aux.nbytes] = aux.tobytes()
    out[lay["off_d"]:lay["off_d"] + d.nbytes] = d.tobytes()
    return bytes(out)


def quantize_q8_0(values: np.ndarray) -> bytes:
    """ggml quantize_row_q8_0_ref, line-by-line: d = amax/127 in f32, codes = round(x/d), d stored fp16."""
    v = values.astype(np.float32, copy=False).reshape(-1, 32)
    amax = np.max(np.abs(v), axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        id_ = np.where(amax > 0, 1.0 / (amax / 127.0), 0.0).astype(np.float32)
    codes = np.rint(v * id_[:, None]).astype(np.int8)
    d = (amax / 127.0).astype(np.float16)
    out = np.empty((len(v), 34), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = codes.view(np.uint8).reshape(-1, 32)
    return out.tobytes()


def validate_nvfp4_ue4m3(raw: bytes, tensor_name: str) -> None:
    """Hard gate on the NVFP4 sub-block scales (bitlab finding, 2026-11-22): the ue4m3 scale bytes
    are unsigned and must lie in 0x00..0x7E. Bit 7 does not exist in the format - a set bit 7 flips
    the Formel-1 decode into the negative range - and 0x7F is the NaN edge (ggml maps it to 0, the
    kernel nominally to NaN). Any violation is a corrupt source, not a conversion choice: fail with
    the tensor name and the raw-tensor offset of the offending byte."""
    blocks = np.frombuffer(raw, dtype=np.uint8, count=len(raw) // 36 * 36).reshape(-1, 36)
    d = blocks[:, :4]
    bad = np.nonzero(d > 0x7E)
    if bad[0].size:
        b, lane = int(bad[0][0]), int(bad[1][0])
        raise SystemExit(
            f"{tensor_name}: NVFP4 ue4m3 sub-block scale 0x{d[b, lane]:02X} at raw offset "
            f"{b * 36 + lane} (block {b}, scale lane {lane}) is outside 0x00..0x7E "
            f"(bit 7 set or the 0x7F NaN edge) - refusing to convert a corrupt source")

SCALAR_FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def read_val(f, vtype):
    if vtype in SCALAR_FMT:
        fmt = SCALAR_FMT[vtype]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    if vtype == 8:
        return read_str(f)
    if vtype == 9:
        etype, count = struct.unpack("<IQ", f.read(12))
        if etype in SCALAR_FMT:
            sz = struct.calcsize(SCALAR_FMT[etype])
            return list(struct.unpack(f"<{count}{SCALAR_FMT[etype][1:]}", f.read(sz * count)))
        if etype == 8:
            return [read_str(f) for _ in range(count)]
        return [read_val(f, etype) for _ in range(count)]
    raise ValueError(f"unknown GGUF metadata type {vtype}")


class Gguf:
    """A parsed GGUF: metadata, tensor directory (with byte sizes from the offset ordering), on-demand reads."""

    def __init__(self, path: pathlib.Path):
        self.path = path
        self.size = path.stat().st_size
        with open(path, "rb") as f:
            magic = f.read(4)
            if magic != b"GGUF":
                raise SystemExit(f"{path}: not a GGUF file (magic {magic!r})")
            version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
            meta = {}
            for _ in range(n_kv):
                k = read_str(f)
                meta[k] = read_val(f, struct.unpack("<I", f.read(4))[0])
            tensors = []
            for _ in range(n_tensors):
                name = read_str(f)
                n_dims = struct.unpack("<I", f.read(4))[0]
                dims = list(struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims)))
                ttype, offset = struct.unpack("<IQ", f.read(12))
                tensors.append((name, dims, ttype, offset))
            header_end = f.tell()
        self.version = version
        self.meta = meta
        align = int(meta.get("general.alignment", 32))
        self.data_start = (header_end + align - 1) // align * align
        self.tensors: dict[str, dict] = {}
        for name, dims, ttype, offset in tensors:
            self.tensors[name] = {"dims": dims, "type_id": ttype,
                                  "type": GGML_TYPES.get(ttype, f"TYPE_{ttype}"), "offset": offset}
        by_off = sorted(self.tensors.values(), key=lambda t: t["offset"])
        for i, t in enumerate(by_off):
            nxt = by_off[i + 1]["offset"] if i + 1 < len(by_off) else (self.size - self.data_start)
            t["nbytes"] = nxt - t["offset"]

    def tensor_bytes(self, name: str) -> bytes:
        t = self.tensors[name]
        with open(self.path, "rb") as f:
            f.seek(self.data_start + t["offset"])
            return f.read(t["nbytes"])


# ---- mainline dequant (ggml-quants.c @ 29b52d398) ----------------------------------------------------------------------

def dequant_q2_0(raw: bytes, n_values: int) -> np.ndarray:
    """dequantize_row_q2_0, line 442: y = ((qs >> 2*(j%4)) & 3 - 1) * d, 64 values per 18-byte block."""
    n_blocks = len(raw) // 18
    if n_blocks * 64 != n_values:
        raise SystemExit(f"q2_0: {len(raw)} bytes are {n_blocks} blocks = {n_blocks * 64} values, expected {n_values}")
    b = np.frombuffer(raw, dtype=np.uint8, count=n_blocks * 18).reshape(n_blocks, 18)
    d = np.frombuffer(b[:, :2].copy().tobytes(), dtype="<f2").astype(np.float32)
    qs = b[:, 2:]
    codes = np.empty((n_blocks, 64), dtype=np.uint8)
    for k in range(4):
        codes[:, k::4] = (qs >> (2 * k)) & 0x03
    return (codes.astype(np.int8) - 1).astype(np.float32) * d[:, None]


def dequant_q1_0(raw: bytes, n_values: int) -> np.ndarray:
    """dequantize_row_q1_0, line 422: y = bit ? +d : -d, 128 values per 18-byte block."""
    n_blocks = len(raw) // 18
    if n_blocks * 128 != n_values:
        raise SystemExit(f"q1_0: {len(raw)} bytes are {n_blocks} blocks = {n_blocks * 128} values, expected {n_values}")
    b = np.frombuffer(raw, dtype=np.uint8, count=n_blocks * 18).reshape(n_blocks, 18)
    d = np.frombuffer(b[:, :2].copy().tobytes(), dtype="<f2").astype(np.float32)
    qs = b[:, 2:]  # 16 bytes = 128 bits, bit j from qs[j//8] >> (j%8)
    bits = ((qs[:, :, None] >> np.arange(8, dtype=np.uint8)) & 1).reshape(n_blocks, 128)
    return np.where(bits.astype(bool), d[:, None], -d[:, None]).astype(np.float32)


def dequant_mainline(raw: bytes, type_name: str, n_values: int) -> np.ndarray:
    if type_name == "Q2_0":
        return dequant_q2_0(raw, n_values)
    if type_name == "Q1_0":
        return dequant_q1_0(raw, n_values)
    raise SystemExit(f"no mainline dequant for {type_name}")


def dequant_q8_0(raw: bytes, n_values: int) -> np.ndarray:
    """The Q8_0 counterpart (for error metrics): y = round-to-int8 code * fp16 scale, 32 per 34-byte block."""
    n_blocks = len(raw) // 34
    if n_blocks * 32 != n_values:
        raise SystemExit(f"q8_0: {len(raw)} bytes are {n_blocks * 32} values, expected {n_values}")
    b = np.frombuffer(raw, dtype=np.uint8, count=n_blocks * 34).reshape(n_blocks, 34)
    d = np.frombuffer(b[:, :2].copy().tobytes(), dtype="<f2").astype(np.float32)
    q = np.frombuffer(b[:, 2:].copy().tobytes(), dtype=np.int8).reshape(n_blocks, 32)
    return q.astype(np.float32) * d[:, None]


# ---- geometry -----------------------------------------------------------------------------------------------------------

def loop_visits(n_layers: int, start: int, end: int, passes: int) -> list[dict]:
    """basalt src/models/inkling2/pack.cpp loop_visits: the visit table of one token."""
    v = []
    for l in range(start):
        v.append({"layer": l, "pass": 0, "slot": l})
    for p in range(passes):
        for l in range(start, end):
            slot = l if p == 0 else n_layers + (p - 1) * (end - start) + (l - start)
            v.append({"layer": l, "pass": p, "slot": slot})
    for l in range(end, n_layers):
        v.append({"layer": l, "pass": 0, "slot": l})
    return v


def derive_geometry(g: Gguf) -> dict:
    m = g.meta
    if m.get("general.architecture") not in ("inkling2", "inkling2_loop"):   # the ggufs carry the renamed arch since the inkling2mini wave
        raise SystemExit(f"general.architecture is {m.get('general.architecture')!r}, not 'inkling2'")
    layers = sorted({int(n.split(".")[1]) for n in g.tensors if n.startswith("blk.")})
    n_layers = len(layers)
    if layers != list(range(n_layers)):
        raise SystemExit(f"blk.* groups are not 0..N: {layers}")
    start = int(m["inkling2_loop.loop.core_start"])
    end = int(m["inkling2_loop.loop.core_end"])
    passes = int(m["inkling2_loop.num_loops"])
    visits = loop_visits(n_layers, start, end, passes)
    if len(visits) != int(m["inkling2_loop.block_count"]):
        raise SystemExit(f"visit table has {len(visits)} entries, block_count says {m['inkling2_loop.block_count']}")
    pattern = m["inkling2_loop.attention.sliding_window_pattern"]
    if len(pattern) != len(visits):
        raise SystemExit(f"sliding_window_pattern has {len(pattern)} entries, visits {len(visits)}")
    swa, full_layers = [], []
    for l in range(n_layers):
        mine = [pattern[i] for i, v in enumerate(visits) if v["layer"] == l]
        if len(set(mine)) != 1:
            raise SystemExit(f"layer {l}: sliding_window_pattern disagrees across its visits {mine}")
        swa.append(bool(mine[0]))
        if not mine[0]:
            full_layers.append(l)
    return {
        "n_layers": n_layers, "loop_start": start, "loop_end": end, "loop_passes": passes,
        "visits": visits, "swa_per_layer": swa, "full_attention_layers": full_layers,
        "n_embd": int(m["inkling2_loop.embedding_length"]),
        "n_ff_exp": int(m["inkling2_loop.expert_feed_forward_length"]),
        "n_expert": int(m["inkling2_loop.expert_count"]),
        "n_expert_used": int(m["inkling2_loop.expert_used_count"]),
    }


# ---- experts ------------------------------------------------------------------------------------------------------------

def expert_plan(g: Gguf, geo: dict, layer: int) -> dict:
    """The expert tensors of one layer: types, per-expert bytes, and the sidecar scales."""
    p = f"blk.{layer}."
    gu = g.tensors[p + "ffn_gate_up_exps.weight"]
    dn = g.tensors[p + "ffn_down_exps.weight"]
    n_expert = geo["n_expert"]
    out = {"layer": layer, "gu": gu, "dn": dn, "scales": {}}
    for role, t in (("gu", gu), ("down", dn)):
        dims, ty = t["dims"], t["type"]
        if len(dims) != 3 or dims[2] != n_expert:
            raise SystemExit(f"{p}ffn_{role}_exps.weight: dims {dims} are not [.., .., {n_expert}]")
        per = t["nbytes"] // n_expert
        if t["nbytes"] % n_expert:
            raise SystemExit(f"{p}ffn_{role}_exps.weight: {t['nbytes']} bytes do not divide by {n_expert}")
        if ty in GEOMETRY:
            qk, ts = GEOMETRY[ty]
            ne0, ne1 = dims[0], dims[1]
            if ne0 * ne1 % qk or ne0 * ne1 // qk * ts != per:
                raise SystemExit(f"{p}ffn_{role}_exps.weight: {per} bytes/expert do not match {ty} geometry")
        out[role + "_per_expert"] = per
    for role in ("gate_up", "down"):
        name = p + f"ffn_{role}_exps.scale"
        if name in g.tensors:
            t = g.tensors[name]
            if t["type"] != "F32" or t["dims"] != [n_expert]:
                raise SystemExit(f"{name}: expected F32 [{n_expert}], got {t['type']} {t['dims']}")
            out["scales"][role] = g.tensor_bytes(name)
    return out


def write_experts(g: Gguf, geo: dict, out: pathlib.Path, layers: list[int], log,
                  soa: bool = True, keep_f32: bool = False) -> tuple[dict, list[dict]]:
    """Write experts.bin + native_experts.txt; returns (files manifest part, conversion records)."""
    n_expert = geo["n_expert"]
    path = out / "experts.bin"
    lines = ["# inkling2 experts v2: layer gu_type d_type offset blob_bytes gu_bytes down_bytes gu_layout",
             "# blob = [gate_up | down | 16-byte tail {s_gu, s_gu, s_down, 0.0} f32le]; gate_up rows"
             " 0..%d gate, %d..%d up (paired by row stride %d, not interleaved)"
             % (geo["n_ff_exp"] - 1, geo["n_ff_exp"], 2 * geo["n_ff_exp"] - 1, geo["n_ff_exp"]),
             "# gu_layout soa = the kernel-spec three-plane form (see meta.json expert_layout.soa), raw = GGUF bytes;"
             " d_type 8 = the Q8_0 requant, 0 = F32 (mainline Q1_0/Q2_0 dequant); scales are never folded in"]
    conversions, files, soa_meta = [], {}, {}
    h = hashlib.sha256()
    written = 0
    t0 = time.time()
    with open(path, "wb") as f:
        for layer in layers:
            plan = expert_plan(g, geo, layer)
            gu, dn = plan["gu"], plan["dn"]
            gu_name = f"blk.{layer}.ffn_gate_up_exps.weight"
            dn_name = f"blk.{layer}.ffn_down_exps.weight"
            gu_per_raw, dn_per_raw = plan["gu_per_expert"], plan["down_per_expert"]
            gu_raw = g.tensor_bytes(gu_name) if gu["type"] not in DEQUANT_TO_F32 else None
            dn_raw = g.tensor_bytes(dn_name) if dn["type"] not in DEQUANT_TO_F32 else None
            if dn_raw is not None and dn["type"] == "NVFP4":
                validate_nvfp4_ue4m3(dn_raw, dn_name)
            dn_f32 = dn_q8 = None
            dn_dst = dn["type"]
            dn_per = dn_per_raw
            if dn["type"] in DEQUANT_TO_F32:
                raw = g.tensor_bytes(dn_name)
                f32 = dequant_mainline(raw, dn["type"], dn["dims"][0] * dn["dims"][1] * n_expert)
                f32 = f32.reshape(n_expert, -1)
                if keep_f32:
                    dn_f32, dn_per = f32, f32.nbytes // n_expert
                    dst_type, method, exact, err = "F32", f"mainline dequantize_row_{dn['type'].lower()}", True, 0.0
                else:
                    q8_blobs, err = [], 0.0
                    for e in range(n_expert):
                        blob_q = quantize_q8_0(f32[e])
                        q8_blobs.append(blob_q)
                        back = dequant_q8_0(blob_q, len(blob_q) // 34 * 32).reshape(-1)
                        err = max(err, float(np.max(np.abs(f32[e].astype(np.float64) - back.astype(np.float64)))))
                    q8 = np.frombuffer(b"".join(q8_blobs), dtype=np.uint8).reshape(n_expert, -1)
                    dn_q8, dn_per = q8, q8[0].nbytes
                    dst_type = "Q8_0"
                    method = f"mainline dequantize_row_{dn['type'].lower()} + ggml quantize_row_q8_0_ref"
                    exact = False
                dn_dst = dst_type
                conversions.append({
                    "layer": layer, "tensor": dn_name, "src_type": dn["type"], "dst_type": dst_type,
                    "method": method, "reference": "llama.cpp 29b52d398 ggml/src/ggml-quants.c",
                    "exact": exact, "max_abs_error_vs_f32": err, "scale_sidecar_folded_in": False,
                    "src_bytes": len(raw), "dst_bytes": int(dn_per * n_expert),
                })
            if gu["type"] in DEQUANT_TO_F32:  # not seen in any UD file so far; handled for completeness
                raise SystemExit(f"blk.{layer}: gate_up is {gu['type']} - Q1_0/Q2_0 gate_up has no path yet")
            # gate_up: SoA planes (default) or raw
            gu_layout = "raw"
            gu_per = gu_per_raw
            if soa and gu["type"] in SOA_PLANES:
                rows, k = gu["dims"][1], gu["dims"][0]
                qk, _ = GEOMETRY[gu["type"]]
                lay_ = soa_layout(gu["type"], rows * (k // qk))
                gu_per = lay_["total"]
                soa_meta[f"{gu['type']}@{rows}x{k}"] = lay_
                gu_layout = "soa"
            def sidecar(role: str) -> np.ndarray:
                raw_s = plan["scales"].get(role)
                if raw_s is None:
                    return np.ones(n_expert, dtype="<f4")
                return np.frombuffer(raw_s, dtype="<f4")

            s_gu, s_dn = sidecar("gate_up"), sidecar("down")
            blob_bytes = gu_per + dn_per + 16
            lines.append("%d %d %d %d %d %d %d %s"
                         % (layer, gu["type_id"], 0 if dn_f32 is not None else 8 if dn_q8 is not None else dn["type_id"],
                            written, blob_bytes, gu_per, dn_per, gu_layout))
            tail = np.empty((n_expert, 4), dtype="<f4")
            tail[:, 0] = s_gu
            tail[:, 1] = s_gu
            tail[:, 2] = s_dn
            tail[:, 3] = 0.0
            for e in range(n_expert):
                blob = bytearray(soa_repack(gu_raw[e * gu_per_raw:(e + 1) * gu_per_raw], lay_)
                                 if gu_layout == "soa" else gu_raw[e * gu_per_raw:(e + 1) * gu_per_raw])
                if dn_f32 is not None:
                    blob += dn_f32[e].tobytes()
                elif dn_q8 is not None:
                    blob += dn_q8[e].tobytes()
                else:
                    blob += dn_raw[e * dn_per_raw:(e + 1) * dn_per_raw]
                blob += tail[e].tobytes()
                f.write(blob)
                h.update(blob)
            written += blob_bytes * n_expert
            log(f"  blk.{layer:2d}: gate_up {gu['type']:7s} {'soa' if gu_layout == 'soa' else 'raw':3s}"
                f" ({gu_per} B/e) + down "
                f"{(dn_dst + '<- ' + dn['type']) if dn_f32 is not None or dn_q8 is not None else dn['type']:14s}"
                f" ({dn_per} B/e) -> blob {blob_bytes} B x {n_expert}")
    files["experts.bin"] = {"bytes": written, "sha256": h.hexdigest()}
    (out / "native_experts.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return files, conversions, soa_meta


# ---- dense tensors -------------------------------------------------------------------------------------------------------

def write_dense(g: Gguf, out: pathlib.Path, expert_names: set[str], layers: list[int], log) -> dict:
    """Every non-expert tensor of the kept layers and the globals, byte for byte, plus index.txt."""
    keep = []
    for name in g.tensors:
        if name in expert_names:
            continue
        if name.startswith("blk."):
            if int(name.split(".")[1]) in layers:
                keep.append(name)
        else:
            keep.append(name)
    keep.sort(key=lambda n: (n.startswith("blk."), n))
    path = out / "dense.bin"
    rows, files, h = [], {}, hashlib.sha256()
    written = 0
    with open(path, "wb") as f:
        for name in keep:
            t = g.tensors[name]
            data = g.tensor_bytes(name)
            f.write(data)
            h.update(data)
            rows.append([name, "1", "0", str(t["offset"]), str(len(data)), str(written), str(len(data))]
                       + [str(d) for d in t["dims"]])
            written += len(data)
    files["dense.bin"] = {"bytes": written, "sha256": h.hexdigest()}
    with open(out / "index.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write("# name file kind src_off src_bytes dst_off dst_bytes ne0 [ne1 [ne2]]\n")
        for r in rows:
            f.write(" ".join(r) + "\n")
    log(f"dense.bin: {len(rows)} tensors, {written / 2**20:.2f} MiB")
    return files


# ---- census verification -------------------------------------------------------------------------------------------------

CENSUS_LINE = re.compile(r"^\s+(\S+)\s+\|\s+(\S+)\s+\|\s+shape=\[([^\]]*)\]\s+\|\s+([\d.]+) MiB")
CENSUS_TOTAL = re.compile(r"^=== GGUF AUDIT: .*, (\d+) Tensoren\)? ===")
CENSUS_TYPE = re.compile(r"^\s+(\S+)\s+\|\s+(\d+) Tensoren\s+\|\s+([\d.]+) MiB")
# the census files were written before type 41/42 were identified (quant-checks.md §1); they carry the
# raw labels for what ggml calls Q1_0 / Q2_0 (and mainline's F8_E4M3).
CENSUS_TYPE_ALIAS = {"TYPE_42": "Q2_0", "TYPE_41": "Q1_0", "TYPE_43": "F8_E4M3"}


def parse_census(path: pathlib.Path) -> dict:
    """(total, histogram, inventory): the header's tensor count, the per-type histogram, and every
    tensor the census lists (its block sections are representative, not exhaustive)."""
    inv, hist, block, total = {}, {}, None, None
    section = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        m = CENSUS_TOTAL.match(line)
        if m:
            total = int(m.group(1))
            continue
        m = re.match(r"^--- (\d+)\.", line)
        if m:
            section = int(m.group(1))
            continue
        m = CENSUS_TYPE.match(line)
        if m and section == 2:   # the per-type histogram (section 3's categories share the format)
            hist[CENSUS_TYPE_ALIAS.get(m.group(1), m.group(1))] = (int(m.group(2)), float(m.group(3)))
            continue
        m = re.match(r"\s+Block blk\.(\d+)", line)
        if m:
            block = int(m.group(1))
            continue
        m = CENSUS_LINE.match(line)
        if not m:
            continue
        name, ty, shape, mib = m.group(1), m.group(2), m.group(3), float(m.group(4))
        if name.startswith("."):
            if block is None:
                raise SystemExit(f"{path}: tensor {name} before any block header")
            name = f"blk.{block}{name}"
        inv[name] = (CENSUS_TYPE_ALIAS.get(ty, ty), [int(x) for x in shape.split(",")], mib)
    return {"total": total, "histogram": hist, "inventory": inv}


def verify_against_census(census: dict, manifest_tensors: list[dict]) -> list[str]:
    """Three checks: the header's total, the per-type histogram, and every listed tensor in detail."""
    ours = {t["name"]: t for t in manifest_tensors}
    hist, errs = {}, []
    for t in manifest_tensors:
        n, b = hist.get(t["type"], (0, 0.0))
        hist[t["type"]] = (n + 1, b + t["bytes"])
    if census["total"] is not None and len(ours) != census["total"]:
        errs.append(f"tensor count {len(ours)} != census header {census['total']}")
    for ty, (n, mib) in sorted(census["histogram"].items()):
        got = hist.get(ty)
        if got is None:
            errs.append(f"type {ty}: absent from the pack (census {n} tensors)")
            continue
        if got[0] != n:
            errs.append(f"type {ty}: {got[0]} tensors != census {n}")
        if abs(round(got[1] / 2**20, 2) - mib) > 0.011:
            errs.append(f"type {ty}: {got[1] / 2**20:.2f} MiB != census {mib:.2f} MiB")
    for ty in sorted(set(hist) - set(census["histogram"])):
        errs.append(f"type {ty}: {hist[ty][0]} tensors in the pack that the census does not list")
    for name, (ty, dims, mib) in sorted(census["inventory"].items()):
        t = ours.get(name)
        if t is None:
            errs.append(f"census tensor {name} missing from the pack manifest")
            continue
        if t["type"] != ty:
            errs.append(f"{name}: type {t['type']} != census {ty}")
        if list(t["dims"]) != dims:
            errs.append(f"{name}: dims {t['dims']} != census {dims}")
        if abs(round(t["bytes"] / 2**20, 2) - mib) > 0.005:
            errs.append(f"{name}: {t['bytes'] / 2**20:.2f} MiB != census {mib:.2f} MiB")
    return errs


# ---- main ----------------------------------------------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, type=pathlib.Path)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--verify-census", type=pathlib.Path, help="census file to reconcile the manifest against")
    ap.add_argument("--limit-layers", type=int, default=0, help="convert only the first N layers (a debug pack)")
    ap.add_argument("--no-source-sha", action="store_true", help="skip the whole-source sha256 (fast tests)")
    ap.add_argument("--no-soa", action="store_true", help="keep gate_up in the raw GGUF byte layout")
    ap.add_argument("--keep-f32", action="store_true",
                    help="store the Q1_0/Q2_0 down dequant as F32 (the reference form) instead of the Q8_0 requant")
    args = ap.parse_args()

    t0 = time.time()
    log = lambda s: print(s, flush=True)
    log(f"reading {args.gguf.name} ...")
    g = Gguf(args.gguf)
    geo = derive_geometry(g)
    n_layers = geo["n_layers"]
    log(f"GGUF v{g.version}: {len(g.tensors)} tensors, {g.size / 2**30:.2f} GiB; {n_layers} physical layers, "
        f"{len(geo['visits'])} visits, loop {geo['loop_start']}..{geo['loop_end']} x{geo['loop_passes']}, "
        f"full attention on layers {geo['full_attention_layers']}")

    layers = list(range(n_layers)) if args.limit_layers <= 0 else list(range(min(args.limit_layers, n_layers)))
    expert_names = set()
    for l in layers:
        expert_names |= {f"blk.{l}.ffn_gate_up_exps.weight", f"blk.{l}.ffn_down_exps.weight",
                         f"blk.{l}.ffn_gate_up_exps.scale", f"blk.{l}.ffn_down_exps.scale"}

    args.out.mkdir(parents=True, exist_ok=True)
    log(f"experts ({len(layers)} layers x {geo['n_expert']} experts) ...")
    exp_files, conversions, soa_meta = write_experts(g, geo, args.out, layers, log,
                                                    soa=not args.no_soa, keep_f32=args.keep_f32)
    log(f"experts.bin: {exp_files['experts.bin']['bytes'] / 2**20:.2f} MiB "
        f"({time.time() - t0:.0f} s so far)")
    dense_files = write_dense(g, args.out, expert_names, layers, log)

    files = {**exp_files, **dense_files}

    # the manifest: every source tensor of the converted scope
    manifest_tensors = []
    for name, t in sorted(g.tensors.items()):
        if name.startswith("blk.") and int(name.split(".")[1]) not in layers:
            continue
        dest = "experts.bin" if name in expert_names else "dense.bin"
        entry = {"name": name, "type_id": t["type_id"], "type": t["type"], "dims": t["dims"],
                 "bytes": t["nbytes"], "dest": dest}
        manifest_tensors.append(entry)
    if not args.no_source_sha:
        log("hashing the source gguf (for provenance) ...")
        h = hashlib.sha256()
        with open(args.gguf, "rb") as f:
            while True:
                chunk = f.read(1 << 24)
                if not chunk:
                    break
                h.update(chunk)
        src_sha = h.hexdigest()
    else:
        src_sha = None

    meta = {
        "schema": 1, "tool": "tools/convert/inkling2_gguf_to_pack.py", "arch": "inkling2",
        "source": {"name": args.gguf.name, "bytes": g.size, "sha256": src_sha, "gguf_version": g.version,
                   "tensor_count": len(g.tensors)},
        "geometry": geo,
        "expert_layout": {
            "blob": "[gate_up | down | 16 B tail {s_gu, s_gu, s_down, 0.0} f32le]",
            "gate_up_rows": f"0..{geo['n_ff_exp'] - 1} gate, {geo['n_ff_exp']}..{2 * geo['n_ff_exp'] - 1} up "
                            f"(contiguous halves, paired by row stride {geo['n_ff_exp']}, not interleaved; "
                            f"llama.cpp build_moe_ffn merged-path views)",
            "gate_up_form": "soa" if not args.no_soa else "raw",
            "soa": soa_meta,
            "scales": "per-expert .scale sidecar values, multiplied on top of the block dequant (llama.cpp "
                      "mul_mat_id *_exps_s semantics); 1.0 when the layer has no sidecar",
            "down_dequant": {"types": sorted(DEQUANT_TO_F32), "applies_to": "down only in the current UD files",
                             "stored_as": "F32" if args.keep_f32 else "Q8_0 (ggml quantize_row_q8_0_ref)",
                             "gate_up": "never dequantized (IQ family as SoA planes, the rest raw)"},
        },
        "gguf_kv": g.meta,
    }
    (args.out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    (args.out / "conversions.json").write_text(json.dumps(
        {"schema": 1, "tool": "tools/convert/inkling2_gguf_to_pack.py", "conversions": conversions},
        indent=1), encoding="utf-8")
    manifest = {
        "schema": 1, "tool": "tools/convert/inkling2_gguf_to_pack.py", "source": meta["source"],
        "scope": {"layers": layers},
        "tensors": manifest_tensors, "files": files,
        "counts": {"tensors": len(manifest_tensors), "experts_bin_blobs": len(layers) * geo["n_expert"]},
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")

    log(f"pack: {len(manifest_tensors)} tensors, experts {files['experts.bin']['bytes'] / 2**20:.2f} MiB, "
        f"dense {files['dense.bin']['bytes'] / 2**20:.2f} MiB, {len(conversions)} dequant conversions, "
        f"{time.time() - t0:.0f} s")

    if args.verify_census:
        census = parse_census(args.verify_census)
        errs = verify_against_census(census, manifest_tensors)
        if errs:
            log(f"CENSUS VERIFY: {len(errs)} mismatches")
            for e in errs[:40]:
                log("  " + e)
            raise SystemExit(1)
        log(f"CENSUS VERIFY: PASS - {census['total']} tensors, {len(census['histogram'])} types, "
            f"{len(census['inventory'])} listed in detail all match {args.verify_census.name}")


if __name__ == "__main__":
    main()

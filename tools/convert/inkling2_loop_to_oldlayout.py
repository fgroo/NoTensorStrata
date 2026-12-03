#!/usr/bin/env python3
"""tools/convert/inkling2_loop_to_oldlayout.py - an `inkling2_loop` GGUF (mainline layout, Unsloth re-upload)
into the `inkling2` layout the engine's pack converter (and the PolyStrata fork binary) read.

    python3 tools/convert/inkling2_loop_to_oldlayout.py --gguf <inkling2_loop.gguf> --out <old-layout.gguf> \\
        [--verify <old-layout reference.gguf>]

Pure binary: the source's metadata and tensor infos are walked by hand, the tensors are stream-copied.
The mapping (verified byte-for-byte on the UD-IQ3_XXS pair, 24.11.):
  - metadata: `inkling2_loop.` -> `inkling2.` with the loop keys under their old names (loop.count ->
    num_loops, loop.start -> loop.core_start, loop.end -> loop.core_end), block_count 24 -> 48 and the
    per-layer arrays 24 -> 48 entries (the old metadata counts the 48 logical visits: 0-23 identity,
    24-35 -> 6-17, 36-47 -> 6-17); general.architecture -> `inkling2`.
  - tensors: the loop controllers renamed (loop_q_ctrl_* -> loop_attn_*, loop_k_ctrl_* -> loop_k_*,
    loop_v_ctrl_* -> loop_v_*, loop_ffn_ctrl_* -> loop_mlp_*; bytes identical), and the per-layer
    `loop_msg_query` [4][E] folded into the two globals `loop_res_query` / `loop_kv_res_query`
    [2*core][E]: global rows (2i, 2i+1) of res = msg rows (0, 3), of kv = msg rows (1, 2) - the stack
    formula of the engine's loader (model.cpp). Everything else passes through byte for byte.
"""
import argparse, struct
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--gguf", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--verify", help="an old-layout reference: compare every tensor after writing")
a = ap.parse_args()

VT_U8, VT_I8, VT_U16, VT_I16, VT_U32, VT_I32, VT_F32, VT_BOOL, VT_STR, VT_ARR, VT_F64, VT_I64, VT_U64 = range(13)
SCALAR_FMT = {VT_U8: "<B", VT_I8: "<b", VT_U16: "<H", VT_I16: "<h", VT_U32: "<I", VT_I32: "<i",
              VT_F32: "<f", VT_BOOL: "<B", VT_F64: "<d", VT_I64: "<q", VT_U64: "<Q"}
SCALAR_SIZE = {VT_U8: 1, VT_I8: 1, VT_U16: 2, VT_I16: 2, VT_U32: 4, VT_I32: 4, VT_F32: 4, VT_BOOL: 1,
               VT_F64: 8, VT_I64: 8, VT_U64: 8}
FMT = SCALAR_SIZE
import gguf
QS = gguf.GGML_QUANT_SIZES                     # the block sizes/typе sizes from the reader itself
GGML_F32 = 30


def rd_u64(fp):
    return struct.unpack("<Q", fp.read(8))[0]


def rd_str(fp):
    n = rd_u64(fp)
    if n > (1 << 30): raise SystemExit(f"rd_str: insane length {n} at file pos {fp.tell() - 8}")
    return fp.read(n)


def walk_kv(fp, count):
    kv = {}
    for _ in range(count):
        k = rd_str(fp).decode("utf-8", "replace")
        (vt,) = struct.unpack("<I", fp.read(4))
        if vt == VT_STR:
            kv[k] = (vt, None, rd_str(fp))
        elif vt == VT_ARR:
            et, cnt = struct.unpack("<IQ", fp.read(12))
            if et == VT_STR:
                kv[k] = (vt, et, [rd_str(fp) for _ in range(cnt)])
            else:
                raw = fp.read(cnt * SCALAR_SIZE[et])
                fmt = "<" + str(cnt) + {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "B",
                                        10: "Q", 11: "q", 12: "d"}[et]
                kv[k] = (vt, et, list(struct.unpack(fmt, raw)))
        else:
            raw = fp.read(SCALAR_SIZE[vt])
            kv[k] = (vt, None, struct.unpack(SCALAR_FMT[vt], raw)[0])
    return kv


def walk_infos(fp, count):
    infos = []
    for _ in range(count):
        name = rd_str(fp).decode("utf-8", "replace")
        nd = struct.unpack("<I", fp.read(4))[0]
        dims = list(struct.unpack(f"<{nd}Q", fp.read(8 * nd)))
        gt, off = struct.unpack("<IQ", fp.read(12))
        infos.append((name, gt, dims, off))
    return infos


src = open(a.gguf, "rb")
assert src.read(4) == b"GGUF"
ver, tc, kvc = struct.unpack("<IQQ", src.read(20))
meta = walk_kv(src, kvc)
infos = walk_infos(src, tc)
pos = src.tell()
data_base = (pos + 31) // 32 * 32                    # the GGUF data section starts aligned after the infos

# ---- metadata transform ----
ALIAS = {"loop.count": "num_loops", "loop.start": "loop.core_start", "loop.end": "loop.core_end"}
BC_NEW = int(meta["inkling2_loop.block_count"][2])
BC_OLD = 2 * BC_NEW
core = int(meta["inkling2_loop.loop.end"][2]) - int(meta["inkling2_loop.loop.start"][2])


def expand_visits(seq):
    out = list(seq[:BC_NEW])
    for i in range(core): out.append(seq[BC_NEW - core + i])
    for i in range(core): out.append(seq[BC_NEW - core + i])
    return out


out_meta = {}
for k, (vt, et, v) in meta.items():
    if k.startswith("GGUF."): continue
    if k == "general.architecture":
        out_meta[k] = (VT_STR, None, "inkling2"); continue
    if k.startswith("inkling2_loop."):
        suffix = k.split(".", 1)[1]
        name = "inkling2." + ALIAS.get(suffix, suffix)
        if suffix == "block_count":
            out_meta[name] = (VT_U32, None, BC_OLD)
        elif vt == VT_ARR and len(v) == BC_NEW:
            out_meta[name] = (vt, et, expand_visits(v))
        else:
            out_meta[name] = (vt, et, v)
        continue
    out_meta[k] = (vt, et, v)

# ---- tensors ----
def rename(n):
    for pre, old in (("loop_q_ctrl_", "loop_attn_"), ("loop_k_ctrl_", "loop_k_"),
                     ("loop_v_ctrl_", "loop_v_"), ("loop_ffn_ctrl_", "loop_mlp_")):
        if f".{pre}" in n: return n.replace(f".{pre}", f".{old}")
    return n


msg = {}
plan = []                                       # (name, gt, dims, src_abs_off, raw)
for name, gt, dims, off in infos:
    if ".loop_msg_query" in name:
        L = int(name.split(".")[1])
        src.seek(data_base + off)
        msg[L] = src.read(4 * 4 * dims[0])      # [4][ne0] f32: the whole tensor
        continue
    # the re-upload stores the conv/sink tensors as BF16; the old layout's pack loader wants F32 rows
    if gt == 30 and len(dims) == 2:
        src.seek(data_base + off)
        raw = src.read(dims[0] * dims[1] * 2)
        import numpy as np
        wide = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
        plan.append((rename(name), 0, dims, None, wide.astype('<f4').tobytes()))
        continue
    plan.append((rename(name), gt, dims, data_base + off, None))
if not msg: raise SystemExit("no loop_msg_query tensors found")
E = len(msg[min(msg)]) // 16               # [4][E] f32
res_q = bytearray(); kv_q = bytearray()
row = E * 4
for i in range(core):
    m = msg[6 + i]
    res_q += m[0:row] + m[3 * row:4 * row]
    kv_q += m[row:2 * row] + m[2 * row:3 * row]
plan.append(("loop_res_query.weight", 0, [E, 2 * core], None, bytes(res_q)))   # GGML_TYPE_F32
plan.append(("loop_kv_res_query.weight", 0, [E, 2 * core], None, bytes(kv_q)))


def nbytes(gt, dims):
    blck, tsz = QS.get(gt, (1, 4))
    if blck > 1:
        row = (dims[0] + blck - 1) // blck * tsz
        r = row
        for d in dims[1:]: r *= d
        return r
    r = 4
    for d in dims: r *= d
    return r


sizes = [nbytes(gt, dims) for _, gt, dims, _, _ in plan]
offs = []
cur = 0
for sz in sizes:
    offs.append(cur); cur += sz
    cur = (cur + 31) // 32 * 32

# ---- write ----
def w_str(b):
    if isinstance(b, str): b = b.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


out = bytearray()
out += b"GGUF" + struct.pack("<IQQ", 3, len(plan), len(out_meta))
for k, (vt, et, v) in out_meta.items():
    out += w_str(k) + struct.pack("<I", vt)
    if vt == VT_STR:
        out += w_str(v)
    elif vt == VT_BOOL:
        out += struct.pack("<B", 1 if v else 0)
    elif vt == VT_ARR:
        out += struct.pack("<IQ", et, len(v))
        if et == VT_STR:
            for e in v: out += w_str(e)
        else:
            fmt = "<" + str(len(v)) + {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "B",
                                       10: "Q", 11: "q", 12: "d"}[et]
            vv = [int(x) if et not in (VT_F32, VT_F64) else float(x) for x in v]
            out += struct.pack(fmt, *vv)
    else:
        out += struct.pack(SCALAR_FMT[vt], v)
info_start = len(out)
for (name, gt, dims, _, _), off in zip(plan, offs):
    out += w_str(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims) \
        + struct.pack("<IQ", gt, off)
while len(out) % 32: out += b"\0"
out += out[len(out):]                            # no-op
data_start_expected = len(out)
my_data = bytearray()
for (name, gt, dims, src_abs, raw), off in zip(plan, offs):
    chunk = raw if raw is not None else b""
    if raw is None:
        src.seek(src_abs)
        chunk = src.read(sizes[-1] if False else nbytes(gt, dims))
    my_data += chunk
    while len(my_data) % 32: my_data += b"\0"
out += my_data
open(a.out, "wb").write(bytes(out))
print(f"wrote {a.out}: {len(plan)} tensors ({len(out)/2**30:.2f} GiB), {len(out_meta)} keys "
      f"(block_count {BC_OLD}, {core} core layers, msg queries folded)")


if a.verify:
    # manual walk of the reference: the gguf-package reader cannot reshape these UD expert tensors
    fr = open(a.verify, "rb")
    assert fr.read(4) == b"GGUF"
    _, tc2, kvc2 = struct.unpack("<IQQ", fr.read(20))
    walk_kv(fr, kvc2)
    ref_infos = walk_infos(fr, tc2)
    fr.seek(0, 2); ref_size = fr.tell()
    ref_base = min(off for _, _, _, off in ref_infos)
    fr.seek(0); refd = fr.read(ref_size)
    # the reference's data base: its infos end, aligned
    fr.seek(0)
    fr.read(4); struct.unpack("<IQQ", fr.read(20))
    walk_kv(fr, kvc2)
    ref_infos = walk_infos(fr, tc2)
    ref_data_base = (fr.tell() + 31) // 32 * 32
    fr.seek(0); refd = fr.read(ref_size)
    # my data base: after my infos
    mine = open(a.out, "rb")
    mine.seek(0, 2); my_size = mine.tell()
    mi = open(a.out, "rb")
    assert mi.read(4) == b"GGUF"
    _, tc3, kvc3 = struct.unpack("<IQQ", mi.read(20))
    walk_kv(mi, kvc3)
    walk_infos(mi, tc3)
    my_data_base = (mi.tell() + 31) // 32 * 32
    mine.seek(0); my = mine.read(my_size)
    my_names = {pn for pn, _, _, _, _ in plan}
    bad = 0; checked = 0
    for nm, gt, dims, off in ref_infos:
        if nm not in my_names: continue
        n = nbytes(gt, dims)
        r = refd[ref_data_base + off: ref_data_base + off + n]
        my_off = None
        cur2 = 0
        for (pn, gt2, dims2, src_abs, raw) in plan:
            sz = len(raw) if raw is not None else nbytes(gt2, dims2)
            if pn == nm: my_off = cur2; break
            cur2 += (sz + 31) // 32 * 32
        m = my[my_data_base + my_off: my_data_base + my_off + n]
        checked += 1
        if m != r:
            bad += 1
            if bad <= 5: print(f"  differs: {nm}")
    print(f"verify vs {a.verify}: {checked} same-named tensors, {bad} differ"
          + (" (byte-identical)" if bad == 0 else ""))

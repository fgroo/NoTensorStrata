#!/usr/bin/env python3
"""tools/convert/inkling2_pack_to_oldlayout_gguf.py - write the OLD-layout GGUF (arch `inkling2`) back out of a
raw-layout pack, for readers that predate the `inkling2_loop` re-upload (the PolyStrata fork's engine).

    python3 tools/convert/inkling2_pack_to_oldlayout_gguf.py --pack ./models/inkling2-packs/UD-IQ3_XXS-raw \\
        --types-from <the re-uploaded inkling2_loop GGUF> --out /path/Inkling-2-Mini-UD-IQ3_XXS-oldlayout.gguf

The pack keeps every tensor's bytes (dense.bin passthrough, experts.bin blobs in the GGUF byte order with the
per-expert scales in the 16-byte tails) and the original key/value set (meta.json `gguf_kv`). What the pack
does not keep is the VALUE TYPES of the keys and the order of the tensors: the types come from the re-uploaded
file where the key exists under `inkling2_loop.` (the same writer), else from the Python type; tensors are
written in the pack's order (readers look them up by name). The scale tensors are written where the pack's
tails are not all 1.0 (the pack stores 1.0 for a layer without a sidecar). With --verify-against, every tensor
the re-uploaded file holds under the same name is compared byte for byte after writing.
"""
import argparse, json, struct, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--pack", required=True, type=Path)
ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--types-from", type=Path, help="the inkling2_loop GGUF (value types of the keys)")
ap.add_argument("--verify-against", type=Path, help="compare same-named tensors byte for byte")
a = ap.parse_args()

U8, I8, U16, I16, U32, I32, F32, BOOL, STR, ARR, F64, I64, U64 = range(13)
PY_INT = {U8: 'B', I8: 'b', U16: 'H', I16: 'h', U32: 'I', I32: 'i', F64: 'd', I64: 'q', U64: 'Q'}
FMT = {U8: 1, I8: 1, U16: 2, I16: 2, U32: 4, I32: 4, F32: 4, BOOL: 1, F64: 8, I64: 8, U64: 8}
ALIGN = 32


def s_bytes(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


types = {}
if a.types_from:
    import gguf
    rd = gguf.GGUFReader(path=str(a.types_from))
    for k, f in rd.fields.items():
        types[k] = [int(t) for t in f.types]

meta = json.load(open(a.pack / "meta.json"))
kv = meta["gguf_kv"]
assert meta["arch"] == "inkling2", meta["arch"]
ALIAS = {"num_loops": "loop.count", "loop.core_start": "loop.start", "loop.core_end": "loop.end"}


def key_types(key, val):
    """(value type, element type) for a key: the re-uploaded file's where it has the key."""
    suffix = key.split(".", 1)[1] if key.startswith("inkling2.") else None
    loop = ([f"inkling2_loop.{suffix}"] + ([f"inkling2_loop.{ALIAS[suffix]}"] if suffix in ALIAS else [])) if suffix else []
    for cand in loop + [key]:
        if cand in types:
            t = types[cand]
            return t[0], (t[1] if len(t) > 1 else None)
    if isinstance(val, bool): return BOOL, None
    if isinstance(val, int): return U32, None
    if isinstance(val, float): return F32, None
    if isinstance(val, str): return STR, None
    if isinstance(val, list):
        e = val[0]
        return ARR, (BOOL if isinstance(e, bool) else U32 if isinstance(e, int) else F32 if isinstance(e, float) else STR)
    raise SystemExit(f"{key}: unknown value type")


out = bytearray()
out += b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv))          # magic, version, tensor count (patched below), key count
for k, v in kv.items():
    vt, et = key_types(k, v)
    out += s_bytes(k) + struct.pack("<I", vt)
    if vt == STR:
        out += s_bytes(v)
    elif vt == BOOL:
        out += struct.pack("<B", 1 if v else 0)
    elif vt == ARR:
        out += struct.pack("<IQ", et, len(v))
        if et == STR:
            for e in v: out += s_bytes(e)
        elif et == BOOL:
            out += struct.pack(f"<{len(v)}B", *[1 if e else 0 for e in v])
        else:
            out += struct.pack(f"<{len(v)}{PY_INT[et] if et in PY_INT else 'f'}", *[int(e) if et in PY_INT else float(e) for e in v])
    else:
        out += struct.pack(f"<{PY_INT.get(vt, 'f')}", v)

tensors = []                                                  # (name, gtype, dims, bytes)
man = {t["name"]: t for t in json.load(open(a.pack / "manifest.json"))["tensors"]}
dense = open(a.pack / "dense.bin", "rb").read()
for l in open(a.pack / "index.txt"):
    if not l.strip() or l.startswith("#"): continue
    p = l.split()
    name, src_bytes, dst_off, dst_bytes = p[0], int(p[4]), int(p[5]), int(p[6])
    dims = [int(x) for x in p[7:]]
    assert src_bytes == dst_bytes, name
    m = man[name]
    assert m["dims"] == dims, (name, m["dims"], dims)
    tensors.append((name, m["type_id"], dims, dense[dst_off:dst_off + dst_bytes]))

experts = open(a.pack / "experts.bin", "rb").read()
rows = [l.split() for l in open(a.pack / "native_experts.txt") if l.strip() and not l.startswith("#")]
n_exp, n_e, n_ff = meta["geometry"]["n_expert"], meta["geometry"]["n_embd"], meta["geometry"]["n_ff_exp"]
import struct as _s
for r in rows:
    L, gu, d, off, blob, gb, db = map(int, r[:7])
    assert r[7] == "raw", r
    gu_all, d_all = bytearray(), bytearray()
    s_gu, s_d = [], []
    for e in range(n_exp):
        base = off + e * blob
        gu_all += experts[base:base + gb]
        d_all += experts[base + gb:base + gb + db]
        t = _s.unpack("<4f", experts[base + gb + db:base + gb + db + 16])
        s_gu.append(t[0]); s_d.append(t[2])
    assert len(gu_all) == gb * n_exp and len(d_all) == db * n_exp
    has_scales = any(x != 1.0 for x in s_gu + s_d)
    if has_scales:
        tensors.append((f"blk.{L}.ffn_gate_up_exps.scale", 0, [n_exp], _s.pack(f"<{n_exp}f", *s_gu)))
    tensors.append((f"blk.{L}.ffn_gate_up_exps.weight", gu, [2 * n_ff, n_e, n_exp], bytes(gu_all)))
    if has_scales:
        tensors.append((f"blk.{L}.ffn_down_exps.scale", 0, [n_exp], _s.pack(f"<{n_exp}f", *s_d)))
    # [n_ff a row, n_embd rows, an expert a slab]: the loader checks this shape (it reports it in GGUF order)
    tensors.append((f"blk.{L}.ffn_down_exps.weight", d, [n_ff, n_e, n_exp], bytes(d_all)))

struct.pack_into("<Q", out, 8, len(tensors))                  # the header's tensor count
for name, gt, dims, data in tensors:
    out += s_bytes(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", gt, 0)
while len(out) % ALIGN: out += b"\0"
offs = []
for i, (name, gt, dims, data) in enumerate(tensors):
    offs.append(len(out))
    out += data
    while len(out) % ALIGN: out += b"\0"
# patch the offsets: each tensor info is name + n_dims + dims + type + offset; walk them again
pos = 24
for _ in kv:                                                  # skip the key/values by parsing them
    (n,) = struct.unpack_from("<Q", out, pos); pos += 8 + n
    (vt,) = struct.unpack_from("<I", out, pos); pos += 4
    if vt == STR:
        (n,) = struct.unpack_from("<Q", out, pos); pos += 8 + n
    elif vt == ARR:
        et, cnt = struct.unpack_from("<IQ", out, pos); pos += 12
        if et == STR:
            for _e in range(cnt):
                (n,) = struct.unpack_from("<Q", out, pos); pos += 8 + n
        else:
            pos += cnt * FMT[et]
    else:
        pos += FMT[vt]
for o in offs:
    (n,) = struct.unpack_from("<Q", out, pos); pos += 8 + n
    (nd,) = struct.unpack_from("<I", out, pos); pos += 4 + 8 * nd + 4
    struct.pack_into("<Q", out, pos, o - offs[0]); pos += 8     # GGUF: the offset counts from the data section's start
assert pos + 0 <= len(out) and (pos + ALIGN - 1) // ALIGN * ALIGN == offs[0], (pos, offs[0])

a.out.write_bytes(bytes(out))
tot = sum(len(t[3]) for t in tensors)
print(f"wrote {a.out}: {len(tensors)} tensors ({len(out) / 2**30:.2f} GiB, {tot / 2**30:.2f} GiB of tensor data), {len(kv)} keys")

if a.verify_against:
    import gguf, numpy as np
    rd = gguf.GGUFReader(path=str(a.verify_against))
    back = {t.name: bytes(t.data.tobytes()) for t in gguf.GGUFReader(path=str(a.out)).tensors}   # the FILE, not the arrays
    assert len(back) == len(tensors), (len(back), len(tensors))
    common = [t for t in rd.tensors if t.name in back]
    bad = [t.name for t in common if bytes(t.data.tobytes()) != back[t.name]]
    print(f"verify: {len(common)} same-named tensors against {a.verify_against.name}, {len(bad)} differ"
          + (f": {bad[:6]}" if bad else " (all byte-identical)"))
    sys.exit(1 if bad else 0)

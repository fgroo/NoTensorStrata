#!/usr/bin/env python3
"""tools/convert/inkling2_pack_soa_to_raw.py - an Inkling-2 pack's expert gate_up planes back into GGUF blocks.

    python3 tools/convert/inkling2_pack_soa_to_raw.py --src /path/UD-quant --out /path/UD-quant-raw

The engine's expert kernels read raw GGUF blocks ([d | qs | aux] per 256-value block); the first packs kept
gate_up as three planes per expert (qs, aux, d; M1b, kernel-spec-iq3xxs-rdna2.md). The repack is a permutation
of each block's bytes, nothing else: experts.bin is rewritten, native_experts.txt says raw, meta.json's
expert_layout.gate_up_form is raw; the other files are copied. GPU not needed. Needs numpy.
"""
import argparse
import json
import pathlib
import shutil

import numpy as np

# type -> (qs bytes, aux bytes) per 256-value block; the fp16 d is 2 bytes (M1b layout table)
PLANES = {16: (64, 0), 17: (64, 8), 18: (64, 32), 19: (32, 16), 22: (64, 16)}


def align64(n: int) -> int:
    return (n + 63) & ~63


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=pathlib.Path)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} exists")
    meta = json.load(open(a.src / "meta.json"))
    if meta["expert_layout"]["gate_up_form"] != "soa":
        raise SystemExit(f"{a.src} is not a soa pack ({meta['expert_layout']['gate_up_form']})")
    a.out.mkdir(parents=True)
    for name in ("dense.bin", "index.txt", "manifest.json", "conversions.json"):
        if (a.src / name).exists():
            shutil.copy2(a.src / name, a.out / name)
    src = np.memmap(a.src / "experts.bin", dtype=np.uint8, mode="r")
    records = []
    with open(a.out / "native_experts.txt", "w") as nf:
        for line in open(a.src / "native_experts.txt"):
            if line.startswith("#"):
                nf.write(line.replace("soa | raw", "raw").replace("gu_layout soa =", "gu_layout raw = (converted from soa); soa ="))
                continue
            f = line.split()
            layer, gu_type, d_type, offset, blob_bytes, gu_bytes, down_bytes = int(f[0]), int(f[1]), int(f[2]), int(f[3]), int(f[4]), int(f[5]), int(f[6])
            records.append((layer, gu_type, d_type, offset, blob_bytes, gu_bytes, down_bytes))
            f[7] = "raw"
            nf.write(" ".join(f) + "\n")
    total = int(records[-1][3]) + 128 * records[-1][4]
    out = np.memmap(a.out / "experts.bin", dtype=np.uint8, mode="w+", shape=(total,))
    out[:] = src[:]
    for layer, gu_type, d_type, offset, blob_bytes, gu_bytes, down_bytes in records:
        qs_b, aux_b = PLANES[gu_type]
        bb = 2 + qs_b + aux_b
        if gu_bytes % bb:
            raise SystemExit(f"layer {layer}: gu_bytes {gu_bytes} is not a multiple of the {bb}-byte block")
        n = gu_bytes // bb
        off_aux, off_d = align64(n * qs_b), align64(n * qs_b + n * aux_b)
        if align64(off_d + n * 2) != gu_bytes:
            raise SystemExit(f"layer {layer}: plane geometry does not close on gu_bytes {gu_bytes}")
        for e in range(128):
            base = offset + e * blob_bytes
            soa = np.asarray(src[base:base + gu_bytes])
            d = soa[off_d:off_d + 2 * n].reshape(n, 2)
            qs = soa[:n * qs_b].reshape(n, qs_b)
            aux = soa[off_aux:off_aux + n * aux_b].reshape(n, aux_b)
            out[base:base + gu_bytes] = np.hstack([d, qs, aux]).reshape(-1)
        print(f"  layer {layer:2d}: gate_up type {gu_type}, {n} blocks x {bb} B per expert -> raw", flush=True)
    out.flush()
    meta["expert_layout"]["gate_up_form"] = "raw"
    meta["expert_layout"]["converted_from_soa"] = str(a.src)
    json.dump(meta, open(a.out / "meta.json", "w"))
    print(f"wrote {a.out} (experts.bin {total} bytes)")


if __name__ == "__main__":
    main()

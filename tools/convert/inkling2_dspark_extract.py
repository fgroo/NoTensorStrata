#!/usr/bin/env python3
"""inkling2_dspark_extract.py - Strata M3a: the DSpark drafter's GGUF into a mini-pack.

    python3 tools/convert/inkling2_dspark_extract.py --gguf dspark-Inkling-2-Mini-Q8_0.gguf \
        --out ./models/inkling2-packs/dspark \
        [--verify-census docs/qwen38-rdna2/tensor-census-dspark.txt]

The drafter checkpoint (arch ``dflash``, 318M) holds 54 tensors: 9 globals and 3 dense
Q8_0 layers (15 tensors each). The target's own head and embedding are NOT in this file -
DsparkWeights::finish() takes them from the running target, exactly as Basalt does.

The mini-pack keeps every tensor in its GGUF byte form (Q8_0 stays Q8_0 - the task-20
rule: finish() stays Q8_0, no NVFP4 planes; BF16 stays BF16) and records name, type,
shape, relative offset and sha256 per tensor in manifest.json, plus the dflash.* metadata
(taps [5,23,41,48] - 48 is the final-state marker, not a visit; markov_rank 256; block
size 8; 3 layers). Census verification reconciles count, types, shapes and sizes.

GPU is not needed. Reuses the M1 converter's GGUF reader.
"""
import argparse
import hashlib
import importlib.util
import json
import pathlib
import re
import struct
import sys
import time

import numpy as np


def load_converter_module():
    here = pathlib.Path(__file__).resolve().parent
    src = here / "inkling2_gguf_to_pack.py"
    spec = importlib.util.spec_from_file_location("inkling2_gguf_to_pack", src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TYPE_BYTES_PER_VALUE = {"F32": 4, "BF16": 2, "F16": 2, "Q8_0": 34 / 32}


def ggml_type_bytes(type_name: str, n_values: int) -> int:
    if type_name == "Q8_0":
        return (n_values + 31) // 32 * 34
    if type_name in TYPE_BYTES_PER_VALUE:
        return int(n_values * TYPE_BYTES_PER_VALUE[type_name])
    raise SystemExit(f"unexpected drafter tensor type {type_name}")


def parse_census(path: pathlib.Path) -> dict:
    """tensor-census-dspark.txt -> {name: (type, dims, MiB)}; block sections resolve the leading dot."""
    out = {}
    block = None
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\s*(?:---\s*)?Block (blk\.\d+)", line)
        if m:
            block = m.group(1)
            continue
        m = re.match(r"\s+(\.?[\w.]+)\s*\|\s*(\S+)\s*\|\s*shape=\[([^\]]*)\]\s*\|\s*([\d.]+) MiB", line)
        if not m:
            continue
        name, ttype, dims, mib = m.group(1), m.group(2), m.group(3), float(m.group(4))
        if name.startswith("."):
            if block is None:
                raise SystemExit(f"census: dotted tensor {name} outside a block section")
            name = block + name
        out[name] = (ttype, [int(d.strip()) for d in dims.split(",")], mib)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, type=pathlib.Path)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--verify-census", type=pathlib.Path)
    args = ap.parse_args()

    t0 = time.time()
    conv = load_converter_module()
    log = lambda msg: print(msg, flush=True)

    log(f"reading {args.gguf.name} ...")
    g = conv.Gguf(args.gguf)
    new_head = int(g.meta.get("dflash.has_markov_context", "0")) == 1
    if new_head:
        if len(g.tensors) != 58:
            raise SystemExit(f"expected the markov-context drafter's 58 tensors, found {len(g.tensors)}")
    elif len(g.tensors) != 54:
        raise SystemExit(f"expected the drafter's 54 tensors, found {len(g.tensors)}")

    # Geometry sanity against Basalt's DsparkGeometry and the census verdicts.
    if new_head:
        # the markov-context head carries no dspark.markov_rank/vocab keys: the shapes carry them
        rank, n_vocab = g.tensors["markov_w1.weight"]["dims"]
        geo = {
            "n_layers": int(g.meta["dflash.block_count"]),
            "block_rows": int(g.meta["dflash.block_size"]),
            "markov_rank": rank,
            "width": int(g.meta["dflash.embedding_length"]),
            "n_heads": int(g.meta["dflash.attention.head_count"]),
            "n_kv_heads": int(g.meta["dflash.attention.head_count_kv"]),
            "head_dim": int(g.meta["dflash.attention.key_length"]),
            "taps": list(g.meta["dflash.target_layers"]),
            "n_vocab": n_vocab,
            "softcap": float(g.meta["dflash.final_logit_softcapping"]),
            "rope_theta": float(g.meta["dflash.rope.freq_base"]),
            "swa_window": int(g.meta["dflash.attention.sliding_window"]),
            "has_markov_context": True,
        }
        if (geo["n_layers"], geo["block_rows"], geo["markov_rank"], sorted(geo["taps"])) != (3, 8, 256, [5, 23, 41, 48]):
            raise SystemExit(f"drafter geometry drifted from the verified census: {geo}")
        if g.tensors["markov_w2.weight"]["dims"] != [geo["markov_rank"], geo["n_vocab"]]:
            raise SystemExit("markov_w2 shape disagrees with markov_rank/vocab")
    else:
        geo = {
            "n_layers": int(g.meta["dflash.block_count"]),
            "block_rows": int(g.meta["dflash.block_size"]),
            "markov_rank": int(g.meta["dflash.dspark.markov_rank"]),
            "width": int(g.meta["dflash.embedding_length"]),
            "n_heads": int(g.meta["dflash.attention.head_count"]),
            "n_kv_heads": int(g.meta["dflash.attention.head_count_kv"]),
            "head_dim": int(g.meta["dflash.attention.key_length"]),
            "taps": list(g.meta["dflash.target_layers"]),
            "n_vocab": int(g.meta["dflash.vocab_size"]),
            "softcap": float(g.meta["dflash.final_logit_softcapping"]),
            "rope_theta": float(g.meta["dflash.rope.freq_base"]),
            "swa_window": int(g.meta["dflash.attention.sliding_window"]),
        }
        if (geo["n_layers"], geo["block_rows"], geo["markov_rank"], geo["taps"]) != (3, 8, 256, [5, 23, 41, 48]):
            raise SystemExit(f"drafter geometry drifted from the verified census: {geo}")
        if g.tensors["markov_w1.weight"]["dims"] != [geo["markov_rank"], geo["n_vocab"]]:
            raise SystemExit("markov_w1 shape disagrees with markov_rank/vocab")

    args.out.mkdir(parents=True, exist_ok=True)
    blob_path = args.out / "dspark.bin"
    tensors, h = [], hashlib.sha256()
    written = 0
    with open(blob_path, "wb") as f:
        for t in sorted(g.tensors.values(), key=lambda t: t["offset"]):
            name = next(n for n, d in g.tensors.items() if d is t)
            raw = g.tensor_bytes(name)
            n_values = 1
            for d in t["dims"]:
                n_values *= d
            expect = ggml_type_bytes(t["type"], n_values)
            # the reader's nbytes spans the writer's alignment gap; accept data size or the aligned size
            aligned = (expect + 31) // 32 * 32
            if t["nbytes"] not in (expect, aligned):
                raise SystemExit(f"{name}: {t['nbytes']} bytes on disk, geometry says {expect} (aligned {aligned})")
            sha = hashlib.sha256(raw).hexdigest()
            tensors.append({"name": name, "type": t["type"], "dims": t["dims"],
                            "offset": written, "bytes": t["nbytes"], "sha256": sha})
            f.write(raw)
            h.update(raw)
            written += t["nbytes"]

    manifest = {
        "schema": 1,
        "tool": "tools/convert/inkling2_dspark_extract.py",
        "gguf": {"name": args.gguf.name, "bytes": g.size,
                 "sha256": hashlib.sha256(args.gguf.read_bytes()).hexdigest()},
        "geometry": geo,
        "blob": {"file": "dspark.bin", "bytes": written, "sha256": h.hexdigest()},
        "layout": ("tensors in GGUF offset order, raw bytes (Q8_0 stays Q8_0, BF16 stays BF16); "
                   "the target's head/embedding come from the running target at finish(), not from this pack"),
        "tensors": tensors,
        "gguf_kv": g.meta,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    log(f"dspark.bin: {written / 2**20:.2f} MiB, 54 tensors, {time.time() - t0:.0f} s")

    if args.verify_census:
        census = parse_census(args.verify_census)
        # The census details the globals plus block 0 (24 tensors); blocks 1 and 2 are
        # verified as structural mirrors of block 0 (same names/types/shapes).
        for name, (ttype, dims, mib) in sorted(census.items()):
            t = g.tensors.get(name)
            if t is None:
                raise SystemExit(f"census tensor {name} missing from the gguf")
            if t["type"] != ttype or t["dims"] != dims:
                raise SystemExit(f"{name}: gguf {t['type']}{t['dims']} vs census {ttype}{dims}")
            if abs(t["nbytes"] / 2**20 - mib) > 0.02:
                raise SystemExit(f"{name}: {t['nbytes']} B vs census {mib} MiB")
        blk0 = {n.removeprefix("blk.0."): t for n, t in g.tensors.items() if n.startswith("blk.0.")}
        for b in (1, 2):
            for suffix, ref in blk0.items():
                name = f"blk.{b}.{suffix}"
                t = g.tensors.get(name)
                if t is None or t["type"] != ref["type"] or t["dims"] != ref["dims"]:
                    raise SystemExit(f"{name}: not the structural mirror of blk.0.{suffix}")
        types = {}
        for t in g.tensors.values():
            types[t["type"]] = types.get(t["type"], 0) + 1
        log(f"CENSUS VERIFY: PASS - {len(census)} listed tensors match, blocks 1/2 mirror block 0; "
            f"54 total, types " + ", ".join(f"{k} x{v}" for k, v in sorted(types.items())))


if __name__ == "__main__":
    main()

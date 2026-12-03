#!/usr/bin/env python3
"""inkling2_dflash2_extract.py - the DFlash2 drafter's safetensors into a strata mini-pack.

    python3 tools/convert/inkling2_dflash2_extract.py \
        --hf-dir /tmp/dflash2-port/pack-raw \
        --target-pack ./models/inkling2-packs/UD-Q2_K_XL-raw \
        --out ./models/inkling2-packs/dflash2

The drafter (incoai/Inkling-2-Mini-DFlash2, DFlash2DraftModel) holds 81 bf16 tensors: the fc
encoder [2304, 9216], its hidden_norm, the 5 dense layers (qwen3-style projections + the
dynamic-conv base/projection pairs), the decoder output norm and the 3 selector tensors
(hidden_projection + the predecessor/successor codebooks). The target's embedding and head
are NOT in the file - the drafter shares them from the running target, like dspark.

The selector codebooks cover the padded vocabulary (201024 rows); the selector only indexes
real tokens, so both codebooks are sliced to the target's unpadded n_vocab (200058) here -
the same fold the upstream convert_inkling2_dflash2_to_gguf.py does in modify_tensors.

Every tensor keeps its bf16 bytes verbatim (the dspark rule: the pack stores raw GGUF/dtype
bytes; no requantization). GPU is not needed.
"""
import argparse
import hashlib
import json
import pathlib
import struct
import sys
import time

import numpy as np


def read_safetensors(path: pathlib.Path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        tensors = {}
        for name, rec in header.items():
            if name == "__metadata__":
                continue
            dtype = rec["dtype"]
            if dtype not in ("BF16", "F32", "F16"):
                raise SystemExit(f"{name}: unexpected dtype {dtype}")
            f.seek(base + rec["data_offsets"][0])
            raw = f.read(rec["data_offsets"][1] - rec["data_offsets"][0])
            if len(raw) != rec["data_offsets"][1] - rec["data_offsets"][0]:
                raise SystemExit(f"{name}: short read")
            tensors[name] = {"dtype": dtype, "shape": rec["shape"], "raw": raw}
    return tensors


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf-dir", required=True, type=pathlib.Path, help="the drafter's HF checkout (config.json + model.safetensors)")
    ap.add_argument("--target-pack", required=True, type=pathlib.Path, help="the strata target pack dir (meta.json carries the unpadded vocab)")
    ap.add_argument("--out", required=True, type=pathlib.Path)
    args = ap.parse_args()

    t0 = time.time()
    log = lambda msg: print(msg, flush=True)

    cfg = json.loads((args.hf_dir / "config.json").read_text())
    if "DFlash2DraftModel" not in cfg.get("architectures", []):
        raise SystemExit("not a DFlash2 drafter")
    dcfg = cfg["dflash_config"]

    meta = json.loads((args.target_pack / "meta.json").read_text())
    kv = meta.get("gguf_kv", {})
    arch = meta.get("arch", "inkling2")
    n_vocab = int(kv.get(f"{arch}.vocab_size_unpadded", 0))
    n_vocab_padded = int(kv.get(f"{arch}.vocab_size", 0))
    if n_vocab <= 0 or n_vocab_padded <= 0 or cfg["vocab_size"] != n_vocab_padded:
        raise SystemExit(f"target vocab {n_vocab}/{n_vocab_padded} disagrees with the drafter's {cfg['vocab_size']}")
    taps = list(dcfg["target_layer_ids"])
    n_visits = meta["geometry"]["n_layers"] + (meta["geometry"]["loop_passes"] - 1) * (meta["geometry"]["loop_end"] - meta["geometry"]["loop_start"])
    if taps != sorted(set(taps)) or taps[0] < 0 or taps[-1] != n_visits:
        raise SystemExit(f"target_layer_ids {taps} must be sorted, unique and end at {n_visits}")
    if cfg["hidden_size"] != meta["geometry"]["n_embd"]:
        raise SystemExit("the drafter was not trained for this target width")
    log(f"target unpadded vocab {n_vocab} (padded {n_vocab_padded}), taps {taps}")

    tensors = read_safetensors(args.hf_dir / "model.safetensors")
    if len(tensors) != 81:
        raise SystemExit(f"expected the drafter's 81 tensors, found {len(tensors)}")

    # structural census: the pack must be the geometry the loader assumes
    n_l = cfg["num_hidden_layers"]
    for l in range(n_l):
        p = f"layers.{l}."
        for name, shape in [
            ("self_attn.q_proj.weight", [cfg["num_attention_heads"] * cfg["head_dim"], cfg["hidden_size"]]),
            ("self_attn.k_proj.weight", [cfg["num_key_value_heads"] * cfg["head_dim"], cfg["hidden_size"]]),
            ("self_attn.v_proj.weight", [cfg["num_key_value_heads"] * cfg["head_dim"], cfg["hidden_size"]]),
            ("self_attn.o_proj.weight", [cfg["hidden_size"], cfg["num_attention_heads"] * cfg["head_dim"]]),
            ("self_attn.q_norm.weight", [cfg["head_dim"]]),
            ("self_attn.k_norm.weight", [cfg["head_dim"]]),
            ("input_layernorm.weight", [cfg["hidden_size"]]),
            ("post_attention_layernorm.weight", [cfg["hidden_size"]]),
            ("mlp.gate_proj.weight", [cfg["intermediate_size"], cfg["hidden_size"]]),
            ("mlp.up_proj.weight", [cfg["intermediate_size"], cfg["hidden_size"]]),
            ("mlp.down_proj.weight", [cfg["hidden_size"], cfg["intermediate_size"]]),
        ]:
            if list(tensors[p + name]["shape"]) != shape:
                raise SystemExit(f"{p + name}: {tensors[p + name]['shape']} vs {shape}")
        groups = cfg["hidden_size"] // dcfg["conv_group_size"]
        projected = 2 * dcfg["conv_kernel_size"] * groups
        for name in ("attention_conv", "mlp_conv"):
            if list(tensors[f"{p}{name}.base_kernel"]["shape"]) != [dcfg["conv_kernel_size"], 2, cfg["hidden_size"]]:
                raise SystemExit(f"{p}{name}.base_kernel shape")
            if list(tensors[f"{p}{name}.kernel_projection.weight"]["shape"]) != [projected, cfg["hidden_size"]]:
                raise SystemExit(f"{p}{name}.kernel_projection shape")
    if list(tensors["fc.weight"]["shape"]) != [cfg["hidden_size"], 4 * cfg["hidden_size"]]:
        raise SystemExit("fc.weight: the fused feature width is not 4 taps")

    args.out.mkdir(parents=True, exist_ok=True)
    blob_path = args.out / "dflash2.bin"
    rows = []
    h = hashlib.sha256()
    written = 0
    codebooks = ("candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook")
    with open(blob_path, "wb") as f:
        for name in sorted(tensors):
            t = tensors[name]
            shape = list(t["shape"])
            raw = t["raw"]
            if name in codebooks:
                # the codebooks cover the padded vocabulary; the selector only indexes real tokens
                if shape[0] != n_vocab_padded:
                    raise SystemExit(f"{name}: rows {shape[0]} vs padded vocab {n_vocab_padded}")
                row_bytes = int(np.prod(shape[1:], dtype=np.int64)) * {"BF16": 2, "F16": 2, "F32": 4}[t["dtype"]]
                raw = raw[: n_vocab * row_bytes]
                shape[0] = n_vocab
            rows.append({"name": name, "type": t["dtype"], "dims": shape,
                         "offset": written, "bytes": len(raw),
                         "sha256": hashlib.sha256(raw).hexdigest()})
            f.write(raw)
            h.update(raw)
            written += len(raw)

    geo = {
        "n_layers": n_l,
        "width": cfg["hidden_size"],
        "n_heads": cfg["num_attention_heads"],
        "n_kv_heads": cfg["num_key_value_heads"],
        "head_dim": cfg["head_dim"],
        "n_ff": cfg["intermediate_size"],
        "window": cfg["sliding_window"],
        "block_size": dcfg["block_size"],
        "top_k": dcfg["selector_top_k"],
        "rank": dcfg["selector_rank"],
        "conv_kernel": dcfg["conv_kernel_size"],
        "conv_group": dcfg["conv_group_size"],
        "softcap": dcfg["final_logit_softcapping"],
        "softcap_after_correction": dcfg.get("selector_softcap_mode", "before_correction") == "after_correction",
        "rope_theta": cfg["rope_parameters"]["rope_theta"],
        "rms_eps": cfg["rms_norm_eps"],
        "mask_id": dcfg["mask_token_id"],
        "taps": taps,
        "n_vocab": n_vocab,
        "n_vocab_padded": n_vocab_padded,
        "is_causal": bool(cfg.get("is_causal", True)),
    }
    manifest = {
        "schema": 1,
        "tool": "tools/convert/inkling2_dflash2_extract.py",
        "source": {"hf": "incoai/Inkling-2-Mini-DFlash2",
                   "bytes": (args.hf_dir / "model.safetensors").stat().st_size,
                   "sha256": hashlib.sha256((args.hf_dir / "model.safetensors").read_bytes()).hexdigest()},
        "target_pack": str(args.target_pack),
        "geometry": geo,
        "blob": {"file": "dflash2.bin", "bytes": written, "sha256": h.hexdigest()},
        "layout": ("tensors in name order, raw bf16 bytes (the codebooks sliced to the unpadded vocab); "
                   "the target's embedding/head/token_embd_norm come from the running target, not from this pack"),
        "tensors": rows,
        "config": cfg,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    log(f"dflash2.bin: {written / 2**20:.2f} MiB, {len(rows)} tensors, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

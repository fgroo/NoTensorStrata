#!/usr/bin/env python3
"""Zero-dependency GGUF v2/v3 header reader and deterministic recipe fingerprinter.

Determines a model's quantization recipe_id from:
  1. GGUF metadata KV markers (author, quantized_by, tags, recipe keys, etc.)
  2. Tensor info quant-type histogram signatures

NEVER guesses from the filesystem path or filename. Renaming a GGUF file always
produces the exact same recipe_id and fingerprint_hash.

Usage:
  python3 tools/quant_recipe_fingerprint.py --gguf <path.gguf> [--json] [--no-siblings]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

RECIPE_IDS: Tuple[str, ...] = ("stock", "gsq_rco", "unsloth", "demonquants")

# Known GGML type IDs (aligned with engine/include/strata/artifact/gguf_reader.hpp
# and tools/p4b/check_q4lite_gguf_meta.py).
GGML_TYPE_NAMES: Dict[int, str] = {
    0:   "F32",
    1:   "F16",
    2:   "Q4_0",
    3:   "Q4_1",
    6:   "Q5_0",
    7:   "Q5_1",
    8:   "Q8_0",
    9:   "Q8_1",
    10:  "Q2_K",
    11:  "Q3_K",
    12:  "Q4_K",
    13:  "Q5_K",
    14:  "Q6_K",
    15:  "Q8_K",
    16:  "IQ2_XXS",
    17:  "IQ2_XS",
    18:  "IQ3_XXS",
    19:  "IQ1_S",
    20:  "IQ4_NL",
    21:  "IQ3_S",
    22:  "IQ2_S",
    23:  "IQ4_XS",
    24:  "I8",
    29:  "IQ1_M",
    30:  "BF16",
    34:  "TQ1_0",
    35:  "TQ2_0",
    39:  "MXFP4",
    40:  "NVFP4",
    41:  "Q1_0",
    42:  "Q2_0",
    143: "PTQ1_0",
    144: "TQ2_T",
    145: "TQK6",
    146: "TQK7",
    147: "TQP5",
    148: "TQP6",
    149: "TQP7",
}

FLOAT_TYPES = frozenset({"F32", "F16", "BF16", "I8"})
IQUANT_TYPES = frozenset({
    "IQ1_M", "IQ1_S", "IQ2_XXS", "IQ2_XS", "IQ2_S",
    "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS",
})
LOW_BIT_IQUANTS = frozenset({"IQ1_M", "IQ1_S", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS"})
HYBRID_SPECIAL_TYPES = frozenset({"MXFP4", "NVFP4", "TQ1_0", "TQ2_0", "Q1_0", "Q2_0"})
# Q2_0 appears in Unsloth Dynamic (UD-IQ1_S) and GSQ-RCO recipes, so only treat
# these non-Q2_0 special formats as unconditional demonquants markers.
DEMONQUANTS_SPECIAL_TYPES = frozenset({"MXFP4", "NVFP4", "TQ1_0", "TQ2_0", "Q1_0"})
K_QUANT_TYPES = frozenset({"Q4_K", "Q5_K", "Q6_K"})

# GGUF value type IDs -> (struct format, byte width)
SCALAR_FMTS: Dict[int, Tuple[str, int]] = {
    0:  ("<B", 1),  # UINT8
    1:  ("<b", 1),  # INT8
    2:  ("<H", 2),  # UINT16
    3:  ("<h", 2),  # INT16
    4:  ("<I", 4),  # UINT32
    5:  ("<i", 4),  # INT32
    6:  ("<f", 4),  # FLOAT32
    7:  ("<?", 1),  # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}

# Safety guardrails against corrupt/malicious headers
MAX_STRING_BYTES = 16 * 1024 * 1024
MAX_KV_COUNT = 1_000_000
MAX_TENSOR_COUNT = 1_000_000
MAX_TENSOR_DIMS = 16
MAX_ARRAY_DEPTH = 4
MAX_KEPT_ARRAY_ELEMS = 256

# Metadata keys inspected for explicit recipe provenance (never filesystem path).
RECIPE_META_KEYS: Tuple[str, ...] = (
    "quantize.recipe",
    "general.quantization_recipe",
    "general.quantized_by",
    "general.author",
    "general.organization",
    "general.name",
    "general.description",
    "general.repo_url",
    "general.source.url",
    "general.url",
    "general.tags",
    "quantize.imatrix.file",
)

EXPERT_TENSOR_RE = re.compile(r"(?:^|\.)ffn_(?:gate_up|gate|up|down)(?:_exps)?(?:\.|$)")
SHARD_NAME_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
HC_TENSOR_RE = re.compile(r"(?:^|\.)(?:hc_|hyper_conn)")


def ggml_type_name(type_id: int) -> str:
    return GGML_TYPE_NAMES.get(type_id, f"TYPE_{type_id}")


def _read_exact(f, n: int) -> bytes:
    if n < 0:
        raise ValueError(f"Negative read length: {n}")
    buf = f.read(n)
    if len(buf) != n:
        raise EOFError(f"Truncated GGUF file: expected {n} bytes, got {len(buf)}")
    return buf


def _read_str(f) -> str:
    (length,) = struct.unpack("<Q", _read_exact(f, 8))
    if length > MAX_STRING_BYTES:
        raise ValueError(f"GGUF string length exceeds limit: {length}")
    return _read_exact(f, length).decode("utf-8", errors="replace")


def _skip_str(f, file_size: Optional[int] = None) -> None:
    (length,) = struct.unpack("<Q", _read_exact(f, 8))
    if length > MAX_STRING_BYTES:
        raise ValueError(f"GGUF string length exceeds limit: {length}")
    _skip_bytes(f, length, file_size=file_size)


def _skip_bytes(f, n: int, file_size: Optional[int] = None) -> None:
    cur = f.tell()
    if file_size is None:
        f.seek(0, 2)
        end = f.tell()
    else:
        end = file_size
    if cur + n > end:
        raise EOFError(f"Truncated GGUF file: need {n} bytes past offset {cur} (size {end})")
    f.seek(cur + n, 0)


def _read_value(
    f,
    vtype: int,
    keep_values: bool = True,
    depth: int = 0,
    file_size: Optional[int] = None,
) -> Any:
    if vtype in SCALAR_FMTS:
        fmt, sz = SCALAR_FMTS[vtype]
        return struct.unpack(fmt, _read_exact(f, sz))[0]
    if vtype == 8:  # STRING
        return _read_str(f)
    if vtype == 9:  # ARRAY
        if depth >= MAX_ARRAY_DEPTH:
            raise ValueError(f"GGUF array nesting exceeds limit ({MAX_ARRAY_DEPTH})")
        elem_type, count = struct.unpack("<IQ", _read_exact(f, 12))
        if elem_type in SCALAR_FMTS:
            fmt, sz = SCALAR_FMTS[elem_type]
            total = count * sz
            if keep_values and count <= MAX_KEPT_ARRAY_ELEMS:
                raw = _read_exact(f, total)
                return list(struct.unpack("<" + fmt[1] * count, raw))
            _skip_bytes(f, total, file_size=file_size)
            return None
        if elem_type == 8:
            if keep_values and count <= MAX_KEPT_ARRAY_ELEMS:
                return [_read_str(f) for _ in range(count)]
            for _ in range(count):
                _skip_str(f, file_size=file_size)
            return None
        if keep_values and count <= MAX_KEPT_ARRAY_ELEMS:
            return [_read_value(f, elem_type, True, depth + 1, file_size=file_size) for _ in range(count)]
        for _ in range(count):
            _read_value(f, elem_type, False, depth + 1, file_size=file_size)
        return None
    raise ValueError(f"Unsupported GGUF value type: {vtype}")


def parse_gguf_header(path: Path) -> Tuple[int, Dict[str, Any], List[Dict[str, Any]]]:
    """Parse GGUF v2/v3 magic, metadata KV pairs, and tensor directory."""
    with path.open("rb") as f:
        f.seek(0, 2)
        file_size = f.tell()
        f.seek(0, 0)
        magic = _read_exact(f, 4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: bad magic {magic!r}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(f, 20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version: {version}")
        if kv_count > MAX_KV_COUNT:
            raise ValueError(f"GGUF kv_count exceeds limit: {kv_count}")
        if tensor_count > MAX_TENSOR_COUNT:
            raise ValueError(f"GGUF tensor_count exceeds limit: {tensor_count}")

        meta: Dict[str, Any] = {}
        keep_keys = set(RECIPE_META_KEYS) | {
            "general.architecture",
            "general.alignment",
            "general.file_type",
            "general.quantization_version",
            "split.no",
            "split.count",
            "split.tensors.count",
        }
        for _ in range(kv_count):
            key = _read_str(f)
            (vtype,) = struct.unpack("<I", _read_exact(f, 4))
            keep = (
                key in keep_keys
                or key.endswith(".expert_count")
                or key.endswith(".expert_used_count")
            )
            val = _read_value(f, vtype, keep_values=keep, file_size=file_size)
            if keep and val is not None:
                meta[key] = val

        tensors: List[Dict[str, Any]] = []
        for _ in range(tensor_count):
            name = _read_str(f)
            (ndims,) = struct.unpack("<I", _read_exact(f, 4))
            if ndims > MAX_TENSOR_DIMS:
                raise ValueError(f"Tensor {name!r} ndims exceeds limit: {ndims}")
            dims = list(struct.unpack("<" + "Q" * ndims, _read_exact(f, 8 * ndims))) if ndims else []
            type_id, offset = struct.unpack("<IQ", _read_exact(f, 12))
            tensors.append({
                "name": name,
                "dims": dims,
                "ggml_type": type_id,
                "type_name": ggml_type_name(type_id),
                "offset": offset,
            })

    return version, meta, tensors


def _flatten_meta_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return " ".join(_flatten_meta_text(v) for v in value)
    return ""


def _classify_metadata(meta: Dict[str, Any]) -> Optional[Tuple[str, List[str]]]:
    for key in RECIPE_META_KEYS:
        if key not in meta:
            continue
        raw = _flatten_meta_text(meta[key])
        low = raw.lower()
        if not low:
            continue
        if any(tok in low for tok in ("gsq_rco", "gsq-rco", "gsq rco", "ista-daslab", "ista_daslab")):
            return "gsq_rco", [f"meta:{key}"]
        if any(tok in low for tok in ("demonquants", "demon_quants", "demon-quants", "demon quant")):
            return "demonquants", [f"meta:{key}"]
        if any(tok in low for tok in ("unsloth", "ud-iq", "ud-q", "unsloth dynamic")):
            return "unsloth", [f"meta:{key}"]
    return None


def _classify_histogram(
    quant_hist: Dict[str, int],
    expert_hist: Dict[str, int],
    hc_hist: Dict[str, int],
    dense_hist: Dict[str, int],
) -> Tuple[str, str, List[str]]:
    all_q = {k for k in quant_hist if k not in FLOAT_TYPES}
    exp_q = {k for k in expert_hist if k not in FLOAT_TYPES}
    dense_q = {k for k in dense_hist if k not in FLOAT_TYPES}

    hc_has_q8 = "Q8_0" in hc_hist
    dense_has_q8 = "Q8_0" in dense_q
    has_k_quants_dense = bool(dense_q & K_QUANT_TYPES)
    non_float_total = sum(v for k, v in quant_hist.items() if k not in FLOAT_TYPES)
    core_special_types = all_q & DEMONQUANTS_SPECIAL_TYPES
    core_special_count = sum(quant_hist.get(k, 0) for k in core_special_types)
    core_special_ratio = (core_special_count / non_float_total) if non_float_total > 0 else 0.0
    unsloth_dynamic_profile = (
        (hc_has_q8 or dense_has_q8)
        and has_k_quants_dense
        and bool(exp_q & IQUANT_TYPES)
    )

    # 1a. Demonquants: hybrid ultra-low-bit i-quant mixed with MXFP4/NVFP4/TQ*/Q1_0.
    #     Avoid false positives from a trace 1-2 tensor outlier (<5% of non-float tensors)
    #     inside an otherwise classic Unsloth Dynamic mix (Q8_0 + K-quant dense + i-quant experts).
    if core_special_types and (all_q & LOW_BIT_IQUANTS):
        if not (unsloth_dynamic_profile and core_special_count <= 2 and core_special_ratio < 0.05):
            return (
                "demonquants",
                "histogram",
                ["hist:hybrid_special_and_low_bit_iquant"],
            )

    # 2. Unsloth Dynamic (UD-*): Q8_0 on hyper-connections or dense projections alongside
    #    mixed/i-quant experts, OR heterogeneous multi-quant experts with K-quant/Q8_0 dense.
    #    Handles UD-IQ1_S mixes where Q2_0 is placed on ffn_down_exps alongside IQ1/IQ2 experts.
    if (hc_has_q8 or dense_has_q8) and len(exp_q) >= 1 and (exp_q & IQUANT_TYPES or len(exp_q) >= 2):
        signals = ["hist:q8_0_dense_or_hc"]
        if len(exp_q) >= 2:
            signals.append("hist:mixed_expert_quants")
        if exp_q & IQUANT_TYPES:
            signals.append("hist:iquant_experts")
        if "Q2_0" in all_q:
            signals.append("hist:contains_q2_0")
        if core_special_types:
            signals.append("hist:trace_hybrid_special_outlier")
        return "unsloth", "histogram", signals

    # 1b. Demonquants fallback: Q2_0 + low-bit i-quant without Q8_0 dense promotion or IQ1_M.
    if (
        (all_q & HYBRID_SPECIAL_TYPES)
        and (all_q & LOW_BIT_IQUANTS)
        and "IQ1_M" not in exp_q
    ):
        return (
            "demonquants",
            "histogram",
            ["hist:hybrid_special_and_low_bit_iquant"],
        )

    # 3. GSQ-RCO: i-quant experts featuring IQ1_M/IQ1_S/IQ2_S/IQ3_XXS without Q8_0 HC promotion
    #    or hybrid FP4/ternary types.
    if (exp_q & {"IQ1_M", "IQ1_S"}) or (len(exp_q & IQUANT_TYPES) >= 2 and not hc_has_q8 and not dense_has_q8):
        signals = ["hist:gsq_iquant_experts"]
        if "IQ1_M" in exp_q:
            signals.append("hist:contains_iq1_m")
        return "gsq_rco", "histogram", signals

    # 4. Stock: uniform single-quant or standard llama.cpp layout without recipe markers.
    if len(all_q) <= 1:
        return "stock", "histogram", ["hist:uniform_quant"]
    return "stock", "default", ["hist:unmatched_mixed_fallback_stock"]


def _find_sibling_shards(gguf_path: Path) -> List[Path]:
    """Return existing sibling shards (00002..NNNNN) for a 00001-of-NNNNN split GGUF."""
    match = SHARD_NAME_RE.match(gguf_path.name)
    if match is None:
        return []
    prefix, idx_s, total_s = match.groups()
    idx = int(idx_s)
    total = int(total_s)
    if idx != 1 or total <= 1:
        return []
    siblings: List[Path] = []
    for s_idx in range(2, total + 1):
        cand = gguf_path.parent / f"{prefix}-{s_idx:05d}-of-{total:05d}.gguf"
        if cand.is_file():
            siblings.append(cand)
    return siblings


def fingerprint_gguf(path: str | Path, *, use_siblings: bool = True) -> Dict[str, Any]:
    """Read a GGUF file header and return deterministic recipe fingerprint info.

    When a multi-shard `*-00001-of-NNNNN.gguf` has zero or sparse tensors and sibling
    shards exist in the same directory, their tensor directories are aggregated
    unless `use_siblings=False`. Recipe classification never uses filenames.
    """
    gguf_path = Path(path)
    version, meta, tensors = parse_gguf_header(gguf_path)

    shards_aggregated = 1
    if use_siblings:
        split_expected = meta.get("split.tensors.count")
        is_sparse = (
            len(tensors) == 0
            or (isinstance(split_expected, int) and len(tensors) < split_expected)
        )
        if is_sparse:
            for sib in _find_sibling_shards(gguf_path):
                _, sib_meta, sib_tensors = parse_gguf_header(sib)
                tensors.extend(sib_tensors)
                if "general.architecture" not in meta and "general.architecture" in sib_meta:
                    meta["general.architecture"] = sib_meta["general.architecture"]
                shards_aggregated += 1

    quant_counter: Counter[str] = Counter()
    expert_counter: Counter[str] = Counter()
    hc_counter: Counter[str] = Counter()
    dense_counter: Counter[str] = Counter()

    for t in tensors:
        name = t["name"]
        tname = t["type_name"]
        quant_counter[tname] += 1
        if EXPERT_TENSOR_RE.search(name):
            expert_counter[tname] += 1
        elif HC_TENSOR_RE.search(name):
            hc_counter[tname] += 1
        else:
            dense_counter[tname] += 1

    quant_hist = dict(sorted(quant_counter.items()))
    expert_hist = dict(sorted(expert_counter.items()))
    hc_hist = dict(sorted(hc_counter.items()))
    dense_hist = dict(sorted(dense_counter.items()))

    meta_match = _classify_metadata(meta)
    if meta_match is not None:
        recipe_id, signals = meta_match
        confidence = "metadata"
    else:
        recipe_id, confidence, signals = _classify_histogram(
            quant_hist, expert_hist, hc_hist, dense_hist
        )

    if shards_aggregated > 1:
        signals = list(signals) + [f"meta:aggregated_shards={shards_aggregated}"]

    arch = str(meta.get("general.architecture", "unknown"))
    meta_subset = {
        k: meta[k] for k in sorted(RECIPE_META_KEYS) if k in meta
    }
    hash_payload = {
        "gguf_version": version,
        "architecture": arch,
        "tensor_count": len(tensors),
        "quant_histogram": quant_hist,
        "expert_quant_histogram": expert_hist,
        "recipe_metadata": meta_subset,
        "recipe_id": recipe_id,
    }
    canonical = json.dumps(hash_payload, sort_keys=True, separators=(",", ":"))
    fp_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    result: Dict[str, Any] = {
        "recipe_id": recipe_id,
        "confidence": confidence,
        "fingerprint_hash": fp_hash,
        "gguf_version": version,
        "architecture": arch,
        "tensor_count": len(tensors),
        "quant_histogram": quant_hist,
        "expert_quant_histogram": expert_hist,
        "signals": signals,
    }
    if shards_aggregated > 1:
        result["shards_aggregated"] = shards_aggregated
    return result


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Fingerprint a GGUF file's quantization recipe from binary header + histogram."
    )
    p.add_argument("--gguf", required=True, help="Path to GGUF v2/v3 file.")
    p.add_argument("--json", action="store_true", help="Emit JSON output.")
    p.add_argument(
        "--no-siblings",
        action="store_true",
        help="Disable auto-aggregation of sibling shards for sparse/header-only *-00001-of-NNNNN.gguf files.",
    )
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        result = fingerprint_gguf(args.gguf, use_siblings=not args.no_siblings)
    except (OSError, ValueError, EOFError, struct.error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(f"recipe_id: {result['recipe_id']} ({result['confidence']})")
        print(f"fingerprint_hash: {result['fingerprint_hash']}")
        print(f"architecture: {result['architecture']} (gguf v{result['gguf_version']}, {result['tensor_count']} tensors)")
        hist_str = ", ".join(f"{k}={v}" for k, v in result["quant_histogram"].items()) or "(none)"
        print(f"quant_histogram: {hist_str}")
        print(f"signals: {', '.join(result['signals'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

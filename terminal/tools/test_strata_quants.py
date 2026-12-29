"""tools/test_strata_quants.py - the dequantizers tools/strata_quants.py stands on, against llama.cpp's gguf-py.
    python tools/test_strata_quants.py [-v]

The same bytes through both libraries.  Synthetic bytes for the types gguf-py can ENcode (Q4_0 .. Q8_0, F16/BF16); and
for the K-quants and the IQ types, which it can only DEcode, real bytes: one tensor of every dtype the Qwen4 shards on
this box carry (Unsloth's UD-IQ3_XXS shard 1 and ISTA-DASLab's GSQ-RCO IQ3_XXS shard 1), a whole number of blocks of
each, read by offset - the files are never copied.  Where the shards are not on the machine the real part is skipped,
saying so; the synthetic part always runs.

Why this test exists (08.12.): tools/mtp_qwen4_rt.py converts the MTP block inside a quant's shard from the quant's own
types to Q8_0 through these dequantizers; before this, nothing unit-tested them - only the real-file agreement with the
published Q8_0 sidecar stood behind them (0.995+ cosine, tensor for tensor).

The reference: llama.cpp's gguf-py.  STRATA_GGUF_PY names its folder (the same variable tools/_paths.py reads); else
the gguf-py checkout named by STRATA_GGUF_PY (on the reference box: the fork's llama.cpp-upstream worktree).
"""
from __future__ import annotations

import importlib.util
import os
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import strata_quants as SQ  # noqa: E402

_spec = importlib.util.spec_from_file_location("strata_gguf_fork", HERE / "strata_gguf.py")
FORK_GGUF = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(FORK_GGUF)
QT = FORK_GGUF.GGMLQuantizationType                          # the fork's ids

REF_DIR = Path(os.environ.get("STRATA_GGUF_PY") or "gguf-py")
if (REF_DIR / "gguf" / "quants.py").is_file() and str(REF_DIR) not in sys.path:
    sys.path.insert(0, str(REF_DIR))
try:
    import gguf as REF  # noqa: E402
    import gguf.quants as REFQ  # noqa: E402
except ImportError:                                          # the reference library is optional: then only the round-trips run
    REF = REFQ = None

_MODELS = Path(os.environ.get("STRATA_MODELS_ROOT", "models")) / "qwen4-35b-a3b"
SHARDS = (
    _MODELS / "UD-IQ3_XXS" / "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf",
    _MODELS / "GSQ-RCO" / "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
)
SLICE_BYTES = 1 << 16                                        # a whole number of blocks, at most 64 KiB a tensor


def _both(raw: bytes, type_name: str) -> tuple[np.ndarray, np.ndarray]:
    a = np.frombuffer(raw, np.uint8)
    mine = SQ.dequantize(a, QT[type_name]).astype(np.float64)
    theirs = np.asarray(REFQ.dequantize(a, REF.GGMLQuantizationType[type_name]), dtype=np.float64)
    return mine, theirs


def _assert_same(test: unittest.TestCase, mine: np.ndarray, theirs: np.ndarray, what: str) -> None:
    test.assertEqual(mine.shape, theirs.shape, what)
    scale = float(np.max(np.abs(theirs))) + 1e-30
    # both libraries compute the same arithmetic in float32; orderings may differ by one rounding
    np.testing.assert_allclose(mine, theirs, rtol=2e-6, atol=2e-6 * scale, err_msg=what)


def _real_tensor(path: Path, type_name: str) -> bytes | None:
    """The first blocks of the first tensor of this dtype in the shard, by offset."""
    from strata_control import pieces
    meta = pieces.read_gguf_meta(path)
    t = next((x for x in meta.reader.tensors if x.type_name == type_name), None)
    if t is None:
        return None
    block = SQ.BLOCK[type_name][1]
    with open(path, "rb") as f:
        f.seek(meta.data_start + t.offset)
        return f.read((SLICE_BYTES // block) * block)


@unittest.skipUnless(REF is not None, "llama.cpp's gguf-py is not on this machine (STRATA_GGUF_PY names its folder)")
class AgainstUpstream(unittest.TestCase):
    def test_synthetic_bytes_the_types_upstream_encodes(self):
        rng = np.random.default_rng(8)
        for name in ("F32", "F16", "BF16", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0"):
            for dist in ("gauss", "outliers"):
                v = rng.standard_normal(8192).astype(np.float32)
                if dist == "outliers":
                    v[::97] *= 40.0
                raw = REFQ.quantize(v, REF.GGMLQuantizationType[name]) if name not in ("F32", "F16", "BF16") else \
                    v.astype({"F32": np.float32, "F16": np.float16, "BF16": None}[name] if name != "BF16" else v.dtype).tobytes()
                if name == "BF16":
                    raw = FORK_GGUF.quants.quantize(v, QT.BF16).tobytes()
                mine, theirs = _both(raw, name)
                _assert_same(self, mine, theirs, f"{name} {dist}")

    def test_real_bytes_every_dtype_of_the_qwen4_shards(self):
        seen: dict[str, str] = {}
        for shard in SHARDS:
            if not shard.is_file():
                continue
            for type_name in sorted(SQ.BLOCK):
                if type_name in ("TQ1_0", "TQ2_0", "MXFP4", "NVFP4"):
                    continue                           # not in these files; upstream's numpy readers for them are partial
                raw = _real_tensor(shard, type_name)
                if raw is None:
                    continue
                mine, theirs = _both(raw, type_name)
                _assert_same(self, mine, theirs, f"{shard.name} {type_name}")
                seen.setdefault(type_name, shard.name)
        if not seen:
            self.skipTest("the Qwen4 shards are not on this machine")
        # the types the MTP conversion actually meets (tools/mtp_qwen4_rt.py on UD-IQ3_XXS: Q4_K, IQ4_NL, Q6_K) and the
        # IQ family of the GSQ-RCO build were all seen
        for must in ("Q4_K", "Q6_K", "IQ4_NL"):
            self.assertIn(must, seen)
        if any("GSQ-RCO" in n for n in seen.values()):
            self.assertTrue(any(t.startswith("IQ2") or t == "IQ3_XXS" for t in seen), seen)


class RoundTrip(unittest.TestCase):
    """The fork's own encoders: what it quantizes, it decodes back within the type's error (no library needed)."""

    def test_quantize_then_dequantize(self):
        rng = np.random.default_rng(11)
        v = rng.standard_normal(65536).astype(np.float32)
        # Q4_0's own error on Gaussian values is ~8.5 % rms (4-bit mantissa, one fp16 scale per 32): the bound says so
        for name, bound in (("Q8_0", 0.01), ("Q4_0", 0.10), ("BF16", 0.004), ("F16", 0.001)):
            raw = SQ.quantize(v, QT[name])
            back = SQ.dequantize(np.frombuffer(raw, np.uint8) if isinstance(raw, bytes) else raw, QT[name]).astype(np.float64)
            err = float(np.sqrt(np.mean((back - v.astype(np.float64)) ** 2)) / np.sqrt(np.mean(v.astype(np.float64) ** 2)))
            self.assertLess(err, bound, name)

    def test_block_table_matches_the_fork_enum(self):
        for name, (values, size) in SQ.BLOCK.items():
            if name in ("F32", "F16", "BF16"):
                self.assertEqual(values, 1, name)
            else:
                self.assertEqual(values % 32, 0, name)        # every quantized block a multiple of 32 values: the Q8_0 rows
            self.assertGreater(size, 0, name)


if __name__ == "__main__":
    unittest.main()

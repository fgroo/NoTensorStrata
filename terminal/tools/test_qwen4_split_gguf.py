"""tools/test_qwen4_split_gguf.py - the 40-block trunk view of a qwen4exp file (tools/qwen4_split_gguf.py).

    python tools/test_qwen4_split_gguf.py [-v]

A tiny synthetic file carries the three merged tensors, an ordinary one, an in-file MTP block (blk.2 with
block_count 3 / nextn_predict_layers 1) and a PLE table.  The test checks the output's metadata (trunk
block_count, no nextn, the per-layer arrays cut to the trunk, no split.*) and that each merged tensor became the
canonical pair with the source rows, byte for byte - the parts are slices, never a re-quantization.

The second test is `--mtp-out`: the MTP block (with the names tools/mtp_qwen4_rt.py reads - the merged
`hc_attn_down_inject`, a `nextn.*` tensor) plus token_embd / output become the sidecar, every tensor byte for byte
under its own name, with the source's metadata whole (block_count 3, nextn 1, the per-layer arrays uncut).
"""
from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _paths import gguf_lib  # noqa: E402
gguf = gguf_lib()
import qwen4_split_gguf as SPLIT  # noqa: E402

# The synthetic geometry: state 2 x group 2 -> 4 qk values, value 8 -> qkv 16, gate 8; hc 2, low rank 4.
N, STATE, GROUP, INNER, HC, LR = 16, 2, 2, 8, 2, 4
QKV, GATE, BETA = 2 * STATE * GROUP + INNER, INNER, INNER // STATE
MTP = "blk.2."                       # the in-file MTP block (block 2 of 3)
META = {
    "qwen4exp.block_count": 3,              # 2 trunk + the MTP block
    "qwen4exp.nextn_predict_layers": 1,
    "qwen4exp.embedding_length": N,
    "qwen4exp.ssm.state_size": STATE,
    "qwen4exp.ssm.group_count": GROUP,
    "qwen4exp.ssm.inner_size": INNER,
    "qwen4exp.hyper_connection.count": HC,
    "qwen4exp.hyper_connection.low_rank": LR,
}


def write_fixture(path: Path, nextn: int = 1) -> dict[str, np.ndarray]:
    w = gguf.GGUFWriter(str(path), arch="qwen4exp")
    for key, val in META.items():
        if key == "qwen4exp.nextn_predict_layers" and nextn == 0:
            continue
        w.add_key_value(key, val, gguf.GGUFValueType.UINT32)
    # one entry per BLOCK (trunk + tail), as the published file lists them
    w.add_key_value("qwen4exp.attention.compress_ratios", [0, 4, 4], gguf.GGUFValueType.ARRAY,
                    gguf.GGUFValueType.UINT32)
    w.add_key_value("qwen4exp.attention.recurrent_layers", [1, 0, 1], gguf.GGUFValueType.ARRAY,
                    gguf.GGUFValueType.UINT32)
    w.add_key_value("split.count", 2, gguf.GGUFValueType.UINT32)
    w.add_key_value("split.no", 0, gguf.GGUFValueType.UINT32)
    w.add_key_value("split.tensors.count", 5, gguf.GGUFValueType.UINT32)
    # numpy rows are the GGUF ne1 (output) rows; dim 0 (ne0) is the contiguous row width
    vals = {
        "blk.0.attn_qkv_gate.weight": np.arange(N * (QKV + GATE), dtype=np.float32).reshape(QKV + GATE, N),
        "blk.0.ssm_beta_alpha.weight": np.arange(N * 2 * BETA, dtype=np.float32).reshape(2 * BETA, N),
        "blk.0.hc_attn_down_inject.weight": np.arange(N * (LR + HC), dtype=np.float32).reshape(LR + HC, N),
        "blk.0.plain.weight": np.arange(N * 3, dtype=np.float32).reshape(3, N),
        "blk.2.mtp.weight": 1000 + np.arange(N * 2, dtype=np.float32).reshape(2, N),
        # the MTP block as tools/mtp_qwen4_rt.py reads it: the merged hc down+inject (it splits them itself),
        # the eh_proj [2N, N] under nextn, and the embedding / head the drafter shares with the trunk
        "blk.2.hc_attn_down_inject.weight": 2000 + np.arange(N * (LR + HC), dtype=np.float32).reshape(LR + HC, N),
        "blk.2.nextn.eh_proj.weight": 3000 + np.arange(2 * N * N, dtype=np.float32).reshape(2 * N, N),
        "token_embd.weight": 4000 + np.arange(N * 4, dtype=np.float32).reshape(4, N),
        "output.weight": 5000 + np.arange(N * 4, dtype=np.float32).reshape(4, N),
        "per_layer_token_embd.weight": np.arange(4 * 2, dtype=np.float32).reshape(2, 4),
    }
    for name, arr in vals.items():
        w.add_tensor(name, arr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return vals


def run_tool(*argv: str) -> int:
    argv0 = sys.argv
    sys.argv = ["qwen4_split_gguf.py", *argv]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return SPLIT.main()
    finally:
        sys.argv = argv0


class TrunkView(unittest.TestCase):
    def test_trunk_metadata_and_splits(self):
        with tempfile.TemporaryDirectory() as td:
            src, out = Path(td) / "model-00001-of-00002.gguf", Path(td) / "trunk.gguf"
            vals = write_fixture(src)
            self.assertEqual(run_tool("--gguf", str(src), "--out", str(out)), 0)

            r = gguf.GGUFReader(str(out))
            meta = {k: f.contents() for k, f in r.fields.items()}
            self.assertEqual(meta["qwen4exp.block_count"], 2)          # 3 - nextn 1
            self.assertNotIn("qwen4exp.nextn_predict_layers", meta)
            self.assertEqual(list(meta["qwen4exp.attention.compress_ratios"]), [0, 4])
            self.assertEqual(list(meta["qwen4exp.attention.recurrent_layers"]), [1, 0])
            for key in ("split.count", "split.no", "split.tensors.count"):
                self.assertNotIn(key, meta)

            t = {x.name: x for x in r.tensors}
            self.assertNotIn("blk.0.attn_qkv_gate.weight", t)
            self.assertNotIn("blk.2.mtp.weight", t)
            self.assertNotIn("per_layer_token_embd.weight", t)
            self.assertEqual(list(t["blk.0.attn_qkv.weight"].shape), [N, QKV])
            self.assertEqual(list(t["blk.0.attn_gate.weight"].shape), [N, GATE])
            self.assertEqual(list(t["blk.0.ssm_beta.weight"].shape), [N, BETA])
            self.assertEqual(list(t["blk.0.ssm_alpha.weight"].shape), [N, BETA])
            self.assertEqual(list(t["blk.0.hc_attn_down.weight"].shape), [N, LR])
            self.assertEqual(list(t["blk.0.hc_attn_inject.weight"].shape), [N, HC])
            self.assertEqual(list(t["blk.0.plain.weight"].shape), [N, 3])

            # the rows are the source rows, in order (qkv rows then gate rows, beta then alpha, down then inject)
            qkv = vals["blk.0.attn_qkv_gate.weight"]
            np.testing.assert_array_equal(np.asarray(t["blk.0.attn_qkv.weight"].data), qkv[:QKV])
            np.testing.assert_array_equal(np.asarray(t["blk.0.attn_gate.weight"].data), qkv[QKV:])
            ba = vals["blk.0.ssm_beta_alpha.weight"]
            np.testing.assert_array_equal(np.asarray(t["blk.0.ssm_beta.weight"].data), ba[:BETA])
            np.testing.assert_array_equal(np.asarray(t["blk.0.ssm_alpha.weight"].data), ba[BETA:])
            hc = vals["blk.0.hc_attn_down_inject.weight"]
            np.testing.assert_array_equal(np.asarray(t["blk.0.hc_attn_down.weight"].data), hc[:LR])
            np.testing.assert_array_equal(np.asarray(t["blk.0.hc_attn_inject.weight"].data), hc[LR:])


class MtpSidecar(unittest.TestCase):
    def test_mtp_out(self):
        with tempfile.TemporaryDirectory() as td:
            src, out, mtp = Path(td) / "model-00001-of-00002.gguf", Path(td) / "trunk.gguf", Path(td) / "mtp.gguf"
            write_fixture(src)
            self.assertEqual(run_tool("--gguf", str(src), "--out", str(out), "--mtp-out", str(mtp)), 0)

            # the trunk view is the same file as without --mtp-out (the MTP block stays out, the head stays in)
            trunk = {x.name for x in gguf.GGUFReader(str(out)).tensors}
            self.assertFalse(trunk & {n for n in trunk if n.startswith(MTP)})
            self.assertTrue({"token_embd.weight", "output.weight"} <= trunk)
            self.assertNotIn("per_layer_token_embd.weight", trunk)

            r = gguf.GGUFReader(str(mtp))
            meta = {k: f.contents() for k, f in r.fields.items()}
            # the source's geometry, whole: block_count 3 / nextn 1 as in the published sidecar - the block keeps
            # its index (tools/mtp_qwen4_rt.py reads blk.40.*) and the per-layer arrays keep their 3 entries
            self.assertEqual(meta["qwen4exp.block_count"], 3)
            self.assertEqual(meta["qwen4exp.nextn_predict_layers"], 1)
            self.assertEqual(list(meta["qwen4exp.attention.compress_ratios"]), [0, 4, 4])
            self.assertEqual(list(meta["qwen4exp.attention.recurrent_layers"]), [1, 0, 1])
            self.assertEqual(meta["qwen4exp.embedding_length"], N)
            self.assertEqual(meta["general.architecture"], "qwen4exp")
            for key in ("split.count", "split.no", "split.tensors.count"):
                self.assertNotIn(key, meta)

            s = {x.name: x for x in gguf.GGUFReader(str(src)).tensors}
            t = {x.name: x for x in r.tensors}
            self.assertEqual(set(t), {n for n in s if n.startswith(MTP)} | {"token_embd.weight", "output.weight"})
            for name, x in t.items():
                self.assertEqual(x.tensor_type, s[name].tensor_type, name)
                self.assertEqual([int(d) for d in x.shape], [int(d) for d in s[name].shape], name)
                self.assertEqual(np.asarray(x.data).tobytes(), np.asarray(s[name].data).tobytes(), name)
            # the merged hc tensor is not split in the MTP block
            self.assertIn(MTP + "hc_attn_down_inject.weight", t)
            self.assertNotIn(MTP + "hc_attn_down.weight", t)

    def test_mtp_out_alone_and_without_a_block(self):
        with tempfile.TemporaryDirectory() as td:
            src, mtp = Path(td) / "model-00001-of-00002.gguf", Path(td) / "mtp.gguf"
            write_fixture(src)
            self.assertEqual(run_tool("--gguf", str(src), "--mtp-out", str(mtp)), 0)     # no --out: the sidecar alone
            self.assertFalse((Path(td) / "trunk.gguf").exists())
            self.assertEqual(len(gguf.GGUFReader(str(mtp)).tensors), 5)

            # no in-file MTP block: refused (exit 1) before anything is written
            src2, mtp2, out2 = Path(td) / "plain.gguf", Path(td) / "mtp2.gguf", Path(td) / "trunk2.gguf"
            write_fixture(src2, nextn=0)
            self.assertEqual(run_tool("--gguf", str(src2), "--out", str(out2), "--mtp-out", str(mtp2)), 1)
            self.assertFalse(mtp2.exists())
            self.assertFalse(out2.exists())

            # nothing asked for
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                run_tool("--gguf", str(src))


if __name__ == "__main__":
    unittest.main()

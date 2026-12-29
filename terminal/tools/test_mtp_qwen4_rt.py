"""tools/test_mtp_qwen4_rt.py - the MTP block as a drafter runtime (tools/mtp_qwen4_rt.py).
    python tools/test_mtp_qwen4_rt.py [-v]

A synthetic 41-block-style file with the 28 tensors the runtime reads, at the real hidden width (the tool fixes 2048)
and small elsewhere, written REALLY quantized (tools/strata_gguf.py only re-labels a float array handed to it with a
quantized raw_dtype - the bytes must be quantized first).  The same values in two files: every quantizable tensor Q8_0
(the published sidecar's shape) and in Q4_0 (a type the engine does not take, standing in for the model's own block:
this library's quantizer has no K-quants - their dequantizers are covered by the real-file evidence, 0.995+ cosine
against the published sidecar tensor for tensor).  Checks: a Q8_0 tensor's bytes go into the runtime as they are (the
experts' gate|up|down order per expert included); the Q4_0 ones are converted, so both runtimes carry the same names,
shapes and kinds, every value finite, and the converted values within Q4_0's own error of the fixture - per expert, and
the hc down/inject split; source.txt says what happened; a type this library cannot dequantize ends the build naming the
tensor after dense.bin was started, leaves no half-written runtime behind and never costs the one that was there.
"""
from __future__ import annotations

import contextlib
import io
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _paths import gguf_lib  # noqa: E402
gguf = gguf_lib()
Q = gguf.GGMLQuantizationType
import mtp_qwen4_rt as RT  # noqa: E402

N, FF, NE, VOCAB, LR, HC = 2048, 512, 2, 64, 32, 64       # hidden, expert width, experts, vocab, hc low rank, hc width
Q8 = Q.Q8_0
OWN = Q.Q4_0                                             # a type the engine does not take


def values(seed: int = 0) -> dict[str, np.ndarray]:
    """The 28 tensors, float32, numpy rows = GGUF ne1 (dim 0 is the contiguous row width ne0)."""
    rng = np.random.default_rng(seed)
    r = lambda *shape: rng.standard_normal(shape, dtype=np.float32) * 0.05  # noqa: E731
    one = lambda k: 1.0 + r(k)  # noqa: E731
    return {
        "blk.40.nextn.eh_proj.weight": r(N, 2 * N),           # [out = N, in = 2N]: the embedding half and the hidden half
        "blk.40.nextn.enorm.weight": one(N),
        "blk.40.nextn.hnorm.weight": one(N),
        "blk.40.nextn.hc_head_down.weight": r(LR, HC),
        "blk.40.nextn.hc_head_up.weight": r(HC, LR),
        "blk.40.nextn.hc_head_norm.weight": one(HC),
        "blk.40.hc_attn_down_inject.weight": r(LR + 4, HC),   # fused: lr rows of down, then 4 rows of inject
        "blk.40.hc_attn_up.weight": r(HC, LR),
        "blk.40.hc_attn_norm.weight": one(HC),
        "blk.40.hc_ffn_down_inject.weight": r(LR + 4, HC),
        "blk.40.hc_ffn_up.weight": r(HC, LR),
        "blk.40.hc_ffn_norm.weight": one(HC),
        "blk.40.attn_q.weight": r(N, N), "blk.40.attn_k.weight": r(N // 4, N),
        "blk.40.attn_v.weight": r(N // 4, N), "blk.40.attn_output.weight": r(N, N),
        "blk.40.attn_q_norm.weight": one(N), "blk.40.attn_k_norm.weight": one(N),
        "blk.40.ffn_gate_shexp.weight": r(FF, N), "blk.40.ffn_up_shexp.weight": r(FF, N),
        "blk.40.ffn_down_shexp.weight": r(N, FF),
        "blk.40.ffn_gate_inp.weight": r(NE, N), "blk.40.ffn_gate_inp_shexp.weight": one(N),
        "token_embd.weight": r(VOCAB, N), "output.weight": r(VOCAB, N),
        "blk.40.ffn_gate_exps.weight": r(NE, FF, N), "blk.40.ffn_up_exps.weight": r(NE, FF, N),
        "blk.40.ffn_down_exps.weight": r(NE, N, FF),
    }


QUANTIZABLE = ("eh_proj", "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output", "shexp",
               "token_embd", "output", "_exps", "hc_attn", "hc_ffn", "hc_head_down", "hc_head_up")


def is_quant(name: str) -> bool:
    """A 2-D/3-D tensor the tool writes as q8_0 (the norms and the router's gate are 1-D F32 rows in every real file)."""
    return "norm" not in name and "gate_inp" not in name and any(k in name for k in QUANTIZABLE)


def q_bytes(arr: np.ndarray, dt: Q) -> np.ndarray:
    """The array's rows quantized as `dt`: uint8 [rows, row_bytes] (what the writer wants for a quantized tensor)."""
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    return np.frombuffer(gguf.quants.quantize(flat, dt), np.uint8).reshape(*arr.shape[:-1], -1)   # the leading dims stay


def write_block(path: Path, dtypes: dict[str, Q]) -> dict[str, Q]:
    """The 28 tensors, each in `dtypes` or F32.  -> the type every tensor was written in."""
    written: dict[str, Q] = {}
    w = gguf.GGUFWriter(str(path), arch="qwen4exp")
    for name, arr in values().items():
        dt = dtypes.get(name, Q.F32)
        if dt == Q.F32:
            w.add_tensor(name, arr)
        else:
            w.add_tensor(name, q_bytes(arr, dt), raw_dtype=dt)
        written[name] = dt
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return written


def dense_table(out: Path) -> dict[str, tuple[str, int, int, int, int]]:
    rows = {}
    for line in (out / "dense.txt").read_text(encoding="utf-8").splitlines():
        name, kind, r, cols, off, size = line.split()
        rows[name] = (kind, int(r), int(cols), int(off), int(size))
    return rows


def dense_values(out: Path, name: str) -> np.ndarray:
    """One dense tensor dequantized from the runtime, [rows, cols]."""
    kind, rows, cols, off, size = dense_table(out)[name]
    raw = np.frombuffer((out / "dense.bin").read_bytes()[off:off + size], np.uint8)
    t = {"q8_0": Q.Q8_0, "bf16": Q.BF16, "f32": None}[kind]
    v = raw.view("<f4") if t is None else gguf.quants.dequantize(raw, t)
    return np.asarray(v, dtype=np.float32).reshape(rows, cols)


def rel_rms(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)) / (np.sqrt(np.mean(b.astype(np.float64) ** 2)) + 1e-30))


class Runtime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # a class cleanup, not tearDownClass: it runs after a failed setUpClass too (and /tmp is RAM on the reference box)
        cls.tmp = Path(tempfile.mkdtemp(prefix="mtp-rt-test-"))
        cls.addClassCleanup(shutil.rmtree, cls.tmp, ignore_errors=True)
        cls.q8, cls.own = cls.tmp / "q8.gguf", cls.tmp / "own.gguf"
        write_block(cls.q8, {n: Q8 for n in values() if is_quant(n)})
        write_block(cls.own, {n: OWN for n in values() if is_quant(n)})
        cls.rt_q8, cls.rt_own = cls.tmp / "rt-q8", cls.tmp / "rt-own"
        for src, out in ((cls.q8, cls.rt_q8), (cls.own, cls.rt_own)):
            argv = sys.argv
            sys.argv = ["mtp_qwen4_rt.py", "--gguf", str(src), "--out", str(out)]
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    assert RT.main() == 0
            finally:
                sys.argv = argv

    def test_a_q8_0_file_is_taken_as_it_is(self):
        table = dense_table(self.rt_q8)
        self.assertEqual(len(table), 28)
        self.assertEqual({k for k, *_ in table.values()}, {"q8_0", "f32", "bf16"})
        kind, rows, cols, off, size = table["self_attn.q_proj.weight"]
        self.assertEqual((kind, rows, cols), ("q8_0", N, N))
        t = {t.name: t for t in gguf.GGUFReader(str(self.q8)).tensors}["blk.40.attn_q.weight"]
        with open(self.rt_q8 / "dense.bin", "rb") as f:
            f.seek(off)
            self.assertEqual(f.read(size), np.ascontiguousarray(t.data).tobytes())      # the bytes, not a re-quantization
        # the experts: each expert's gate rows, up rows, down rows, as they sit in the file
        T = {t.name: t for t in gguf.GGUFReader(str(self.q8)).tensors}
        gu_row, d_row = (N // 32) * 34, (FF // 32) * 34
        want = b"".join(
            np.ascontiguousarray(T["blk.40.ffn_gate_exps.weight"].data).reshape(NE, FF, gu_row)[e].tobytes()
            + np.ascontiguousarray(T["blk.40.ffn_up_exps.weight"].data).reshape(NE, FF, gu_row)[e].tobytes()
            + np.ascontiguousarray(T["blk.40.ffn_down_exps.weight"].data).reshape(NE, N, d_row)[e].tobytes()
            for e in range(NE))
        self.assertEqual((self.rt_q8 / "experts.bin").read_bytes(), want)
        self.assertTrue((self.rt_q8 / "source.txt").read_text(encoding="utf-8").splitlines()[1].startswith("nothing was converted"))

    def test_the_models_own_types_are_converted_to_q8_0_with_their_values(self):
        self.assertEqual(dense_table(self.rt_q8), dense_table(self.rt_own))          # the same runtime, name for name
        self.assertEqual((self.rt_q8 / "experts.txt").read_bytes(), (self.rt_own / "experts.txt").read_bytes())
        vals = values()
        def scales(buf: bytes) -> np.ndarray:                 # the fp16 scale of every Q8_0 block
            return np.frombuffer(buf, np.uint8).reshape(-1, 34)[:, :2].copy().view(np.float16).astype(np.float32)
        for name in ("dense.bin", "experts.bin"):
            self.assertEqual((self.rt_q8 / name).stat().st_size, (self.rt_own / name).stat().st_size)
        dense = (self.rt_own / "dense.bin").read_bytes()
        for name, (kind, _r, _c, off, size) in dense_table(self.rt_own).items():
            if kind == "q8_0":
                self.assertTrue(np.isfinite(scales(dense[off:off + size])).all(), name)       # no NaN or Inf scale anywhere
        self.assertTrue(np.isfinite(scales((self.rt_own / "experts.bin").read_bytes())).all())
        # a converted dense weight is faithful to what the file holds (the Q4_0 values themselves: the Q8_0 re-encoding adds
        # under 1 %), and within Q4_0's OWN error of the original values - 8.5 % rms on Gaussian values at 4 bits and one fp16
        # scale per 32 (the real K-quants keep 6-bit scales per super-block: 7.7 % measured on the experts)
        held = {t.name: t for t in gguf.GGUFReader(str(self.own)).tensors}
        deq = lambda name: gguf.quants.dequantize(np.asarray(held[name].data).reshape(-1), OWN).astype(np.float32).reshape(  # noqa: E731
            held[name].shape[1], held[name].shape[0])
        eh = deq("blk.40.nextn.eh_proj.weight")
        for name, src, original in (("self_attn.q_proj.weight", deq("blk.40.attn_q.weight"), vals["blk.40.attn_q.weight"]),
                                    ("token_embd.weight", deq("token_embd.weight"), vals["token_embd.weight"]),
                                    ("fc_embedding.weight", eh[:, :N], vals["blk.40.nextn.eh_proj.weight"][:, :N]),
                                    ("fc_hidden.weight", eh[:, N:], vals["blk.40.nextn.eh_proj.weight"][:, N:])):
            got = dense_values(self.rt_own, name)
            self.assertEqual(got.shape, src.shape, name)
            self.assertLess(rel_rms(got, src), 0.01, (name, "faithful to the file"))
            self.assertLess(rel_rms(got, original), 0.12, (name, "within Q4_0's own error"))
        # the hc fused tensor, itself Q4_0 here, is written bf16 split into its down rows and its 4 inject rows
        x = deq("blk.40.hc_attn_down_inject.weight")             # itself Q4_0 here: dequantized, then written bf16
        down = dense_values(self.rt_own, "attn_hyper_connection.input_mix_weight_down.weight")
        self.assertEqual(down.shape, (LR, HC))
        self.assertLess(rel_rms(down, x[:LR]), 0.01)
        self.assertLess(rel_rms(dense_values(self.rt_own, "attn_hyper_connection.block_inject_weight.weight"), x[LR:]), 0.01)
        # per expert: the blob is [gate | up | down] of THAT expert, in the fixture's row order (pins the 3-D reshape)
        gu_row, d_row = (N // 32) * 34, (FF // 32) * 34
        blob = 2 * FF * gu_row + N * d_row
        raw = (self.rt_own / "experts.bin").read_bytes()
        expert_bytes = lambda name, rows: np.ascontiguousarray(held[name].data).reshape(NE, rows, -1)  # noqa: E731
        for e in range(NE):
            b = np.frombuffer(raw[e * blob:(e + 1) * blob], np.uint8)
            g = gguf.quants.dequantize(b[:FF * gu_row], Q.Q8_0).astype(np.float32).reshape(FF, N)
            u = gguf.quants.dequantize(b[FF * gu_row:2 * FF * gu_row], Q.Q8_0).astype(np.float32).reshape(FF, N)
            d = gguf.quants.dequantize(b[2 * FF * gu_row:], Q.Q8_0).astype(np.float32).reshape(N, FF)
            for got, name, shape in ((g, "blk.40.ffn_gate_exps.weight", (FF, N)), (u, "blk.40.ffn_up_exps.weight", (FF, N)),
                                     (d, "blk.40.ffn_down_exps.weight", (N, FF))):
                self.assertTrue(np.isfinite(got).all())
                file_rows = expert_bytes(name, shape[0])[e]
                ref = gguf.quants.dequantize(file_rows.reshape(-1), OWN).astype(np.float32).reshape(*shape)
                self.assertLess(rel_rms(got, ref), 0.01, name)                      # that expert's own rows, in order
                self.assertLess(rel_rms(got, vals[name][e]), 0.12, name)            # and near the original values
        src = (self.rt_own / "source.txt").read_text(encoding="utf-8").splitlines()
        self.assertTrue(src[0].startswith(str(self.own.resolve())), src[0])
        self.assertEqual(src[1], "converted to q8_0: Q4_0 x13 (the model's own block carries the quant's types)")

    def test_an_error_names_the_tensor_and_leaves_the_runtime_that_was_there(self):
        out = self.tmp / "rt-kept"
        out.mkdir()
        (out / "dense.txt").write_text("the one that was there\n", encoding="utf-8")
        (out / "draft_vocab.bin").write_bytes(b"vocab")
        real = gguf.quants.dequantize

        def refusing(data, dtype):                        # refuses from output.weight on: after 26 tensors reached the stage
            if int(dtype) == int(OWN):
                raise NotImplementedError("no reader for this type")
            return real(data, dtype)

        argv = sys.argv
        sys.argv = ["mtp_qwen4_rt.py", "--gguf", str(self.own), "--out", str(out)]
        try:
            with mock.patch.object(RT.gguf.quants, "dequantize", refusing), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    RT.main()
        finally:
            sys.argv = argv
        self.assertIn("blk.40.nextn.eh_proj.weight is Q4_0: this library cannot dequantize it", str(caught.exception))
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["dense.txt", "draft_vocab.bin"])   # nothing half-written, nothing lost
        self.assertEqual((out / "dense.txt").read_text(encoding="utf-8"), "the one that was there\n")
        for leftover in (out.with_name(out.name + ".tmp"), out.with_name(out.name + ".old")):
            self.assertFalse(leftover.exists())

    def test_a_rebuild_replaces_the_whole_directory_and_keeps_what_beside_it(self):
        out = self.tmp / "rt-rebuilt"
        out.mkdir()
        (out / "draft_vocab.bin").write_bytes(b"vocab")
        argv = sys.argv
        sys.argv = ["mtp_qwen4_rt.py", "--gguf", str(self.q8), "--out", str(out)]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(RT.main(), 0)
        finally:
            sys.argv = argv
        self.assertEqual((out / "draft_vocab.bin").read_bytes(), b"vocab")
        self.assertEqual(sorted(p.name for p in out.iterdir()),
                         ["dense.bin", "dense.txt", "draft_vocab.bin", "experts.bin", "experts.txt", "source.txt"])
        self.assertFalse(out.with_name(out.name + ".old").exists())


if __name__ == "__main__":
    unittest.main()

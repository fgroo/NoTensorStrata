"""tools/mtp_qwen4_rt.py - a Qwen4-35B-A3B MTP block as a Strata drafter runtime.

Two files hold that block, and both are 41-block qwen4exp files: `blk.40.*` (a full attention block with
hyper-connections and a shared expert), `blk.40.nextn.*` (eh_proj / enorm / hnorm and the hc head), `token_embd` and
`output`:
  * the published sidecar (`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`, 2.0 GB): every dense tensor and the experts Q8_0 - the
    more precise drafter, the setup's first choice;
  * the block inside the model's own shard 1 (Unsloth's UD-* and ISTA-DASLab's GSQ-RCO alike; tools/qwen4_split_gguf.py
    --mtp-out writes it out, 1.2 GB): it carries the quant's own types (Q4_K, IQ4_NL, Q6_K ...), a little less precise
    - what the setup builds from when the sidecar is not at hand.
The engine's drafter runtime (`core/mtp.cpp`) is Flash-Next's `fc_*` layout, and it takes q8_0 / f32 / bf16.  The two
are the same computation written differently:

  fc_embedding  = eh_proj[:, :N]      (the token-embedding half)      applied to enorm(e)
  fc_hidden     = eh_proj[:, N:]      (the hidden half)               applied per hc stream to hnorm(h)
  hyper_connection_mixer.*            <- nextn.hc_head_* (the low-rank head)
  attn_hyper_connection.*             <- hc_attn_* (down+inject fused in the sidecar)
  mlp_hyper_connection.*              <- hc_ffn_*
  self_attn.*                         <- attn_*
  mlp.shared_expert.*                 <- ffn_*_shexp

Dense tensors are Q8_0 (or F32/1-D norms, BF16 for the hyper-connection projections), matching what
tools/mtp_rt.py writes.  A Q8_0 tensor's bytes go in as they are; a tensor of any other type is dequantized and
written as Q8_0, once, here - never labelled what it is not, and a type that cannot be dequantized ends the build
naming the tensor.  The routed experts go the same way: sliced per expert into the native `[gate rows | up rows |
down rows]` blob.

The runtime is built in `<out>.tmp` beside its target and moved in when it is whole: an error leaves no half-written
runtime behind and never costs the one that was there.  `source.txt` names the file it was built from and what was
converted.

    python tools/mtp_qwen4_rt.py --gguf MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --out mtp/rt
    python tools/mtp_qwen4_rt.py --gguf strata/mtp-from-shard.gguf --out mtp/rt

Then run the engine with `--mtp mtp/rt --spec 4`.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _paths import gguf_lib  # noqa: E402
gguf = gguf_lib()
Q = gguf.GGMLQuantizationType


def q8_0(values: np.ndarray) -> bytes:
    return gguf.quants.quantize(np.ascontiguousarray(values, dtype=np.float32).reshape(-1), Q.Q8_0).tobytes()


def bf16(values: np.ndarray) -> bytes:
    return gguf.quants.quantize(np.ascontiguousarray(values, dtype=np.float32).reshape(-1), Q.BF16).tobytes()


def f32(values: np.ndarray) -> bytes:
    return np.ascontiguousarray(values, dtype="<f4").reshape(-1).tobytes()


class Out:
    def __init__(self, path: Path):
        self.path = path
        self.lines: list[str] = []
        self.off = 0
        self.f = open(path / "dense.bin", "wb")

    def add(self, name: str, kind: str, rows: int, cols: int, raw: bytes) -> None:
        pad = (-self.off) % 256
        if pad:
            self.f.write(b"\0" * pad)
            self.off += pad
        self.f.write(raw)
        self.lines.append(f"{name} {kind} {rows} {cols} {self.off} {len(raw)}")
        self.off += len(raw)

    def close(self) -> int:
        self.f.close()
        (self.path / "dense.txt").write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        return self.off


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--plus-one-norms", action="store_true",
                    help="GemmaRMSNorm weights are stored as w-1: add 1 before writing (the Flash-Next checkpoint's convention)")
    a = ap.parse_args()
    out = Path(a.out)
    stage = out.with_name(out.name + ".tmp")
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    opened: list[Out] = []                               # the writer build() opened, for the cleanup below
    try:
        summary, source_line = build(a, stage, opened)
    except BaseException:
        if opened and not opened[0].f.closed:
            opened[0].f.close()                          # a file still open cannot go on Windows
        shutil.rmtree(stage, ignore_errors=True)       # no half-written runtime, and the one in `out` is untouched
        raise
    # what the setup keeps beside the runtime (the vocabulary) travels with it; then the whole directory changes at once
    if out.is_dir():
        for name in os.listdir(out):
            if not (stage / name).exists():
                shutil.copy2(out / name, stage / name)
    old = out.with_name(out.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    if out.is_dir():
        os.replace(out, old)
    try:
        os.replace(stage, out)
    except BaseException:
        if old.is_dir():
            os.replace(old, out)
        raise
    shutil.rmtree(old, ignore_errors=True)
    print(f"wrote {out}: {summary}")
    print(f"  source.txt: {source_line}")
    return 0


def build(a: argparse.Namespace, out: Path, opened: list) -> tuple[str, str]:
    r = gguf.GGUFReader(a.gguf)
    T = {t.name: t for t in r.tensors}
    read_types: dict[str, str] = {}                     # every tensor read, by the type it came in as

    def vals(name: str) -> np.ndarray:
        t = T[name]
        read_types[name] = type_name(t)
        try:
            return gguf.quants.dequantize(np.asarray(t.data).reshape(-1), t.tensor_type).astype(np.float32, copy=False)
        except NotImplementedError as e:               # a type this library cannot dequantize: said, never mislabelled
            raise SystemExit(f"{t.name} is {type_name(t)}: this library cannot dequantize it ({e})") from None

    def mat(name: str) -> np.ndarray:
        """numpy [out, in] float32."""
        t = T[name]
        ne0 = int(t.shape[0])
        ne1 = int(t.shape[1]) if len(t.shape) > 1 else 1
        return vals(name).reshape(ne1, ne0)

    def is_q8(t) -> bool:
        return int(t.tensor_type) == int(Q.Q8_0)

    def type_name(t) -> str:
        return getattr(t.tensor_type, "name", str(t.tensor_type))

    def raw_bytes(name: str) -> bytes:
        """A Q8_0 tensor's bytes as they are; anything else dequantized and written as Q8_0 (the engine's kinds are q8_0 / f32 / bf16)."""
        t = T[name]
        if is_q8(t):
            read_types[name] = "Q8_0"
            return np.ascontiguousarray(t.data).tobytes()
        return q8_0(vals(name))

    def norm_values(name: str) -> np.ndarray:
        v = vals(name)
        return v + 1.0 if a.plus_one_norms else v

    o = Out(out)
    opened.append(o)
    # ---- input branches: eh_proj -> fc_embedding | fc_hidden (columns 0..N-1 = embedding, N..2N-1 = hidden)
    eh = mat("blk.40.nextn.eh_proj.weight")
    n = 2048
    assert eh.shape == (n, 2 * n), eh.shape
    o.add("fc_embedding.weight", "q8_0", n, n, q8_0(eh[:, :n]))
    o.add("fc_hidden.weight", "q8_0", n, n, q8_0(eh[:, n:]))
    o.add("pre_fc_norm_embedding.weight", "f32", 1, n, f32(norm_values("blk.40.nextn.enorm.weight")))
    hn = norm_values("blk.40.nextn.hnorm.weight")
    o.add("pre_fc_norm_hidden.weight", "f32", 1, hn.size, f32(hn))

    # ---- the hc head (the mixer after the MTP block)
    hm = mat("blk.40.nextn.hc_head_down.weight")     # [hc_lr, hc_dim]
    hu = mat("blk.40.nextn.hc_head_up.weight")       # [hc_dim, hc_lr]
    o.add("hyper_connection_mixer.input_mix_weight_down.weight", "bf16", hm.shape[0], hm.shape[1], bf16(hm))
    o.add("hyper_connection_mixer.input_mix_weight_up.weight", "bf16", hu.shape[0], hu.shape[1], bf16(hu))
    hc_norm = norm_values("blk.40.nextn.hc_head_norm.weight")
    o.add("hyper_connection_mixer.hc_norm.weight", "f32", 1, hc_norm.size, f32(hc_norm))

    # ---- attention / FFN hyper-connections: the sidecar fuses down+inject in one [hc_dim, hc_lr+hc] tensor
    def hc_pair(prefix: str, down_inject: str, up: str, norm: str) -> None:
        x = mat(down_inject)                          # [hc_lr + hc, hc_dim]
        lr = x.shape[0] - 4
        o.add(prefix + ".input_mix_weight_down.weight", "bf16", lr, x.shape[1], bf16(x[:lr]))
        o.add(prefix + ".block_inject_weight.weight", "bf16", 4, x.shape[1], bf16(x[lr:]))
        u = mat(up)
        o.add(prefix + ".input_mix_weight_up.weight", "bf16", u.shape[0], u.shape[1], bf16(u))
        g = norm_values(norm)
        o.add(prefix + ".hc_norm.weight", "f32", 1, g.size, f32(g))

    hc_pair("attn_hyper_connection", "blk.40.hc_attn_down_inject.weight", "blk.40.hc_attn_up.weight",
            "blk.40.hc_attn_norm.weight")
    hc_pair("mlp_hyper_connection", "blk.40.hc_ffn_down_inject.weight", "blk.40.hc_ffn_up.weight",
            "blk.40.hc_ffn_norm.weight")

    # ---- attention projections (Q8_0 in, Q8_0 out) and their norms
    for src, dst in (("blk.40.attn_q.weight", "self_attn.q_proj.weight"),
                     ("blk.40.attn_k.weight", "self_attn.k_proj.weight"),
                     ("blk.40.attn_v.weight", "self_attn.v_proj.weight"),
                     ("blk.40.attn_output.weight", "self_attn.o_proj.weight")):
        t = T[src]
        o.add(dst, "q8_0", int(t.shape[1]), int(t.shape[0]), raw_bytes(src))
    for src, dst in (("blk.40.attn_q_norm.weight", "self_attn.q_norm.weight"),
                     ("blk.40.attn_k_norm.weight", "self_attn.k_norm.weight")):
        g = norm_values(src)
        o.add(dst, "f32", 1, g.size, f32(g))

    # ---- the shared expert, its gate, and the router
    for src, dst in (("blk.40.ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight"),
                     ("blk.40.ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight")):
        t = T[src]
        o.add(dst, "q8_0", int(t.shape[1]), int(t.shape[0]), raw_bytes(src))
    t = T["blk.40.ffn_down_shexp.weight"]
    o.add("mlp.shared_expert.down_proj.weight", "q8_0", int(t.shape[1]), int(t.shape[0]), raw_bytes("blk.40.ffn_down_shexp.weight"))
    # the runtime reads both of these through bf16(): the router scores and the shared-expert gate are BF16
    rg = mat("blk.40.ffn_gate_inp.weight")
    o.add("mlp.gate.weight", "bf16", rg.shape[0], rg.shape[1], bf16(rg))
    sg = vals("blk.40.ffn_gate_inp_shexp.weight")
    o.add("mlp.shared_expert_gate.weight", "bf16", 1, sg.size, bf16(sg))

    # ---- embedding / head
    for src in ("token_embd.weight", "output.weight"):
        t = T[src]
        o.add(src, "q8_0", int(t.shape[1]), int(t.shape[0]), raw_bytes(src))

    dense_bytes = o.close()

    # ---- routed experts: Q8_0 gate/up/down per expert -> the native [gate | up | down] blob
    gt, ut, dt = T["blk.40.ffn_gate_exps.weight"], T["blk.40.ffn_up_exps.weight"], T["blk.40.ffn_down_exps.weight"]
    ne = int(gt.shape[2])
    h, ff = int(gt.shape[0]), int(gt.shape[1])
    gu_row = (h // 32) * 34
    d_row = (ff // 32) * 34

    def expert_bytes(t, rows: int, cols: int, row_bytes: int) -> np.ndarray:
        """Each expert's [rows, row_bytes] of Q8_0: the tensor's own bytes when it is Q8_0, else its rows dequantized and Q8_0."""
        if is_q8(t):
            read_types[t.name] = "Q8_0"
            return np.ascontiguousarray(t.data).reshape(ne, rows, row_bytes)
        raw = np.asarray(t.data).reshape(ne, -1)        # one expert at a time: ~20 MB, not the whole projection
        read_types[t.name] = type_name(t)
        out_rows = []
        for e in range(ne):
            v = gguf.quants.dequantize(raw[e], t.tensor_type).astype(np.float32, copy=False).reshape(rows, cols)
            out_rows.append(np.frombuffer(q8_0(v), np.uint8).reshape(rows, row_bytes))
        return np.stack(out_rows)

    gbytes = expert_bytes(gt, ff, h, gu_row)
    ubytes = expert_bytes(ut, ff, h, gu_row)
    dbytes = expert_bytes(dt, h, ff, d_row)
    blob = 2 * ff * gu_row + h * d_row
    with open(out / "experts.bin", "wb") as f:
        for e in range(ne):
            f.write(gbytes[e].tobytes())
            f.write(ubytes[e].tobytes())
            f.write(dbytes[e].tobytes())
    (out / "experts.txt").write_text(
        "format native\n"
        f"gu_type {int(Q.Q8_0)}\n"
        f"d_type {int(Q.Q8_0)}\n"
        f"n_expert {ne}\n"
        f"n_embd {h}\n"
        f"n_ff {ff}\n"
        f"blob_bytes {blob}\n",
        encoding="utf-8")
    # what was converted: a dense weight or an expert that came in as anything but Q8_0 and is written q8_0 (the engine's
    # kind).  The hc projections and the router are written bf16 and the norms f32 from their values whatever they came
    # as - the layout's own convention, not a conversion.
    layout_own = ("hc_attn", "hc_ffn", "hc_head", "ffn_gate_inp", "norm", "enorm", "hnorm")
    came: dict[str, int] = {}
    for name, src in read_types.items():
        if src != "Q8_0" and not any(k in name for k in layout_own):
            came[src] = came.get(src, 0) + 1
    if came:
        source_line = "converted to q8_0: " + ", ".join(f"{src} x{n}" for src, n in sorted(came.items())) \
                      + " (the model's own block carries the quant's types)"
    else:
        source_line = ("nothing was converted: the dense weights and the experts came in Q8_0 (the hc projections are "
                       "written bf16 and the norms f32 from their values, as the layout has them)")
    (out / "source.txt").write_text(f"{Path(a.gguf).resolve()}\n{source_line}\n", encoding="utf-8")
    return (f"dense.bin {dense_bytes} B ({len(o.lines)} tensors), experts.bin {ne * blob} B "
            f"({ne} x {blob} B Q8_0)"), source_line


if __name__ == "__main__":
    raise SystemExit(main())

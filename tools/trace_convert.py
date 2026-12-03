#!/usr/bin/env python3
"""strata --dump-routing trace converter + rank-320 predictor precision eval (task-7).

Input: a strata generate --dump-routing capture (optionally with STRATA_DUMP_X=1 x rows).
Record stream (little-endian):
  routing record: [i32 layer][i32 k][i32 ids x k][f32 weights x k]   (one per token per layer call)
  x block:        [i32 'STRX'][i32 layer][i32 n_tok][i32 n_embd][f32 x n_tok*n_embd]  (after the
                  call's routing records; writers: drive_pool / drive_pool_multi in generate.cpp)

Subcommands:
  convert  write the predictor trainer's formats:
             router-trace.bin [u32 layer][u32 ne0][u32 tok_read][f32 * ne0 * tok_read]
             moe-trace.bin    [u32 layer][u64 step][u32 n][u32 ids x n]  (weights dropped: the
                              trainer's reader advances exactly 16 + 4n bytes)
  eval     precision of infrastructure/models/predictor/best-predictor-lowrank-r320-f16.npz on the
           captured distribution. Mirrors the fork's moe_predictor low-rank path EXACTLY
           (src/llama-moe-prefetch.h): z = U_i @ x, scores = b_i + M-adds + V_i @ z, top-k by
           score desc with lower-index tie-break, lr_act from the npz (0 = linear). horizon=1:
           head i consumes the x rows of trace layer i-1 and is scored against layer i's actual ids.

Pairing rule: x rows and routing records are written in the same call order, so the i-th x row of
layer L pairs with the i-th routing record of layer L.
"""

import argparse
import struct
import sys

import numpy as np

STRX_MAGIC = 0x58525453  # 'STRX' little-endian
N_EMBD = 2560
N_EXPERTS = 512
N_HIST = 3


def parse_dump(path):
    """Returns ({layer: [ids(T,k) in file order]}, {layer: [x(T,2560) in file order]})."""
    ids_by_layer, x_by_layer = {}, {}
    pending = []  # routing records of the current call, awaiting their x block
    with open(path, "rb") as f:
        data = f.read()
    off, n = 0, len(data)
    while off < n:
        (magic,) = struct.unpack_from("<i", data, off)
        if magic == STRX_MAGIC:
            if not pending:
                sys.exit(f"trace_convert: x block at {off} with no routing records before it")
            layer, n_tok, ne0 = struct.unpack_from("<iii", data, off + 4)
            off += 16
            rows = np.frombuffer(data, dtype="<f4", count=ne0 * n_tok, offset=off).copy()
            off += 4 * ne0 * n_tok
            rec_layer = pending[-1][0]
            if layer != rec_layer or n_tok != len(pending):
                sys.exit(f"trace_convert: x block layer {layer} n_tok {n_tok} does not match the "
                         f"{len(pending)} pending routing records of layer {rec_layer}")
            if ne0 != N_EMBD:
                sys.exit(f"trace_convert: x block ne0 {ne0} != {N_EMBD}")
            ids_by_layer.setdefault(layer, []).extend(ids for _, ids in pending)
            x_by_layer.setdefault(layer, []).append(rows.reshape(n_tok, ne0))
            pending = []
            continue
        layer, k = struct.unpack_from("<ii", data, off)
        off += 8
        ids = np.frombuffer(data, dtype="<i4", count=k, offset=off).copy()
        off += 4 * k + 4 * k  # ids + weights (weights unused)
        pending.append((layer, ids))
    if pending:
        sys.exit(f"trace_convert: {len(pending)} trailing routing records with no x block "
                 f"(was the dump written without STRATA_DUMP_X=1?)")
    ids_by_layer = {l: np.stack(v) for l, v in ids_by_layer.items()}
    x_by_layer = {l: np.concatenate(v, axis=0) for l, v in x_by_layer.items()}
    for l in ids_by_layer:
        if len(x_by_layer.get(l, [])) != len(ids_by_layer[l]):
            sys.exit(f"trace_convert: layer {l} has {len(ids_by_layer[l])} id rows but "
                     f"{len(x_by_layer.get(l, []))} x rows")
    return ids_by_layer, x_by_layer


def cmd_convert(args):
    ids_by_layer, x_by_layer = parse_dump(args.dump)
    with open(args.router_out, "wb") as r, open(args.moe_out, "wb") as m:
        for layer in sorted(x_by_layer):
            x = x_by_layer[layer]
            r.write(struct.pack("<III", layer, x.shape[1], x.shape[0]))
            r.write(x.astype("<f4", copy=False).tobytes())
        step = {l: 0 for l in ids_by_layer}
        for layer in sorted(ids_by_layer):
            for ids in ids_by_layer[layer]:
                m.write(struct.pack("<IQI", layer, step[layer], len(ids)))
                m.write(ids.astype("<u4", copy=False).tobytes())
                step[layer] += 1
    for l in sorted(ids_by_layer):
        print(f"layer {l:3d}: {len(ids_by_layer[l]):6d} tokens, k={ids_by_layer[l].shape[1]}, "
              f"ne0={x_by_layer[l].shape[1]}")


def load_npz(path):
    z = np.load(path)
    horizon = int(z["horizon"][0]) if "horizon" in z.files else 1
    lr_act = int(z["lr_act"][0]) if "lr_act" in z.files else 0
    if horizon != 1:
        sys.exit(f"trace_convert: npz horizon {horizon} != 1 (the eval pairs head i with x_(i-1))")
    heads = {}
    for name in z.files:
        if name.startswith("U"):
            i = int(name[1:])
            heads[i] = {
                "U": z[f"U{i}"].astype(np.float32),
                "V": z[f"V{i}"].astype(np.float32),
                "b": z[f"b{i}"].astype(np.float32),
            }
            if lr_act != 0:
                sys.exit(f"trace_convert: lr_act {lr_act} != 0 (linear bottleneck assumed)")
    return heads, horizon, lr_act


def top_k(scores, k):
    # exact mirror of predict_hist's partial order: score desc, index asc on ties
    return np.argsort(-scores, axis=1, kind="stable")[:, :k]


def cmd_eval(args):
    ids_by_layer, x_by_layer = parse_dump(args.dump)
    heads, horizon, _ = load_npz(args.npz)
    layers = sorted(set(ids_by_layer) & set(x_by_layer))
    print(f"trace layers {layers[0]}..{layers[-1]} ({len(layers)} routed layers), "
          f"heads {min(heads)}..{max(heads)}, horizon {horizon}, k {args.k}")
    if args.hist:
        for i in layers:
            if i not in heads:
                continue
            heads[i]["M"] = np.load(args.npz)[f"M{i}"].astype(np.float32).reshape(N_HIST, N_EXPERTS, N_EXPERTS)

    table = []
    for shift in args.align:
        per_layer = []
        for i in layers:
            h = i + shift
            if h not in heads or (i - horizon) not in x_by_layer:
                continue
            head = heads[h]
            X = x_by_layer[i - horizon].astype(np.float32)
            S = head["b"] + (X @ head["U"].T) @ head["V"].T
            if args.hist:
                for slot in range(N_HIST):
                    prev = i - 1 - slot
                    if prev not in ids_by_layer:
                        continue
                    S += head["M"][slot][ids_by_layer[prev]].sum(axis=1)
                if all((i - 1 - s) in ids_by_layer for s in range(N_HIST)) is False and len(per_layer) == 0:
                    print("(hist variant: layers without a full 3-layer history are scored on the "
                          "shorter history they have)")
            pred = top_k(S, args.k)
            actual = ids_by_layer[i][: len(pred)]
            ov = np.array([len(set(p) & set(a)) for p, a in zip(pred, actual)])
            per_layer.append((i, len(ov), (ov >= 1).mean(), ov.mean() / args.k))
        hits = np.array([r[2] for r in per_layer])
        prec = np.array([r[3] for r in per_layer])
        pooled_tok = sum(r[1] for r in per_layer)
        print(f"\n== align {shift:+d} (head = trace layer {shift:+d}), "
              f"{len(per_layer)} layers, {pooled_tok} (layer,token) pairs ==")
        print(f"{'layer':>5} {'tokens':>7} {'hits@10':>8} {'prec@10':>8}")
        for i, n, h10, p10 in per_layer:
            print(f"{i:5d} {n:7d} {h10:8.4f} {p10:8.4f}")
        print(f"{'mean':>5} {'':>7} {hits.mean():8.4f} {prec.mean():8.4f}")
        print(f"{'std':>5} {'':>7} {hits.std():8.4f} {prec.std():8.4f}")
        table.append((shift, hits.mean(), hits.std(), prec.mean(), prec.std()))
    if len(args.align) > 1:
        print("\nsummary (hits@10 mean+-std / precision@10 mean+-std):")
        for s, hm, hs, pm, ps in table:
            print(f"  align {s:+d}: {hm:.4f}+-{hs:.4f}  {pm:.4f}+-{ps:.4f}")



def cmd_export_m(args):
    import numpy as np
    z = np.load(args.npz)
    b_all = np.zeros((48, 512), dtype="<f4")
    sc_all = np.zeros((48, 3), dtype="<f4")
    q8_all = np.zeros((48, 3, 512, 512), dtype=np.int8)
    for l in range(48):
        if f"b{l}" in z.files:
            b_all[l] = z[f"b{l}"].astype(np.float32)
        if f"M{l}" in z.files:
            m = z[f"M{l}"].astype(np.float32).reshape(3, 512, 512)
            for s_i in range(3):
                amax = float(np.max(np.abs(m[s_i])))
                sc = amax / 127.0 if amax > 0 else 1.0
                sc_all[l, s_i] = sc
                q8_all[l, s_i] = np.clip(np.round(m[s_i] / sc), -127, 127).astype(np.int8)
    with open(args.out, "wb") as f:
        f.write(b_all.tobytes() + sc_all.tobytes() + q8_all.tobytes())
    print(f"wrote {args.out}: b 48x512 f32 + scale 48x3 f32 + q8 M 48x3x512x512 i8")

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert", help="dump -> router-trace.bin + moe-trace.bin (trainer formats)")
    c.add_argument("dump")
    c.add_argument("--router-out", required=True)
    c.add_argument("--moe-out", required=True)
    c.set_defaults(fn=cmd_convert)
    m = sub.add_parser("export-m", help="export M/b from a predictor npz to the int8 L3-lookahead table")
    m.add_argument("--npz", required=True)
    m.add_argument("--out", required=True)
    m.set_defaults(fn=cmd_export_m)
    e = sub.add_parser("eval", help="predictor precision on the captured distribution")
    e.add_argument("dump")
    e.add_argument("--npz", default="infrastructure/models/predictor/best-predictor-lowrank-r320-f16.npz")
    e.add_argument("--k", type=int, default=10)
    e.add_argument("--horizon", type=int, default=1, help="must match the npz (checked)")
    e.add_argument("--hist", action="store_true", help="add the M multihot head from the actual ids "
                   "of the previous 3 routed layers (the runtime prefetch path's history term)")
    e.add_argument("--align", type=int, nargs="+", default=[0],
                   help="head-index shift(s) to test: eval head (layer+align); the trainer's mapping "
                   "is align 0, use e.g. 0 -1 to pin the head-to-strata-layer mapping empirically")
    e.set_defaults(fn=cmd_eval)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()

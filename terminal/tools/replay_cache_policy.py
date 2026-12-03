"""Offline replay of a --dump-routing trace through the expert cache policies.

    python replay_cache_policy.py TRACE.bin PROFILE.bin SLOTS [--every 4 --decay 0.7 --swaps 96 --margin 1.5 --mincand 2.0]
    [... --per-layer]            give each layer its own SLOTS//48 slots (the serve's --expert-cache-per-layer)
    [... --steer NPZ]            predictor-steered arm: the M-multihot head's top-10 for the upcoming layer
                                 bypasses the 2.0 candidate gate and is not a swap victim
    [... --steer-bypass-margin]  ablation on top of --steer: predicted pairs also skip the 1.5 margin

Trace record = int32 layer, int32 k, k int32 ids, k float32 weights; with STRATA_DUMP_X=1 the dump also
interleaves x blocks ([i32 'STRX'][i32 layer][i32 n_tok][i32 n_embd][f32 * n_tok*n_embd]) after each call's
routing records; load_trace(want_x=True) returns them per group (the router input rows of that call).  A
layer group is the run of records with one layer and a window starts when the layer does not rise.
The simulated adaptive tier is generate.cpp's adapt(): usage += 1 per routed entry, a round every `every`
windows, per layer the best non-resident (usage >= mincand) against the worst resident (needs margin), the
best `swaps` over all layers, usage *= decay.  Reports the share of routed entries served by the cache (the
engine's "hits / all routed"), and for an arm the swap precision (share of swapped-in experts routed again
within the next N windows) and the CPU pool's miss count.

Steering (--steer NPZ): after each routed layer group the head for the next layer produces a top-10
(union over the group's token rows) of "predicted-hot" experts, refreshed every group.  At a round,
predicted-hot experts bypass the mincand gate as candidates and are excluded from victims.  Everything
else (pairing order, margin, per-layer scan, global gain sort, swap cap, decay) is the shipped policy,
unchanged.  Layers without a predictor head stay heat-only.  Rankers (--ranker):
  m        the M-multihot head only, no activations: b + sum of M rows at the last three routed groups'
           actual ids (slot 0 = most recent)
  pure-x   b + V@(U@x) from the previous layer's x rows (the retrained backbone; trace_convert.py eval's
           x term: (X @ U.T) @ V.T with f16 weights upcast to f32, score-desc lower-index tie-break)
  runtime  pure-x plus the M-history adds - the fork's live path shape

"""
import sys
import json
import numpy as np

NL, NE = 48, 512
NHIST = 3
STRX = 0x58525453  # 'STRX'
N_EMBD = 2560


def load_trace(path, want_x=False):
    raw = np.fromfile(path, dtype=np.int32)
    n = len(raw)
    # walk the record stream; candidate x blocks are STRX magics with n_embd at +3
    cand = np.flatnonzero(raw == STRX)
    ok = cand + 3 < n
    cand = cand[ok & (raw[cand[ok] + 3] == N_EMBD)]
    ci = 0
    k0 = int(raw[1])
    recs = []
    blocks = []                     # (start, n_tok) of each x block, in stream order (1 per call)
    pos = 0
    while pos + 2 <= n:
        if ci < len(cand) and cand[ci] == pos:
            nt = int(raw[pos + 2])
            if pos + 4 + nt * N_EMBD > n:
                break  # truncated tail block
            blocks.append((pos, nt))
            pos += 4 + nt * N_EMBD
            ci += 1
            continue
        if ci < len(cand) and cand[ci] < pos:
            ci += 1
            continue
        k = int(raw[pos + 1])
        end = pos + 2 + 2 * k
        if end > n:
            break  # truncated tail
        recs.append(pos)
        pos = end
    recs = np.array(recs, dtype=np.int64)
    layer = raw[recs]
    k = int(np.bincount(raw[recs + 1]).argmax())
    assert set(raw[recs + 1].tolist()) == {k}, "mixed k in trace"
    ids = raw[recs[:, None] + 2 + np.arange(k)[None, :]]
    # layer groups (== calls: one x block per group, in stream order)
    chg = np.flatnonzero(np.diff(layer) != 0) + 1
    starts = np.concatenate([[0], chg])
    ends = np.concatenate([chg, [len(layer)]])
    assert len(starts) == len(blocks), f"{len(starts)} layer groups but {len(blocks)} x blocks"
    windows, cur, last = [], None, -1
    for g, (s, e) in enumerate(zip(starts, ends)):
        l = int(layer[s])
        x = None
        if want_x:
            bs, nt = blocks[g]
            assert int(raw[bs + 1]) == l, f"x block {g} layer {raw[bs + 1]} != group layer {l}"
            x = raw[bs + 4:bs + 4 + nt * N_EMBD].view(np.float32).reshape(nt, N_EMBD)
        if cur is None or l <= last:
            if cur is not None:
                windows.append(cur)
            cur = []
        cur.append((l, ids[s:e], x))
        last = l
    if cur:
        windows.append(cur)
    # keep complete windows only
    return [w for w in windows if len(w) == NL], k


def load_profile(path, slots):
    with open(path, "rb") as f:
        assert f.read(4) == b"STRP"
        hdr = np.frombuffer(f.read(20), dtype=np.uint32)
        n_ranked = int(hdr[4])
        pairs = np.frombuffer(f.read(4 * n_ranked), dtype=np.uint16).reshape(-1, 2)
    return pairs[:slots]


def per_layer_init(pairs, quota):
    """The serve's per-layer profile fill: each layer takes its own ranked pairs until its quota is full."""
    res = np.zeros((NL, NE), bool)
    got = np.zeros(NL, int)
    for l, e in pairs:
        l, e = int(l), int(e)
        if got[l] < quota:
            res[l, e] = True
            got[l] += 1
    assert (got == quota).all(), f"per-layer fill incomplete: {got.min()}..{got.max()} of {quota}"
    return res


def load_heads(npz):
    """{layer: (U, V, M, b)}, f16 weights upcast to f32 exactly like the validated mirror."""
    z = np.load(npz)
    if "horizon" in z.files and int(z["horizon"][0]) != 1:
        sys.exit(f"replay_cache_policy: npz horizon {z['horizon'][0]} != 1")
    if "lr_act" in z.files and z["lr_act"][0] != 0:
        sys.exit(f"replay_cache_policy: npz lr_act {z['lr_act'][0]} != 0 (linear bottleneck assumed)")
    heads = {}
    for name in z.files:
        if name.startswith("M"):
            i = int(name[1:])
            heads[i] = (z[f"U{i}"].astype(np.float32),
                        z[f"V{i}"].astype(np.float32),
                        z[f"M{i}"].astype(np.float32).reshape(NHIST, NE, NE),
                        z[f"b{i}"].astype(np.float32))
    return heads


class Policy:
    def __init__(self, every=4, decay=0.7, swaps=96, margin=1.5, mincand=2.0, mode='entries', mingain=0.0,
                 posw=1.0, steer=False, bypass_margin=False, ranker='m'):
        self.every, self.decay, self.swaps, self.margin, self.mincand = every, decay, swaps, margin, mincand
        self.mode, self.mingain, self.posw = mode, mingain, posw
        self.steer, self.bypass_margin, self.ranker = steer, bypass_margin, ranker


def predict_next(heads, hist, xhist=None, ranker='m'):
    """Top-10 (score desc, lower-index tie-break) for the layer that follows, union over the token rows.

    hist's groups are (layer, ids, x); slot 0 = most recent.  Rows of the newest group define the token
    rows; older slots clamp to their last row (only possible across a window boundary with a different
    batch size).  Returns (target layer, sorted ids) or None when the layer has no head.
    """
    tgt = hist[-1][0] + 1
    if tgt >= NL:
        tgt = 0
    if tgt not in heads:
        return None
    U, V, M, b = heads[tgt]
    if ranker == 'm':
        rows = hist[-1][1].shape[0]
        score = np.broadcast_to(b, (rows, NE)).copy()
        for s in range(NHIST):
            if s >= len(hist):
                return None
            g = hist[-1 - s][1]                      # (T_s, k)
            gi = np.minimum(np.arange(rows), g.shape[0] - 1)
            score += M[s][g[gi]].sum(axis=1)         # sum the slot's rows' contributions per token row
    else:
        X = xhist[-1]
        score = b + (X @ U.T) @ V.T                  # trace_convert.py eval's x term
        if ranker == 'runtime':
            rows = X.shape[0]
            for s in range(NHIST):
                g = hist[-1 - s][1]
                gi = np.minimum(np.arange(rows), g.shape[0] - 1)
                score += M[s][g[gi]].sum(axis=1)
    top = np.argsort(-score, axis=1, kind="stable")[:, :10]
    return tgt, np.unique(top)


def adapt_round(res, usage, pol, pred=None):
    sw = []
    for l in range(NL):
        u = usage[l]
        r = res[l]
        gate = u >= pol.mincand
        vict_mask = r
        if pred is not None and l in pred:
            p = pred[l]
            gate = gate | p                       # predicted pairs bypass the 2.0 gate
            vict_mask = r & ~p                    # predicted-hot experts are not victims
        cand = np.flatnonzero(~r & gate)
        vict = np.flatnonzero(vict_mask)
        if len(cand) == 0 or len(vict) == 0:
            continue
        cand = cand[np.argsort(-u[cand], kind="stable")]
        vict = vict[np.argsort(u[vict], kind="stable")]
        n = min(len(cand), len(vict))
        gain = u[cand[:n]] - u[vict[:n]]
        ok = u[cand[:n]] >= u[vict[:n]] + pol.margin
        if pol.steer and pol.bypass_margin and l in pred:
            ok = ok | pred[l][cand[:n]]
        # the engine stops at the first pair that does not clear the margin
        bad = np.flatnonzero(~ok)
        n2 = int(bad[0]) if len(bad) else n
        for i in range(n2):
            sw.append((gain[i], l, int(cand[i]), int(vict[i])))
    sw.sort(key=lambda t: -t[0])
    sw = [t for t in sw if t[0] >= pol.mingain][: pol.swaps]
    for g, l, i, o in sw:
        res[l, i] = True
        res[l, o] = False
    return sw


def simulate(windows, init, pol, heads=None):
    assert pol.ranker == 'm' or all(x is not None for w in windows for _, _, x in w), \
        "x ranker needs load_trace(want_x=True)"
    res = init.copy()
    usage = np.zeros((NL, NE))
    hits = ent = swaps = 0
    miss_ent = miss_dist = 0
    swap_log = []          # (window index the round follows, [(layer, expert in), ...])
    rounds = 0
    routed_bits = [np.zeros((len(windows), 64), np.uint64) for _ in range(NL)]
    for wi, w in enumerate(windows):
        hist = []
        xhist = []
        pred = None if heads is None else {}
        for l, ids, x in w:
            r = res[l, ids]
            hits += int(r.sum())
            ent += r.size
            ms = ids[~r]
            miss_ent += len(ms)
            miss_dist += len(np.unique(ms))
            if pol.mode == 'distinct':
                usage[l, np.unique(ids)] += 1.0
            elif pol.posw != 1.0:
                wts = np.repeat(pol.posw ** np.arange(ids.shape[0]), ids.shape[1])
                np.add.at(usage[l], ids.ravel(), wts)
            else:
                np.add.at(usage[l], ids.ravel(), 1.0)
            ue = np.unique(ids)
            for e in ue:
                routed_bits[l][wi, e >> 6] |= np.uint64(1) << np.uint64(e & 63)
            if heads is not None:
                hist.append((l, ids, x))
                if len(hist) > NHIST:
                    hist.pop(0)
                if pol.ranker != 'm':
                    xhist.append(x)
                    if len(xhist) > 1:
                        xhist.pop(0)
                if len(hist) == NHIST:
                    p = predict_next(heads, hist, xhist, pol.ranker)
                    if p is not None:
                        tgt, top = p
                        m = np.zeros(NE, bool)
                        m[top] = True
                        pred[tgt] = m
        if (wi + 1) % pol.every == 0:
            sw = adapt_round(res, usage, pol, pred if pol.steer else None)
            rounds += 1
            swaps += len(sw)
            swap_log.append((wi, [(l, i) for g, l, i, o in sw]))
            usage *= pol.decay

    def precision(nwin):
        tot = hit = 0
        for wi, ins in swap_log:
            if wi + nwin >= len(windows):
                continue  # only swap-ins with the full lookahead count
            for l, e in ins:
                tot += 1
                w0 = wi + 1
                for s in range(nwin):
                    w = w0 + s
                    if (routed_bits[l][w, e >> 6] >> np.uint64(e & 63)) & np.uint64(1):
                        hit += 1
                        break
        return hit / max(1, tot), tot

    p4, n4 = precision(4)
    p8, n8 = precision(8)
    return dict(share=hits / max(1, ent), swaps=swaps, rounds=rounds, windows=len(windows), entries=ent,
                miss_ent=miss_ent, miss_dist=miss_dist, prec4=p4, prec8=p8, prec_n4=n4, prec_n8=n8)


def static_oracle(windows, slots):
    cnt = np.zeros((NL, NE))
    for w in windows:
        for l, ids in w:
            np.add.at(cnt[l], ids.ravel(), 1.0)
    flat = np.argsort(-cnt.ravel(), kind="stable")[:slots]
    hit = cnt.ravel()[flat].sum() / cnt.sum()
    return hit


def run_arm(windows, init, pol, heads=None):
    out = simulate(windows, init, pol, heads)
    out["swaps_per_round"] = out["swaps"] / max(1, out["rounds"])
    return out


def main():
    tr, prof, slots = sys.argv[1], sys.argv[2], int(sys.argv[3])

    def opt(name, default, cast=float):
        return cast(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default

    per_layer = "--per-layer" in sys.argv
    npz = opt("--steer", None, str) if "--steer" in sys.argv else None
    ranker = opt("--ranker", "m", str)
    assert ranker in ("m", "pure-x", "runtime")
    pol_kw = dict(every=opt("--every", 4, int), decay=opt("--decay", 0.7), swaps=opt("--swaps", 96, int),
                  margin=opt("--margin", 1.5), mincand=opt("--mincand", 2.0))
    windows, k = load_trace(tr, want_x=(npz is not None and ranker != "m"))
    print("windows", len(windows), "k", k, "tokens/window", np.mean([len(w[0][1]) for w in windows]))
    if per_layer:
        quota = slots // NL
        init = per_layer_init(load_profile(prof, 10 ** 9), quota)
        print(f"per-layer: {quota} slots/layer, {int(init.sum())} total")
    else:
        init = np.zeros((NL, NE), bool)
        p = load_profile(prof, slots)
        init[p[:, 0], p[:, 1]] = True
    heads = load_heads(npz) if npz else None
    arms = [("heat", run_arm(windows, init, Policy(**pol_kw)))]
    if heads is not None:
        arms.append((f"steered-{ranker}", run_arm(windows, init, Policy(**pol_kw, steer=True,
                                                        bypass_margin="--steer-bypass-margin" in sys.argv,
                                                        ranker=ranker), heads)))
    for name, r in arms:
        print(f"[{name}] hit {r['share'] * 100:.2f}%  swaps {r['swaps']} ({r['swaps_per_round']:.1f}/round, "
              f"{r['rounds']} rounds)  miss_ent {r['miss_ent']}  miss_dist {r['miss_dist']}  "
              f"prec@4 {r['prec4'] * 100:.2f}%  prec@8 {r['prec8'] * 100:.2f}%  (n={r['prec_n8']})")
    if len(arms) == 2:
        d = arms[1][1]["share"] - arms[0][1]["share"]
        print(f"[delta] {arms[1][0]} - heat: hit {d * 100:+.2f} pts  "
              f"prec@4 {100 * (arms[1][1]['prec4'] - arms[0][1]['prec4']):+.2f}  "
              f"prec@8 {100 * (arms[1][1]['prec8'] - arms[0][1]['prec8']):+.2f}")
    if "--json" in sys.argv:
        with open(sys.argv[sys.argv.index("--json") + 1], "w") as f:
            json.dump({name: r for name, r in arms}, f, indent=1)


if __name__ == "__main__":
    main()

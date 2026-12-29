#!/usr/bin/env python3
"""tools/inkling2_compare_dumps.py - two engines' teacher-forced logits on the same tokens, position by position.

    python3 tools/inkling2_compare_dumps.py --ours OURS.bin --mainline MAINLINE.bin --skip 38

MAINLINE.bin is strata-inkling's --dump-ref output (int32 n_tok, int32 V, int32 ids[n_tok], float32
logits[n_tok][V]; row k follows token ids[k]); OURS.bin is inkling2mini_walk --chain-test's
STRATA_INKLING_DUMP_LOGITS file (float32 rows [V] in feeding order: the first after the prompt's last token).
Row r of OURS compares with row skip + r of MAINLINE (skip = the prompt length). Full-vocabulary
KL(mainline || ours) in nats and top-1 agreement; the reference itself is not involved - this measures two
implementations of the same quant against each other.
"""
import argparse
import struct

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ours", required=True)
    ap.add_argument("--mainline", required=True)
    ap.add_argument("--skip", type=int, required=True, help="rows of the mainline dump before the first compared one (the prompt length)")
    a = ap.parse_args()
    with open(a.mainline, "rb") as f:
        n_tok, V = struct.unpack("<ii", f.read(8))
        data = np.frombuffer(f.read(), dtype=np.uint8)
    ids = data[: 4 * n_tok].view(np.int32)
    m = data[4 * n_tok:].view(np.float32).reshape(n_tok, V)
    o = np.fromfile(a.ours, dtype=np.float32).reshape(-1, V)
    n = min(len(o), n_tok - a.skip)
    print(f"mainline dump: {n_tok} rows (ids {ids[0]}..{ids[-1]}), ours: {len(o)} rows; comparing {n} rows (ours row r = after mainline id {ids[a.skip - 1]})")
    same = 0
    kls = []
    for r in range(n):
        mr = m[a.skip + r].astype(np.float64)
        orow = o[r].astype(np.float64)
        mp = mr - mr.max()
        op = orow - orow.max()
        mp -= np.log(np.exp(mp).sum())
        op -= np.log(np.exp(op).sum())
        kl = float((np.exp(mp) * (mp - op)).sum())
        kls.append(kl)
        agree = int(mr.argmax()) == int(orow.argmax())
        same += agree
        if r < 3 or not agree or kl > 0.05:
            print(f"  row {r:2d}: mainline top-1 {int(mr.argmax())} ours {int(orow.argmax())} {'OK ' if agree else 'DIFF'} | KL(m||o) {kl:.4f} | mainline lp of its top-1 {mp[mr.argmax()]:.3f}, ours {op[mr.argmax()]:.3f}")
    kls = np.array(kls)
    print(f"RESULT: top-1 agreement {same}/{n}, KL(mainline||ours) mean {kls.mean():.4f} median {np.median(kls):.4f} max {kls.max():.4f}")


if __name__ == "__main__":
    main()

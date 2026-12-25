#!/usr/bin/env python3
"""Build a mixed-precision Muse-Glimmer 1.5 .fq4bin + .fq4.json target container:
keeps attention (q/k/v/gate/o), output.weight, token_embd.weight, norms, and optionally
edge FFN layers as exact Meta QAT FQ4_256, and swaps interior FFN matrices (ffn_gate/up/down)
to leaner IQ3_S / IQ3_XXS / IQ2_S payloads from Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf.

NOTE: Cross-checkpoint hybrid prototype (Meta QAT INT4 + Unsloth UD-IQ3_XXS FFN).
Always verify coherence / token agreement against pure all-fq4 and UD-IQ3_XXS!
"""
import argparse, json, os, struct

TY = {0:"F32",1:"F16",8:"Q8_0",12:"Q4_K",13:"Q5_K",14:"Q6_K",18:"IQ3_XXS",19:"IQ1_S",20:"IQ4_NL",21:"IQ3_S",22:"IQ2_S",23:"IQ4_XS",30:"BF16"}
BLK = {12:(256,144), 13:(256,176), 14:(256,210), 18:(256,98), 20:(32,18), 21:(256,110), 22:(256,82), 23:(256,136), 8:(32,34)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-json", required=True, help="Path to source target.fq4.json")
    ap.add_argument("--src-bin",  required=True, help="Path to source target.fq4bin")
    ap.add_argument("--gguf",     required=True, help="Path to base Glimmer GGUF model")
    ap.add_argument("--out-dir",  required=True, help="Output directory for hybrid pack")
    ap.add_argument("--keep-edge", type=int, default=0, help="Keep first/last N layers FFN in FQ4_256 (0=swap all IQ3/IQ2 FFNs)")
    ap.add_argument("--swap-q4k-ffn", action="store_true", help="Keep Q4_K FFNs in FQ4_256 (default; FQ4_256 is 8.3% smaller than Q4_K)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    out_bin  = os.path.join(args.out_dir, "target-hybrid.fq4bin")
    out_json = os.path.join(args.out_dir, "target-hybrid.fq4.json")

    align = 32
    with open(args.gguf, "rb") as fg:
        magic, ver, nt, nkv = struct.unpack("<4sIQQ", fg.read(24))
        assert magic == b"GGUF", "Bad GGUF magic"
        def rstr():
            return fg.read(struct.unpack("<Q", fg.read(8))[0]).decode()
        def skip_val(t, key=None):
            nonlocal align
            if t in (0,1,7): fg.read(1)
            elif t in (2,3): fg.read(2)
            elif t in (4,5,6):
                raw = fg.read(4)
                if key == "general.alignment" and t == 4:
                    align = struct.unpack("<I", raw)[0]
            elif t == 8: rstr()
            elif t == 9:
                at, ln = struct.unpack("<IQ", fg.read(12))
                for _ in range(ln): skip_val(at)
            elif t in (10,11,12): fg.read(8)
        for _ in range(nkv):
            k = rstr(); skip_val(struct.unpack("<I", fg.read(4))[0], k)
        gg = {}
        for _ in range(nt):
            nm = rstr()
            nd = struct.unpack("<I", fg.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", fg.read(8*nd))
            ty, off = struct.unpack("<IQ", fg.read(12))
            n_el = 1
            for d in dims: n_el *= d
            if ty in BLK: bs, bb = BLK[ty]; nbytes = (n_el // bs) * bb
            elif ty == 0: nbytes = n_el * 4
            elif ty in (1, 30): nbytes = n_el * 2
            else: continue
            gg[nm] = (ty, dims, off, nbytes)
        pos = fg.tell()
        data_start = ((pos + align - 1) // align) * align

    m = json.load(open(args.src_json))
    out_tensors = []
    counts = {}
    saved = 0
    gpu_bytes = 0
    swapped = 0
    with open(args.src_bin, "rb") as fs, open(args.gguf, "rb") as fg, open(out_bin, "wb") as fo:
        cur = 0
        for t in m["tensors"]:
            nm = t["name"]
            use_gg = False
            if (nm.endswith(".ffn_gate.weight") or nm.endswith(".ffn_up.weight") or nm.endswith(".ffn_down.weight")) and nm in gg:
                # Extract layer index blk.<L>.
                parts = nm.split(".")
                layer = int(parts[1]) if len(parts) >= 3 and parts[0] == "blk" else -1
                if layer >= args.keep_edge and layer < 52 - args.keep_edge:
                    gty, gdims, goff, gbytes = gg[nm]
                    if gty in (18, 21, 22) and len(gdims) >= 2 and gdims[:2] == (t["n_in"], t["n_out"]):
                        use_gg = True
            if use_gg:
                gty, gdims, goff, gbytes = gg[nm]
                fg.seek(data_start + goff)
                buf = fg.read(gbytes)
                assert len(buf) == gbytes, f"short read {nm}"
                new_ty = TY[gty]
                saved += t["bytes"] - gbytes
                swapped += 1
            else:
                fs.seek(t["offset"])
                buf = fs.read(t["bytes"])
                assert len(buf) == t["bytes"], f"short read {nm}"
                new_ty = t["type"]
            pad = (-cur) & 255
            if pad:
                fo.write(b"\x00" * pad)
                cur += pad
            fo.write(buf)
            out_tensors.append({
                "name": nm, "type": new_ty,
                "n_in": t["n_in"], "n_out": t["n_out"],
                "offset": cur, "bytes": len(buf),
            })
            cur += len(buf)
            if nm != "token_embd.weight":
                gpu_bytes += len(buf)
            counts[new_ty] = counts.get(new_ty, 0) + 1

    out_m = dict(m)
    out_m["bin_file"] = "target-hybrid.fq4bin"
    out_m["note"] = f"Hybrid prototype: FQ4_256 attn/head/embd/norms + UD-IQ3_XXS interior FFN ({swapped} swapped, keep_edge={args.keep_edge})"
    out_m["tensors"] = out_tensors
    json.dump(out_m, open(out_json, "w"), indent=2)
    print(f"Wrote {out_bin}: total={cur/(1024**3):.3f} GiB gpu_weights={gpu_bytes/(1024**3):.3f} GiB (saved {saved/(1024**3):.3f} GiB, swapped={swapped})")
    print("Counts:", counts)

if __name__ == "__main__":
    main()


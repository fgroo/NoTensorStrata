#!/usr/bin/env python3
"""Sweet Spot B hybrid builder - Swift-1.5 layers 0-7 & 40-47 experts -> IQ4_NL.

Replaces the author's stream_quant_swift15_q4.py, which could not run: its GGUF
parser mis-walks scalar-array metadata (every offset after the first array KV is
garbage), its inline quantizer emits only the 16 nibble bytes and drops the fp16
block scale the engine's dequantizer reads at byte 0, it writes the whole fused
gate_up tensor into BOTH the gate and the up slots, and it builds HF URLs from
the local GGUF shard names (the BF16 repo ships 131 safetensors shards instead).

This one uses the engine's own tooling: tools/gguf_reader.py to parse the base
shards, tools/iq_pack.py's expert_layout() to regenerate native_experts.txt from
the finished hybrid (the exact code path check_experts_gguf validates against),
and a streaming GGUF v3 writer that byte-copies shard 1's metadata KV section.

Recipe (AUTHOR-RESPONSE-3 section 4): layers 0-7 and 40-47 gate/up/down are
re-quantized to IQ4_NL from the ukisai BF16 checkpoint (streamed via HTTP Range,
one layer at a time, peak < 8 GB); every other tensor is copied verbatim from
the local GSQ-RCO IQ3_XXS shards.  Measured cost on this model: experts
39.97 -> 47.80 GiB, hybrid file ~78.6 GiB.

  python3 q4_sweetspot_build.py \
      --shard1 .../GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
      --shard2 .../GSQ-RCO-IQ3_XXS-00002-of-00002.gguf \
      --out .../swift15-q4B.gguf --manifest native_experts.txt
"""
import argparse
import json
import pathlib
import struct
import sys
import time
import urllib.request

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(pathlib.Path('./infrastructure/projects/strata-ref-next/tools')))
import gguf_reader as G          # noqa: E402
import iq_pack                   # noqa: E402

HF_BASE = 'https://huggingface.co/ukisai/Swift1.5-Qwen3.8-Flash-Next/resolve/main/'
UPGRADE_LAYERS = set(range(0, 8)) | set(range(40, 48))
H, FF, NE = 2560, 640, 512       # Swift-1.5 expert geometry
IQ4_NL_ID = 20
IQ4_XS_ID = 23       # gate/up: super-block format, fused row_dot_gu<23> AVX2 kernel, 136 B/256 (4.25 bpw)
CE = 64                          # experts fetched/quantized per chunk
KV = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)
QSUB = 1 << 17                   # 32-elem blocks per argmin sub-chunk (128k -> 256 MB temp)


def fetch(url, start, end, tries=4):
    for a in range(tries):
        try:
            req = urllib.request.Request(url, headers={'Range': f'bytes={start}-{end - 1}'})
            with urllib.request.urlopen(req, timeout=1800) as r:
                return r.read()
        except Exception as e:
            if a == tries - 1:
                raise
            print(f'    retry {a + 1}: {e}', flush=True)
            time.sleep(5 * (a + 1))


def safetensors_header(shard, cache={}):
    if shard not in cache:
        head = fetch(HF_BASE + shard, 0, 4 << 20)
        n = struct.unpack('<Q', head[:8])[0]
        cache[shard] = (json.loads(head[8:8 + n]), 8 + n)
    return cache[shard]


def bf16_f32(raw):
    w = np.frombuffer(raw, '<u2').astype('<u4') << 16
    return w.view('<f4')


def iq4xs_rows(a):
    """(R, C) f32, C % 256 == 0 -> ggml block_iq4_xs bytes (136 B per 256 weights).
    Bit-exact with Fmt32<23> (iq_avx2.cpp) and Split<23> (iq_kernels.cu):
    w = fp16(d) * (ls_H - 32) * KV[q], ls packed as 6 bits (4 low in scales_l
    nibbles, 2 high in scales_h), 8 sub-blocks of 32 per 256 super-block.
    Signed-extremum sub-scale search (+/- scale, +/-1 step) avoids
    positive-extremum clipping (author batch-8 response 1b)."""
    R, C = a.shape
    assert C % 256 == 0, f'IQ4_XS requires C % 256 == 0, got {C}'
    n_sb = (R * C) // 256
    sb_all = a.reshape(n_sb, 8, 32)
    out = np.empty((n_sb, 136), dtype=np.uint8)
    SB_CHUNK = 1 << 14
    for s0 in range(0, n_sb, SB_CHUNK):
        blk = sb_all[s0:s0 + SB_CHUNK]
        B = blk.shape[0]
        assert np.isfinite(blk).all(), f'non-finite weights in super-block {s0}'
        idx_max = np.argmax(np.abs(blk), axis=2, keepdims=True)
        max_val = np.take_along_axis(blk, idx_max, axis=2).squeeze(2)
        sub_scales = max_val / -127.0
        max_sub = np.max(np.abs(sub_scales), axis=1)
        d = (max_sub / 31.0).astype(np.float16)
        df = d.astype(np.float32)
        inv_d = np.where(df > 0, 1.0 / np.maximum(df, 1e-30), 0.0).astype(np.float32)
        base_ls_a = np.clip(np.rint(sub_scales * inv_d[:, None]).astype(np.int32) + 32, 0, 63)
        base_ls_b = np.clip(np.rint(-sub_scales * inv_d[:, None]).astype(np.int32) + 32, 0, 63)
        best_err = np.full((B, 8), np.inf, dtype=np.float32)
        best_ls = base_ls_a.astype(np.uint8)
        best_q = np.zeros((B, 8, 32), dtype=np.uint8)
        for cand_base in (base_ls_a, base_ls_b):
            for delta in (-1, 0, 1):
                ls_c = np.clip(cand_base + delta, 0, 63)
                sc_f = df[:, None] * (ls_c.astype(np.float32) - 32.0)
                inv_sc = np.where(sc_f != 0.0, 1.0 / np.where(sc_f != 0.0, sc_f, 1.0), 0.0)
                scaled = blk * inv_sc[:, :, None]
                q_c = np.argmin(np.abs(scaled[:, :, :, None] - KV[None, None, None, :]), axis=3).astype(np.uint8)
                recon = sc_f[:, :, None] * KV[q_c]
                err = np.sum((blk - recon) ** 2, axis=2)
                better = err < best_err
                best_err = np.where(better, err, best_err)
                best_ls = np.where(better, ls_c.astype(np.uint8), best_ls)
                best_q = np.where(better[:, :, None], q_c, best_q)
        out[s0:s0 + B, 0:2] = d.view(np.uint8).reshape(B, 2)
        scales_h = np.zeros((B,), dtype=np.uint16)
        for h in range(8):
            scales_h |= ((best_ls[:, h].astype(np.uint16) >> 4) & 0x3) << (2 * h)
        out[s0:s0 + B, 2:4] = scales_h.view(np.uint8).reshape(B, 2)
        for p in range(4):
            out[s0:s0 + B, 4 + p] = (best_ls[:, 2 * p] & 0x0F) | ((best_ls[:, 2 * p + 1] & 0x0F) << 4)
        qs = best_q[:, :, 0:16] | (best_q[:, :, 16:32] << 4)
        out[s0:s0 + B, 8:136] = qs.reshape(B, 128)
    return out.tobytes()


def iq4nl_rows(a):
    """(R, C) f32, C % 32 == 0 -> IQ4_NL bytes: per 32-block fp16 d + 16 nibble bytes."""
    R, C = a.shape
    assert C % 32 == 0
    b = a.reshape(-1, 32)
    out = np.empty((b.shape[0], 18), dtype=np.uint8)
    for i in range(0, b.shape[0], QSUB):
        blk = b[i:i + QSUB]
        assert np.isfinite(blk).all(), f'non-finite weights in block range {i}'
        # signed extremum: d = max_val / -127 puts the dominant weight on KV[0]
        # exactly, using the full asymmetric [-127, +113] range (author batch-8 1b)
        idx_max = np.argmax(np.abs(blk), axis=1, keepdims=True)
        max_val = np.take_along_axis(blk, idx_max, axis=1).squeeze(1)
        d = (max_val / -127.0).astype(np.float16)
        df = d.astype(np.float32)
        inv = np.where(df != 0.0, 1.0 / np.where(df != 0.0, df, 1.0), 0.0).astype(np.float32)
        scaled = blk * inv[:, None]
        idx = np.argmin(np.abs(scaled[:, None, :] - KV[None, :, None]), axis=1).astype(np.uint8)
        out[i:i + blk.shape[0], 0:2] = d.view(np.uint8).reshape(-1, 2)
        out[i:i + blk.shape[0], 2:18] = idx[:, 0:16] | (idx[:, 16:32] << 4)
    return out.tobytes()


def kv_section_end(path):
    """Byte offset where shard 1's metadata KV section ends (the tensor infos start)."""
    with open(path, 'rb') as f:
        assert f.read(4) == b'GGUF'
        ver, n_t, n_kv = struct.unpack('<IQQ', f.read(20))
        sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        for _ in range(n_kv):
            nk = struct.unpack('<Q', f.read(8))[0]
            f.seek(nk, 1)
            vt = struct.unpack('<I', f.read(4))[0]
            if vt == 8:
                f.seek(struct.unpack('<Q', f.read(8))[0], 1)
            elif vt == 9:
                at, al = struct.unpack('<IQ', f.read(12))
                if at == 8:
                    for _ in range(al):
                        f.seek(struct.unpack('<Q', f.read(8))[0], 1)
                else:
                    f.seek(sz.get(at, 0) * al, 1)
            else:
                f.seek(sz.get(vt, 8), 1)
        return f.tell()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shard1', required=True)
    ap.add_argument('--shard2', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--index', default='/tmp/hf-index.json')
    ap.add_argument('--layers', default='0-7,40-47', help='layers to upgrade (default: the Sweet Spot B set)')
    a = ap.parse_args()

    global UPGRADE_LAYERS
    UPGRADE_LAYERS = set()
    for part in a.layers.split(','):
        lo, _, hi = part.partition('-')
        UPGRADE_LAYERS.update(range(int(lo), int(hi or lo) + 1))
    print(f'upgrading layers: {sorted(UPGRADE_LAYERS)}', flush=True)

    idx = json.load(open(a.index))['weight_map']
    shard1, shard2 = pathlib.Path(a.shard1), pathlib.Path(a.shard2)
    g1, g2 = G.GGUFFile(shard1), G.GGUFFile(shard2)
    kv_end = kv_section_end(shard1)
    with open(shard1, 'rb') as f:
        f.seek(24)
        kv_bytes = f.read(kv_end - 24)

    tensors = []   # (name, shape(ne order), type_id, src file handle index, abs offset, nbytes)
    for gi, (g, p) in enumerate(((g1, shard1), (g2, shard2))):
        for t in g.tensors:
            tensors.append((t.name, tuple(t.shape), t.type_id, gi, g.data_start + t.offset, t.expected_bytes()))
    n_tensors = len(tensors)
    print(f'base: {n_tensors} tensors (shard1 {len(g1.tensors)}, shard2 {len(g2.tensors)})', flush=True)

    role_bytes = {'gate': H * FF // 256 * 136 * NE, 'up': H * FF // 256 * 136 * NE, 'down': H * FF // 32 * 18 * NE}   # 445,644,800 / 445,644,800 / 471,859,200
    upgraded = {}
    for i, (name, ne, tt, gi, off, nb) in enumerate(tensors):
        parts = name.split('.')
        if (len(parts) == 4 and parts[0] == 'blk'
                and parts[2] in ('ffn_gate_exps', 'ffn_up_exps', 'ffn_down_exps') and parts[3] == 'weight'):
            L = int(parts[1])
            role0 = parts[2].split('_')[1]
            assert ne == {'gate': (H, FF, NE), 'up': (H, FF, NE), 'down': (FF, H, NE)}[role0], (name, ne)
            if L in UPGRADE_LAYERS:
                upgraded[name] = (i, role0, L)
    assert len(upgraded) == 3 * len(UPGRADE_LAYERS), f'found {len(upgraded)} expert tensors, expected {3 * len(UPGRADE_LAYERS)}'
    print(f'upgrading {len(upgraded)} tensors -> IQ4_NL', flush=True)

    # output layout: same order, 32-aligned, upgraded sizes substituted
    align = g1.alignment
    info_len = sum(8 + len(n.encode()) + 4 + 8 * len(ne) + 12 for n, ne, *_ in tensors)
    data_start = (24 + len(kv_bytes) + info_len + align - 1) // align * align
    layout = []
    cur = 0
    for i, (name, ne, tt, gi, off, nb) in enumerate(tensors):
        nb_new = role_bytes[name.split('.')[2].split('_')[1]] if name in upgraded else nb
        cur = (cur + align - 1) // align * align
        if name in upgraded:
            new_tt = IQ4_NL_ID if name.endswith('down_exps.weight') else IQ4_XS_ID
        else:
            new_tt = tt
        layout.append((i, name, ne, new_tt, gi, off, nb, cur, nb_new))
        cur += nb_new
    out_size = data_start + cur
    print(f'output: {out_size:,} bytes ({out_size / 2**30:.2f} GiB), data at {data_start}', flush=True)

    handles = [open(shard1, 'rb'), open(shard2, 'rb')]
    t0 = time.time()
    done = 0
    with open(a.out, 'wb') as fo:
        fo.write(struct.pack('<4sIQQ', b'GGUF', g1.version, n_tensors, len(g1.metadata)))
        fo.write(kv_bytes)
        for i, name, ne, tt, gi, off, nb, new_off, nb_new in layout:
            fo.write(struct.pack('<Q', len(name)) + name.encode())
            fo.write(struct.pack('<I', len(ne)) + struct.pack('<' + 'Q' * len(ne), *ne))
            fo.write(struct.pack('<IQ', tt, new_off))
            done += 1
        assert fo.tell() <= data_start, f'infos end at {fo.tell()}, planned data_start {data_start}'
        fo.write(b'\x00' * (data_start - fo.tell()))
        for i, name, ne, tt, gi, off, nb, new_off, nb_new in layout:
            if name not in upgraded:
                handles[gi].seek(off)
                left = nb
                while left:
                    buf = handles[gi].read(min(left, 16 << 20))
                    assert buf, f'short read on {name}'
                    fo.write(buf)
                    left -= len(buf)
                continue
            _, role, L = upgraded[name]
            tL = time.time()
            if role == 'down':
                shard = idx[f'model.language_model.layers.{L}.mlp.experts.down_proj']
                hdr, hbase = safetensors_header(shard)
                key = f'model.language_model.layers.{L}.mlp.experts.down_proj'
                assert key in hdr, key
                assert hdr[key]['dtype'] == 'BF16' and hdr[key]['shape'] == [NE, H, FF], hdr[key]
                a0, b0 = hdr[key]['data_offsets']
                url = HF_BASE + shard
                for c0 in range(0, NE, CE):
                    c1 = min(c0 + CE, NE)
                    s = a0 + c0 * H * FF * 2
                    e = a0 + c1 * H * FF * 2
                    w = bf16_f32(fetch(url, hbase + s, hbase + e)).reshape(c1 - c0, H, FF)
                    fo.write(iq4nl_rows(w.reshape(-1, FF)))
            else:
                shard = idx[f'model.language_model.layers.{L}.mlp.experts.gate_up_proj']
                hdr, hbase = safetensors_header(shard)
                key = f'model.language_model.layers.{L}.mlp.experts.gate_up_proj'
                assert key in hdr, key
                assert hdr[key]['dtype'] == 'BF16' and hdr[key]['shape'] == [NE, 2 * FF, H], hdr[key]
                a0, b0 = hdr[key]['data_offsets']
                url = HF_BASE + shard
                half = slice(None, FF) if role == 'gate' else slice(FF, None)
                for c0 in range(0, NE, CE):
                    c1 = min(c0 + CE, NE)
                    s = a0 + c0 * 2 * FF * H * 2
                    e = a0 + c1 * 2 * FF * H * 2
                    w = bf16_f32(fetch(url, hbase + s, hbase + e)).reshape(c1 - c0, 2 * FF, H)
                    fo.write(iq4xs_rows(np.ascontiguousarray(w[:, half, :]).reshape(-1, H)))
            done += 1
            print(f'  [{done}/{n_tensors}] {name} ({role} L{L}) {time.time() - tL:.0f}s '
                  f'elapsed {time.time() - t0:.0f}s', flush=True)
    actual = pathlib.Path(a.out).stat().st_size
    assert actual == out_size, f'size {actual} != planned {out_size}'
    print(f'wrote {a.out}: {actual:,} bytes in {time.time() - t0:.0f}s', flush=True)

    # manifest straight from the engine's own packer
    m = iq_pack.Model(pathlib.Path(a.out))
    got = iq_pack.expert_layout(m, pathlib.Path(a.out))
    assert not isinstance(got, str), got
    layout2, text, n_expert, total = got
    assert n_expert == NE and len(layout2) == 48
    kinds = {(l, ts[0].type_name, ts[2].type_name) for l, gt, dt, off, blob, ts in layout2 if l in UPGRADE_LAYERS}
    assert all(g == 'IQ4_NL' and d == 'IQ4_NL' for _, g, d in kinds), kinds
    pathlib.Path(a.manifest).write_text(text)
    print(f'manifest: {len(layout2)} layers, n_expert {n_expert}, experts total {total:,}')
    print('upgraded layers all IQ4_NL/IQ4_NL: OK')
    print('Done.', flush=True)


if __name__ == '__main__':
    main()

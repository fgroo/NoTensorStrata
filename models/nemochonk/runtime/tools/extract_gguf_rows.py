#!/usr/bin/env python3
# gguf-sdot4 numerics: extract raw expert rows (superblock bytes) from the GSQ-RCO GGUF for the host/device
# decode check. Output: a binary file of records
#   u32 magic 0x5D0C0DE, then per record: u32 code, u32 sbb, u32 nsb, u32 rows, then rows * nsb * sbb bytes
# Samples: rows ROWS_SAMPLE of every expert of every MoE layer (both matrices) + every row of FULL_EXPERTS experts
# of layer LAYER_FULL (both matrices).
import struct, sys, os
GGUF = sys.argv[1]
OUT = sys.argv[2]
ROWS_SAMPLE = int(sys.argv[3]) if len(sys.argv) > 3 else 4
LAYER_FULL = int(sys.argv[4]) if len(sys.argv) > 4 else 3
FULL_EXPERTS = int(sys.argv[5]) if len(sys.argv) > 5 else 16

TYPES = {16: 'IQ2_XXS', 17: 'IQ2_XS', 18: 'IQ3_XXS', 19: 'IQ1_S', 21: 'IQ3_S', 22: 'IQ2_S', 23: 'IQ4_XS', 29: 'IQ1_M', 8: 'Q8_0', 12: 'Q4_K'}
# engine codes (nemochonk_gguf_iq.hpp)
CODE = {8: 24, 12: 25, 16: 26, 17: 27, 18: 28, 19: 29, 21: 30, 22: 31, 23: 32, 29: 33}
SBB = {24: 272, 25: 144, 26: 66, 27: 74, 28: 98, 29: 50, 30: 110, 31: 82, 32: 136, 33: 56}

f = open(GGUF, 'rb')
def rd(fmt):
    n = struct.calcsize(fmt)
    return struct.unpack(fmt, f.read(n))[0]
def rd_str():
    n = rd('<Q')
    return f.read(n).decode('utf-8', 'replace')
assert f.read(4) == b'GGUF'
ver = rd('<I'); nt = rd('<Q'); nkv = rd('<Q')
print('version', ver, 'tensors', nt, 'kv', nkv)
align = 32
for _ in range(nkv):
    key = rd_str(); t = rd('<I')
    is_arr = t & 0x80000000 != 0; t &= 0x7FFFFFFF
    def rd_val(t):
        if t == 0: return rd('<B')
        if t == 1: return rd('<b')
        if t == 2: return rd('<H')
        if t == 3: return rd('<h')
        if t == 4: return rd('<I')
        if t == 5: return rd('<i')
        if t == 6: return rd('<f')
        if t == 7: return rd('<B')
        if t == 8: return rd_str()
        if t == 9:
            et = rd('<I'); n = rd('<Q')
            return [rd_val(et) for _ in range(n)]
        if t == 10: return rd('<Q')
        if t == 11: return rd('<q')
        if t == 12: return rd('<d')
        raise Exception('kv type %d' % t)
    v = rd_val(t)
    if key == 'general.alignment': align = v
    if key.startswith('general.') or key == 'expert_used_count' or 'expert' in key and 'count' in key:
        print(' ', key, '=', v if not isinstance(v, (list, str)) or len(str(v)) < 100 else '...')
tensors = []
for _ in range(nt):
    name = rd_str(); nd = rd('<I'); dims = [rd('<Q') for _ in range(nd)]; ty = rd('<I'); off = rd('<Q')
    tensors.append((name, dims, ty, off))
data_start = f.tell()
data_start = (data_start + align - 1) // align * align
print('data start', data_start, 'align', align)
for name, dims, ty, off in tensors:
    if 'ffn_up_exps' in name or 'ffn_down_exps' in name or 'ffn_gate_up' in name:
        if name.endswith('.weight') and ('.3.' in name or '.0.' in name or '.27.' in name):
            print(' ', name, dims, TYPES.get(ty, ty))
# group by layer
import collections, re
layers = collections.defaultdict(dict)
for name, dims, ty, off in tensors:
    m = re.match(r'blk\.(\d+)\.ffn_(up|down)_exps\.weight$', name)
    if m:
        layers[int(m.group(1))][m.group(2)] = (dims, ty, off)
print('moe layers', len(layers), 'keys of layer 3:', {k: (v[0], TYPES.get(v[1])) for k, v in layers[3].items()})
out = open(OUT, 'wb'); out.write(struct.pack('<I', 0x5D0C0DE))
n_rec = 0; n_bytes = 0; per_code = collections.Counter()
dims_off = {}
for lid in sorted(layers):
    for which in ('up', 'down'):
        dims, ty, off = layers[lid][which]
        dims_off[which] = off
        ne0, ne1, ne2 = dims[0], dims[1], (dims[2] if len(dims) > 2 else 1)
        code = CODE[ty]; sbb = SBB[code]; nsb = ne0 // 256
        assert nsb == (3 if which == 'up' else 16), (name, dims)
        for e in range(ne2):
            base = data_start + off + e * ne1 * nsb * sbb
            rowb = nsb * sbb
            if lid == LAYER_FULL and e < FULL_EXPERTS:
                sel = list(range(ne1))
            else:
                sel = list(range(min(ROWS_SAMPLE, ne1)))
            for r in sel:
                f.seek(base + r * rowb); buf = f.read(rowb)
                out.write(struct.pack('<IIII', code, sbb, nsb, 1)); out.write(buf)
                n_rec += 1; n_bytes += rowb; per_code[(which, TYPES[ty])] += 1
out.close()
print('records', n_rec, 'bytes', n_bytes, 'per code', dict(per_code))

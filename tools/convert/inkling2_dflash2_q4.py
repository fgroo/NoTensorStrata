#!/usr/bin/env python3
"""requantize the dflash2 pack's 36 linears to RTN Q4_K (everything else verbatim bf16).
out: <dst>/manifest.json + dflash2.bin; per-tensor 'type' becomes Q4_K for the linears."""
import json, os, subprocess, sys, time
src_dir, dst_dir, tool = sys.argv[1], sys.argv[2], sys.argv[3]
KEEP_BF16 = {'hidden_norm.weight', 'norm.weight', 'self_attn.q_norm.weight', 'self_attn.k_norm.weight',
             'attention_conv.base_kernel', 'mlp_conv.base_kernel',
             'attention_conv.kernel_projection.weight', 'mlp_conv.kernel_projection.weight',
             'candidate_selector.hidden_projection.weight', 'candidate_selector.predecessor_codebook',
             'candidate_selector.successor_codebook'}
m = json.load(open(os.path.join(src_dir, 'manifest.json')))
bin_in = open(os.path.join(src_dir, 'dflash2.bin'), 'rb')
os.makedirs(dst_dir, exist_ok=True)
bin_out = open(os.path.join(dst_dir, 'dflash2.bin.tmp'), 'wb')
off = 0
t0 = time.time()
for t in m['tensors']:
    name, nbytes, dims = t['name'], t['bytes'], t['dims']
    linear = name not in KEEP_BF16 and len(dims) == 2 and dims[0] % 256 == 0 and dims[1] % 256 == 0
    bin_in.seek(t['offset'])
    if linear:
        nvals = dims[0] * dims[1]
        assert nvals % 256 == 0
        bf = bin_in.read(nbytes); assert len(bf) == nbytes
        open('/tmp/t.bf16','wb').write(bf)
        q4bytes = nvals // 256 * 144
        subprocess.run([tool, '/tmp/t.bf16', '/tmp/t.q4k', str(nvals)], check=True)
        q4 = open('/tmp/t.q4k','rb').read(); assert len(q4) == q4bytes
        bin_out.write(q4)
        t['type'], t['offset'], t['bytes'] = 'Q4_K', off, q4bytes
        t.pop('sha256', None)
        print(f'{name}: {nbytes} -> {q4bytes}')
    else:
        data = bin_in.read(nbytes); assert len(data) == nbytes
        bin_out.write(data)
        t['offset'] = off
    off += t['bytes']
bin_out.close()
m['blob']['bytes'] = off
m.setdefault('source', {})['note'] = 'RTN Q4_K linears (rung 1)'
m['tool'] += ' + inkling2_dflash2_q4k (rung 1: fc + the 35 layer linears -> Q4_K, norms/convs/selector BF16)'
json.dump(m, open(os.path.join(dst_dir, 'manifest.json'), 'w'), indent=1)
os.replace(os.path.join(dst_dir, 'dflash2.bin.tmp'), os.path.join(dst_dir, 'dflash2.bin'))
print(f'done in {time.time()-t0:.0f}s, blob {off/1048576:.0f} MiB')

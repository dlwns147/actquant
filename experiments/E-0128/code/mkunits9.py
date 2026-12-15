"""E-0128 p9 (b): single-unit plans for chunk-measured DP unit costs. usage (gs15 aqrl_main, cwd /SSD/actquant_rloop/E-0128): python3 code/mkunits9.py <out_dir>
base = KV W=16 everywhere (qmax 65535 ~ lossless on bf16) + fp32 state; unit = one KV unit (layer l, K or V) at {4,3,2} OR one state head group (layer j, group g by calib128 rank) at {16,8,6,4,2}.
writes <out>/<tag>.json (W, state_bits, f2, f3, x) in mkrun128 format, <out>/units.json (tag -> kind, index, width). 1 + 48 + 480 = 529 plans."""
import json, os, sys
import numpy as np
sys.path.insert(0, 'code'); import enc128 as E
out = sys.argv[1]; os.makedirs(out, exist_ok=True); E.set_ring('code/reservation.json'); rank = E.load_rank('results/calib128.npz')
def f2W(W): return int(sum(32 * W[l][h][k] + 8 for l in range(8) for h in range(4) for k in range(2)))
def put(tag, W, bits, meta):
    b = np.array(bits); d = dict(id=tag, W=W, state_bits=b.tolist(), f2=f2W(W), f3=E.state_bytes_bits(b)); json.dump(d, open(f'{out}/{tag}.json', 'w')); idx[tag] = meta
idx = {}
W16 = lambda: [[[16, 16] for _ in range(4)] for _ in range(8)]
FP = np.full((24, 32), 32)
put('U_base', W16(), FP, dict(kind='base'))
for l in range(8):
    for k in range(2):
        for w in (4, 3, 2):
            W = W16()
            for h in range(4): W[l][h][k] = w
            put(f'U_kv_{l}_{"KV"[k]}_{w}', W, FP, dict(kind='kv', layer=l, kv=k, w=w, u=2 * l + k))
for j in range(24):
    for g in range(4):
        for w in (16, 8, 6, 4, 2):
            b = FP.copy(); b[j, rank[j, g * 8:(g + 1) * 8]] = w
            put(f'U_st_{j}_{g}_{w}', W16(), b, dict(kind='st', layer=j, g=g, w=w, u=4 * j + g))
json.dump(idx, open(f'{out}/units.json', 'w'), indent=1); print(len(idx), 'unit plans')

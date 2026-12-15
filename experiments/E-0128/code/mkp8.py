"""E-0128 p8: plan set (container, torch+numpy). usage: python3 code/mkp8.py <out_dir>   (cwd /SSD/actquant_rloop/E-0128)
joint = DP front (results/costs_v1.npz) points picked by lookup at 9 log-spaced budgets x L in {2K,4K,8K,16K} (+ K4V4-fp32 max plan); fixed = KV-only / state-only / GGA families.
writes <out>/<tag>.json (W, state_bits, f2, f3, x?) and <out>/index.json (tag -> family, descr)."""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, 'code'); import enc128 as E, dp128 as D
out = sys.argv[1]; os.makedirs(out, exist_ok=True); E.set_ring('code/reservation.json')
rank = E.load_rank('results/calib128.npz'); z = np.load('results/costs_v1.npz')
r = D.run(z['kv'], z['st'], rank, None); fr = dict(S=r['S'], b=r['b'], f2=r['f2'], f3=r['f3'], cost=r['cost'])
LS = (2048, 4096, 8192, 16384); idx = {}; picked = {}
for L in LS:
    tot = fr['f3'] + E.RING + E.up(L) * fr['f2'] + E.QRING + E.STAGE
    lo, hi = tot.min(), tot.max(); Ms = np.exp(np.linspace(np.log(lo * 1.0005), np.log(hi), 9))
    for M in Ms:
        ok = np.where(tot <= M)[0]; i = int(ok[np.argmin(fr['cost'][ok])]); picked.setdefault(i, []).append((L, round(M / 1e6, 1)))
U = lambda a, b: [[[a, b] for _ in range(4)] for _ in range(8)]
for i, tags in sorted(picked.items()):
    x = D.X_of(r, i); d = E.plan_json(x, rank); d.update(cost=float(fr['cost'][i]), id=f'J{i}', fam='joint')
    json.dump(d, open(f'{out}/J{i}.json', 'w')); idx[f'J{i}'] = dict(fam='joint', picked=tags, cost=float(fr['cost'][i]))
FP = [[32] * 32] * 24
def st_uniform(b): return [[b] * 32] * 24
def st_pt(f):
    d = torch.load(f, map_location='cpu', weights_only=False)['plan']; return [[int(v) for v in d[k][0].tolist()] for k in sorted(d)]
def put(tag, fam, W, bits, **kw):
    b = np.array(bits); d = dict(id=tag, W=W, state_bits=bits, f2=int(sum(32 * W[l][h][k] + 8 for l in range(8) for h in range(4) for k in range(2))), f3=E.state_bytes_bits(b), fam=fam)
    json.dump(d, open(f'{out}/{tag}.json', 'w')); idx[tag] = dict(fam=fam, **kw)
for kb, vb in [(4, 4), (3, 3), (2, 2), (4, 2), (2, 4), (4, 3), (3, 2), (3, 4), (2, 3)]: put(f'KV_K{kb}V{kb if kb==vb else vb}' if kb == vb else f'KV_K{kb}V{vb}', 'kvonly', U(kb, vb), FP)
PL = '/SSD/actquant_rloop/E-0118/plans'
for nm in ('S20', 'S40', 'ALL16'): put(f'ST_K4_{nm}', 'stateonly', U(4, 4), st_pt(f'{PL}/plan_{nm}.pt'))
for b in (16, 8, 6, 4, 2): put(f'ST_K4_u{b}', 'stateonly', U(4, 4), st_uniform(b))
put('GGA_K3_S20', 'gga', U(3, 3), st_pt(f'{PL}/plan_S20.pt')); put('GGA_K3_ALL16', 'gga', U(3, 3), st_pt(f'{PL}/plan_ALL16.pt'))
json.dump(idx, open(f'{out}/index.json', 'w'), indent=1); print(len(idx), 'plans', len(picked), 'joint')

"""E-0183 step A: per-layer width diff B2 vs HX1017 vs d7q(=DB7 plan under quad); exact B1 vs B2c; ledger by() of every plan."""
import sys, json, numpy as np, torch
sys.path.insert(0, '/SSD/actquant_rloop/E-0172/code'); import lib157 as L
R = '/SSD/actquant_rloop'
def bits(f): d = torch.load(f, map_location='cpu', weights_only=False); return np.concatenate([d['plan'][k][0].numpy() for k in sorted(d['plan'])]).astype(int)
P = dict(HX1017=bits(f'{R}/E-0172/plans/HX1017.pt'), d7q=bits(f'{R}/E-0172/plans/DB7.pt'), DB7_E0177=bits(f'{R}/E-0177/plans/DB7.pt'))
for n in ('B1', 'B1c', 'B2', 'B2c'): P[n] = bits(f'{R}/E-0178/alloc/{n}.pt')
out = dict(by={k: L.by(v) for k, v in P.items()}, hist={k: {int(w): int((v == w).sum()) for w in (2, 3, 4, 6, 8)} for k, v in P.items()})
out['DB7_same_file_as_E0172'] = bool((P['d7q'] == P['DB7_E0177']).all())
for a, b in (('B2', 'HX1017'), ('B2', 'd7q'), ('HX1017', 'd7q'), ('B1', 'B2c'), ('B1', 'B1c'), ('B1c', 'B2c')): out[f'ndiff_{a}_{b}'] = int((P[a] != P[b]).sum())
out['B1_equals_B2c'] = bool((P['B1'] == P['B2c']).all())
rows = []
for l in range(24):
    s = slice(l * 32, (l + 1) * 32); r = dict(layer=l)
    for n in ('HX1017', 'B2', 'd7q', 'B1', 'B2c'): r[n + '_sumbits'] = int(P[n][s].sum()); r[n + '_bytes'] = int(sum(L.hb(int(x)) for x in P[n][s])); r[n + '_hist'] = [int((P[n][s] == w).sum()) for w in (2, 3, 4, 6, 8)]
    r['n_diff_B2_HX'] = int((P['B2'][s] != P['HX1017'][s]).sum()); r['n_diff_B2_d7q'] = int((P['B2'][s] != P['d7q'][s]).sum()); r['n_diff_HX_d7q'] = int((P['HX1017'][s] != P['d7q'][s]).sum())
    r['bytes_B2_minus_HX'] = r['B2_bytes'] - r['HX1017_bytes']; r['bytes_d7q_minus_HX'] = r['d7q_bytes'] - r['HX1017_bytes']
    rows.append(r)
out['layers'] = rows
json.dump(out, open('/SSD/actquant_rloop/E-0183/results/A.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != 'layers'}, indent=1))
print('layer | HX hist(2,3,4,6,8) | B2 hist | d7q hist | B2-HX bytes | d7q-HX bytes | #diff B2/HX')
for r in rows: print(r['layer'], r['HX1017_hist'], r['B2_hist'], r['d7q_hist'], r['bytes_B2_minus_HX'], r['bytes_d7q_minus_HX'], r['n_diff_B2_HX'])

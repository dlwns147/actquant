"""E-0179 DP over C2 (frozen cost179.npz c2) at 6,998,368 B with lib157.eq8_plan (same call as dp178), plan file from DB7 template (dp178.save_plan pattern).
usage: dp179.py OUTDIR"""
import sys, json, hashlib, copy; sys.path.insert(0, '/SSD/actquant_rloop/E-0172/code')
import numpy as np, torch, lib157 as L
out = sys.argv[1]; c2 = np.load('/SSD/actquant_rloop/E-0179/agg/cost179.npz')['c2'].astype(np.float64)
b = L.eq8_plan(np.concatenate([c2, np.zeros((768, 2))], 1))
base = '/SSD/actquant_rloop/E-0172/plans/DB7.pt'; tm = torch.load(base, map_location='cpu', weights_only=False); ks = sorted(tm['plan']); e = copy.deepcopy(tm)
for l, k in enumerate(ks): e['plan'][k] = (torch.tensor(b[l * 32:(l + 1) * 32], dtype=tm['plan'][k][0].dtype), tm['plan'][k][1])
f = f'{out}/C2DP.pt'; torch.save(e, f)
def bits(f): d = torch.load(f, map_location='cpu', weights_only=False); return np.concatenate([d['plan'][k][0].numpy() for k in sorted(d['plan'])]).astype(int)
hx = bits('/SSD/actquant_rloop/E-0172/plans/HX1017.pt'); db = bits(base)
r = dict(file=f, sha256=hashlib.sha256(open(f, 'rb').read()).hexdigest(), bytes=int(L.by(b)), hist={int(w): int((b == w).sum()) for w in np.unique(b)}, diff_HX1017=int((b != hx).sum()), diff_DB7=int((b != db).sum()),
         C2=float(c2[np.arange(768), [ [2,3,4,6,8].index(x) for x in b]].sum()))
json.dump(r, open(f'{out}/C2DP.json', 'w'), indent=1); print(json.dumps(r))

"""E-0139 p2 (CPU): per-head factor alpha_h,w = layer-output error energy / state-read price L (A7 assumes one alpha per layer)."""
import json, numpy as np
d = np.load('results/p2/gram.npz'); G, L = d['G'].sum(0), d['L'].sum(0); W = [int(x) for x in d['widths']]; res = {}
for i, w in enumerate(W):
    al = np.array([G[i * 32 + h, i * 32 + h] for h in range(32)]) / L[i]
    res[w] = dict(min=float(al.min()), q25=float(np.quantile(al, .25)), median=float(np.median(al)), q75=float(np.quantile(al, .75)), max=float(al.max()))
json.dump(res, open('results/p2/alpha.json', 'w'), indent=1)
for w, v in res.items(): print(w, {k: f'{x:.3g}' for k, x in v.items()})

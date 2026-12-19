"""E-0168 p3: plan containers (E-0159 plan_DB7.pt with the bits replaced) for A1, A1sham (and B1 when given). usage: p3_mkplans.py NAME=bits.npy ..."""
import sys, copy, torch, numpy as np
base = torch.load('/SSD/actquant_rloop/E-0159/plans/plan_DB7.pt', map_location='cpu', weights_only=False); keys = sorted(base['plan'], key=lambda k: int(k))
for a in sys.argv[1:]:
    n, f = a.split('='); bits = np.load(f).astype(int); d = copy.deepcopy(base)
    for l, k in enumerate(keys): d['plan'][k] = (torch.tensor(bits[l * 32:(l + 1) * 32], dtype=base['plan'][k][0].dtype), base['plan'][k][1])
    torch.save(d, f'/SSD/actquant_rloop/E-0168/p3/b1/plans/final_{n}.pt'); print(n, {int(w): int((bits == w).sum()) for w in sorted(set(bits.tolist()))})

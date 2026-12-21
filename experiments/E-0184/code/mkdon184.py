"""E-0184 donor-harm plans (D1 rule DONOR): W+ (Wp) plus a SUBSET of the 75 Weq donor moves (layers 0-6), so each plan isolates which donors carry
the Weq loss (Weq = Wp + all donors). Subsets: by layer (0-3 / 4-6) and by the donor's HX1017 width (8-bit donors / the rest = 6-bit donors + the
3->2 exactness moves). Byte totals printed (lib157; subsets are not byte-neutral by construction). usage (container, CPU): mkdon184.py PLANDIR"""
import sys, json, hashlib, copy
sys.path.insert(0, '/SSD/actquant_rloop/E-0172/code')
import numpy as np, torch, lib157 as L
D = sys.argv[1]; ld = lambda f: torch.load(f, map_location='cpu', weights_only=False)
tm = ld('/SSD/actquant_rloop/E-0183/plans/HX1017.pt'); ks = sorted(tm['plan']); flat = lambda d: np.concatenate([d['plan'][k][0].numpy() for k in ks]).astype(int)
hx = flat(tm); wp = flat(ld(f'{D}/Wp.pt')); weq = flat(ld(f'{D}/Weq.pt')); T = L.by(hx)
don = np.nonzero((weq != wp))[0]; assert all(h < 7 * 32 for h in don), 'donors outside 0-6'
sets = {'Weq03': [h for h in don if h // 32 <= 3], 'Weq46': [h for h in don if h // 32 >= 4], 'Weq8': [h for h in don if hx[h] == 8], 'Weq6x': [h for h in don if hx[h] != 8]}
info = dict(n_donors=int(len(don)), donor_hist={int(w): int((hx[don] == w).sum()) for w in (3, 6, 8)})
for n, idx in sets.items():
    b = wp.copy(); b[idx] = weq[idx]
    e = copy.deepcopy(tm)
    for l, k in enumerate(ks): e['plan'][k] = (torch.tensor(b[l * 32:(l + 1) * 32], dtype=tm['plan'][k][0].dtype), tm['plan'][k][1])
    f = f'{D}/{n}.pt'; torch.save(e, f)
    info[n] = dict(by=int(L.by(b)), delta_vs_HX=int(L.by(b) - T), delta_vs_Wp=int(L.by(b) - L.by(wp)), donors=len(idx), sha256=hashlib.sha256(open(f, 'rb').read()).hexdigest())
json.dump(info, open(f'{D}/plansdon184.json', 'w'), indent=1); print(json.dumps(info))

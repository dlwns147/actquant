"""E-0184 byte-neutral W+ funded ONLY from layers 0-3 (coordinator, after the donor follow-up): Wq03 = Wp + down-moves on heads of layers 0-3,
exact total 6,997,856 B. Layers 0-3 cannot fund +375,808 B at a 3-bit floor (max 331,776 B), so the floor is 2 bit (2-bit heads are dithered under quad);
exact-byte DP, cost = sum of squared bytes moved per head (even spread), as mkw184.py. usage (container, CPU): mkw03_184.py PLANDIR"""
import sys, json, hashlib, copy
sys.path.insert(0, '/SSD/actquant_rloop/E-0172/code'); sys.path.insert(0, '/SSD/actquant_rloop/E-0184/code')
import numpy as np, torch, lib157 as L
D = sys.argv[1]; MENU = [2, 3, 4, 6, 8]; HB = {w: L.hb(w) for w in MENU}; U = 256
ld = lambda f: torch.load(f, map_location='cpu', weights_only=False); tm = ld('/SSD/actquant_rloop/E-0183/plans/HX1017.pt'); ks = sorted(tm['plan'])
flat = lambda d: np.concatenate([d['plan'][k][0].numpy() for k in ks]).astype(int); hx = flat(tm); wp = flat(ld(f'{D}/Wp.pt')); T = L.by(hx); Dd = L.by(wp) - T
def dp(b, heads, opts, target):
    tu = abs(target) // U; sgn = 1 if target >= 0 else -1; best = {0: (0, [])}
    for h in heads:
        w0 = int(b[h]); nb = {}
        for w in opts(w0):
            du = (HB[w] - HB[w0]) // U * sgn
            if du < 0: continue
            c = du ** 2
            for u, (cc, ch) in best.items():
                v = u + du
                if v > tu: continue
                if v not in nb or cc + c < nb[v][0]: nb[v] = (cc + c, ch + [(h, w)] if w != w0 else ch)
        best = nb
    assert tu in best, 'infeasible'
    out = b.copy()
    for h, w in best[tu][1]: out[h] = w
    return out
don = [h for h in range(4 * 32) if hx[h] > 2]
b = dp(wp, don, lambda w0: [w for w in MENU if w <= w0], -Dd); assert L.by(b) == T
e = copy.deepcopy(tm)
for l, k in enumerate(ks): e['plan'][k] = (torch.tensor(b[l * 32:(l + 1) * 32], dtype=tm['plan'][k][0].dtype), tm['plan'][k][1])
f = f'{D}/Wq03.pt'; torch.save(e, f)
ch = np.nonzero(b[:128] != hx[:128])[0]
info = dict(by=int(L.by(b)), donors_changed=int(len(ch)), donor_from={int(w): int((hx[ch] == w).sum()) for w in (3, 4, 6, 8)}, donor_to={int(w): int((b[ch] == w).sum()) for w in MENU},
            layers0_3_hist_before={int(w): int((hx[:128] == w).sum()) for w in MENU}, layers0_3_hist_after={int(w): int((b[:128] == w).sum()) for w in MENU},
            sha256=hashlib.sha256(open(f, 'rb').read()).hexdigest())
json.dump(info, open(f'{D}/plansw03_184.json', 'w'), indent=1); print(json.dumps(info))

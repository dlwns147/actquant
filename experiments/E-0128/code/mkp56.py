"""E-0128 p56: GGA+PW paper rule (E-0136 mkplans136p2.paper: stage-1 DP over all heads, top-P risk -> fp16 pivots, stage-2 DP on the rest; budget Bb in bits-per-head sum, pivot charged 8)
with menus C {2,3,4} and B {2,3,4,6,8}, p52 width-3 costs (calib152, ALPHA scale), at ref bytes 6,998,368 (7 MB) and 9,088,096 (9.09 MB). Largest Bb with true bytes <= ref; P = 32 if feasible else reduced.
DP units = width in bits (same as the original paper(): units w/2 at half budget). usage (cwd E-0128, login node, numpy): python3 code/mkp56.py <calib152.npz> <outdir>"""
import sys, os, json
cal, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
import numpy as np
Z = np.load(cal); W7 = [int(x) for x in Z['widths']]; assert W7 == [2, 3, 4, 6, 8, 16, 32], W7
c7 = Z['cost'].astype(float); keep = [0, 2, 3, 4, 5, 6]; np.savez(out + '/_calib6.npz', cost=c7[:, keep], widths=np.array([2, 4, 6, 8, 16, 32]), H=Z['H'], names=Z['names'])
sys.argv = ['mkjoint12', out + '/_calib6.npz', out + '/_scratch']
import mkjoint12 as M
n = M.n; hb = M.hb; QPH = M.QPH; FIX = QPH * n + 96; ALPHA = 4.6e-4
by = lambda b: int(sum(hb(int(x)) for x in b) + FIX); hist = lambda b: {int(w): int((b == w).sum()) for w in sorted(set(b.tolist()))}
col = {w: i for i, w in enumerate(W7)}
MENUS = {'C': [2, 3, 4], 'B': [2, 3, 4, 6, 8]}
REF = {'7': 6998368, '9p09': 9088096}
def dp1(cost, units, budget): return M.dp(cost, np.tile(units, (cost.shape[0], 1)), budget)[0]
res = {}
for tag, ref in REF.items():
    for mn, menu in MENUS.items():
        cm = ALPHA * c7[:, [col[w] for w in menu]]; U = np.array(menu)
        def paper(Bb, P):
            j = dp1(cm, U, Bb); risk = np.array([cm[i, x] for i, x in enumerate(j)])
            piv = np.argsort(-risk, kind='stable')[:P]; rest = np.setdiff1d(np.arange(n), piv); bits = np.zeros(n, dtype=np.int64); bits[piv] = 16
            if P < n:
                if Bb - 8 * P < min(menu) * (n - P): return None
                bits[rest] = np.array([menu[x] for x in dp1(cm[rest], U, Bb - 8 * P)])
            return bits
        P = 32
        while True:
            lo = min(menu) * (n - P) + 8 * P; b0 = paper(lo, P)
            if b0 is not None and by(b0) <= ref: break
            P -= 1
            if P < 0: raise SystemExit('infeasible')
        hi = max(menu) * n + 8 * P; best = (lo, b0)
        while lo <= hi:
            m = (lo + hi) // 2; b = paper(m, P)
            if b is not None and by(b) <= ref: best = (m, b); lo = m + 1
            else: hi = m - 1
        Bb, b = best; nm = f'G{mn}{tag}'
        np.save(f'{out}/bits_{nm}.npy', b)
        cost = float(sum(cm[h, menu.index(int(b[h]))] for h in range(n) if b[h] != 16))
        res[nm] = dict(bytes=by(b), rel_ref=by(b) / ref - 1, hist=hist(b), P=int(P), Bb=int(Bb), ref=ref, cost_nonpivot=cost, pivots=sorted(int(i) for i in np.where(b == 16)[0]))
        print(nm, json.dumps({k: v for k, v in res[nm].items() if k != 'pivots'}))
json.dump(res, open(out + '/check56.json', 'w'), indent=1)

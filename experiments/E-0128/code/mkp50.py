"""E-0128 p50: state plans G (GGA+PW paper rule) / D (per-head exact DP, menu 2..32) / DG (96-group pooled DP) at state budgets MB list, same Eq.8 cost (calib118), K3 KV for all.
G is built first (bytes quantised by the rule), D and DG then target G's byte count (largest DP solution <= G bytes), as p27 did against a reference.
usage (cwd E-0128, login node, numpy): python3 code/mkp50.py <outdir> [MB,MB,...=6,7,12,15]"""
import sys, os, json
out = sys.argv[1]; os.makedirs(out, exist_ok=True); MBS = [float(x) for x in (sys.argv[2] if len(sys.argv) > 2 else '6,7,12,15').split(',')]
sys.argv = ['mkjoint12', 'results/calib118_cost.npz', out + '/_scratch']
import mkjoint12 as M, numpy as np
sys.path.insert(0, 'code'); import enc128 as E
n = M.n; SW = M.SW; hb = M.hb; QPH = M.QPH; FIX = QPH * n + 96
rank = E.load_rank('results/calib128.npz'); gid = np.zeros(n, int)
for j in range(24):
    for g in range(4): gid[j * 32 + rank[j, g * 8:(g + 1) * 8]] = 4 * j + g
gc = np.zeros((96, 6))
for h in range(n): gc[gid[h]] += M.stc[h]
by = lambda b: int(sum(hb(int(x)) for x in b) + FIX); hist = lambda b: {int(w): int((b == w).sum()) for w in SW}
MENU = [2, 4, 6, 8]; cm = M.stc[:, [SW.index(w) for w in MENU]]; U4 = np.array([1, 2, 3, 4])
def dp1(cost, units, budget): return M.dp(cost, np.tile(units, (cost.shape[0], 1)), budget)[0]
def paper(Bb, P):                                  # GGA+PW rule, as E-0136 mkplans136p2.paper
    j = dp1(cm, U4, Bb // 2); risk = np.array([cm[i, x] for i, x in enumerate(j)])
    piv = np.argsort(-risk, kind='stable')[:P]; rest = np.setdiff1d(np.arange(n), piv); bits = np.zeros(n, dtype=np.int64); bits[piv] = 16
    if P < n:
        if (Bb - 8 * P) // 2 < n - P: return None
        bits[rest] = np.array([MENU[x] for x in dp1(cm[rest], U4, (Bb - 8 * P) // 2)])
    return bits
def gplan(tgt):
    P = 32
    while True:
        lo = 2 * (n - P) + 8 * P; lo += lo % 2; b0 = paper(lo, P)
        if b0 is not None and by(b0) <= tgt: break
        P -= 1
        if P < 0: raise SystemExit('G infeasible')
    hi = 8 * n; best = (lo, b0)
    while lo <= hi:
        m = (lo + hi) // 2; m -= m % 2; b = paper(m, P)
        if b is not None and by(b) <= tgt: best = (m, b); lo = m + 2
        else: hi = m - 2
    return best[1], best[0], P
res = {}
for mb in MBS:
    tgt = int(mb * 1e6); tag = f'{int(mb)}' if mb == int(mb) else str(mb).replace('.', 'p')
    bG, Bb, P = gplan(tgt); ref = by(bG); bu = (ref - FIX) // 128
    for dec in range(0, 60):
        bD = np.array([SW[x] for x in dp1(M.stc, M.SU, bu - dec)])
        if by(bD) <= ref: break
    for dec2 in range(0, 60):
        ch = dp1(gc, 8 * M.SU, bu - dec2); bDG = np.array([SW[ch[gid[h]]] for h in range(n)])
        if by(bDG) <= ref: break
    cost = lambda b: float(sum(M.stc[h, SW.index(int(b[h]))] for h in range(n)))
    for nm, b in (('G', bG), ('D', bD), ('DG', bDG)):
        np.save(f'{out}/bits_{nm}{tag}.npy', b)
    res[tag] = dict(target=tgt, G=dict(bytes=by(bG), hist=hist(bG), P=int(P), Bb=Bb, cost=cost(bG)), D=dict(bytes=by(bD), rel=by(bD) / ref - 1, hist=hist(bD), cost=cost(bD)),
                    DG=dict(bytes=by(bDG), rel=by(bDG) / ref - 1, hist=hist(bDG), cost=cost(bDG), groups_uniform=bool(all(len(set(bDG[gid == g].tolist())) == 1 for g in range(96)))))
    print(tag, json.dumps(res[tag]))
json.dump(res, open(f'{out}/check50.json', 'w'), indent=1)

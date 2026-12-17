"""E-0138 p1 stage 1 (login node, cwd experiments/E-0128, numpy): head-DP plans for the arms. Same DP as mkp52.py 'DB7' (menu B {2,3,4,6,8}, 6,998,368 B, largest solution <= ref, cost = ALPHA * Eq.8 cost columns, no isotonic fix).
usage: python3 ../E-0138/code/mkp138.py <outdir> <name>=<npz with cost[768,7] cols 2,3,4,6,8,16,32> ...   (first name = control A; 'A152' = results/p52/calib152.npz must reproduce results/p52/bits_DB7.npy)"""
import sys, os, json
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
sys.argv_ = sys.argv[:]
import numpy as np
D = 128; n = 768
def hb(b): return 4 * D * D if b == 32 else 2 * D * D if b == 16 else b * D * D // 8 + 2 * D + (2 * D * D // 32 if b == 2 else 2 * D)   # = mkjoint12.hb
QPH = 8 * (D + D + 8); FIX = QPH * n + 96; ALPHA = 4.6e-4; REF = 6998368
def dp(cost, units, budget):   # = mkjoint12.dp (multi-choice knapsack, min total cost, total units <= budget)
    N, Cn = cost.shape; v = np.full(budget + 1, np.inf); v[0] = 0.; back = np.full((N, budget + 1), -1, dtype=np.int8)
    for i in range(N):
        nx = np.full_like(v, np.inf)
        for j in range(Cn):
            u = int(units[i, j])
            if not np.isfinite(cost[i, j]) or u > budget: continue
            t = v[:budget + 1 - u] + cost[i, j]; bt = t < nx[u:]; nx[u:][bt] = t[bt]; back[i, u:][bt] = j
        v = nx
    rem = int(np.argmin(v)); tot = float(v[rem]); ch = np.empty(N, dtype=np.int64)
    for i in range(N - 1, -1, -1): j = back[i, rem]; ch[i] = j; rem -= int(units[i, j])
    return ch, tot
class M: pass
M.dp = staticmethod(dp)
menu = [2, 3, 4, 6, 8]; cols = [0, 1, 2, 3, 4]; units = np.array([hb(w) // 128 for w in menu])
by = lambda b: int(sum(hb(int(x)) for x in b) + FIX); hist = lambda b: {int(w): int((b == w).sum()) for w in sorted(set(b.tolist()))}
def plan(c7):
    cm = ALPHA * c7[:, cols]; bu = (REF - FIX) // 128
    for dec in range(0, 200):
        ch = M.dp(cm, np.tile(units, (n, 1)), bu - dec)[0]; b = np.array([menu[x] for x in ch])
        if by(b) <= REF: return b
    raise RuntimeError('no plan')
def spear(a, b):
    ra = np.argsort(np.argsort(a)).astype(float); rb = np.argsort(np.argsort(b)).astype(float); return float(np.corrcoef(ra, rb)[0, 1])
res = {}; bits = {}
for a in sys.argv_[2:]:
    nm, f = a.split('='); Z = np.load(f); c7 = Z['cost'].astype(float); b = plan(c7); bits[nm] = b; np.save(f'{out}/bits_{nm}.npy', b)
    res[nm] = dict(bytes=by(b), hist=hist(b))
db7 = np.load('results/p52/bits_DB7.npy'); res['_DB7_existing'] = dict(hist=hist(db7))
ctl = list(bits)[0]
for nm, b in bits.items():
    res[nm]['differs_from_DB7_existing'] = int((b != db7).sum()); res[nm]['differs_from_ctl'] = int((b != bits[ctl]).sum())
    res[nm]['by_layer_band_differs_from_ctl'] = {f'L{lo}-{lo+5}': int((b[lo*32:(lo+6)*32] != bits[ctl][lo*32:(lo+6)*32]).sum()) for lo in range(0, 24, 6)}
    res[nm]['mean_width_by_band'] = {f'L{lo}-{lo+5}': float(b[lo*32:(lo+6)*32].mean()) for lo in range(0, 24, 6)}
    res[nm]['same_as_DB7_frac'] = float((b == db7).mean())
json.dump(res, open(out + '/plans138.json', 'w'), indent=1)
for k, v in res.items(): print(k, json.dumps(v))

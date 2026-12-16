"""E-0128 p28: ONE-score joint DP. unit costs = Eq. 8 gradient costs for BOTH KV (calib_kv28.py npz, 16 units x widths 4,3,2) and state (calib118_cost, pooled to the 96 head groups of p27, widths 2..32), alpha = 1.
usage (cwd E-0128, login numpy): python3 code/mkp28.py <kv28.npz> <outdir> [targets=72,82.18,93.10]  -> bits_GJ<T>.npy, kv_GJ<T>.json, check28.json"""
import sys, os, json
kvnpz, out = sys.argv[1], sys.argv[2]; targets = [float(x) for x in (sys.argv[3] if len(sys.argv) > 3 else '72,82.18,93.10').split(',')]
os.makedirs(out, exist_ok=True)
sys.argv = ['mkjoint12', 'results/calib118_cost.npz', out + '/_scratch', '1.0']
import mkjoint12 as M, numpy as np
sys.path.insert(0, 'code'); import enc128 as E
rank = E.load_rank('results/calib128.npz'); n = M.n
gid = np.zeros(n, int)
for j in range(24):
    for g in range(4): gid[j * 32 + rank[j, g * 8:(g + 1) * 8]] = 4 * j + g
gc = np.zeros((96, 6))
for h in range(n): gc[gid[h]] += M.stc[h]            # ALPHA = 1: raw Eq. 8
Z = np.load(kvnpz); kc = Z['cost']                   # [8, 2, 3] (layer, K/V, widths 4,3,2)
kvc = np.array([[kc[l, k, j] for j in range(3)] for l in range(8) for k in (0, 1)])   # u = 2 l + k, same order as p24 / mkjoint12
for u in range(16):                                  # isotonic as p12 builder (width 4 <= 3 <= 2)
    for j in (1, 2): kvc[u, j] = max(kvc[u, j], kvc[u, j - 1])
res = {}
def solve(budget_units):
    cost = np.full((96 + 16, 6), np.inf); units = np.zeros((96 + 16, 6), dtype=np.int64)
    cost[:96] = gc; units[:96] = 8 * M.SU[None]; cost[96:, :3] = kvc; units[96:, :3] = M.KU[None]
    ch, tt = M.dp(cost, units, budget_units)
    bits = np.array([M.SW[ch[gid[h]]] for h in range(n)]); Wk = np.array([M.KW[j] for j in ch[96:]])
    return bits, Wk, tt
for T in targets:
    tot = T * 1e6 - M.C0 - M.QPH * n - 4 * 24; bu = int(tot // 128); best = None
    for dec in range(0, 400):
        bits, Wk, tt = solve(bu - dec); mp, W = M.peak_of(Wk, bits)
        if mp <= T * 1e6: best = (bits, Wk, tt, mp, W); break
    bits, Wk, tt, mp, W = best; tag = f'GJ{int(round(T))}'
    sb = int(sum(M.hb(int(b)) for b in bits) + M.QPH * n + 96)
    kv_cost = float(sum(kvc[u, M.KW.index(int(Wk[u]))] for u in range(16))); st_cost = float(sum(gc[gid[h], M.SW.index(int(bits[h]))] for h in range(n)) / 8)
    np.save(f'{out}/bits_{tag}.npy', bits); json.dump(dict(W=W), open(f'{out}/kv_{tag}.json', 'w'))
    res[tag] = dict(target=T, mean_peak=mp / 1e6, state_bytes=sb, dp_cost=float(tt), kv_cost=kv_cost, state_cost=float(tt) - kv_cost, Wk=[int(x) for x in Wk], kv_hist={int(w): int((Wk == w).sum()) for w in M.KW},
                    state_hist={int(w): int((bits == w).sum()) for w in M.SW}, kv_mean_mb=(mp - M.C0 - sb) / 1e6)
    print(tag, json.dumps(res[tag]))
json.dump(res, open(f'{out}/check28.json', 'w'), indent=1)

"""E-0128 p33 step 4: KV-only DP at K3 bytes (sum of 16 unit widths = 48), two KV scores: (i) per-token-normalised Eq. 8 (calib_kv28 cost / T=2048; monotone-in-width fix as in mkjoint12; the scale cancels in a KV-only DP), (ii) p9 chunked-JSD unit costs, position-weighted as in mkjoint12 (reproduces p22 kv_MXDP).
usage (login node, numpy; cwd E-0128): python3 code/mkp33kv.py <outdir>"""
import json, sys, os, numpy as np
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
def dp(cost, units, budget):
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
def iso(c):
    c = np.maximum(c, 0).copy()
    for u in range(c.shape[0]):
        for j in (1, 2): c[u, j] = max(c[u, j], c[u, j - 1])
    return c
W = np.array([4, 3, 2]); units = np.tile(W, (16, 1))
# (ii) p9 JSD costs, weights from the p12 length ledger (same as mkjoint12: 0.23/0.19/0.26/0.33 stated in the p12 report)
P9 = np.load('results/p9/costs9.npz'); wt = np.array([0.23, 0.19, 0.26, 0.33]); kvj = iso(np.einsum('b,bux->ux', wt, P9['kv']))
# (i) Eq. 8 KV costs, cost [8 layers, K/V, 4/3/2] -> unit u = 2 l + k ; per-token normalisation = / 2048
G0 = np.load('results/p28/kv28_s0.npz')['cost'].reshape(16, 3) / 2048.; G1 = np.load('results/p28/kv28_s1.npz')['cost'].reshape(16, 3) / 2048.
res = {}
for nm, c in (('G', iso(G0)), ('G_seed1', iso(G1)), ('J', kvj)):
    ch, tot = dp(c, units, 48); w = W[ch]; res[nm] = w.tolist(); print(nm, 'widths (L0K L0V ... L7K L7V)', ' '.join(map(str, w)), 'sum', w.sum(), 'pred cost', tot)
mx = [3, 2, 3, 3, 3, 3, 4, 3, 4, 3, 3, 2, 3, 3, 3, 3]; print('p22 MXDP    ', ' '.join(map(str, mx)), '| J matches p22:', res['J'] == mx, '| G == G_seed1:', res['G'] == res['G_seed1'], '| G == J:', res['G'] == res['J'], '| n units differing G vs J:', int((np.array(res['G']) != np.array(res['J'])).sum()))
# predicted cost of each plan under each score
for a, cs in (('Eq8', iso(G0)), ('JSD', kvj)):
    for nm in ('G', 'J'): print(f'  score {a}: plan {nm} cost', sum(cs[u, 4 - w] for u, w in enumerate(res[nm])), ' K3 uniform', cs[:, 1].sum())
for nm in ('G', 'J'):
    w = res[nm]; Wd = [[[w[2 * l + k] for k in (0, 1)] for _ in range(4)] for l in range(8)]
    json.dump(dict(W=Wd, avg=sum(w) / 64 * 4 / 4, note=f'E-0128 p33 step 4 KV-only DP at K3 bytes, score {nm}'), open(f'{out}/kv_{nm}33.json', 'w'))
json.dump(res, open(f'{out}/widths.json', 'w'))

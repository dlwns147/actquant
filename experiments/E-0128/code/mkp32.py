"""E-0128 p32 step 1 plans (login node, numpy). Joint DPs at 82.18 MB over (16 KV units x widths 4,3,2) + (96 state groups x widths 2..32), ledger-exact budget search as mkp28.
State costs: FULL / DIAG / (DG = raw Eq. 8 pooled) from results/p32/costs_step0.npz (nats per generated token); KV unit cost = Eq. 8 whole-cache cost (p28 kv28_s0.npz, T = 2048 tokens) / T.
Arms: FULL, DIAG (joint); FLOOR = KV Eq.8/T + lam x DG state (lam = ratio of the two coefficients of a through-origin LS fit of whole-plan JSD (p29, W16 student, stride 128, plans D82 DG82 DW82 JG72 JW72) on [KV Eq.8/T sum, state DG sum]).
usage: python3 code/mkp32.py results/p32/plans"""
import sys, os, json, re, numpy as np
out = sys.argv[1]; os.makedirs(out, exist_ok=True); TK = 2048.; TARGETS = [float(x) for x in (sys.argv[2] if len(sys.argv) > 2 else '82.18').split(',')]
sys.argv = ['mkjoint12', 'results/calib118_cost.npz', out + '/_scratch', '1.0']
import mkjoint12 as M; sys.path.insert(0, 'code'); import enc128 as E
n = M.n; C = np.load('results/p32/costs_step0.npz'); gid = C['gid']
def pool(X):
    g = np.zeros((96, 6))
    for h in range(n): g[gid[h]] += X[h]
    return g
ST = dict(FULL=pool(C['FULL']), DIAG=pool(C['DIAG']), DG=pool(C['DG']))
kc = np.load('results/p28/kv28_s0.npz')['cost'] / TK
kvc = np.array([[kc[l, k, j] for j in range(3)] for l in range(8) for k in (0, 1)])
for u in range(16):
    for j in (1, 2): kvc[u, j] = max(kvc[u, j], kvc[u, j - 1])
def kvsum(Wl): return float(sum(kvc[2 * l + k, M.KW.index(int(Wl[l][0][k]))] for l in range(8) for k in (0, 1)))
def stsum(bits, g=ST['DG']): return float(sum(g[gid[h], M.SW.index(int(bits[h]))] for h in range(n)) / 8)   # pooled group cost counted once per group: each of 8 heads adds g/8
# ---- FLOOR: fit coefficients on p29 stride-128 W16 JSD
tab = open('results/probes/p29/step4.md').read(); jsd = {}
for l in tab.splitlines():
    m = re.match(r'\| (\w+) \| ([\d.]+)±', l)
    if m and m.group(1) in ('D82', 'DG82', 'DW82', 'JG72', 'JW72'): jsd[m.group(1)] = float(m.group(2)) * 1e-4
src = {'D82': ('results/p12/plans/bits_K3D82.npy', 'results/p12/plans/kv_K3D82.json'), 'DG82': ('results/p27plans/bits_DG82.npy', 'results/p27plans/kv_DG82.json'), 'JG72': ('results/p27plans/bits_JG72.npy', 'results/p27plans/kv_JG72.json')}
# DW82 / JW72 plan bits: p26 addrB plans are on gs15 only; use p24 W16 plans / p12 JOINT72 files as the closest local copies if needed
rows = []; names = []
for t, (b, k) in src.items():
    rows.append([kvsum(json.load(open(k))['W']), stsum(np.load(b))]); names.append(t)
A = np.array(rows); y = np.array([jsd[t] for t in names])
coef, *_ = np.linalg.lstsq(A, y, rcond=None); lam = coef[1] / coef[0]
print('FLOOR fit on', names, 'coef (KV, state)', coef, 'lam', lam, 'pred', A @ coef, 'obs', y)
ST['FLOOR'] = ST['DG'] * lam
res = {}; kvu = {'FULL': kvc, 'DIAG': kvc, 'FLOOR': kvc}
for T, arm in [(T, a) for T in TARGETS for a in ('FULL', 'DIAG', 'FLOOR')]:
    gc = ST[arm]; best = None; tot = T * 1e6 - M.C0 - M.QPH * n - 4 * 24; bu = int(tot // 128)
    for dec in range(0, 400):
        cost = np.full((96 + 16, 6), np.inf); units = np.zeros((96 + 16, 6), dtype=np.int64)
        cost[:96] = gc; units[:96] = 8 * M.SU[None]; cost[96:, :3] = kvc; units[96:, :3] = M.KU[None]
        ch, tt = M.dp(cost, units, bu - dec)
        bits = np.array([M.SW[ch[gid[h]]] for h in range(n)]); Wk = np.array([M.KW[j] for j in ch[96:]]); mp, W = M.peak_of(Wk, bits)
        if mp <= T * 1e6: best = (bits, Wk, tt, mp, W); break
    bits, Wk, tt, mp, W = best; tag = f'{arm}{int(round(T))}'
    sb = int(sum(M.hb(int(b)) for b in bits) + M.QPH * n + 96)
    np.save(f'{out}/bits_{tag}.npy', bits); json.dump(dict(W=W), open(f'{out}/kv_{tag}.json', 'w'))
    res[tag] = dict(mean_peak=mp / 1e6, state_bytes=sb, dp_cost=float(tt), kv_hist={int(w): int((Wk == w).sum()) for w in M.KW}, state_hist={int(w): int((bits == w).sum()) for w in M.SW}, Wk=[int(x) for x in Wk], lam=float(lam))
    print(tag, json.dumps(res[tag]))
json.dump(res, open(f'{out}/check32_{"_".join(str(int(t)) for t in TARGETS)}.json', 'w'), indent=1)

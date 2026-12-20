"""E-0182 escalation swaps + F2 quad-priced C5/flat forecasts. Same machinery/halves/K as mkplans182.py (seed 182).
S1 : K pairs from half 0 chosen so Gsigned says BETTER and Gdiag says WORSE (minimise z_signed - z_diag, K greedy disjoint pairs)
S2 : K pairs from half 1 chosen so C5 (quad-priced, label-gradient, weighted) says BETTER and flat (quad-priced) says WORSE.
Writes plans S1.pt S2.pt (HX1017 template) and forecasts2_cost.json (delta cost of ALL plans A..AB,S1,S2 under all costs incl. C5q and flatq). Does not read any generation output."""
import sys, os, json, hashlib, copy
sys.path.insert(0, '/SSD/actquant_rloop/E-0172/code')
import numpy as np, torch, lib157 as L
OUT = '/SSD/actquant_rloop/E-0182/plans'; R = '/SSD/actquant_rloop'; K = 100; MENU = [2, 3, 4, 6, 8]
def bits(f): d = torch.load(f, map_location='cpu', weights_only=False); return np.concatenate([d['plan'][k][0].numpy() for k in sorted(d['plan'])]).astype(int)
HXF = f'{R}/E-0172/plans/HX1017.pt'; b0 = bits(HXF); tm = torch.load(HXF, map_location='cpu', weights_only=False)
c2 = np.load(f'{R}/E-0179/agg2/cost2.npz')['c2']; c5 = np.load(f'{R}/E-0179/agg3/cost3.npz')['c5']; eq8 = np.load(f'{R}/E-0128/p52/calib152.npz')['cost'][:, :5].astype(float)
s1 = np.load(f'{R}/E-0182/results/s1_tables.npz'); NEAR = [5, 1, 2, 3, 4]; QUAD = [0, 1, 2, 3, 4]
COST = {'C2n': c2[:, NEAR], 'C2q': c2[:, QUAD], 'C5': c5[:, NEAR], 'flat': s1['flat'][:, NEAR], 'Eq8': eq8, 'Gdiag': s1['G_diag'][:, QUAD], 'Gsigned': s1['G_signed'][:, QUAD],
        'C5q': c5[:, QUAD], 'flatq': s1['flat'][:, QUAD]}
fc = json.load(open(f'{OUT}/forecasts.json')); scale = fc['scale_random_swap_std']
rng = np.random.default_rng(182); half = np.zeros(768, int)
for l in range(24): half[l * 32 + rng.permutation(32)[:16]] = 1                 # identical to mkplans182 (first draws of the same rng)
widx = lambda b: np.array([MENU.index(int(x)) for x in b])
def plan_cost(T, b): return float(T[np.arange(768), widx(b)].sum())
sd = {c: float(np.std([plan_cost(COST[c], np.random.default_rng(i).permutation(b0)) - plan_cost(COST[c], b0) for i in range(200)])) for c in ('C5q', 'flatq', 'Gdiag', 'Gsigned')}
def pair_delta(T, b, hs):
    w = widx(b)[hs]; Tm = T[hs]; n = len(hs); cur = Tm[np.arange(n), w]; new = Tm[:, w]
    D = new - cur[:, None] + new.T - cur[None, :]; D[w[:, None] == w[None, :]] = np.nan; D[np.tril_indices(n)] = np.nan; return D
def greedy(T, hs):
    D = pair_delta(T, b0, hs); pairs = []
    for _ in range(K):
        i, j = np.unravel_index(np.nanargmin(D), D.shape); pairs.append((int(hs[i]), int(hs[j]))); D[i, :] = np.nan; D[:, i] = np.nan; D[j, :] = np.nan; D[:, j] = np.nan
    return pairs
def apply(b, pairs):
    b = b.copy()
    for i, j in pairs: b[i], b[j] = b[j], b[i]
    return b
h0, h1 = np.where(half == 0)[0], np.where(half == 1)[0]
PA = greedy(COST['Gsigned'] / sd['Gsigned'] - COST['Gdiag'] / sd['Gdiag'], h0)
PB = greedy(COST['C5q'] / sd['C5q'] - COST['flatq'] / sd['flatq'], h1)
plans = {'S1': PA, 'S2': PB}
info = {}
for k, pr in plans.items():
    bb = apply(b0, pr); e = copy.deepcopy(tm)
    for l, key in enumerate(sorted(tm['plan'])): e['plan'][key] = (torch.tensor(bb[l * 32:(l + 1) * 32], dtype=tm['plan'][key][0].dtype), tm['plan'][key][1])
    f = f'{OUT}/{k}.pt'; torch.save(e, f); info[k] = dict(file=f, sha256=hashlib.sha256(open(f, 'rb').read()).hexdigest(), lib157_bytes=int(L.by(bb)), heads_changed=int((bb != b0).sum()), pairs=pr)
    assert info[k]['lib157_bytes'] == 6997856
allb = {'HX1017': b0}
for k in ('A', 'B', 'C', 'D', 'AB'): allb[k] = apply(b0, fc['pairs'][k])
for k, pr in plans.items(): allb[k] = apply(b0, pr)
tab = {k: {c: plan_cost(T, bb) - plan_cost(T, b0) for c, T in COST.items()} for k, bb in allb.items()}
sc = {**{c: float(scale[c]) for c in scale}, **sd}
z = {k: {c: v / sc[c] for c, v in d.items() if c in sc} for k, d in tab.items()}
pred = {c: dict(sign_worse_than_HX1017={k: ('worse' if tab[k][c] > 0 else 'better') for k in tab if k != 'HX1017'}, order_worst_to_best=sorted(tab, key=lambda k: -tab[k][c])) for c in COST}
json.dump(dict(delta_cost=tab, delta_cost_z=z, predicted=pred, new_plans=info, scale_used=sc), open(f'{OUT}/forecasts2_cost.json', 'w'), indent=1)
for k in tab: print(k, {c: round(z[k][c], 2) for c in z[k]})

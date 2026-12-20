"""E-0182 step 2: 6 equal-byte plans = HX1017 + single swaps A,B,C,D + combined A+B; frozen forecasts of 7 costs.
A swap = K disjoint head pairs EXCHANGING their widths (byte-neutral by construction: sum of hb is a permutation invariant), so every plan has exactly the HX1017 ledger.
Candidate swaps: per cost c and head half (A/B disjoint halves, 16 random heads per layer each): greedy K best (c-favoured) and K worst (c-disfavoured) disjoint pairs.
Choice of A (half 0), B (half 1), C, D: maximise the weighted number of (plan pair, cost pair) sign disagreements over {HX, A, B, C, D, A+B} (z-scored plan costs).
usage: mkplans182.py OUTDIR"""
import sys, os, json, hashlib, copy, itertools
sys.path.insert(0, '/SSD/actquant_rloop/E-0172/code')
import numpy as np, torch, lib157 as L
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); R = '/SSD/actquant_rloop'; K = 100; MENU = [2, 3, 4, 6, 8]
def bits(f): d = torch.load(f, map_location='cpu', weights_only=False); return np.concatenate([d['plan'][k][0].numpy() for k in sorted(d['plan'])]).astype(int)
HXF = f'{R}/E-0172/plans/HX1017.pt'; b0 = bits(HXF); tm = torch.load(HXF, map_location='cpu', weights_only=False)
c2 = np.load(f'{R}/E-0179/agg2/cost2.npz')['c2']; c5 = np.load(f'{R}/E-0179/agg3/cost3.npz')['c5']; eq8 = np.load(f'{R}/E-0128/p52/calib152.npz')['cost'][:, :5].astype(float)
s1 = np.load(f'{R}/E-0182/results/s1_tables.npz'); NEAR = [5, 1, 2, 3, 4]; QUAD = [0, 1, 2, 3, 4]
COST = {'C2n': c2[:, NEAR], 'C2q': c2[:, QUAD], 'C5': c5[:, NEAR], 'flat': s1['flat'][:, NEAR], 'Eq8': eq8, 'Gdiag': s1['G_diag'][:, QUAD], 'Gsigned': s1['G_signed'][:, QUAD]}
NAMES = list(COST); widx = lambda b: np.array([MENU.index(int(x)) for x in b])
def plan_cost(T, b): return float(T[np.arange(768), widx(b)].sum())
rng = np.random.default_rng(182); half = np.zeros(768, int)
for l in range(24): half[l * 32 + rng.permutation(32)[:16]] = 1
def pair_delta(T, b, hs):
    w = widx(b)[hs]; Tm = T[hs]; n = len(hs)
    cur = Tm[np.arange(n), w]                                                   # cost of own width
    new = Tm[:, w]                                                              # [n, n]: head i at the width of head j
    D = new - cur[:, None] + new.T - cur[None, :]                               # exchange i<->j : c_i(w_j)-c_i(w_i) + c_j(w_i)-c_j(w_j)
    D[w[:, None] == w[None, :]] = np.nan; D[np.tril_indices(n)] = np.nan; return D
def greedy(T, b, hs, sign):
    D = pair_delta(T, b, hs) * sign; pairs = []; D = D.copy()
    for _ in range(K):
        i, j = np.unravel_index(np.nanargmin(D), D.shape); pairs.append((int(hs[i]), int(hs[j]))); D[i, :] = np.nan; D[:, i] = np.nan; D[j, :] = np.nan; D[:, j] = np.nan
    return pairs
def apply(b, pairs):
    b = b.copy()
    for i, j in pairs: b[i], b[j] = b[j], b[i]
    return b
cands = []
for hf in (0, 1):
    hs = np.where(half == hf)[0]
    for c in NAMES:
        for sg, nm in ((1, 'fav'), (-1, 'dis')): cands.append(dict(name=f'{c}_{nm}_h{hf}', half=hf, cost=c, kind=nm, pairs=greedy(COST[c], b0, hs, sg)))
def dvec(b): return np.array([plan_cost(COST[c], b) - plan_cost(COST[c], b0) for c in NAMES])
# scale: std of delta over random K-pair swaps (per cost)
rs = []
for _ in range(300):
    hs = rng.permutation(768)[:2 * K]; pr = [(int(hs[2 * i]), int(hs[2 * i + 1])) for i in range(K)]; rs.append(dvec(apply(b0, pr)))
scale = np.std(np.array(rs), 0)
for cd in cands: cd['dv'] = dvec(apply(b0, cd['pairs'])); cd['z'] = cd['dv'] / scale
def dis(Z):                                                                     # Z: list of z vectors of the 6 plans
    s = 0.0
    for X, Y in itertools.combinations(range(len(Z)), 2):
        d = Z[X] - Z[Y]
        for a, b in itertools.combinations(range(len(d)), 2):
            if d[a] * d[b] < 0: s += min(abs(d[a]), abs(d[b]))
    return s
best = None; idx0 = [i for i, c in enumerate(cands) if c['half'] == 0]; idx1 = [i for i, c in enumerate(cands) if c['half'] == 1]
for a in idx0:
    for b in idx1:
        for c, d in itertools.combinations([i for i in range(len(cands)) if i not in (a, b)], 2):
            Z = [np.zeros(len(NAMES)), cands[a]['z'], cands[b]['z'], cands[c]['z'], cands[d]['z'], cands[a]['z'] + cands[b]['z']]
            sc = dis(Z)
            if best is None or sc > best[0]: best = (sc, a, b, c, d)
sc, a, b, c, d = best; PL = {'HX1017': [], 'A': cands[a]['pairs'], 'B': cands[b]['pairs'], 'C': cands[c]['pairs'], 'D': cands[d]['pairs'], 'AB': cands[a]['pairs'] + cands[b]['pairs']}
PB = {k: apply(b0, v) for k, v in PL.items()}; assert len({h for p in PL['AB'] for h in p}) == 4 * K
info = {}
for k, bb in PB.items():
    e = copy.deepcopy(tm)
    for l, key in enumerate(sorted(tm['plan'])): e['plan'][key] = (torch.tensor(bb[l * 32:(l + 1) * 32], dtype=tm['plan'][key][0].dtype), tm['plan'][key][1])
    f = f'{OUT}/{k}.pt'; torch.save(e, f)
    info[k] = dict(file=f, sha256=hashlib.sha256(open(f, 'rb').read()).hexdigest(), lib157_bytes=int(L.by(bb)), hist={int(w): int((bb == w).sum()) for w in MENU}, heads_changed=int((bb != b0).sum()), pairs=len(PL[k]))
assert len({v['lib157_bytes'] for v in info.values()}) == 1
fc = dict(costs=NAMES, scale_random_swap_std=dict(zip(NAMES, scale.tolist())), chosen=dict(A=cands[a]['name'], B=cands[b]['name'], C=cands[c]['name'], D=cands[d]['name']), disagreement_score=sc, plans={}, cost_tables_sha256={})
for k, bb in PB.items():
    fc['plans'][k] = dict(delta_cost={c_: plan_cost(COST[c_], bb) - plan_cost(COST[c_], b0) for c_ in NAMES}, delta_cost_z={c_: (plan_cost(COST[c_], bb) - plan_cost(COST[c_], b0)) / s_ for c_, s_ in zip(NAMES, scale)})
for c_ in NAMES:
    dv = {k: fc['plans'][k]['delta_cost'][c_] for k in PB if k != 'HX1017'}
    fc.setdefault('predicted', {})[c_] = dict(sign_worse_than_HX1017={k: ('worse' if v > 0 else 'better') for k, v in dv.items()}, order_worst_to_best=sorted(PB, key=lambda k: -fc['plans'][k]['delta_cost'][c_]),
                                               additivity_AB_equals_A_plus_B=abs(dv['AB'] - dv['A'] - dv['B']) < 1e-9 * max(1, abs(dv['AB'])))
fc['outcomes'] = 'every cost is a harm score: higher plan cost = more missing </think> exits AND more required-key loss (same predicted order for both outcomes; scored separately)'
for nm, f in (('cost2.npz', f'{R}/E-0179/agg2/cost2.npz'), ('cost3.npz', f'{R}/E-0179/agg3/cost3.npz'), ('calib152.npz', f'{R}/E-0128/p52/calib152.npz'), ('s1_tables.npz', f'{R}/E-0182/results/s1_tables.npz')): fc['cost_tables_sha256'][nm] = hashlib.sha256(open(f, 'rb').read()).hexdigest()
fc['pricing'] = 'C2n/C5/flat: 2-bit priced as nearest (columns as E-0179 validated); C2q, Gdiag, Gsigned: 2-bit priced as quad; Eq8 published table'
fc['plans_info'] = info; fc['pairs'] = {k: v for k, v in PL.items()}
json.dump(fc, open(f'{OUT}/forecasts.json', 'w'), indent=1)
print(json.dumps({k: (v if k in ('chosen', 'disagreement_score') else None) for k, v in fc.items() if k in ('chosen', 'disagreement_score')}))
for k in PB: print(k, info[k]['lib157_bytes'], info[k]['hist'], info[k]['heads_changed'], {c_: round(fc['plans'][k]['delta_cost_z'][c_], 2) for c_ in NAMES})

# 11-25 DESIGNED CALIBRATION SET (user 11-24: prior knowledge only as a fitted model; calibration designed where decisions are made;
# v10a: price agreement learned from knapsack contrasts failed held-out, so the calibration must not need knapsack configs).
# Per verdict budget b, box = archive configs with memory at 16K in [0.97 b, b] (the box of attn_noise 11-06).
# Decision-relevant candidates = configs that are optimal in the box for SOME utility -c ln J + beta * B_p with c > 0 and one part p
# of either sign (the union of the 2-D Pareto fronts of (ln J, +B_p) and (ln J, -B_p) over the 6 parts: attention-W bits, MLP-W
# bits, K bits, V bits, K / V kept channels) - no threshold on J. 11-25 01:0x revision: the global version picked extremes
# (ln J +0.4..+2.2 above the box best, RULER floor, linear-model extrapolation), so candidates are now LOCAL to the decision point:
# the first NSTEP (3) steps of each front from the box's lowest-J config = finite-difference directions around where J would pick.
# Design = Bayesian D-optimal for y = a_box + c ln J + sum_p beta_p B_p (box intercepts + 7 slopes, standardised, unit prior precision
# 1e-2), K configs per box chosen by greedy maximal-variance addition then Fedorov exchange; the testbed's NON-knapsack configs that are
# archive members enter as already-measured points. Writes save/awq_table/2611250100_<m>_<T>_dopt/archs.csv (idx, arch_json, budget, who).
# Usage: M=<m> K=4 python3 tests/analysis/dopt_design.py
import os, sys, json, csv, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from utils.func import get_net_info
m = os.environ.get('M', 'Qwen3-8B'); K = int(os.environ.get('K', 4)); NSTEP = int(os.environ.get('NSTEP', 3)); T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
cfg = json.load(open('config/qwen3.json' if m.startswith('Qwen3') else 'config/llama.json'))[m]; sh = cfg['linear_shape']; HD = cfg.get('head_dim', 128)
mem = lambda a: get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)['memory'] / 2 ** 30
ATT = [k for k in sh if 'self_attn' in k]; MLP = [k for k in sh if 'mlp' in k]
def parts(a):
    wm = lambda ks: sum(sh[k][0] * sh[k][1] * np.mean(a['q']['w'][k]) for k in ks) / sum(sh[k][0] * sh[k][1] for k in ks)
    return [wm(ATT), wm(MLP), np.mean([x[0] for x in a['q']['k']]), np.mean([x[0] for x in a['q']['v']]),
            1 - np.mean(a['p']['k']) / HD, 1 - np.mean(a['p']['v']) / HD]
key = lambda a: json.dumps(a, sort_keys=True)
B = [float(r['budget']) for r in csv.DictReader(open(f'save/awq_table/2611231600_{m}_{T}_s0le/archs.csv'))]
A = json.load(open(f'save/awq_table/bo3/{m}_eps_moo4_keep/iter_200.stats'))['archive']
U = {}
for e in A: U.setdefault(key(e[0]), e)                        # unique configs
A = list(U.values()); KEYS = {key(e[0]): i for i, e in enumerate(A)}
J = np.log(np.array([float(e[1]) for e in A])); Mm = np.array([mem(e[0]) for e in A]); P = np.array([parts(e[0]) for e in A])
print(f'{m}: {len(A)} unique archive configs; budgets {B}', flush=True)
def front(x, z):                                              # minimise x, maximise z: non-dominated indices
    o = np.lexsort((-z, x)); best = -np.inf; out = []
    for i in o:
        if z[i] > best: out.append(i); best = z[i]
    return out
cand, box = {}, {}
for bi, b in enumerate(B):
    ib = np.flatnonzero((Mm <= b) & (Mm >= 0.97 * b)); S = set()
    for p in range(6):
        for sg in (1, -1): S.update(ib[front(J[ib], sg * P[ib, p])[:1 + NSTEP]])   # LOCAL: the box best + the first NSTEP front steps
    cand[bi] = sorted(S); box[bi] = ib
    print(f'  {b}: box {len(ib)} configs, decision-relevant {len(S)}', flush=True)
# existing measured points: non-knapsack testbed configs that are archive members
TB = f'save/awq_table/2611241930_{m}_{T}_nvbed/archs.csv'; EX = []
if os.path.exists(TB):
    for r in csv.DictReader(open(TB)):
        if r['who'].startswith(('knap', 'grid')): continue
        i = KEYS.get(key(json.loads(r['arch_json'])))
        if i is None: continue
        bi = int(np.argmin([abs(Mm[i] - b) if Mm[i] <= b else 1e9 for b in B]))
        EX.append((bi, i))
print(f'  existing non-knapsack testbed points in the archive: {len(EX)}', flush=True)
allc = sorted({i for v in cand.values() for i in v} | {i for _, i in EX})
mu = np.r_[J[allc].mean(), P[allc].mean(0)]; sd = np.r_[J[allc].std(), P[allc].std(0)] + 1e-12
def x_of(bi, i):
    v = np.zeros(len(B) + 7); v[bi] = 1.0; v[len(B):] = (np.r_[J[i], P[i]] - mu) / sd; return v
M0 = 1e-2 * np.eye(len(B) + 7)
for bi, i in EX: M0 += np.outer(x_of(bi, i), x_of(bi, i))
D = {bi: [] for bi in range(len(B))}
def Mfull(skip=None):
    Mx = M0.copy()
    for bi, L_ in D.items():
        for i in L_:
            if (bi, i) != skip: Mx += np.outer(x_of(bi, i), x_of(bi, i))
    return Mx
exist = {i for _, i in EX}
for _ in range(K):                                            # greedy: each round one config per box, max variance gain
    for bi in range(len(B)):
        Mi = np.linalg.inv(Mfull()); best = max((i for i in cand[bi] if i not in D[bi] and i not in exist), key=lambda i: x_of(bi, i) @ Mi @ x_of(bi, i), default=None)
        if best is not None: D[bi].append(best)
for it in range(5):                                           # Fedorov exchange
    moved = 0
    for bi in range(len(B)):
        for k_, i in enumerate(list(D[bi])):
            Mi = np.linalg.inv(Mfull(skip=(bi, i))); cur = x_of(bi, i) @ Mi @ x_of(bi, i)
            alt = max((j for j in cand[bi] if j not in D[bi] and j not in exist), key=lambda j: x_of(bi, j) @ Mi @ x_of(bi, j), default=None)
            if alt is not None and x_of(bi, alt) @ Mi @ x_of(bi, alt) > cur + 1e-9: D[bi][k_] = alt; moved += 1
    print(f'  exchange pass {it}: {moved} swaps, log det {np.linalg.slogdet(Mfull())[1]:.2f}', flush=True)
    if not moved: break
print(f'  log det: existing only {np.linalg.slogdet(M0)[1]:.2f} -> with design {np.linalg.slogdet(Mfull())[1]:.2f}')
od = f'save/awq_table/2611250100_{m}_{T}_dopt'; os.makedirs(od, exist_ok=True); n = 0
with open(od + '/archs.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['idx', 'arch_json', 'budget', 'who'])
    for bi, b in enumerate(B):
        for i in D[bi]:
            w.writerow([n, json.dumps(A[i][0]), b, f'dopt_b{bi}']); n += 1
            print(f'  {b}: mem {Mm[i]:.3f} lnJ {J[i] - J[box[bi]].min():+.3f} vs box best | attnW {P[i, 0]:.2f} mlpW {P[i, 1]:.2f} K {P[i, 2]:.2f} V {P[i, 3]:.2f} kkeep {P[i, 4]:.2f} vkeep {P[i, 5]:.2f}')
print(f'wrote {n} configs -> {od}/archs.csv')

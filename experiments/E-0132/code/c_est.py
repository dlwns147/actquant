"""E-0132 p2 step 2: eviction loss c (accuracy per evicted token) from the p3e fast-path cells (K3 x {fp32,S20,S30} x cap {96,128,160,192} x 3 seeds x 120 items).
e = max(0, n_in + n_gen - Bb) per row (Bb = token budget at the row's prompt). Model per (arm, seed): value = item effect + beta * e/1000, items clustered bootstrap.
usage: python3 c_est.py <pu dir> [out.json]"""
import json, glob, sys, numpy as np, collections
D = sys.argv[1]; rows = []
for f in glob.glob(f'{D}/pu_K3-*_m*_k*.jsonl'):
    for l in open(f):
        r = json.loads(l); a = r['arm']; arm = a.split('_m')[0]; cap = int(a.split('_m')[1].split('_k')[0])
        rows.append((arm, cap, r['id'], r['k'], r['value'], max(0, r['n_in'] + r['n_gen'] - (r['Bb'] or 10**9)), r['n_gen'], bool(r['hit_cap'])))
arms = sorted({r[0] for r in rows}); items = sorted({r[2] for r in rows}); caps = sorted({r[1] for r in rows})
ix = {i: n for n, i in enumerate(items)}
def tab(rr):
    T = collections.defaultdict(list)
    for arm, cap, i, k, v, e, ng, hc in rr: T[(arm, i, k)].append((e / 1000, v, cap))
    return T
def beta(sel_items, caps_use=None, arms_use=None):
    num = den = 0.0
    for r_ in rows_by_item_sel(sel_items):
        pass
# precompute per (arm,item,k) groups -> within-group demeaned sums, per item aggregates for the bootstrap
G = collections.defaultdict(lambda: [0.0, 0.0])   # (cell filter key) -> per-item [num, den]
def per_item(arms_use, caps_use):
    out = np.zeros((len(items), 2))
    T = collections.defaultdict(list)
    for arm, cap, i, k, v, e, ng, hc in rows:
        if arm in arms_use and cap in caps_use: T[(arm, i, k)].append((e / 1000, v))
    for (arm, i, k), L in T.items():
        if len(L) < 2: continue
        e = np.array([x[0] for x in L]); v = np.array([x[1] for x in L]); e -= e.mean(); v -= v.mean()
        out[ix[i], 0] += (e * v).sum(); out[ix[i], 1] += (e * e).sum()
    return out
rng = np.random.default_rng(0); res = {}
for name, au, cu in [('all arms, caps 96-192', arms, caps), ('all arms, caps 96,128', arms, [96, 128]), ('all arms, caps 128-192', arms, [128, 160, 192]),
                     ('K3-S20 only', ['K3-S20'], caps), ('K3-S30 only', ['K3-S30'], caps), ('K3-fp32 only', ['K3-fp32'], caps)]:
    P = per_item(au, cu); b = P[:, 0].sum() / P[:, 1].sum()
    bs = [P[s, 0].sum() / P[s, 1].sum() for s in (rng.integers(0, len(items), len(items)) for _ in range(2000))]
    res[name] = dict(beta_pt_per_1k=100 * b, se=100 * float(np.std(bs)))
    print(f'{name:28s} accuracy change per +1000 evicted tokens: {100*b:+.2f} pt  (SE {100*np.std(bs):.2f})')
# mean evicted per cell for the table
T = collections.defaultdict(list)
for arm, cap, i, k, v, e, ng, hc in rows: T[(arm, cap)].append((e, v, ng, hc))
print('cell: mean evicted, acc%, n_gen, hit_cap%')
for (arm, cap), L in sorted(T.items()): print(f'{arm} {cap}: ev {np.mean([x[0] for x in L]):.0f} acc {100*np.mean([x[1] for x in L]):.1f} ngen {np.mean([x[2] for x in L]):.0f} hit {100*np.mean([x[3] for x in L]):.1f}')
res['cells'] = {f'{a}@{c}': dict(ev=float(np.mean([x[0] for x in L])), acc=100 * float(np.mean([x[1] for x in L]))) for (a, c), L in T.items()}
if len(sys.argv) > 2: json.dump(res, open(sys.argv[2], 'w'), indent=1)

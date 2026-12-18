"""E-0157 step 6 (login node): variance of a paired plan difference split into between-item and within-item (seed) parts, from stored per-unit rows (0/1).
d[item, seed] = x_A - x_B at the same item and the same seed index within the set (seed k of the plans, same seed values -> same prompt sampler seed). One-way random-effects ANOVA on items:
 var_within = MSW (seed noise of the difference inside an item), var_between = max(0, (MSB - MSW) / s). SE(mean difference) for n items x s seeds = sqrt(var_between / n + var_within / (n s)).
Half-width = 1.96 * SE (normal), in points (x100)."""
import json, sys, numpy as np, collections
D = 'results/data/acc'; E138 = '../E-0138/results/acc'
def rows(f):
    fs = f if isinstance(f, list) else [f]
    return {(r['id'], r['k']): r['value'] for g in fs for r in map(json.loads, open(g))}
P = {'DB7_a': f'{D}/pu_P52DB7.jsonl', 'DB7_b': f'{D}/pu_P52DB7s10.jsonl', 'DB7_c': f'{D}/pu_P52DB7s14.jsonl', 'H7_a': f'{D}/pu_P69H7.jsonl', 'H7_b': f'{D}/pu_P69H7s10.jsonl',
     'HG7_a': f'{D}/pu_P69HG7.jsonl', 'HG7_b': f'{D}/pu_P69HG7s10.jsonl', 'HG7_c': f'{D}/pu_P69HG7s14.jsonl', 'HX0_a': f'{D}/pu_P73HX0.jsonl', 'HX1017_a': f'{D}/pu_P73HX1017.jsonl',
     'P138B_a': f'{E138}/pu_P138B.jsonl', 'P138C_a': f'{E138}/pu_P138C.jsonl', 'P138A_a': f'{E138}/pu_P138A.jsonl',
     'E136A7': [f'../E-0136/results/acc3/pu_math_A7_unc_k{k}.jsonl' for k in (0, 1)], 'E136G7': [f'../E-0136/results/acc3/pu_math_G7_unc_k{k}.jsonl' for k in (0, 1)]}
R = {k: rows(f) for k, f in P.items()}
def mat(r):
    ids = sorted({i for i, _ in r}); ks = sorted({k for _, k in r}); return ids, ks, np.array([[r[(i, k)] for k in ks] for i in ids])
def comp(x, y):
    """x, y: lists of set names; each plan side = concatenation of its seed sets; pairs seeds by position."""
    def cat(names):
        ms = [mat(R[n]) for n in names]; ids = ms[0][0]; assert all(m[0] == ids for m in ms); return np.concatenate([m[2] for m in ms], 1), ids
    X, i1 = cat(x); Y, i2 = cat(y); assert i1 == i2; s = min(X.shape[1], Y.shape[1]); d = (X[:, :s] - Y[:, :s]).astype(float)
    n = d.shape[0]; mi = d.mean(1); msb = s * mi.var(ddof=1); msw = ((d - mi[:, None]) ** 2).sum() / (n * (s - 1)); vb = max(0.0, (msb - msw) / s)
    return dict(n_items=n, seeds=s, mean_diff_pts=100 * float(d.mean()), var_between=vb, var_within=float(msw), disagree_rate=float((d != 0).mean()), msb=float(msb))
pairs = {'DB7 vs HG7 (12 seeds)': (['DB7_a', 'DB7_b', 'DB7_c'], ['HG7_a', 'HG7_b', 'HG7_c']), 'H7 vs HG7 (8)': (['H7_a', 'H7_b'], ['HG7_a', 'HG7_b']), 'DB7 vs H7 (8)': (['DB7_a', 'DB7_b'], ['H7_a', 'H7_b']),
         'HX1017 vs HG7 (4)': (['HX1017_a'], ['HG7_a']), 'HX1017 vs HX0 (4)': (['HX1017_a'], ['HX0_a']), 'HX1017 vs DB7 (4)': (['HX1017_a'], ['DB7_a']), 'P138A vs P138B (4)': (['P138A_a'], ['P138B_a']), 'P138A vs P138C (4)': (['P138A_a'], ['P138C_a']),
         'E-0136 A7 (DP) vs G7 (GGA+PW), 2 seeds, K off': (['E136A7'], ['E136G7']), 'noise only: DB7 seeds 6-9 vs 10-13 (same plan)': (['DB7_a'], ['DB7_b']), 'noise only: HG7 6-9 vs 10-13': (['HG7_a'], ['HG7_b']), 'noise only: HG7 6-9 vs 14-17': (['HG7_a'], ['HG7_c'])}
out = {}
for nm, (x, y) in pairs.items():
    c = comp(x, y); hw = {f'{n}x{s}': round(196 * float(np.sqrt(c['var_between'] / n + c['var_within'] / (n * s))), 2) for n in (120, 240) for s in (4, 8)}; c['halfwidth_pts'] = hw; out[nm] = c
    print(f"{nm:50s} diff {c['mean_diff_pts']:+6.2f}  disagree {c['disagree_rate']:.3f}  var_b {c['var_between']:.4f} var_w {c['var_within']:.4f}  half-width 120x4 {hw['120x4']} 120x8 {hw['120x8']} 240x4 {hw['240x4']} 240x8 {hw['240x8']}")
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else '/dev/null', 'w'), indent=1)

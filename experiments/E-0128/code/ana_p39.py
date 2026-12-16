"""p39 analysis (login node, numpy). usage: python3 code/ana_p39.py <pu_dir> -> markdown tables on stdout.
pu_dir holds pu_<TAG>.jsonl pulled from E-0132/acc12. Unit = item (120); value per (item, seed) = row 'value'."""
import sys, json, numpy as np, collections
d = sys.argv[1]
ORIG = dict(DG82=['DG82', 'DG82r', 'DG82x', 'DG82y'], DW82=['DW82', 'DW82r', 'DW82x'], D82=['D82', 'D82r', 'D82x'])
NEW = dict(DG82=['P39DG6'], DW82=['P39DW6'], D82=['P39D6'])
def rows(tags):
    R = {}
    for t in tags:
        try:
            for l in open(f'{d}/pu_{t}.jsonl'):
                r = json.loads(l); R[(r['id'], r['k'])] = (r['value'], bool(r['hit_cap']), t)
        except FileNotFoundError: pass
    return R
def mat(R, ks, items):
    V = np.full((len(items), len(ks)), np.nan); C = V.copy()
    for i, it in enumerate(items):
        for j, k in enumerate(ks):
            if (it, k) in R: V[i, j], C[i, j] = R[(it, k)][0], R[(it, k)][1]
    return V, C
P = {p: (rows(ORIG[p]), rows(NEW[p])) for p in ORIG}
items = sorted({i for p in P for R in P[p] for (i, k) in R})
def pair(a, b, ks, which):
    A, _ = mat(P[a][which], ks, items); B, _ = mat(P[b][which], ks, items)
    ok = ~np.isnan(A).any(1) & ~np.isnan(B).any(1)
    x = (A[ok].mean(1) - B[ok].mean(1)) * 100; n = len(x)
    return x.mean(), x.std(ddof=1) / np.sqrt(n), n
print('| pair | seeds | mean diff pt | SE (item-clustered) | n items |\n|---|---|---|---|---|')
for a, b in (('DG82', 'DW82'), ('DG82', 'D82'), ('D82', 'DW82')):
    for name, ks, w in (('0-3', [0, 1, 2, 3], 0), ('4-5', [4, 5], 0), ('0-5', list(range(6)), 0), ('6-9 fresh', [6, 7, 8, 9], 1)):
        m, se, n = pair(a, b, ks, w); print(f'| {a}-{b} | {name} | {m:+.2f} | {se:.2f} | {n} |')
print('\n| plan | seed | acc % | cap-hit % |\n|---|---|---|---|')
for p in P:
    for which, ks in ((0, range(6)), (1, range(6, 10))):
        V, C = mat(P[p][which], list(ks), items)
        for j, k in enumerate(ks): print(f'| {p} | {k} | {np.nanmean(V[:, j]) * 100:.2f} | {np.nanmean(C[:, j]) * 100:.2f} |')
# job random effect: job = (plan, tag group); job-level gap = DG - DW per matched seed group; spread across groups
print('\njob-level DG82-DW82 gaps (item SE inside each group; groups = seed sets of original/new jobs):')
G = [('s0-1', [0, 1], 0), ('s2-3', [2, 3], 0), ('s4-5', [4, 5], 0), ('s6-9 fresh', [6, 7, 8, 9], 1)]
gaps = []
for n_, ks, w in G:
    m, se, n = pair('DG82', 'DW82', ks, w); gaps.append((m, se)); print(f'- {n_}: {m:+.2f} +- {se:.2f}')
g = np.array([m for m, _ in gaps]); s = np.array([se for _, se in gaps]); w = 1 / s ** 2
mu = (w * g).sum() / w.sum(); Q = (w * (g - mu) ** 2).sum(); tau2 = max(0, (Q - (len(g) - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
w2 = 1 / (s ** 2 + tau2); mu2 = (w2 * g).sum() / w2.sum()
print(f'- fixed-effect {mu:+.2f} +- {1 / np.sqrt(w.sum()):.2f}; Q={Q:.2f} (df {len(g) - 1}); DerSimonian-Laird tau={np.sqrt(tau2):.2f}; random-effect {mu2:+.2f} +- {1 / np.sqrt(w2.sum()):.2f}; SD of group gaps {g.std(ddof=1):.2f}')

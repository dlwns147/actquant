# 11-25 the registered falsifier of the designed calibration set (PROJECT.md 00:44): 95 % intervals of the part slopes on the primary pool
# (Qwen3, non-knapsack testbed + design). (a) the registered design model y = a_box + c ln J + sum_p beta_p B_p by least squares;
# (b) the 'parts' posterior of sel_model.py (theta from the saved fit). Also: pair counts of none / prbf with and without memory come
# from the sel_model logs. Usage: POOL=qwen3 python3 tests/analysis/dopt_falsifier.py
import os
exec(open('tests/analysis/sel_model.py').read().split('NP = {')[0])
from scipy import stats
B = [float(r['budget']) for r in csv.DictReader(open(f'save/awq_table/2611231600_{m}_{T}_s0le/archs.csv'))]
box = np.array([int(np.argmin([b - x if x <= b + 1e-6 else 1e9 for b in B])) for x in M])
ok = np.array([min([b - x for b in B if x <= b + 1e-6], default=1e9) < 1e8 for x in M])
sdp = Xp.std(0); Zp = (Xp - Xp.mean(0)) / sdp
X = np.column_stack([(box == k).astype(float) for k in sorted(set(box[ok]))] + [-lnJ] + [Zp])[ok]; Y = y[ok]
bh, *_ = np.linalg.lstsq(X, Y, rcond=None); df = len(Y) - np.linalg.matrix_rank(X); s2 = ((Y - X @ bh) ** 2).sum() / df
se = np.sqrt(np.diag(s2 * np.linalg.pinv(X.T @ X))); t = stats.t.ppf(0.975, df)
print(f'design model: n {len(Y)} df {df} resid sd {s2 ** 0.5:.2f}; slopes per 1 pool sd, box intercepts in')
for i, p in zip(range(X.shape[1] - 7, X.shape[1]), ['-lnJ (per unit)'] + PARTS): print(f'  {p:16s} {bh[i]:+7.2f} [{bh[i] - t * se[i]:+.2f}, {bh[i] + t * se[i]:+.2f}]')

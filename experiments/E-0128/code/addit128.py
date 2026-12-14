"""E-0128 p3 additivity test: predicted additive cost vs measured JSD of front plans. usage: python3 addit128.py <front dir (front.npz, plans/)> <cells dir> [--costs v1.npz]
prints a table + Spearman / Kendall (scipy) and, for the measured plans, which are dominated by which (f2, f3, f1)."""
import sys, json, glob, os
import numpy as np
from scipy.stats import spearmanr, kendalltau
d, cells = sys.argv[1:3]; rows = []
for f in sorted(glob.glob(f'{d}/plans/fp*.json')):
    p = json.load(open(f)); c = f'{cells}/fp{p["idx"]:06d}.json'
    if os.path.exists(c): rows.append((p['idx'], p['cost'], json.load(open(c))['last512'], p['f2'], p['f3']))
a = np.array(rows); print(len(a), 'measured front plans')
if len(a) > 3:
    print('Spearman', spearmanr(a[:, 1], a[:, 2])[0], 'Kendall', kendalltau(a[:, 1], a[:, 2])[0])
    print('| idx | predicted | measured JSD | f2 | f3 |'); print('|---|---|---|---|---|')
    for r in a[np.argsort(a[:, 1])]: print(f'| {int(r[0])} | {r[1]:.3e} | {r[2]:.3e} | {int(r[3])} | {int(r[4])} |')

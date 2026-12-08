# 11-23 REGISTERED (PROJECT.md 'METRIC VS MAP'): does the knapsack's price table (FP16-reference per-module smargin, 8 gov_report docs x
# 8192, the table behind the knapsack-FP16 that wins on Qwen3) price the axis-alone cells like the NON-verdict benchmarks better than the
# search-protocol JSD table (16 x 4096 docs / 128 x 4096 table, the J behind S0)? Per cell (axis x depth third, 21 cells at 2 bits /
# 64 pruned dims from FP16): additive price of the cell under each table vs the cell's benchmark damage (FP16 minus cell, paired items)
# per non-verdict family. Statistic: Spearman over cells per family, combined over families by mean; paired bootstrap over cells for
# the difference smargin - JSD. Decision (written before the run): CI of the difference > 0 on Qwen3 -> the metric is the lever, next
# = stage-2 search on that metric; CI covering 0 -> the knapsack's gain is not from the metric.
import os, sys, json, csv, glob, numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, '.')
src = open('tests/analysis/jr_rates_nv.py').read()
exec(src.split('P = PriceAdj(')[0])                         # FAM, SUB, items(), AA, cells, m
from utils.price_adj import GRP
TAB = {'Qwen3-8B': {'smargin8k': 'save/search/mckp/2611071650_Qwen3-8B_*_keep', 'jsd4k': 'save/search/mckp/2611161146_Qwen3-8B_*'},
       'Llama-3.1-8B-Instruct': {'smargin8k': 'save/search/mckp/2611070500_Llama-3.1-8B-Instruct_*_keep', 'jsd4k': 'save/search/mckp/2611161146_Llama-3.1-8B-Instruct_*'}}[m]
def cellprice(st):
    W = {(x['loc'][0], x['loc'][1]): x for x in st['marginals'][0]['modules']}; K = {(x['kind'], x['loc']): x for x in st['marginals'][1]['modules']}
    L = 1 + max(l for _, l in W)
    dw = lambda mod, l, b: W[mod, l]['d'][W[mod, l]['options'].index(b)]
    dk = lambda kind, l, o: K[kind, l]['d'][[list(map(lambda y: y if not isinstance(y, list) else list(y), q)) for q in K[kind, l]['options']].index(o)]
    th = {'E': range(0, L // 3), 'M': range(L // 3, 2 * L // 3), 'L': range(2 * L // 3, L)}; J = {}
    for t, ls in th.items():
        for g in ('qk2', 'vo2', 'mlp2'): J[f'{g}_{t}'] = sum(max(0.0, dw(mod, l, 2)) for mod, gg in GRP.items() if gg == g for l in ls)
        J[f'kc2_{t}'] = sum(max(0.0, dk('ke', l, [[2, 128], 0])) for l in ls); J[f'vc2_{t}'] = sum(max(0.0, dk('ve', l, [[2, 128], 0])) for l in ls)
        J[f'kp64_{t}'] = sum(max(0.0, dk('ke', l, [[4, 128], 64])) for l in ls); J[f'vp64_{t}'] = sum(max(0.0, dk('ve', l, [[4, 128], 64])) for l in ls)
    return J
PR = {k: cellprice(json.load(open(glob.glob(v)[0] + '/iter_mckp.stats'))) for k, v in TAB.items()}
D = {}
for fam, (kind, ts) in FAM.items():
    F = items(kind, 0)
    if F is None or not all(t in F for t in ts): continue
    for r in AA[1:]:
        X = items(kind, int(r['idx']))
        if X is None or not all(t in X for t in ts): continue
        D.setdefault(fam, {})[r['who']] = np.mean([np.mean([F[t][k] - X[t][k] for k in set(F[t]) & set(X[t])]) for t in ts])
fams = [f for f in D if len(D[f]) == len(cells)]
print(f'== {m}: families complete {fams}')
for k in PR: print(f'  {k:10s} cell prices: ' + ' '.join(f'{c} {PR[k][c]:.3g}' for c in cells))
def stat(idx):
    o = {}
    for k in PR:
        o[k] = np.mean([spearmanr([PR[k][cells[i]] for i in idx], [D[f][cells[i]] for i in idx])[0] for f in fams])
    return o
s = stat(list(range(len(cells))))
for f in fams: print(f'  {f:18s} ' + ' '.join(f'{k} {spearmanr([PR[k][c] for c in cells], [D[f][c] for c in cells])[0]:+.2f}' for k in PR))
rg = np.random.default_rng(0); bs = []
for _ in range(2000):
    i = rg.integers(len(cells), size=len(cells)); x = stat(i); bs.append(x['smargin8k'] - x['jsd4k'])
print(f"  mean Spearman: smargin8k {s['smargin8k']:+.3f}, jsd4k {s['jsd4k']:+.3f}; difference {s['smargin8k'] - s['jsd4k']:+.3f} "
      f"[{np.nanpercentile(bs, 2.5):+.3f}, {np.nanpercentile(bs, 97.5):+.3f}] (cell bootstrap)")

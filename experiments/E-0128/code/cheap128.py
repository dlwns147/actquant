"""E-0128 p1 cheap-variant fidelity (login node, numpy/scipy only): Spearman of cheaper protocols (fewer traces / shorter traces / last-256 window) against the full
protocol (120 traces, last512 mean) over ALL already measured cells: E-0118 p6 cells (data-store ...E-0118/p6/gs15/cells/*.npz) and E-0124 cells (cells124/*.npz).
Per-position jsd of every cell is split into traces with the p6 trace lengths. usage: python3 cheap128.py <p6 cells dir> <e124 cells dir> <traces json> <out.json>"""
import json, sys, glob, os
import numpy as np
from scipy.stats import spearmanr, kendalltau
d6, d24, tj, out = sys.argv[1:5]
lens = np.array([len(t['gen_ids']) for t in json.load(open(tj))]); base = np.concatenate([[0], np.cumsum(lens)]); n = len(lens)
cells = {}
for src, d in (('p6', d6), ('e124', d24)):
    for f in sorted(glob.glob(f'{d}/*.npz')):
        nm = src + ':' + os.path.basename(f)[:-4]
        if nm.endswith('A0stud') or 'ALL32f' in nm: continue
        j = np.load(f)['jsd'].astype(np.float64)
        if len(j) != base[-1]: continue
        cells[nm] = j
names = sorted(cells); print(len(names), 'cells')
def per(j, win):
    return np.array([j[base[i + 1] - win:base[i + 1]].mean() for i in range(n)])
P = {w: np.stack([per(cells[c], w) for c in names]) for w in (256, 512, 1024)}      # [cells, traces]
full = P[512].mean(1)
def rho(v, idx=None):
    m = np.ones(len(names), bool) if idx is None else idx
    return float(spearmanr(v[m], full[m])[0])
fam = {'p6': np.array([c.startswith('p6') for c in names]), 'e124': np.array([c.startswith('e124') for c in names])}
res = dict(n_cells=len(names), cells=names, variants={})
rng = np.random.default_rng(0)
def add(name, tr, win=512, cost=None):
    v = P[win][:, tr].mean(1); t = int(lens[tr].sum()); res['variants'][name] = dict(n_traces=int(len(tr)), tokens_frac=t / lens.sum(), max_len=int(lens[tr].max()), win=win,
        spearman_all=rho(v), kendall_all=float(kendalltau(v, full)[0]), spearman_p6=rho(v, fam['p6']), spearman_e124=rho(v, fam['e124']))
add('full120', np.arange(n))
add('last256_all', np.arange(n), 256); add('last1024_all', np.arange(n), 1024)
for k in (60, 40, 30, 20):
    rs = []
    for s in range(20):
        tr = rng.permutation(n)[:k]; v = P[512][:, tr].mean(1); rs.append(rho(v))
    res['variants'][f'random{k}'] = dict(n_traces=k, spearman_all_mean=float(np.mean(rs)), spearman_all_min=float(np.min(rs)), spearman_all_p10=float(np.percentile(rs, 10)), tokens_frac=k / n * 1.0)
order = np.argsort(lens)
add('shortest60', order[:60]); add('longest60', order[-60:]); add('len<=8192', np.where(lens <= 8192)[0]); add('len>=8192', np.where(lens >= 8192)[0])
# stratified 40: every 3rd trace in length order
for k in (40, 30):
    add(f'strat{k}', order[np.linspace(0, n - 1, k).astype(int)])
# greedy selection on p6 cells only, validated on e124 cells (train / test split guards against over-fitting the subset)
tr_m = fam['p6']; te_m = fam['e124']; sel = []; rest = list(range(n))
for _ in range(40):
    best = None
    for i in rest:
        v = P[512][tr_m][:, sel + [i]].mean(1); r = spearmanr(v, full[tr_m])[0]
        if best is None or r > best[0]: best = (r, i)
    sel.append(best[1]); rest.remove(best[1])
    if len(sel) in (20, 30, 40):
        v = P[512][:, sel].mean(1); res['variants'][f'greedy{len(sel)}_train_p6'] = dict(n_traces=len(sel), tokens_frac=float(lens[sel].sum() / lens.sum()), max_len=int(lens[sel].max()), spearman_p6_train=rho(v, tr_m), spearman_e124_test=rho(v, te_m), spearman_all=rho(v), idx=list(map(int, sel)))
json.dump(res, open(out, 'w'), indent=1)
for k, v in res['variants'].items(): print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items() if a != 'idx'})

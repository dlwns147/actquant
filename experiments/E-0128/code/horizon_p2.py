"""E-0128 p2 (login node, numpy/scipy): how much horizon / how many traces does a cheap JSD score need? From the per-position JSD of the ALREADY measured decode-replay cells
(E-0118 p6 cells + E-0124 cells) compute, per cell, the score at horizon Th (mean JSD of positions [Th-512, Th) of every trace with len >= Th, over n traces chosen evenly by length)
and compare the ranking with the full score (last 512 positions of every trace, 120 traces). usage: horizon_p2.py <p6 cells dir> <e124 cells dir> <traces lens json> <out json>"""
import json, sys, glob, os
import numpy as np
from scipy.stats import spearmanr, kendalltau
d6, d24, lj, out = sys.argv[1:5]
lens = np.array(json.load(open(lj))); base = np.concatenate([[0], np.cumsum(lens)]); n = len(lens); cells = {}
for src, d in (('p6', d6), ('e124', d24)):
    for f in sorted(glob.glob(f'{d}/*.npz')):
        nm = os.path.basename(f)[:-4]
        if nm.endswith('A0stud') or 'ALL32f' in nm: continue
        j = np.load(f)['jsd'].astype(np.float64)
        if len(j) == base[-1]: cells[src + ':' + nm] = j
names = sorted(cells); print(len(names), 'cells')
def win(j, end_off):  # per trace mean over [end-512, end) where end = trace end if end_off is None else end_off (requires len >= end_off)
    return np.array([j[base[i + 1] - 512:base[i + 1]].mean() if end_off is None else (j[base[i] + end_off - 512:base[i] + end_off].mean() if lens[i] >= end_off else np.nan) for i in range(n)])
full = np.array([win(cells[c], None).mean() for c in names]); order = np.argsort(lens); res = {}
for Th in (None, 2048, 3072, 4096, 6144, 8192, 12288):
    P = np.stack([win(cells[c], Th) for c in names]); ok = ~np.isnan(P[0]); idx_all = np.where(ok)[0]
    for k in (120, 40, 24, 16, 8):
        sel = [i for i in idx_all[np.argsort(lens[idx_all])][np.linspace(0, len(idx_all) - 1, min(k, len(idx_all))).astype(int)]]
        v = P[:, sel].mean(1); res[f'Th{Th}_n{len(sel)}'] = dict(Th=Th, n=len(sel), spearman=float(spearmanr(v, full)[0]), kendall=float(kendalltau(v, full)[0]), steps=int(Th or lens[sel].max()), tokens=int(np.minimum(lens[sel], Th or 10**9).sum()))
json.dump(dict(cells=names, variants=res), open(out, 'w'), indent=1)
for k, v in res.items(): print(k, {a: round(b, 4) if isinstance(b, float) else b for a, b in v.items()})

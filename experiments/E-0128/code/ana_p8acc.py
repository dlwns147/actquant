"""E-0128 p8 step 4: accuracy of matched-memory pairs (fresh120 x 1 seed, uncapped, cap 16384). usage: python3 code/ana_p8acc.py  (reads results/p8/acc/pu_*.jsonl; writes results/p8/acc_pairs.md)"""
import json, glob, os
import numpy as np
A = {}
for f in glob.glob('results/p8/acc/pu_*.jsonl'):
    t = os.path.basename(f)[3:-6]; A[t] = {r['id']: r for r in map(json.loads, open(f))}
S = json.load(open('results/p8/summary.json')); fl = S['floor']
PAIRS = [('J53917', 'ST_K4_u4', 'L=2K ~43 MB'), ('J60101', 'GGA_K3_S20', 'L=8K ~90 MB'), ('J66350', 'GGA_K3_ALL16', 'L=16K ~154 MB'), ('J53917', 'ST_K4_u2', 'L=4K ~56 MB')]
cj = {}
import glob as g
for f in g.glob('results/p8/cells/PLAN_*_s128.json'):
    j = json.load(open(f)); cj[j['tag']] = j
out = ['| pair (matched memory) | joint pick | acc % | fixed pick | acc % | acc gap (joint - fixed) pt, paired SE | cum JSD x1e-3 joint / fixed at the pair\'s L | predicted gap pt | gen hit cap joint / fixed |', '|---|---|---|---|---|---|---|---|---|']
rows = json.load(open('results/p8/pairs_pred.json'))
for a, b, lab in PAIRS:
    if a not in A or b not in A: out.append(f'| {lab} | {a} | (missing) | {b} | (missing) | | | | |'); continue
    ids = sorted(set(A[a]) & set(A[b])); va = np.array([A[a][i]['value'] for i in ids]) * 100; vb = np.array([A[b][i]['value'] for i in ids]) * 100; d = va - vb
    ca = sum(bool(A[a][i]['hit_cap']) for i in ids); cb = sum(bool(A[b][i]['hit_cap']) for i in ids)
    p = rows.get(f'{a}|{b}', {})
    out.append(f'| {lab} | {a} | {va.mean():.1f} ± {va.std(ddof=1)/len(ids)**.5:.1f} | {b} | {vb.mean():.1f} ± {vb.std(ddof=1)/len(ids)**.5:.1f} | {d.mean():+.1f} ± {d.std(ddof=1)/len(ids)**.5:.1f} (n={len(ids)}) | {p.get("jj", float("nan")):.3f} / {p.get("jf", float("nan")):.3f} | {p.get("pred", float("nan")):+.1f} | {ca} / {cb} |')
open('results/p8/acc_pairs.md', 'w').write('\n'.join(out)); print('\n'.join(out))

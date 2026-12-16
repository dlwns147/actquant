"""E-0128 p62: C (one-currency joint DP) vs comparators, paired over 120 items, per job (seeds 6-9, 10-13) and pooled (8 seeds).
usage (login node, numpy; acc dirs on the data store or pulled): python3 code/ana_p62.py <acc52 dir> <acc12 dir> <out.md>"""
import json, sys, os, numpy as np
d52, d12, outf = sys.argv[1:4]
def find(t):
    for d in (d52, d12):
        if os.path.exists(f'{d}/pu_{t}.jsonl') and os.path.exists(f'{d}/{t}_pm.jsonl'): return d
ARMS = {  # arm -> (tag seeds 6-9, tag seeds 10-13)
 'C72': ('P62C72', 'P62C72s10'), 'C82': ('P62C82', 'P62C82s10'), 'C93': ('P62C93', 'P62C93s10'),
 'JG72': ('P46JG72', 'P62JG72s10'), 'DG82': ('P39DG6', 'P41DG10'), 'AQJ82s': ('P47AQJ82s', 'P47AQJ82s10'), 'D93': ('P46D93', 'P62D93s10')}
def load(t):
    d = find(t)
    if d is None: return None
    by, ng, cp, pk = {}, {}, {}, []
    for l in open(f'{d}/pu_{t}.jsonl'): r = json.loads(l); by.setdefault(r['id'], []).append(r['value'])
    for l in open(f'{d}/{t}_pm.jsonl'):
        r = json.loads(l); ng.setdefault(r['id'], []).append(r['n_gen']); cp.setdefault(r['id'], []).append(float(r['hit_cap']))
        if r.get('ledger_peak'): pk.append(r['ledger_peak'])
    ids = sorted(by); f = lambda D: np.array([np.mean(D[i]) for i in ids])
    return dict(acc=f(by) * 100, ng=f(ng), cap=f(cp) * 100, peak=(float(np.mean(pk)) / 1e6 if pk else None), n=len(ids), ids=ids)
se = lambda x: x.std(ddof=1) / len(x) ** .5
A = {k: [load(t) for t in v] for k, v in ARMS.items()}
out = ['| arm | job | acc % ± SE | cap-hit % | mean n_gen | ledger peak MB |', '|---|---|---|---|---|---|']
for k, v in A.items():
    for j, p in enumerate(v):
        out.append(f'| {k} | {("6-9", "10-13")[j]} | ' + (f'{p["acc"].mean():.1f} ± {se(p["acc"]):.1f} | {p["cap"].mean():.1f} | {p["ng"].mean():.0f} | {p["peak"] if p["peak"] is None else round(p["peak"], 1)} |' if p else 'missing | | | |'))
out += ['', '| contrast (differs: state+KV plan scores; same: W4, items, cap 16,384, p52 pipeline) | acc pt ± SE pooled | z | seeds 6-9 | seeds 10-13 | cap-hit pt ± SE |', '|---|---|---|---|---|---|']
for a, b in [('C72', 'JG72'), ('C82', 'DG82'), ('C82', 'AQJ82s'), ('C93', 'D93'), ('C72', 'C82'), ('C93', 'C82')]:
    ps = [(A[a][i], A[b][i]) for i in range(2) if A[a][i] and A[b][i]]
    if not ps: continue
    x = np.mean([p[0]['acc'] - p[1]['acc'] for p in ps], 0); c = np.mean([p[0]['cap'] - p[1]['cap'] for p in ps], 0)
    per = [(lambda y: f'{y.mean():+.1f} ± {se(y):.1f}')(A[a][i]['acc'] - A[b][i]['acc']) if A[a][i] and A[b][i] else '-' for i in range(2)]
    out.append(f'| {a} − {b} ({len(ps)} job pair) | {x.mean():+.1f} ± {se(x):.1f} | {x.mean() / se(x):+.1f} | {per[0]} | {per[1]} | {c.mean():+.1f} ± {se(c):.1f} |')
open(outf, 'w').write('\n'.join(out)); print('\n'.join(out))

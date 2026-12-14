"""E-0128 p3e analysis (gs15, cwd /SSD/actquant_rloop/E-0128/p3e; stdlib only). DP picks p3b/acc/pu_<tag>_k<s>.jsonl vs fast-path comparison cells acc/pu_<KV>-<ST>_m<M>_k<s>.jsonl.
Paired by (item id, seed) (only pairs present in both); per-item mean of the paired differences; SE clustered over items (n items - 1). Only COMPLETE cells (120 items x 3 seeds) enter 'best static'.
Also reports old-path (E-0121 p1d, run121) cells for reference and flags incomplete ones. -> ana_e.md / ana_e.json"""
import json, glob, os, math, re
E21 = '/SSD/actquant_rloop/E-0121'; X = '/SSD/actquant_rloop/E-0128'
PICK = {96: 'M96L8', 128: 'M128L16', 160: 'M160L16', 192: 'M192L16'}
def load(fs):
    d = {}
    for f in fs:
        for l in open(f):
            r = json.loads(l); d[(r['id'], r['k'])] = r['value']
    return d
def pair(a, b):
    ks = sorted(set(a) & set(b)); per = {}
    for k in ks: per.setdefault(k[0], []).append(a[k] - b[k])
    x = [sum(v) / len(v) for v in per.values()]; n = len(x)
    if n < 2: return None
    m = sum(x) / n; return 100 * m, 100 * math.sqrt(sum((v - m) ** 2 for v in x) / (n - 1) / n), len(ks), n
def acc(d): return 100 * sum(d.values()) / len(d)
def complete(d): return len({i for i, _ in d}) == 120 and len({k for _, k in d}) == 3 and len(d) == 360
L = []; J = {}
for M, pt in PICK.items():
    P = load(sorted(glob.glob(f'{X}/p3b/acc/pu_{pt}_k*.jsonl')))
    cells = {}
    for kv, st in (('PK', 'fp32'), ('K3', 'fp32'), ('K3', 'S20'), ('K3', 'S30')):
        d = load(sorted(glob.glob(f'acc/pu_{kv}-{st}_m{M}_k*.jsonl')))
        if d: cells[f'{kv}-{st}'] = d
    L += [f'### cap {M} MB — DP pick {pt}: ' + (f'{acc(P):.1f} % ({len(P)} rows, seeds {sorted({k for _, k in P})}, complete={complete(P)})' if P else 'no rows'), '',
          '| fast-path cell | rows | seeds | complete | acc % | DP − cell (pt ± SE) | paired rows / items |', '|---|---|---|---|---|---|---|']
    for n, d in cells.items():
        r = pair(P, d) if P else None
        L.append(f'| {n} | {len(d)} | {sorted({k for _, k in d})} | {complete(d)} | {acc(d):.1f} | ' + (f'{r[0]:+.1f} ± {r[1]:.1f} | {r[2]} / {r[3]} |' if r else '- | - |'))
        J[f'{M}:{n}'] = dict(acc=acc(d), complete=complete(d), diff=r)
    comp = {n: d for n, d in cells.items() if complete(d)}
    if comp and P:
        b = max(comp, key=lambda n: acc(comp[n])); r = pair(P, comp[b])
        L += ['', f'best complete static: **{b}** {acc(comp[b]):.1f} %; DP − best = {r[0]:+.1f} ± {r[1]:.1f}; ' + ('within 1 SE or better: YES' if r[0] >= -r[1] else 'within 1 SE or better: NO') + (' (DP pick incomplete)' if not complete(P) else '')]
        J[f'{M}:best'] = dict(name=b, diff=r, ok=r[0] >= -r[1], dp_complete=complete(P))
    L.append('')
open('ana_e.md', 'w').write('\n'.join(L)); json.dump(J, open('ana_e.json', 'w'), indent=1); print('\n'.join(L))

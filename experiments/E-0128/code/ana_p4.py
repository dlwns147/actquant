"""E-0128 p4 analysis: DP-ladder length schedule (LAD) vs K3-LS20, K3-S20, K3-S30, K3-fp32, p3h DP pick; (item, seed) pairs, per-item mean difference, SE clustered over items.
usage: python3 ana_p4.py <dir with pu_LAD_m*_k*.jsonl, pu_K3-*.jsonl, pu_M96L8_k*.jsonl, pu_M128L16_k*.jsonl> [out.md]
Decision line (exploratory): LAD >= K3-LS20 within 1 SE at both caps (LAD - LS20 >= -1 SE) and LAD - best static >= +3 pt point estimate at both caps."""
import json, glob, sys, numpy as np, collections
D = sys.argv[1]
def load(pat):
    d = {}
    for f in glob.glob(f'{D}/{pat}'):
        for l in open(f):
            r = json.loads(l); d[(r['id'], r['k'])] = r
    return d
PICK = {96: 'M96L8', 128: 'M128L16'}
out = []; res = {}
def diff(a, b):
    keys = sorted(set(a) & set(b)); it = collections.defaultdict(list)
    for k in keys: it[k[0]].append(a[k]['value'] - b[k]['value'])
    m = np.array([np.mean(v) for v in it.values()]); se = m.std(ddof=1) / np.sqrt(len(m)) if len(m) > 1 else float('nan')
    return 100 * m.mean(), 100 * se, len(keys), len(it)
for cap in (96, 128):
    ld = load(f'pu_LAD_m{cap}_k*.jsonl')
    if not ld: continue
    cells = {'K3-LS20': load(f'pu_K3-LS20_m{cap}_k*.jsonl'), 'K3-S20': load(f'pu_K3-S20_m{cap}_k*.jsonl'), 'K3-S30': load(f'pu_K3-S30_m{cap}_k*.jsonl'),
             'K3-fp32': load(f'pu_K3-fp32_m{cap}_k*.jsonl'), 'p3h DP pick': load(f'pu_{PICK[cap]}_k*.jsonl')}
    acc = lambda d: 100 * np.mean([r['value'] for r in d.values()])
    ev = np.mean([max(0, r['n_in'] + r['n_gen'] - 0) for r in ld.values()])
    out.append(f'### cap {cap} MB: ladder {acc(ld):.1f} % ({len(ld)} rows), mean n_gen {np.mean([r["n_gen"] for r in ld.values()]):.0f}, hit_cap {100*np.mean([r["hit_cap"] for r in ld.values()]):.1f} %')
    out.append('| cell | rows | acc % | LAD − cell (pt ± SE) | paired rows / items |\n|---|---|---|---|---|')
    res[cap] = {}
    for n, c in cells.items():
        if not c: continue
        m, se, nk, ni = diff(ld, c); res[cap][n] = (acc(c), m, se)
        out.append(f'| {n} | {len(c)} | {acc(c):.1f} | {m:+.1f} ± {se:.1f} | {nk} / {ni} |')
    out.append('')
dec = []
for cap, r in res.items():
    st = {n: v for n, v in r.items() if n != 'K3-LS20'}
    if 'K3-LS20' not in r or not st: continue
    best = max(st, key=lambda n: st[n][0]); m_ls, se_ls = r['K3-LS20'][1], r['K3-LS20'][2]; m_b = st[best][1]
    dec.append((cap, m_ls >= -se_ls, m_b >= 3.0, best, m_ls, se_ls, m_b))
    out.append(f'cap {cap}: LAD − LS20 = {m_ls:+.1f} ± {se_ls:.1f} (>= −1 SE: {m_ls >= -se_ls}); best static = {best} ({st[best][0]:.1f} %), LAD − best static = {m_b:+.1f} (>= +3: {m_b >= 3.0})')
if len(dec) == 2:
    ok = all(d[1] and d[2] for d in dec); out.append(f'\nDECISION (exploratory): {"CANDIDATE for a method-contest prereg" if ok else "record only"} (both caps pass: {ok})')
s = '\n'.join(out); print(s)
if len(sys.argv) > 2: open(sys.argv[2], 'w').write(s + '\n')

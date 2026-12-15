"""E-0132 p2 step 1 analysis: K3-LS20 (late switch fp32 -> S20) vs K3-S20, K3-S30, K3-fp32 (p3e) and the p3h DP pick (p3b), paired by (item, seed), per-item mean difference, SE clustered over items.
usage: python3 ana_ls.py <pu dir> [out.md]"""
import json, glob, sys, numpy as np, collections
D = sys.argv[1]
def load(pat):
    d = {}
    for f in glob.glob(f'{D}/{pat}'):
        for l in open(f):
            r = json.loads(l); d[(r['id'], r['k'])] = r
    return d
PICK = {96: 'M96L8', 128: 'M128L16'}
out = []
for cap in (96, 128):
    ls = load(f'pu_K3-LS20_m{cap}_k*.jsonl')
    cells = {'K3-S20': load(f'pu_K3-S20_m{cap}_k*.jsonl'), 'K3-S30': load(f'pu_K3-S30_m{cap}_k*.jsonl'), 'K3-fp32': load(f'pu_K3-fp32_m{cap}_k*.jsonl'), 'p3h DP pick': load(f'pu_{PICK[cap]}_k*.jsonl')}
    acc = lambda d: 100 * np.mean([r['value'] for r in d.values()])
    out.append(f'### cap {cap} MB: K3-LS20 {acc(ls):.1f} % ({len(ls)} rows), mean n_gen {np.mean([r["n_gen"] for r in ls.values()]):.0f}, hit_cap {100*np.mean([r["hit_cap"] for r in ls.values()]):.1f} %, evicted/row {np.mean([max(0, r["n_in"]+r["n_gen"]-(r["Bb"] or 10**9)) for r in ls.values()]):.0f}\n')
    out.append('| cell | rows | acc % | LS20 − cell (pt ± SE) | paired rows / items |\n|---|---|---|---|---|')
    for n, c in cells.items():
        keys = sorted(set(ls) & set(c)); it = collections.defaultdict(list)
        for k in keys: it[k[0]].append(ls[k]['value'] - c[k]['value'])
        m = np.array([np.mean(v) for v in it.values()]); se = m.std(ddof=1) / np.sqrt(len(m))
        out.append(f'| {n} | {len(c)} | {acc(c):.1f} | {100*m.mean():+.1f} ± {100*se:.1f} | {len(keys)} / {len(it)} |')
    out.append('')
s = '\n'.join(out); print(s)
if len(sys.argv) > 2: open(sys.argv[2], 'w').write(s + '\n')

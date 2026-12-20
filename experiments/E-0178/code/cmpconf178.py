"""E-0178 confirmation compare: per task, paired by (item, seed) vs hx: acc, cap, diff with 95% bootstrap over items (seeds averaged within item). usage: cmpconf178.py scored.jsonl"""
import json, sys, numpy as np, collections
rows = [json.loads(l) for l in open(sys.argv[1])]; D = collections.defaultdict(dict)
for r in rows: D[(r['task'], r['arm'])][(r['id'], r['seed'])] = (r['value'], r['hit_cap'])
rng = np.random.default_rng(0)
for task in sorted({t for t, _ in D}):
    hx = D[(task, 'hx')]
    for (t, arm), d in sorted(D.items()):
        if t != task: continue
        keys = sorted(set(d) & set(hx)); v = np.array([d[k][0] for k in keys]); c = np.mean([d[k][1] for k in keys])
        line = f'{task} {arm}: n {len(keys)} acc {100*v.mean():.1f} cap {100*c:.1f}'
        if arm != 'hx':
            per = collections.defaultdict(list)
            for k in keys: per[k[0]].append(d[k][0] - hx[k][0])
            dv = np.array([np.mean(x) for x in per.values()]); bs = [dv[rng.integers(0, len(dv), len(dv))].mean() for _ in range(10000)]
            line += f' | vs hx {100*dv.mean():+.1f} pp [{100*np.percentile(bs,2.5):+.1f}, {100*np.percentile(bs,97.5):+.1f}] ({len(dv)} items)'
        print(line)

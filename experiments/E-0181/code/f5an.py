import json, numpy as np, sys
sys.path.insert(0,'/SSD/actquant_rloop/work/rloop/experiments/E-0099/code')
import tasks99
def parsed(r):
    p = tasks99.last_json(r['text'].split('</think>')[-1]); return isinstance(p, dict) and isinstance(p.get('solution'), dict)
rows = [json.loads(l) for l in open('/SSD/actquant_rloop/E-0181/f5/scored.jsonl')]
for r in rows:
    r['_p'] = parsed(r) if r['task'] == 'zebra' and not r['hit_cap'] else False; r['text'] = None
D = 2.64; rng = np.random.default_rng(0)
out = {}
for task in ('math', 'zebra'):
    R = {}
    for r in rows:
        if r['task'] != task: continue
        R.setdefault((r['arm'], r['id']), {})[r['seed']] = r
    arms = sorted({a for a, _ in R}); print(task, arms)
    ids = sorted({i for a, i in R if (('r2h', i) in R and ('quad', i) in R)})
    seeds = sorted({s for k in R for s in R[k]})
    def stats(arm, sel):
        a = [R[(arm, ids[i])][s] for i in sel for s in seeds if s in R[(arm, ids[i])]]
        n = len(a); fin = [x for x in a if not x['hit_cap']]
        d = dict(acc=100 * np.mean([x['value'] for x in a]), cap=100 * np.mean([x['hit_cap'] for x in a]),
                 facc=100 * np.mean([x['value'] for x in fin]) if fin else np.nan)
        if task == 'zebra': d['ret'] = 100 * np.mean([x['_p'] for x in fin]) if fin else np.nan
        return d
    full = {a: stats(a, range(len(ids))) for a in ('r2h', 'quad')}
    keys = list(full['r2h']); B = {k: [] for k in keys}
    for _ in range(10000):
        sel = rng.integers(0, len(ids), len(ids))
        s1, s2 = stats('r2h', sel), stats('quad', sel)
        for k in keys: B[k].append(s1[k] - s2[k])
    res = {}
    for k in keys:
        p = full['r2h'][k] - full['quad'][k]; lo, hi = np.nanpercentile(B[k], [2.5, 97.5])
        res[k] = dict(r2h=full['r2h'][k], quad=full['quad'][k], diff=p, lo=lo, hi=hi)
        print(task, k, 'r2h %.2f quad %.2f diff %+.2f [%.2f, %.2f]' % (full['r2h'][k], full['quad'][k], p, lo, hi))
    ok = res['acc']['lo'] > -D and res['facc']['lo'] > -D and res['cap']['hi'] < D and (task != 'zebra' or res['ret']['lo'] > -D)
    rej = res['acc']['diff'] < -D
    res['verdict'] = 'REJECT' if rej else ('NON-INFERIOR' if ok else 'INCONCLUSIVE'); res['n_items'] = len(ids); res['seeds'] = seeds
    print(task, 'n', len(ids), 'seeds', seeds, res['verdict']); out[task] = res
json.dump(out, open('/SSD/actquant_rloop/E-0181/f5/f5res.json', 'w'), indent=1, default=float)

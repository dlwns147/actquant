"""E-0135 step 0: uncapped vs capped (SnapKV-D, K3-S30 96 MB) on dev pilot118, paired (item, seed), item-clustered SE. Capped rows reused from E-0128 p3e (seeds 0,1 paired)."""
import json, glob, numpy as np, collections
def load(p):
    d = {}
    for f in sorted(glob.glob(p)):
        for l in open(f): r = json.loads(l); d[(r['id'], r['k'])] = r
    return d
U = load('results/p1/unc/pu_*.jsonl'); C = load('results/p1/cap/pu_*.jsonl')
C01 = {k: v for k, v in C.items() if k[1] in (0, 1)}
acc = lambda d: 100 * np.mean([r['value'] for r in d.values()])
it = collections.defaultdict(list)
for k in set(U) & set(C01): it[k[0]].append(C01[k]['value'] - U[k]['value'])
m = np.array([np.mean(v) for v in it.values()]) * 100
print(f'uncapped rows {len(U)} acc {acc(U):.1f}; capped seeds0-1 rows {len(C01)} acc {acc(C01):.1f}; capped seeds0-2 rows {len(C)} acc {acc(C):.1f}')
print(f'capped - uncapped (paired, {len(m)} items, {len(it)*2} rows): {m.mean():+.1f} +- {m.std(ddof=1)/np.sqrt(len(m)):.1f} pt')
print('uncapped hit_cap %', 100*np.mean([r['hit_cap'] for r in U.values()]), 'capped hit_cap %', 100*np.mean([r['hit_cap'] for r in C01.values()]))
print('capped evict rounds mean', np.mean([r['evict_rounds'] or 0 for r in C01.values()]), 'n_gen mean unc', np.mean([r['n_gen'] for r in U.values()]))
print('STOP' if m.mean() > -3 else 'CONTINUE', '(rule: STOP if capped - uncapped > -3)')

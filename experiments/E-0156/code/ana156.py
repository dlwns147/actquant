"""E-0156 p1 analysis: per task and arm accuracy (cap hits = 0), cap-hit rate, length bins, paired difference from the Eq. 8 DP (item-clustered bootstrap, plain 95 % and studentized max-t simultaneous over the challenger arms).
usage: python ana156.py <acc dir> <out json> [seeds e.g. 0,1,2,3]"""
import sys, json, glob, os, collections
import numpy as np
d, outf = sys.argv[1], sys.argv[2]; SEEDS = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else '0,1,2,3').split(',')]
ARMS = ['DP579', 'STEP579', 'GGA579', 'fp32']; CH = ['STEP579', 'GGA579']; rng = np.random.default_rng(156)
def load(task, arm):
    rows = []
    for f in sorted(glob.glob(f'{d}/pu_{task}_{arm}_k*.jsonl')):
        for l in open(f): rows.append(json.loads(l))
    return [r for r in rows if r['k'] in SEEDS]
res = {}
for task, key in (('math', 'value'), ('zebra', 'exact')):
    R = {a: load(task, a) for a in ARMS}; ids = sorted({r['id'] for r in R['DP579']}) if R['DP579'] else []
    if not ids: continue
    M = {}; cap = {}; ng = {}
    for a in ARMS:
        if not R[a]: continue
        s = collections.defaultdict(list); c = collections.defaultdict(list); g = collections.defaultdict(list)
        for r in R[a]: s[r['id']].append(0.0 if r['hit_cap'] else float(r[key])); c[r['id']].append(float(r['hit_cap'])); g[r['id']].append(r['n_gen'])
        if len(s) != len(ids) or any(len(v) != len(SEEDS) for v in s.values()): res.setdefault(task, {})[a + '_incomplete'] = dict(n_items=len(s), rows=len(R[a])); continue
        M[a] = np.array([np.mean(s[i]) for i in ids]) * 100; cap[a] = np.array([np.mean(c[i]) for i in ids]) * 100; ng[a] = np.array([np.mean(g[i]) for i in ids])
    t = res.setdefault(task, {}); t['n_items'] = len(ids); t['seeds'] = SEEDS; t['metric'] = key + ' (cap hit = 0)'
    for a in M:
        allg = np.array([r['n_gen'] for r in R[a]]); bins = np.digitize(allg, [4096, 8192, 12288, 16384 - 1])
        t[a] = dict(acc=float(M[a].mean()), cap_hit=float(cap[a].mean()), n_gen_mean=float(allg.mean()), bins={n: int((bins == i).sum()) for i, n in enumerate(['<4K', '4-8K', '8-12K', '12-16K', 'cap'])},
                    per_seed=[float(np.mean([0.0 if r['hit_cap'] else float(r[key]) for r in R[a] if r['k'] == k]) * 100) for k in SEEDS])
        if task == 'zebra': t[a]['cell_acc'] = float(np.mean([0.0 if r['hit_cap'] else float(r['cell_acc']) for r in R[a]]) * 100)
    if 'DP579' in M:
        B = 20000; n = len(ids); idx = rng.integers(0, n, (B, n)); out = {}
        stats = {}
        for a in CH + ['fp32']:
            if a not in M: continue
            x = M[a] - M['DP579']; bs = x[idx].mean(1); se = x[idx].std(1).mean() if False else bs.std(); est = x.mean()
            stats[a] = (est, bs, se)
        arms_sim = [a for a in CH if a in stats]
        if arms_sim:
            mt = np.max([np.abs(stats[a][1] - stats[a][0]) / stats[a][2] for a in arms_sim], axis=0); crit = float(np.quantile(mt, 0.95))
        for a, (est, bs, se) in stats.items():
            plain = [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]
            out[a] = dict(diff=float(est), se=float(se), plain95=plain, simultaneous95=([float(est - crit * se), float(est + crit * se)] if a in arms_sim else None), paired_capdiff=float((cap[a] - cap['DP579']).mean()))
        t['vs_DP579'] = out
json.dump(res, open(outf, 'w'), indent=1); print(json.dumps(res, indent=1))

"""E-0156 p3 analysis = ana156.py extended to several byte points. Each point: a folder, the Eq. 8 DP arm of that point (the bar), its challenger arms; the fp32-state ceiling is shared (folder acc156).
Rows are the pu_<task>_<arm>_k*.jsonl files written by score121 (which calls finalize87.score for MATH) and by E-0132 score_p5.py (ZebraLogic), so both scorers' outputs are read as they are.
usage: python ana156p3.py <root dir holding acc156, acc156p2, acc156p3> <out json> [seeds e.g. 0,1,2,3]
Each point is reported only for the tasks where bar + all arms are complete (all items x all seeds); an incomplete arm is listed as such and is left out of the simultaneous interval."""
import sys, json, glob, collections
import numpy as np
root, outf = sys.argv[1], sys.argv[2]; SEEDS = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else '0,1,2,3').split(',')]
POINTS = {
    'P579 (5.79 b)': dict(dir='acc156', bar='DP579', ch=['STEP579', 'GGA579']),
    'P7MB (6,998,368 B)': dict(dir='acc156p2', bar='P52DB77', ch=['EQ8M47', 'ASTEP7', 'APACE7']),
    'P644 (6.44 b)': dict(dir='acc156p3', bar='DP644', ch=['PACE48', 'GGA644']),
}
CEIL = ('acc156', 'fp32'); B = 20000
def load(dr, task, arm):
    rows = []
    for f in sorted(glob.glob(f'{root}/{dr}/pu_{task}_{arm}_k*.jsonl')):
        rows += [json.loads(l) for l in open(f)]
    return [r for r in rows if r['k'] in SEEDS]
def per_item(rows, key):
    s = collections.defaultdict(list); c = collections.defaultdict(list)
    for r in rows: s[r['id']].append(0.0 if r['hit_cap'] else float(r[key])); c[r['id']].append(float(r['hit_cap']))
    return s, c
res = {}; rng = np.random.default_rng(156)
for pname, P in POINTS.items():
    for task, key in (('math', 'value'), ('zebra', 'exact')):
        arms = [P['bar']] + P['ch'] + ['fp32']; R = {}
        for a in arms: R[a] = load(*(CEIL[0], task, 'fp32') if a == 'fp32' else (P['dir'], task, a))
        if not R[P['bar']]: continue
        ids = sorted({r['id'] for r in R[P['bar']]}); M = {}; cap = {}; t = res.setdefault(pname, {}).setdefault(task, dict(n_items=len(ids), seeds=SEEDS, metric=key + ' (cap hit = 0)'))
        for a in arms:
            if not R[a]: t[a + '_missing'] = True; continue
            s, c = per_item(R[a], key)
            if sorted(s) != ids or any(len(v) != len(SEEDS) for v in s.values()): t[a + '_incomplete'] = dict(n_items=len(s), rows=len(R[a])); continue
            M[a] = np.array([np.mean(s[i]) for i in ids]) * 100; cap[a] = np.array([np.mean(c[i]) for i in ids]) * 100
            allg = np.array([r['n_gen'] for r in R[a]]); bins = np.digitize(allg, [4096, 8192, 12288, 16383])
            t[a] = dict(acc=float(M[a].mean()), cap_hit=float(cap[a].mean()), n_gen_mean=float(allg.mean()), bins={n: int((bins == i).sum()) for i, n in enumerate(['<4K', '4-8K', '8-12K', '12-16K', 'cap'])},
                        per_seed=[float(np.mean([0.0 if r['hit_cap'] else float(r[key]) for r in R[a] if r['k'] == k]) * 100) for k in SEEDS])
            if task == 'zebra': t[a]['cell_acc'] = float(np.mean([0.0 if r['hit_cap'] else float(r['cell_acc']) for r in R[a]]) * 100)
        if P['bar'] not in M: continue
        idx = rng.integers(0, len(ids), (B, len(ids))); stats = {}
        for a in P['ch'] + ['fp32']:
            if a in M: x = M[a] - M[P['bar']]; bs = x[idx].mean(1); stats[a] = (x.mean(), bs, bs.std())
        sim = [a for a in P['ch'] if a in stats]
        crit = float(np.quantile(np.max([np.abs(stats[a][1] - stats[a][0]) / stats[a][2] for a in sim], axis=0), 0.95)) if sim else None
        t['vs_' + P['bar']] = {a: dict(diff=float(e), se=float(se), plain95=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                                      simultaneous95=([float(e - crit * se), float(e + crit * se)] if a in sim else None), paired_capdiff=float((cap[a] - cap[P['bar']]).mean()))
                               for a, (e, bs, se) in stats.items()}
json.dump(res, open(outf, 'w'), indent=1); print(json.dumps(res, indent=1))

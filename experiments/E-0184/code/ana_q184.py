"""E-0184 Exp 3 analysis (prereg results/exp3/prereg_q.md) on scored rows (score_q184.py output). B2T jobs q3B_*: arms R0, Rall, RJ, RL, RB2;
HX1017 jobs q3H_*: R0 rows = arm HX (others reported as HX+arm). retention = stopped AND parsed; per item x point mean over K; paired vs B2T R0;
bootstrap over items (10,000, seed 0). usage: ana_q184.py 'scored/q3*.jsonl' RESULT.json"""
import json, sys, glob, collections, numpy as np
by = collections.defaultdict(lambda: collections.defaultdict(list)); st = {}
for f in sorted(glob.glob(sys.argv[1])):
    for l in open(f):
        r = json.loads(l); H = r['job'].startswith('q3H'); a = ('HX' if r['arm'] == 'R0' else 'HX+' + r['arm']) if H else r['arm']
        by[(r['hid'], r['point'])][a].append(r); st[r['hid']] = r['stratum']
rng = np.random.default_rng(0)
def boot(v):
    v = np.asarray(v, float); b = v[rng.integers(0, len(v), (10000, len(v)))].mean(1); return [round(float(v.mean() * 100), 1), round(float(np.percentile(b, 2.5) * 100), 1), round(float(np.percentile(b, 97.5) * 100), 1), len(v)]
m = lambda rows, k: np.mean([x[k] for x in rows])
out = {}
for s in ('ZL', 'ZK'):
    for pt in ('pA', 'pB'):
        G = [g for g in by if st[g[0]] == s and g[1] == pt]
        if not G: continue
        arms = sorted({a for g in G for a in by[g]})
        res = dict(retained={a: boot([m(by[g][a], 'retained') for g in G]) for a in arms}, stopped={a: boot([m(by[g][a], 'stopped') for g in G]) for a in arms},
                   parsed_among_stopped={a: round(100 * np.mean([x['parsed'] for g in G for x in by[g][a] if x['stopped']] or [np.nan]), 1) for a in arms},
                   rescue={a: boot([m(by[g][a], 'retained') - m(by[g]['R0'], 'retained') for g in G]) for a in arms if a != 'R0'})
        out[f'{s}_{pt}'] = res
        print(f'== {s} {pt} ({len(G)}) retained %', {a: v[0] for a, v in res['retained'].items()}); print('   stopped %', {a: v[0] for a, v in res['stopped'].items()})
        for a, v in res['rescue'].items(): print(f'   rescue {a:10s} {v[0]:+6.1f} [{v[1]:+6.1f}, {v[2]:+6.1f}]')
json.dump(out, open(sys.argv[2], 'w'), indent=1)

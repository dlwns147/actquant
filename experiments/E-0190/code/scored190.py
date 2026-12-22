"""scored190.py: last width diagnostic (plan.md + p10 amendment). 200 non-benchmark prompts; nostop (row not stopped by 16,384) and tokens; paired per prompt (mean over seeds 0, 1; anything against EE uses seed 0 only), bootstrap over prompts 10,000 rng 0. repo root"""
import json, numpy as np
D = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0190/out/d/'; M = {}; K = {}
for a in ('W5S', 'W5E', 'RSR', 'DBR', 'EE'):
    for k in ((0,) if a == 'EE' else (0, 1)):
        R = {r['group']: r for r in map(json.loads, open(D + f'{a}_{k}.jsonl'))}; assert len(R) == 200 and all(r['meta']['arm'] == a and r['meta']['rep'] == k and r['n_end'] == 16384 for r in R.values()); K = {g: r['meta']['kind'] for g, r in R.items()}
        M[a, k] = np.array([[100. * (not R[g]['stopped']), len(R[g]['gen'])] for g in sorted(R)])
G = sorted(K); kd = np.array([K[g] for g in G]); o = {}
def ci(d): b = d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1); return [round(float(v), 1) for v in (d.mean(), *np.percentile(b, (2.5, 97.5)))]
for n in ('all', 'math', 'struct'):
    s = np.ones(200, bool) if n == 'all' else kd == n; o[n] = {'n': int(s.sum())}
    for a in ('W5S', 'W5E', 'RSR', 'DBR', 'EE'): v = np.mean([M[x][s] for x in M if x[0] == a], 0); o[n][a] = dict(nostop=round(float(v[:, 0].mean()), 1), tokens=round(float(v[:, 1].mean())), median=float(np.median(v[:, 1])))
    for a, b in (('W5S', 'RSR'), ('W5E', 'W5S'), ('W5E', 'RSR'), ('W5E', 'DBR'), ('DBR', 'RSR'), ('RSR', 'EE'), ('DBR', 'EE'), ('W5E', 'EE')):
        ks = (0,) if b == 'EE' else (0, 1); d = np.mean([M[a, k] - M[b, k] for k in ks], 0)[s]; o[n][f'{a} - {b}'] = dict(nostop=ci(d[:, 0]), tokens=ci(d[:, 1]))
    print('##', n); [print('  ', k, v) for k, v in o[n].items()]
json.dump(o, open('experiments/E-0190/results/d190.json', 'w'), indent=1)

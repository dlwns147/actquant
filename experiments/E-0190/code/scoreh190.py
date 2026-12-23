"""scoreh190.py: HG7 test (plan.md, WHY HX1017 WINS): nostop and tokens on the 200 non-benchmark prompts, two seeds, prompt bootstrap (rng 0). repo root"""
import json, numpy as np
D = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0190/out/d/'; M = {}
for a in ('HG7', 'RSR', 'DBR', 'W5S', 'EE'):
    for k in ((0,) if a == 'EE' else (0, 1)):
        R = {r['group']: r for r in map(json.loads, open(D + f'{a}_{k}.jsonl'))}; assert len(R) == 200 and all(r['meta']['arm'] == a and r['meta']['rep'] == k for r in R.values()); G = sorted(R); kd = np.array([R[g]['meta']['kind'] for g in G]); M[a, k] = np.array([[100. * (not R[g]['stopped']), len(R[g]['gen'])] for g in G])
def ci(d): b = d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1); return [round(float(v), 1) for v in (d.mean(), *np.percentile(b, (2.5, 97.5)))]
o = {}
for n in ('all', 'math', 'struct'):
    s = np.ones(200, bool) if n == 'all' else kd == n; o[n] = {a: np.mean([M[x][s].mean(0) for x in M if x[0] == a], 0).round(1).tolist() for a in ('HG7', 'RSR', 'DBR', 'W5S', 'EE')}
    for b in ('RSR', 'DBR', 'W5S', 'EE'): d = np.mean([M['HG7', k] - M[b, k] for k in ((0,) if b == 'EE' else (0, 1))], 0)[s]; o[n]['HG7 - ' + b] = dict(nostop=ci(d[:, 0]), tokens=ci(d[:, 1]))
    print('##', n); [print('  ', k, v) for k, v in o[n].items()]
h, b = o['all']['HG7 - DBR']['nostop'], o['all']['HG7 - RSR']['nostop']; o['verdict'] = 'HOLDS' if h[2] < 0 and b[0] <= 5 else 'FAILS' if b[1] > 0 and b[0] > 7.2 else 'OPEN'; print(o['verdict']); json.dump(o, open('experiments/E-0190/results/hg7.json', 'w'), indent=1)

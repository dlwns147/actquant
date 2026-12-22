"""scorex190.py: attempt 2 falsifier (plan.md; written before any KL was read). KL per token (EX || arm) on 18 forced texts; exchange minus W5S, paired by text, bootstrap 10,000 rng 0. repo root"""
import json, numpy as np
D = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0190/out/x/x_%s.jsonl'; X = 'experiments/E-0190/results/'; E = json.load(open(X + 'exch190.json')); assert E['resid_histories'] == 24


def kl(p):
    R = {(r['meta']['text'], r['meta']['arm']): r for r in map(json.loads, open(D % p))}; T = sorted({k[0] for k in R}); assert len(T) == 18 and all(R[t, 'RSR']['gen'] == R[t, 'EX']['gen'] and len(R[t, 'RSR']['st']) >= 6143 for t in T)
    return T, np.array([[np.array(R[t, 'RSR']['st'], float)[a:b, 4].mean() for a, b in ((0, 6144), (0, 1024), (1024, 6144))] for t in T])


T, b = kl('W5S'); ix = np.random.default_rng(0).integers(0, 18, (10000, 18)); ci = lambda d: [round(float(v), 6) for v in (d.mean(), *np.percentile(d[ix].mean(1), (2.5, 97.5)))]; o = dict(base_kl=b.mean(0).round(5).tolist(), exchanges=[]); S = 0
for e in E['exchanges']:
    t, k = kl(e['name']); assert t == T; d = (k - b)[:, 0]; S = S + d; o['exchanges'].append(dict(name=e['name'], scaled=e['scaled_change'], absolute=e['abs_change'], d_kl=ci(d), late=ci((k - b)[:, 2]), scaled_right=bool(d.mean() * e['scaled_change'] > 0))); print(o['exchanges'][-1])
n = sum(x['scaled_right'] for x in o['exchanges']); s = ci(S); o.update(scaled_right=n, of=len(o['exchanges']), summed=s, verdict='PASS' if n >= 6 and s[1] > 0 else 'FAIL')
for p in ('DB7', 'HX1017'): t, k = kl(p); o[p] = dict(kl=k.mean(0).round(5).tolist(), minus_W5S=ci((k - b)[:, 0])); print(p, o[p])
print('W5S', o['base_kl'], 'right', n, 'summed', s, o['verdict']); json.dump(o, open(X + 'falsifier_x.json', 'w'), indent=1)

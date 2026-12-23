"""score191f.py: step 5 (plan.md). Free runs, 200 prompts x seeds; closed = </think> written by the cap 16,384; tokens; cue words per 1,000 thinking tokens. Prompt bootstrap 10,000, rng 0; seeds averaged within prompt. Arms GH GD GW HT DT (E-0191 out/f) and EE RSR DBR W5S (E-0190 out/d); argument = seeds used, e.g. 0 or 0,1"""
import json, os, sys, numpy as np
D = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; C = set(json.load(open(D + 'E-0191/specs/sets.json'))['C']); K = [int(k) for k in (sys.argv[1] if len(sys.argv) > 1 else '0,1').split(',')]; Z = {}; B = np.random.default_rng(0).integers(0, 200, (10000, 200)); o = {}
for a in ('EE', 'RSR', 'DBR', 'W5S', 'HG7', 'W5E', 'GH', 'GD', 'GW', 'GG', 'GE', 'Hw', 'Hd', 'Hb', 'HT', 'DT'):
    v = {}
    for k in K:
        f = D + (f'E-0190/out/d/{a}_{k}.jsonl' if a in ('EE', 'RSR', 'DBR', 'W5S', 'HG7', 'W5E') else f'E-0191/out/f/f{a}_{k}.jsonl')
        if not os.path.exists(f): continue
        R = [json.loads(l) for l in open(f)]; assert len(R) == 200, (a, k, len(R))
        for r in R:
            g = r['gen']; c = 248069 in g; n = g.index(248069) if c else len(g); v.setdefault(r['group'], []).append((100. * c, n, 1e3 * sum(t in C for t in g[:n]) / max(n, 1), 100. * (len(set(g[-512:])) < 40)))
    if v: assert len(v) == 200; Z[a] = np.array([np.mean(v[t], 0) for t in sorted(v)]); m = len(next(iter(v.values()))); o[a] = dict(seeds=m, closed=round(float(Z[a][:, 0].mean()), 1), tokens=round(float(Z[a][:, 1].mean())), cue_per_1000=round(float(Z[a][:, 2].mean()), 2), loop_end=round(float(Z[a][:, 3].mean()), 1)); print(a, o[a])
ci = lambda d: [round(float(x), 2) for x in (d.mean(), *np.percentile(d[B].mean(1), (2.5, 97.5)))]
def df(n, *t):
    if all(a in Z for _, a in t): d = sum(s * Z[a] for s, a in t); o[n] = {m: ci(d[:, i]) for i, m in enumerate(('closed', 'tokens', 'cue', 'loop_end'))}; print(n, o[n])
df('ADD GH - GD', (1, 'GH'), (-1, 'GD')); df('plan gap RSR - DBR', (1, 'RSR'), (-1, 'DBR')); df('TRIM (RSR - DBR) - (HT - DT)', (1, 'RSR'), (-1, 'DBR'), (-1, 'HT'), (1, 'DT'))
for a, b in (('GH', 'EE'), ('GD', 'EE'), ('GW', 'EE'), ('GH', 'GW'), ('GG', 'EE'), ('GE', 'EE'), ('GG', 'GE'), ('GH', 'Hw'), ('GH', 'Hd'), ('GH', 'Hb'), ('GH', 'GD'), ('HT', 'RSR'), ('DT', 'DBR'), ('HT', 'DT'), ('HT', 'EE')): df(f'{a} - {b}', (1, a), (-1, b))
json.dump(o, open(f"experiments/E-0191/results/step5_{''.join(map(str, K))}.json", 'w'), indent=1)

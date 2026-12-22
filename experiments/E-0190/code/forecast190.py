"""forecast of E-0189's accuracy order from KL to exact on 18 long texts (plan.md). Writes results/forecast.json"""
import json, numpy as np, itertools
D = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0190/out/f/'; A = ['n-G7', 'n-G7M3', 'n-F3', 'n-DPM4', 'n-DB7', 'q-G7M3']; W = dict(late=(1024, 6144), first256=(0, 256), first1024=(0, 1024)); X = {}
for f in [f'f_{s}' for s in ('HX', 'EX')] + ['g_' + a for a in A]:
    for r in map(json.loads, open(D + f + '.jsonl')):
        if r['meta']['arm'] in A + ['HX', 'RSR', 'FLIP', 'BDR']: X[r['meta']['arm'], r['meta']['text']] = np.array(r['st'])[:, 4]
T = sorted({k[1] for k in X}); assert len(T) == 18; al = A + ['HX', 'RSR', 'FLIP', 'BDR']; L = {w: {a: np.array([X[a, t][lo:hi].mean() for t in T]) for a in al} for w, (lo, hi) in W.items()}; ix = np.random.default_rng(0).integers(0, 18, (10000, 18))
o = {w: {a: round(float(v.mean()), 5) for a, v in L[w].items()} for w in W}; o['order_best_first'] = {w: sorted(A, key=lambda a: o[w][a]) for w in W}
o['late_pairs_not_separated'] = [f'{a} ~ {b}' for a, b in itertools.combinations(A, 2) if np.percentile((L['late'][a] - L['late'][b])[ix].mean(1), 2.5) < 0 < np.percentile((L['late'][a] - L['late'][b])[ix].mean(1), 97.5)]
json.dump(o, open('experiments/E-0190/results/forecast.json', 'w'), indent=1); [print(k, v) for k, v in o.items()]

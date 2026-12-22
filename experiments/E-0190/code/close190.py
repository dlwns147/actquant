"""partner p4 check: log p(</think>) at closing opportunities of the long forced texts: positions up to the first close where EX's own log p > TH. Arm - EX and arm - HX, text means, bootstrap over texts"""
import json, numpy as np
D = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0190/out/f/'; TE = 248069; R = {(r['meta']['text'], r['meta']['arm']): r for s in ('HX', 'EX') for r in map(json.loads, open(D + f'f_{s}.jsonl'))}; T = sorted({k[0] for k in R}); rng = np.random.default_rng(0)
for th in (-4, -6, -8):
    d = {a: [] for a in ('HX', 'RSR', 'FLIP', 'BDR')}; n = 0
    for t in T:
        X = {a: np.array(R[t, a]['st'])[:, 1] for a in ('EX', *d)}; g = R[t, 'EX']['gen'][1:]; m = min(map(len, X.values())); c = min(g.index(TE) + 1 if TE in g else m, m); p = np.where(X['EX'][:c] > th)[0]
        if len(p) == 0: continue
        n += len(p)
        for a in d: d[a].append((X[a][p] - X['EX'][p]).mean())
    Z = {a: np.array(v) for a, v in d.items()}; k = len(Z['HX']); ix = rng.integers(0, k, (10000, k)); ci = lambda v: '%.2f [%.2f, %.2f]' % (v.mean(), *np.percentile(v[ix].mean(1), (2.5, 97.5)))
    print(th, 'texts', k, 'positions', n, '| arm - EX', {a: ci(v) for a, v in Z.items()}, '| arm - HX', {a: ci(Z[a] - Z['HX']) for a in ('RSR', 'FLIP', 'BDR')})

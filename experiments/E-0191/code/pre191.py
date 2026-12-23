"""pre191.py: first look at h on IDENTICAL tokens, from saved forced replays (E-0190 x_*: 18 Zebra texts x 6,144 tokens, 13 prompts; arms EX = exact decode state, RSR = the plan). st columns: log p chosen, log p(</think>), log p(im_end), entropy, KL. Pooled h = expected closes per 1,000 tokens; bootstrap over texts. repo root"""
import json, numpy as np
D = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0190/out/x/x_%s.jsonl'; H = {}
for p in ('HX1017', 'DB7', 'W5S'):
    for r in map(json.loads, open(D % p)): H[p if r['meta']['arm'] == 'RSR' else 'exact(%s)' % p, r['meta']['text']] = np.array(r['st'], float)[:6143, :4]
T = sorted({k[1] for k in H}); N = list(dict.fromkeys(k[0] for k in H)); ix = np.random.default_rng(0).integers(0, len(T), (10000, len(T)))
M = {n: np.array([[1e3 * np.exp(H[n, t][:, 1]).mean(), H[n, t][:, 3].mean(), -H[n, t][:, 0].mean(), (np.exp(H[n, t][:, 1]) > .01).sum()] for t in T]) for n in N}
for n in N: print(f'{n:14s} expected closes per 1,000 {M[n][:, 0].mean():.4f} (median text {np.median(M[n][:, 0]):.4f}) | entropy {M[n][:, 1].mean():.4f} | surprise {M[n][:, 2].mean():.4f} | places p(</think>)>0.01 per text {M[n][:, 3].mean():.2f}')
for a, b in (('HX1017', 'DB7'), ('HX1017', 'exact(HX1017)'), ('DB7', 'exact(DB7)'), ('W5S', 'exact(W5S)')):
    d = M[a] - M[b]; print(f'{a} - {b}', [[round(float(v), 4) for v in (d[:, i].mean(), *np.percentile(d[:, i][ix].mean(1), (2.5, 97.5)))] for i in range(3)])
o = np.concatenate([np.stack([H[n, t][:, 1] for n in N], 1) for t in T]); m = o.max(1) > np.log(.01); L = lambda x: x - np.log1p(-np.exp(np.minimum(x, -1e-6))); print('decision places (any arm > 0.01):', m.sum(), '| mean log-odds of </think> there', {n: round(float(L(o[m][:, i]).mean()), 2) for i, n in enumerate(N)})

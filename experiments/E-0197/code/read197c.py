"""read197c.py (host), frozen before any output of HP: on the 210 puzzles, how much of PF - PE comes back when only the prompt's own attention is as in PF and everything stored is as in PE"""
import json, os, glob, numpy as np
W = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0197/out/'; rg = np.random.default_rng(0); V = {}; G = {}
for a in ('PF', 'PE', 'HP'):
    F = json.load(open(W + f'results/forced_{a}.json'))['forced'][a]; y = {}
    for e in ('', '_e35'):
        f = W + f'results/pu_{a}_zebra{e}.jsonl'
        if os.path.exists(f): y |= {u['id']: 100. * (u['value'] > 0 and u['n_gen'] <= 8192 and not u['hit_cap']) for u in map(json.loads, open(f))}
    I = sorted(y); assert len(I) == 210; V[a] = np.array([[y[k], F.get('zebra|' + k, y[k])] for k in I]); print(a, 'natural %.1f enforced %.1f forced %d' % (*V[a].mean(0), sum(k[:5] == 'zebra' for k in F)))
    G[a] = {r['group']: r['gen'][0] for f in glob.glob(W + f'{a}_0?.jsonl') for r in map(json.loads, open(f)) if r['meta']['task'] == 'zebra'}
print('first token (from the prompt alone): HP = PF', sum(G['HP'][k] == G['PF'][k] for k in I), 'HP = PE', sum(G['HP'][k] == G['PE'][k] for k in I), 'of 210')
ix = rg.integers(0, 210, (10000, 210)); q = lambda d: '%+.1f [%.1f, %.1f]' % (d.mean(), *np.percentile(d[ix].mean(1), (2.5, 97.5)))
for c, n in ((0, 'natural'), (1, 'enforced')):
    d, t = V['HP'][:, c] - V['PE'][:, c], V['PF'][:, c] - V['PE'][:, c]; s = d[ix].mean(1) / np.where(np.abs(t[ix].mean(1)) < 1e-9, np.nan, t[ix].mean(1)); lo, hi = np.percentile(d[ix].mean(1), (2.5, 97.5)); sh = d.mean() / t.mean()
    print(f'{n}: PF - PE {q(t)} | HP - PE {q(d)} | PF - HP {q(t - d)} | share {sh:.2f} [%.2f, %.2f]' % tuple(np.nanpercentile(s, (2.5, 97.5))), '|', 'READING THE PROMPT WELL IS ENOUGH' if lo > 0 and sh >= .7 else 'READING IT WELL IS NOT ENOUGH' if hi < t.mean() / 2 else 'BOTH OR OPEN')
print('END')

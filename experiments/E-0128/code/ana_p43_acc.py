"""E-0128 p43 accuracy (login node): seeds 6-9 on p12 dev 120 items, seed-mean per item, paired SE over items. usage: ana_p43_acc.py <acc12 dir (pu_*.jsonl, <tag>_pm.jsonl)> <out.md>
Arms (all 480-row jobs): G_wiki = P39DG6, G_math = P41GM6, G_wiki_s1 = P41WS6, G_mathall = P41MA6 (if present), G_mathhuman = P43MH6, G_wikigen = P43WG6."""
import json, sys, os, numpy as np
d, outf = sys.argv[1:3]
TAGS = dict(G_wiki='P39DG6', G_wiki_s1='P41WS6', G_math='P41GM6', G_mathall='P41MA6', G_mathhuman='P43MH6', G_wikigen='P43WG6')
def load(t):
    by, ng, cp = {}, {}, {}
    for l in open(f'{d}/pu_{t}.jsonl'): r = json.loads(l); by.setdefault(r['id'], []).append(r['value'])
    for l in open(f'{d}/{t}_pm.jsonl'): r = json.loads(l); ng.setdefault(r['id'], []).append(r['n_gen']); cp.setdefault(r['id'], []).append(float(r['hit_cap']))
    assert len(by) == 120 and all(len(v) == 4 for v in by.values()), (t, len(by))
    ids = sorted(by); f = lambda D: np.array([np.mean(D[i]) for i in ids])
    return f(by) * 100, f(ng), f(cp) * 100, ids
A = {k: load(t) for k, t in TAGS.items() if os.path.exists(f'{d}/pu_{t}.jsonl')}; assert len({tuple(v[3]) for v in A.values()}) == 1
se = lambda x: x.std(ddof=1) / len(x) ** .5
out = [f'tags: { {k: TAGS[k] for k in A} }', '', '| arm | acc % ± SE (120 items, seeds 6-9) | cap-hit % ± SE | mean n_gen ± SE |', '|---|---|---|---|']
for t in A: out.append(f'| {t} | {A[t][0].mean():.1f} ± {se(A[t][0]):.1f} | {A[t][2].mean():.1f} ± {se(A[t][2]):.1f} | {A[t][1].mean():.0f} ± {se(A[t][1]):.0f} |')
def row(name, x, c, n): return f'| {name} | {x.mean():+.1f} ± {se(x):.1f} | {x.mean() / se(x):+.1f} | {c.mean():+.1f} ± {se(c):.1f} | {n.mean():+.0f} ± {se(n):.0f} |'
out += ['', '| paired contrast | acc pt ± SE | z | cap-hit pt ± SE | n_gen ± SE |', '|---|---|---|---|---|']
def C(nm, a, b):
    if a in A and b in A: out.append(row(nm, A[a][0] - A[b][0], A[a][2] - A[b][2], A[a][1] - A[b][1]))
for nm, a, b in [('G_mathhuman − G_wiki (human math vs human wiki)', 'G_mathhuman', 'G_wiki'), ('G_mathhuman − G_math (human math vs model-generated math)', 'G_mathhuman', 'G_math'),
                 ('G_wikigen − G_wiki (generated wiki vs human wiki)', 'G_wikigen', 'G_wiki'), ('G_wikigen − G_math (generated wiki vs generated math)', 'G_wikigen', 'G_math'),
                 ('G_mathhuman − G_wikigen', 'G_mathhuman', 'G_wikigen'), ('G_math − G_wiki (P41 replication)', 'G_math', 'G_wiki'), ('G_wiki_s1 − G_wiki', 'G_wiki_s1', 'G_wiki'),
                 ('G_mathall − G_wiki', 'G_mathall', 'G_wiki'), ('G_mathhuman − G_wiki_s1', 'G_mathhuman', 'G_wiki_s1'), ('G_wikigen − G_wiki_s1', 'G_wikigen', 'G_wiki_s1')]: C(nm, a, b)
if all(k in A for k in ('G_mathhuman', 'G_math', 'G_wikigen', 'G_wiki')):
    x = (A['G_mathhuman'][0] - A['G_math'][0]) - (A['G_wiki'][0] - A['G_wikigen'][0])
    out.append(f'\nH-self index = (mathhuman − math) − (wiki − wikigen) = {x.mean():+.1f} ± {se(x):.1f}   (H-self predicts + ~4 each → about +8; H-domain predicts about 0)')
    if 'G_wiki_s1' in A:
        w = (A['G_wiki'][0] + A['G_wiki_s1'][0]) / 2; x = (A['G_mathhuman'][0] - A['G_math'][0]) - (w - A['G_wikigen'][0]); out.append(f'same with wiki = mean of the two wiki samples: {x.mean():+.1f} ± {se(x):.1f}')
open(outf, 'w').write('\n'.join(out)); print('\n'.join(out))

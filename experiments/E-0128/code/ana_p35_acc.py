"""E-0128 p35 step 4: 2x2 (score x corpus) accuracy on p12 dev 120 items, seed-mean per item (seeds 0-3 = tag + tag r), paired SE over items.
usage: ana_p35_acc.py <acc12 dir> <out.md> [anchors-only flag: --noG_wiki]. Tags: G_math J_wiki J_math (P35GM P35JW P35JM), G_wiki = DG82 (same plan unless groups differ; then P35GW), anchors DG82 DW82."""
import json, sys, os, numpy as np
d, outf = sys.argv[1:3]
TAGS = dict(G_wiki='DG82', G_math='P35GM', J_wiki='P35JW', J_math='P35JM', DG82='DG82', DW82='DW82')
if os.path.exists(f'{d}/pu_P35GW.jsonl'): TAGS['G_wiki'] = 'P35GW'
def load(t):
    by = {}; ng = {}; cp = {}
    for s in ('', 'r'):
        for l in open(f'{d}/pu_{t}{s}.jsonl'): r = json.loads(l); by.setdefault(r['id'], []).append(r['value'])
        for l in open(f'{d}/{t}{s}_pm.jsonl'): r = json.loads(l); ng.setdefault(r['id'], []).append(r['n_gen']); cp.setdefault(r['id'], []).append(float(r['hit_cap']))
    assert len(by) == 120 and all(len(v) == 4 for v in by.values()), (t, len(by), sorted({len(v) for v in by.values()}))
    ids = sorted(by); f = lambda D: np.array([np.mean(D[i]) for i in ids])
    return f(by) * 100, f(ng), f(cp) * 100, ids
A = {k: load(t) for k, t in TAGS.items() if os.path.exists(f'{d}/pu_{t}r.jsonl')}; assert len({tuple(v[3]) for v in A.values()}) == 1
se = lambda x: x.std(ddof=1) / len(x) ** .5
out = [f'tags: {TAGS}', '', '| arm | acc % ± SE (120 items, seeds 0-3) | cap-hit % ± SE | mean n_gen ± SE |', '|---|---|---|---|']
for t in A: out.append(f'| {t} | {A[t][0].mean():.1f} ± {se(A[t][0]):.1f} | {A[t][2].mean():.1f} ± {se(A[t][2]):.1f} | {A[t][1].mean():.0f} ± {se(A[t][1]):.0f} |')
def row(name, x, c, n): return f'| {name} | {x.mean():+.1f} ± {se(x):.1f} | {x.mean() / se(x):+.1f} | {c.mean():+.1f} ± {se(c):.1f} | {n.mean():+.0f} ± {se(n):.0f} |'
out += ['', '| paired contrast | acc pt ± SE | z | cap-hit pt ± SE | n_gen ± SE |', '|---|---|---|---|---|']
C = [('score | wiki  = G_wiki − J_wiki', 'G_wiki', 'J_wiki'), ('score | math  = G_math − J_math', 'G_math', 'J_math'), ('corpus | Eq8 = G_math − G_wiki', 'G_math', 'G_wiki'), ('corpus | JSD = J_math − J_wiki', 'J_math', 'J_wiki'),
     ('anchor DG82 − DW82', 'DG82', 'DW82'), ('J_math − DW82 (same recipe, W16-trace vs W4-trace corpus)', 'J_math', 'DW82')]
for nm, a, b in C:
    if a in A and b in A: out.append(row(nm, A[a][0] - A[b][0], A[a][2] - A[b][2], A[a][1] - A[b][1]))
if all(k in A for k in ('G_wiki', 'J_wiki', 'G_math', 'J_math')):
    x = (A['G_math'][0] - A['J_math'][0]) - (A['G_wiki'][0] - A['J_wiki'][0]); c = (A['G_math'][2] - A['J_math'][2]) - (A['G_wiki'][2] - A['J_wiki'][2]); n = (A['G_math'][1] - A['J_math'][1]) - (A['G_wiki'][1] - A['J_wiki'][1])
    out.append(row('interaction = (G−J | math) − (G−J | wiki)', x, c, n))
open(outf, 'w').write('\n'.join(out)); print('\n'.join(out))

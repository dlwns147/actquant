"""E-0128 p40 (c): corpus follow-up accuracy, p12 dev 120 items, seed-mean per item (seeds 0-3 = tag + tag r), paired SE over items.
usage: ana_p40_acc.py <acc12 dir> <out.md>. Arms: G_wiki = DG82 (WikiText seed 0), G_wiki_s1 = P40WS (WikiText seed 1), G_mathall = P40MA (MATH incl. capped), G_math = P35GM (p35, MATH non-capped), DW82."""
import json, sys, numpy as np
d, outf = sys.argv[1:3]
TAGS = dict(G_wiki='DG82', G_wiki_s1='P40WS', G_mathall='P40MA', G_math='P35GM', DW82='DW82')
def load(t):
    by = {}; ng = {}; cp = {}
    for s in ('', 'r'):
        for l in open(f'{d}/pu_{t}{s}.jsonl'): r = json.loads(l); by.setdefault(r['id'], []).append(r['value'])
        for l in open(f'{d}/{t}{s}_pm.jsonl'): r = json.loads(l); ng.setdefault(r['id'], []).append(r['n_gen']); cp.setdefault(r['id'], []).append(float(r['hit_cap']))
    assert len(by) == 120 and all(len(v) == 4 for v in by.values()), (t, len(by))
    ids = sorted(by); f = lambda D: np.array([np.mean(D[i]) for i in ids])
    return f(by) * 100, f(ng), f(cp) * 100, ids
A = {k: load(t) for k, t in TAGS.items()}; assert len({tuple(v[3]) for v in A.values()}) == 1
se = lambda x: x.std(ddof=1) / len(x) ** .5
out = [f'tags: {TAGS}', '', '| arm | acc % ± SE (120 items, seeds 0-3) | cap-hit % ± SE | mean n_gen ± SE |', '|---|---|---|---|']
for t in A: out.append(f'| {t} | {A[t][0].mean():.1f} ± {se(A[t][0]):.1f} | {A[t][2].mean():.1f} ± {se(A[t][2]):.1f} | {A[t][1].mean():.0f} ± {se(A[t][1]):.0f} |')
def row(name, x, c, n): return f'| {name} | {x.mean():+.1f} ± {se(x):.1f} | {x.mean() / se(x):+.1f} | {c.mean():+.1f} ± {se(c):.1f} | {n.mean():+.0f} ± {se(n):.0f} |'
out += ['', '| paired contrast | acc pt ± SE | z | cap-hit pt ± SE | n_gen ± SE |', '|---|---|---|---|---|']
for nm, a, b in [('wiki sample 1 − wiki sample 0 = G_wiki_s1 − G_wiki', 'G_wiki_s1', 'G_wiki'), ('MATH incl. capped − wiki 0 = G_mathall − G_wiki', 'G_mathall', 'G_wiki'),
                 ('MATH incl. capped − MATH non-capped = G_mathall − G_math', 'G_mathall', 'G_math'), ('MATH non-capped − wiki 0 (p35) = G_math − G_wiki', 'G_math', 'G_wiki'),
                 ('MATH incl. capped − wiki 1 = G_mathall − G_wiki_s1', 'G_mathall', 'G_wiki_s1'), ('G_wiki_s1 − DW82', 'G_wiki_s1', 'DW82'), ('G_mathall − DW82', 'G_mathall', 'DW82')]:
    out.append(row(nm, A[a][0] - A[b][0], A[a][2] - A[b][2], A[a][1] - A[b][1]))
open(outf, 'w').write('\n'.join(out)); print('\n'.join(out))

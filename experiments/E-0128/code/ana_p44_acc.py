"""E-0128 p44 accuracy: seeds 6-9 on p12 dev 120 items, seed-mean per item, paired SE over items. usage: ana_p44_acc.py <acc12 dir> <out.md>
Arms (480-row jobs): AQ82 = P44AQ6; refs DG82 = P39DG6, J_wiki = P41JW6, DW82 = P39DW6."""
import json, sys, os, numpy as np
d, outf = sys.argv[1:3]
TAGS = dict(AQ82='P44AQ6', DG82='P39DG6', J_wiki='P41JW6', DW82='P39DW6')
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
out += ['', '| paired contrast | acc pt ± SE | z | cap-hit pt ± SE | n_gen ± SE |', '|---|---|---|---|---|']
for nm, a, b in [('AQ82 − DG82 (P39DG6)', 'AQ82', 'DG82'), ('AQ82 − J_wiki (P41JW6)', 'AQ82', 'J_wiki'), ('AQ82 − DW82 (P39DW6)', 'AQ82', 'DW82'), ('DG82 − DW82 (reference)', 'DG82', 'DW82'), ('J_wiki − DG82 (reference)', 'J_wiki', 'DG82')]:
    if a in A and b in A:
        x = A[a][0] - A[b][0]; c = A[a][2] - A[b][2]; n = A[a][1] - A[b][1]
        out.append(f'| {nm} | {x.mean():+.1f} ± {se(x):.1f} | {x.mean() / se(x):+.1f} | {c.mean():+.1f} ± {se(c):.1f} | {n.mean():+.0f} ± {se(n):.0f} |')
open(outf, 'w').write('\n'.join(out)); print('\n'.join(out))

"""mk198n.py: step 1d: natural runs with KV 4 bit throughout (over the cap, a ceiling, no plan) on the 245 of E-0197's 410 items that the uncompressed original has answered by 16,384 tokens in both runs; sampling seeds of AL (N4a) and QL (N4b)"""
import json, glob, numpy as np, mk198 as K
L = []
for i in (1, 2): L.append({r['group']: len(r['gen']) if r['stopped'] and K.TE in r['gen'] else 10 ** 6 for r in map(json.loads, open(K.A + f'E-0194/b/ref130_{i}.jsonl'))})
b = {g: max(L[0][g], L[1][g]) for g in L[0]}; X = [x for f in sorted(glob.glob(K.A + 'E-0197/specs/QL_0?.json')) for x in json.load(open(f))['rows'] if b[x['group']] <= 16384]; print(len(X), sum(b[x['group']] <= 8192 for x in X), 'by 8,192'); assert len(X) == 245
for s, d in (('a', 1000003), ('b', 0)):
    R = [dict(x, rid=x['group'] + '_N4' + s, seed=x['seed'] - d, meta=dict({k: v for k, v in x['meta'].items() if k not in ('j', 'M', 'last', 'blk', 'L')}, arm='N4' + s)) for x in X]; assert all(not x['hist'] and x['n_end'] == 8192 for x in R)
    for k in range(4): json.dump(dict(plan='HX1017', cmp='HX1017_u2', rows=R[k::4]), open(K.S + f'N4{s}_{k}.json', 'w')); print(f'N4{s}_{k}', len(R[k::4]))

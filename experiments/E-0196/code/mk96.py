"""E-0196 specs. usage mk96.py ITEMS QTOPICS_SF_SPEC OUT   -> smoke, m1_00..23 (seed 1), m2_00..23 (seed 2); all arms of a question in one set; 36 sets a seed"""
import json, sys
assert 4194304 + 50 * 8704 * 128 + 209 * 4675 * 128 <= 185000000 < 4194304 + 51 * 8704 * 128 + 208 * 4675 * 128
I, S, D = sys.argv[1:4]; I = json.load(open(I)); d = json.load(open(S)); plan = d['plan']; base = d['rows'][0]; C = 32768; BUD = 185000000; K4 = [[0, 16, 16], [128, 4, 4]]; PM = [[2, 2], [3, 3], [3, 3], [3, 3], [2, 2], [2, 2], [2, 2], [2, 2]]
assert [w[1][1:] for w in base['meta']['kvl']] == PM and len(I) == 512
def row(x, a, s, i, n=C, bud=BUD):
    L = len(x['prompt_ids']); m = dict(item=x['unit'], task='math5', unit=x['unit'], gold=x['gold'], seed_no=s, arm=a, L=L, P=0, kv=K4)
    if a == 'S': m.update(codec='signed', kv=[[0, 16, 16], [128, 2, 2]], kvl=[[[0, 16, 16], [128, *w]] for w in PM])
    if a == 'F': m.update(codec='signed', kv=[[0, 16, 16], [128, 4, 4], [128 * 51, 2, 2]])      # static, spare bytes on the prefix: 50 blocks of 4 bit, 209 of 2 bit = 184.96 MB
    if a == 'D': m.update(codec='signed', bud=bud, order='old', rr='signed', fin=PM)
    return dict(base, rid=f"{a}_{x['unit']}_s{s}", group=x['unit'], prompt_ids=x['prompt_ids'], hist=[], t_b=1, after='free', seed=19600000 + 10000 * s + i, n_end=n, meta=m)
w = lambda n, R: json.dump(dict(plan=plan, rows=R), open(f'{D}/{n}.json', 'w'))
for s in (1, 2):
    for j in range(36): w(f'm{s}_{j:02d}', [row(x, a, s, i) for i, x in list(enumerate(I))[j::36] for a in 'DSF'])
w('smoke', [row(x, a, 9, i, 1400, 4194304 + (BUD - 4194304) * 21 // 518) for i, x in enumerate(I[:4]) for a in 'DRSF']); print('sets 2 x 36, rows', len(I) * 6, 'base keys', sorted(base)); print('MK DONE')

"""stage 2 specs: E-0187 ex_00..07 (exact-state arm: same items, seeds, chunks) with the action replaced; also 2 + 1 row smoke. usage (repo root): python3 .../mkspecs190s2.py"""
import json
A = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; n = 0
for arm, act in (('RSR', 'rsr'), ('BDR', 'bdr')):
    f = lambda r, H=16384: dict(r, rid=f"{r['group']}_{arm}", actions=[], sched=[[1, [act]]], n_end=H, klref=None, meta=dict(r['meta'], arm=arm))
    for b in range(8):
        s = json.load(open(A + f'E-0187/specs/ex_{b:02d}.json')); assert s['plan'] == 'HX1017' and all(r['t_b'] == 1 and r['sched'] == [] and r['n_end'] == 16384 and r['after'] == 'free' for r in s['rows']); n += len(s['rows'])
        json.dump(dict(plan='HX1017', rows=[f(r) for r in s['rows']]), open(A + f'E-0190/specs/s2{arm}_{b:02d}.json', 'w'))
        if b in (0, 7): k = s['rows'][:2] if b == 0 else k + s['rows'][:1]
    json.dump(dict(plan='HX1017', rows=[f(r, 96) for r in k]), open(A + f'E-0190/specs/s2{arm}_smoke.json', 'w'))
assert n == 2 * 634; print('ok', n)

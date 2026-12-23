"""mkn191.py: step 6 specs. nr_{PLAN}: the 80 own free maths texts of step 3 (own_*), rows P (rsr) + EX (stopq). nrsmoke: 3 texts of W5S, first 600 tokens, one 300"""
import json
D = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'; R = [r for i in range(3) for r in json.load(open(D + f'own_{i}.json'))['rows']]
for s, p in dict(RSR='HX1017', DBR='DB7', W5S='W5S', HG7='HG7').items():
    L = sorted((r for r in R if r['meta']['src'] == s), key=lambda r: r['group']); assert len(L) == 80; o = [dict(r, rid=f"{r['group']}_{a}", sched=[[1, [c]]], meta=dict(r['meta'], arm=a)) for r in L for a, c in (('P', 'rsr'), ('EX', 'stopq'))]; json.dump(dict(plan=p, rows=o), open(D + f'nr_{p}.json', 'w')); print(p, len(o), sum(r['n_end'] >= 16384 for r in L))
    if p == 'W5S': json.dump(dict(plan=p, rows=[dict(r, n_end=n, hist=r['hist'][:n]) for r, n in zip(o[:6], (600, 600, 300, 300, 600, 600))]), open(D + 'nrsmoke.json', 'w'))

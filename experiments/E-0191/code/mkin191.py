"""mkin191.py: step 4b specs. The 16 texts of step 2 NOT used in step 4a; arms EX, P, G, B, M, A (brin191.py). in_{HX1017,DB7} 96 rows x 4,096; insmoke 1 text of 160 tokens (coefficients from the same plan, smoke flag)"""
import json
D = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
for p in ('HX1017', 'DB7'):
    used = {r['meta']['text'] for r in json.load(open(D + f'g_{p}.json'))['rows']}; o = []
    for i in (0, 1):
        for x in json.load(open(D + f'rep_{p}_{i}.json'))['rows']:
            if x['meta']['arm'] == 'EX' and x['meta']['text'] not in used: o += [dict(x, rid=f"{x['group']}_{a}", sched=[[1, ['rsr' if a == 'P' else 'stopq']]], klref=None if a == 'EX' else f"{x['group']}_EX", meta=dict(x['meta'], arm=a)) for a in ('EX', 'P', 'G', 'B', 'M', 'A')]
    assert len(o) == 96, len(o); json.dump(dict(plan=p, rows=o), open(D + f'in_{p}.json', 'w')); print(p, len(o))
    if p == 'DB7': json.dump(dict(plan=p, smoke=1, rows=[dict(x, n_end=160, hist=x['hist'][:160]) for x in o[:6]]), open(D + 'insmoke.json', 'w'))

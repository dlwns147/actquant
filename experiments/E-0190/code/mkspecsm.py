"""mkspecsm.py: replicate seeds on the 88 MATH items (plan.md, stage 4 replicate). specs/m{ARM}_{k}.json = the frozen MATH chunk of ARM with seed + k * 1,000,000, k = 1, 2; nothing else changes. host"""
import json
A = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; F = dict(EE='E-0187/specs/ex_07', RSR='E-0190/specs/s2RSR_07', DBR='E-0190/specs/s3DBR_07', F3='E-0190/specs/jF3_07')
for a, f in F.items():
    for k in (1, 2):
        s = json.load(open(A + f + '.json')); assert len(s['rows']) == 88 and {x['meta']['task'] for x in s['rows']} == {'math'} and s['plan'] == ('HX1017' if a in ('EE', 'RSR') else 'DB7')
        for x in s['rows']: x['seed'] += k * 10 ** 6; x['rid'] += f'_k{k}'; x['meta']['rep'] = k; assert x['n_end'] == 16384 and x['meta']['arm'] == a
        json.dump(s, open(A + f'E-0190/specs/m{a}_{k}.json', 'w'))
print('ok')

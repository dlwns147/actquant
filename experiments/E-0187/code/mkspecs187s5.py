"""mkspecs187s5.py: step-5 specs = the exact-arm specs with no action (plain HX kernel under plans/{A8,P2,PW}.pt), same prompts / seeds / caps."""
import json
D = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0187/specs'
for pl in ('A8', 'P2', 'PW'):
    for t in [f'ex_0{i}' for i in range(8)] + ['ex_smoke']:
        R = [dict(r, actions=[], rid=r['group'] + '_' + pl, meta=dict(r['meta'], arm=pl)) for r in json.load(open(f'{D}/{t}.json'))['rows']]
        json.dump(dict(plan=pl, rows=R), open(f'{D}/{pl}_{t[3:]}.json', 'w'))
print('ok')

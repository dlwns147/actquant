"""mkspecs189.py: E-0189 specs = the E-0187 exact-arm specs with no action, same prompts / seeds / caps; one set per plan."""
import json
A = '/SSD/actquant_rloop/'
for pl in ('G7', 'G7M3', 'DPM4', 'DB7', 'F3'):
    for t in [f'0{i}' for i in range(8)] + ['smoke']:
        R = [dict(r, actions=[], rid=r['group'] + '_' + pl, meta=dict(r['meta'], arm=pl)) for r in json.load(open(f'{A}E-0187/specs/ex_{t}.json'))['rows']]
        json.dump(dict(plan=pl, rows=R), open(f'{A}E-0189/specs/{pl}_{t}.json', 'w'))
print('specs ok')

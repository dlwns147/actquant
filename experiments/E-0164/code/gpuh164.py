"""E-0164 step 5: GPU-h of the three arms at the sizes that detect 4 points with 80 % power; item pools from sets162.json minus the 1,020 MATH items of the 7 MB contest."""
import json, math
P = json.load(open('/SSD/actquant_rloop/E-0164/results/power164.json')); S = json.load(open('/SSD/actquant_rloop/E-0164/sets162.json'))
CE = dict(math=0.00133, zebra=0.00196)           # E-0162: GPU-h per item-seed-plan (E-0156 engine), the contest's own constants
CP = dict(srv=(733 + 658 + 683) / 3600 / (3 * 240))  # this experiment, packed engine B = 240: GPU-h per item-seed-plan on the 240-item smoke (120 MATH + 120 ZebraLogic mixed)
pool = dict(math_A=len(S['math_A']) - 1020, math_B=len(S['math_A']) - 1020 + len(S['math_B_extra_scored_only']), math_Bplus=len(S['math_A']) - 1020 + len(S['math_B_extra_scored_only']) + len(S['math_Bplus_extra_E0132_p26_cells']),
            zebra_A=len(S['zebra_A']), zebra_B=len(S['zebra_A']) + len(S['zebra_B_extra_scored_only']))
zid = {x['id'] for x in json.load(open('/SSD/actquant_rloop/E-0156/items/zebra120.json'))}
za = {x['id'] for x in S['zebra_A']}; zb = za | {x['id'] for x in S['zebra_B_extra_scored_only']}
pool['zebra_A_minus_E0156_120'] = len(za - zid); pool['zebra_B_minus_E0156_120'] = len(zb - zid); pool['E0156_zebra120_in_A'] = len(zid & za); pool['E0156_zebra120_in_B'] = len(zid & zb)
print('fresh pools:', pool)
lines = ['| contest | comparison (observed diff) | alpha | seeds s | items n for +4 pt, 80 % | GPU-h, 3 arms (E-0162 constant) | GPU-h, 3 arms (packed smoke rate) |', '|---|---|---|---|---|---|---|']
for k, v in P.items():
    c = k.split('_')[0]
    for a in ('a05', 'a025'):
        for s in (1, 2, 4, 8):
            n = v[f'items_{a}_s{s}']
            lines.append(f"| {c} | {k.split('_')[1]} ({v['mean_diff']*100:+.1f}) | {'0.05' if a == 'a05' else '0.025'} | {s} | {n} | {3*n*s*CE[c]:.1f} | {3*n*s*CP['srv']:.1f} |")
open('/SSD/actquant_rloop/E-0164/results/gpuh164.md', 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines)); print('packed GPU-h per item-seed-plan', CP)

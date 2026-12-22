"""mkspecsm2.py: F2 and RH2 for the MATH replicate (plan.md amendment (a)); as mkspecsm.py. host"""
import json
A = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0190/specs/'
for a, p in dict(F2='DB7', RH2='HX1017').items():
    for k in (1, 2):
        s = json.load(open(A + f'j{a}_07.json')); e = {x['meta']['idx']: x['seed'] for x in json.load(open(A + f'mEE_{k}.json'))['rows']}; assert len(s['rows']) == 88 and s['plan'] == p
        for x in s['rows']: x['seed'] += k * 10 ** 6; x['rid'] += f'_k{k}'; x['meta']['rep'] = k; assert x['seed'] == e[x['meta']['idx']] and x['meta']['arm'] == a and x['n_end'] == 16384
        json.dump(s, open(A + f'm{a}_{k}.json', 'w'))
print('ok')

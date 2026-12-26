"""step 3 specs from the P159 rows: usage mk3.py SPECS"""
import json, sys, copy
D = sys.argv[1]
for n, T in (('w17', 17920), ('w8', 8960)):
    for j in range(6):
        d = json.load(open(f'{D}/p159_{j}.json')); R = []
        for r in d['rows']:
            m = {k: v for k, v in r['meta'].items() if k != 'pmk'}; L = m['L']; assert L < T and L == len(r['prompt_ids'])
            m.update(arm=n.replace('w', 'A'), P=T - L, kv=[[0, 16, 16], [128, 4, 4], [T, 2, 2]], kv2=[[0, 16, 16], [128, 2, 2]], codec='kvarn'); R.append(dict(r, rid=r['rid'].replace('P159', m['arm']), meta=m))
        json.dump(dict(plan=d['plan'], rows=R), open(f'{D}/{n}_{j}.json', 'w'))
print('MK3 DONE')

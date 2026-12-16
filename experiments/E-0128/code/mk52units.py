"""E-0128 p52 step 6: 96 width-3 state-group unit plans (p9 urun format) from the existing width-4 ones (4 -> 3). cwd /SSD/actquant_rloop/E-0128 (aqrl_main, torch).
writes p52/urun/{kv_,plan_}U_st_<j>_<g>_3.{json,pt}, p52/urun/runs.json (+U_base from p9/urun), p52/shards/c{0,1}.txt (48 tags each, U_base not included), p52/units3.json"""
import json, os, shutil, torch
src = 'p9/urun'; out = 'p52/urun'; os.makedirs(out, exist_ok=True); os.makedirs('p52/shards', exist_ok=True)
R9 = json.load(open(f'{src}/runs.json')); R = {}; tags = []
for j in range(24):
    for g in range(4):
        t4 = f'U_st_{j}_{g}_4'; t3 = f'U_st_{j}_{g}_3'
        P = torch.load(f'{src}/plan_{t4}.pt', weights_only=False); n3 = 0
        for nm, (b, w) in P['plan'].items():
            m = b == 4; n3 += int(m.sum()); b[m] = 3
        assert n3 == 8, n3
        P['candidates'] = sorted(set(P['candidates']) | {3}); torch.save(P, f'{out}/plan_{t3}.pt')
        kv = json.load(open(f'{src}/kv_{t4}.json')); kv['note'] = f'E-0128 p52 {t3}'; json.dump(kv, open(f'{out}/kv_{t3}.json', 'w'))
        r = dict(R9[t4]); r.update(kvplan=f'kv_{t3}.json', s32=f'plan_{t3}.pt', idx=t3, state=r['state'].replace('4', '3') if False else 'P52' + t3.replace('_', '')); R[t3] = r; tags.append(t3)
R['U_base'] = R9['U_base']
for f in (f'kv_U_base.json', 'plan_U_base.pt'):
    if os.path.exists(f'{src}/{f}'): shutil.copy(f'{src}/{f}', f'{out}/{f}')
json.dump(R, open(f'{out}/runs.json', 'w'), indent=1)
open('p52/shards/c0.txt', 'w').write('\n'.join(tags[0::2]) + '\n'); open('p52/shards/c1.txt', 'w').write('\n'.join(tags[1::2]) + '\n'); print(len(tags), 'plans'); print(R[tags[0]])

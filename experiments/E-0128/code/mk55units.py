"""E-0128 p55: 768 head width-3 unit plans (p51/urun format) from the width-4 ones (4 -> 3). cwd /SSD/actquant_rloop/E-0128 (aqrl_main, torch).
writes p55/urun/{kv_,plan_}H_st_<j>_<h>_3.{json,pt}, p55/urun/runs.json (+U_base from p9/urun), p55/shards/h<NN>.txt (64 tags each, 12 shards)"""
import json, os, torch
src = 'p51/urun'; out = 'p55/urun'; os.makedirs(out, exist_ok=True); os.makedirs('p55/shards', exist_ok=True)
R51 = json.load(open(f'{src}/runs.json')); R = {}; tags = []
for j in range(24):
    for h in range(32):
        t4 = f'H_st_{j}_{h}_4'; t3 = f'H_st_{j}_{h}_3'
        P = torch.load(f'{src}/plan_{t4}.pt', weights_only=False); n3 = 0
        for nm, (b, w) in P['plan'].items():
            m = b == 4; n3 += int(m.sum()); b[m] = 3
        assert n3 == 1, (t4, n3)
        P['candidates'] = sorted(set(P['candidates']) | {3}); torch.save(P, f'{out}/plan_{t3}.pt')
        kv = json.load(open(f'{src}/kv_{t4}.json')); kv['id'] = t3; kv['note'] = f'E-0128 p55 {t3}'; json.dump(kv, open(f'{out}/kv_{t3}.json', 'w'))
        r = dict(R51[t4]); r.update(kvplan=f'kv_{t3}.json', s32=f'plan_{t3}.pt', idx=t3, state='P55Hst%d_%d' % (j, h)); R[t3] = r; tags.append(t3)
json.dump(R, open(f'{out}/runs.json', 'w'), indent=1)
for i in range(12): open('p55/shards/h%02d.txt' % i, 'w').write('\n'.join(tags[64 * i:64 * i + 64]) + '\n')
print(len(tags), 'plans')

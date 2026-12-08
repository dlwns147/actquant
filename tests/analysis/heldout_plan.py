# 11-23 REGISTERED (PROJECT.md 'OPTIMIZER'S CURSE'): per-document J of the 16K finals of every arm (S0, s0le, knapsack-FP16, knapJ,
# grid) on 16 HELD-OUT gov_report documents (same protocol, disjoint doc_ids drawn with rng seed 1 from the 128-document pool minus
# the 16 search documents). Writes ../twin/heldout_plan_<m>.json -> save/awq_table/2611231930_heldout/<m>.
import os, json, csv, numpy as np
m = os.environ.get('M', 'Qwen3-8B'); Q = m.startswith('Qwen'); T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
q = json.load(open(f'../twin/jr4k_plan_{m}.json')); used = set(q['protocol']['doc_ids'])
pool = [i for i in range(q['protocol']['n_sample']) if i not in used]
q['protocol']['doc_ids'] = sorted(int(x) for x in np.random.default_rng(1).choice(pool, 16, replace=False))
KN = f'save/awq_table/2611101700_{m}_{T}_finals' if Q else f'save/awq_table/2610150100_{m}_{T}_mckpfp16keep'
arms = {'S0': f'save/awq_table/2611030000_{m}_{T}_p2sel_moo4_keep', 's0le': f'save/awq_table/2611231600_{m}_{T}_s0le',
        'knapJ': f'save/awq_table/2611230400_{m}_{T}_knapJ', 'grid': f'save/awq_table/2611230600_{m}_{T}_grid'}
B = [r['budget'] for r in csv.DictReader(open(arms['S0'] + '/archs.csv'))][:10]; cf = []
for a, d in arms.items():
    for r in csv.DictReader(open(d + '/archs.csv')):
        i = int(r['idx'])
        if i < 10: cf.append(dict(id=f'{a}:{B[i]}', arch=json.loads(r['arch_json'])))
for r in csv.DictReader(open(KN + '/archs.csv')):
    i = int(r['idx'])
    if (Q and i % 2 == 1 and i // 2 < 10) or (not Q and i < 10): cf.append(dict(id=f'knap:{B[i // 2 if Q else i]}', arch=json.loads(r['arch_json'])))
q['configs'] = cf; q['out'] = f'save/awq_table/2611231930_heldout/{m}'
json.dump(q, open(f'../twin/heldout_plan_{m}.json', 'w')); print(m, 'held-out docs', q['protocol']['doc_ids'], len(cf), 'configs')

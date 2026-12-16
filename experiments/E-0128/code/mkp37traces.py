"""E-0128 p37 B2 setup (gs15, cwd E-0128): trace files from the p27 generations (E-0132/acc12 pm files, fresh120_p12, seeds 0-3) for DG82 / DW82, 40-item subset (every 3rd id), rows n_gen >= 512.
-> p37/gen/traces_P37_<plan>_k<k>.json (one file per plan x seed, for strided128_p8 --dump-teacher)."""
import json, os
X = '/SSD/actquant_rloop/E-0132'; R = '/SSD/actquant_rloop/E-0128'; os.makedirs(f'{R}/p37/gen', exist_ok=True)
ids = sorted({json.loads(l)['id'] for l in open(f'{X}/acc12/DG82_pm.jsonl')}); sub = set(ids[::3]); assert len(sub) == 40, len(sub)
for plan in ('DG82', 'DW82'):
    rows = [json.loads(l) for f in (f'{plan}_pm', f'{plan}r_pm') for l in open(f'{X}/acc12/{f}.jsonl')]
    for k in range(4):
        tr = [dict(file='fresh120_p12.json', id=r['id'], idx=r['idx'], seed=r['seed'], n_in=r['n_in'], n_gen=r['n_gen'], finish=r['finish'], hit_cap=r['hit_cap'], gen_ids=r['gen_ids'], bin='', a0_len=r['n_gen']) for r in rows if r['k'] == k and r['id'] in sub and r['n_gen'] >= 512]
        tr.sort(key=lambda t: t['id']); json.dump(tr, open(f'{R}/p37/gen/traces_P37_{plan}_k{k}.json', 'w')); print(plan, k, len(tr), 'traces', sum(t['n_gen'] for t in tr), 'tokens')

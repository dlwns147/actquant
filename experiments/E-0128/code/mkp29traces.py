"""E-0128 p29 step 5 setup: traces files from acc29 rows (one file per plan x seed, rows with n_gen >= 512). usage (gs15, cwd E-0128): python3 code/mkp29traces.py"""
import json, os
X = '/SSD/actquant_rloop/E-0132'; R = '/SSD/actquant_rloop/E-0128'; os.makedirs(f'{R}/p29/gen', exist_ok=True)
for tag in ('G29_DG82', 'G29_DW82'):
    rows = [json.loads(l) for l in open(f'{X}/acc29/{tag}_pm.jsonl')]
    for k in (0, 1):
        tr = [dict(file='p26_math30.json', id=r['id'], idx=r['idx'], seed=r['seed'], n_in=r['n_in'], n_gen=r['n_gen'], finish=r['finish'], hit_cap=r['hit_cap'], gen_ids=r['gen_ids'], bin='', a0_len=r['n_gen']) for r in rows if r['k'] == k and r['n_gen'] >= 512]
        tr.sort(key=lambda t: t['id']); json.dump(tr, open(f'{R}/p29/gen/traces_{tag}_k{k}.json', 'w')); print(tag, k, len(rows), 'rows', len(tr), 'traces', sum(t['n_gen'] for t in tr), 'tokens')

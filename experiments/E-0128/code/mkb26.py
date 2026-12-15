"""p26 Part B setup (run in aqrl_main). usage: python3 mkb26.py setup  -> items e137_math30.json (30 of e137_math240, 8/8/7/7 per a0 bin, rng 26), p26/addrB (4 plans + runs.json)
python3 mkb26.py traces <tag> -> p26/gen/traces_<tag>.json from acc26/<tag>_pm.jsonl (n_gen >= 512)"""
import sys, json, random, os, shutil
R = '/SSD/actquant_rloop/E-0128'; X = '/SSD/actquant_rloop/E-0132'
if sys.argv[1] == 'setup':
    it = json.load(open(f'{X}/items/e137_math240.json')); rng = random.Random(26); out = []
    for b, k in zip(['2-4K', '4-8K', '8-12K', '12-16K'], [8, 8, 7, 7]): out += rng.sample([x for x in it if x['bin'] == b], k)
    json.dump(out, open(f'{X}/items/e137_math30.json', 'w')); print(len(out))
    D = f'{R}/p26/addrB'; os.makedirs(D, exist_ok=True)
    src = {'J72': ('p12/plans', 'JOINT72', 9161568), 'JW72': ('p24/plans_w16b', 'JOINT72', 9158752), 'D82': ('p12/plans', 'K3D82', 9084000), 'DW82': ('p24/plans_w16', 'K3D82', 9078880)}
    runs = {}
    for k, (d, t, sb) in src.items():
        shutil.copy(f'{R}/{d}/kv_{t}.json', f'{D}/kv_{k}.json'); shutil.copy(f'{R}/{d}/plan_{t}.pt', f'{D}/plan_{k}.pt')
        runs[k] = dict(kvplan=f'kv_{k}.json', state=f'B26{k}', s32=f'plan_{k}.pt', state_bytes=sb, f2=0, f3=0, idx=k, cost=None, L_used=None, ledger_ok=True)
    json.dump(runs, open(f'{D}/runs.json', 'w')); print(list(runs))
else:
    tag = sys.argv[2]; rows = [json.loads(l) for l in open(f'{X}/acc26/{tag}_pm.jsonl')]; os.makedirs(f'{R}/p26/gen', exist_ok=True)
    tr = [dict(file='e137_math30.json', id=r['id'], idx=r['idx'], seed=r['seed'], n_in=r['n_in'], n_gen=r['n_gen'], finish=r['finish'], hit_cap=r['hit_cap'], gen_ids=r['gen_ids'], bin='', a0_len=r['n_gen']) for r in rows if r['n_gen'] >= 512]
    tr.sort(key=lambda t: t['id']); json.dump(tr, open(f'{R}/p26/gen/traces_{tag}.json', 'w')); print(tag, len(rows), 'rows', len(tr), 'traces', sum(t['n_gen'] for t in tr), 'tokens')

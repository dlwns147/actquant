# 11-23 REGISTERED (PROJECT.md 'ADDITIVITY REGIME AT LENGTH'): picks at deployment length L (memory exact at L) for
#  searchJ = lowest stored J in the box [b, 1.005 b] of the plain-J stage-2 archive (bo3/<m>_eps_moo4_keep, iter_200; S0's rule)
#  knapJ   = the W / KV knapsack on the SAME per-module JSD table (knap_same_price.py, PRICE=J) - the like-with-like baseline
# Budgets: save/awq_table/<m>_t<L>_budgets.csv (10 evenly spaced between the memory at L of S0's lowest and highest 16K configs; written
# here for models that lack them). Writes save/awq_table/2611231400_<m>_<T>_t<L>_searchJ/archs.csv and a per-document J plan
# ../twin/long_plan_<m>.json for both arms at both lengths (search protocol, ctxfid).
import os, sys, json, csv, types, subprocess, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from utils.func import get_net_info
m = os.environ.get('M', 'Qwen3-8B'); cfg = json.load(open('config/qwen3.json' if m.startswith('Qwen3') else 'config/llama.json'))[m]
T = 'awq_kivi_think_w234k234v234_g128r128_sk8'; S0 = list(csv.DictReader(open(f'save/awq_table/2611030000_{m}_{T}_t16384_p2sel_moo4_keep/archs.csv')))[:10]
A = json.load(open(f'save/awq_table/bo3/{m}_eps_moo4_keep/iter_200.stats'))['archive']; cf = []
for L in (65536, 131072):
    mem = lambda a: get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=L, residual_length=128, attn_sink=8)['memory'] / 2 ** 30
    BF = f'save/awq_table/{m}_t{L}_budgets.csv'
    if not os.path.exists(BF):
        ms = [mem(json.loads(r['arch_json'])) for r in S0]
        with open(BF, 'w') as f: f.write('budget\n' + ''.join(f'{x:.3f}\n' for x in np.linspace(min(ms), max(ms), 10)))
    B = [float(r['budget']) for r in csv.DictReader(open(BF))]
    E = [(e[0], float(e[1]), mem(e[0])) for e in A]; rows = []
    for i, b in enumerate(B):
        box = [x for x in E if b <= x[2] <= 1.005 * b]
        if not box: print(f'  {m} L {L} {b}: empty box'); continue
        g = min(box, key=lambda x: x[1]); rows.append(dict(idx=i, arch_json=json.dumps(g[0], sort_keys=True), budget=f'{b:.3f}', j=g[1], memory_gib=round(g[2], 4)))
    O = f'save/awq_table/2611231400_{m}_{T}_t{L}_searchJ'; os.makedirs(O, exist_ok=True)
    with open(O + '/archs.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    KO = f'2611230400_{m}_{T}_t{L}_knapJ'
    if not os.path.exists(f'save/awq_table/{KO}/archs.csv'):
        subprocess.run(['python3', 'tests/analysis/knap_same_price.py'], env={**os.environ, 'M': m, 'PRICE': 'J', 'L': str(L), 'BUDGETS': BF, 'OUT': KO}, check=True)
    for arm, d in (('searchJ', O), ('knapJ', f'save/awq_table/{KO}')):
        for r in csv.DictReader(open(d + '/archs.csv')): cf.append(dict(id=f"{arm}:{L}:{r['budget']}", arch=json.loads(r['arch_json'])))
    print(f'  {m} L {L}: {len(rows)} searchJ picks -> {O}')
q = json.load(open(f'../twin/jr4k_plan_{m}.json')); q['configs'] = cf; q['out'] = f'save/awq_table/2611231400_longJ/{m}'
json.dump(q, open(f'../twin/long_plan_{m}.json', 'w')); print(f'{m}: {len(cf)} configs -> ../twin/long_plan_{m}.json')

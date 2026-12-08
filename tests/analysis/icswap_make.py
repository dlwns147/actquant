# 12-01 ICL PART-SWAP (causal localisation of the real knapsack lead on many-shot ICL; verdict data, DIAGNOSIS ONLY, never a pick):
# hybrids = s0le pick with ONE part copied from the knapsack pick at the same budget (attention W / MLP W / K bits+keep / V bits+keep).
import os, csv, json, copy, types, sys
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from utils.func import get_net_info
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; cfg = json.load(open('config/qwen3.json'))['Qwen3-8B']
A = {r['idx']: json.loads(r['arch_json']) for r in csv.DictReader(open(f'save/awq_table/2611231600_Qwen3-8B_{T}_s0le/archs.csv'))}
K = {r['idx']: json.loads(r['arch_json']) for r in csv.DictReader(open(f'save/awq_table/2611101700_Qwen3-8B_{T}_finals/archs.csv'))}
D = f'save/awq_table/2612011430_Qwen3-8B_{T}_icswap'; os.makedirs(D, exist_ok=True)
mem = lambda a: get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)['memory'] / 2 ** 30
rows = []
for b, kb, B in (('3', '7', '5.155'), ('6', '13', '5.762')):
    for part in ('attW', 'mlpW', 'K', 'V'):
        h = copy.deepcopy(A[b]); k = K[kb]
        if part in ('attW', 'mlpW'):
            for n in h['q']['w']:
                if n.startswith('self_attn' if part == 'attW' else 'mlp'): h['q']['w'][n] = copy.deepcopy(k['q']['w'][n])
        else:
            x = part.lower(); h['q'][x] = copy.deepcopy(k['q'][x]); h['p'][x] = copy.deepcopy(k['p'][x])
        rows.append(dict(idx=len(rows), arch_json=json.dumps(h), budget=B, part=part, memory_gib='%.4f' % mem(h), s0le_gib='%.4f' % mem(A[b]), knap_gib='%.4f' % mem(k)))
with open(D + '/archs.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(r['idx'], r['budget'], r['part'], r['memory_gib'], 's0le', r['s0le_gib'], 'knap', r['knap_gib'])

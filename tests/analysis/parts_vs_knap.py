# 11-27 composition of ours (s0le) vs knapsack-FP16 per budget (attention W, MLP W, K bits, V bits, K keep, V keep) next to the
# 16K-vs-4K J gap of wcurse (ours lose their J lead at 16K from 5.357 up): is it the KV allocation (damage that grows with context)?
import os, sys, json, csv, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
src = open('tests/analysis/dopt_design.py').read(); exec(src[src.index('from utils.func import get_net_info'):src.index('key = lambda')])
O = list(csv.DictReader(open(f'save/awq_table/2611231600_{m}_{T}_s0le/archs.csv'))); KN = {int(r['idx']): json.loads(r['arch_json']) for r in csv.DictReader(open(f'save/awq_table/2611101700_{m}_{T}_finals/archs.csv'))}
D = {str(x['idx']): x['src'] for x in map(json.loads, open('save/multimetric/Qwen3-8B_wcur.jsonl'))}
print('budget | parts ours (attnW mlpW Kb Vb Kkeep Vkeep) | knapsack | 100 ln(J o/k) gov4K | gov16K')
for i, r in enumerate(O):
    a, k = json.loads(r['arch_json']), KN[2 * i + 1]; po, pk = parts(a), parts(k)
    j4 = 100 * np.log(np.mean(D[str(2 * i)]['chat:gov_report']['jsd']) / np.mean(D[str(2 * i + 1)]['chat:gov_report']['jsd']))
    j16 = 100 * np.log(np.mean(D[str(2 * i)]['gov16k']['jsd']) / np.mean(D[str(2 * i + 1)]['gov16k']['jsd']))
    print(f"{r['budget']} | {' '.join(f'{x:.2f}' for x in po)} | {' '.join(f'{x:.2f}' for x in pk)} | {j4:+.1f} | {j16:+.1f} | mem {mem(a):.3f}/{mem(k):.3f}")

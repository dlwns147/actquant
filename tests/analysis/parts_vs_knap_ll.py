# 11-27 composition of ours (s0le) vs knapsack-FP16 per budget on Llama (attention W, MLP W, K bits, V bits, K keep, V keep): does the
# Qwen3 attention-W pattern hold where the entropy mechanism does not?
import os, sys, json, csv, types, numpy as np
os.environ['M'] = 'Llama-3.1-8B-Instruct'
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
src = open('tests/analysis/dopt_design.py').read(); exec(src[src.index('from utils.func import get_net_info'):src.index('key = lambda')])
O = list(csv.DictReader(open(f'save/awq_table/2611231600_{m}_{T}_s0le/archs.csv'))); KN = {int(r['idx']): json.loads(r['arch_json']) for r in csv.DictReader(open(f'save/awq_table/2610150100_{m}_{T}_mckpfp16keep/archs.csv'))}
print('budget | ours attnW mlpW Kb Vb Kkeep Vkeep | knapsack | knapsack - ours')
for i, r in enumerate(O):
    po, pk = np.array(parts(json.loads(r['arch_json']))), np.array(parts(KN[i]))
    print(f"{r['budget']} | {' '.join(f'{x:.2f}' for x in po)} | {' '.join(f'{x:.2f}' for x in pk)} | {' '.join(f'{x:+.2f}' for x in pk - po)}")

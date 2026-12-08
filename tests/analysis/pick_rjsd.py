# 11-26 REGISTERED ROOT-JSD SEARCH picks (PROJECT.md 11-26 00:32): lowest stored root JSD in the root-JSD stage-2 archive with memory at
# 16K <= b, at the 10 verdict budgets (s0le's). Writes save/awq_table/2611261930_<m>_<T>_rjsdpick/archs.csv (+ same_as_s0le) and the change.
import os, sys, json, csv, glob, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from utils.func import get_net_info
m = os.environ.get('M', 'Qwen3-8B'); cfg = json.load(open('config/qwen3.json' if m.startswith('Qwen3') else 'config/llama.json'))[m]
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; SD = f'save/awq_table/bo3/{m}_eps_moo4_keep_rjsd'
it = max(int(os.path.basename(f)[5:-6]) for f in glob.glob(f'{SD}/iter_*.stats')); print(f'{m}: root-JSD archive iteration {it}')
mem = lambda a: get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)['memory'] / 2 ** 30
A = [(e[0], float(e[1]), mem(e[0])) for e in json.load(open(f'{SD}/iter_{it}.stats'))['archive']]
S = list(csv.DictReader(open(f'save/awq_table/2611231600_{m}_{T}_s0le/archs.csv'))); key = lambda a: json.dumps(a, sort_keys=True); rows = []
for r in S:
    b = float(r['budget']); a0 = json.loads(r['arch_json']); g = min([x for x in A if x[2] <= b], key=lambda x: x[1]); same = key(g[0]) == key(a0)
    rows.append(dict(idx=r['idx'], arch_json=key(g[0]), budget=r['budget'], rjsd=g[1], memory_gib=round(g[2], 4), same_as_s0le=same))
    print(f"  {r['budget']}: pick root JSD {g[1]:.4f} memory {g[2]:.3f} | s0le memory {float(r['memory_gib']):.3f}{' = s0le' if same else ' DIFFERS'}")
O = f'save/awq_table/2611261930_{m}_{T}_rjsdpick'; os.makedirs(O, exist_ok=True)
with open(O + '/archs.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f'-> {O}; rows that differ from s0le (to benchmark): {",".join(x["idx"] for x in rows if not x["same_as_s0le"]) or "none"}')

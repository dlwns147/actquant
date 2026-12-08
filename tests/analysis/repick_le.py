# 11-23 DECISION 'memory <= b' (PROJECT.md): re-pick S0 at 16K with the knapsack's constraint - lowest stored J in the plain-J
# stage-2 archive with memory at 16K <= b. Writes save/awq_table/2611231600_<m>_<T>_s0le/archs.csv (+ same_as_s0) and prints the change.
import os, sys, json, csv, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from utils.func import get_net_info
m = os.environ.get('M', 'Qwen3-8B'); cfg = json.load(open('config/qwen3.json' if m.startswith('Qwen3') else 'config/llama.json'))[m]
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
mem = lambda a: get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)['memory'] / 2 ** 30
S0 = list(csv.DictReader(open(f'save/awq_table/2611030000_{m}_{T}_p2sel_moo4_keep/archs.csv')))[:10]
A = [(e[0], float(e[1]), mem(e[0])) for e in json.load(open(f'save/awq_table/bo3/{m}_eps_moo4_keep/iter_200.stats'))['archive']]
key = lambda a: json.dumps(a, sort_keys=True); rows = []
for i, r in enumerate(S0):
    b = float(r['budget']); a0 = json.loads(r['arch_json']); g = min([x for x in A if x[2] <= b], key=lambda x: x[1])
    same = key(g[0]) == key(a0); rows.append(dict(idx=i, arch_json=key(g[0]), budget=r['budget'], j=g[1], memory_gib=round(g[2], 4), same_as_s0=same))
    print(f"  {r['budget']}: S0 memory {mem(a0):.3f}, stored J {[x[1] for x in A if key(x[0]) == key(a0)][:1]} | memory<=b pick J {g[1]:.4f} memory {g[2]:.3f}{' = S0' if same else ''}")
O = f'save/awq_table/2611231600_{m}_{T}_s0le'; os.makedirs(O, exist_ok=True)
with open(O + '/archs.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f'{m}: -> {O}, {sum(not x["same_as_s0"] for x in rows)} picks change')

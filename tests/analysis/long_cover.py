# 11-23: why the plain-J 4-D archive loses to the knapsack on J at high 128K budgets - (wbits, eff_kvbits) of both picks and the
# archive's nearest members / density around the knapsack's point.
import os, sys, json, csv, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from utils.func import get_net_info
m = os.environ.get('M', 'Qwen3-8B'); cfg = json.load(open('config/qwen3.json' if m.startswith('Qwen3') else 'config/llama.json'))[m]
T = 'awq_kivi_think_w234k234v234_g128r128_sk8'; L = int(os.environ.get('L', 131072))
ni = lambda a: get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=L, residual_length=128, attn_sink=8)
A = json.load(open(f'save/awq_table/bo3/{m}_eps_moo4_keep/iter_200.stats'))['archive']
P = np.array([(e[2], e[3], ni(e[0])['memory'] / 2 ** 30, e[1]) for e in A])   # wbits, eff_kv, memory at L, J
S = {r['budget']: r for r in csv.DictReader(open(f'save/awq_table/2611231400_{m}_{T}_t{L}_searchJ/archs.csv'))}
K = {r['budget']: r for r in csv.DictReader(open(f'save/awq_table/2611230400_{m}_{T}_t{L}_knapJ/archs.csv'))}
print(f'{m} L {L}: archive wbits {P[:,0].min():.2f}-{P[:,0].max():.2f}, eff_kv {P[:,1].min():.2f}-{P[:,1].max():.2f}')
for b in K:
    k = ni(json.loads(K[b]['arch_json'])); s = ni(json.loads(S[b]['arch_json'])) if b in S else None
    near = np.sum((np.abs(P[:, 0] - k['wbits']) < 0.05) & (np.abs(P[:, 1] - k['eff_kvbits']) < 0.1))
    box = P[(P[:, 2] >= float(b)) & (P[:, 2] <= 1.005 * float(b))]
    print(f"  {b}: knapJ W {k['wbits']:.2f} KV {k['eff_kvbits']:.2f} | searchJ W {s['wbits']:.2f} KV {s['eff_kvbits']:.2f} | "
          f"archive members within (+-0.05 W, +-0.1 KV) of knapJ {near}; box members {len(box)}, box KV range {box[:,1].min():.2f}-{box[:,1].max():.2f}" if s and len(box) else f'  {b}: n/a')
# 11-23 add: the fair picker - lowest stored archive J with memory <= b (the knapsack's own constraint), vs the box rule [b, 1.005 b]
print('  memory <= b picker:')
for b in K:
    le = P[P[:, 2] <= float(b)]; bx = P[(P[:, 2] >= float(b)) & (P[:, 2] <= 1.005 * float(b))]
    i = le[:, 3].argmin(); print(f'  {b}: lowest stored J with memory <= b {le[i,3]:.4f} (W {le[i,0]:.2f} KV {le[i,1]:.2f} mem {le[i,2]:.3f}); box rule {bx[:,3].min() if len(bx) else float("nan"):.4f}; knapJ memory {float(K[b]["memory_gib"]):.3f}')

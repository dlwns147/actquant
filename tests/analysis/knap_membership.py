# 11-26 (zero GPU): is the knapsack-FP16's config REACHABLE by our stage-2 search? Stage 2 searches the product of the three stage-1
# eps-sets (attention W x MLP W x KV); for each knapsack pick (10 verdict budgets) report whether its attention / MLP / KV part is a
# member of the set the plain-J search used, and if not, the per-layer distance (count of differing per-layer entries) to the nearest
# member with no more bits in that part. Repeats the 10-30 check (finding KNAPSACK NOT DOMINATED) on the current pipeline.
import os, sys, json, csv, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from tests.dbs_search import load as _load
m = os.environ.get('M', 'Qwen3-8B'); Q = m.startswith('Qwen'); T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
cfg = json.load(open('config/qwen3.json' if Q else 'config/llama.json'))[m]
_H = json.load(open(f'save/awq_table/bo3/{m}_eps_moo4_keep/iter_history.json')); E = _H[max(_H, key=int)]['elite_search']
LIN = ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj', 'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj']; ATT, MLP = LIN[:4], LIN[4:]
numel = {k: v[0] * v[1] for k, v in cfg['linear_shape'].items()}; nL = int(cfg['n_block'])
SA, SM, SK = (_load(E[k])[1] for k in ('attn_stats', 'mlp_stats', 'kv_stats'))
gA = lambda x: np.array([x['q']['w'][n][l] for l in range(nL) for n in ATT], float)
gM = lambda x: np.array([x['q']['w'][n][l] for l in range(nL) for n in MLP], float)
gK = lambda x: np.array([v for l in range(nL) for v in (x['q']['k'][l][0], x['q']['k'][l][1], x['q']['v'][l][0], x['q']['v'][l][1], x['p']['k'][l], x['p']['v'][l])], float)
cA = lambda x: sum(numel[n] * b for n in ATT for b in x['q']['w'][n]); cM = lambda x: sum(numel[n] * b for n in MLP for b in x['q']['w'][n])
GA = np.array([gA(e[0]) for e in SA]); GM = np.array([gM(e[0]) for e in SM]); GK = np.array([gK(e[0]) for e in SK])
CA = np.array([cA(e[0]) for e in SA]); CM = np.array([cM(e[0]) for e in SM]); CK = np.array([e[2] for e in SK])
KN = f'save/awq_table/2611101700_{m}_{T}_finals' if Q else f'save/awq_table/2610150100_{m}_{T}_mckpfp16keep'; kf = (lambda i: 2 * i + 1) if Q else (lambda i: i)
R = {int(r['idx']): r for r in csv.DictReader(open(KN + '/archs.csv'))}
S0 = list(csv.DictReader(open(f'save/awq_table/2611231600_{m}_{T}_s0le/archs.csv')))
print(f'== {m}: stage-1 sets attention {len(SA)}, MLP {len(SM)}, KV {len(SK)} ({E["attn_stats"]})')
tot = {'A': 0, 'M': 0, 'K': 0}
for i, r0 in [(i, r) for i, r in enumerate(S0)] + [(-1 - i, r) for i, r in enumerate(S0)]:   # negative = CONTROL: s0le's own pick
    if i == -1: print('CONTROL (s0le picks, members by construction):'); tot = {'A': 0, 'M': 0, 'K': 0}
    x = json.loads((R[kf(i)] if i >= 0 else S0[-1 - i])['arch_json']); line = f"  {r0['budget']}:"
    for nm, G, C, g, c in (('A', GA, CA, gA(x), cA(x)), ('M', GM, CM, gM(x), cM(x))):
        d = (G != g).sum(1); mem = d.min() == 0; tot[nm] += mem
        ok = np.flatnonzero(C <= c * (1 + 1e-9)); dn = int(d[ok].min()) if len(ok) else -1
        line += f" {nm} {'member' if mem else f'OUT (nearest cheaper member differs at {dn}/{G.shape[1]} entries)'} |"
    gk = gK(x); d = (GK != gk).sum(1); mem = d.min() == 0; tot['K'] += mem
    line += f" KV {'member' if mem else f'OUT (nearest member differs at {int(d.min())}/{GK.shape[1]} entries)'}"
    print(line)
    if i == 9 or i == -10: print(f'  members out of 10: attention {tot["A"]}, MLP {tot["M"]}, KV {tot["K"]}')
print(f'(last block = control) members out of 10: attention {tot["A"]}, MLP {tot["M"]}, KV {tot["K"]} -> knapsack configs inside our stage-2 space: '
      f'{"all parts" if min(tot.values()) == 10 else "NOT all"}')

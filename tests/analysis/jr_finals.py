# REGISTERED 11-22 13:44 G2: finals of the J_r stage-2 search = per budget box (memory at 16K in [b, 1.005 b], the S0 box) the lowest
# J_r in the final archive. Writes save/awq_table/<OUT>/archs.csv (idx, arch_json, budget, kind, search_jr, j, memory_gib, same_as_s0).
import os, sys, json, csv, glob, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from utils.func import get_net_info
from utils.price_adj import PriceAdj
m = os.environ.get('M', 'Qwen3-8B'); cf_ = 'qwen3' if m.startswith('Qwen3') else 'llama'
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
RUN = os.environ.get('RUN', f'save/awq_table/bo3/{m}_eps_moo4_keep_jr'); OUT = os.environ['OUT']
cfg = json.load(open(f'config/{cf_}.json'))[m]
L = int(os.environ.get('L', 16384))   # 11-23 (user: 'i didn't ask you to consider only 16K'): any length; budgets at L from BUDGETS (csv) or the S0 16K budgets
mem = lambda a: get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=L, residual_length=128, attn_sink=8)['memory'] / 2 ** 30
mem16 = lambda a: get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)['memory'] / 2 ** 30
f = max(glob.glob(RUN + '/iter_*.stats'), key=lambda q: int(q.rsplit('_', 1)[1].split('.')[0])); s = json.load(open(f))
P = PriceAdj(os.environ.get('RATES', f'tests/analysis/jr_rates_{m}.json'))   # 11-23: the rates the RUN was searched with
S0 = list(csv.DictReader(open(f'save/awq_table/2611030000_{m}_{T}_p2sel_moo4_keep/archs.csv')))
if 'memory_gib' in S0[0]:
    assert abs(mem16(json.loads(S0[0]['arch_json'])) - float(S0[0]['memory_gib'])) < 1e-3, 'memory convention differs from S0'
else:   # 11-22: Llama's S0 csv has no memory column - check that every S0 lies in its own box under this convention
    for r in S0[:10]:
        mg = mem16(json.loads(r['arch_json'])); b = float(r['budget']); print(f"  S0 {r['budget']}: memory {mg:.4f}, in box {b <= mg <= 1.005 * b}")
A = [(e[0], float(e[1]), mem(e[0])) for e in s['archive']]
print(f'{f}: {len(A)} configs')
os.makedirs(f'save/awq_table/{OUT}', exist_ok=True); rows = []
BUD = [x['budget'] for x in csv.DictReader(open(os.environ['BUDGETS']))] if os.environ.get('BUDGETS') else [r['budget'] for r in S0[:10]]
for i, bb in enumerate(BUD):
    b = float(bb); box = [x for x in A if b <= x[2] <= 1.005 * b]
    if not box: print(f'  {bb}: empty box at L={L}'); continue
    o, jr, mg = min(box, key=lambda x: x[1]); r = S0[i] if L == 16384 and not os.environ.get('BUDGETS') else None
    same = r is not None and json.dumps(o, sort_keys=True) == json.dumps(json.loads(r['arch_json']), sort_keys=True)
    rows.append(dict(idx=i, arch_json=json.dumps(o), budget=bb, kind='JR', search_jr=round(jr, 6), j=round(jr - P(o), 6), memory_gib=round(mg, 5), same_as_s0=same, length=L))
    print(f"  {bb}: box {len(box)}, value {jr:.5f} (J {jr - P(o):.5f}), same as S0: {same}")
with open(f'save/awq_table/{OUT}/archs.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print('->', f'save/awq_table/{OUT}/archs.csv')

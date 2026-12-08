# 11-23: per-task rows at the Qwen3 budgets where the knapsack beats J-tied picks (5.155 idx 3, 5.762 idx 6); plus the arch parts.
import os, sys, json, csv, types, numpy as np
exec(open('tests/analysis/rashomon_verdict.py').read().split('pts = {}')[0])
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from utils.func import get_net_info
cfg = json.load(open('config/qwen3.json' if Q else 'config/llama.json'))[m]
def parts(a):
    n = get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)
    return {k: round(float(n[k]), 3) for k in ('wbits', 'kbits', 'vbits', 'kvdim', 'memory') if k in n}
KA = list(csv.DictReader(open(KN + '/archs.csv')))
for i in [int(x) for x in os.environ.get('IDX', '3,6').split(',')]:
    kn = load(KN, H, L, kf(i)); s0 = rows("S0", i); r1 = rows(os.environ.get("ARM", "rashR1"), i)
    print(f'== budget {B[i]}')
    ka = [x for x in KA if int(x['idx']) == kf(i)][0]; print('  knapsack', parts(json.loads(ka['arch_json'])))
    print('  S0      ', parts(json.loads(S0[i]['arch_json']))); A2 = os.environ.get('ARM', 'rashR1'); x2 = [x for x in csv.DictReader(open(ARMS[A2] + '/archs.csv')) if int(x['idx']) == i]; print('  ' + A2, parts(json.loads(x2[0]['arch_json'])) if x2 else 'n/a')
    for f, ts in FAM.items():
        for t in ts:
            v = [np.mean(list(x[t].values())) if x and t in x else float('nan') for x in (kn, s0, r1)]
            print(f'  {f:10s} {t:14s} knap {v[0]:6.2f}  S0 {v[1]:6.2f}  R1 {v[2]:6.2f}  S0-knap {v[1]-v[0]:+6.2f}')

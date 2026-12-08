# 12-02 ALLOCATION-MATCHED REACH TEST (user rule 11-06 condition (2)): from the stage-2 ARCHIVE (not from the knapsack: the knapsack only defines
# the target allocation, no part of it enters a config), take the config nearest to the knapsack's part allocation (max over 6 coordinates of
# |diff| / archive SD; tie -> closer to the cap) within 1 % below the budget at 5.155 and 5.762. Diagnosis only, never a pick.
import os, sys, json, csv, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
src = open('tests/analysis/dopt_design.py').read(); exec(src[src.index('from utils.func import get_net_info'):src.index('key = lambda')])
AR = json.load(open('save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats'))['archive']
O = list(csv.DictReader(open(f'save/awq_table/2611231600_{m}_{T}_s0le/archs.csv'))); KN = {int(r['idx']): json.loads(r['arch_json']) for r in csv.DictReader(open(f'save/awq_table/2611101700_{m}_{T}_finals/archs.csv'))}
P_ = np.array([parts(e[0]) for e in AR]); MEM = np.array([mem(e[0]) for e in AR]); sc = P_.std(0)
D = f'save/awq_table/2612020300_{m}_{T}_amatch'; os.makedirs(D, exist_ok=True); rows = []
for b in (3, 6):
    B = float(O[b]['budget']); pk = np.array(parts(KN[2 * b + 1])); band = np.where((MEM <= B) & (MEM >= 0.99 * B))[0]
    d = np.abs((P_[band] - pk) / sc).max(1); order = sorted(range(len(band)), key=lambda j: (round(d[j], 6), B - MEM[band[j]]))
    i = band[order[0]]; rows.append(dict(idx=len(rows), arch_json=json.dumps(AR[i][0]), budget=O[b]['budget'], part='amatch', memory_gib='%.4f' % MEM[i]))
    print(b, B, 'dist %.3f SD' % d[order[0]], 'J %.5f' % AR[i][1], 'mem %.4f' % MEM[i], 'parts', np.round(P_[i], 2), 'knap', np.round(pk, 2))
with open(D + '/archs.csv', 'w', newline='') as f: w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

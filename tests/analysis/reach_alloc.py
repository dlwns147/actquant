# 12-02 R11 follow-up under the user's 11-06 rule (stage 1 is not the suspect unless (1) reach fails at a SIMILAR budget at the ALLOCATION
# level, and (2) allocation-matched configs still lose): does the stage-2 archive hold configs whose part allocation
# (attention W, MLP W, K bits, V bits, K keep, V keep) matches the knapsack's at 5.155 / 5.762, within 1 % below the budget?
import os, sys, json, csv, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
src = open('tests/analysis/dopt_design.py').read(); exec(src[src.index('from utils.func import get_net_info'):src.index('key = lambda')])
AR = json.load(open('save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats'))['archive']
O = list(csv.DictReader(open(f'save/awq_table/2611231600_{m}_{T}_s0le/archs.csv'))); KN = {int(r['idx']): json.loads(r['arch_json']) for r in csv.DictReader(open(f'save/awq_table/2611101700_{m}_{T}_finals/archs.csv'))}
P = []; 
for e in AR:
    a, J = e[0], e[1]; P.append((parts(a), mem(a), J))
P_ = np.array([p[0] for p in P]); MEM = np.array([p[1] for p in P]); JJ = np.array([p[2] for p in P])
sc = P_.std(0)
for b in (3, 6):
    B = float(O[b]['budget']); pk = np.array(parts(KN[2 * b + 1])); po = np.array(parts(json.loads(O[b]['arch_json'])))
    band = (MEM <= B) & (MEM >= 0.99 * B)
    d = np.abs((P_ - pk) / sc).max(1)
    idx = np.where(band)[0][np.argsort(d[band])[:8]]
    print(f'budget {B}: {band.sum()} archive configs within 1 % below; knapsack parts {np.round(pk, 2)}; s0le parts {np.round(po, 2)} (s0le max-std-distance {np.abs((po - pk) / sc).max():.2f})')
    for q in (0.25, 0.5, 1.0): print(f'   configs within {q} SD on every part coordinate: {int((d[band] <= q).sum())}')
    for i in idx: print(f'   nearest: dist {d[i]:.2f} SD, parts {np.round(P_[i], 2)}, mem {MEM[i]:.3f}, J {JJ[i]:.5f}')

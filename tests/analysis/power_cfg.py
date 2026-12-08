# 12-01: allocation of the 8 power-check configs (s0le rows 0/3/4/6 vs knapsack 1/7/9/13): where do bits / pruning differ at the
# two real-loss budgets (5.155, 5.762) vs the real-win 5.357 -- per depth third, attention / MLP W bits, K/V bits, K/V kept channels.
import csv, json, numpy as np
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; cfg = json.load(open('config/qwen3.json'))['Qwen3-8B']; sh = cfg['linear_shape']
A = {r['idx']: json.loads(r['arch_json']) for r in csv.DictReader(open(f'save/awq_table/2611231600_Qwen3-8B_{T}_s0le/archs.csv'))}
K = {r['idx']: json.loads(r['arch_json']) for r in csv.DictReader(open(f'save/awq_table/2611101700_Qwen3-8B_{T}_finals/archs.csv'))}
def F(a):
    nL = len(a['q']['k']); th = np.array_split(np.arange(nL), 3); o = []
    wm = lambda pat, ls: sum(sh[k][0] * sh[k][1] * np.mean([a['q']['w'][k][l] for l in ls]) for k in sh if pat in k) / sum(sh[k][0] * sh[k][1] for k in sh if pat in k)
    for t in [range(nL)] + list(th):
        o.append('att %.2f mlp %.2f K %.2f V %.2f Kkeep %3.0f Vkeep %3.0f' % (wm('self_attn', t), wm('mlp', t), np.mean([a['q']['k'][l][0] for l in t]), np.mean([a['q']['v'][l][0] for l in t]),
                 128 - np.mean([a['p']['k'][l] for l in t]), 128 - np.mean([a['p']['v'][l] for l in t])))
    return o, [a['q']['k'][l][0] for l in range(nL)], [128 - a['p']['k'][l] for l in range(nL)]
for b, kb, B in (('0', '1', '4.548'), ('3', '7', '5.155'), ('4', '9', '5.357'), ('6', '13', '5.762')):
    print('==', B)
    for nm, a in (('s0le', A[b]), ('knap', K[kb])):
        o, kb_, kk = F(a); print(f'  {nm} all  : {o[0]}'); [print(f'  {nm} th{i}  : {x}') for i, x in enumerate(o[1:])]
        print(f'  {nm} Kbits/layer {"".join(map(str, kb_))}  Kkeep/16 {"".join("%x" % min(15, k // 8) for k in kk)}')

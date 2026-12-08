# 11-23: per-depth-third K / V bits, K / V retained dim and attention / MLP W bits of knapsack vs S0 vs ARM at Qwen3 budgets
import os, json, csv, numpy as np
m = os.environ.get('M', 'Qwen3-8B'); T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; Q = m.startswith('Qwen')
KN = f'save/awq_table/2611101700_{m}_{T}_finals' if Q else f'save/awq_table/2610150100_{m}_{T}_mckpfp16keep'; kf = (lambda i: 2 * i + 1) if Q else (lambda i: i)
S0 = list(csv.DictReader(open(f'save/awq_table/2611030000_{m}_{T}_p2sel_moo4_keep/archs.csv')))
ARM = os.environ.get('ARM', 'knapJ'); AD = {'knapJ': f'save/awq_table/2611230400_{m}_{T}_knapJ', 'rashR1': f'save/awq_table/2611230600_{m}_{T}_rashR1'}[ARM]
KA = list(csv.DictReader(open(KN + '/archs.csv'))); AA = list(csv.DictReader(open(AD + '/archs.csv')))
def summ(a):
    w = a['q']['w']; nL = len(a['q']['k']); th = np.array_split(np.arange(nL), 3); out = []
    for t in th:
        att = np.mean([w[k][l] for k in w if 'attn' in k for l in t]); mlp = np.mean([w[k][l] for k in w if 'mlp' in k for l in t])
        kb = np.mean([a['q']['k'][l][0] for l in t]); vb = np.mean([a['q']['v'][l][0] for l in t])
        kp = np.mean([a['p']['k'][l] for l in t]); vp = np.mean([a['p']['v'][l] for l in t])
        out.append(f'attW {att:.2f} mlpW {mlp:.2f} K {kb:.2f}/-{kp:4.1f} V {vb:.2f}/-{vp:4.1f}')
    return ' | '.join(out)
for i in [int(x) for x in os.environ.get('IDX', '2,3,6').split(',')]:
    print(f'== {S0[i]["budget"]}  (early | middle | late thirds; K bits / pruned dims)')
    print('  knapsack', summ(json.loads([x for x in KA if int(x['idx']) == kf(i)][0]['arch_json'])))
    print('  S0      ', summ(json.loads(S0[i]['arch_json'])))
    r = [x for x in AA if int(x['idx']) == i]
    if r: print(f'  {ARM:8s}', summ(json.loads(r[0]['arch_json'])))

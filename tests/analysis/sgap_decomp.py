# 11-27 (zero GPU) why does S prefer the knapsack at 5.559-6.165 while J prefers ours? Decompose S = KL(q||p) + [H(q) - H(p)] per budget
# for the s0le pick vs the knapsack pick (rows of the sgapcand run), and count documents on which each is lower (16 gov documents).
import json, csv, glob, numpy as np
C = glob.glob('save/awq_table/2611270330_Qwen3-8B_*_sgapcand/archs.csv')[0]; R = {r['idx']: r for r in csv.DictReader(open(C))}
S0 = {r['budget']: json.dumps(json.loads(r['arch_json']), sort_keys=True) for r in csv.DictReader(open(glob.glob('save/awq_table/2611231600_Qwen3-8B_*_s0le/archs.csv')[0]))}
D = {str(x['idx']): x['src']['chat:gov_report'] for x in map(json.loads, open('save/multimetric/Qwen3-8B_sgapcand.jsonl'))}
print('budget | ours: J  revKL  dH  S | knapsack: J  revKL  dH  S | docs where knapsack S lower / J lower (of 16)')
for i, b in enumerate(sorted(S0, key=float)):
    o = [k for k, r in R.items() if r['who'] == f'cand_b{i}' and r['arch_json'] == S0[b]]; kn = [k for k, r in R.items() if r['who'] == f'knap_b{i}']
    if not o or not kn: print(f'{b}: s0le not among candidates'); continue
    g = lambda k: (np.array(D[k]['jsd']), np.array(D[k]['kl_qp']), np.array(D[k]['dH']))
    (jo, ko, ho), (jk, kk, hk) = g(o[0]), g(kn[0]); so, sk = ko + ho, kk + hk
    print(f'{b} | {jo.mean():.4f} {ko.mean():.4f} {ho.mean():+.4f} {so.mean():.4f} | {jk.mean():.4f} {kk.mean():.4f} {hk.mean():+.4f} {sk.mean():.4f} | {(sk < so).sum()} / {(jk < jo).sum()}')

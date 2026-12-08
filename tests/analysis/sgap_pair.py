# 11-27 (zero GPU after the Llama run 1621578) the entropy mechanism on Llama: ours (s0le) vs knapsack-FP16 picks, rows 2i / 2i+1 of the
# sgpair run. Per budget: J, reverse KL, entropy gap, S; documents on which the knapsack is lower; verdict macro ours - knapsack (headroom_xfit).
import json, numpy as np, sys
m = sys.argv[1] if len(sys.argv) > 1 else 'Llama-3.1-8B-Instruct'
V = {'4.168': +1.68, '4.347': +3.53, '4.527': +4.11, '4.706': -1.02, '4.886': -0.06, '5.065': -0.83, '5.245': +0.33, '5.424': -0.56, '5.603': -0.53, '5.783': -0.08}
D = {int(x['idx']): x['src']['chat:gov_report'] for x in map(json.loads, open(f'save/multimetric/{m}_sgpair2.jsonl'))}
import csv, glob; B = [r['budget'] for r in csv.DictReader(open(glob.glob(f'save/awq_table/2611270500_{m}_*_sgpair/archs.csv')[0]))][::2]
print(f'== {m}: budget | verdict ours-knap | ours J revKL dH S | knapsack J revKL dH S | docs knapsack S lower / J lower')
agS = agJ = n = 0
for i, b in enumerate(B):
    if 2 * i + 1 not in D: continue
    g = lambda k: (np.array(D[k]['jsd']), np.array(D[k]['kl_qp']), np.array(D[k]['dH']))
    (jo, ko, ho), (jk, kk, hk) = g(2 * i), g(2 * i + 1); so, sk = ko + ho, kk + hk; v = V.get(b, V.get(f'{float(b):.3f}', np.nan))
    if abs(v) > 0.5: n += 1; agS += np.sign(sk.mean() - so.mean()) == np.sign(v); agJ += np.sign(jk.mean() - jo.mean()) == np.sign(v)
    print(f'  {b} | {v:+.2f} | {jo.mean():.4f} {ko.mean():.4f} {ho.mean():+.4f} {so.mean():.4f} | {jk.mean():.4f} {kk.mean():.4f} {hk.mean():+.4f} {sk.mean():.4f} | {(sk < so).sum()} / {(jk < jo).sum()}')
print(f'  sign agreement with the verdict where |verdict| > 0.5 (upper-bound clue): S {agS}/{n}, J {agJ}/{n}')

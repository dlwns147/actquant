"""E-0152 p5 step 1: both predictions for every pair from p3 M values (written BEFORE any J_ij is computed)."""
import json, numpy as np
R = '/SSD/actquant_rloop/work/rloop/experiments/E-0152/results'
p3 = json.load(open(f'{R}/p3_results.json'))['means']
out = dict(note='shared redraw: J=max(Mi,Mj), G=min(Mi,Mj)/2 ; independent: J=Mi+Mj, G=0. M from p3_results.json means (per doc, window). pairs i<j, 24 swaps.', pred={})
for un in ('doc1', 'doc2'):
    for wn in ('all', 'early', 'late'):
        M = np.array(p3[f'{un}|{wn}']['M']); d = {}
        for i in range(24):
            for j in range(i + 1, 24):
                d[f'{i},{j}'] = dict(J_shared=float(max(M[i], M[j])), G_shared=float(min(M[i], M[j]) / 2), J_indep=float(M[i] + M[j]), G_indep=0.0)
        out['pred'][f'{un}|{wn}'] = d
json.dump(out, open(f'{R}/p5_predictions.json', 'w'))
print(len(out['pred']), len(d))

"""mkcue191.py: specs of step 1b. A = HX1017, B = DB7, h always HX1017. Cells (m_src, r_src): cHD = cue mass H in r_D; cDH = cue mass D in r_H; nHD = neutral mass H in r_D (control). 200 prompts x seeds k = 0, 1, same seeds as step 1; 6 jobs of 100 rows per k. csmoke: 4 prompts x 4 cells x 256 tokens"""
import json
O = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'; S = json.load(open(O + 'sets.json')); L = {}
for k in (0, 1):
    for g in range(4):
        for x in json.load(open(O + f'm{k}_{g}.json'))['rows']:
            if x['meta']['arm'] == 'hH_rD': L[k, x['group']] = x
CE = dict(cHD=('A', 'B', 'C'), cDH=('B', 'A', 'C'), nHD=('A', 'B', 'N')); G = sorted({g for _, g in L}); assert len(G) == 200
def row(x, c, cap=16384): m, r, s = CE[c]; k = x['meta']['rep']; return dict(x, rid=f"{x['group']}_{c}_k{k}", h_src='A', r_src=r, m_src=m, cue=S[s], n_end=cap, meta=dict(x['meta'], arm=c))
for k in (0, 1):
    R = [row(L[k, g], c) for g in G for c in CE]
    for j in range(6): json.dump(dict(plans=dict(A='HX1017', B='DB7'), rows=R[100 * j:100 * j + 100]), open(O + f'c{k}_{j}.json', 'w')); assert len(R) == 600
json.dump(dict(plans=dict(A='HX1017', B='DB7'), rows=[row(L[0, g], c, 256) for g in (G[0], G[1], G[170], G[180]) for c in CE]), open(O + 'csmoke.json', 'w')); print('ok')

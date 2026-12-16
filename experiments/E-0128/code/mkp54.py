"""E-0128 p54: state plans, menu C {2,3,4} (copy of mkp52.py; menu A/B removed), head DP (D) and 96-group DP (DG), at 7 MB and 9.09 MB (ref = p50 G bytes 6,998,368 / 9,088,096; DP = largest solution <= ref).
Cost = Eq. 8 (calib152 = calib119 with width 3; columns 2,3,4,6,8,16,32). No forced pivots, no 16/32 (DEC-1216-l).
usage (cwd E-0128, login node, numpy): python3 code/mkp52.py <calib152.npz> <outdir>"""
import sys, os, json
cal, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
import numpy as np
Z = np.load(cal); W7 = [int(x) for x in Z['widths']]; assert W7 == [2, 3, 4, 6, 8, 16, 32], W7
c7 = Z['cost'].astype(float); keep = [0, 2, 3, 4, 5, 6]; np.savez(out + '/_calib6.npz', cost=c7[:, keep], widths=np.array([2, 4, 6, 8, 16, 32]), H=Z['H'], names=Z['names'])
sys.argv = ['mkjoint12', out + '/_calib6.npz', out + '/_scratch']          # mkjoint12 wants the 6-width file; 3-bit column is taken from c7
import mkjoint12 as M
sys.path.insert(0, 'code'); import enc128 as E
n = M.n; hb = M.hb; QPH = M.QPH; FIX = QPH * n + 96; ALPHA = 4.6e-4
assert np.allclose(M.stc, ALPHA * c7[:, keep])
rank = E.load_rank('results/calib128.npz'); gid = np.zeros(n, int)
for j in range(24):
    for g in range(4): gid[j * 32 + rank[j, g * 8:(g + 1) * 8]] = 4 * j + g
by = lambda b: int(sum(hb(int(x)) for x in b) + FIX); hist = lambda b: {int(w): int((b == w).sum()) for w in sorted(set(b.tolist()))}
col = {w: i for i, w in enumerate(W7)}
MENUS = {'C': [2, 3, 4]}
REF = {'7': 6998368, '9p09': 9088096}
res = {}; chk = {}
# 3-bit cost sanity: cost(2) >= cost(3) >= cost(4) per head
chk['n_heads_cost3_between'] = int(((c7[:, col[2]] >= c7[:, col[3]]) & (c7[:, col[3]] >= c7[:, col[4]])).sum()); chk['n_heads'] = n
chk['median_cost'] = {int(w): float(np.median(c7[:, col[w]])) for w in W7}
for tag, ref in REF.items():
    for mn, menu in MENUS.items():
        cm = ALPHA * c7[:, [col[w] for w in menu]]; units = np.array([hb(w) // 128 for w in menu])
        gc = np.zeros((96, len(menu)))
        for h in range(n): gc[gid[h]] += cm[h]
        allmax = by(np.full(n, max(menu))); refm = min(ref, allmax); print(tag, mn, 'ref', ref, 'all-max-bit bytes', allmax, 'target', refm)
        bu = (refm - FIX) // 128
        for dec in range(0, 80):
            ch = M.dp(cm, np.tile(units, (n, 1)), bu - dec)[0]; bD = np.array([menu[x] for x in ch])
            if by(bD) <= refm: break
        for dec2 in range(0, 80):
            ch = M.dp(gc, np.tile(8 * units, (96, 1)), bu - dec2)[0]; bDG = np.array([menu[ch[gid[h]]] for h in range(n)])
            if by(bDG) <= refm: break
        cost = lambda b: float(sum(cm[h, menu.index(int(b[h]))] for h in range(n)))
        for nm, b in (('D', bD), ('DG', bDG)):
            np.save(f'{out}/bits_{nm}{mn}{tag}.npy', b)
            res[f'{nm}{mn}{tag}'] = dict(bytes=by(b), rel_ref=by(b) / ref - 1, hist=hist(b), cost_menuA_scale=cost(b), ref=ref, target=refm)
            print(f'{nm}{mn}{tag}', json.dumps(res[f'{nm}{mn}{tag}']))
res['_check'] = chk; print(json.dumps(chk)); json.dump(res, open(out + '/check52.json', 'w'), indent=1)

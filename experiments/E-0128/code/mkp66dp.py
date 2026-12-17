"""p66 (copy of mkp64dp.py, gains from the p66 regression; width 6 = midpoint of 4 and 8): head-DP state plans from p64 JSD gains only (stride 128; s16 covers half the heads and is sign-unstable). cost(w)=-gain(2->w), cost(2)=0, noise handling as mkp52j: clip gain>=0, isotonic (cummax over width 3<=4<=6<=8).
Menu {2,3,4,6,8}, refs 6,998,368 / 9,088,096 (DP = largest solution <= ref). usage (cwd E-0128, local): python3 code/mkp64dp.py <outdir>"""
import sys, os, json
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
sys.argv = ['mkjoint12', 'results/p52/_calib6.npz', out + '/_scratch']
import mkjoint12 as M, numpy as np
n = M.n; hb = M.hb; FIX = M.QPH * n + 96
Z = np.load('results/p66/gains66.npz'); g = np.maximum(Z['gain'], 0)
for k in range(1, 4): g[:, k] = np.maximum(g[:, k], g[:, k - 1])
cost = np.concatenate([np.zeros((n, 1)), -g], 1)           # cols 2,3,4,6,8; cost relative to B2 (smaller = better)
cost = cost - cost.min(1, keepdims=True) + 0; cost = cost[:, ::1]
menu = [2, 3, 4, 6, 8]; units = np.array([hb(w) // 128 for w in menu])
by = lambda b: int(sum(hb(int(x)) for x in b) + FIX); hist = lambda b: {int(w): int((b == w).sum()) for w in sorted(set(b.tolist()))}
res = {}; old = {'7': 'DB7', '9p09': 'DB9p09'}
for tag, ref in {'7': 6998368, '9p09': 9088096}.items():
    bu = (ref - FIX) // 128
    for dec in range(0, 200):
        ch = M.dp(cost, np.tile(units, (n, 1)), bu - dec)[0]; b = np.array([menu[x] for x in ch])
        if by(b) <= ref: break
    nm = 'RG' + tag; np.save(f'{out}/bits_{nm}.npy', b); o = np.load(f'results/p52/bits_{old[tag]}.npy')
    res[nm] = dict(bytes=by(b), rel_ref=by(b) / ref - 1, hist=hist(b), hist_gradDB=hist(o), heads_differ_from_JD=int((b != np.load(f'results/p64/dp/bits_JD{tag}.npy')).sum()), heads_differ_from_gradDB=int((b != o).sum()), pooled_gain_e4=float(sum(g[h, menu.index(int(b[h])) - 1] if b[h] > 2 else 0 for h in range(n)) * 1e4))
    print(nm, json.dumps(res[nm]))
json.dump(res, open(out + '/check66.json', 'w'), indent=1)

"""E-0128 p73 B: hybrid plans at H7 bytes. (i) H7 with layers 10-17 from HG7; (ii) H7 with layer 0 from HG7. Equal-byte rebalance by greedy
moves of the cheapest p69-cost steps (cost = clipped+isotonic p69 head costs, same as mkp69dp) among heads OUTSIDE the swapped layers.
usage (cwd E-0128, login): python3 code/p73/mkp73hyb.py results/p73"""
import sys, os, json
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
sys.argv = ['mkjoint12', 'results/p52/_calib6.npz', out + '/_scratch']
import mkjoint12 as M, numpy as np
n = M.n; hb = M.hb; FIX = M.QPH * n + 96; menu = [2, 3, 4, 6, 8]; REF = 6998368
Z = np.load('results/p69/costs69.npz'); c = np.maximum(Z['mean'], 0)
for k in range(1, 5): c[:, k] = np.minimum(c[:, k], c[:, k - 1])
by = lambda b: int(sum(hb(int(x)) for x in b) + FIX)
H = np.load('results/p69/dp/bits_H7.npy'); G = np.load('results/p69/dp/bits_HG7.npy')
tot = lambda b: sum(c[h, menu.index(int(b[h]))] for h in range(n))
def hybrid(layers):
    b = H.copy(); sw = np.zeros(n, bool)
    for j in layers: b[j*32:(j+1)*32] = G[j*32:(j+1)*32]; sw[j*32:(j+1)*32] = True
    free = np.where(~sw)[0]
    while by(b) > REF:   # downgrade: min cost increase per byte saved
        best = None
        for h in free:
            i = menu.index(int(b[h]))
            if i == 0: continue
            d = c[h, i-1] - c[h, i]; s = hb(menu[i]) - hb(menu[i-1]); r = d / s
            if best is None or r < best[0]: best = (r, h, i-1)
        b[best[1]] = menu[best[2]]
    while True:           # upgrade while it fits: max cost reduction per byte
        best = None
        for h in free:
            i = menu.index(int(b[h]))
            if i == 4: continue
            s = hb(menu[i+1]) - hb(menu[i])
            if by(b) + s > REF: continue
            r = (c[h, i] - c[h, i+1]) / s
            if best is None or r > best[0]: best = (r, h, i+1)
        if best is None or best[0] <= 0: break
        b[best[1]] = menu[best[2]]
    return b
res = {}
for nm, ly in (('HX1017', range(10, 18)), ('HX0', [0])):
    b = hybrid(ly); np.save(f'{out}/bits_{nm}.npy', b)
    res[nm] = dict(bytes=by(b), rel_ref=by(b)/REF-1, diff_H7=int((b != H).sum()), diff_HG7=int((b != G).sum()), pooled_cost_e6=float(tot(b)*1e6),
                   layer_mean_bits=[float(np.mean(b[j*32:(j+1)*32])) for j in range(24)])
    print(nm, {k: v for k, v in res[nm].items() if k != 'layer_mean_bits'})
res['H7_pooled_e6'] = float(tot(H)*1e6); res['HG7_pooled_e6'] = float(tot(G)*1e6)
print('pooled p69 cost H7 %.1f HG7 %.1f (e-6)' % (res['H7_pooled_e6'], res['HG7_pooled_e6']))
json.dump(res, open(out + '/hyb_check.json', 'w'), indent=1)

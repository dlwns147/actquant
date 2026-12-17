"""E-0128 p73 C: head DP priced at stride 16 + K3 KV on: p69 head costs x ratio(band, width) measured in A (kv16 cell - KV-only cell vs p69 base, 16 heads, 32 windows).
usage (cwd E-0128, login): PYTHONPATH=code python3 code/p73/mkp73dp.py results/p73 ; needs results/p73/ratio_kv16.json from ana_p73a_ratio.py"""
import sys, os, json
out = sys.argv[1]; sys.argv = ['mkjoint12', 'results/p52/_calib6.npz', out + '/_scratch']
import mkjoint12 as M, numpy as np
n = M.n; hb = M.hb; FIX = M.QPH * n + 96; menu = [2, 3, 4, 6, 8]; units = np.array([hb(w) // 128 for w in menu])
by = lambda b: int(sum(hb(int(x)) for x in b) + FIX)
Z = np.load('results/p69/costs69.npz'); c = np.maximum(Z['mean'], 0).reshape(24, 32, 5)
rat = json.load(open(out + '/ratio_kv16.json'))   # {"b": [[w2,w3,w4,w6,w8] per band]}
R = np.array(rat['b']); assert R.shape == (4, 5)
c = (c * R[np.arange(24) // 6][:, None, :]).reshape(768, 5)
for k in range(1, 5): c[:, k] = np.minimum(c[:, k], c[:, k - 1])
res = {}; layer = lambda b: [round(float(np.mean(b[j*32:(j+1)*32])), 2) for j in range(24)]
for tag, ref in {'7': 6998368, '9p09': 9088096}.items():
    bu = (ref - FIX) // 128
    for dec in range(0, 200):
        ch = M.dp(c, np.tile(units, (n, 1)), bu - dec)[0]; b = np.array([menu[x] for x in ch])
        if by(b) <= ref: break
    np.save(f'{out}/bits_HK{tag}.npy', b)
    H = np.load(f'results/p69/dp/bits_H{tag}.npy'); G = np.load(f'results/p69/dp/bits_HG{tag}.npy'); D = np.load(f'results/p52/bits_DB{tag}.npy')
    bandm = lambda x: [round(float(x[i*192:(i+1)*192].mean()), 2) for i in range(4)]
    res['HK' + tag] = dict(bytes=by(b), rel_ref=by(b)/ref-1, diff_H=int((b != H).sum()), diff_HG=int((b != G).sum()), diff_DB=int((b != D).sum()), HG_diff_H=int((G != H).sum()),
        band_mean_width=dict(HK=bandm(b), H=bandm(H), HG=bandm(G), DB=bandm(D)), hist={int(w): int((b == w).sum()) for w in menu},
        width_change_vs_H=dict(up=int((b > H).sum()), down=int((b < H).sum())), width_change_HG_vs_H=dict(up=int((G > H).sum()), down=int((G < H).sum())),
        agree_dir_with_HG=float(np.mean(np.sign(b - H)[G != H] == np.sign(G - H)[G != H])), layer_mean_HK=layer(b), layer_mean_H=layer(H), layer_mean_HG=layer(G))
    print('HK' + tag, json.dumps({k: v for k, v in res['HK' + tag].items() if not k.startswith('layer_mean')}))
json.dump(res, open(out + '/check73.json', 'w'), indent=1)

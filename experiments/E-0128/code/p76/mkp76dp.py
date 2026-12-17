"""E-0128 p76 step 4 (login node, cwd E-0128, OMP_NUM_THREADS=8): head DP from the p76 long-trace head costs (costs76.npz: mean [768, 5] over widths 2,3,4,6,8; NaN = not measured).
Same DP as mkp69dp.py (menu {2,3,4,6,8}, refs 6,998,368 / 9,088,096 = 4.45 / 5.78 bits/value, largest solution <= ref), cost = measured cost clipped >= 0 and isotonic (non-increasing in width, running min from width 2 up).
NaN widths are an error unless --fill: then log-linear interpolation in width between the head's measured neighbours (extrapolation = nearest measured value) and the plan is labelled 'filled'.
Reports width changes vs H7 / HG7 / DB7 by layer and Spearman of the width-2 cost with p69 (WikiText, KV off) and p75 (WikiText, K3).
usage: python3 code/p76/mkp76dp.py <costs76.npz> <outdir> [--fill] [--tag P76]"""
import sys, os, json
args = [x for x in sys.argv[1:] if not x.startswith('--')]; FILL = '--fill' in sys.argv; TAG = sys.argv[sys.argv.index('--tag') + 1] if '--tag' in sys.argv else 'P76'
if '--tag' in sys.argv: args.remove(TAG)
cz, out = args[0], args[1]; os.makedirs(out, exist_ok=True)
sys.argv = ['mkjoint12', 'results/p52/_calib6.npz', out + '/_scratch']
sys.path.insert(0, 'code'); import mkjoint12 as M, numpy as np
sys.path.insert(0, 'code'); import enc128 as E
n = M.n; hb = M.hb; FIX = M.QPH * n + 96
menu = [2, 3, 4, 6, 8]; units = np.array([hb(w) // 128 for w in menu])
Z = np.load(cz); c = np.array(Z['mean'], dtype=float); filled = int(np.isnan(c).sum())
if filled:
    assert FILL, f'{filled} (head, width) costs missing; pass --fill to interpolate'
    for h in range(n):
        ok = ~np.isnan(c[h])
        if ok.all(): continue
        assert ok.any(), f'head {h} has no measured width'
        lw = np.log(np.maximum(c[h, ok], 1e-30)); c[h] = np.exp(np.interp(menu, np.array(menu)[ok], lw))
c = np.maximum(c, 0)
for k in range(1, 5): c[:, k] = np.minimum(c[:, k], c[:, k - 1])
by = lambda b: int(sum(hb(int(x)) for x in b) + FIX); hist = lambda b: {int(w): int((b == w).sum()) for w in sorted(set(b.tolist()))}
old = {'7': 'DB7', '9p09': 'DB9p09'}; res = dict(filled_cells=filled, fill_used=bool(filled))
def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float); rb = np.argsort(np.argsort(b)).astype(float); return float(np.corrcoef(ra, rb)[0, 1])
res['spearman_w2_vs_p69'] = spearman(c[:, 0], np.load('results/p69/costs69.npz')['mean'][:, 0])
if os.path.exists('results/p75/cost_w2.npy'): res['spearman_w2_vs_p75'] = spearman(c[:, 0], np.load('results/p75/cost_w2.npy').reshape(-1)[:n])
for tag, ref in {'7': 6998368, '9p09': 9088096}.items():
    bu = (ref - FIX) // 128
    for dec in range(0, 200):
        ch = M.dp(c, np.tile(units, (n, 1)), bu - dec)[0]; b = np.array([menu[x] for x in ch])
        if by(b) <= ref: break
    nm = f'{TAG}_{tag}'; np.save(f'{out}/bits_{nm}.npy', b)
    cmp = {'H7' if tag == '7' else 'H9p09': f'results/p69/dp/bits_H{tag}.npy', 'HG7' if tag == '7' else 'HG9p09': f'results/p69/dp/bits_HG{tag}.npy', old[tag]: f'results/p52/bits_{old[tag]}.npy'}
    r = dict(bytes=by(b), rel_ref=by(b) / ref - 1, bits_per_value_ratio=by(b) / 128 / 128 / 24 / 32 if False else None, hist=hist(b), pooled_cost_e6=float(sum(c[h, menu.index(int(b[h]))] for h in range(n)) * 1e6), vs={})
    for k, f in cmp.items():
        o = np.load(f); d = (b - o).reshape(24, 32)
        r['vs'][k] = dict(heads_differ=int((b != o).sum()), mean_width_diff_by_layer=[round(float(x), 2) for x in d.mean(1)])
    res[nm] = r; print(nm, json.dumps({k: v for k, v in r.items() if k != 'vs'}), {k: v['heads_differ'] for k, v in r['vs'].items()})
json.dump(res, open(out + f'/check_{TAG}.json', 'w'), indent=1)

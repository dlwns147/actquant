"""E-0128 p9 (b): window-resolved, chunk-measured unit costs (no clipping). usage (container, cwd E-0128): python3 code/mkcosts9.py <units_win.npz> <units.json> <out costs9.npz>
cost[w] = mean over traces with a token in window w of (JSD_unit - JSD_base) (paired per trace), SE = std over those traces / sqrt(n). kv [4,16,3] (widths 4,3,2), st [4,96,6] (widths 32,16,8,6,4,2; 32 = 0)."""
import sys, json
import numpy as np
z = np.load(sys.argv[1]); U = json.load(open(sys.argv[2])); names = [str(n).replace('PLAN_', '').replace('_m1000_s128', '') for n in z['names']]; win = z['win']
ix = {n: i for i, n in enumerate(names)}; base = win[ix['U_base']]            # [4, 40]
kv = np.zeros((4, 16, 3)); kse = np.zeros((4, 16, 3)); st = np.zeros((4, 96, 6)); sse = np.zeros((4, 96, 6)); nv = np.array([(~np.isnan(base[w])).sum() for w in range(4)])
SWi = {16: 1, 8: 2, 6: 3, 4: 4, 2: 5}; KVi = {4: 0, 3: 1, 2: 2}; miss = []
for tag, m in U.items():
    if tag == 'U_base': continue
    if tag not in ix: miss.append(tag); continue
    d = win[ix[tag]] - base                                                    # [4, 40]
    for w in range(4):
        v = d[w][~np.isnan(d[w])]; mu = v.mean(); se = v.std(ddof=1) / np.sqrt(len(v))
        if m['kind'] == 'kv': kv[w, m['u'], KVi[m['w']]] = mu; kse[w, m['u'], KVi[m['w']]] = se
        else: st[w, m['u'], SWi[m['w']]] = mu; sse[w, m['u'], SWi[m['w']]] = se
np.savez(sys.argv[3], kv=kv, kv_se=kse, st=st, st_se=sse, n_valid=nv, base_win=np.nanmean(base, 1)); print('missing', len(miss), 'n_valid', nv.tolist())
for w in range(4):
    a = np.concatenate([kv[w].ravel(), st[w][:, 1:].ravel()]); s = np.concatenate([kse[w].ravel(), sse[w][:, 1:].ravel()])
    print(f'window {w}: units {len(a)}  median SE {np.median(s):.2e}  |delta| < 2 SE: {(np.abs(a) < 2 * s).mean():.2f}  negative: {(a < 0).mean():.2f}  min {a.min():.2e} max {a.max():.2e}')

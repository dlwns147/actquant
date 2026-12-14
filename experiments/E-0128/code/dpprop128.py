"""E-0128 p3d dpprop128: propagation-aware (non-additive) DP over the enc128 groups. CPU, numpy only.
Model: output error energy  J(x) = sum_u w_{layer(u)} c_u(x_u)  +  sum_{u<u'} C_{uu'} d_u(x_u) d_{u'}(x_{u'})   with
  c_u = own error energy of unit u (v1 unit cost, or the p3c closed form), w_l = prod_{m>l} g_m^2 (depth gain of the layers after l; g_m measured by injection, gains.npz 'g' [32]),
  d_u = sqrt(c_u) (signed error amplitude), C = pairwise interaction fitted from the measured pairs (pairs.npz 'C' [112,112], zero = no cross terms).
DP over depth = exact for the w_l part (weights are fixed by g, so the layer-by-layer error recursion e_{l+1} = g_l e_l + own is a weighted sum).
Cross terms: relinearize at the current plan x*: c'_u(o) = w c_u(o) + d_u(o) * sum_{u'} C_{uu'} d_{u'}(x*_{u'}) (u' != u), rerun the 2-D DP (dp128.run), take the pick at a reference cap, repeat n_iter times.
Costs 'kv' [16,3], 'st' [96,6] as in dp128; 'own' arrays come from --costs npz. usage: python3 dpprop128.py --costs v1.npz --gains gains.npz [--pairs pairs.npz] --out DIR [--selftest]"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import enc128 as E, dp128 as D
LT = ['L' if i % 4 != 3 else 'A' for i in range(32)]                                  # Qwen3.5-4B: attention at 3, 7, ..., 31
def layer_of_group():
    """model layer (0..31) of each of the 112 enc128 groups: KV group 2l+k -> 4l+3; state group 4j+g (x[16+...]) -> j-th GDN layer."""
    gdn = [i for i in range(32) if LT[i] == 'L']
    return np.array([4 * (u // 2) + 3 for u in range(16)] + [gdn[(u - 16) // 4] for u in range(16, 112)])
def depth_w(g):
    """w_l = prod_{m>l} g_m^2 (error injected at layer l is multiplied by the later layers' gains)."""
    w = np.ones(32)
    for l in range(30, -1, -1): w[l] = w[l + 1] * g[l + 1] ** 2
    return w
def weighted(ckv, cst, w, lay):
    return ckv * w[lay[:16]][:, None], cst * w[lay[16:]][:, None]
def modeled_J(x, ckv, cst, w, lay, C=None):
    own = np.array([ckv[u, x[u]] for u in range(16)] + [cst[u - 16, x[u]] for u in range(16, 112)]); J = float((own * w[lay]).sum())
    if C is not None: d = np.sqrt(own); J += 0.5 * float(d @ C @ d - (np.diag(C) * d * d).sum())
    return J
def pick_x(r, i): return D.X_of(r, i)
def run(ckv, cst, rank, g, C=None, n_iter=3, ref=(128, 16384)):
    lay = layer_of_group(); w = depth_w(g); wk, ws = weighted(ckv, cst, w, lay)
    r = D.run(wk, ws, rank, None); hist = []
    for it in range(n_iter if C is not None else 0):
        p = D.lookup(r, *ref)
        if not p: break
        x = pick_x(r, p[0]); own = np.array([ckv[u, x[u]] for u in range(16)] + [cst[u - 16, x[u]] for u in range(16, 112)]); d = np.sqrt(own); lin = C @ d - np.diag(C) * d
        ek = np.sqrt(ckv) * lin[:16, None]; es = np.sqrt(cst) * lin[16:, None]
        r = D.run(wk + ek, ws + es, rank, None); hist.append(int(p[0]))
    return r, hist
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--costs'); ap.add_argument('--gains'); ap.add_argument('--pairs'); ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--calib', default=os.path.join(D.RES, 'calib128.npz')); ap.add_argument('--res', default=os.path.join(D.HERE, 'reservation.json')); a = ap.parse_args()
    E.set_ring(a.res); rank = E.load_rank(a.calib); os.makedirs(a.out, exist_ok=True)
    if a.selftest:                                                                   # g = 1 and C = 0 must give the additive front exactly
        rng = np.random.default_rng(0); ckv = rng.random((16, 3)) * np.array([1, 2, 4]); cst = rng.random((96, 6)) * np.array([0, 1, 2, 3, 4, 8])
        r0 = D.run(ckv, cst, rank, None); r1, _ = run(ckv, cst, rank, np.ones(32)); assert np.allclose(r0['cost'], r1['cost']) and (r0['f3'] == r1['f3']).all(); print('selftest ok: g=1, C=0 == additive DP,', len(r0['cost']), 'points'); sys.exit()
    z = np.load(a.costs); g = np.load(a.gains)['g']; C = np.load(a.pairs)['C'] if a.pairs else None
    t0 = time.time(); r, hist = run(z['kv'], z['st'], rank, g, C); np.savez(os.path.join(a.out, 'front.npz'), S=r['S'], b=r['b'], f2=r['f2'], f3=r['f3'], cost=r['cost'])
    json.dump(dict(sec=time.time() - t0, relin_picks=hist, n_front=len(r['cost'])), open(os.path.join(a.out, 'meta.json'), 'w'))
    print('front', len(r['cost']), 'sec', round(time.time() - t0, 2))

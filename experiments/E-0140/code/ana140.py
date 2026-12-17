"""E-0140 analysis (numpy). usage: ana140.py prices   -> arm prices, s_l, DP plans (results/plans/), Read 1 (results/read1.json)
                         ana140.py replay   -> Read 2 paired intervals from the replay cells (results/read2.json)"""
import json, sys, glob, re
import numpy as np
X = '/SSD/actquant_rloop/E-0140'; R_ = '/SSD/actquant_rloop/work/rloop/experiments/E-0140/results'; Z138 = '/SSD/actquant_rloop/E-0138'
D = 128; n = 768
def hb(b): return b * D * D // 8 + 2 * D + (2 * D * D // 32 if b == 2 else 2 * D)
FIX = 8 * (D + D + 8) * n + 96; REF = 6998368; menu = [2, 3, 4, 6, 8]
def dp(cost, units, budget):
    N, Cn = cost.shape; v = np.full(budget + 1, np.inf); v[0] = 0.; back = np.full((N, budget + 1), -1, dtype=np.int8)
    for i in range(N):
        nx = np.full_like(v, np.inf)
        for j in range(Cn):
            u = int(units[j]); t = v[:budget + 1 - u] + cost[i, j]; bt = t < nx[u:]; nx[u:][bt] = t[bt]; back[i, u:][bt] = j
        v = nx
    rem = int(np.argmin(v)); ch = np.empty(N, dtype=np.int64)
    for i in range(N - 1, -1, -1): j = back[i, rem]; ch[i] = j; rem -= int(units[j])
    return ch
by = lambda b: int(sum(hb(int(x)) for x in b) + FIX)
def plan(price):                                            # = E-0138 mkp138.plan (ALPHA is a common scale: irrelevant to the DP)
    cm = 4.6e-4 * price; units = np.array([hb(w) // 128 for w in menu]); bu = (REF - FIX) // 128
    for dec in range(200):
        b = np.array(menu)[dp(cm, units, bu - dec)]
        if by(b) <= REF: return b
    raise RuntimeError('no plan')
def spear(a, b):
    ra = np.argsort(np.argsort(a)).astype(float); rb = np.argsort(np.argsort(b)).astype(float); return float(np.corrcoef(ra, rb)[0, 1])
def cap(names):
    z = [np.load(f'{X}/out/{n_}.npz') for n_ in names]
    ids = sum([list(x['ids']) for x in z], [])
    R = np.concatenate([x['R'] for x in z], 1)                                  # [24 layer, trace, 32, 5]
    tot = {k: sum(x[k] for x in z) for k in ('D', 'e2g', 'rk', 'rq', 'n')}
    return dict(ids=ids, R=R, rms=np.mean([x['rms'] for x in z], 0), **tot)
def gram(c):
    nn = c['n'][:, None]
    s = -0.5 * np.log(c['e2g'] / nn); r = 0.5 * c['rk'] / nn[..., None]; rho = c['rq'] / nn[..., None]
    return rho / np.expm1(2 * (s[..., None] + r))                               # arXiv:2609.30950 Eq. 3 (C = 1, rho kept)
def fd_s(rms, _):
    m = {}
    for sc, pat in ((1, 'fd_?'), (2, 'fd2_*')):
        for f in glob.glob(f'{X}/out/{pat}/PLAN_FD*_m1000_s16.json'):
            g = re.match(r'PLAN_FD(\d+)x(-?\d+)_', f.split('/')[-1]); m[(sc, int(g[1]), int(g[2]))] = json.load(open(f))['whole']
    # pass 1 (fd_?): eta = kappa1 * rms, +-eta and +-eta/2.  pass 2 (fd2_?): +-eta2 (eta2 = 2 eta for layers >= 1, eta/4 for layer 0, which saturated).
    e1 = np.load(f'{X}/sub/eta.npz')['rms']; e2 = np.load(f'{X}/sub/eta2.npz')['rms']
    s = np.zeros(24); chk = []
    for l in range(24):
        pts = {e1[l]: (m[(1, l, 100)] + m[(1, l, -100)]) / 2, e1[l] / 2: (m[(1, l, 50)] + m[(1, l, -50)]) / 2, e2[l]: (m[(2, l, 100)] + m[(2, l, -100)]) / 2}
        et = sorted(pts, reverse=True)
        big, small = (et[0], et[1]) if l else (et[1], et[2])           # primary pair: codec-error scale (layer 0: below saturation)
        sv = {float(e): pts[e] / (32 * 128 * e ** 2) for e in et}
        s[l] = sv[float(big)]
        chk.append(dict(layer=l, eta_over_rms=[float(e / rms[l]) for e in et], jsd=[float(pts[e]) for e in et], s=[float(sv[float(e)]) for e in et],
                        ratio_big_over_half=float(pts[big] / pts[small]), used_eta_over_rms=float(big / rms[l])))
    return s, chk

if sys.argv[1] == 'prices':
    c16 = cap(['cap_long2', 'cap_short2']); c2 = cap(['cap_wt2b'])
    assert len(c16['ids']) == 24 and len(set(c16['ids'])) == 24 and len(c2['ids']) == 32
    R16 = c16['R'].sum(1).reshape(n, 5); R2 = c2['R'].sum(1).reshape(n, 5)
    A = np.load(f'{Z138}/A_wt2.npz')['cost'][:, :5]; C = np.load(f'{Z138}/C_ce24.npz')['cost'][:, :5]
    lay = lambda x: x.reshape(24, 32, -1).sum((1, 2))
    s_adj = lay(A) / lay(R2)
    have_fd = len(glob.glob(f'{X}/out/fd2_*/PLAN_FD*.json')) >= 48
    s_fd, chk = fd_s(c16['rms'], None) if have_fd else (np.ones(24), [])
    G = gram(c16)                                                               # [24, 32, K]
    Gp = np.einsum('lhk,lhwk->lhw', G, c16['D']).reshape(n, 5)
    S = lambda s: np.repeat(s, 32)[:, None]
    price = dict(arm1=S(s_adj) * R16, arm1u=R16, arm3=S(s_adj) * Gp)
    # added 12-18 before any replay score was read: s_l = per-layer MEDIAN of A / R2 (the ratio of sums is pulled down by codec-divergent heads)
    s_med = np.median((A / R2).reshape(24, -1), 1); price.update(arm1m=S(s_med) * R16, arm3m=S(s_med) * Gp)
    if have_fd: price.update(arm2=S(s_fd) * R16, arm4=S(s_fd) * Gp)
    ref = {k: np.load(f'{R_}/plans/bits_{k}.npy') for k in 'ABC'}
    for k in 'ABC': assert by(ref[k]) <= REF
    assert (plan(C) == ref['C']).all(), 'DP does not reproduce C'
    bits = dict(ref)
    for k, p in price.items():
        assert np.isfinite(p).all() and (p > 0).all()
        bits[k] = plan(p); np.save(f'{R_}/plans/bits_{k}.npy', bits[k])
    band = {f'L{lo}-{lo+5}': slice(lo * 32, (lo + 6) * 32) for lo in (0, 6, 12, 18)}
    marg = dict(L0_11=slice(0, 12 * 32), L10_17=slice(10 * 32, 18 * 32), L18_23=slice(18 * 32, n))
    out = dict(s_med=s_med.tolist(), s_adj=s_adj.tolist(), s_fd=s_fd.tolist(), s_spearman_adj_fd=spear(s_adj, s_fd), fd_check=chk, rms=c16['rms'].tolist(),
               monotone_frac_R16=float((np.diff(R16, axis=1) < 0).mean()), arms={})
    for k, b in bits.items():
        e = dict(bytes=by(b), hist={w: int((b == w).sum()) for w in menu}, mean_width={m: float(b[sl].mean()) for m, sl in {**band, **marg}.items()},
                 diff_vs={r: dict(all=int((b != ref[r]).sum()), **{m: int((b[sl] != ref[r][sl]).sum()) for m, sl in {**band, **marg}.items()}) for r in 'ABC'})
        if k in price:
            e['spearman_vs_C'] = {f'w{menu[wi]}': {m: spear(price[k][sl, wi], C[sl, wi]) for m, sl in band.items()} for wi in (0, 1)}
        out['arms'][k] = e
    out['spearman_refs_vs_C'] = {r: {f'w{menu[wi]}': {m: spear(x[sl, wi], C[sl, wi]) for m, sl in band.items()} for wi in (0, 1)} for r, x in (('A', A),)}
    out['diff_between_arms'] = {f'{a}_{b}': int((bits[a] != bits[b]).sum()) for a, b in (('arm1', 'arm3'), ('arm2', 'arm4'), ('arm1', 'arm2'), ('arm1', 'arm1u'), ('B', 'C'), ('A', 'B')) if a in bits and b in bits}
    json.dump(out, open(f'{R_}/read1.json', 'w'), indent=1)
    np.savez(f'{R_}/prices140.npz', R16=R16, R2=R2, Gp=Gp, s_adj=s_adj, s_fd=s_fd)
    print(json.dumps({k: {kk: v[kk] for kk in ('hist', 'mean_width', 'diff_vs')} for k, v in out['arms'].items()}))
    print('diff', out['diff_between_arms'], 'mono', out['monotone_frac_R16'])

if sys.argv[1] == 'replay':
    out = {}
    for sc in ('ret', 'reset'):
        T = {}
        for f in glob.glob(f'{X}/out/{sc}*/PLAN_*_m1000_s16.json'):   # reset cells are split over out/reset and out/reset_all
            d = json.load(open(f)); T[d['tag']] = np.array(d['per_item_whole'])
        if not T: continue
        def pair(a, b):
            d = T[a] - T[b]; se = d.std(ddof=1) / np.sqrt(len(d)); return dict(diff=float(d.mean()), se=float(se), z=float(d.mean() / se) if se > 0 else 0.0, traces_worse=int((d > 0).sum()), n=len(d))
        out[sc] = dict(mean={k: float(v.mean()) for k, v in T.items()}, median={k: float(np.median(v)) for k, v in T.items()}, per_trace={k: v.tolist() for k, v in T.items()},
                       pairs={f'{a}-{b}': pair(a, b) for a in T for b in ('B', 'C') if a in T and b in T and a not in (b, 'F32')},
                       extra={f'{a}-{b}': pair(a, b) for a, b in (('arm3', 'arm1'), ('arm1u', 'arm1'), ('arm2', 'arm1'), ('arm4', 'arm2'), ('arm4', 'arm3')) if a in T and b in T})
    json.dump(out, open(f'{R_}/read2.json', 'w'), indent=1)
    for sc, o in out.items():
        print('==', sc, {k: f'{v:.3e}' for k, v in sorted(o['mean'].items(), key=lambda kv: kv[1])})
        for k, v in {**o['pairs'], **o['extra']}.items(): print(f'{k:12s} {v["diff"]:+.3e} SE {v["se"]:.1e} z {v["z"]:+.1f} worse {v["traces_worse"]}/{v["n"]}')

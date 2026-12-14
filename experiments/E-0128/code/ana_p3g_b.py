"""E-0128 p3g (B): cross terms from the 25 measured pairs -> class coefficients c (I = c d_a d_b, d = sqrt(single cost)) -> relinearized DP (damped best response) per cap vs the additive DP pick.
usage: python3 ana_p3g_b.py <inbox out dir> -> results/p3g/ana_b.json (+ candidate plans)"""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import enc128 as E, dp128 as D, dpprop128 as P
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); R = H + '/results'; out = sys.argv[1]; os.makedirs(out, exist_ok=True)
E.set_ring(H + '/code/reservation.json'); rank = E.load_rank(R + '/calib128.npz'); z = np.load(R + '/costs_v1.npz'); ckv, cst = z['kv'], z['st']
pairs = json.load(open(R + '/p3g/pairs.json')); lay = P.layer_of_group()
def cls(r):
    a, b = r['a'][0], r['b'][0]
    if a < 16 and b < 16: return 'kv_kv_same' if a // 2 == b // 2 else 'kv_kv_diff'
    if a < 16 or b < 16: return 'kv_st'
    return 'st_st_same' if lay[a] == lay[b] else 'st_st_diff'
co = {}
for r in pairs:
    d = np.sqrt(max(r['sa'], 1e-12) * max(r['sb'], 1e-12)); co.setdefault(cls(r), []).append(r['inter'] / d)
cm = {k: float(np.median(v)) for k, v in co.items()}; print({k: (len(v), round(cm[k], 3), [round(x, 2) for x in v]) for k, v in co.items()})
C = np.zeros((112, 112))
for u in range(112):
    for v in range(112):
        if u == v: continue
        if u < 16 and v < 16: k = 'kv_kv_same' if u // 2 == v // 2 else 'kv_kv_diff'
        elif u < 16 or v < 16: k = 'kv_st'
        else: k = 'st_st_same' if lay[u] == lay[v] else 'st_st_diff'
        C[u, v] = cm.get(k, 0.0)
def own(x): return np.array([ckv[u, x[u]] for u in range(16)] + [cst[u - 16, x[u]] for u in range(16, 112)])
def Jmodel(x, Cm): d = np.sqrt(own(x)); return float(own(x).sum() + 0.5 * (d @ Cm @ d))
r0 = D.run(ckv, cst, rank, None); CAPS = [(96, 8192), (128, 16384), (160, 16384), (192, 16384)]; res = dict(class_coef=cm, class_n={k: len(v) for k, v in co.items()}, caps={}); cand = {}
def best_response(cap, L, Cm, n=6):
    p = D.lookup(r0, cap, L); x = D.X_of(r0, p[0]); dbar = np.sqrt(own(x)); seen = [tuple(x)]
    for it in range(n):
        lin = Cm @ dbar - np.diag(Cm) * dbar; ek = np.sqrt(ckv) * lin[:16, None]; es = np.sqrt(cst) * lin[16:, None]
        r = D.run(ckv + ek, cst + es, rank, None); p = D.lookup(r, cap, L)
        if p is None: break
        x = D.X_of(r, p[0]); dbar = 0.5 * dbar + 0.5 * np.sqrt(own(x)); seen.append(tuple(x))
        if seen[-1] == seen[-2]: break
    return x
for cap, L in CAPS:
    p0 = D.lookup(r0, cap, L); x0 = D.X_of(r0, p0[0]); x1 = best_response(cap, L, C)
    # also the "mean-field with Cstate only" upper bound: scale C x2 to see if a stronger coupling would change the pick
    x2 = best_response(cap, L, 2 * C)
    f = lambda x: dict(f2=int(E.f2(x)), f3=int(E.f3(x)), total=float(E.RING + E.up(L) * E.f2(x) + E.f3(x) + E.QRING + E.STAGE), J_add=float(own(x).sum()), J_cross=Jmodel(x, C))
    res['caps'][f'{cap}_{L}'] = dict(additive=f(x0), crossterm=f(x1), n_groups_changed=int((x0 != x1).sum()), n_groups_changed_2xC=int((x0 != x2).sum()), same_plan=bool((x0 == x1).all()), desc_add=D.describe(x0), desc_cross=D.describe(x1))
    print(cap, L, res['caps'][f'{cap}_{L}']['n_groups_changed'], res['caps'][f'{cap}_{L}']['n_groups_changed_2xC'], 'J_cross add/cross', res['caps'][f'{cap}_{L}']['additive']['J_cross'], res['caps'][f'{cap}_{L}']['crossterm']['J_cross'], res['caps'][f'{cap}_{L}']['crossterm']['J_add'] / res['caps'][f'{cap}_{L}']['additive']['J_add'])
    for nm, x in (('add', x0), ('cross', x1), ('cross2', x2)):
        if not (nm != 'add' and (x == x0).all()): json.dump(dict(id=f'cap{cap}_{L}_{nm}', W=E.kv_widths(x), state_bits=E.state_bits(x, rank).tolist(), x=[int(v) for v in x]), open(f'{out}/cap{cap}_{L}_{nm}.json', 'w'))
json.dump(res, open(R + '/p3g/ana_b.json', 'w'), indent=1)

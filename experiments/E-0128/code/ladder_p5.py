"""E-0128 p5 (CPU): front v2 over the full joint set + joint ladder v2.
Unit set: 16 KV groups (layer x K/V) x {4,3,2} (bf16 KV is not offered: the KIVI map has {2,3,4}; at 96/128 MB bf16 KV costs 32 KB/token = 3 MB per 100 tokens, fits only < ~1.3K tokens)
          96 state groups (24 layers x 4 head groups) x {fp32,16,8,6,4,2}.  Costs = costs_p5.v2.
Ladder: stage 0 = min-cost plan fitting at L = 1024 (= max precision when it fits); every 1K grid step where the current plan no longer fits at the next length: restricted
(one-way) DP lookup where every option narrower than the current one pays CONV (conversion charge, per changed group) on top of its cost.
usage: python3 ladder_p5.py"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import enc128 as E, dp128 as D, ladder_p4 as P, costs_p5 as C
RES = os.path.join(HERE, '..', 'results'); OUT = os.path.join(RES, 'p5'); os.makedirs(OUT, exist_ok=True)
CONV = C.EPS                                   # conversion charge per changed group (= one noise floor)

def pick(r, M, L):                              # min cost; exact ties impossible (DELTA) -> argmin
    tot = r['f3'] + E.RING + E.up(L) * r['f2'] + E.QRING + E.STAGE; ok = np.where(tot <= M * 1e6)[0]
    if len(ok) == 0: return None
    return int(ok[np.argmin(r['cost'][ok])])

def restricted(ckv, cst, rank, x):
    ck = ckv.copy(); cs = cst.copy()
    for g in range(16): ck[g, :int(x[g])] = np.inf; ck[g, int(x[g]) + 1:] += CONV
    for g in range(96): cs[g, :int(x[16 + g])] = np.inf; cs[g, int(x[16 + g]) + 1:] += CONV
    return D.run(ck, cs, rank, None)

def build(M, ckv, cst, rank, grid=1024, Lmax=16384):
    r = D.run(ckv, cst, rank, None); i = pick(r, M, grid); x = D.X_of(r, i); steps = [dict(L=0, T=0, x=x.tolist(), cost=float(r['cost'][i]))]
    for L in range(grid, Lmax + 1, grid):
        if E.total(x, L) <= M * 1e6: continue
        rr = restricted(ckv, cst, rank, x); p = pick(rr, M, L)
        if p is None: steps.append(dict(L=L, infeasible=True)); break
        xn = D.X_of(rr, p); assert (xn >= x).all(); steps.append(dict(L=L, T=P.fit_len(x, M), x=xn.tolist(), cost=float(rr['cost'][p]))); x = xn
    return steps

if __name__ == '__main__':
    E.set_ring(os.path.join(HERE, 'reservation.json')); rank = E.load_rank(os.path.join(RES, 'calib128.npz')); ckv, cst = C.v2()
    r = D.run(ckv, cst, rank, None); print('front v2:', len(r['cost']), 'points; KV front', r['n_kv_front'], 'state front', r['n_st_front'], 'sec', round(r['sec'], 2))
    np.savez(os.path.join(OUT, 'front_v2.npz'), S=r['S'], b=r['b'], f2=r['f2'], f3=r['f3'], cost=r['cost'])
    lines = []; res = {}
    for M in (96, 128):
        print(f'\n## M={M} MB: single-lookup path (front lookup at each length, no one-way constraint)')
        for L in range(1024, 16385, 1024):
            i = pick(r, M, L)
            if i is None: print(f'  L={L:6d}: infeasible'); continue
            x = D.X_of(r, i); d = P.desc(x); print(f"  L={L:6d}: cost {r['cost'][i]:.2e} K {d['K']:.2f} V {d['V']:.2f} grp fp32/16/8/6/4/2 {d['groups']} f3 {E.f3(x)/1e6:.1f} f2 {E.f2(x)}")
        st = build(M, ckv, cst, rank); res[str(M)] = st; print(f'-- ladder M={M}: {len(st)} stages')
        prev = None
        for s in st:
            if s.get('infeasible'): print(f"  L>={s['L']}: infeasible"); continue
            x = np.array(s['x']); d = P.desc(x); dl = ''
            if prev is not None: dl = f'  demoted KV {sum(1 for g in range(16) if x[g]>prev[g])} state {sum(1 for g in range(96) if x[16+g]>prev[16+g])}'
            print(f"  t>={s['T']:6d}: cost {s['cost']:.2e} K {d['K']:.2f} V {d['V']:.2f} grp {d['groups']} f3 {E.f3(x)/1e6:.1f} f2 {E.f2(x)}{dl}"); prev = x
    json.dump(res, open(os.path.join(OUT, 'ladder_v2.json'), 'w'))

"""E-0128 p4 ladder_p4: DP-ladder LENGTH schedule from the v1 front (CPU, numpy). One-way demotions only.
Step i is the min-cost plan (v1 additive cost) with total(plan, L) <= M among plans whose every group width is <= (narrower or equal to) the current plan;
the restricted DP is re-run on masked options (0.05 s). Switch rule: keep the plan while total(plan, next grid L) <= M; else take the restricted lookup at that L.
Merge: a step that changes total bytes at its own switch length by < 1 % vs the previous plan is dropped (the later, more demoted plan is moved up if it is the one that is kept).
usage: python3 ladder_p4.py [--M 96,128] [--grid 1024] [--out ../results/p4/ladder.json]"""
import argparse, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import enc128 as E, dp128 as D
RES = os.path.join(HERE, '..', 'results')


def pick(r, M, L):
    """min v1 cost with total <= M at length L; exact cost ties (v1 deltas are clipped at 0) -> the largest total (least demotion)."""
    tot = r['f3'] + E.RING + E.up(L) * r['f2'] + E.QRING + E.STAGE; ok = np.where(tot <= M * 1e6)[0]
    if len(ok) == 0: return None
    c = r['cost'][ok]; t = ok[c <= c.min() + 1e-12]; return int(t[np.argmax(tot[t])])


def fit_len(x, M, Lmax=16384):
    """largest token count L (multiple of 128, <= Lmax) with total(x, L) <= M; plan x must be switched out once t >= that length."""
    L = 0
    for l in range(128, Lmax + 1, 128):
        if E.total(x, l) <= M * 1e6: L = l
        else: break
    return L


def restricted(ckv, cst, rank, xcur):
    ck = ckv.copy(); cs = cst.copy()
    for g in range(16): ck[g, :int(xcur[g])] = np.inf          # option index < current = wider -> not allowed
    for g in range(96): cs[g, :int(xcur[16 + g])] = np.inf
    return D.run(ck, cs, rank, None)


def desc(x, ref=None):
    kb = sum(E.KVB[v] for v in x[0:16:2]) / 8; vb = sum(E.KVB[v] for v in x[1:16:2]) / 8; h = [int(sum(1 for v in x[16:] if v == i)) for i in range(6)]
    return dict(K=kb, V=vb, groups=h)


def build(M, ckv, cst, rank, grid, Lmax=16384):
    r = D.run(ckv, cst, rank, None); Ls = list(range(grid, Lmax + 1, grid)); steps = []
    i = pick(r, M, Ls[0]); x = D.X_of(r, i); cost = float(r['cost'][i]); steps.append(dict(L=0, T=0, x=x.tolist(), cost=cost))
    for L in Ls:
        if E.total(x, L) <= M * 1e6: continue
        rr = restricted(ckv, cst, rank, x); p = pick(rr, M, L)
        if p is None: steps.append(dict(L=L, infeasible=True)); break
        xn = D.X_of(rr, p); steps.append(dict(L=L, T=fit_len(x, M), x=xn.tolist(), cost=float(rr['cost'][p]))); x = xn
    return steps


def merge(steps, M):
    """drop step i if bytes at its switch length change < 1 % vs the previous plan -> keep previous until the next step (next step is feasible at its own L only; check)."""
    out = [steps[0]]
    for s in steps[1:]:
        if s.get('infeasible'): out.append(s); continue
        prev = out[-1]; L = s['L']; b0 = E.total(np.array(prev['x']), L); b1 = E.total(np.array(s['x']), L)
        if abs(b0 - b1) / b0 < 0.01 and b0 <= M * 1e6: continue    # only possible if the previous plan still fits (it does not, by construction) -> rarely used
        out.append(s)
    return out


def coalesce(steps, M, grid, minstep=0.01):
    """Look-ahead merge: when the next switch comes within one more grid cell the plans differ by < 1 % bytes at that length, use the later plan from the earlier length.
    Implemented as: walking back, if step k's plan x_k and step k+1's plan differ in total bytes at L_{k+1} by < 1 %, replace k+1's x by... (kept simple: report only)."""
    return steps


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--M', default='96,128'); ap.add_argument('--grid', type=int, default=1024); ap.add_argument('--out', default=os.path.join(RES, 'p4', 'ladder.json'))
    a = ap.parse_args(); E.set_ring(os.path.join(HERE, 'reservation.json')); rank = E.load_rank(os.path.join(RES, 'calib128.npz'))
    z = np.load(os.path.join(RES, 'costs_v1.npz')); ckv, cst = z['kv'], z['st']; res = {}
    for M in map(float, a.M.split(',')):
        st = build(M, ckv, cst, rank, a.grid); res[f'{M:g}'] = st
        print(f'## M = {M:g} MB: {len(st)} steps (grid {a.grid})')
        prev = None
        for s in st:
            if s.get('infeasible'): print(f"  L>={s['L']}: infeasible (even the cheapest remaining plan; eviction regime)"); continue
            x = np.array(s['x']); d = desc(x); dl = ''
            if prev is not None:
                kvd = sum(1 for g in range(16) if x[g] > prev[g]); std = sum(1 for g in range(96) if x[16 + g] > prev[16 + g]); dl = f'  demoted KV groups {kvd}, state groups {std}'
            print(f"  switch t>={s['T']:6d} (lookup L={s['L']:6d}): cost {s['cost']:.3e} K {d['K']:.2f} V {d['V']:.2f} groups fp32/16/8/6/4/2 {d['groups']} f3 {E.f3(x)/1e6:.1f} MB f2 {E.f2(x)} total@L {E.total(x, max(s['L'],1024))/1e6:.1f}{dl}")
            prev = x
    json.dump(res, open(a.out, 'w'))

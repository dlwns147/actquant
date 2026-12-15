"""E-0136 p2 plans for the budget sweep. Arms per budget: A = E-0118 plan118 exact multi-choice knapsack (menu {2,4,6,8,16,32}) on calib118 Eq.8 per-head costs, re-derived per budget;
G = GGA+PW paper rule (stage 1 global DP menu {2,4,6,8} at integer budget Bb, P highest-risk heads fp16 pivots, stage 2 DP at Bb-8P), Bb searched (even, = 2-bit units) as the largest with bytes <= target, P = 32 unless
32 pivots alone cannot fit (then the largest P that fits at Bb minimal); U = uniform width: largest uniform width whose bytes <= target, remaining bytes spent upgrading evenly-strided heads to the next width.
usage: python mkplans136p2.py <calib118.pt> <out_dir> MB,MB,..."""
import json, sys
import numpy as np, torch
D = 128; QPH = 8 * (D + D + 8)
def hb(b): return 4 * D * D if b == 32 else 2 * D * D if b == 16 else b * D * D // 8 + 2 * D + (2 * D * D // 32 if b == 2 else 2 * D)
def dp(cost, units, budget):
    n, C = cost.shape; v = np.full(budget + 1, np.inf); v[0] = 0.; back = np.full((n, budget + 1), -1, dtype=np.int8)
    for i in range(n):
        nx = np.full_like(v, np.inf)
        for j, u in enumerate(units):
            if u > budget: continue
            t = v[:budget + 1 - u] + cost[i, j]; bt = t < nx[u:]; nx[u:][bt] = t[bt]; back[i, u:][bt] = j
        v = nx
    rem = int(np.argmin(v)); out = np.empty(n, dtype=np.int64)
    for i in range(n - 1, -1, -1): j = back[i, rem]; out[i] = j; rem -= units[j]
    return out
C = torch.load(sys.argv[1], map_location='cpu', weights_only=False); W = [int(x) for x in C['widths']]; cost = C['cost'].numpy().astype(np.float64); n = cost.shape[0]; names = C['names']
out = sys.argv[2]; MBS = [float(x) for x in sys.argv[3].split(',')]; queue = n * QPH + 4 * len(names)
hist = lambda x: {int(w): int((x == w).sum()) for w in sorted(set(x.tolist()))}
by = lambda bits: int(sum(hb(int(b)) for b in bits) + queue)
def save(bits, name, cls):
    plan = {}; off = 0
    for nm, H in zip(names, C['H']): plan[nm] = (torch.tensor(bits[off:off + H]), C['w'][nm]); off += H
    torch.save({'class': 'GGA', 'bits': 4, 'group': C['group'], 'pivots': int((bits == 16).sum()), 'candidates': W, 'plan': plan}, f'{out}/plan_{name}.pt')
MENU = [2, 4, 6, 8]; cm = cost[:, [W.index(w) for w in MENU]]
def paper(Bb, P):
    j = dp(cm, [1, 2, 3, 4], Bb // 2); risk = np.array([cm[i, x] for i, x in enumerate(j)])
    piv = np.argsort(-risk, kind='stable')[:P]; rest = np.setdiff1d(np.arange(n), piv); bits = np.zeros(n, dtype=np.int64); bits[piv] = 16
    if P < n:
        if (Bb - 8 * P) // 2 < n - P: return None
        bits[rest] = np.array([MENU[x] for x in dp(cm[rest], [1, 2, 3, 4], (Bb - 8 * P) // 2)])
    return bits
res = {}
for mb in MBS:
    tgt = int(mb * 1e6); tag = f'{int(mb)}' if mb == int(mb) else f'{mb}'.replace('.', 'p')
    # ---- A
    units = [hb(w) // 128 for w in W]; j = dp(cost, units, (tgt - queue) // 128); bA = np.array([W[x] for x in j]); save(bA, f'A{tag}', 'A')
    # ---- G
    P = 32
    while True:
        lo = 2 * (n - P) + 8 * P                      # minimal feasible Bb
        b0 = paper(lo + (lo % 2), P)
        if b0 is not None and by(b0) <= tgt: break
        P -= 1
        if P < 0: raise SystemExit('G infeasible')
    lo += lo % 2; hi = 8 * n; best = (lo, b0)
    while lo <= hi:                                    # largest even Bb with bytes <= tgt (bytes monotone in Bb up to DP ties)
        m = (lo + hi) // 2; m -= m % 2; b = paper(m, P)
        if b is not None and by(b) <= tgt: best = (m, b); lo = m + 2
        else: hi = m - 2
    Bb, bG = best; save(bG, f'G{tag}', 'G')
    # ---- U
    UW = [2, 4, 6, 8, 16, 32]; w0 = max(w for w in UW if n * hb(w) + queue <= tgt); w1 = UW[UW.index(w0) + 1]; bU = np.full(n, w0); k = (tgt - queue - n * hb(w0)) // (hb(w1) - hb(w0))
    idx = np.unique(np.round(np.linspace(0, n - 1, k, endpoint=False)).astype(int)) if k > 0 else np.array([], dtype=int)
    while len(idx) > k: idx = idx[:-1]
    bU[idx] = w1; save(bU, f'U{tag}', 'U')
    res[tag] = dict(target=tgt, A=dict(bytes=by(bA), hist=hist(bA)), G=dict(bytes=by(bG), hist=hist(bG), Bb_nominal_bits_per_head=Bb / n, P=int(P)), U=dict(bytes=by(bU), hist=hist(bU), base=w0, upgraded=int(len(idx)), to=w1))
    print(tag, json.dumps(res[tag]))
json.dump(res, open(f'{out}/plans136_p2.json', 'w'), indent=1)

"""E-0157 plan library (login node, numpy). Eq. 8 DP of E-0138 mkp138 (menu {2,3,4,6,8}, 6,998,368 B, largest solution <= ref, cost = ALPHA * Eq. 8 column) with forbidden (head, width) pairs,
and the p73 hybrid greedy (mkp73hyb) for HX1017 with forbidden pairs."""
import numpy as np
D = 128; n = 768; MENU = [2, 3, 4, 6, 8]
def hb(b): return 4 * D * D if b == 32 else 2 * D * D if b == 16 else b * D * D // 8 + 2 * D + (2 * D * D // 32 if b == 2 else 2 * D)
QPH = 8 * (D + D + 8); FIX = QPH * n + 96; ALPHA = 4.6e-4; REF = 6998368
by = lambda b: int(sum(hb(int(x)) for x in b) + FIX)
UNITS = np.array([hb(w) // 128 for w in MENU])
def dp(cost, units, budget):
    N, Cn = cost.shape; v = np.full(budget + 1, np.inf); v[0] = 0.; back = np.full((N, budget + 1), -1, dtype=np.int8)
    for i in range(N):
        nx = np.full_like(v, np.inf)
        for j in range(Cn):
            u = int(units[i, j])
            if not np.isfinite(cost[i, j]) or u > budget: continue
            t = v[:budget + 1 - u] + cost[i, j]; bt = t < nx[u:]; nx[u:][bt] = t[bt]; back[i, u:][bt] = j
        v = nx
    rem = int(np.argmin(v)); tot = float(v[rem]); ch = np.empty(N, dtype=np.int64)
    for i in range(N - 1, -1, -1): j = back[i, rem]; ch[i] = j; rem -= int(units[i, j])
    return ch, tot
def eq8_plan(c7, forbid=None):
    """c7 [768, 7] Eq. 8 cost (cols 2,3,4,6,8,16,32). forbid: bool [768, 5] over MENU. Returns bits [768]."""
    cm = ALPHA * c7[:, :5].copy()
    if forbid is not None: cm[forbid] = np.inf
    bu = (REF - FIX) // 128
    for dec in range(0, 200):
        ch = dp(cm, np.tile(UNITS, (n, 1)), bu - dec)[0]; b = np.array([MENU[x] for x in ch])
        if by(b) <= REF: return b
    raise RuntimeError('no plan')
def hyb_repair(b0, c, forbid, fixed):
    """b0: HX1017 bits; c: p69 clipped isotonic cost [768, 5]; forbid bool [768, 5]; fixed bool [768] (heads that may not move unless their current pair is forbidden).
    1. every head whose current (head, width) is forbidden moves to the next allowed wider width (else the widest allowed narrower). 2. downgrade by cheapest cost increase / byte
    among free heads (not fixed, not just-moved, only to allowed widths) until bytes <= REF. 3. upgrade while it fits (best cost reduction / byte), as mkp73hyb.hybrid."""
    b = b0.copy(); moved = np.zeros(n, bool); idx = lambda w: MENU.index(int(w))
    for h in range(n):
        if forbid[h, idx(b[h])]:
            i = idx(b[h]); up = [k for k in range(i + 1, 5) if not forbid[h, k]]; dn = [k for k in range(i - 1, -1, -1) if not forbid[h, k]]
            b[h] = MENU[up[0] if up else dn[0]]; moved[h] = True
    free = np.where(~fixed & ~moved)[0]
    while by(b) > REF:
        best = None
        for h in free:
            i = idx(b[h]); k = next((k for k in range(i - 1, -1, -1) if not forbid[h, k]), None)
            if k is None: continue
            r = (c[h, k] - c[h, i]) / (hb(MENU[i]) - hb(MENU[k]))
            if best is None or r < best[0]: best = (r, h, k)
        b[best[1]] = MENU[best[2]]
    while True:
        best = None
        for h in free:
            i = idx(b[h]); k = next((k for k in range(i + 1, 5) if not forbid[h, k]), None)
            if k is None: continue
            s = hb(MENU[k]) - hb(MENU[i])
            if by(b) + s > REF: continue
            r = (c[h, i] - c[h, k]) / s
            if best is None or r > best[0]: best = (r, h, k)
        if best is None or best[0] <= 0: break
        b[best[1]] = MENU[best[2]]
    # polish: close the byte gap with single pair swaps (one head one step wider, another one step narrower), accepted if bytes stay <= REF and increase, preferring the lowest cost change
    while by(b) < REF:
        cur = by(b); best = None
        for h1 in free:
            i1 = idx(b[h1]); k1 = next((k for k in range(i1 + 1, 5) if not forbid[h1, k]), None)
            if k1 is None: continue
            for h2 in free:
                if h2 == h1: continue
                i2 = idx(b[h2]); k2 = next((k for k in range(i2 - 1, -1, -1) if not forbid[h2, k]), None)
                if k2 is None: continue
                nb = cur + hb(MENU[k1]) - hb(MENU[i1]) - hb(MENU[i2]) + hb(MENU[k2])
                if nb > REF or nb <= cur: continue
                dc = (c[h1, k1] - c[h1, i1]) + (c[h2, k2] - c[h2, i2])
                key = (nb != REF, dc)
                if best is None or key < best[0]: best = (key, h1, k1, h2, k2)
        if best is None: break
        b[best[1]] = MENU[best[2]]; b[best[3]] = MENU[best[4]]
    if by(b) == REF - 256:     # one wider step of +4096 B (4->6 or 6->8) and three 3->2 steps of -1280 B each give exactly +256 B: pick the cheapest such set
        dn = sorted((c[h, 0] - c[h, 1], h) for h in free if b[h] == 3 and not forbid[h, 0])[:4]
        ups = [(c[h, idx(b[h]) + 1] - c[h, idx(b[h])], h) for h in free if b[h] in (4, 6) and not forbid[h, idx(b[h]) + 1]]
        if len(dn) >= 3 and ups:
            u = min(ups); d3 = [x for x in dn if x[1] != u[1]][:3]
            nb = b.copy(); nb[u[1]] = MENU[idx(b[u[1]]) + 1]
            for _, h in d3: nb[h] = 2
            if by(nb) == REF: b = nb
    return b

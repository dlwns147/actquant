"""E-0160 p1 step 4: does a common cap with the Eq. 8 DP exist at 5.79 / 6.4375 / 6.9375 bits per value? Same dp / byte formula as E-0156 mkplans156.py (CPU, seconds): largest DP plan (menu {2,3,4,6,8,16}) with E-0128 bytes <= cap,
for each cap; nothing saved except this json. Cost table: E-0156 plans/calib152.npz (clean 2K Eq. 8 costs)."""
import json, numpy as np
D = 128; QPH = 8 * (D + D + 8); n = 768; FIX = QPH * n + 96; NVAL = n * D * D
def hb(b): return 4 * D * D if b == 32 else 2 * D * D if b == 16 else b * D * D // 8 + 2 * D + (2 * D * D // 32 if b == 2 else 2 * D)
by = lambda b: int(sum(hb(int(x)) for x in b) + FIX)
def dp(cost, units, budget):
    N, C = cost.shape; v = np.full(budget + 1, np.inf); v[0] = 0.; back = np.full((N, budget + 1), -1, dtype=np.int8)
    for i in range(N):
        nx = np.full_like(v, np.inf)
        for j, u in enumerate(units):
            if u > budget: continue
            t = v[:budget + 1 - u] + cost[i, j]; bt = t < nx[u:]; nx[u:][bt] = t[bt]; back[i, u:][bt] = j
        v = nx
    rem = int(np.argmin(v)); out = np.empty(N, dtype=np.int64)
    for i in range(N - 1, -1, -1): j = back[i, rem]; out[i] = j; rem -= units[j]
    return out
Z = np.load('/SSD/actquant_rloop/E-0156/plans/calib152.npz'); W = [int(x) for x in Z['widths']]; c = Z['cost'].astype(float); col = {w: i for i, w in enumerate(W)}
MENU = [2, 3, 4, 6, 8, 16]; cm = c[:, [col[w] for w in MENU]]; units = np.array([hb(w) // 128 for w in MENU])
out = {}
for name, cap in (('5.7908_STEP579', 9108064), ('6.4375_PACE_fp16_scales', 10125312), ('6.9375_PACE_fp32_scales', 10911744), ('6.44_cap_of_p3', 10129244)):
    for dec in range(0, 200):
        ch = dp(cm, units, (cap - FIX) // 128 - dec); b = np.array([MENU[x] for x in ch])
        if by(b) <= cap: break
    out[name] = dict(cap_B=cap, plan_B=by(b), slack_B=cap - by(b), bits_per_value=by(b) * 8 / NVAL, hist={int(w): int((b == w).sum()) for w in sorted(set(b.tolist()))}, eq8_cost=float(sum(c[h, col[int(b[h])]] for h in range(n))))
    print(name, json.dumps(out[name]), flush=True)
json.dump(out, open('/SSD/actquant_rloop/E-0160/results/capdp.json', 'w'), indent=1)

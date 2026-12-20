"""E-0177 p1: Eq. 8 DP plan at the PACE fp32-scale cap 10,911,744 B (same dp / byte formula / cost table as E-0160 capdp.py and E-0156 mkplanpt156.py) -> plan_DP1091.pt (engine plan format; w copied from plan_DP579.pt, as E-0156 copies w from plan_STEP4p32). Prints the ledger. usage: python mkdp1091.py <outdir>"""
import sys, json, hashlib, numpy as np, torch
out = sys.argv[1]; D = 128; QPH = 8 * (D + D + 8); n = 768; FIX = QPH * n + 96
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
    rem = int(np.argmin(v)); o = np.empty(N, dtype=np.int64)
    for i in range(N - 1, -1, -1): j = back[i, rem]; o[i] = j; rem -= units[j]
    return o
Z = np.load('/SSD/actquant_rloop/E-0156/plans/calib152.npz'); W = [int(x) for x in Z['widths']]; c = Z['cost'].astype(float); col = {w: i for i, w in enumerate(W)}
MENU = [2, 3, 4, 6, 8, 16]; cm = c[:, [col[w] for w in MENU]]; units = np.array([hb(w) // 128 for w in MENU]); cap = 10911744
for dec in range(0, 200):
    ch = dp(cm, units, (cap - FIX) // 128 - dec); b = np.array([MENU[x] for x in ch])
    if by(b) <= cap: break
S = torch.load('/SSD/actquant_rloop/E-0164/plans/plan_DP579.pt', map_location='cpu', weights_only=False); keys = sorted(S['plan'])
off = 0; plan = {}
for k in keys:
    H = S['plan'][k][0].shape[0]; plan[k] = (torch.from_numpy(b[off:off + H]).long(), S['plan'][k][1].clone()); off += H
assert off == 768
f = f'{out}/plan_DP1091.pt'; torch.save({'class': 'GGA', 'bits': 4, 'group': 32, 'pivots': int((b == 16).sum()), 'candidates': [2, 3, 4, 6, 8, 16, 32], 'plan': plan}, f)
np.save(f'{out}/bits_DP1091.npy', b)
r = dict(file=f, cap=cap, bytes=by(b), slack=cap - by(b), hist={int(w): int((b == w).sum()) for w in sorted(set(b.tolist()))}, sha256=hashlib.sha256(open(f, 'rb').read()).hexdigest())
# ledger of the other plans, same formula
for nm in ('DP579', 'STEP579', 'GGA579'):
    P = torch.load(f'/SSD/actquant_rloop/E-0164/plans/plan_{nm}.pt', map_location='cpu', weights_only=False); bb = np.concatenate([P['plan'][k][0].numpy() for k in sorted(P['plan'])]); r[nm] = dict(bytes=by(bb), hist={int(w): int((bb == w).sum()) for w in sorted(set(bb.tolist()))})
print(json.dumps(r))

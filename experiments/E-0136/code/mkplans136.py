"""E-0136 G arm: GGA+PW (arXiv:2610.39931 Sec. 4.2.3 / App. B.2) allocation rule on the calib118 Eq.-8 head costs, at the 3 byte budgets.
Rule (paper): stage 1 = global DP over all heads, menu {2,4,6,8}, integer budget b*|U| -> residual risk per head; pivots = the P heads with the highest stage-1 risk, stored fp16;
stage 2 = DP over the remaining heads, menu {2,4,6,8}, integer width budget b*|U| - 8*P (the repo's calib: 4*768 - 8*32 = 2816). Paper: b in {4,5,6}, P = 32 always.
At b = 4 this reproduces experiments/E-0067 gga_plan.pt (checked below). 20 / 30 MB cannot be reached with P = 32 and widths <= 8 (max 15.1 MB): EXTENSION (not in the paper):
 pivots fp16 with P = smallest count that lets the byte budget be spent (all other heads at 8 bit), stage 2 DP exact in bytes; if even all-fp16 is short (30 MB), the highest-risk pivots become fp32.
usage: python mkplans136.py <calib118.pt> <gga_plan.pt (E-0067)> <out_dir>"""
import json, sys
import numpy as np, torch
D = 128; QPH = 8 * (D + D + 8)
def hb(b): return 4 * D * D if b == 32 else 2 * D * D if b == 16 else b * D * D // 8 + 2 * D + (2 * D * D // 32 if b == 2 else 2 * D)
def dp(cost, units, budget, exact=False):
    n, C = cost.shape; v = np.full(budget + 1, np.inf); v[0] = 0.; back = np.full((n, budget + 1), -1, dtype=np.int8)
    for i in range(n):
        nx = np.full_like(v, np.inf)
        for j, u in enumerate(units):
            if u > budget: continue
            t = v[:budget + 1 - u] + cost[i, j]; bt = t < nx[u:]; nx[u:][bt] = t[bt]; back[i, u:][bt] = j
        v = nx
    rem = int(np.argmin(v)) if not exact else budget; out = np.empty(n, dtype=np.int64)
    for i in range(n - 1, -1, -1): j = back[i, rem]; out[i] = j; rem -= units[j]
    return out
C = torch.load(sys.argv[1], map_location='cpu', weights_only=False); W = [int(x) for x in C['widths']]; cost = C['cost'].numpy().astype(np.float64); n = cost.shape[0]
names = C['names']; col = {w: W.index(w) for w in W}; MENU = [2, 4, 6, 8]; cm = cost[:, [col[w] for w in MENU]]
queue = n * QPH + 4 * len(names)
def stage1(b):
    j = dp(cm, [1, 2, 3, 4], b * n // 2 * 1 if False else (b * n) // 2)                  # unit = 2 bits: widths 2,4,6,8 -> 1,2,3,4 units
    return np.array([MENU[x] for x in j]), np.array([cm[i, x] for i, x in enumerate(j)])
def stage2(rest, Bint):
    sub = cm[rest]; j = dp(sub, [1, 2, 3, 4], Bint // 2); return np.array([MENU[x] for x in j])
def build(bits, P_idx, P16, tgt):
    bw = bits.copy(); return bw
def save(bits, name, out):
    plan = {}; off = 0
    for nm, H in zip(names, C['H']): plan[nm] = (torch.tensor(bits[off:off + H]), C['w'][nm]); off += H
    torch.save({'class': 'GGA', 'bits': 4, 'group': C['group'], 'pivots': int((bits == 16).sum()), 'candidates': W, 'plan': plan}, f'{out}/plan_{name}.pt')
out = sys.argv[3]; res = {}
# ---- paper rule at b = 4 (P = 32) and check vs E-0067 plan
def paper(b, P=32):
    b1, risk = stage1(b); piv = np.argsort(-risk, kind='stable')[:P]; rest = np.setdiff1d(np.arange(n), piv)
    bits = np.zeros(n, dtype=np.int64); bits[piv] = 16; bits[rest] = stage2(rest, b * n - 8 * P); return bits, piv
bits4, piv4 = paper(4)
ref = torch.load(sys.argv[2], map_location='cpu', weights_only=False); rb = torch.cat([ref['plan'][k][0] for k in names]).numpy()
agree = float((rb == bits4).mean()); hist = lambda x: {int(w): int((x == w).sum()) for w in np.unique(x)}
print('b=4 reproduction: heads equal to E-0067 plan', agree, 'hist mine', hist(bits4), 'hist E-0067', hist(rb), 'pivot sets equal', set(np.where(rb == 16)[0]) == set(piv4))
by = lambda b: sum(hb(int(x)) for x in b) + queue
res['G9'] = dict(bytes=by(rb), hist=hist(rb), source='E-0067 gga_plan.pt (paper rule b=4, P=32)', my_reproduction=dict(agree=agree, hist=hist(bits4), bytes=by(bits4)))
torch.save(ref, f'{out}/plan_G9.pt')
# ---- extension to 20 / 30 MB
b8, risk8 = stage1(8)
for mb in (20, 30):
    tgt = int(mb * 1e6); order = np.argsort(-risk8, kind='stable')
    P = next(p for p in range(0, n + 1) if p * hb(16) + (n - p) * hb(8) + queue >= tgt) if n * hb(16) + queue >= tgt else n
    bits = np.zeros(n, dtype=np.int64); piv = order[:P]; rest = np.setdiff1d(np.arange(n), piv); bits[piv] = 16
    hbud = tgt - queue - P * hb(16)
    if len(rest):
        units = [hb(w) // 128 for w in MENU]; assert all(hb(w) % 128 == 0 for w in MENU)
        j = dp(cm[rest], units, hbud // 128); bits[rest] = np.array([MENU[x] for x in j])
    if P == n:                                                                          # all fp16 and still short: upgrade highest-risk pivots to fp32
        k = (tgt - queue - n * hb(16)) // (hb(32) - hb(16)); bits[order[:k]] = 32
    res[f'G{mb}'] = dict(bytes=by(bits), target=tgt, hist=hist(bits), P_fp16_or_more=int(P)); save(bits, f'G{mb}', out)
json.dump(res, open(f'{out}/plans136_G.json', 'w'), indent=1); print(json.dumps(res, indent=1))

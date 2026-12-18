"""E-0146 p1 step 1: screened 7 MB Eq. 8 plan (clean s0 costs from E-0144, DP as plan144.py; the four divergent heads (19,14) (19,15) (22,16) (22,17) restricted to widths >= 4)
and the ONE nominated 2<->4 exchange (rule below, calibration data only). Writes results/pair.json, plan_A.pt, plan_B.pt (/SSD/actquant_rloop/E-0146/plans)."""
import sys, os, json
import numpy as np, torch
sys.argv = ['x']
D = 128
def hb(b): return 4 * D * D if b == 32 else 2 * D * D if b == 16 else b * D * D // 8 + 2 * D + (2 * D * D // 32 if b == 2 else 2 * D)
def dp(cost, units, budget):
    N, Cn = cost.shape; v = np.full(budget + 1, np.inf); v[0] = 0.; back = np.full((N, budget + 1), -1, dtype=np.int8)
    for i in range(N):
        nx = np.full_like(v, np.inf)
        for j in range(Cn):
            u = int(units[i, j])
            if not np.isfinite(cost[i, j]) or u > budget: continue
            t = v[:budget + 1 - u] + cost[i, j]; bt = t < nx[u:]; nx[u:][bt] = t[bt]; back[i, u:][bt] = j
        v = nx
    rem = int(np.argmin(v)); ch = np.empty(N, dtype=np.int64)
    for i in range(N - 1, -1, -1): j = back[i, rem]; ch[i] = j; rem -= int(units[i, j])
    return ch
E44 = '/SSD/actquant_rloop/work/rloop/experiments/E-0144/results'; OUT = '/SSD/actquant_rloop/E-0146/plans'
MENU = [2, 3, 4, 6, 8]; REF = 6998368; ALPHA = 4.6e-4; WID = [2, 3, 4, 6, 8, 16, 32]
FLAG = [(19, 14), (19, 15), (22, 16), (22, 17)]; fl = [l * 32 + h for l, h in FLAG]
c = np.load(f'{E44}/costs.npz')['clean_s0'].astype(np.float64); n = c.shape[0]; FIX = 2112 * n + 96
cm = ALPHA * c[:, [WID.index(w) for w in MENU]]; units = np.array([hb(w) // 128 for w in MENU])
bytes_ = lambda b: int(sum(hb(int(x)) for x in b) + FIX)
def solve(cm):
    for dec in range(80):
        ch = dp(cm, np.tile(units, (n, 1)), (REF - FIX) // 128 - dec); b = np.array([MENU[x] for x in ch])
        if bytes_(b) <= REF: return b
base = solve(cm)
cs = cm.copy(); cs[fl, :MENU.index(4)] = np.inf          # screen: widths < 4 removed for the flagged heads
A = solve(cs)
assert (np.load(f'{E44}/plans/bits_clean_s0.npy') == base).all()
assert (A[fl] >= 4).all()
# nomination rule (fixed before any trace): scan heads in (layer, head) order; i = first 2-bit head of A, j = first 4-bit head of A; neither is a flagged unit
# (flagged units stay at their screened widths, so the pair passes the screen in both assignments). Exchange: i 2->4, j 4->2 (equal shape, equal packed bytes).
i = next(k for k in range(n) if A[k] == 2 and k not in fl); j = next(k for k in range(n) if A[k] == 4 and k not in fl)
B = A.copy(); B[i], B[j] = 4, 2
assert bytes_(A) == bytes_(B) <= REF and (A != B).sum() == 2 and (B[fl] >= 4).all()
C118 = torch.load('/SSD/actquant_rloop/E-0118/calib118.pt', map_location='cpu', weights_only=False)
def save(b, fn):
    plan = {}; off = 0
    for nm, H in zip(C118['names'], C118['H']): plan[nm] = (torch.tensor(b[off:off + H]), C118['w'][nm]); off += H
    torch.save({'class': 'GGA', 'bits': 4, 'group': C118['group'], 'pivots': 0, 'candidates': [int(x) for x in C118['widths']], 'plan': plan}, fn)
save(A, f'{OUT}/plan_A.pt'); save(B, f'{OUT}/plan_B.pt'); np.save(f'{OUT}/bits_A.npy', A); np.save(f'{OUT}/bits_B.npy', B)
ix = lambda k: dict(flat=int(k), layer=int(k // 32), head=int(k % 32), cost_by_width={w: float(cm[k, MENU.index(w)]) for w in (2, 4)})
res = dict(rule="screened plan A = DP over clean-s0 Eq. 8 costs (E-0144), menu {2,3,4,6,8}, 7.00 MB budget 6,998,368 B, flagged heads (19,14),(19,15),(22,16),(22,17) restricted to >=4 bit; "
           "scan heads in (layer, head) order; i = first 2-bit head of A, j = first 4-bit head of A, neither flagged; exchange i 2->4 and j 4->2; screen = flagged units keep their screened widths in A and B",
           anchor_bits_hist={int(w): int((A == w).sum()) for w in MENU}, bytes_A=bytes_(A), bytes_B=bytes_(B), ref_bytes=REF, A_vs_unscreened_clean_s0_heads_differ=int((A != base).sum()),
           head_up_2to4=ix(i), head_down_4to2=ix(j), eq8_cost_delta_B_minus_A=float(cm[i, MENU.index(4)] - cm[i, MENU.index(2)] + cm[j, MENU.index(2)] - cm[j, MENU.index(4)]),
           flagged_widths_in_A={f'{l},{h}': int(A[l * 32 + h]) for l, h in FLAG}, heads_differ_A_B=int((A != B).sum()))
os.makedirs('/SSD/actquant_rloop/work/rloop/experiments/E-0146/results', exist_ok=True)
json.dump(res, open('/SSD/actquant_rloop/work/rloop/experiments/E-0146/results/pair.json', 'w'), indent=1); print(json.dumps(res, indent=1))

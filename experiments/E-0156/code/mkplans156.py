"""E-0156 p1 stage 1 steps 1-2 (bytes by formula, CPU, seconds): plans at the two published resident-bit points.
Byte formula = E-0128 mkjoint12 / mkp52: sum_h hb(w_h) + QPH*768 + 96 (PW-S8 queue 2112 B per head, 4*24 B layer side); pivots fp16 with no queue exemption is NOT applied (as in P52DB7 / G9 plans).
Points: P579 = bytes of the STEPQuant-4 plan itself (published 5.790 resident b/value incl. PW), P644 = 6.44 * 12,582,912 / 8 B (PACE-4/8 published resident b/value).
Arms per point: DP (Eq. 8, menu {2,3,4,6,8,16}, largest plan <= cap, same dp as mkp52), GGA+PW rule (paper: 32 fp16 pivots by stage-1 risk, DP over rest; nominal budget searched so bytes <= cap), STEP4 (only at its own point).
PACE-4/8 plan = heads by retained-error score (calib156 pace48_masks.json); its bytes are by PACE Eq. 6 (own codec, not our hb) and are reported, not forced into hb.
usage: python3 mkplans156.py <calib152.npz> <plan_STEP4p32.pt> <pace48_masks.json> <ref P52DB7 bits_DB7.npy or ''> <out_dir> <stepprice.npz>"""
import sys, json, os
import numpy as np, torch
D = 128; QPH = 8 * (D + D + 8); n = 768; FIX = QPH * n + 96; NVAL = n * D * D
def hb(b): return 4 * D * D if b == 32 else 2 * D * D if b == 16 else b * D * D // 8 + 2 * D + (2 * D * D // 32 if b == 2 else 2 * D)
by = lambda b: int(sum(hb(int(x)) for x in b) + FIX)
hist = lambda b: {int(w): int((b == w).sum()) for w in sorted(set(np.asarray(b).tolist()))}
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
cal, stepf, pacef, refbits, out, pricef = sys.argv[1:7]; os.makedirs(out, exist_ok=True)
Z = np.load(cal); W = [int(x) for x in Z['widths']]; assert W == [2, 3, 4, 6, 8, 16, 32], W
c = Z['cost'].astype(float); col = {w: i for i, w in enumerate(W)}; assert c.shape[0] == n
res = {'FIX': FIX, 'values_per_seq': NVAL}
# ---- STEP4 plan
P = torch.load(stepf, map_location='cpu', weights_only=False)
keys = sorted(P['plan'].keys(), key=lambda k: int(k) if str(k).lstrip('-').isdigit() else k)
sb = np.concatenate([P['plan'][k][0].numpy() for k in keys]).astype(int); assert len(sb) == n
res['STEP4'] = dict(bytes=by(sb), bits_per_value=by(sb) * 8 / NVAL, hist=hist(sb), keys=[str(k) for k in keys][:3] + ['...'], eq8_cost=float(sum(c[h, col[int(sb[h])]] for h in range(n))))
P579 = by(sb); P644 = int(6.44 * NVAL / 8); caps = {'P579': P579, 'P644': P644}; res['caps'] = caps
MENU = [2, 3, 4, 6, 8, 16]; cm = c[:, [col[w] for w in MENU]]; units = np.array([hb(w) // 128 for w in MENU]); assert all(hb(w) % 128 == 0 for w in MENU)
def dp_plan(cap, menu=MENU):
    cmm = c[:, [col[w] for w in menu]]; u = np.array([hb(w) // 128 for w in menu])
    for dec in range(0, 200):
        ch = dp(cmm, u, (cap - FIX) // 128 - dec); b = np.array([menu[x] for x in ch])
        if by(b) <= cap: return b
def gga_plan(cap, P_=32):
    M4 = [2, 4, 6, 8]; c4 = c[:, [col[w] for w in M4]]
    best = None
    for B in range(2 * n // 2, 8 * n // 2 + 1):                  # nominal integer budget in 2-bit units (sum of widths / 2)
        j = dp(c4, [1, 2, 3, 4], B); b1 = np.array([M4[x] for x in j]); risk = np.array([c4[i, x] for i, x in enumerate(j)])
        piv = np.argsort(-risk, kind='stable')[:P_]; rest = np.setdiff1d(np.arange(n), piv)
        if (2 * B - 8 * P_) // 2 < len(rest): continue
        j2 = dp(c4[rest], [1, 2, 3, 4], (2 * B - 8 * P_) // 2); bits = np.zeros(n, dtype=int); bits[piv] = 16; bits[rest] = [M4[x] for x in j2]
        if by(bits) <= cap: best = (B, bits)
        else: break
    return best
plans = {}
for tag, cap in caps.items():  # GGA nominal budget searched from 2 b (STEP4 point is below nominal 4 + 32 pivots)
    d = dp_plan(cap); plans['DP_' + tag] = d
    g = gga_plan(cap); plans['GGA_' + tag] = g[1]; res['GGA_' + tag + '_nominal_units'] = g[0]
plans['STEP4_P579'] = sb
# ---- PACE head ranking (quarter of heads per layer at 8 bit): bits 4/8 in OUR hb accounting (not PACE's codec) for the head-overlap statistic only
pm = json.load(open(pacef)); masks = pm['masks']; mk = sorted(masks.keys(), key=lambda k: int(k) if k.lstrip('-').isdigit() else k)
pace_hi = np.concatenate([np.array(masks[k]) for k in mk]).astype(bool); assert len(pace_hi) == n
res['PACE'] = dict(n_hi=int(pace_hi.sum()), hi_per_layer=[int(sum(masks[k])) for k in mk][:4], eq6_note='bytes by PACE Eq. 6 are computed in p1.md, engine support absent')
for nm, b in plans.items():
    np.save(f'{out}/bits_{nm}.npy', b)
    res[nm] = dict(bytes=by(b), bits_per_value=by(b) * 8 / NVAL, hist=hist(b), eq8_cost=float(sum(c[h, col[int(b[h])]] for h in range(n))))
if refbits and os.path.exists(refbits):
    r = np.load(refbits); res['vs_P52DB7'] = {nm: int((b != r).sum()) for nm, b in plans.items()}
# overlap of PACE-hi heads with DP heads at >=6 bit (descriptive)
for nm in ('DP_P579', 'DP_P644'): res['PACE_hi_vs_' + nm + '_ge6'] = dict(pace_hi_and_dp_ge6=int((pace_hi & (plans[nm] >= 6)).sum()), dp_ge6=int((plans[nm] >= 6).sum()))

# ---- adaptations at 6,998,368 B (E-0156 'adaptation' label): per-head DP, menu {2,4,6,8} (STEP / PACE prices exist only at these widths), same dp code, on our PW-S8 codec bytes
SP = np.load(pricef); assert [int(x) for x in SP['cands']] == [2, 4, 6, 8] and SP['cost'].shape[0] == n
stepc = SP['cost']; a = np.exp(SP['ld']); pacec = SP['raw'] / (1. - a[:, None] ** (2 * 8)).clip(1e-4)       # PACE retained error e_h / (1 - a_h^(2 dP)), dP = 8 (paper text)
M4 = [2, 4, 6, 8]; u4 = np.array([hb(w) // 128 for w in M4]); CAP7 = 6998368
def dp_menu(cost, cap):
    for dec in range(0, 200):
        ch = dp(cost, u4, (cap - FIX) // 128 - dec); b = np.array([M4[x] for x in ch])
        if by(b) <= cap: return b
ad = {'ADAPT_STEP_7MB': dp_menu(stepc, CAP7), 'ADAPT_PACE_7MB': dp_menu(pacec, CAP7), 'EQ8DP_menu4_7MB': dp_menu(c[:, [col[w] for w in M4]], CAP7)}
for nm, b in ad.items():
    np.save(f'{out}/bits_{nm}.npy', b); res[nm] = dict(bytes=by(b), hist=hist(b), eq8_cost=float(sum(c[h, col[int(b[h])]] for h in range(n))))
    if refbits and os.path.exists(refbits): res[nm]['heads_differ_from_P52DB7'] = int((b != np.load(refbits)).sum())
res['ADAPT_STEP_vs_PACE_heads_differ'] = int((ad['ADAPT_STEP_7MB'] != ad['ADAPT_PACE_7MB']).sum()); res['ADAPT_STEP_vs_Eq8_menu4_heads_differ'] = int((ad['ADAPT_STEP_7MB'] != ad['EQ8DP_menu4_7MB']).sum()); res['ADAPT_PACE_vs_Eq8_menu4_heads_differ'] = int((ad['ADAPT_PACE_7MB'] != ad['EQ8DP_menu4_7MB']).sum())
sp = np.array([[stepc[h, j] for j in range(4)] for h in range(n)]); res['spearman_head_cost_at_4bit'] = {k: float(np.corrcoef(np.argsort(np.argsort(v)), np.argsort(np.argsort(c[:, col[4]])))[0, 1]) for k, v in (('step_price', stepc[:, 1]), ('pace_price', pacec[:, 1]))}
json.dump(res, open(out + '/plans156.json', 'w'), indent=1); print(json.dumps(res, indent=1))

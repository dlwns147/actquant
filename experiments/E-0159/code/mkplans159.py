"""E-0159 p1 step 1 (container, CPU): the seven 7 MB plans as engine plan files + byte ledger per width class.
names: DB7 HX1017 a b c d (E-0157 round 3) G7 (E-0136 plans2/plan_G7.pt, calib118) G7c152 (GGA+PW rule of E-0156 mkplans156.gga_plan on calib152.npz at 6,998,368 B, w of plan_G7).
template w = E-0157 plan_a_r3.pt (checked identical across DB7 / HX1017 / HG7 by E-0157)."""
import json, hashlib, copy, sys, numpy as np, torch
D = 128; QPH = 8 * (D + D + 8); n = 768; FIX = QPH * n + 96; CAP = 6998368
def hb(b): return 4 * D * D if b == 32 else 2 * D * D if b == 16 else b * D * D // 8 + 2 * D + (2 * D * D // 32 if b == 2 else 2 * D)
def parts(b):
    if b == 32: return dict(codes=4 * D * D)
    if b == 16: return dict(fp16_values=2 * D * D)
    p = dict(codes=b * D * D // 8, row_factor_fp16=2 * D if b != 2 else 0, col_factor_fp16=2 * D)
    if b == 2: p['group32_row_factors_fp16'] = 2 * D * D // 32
    return p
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
def gga_plan(c, col, cap, P_=32):
    M4 = [2, 4, 6, 8]; c4 = c[:, [col[w] for w in M4]]; best = None
    for B in range(2 * n // 2, 8 * n // 2 + 1):
        j = dp(c4, [1, 2, 3, 4], B); risk = np.array([c4[i, x] for i, x in enumerate(j)])
        piv = np.argsort(-risk, kind='stable')[:P_]; rest = np.setdiff1d(np.arange(n), piv)
        if (2 * B - 8 * P_) // 2 < len(rest): continue
        j2 = dp(c4[rest], [1, 2, 3, 4], (2 * B - 8 * P_) // 2); bits = np.zeros(n, dtype=int); bits[piv] = 16; bits[rest] = [M4[x] for x in j2]
        if by(bits) <= cap: best = (B, bits)
        else: break
    return best
X = '/SSD/actquant_rloop'; OUT = X + '/E-0159/plans'; import os; os.makedirs(OUT, exist_ok=True)
tmpl = torch.load(f'{X}/E-0157/plans/plan_a_r3.pt', map_location='cpu', weights_only=False); ks = sorted(tmpl['plan'])
g7 = torch.load(f'{X}/E-0136/plans2/plan_G7.pt', map_location='cpu', weights_only=False); gk = sorted(g7['plan'])
assert ks == gk
for k in ks: assert torch.equal(tmpl['plan'][k][1], g7['plan'][k][1]), 'G7 w differs from template w'
bits = {k: np.load(f'{X}/E-0157/plans/{k}_r3.npy').astype(int) for k in 'abcd'}
bits['DB7'] = np.load(f'{X}/E-0157/data/bits_DB7.npy').astype(int); bits['HX1017'] = np.load(f'{X}/E-0157/data/bits_HX1017.npy').astype(int)
bits['G7'] = np.concatenate([g7['plan'][k][0].numpy() for k in gk]).astype(int)
Z = np.load(f'{X}/E-0128/p52/calib152.npz'); W = [int(x) for x in Z['widths']]; col = {w: i for i, w in enumerate(W)}; c = Z['cost'].astype(float)
B, gb = gga_plan(c, col, CAP); bits['G7c152'] = gb
res = {}
for nm, b in bits.items():
    assert len(b) == 768
    e = copy.deepcopy(tmpl)
    for l, k in enumerate(ks): e['plan'][k] = (torch.tensor(b[l * 32:(l + 1) * 32], dtype=tmpl['plan'][k][0].dtype), tmpl['plan'][k][1])
    f = f'{OUT}/plan_{nm}.pt'; torch.save(e, f); np.save(f'{OUT}/bits_{nm}.npy', b)
    hist = {int(w): int((b == w).sum()) for w in np.unique(b)}
    per = {int(w): {pn: pv * hist[int(w)] for pn, pv in parts(int(w)).items()} for w in hist}
    res[nm] = dict(file=f, sha256_file=hashlib.sha256(open(f, 'rb').read()).hexdigest(), bits_sha256=hashlib.sha256(b.astype(np.int64).tobytes()).hexdigest(), hist=hist, bytes=by(b), slack=CAP - by(b), per_width_bytes=per,
                   queue_bytes=QPH * n, side_bytes=96, nominal_units_gga=B if nm == 'G7c152' else None)
res['G7_vs_G7c152_heads_differ'] = int((bits['G7'] != bits['G7c152']).sum())
res['QPH_note'] = 'queue per head = 8 pairs x (K + V + 8 B): fp8 p (128 B) + fp8 v (128 B) + two fp32 scales (8 B) = 264 B/pair = 2112 B; 96 B = 4 B x 24 layers side'
json.dump(res, open(f'{OUT}/plans159.json', 'w'), indent=1); print(json.dumps({k: (v if not isinstance(v, dict) else {a: v[a] for a in ('hist', 'bytes', 'slack')}) for k, v in res.items()}))

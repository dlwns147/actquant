"""E-0128 p12: static joint plans. K and V width per attention layer {4,3,2} + per-head state width {2,4,6,8,16,32} chosen by ONE multi-choice knapsack.
Objective = sum of unit costs: KV unit cost = p9 measured chunked-JSD cost (costs9.npz) weighted by the share of generated positions per length bin of the pooled
p10 real-length distribution (isotonic in width, >= 0); state head cost = E-0118 Eq.8 head cost (calib118) x ALPHA (scale fitted so that the plan sums match the measured
E-0136 JSD excess in the small-sum regime). Constraint = MEAN PEAK memory over the pooled p10 (n_in, n_in + n_gen) distribution (cal_p11 ledger) <= target.
usage (cwd E-0128, local): python3 code/mkjoint12.py <calib118_cost.npz> <outdir> [alpha]"""
import sys, os, json, glob
sys.path.insert(0, 'code'); os.environ['E111_LSTAR'] = '0'
import numpy as np, sched121 as S
MODEL = json.load(open('code/reservation.json'))['model']; EX = S.S118.SCR + S.S118.CONV
Ls = []; ng = []
for f in glob.glob('results/p10/acc10/*_pm.jsonl'):
    for l in open(f):
        r = json.loads(l); Ls.append(r['n_in'] + r['n_gen']); ng.append(r['n_gen'])
Ls = np.array(Ls); ng = np.array(ng)
up = lambda n: (n + 127) // 128 * 128
D = 128
def hb(b): return 4 * D * D if b == 32 else 2 * D * D if b == 16 else b * D * D // 8 + 2 * D + (2 * D * D // 32 if b == 2 else 2 * D)
QPH = 8 * (D + D + 8)
SW = [2, 4, 6, 8, 16, 32]; KW = [4, 3, 2]
# ---- ledger: mean peak(plan) = C0 + mean KV bytes + state plan bytes
def sched(W, sb): return S.Sched(MODEL, 'static', 'X', 1e10, W=W, fixed=sb + EX)
def meanpeak(W, sb):
    s = sched(W, sb); return float(np.mean([s.kvL(int(L)) for L in Ls]) + s.fixed + S.QRING)
KVm = {}
for b in (2, 3, 4): KVm[b] = np.mean([sched(S.uniform(b), 0).kvL(int(L)) for L in Ls])
# linear in ptok: slope per (32w+8) byte-per-token unit
slope = (KVm[4] - KVm[2]) / (S.plan_tok(S.uniform(4)) - S.plan_tok(S.uniform(2)))
assert abs(KVm[3] - (KVm[2] + slope * (S.plan_tok(S.uniform(3)) - S.plan_tok(S.uniform(2))))) < 1e3, (KVm, slope)
C0 = meanpeak(S.uniform(2), 0) - slope * S.plan_tok(S.uniform(2))   # constant part (ring, QRING, scratch+conv, ...) at state bytes 0
def peak_of(Wk, bits):
    """Wk [16] widths (u = 2 l + k); bits [768] state widths -> exact ledger mean peak (bytes)."""
    W = [[[int(Wk[2 * l + k]) for k in (0, 1)] for _ in range(S.NKV)] for l in range(S.NL)]
    return meanpeak(W, int(sum(hb(int(b)) for b in bits) + QPH * len(bits) + 4 * 24)), W
# ---- costs
Z = np.load(sys.argv[1]); cs = Z['cost'].astype(float); n = cs.shape[0]; names = list(Z['names']); assert [int(x) for x in Z['widths']] == SW
out = sys.argv[2]; ALPHA = float(sys.argv[3]) if len(sys.argv) > 3 else 4.6e-4
P9 = np.load('results/p9/costs9.npz'); kv = P9['kv']                                  # [4 bins, 16 units, widths 4,3,2]
edges = [0, 2048, 4096, 8192, 10**9]; wt = np.array([np.minimum(np.maximum(ng - edges[i], 0), edges[i + 1] - edges[i]).sum() for i in range(4)], float); wt /= wt.sum()
kvc = np.einsum('b,bux->ux', wt, kv); kvc = np.maximum(kvc, 0)
for u in range(16):                                                                   # isotonic: width 4 <= 3 <= 2
    for j in (1, 2): kvc[u, j] = max(kvc[u, j], kvc[u, j - 1])
print('bin weights', wt.round(3), 'KV cost per unit (mean over units) w4/w3/w2', kvc.mean(0), 'sum all-K3', kvc[:, 1].sum(), 'all-K2', kvc[:, 2].sum())
stc = ALPHA * cs                                                                      # JSD-scale state costs
def dp(cost, units, budget):
    """multi-choice knapsack, cost [N,C] (inf = unavailable), units [N,C] int; returns choice per item minimizing total cost with total units <= budget."""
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
SU = np.array([hb(w) // 128 for w in SW]); KU = np.array([round(S.NKV * slope * (32 * w + 8) / 128) for w in KW])
def joint(target_mb, kvfix=None, tag=''):
    """budget bytes for (KV mean bytes + state plan bytes) = target - C0. kvfix = uniform KV width (state-only DP for the rest)."""
    tot = target_mb * 1e6 - C0 - QPH * n - 4 * 24
    if kvfix is None:
        cost = np.full((n + 16, 6), np.inf); units = np.zeros((n + 16, 6), dtype=np.int64)
        cost[:n] = stc; units[:n] = SU[None]; cost[n:, :3] = kvc; units[n:, :3] = KU[None]
        ch, tt = dp(cost, units, int(tot // 128))
        bits = np.array([SW[j] for j in ch[:n]]); Wk = np.array([KW[j] for j in ch[n:]])
    else:
        kvb = slope * S.plan_tok(S.uniform(kvfix)); ch, tt = dp(stc, np.tile(SU, (n, 1)), int((tot - kvb) // 128)); bits = np.array([SW[j] for j in ch]); Wk = np.full(16, kvfix)
    return bits, Wk, tt
def pred(Wk, bits):
    return float(sum(kvc[u, KW.index(int(Wk[u]))] for u in range(16)) + sum(stc[i, SW.index(int(b))] for i, b in enumerate(bits)))
res = {}
os.makedirs(out, exist_ok=True)
if __name__ == '__main__':
    targets = [float(x) for x in os.environ.get('TARGETS', '72,81,95').split(',')]
    for T in targets:
        for arm, kvfix in (('JOINT', None), ('K3D', 3), ('K2D', 2), ('K4D', 4)):
            try: bits, Wk, tt = joint(T, kvfix)
            except Exception as e: print(T, arm, 'infeasible', e); continue
            # tune the DP budget so that the exact ledger mean peak lands within 0.15 MB under the target (rounding of units)
            mp, W = peak_of(Wk, bits)
            if mp > T * 1e6 + 1e5 or mp < T * 1e6 - 1.5e6 or not np.isfinite(tt): print(T, arm, 'peak', mp / 1e6, 'infeasible/off'); continue
            sb = int(sum(hb(int(b)) for b in bits) + QPH * n + 4 * 24)
            tg = f'{arm}{int(T)}'; np.save(f'{out}/bits_{tg}.npy', bits); json.dump(dict(W=W), open(f'{out}/kv_{tg}.json', 'w'))
            hist = {int(w): int((bits == w).sum()) for w in SW}; kh = {int(w): int((Wk == w).sum()) for w in KW}
            res[tg] = dict(target=T, mean_peak=mp / 1e6, state_bytes=sb, kv_hist=kh, state_hist=hist, pred_jsd=pred(Wk, bits), pred_kv=float(sum(kvc[u, KW.index(int(Wk[u]))] for u in range(16))), Wk=[int(x) for x in Wk])
            print(tg, json.dumps(res[tg]))
    json.dump(dict(res=res, C0=C0, slope=slope, alpha=ALPHA, wt=wt.tolist(), kvc=kvc.tolist()), open(f'{out}/plans12.json', 'w'), indent=1)

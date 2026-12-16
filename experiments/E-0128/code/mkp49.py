"""E-0128 p49 (= mkp46 with stride-1 tables, tags S72/S82/S93 at targets 70.5,77.9,91.2 = measured mean peak of JG72/DG82/D93 jobs) ; original p46 docstring:
E-0128 p46: joint KV x state plans with ONE score. Unit cost = mean JSD per scored token, actquant wt2_jsd_pp512_s128 no-chat chunked protocol (window 0 of p44 / p46 tables):
state groups (96) from p44/costs_p44.npz jsd_a, KV units (8 layers x K/V, widths 4/3/2) from p46/costs9_kv.npz kv[0]. Same noise handling for both: clip >= 0, isotonic in width, cost(state 32) = 0.
One exact multiple-choice knapsack (mkjoint12.dp) on bytes; budget = measured mean peak (mkjoint12 ledger) <= target MB; budget decremented until the exact ledger peak <= target.
usage (cwd p46/mk): python3 code/mkp46.py <costs_p44.npz> <costs9_kv.npz> <outdir> [targets=72,82.18,93.10]"""
import sys, os, json
out = sys.argv[3]; os.makedirs(out, exist_ok=True); cf, kf = sys.argv[1], sys.argv[2]
TG = [float(x) for x in (sys.argv[4] if len(sys.argv) > 4 else '70.5,77.9,91.2').split(',')]
sys.argv = ['mkjoint12', 'results/calib118_cost.npz', out + '/_scratch']
import mkjoint12 as M, numpy as np
sys.path.insert(0, 'code'); import enc128 as E
rank = E.load_rank('results/calib128.npz'); n = M.n; SW = M.SW; KW = M.KW
gid = np.zeros(n, int)
for j in range(24):
    for g in range(4): gid[j * 32 + rank[j, g * 8:(g + 1) * 8]] = 4 * j + g
Z = np.load(cf); st = np.maximum(Z['jsd_a'], 0).copy(); st[:, 0] = 0               # [96, 6] widths 32,16,8,6,4,2
for g in range(96):
    for j in range(2, 6): st[g, j] = max(st[g, j], st[g, j - 1])
stc = st[:, [{32: 0, 16: 1, 8: 2, 6: 3, 4: 4, 2: 5}[w] for w in SW]]                  # columns in SW order (2,4,6,8,16,32)
K = np.load(kf); kvr = K['kv'][0]; kvse = K['kv_se'][0]; kvc = np.maximum(kvr, 0).copy()   # [16, 3] widths 4,3,2
for u in range(16):
    for j in (1, 2): kvc[u, j] = max(kvc[u, j], kvc[u, j - 1])
print('state unit cost mean per width (SW order)', stc.mean(0), '| KV unit cost mean w4/w3/w2', kvc.mean(0), 'sum K3', kvc[:, 1].sum(), 'sum K2', kvc[:, 2].sum(), 'sum K4', kvc[:, 0].sum())
SU = M.SU; KU = M.KU; res = {}
def solve(T):
    tot = T * 1e6 - M.C0 - M.QPH * n - 4 * 24; best = None
    for dec in range(0, 400):
        cost = np.full((96 + 16, 6), np.inf); units = np.zeros((96 + 16, 6), dtype=np.int64)
        cost[:96] = stc; units[:96] = 8 * SU[None]; cost[96:, :3] = kvc; units[96:, :3] = KU[None]
        ch, tt = M.dp(cost, units, int(tot // 128) - dec)
        bits = np.array([SW[ch[gid[h]]] for h in range(n)]); Wk = np.array([KW[j] for j in ch[96:]])
        mp, W = M.peak_of(Wk, bits)
        if mp <= T * 1e6: return bits, Wk, tt, mp, W, dec
    raise SystemExit('no feasible')
sys.path.insert(0, '/SSD/actquant_rloop/E-0128/code'); os.environ['E111_LSTAR'] = '0'
import sched121 as S121
MODEL = json.load(open('/SSD/actquant_rloop/E-0128/code/reservation.json'))['model']; EX = S121.S118.SCR + S121.S118.CONV
def peakfn_w(W, sb):
    fx = sb + EX; s = S121.Sched(MODEL, 'static', 'X', 1e9, W=W, fixed=fx)
    kv = np.array([s.kvL(128 * k) for k in range(1, 140)], float) + fx + S121.QRING; cm = np.maximum.accumulate(kv)
    return lambda L: cm[-(-L // 128) - 1] / 1e6
jobs = {l.split('|')[0]: l.strip().split('|') for l in open('/SSD/actquant_rloop/E-0128/p12/accjobs.txt') if l.strip()}
def lengths(ref): return [r['n_in'] + r['n_gen'] for r in map(json.loads, open(f'/SSD/actquant_rloop/E-0132/acc12/pu_{ref}.jsonl')) if r['k'] in (6, 7, 8, 9)]
def own_peak(ref):
    t, mode, a, _ = jobs[ref]; a = a.split(); fx = int(a[3]) + EX; L = lengths(ref)
    s = S121.Sched(MODEL, 'static', 'X', 1e9, W=json.load(open(a[0]))['W'], fixed=fx) if mode == 'M' else S121.Sched(MODEL, a[0], 'X', 1e9, fixed=fx)
    kv = np.array([s.kvL(128 * k) for k in range(1, 140)], float) + fx + S121.QRING; cm = np.maximum.accumulate(kv); return float(np.mean([cm[-(-l // 128) - 1] / 1e6 for l in L]))
REF = {'S72': 'P46JG72', 'S82': 'P39DG6', 'S93': 'P46D93'}
def measured(W, sb, L): f = peakfn_w(W, sb); return float(np.mean([f(l) for l in L]))
def calibrate(ref):
    """largest ledger target T whose plan has measured mean peak (sched121 on the row lengths of ref's job) <= ref's own measured mean peak."""
    L = lengths(ref); tgt = own_peak(ref); lo, hi = tgt - 3.0, tgt + 12.0
    for _ in range(16):
        mid = (lo + hi) / 2; bits, Wk, tt, mp, W, dec = solve(mid); sb = int(sum(M.hb(int(b)) for b in bits) + M.QPH * n + 4 * 24)
        if measured(W, sb, L) <= tgt: lo = mid
        else: hi = mid
    return lo, tgt
TL = []
for tg_, ref_ in REF.items():
    T_, tgt_ = calibrate(ref_); TL.append((tg_, T_, tgt_, ref_)); print('calibrated', tg_, 'ref', ref_, 'measured target', round(tgt_, 3), 'ledger T', round(T_, 4))
for tg, T, tgt, ref in TL:
    bits, Wk, tt, mp, W, dec = solve(T)
    sb = int(sum(M.hb(int(b)) for b in bits) + M.QPH * n + 4 * 24)
    np.save(f'{out}/bits_{tg}.npy', bits); json.dump(dict(W=W), open(f'{out}/kv_{tg}.json', 'w'))
    pk = float(sum(kvc[u, KW.index(int(Wk[u]))] for u in range(16))); ps = float(sum(stc[gid[0] * 0 + g, SW.index(int([bits[h] for h in range(n) if gid[h] == g][0]))] for g in range(96)))
    res[tg] = dict(target=T, ref=ref, measured_target=tgt, measured_own=measured(W, sb, lengths(ref)), mean_peak=mp / 1e6, state_bytes=sb, state_MB=sb / 1e6, kv_widths=[int(x) for x in Wk], kv_hist={int(w): int((Wk == w).sum()) for w in KW}, state_hist={int(w): int((bits == w).sum()) for w in SW},
                   pred_jsd=pk + ps, pred_kv=pk, pred_state=ps, dec=dec, kv_K3_sum=float(kvc[:, 1].sum()))
    print(tg, json.dumps(res[tg]))
json.dump(dict(res=res, kvc=kvc.tolist(), kv_raw=kvr.tolist(), kv_se=kvse.tolist(), C0=M.C0), open(f'{out}/check46.json', 'w'), indent=1)

"""E-0128 p62: joint KV x state DP in ONE measured currency (cak1). Units = window JSD per token.
KV (16 units = 8 attn layers x K/V, widths 4/3/2): p47 unit costs (results/probes/p47/check46.json kvc: clip>=0, isotonic) - cadence free.
State (96 groups x {2,3,4,6,8}): p61 deployed stride-1 D=128 cost (a) on the 48 measured groups (widths 2/3/4); the rest = scale_w x Eq.8 (calib161 b at D=128), scale_w = median(a/b) per width on measured groups;
widths 6/8 have no (a): Eq.8 from calib152 (rescaled to calib161 units by the median ratio at widths 2,3,4) x scale_4 (ASSUMPTION; sensitivity: scale_4 x 0.5 / x 2 -> plans C*lo / C*hi, not run).
Then clip>=0 and isotonic over width 8<=6<=4<=3<=2. One exact multiple-choice knapsack (mkjoint12 byte model), budget decremented until exact ledger mean peak <= target.
usage (cwd E-0128, login node, numpy): python3 code/mkp62.py <outdir> [targets=72,82.18,93.10]"""
import sys, os, json
out = sys.argv[1]; os.makedirs(out, exist_ok=True); TG = [float(x) for x in (sys.argv[2] if len(sys.argv) > 2 else '72,82.18,93.10').split(',')]
P61 = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0128/p61'
sys.argv = ['mkjoint12', 'results/p52/_calib6.npz', out + '/_scratch']
import mkjoint12 as M, numpy as np
sys.path.insert(0, 'code'); import enc128 as E
n = M.n; hb = M.hb; KW = M.KW
rank = E.load_rank('results/calib128.npz'); gid = np.zeros(n, int)
for j in range(24):
    for g in range(4): gid[j * 32 + rank[j, g * 8:(g + 1) * 8]] = 4 * j + g
Z = np.load(f'{P61}/calib161.npz'); DS = [int(x) for x in Z['Ds']]; WS = [int(x) for x in Z['widths']]; di = DS.index(128)
def gsum(x):                                                   # [..., 24, 32] -> [..., 96]
    x = x.reshape(*x.shape[:-2], n); y = np.zeros((*x.shape[:-1], 96))
    for h in range(n): y[..., gid[h]] += x[..., h]
    return y
b161 = {w: gsum(Z['cw_ref'][:, di, :, :, i]).mean(0) * 0.125 / 128 for i, w in enumerate(WS)}          # Eq. 8 per group, window JSD per token
ld = lambda f: np.array(json.load(open(f))['per_item_whole'], float) if os.path.exists(f) else None
def cell(tag):
    o = np.full(128, np.nan)
    for h in range(4):
        x = ld(f'{P61}/cells_D128_s1_b{h}/PLAN_{tag}_m1000_s1.json')
        if x is None: return None
        o[h::4] = x
    return o
base = cell('U_base'); a = {w: np.full(96, np.nan) for w in WS}; ase = {w: np.full(96, np.nan) for w in WS}
for g in range(96):
    for w in WS:
        c = cell(f'U_st_{g // 4}_{g % 4}_{w}')
        if c is not None: x = c - base; a[w][g] = x.mean(); ase[w][g] = x.std(ddof=1) / len(x) ** .5
meas = ~np.isnan(a[2]); print('measured groups', int(meas.sum()))
scale = {}; spread = {}
for w in WS:
    r = a[w][meas] / np.maximum(b161[w][meas], 1e-12); r = r[np.isfinite(r)]
    scale[w] = float(np.median(r)); spread[w] = [float(np.percentile(r, q)) for q in (10, 25, 50, 75, 90)]
print('scale (median a/b)', scale, 'spread p10/25/50/75/90', spread)
c152 = np.load('results/p52/calib152.npz'); W7 = [int(x) for x in c152['widths']]; c7 = c152['cost'].astype(float)
g152 = {w: np.zeros(96) for w in W7}
for w in W7:
    for h in range(n): g152[w][gid[h]] += c7[h, W7.index(w)]
conv = {w: float(np.median(b161[w] / np.maximum(g152[w], 1e-30))) for w in WS}; print('calib161/calib152 group-sum ratio (median) per width', conv)
rconv = float(np.median(list(conv.values())))
b = dict(b161)
for w in (6, 8): b[w] = g152[w] * rconv
sc = dict(scale); sc[6] = sc[8] = scale[4]
cost_raw = {}; src = {}
for w in (2, 3, 4, 6, 8):
    c = sc[w] * b[w]
    if w in WS: c = np.where(meas, a[w], c)
    cost_raw[w] = c
s = np.maximum(np.stack([cost_raw[w] for w in (8, 6, 4, 3, 2)], 1), 0)
for k in range(1, 5): s[:, k] = np.maximum(s[:, k], s[:, k - 1])
cost = {w: s[:, i] for i, w in enumerate((8, 6, 4, 3, 2))}
kc = json.load(open('results/probes/p47/check46.json')); kvc = np.array(kc['kvc'], float)      # [16,3] widths 4,3,2 (clip + isotonic already)
p47 = np.load('results/probes/p47/costs_p47.npz')['jsd_a']; rk = lambda x: np.argsort(np.argsort(x)).astype(float)
sp = {w: float(np.corrcoef(rk(p47[:, {2: 5, 4: 4}[w]]), rk(cost[w]))[0, 1]) for w in (2, 4)}
stat = dict(scale=scale, scale_spread_p10_25_50_75_90=spread, calib_ratio=conv, n_meas=int(meas.sum()), mean_cost_e4={w: float(cost[w].mean() * 1e4) for w in cost}, sum_cost_e4={w: float(cost[w].sum() * 1e4) for w in cost},
            p47_mean_cost_e4={2: float(np.maximum(p47[:, 5], 0).mean() * 1e4), 4: float(np.maximum(p47[:, 4], 0).mean() * 1e4), 6: float(np.maximum(p47[:, 3], 0).mean() * 1e4), 8: float(np.maximum(p47[:, 2], 0).mean() * 1e4)},
            spearman_vs_p47_state=sp, kv_mean_cost_e4={w: float(kvc[:, i].mean() * 1e4) for i, w in enumerate(KW)})
print(json.dumps(stat)); np.savez(out + '/costs_p62.npz', **{f'c{w}': cost[w] for w in cost}, kvc=kvc, meas=meas)
SW5 = [2, 3, 4, 6, 8]; SU = np.array([hb(w) // 128 for w in SW5]); KU = M.KU; res = dict(stat=stat)
def solve(T):
    tot = T * 1e6 - M.C0 - M.QPH * n - 4 * 24
    for dec in range(0, 600):
        cm = np.full((96 + 16, 5), np.inf); un = np.zeros((96 + 16, 5), dtype=np.int64)
        cm[:96] = np.stack([cost[w] for w in SW5], 1); un[:96] = 8 * SU[None]; cm[96:, :3] = kvc; un[96:, :3] = KU[None]
        ch, tt = M.dp(cm, un, int(tot // 128) - dec)
        bits = np.array([SW5[ch[gid[h]]] for h in range(n)]); Wk = np.array([KW[j] for j in ch[96:]])
        mp, W = M.peak_of(Wk, bits)
        if mp <= T * 1e6: return bits, Wk, tt, mp, W, dec
    raise SystemExit('no feasible')
for T in TG:
    bits, Wk, tt, mp, W, dec = solve(T); tg = f'C{int(round(T))}'
    sb = int(sum(hb(int(x)) for x in bits) + M.QPH * n + 4 * 24)
    np.save(f'{out}/bits_{tg}.npy', bits); json.dump(dict(W=W), open(f'{out}/kv_{tg}.json', 'w'))
    pk = float(sum(kvc[u, KW.index(int(Wk[u]))] for u in range(16))); ps = float(sum(cost[int(bits[np.where(gid == g)[0][0]])][g] for g in range(96)))
    kvbytes = mp - M.C0 - sb
    r = dict(target=T, mean_peak=mp / 1e6, rel_target=mp / (T * 1e6) - 1, state_bytes=sb, state_MB=sb / 1e6, kv_mean_bytes_MB=kvbytes / 1e6, kv_widths=[int(x) for x in Wk], kv_hist={int(w): int((Wk == w).sum()) for w in KW},
             state_hist={int(w): int((bits == w).sum()) for w in SW5}, pred_jsd=pk + ps, pred_kv=pk, pred_state=ps, dec=dec)
    ref = {'72': 'AQJ72', '82': 'AQJ82', '93': 'AQJ93'}[str(int(round(T)) if T != 82.18 else 82)]; bq = np.load(f'results/probes/p47/../../p47/conv/bits_{ref}s.npy') if os.path.exists(f'results/p47/conv/bits_{ref}s.npy') else None
    if bq is not None: r['vs_p47_' + ref] = dict(heads_differ=int((bq != bits).sum()))
    res[tg] = r; print(tg, json.dumps(r))
json.dump(res, open(f'{out}/check62.json', 'w'), indent=1)

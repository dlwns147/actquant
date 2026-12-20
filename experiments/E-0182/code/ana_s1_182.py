"""E-0182 step 1 analysis (CPU): residual statistics quad vs nearest, noise-gain tables, rank agreement. Reads results/s1/L*.npz; writes results/s1_summary.json, results/s1_tables.npz"""
import numpy as np, json, torch
R = '/SSD/actquant_rloop'; O = f'{R}/E-0182/results'
LAB = ['2q', '3', '4', '6', '8', '2n']; Z = [np.load(f'{O}/s1/L{j}.npz') for j in range(24)]
def cat(k, f=lambda x: x): return np.stack([f(z[k]) for z in Z])             # [24, ...]
# tables [768, 6]: mean over rows n and reads tau
def tab(k):
    a = cat(k).astype(np.float64)                                              # [24, n, 6, NT, 32]
    return a.mean((1, 3)).transpose(0, 2, 1).reshape(768, 6)
ERR, GD, GS, GQ = tab('err'), tab('gd'), tab('gs'), None
REF = cat('ref').astype(np.float64).mean((1, 2)).reshape(768)                    # FP32 read energy per head [24,n,NT,32] -> [24,32]
chk = cat('chk').astype(np.float64)
def sp(x, y):
    rk = lambda v: np.argsort(np.argsort(v)).astype(float); return float(np.corrcoef(rk(x), rk(y))[0, 1])
S = dict(widths=LAB)
S['identity_check'] = dict(rel_mismatch_median=float(np.median(chk)), p99=float(np.quantile(chk, 0.99)), max=float(chk.max()), note='|| sum_s c_s + queue read - e_tau ||^2 / ||e_tau||^2 (propagation identity of codec + queue injections vs the replayed chain)')
# ---- residual statistics (per head arrays [24,n,6,32] -> mean over n)
def hm(k): return cat(k).astype(np.float64).mean(1)                              # [24,6,32]
m1, m2, clip = hm('m1'), hm('m2'), hm('clip')
ac = cat('ac').astype(np.float64).sum(2); acA = cat('acA').astype(np.float64).sum(2); acB = cat('acB').astype(np.float64).sum(2)   # [24,lag,6,32]
rho = ac / np.sqrt(acA * acB + 1e-30)
def q(x): return dict(mean=float(np.mean(x)), p10=float(np.quantile(x, .1)), p50=float(np.median(x)), p90=float(np.quantile(x, .9)))
st = {}
for b, l in enumerate(LAB):
    st[l] = dict(mean_r=q(m1[:, b].ravel()), var_r=q((m2[:, b] - m1[:, b] ** 2).ravel()), clip_rate=q(clip[:, b].ravel()),
                 rho={str(lag): q(rho[:, lag - 1, b].ravel()) for lag in (1, 2, 3, 4, 8, 16, 32)}, rho_mean_abs_1_32=float(np.abs(rho[:, :, b]).mean()), rho_sum_1_32_mean=float(rho[:, :, b].sum(1).mean()))
S['residual_stats'] = st
S['rho_curve_mean'] = {l: [float(x) for x in rho[:, :, b].mean((0, 2))] for b, l in enumerate(LAB)}
# ---- noise gain vs replay readout error
S['tables'] = {n: dict(mean_over_heads_by_width={l: float(T[:, b].mean()) for b, l in enumerate(LAB)}) for n, T in (('readout_err', ERR), ('G_diag', GD), ('G_signed', GS))}
ratio = GS / np.maximum(GD, 1e-30)
S['signed_over_diag'] = {l: dict(median=float(np.median(ratio[:, b])), p10=float(np.quantile(ratio[:, b], .1)), p90=float(np.quantile(ratio[:, b], .9)), gm=float(np.exp(np.log(np.maximum(ratio[:, b], 1e-30)).mean()))) for b, l in enumerate(LAB)}
rk = {}
for nm, T in (('G_diag', GD), ('G_signed', GS)):
    rk[nm] = dict(vs_readout_all=sp(T.ravel(), ERR.ravel()), per_width={l: sp(T[:, b], ERR[:, b]) for b, l in enumerate(LAB)}, within_head_width_order_agree=float(np.mean(np.argsort(np.argsort(T[:, :5], 1), 1) == np.argsort(np.argsort(ERR[:, :5], 1), 1))))
rk['G_diag_vs_G_signed'] = dict(all=sp(GD.ravel(), GS.ravel()), per_width={l: sp(GD[:, b], GS[:, b]) for b, l in enumerate(LAB)})
# existing tables (E-0179, 12 split178 traces, flat readout error through W projection = V8; C2; C5)
c2 = np.load(f'{R}/E-0179/agg2/cost2.npz')['c2']; c5 = np.load(f'{R}/E-0179/agg3/cost3.npz')['c5']
raw = [np.load(f'{R}/E-0179/agg2/raw_t{k}.npz') for k in range(12)]
s = np.zeros((24, 6, 32)); nn = 0
for z in raw: s += z['err'].astype(np.float64).sum(1); nn += z['err'].shape[1]
FLAT = (s.transpose(0, 2, 1).reshape(768, 6)) / nn
for nm, T in (('flat_proj_E0179', FLAT), ('C2', c2), ('C5', c5)):
    rk[nm + '_vs_G_diag'] = sp(T.ravel(), GD.ravel()); rk[nm + '_vs_G_signed'] = sp(T.ravel(), GS.ravel()); rk[nm + '_vs_readout'] = sp(T.ravel(), ERR.ravel())
    rk[nm + '_per_width_vs_Gdiag'] = {l: sp(T[:, b], GD[:, b]) for b, l in enumerate(LAB)}
S['rank_agreement'] = rk
# ---- plan level on the 16 E-0172 plans (truth = missing-exit share, nearest codec runs; 2-bit priced as nearest)
miss = {'HX1017': .87598, 'R6': .88574, 'R5': .89258, 'd': .90332, 'R7': .90625, 'c': .90918, 'SHAM': .91211, 'DB7': .91406, 'RS': .91895, 'R1': .92383, 'R2': .92480, 'R4': .92578, 'b': .92676, 'R3': .94141, 'a': .94531, 'G7': .95312}
def bits(f): d = torch.load(f, map_location='cpu', weights_only=False); return np.concatenate([d['plan'][k][0].numpy() for k in sorted(d['plan'])]).astype(int)
B = {p: bits(f'{R}/E-0172/plans/{p}.pt') for p in miss}
COL = {2: 5, 3: 1, 4: 2, 6: 3, 8: 4}; COLQ = {2: 0, 3: 1, 4: 2, 6: 3, 8: 4}
def ps(T, b, cols): idx = np.array([cols.get(x, -1) for x in b]); m = idx >= 0; return float(T[np.arange(768)[m], idx[m]].sum())
def score(vals, names):
    y = np.array([miss[p] for p in names]); x = np.array([vals[p] for p in names]); ok = tot = 0
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            dy = y[i] - y[j]
            if abs(dy) < 0.02: continue
            tot += 1; ok += np.sign(x[i] - x[j]) == np.sign(dy)
    return dict(rho=round(sp(x, y), 3), pairs=f'{ok}/{tot}')
pl = {}
for nm, T in (('G_diag', GD), ('G_signed', GS), ('readout_err_own_replay', ERR), ('flat_proj_E0179', FLAT), ('C2', c2)):
    for cn, cols in (('nearest', COL), ('quad', COLQ)):
        v = {p: ps(T, B[p], cols) for p in miss}; pl[f'{nm}|{cn}'] = dict(all=score(v, list(miss)), noG7=score(v, [p for p in miss if p != 'G7']))
S['plan_level_16plans_vs_E0172_exit'] = pl
json.dump(S, open(f'{O}/s1_summary.json', 'w'), indent=1)
np.savez(f'{O}/s1_tables.npz', readout_err=ERR, G_diag=GD, G_signed=GS, ref_energy=REF, flat=FLAT, labels=np.array(LAB), m1=m1, m2=m2, clip=clip, rho=rho)
print(json.dumps(S, indent=1)[:9000])

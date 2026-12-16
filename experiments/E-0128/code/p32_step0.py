"""E-0128 p32 step 0 (login node, numpy): FULL / DIAG / DG state costs per head x width -> pooled to the 96 groups of p27 -> state DP, KV fixed at K3, 82.18 MB (p27 DG82 budget rule).
Cost per head h, width b (nats per generated token, per entry weighted by G2 = mean squared adjoint):
  DG   = Eq. 8 (calib118_cost.npz): 1/2 sum_e G2_e E[err_e^2]  (one rounding, single snapshot)
  FULL = 1/2 [ MU2/(1-a)^2 + (C0 + 2 sum_{k=1..LAG} a^k Ck)/(1-a^2) ] ,  MU2 = sum_e G2 mu_e^2, C0 = E0 - MU2, Ck = Ek - MU2, E_l = mean_t sum_e G2 r_t r_(t-l)   (a = mean_t exp(g_t), clipped to <= 1-1/16384)
  DIAG = 1/2 E0 /(1-a^2)     (mu = 0, c(k>=1) = 0, identical marginal energy E0 = C0 + MU2)
usage: p32_step0.py <p32res_*.npz,...> <out.json>"""
import sys, os, json, numpy as np
res = sys.argv[1].split(','); outf = sys.argv[2]
sys.argv = ['mkjoint12', 'results/calib118_cost.npz', 'results/p32/_scratch']
sys.path.insert(0, 'code'); import mkjoint12 as M, enc128 as E
n = M.n; SW = M.SW
rank = E.load_rank('results/calib128.npz'); gid = np.zeros(n, int)
for j in range(24):
    for g in range(4): gid[j * 32 + rank[j, g * 8:(g + 1) * 8]] = 4 * j + g
Z = np.load('results/calib118_cost.npz'); DGh = Z['cost'].astype(float) * 1.0          # raw Eq. 8 per head (alpha = 1)
FULLN = np.zeros((n, 6)); NH = 4096; FULL = np.zeros((n, 6)); DIAG = np.zeros((n, 6)); info = {}
for f in res:
    R = np.load(f, allow_pickle=True); WID = [int(x) for x in R['widths']]; LAG = int(R['lag'])
    a = np.minimum(R['gamma'], 1 - 1 / 16384.)                        # [24,32]
    for i, b in enumerate(WID):
        E_ = R['wlag'][i]; MU2 = R['mu2w'][i]                         # [24,LAG+1,32], [24,32]
        C0 = E_[:, 0] - MU2; Ck = E_[:, 1:] - MU2[:, None]; ak = a[:, None] ** np.arange(1, LAG + 1)[None, :, None]
        full = 0.5 * (MU2 / (1 - a) ** 2 + (C0 + 2 * (ak * Ck).sum(1)) / (1 - a ** 2)); diag = 0.5 * E_[:, 0] / (1 - a ** 2)
        fn = 0.5 * (MU2 * ((1 - a ** NH) / (1 - a)) ** 2 + (C0 + 2 * (ak * Ck).sum(1)) * (1 - a ** (2 * NH)) / (1 - a ** 2)); FULLN[:, SW.index(b)] = fn.reshape(-1)
        c = SW.index(b); FULL[:, c] = full.reshape(-1); DIAG[:, c] = diag.reshape(-1)
        info[b] = dict(full_sum=float(full.sum()), diag_sum=float(diag.sum()), dg_sum=float(DGh[:, c].sum()), mu_share=float((MU2 / np.maximum(E_[:, 0], 1e-30)).mean()),
                       lag1_corr=float(np.mean(Ck[:, 0] / np.maximum(C0, 1e-30))), full_over_diag=float(full.sum() / diag.sum()))
def pool(C):
    g = np.zeros((96, 6))
    for h in range(n): g[gid[h]] += C[h]
    return g
def mono(g): return np.minimum.accumulate(g, axis=1)                       # width-increasing cost non-increasing
arms = dict(DG=pool(DGh), FULL=pool(FULL), DIAG=pool(DIAG), FULLN=pool(FULLN))
T = 82.18; W = json.load(open('results/p12/plans/kv_K3D82.json'))['W']; ref_bits = np.load('results/p12/plans/bits_K3D82.npy')
ref_sb = int(sum(M.hb(int(b)) for b in ref_bits) + M.QPH * n + 96); out = {}; bitsd = {}
for k, g in arms.items():
    best = None
    for dec in range(0, 60):
        bu = ref_sb // 128 - (M.QPH * n + 96) // 128 - dec
        ch, tt = M.dp(g, np.tile(8 * M.SU, (96, 1)), bu); bits = np.array([SW[ch[gid[h]]] for h in range(n)]); sb = int(sum(M.hb(int(b)) for b in bits) + M.QPH * n + 96)
        if sb <= ref_sb: best = (bits, tt, sb); break
    bitsd[k] = best[0]; out[k] = dict(state_bytes=best[2], ref_bytes=ref_sb, hist={int(w): int((best[0] == w).sum()) for w in SW}, dp_cost=float(best[1]))
    np.save(f'results/p32/bits_{k}82_K3.npy', best[0])
def cmp(A, B):
    ga = np.array([bitsd[A][np.where(gid == q)[0][0]] for q in range(96)]); gb = np.array([bitsd[B][np.where(gid == q)[0][0]] for q in range(96)])
    ba = np.array([M.hb(int(b)) for b in ga]); bb = np.array([M.hb(int(b)) for b in gb])
    return dict(groups_differ=int((ga != gb).sum()), frac_groups=float((ga != gb).mean()), frac_bytes_L1=float(np.abs(ba - bb).sum() / (2 * ba.sum())), frac_bytes_moved=float((ba != bb).astype(float) @ ba / ba.sum()))
out['cmp'] = {f'{A}_vs_{B}': cmp(A, B) for A, B in (('FULL', 'DIAG'), ('FULL', 'DG'), ('DIAG', 'DG'), ('FULLN', 'DIAG'), ('FULLN', 'DG'), ('FULLN', 'FULL'))}
out['costinfo'] = info
# rank agreement of FULL vs DIAG vs DG group costs per width
from scipy.stats import spearmanr
out['spearman_groups'] = {str(SW[c]): dict(FULL_DIAG=float(spearmanr(arms['FULL'][:, c], arms['DIAG'][:, c])[0]), FULL_DG=float(spearmanr(arms['FULL'][:, c], arms['DG'][:, c])[0]), DIAG_DG=float(spearmanr(arms['DIAG'][:, c], arms['DG'][:, c])[0])) for c in range(5)}
np.savez('results/p32/costs_step0.npz', FULLN=FULLN, FULL=FULL, DIAG=DIAG, DG=DGh, gid=gid)
json.dump(out, open(outf, 'w'), indent=1); print(json.dumps(out, indent=1))

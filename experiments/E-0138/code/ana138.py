"""E-0138 p1 stage 0/1 analysis (numpy only). usage: python3 ana138.py <dir with A_wt2.npz C_ce24.npz D_k2_8.npz [D_k2_24.npz] calib152.npz costs76_L0_5.npz> <out.json>
Writes the arm cost matrices (npz) and the checks."""
import sys, json, numpy as np
d, out = sys.argv[1], sys.argv[2]
def sp(a, b):
    a = np.asarray(a, float).ravel(); b = np.asarray(b, float).ravel(); ok = np.isfinite(a) & np.isfinite(b)
    ra = np.argsort(np.argsort(a[ok])).astype(float); rb = np.argsort(np.argsort(b[ok])).astype(float); return float(np.corrcoef(ra, rb)[0, 1])
def pr(a, b):
    a = np.log(np.maximum(a, 1e-30)); b = np.log(np.maximum(b, 1e-30)); return float(np.corrcoef(a, b)[0, 1])
W = [2, 3, 4, 6, 8, 16, 32]; R = {}
A = np.load(f'{d}/A_wt2.npz'); C152 = np.load(f'{d}/calib152.npz')
assert [int(x) for x in C152['widths']] == W
R['A_repro'] = {w: dict(spearman=sp(A['cost'][:, i], C152['cost'][:, i]), pearson_log=pr(A['cost'][:, i], C152['cost'][:, i])) for i, w in enumerate(W[:5])}
R['A_checks'] = dict(w32_max=float(np.abs(A['cost'][:, 6]).max()), w16_over_w2_median=float(np.median(A['cost'][:, 5] / np.maximum(A['cost'][:, 2 - 2], 1e-30))),
                     w16_over_w8_median=float(np.median(A['cost'][:, 5] / np.maximum(A['cost'][:, 4], 1e-30))),
                     max_abs_rel_diff_vs_calib152={w: float(np.max(np.abs(A['cost'][:, i] / np.maximum(C152['cost'][:, i], 1e-30) - 1))) for i, w in enumerate(W[:5])})
# arm B: A (calib152 cost) x c(tau/2, W=2048) of arXiv:2612.12939 Eq. 7-9; tau from the A run (Eq. 3)
tau = A['tau']; Wn = 2048.
def cc(lam, Wn): return 1.0 / (1.0 - lam / Wn * (1 - np.exp(-Wn / lam)))
cB = cc(tau / 2, Wn)
B = C152['cost'] * cB[:, None]
R['tau'] = dict(median=float(np.median(tau)), p10=float(np.percentile(tau, 10)), p90=float(np.percentile(tau, 90)), max=float(tau.max()), min=float(tau.min()),
                n_gt_2048=int((tau > 2048).sum()), n_gt_512=int((tau > 512).sum()), n_gt_16384=int((tau > 16384).sum()))
R['c_factor'] = dict(median=float(np.median(cB)), p90=float(np.percentile(cB, 90)), max=float(cB.max()), n_gt_1p5=int((cB > 1.5).sum()), n_gt_3=int((cB > 3).sum()))
R['B_vs_A_spearman_w2'] = sp(B[:, 0], C152['cost'][:, 0])
np.savez(f'{d}/arm_A.npz', cost=C152['cost']); np.savez(f'{d}/arm_B.npz', cost=B)
Cz = np.load(f'{d}/C_ce24.npz'); np.savez(f'{d}/arm_C.npz', cost=Cz['cost'])
R['C_split_half_spearman'] = {w: sp(Cz['cost_a'][:, i], Cz['cost_b'][:, i]) for i, w in enumerate(W[:5])}
R['C_sub64_vs_all_spearman'] = {w: sp(Cz['cost64'][:, i], Cz['cost'][:, i]) for i, w in enumerate(W[:5])}
R['C_checks'] = dict(w32_max=float(np.abs(Cz['cost'][:, 6]).max()), w16_over_w2_median=float(np.median(Cz['cost'][:, 5] / np.maximum(Cz['cost'][:, 0], 1e-30))), n_items=[int(x) for x in Cz['n_items']][:3])
R['C_vs_A_spearman'] = {w: sp(Cz['cost'][:, i], C152['cost'][:, i]) for i, w in enumerate(W[:5])}
R['C_over_A_ratio_by_band_w2'] = {f'L{lo}-{lo+5}': float(np.median(Cz['cost'][lo*32:(lo+6)*32, 0] / C152['cost'][lo*32:(lo+6)*32, 0])) for lo in range(0, 24, 6)}
R['Spearman_vs_tau_w2'] = dict(A=sp(C152['cost'][:, 0], tau), C=sp(Cz['cost'][:, 0], tau))
# p76 measured (heads 0..191, width 2)
M = np.load(f'{d}/costs76_L0_5.npz'); m = M['mean'][:192, 0]
R['vs_p76_measured_w2_layers0_5'] = {k: sp(v[:192, 0], m) for k, v in dict(A=C152['cost'], B=B, C=Cz['cost']).items()}
R['vs_p76_measured_w2_layers0_5_by_layer'] = {k: [sp(v[j*32:(j+1)*32, 0], m[j*32:(j+1)*32]) for j in range(6)] for k, v in dict(A=C152['cost'], B=B, C=Cz['cost']).items()}
for nm in ('D_k2_8', 'D_k2_24'):
    try: Dz = np.load(f'{d}/{nm}.npz')
    except Exception: continue
    R[nm] = dict(split_half_spearman={w: sp(Dz['cost_a'][:, i], Dz['cost_b'][:, i]) for i, w in enumerate(W[:5])},
                 sub64_vs_all={w: sp(Dz['cost64'][:, i], Dz['cost'][:, i]) for i, w in enumerate(W[:5])},
                 frac_negative_w2=float((Dz['cost'][:, 0] < 0).mean()), w32_max=float(np.abs(Dz['cost'][:, 6]).max()),
                 vs_A_spearman_w2=sp(Dz['cost'][:, 0], C152['cost'][:, 0]), vs_C_spearman_w2=sp(Dz['cost'][:, 0], Cz['cost'][:, 0]),
                 n_caps=int(sum(1 for s in Dz['seq_loss'] if s is not None)))
    np.savez(f'{d}/arm_{nm}.npz', cost=Dz['cost'])
json.dump(R, open(out, 'w'), indent=1); print(json.dumps(R, indent=1)[:6000])

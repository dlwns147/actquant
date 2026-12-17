"""E-0139 p4 analysis: srp1 swap contrast Delta = G29 - G1, G_h = X_h4 - X_h6, for X = R (re-injection), A (Eq. 8), V, U, C^W.
usage: python3 ana139d.py sums.npz [out.json]"""
import sys, json
import numpy as np, torch
d = np.load(sys.argv[1], allow_pickle=True); J = 21
E = torch.load('/SSD/actquant_rloop/E-0138/p2_E_h2048.pt', map_location='cpu', weights_only=False)
n = len(d['meta']); tr = d['meta'][:, 0]; ntr = len(np.unique(tr)); assert n == 237 and ntr == 24
X = {k: d[k] for k in 'VUCR'}                 # [cut, width(4,6,16,32), head]
X['A'] = d['A']                               # [cut, width(4,6), head]
stored = E['cost'].double().numpy().reshape(24, 32, 7)[J]
A_re = d['A'].sum(0) / (2 * n)
chk = json.loads(str(d['chk']))
chk['A_vs_stored_rel_max_L21'] = float(np.max(np.abs(A_re.T - stored[:, [2, 3]]) / stored[:, [2, 3]]))
chk['A_stored_h1_h29_w4_w6'] = stored[[1, 29]][:, [2, 3]].tolist()
price = lambda k, sel: X[k][sel].sum(0) / (2 * len(sel))        # same normalisation as the arm E cost table
def stats(k, sel):
    p = price(k, sel); g1, g29 = p[0, 1] - p[1, 1], p[0, 29] - p[1, 29]
    return dict(p14=p[0, 1], p16=p[1, 1], p294=p[0, 29], p296=p[1, 29], G1=g1, G29=g29, contrast=g29 - g1, margin=(g29 - g1) / (abs(g1) + abs(g29)))
idx = [np.where(tr == t)[0] for t in range(ntr)]; rng = np.random.default_rng(0)
boots = [np.concatenate([idx[t] for t in rng.integers(0, ntr, ntr)]) for _ in range(10000)]
out = dict(n_cuts=n, n_traces=ntr, chk=chk)
for k in ['R', 'A', 'V', 'U', 'C']:
    o = stats(k, np.arange(n))
    bs = [stats(k, s) for s in boots]
    for q in ('contrast', 'margin', 'G1', 'G29'): o[q + '_ci95'] = np.percentile([b[q] for b in bs], [2.5, 97.5]).tolist()
    o['boot_frac_contrast_neg'] = float(np.mean([b['contrast'] < 0 for b in bs]))
    o['leave_one_trace_out_contrast_minmax'] = [f([stats(k, np.where(tr != t)[0])['contrast'] for t in range(ntr)]) for f in (min, max)]
    per = [stats(k, i)['contrast'] for i in idx]; o['traces_positive'] = int(sum(v > 0 for v in per))
    o['halves_even_odd'] = [stats(k, np.where(tr % 2 == r)[0])['contrast'] for r in (0, 1)]
    s = np.array([stats(k, i)['contrast'] * len(i) / n for i in idx]); o['top_trace_share_of_contrast'] = float(s[np.argmax(np.abs(s))] / s.sum())
    out[k] = o
# A6 per cell: V vs A, U vs a^2 V is not directly available (a varies in time); report ratios and normalised cross term
cells = {}
for h in (1, 29):
    for wi, b in enumerate((4, 6, 16)):
        V, U, C, R = (X[k][:, wi, h].sum() / (2 * n) for k in 'VUCR')
        c = dict(V=V, U=U, C=C, R=R, identity_gap=(V - U - 2 * C - R) / V, corr_AE_xi=C / np.sqrt(U * R), U_over_V=U / V, R_over_V=R / V)
        if b != 16:
            A = X['A'][:, wi, h].sum() / (2 * n); c.update(A=A, V_over_A=V / A, R_over_A=R / A)
        cells[f'h{h}_w{b}'] = {k: float(v) for k, v in c.items()}
out['cells'] = cells
a = np.exp(E['mean_logdecay'].numpy().reshape(24, 32)[J][[1, 29]]); out['mean_decay_h1_h29'] = a.tolist()
json.dump(out, open(sys.argv[2], 'w') if len(sys.argv) > 2 else sys.stdout, indent=1, default=float)

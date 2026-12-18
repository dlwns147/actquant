"""E-0145 analysis: python ana145.py <outdir> -> results/ana.json. cells a = (E2, E3, L2, L3) = (L1h25 w2, L1h25 w3, L12h6 w2, L12h6 w3), sigma = (1,-1,-1,1)."""
import glob, json, sys, numpy as np, torch
OUT = sys.argv[1]; SIG = np.array([1, -1, -1, 1.]); STORED = {0: 0.0021308040176037935, 1: 0.0027723031767781237}
GAP = STORED
CELLS = [(1, 25, 2), (1, 25, 3), (12, 6, 2), (12, 6, 3)]
res = {}
for seed in (0, 1):
    rows = []
    for f in sorted(glob.glob(f'{OUT}/s{seed}_w*_r*.pt')):
        rep = int(f.rsplit('_r', 1)[1].split('.')[0])
        for r in torch.load(f, weights_only=False)['rows']: r['rep'] = rep; rows.append(r)
    key = {}
    for r in rows: key.setdefault((r['win'], r['rep'] if 'rep' in r else 0, r['t']), {})[(r['layer'], r['head'], r['width'])] = r
    snaps = [(k, v) for k, v in key.items() if len(v) == 4]
    W = sorted({k[0] for k, _ in snaps})
    def per_win(fn):
        out = []
        for w in W:
            m = [float(np.dot(SIG, [fn(v[c]) for c in CELLS])) for k, v in snaps if k[0] == w]
            out.append(np.mean(m))
        return np.array(out)
    fns = dict(K1=lambda r: 0.5 * r['dL'] ** 2, OP=lambda r: r['op'], LIN=lambda r: 0.5 * r['lin'] ** 2)
    d = dict(n_win=len(W), n_snap=len(snaps), stored_M_OP=STORED[seed], gap=GAP[seed])
    pw = {k: per_win(f) for k, f in fns.items()}
    n = len(W)
    for k, v in pw.items(): d[f'M_{k}'] = float(v.mean()); d[f'SE_M_{k}'] = float(v.std(ddof=1) / np.sqrt(n))
    t_same = pw['OP'] - pw['K1']; d['T_same'] = float(t_same.mean()); d['SE_T_same'] = float(t_same.std(ddof=1) / np.sqrt(n))
    d['T_stored'] = STORED[seed] - d['M_K1']; d['SE_T_stored'] = d['SE_M_K1']
    d['M_K1_ci95'] = [d['M_K1'] - 1.96 * d['SE_M_K1'], d['M_K1'] + 1.96 * d['SE_M_K1']]
    # per cell means
    for c in CELLS:
        vals = {k: np.mean([f(v[c]) for _, v in snaps]) for k, f in fns.items()}
        d[f'cell_{c}'] = {k: float(x) for k, x in vals.items()}
        d[f'cell_{c}']['mean_abs_dL'] = float(np.mean([abs(v[c]['dL']) for _, v in snaps]))
        d[f'cell_{c}']['mean_signed_dL'] = float(np.mean([v[c]['dL'] for _, v in snaps]))
    # A3 / S,O,N decomposition of M_K1 - M_OP (donor residual = snapshot residual -> S = 0)
    Om = per_win(lambda r: 0.5 * r['lin'] ** 2 - r['op']); Nm = per_win(lambda r: 0.5 * r['dL'] ** 2 - 0.5 * r['lin'] ** 2)
    d['sum_sigma_O'] = float(Om.mean()); d['SE_O'] = float(Om.std(ddof=1) / np.sqrt(n)); d['sum_sigma_N'] = float(Nm.mean()); d['SE_N'] = float(Nm.std(ddof=1) / np.sqrt(n))
    # window-bootstrap of M_K1
    rng = np.random.default_rng(0); b = [pw['K1'][rng.integers(0, n, n)].mean() for _ in range(4000)]
    d['M_K1_boot95'] = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
    d['frac_windows_M_K1_pos'] = float((pw['K1'] > 0).mean())
    # split halves by window parity
    d['M_K1_even_odd'] = [float(pw['K1'][::2].mean()), float(pw['K1'][1::2].mean())]
    res[f's{seed}'] = d
json.dump(res, open(sys.argv[2] if len(sys.argv) > 2 else '/dev/stdout', 'w'), indent=1)

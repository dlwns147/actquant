"""E-0128 p70: KV unit costs (16 units x widths 4,3,2) + additivity. usage: python3 code/ana_p70.py <cells dir> <out dir>
cost(u,w) = mean over 64 windows of JSD(ref, cell) (last 512 tokens; ref = unquantized KV + fp32 state + fp32 compute, W4 weights; cell = ONLY unit u quantized). u = 2*l + (0 K | 1 V), l = attention layer 0..7.
Writes <out>/costs70.npz (mean, se [16,3], per-window x [16,3,64]) and stats70.json (resolution >2 SE unpaired/paired-vs-next-width, monotonicity, additivity whole vs sum of units)."""
import sys, json, os, numpy as np
cd, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
ld = lambda t: (lambda f: np.array(json.load(open(f))['per_item'], float) if os.path.exists(f) else None)(f'{cd}/PLAN_{t}_m1000_s128.json')
WS = [4, 3, 2]; X = np.full((16, 3, 64), np.nan)
for l in range(8):
    for k, kv in enumerate('kv'):
        for i, w in enumerate(WS):
            x = ld(f'K_{l}_{kv}_{w}')
            if x is not None: X[2 * l + k, i] = x
mean = X.mean(2); se = X.std(2, ddof=1) / 8; meas = ~np.isnan(mean); np.savez(f'{out}/costs70.npz', mean=mean, se=se, meas=meas, x=X)
z = mean / se; st = dict(n_cells=int(meas.sum()))
st['frac_over_2se'] = {w: float((z[:, i] > 2).mean()) for i, w in enumerate(WS)}; st['min_z'] = {w: float(np.nanmin(z[:, i])) for i, w in enumerate(WS)}
d = np.diff(X, axis=1)   # 3-4, 2-3 paired per window
pz = d.mean(2) / (d.std(2, ddof=1) / 8)
st['paired_step_z'] = dict(w4_to_3=pz[:, 0].tolist(), w3_to_2=pz[:, 1].tolist())
st['monotone_means'] = float(((mean[:, 0] <= mean[:, 1]) & (mean[:, 1] <= mean[:, 2])).mean())
st['monotone_paired_2se'] = float(((pz > 2).all(1)).mean())
st['mean_e6'] = {w: float(mean[:, i].mean() * 1e6) for i, w in enumerate(WS)}; st['unit_e6'] = {f'{"KV"[u % 2]}{u // 2}': [round(float(mean[u, i] * 1e6), 1) for i in range(3)] for u in range(16)}
add = {}
Wc = {}
for n, wl in (('U_4', None), ('U_3', None), ('U_2', None), ('X_C72', 'C72'), ('X_C82', 'C82'), ('X_C93', 'C93')):
    g = ld(n)
    if g is None: continue
    if wl is None: w = int(n[2]); S = sum(X[u, WS.index(w)] for u in range(16))
    else:
        W = json.load(open(f'results/p70/xw/xw_{wl}.json'))['W']; S = 0
        for l in range(8):
            for k in range(2):
                ws = {W[l][h][k] for h in range(4)}; assert len(ws) == 1; S = S + X[2 * l + k, WS.index(ws.pop())]
    df = g - S; add[n] = dict(whole_e6=float(g.mean() * 1e6), sum_units_e6=float(S.mean() * 1e6), ratio=float(g.mean() / S.mean()), diff_e6=float(df.mean() * 1e6), diff_se_e6=float(df.std(ddof=1) / 8 * 1e6), diff_z=float(df.mean() / (df.std(ddof=1) / 8)))
st['additivity'] = add; json.dump(st, open(f'{out}/stats70.json', 'w'), indent=1); print(json.dumps(st, indent=1))

"""mkexch190.py: attempt 2 falsifier plans (plan.md Stage 5): equal-byte block exchanges BETWEEN layers from the attempt-2 plan W5S (from DB7 the two units agree on 9 of 10 blocks, so that base cannot separate them; seen on predictions only, no KL read). For (A, B): layer A gives, layer B takes, exactly U units (256 B). Inside A the cheapest set of width steps down, inside B the best set of steps up, both by an exact DP on the SAME O cost
(within a layer absolute and scaled O rank alike, so the choice of heads favours neither unit). Predicted change: absolute O and O / residual norm. Writes code/bits_X_A_B.npy and results/exch190.json. usage (repo root): mkexch190.py"""
import numpy as np, glob, sys, json
sys.path.insert(0, 'experiments/E-0190/code'); import gate190w as GW
AL = GW.AL; D = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0190/'; X = 'experiments/E-0190/'; W = AL.MENU; U = np.array(AL.UNITS); BLK = 64
S = GW.load(D + 'out/w'); fi = {'A': 1, 'B': 0}; c = AL.iso(GW.cost(S, lambda d: True, lambda d: fi[d['own']], 'Oc')); z = [np.load(f) for f in sorted(glob.glob(D + 'out/rec190n/*.resid.npz'))]; n = sum(len(x['rids']) for x in z); h2 = np.concatenate([x['h2'] for x in z]).mean(0)
p2 = GW.plan(c / np.repeat(h2, 32)[:, None]); np.save(X + 'code/bits_W5S.npy', p2); b0 = GW.idx_of(p2)
PAIRS = [(0, 21), (0, 23), (0, 12), (2, 15), (4, 21), (6, 23), (8, 19), (10, 21), (12, 23), (14, 20)]


def best(j, units, sign):
    """min cost change over head moves of layer j whose byte change is exactly sign * units (down: sign -1, only lower widths; up: only higher)"""
    INF = 1e30; f = np.full(units + 1, INF); f[0] = 0; tr = []
    for h in range(32 * j, 32 * j + 32):
        g = f.copy(); t = np.full(units + 1, -1)
        for w in range(5):
            d = sign * int(U[w] - U[b0[h]])
            if d <= 0 or d > units: continue
            v = f[:units + 1 - d] + c[h, w] - c[h, b0[h]]; k = v < g[d:]; g[d:][k] = v[k]; t[d:][k] = w
        tr.append(t); f = g
    assert f[units] < INF, (j, units, sign); u = units; mv = {}
    for i in range(31, -1, -1):
        w = tr[i][u]
        if w >= 0: h = 32 * j + i; mv[h] = int(w); u -= sign * int(U[w] - U[b0[h]])
    assert u == 0; return float(f[units]), mv


o = []
for A, B in PAIRS:
    ld, md = best(A, BLK, -1); lu, mu = best(B, BLK, 1); b = b0.copy()
    for h, w in {**md, **mu}.items(): b[h] = w
    w = np.array(W)[b]; assert int(U[b].sum()) == int(U[b0].sum()); nm = f'X_{A}_{B}'; np.save(X + f'code/bits_{nm}.npy', w); r = dict(name=nm, give=A, take=B, heads=len(md) + len(mu), abs_change=ld + lu, scaled_change=ld / h2[A] + lu / h2[B]); r['scaled_change'] = float(r['scaled_change']); r['disagree'] = bool(r['abs_change'] * r['scaled_change'] < 0); o.append(r); print(r)
json.dump(dict(resid_histories=n, resid=h2.tolist(), exchanges=o, base_abs=float(c[np.arange(768), b0].sum()), base_scaled=float((c / np.repeat(h2, 32)[:, None])[np.arange(768), b0].sum()), attempt2_mean_bits=p2.reshape(24, 32).mean(1).round(2).tolist()), open(X + 'results/exch190.json', 'w'), indent=1)
print(n, 'histories; attempt 2 plan', p2.reshape(24, 32).mean(1).round(1).tolist())

"""decomp185.py OUT.json PROBE.npz...: (1) Exp 0 rho decomposed: W = within (hist, slot, layer, width) over heads; L = across layers (layer means)
within (hist, slot, width); for oracle and oraclew. (2) Fisher ceiling proxy split W / L from the sens files. (3) the frozen plan-level rejection test."""
import sys, json, glob, numpy as np, torch, pandas as pd
sys.path.insert(0, '/SSD/actquant_rloop/E-0185/code')
import ana185 as A
out_f = sys.argv[1]; files = sys.argv[2:]
HXP = '/SSD/actquant_rloop/E-0183/plans/HX1017.pt'; PD = '/SSD/actquant_rloop/E-0184/plans'
ldp = lambda p: torch.load(p, weights_only=False)['plan']
hx = ldp(HXP); bits0 = np.array([[int(hx[j][0][h]) for h in range(32)] for j in range(24)])
PRED = ['e2', 'omega', 'causal', 'ev8']
recs = []; hid = 0
for f in files:
    z = np.load(f, allow_pickle=True); nrow = len(z['probe_slots'])
    for j in range(24):
        if f'L{j}_or_n' not in z: continue
        om = z[f'L{j}_omega']; n_ = z[f'L{j}_or_n']; live = z[f'L{j}_or_live'] > 0
        e2 = z[f'L{j}_or_e2']; ca = z[f'L{j}_or_causal']; orc = z[f'L{j}_or_oracle']; orw = z[f'L{j}_or_oraclew']; wc = z[f'L{j}_or_wcov']
        er = z[f'L{j}_or_erow']; ev = z[f'L{j}_or_ev8']; omg = (er * om[None, None]).sum(-1)
        for si in range(len(n_)):
            for r in range(nrow):
                if not live[si, r].all(): continue
                for h in range(e2.shape[-1]):
                    recs.append((hid + r, j, int(n_[si]), h, int(bits0[j, h]), e2[si, r, h], omg[si, r, h], ca[si, r, h], ev[si, r, h], orc[si, r, h], orw[si, r, h], wc[si, r] >= 64))
    hid += nrow
df = pd.DataFrame(recs, columns=['hist', 'layer', 'n', 'head', 'bits'] + PRED + ['oracle', 'oraclew', 'wok'])
res = {'n_slots': len(df)}

def gspear(d, keys, tgt):
    cols = PRED + [tgt]; Rk = d.groupby(keys)[cols].rank(); Rk[keys] = d[keys].values
    Cc = Rk[cols] - Rk.groupby(keys)[cols].transform('mean'); Cc[keys] = d[keys].values; cnt = Cc.groupby(keys)[tgt].count(); o = {}
    for p in PRED:
        num = (Cc[p] * Cc[tgt]).groupby([Cc[k] for k in keys]).sum()
        den = np.sqrt((Cc[p] ** 2).groupby([Cc[k] for k in keys]).sum() * (Cc[tgt] ** 2).groupby([Cc[k] for k in keys]).sum())
        o[p] = (num / den.replace(0, np.nan))[cnt >= 4].groupby(level='hist').mean()
    return pd.DataFrame(o)
fin = lambda v: v[np.isfinite(v)]
for tgt in ('oracle', 'oraclew'):
    d = df if tgt == 'oracle' else df[df['wok']]
    for mode in ('W', 'L'):
        if mode == 'W': per = gspear(d, ['hist', 'n', 'layer', 'bits'], tgt)
        else:
            g = d.groupby(['hist', 'n', 'layer', 'bits'])[PRED + [tgt]].mean().reset_index(); per = gspear(g, ['hist', 'n', 'bits'], tgt)
        r = {f'rho_{p}': A.boot(fin(per[p].values)) for p in PRED}
        r['causal_minus_e2'] = A.boot(fin((per['causal'] - per['e2']).values)); r['omega_minus_e2'] = A.boot(fin((per['omega'] - per['e2']).values))
        res[f'{mode}_{tgt}'] = r
        res[f'{mode}_{tgt}_per_hist'] = {p: [float(x) for x in per[p].values] for p in PRED}

# (2) Fisher ceiling proxy split
SW, HOR = 16, 64; rng = np.random.default_rng(0); U = rng.standard_normal((24, 32, 128)); U /= np.linalg.norm(U, axis=-1, keepdims=True)
def rr(X, Y):
    from scipy.stats import rankdata
    rx = np.apply_along_axis(rankdata, -1, X); ry = np.apply_along_axis(rankdata, -1, Y); rx -= rx.mean(-1, keepdims=True); ry -= ry.mean(-1, keepdims=True)
    return (rx * ry).sum(-1) / np.sqrt((rx * rx).sum(-1) * (ry * ry).sum(-1) + 1e-30)
ce = {'dir_W': [], 'dir_L': [], 'norm_W': [], 'norm_L': []}
for f in sorted(glob.glob('/SSD/actquant_rloop/E-0185/sens/sens_e0_*.npz')):
    z = np.load(f); G = z['G16']; sc = z['sc'].astype(np.float64); T = G.shape[1]; wn, wd = [], []
    for t0 in range(0, T - HOR, SW):
        g = G[:, t0 + 1:t0 + 1 + HOR].astype(np.float64) * sc[None, None, :, None, None]
        wn.append((g * g).sum((1, 4))); wd.append((np.einsum('stjhv,jhv->stjh', g, U) ** 2).sum(1))
    for nm, W in (('norm', np.stack(wn, 1)), ('dir', np.stack(wd, 1))):       # [S, slots, 24, 32]
        vw, vl = [], []
        for b in np.unique(bits0):
            for j in range(24):
                m = bits0[j] == b
                if m.sum() >= 4: vw.append(np.nanmean(rr(W[0][:, j, m], W[1][:, j, m])))
            lm = [(W[0][:, j, bits0[j] == b].mean(-1), W[1][:, j, bits0[j] == b].mean(-1)) for j in range(24) if (bits0[j] == b).any()]
            if len(lm) >= 4: vl.append(np.nanmean(rr(np.stack([x for x, _ in lm], -1), np.stack([y for _, y in lm], -1))))
        ce[f'{nm}_W'].append(float(np.mean(vw))); ce[f'{nm}_L'].append(float(np.mean(vl)))
res['ceiling_per_hist'] = ce
for k, v in ce.items():
    b = A.boot(np.array(v)); r2 = 2 * b['m'] / (1 + b['m']); res[f'ceiling_{k}'] = dict(split_half=b, sb2=r2, ceiling=float(np.sqrt(max(r2, 0))))

# (3) plan-level test (frozen 12-21)
hd = df.assign(r_omega=df['omega'] / df['e2'].clip(lower=1e-30), r_causal=df['causal'] / df['e2'].clip(lower=1e-30),
               r_oraclew=df['oraclew'] / df['e2'].clip(lower=1e-30), r_oracle=df['oracle'] / df['e2'].clip(lower=1e-30))
def head_tab(d):
    t = d.groupby(['layer', 'head']).agg(e2=('e2', 'median'), r_omega=('r_omega', 'median'), r_causal=('r_causal', 'median'), r_oracle=('r_oracle', 'median'))
    w = d[d['wok']].groupby(['layer', 'head'])['r_oraclew'].median(); t['r_oraclew'] = w
    arr = {c: np.full((24, 32), np.nan) for c in t.columns}
    for (j, h), row in t.iterrows():
        for c in t.columns: arr[c][j, h] = row[c]
    return arr
plans = {nm: np.array([[int(ldp(f'{PD}/{nm}.pt')[j][0][h]) for h in range(32)] for j in range(24)]) for nm in ('Wp', 'Wc', 'Weq', 'Weq03', 'Weq46', 'Wq03')}
# empirical per-layer width medians of e2 (sensitivity)
lw = df.groupby(['layer', 'bits'])['e2'].median()
def prices(arr, mode):
    def e2at(b):
        if mode == '4pow': return arr['e2'] * 4.0 ** (bits0 - b)
        out = np.array(arr['e2'], float)
        for j in range(24):
            for h in range(32):
                b0 = bits0[j, h]; bb = b[j, h]
                if bb != b0:
                    a0 = lw.get((j, b0)); a1 = lw.get((j, bb))
                    out[j, h] = out[j, h] * (a1 / a0 if (a0 and a1 is not None and np.isfinite(a1)) else 4.0 ** (b0 - bb))
        return out
    P = {}
    for nm, b in plans.items():
        e0 = arr['e2']; e1 = e2at(b)
        P[nm] = {'e2': float(np.nansum(e1 - e0))}
        for k in ('omega', 'causal', 'oraclew', 'oracle'):
            r = np.nan_to_num(arr[f'r_{k}']); P[nm][k] = float(np.nansum(r * (e1 - e0)))
    return P
def rule(P, k):
    c = {n: P[n][k] for n in plans}
    return bool(c['Wp'] < c['Wc'] and c['Wp'] < c['Wq03'] < c['Wc'] and c['Wp'] < c['Weq'] < c['Wc'] and (c['Weq46'] - c['Wp']) > (c['Weq03'] - c['Wp']))
KS = ('e2', 'omega', 'causal', 'oraclew', 'oracle')
for mode in ('4pow', 'empirical'):
    arr = head_tab(hd); P = prices(arr, mode)
    res[f'plan_{mode}'] = dict(dC=P, PASS={k: rule(P, k) for k in KS})
# bootstrap over histories (4pow)
H = df['hist'].unique(); cnt = {k: 0 for k in KS}; NB = 200
for i in range(NB):
    s = rng.choice(H, len(H)); d = pd.concat([hd[hd['hist'] == x] for x in s]); P = prices(head_tab(d), '4pow')
    for k in KS: cnt[k] += rule(P, k)
res['plan_4pow']['boot_share_pass'] = {k: cnt[k] / NB for k in KS}
json.dump(res, open(out_f, 'w'), indent=1, default=float); print(json.dumps(res, indent=1, default=float))

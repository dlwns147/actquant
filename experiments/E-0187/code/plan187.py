"""E-0187 step 3: rerun E-0185's FROZEN plan-level rejection test (E-0185 log 21:58; code E-0185/code/decomp185.py part (3), copied unchanged
below except the width response) with the MEASURED per-head width response in place of the assumed 4^(b0 - b).
E-0185: per head, e2_h(b0) = median per-write residual energy at the HX1017 width (Exp 0, 16 e0gen histories), and e2_h(b) = e2_h(b0) * 4^(b0 - b);
price_P(h, b) = r_P(h) e2_h(b), r_P = median(P / e2) per head; dC(plan) = sum_h price(h, b_plan) - price(h, b_HX) over the E-0184 plans W+ (Wp),
Wc, Weq, Weq03, Weq46, Wq03; PASS iff dC(W+) < dC(Wc) AND dC(W+) < dC(Wq03) < dC(Wc) AND dC(W+) < dC(Weq) < dC(Wc) AND donor
dC(Weq46) - dC(W+) > dC(Weq03) - dC(W+). Result then: NO price passes under 4^db (check c1: 'holds under the assumed width scaling only').
Here (modes):
  meas_eps  e2_h(b) = e2_h(b0) * eps_h(HX, b) / eps_h(HX, b0)   (the table's measured per-write injection energy, deployed layout; CAL + HO pooled)
  meas_read e2_h(b) = e2_h(b0) * D_h(HX, b) / D_h(HX, b0)       (the table's measured read error)
  4pow      the original (reproduces E-0185 r40 as a check)
The Exp 0 probe histories (e0gen, C prompts) are disjoint from every E-0187 table set; the response is a per-head ratio, so the Exp-0 level
stays E-0185's. usage (container, CPU): plan187.py out.json REPLAY_DIR MANIFEST PROBE.npz..."""
import sys, json, glob, os
import numpy as np, torch, pandas as pd
out_f, RD, MAN = sys.argv[1:4]; files = sys.argv[4:]
HXP = '/SSD/actquant_rloop/E-0183/plans/HX1017.pt'; PD = '/SSD/actquant_rloop/E-0184/plans'
ldp = lambda p: torch.load(p, weights_only=False)['plan']
hx = ldp(HXP); bits0 = np.array([[int(hx[j][0][h]) for h in range(32)] for j in range(24)])
PRED = ['e2', 'omega', 'causal', 'ev8']; MENU = [2, 3, 4, 6, 8]
# ---- Exp 0 records (decomp185 lines 10-26, unchanged)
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
# ---- measured width response from the E-0187 table (CAL + HO pooled)
man = json.load(open(MAN)); acc = None
for g in man['sets']['cal'] + man['sets']['ho']:
    z = np.load(f'{RD}/{g}.npz')
    if acc is None: acc = {k: np.zeros_like(z[k], dtype=np.float64) for k in ('rerr', 'e2c', 'nc', 'nst')}; LAY = list(z['layouts']); W = list(z['widths'])
    for k in acc: acc[k] += z[k]
li = LAY.index('HX'); EPS = (acc['e2c'] / np.maximum(acc['nc'], 1))[:, li, :].reshape(24, 32, 5); RD_ = (acc['rerr'] / np.maximum(acc['nst'][:, None, None], 1))[:, li, :].reshape(24, 32, 5)


def resp(mode, j, h, b, b0):
    if mode == '4pow' or b not in W or b0 not in W: return 4.0 ** (b0 - b)     # widths outside the table menu keep the assumed law (counted below)
    X = EPS if mode == 'meas_eps' else RD_
    return X[j, h, W.index(b)] / max(X[j, h, W.index(b0)], 1e-30)


def prices(arr, mode):
    def e2at(b):
        out = np.array(arr['e2'], float)
        for j in range(24):
            for h in range(32):
                if b[j, h] != bits0[j, h]: out[j, h] = out[j, h] * resp(mode, j, h, int(b[j, h]), int(bits0[j, h]))
        return out
    P = {}
    for nm, b in plans.items():
        e0 = arr['e2']; e1 = e2at(b); P[nm] = {'e2': float(np.nansum(e1 - e0))}
        for k in ('omega', 'causal', 'oraclew', 'oracle'):
            r = np.nan_to_num(arr[f'r_{k}']); P[nm][k] = float(np.nansum(r * (e1 - e0)))
    return P


def rule(P, k):
    c = {n: P[n][k] for n in plans}
    return bool(c['Wp'] < c['Wc'] and c['Wp'] < c['Wq03'] < c['Wc'] and c['Wp'] < c['Weq'] < c['Wc'] and (c['Weq46'] - c['Wp']) > (c['Weq03'] - c['Wp']))


KS = ('e2', 'omega', 'causal', 'oraclew', 'oracle'); res = {}
arr = head_tab(hd)
for mode in ('4pow', 'meas_eps', 'meas_read'):
    P = prices(arr, mode); res[f'plan_{mode}'] = dict(dC=P, PASS={k: rule(P, k) for k in KS})
rng = np.random.default_rng(0); H = df['hist'].unique(); NB = 200
for mode in ('meas_eps', 'meas_read'):
    cnt = {k: 0 for k in KS}
    for i in range(NB):
        s = rng.choice(H, len(H)); d = pd.concat([hd[hd['hist'] == x] for x in s]); P = prices(head_tab(d), mode)
        for k in KS: cnt[k] += rule(P, k)
    res[f'plan_{mode}']['boot_share_pass'] = {k: cnt[k] / NB for k in KS}
moved = {nm: [(j, h, int(bits0[j, h]), int(b[j, h])) for j in range(24) for h in range(32) if b[j, h] != bits0[j, h]] for nm, b in plans.items()}
res['response_used'] = {nm: dict(n_moved=len(m), n_outside_menu=sum(1 for _, _, b0, b in m if b not in W or b0 not in W), median_meas_eps_over_4pow=float(np.median([resp('meas_eps', j, h, b, b0) / resp('4pow', j, h, b, b0) for j, h, b0, b in m])) if m else None)
                        for nm, m in moved.items()}
json.dump(res, open(out_f, 'w'), indent=1, default=float); print(json.dumps(res, indent=1, default=float))

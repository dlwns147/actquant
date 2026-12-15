"""E-0132 p2 step 2b: re-run the K2 lookup at the MEASURED eviction loss c (accuracy pt per evicted token, c_est.py) converted to v1-JSD units by s = accuracy pt per unit JSD.
usage: python3 k2c.py   (reuses k2_lookup.py's ledger: f2, f3, L_M, lens120; prints picks + byte distances to the scored cells)"""
import sys, os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); E8 = os.path.join(HERE, '..', '..', 'E-0128')
sys.path.insert(0, os.path.join(E8, 'code')); import enc128 as E
E.set_ring(os.path.join(E8, 'code', 'reservation.json'))
fr = np.load(os.path.join(E8, 'results/dp/v1/front.npz')); f2, f3, cost, S = fr['f2'].astype(float), fr['f3'].astype(float), fr['cost'], fr['S']
Ls = np.array(json.load(open(os.path.join(E8, 'results/lens120.json'))), float); FIX = E.RING + E.QRING + E.STAGE; SCR = 2260.0
LM = lambda M, a, b: (M * 1e6 - b - FIX) / (a + SCR)
ev = lambda M, a, b: np.maximum(0, Ls[None, :] - LM(M, a, b)[:, None]).mean(1)
picks = json.load(open(os.path.join(E8, 'results/dp/v1/picks.json'))); P3H = {96: '96_8192', 128: '128_16384'}
REF = {'K3-S20': (6656, 23.34e6), 'K3-S30': (6656, 33.34e6), 'K3-fp32': (6656, 51.51e6)}
cest = json.load(open(os.path.join(HERE, '..', 'results', 'c_est.json')))
out = {}
for lab, cacc in (('all caps', cest['all arms, caps 96-192']['beta_pt_per_1k'] / -1000), ('96/128 only', cest['all arms, caps 96,128']['beta_pt_per_1k'] / -1000)):
    for s in (1e4, 2e4, 4e4):
        c = cacc / s
        print(f'== c_acc {cacc:.2e} pt/token ({lab}), s = {s:.0e} pt/JSD -> c = {c:.2e} JSD/token')
        for M in (96, 128):
            lm = LM(M, f2, f3); ok = lm >= 1024; e = np.zeros(len(cost)); e[ok] = ev(M, f2[ok], f3[ok])
            pr = np.where(ok, cost + c * e, np.inf); i = int(np.argmin(pr)); j = picks[P3H[M]]
            d = lambda a, b: f'KV {100*(f2[i]/a-1):+.0f}% state {100*(f3[i]/b-1):+.0f}%'
            print(f'  cap {M}: f2={int(f2[i])} f3={f3[i]/1e6:.1f}MB L_M={lm[i]:.0f} ev={e[i]:.0f} | vs K3-S20 {d(*REF["K3-S20"])} | vs K3-S30 {d(*REF["K3-S30"])} | vs p3h pick (f2 {int(f2[j])}, f3 {f3[j]/1e6:.1f}) {d(f2[j], f3[j])}')
            out[f'{lab}|{s:g}|{M}'] = dict(c=c, f2=int(f2[i]), f3=float(f3[i]), LM=float(lm[i]), ev=float(e[i]))
json.dump(out, open(os.path.join(HERE, '..', 'results', 'k2c.json'), 'w'), indent=1)

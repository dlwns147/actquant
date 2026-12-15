"""E-0128 p18 calibration: PM-KVQ (PK 16->8->4->2) cap parameter M so the mean peak (p10 n_in+n_gen distribution, same ledger as cal_p11/p12) hits 82.18 / 93.10 MB, with fp32 state (PKF) and GGA+PW rule state G9/G20 (PKG). usage (cwd experiments/E-0128): python3 code/cal_p18.py"""
import sys, os, json
sys.path.insert(0, 'code'); os.environ['E111_LSTAR'] = '0'
import numpy as np, cal_p11 as C, sched121 as S
out = {}
for B, gs in ((82.18, 9088096), (93.10, 19998304)):
    for nm, sb in (('PKF', 'fp32'), ('PKG', gs)):
        best = None
        for M in np.arange(20, 400, 0.5):
            s, fx = C.mk('PK', sb, M)
            if s.B <= 0: continue
            mp = C.meanpeak(s, fx)
            if best is None or abs(mp - B) < abs(best[1] - B): best = (float(M), float(mp), [int(t) for t in s.T])
        out[f'{nm}{round(B)}'] = dict(state=str(sb), M=best[0], mean_peak=best[1], T=best[2]); print(nm, B, best)
json.dump(out, open('results/p18cal.json', 'w'), indent=1)

"""E-0128 p11 calibration: choose cap parameter M per arm so the mean peak memory (over the pooled p10 n_in+n_gen distribution) hits the target. usage: python3 code/cal_p11.py"""
import sys, os, json, glob
sys.path.insert(0, 'code'); os.environ['E111_LSTAR'] = '0'
import numpy as np, sched121 as S
MODEL = json.load(open('code/reservation.json'))['model']; EX = S.S118.SCR + S.S118.CONV
Ls = []
for f in glob.glob('results/p10/acc10/*_pm.jsonl'):
    for l in open(f):
        r = json.loads(l); Ls.append((r['n_in'], r['n_in'] + r['n_gen']))
LB = [x[1] for x in Ls]
def mk(kv, sb, M):
    fixed = (S.FIXED['PK'] if sb == 'fp32' else sb + EX)
    s = S.Sched(MODEL, kv, 'X', M * 1e6, fixed=fixed)
    if kv == 'PK432':   # no-eviction thresholds: rule only (drop the compaction clamp)
        s.T = list(s.T_rule)
    return s, fixed
def meanpeak(s, fixed):
    top = 17000; kv = np.array([s.kvL(L) for L in range(0, top)], float) + fixed + S.QRING
    cm = np.maximum.accumulate(kv); return np.mean([cm[L] for L in LB]) / 1e6
if __name__ == '__main__':
    ST = {'S9': 9087840, 'S15': 14999904, 'G9': 9088096, 'G20': 19998304}
    out = {}
    for B, js, gs in ((66, 'S9', 'G9'), (80, 'S15', 'G20'), (96, 'S9', 'G9')):
        for arm, kv, st in (('J', 'PK432', js), ('PK', 'PK', gs)):
            best = None
            for M in np.arange(30, 400, 1.0):
                s, fx = mk(kv, ST[st], M)
                if s.B <= 0: continue
                mp = meanpeak(s, fx); 
                if best is None or abs(mp - B) < abs(best[1] - B): best = (M, mp, list(s.T))
            out[f'{arm}{B}'] = dict(kv=kv, state=st, M=best[0], mean_peak=best[1], T=best[2]); print(arm, B, st, best)
    for nm, kv, sb in (('K3G9', 'K3', 'G9'), ('K3G20', 'K3', 'G20'), ('K2F', 'K2', 'fp32'), ('K3F', 'K3', 'fp32'), ('K4F', 'K4', 'fp32')):
        s, fx = mk(kv, ST.get(sb, 0), 1e3); out[nm] = dict(kv=kv, state=sb, mean_peak=meanpeak(s, fx)); print(nm, out[nm])
    json.dump(out, open('results/p11cal.json', 'w'), indent=1)

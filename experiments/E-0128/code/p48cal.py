"""E-0128 p48 (container, cwd E-0128): measured-mean-peak calibration. usage: python3 code/p48cal.py <ref arm tag, lengths source> <grid dir with check46.json> [prefix]
Mean peak (ana_p47 peakfn: sched121 ledger on n_in + n_gen, seeds 6-9 rows) of each grid plan evaluated on the ROW LENGTHS of the reference arm (so budget matching is on the same length distribution).
Also prints the reference arm's own measured peak (sanity: D93 91.24, JG72 70.46)."""
import json, sys, os
sys.path.insert(0, 'code'); os.environ['E111_LSTAR'] = '0'
import numpy as np, sched121 as S
MODEL = json.load(open('code/reservation.json'))['model']; EX = S.S118.SCR + S.S118.CONV
def peakfn_w(W, sb):
    fx = sb + EX; s = S.Sched(MODEL, 'static', 'X', 1e9, W=W, fixed=fx)
    kv = np.array([s.kvL(128 * k) for k in range(1, 140)], float) + fx + S.QRING; cm = np.maximum.accumulate(kv)
    return lambda L: cm[-(-L // 128) - 1] / 1e6
ref = sys.argv[1]; L = [r['n_in'] + r['n_gen'] for r in map(json.loads, open(f'/SSD/actquant_rloop/E-0132/acc12/pu_{ref}.jsonl')) if r['k'] in (6, 7, 8, 9)]
def mean_peak(W, sb): f = peakfn_w(W, sb); return float(np.mean([f(l) for l in L]))
jobs = {l.split('|')[0]: l.strip().split('|') for l in open('p12/accjobs.txt') if l.strip()}
t, mode, a, _ = jobs[ref]; a = a.split()
Wr = json.load(open(a[0]))['W'] if mode == 'M' else S.uniform(int(a[0][1])); print('ref', ref, 'own measured peak', round(mean_peak(Wr, int(a[3])), 3), 'rows', len(L))
if len(sys.argv) > 2:
    C = json.load(open(sys.argv[2] + '/check46.json'))['res']; pre = sys.argv[3] if len(sys.argv) > 3 else ''
    for k, v in C.items():
        if not v.get('feasible', True) and 'kv_widths' not in v: continue
        W = json.load(open(f"{sys.argv[2]}/kv_{k}.json"))['W']
        print(k, 'ledger', round(v['mean_peak'], 3), 'state MB', round(v['state_MB'], 3), 'measured (ref lengths)', round(mean_peak(W, v['state_bytes']), 3))

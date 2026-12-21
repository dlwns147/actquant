"""E-0184 D1 analysis (prereg results/d1/prereg_d1.md). Jobs d1HX (R0, Rall, RJ) and d1Wp / d1Wc / d1Weq (one plan each, identical spec; their R0 rows =
the width arm, their Rall / RJ rows = width plan + stopq, reported only). nostop = full-cap row not stopped; per history mean over K = 2.
QC (capped, n = 24): rescue X = nostop(R0) - nostop(X); QN (finished, n = 16): harm X = nostop(X) - nostop(R0). Bootstrap over histories (10,000, seed 0).
usage: ana_d1_184.py OUTDIR RESULT.json"""
import json, sys, collections, numpy as np
O = sys.argv[1]; by = collections.defaultdict(lambda: collections.defaultdict(list)); st = {}
for job, pre in (('d1HX', ''), ('d1Wp', 'Wp'), ('d1Wc', 'Wc'), ('d1Weq', 'Weq')):
    for l in open(f'{O}/{job}_00.jsonl'):
        r = json.loads(l); m = r['meta']; a = m['arm'] if not pre else (pre if m['arm'] == 'R0' else pre + '+' + m['arm'])
        by[m['hid']][a].append(0. if r['stopped'] else 1.); st[m['hid']] = m['stratum']
rng = np.random.default_rng(0)
def boot(v):
    v = np.asarray(v); b = v[rng.integers(0, len(v), (10000, len(v)))].mean(1); return [round(float(v.mean() * 100), 1), round(float(np.percentile(b, 2.5) * 100), 1), round(float(np.percentile(b, 97.5) * 100), 1), len(v)]
out = {}
for s, sign, lab in (('QC', 1, 'rescue'), ('QN', -1, 'harm')):
    H = [h for h in by if st[h] == s]; arms = sorted({a for h in H for a in by[h]})
    out[s] = dict(level={a: boot([np.mean(by[h][a]) for h in H]) for a in arms},
                  effect={a: boot([sign * (np.mean(by[h]['R0']) - np.mean(by[h][a])) for h in H]) for a in arms if a != 'R0'}, kind=lab)
    print(f'== {s} ({len(H)}) nostop %', {a: v[0] for a, v in out[s]['level'].items()})
    for a, v in out[s]['effect'].items(): print(f'   {lab} {a:10s} {v[0]:+6.1f} [{v[1]:+6.1f}, {v[2]:+6.1f}]')
json.dump(out, open(sys.argv[2], 'w'), indent=1)

"""E-0094 exec_3 step 5: budget gate (prereg revision branch list) with the MEASURED engine93sp3 throughput. CPU arithmetic only.
total(branch) = calibration (measured, exec_1) + scoring (score94b, measured rate) + arm 2 / 3 re-pricing (j94, measured rate; Q-034, not in
the registered formula: reported both with and without) + sum over the branch's distinct evaluations of n items x TOK tokens / rate.
Arm counts (revision): T1 arms 1-5, T24a / T24c arms 1-6, + fp16 once; every arm counted distinct (conservative).
TOK = 8,000 tokens per item (p1's frozen conservative mean); rate = engine93sp3 aggregate tok/s at B 24, ctx 16,384 (E-0093 s12 bench).
  python gate94.py --rate 397 --score_h <h> --reprice_h <h> --out <json>"""
import argparse, json
ap = argparse.ArgumentParser(); ap.add_argument('--rate', type=float, required=True); ap.add_argument('--tok', type=float, default=8000)
ap.add_argument('--calib_h', type=float, default=799.861784696579 / 3600); ap.add_argument('--score_h', type=float, required=True)
ap.add_argument('--reprice_h', type=float, required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
ARMS = dict(T1=5, T24a=6, T24c=6)
BR = [('i', ['T1', 'T24a', 'T24c'], 500), ('ii', ['T1', 'T24a', 'T24c'], 300), ('iii', ['T24a', 'T1'], 300), ('iv', ['T24a'], 300)]
rows = []
for b, tiers, n in BR:
    ev = (sum(ARMS[t] for t in tiers) + 1) * n * a.tok / a.rate / 3600
    base = a.calib_h + a.score_h
    rows.append(dict(branch=b, tiers=tiers, n=n, evaluations=sum(ARMS[t] for t in tiers) + 1, eval_h=ev, total_registered=base + ev, total_with_reprice=base + ev + a.reprice_h,
                     fits_registered=base + ev <= 40, fits_with_reprice=base + ev + a.reprice_h <= 40))
first = next((r['branch'] for r in rows if r['fits_with_reprice']), None)
out = dict(inputs=vars(a), rows=rows, first_branch_fitting_with_reprice=first, first_branch_fitting_registered=next((r['branch'] for r in rows if r['fits_registered']), None))
json.dump(out, open(a.out, 'w'), indent=1)
for r in rows: print(f"({r['branch']}) {'+'.join(r['tiers'])} n {r['n']}: {r['evaluations']} evals {r['eval_h']:.1f} h; total {r['total_registered']:.1f} (+reprice {r['total_with_reprice']:.1f}) GPU-h")
print('first fitting branch:', out['first_branch_fitting_registered'], '/ with re-pricing:', first)

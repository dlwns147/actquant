"""E-0055 smoke checks (CPU): prereg sanity (a), (b) and the known-answer contrast on the smoke scores.
    python3 -u code/smoke_check.py --raw results/smoke/raw > results/smoke/smoke_check.txt
(a) constrained raw argmax (all labels) == E-0053 smoke argmax_sum on its 12 items x 3 arms (exact).
(b) adding a constant to one label's real AND content-free score leaves the per-item calibrated prediction (and the
    calibrated scores, renormalised) unchanged (|diff| < 1e-9) and moves the raw prediction.
Known-answer contrast (registered difference = gap, f): on the smoke items, set knapsack := FP16 and s0le := FP16 with
a planted semantic-class shift (+delta on one class, real AND content-free); expected: gap_raw = number of items the shift
flips (counted directly), f_S = 1, d_S = 1; and a planted prompt-specific error (real only) on s0le: f_S = 0."""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verdict as V
ap = argparse.ArgumentParser(); ap.add_argument('--raw', required=True); a = ap.parse_args()
E53 = '/SSD/actquant_rloop/work/rloop/experiments/E-0053/results/smoke'
AN = {'fp16': 'fp16', 'knapsack': 'finals_13', 's0le': 's0le_6'}
ok_all = True
print('## (a) argmax vs E-0053 smoke')
for arm, e in AN.items():
    mine = {json.loads(l)['h']: json.loads(l) for l in open(f'{a.raw}/{arm}.jsonl')}
    ref = [json.loads(l) for l in open(f'{E53}/lp_{e}.jsonl')]
    n = eq = 0; dmax = 0.0; lab_same = 0
    for r in ref:
        m = mine.get(r['h'])
        if m is None:
            print(f'  {arm}: E-0053 item {r["task"]} i={r["i"]} missing'); continue
        n += 1; eq += m['argmax_sum'] == r['argmax_sum']
        common = [k for k in r['lp'] if k in m['lp']]; lab_same += len(common) == len(m['lp'])
        dmax = max(dmax, max(abs(m['lp'][k] - r['lp'][k][0]) for k in common), max(abs(m['lp_cf'][k] - r['lp_cf'][k][0]) for k in common))
    ok = n == 12 and eq == 12
    ok_all &= ok
    print(f'  {arm}: argmax equal {eq}/{n} (expected 12/12, exact); E-0053 label set == full label set on {lab_same}/{n}; '
          f'max |score diff| real+cf {dmax:.2e} -> {"PASS" if ok else "FAIL"}')
print('## (b) known answer: +50 on one label, real AND content-free')
r = [json.loads(l) for l in open(f'{a.raw}/fp16.jsonl')][0]
labs = sorted(r['lp'], key=int); R = np.array([r['lp'][k] for k in labs]); C = np.array([r['lp_cf'][k] for k in labs])
tgt = next(i for i in range(len(labs)) if i != int(np.argmax(R)))
R2, C2 = R.copy(), C.copy(); R2[tgt] += 50; C2[tgt] += 50
cal = lambda x, c: (x - c) - np.logaddexp.reduce(x - c)
dcal = float(np.max(np.abs(cal(R2, C2) - cal(R, C)))); raw_moved = int(np.argmax(R2)) != int(np.argmax(R))
ok = dcal < 1e-9 and raw_moved and int(np.argmax(cal(R2, C2))) == int(np.argmax(cal(R, C)))
ok_all &= ok
print(f'  item fp16 {r["task"]} i={r["i"]}: label {labs[tgt]} +50; raw argmax {labs[int(np.argmax(R))]} -> {labs[int(np.argmax(R2))]} (expected {labs[tgt]}); '
      f'calibrated argmax {labs[int(np.argmax(cal(R, C)))]} -> {labs[int(np.argmax(cal(R2, C2)))]}; max |calibrated diff| {dcal:.1e} (tol 1e-9) -> {"PASS" if ok else "FAIL"}')
print('## known-answer contrast on the smoke items (registered gap / f / d)')
tasks, _, nj = V.load(a.raw)
delta = 30.0
def planted(prompt_specific):
    ts = []; flips = 0
    for t in tasks:
        t2 = dict(name=t['name'], perm=t['perm'], gold=t['gold'], R={'F': t['R']['F'], 'K': t['R']['F'].copy()}, C={'F': t['C']['F'], 'K': t['C']['F'].copy()})
        RS, CS = t['R']['F'].copy(), t['C']['F'].copy(); n = len(t['gold']); rows = np.arange(n)
        k0 = 0                                                # plant on semantic class 0
        RS[rows, t['perm'][:, k0]] += delta
        if not prompt_specific:
            CS[rows, t['perm'][:, k0]] += delta
        t2['R']['S'], t2['C']['S'] = RS, CS
        okF = RS.argmax(1) == t['gold']; okK = t['R']['F'].argmax(1) == t['gold']
        flips += int((okK & ~okF).sum()) - int((~okK & okF).sum())
        ts.append(t2)
    return ts, flips
for ps in (False, True):
    ts, flips = planted(ps)
    res = V.analyze(ts, B=200, seed=55, min_gap=0)
    p = res['point']
    if not ps:
        ok = p['gap_raw'] == flips and flips > 0 and abs(p['f']['S'] - 1) < 1e-9 and abs(p['d']['S'] - 1) < 1e-9
        print(f'  semantic shift +{delta} on class 0 of s0le (real+cf): expected gap_raw {flips} (direct count), f_S 1, d_S 1; '
              f'got gap_raw {p["gap_raw"]:.0f}, f_S {p["f"]["S"]:.3f}, d_S {p["d"]["S"]:.3f}, f_L {p["f"]["L"]:.3f}, f_J {p["f"]["J"]:.3f} -> {"PASS" if ok else "FAIL"}')
    else:
        ok = p['gap_raw'] == flips and abs(p['f']['S']) < 1e-9
        print(f'  same shift in REAL only (prompt-specific, cf unchanged): expected gap_raw {flips}, f_S 0; got gap_raw {p["gap_raw"]:.0f}, '
              f'f_S {p["f"]["S"]:.3f}, d_S {p["d"]["S"]:.3f} -> {"PASS" if ok else "FAIL"}')
    ok_all &= ok
print('ALL PASS' if ok_all else 'SOME FAIL')
sys.exit(0 if ok_all else 1)

"""E-0181 PoC compare: scored rows (score177 format) of E-0178 (arm hx = HX1017 quad, E-0173 engine) and E-0181 (arms r2h, qre) -> accuracy, cap rate, paired differences with 95 % bootstrap CI (items, 10k, rng seed 0 as cmppoc178), frozen rule vs quad.
usage: cmp181.py E0178_scored.jsonl E0181_scored.jsonl out.json"""
import json, sys, numpy as np
A = {}
for f in sys.argv[1:3]:
    for l in open(f):
        r = json.loads(l); A.setdefault(r['arm'], {})[r['id']] = (r['value'], r['hit_cap'], r['n_gen'])
base = A['hx']; out = {}
def pair(a, b, rng):
    ids = sorted(set(A[a]) & set(A[b])); va = np.array([A[a][i][0] for i in ids]); vb = np.array([A[b][i][0] for i in ids]); dv = va - vb
    bs = [dv[rng.integers(0, len(dv), len(dv))].mean() for _ in range(10000)]
    return dict(n=len(ids), acc_a=100 * va.mean(), acc_b=100 * vb.mean(), diff=100 * dv.mean(), lo=100 * np.percentile(bs, 2.5), hi=100 * np.percentile(bs, 97.5), b_only=int(((va == 0) & (vb == 1)).sum()), a_only=int(((va == 1) & (vb == 0)).sum()))
for a in A:
    ids = sorted(A[a]); out[a] = dict(n=len(ids), acc=100 * np.mean([A[a][i][0] for i in ids]), cap=100 * np.mean([A[a][i][1] for i in ids]), mean_gen=float(np.mean([A[a][i][2] for i in ids])))
    print(a, out[a])
for a, b in (('r2h', 'hx'), ('qre', 'hx'), ('r2h', 'qre')):
    if a in A and b in A:
        rng = np.random.default_rng(0); p = pair(a, b, rng); out[f'{a}_vs_{b}'] = p
        verdict = 'reject' if (p['diff'] < -2.0 or p['lo'] < -2.5) else 'quality-preserving'
        out[f'{a}_vs_{b}']['frozen_rule'] = verdict
        print(f"{a} vs {b}: {p['diff']:+.1f} pp [{p['lo']:+.1f}, {p['hi']:+.1f}] n {p['n']}  ({a}-only correct {p['a_only']}, {b}-only correct {p['b_only']}) frozen rule (reject if point < -2 or lower < -2.5): {verdict}")
json.dump(out, open(sys.argv[3], 'w'), indent=1)

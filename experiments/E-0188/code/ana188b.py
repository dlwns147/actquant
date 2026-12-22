"""ana188b.py OUT.json b188.jsonl : bounded-state QERA replay scorer (rules frozen in results/prereg_s2.md, part B, before any output).
One calibration history (c010 T), window t_b <= n < t_b + W. dKL(row) = mean KL(EX || R0) - mean KL(EX || row) (positive = less damage than
the deployed HX1017 + quad). Ratios to the dense stage-1 row ObQ; descriptive interval: moving-block bootstrap over window steps (blocks of 16,
2,000 resamples, seed 0) of the paired per-step differences (one history: NOT a population CI).
Bytes per value head (K = V = 128): dense D fp32 65,536 | rank-r fp32 factors 1,024 r | rank-r fp8 factors + fp32 scales 264 r |
own-query ring (64 fp16 queries per key head, 2 value heads per key head) 8,192 | SC8c 520.  Rows using the record queries (ObQ, B*, B*w) do
NOT carry an estimator in the replay; their deployed cost would add the ring (or another funded estimator), reported as bytes_funded.
Gates (frozen): RETAINED iff dKL(B4o) >= 0.7 dKL(ObQ) (the fully funded rank-4 variant keeps most of the dense gain); a funded sweep is
allocated iff RETAINED and max over {B2o, B4o} of dKL / bytes_funded > dKL(SC8c) / 520 on this history. Otherwise QERA stays gated (the
reading names which: rank bound, fp8, estimator bytes)."""
import json, sys, numpy as np
OUT, F = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(F) if l.strip()]
RING = 8192
BY = dict(ObQ=65536, ObQo=65536 + RING, B2f=2048, B4f=4096, B2=528, B4=1056, B2w=528, B4w=1056, B2o=528 + RING, B4o=1056 + RING, SC8c=520)
FUND = dict(BY, ObQ=65536 + RING, B2f=2048 + RING, B4f=4096 + RING, B2=528 + RING, B4=1056 + RING, B2w=528 + RING, B4w=1056 + RING)
kl = {}; stats = {}
for r in rows:
    m = r['meta']; t_b = r['t_b']; W = m['W']; s0 = max(1, r['stat_from'])
    kl[m['arm']] = np.array([r['st'][i][4] for i in range(len(r['st'])) if t_b <= s0 + i < t_b + W])
    if r.get('arm_stats'): stats[m['arm']] = r['arm_stats']
rng = np.random.default_rng(0)


def mbb(x, y=None, B=16, n=2000):
    """moving-block bootstrap of mean(x) (or mean(x) / mean(y)) over steps"""
    T = len(x); nb = int(np.ceil(T / B)); st = rng.integers(0, T - B + 1, (n, nb))
    ix = (st[..., None] + np.arange(B)).reshape(n, -1)[:, :T]
    b = x[ix].mean(1) if y is None else x[ix].mean(1) / y[ix].mean(1)
    return dict(m=float(x.mean() if y is None else x.mean() / y.mean()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)))


R0 = kl['R0']; d = {a: R0 - v for a, v in kl.items() if a not in ('R0', 'EX')}
A = {}
for a, v in d.items():
    s = stats.get(a, {}); bd = s.get('bounded', {})
    rr = (1 - s['rRem'] / s['rE']) if s.get('rE') else None
    A[a] = dict(dKL=mbb(v), over_ObQ=mbb(v, d['ObQ']) if 'ObQ' in d else None, bytes=BY.get(a), bytes_funded=FUND.get(a),
                dKL_per_kB_funded=float(v.mean()) / FUND[a] * 1024 if a in FUND else None, innovation_read_err_red=rr,
                retained_read=bd.get('retained_read'), retained_frob=bd.get('retained_frob'),
                trunc_loss_share=(bd['fT'] / bd['fX']) if bd.get('fX') else None, writes=bd.get('writes', s.get('writes')))
g = lambda a: A[a]['dKL']['m'] if a in A else np.nan
retained = bool(g('B4o') >= 0.7 * g('ObQ'))
per = {a: A[a]['dKL_per_kB_funded'] for a in ('B2o', 'B4o') if a in A}
sc = A['SC8c']['dKL_per_kB_funded'] if 'SC8c' in A else np.nan
sweep = bool(retained and per and max(per.values()) > sc)
why = []
if g('B4f') < 0.7 * g('ObQ'): why.append('rank bound (B4f < 0.7 ObQ: truncation alone loses the gain)')
if g('B4') < 0.7 * g('B4f'): why.append('fp8 factors (B4 < 0.7 B4f)')
if g('B4o') < 0.7 * g('B4'): why.append('own-query estimator (B4o < 0.7 B4)')
if retained and not sweep: why.append('estimator bytes: per funded kB below SC8c')
out = dict(arms=A, decision=dict(RETAINED=retained, SWEEP=sweep, reasons=why, sc8c_dKL_per_kB=sc, bounded_dKL_per_kB_funded=per,
                                 ring_free_per_kB={a: g(a) / BY[a] * 1024 for a in ('B2', 'B4', 'B2w', 'B4w') if a in A}),
           bytes_per_value_head=BY, bytes_funded=FUND, n_steps=int(len(R0)))
json.dump(out, open(OUT, 'w'), indent=1)
for a, z in A.items():
    print(f"{a:5s} dKL {z['dKL']['m']:+.5f} [{z['dKL']['lo']:+.5f}, {z['dKL']['hi']:+.5f}]  /ObQ {z['over_ObQ']['m'] if z['over_ObQ'] else float('nan'):.3f}  "
          f"bytes {z['bytes']} funded {z['bytes_funded']}  ret_read {z['retained_read']}  ret_frob {z['retained_frob']}")
print('decision', json.dumps(out['decision']))

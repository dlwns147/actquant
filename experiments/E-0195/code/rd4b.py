"""step 4 reading: usage rd4.py QTOPICS_OUT OUT TOK [FR]. right with the enforced end at 32,640 tokens"""
import os
here = os.path.dirname(os.path.abspath(__file__)); src = open(here + '/rd195s.py').read(); s0 = src[src.index("here = os.path"):src.index("print('\\n== static 2-bit codes')")]; exec(s0)
def first(t):      # the forced answer = the FIRST box, only when it is closed
    i = t.find('\\boxed{'); d, j = 1, i + 7
    while j < len(t) and d: d += (t[j] == '{') - (t[j] == '}'); j += 1
    return t[:j] if i >= 0 and d == 0 else ''
TE_ = 248069; F = {}; open_ = {}
for r in rows(D, 'pend*_[0-9]*'):
    m = r['meta']; t0 = m['t0']; k = (m['arm'], m['seed_no'], m['unit']); assert k not in F and TE_ not in r['gen'][:t0] and r['gen'][t0] == TE_; s = first(T.decode(r['gen'][t0 + 1:])); b = boxed(s) if s else None; F[k] = 100. * bool(right(m, s)) if b else 0.; open_.setdefault(m['arm'], []).append(b is None or not b)
print('natural mean(M1, M2) - SF', ci(((X['M1'] + X['M2']) / 2 - X['SF'])[..., 0].mean(1))) if 'SF' in X else None; print('example', repr(s[:120])); Y = {}
for a in sorted({k[0] for k in F}):
    n = [k for k in Z if k[0] == a and Z[k][1] > 0 and k not in F]; 
    if n: print('NOT COMPLETE', a, len(n), 'unended texts without a forced answer'); continue
    Y[a] = np.array([[F.get((a, s, u), X[a][i, s - 1, 0]) for s in (1, 2)] for i, u in enumerate(U)]); assert all((a, s, u) in F or Y[a][i, s - 1] == Z.get((a, s, u), Z['REC', s, u])[0] for i, u in enumerate(U) for s in (1, 2)) and X[a].shape == (128, 2, 2); f = [F[k] for k in F if k[0] == a]; print(f'{a:6s} right natural {X[a][..., 0].mean():5.1f}  enforced end {Y[a].mean():5.1f} | forced {len(f)}, right among them {np.mean(f):5.1f}, box not closed {sum(open_[a])}')
if all(a in Y for a in ('M1', 'M2', 'SF')):
    n = ((X['M1'] + X['M2']) / 2 - X['SF'])[..., 0].mean(1); e = ((Y['M1'] + Y['M2']) / 2 - Y['SF']).mean(1); print(f'mean(M1, M2) - SF: natural {ci(n)} | enforced {ci(e)} | change {ci(n - e)}')
for a, b in (('REC', 'KV2'),('REC', 'U185'), ('M1', 'SF'), ('M2', 'SF'),  ('REC', 'P159'), ('REC', 'KF'), ('REC', 'P185'), ('KF', 'KV2'), ('P159', 'KV2'), ('P159', 'KF'), ('U159', 'KF'), ('A17F', 'KF'), ('U159', 'P159'), ('U185', 'SF'), ('P185', 'SF'), ('REC', 'SF')):
    if a in Y and b in Y: n = (X[a] - X[b])[..., 0].mean(1); e = (Y[a] - Y[b]).mean(1); print(f'{a} - {b}: natural {ci(n)} | enforced {ci(e)} | change {ci(n - e)}')
print('END')

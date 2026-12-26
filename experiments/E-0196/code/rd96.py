"""E-0196 reading, written before any outcome (plan.md, Amended). usage rd96.py OUT TOK [FR]   m1_* / m2_* natural, f1_* / f2_* enforced end at 32,640"""
import json, sys, glob, re, os, numpy as np
from tokenizers import Tokenizer
here = os.path.dirname(os.path.abspath(__file__)); src = open(here + '/t3.py').read(); exec(src[src.index('sq = lambda'):src.index('for k in (2, 3, 16):')])
s73 = open(here + '/rd73.py').read(); exec(s73[s73.index('fr = lambda'):s73.index('O = sys.argv[1];')])
D = sys.argv[1]; T = Tokenizer.from_file(sys.argv[2]); TE = 248069; C = 32768; T0 = 32640; LOW = 21120; ARMS = 'DSF'
rows = lambda p: (json.loads(l) for f in sorted(glob.glob(f'{D}/{p}.jsonl')) for l in open(f))
def first(t):      # forced answer = the first box, only when it is closed
    i = t.find('\\boxed{'); d, j = 1, i + 7
    while j < len(t) and d: d += (t[j] == '{') - (t[j] == '}'); j += 1
    return t[:j] if i >= 0 and d == 0 else ''
Z = {}; late = {}; BX = {}
for s in (1, 2):
    for r in rows(f'm{s}_[0-9][0-9]'):
        m = r['meta']; g = r['gen'][:C]; e = g.index(TE) if TE in g else None; k = (m['arm'], s, m['unit']); assert k not in Z and m['seed_no'] == s
        ok = 100. * bool(right(m, T.decode(g[e + 1:]))) if e is not None else 0.; BX[k] = e is not None and bool(boxed(T.decode(g[e + 1:]))); early = m['L'] + len(g) <= LOW; late[k] = e is None or e >= T0
        Z[k] = (ok, 100. * (e is None), ok * early, 100. * early)
SE = [s for s in (1, 2) if sum(k[1] == s for k in Z) == 1536]; print('complete seeds', SE, 'rows', len(Z)); assert SE; U = sorted({k[2] for k in Z}); assert len(U) == 512; ix = np.random.default_rng(0).integers(0, 512, (4000, 512))
X = {a: np.array([[Z[a, s, u] for s in SE] for u in U]) for a in ARMS}; B = lambda v: np.percentile(v[ix].mean(1), [2.5, 97.5]); ci = lambda v: '%+.1f [%+.1f, %+.1f]' % (v.mean(), *B(v))
for a in ARMS: print(a, 'right %.1f  not ended %.1f | right and over before the first lowering %.1f, over by then %.1f' % tuple(X[a].mean((0, 1))))
for b in 'SF': d = (X['D'] - X[b]).mean(1); print(f'D - {b}: right {ci(d[:, 0])} | not ended {ci(d[:, 1])} | right before lowering {ci(d[:, 2])} | right after it {ci(d[:, 0] - d[:, 2])}')
d = (X['F'] - X['S']).mean(1); print(f'F - S: right {ci(d[:, 0])} | not ended {ci(d[:, 1])}'); lo = {b: B((X['D'] - X[b])[..., 0].mean(1)) for b in 'SF'}; mean = {b: (X['D'] - X[b])[..., 0].mean() for b in 'SF'}
print('VERDICT natural:', 'WIN' if min(lo[b][0] for b in 'SF') > 0 else 'NO USE' if min(lo[b][1] for b in 'SF') < 3 else 'EXACT PREFIX IS ENOUGH?' if lo['S'][0] > 0 else 'OPEN', '| futility after stage 1:', min(mean.values()) <= 1)
Fo = {}; box = {a: 0 for a in ARMS}
for s in SE:
    for r in rows(f'f{s}_[0-9]*'):
        m = r['meta']; k = (m['arm'], s, m['unit']); assert k not in Fo and r['gen'][T0] == TE and TE not in r['gen'][:T0]; t = first(T.decode(r['gen'][T0 + 1:])); b = boxed(t) if t else None; Fo[k] = 100. * bool(right(m, t)) if b else 0.; box[m['arm']] += not b; BX[k] = bool(b)
miss = [k for k in Z if k[1] in SE and late[k] and k not in Fo]
if miss: print('enforced end waits for', len(miss), 'texts')
else:
    Y = {a: np.array([[Fo.get((a, s, u), Z[a, s, u][0]) for s in SE] for u in U]) for a in ARMS}
    for a in ARMS: print(a, 'enforced end right %.1f, forced %d, box not closed %d' % (Y[a].mean(), sum(k[0] == a for k in Fo), box[a]))
    for p, q in ('DS', 'DF', 'FS'): v = (Y[p] - Y[q]).mean(1); print(f'{p} - {q} enforced {ci(v)}')
    # partner p5, added before any forced answer was read: where the enforced difference comes from, points of all texts; subsets depend on the arm, so a place, not a cause
    for q in 'SF':
        d = Y['D'] - Y[q]; fD, fQ = (np.array([[late[a, s, u] for s in SE] for u in U]) for a in ('D', q)); bb = np.array([[BX['D', s, u] and BX[q, s, u] for s in SE] for u in U])
        for n, w in (('both forced', fD & fQ), ('  both forced, both boxed', fD & fQ & bb), ('neither forced', ~fD & ~fQ), ('  neither forced, both boxed', ~fD & ~fQ & bb), ('only D forced', fD & ~fQ), (f'only {q} forced', ~fD & fQ), ('a box missing', ~bb), ('all both boxed', bb)): print(f'  D - {q} {n:28s} pairs {w.sum():4d}  part {ci((d * w).mean(1))}')
    for q in 'SF': print(f'  lead of D over {q}, natural - enforced (partner p6): {ci(((X["D"] - X[q])[..., 0] - (Y["D"] - Y[q])).mean(1))}')
    print('ROBUST:', all(B((Y['D'] - Y[b]).mean(1))[0] > 0 for b in 'SF'))
print('END')

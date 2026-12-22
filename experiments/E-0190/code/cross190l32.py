"""partner p3 check: RSR-W - FLIP at the SAME lam (32), basis from the other fold, over HX's accumulated matrix read error; paired over histories. usage: cross190l32.py DIR"""
import sys, glob, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, score190 as S
from score190 import ci, val
D = S.load(sorted(x for x in glob.glob(sys.argv[1] + '/*.npz') if '.tmp' not in x)); al = slice(None); oth = dict(A='B', B='A'); HX = ('HX', '-', 0.0)
g = lambda k, f: np.array([val(d, k, f(d), al) for d in D]); hx = lambda d: HX; A = {L: (lambda d, L=L: S.key(L, oth[d['own']], 32.0)) for L in ('RSR-W', 'FLIP')}; den = g('acc', hx); p = lambda n, x: print(n, {k: round(float(x[k]), 3) for k in ('m', 'lo', 'hi')})
print('histories', len(D))
for L, f in A.items(): p(f'{L} read / HX', ci(g('rread', f), g('rread', hx))); p(f'{L} ind - HX', ci(g('ind', f) - g('ind', hx), den)); p(f'{L} cross - HX', ci((g('acc', f) - g('ind', f)) - (den - g('ind', hx)), den))
r, f = A['RSR-W'], A['FLIP']; di, da = g('ind', r) - g('ind', f), g('acc', r) - g('acc', f); p('RSR-FLIP ind', ci(di, den)); p('RSR-FLIP cross', ci(da - di, den)); p('RSR-FLIP acc', ci(da, den)); p('RSR/FLIP read', ci(g('rread', r), g('rread', f)))

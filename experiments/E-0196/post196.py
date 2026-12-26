"""post hoc, after the close, partner p4 of E-0197: E-0196's natural lead by pairs where only one arm is right, put to the time the winner ended (E = before D's first lowering). rd96.py's own grading. usage post196.py OUT TOK [FR]"""
import os, sys, numpy as np
__file__ = os.path.abspath(__file__); h = os.path.dirname(os.path.abspath(__file__)) + '/code/'; s = open(h + 'rd96.py').read().replace('os.path.dirname(os.path.abspath(__file__))', 'h'); s = s[:s.index('Fo = {}; box')]; exec(compile(s, "rd96", "exec"), globals())
for b in 'SF':
    c = lambda a: np.where(X[a][..., 0] > 0, np.where(X[a][..., 2] > 0, 2, 1), 0); d, o = c('D'), c(b); g = lambda k: 100. * ((d == k) & (o == 0)) - 100. * ((o == k) & (d == 0))
    print(f'D - {b}: extra right, winner early {ci(g(2).mean(1))}, winner late {ci(g(1).mean(1))} | both right, D early {b} late', int(((d == 2) & (o == 1)).sum()), 'reverse', int(((d == 1) & (o == 2)).sum()))
print('PH END')

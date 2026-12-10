"""E-0089 known-answer contrast for the registered paired difference + sign test (finalize89) on hand-made arms."""
from finalize89 import paired, sign_p
p = paired(dict(enumerate([0, 1, 0, 0])), dict(enumerate([1, 1, 0, 1])))
print('arm [0,1,0,0] minus arm [1,1,0,1]: diff', p['diff'], 'wins', p['wins'], 'losses', p['losses'], 'sign p', sign_p(p['wins'], p['losses']), '(expected -0.5, 0, 2, 0.5)')
assert (p['diff'], p['wins'], p['losses'], sign_p(0, 2)) == (-.5, 0, 2, .5) and abs(sign_p(0, 10) - 2 / 1024) < 1e-12

"""Known-answer contrast: the registered paired difference on hand-made arms."""
from finalize85 import paired
p = paired(dict(enumerate([0, 1, 0, 0])), dict(enumerate([1, 1, 0, 1]))); print('arm [0,1,0,0] minus arm [1,1,0,1]: diff', p['diff'], 'wins', p['wins'], 'losses', p['losses'], '(expected -0.5, 0, 2)')
assert (p['diff'], p['wins'], p['losses']) == (-.5, 0, 2)
import mathscore as M; M.THINK_END, M.IM_END = 151668, 151645
d = lambda t: ''.join({1: 'the answer is \\boxed{\\frac12}', 2: ' \\boxed{3}'}.get(i, '') for i in t)
for ids, want in (([9, 151668, 1, 151645], 'correct'), ([9, 151668, 2, 151645], 'wrong_answer'), ([9, 1], 'cap_open_think'), ([1, 151645], 'stop_open_think')): r = M.score_ids(ids, '\\frac{1}{2}', 99, d)['ftype']; print(ids, r); assert r == want

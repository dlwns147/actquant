"""kern317.py (step 317 e): kern300.py (its text read here, not edited) with a WRITE PERIOD A HEAD under rule FILL: P = queue slots + 1, P in {1, 2, 4, 9}; kern300 is P = 9 in every head.
 PN [rows, H] uint8 (F['pn'] of fill317.py, start value 9), beside FN: a head folds when its pending writes n >= P - 1. The ring stays 8 slots, modular 8. The fold loop runs over the n writes really pending, oldest first:
   n = 0 (P = 1) encodes every write exactly, v not rounded to FP8; n > P - 1, right after a head's period was lowered, folds all pending with the next write
 the ninth write (n = 8) is still the only one whose oldest pending slot is the slot in hand: PUSH / _key unchanged. _b2 still folds where FN == 0 after _f1 (a head that keeps its write has FN >= 1)
Dither phase 'fold' only (PH kept): in the 'write' mode _b2 takes the old phase 9 writes back, which holds at P = 9 alone (fill317.py refuses it)"""
import os as _o7

_h7 = _o7.path.join(_o7.path.dirname(_o7.path.abspath(__file__)), 'kern300.py')
_t7 = open(_h7).read()
for _a, _b, _n in (
    ('FB, FN, PUSH, PH, TB', 'FB, FN, PN, PUSH, PH, TB', 3),
    ("F['fn'], F['push'], F['ph'], F['tb'])", "F['fn'], F['pn'], F['push'], F['ph'], F['tb'])", 1),
    ('n = tl.load(FN + pid).to(tl.int32); fold = n >= M\n', 'n = tl.load(FN + pid).to(tl.int32); per = tl.load(PN + pid).to(tl.int32); fold = n >= per - 1\n', 1),
    ('for i in range(0, M):      # oldest first: the write i + 1 .. M back\n                s = r * NR + (tn + NR - M + i) % NR; pj = s * H + h\n',
     'for i in range(0, n):      # oldest first: the n writes pending\n                s = r * NR + (tn + NR - n + i) % NR; pj = s * H + h\n', 1),
    ('tl.where(act & (n < M), 1.0, 0.0)', 'tl.where(act & (n < per - 1), 1.0, 0.0)', 1),
    ("F['tb'].shape == (m, H, K, V)\n", "F['tb'].shape == (m, H, K, V) and F['pn'].shape == (m, H) and F['pn'].dtype == torch.uint8\n", 1)):
    assert _t7.count(_a) == _n, ('kern300.py has changed', _t7.count(_a), _a); _t7 = _t7.replace(_a, _b)
exec(compile(_t7, 'kern317(kern300.py)', 'exec'), globals())

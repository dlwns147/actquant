"""fuse443.py (step 443): fuse300.py (its text read here, not edited) launching BY HEAD: kern207's kernels with the gate table X.ae (heads under 'each'), kern443's with X.af (heads under 'fill'), fill443.py.
 heads   a launch starts programs only for heads that some row of the spec has under its rule (X.oe / X.of a layer, None = all 32): with one list for all rows every head has one program of its rule a token and none of the other.
         Number of programs is an argument of the kernels, not a constant: no new compile, no other digits
 cost    launches a token: each alone 436, fill alone 460, both in a run 872 (as s399d with each and fill rows), of them 24 _key and 24 fp32; fewer where a layer has no head of a rule. The work is the sum over heads of their own rule's"""
import os as _o4
_h4 = _o4.path.join(_o4.path.dirname(_o4.path.abspath(__file__)), 'fuse300.py'); _t4 = open(_h4).read()
for _a4, _b4 in (
    ("import kern300 as _F3\n", "import kern443 as _F3\n"),
    ("    if X.any_each: r += _K7.launches(*a, X.ae[j], *b, only, loss)\n    r += _F3.launches(*a, X.af[j], *b, X.F[j], only, loss)\n",
     "    if X.any_each and X.oe[j] != (): r += _K7.launches(*a, X.ae[j], *b, heads443(only, X.oe[j]), loss)\n    if X.of[j] != (): r += _F3.launches(*a, X.af[j], *b, X.F[j], heads443(only, X.of[j]), loss)\n")):
    assert _t4.count(_a4) == 1, ('fuse300.py has changed', _t4.count(_a4), _a4); _t4 = _t4.replace(_a4, _b4)


def heads443(only, mine):
    """heads a store may hold (None = all) and heads with the rule in some row (None = all) -> both"""
    if mine is None: return only
    return list(mine) if only is None else [h for h in only if h in mine]


exec(compile(_t4, _h4, 'exec'), globals())

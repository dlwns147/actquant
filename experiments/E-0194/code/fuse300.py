"""fuse300.py (step 300): fuse207.py (executed here, not edited) whose launch of a layer's write goes BY ROW: kern207's kernels for the rows of the deployed rule ('each'), kern300's for the rows of FILL.
The split is by gate table: X.ae / X.af of fill300.py = X.at with -1 at the rows of the other rule; both kinds of launch are captured in the graph, a program gated out ends after its gate. A run with rows of one rule only makes
that rule's launches only, and a run with no fill row is fuse207 itself (X.at passed through). The fp32-phase launch is the deployed one. Switched on by go300.py"""
import os as _o3, sys as _s3, types as _t3
_h3 = _o3.path.join(_o3.path.dirname(_o3.path.abspath(__file__)), 'fuse207.py')
exec(compile(open(_h3).read(), _h3, 'exec'), globals())
import kern300 as _F3
_K7 = Q


def _launches(L, d, inp, o, S, Y, mode, at, ks, tt, ly, co, cs, kap, tau, ut, st, lam, dm, per, l2, Hk, M, last, kq, only=None, loss=None):
    X = _s3.modules['state207'].X; j = int(ly); r = []; fill = getattr(X, 'any_fill', False)
    a = (L, d, inp, o, S, Y, mode)
    b = (ks, tt, ly, co, cs, kap, tau, ut, st, lam, dm, per, l2, Hk, M, last, kq)
    if not fill: return _K7.launches(*a, at, *b, only, loss)
    assert at is not None and at is X.at[j], 'the gate table of a write is not X.at of its layer'
    X.l2, X.Hk = bool(l2), int(Hk)      # fill300.convert folds with the same keys
    if X.types is None: X.types = tuple(str(x.dtype) for x in inp); print(f'[s300] inputs of a write q, k, v, g, beta: {X.types}; the ring keeps k as BF16', flush=True)
    if X.any_each: r += _K7.launches(*a, X.ae[j], *b, only, loss)
    r += _F3.launches(*a, X.af[j], *b, X.F[j], only, loss)
    return r


Q = _t3.SimpleNamespace(launches=_launches, f32_launch=_K7.f32_launch)

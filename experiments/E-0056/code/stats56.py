"""E-0056 paired-binary statistics (prereg "Decision rule").
mcnemar_exact(b, c): two-sided exact McNemar = binomial test on the discordant pairs, p = min(1, 2 * P(X <= min(b, c))),
  X ~ Bin(b + c, 1/2) (exact fractions); b = #(A=1, B=0), c = #(A=0, B=1).
tango_ci(b, c, n): 95% Tango (1998) score interval of the paired risk difference delta = p10 - p01:
  {delta : |Z(delta)| <= z_0.975}, Z = (b - c - n*delta) / sqrt(n * (2*x + delta*(1 - delta))), x = restricted MLE of
  p01 under p10 - p01 = delta (root of 2n x^2 - B x - c delta (1 - delta) = 0, B = b(1-delta) + c(1-3 delta) - 2 d delta,
  d = n - b - c). Bounds by bisection (Z is monotone decreasing in delta)."""
import math
from fractions import Fraction

Z975 = 1.959963984540054


def mcnemar_exact(b, c):
    m = b + c
    if m == 0:
        return 1.0
    k = min(b, c)
    tail = sum(Fraction(math.comb(m, i), 2 ** m) for i in range(k + 1))
    return float(min(Fraction(1), 2 * tail))


def _x_restricted(b, c, n, delta):
    d = n - b - c
    B = b * (1 - delta) + c * (1 - 3 * delta) - 2 * d * delta
    disc = B * B + 8 * n * c * delta * (1 - delta)
    x = (B + math.sqrt(max(disc, 0.0))) / (4 * n)
    return min(max(x, max(0.0, -delta)), (1 - delta) / 2)


def tango_z(b, c, n, delta):
    x = _x_restricted(b, c, n, delta)
    var = n * (2 * x + delta * (1 - delta))
    num = b - c - n * delta
    if var <= 0:
        return math.inf if num > 0 else (-math.inf if num < 0 else 0.0)
    return num / math.sqrt(var)


def tango_ci(b, c, n, z=Z975, tol=1e-10):
    est = (b - c) / n

    def root(lo, hi, target):                      # Z(lo) > target >= Z(hi)
        for _ in range(200):
            mid = (lo + hi) / 2
            if tango_z(b, c, n, mid) > target:
                lo = mid
            else:
                hi = mid
            if hi - lo < tol:
                break
        return (lo + hi) / 2

    lower = -1.0 if tango_z(b, c, n, -1.0 + 1e-12) <= z else root(-1.0 + 1e-12, est, z)
    upper = 1.0 if tango_z(b, c, n, 1.0 - 1e-12) >= -z else root(est, 1.0 - 1e-12, -z)
    return lower, upper


def paired(a, bvals):
    """a, bvals: lists of 0/1 over the same units. Returns dict(diff, b, c, n, p, dir_a_gt_b, dir_b_gt_a, ci)."""
    assert len(a) == len(bvals) and len(a) > 0
    n = len(a)
    b = sum(1 for x, y in zip(a, bvals) if x and not y)
    c = sum(1 for x, y in zip(a, bvals) if y and not x)
    p = mcnemar_exact(b, c)
    lo, hi = tango_ci(b, c, n)
    return dict(diff=(b - c) / n, b=b, c=c, n=n, p=p, dir_a_gt_b=p < 0.05 and b > c, dir_b_gt_a=p < 0.05 and c > b,
                ci=[lo, hi])

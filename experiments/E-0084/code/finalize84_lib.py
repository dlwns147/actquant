import math, random


def paired(x, y, boot=2000, seed=0):
    """x, y: {unit: value}. Shared units only."""
    u = sorted(set(x) & set(y), key=str)
    n = len(u)
    if not n:
        return dict(n=0, diff=None)
    d = [x[k] - y[k] for k in u]
    diff = sum(d) / n
    rng = random.Random(seed)
    bs = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(boot))
    ao = sum(1 for k in u if x[k] > y[k])
    ro = sum(1 for k in u if x[k] < y[k])
    m = ao + ro
    p = min(1.0, 2 * sum(math.comb(m, i) for i in range(0, min(ao, ro) + 1)) / 2 ** m) if m else 1.0
    return dict(n=n, arm=sum(x[k] for k in u) / n, ref=sum(y[k] for k in u) / n, diff=diff,
                ci95=[bs[int(0.025 * boot)], bs[int(0.975 * boot) - 1]], arm_only=ao, ref_only=ro, sign_p=p)

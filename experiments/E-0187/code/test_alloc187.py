"""CPU regression of alloc187.dp (review v4 (1)): (1) exhaustive search agreement on small instances (random costs, isotonic and not, random
budgets); (2) at the real budget on the real p69 costs the DP recovers the profitable equal-byte exchange the greedy missed (head 741 up 2->3,
head 466 down 3->2: cost(DP) <= cost(HX1017 with that swap) < cost(HX1017)); bytes <= 6,997,856 with slack < 256 x min unit step.
usage: test_alloc187.py"""
import sys, os, itertools
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import alloc187 as A
fails = []
def check(c, m):
    print(('ok   ' if c else 'FAIL ') + m); (None if c else fails.append(m))

rng = np.random.default_rng(0); worst = 0.0; ninst = 0
for t in range(60):
    n = int(rng.integers(2, 7)); c = rng.exponential(1.0, (n, 5)) * rng.exponential(1.0, (n, 1))
    if t % 2: c = A.iso(c)
    lo, hi = int(A.UNITS.min()) * n, int(A.UNITS.max()) * n; cap = int(rng.integers(lo, hi + 1))
    best = np.inf
    for comb in itertools.product(range(5), repeat=n):
        if sum(A.UNITS[k] for k in comb) <= cap: best = min(best, sum(c[h, k] for h, k in enumerate(comb)))
    b = A.dp(c, cap); got = sum(c[h, k] for h, k in enumerate(b)); assert sum(A.UNITS[k] for k in b) <= cap
    worst = max(worst, abs(got - best) / max(best, 1e-12)); ninst += 1
check(worst < 1e-12, f'DP == exhaustive search on {ninst} small instances (max rel gap {worst:.1e})')
c = A.c69_iso(); ar = np.arange(A.n); i0 = np.array([A.MENU.index(int(x)) for x in A.HX]); cost = lambda b: float(c[ar, [A.MENU.index(int(x)) for x in b]].sum())
sw = A.HX.copy(); assert sw[741] == 2 and sw[466] == 3, (sw[741], sw[466]); sw[741] = 3; sw[466] = 2; assert A.by(sw) == A.BUDGET
b = A.plan(c)
check(cost(sw) < cost(A.HX), f'review swap 741 up / 466 down is profitable on p69 (gain {cost(A.HX) - cost(sw):.3e})')
check(cost(b) <= cost(sw) + 1e-15 and A.by(b) <= A.BUDGET, f'DP on p69 at the exact budget: cost {cost(b):.6e} <= swapped HX1017 {cost(sw):.6e} < HX1017 {cost(A.HX):.6e}; '
      f'bytes {A.by(b)} (slack {A.BUDGET - A.by(b)}), heads moved {int((b != A.HX).sum())}')
H7 = np.load(f'{A.HERE_}/bits_H7.npy').astype(int)          # E-0128 results/p69/dp/bits_H7.npy (byte copy): the incumbent's own DP on p69
print(f'   info: DP(p69) vs E-0128 H7: {int((b != H7).sum())} heads differ, bytes H7 {A.by(H7)}; DP(p69) vs HX1017: {int((b != A.HX).sum())} (HX1017 = H7 + accuracy-selected layers 10-17)')
print('ALL PASS' if not fails else f'{len(fails)} FAILED'); sys.exit(1 if fails else 0)

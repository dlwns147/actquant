# 11-26 HEADROOM, CROSS-FITTED (zero GPU; diagnosis only, verdict data are NOT used to calibrate or choose anything in the method).
# Question: at each budget, does ANY config we have already benchmarked (every arm's pick) beat the knapsack-FP16 on the 8-family
# verdict once the selection bias of "take the best arm" is removed? If not, no metric or selection rule over our current candidates
# can win there and the lever is candidate generation (search space / front); if yes, the right config exists and the metric misses it.
# Cross-fit: items split in two halves by md5(task, item) % 2; the arm with the best macro on one half is scored on the OTHER half
# against the knapsack on that half; both directions averaged. 95 % CI: 1000 item bootstraps (paired over arms), selection redone.
# Usage: M=<model> python3 tests/analysis/headroom_xfit.py
import os, hashlib, numpy as np
src = open('tests/analysis/rashomon_verdict.py').read(); exec(src[:src.index('pts = {}')])
TS = [t for ts in FAM.values() for t in ts]
def half(t, k): return int(hashlib.md5(f'{t}|{k}'.encode()).hexdigest(), 16) % 2
rng = np.random.default_rng(0); out = []
print(f'== {m}: cross-fitted headroom of the best already-benchmarked arm vs knapsack-FP16 (8-family macro, points)')
for i, b in enumerate(B):
    kn = load(KN, H, L, kf(i))
    if macro(kn) is None: print(f'  {b}: knapsack n/a'); continue
    X = {a: rows(a, i) for a in ARMS}; X = {a: x for a, x in X.items() if macro(x) is not None}
    if not X: print(f'  {b}: no arm'); continue
    names = list(X); items = {t: sorted(set(kn[t]).intersection(*[set(X[a][t]) for a in names]), key=str) for t in TS}
    V = {t: np.array([[X[a][t][k] for k in items[t]] for a in names] + [[kn[t][k] for k in items[t]]], float) for t in TS}   # last row = knapsack
    Hf = {t: np.array([half(t, k) for k in items[t]]) for t in TS}
    def mac(idx, h=None):      # (n_arms + 1,) family macro on item subset idx[t] (optionally only half h)
        fam = []
        for ts in FAM.values():
            fam.append(np.mean([V[t][:, idx[t] if h is None else idx[t][Hf[t][idx[t]] == h]].mean(1) for t in ts], 0))
        return np.mean(fam, 0)
    def xfit(idx):
        e = []
        for h in (0, 1):
            a_ = mac(idx, h); s = int(np.argmax(a_[:-1])); o = mac(idx, 1 - h); e.append(o[s] - o[-1])
        return np.mean(e)
    full = {t: np.arange(len(items[t])) for t in TS}; M0 = mac(full); est = xfit(full)
    bs = [xfit({t: rng.integers(0, len(items[t]), len(items[t])) for t in TS}) for _ in range(1000)]
    lo, hi = np.percentile(bs, [2.5, 97.5]); best = names[int(np.argmax(M0[:-1]))]
    out.append((b, est, lo, hi))
    print(f'  {b}: knapsack {M0[-1]:.2f} | {len(names)} arms, naive best {best} {M0[:-1].max():.2f} ({M0[:-1].max() - M0[-1]:+.2f}) | '
          f'cross-fitted best-arm minus knapsack {est:+.2f} [{lo:+.2f}, {hi:+.2f}] | s0le {M0[names.index("s0le")] - M0[-1]:+.2f}' if 's0le' in names else '')
print('RULE (registered 11-26 21h): headroom at a budget = cross-fitted CI above 0. Budgets with headroom: '
      + (', '.join(f'{b}' for b, e, lo, hi in out if lo > 0) or 'none') + ' | budgets where the knapsack is above every arm (CI below 0): '
      + (', '.join(f'{b}' for b, e, lo, hi in out if hi < 0) or 'none'))

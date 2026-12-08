# 11-23: resolution of the 16K 8-family verdict - per budget the 95 % CI half-width of the paired macro difference (S0 vs knapsack,
# item bootstrap, h12_judge.verdict) and the per-budget minimum detectable effect (~ 2.8 x SE for 80 % power at alpha 0.05).
import os, numpy as np
exec(open('tests/analysis/rashomon_verdict.py').read().split('pts = {}')[0])
hw = []
for i, b in enumerate(B):
    kn = load(KN, H, L, kf(i)); s0 = rows('S0', i); v = verdict(s0, kn); lo, hi = [float(x) for x in v[1].split('[')[1].split(']')[0].split(',')]
    hw.append((hi - lo) / 2); print(f'  {b}: S0 - knapsack {v[1].split(" [")[0]}, 95 % CI half-width {(hi - lo) / 2:.2f}, MDE(80 %) {2.8 * (hi - lo) / 2 / 1.96:.2f}')
print(f'{m}: median half-width {np.median(hw):.2f} macro points; median per-budget MDE {2.8 * np.median(hw) / 1.96:.2f}; '
      f'10-budget mean MDE {2.8 * np.median(hw) / 1.96 / np.sqrt(10):.2f}')

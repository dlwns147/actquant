# 11-26 follow-up of token_diag (ours' FP16-solved losses at mid budgets are mostly LENGTH): direction and size of the generated-length
# change vs FP16 per family, ours vs knapsack; mean ln(len / len_FP16) and the share of items whose length is off by > 2x.
import os, sys, numpy as np
src = open('tests/analysis/token_diag.py').read(); exec(src[:src.index("print(f'== {m}: ours")])
def L(x):
    g = x.get('generated_tokens'); return float(g) if isinstance(g, (int, float)) and g > 0 else float(max(len(txt(x).split()), 1))
print(f'== {m}: mean ln(generated tokens / FP16) [share off by > 2x] ours | knapsack')
for i, b in enumerate(Bs):
    line = f'  {b}:'
    for fam, ts in {**FAMH, **FAML}.items():
        ro, rk = [], []
        for t in ts:
            O, K, F = item(OURS, i, fam, t), item(KN, 2 * i + 1, fam, t), item(FP, 0, fam, t)
            for k_ in set(O) & set(K) & set(F): ro.append(np.log(L(O[k_]) / L(F[k_]))); rk.append(np.log(L(K[k_]) / L(F[k_])))
        if ro: ro, rk = np.array(ro), np.array(rk); line += f' | {fam[:8]} {ro.mean():+.2f}[{np.mean(abs(ro) > np.log(2)):.2f}] {rk.mean():+.2f}[{np.mean(abs(rk) > np.log(2)):.2f}]'
    print(line)

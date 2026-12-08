"""Figure for E-0014 (round 1) from results/full_r1/results.json:  python3 code/figs.py  (run from the experiment dir)"""
import json, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
SRC = sys.argv[1] if len(sys.argv) > 1 else 'results/full_r1/results.json'
R = json.load(open(SRC))
num = lambda v: float(v) if not isinstance(v, str) else (float('inf') if v == '+inf' else float('-inf'))
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
for ax, fr, ttl in zip(axs, ('primary', 'h50'), ('Primary: HELMET-200 rows with aligned FP16 + LongBench-16K', 'Sensitivity (deviation): HELMET-50 + LongBench-16K')):
    rows = [(k, v) for k, v in R[fr]['families'].items() if v['eligible'] and v['target']]
    for i, (k, v) in enumerate(rows):
        for dx, key, c, lab in ((-0.15, 'corr', 'tab:orange', 'FP16-wrong items (correction)'), (0.15, 'pres', 'tab:blue', 'FP16-correct items (preservation)')):
            b = v[key]; p, lo, hi = num(b['point']), num(b['lo']), num(b['hi'])
            ax.errorbar(i + dx, p, yerr=[[p - lo], [hi - p]], fmt='o', color=c, capsize=3, label=lab if i == 0 else None)
    ax.axhline(0, color='k', lw=.6); ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([k.split('|')[0] + f"\n{k.split('|')[1]} GiB\nn=" + '+'.join(str(n) for n in v['n_items'].values()) for k, v in rows], fontsize=7)
    ax.set_title(ttl, fontsize=9)
axs[0].set_ylabel('knapsack − s0le contribution (pp of task score)'); axs[0].legend(fontsize=7)
plt.tight_layout(); plt.savefig('results/figures/contributions.png', dpi=110)

"""E-0013 figures from <res>/analysis/analysis.json + bootstrap_W.npz -> <res>/figures/*.png and <res>/figures.yaml.
    python3 tests/rloop/e0013_figs.py <res_dir>"""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = sys.argv[1]; A = json.load(open(f'{R}/analysis/analysis.json')); Bw = np.load(f'{R}/analysis/bootstrap_W.npz'); os.makedirs(f'{R}/figures', exist_ok=True)
TASKS = ['json_kv', 'kilt_nq', 'kilt_triviaqa', 'kilt_hotpotqa', 'icl_banking77', 'icl_clinic150']; BUD = ['5.155', '5.762']
# 1: per-draw D with bootstrap 95% interval
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for j, b in enumerate(BUD):
    C = A['budgets'][b]['configs']; names = sorted(C, key=lambda x: C[x]['D']); y = np.array([C[x]['D'] for x in names]) * 100
    lo = np.array([C[x]['ci95'][0] for x in names]) * 100; hi = np.array([C[x]['ci95'][1] for x in names]) * 100
    ax[j].errorbar(range(len(names)), y, yerr=[y - lo, hi - y], fmt='o', ms=4, color='#3b6ea8', ecolor='#9db7d5', capsize=2)
    ax[j].axhline(0, color='k', lw=1); ax[j].set_title(f'{b} GiB: W = {A["budgets"][b]["W"]} of {A["n"]} draws')
    ax[j].set_xlabel('uniform draws, sorted by D'); ax[j].set_xticks([])
ax[0].set_ylabel('D = six-task mean of (draw - knapsack)\n[score points, 0-100 scale]')
fig.tight_layout(); fig.savefig(f'{R}/figures/draw_differences.png', dpi=110); plt.close(fig)
# 2: per-task differences across draws
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for j, b in enumerate(BUD):
    C = A['budgets'][b]['configs']
    ax[j].boxplot([[C[x]['task_diff'][t] * 100 for x in C] for t in TASKS], labels=[t.replace('icl_', '').replace('kilt_', '') for t in TASKS])
    ax[j].axhline(0, color='k', lw=1); ax[j].set_title(f'{b} GiB'); ax[j].tick_params(axis='x', rotation=30)
ax[0].set_ylabel('per-task mean difference, draw - knapsack\n[score points]')
fig.tight_layout(); fig.savefig(f'{R}/figures/task_differences.png', dpi=110); plt.close(fig)
# 3: bootstrap distribution of W_b
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
for j, b in enumerate(BUD):
    w = Bw[f'W_{b}']; ax[j].hist(w, bins=np.arange(-0.5, A['n'] + 1.5, 1), color='#7a9e5a')
    ax[j].axvline(A['budgets'][b]['W'], color='k', ls='--', label='observed W'); ax[j].axvline(A['k'] - 0.5, color='r', ls=':', label=f'k = {A["k"]}')
    ax[j].set_title(f'{b} GiB'); ax[j].set_xlabel('number of panel winners W in a resample'); ax[j].legend()
ax[0].set_ylabel(f'count of {len(w)} cluster resamples')
fig.tight_layout(); fig.savefig(f'{R}/figures/bootstrap_W.png', dpi=110); plt.close(fig)
open(f'{R}/figures.yaml', 'w').write(f"""- file: figures/draw_differences.png
  title: Each uniform draw's six-task difference from the knapsack, per budget
  caption: One point per uniformly sampled memory-feasible configuration (n = {A['n']} per budget), with its 95% joint cluster-bootstrap interval (B = 2000). One deterministic greedy run per configuration.
  how_to_read: Points at or above the zero line are panel winners (D >= 0). Intervals that cross zero mark near-zero configurations.
  claim: C-0038
- file: figures/task_differences.png
  title: Per-task differences of the draws from the knapsack
  caption: Box plots over the n draws of the per-task mean difference (draw - knapsack), on the same fresh clusters.
  how_to_read: Shows which of the six fresh tasks drive the overall difference at each budget.
  claim: C-0038
- file: figures/bootstrap_W.png
  title: Number of panel winners under cluster resampling
  caption: Distribution of W_b over 2000 joint cluster-bootstrap resamples; dashed = observed W_b, dotted red = the C-0046 threshold k(n) = {A['k']}.
  how_to_read: Mass at W = 0 at both budgets supports the C-0038 refutation event; mass at or right of the red line supports the C-0046 exceedance event.
  claim: C-0046
""")
print('figures written')

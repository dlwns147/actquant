"""E-0025 figures from results/analysis/summary.json. Usage: python3 make_figures.py <results_dir>
Fix round 1: selection-half points are drawn WITHOUT interval bars (they selected the allocations, so no post-selection coverage);
the +2 pp preregistered criterion is drawn only for the primary cap (5.762 GiB); the zero line is a sign reference only."""
import json, os, sys
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import numpy as np
R = sys.argv[1]; s = json.load(open(os.path.join(R, 'analysis', 'summary.json'))); os.makedirs(os.path.join(R, 'figures'), exist_ok=True)
TASKS = ['json_kv', 'kilt_nq', 'kilt_triviaqa', 'kilt_hotpotqa', 'icl_banking77', 'icl_clinic150']
fig, axs = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
for ax, b in zip(axs, ('5.155', '5.762')):
    sel = s[b]['contrasts']['task_specific_minus_common_selection']; ys = np.arange(7)[::-1]
    ax.plot([sel['per_task'][t]['diff_pp'] for t in TASKS] + [sel['est_pp']], ys + 0.15, 'D', color='tab:gray', mfc='none',
            label='selection half (used to choose; descriptive, no interval)')
    iv = s[b]['contrasts']['task_specific_minus_common_heldout']
    v = [iv['per_task'][t]['diff_pp'] for t in TASKS] + [iv['est_pp']]
    e = [1.96 * iv['per_task'][t]['se_pp'] for t in TASKS] + [iv['tcrit'] * iv['se_pp']]
    ax.errorbar(v, ys - 0.15, xerr=e, fmt='o', color='k', capsize=3, label='held-out half, 95% interval')
    ax.axvline(0, color='gray', ls='--', lw=0.8, label='zero (sign reference)')
    if b == '5.762':
        ax.axvline(2, color='tab:red', ls=':', label='+2 pp primary criterion (5.762 GiB only)')
        ax.annotate(f'primary: upper {iv["hi_pp"]:+.2f} < +2 -> KILL', xy=(iv['hi_pp'], ys[-1] - 0.15), xytext=(3, -0.9),
                    fontsize=8, color='tab:red', arrowprops=dict(arrowstyle='->', color='tab:red'))
        ax.set_title('5.762 GiB cap (primary)')
    else:
        ax.set_title('5.155 GiB cap (secondary, no decision threshold)')
    ax.set_yticks(ys); ax.set_yticklabels(TASKS + ['6-task mean']); ax.set_xlabel('task-specific − common score (percentage points)')
    ax.set_ylim(-1.3, 6.6)
h, l = axs[1].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=2, fontsize=7.5)
fig.suptitle('Task-specific vs common allocation (50 clusters per task per half)'); fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig(os.path.join(R, 'figures', 'gap_selection_vs_heldout.png'), dpi=80); plt.close(fig)
fig, ax = plt.subplots(figsize=(7.5, 4.2)); x = np.arange(2)
names = [('task_specific_minus_knapsack_heldout', 'task-specific − knapsack'), ('common_minus_knapsack_heldout', 'common − knapsack'),
         ('task_specific_minus_common_heldout', 'task-specific − common (primary contrast at 5.762)')]
for j, (n, lab) in enumerate(names):
    v = [s[b]['contrasts'][n]['est_pp'] for b in ('5.155', '5.762')]
    lo = [s[b]['contrasts'][n]['lo_pp'] for b in ('5.155', '5.762')]; hi = [s[b]['contrasts'][n]['hi_pp'] for b in ('5.155', '5.762')]
    ax.errorbar(x + (j - 1) * 0.2, v, yerr=[np.array(v) - lo, np.array(hi) - v], fmt='o', capsize=4, label=lab)
ax.axhline(0, color='gray', ls='--', lw=0.8, label='zero (sign reference)')
ax.hlines(2, 1.05, 1.35, color='tab:red', ls=':', label='+2 pp primary criterion')
p = s['5.762']['contrasts']['task_specific_minus_common_heldout']
ax.annotate(f'upper {p["hi_pp"]:+.2f} < +2 -> KILL', xy=(1.2, p['hi_pp']), xytext=(0.45, 3.6), fontsize=8, color='tab:red',
            arrowprops=dict(arrowstyle='->', color='tab:red'))
ax.set_xticks(x); ax.set_xticklabels(['5.155 GiB (secondary)', '5.762 GiB (primary)']); ax.set_xlim(-0.6, 1.6); ax.set_ylim(-21, 6.5)
ax.set_ylabel('6-task mean difference (pp), held-out half'); ax.legend(fontsize=7.5, loc='lower right'); ax.set_title('Held-out contrasts, 95% Welch intervals')
fig.tight_layout(); fig.savefig(os.path.join(R, 'figures', 'heldout_contrasts.png'), dpi=80); plt.close(fig)
open(os.path.join(R, 'figures.yaml'), 'w').write(
"""- file: figures/gap_selection_vs_heldout.png
  title: Task-specific minus common allocation, selection half vs held-out half
  caption: Exact paired differences over 50 question clusters per task per half (one greedy run per allocation, one frozen pool of 20 draws per cap). Black = held-out half with approximate 95% intervals (per task normal; 6-task mean Welch t, choices held fixed). Open grey diamonds = selection half, shown as point values only; these scores chose the allocations, so they are descriptive and carry no interval or coverage claim. The red +2 pp criterion applies only to the primary cap, 5.762 GiB.
  how_to_read: The grey selection-half values are biased upward by selection and are not evidence of transfer. Only the black held-out 6-task interval is the test. At 5.762 GiB its upper bound (+0.26 pp) lies below the +2 pp line, which is the preregistered KILL outcome. At 5.155 GiB (secondary) no decision threshold is applied.
  claim: C-0096
- file: figures/heldout_contrasts.png
  title: Held-out six-task contrasts against each other and against the knapsack
  caption: Six-task equal-weight mean paired difference on the held-out half (50 clusters per task), 95% Welch-Satterthwaite intervals; knapsack = knap7 at 5.155 GiB, knap13 at 5.762 GiB. The dashed zero line is a sign reference only; the red dotted +2 pp mark is the preregistered criterion for the primary task-specific-minus-common contrast at 5.762 GiB.
  how_to_read: Position relative to zero shows the sign of each difference (an interval crossing zero leaves the sign unresolved). The primary decision is read only against the +2 pp mark at 5.762 GiB; there the task-specific-minus-common interval (-6.26 to +0.26 pp) crosses zero but its upper bound is below +2 pp, which meets the KILL criterion. The knapsack contrasts are pointwise secondary comparisons with no decision threshold.
  claim: C-0096
""")

"""Sensitivity figure from results/sim/*.json (round-1 raw simulation outputs of the corrected, registered analysis).
Each curve is the fraction of simulated runs in which the named event occurred. The planted-module curve uses knee runs only
(no causal module exists under the null, so no recovery is plotted at 0 pp)."""
import json, glob, os, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
fig, ax = plt.subplots(1, 2, figsize=(9.5, 4.2), sharey=True)
for a, b in zip(ax, ['5.155', '5.762']):
    S = sorted([json.load(open(f)) for f in glob.glob(f'{R}/sim/sim_{b}_*.json') if '_knee_' in f or '_null_' in f], key=lambda d: d['delta_pp'])
    x = [d['delta_pp'] for d in S]; K = [d for d in S if d['cond'] == 'knee']; n = S[0]['reps']
    a.plot(x, [d['rate_both_lb_pos'] for d in S], marker='o', lw=2, label='both lower bounds > 0 (per-budget decision)')
    a.plot(x, [d['rate_lb_mean_pos'] for d in S], marker='s', ls=':', label='lower bound of gain over mean > 0')
    a.plot(x, [d['rate_lb_raw_pos'] for d in S], marker='^', ls=':', label='lower bound of gain over raw widths > 0')
    a.plot([d['delta_pp'] for d in K], [d['rate_planted_selected'] for d in K], marker='x', ls='--', c='gray', label='planted module among selected (knee runs)')
    a.axhline(0.8, ls='--', c='k', lw=0.6); a.set_title(f'{b} GiB (simulated base wrong rate {S[0]["p0"]:.3f})', fontsize=9)
    a.set_xlabel('planted knee: extra wrong answers below the cutoff (pp)'); a.set_ylim(-0.03, 1.03)
ax[0].set_ylabel(f'fraction of {n} simulated runs'); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, fontsize=7.5, loc='lower center', ncol=2, frameon=False)
fig.tight_layout(rect=(0, 0.13, 1, 1))
fig.savefig(f'{R}/figures/power.png', dpi=100)

"""E-0019 figures from results/analysis.json (written by analyze.py).
    python figs.py RESULTS_DIR"""
import json, os, sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

R = sys.argv[1]; F = os.path.join(R, 'figures'); os.makedirs(F, exist_ok=True)
an = json.load(open(os.path.join(R, 'analysis.json')))
BUD = ['4.548', '5.155', '5.357', '5.762']; x = np.arange(len(BUD))
C = {'heldout': '#1f5fa8', 'selection': '#d0731d'}

# 1. knapsack-minus-s0le differences (A, T, J_ref) with 95% bootstrap intervals, both document sets
fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, (m, lab) in zip(axs, [('A', 'projected energy A'), ('T', 'total energy T'), ('J_ref', 'J (JSD vs FP16 pass)')]):
    for k, (ds, off) in enumerate((('heldout', -0.12), ('selection', 0.12))):
        t = an[ds]['table']; mu = np.array([t[b]['diff'][m]['mean'] for b in BUD])
        lo = np.array([t[b]['diff'][m]['lo'] for b in BUD]); hi = np.array([t[b]['diff'][m]['hi'] for b in BUD])
        ax.errorbar(x + off, mu, yerr=[mu - lo, hi - mu], fmt='o', color=C[ds], capsize=3,
                    label=f"{'held-out (primary)' if ds == 'heldout' else 'selection (secondary)'} docs, n=16")
    ax.axhline(0, color='k', lw=0.8); ax.set_xticks(x); ax.set_xticklabels(BUD); ax.set_xlabel('memory budget (GiB)')
    ax.set_ylabel(f'knapsack − s0le, {lab}'); ax.set_title(lab, fontsize=10)
    for b in ('5.155', '5.762'):
        ax.axvspan(BUD.index(b) - 0.3, BUD.index(b) + 0.3, color='0.92', zorder=0)
axs[0].legend(fontsize=7, loc='best')
fig.suptitle('Paired per-document difference, 95% bootstrap interval (10,000 resamples of 16 documents); grey = target budgets', fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(F, 'diff_by_budget.png'), dpi=110); plt.close(fig)

# 2. per-document A difference vs T difference at the two targets (held-out documents)
fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
for ax, b in zip(axs, ('5.155', '5.762')):
    pd_ = an['heldout']['table'][b]['per_doc_diff']
    ax.scatter(pd_['T'], pd_['A'], color=C['heldout'], s=22)
    ax.axhline(0, color='k', lw=0.8); ax.axvline(0, color='k', lw=0.8)
    ax.set_xlabel('knapsack − s0le total energy T (per doc mean)'); ax.set_ylabel('knapsack − s0le projected energy A')
    ax.set_title(f'{b} GiB, 16 held-out documents', fontsize=10)
fig.suptitle('C-0039 predicts points in the lower-right quadrant (A lower, T higher for the knapsack)', fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(F, 'per_doc_A_vs_T.png'), dpi=110); plt.close(fig)

yaml = f"""- file: figures/diff_by_budget.png
  title: Knapsack minus s0le in projected error, total error and J, by budget
  caption: Mean over 16 documents of the paired per-document difference; bars = 95% document-bootstrap interval (10,000 resamples, seed 11). Blue = held-out documents (primary), orange = J's selection documents (secondary). Grey bands mark the target budgets 5.155 and 5.762 GiB.
  how_to_read: A point below zero means the knapsack has less of that error than s0le. C-0039 needs the left panel's held-out intervals below zero and the middle panel's above zero at both grey budgets.
  claim: C-0039
- file: figures/per_doc_A_vs_T.png
  title: Per-document projected vs total error difference at the target budgets
  caption: Each point is one held-out document; axes are knapsack minus s0le mean energies over its 512 scored positions.
  how_to_read: C-0039 predicts points in the lower-right quadrant; points along a rising diagonal mean the projected error just tracks total error (C-0071).
  claim: C-0071
"""
open(os.path.join(R, 'figures.yaml'), 'w').write(yaml)
print('figures written')

"""E-0002 figures + metrics.json from results/analysis (output of tests/rloop/e0002_analyze.py).
    python experiments/E-0002/code/make_figures.py experiments/E-0002/results"""
import json, sys, os
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = sys.argv[1]; A = f'{R}/analysis'; F = f'{R}/figures'; os.makedirs(F, exist_ok=True)
cells = json.load(open(f'{A}/cells.json')); det = json.load(open(f'{A}/details.json'))
KC = [f'{b}|{t}|map{k}' for b, t in [('5.155', 'finals:7'), ('5.762', 'finals:13')] for k in range(4)]
SC = [f'{b}|{t}|map{k}' for b, t in [('5.155', 's0le:3'), ('5.762', 's0le:6')] for k in range(4)]

# metrics.json: one value per analysis seed (17, 29, 43) per cell
met = {}
for m in ['res_acc', 'kappa', 'dauc_mean', 'raw_gap_constrained', 'gen_gain']:
    met[m] = {c: [cells[f'seed{s}|{c}']['point'][m] for s in (17, 29, 43)] for c in KC + SC if f'seed17|{c}' in cells}
json.dump(met, open(f'{R}/metrics.json', 'w'), indent=1)

# Fig 1: forest plot, seed 17, knapsack cells, three C-0024 metrics with 90% CIs and margins
fig, ax = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
for a, (m, lab, lim) in zip(ax, [('res_acc', 'Held-out residual accuracy (fraction)', 0.02), ('dauc_mean', 'Mean AUROC change, knapsack - FP16', 0.02), ('kappa', 'Question-dependent shift fraction kappa', 0.10)]):
    for y, c in enumerate(KC):
        r = cells[f'seed17|{c}']; p = r['point'][m]; lo, hi = r[m + '_ci90']
        a.errorbar(p, y, xerr=[[p - lo], [hi - p]], fmt='o', color='C0' if '5.155' in c else 'C1', capsize=3)
    if m == 'kappa': a.axvline(lim, ls='--', c='k')
    else: a.axvspan(-lim, lim, color='0.85'); a.axvline(0, c='k', lw=0.5)
    a.set_xlabel(lab)
ax[0].set_yticks(range(len(KC))); ax[0].set_yticklabels([c.replace('|', ' ') for c in KC], fontsize=8)
fig.suptitle('Seed-17 split: point estimate and 90% bootstrap interval (10,000 question draws); grey = +-0.02 margin, dashed = 0.10')
fig.tight_layout(); fig.savefig(f'{F}/c0024_margins.png', dpi=90); plt.close(fig)

# Fig 2: fitted class offsets (full-data mean of centered knapsack-minus-FP16 log-score shifts), identity map
fig, ax = plt.subplots(figsize=(6, 3.5)); x = np.arange(6)
for i, c in enumerate(['5.155|finals:7|map0', '5.762|finals:13|map0']):
    ax.bar(x + (i - 0.5) * 0.4, det[c]['offset_full'], 0.4, label=c.split('|')[1] + f' ({c.split("|")[0]} GiB)')
ax.set_xticks(x); ax.set_xticklabels([f'class {k}' for k in range(6)]); ax.set_ylabel('Centered log-score shift (nats)'); ax.axhline(0, c='k', lw=0.5); ax.legend(fontsize=8)
ax.set_title('Fitted class-preference offsets, original label map'); fig.tight_layout(); fig.savefig(f'{F}/offsets_map0.png', dpi=90); plt.close(fig)

# Fig 3: per-pair AUROC FP16 vs knapsack (identity map, both budgets)
fig, ax = plt.subplots(figsize=(5, 5))
for c, col in [('5.155|finals:7|map0', 'C0'), ('5.762|finals:13|map0', 'C1')]:
    pp = det[c]['per_pair']; xs = [v[0] for v in pp.values()]; ys = [v[1] for v in pp.values()]
    ax.scatter(xs, ys, c=col, label=c.split('|')[1])
ax.plot([0.5, 1], [0.5, 1], 'k--', lw=0.7); ax.set_xlabel('FP16 pairwise AUROC'); ax.set_ylabel('Knapsack pairwise AUROC'); ax.legend(fontsize=8)
ax.set_title('15 class pairs, original map'); fig.tight_layout(); fig.savefig(f'{F}/pair_auroc_map0.png', dpi=90); plt.close(fig)
print('ok')

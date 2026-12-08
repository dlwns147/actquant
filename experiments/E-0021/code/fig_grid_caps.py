"""E-0021 figure (audit round 0 fix): full memory range of all 520 grid rows, every selection with its own cap marker,
signed slack per budget, and the budget-dependent score difference (hard-cap J minus historical J).
python3 code/fig_grid_caps.py   (run from experiments/E-0021); reads results/selections.csv and results/grid_rows.json"""
import csv, json, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
G, MB = 2 ** 30, 2 ** 20
R = json.load(open('results/grid_rows.json'))
S = list(csv.DictReader(open('results/selections.csv')))
H = {r['budget_string']: r for r in S if r['rule'] == 'historical'}
C = {r['budget_string']: r for r in S if r['rule'] == 'hard_cap' and r['source_row']}
labels = list(H)  # the 10 archive budget labels, ascending

fig, axs = plt.subplots(1, 3, figsize=(15, 4.8), gridspec_kw={'width_ratios': [1.6, 1, 1]})
ax = axs[0]
xs = [r['repo_bytes'] / G for r in R]
ax.scatter(xs, [r['J'] for r in R], s=5, c='0.75', label=f'grid rows ({len(R)})')
for b in labels:
    cap = int(H[b]['cap_bytes']) / G
    ax.axvline(cap, color='0.4', ls=':', lw=0.7)
for d, m, kw, lab in [(H, 'x', dict(c='tab:red'), 'historical box pick'),
                      (C, 'o', dict(facecolors='none', edgecolors='tab:green'), 'hard-cap pick')]:
    ax.scatter([float(r['repo_bytes']) / G for r in d.values()], [float(r['stored_J']) for r in d.values()],
               marker=m, s=45, label=lab, **kw)
ax.plot([], [], color='0.4', ls=':', lw=0.7, label='budget caps (10 labels)')
ax.set_xlim(min(xs) - 0.05, max(xs) + 0.05)
ax.set_yscale('log'); ax.set_xlabel('repository memory formula (GiB, 16,384 tokens)')
ax.set_ylabel('stored calibration score J (log, lower = better)'); ax.legend(fontsize=8)
ax.set_title('(a) all 520 rows, full memory range')

ax = axs[1]
x = range(len(labels))
ax.axhline(0, color='k', lw=0.8)
ax.plot(x, [float(H[b]['slack_bytes']) / MB for b in labels], 'x-', c='tab:red', label='historical box pick')
ax.plot(x, [float(C[b]['slack_bytes']) / MB for b in labels], 'o-', mfc='none', c='tab:green', label='hard-cap pick')
for b in ('5.560', '6.166'):  # alternate budget strings for the same labels
    if b in C:
        i = labels.index({'5.560': '5.559', '6.166': '6.165'}[b])
        ax.scatter([i], [float(C[b]['slack_bytes']) / MB], marker='^', c='tab:olive', s=30,
                   label='hard-cap, alternate string (5.560 / 6.166)' if b == '5.560' else None)
ax.set_xticks(list(x)); ax.set_xticklabels(labels, rotation=60, fontsize=8)
ax.set_xlabel('budget label (GiB)'); ax.set_ylabel('signed slack = cap - memory (MiB); < 0 = over cap')
ax.legend(fontsize=7); ax.set_title('(b) signed slack per budget')

ax = axs[2]
d = [float(C[b]['stored_J']) - float(H[b]['stored_J']) for b in labels]
ax.axhline(0, color='k', lw=0.8)
ax.bar(list(x), d, color=['tab:blue' if v < 0 else 'tab:orange' for v in d])
ax.set_yscale('symlog', linthresh=1e-4)
ax.set_xticks(list(x)); ax.set_xticklabels(labels, rotation=60, fontsize=8)
ax.set_xlabel('budget label (GiB)'); ax.set_ylabel('J(hard-cap) - J(historical) (symlog)')
ax.set_title('(c) score difference: blue < 0 (hard-cap lower),\norange > 0 (hard-cap higher)', fontsize=9)
fig.tight_layout(); fig.savefig('results/figures/grid_caps.png', dpi=90)

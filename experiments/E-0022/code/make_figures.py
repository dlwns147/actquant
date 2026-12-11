"""E-0022: per_unit.jsonl and figures from results/analysis/analysis.json (written by tests/rloop/e0013b_analyze.py).
    python3 code/make_figures.py"""
import json, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0022/results'
A = json.load(open(f'{R}/analysis/analysis.json')); M = json.load(open(f'{R}/metrics.json'))
TASKS = ['json_kv', 'kilt_nq', 'kilt_triviaqa', 'kilt_hotpotqa', 'icl_banking77', 'icl_clinic150']
BUD = ['5.155', '5.762']; PER = A['per_config']
os.makedirs(f'{R}/figures', exist_ok=True)
with open(f'{R}/per_unit.jsonl', 'w') as f:
    for m, g in M.items():
        for grp, vals in g.items():
            for v in vals: f.write(json.dumps(dict(metric=m, group=grp, unit='panel_P1', value=v)) + '\n')
    for nm, v in sorted(PER.items()):
        f.write(json.dumps(dict(metric='D_P1_vs_knapsack', group=f'band_uniform_{v["budget"]}', unit=nm, value=v['D_P1'])) + '\n')
# fig 1: six-task mean difference per draw with 95% bootstrap interval
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for ax, b in zip(axs, BUD):
    ns = sorted([n for n in PER if PER[n]['budget'] == b], key=lambda n: PER[n]['D_P1'])
    y = [100 * PER[n]['D_P1'] for n in ns]; lo = [100 * PER[n]['ci95'][0] for n in ns]; hi = [100 * PER[n]['ci95'][1] for n in ns]
    x = range(len(ns)); ax.errorbar(x, y, yerr=[[a - l for a, l in zip(y, lo)], [h - a for a, h in zip(y, hi)]], fmt='o', ms=4, capsize=2)
    ax.axhline(0, color='r', lw=1, ls='--', label='knapsack (tie line)')
    ax.set_title(f'{b} GiB: W = {A[f"budget_{b}"]["W_P1"]} of 20'); ax.set_xlabel('band draw (sorted by difference)')
axs[0].set_ylabel('draw − knapsack, six-task mean (points)'); axs[0].legend(loc='lower right', fontsize=8)
fig.tight_layout(); fig.savefig(f'{R}/figures/draw_vs_knapsack.png', dpi=110); plt.close(fig)
# fig 2: per-task differences, all draws
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, b in zip(axs, BUD):
    ns = [n for n in PER if PER[n]['budget'] == b]
    ax.boxplot([[100 * PER[n]['task_diff_P1'][t] for n in ns] for t in TASKS], labels=[t.replace('icl_', '').replace('kilt_', '') for t in TASKS])
    ax.axhline(0, color='r', lw=1, ls='--'); ax.set_title(f'{b} GiB (20 draws)'); ax.tick_params(axis='x', labelsize=8)
axs[0].set_ylabel('draw − knapsack per task (points)')
fig.tight_layout(); fig.savefig(f'{R}/figures/per_task_diff.png', dpi=110); plt.close(fig)
# fig 3: json_kv failure typology among band draws
TY = A['jsonkv_typology']; fig, ax = plt.subplots(figsize=(6, 3.6)); w = 0.35
keys = [('nearmiss_share', 'near-miss (prefix ≥ 8)'), ('rival_value_share', 'other record value'), ('degenerate_share', 'degenerate repetition')]
for i, b in enumerate(BUD):
    t = TY[f'draws_{b}']; ax.bar([j + (i - 0.5) * w for j in range(3)], [100 * t[k] for k, _ in keys], w, label=f'{b} GiB draws (failed {t["failed"]} of {t["n_items"]})')
ax.set_xticks(range(3)); ax.set_xticklabels([l for _, l in keys], fontsize=8); ax.set_ylabel('share of failed json_kv outputs (%)')
ax.axhline(50, color='gray', lw=0.8, ls=':'); ax.axhline(25, color='gray', lw=0.8, ls='-.'); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(f'{R}/figures/jsonkv_typology.png', dpi=110); plt.close(fig)
print('ok')

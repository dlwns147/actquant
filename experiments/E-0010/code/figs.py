"""E-0010 figures from results/full (run: python3 code/figs.py from experiments/E-0010). Round 1: primary = all-rows pairing rule."""
import json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, numpy as np, os
R = json.load(open('results/full/panel_results.json')); M = json.load(open('results/full/memory_recount.json')); os.makedirs('results/figures', exist_ok=True)
B = list(R); x = np.arange(len(B))
fig, ax = plt.subplots(figsize=(8, 4))
for off, k, kc, lab in ((-.15, 'c8', 'c8_ci', 'eight-family macro'), (.15, 'c6', 'c6_ci', 'six-task macro')):
    y = [R[b][k] for b in B]; lo = [R[b][kc][0] for b in B]; hi = [R[b][kc][1] for b in B]
    ax.errorbar(x + off, y, yerr=[np.subtract(y, lo), np.subtract(hi, y)], fmt='o', capsize=3, label=lab)
ax.axhline(0, c='k', lw=.6); ax.set_xticks(x); ax.set_xticklabels(B, rotation=45); ax.set_xlabel('memory budget (GiB)')
ax.set_ylabel('knapsack − s0le (macro points)'); ax.set_title('Contrast under two panel weightings (95% joint cluster bootstrap)')
for b in ('5.155', '5.762'): ax.axvspan(B.index(b) - .4, B.index(b) + .4, color='y', alpha=.15)
ax.legend(); fig.tight_layout(); fig.savefig('results/figures/contrasts.png', dpi=110)
fig, ax = plt.subplots(figsize=(8, 3.5))
y = [R[b]['diff'] for b in B]; lo = [R[b]['diff_ci'][0] for b in B]; hi = [R[b]['diff_ci'][1] for b in B]
ax.errorbar(x, y, yerr=[np.subtract(y, lo), np.subtract(hi, y)], fmt='s', capsize=3, c='C2'); ax.axhline(0, c='k', lw=.6)
for b in ('5.155', '5.762'): ax.axvspan(B.index(b) - .4, B.index(b) + .4, color='y', alpha=.15)
ax.set_xticks(x); ax.set_xticklabels(B, rotation=45); ax.set_xlabel('memory budget (GiB)'); ax.set_ylabel('six-task − eight-family (points)')
ax.set_title('Panel difference of the contrast'); fig.tight_layout(); fig.savefig('results/figures/panel_difference.png', dpi=110)
# memory: bytes above the cap (cap = float(3-decimal budget) x 2^30, the selection code's own cap) under four accountings.
# Audit round 2: all four accountings plotted for BOTH arms, in two aligned panels (shared x and y axes).
LAB = (('code_bytes', 'project formula (selection accounting)', '-', 'C0'), ('recount_bytes', 'recount, rotary-cache convention', '--', 'C1'),
       ('recount_deployed_bytes', 'recount, inv_freq-only convention', ':', 'C2'), ('recount_kivi_word_bytes', 'recount, inv_freq-only + KIVI 32//bits word packing', '-.', 'C3'))
YL = (-25, 25); MiB = 2**20
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True, sharey=True)
for ax, (arm, name) in zip(axs, (('knap', 'knapsack'), ('s0le', 's0le'))):
    r = sorted([m for m in M if m['arm'] == arm], key=lambda m: m['budget']); xb = [float(m['budget']) for m in r]
    for k, lab, ls, col in LAB:
        v = np.array([(m[k] - m['budget_bytes']) / MiB for m in r])
        ax.plot(xb, np.clip(v, *YL), 'o' + ls, c=col, ms=4, label=lab)
    for b in (5.155, 5.762): ax.axvspan(b - .04, b + .04, color='y', alpha=.2, lw=0)
    m5 = next(m for m in r if abs(float(m['budget']) - 5.762) < 1e-9); ex = m5['recount_kivi_word_bytes'] - m5['budget_bytes']
    ax.annotate(f'5.762: KIVI word packing\n{ex:+,} B ({ex / MiB:+.1f} MiB) over cap', xy=(5.762, ex / MiB), xytext=(4.55, 19 if arm == 's0le' else -14),
                fontsize=7, arrowprops=dict(arrowstyle='->', lw=.6))
    m6 = r[-1]; lo = min(m6[k] - m6['budget_bytes'] for k, *_ in LAB) / MiB; hi = max(m6[k] - m6['budget_bytes'] for k, *_ in LAB) / MiB
    ax.annotate(f'6.368 clipped:\n{-hi:.0f}–{-lo:.0f} MiB below cap', xy=(float(m6['budget']), YL[0]), xytext=(5.75, -23), fontsize=7, arrowprops=dict(arrowstyle='->', lw=.6))
    ax.axhline(0, c='k', lw=.8); ax.set_title(f'{name} arm'); ax.set_xlabel('memory budget (GiB)'); ax.tick_params(axis='x', rotation=45)
axs[0].set_ylim(YL[0] - 1, YL[1] + 1); axs[0].set_ylabel('bytes − cap (MiB); >0 = over cap')
axs[0].legend(fontsize=6.5, loc='upper left')
fig.suptitle('Memory vs cap under four accountings, both arms (targets 5.155/5.762 shaded; 0.5% of budget ≈ 23–33 MiB)', fontsize=10)
fig.tight_layout(); fig.savefig('results/figures/memory_slack.png', dpi=100)

# E-0040: metrics.json, per_unit.jsonl, figures and list-identity counts from results/summary.json and selections_*.jsonl
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..', 'results')
S = json.load(open(os.path.join(R, 'summary.json')))
PRIMARY = ['5.155', '5.762']
POL = ['cap_gain', 'cap_gain_rank', 'score_rank', 'cap_proximity', 'first_k', 'hv_mag', 'bytes_under_cap', 'oracle']
names = list(S['archives'])

# ---- identical-list diagnostics
ident = {}
for n in names:
    L = {}
    for line in open(os.path.join(R, f'selections_{n}.jsonl')):
        r = json.loads(line)
        if r['policy'] in ('cap_gain', 'cap_gain_rank', 'hv_mag'):
            L[(r['round'], r['policy'])] = r['row_ids']
    rounds = sorted({k[0] for k in L})
    ident[n] = dict(rounds=len(rounds),
                    cap_gain_eq_rank_ordered=sum(L[(r, 'cap_gain')] == L[(r, 'cap_gain_rank')] for r in rounds),
                    cap_gain_eq_rank_as_set=sum(set(L[(r, 'cap_gain')]) == set(L[(r, 'cap_gain_rank')]) for r in rounds),
                    cap_gain_eq_hv_as_set=sum(set(L[(r, 'cap_gain')]) == set(L[(r, 'hv_mag')]) for r in rounds))
json.dump(ident, open(os.path.join(R, 'list_identity.json'), 'w'), indent=1)

# ---- metrics.json / per_unit.jsonl
M, U = {}, []
dec = S.get('decision')
# The prereg omits the indicators unless all four cells are informative and checks pass. The engine requires a value, so a
# withheld indicator is written as 0 (= condition not established) together with decision_withheld = 1; a trajectory with an
# uninformative primary cell contributes 0 to both indicators.
WM = {'both_targets_both_traces_save_one_batch': 'save_one_batch', 'no_target_cell_has_evaluation_lead': 'no_lead'}
for m, key in WM.items():
    M[m] = {'cap_gain': [dec[m] if dec is not None else 0]}
    for n in names:
        u = S['trajectory_units'][n]
        v = u[key] if (dec is not None or u['informative']) else 0
        U.append({'metric': m, 'group': 'cap_gain', 'unit': n, 'value': v, 'withheld': dec is None,
                  'trajectory_informative': u['informative']})
# secondary (always): first-hit evaluation count per primary cell (censored -> null) and lead vs fastest rival
for n in names:
    for c in PRIMARY:
        pc = S['archives'][n]['per_cap'][c]
        for p in POL:
            M.setdefault(f'evals_to_target_{n}_{c}', {})[p] = [pc['T'][p]]
            U.append({'metric': 'evals_to_target', 'group': p, 'unit': f'{n}@{c}', 'value': pc['T'][p], 'censored': pc['T'][p] is None})
        M.setdefault('lead_vs_fastest_rival', {})[f'{n}@{c}'] = [pc['lead_vs_fastest']]
        M.setdefault('cell_informative', {})[f'{n}@{c}'] = [int(pc['informative'])]
M['decision_withheld'] = {'cap_gain': [int(dec is None)]}
json.dump(M, open(os.path.join(R, 'metrics.json'), 'w'), indent=1)
with open(os.path.join(R, 'per_unit.jsonl'), 'w') as f:
    for u in U: f.write(json.dumps(u) + '\n')

# ---- figures
os.makedirs(os.path.join(R, 'figures'), exist_ok=True)
fig, axs = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
for ax, (n, c) in zip(axs, [(n, c) for n in names for c in PRIMARY]):
    pc = S['archives'][n]['per_cap'][c]; H = pc['H']
    for j, p in enumerate(POL):
        T = pc['T'][p]
        if T is None:
            ax.plot(H, j, marker='>', color='grey', ms=8, ls='none')
        else:
            ax.plot(T, j, marker='o', color='C3' if p == 'cap_gain' else 'C0', ms=8, ls='none')
    ax.axvline(H, color='grey', lw=0.8, ls=':')
    tag = '' if pc['informative'] else ' (uninformative: target in seed)'
    ax.set_title(f'{n} @ {c} GiB{tag}', fontsize=8)
    ax.set_xlabel('post-seed complete evaluations to target')
    ax.set_xlim(0, H * 1.08)
axs[0].set_yticks(range(len(POL))); axs[0].set_yticklabels(POL, fontsize=8)
fig.suptitle('Evaluations until a shortlist first contains the archived best feasible score (grey > = never, right-censored at H)', fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(R, 'figures', 'timing_primary.png'), dpi=90); plt.close(fig)

fig, axs = plt.subplots(1, len(names), figsize=(12, 3.8))
for ax, n in zip(axs, names):
    caps = S['caps_gib']; pcs = S['archives'][n]['per_cap']
    Z = np.array([[(pcs[c]['pooled_gain_recovery_pct'] or {}).get(p, np.nan) for c in caps] for p in POL])
    im = ax.imshow(Z, vmin=0, vmax=100, cmap='viridis', aspect='auto')
    ax.set_xticks(range(len(caps))); ax.set_xticklabels(caps, rotation=60, fontsize=7); ax.set_xlabel('memory cap (GiB)')
    ax.set_yticks(range(len(POL))); ax.set_yticklabels(POL, fontsize=7); ax.set_title(n, fontsize=9)
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            if np.isfinite(Z[i, j]): ax.text(j, i, f'{Z[i, j]:.0f}', ha='center', va='center', fontsize=6, color='w')
fig.colorbar(im, ax=axs, label='pooled within-round gain recovery (% of full batch)')
fig.savefig(os.path.join(R, 'figures', 'gain_recovery_by_cap.png'), dpi=90); plt.close(fig)

open(os.path.join(R, 'figures.yaml'), 'w').write('''- file: figures/timing_primary.png
  title: Evaluations to the archived target score at the two primary caps
  caption: One deterministic replay per trajectory (Llama-3.1-8B 199 rounds, Qwen3-8B 200 rounds); k = min(25, round size) slots per round for every policy; H = total replay cost.
  how_to_read: A dot further left reached the target with fewer complete evaluations; a grey arrow at H means the policy never shortlisted the target row. cap_gain is red.
  claim: C-0139
- file: figures/gain_recovery_by_cap.png
  title: Pooled within-round gain recovery per policy and memory cap
  caption: Sum over rounds of the shortlist's improvement of the entering feasible incumbent, as % of the full batch's improvement; blank = no improvement available at that cap.
  how_to_read: 100 means the shortlist always contained the batch's best feasible row; compare rows within a column.
  claim: C-0139
''')
print(json.dumps(ident))

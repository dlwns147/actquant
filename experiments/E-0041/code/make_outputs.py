# Builds results/metrics.json, per_unit.jsonl, secondary_counts.json, figure and figures.yaml from raw E-0041 outputs.
import json, os
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = os.path.join(os.path.dirname(__file__), '..', 'results')
S = json.load(open(f'{R}/summary.json'))
rows = [json.loads(l) for l in open(f'{R}/round_cap_rows.jsonl')]
diag = [json.loads(l) for l in open(f'{R}/distance_diag_rows.jsonl')]
guard = S['decision_guard_pass']
M = {}
for m in ('robust_extra_record_on_both_traces', 'neither_trace_has_positive_record_advantage'):
    M[m] = {'cross_cap_repair': [S[m]] * len(S['archives']) if guard else [0] * len(S['archives'])}   # guard failed -> 0 = 'condition not established' (see per_unit note)
json.dump(M, open(f'{R}/metrics.json', 'w'), indent=1)
with open(f'{R}/per_unit.jsonl', 'w') as f:
    if guard:
        for a, s in S['archives'].items():
            f.write(json.dumps({'metric': 'robust_extra_record_on_both_traces', 'group': 'cross_cap_repair', 'unit': a,
                                'value': int(s['deletion']['min'] >= 1)}) + '\n')
            f.write(json.dumps({'metric': 'neither_trace_has_positive_record_advantage', 'group': 'cross_cap_repair', 'unit': a,
                                'value': int(s['deletion']['max'] <= 0)}) + '\n')
    else:   # prereg: decision values withheld; one line per trajectory records why
        for a, s in S['archives'].items():
            for m in ('robust_extra_record_on_both_traces', 'neither_trace_has_positive_record_advantage'):
                f.write(json.dumps({'metric': m, 'group': 'cross_cap_repair', 'unit': a, 'value': 0,
                                    'note': 'guard failed: no discordant record pair at a target cap (matched pairs = %d); 0 = condition not established, not a measured negative' % s['matched_pairs']}) + '\n')
sec = {}
for a in S['archives']:
    for t in S['target_caps_gib']:
        rc = [r for r in rows if r['archive'] == a and r['target_cap_gib'] == t]
        sec[f'{a}@{t}'] = {'round_opportunities': len(rc),
                           'rounds_larger_parent_above_tight_cap': sum(r['larger_parent_exceeds_tight_cap'] for r in rc),
                           'children_one_edit_from_tight_parent_feasible': sum(r['one_edit_from_tight_feasible'] for r in rc),
                           'children_one_edit_from_larger_parent_feasible': sum(r['one_edit_from_larger_feasible'] for r in rc),
                           'children_one_edit_from_larger_parent_over_tight_cap': sum(r['one_edit_from_larger_overcap'] for r in rc),
                           'excluded_dual_eligible': sum(r['excluded_dual_eligible'] for r in rc),
                           'excluded_prior_evaluated': sum(r['excluded_prior_evaluated'] for r in rc),
                           'excluded_inround_repeat': sum(r['excluded_inround_repeat'] for r in rc),
                           'exact_byte_matches': sum(r['exact_byte_matches'] for r in rc),
                           'matched_pairs': sum('record_diff' in r for r in rc),
                           'distinct_tight_parents': len({r['tight_parent_row'] for r in rc}),
                           'distinct_larger_parents': len({r['larger_parent_row'] for r in rc})}
json.dump(sec, open(f'{R}/secondary_counts.json', 'w'), indent=1)
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, a, title in zip(axs, ['llama-eps', 'qwen-genome'], ['Llama-3.1-8B (eps_moo4_keep, 199 rounds)', 'Qwen3-8B (elites_genome, 200 rounds)']):
    for t, c in zip(S['target_caps_gib'], ['tab:blue', 'tab:red']):
        d = sorted([x for x in diag if x['archive'] == a and x['target_cap_gib'] == t], key=lambda x: x['round'])
        k = [x['round'] for x in d]
        ax.plot(k, [x['min_dist_tight_parent'] for x in d], color=c, lw=1, label=f'{t} GiB: to tight-cap incumbent')
        ax.plot(k, [x['min_dist_larger_parent'] for x in d], color=c, lw=1, ls='--', label=f'{t} GiB: to next-larger-cap incumbent')
    d = sorted([x for x in diag if x['archive'] == a and x['target_cap_gib'] == S['target_caps_gib'][0]], key=lambda x: x['round'])
    ax.plot([x['round'] for x in d], [x['median_dist_any_prior'] for x in d], color='gray', lw=1, ls=':', label='median child: to nearest prior row')
    ax.axhline(1, color='k', lw=0.8); ax.set_yscale('log'); ax.set_title(title, fontsize=9)
    ax.set_xlabel('search round'); ax.grid(alpha=.3)
axs[0].set_ylabel('edit distance (coordinates changed)')
axs[1].legend(fontsize=6.5, loc='upper right')
fig.tight_layout(); os.makedirs(f'{R}/figures', exist_ok=True)
fig.savefig(f'{R}/figures/edit_distance_to_parents.png', dpi=110)
open(f'{R}/figures.yaml', 'w').write('''- file: figures/edit_distance_to_parents.png
  title: How far each round's proposals are from the two incumbents the test would use as parents
  caption: Per round, the minimum number of changed coordinates (out of 352 for Llama, 396 for Qwen3) between any proposal of that round and the best earlier allocation within the tight cap (solid) or within the next larger cap (dashed), for the 5.155 and 5.762 GiB caps; dotted grey = median proposal's distance to its nearest earlier allocation (any cap). One seed-0 trajectory per model.
  how_to_read: The experiment needs proposals at distance exactly 1 (black line) from both incumbents in the same round. Solid and dashed lines stay well above 1 in every round except a few Qwen3 rounds whose distance-1 child exceeded the tight cap, so no matched pair exists.
  claim: C-0140
''')
print(json.dumps(sec, indent=1))

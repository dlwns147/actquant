"""Build metrics.json, per_unit.jsonl and figures from results/summary.json (E-0034)."""
import json, os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
d = json.load(open(os.path.join(R, 'summary.json')))
ind, ov, la = d['indicators'], d['overall'], d['late']
assert d['sanity_passed'] and not ov['undefined'] and not la['undefined']
full_ov = ov['deletions'][0]['advantage_pp']; full_la = la['deletions'][0]['advantage_pp']
g = 'allocation_cover'
metrics = {k: {g: [v]} for k, v in ind.items()}
metrics.update({
    'overall_adv_min_pp': {g: [ov['adv_min_pp']]}, 'overall_adv_max_pp': {g: [ov['adv_max_pp']]},
    'late_adv_min_pp': {g: [la['adv_min_pp']]}, 'late_adv_max_pp': {g: [la['adv_max_pp']]},
    'overall_adv_full_pp': {g: [full_ov]}, 'late_adv_full_pp': {g: [full_la]},
})
for sl, s in (('overall', ov), ('late', la)):
    for p, v in s['pooled_pct_full_slice'].items():
        metrics.setdefault(f'{sl}_pooled_recovery_pct', {})[p] = [v]
json.dump(metrics, open(os.path.join(R, 'metrics.json'), 'w'), indent=1)
with open(os.path.join(R, 'per_unit.jsonl'), 'w') as f:
    for k, v in ind.items():
        f.write(json.dumps({'metric': k, 'group': g, 'unit': 'trace-Qwen3-8B_eps_moo4', 'value': v}) + '\n')
    for sl, s in (('overall', ov), ('late', la)):
        for e in s['deletions']:
            u = 'none' if e['deleted_round'] is None else f"round-{e['deleted_round']}"
            f.write(json.dumps({'metric': f'{sl}_advantage_pp', 'group': g, 'vs': e['strongest_rival'],
                                'unit': f'deletion-{u}', 'value': e['advantage_pp']}) + '\n')
            for p, v in e['pooled_pct'].items():
                f.write(json.dumps({'metric': f'{sl}_pooled_recovery_pct', 'group': p,
                                    'unit': f'deletion-{u}', 'value': v}) + '\n')
os.makedirs(os.path.join(R, 'figures'), exist_ok=True)
pols = ['allocation_cover', 'gib_cover', 'first25', 'uniform', 'score_rank']
fig, ax = plt.subplots(figsize=(7, 3.6))
w = 0.38
for j, (sl, s) in enumerate((('overall (rounds 1-200)', ov), ('late (rounds 100-200)', la))):
    ax.bar([i + (j - .5) * w for i in range(5)], [s['pooled_pct_full_slice'][p] for p in pols], w, label=sl)
ax.set_xticks(range(5)); ax.set_xticklabels(pols, fontsize=8)
ax.set_ylabel('pooled recovered gain (% of full-batch gain)'); ax.legend(fontsize=8); ax.set_ylim(0, 100)
fig.tight_layout(); fig.savefig(os.path.join(R, 'figures', 'pooled_recovery.png'), dpi=110)
fig, ax = plt.subplots(figsize=(7, 3.6))
for sl, s in (('overall', ov), ('late', la)):
    xs = list(range(len(s['deletions'])))
    ax.plot(xs, [e['advantage_pp'] for e in s['deletions']], 'o-', ms=3, label=sl)
ax.axhline(10, color='g', ls='--', lw=1, label='+10 pp win margin')
ax.axhline(0, color='r', ls=':', lw=1, label='0 pp kill threshold')
ax.set_xlabel('deletion index (0 = no round deleted, then each productive round)')
ax.set_ylabel('coverage minus strongest rival (pp)'); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(R, 'figures', 'deletion_advantage.png'), dpi=110)
open(os.path.join(R, 'figures.yaml'), 'w').write('''- file: figures/pooled_recovery.png
  title: Pooled recovered gain by 25-of-50 selection policy
  caption: One logged Qwen3-8B search trace, pooled over ten memory caps; 100% = what scoring all 50 proposals recovers.
  how_to_read: Higher bars recover more of the full-batch gain; allocation_cover is the claimed policy, the others are equal-count rivals.
  claim: C-0126
- file: figures/deletion_advantage.png
  title: Coverage advantage over the strongest rival under single-round deletions
  caption: Point 0 is the full slice; each later point deletes one productive round from the pooled sums.
  how_to_read: Win needs every point at or above the green line in both slices; kill holds if every overall point is at or below the red line.
  claim: C-0126
''')
print('ok', ind, full_ov, full_la)

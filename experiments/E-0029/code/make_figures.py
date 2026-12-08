"""Figure for E-0029 from results/census_summary.json (raw census output)."""
import json, sys, os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..', 'results')
S = json.load(open(os.path.join(R, 'census_summary.json')))['summary']
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
# panel 1: json_kv failures by outcome per budget (draws)
sp = [s for s in S if s['kind'] == 'splice' and s['group'] == 'draws']
labs = [f"budget {s['budget']}" for s in sp]
cats = [('verified_splice', 'verified splice'), ('marker_found_no_foreign_suffix', 'marker, no foreign suffix'),
        ('ambiguous', 'ambiguous (excluded)')]
bottom = [0]*len(sp)
for k, lab in cats:
    v = [s.get(k, 0) for s in sp]
    ax[0].bar(labs, v, bottom=bottom, label=lab); bottom = [a+b for a, b in zip(bottom, v)]
rest = [s['eligible'] - s.get('marker_found', 0) for s in sp]
ax[0].bar(labs, rest, bottom=bottom, label='no target marker')
ax[0].set_ylabel('json_kv failures (count, random draws, 20 files/budget)')
ax[0].set_title('Lookup failures by provenance'); ax[0].legend(fontsize=8)
# panel 2: cap hits: eligible vs early-correct per task (draws, both budgets summed)
cp = [s for s in S if s['kind'] == 'cap' and s['group'] == 'draws']
tasks = sorted({s['task'] for s in cp})
el = [sum(s['eligible'] for s in cp if s['task'] == t) for t in tasks]
ec = [sum(s['verified_early_correct'] for s in cp if s['task'] == t) for t in tasks]
x = range(len(tasks))
ax[1].bar([i-0.2 for i in x], el, 0.4, label='eligible wrong cap hits')
ax[1].bar([i+0.2 for i in x], ec, 0.4, label='correct at an earlier boundary')
for i, v in enumerate(ec): ax[1].text(i+0.2, v+10, str(v), ha='center')
ax[1].set_xticks(list(x)); ax[1].set_xticklabels(tasks, rotation=20, fontsize=8)
ax[1].set_ylabel('count (random draws, both budgets)'); ax[1].set_title('Wrong cap hits re-scored at 3 boundaries')
ax[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(R, 'figures', 'census.png'), dpi=90)

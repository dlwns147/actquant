"""E-0121 p1 (4): markdown tables from ana121.json (numbers only).  python tab121.py ana121.json > p1_tables.md"""
import json, sys
A = json.load(open(sys.argv[1])); BINS = ('2-4K', '4-8K', '8-12K', '12-16K')
pc = lambda x: '' if x is None else f'{100 * x:.1f}'
print(f"items {A['n_items']}, seeds {A['seeds']}, rows {A['rows']}\n")
print('| M (MB) | arm (KV-state) | all | 2-4K | 4-8K | 8-12K | 12-16K | mean n_gen | cap hit | rows evicted | ledger max (B) | over M | infeasible | preempted | missing |')
print('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
for M in A['caps']:
    for a in A['arms']:
        c = A['cells'].get(f'{a}@{M}')
        if not c: continue
        b = c['acc_by_bin'] or {}
        print(f"| {M / 1e6:g} | {a} | {pc(c['acc'])} | " + ' | '.join(pc(b.get(x)) for x in BINS) +
              f" | {c['mean_n_gen']:,.0f} | {c['hit_cap']}/{c['rows']} | {c['evicted_rows']}/{c['rows']} | {c['max_ledger_peak']:,} | {c['over_M']} | {c['infeasible']} | {c['preempted_rows']} | {c['missing']} |")
print('\n| M (MB) | contrast A vs B | mean d (pt) | SD items | SE | 2-4K | 4-8K | 8-12K | 12-16K | A only | B only |')
print('|---|---|---|---|---|---|---|---|---|---|---|')
for k, c in A['contrasts'].items():
    nm, M = k.split('@')
    print(f"| {int(M) / 1e6:g} | {nm} | {100 * c['mean']:+.1f} | {100 * c['sd_items']:.1f} | {100 * c['se']:.1f} | " +
          ' | '.join(f"{100 * c['by_bin'][b]:+.1f} ({100 * c['se_by_bin'][b]:.1f})" for b in BINS) + f" | {c['arm_only']} | {c['PK_only']} |")
print('\n| M (MB) | bin | best | acc | runner-up | margin (pt) | SE |')
print('|---|---|---|---|---|---|---|')
for k, c in A['best'].items():
    M, b = k.split('|'); print(f"| {int(M) / 1e6:g} | {b} | {c['best']} | {pc(c['acc'])} | {c['runner_up']} | {100 * c['margin']:.1f} | {100 * c['se']:.1f} |")
print('\n| arm | tok/s min | max | mean | jobs |\n|---|---|---|---|---|')
for a, t in A['tok_s_by_arm'].items(): print(f"| {a} | {t['min']:,} | {t['max']:,} | {t['mean']:,} | {t['jobs']} |")

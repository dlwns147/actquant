"""E-0118 p5 = COPY of tab118p3 (more arms). E-0118 p3 = COPY of tab118p2 (arms ALL32 / ALL16, contrasts A - B with B not only PK; optional cap filter argv[2]).
E-0118 p2: markdown tables from ana118p2.json (numbers only, no reading).  python tab118p2.py ana118p2.json > p2_tables.md"""
import json, sys
A = json.load(open(sys.argv[1])); BINS = ('2-4K', '4-8K', '8-12K', '12-16K'); NAME = dict(PK='PK', SPK='SPK (S-9)', S20='SPK-S20', S30='SPK-S30', ALL32='SPK-ALL32', ALL32f='SPK-ALL32 (row-0 fix)', ALL16='SPK-ALL16', S15='SPK-S15', S25='SPK-S25', S40='SPK-S40', S50='SPK-S50')
KEEP = [int(float(x) * 1e6) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 else None
pc = lambda x: '' if x is None else f'{100 * x:.1f}'
print(f"items {A['n_items']}, seeds {A['seeds']}, rows {A['rows']}\n")
print('| M (MB) | arm | all | 2-4K | 4-8K | 8-12K | 12-16K | mean n_gen | cap hit | rows evicted | ledger max (B) | over M | infeasible | preempted | missing |')
print('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
for M in [m for m in A['caps'] if KEEP is None or m in KEEP]:
    for a in A['arms']:
        c = A['cells'].get(f'{a}@{M}')
        if not c: continue
        b = c['acc_by_bin'] or {}
        print(f"| {M / 1e6:g} | {NAME[a]} | {pc(c['acc'])} | " + ' | '.join(pc(b.get(x)) for x in BINS) +
              f" | {c['mean_n_gen']:,.0f} | {c['hit_cap']}/{c['rows']} | {c['evicted_rows']}/{c['rows']} | {c['max_ledger_peak']:,} | {c['over_M']} | {c['infeasible']} | {c['preempted_rows']} | {c['missing']} |")
print('\n| M (MB) | contrast A - B | mean d (pt) | SD items | SE | 2-4K | 4-8K | 8-12K | 12-16K | A only | B only |')
print('|---|---|---|---|---|---|---|---|---|---|---|')
for k, c in A['contrasts'].items():
    nm, M = k.split('@'); a, bb = nm.split('-')
    if KEEP is not None and int(M) not in KEEP: continue
    print(f"| {int(M) / 1e6:g} | {NAME[a]} - {NAME[bb]} | {pc(c['mean'])} | {pc(c['sd_items'])} | {pc(c['se'])} | " +
          ' | '.join(f"{pc(c['by_bin'][x])} ({pc(c['se_by_bin'][x])})" for x in BINS) + f" | {c['arm_only']} | {c['PK_only']} |")
print('\n| M (MB) | bin | best | acc | runner-up | margin (pt) | SE | all arms |')
print('|---|---|---|---|---|---|---|---|')
for k, c in A['best'].items():
    M, b = k.split('|')
    if KEEP is not None and int(M) not in KEEP: continue
    print(f"| {int(M) / 1e6:g} | {b} | {NAME[c['best']]} | {pc(c['acc'])} | {NAME[c['runner_up']]} | {pc(c['margin'])} | {pc(c['se'])} | " +
          ', '.join(f"{NAME[a]} {pc(v)}" for a, v in c['acc_all'].items()) + ' |')
print('\n| arm | tok/s min | max | mean | jobs |\n|---|---|---|---|---|')
for a, t in A['tok_s_by_arm'].items(): print(f"| {NAME.get(a, a)} | {t['min']:,} | {t['max']:,} | {t['mean']:,} | {t['jobs']} |")
print('\n| job | arm | sec | tok/s | preempt | over_rows |\n|---|---|---|---|---|---|')
for t in A['timing']: print(f"| {t['file']} | {t['arm']} | {t['sec']} | {t['tok_s']:,} | {t['preempt']} | {t['over_rows']} |")

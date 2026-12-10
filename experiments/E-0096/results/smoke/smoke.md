# E-0096 smoke (code hash 4468af8d3631b10288ae5e53063967901cb916bae578354ec517e3a263270cde)

Sanity (prereg): 4 items (first 4 of E-0090 items.json), cap 64, B=1 vs B=4 per arm; tokens and margins must be identical (tolerance 0, bitwise); scorer on the smoke rows. Engines: fp = hyb93b.Engine BF16; kv4/kv3/kv2p = engine93hq.EnginePKQ (graph off); sampler = E-0064 per-item seeded draw (seed 64000 + idx).


### fp: B=1 vs B=4, 4 items, cap 64
expected 4/4 identical (tokens and margins), tolerance 0; actual 4/4 (rows 4 / 4); nonfinite margins 0
scorer on smoke rows (cap 64): ftypes ['cap_open_think', 'cap_open_think', 'cap_open_think', 'cap_open_think'], hit_cap [True, True, True, True]
layout/peak: B=1 peak 10.13 GiB codec-layout 9.83 GiB; B=4 peak 10.13 GiB codec-layout 9.83 GiB
### kv2p: B=1 vs B=4, 4 items, cap 64
expected 4/4 identical (tokens and margins), tolerance 0; actual 4/4 (rows 4 / 4); nonfinite margins 0
scorer on smoke rows (cap 64): ftypes ['cap_open_think', 'cap_open_think', 'cap_open_think', 'cap_open_think'], hit_cap [True, True, True, True]
layout/peak: B=1 peak 5.23 GiB codec-layout 3.55 GiB; B=4 peak 5.23 GiB codec-layout 3.55 GiB
### kv4: B=1 vs B=4, 4 items, cap 64
expected 4/4 identical (tokens and margins), tolerance 0; actual 4/4 (rows 4 / 4); nonfinite margins 0
scorer on smoke rows (cap 64): ftypes ['cap_open_think', 'cap_open_think', 'cap_open_think', 'cap_open_think'], hit_cap [True, True, True, True]
layout/peak: B=1 peak 5.16 GiB codec-layout 4.91 GiB; B=4 peak 5.16 GiB codec-layout 4.91 GiB
### kv3: B=1 vs B=4, 4 items, cap 64
expected 4/4 identical (tokens and margins), tolerance 0; actual 4/4 (rows 4 / 4); nonfinite margins 0
scorer on smoke rows (cap 64): ftypes ['cap_open_think', 'cap_open_think', 'cap_open_think', 'cap_open_think'], hit_cap [True, True, True, True]
layout/peak: B=1 peak 5.10 GiB codec-layout 4.85 GiB; B=4 peak 5.10 GiB codec-layout 4.85 GiB

## score.py on results/smoke (per_unit.jsonl from finalize96.py on the B=1 rows, 4 items per arm, groups fp / w4kv4 / w4kv3 / w4kv2pace)
win and kill rows show a value (0.0, paired, n 4 / 4); problems: only 'prereg.lock missing or not the sha256 of prereg.md' (no prereg.lock exists in experiments/E-0096; PI's file, not touched); notes: all smoke accuracies are 0 (cap 64 opens no thinking close).

## Known-answer contrast (score.py on a constructed per_unit, 4 units: fp = 1,1,1,0; w4kv4 = 0,0,0,0)
expected: FP - W4KV4 = 0.75; win (below .05) not met; kill (above .15) met. actual: value 0.75, win not met, kill met.

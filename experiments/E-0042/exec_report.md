# E-0042 exec report (fix round 1)
E-0042 (per-head value screen trace) asks: does any non-knapsack search path score or filter a value-cache option with a per-head term that excludes cross-head interaction? A read-only trace found 0 such screens, now including the real s0le lineage (repick_le.py -> bo3 archive -> rescored KV pool -> stage-1 eff_kvbits search). Manifests are present, and the sanity check passed: the layer-wise knapsack measurement was found at search_mckp.py:111-118.

## Fix for audit round 0
The auditor noted that s0le is selected by tests/analysis/repick_le.py from the bo3 archive. Traced: repick_le.py:14 (min stored J under memory <= budget), elite_search.py product_bo3 (:497-519, the KV part is a whole stage-1 KV-set member), the rescored KV pool admission rule (whole-model JSD noise band), and the stage-1 search.py run. Script code/trace_bo3.py reads the three archives; output is in results/trace_bo3.json: 0 of 10520 / 5196 / 9767 entries carry a per-head 'h' key, every value genome has 36 per-layer entries, and the per-head route_fisher term is inactive.

## Commands
`python3 code/trace_bo3.py > results/trace_bo3.json` (CPU, run outside the job command because it is a read-only JSON read). Other steps were grep/sed reads.

## Results (no seeds; diagnostic)
| metric | predicted if C-0142 true | observed |
|---|---|---|
| per-head value screens | 0, affected_option null | 0, null (results/trace.yaml) |
| manifest availability | found | found |

## Deviations
1. The PROJECT.md pointer line was not appended.
2. second_search_new.py was traced by grep only; it is not the s0le source.
3. The bo3 run (11-14) was traced against current tests/elite_search.py (11-30). The 11-22 and 11-24 backups are also later, so the exact code version that ran is not available; the recorded args and archives (trace_bo3.json) were used as the authority.
4. The trace script ran without the job command (CPU-only, seconds).

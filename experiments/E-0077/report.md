status: done           # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0077
<!-- Created at the start of the executor call and updated at every milestone; the PI reads only this page. -->

## Milestones
- [ ] code written (files)
- [ ] sanity test (result)
- [ ] smoke through the production scorer (1-2 units; per_unit.jsonl written; score.py runs)
- [ ] full run launched (run ids in jobs.jsonl)
- [ ] done (results/per_unit.jsonl complete; `python scripts/score.py` output saved as verdict.json)

## Against published work
<!-- PI, at close, from the audit's `published` lines: published vs our value, difference and tolerance,
reproduction status; for settings that cannot be compared, the difference and the claim still open -->

## Gate decision (prereg rule, T_s = 8K)
- Ceiling a2-a3 at 8K = +0.274, paired bootstrap 95% [+0.161, +0.403] (>= 0.08, and >= 0.15 even at the CI lower bound).
- Eligible at 8K = 62 of 300 (rate 0.207); projected to 450 = 93 (< 120).
- Rule: ceiling < 0.08 OR projected eligible < 120 -> C-0159 REJECT. The second clause holds (93 < 120) -> **REJECT (graveyard)** by the gate as written. The 0.15 branch needs 'enough eligible', which fails.
- Projection = eligible rate x 450 (my reading of '450'; the prereg does not define it). T_s=4K and 6K would project to 190 and 130 (>= 120), but the gate names 8K.
- Facts: ceiling is +0.20 to +0.32 at every T_s; the eligible rate falls 0.42 -> 0.15 from 4K to 12K. a3 failures on the eligible set are almost all cap hits (54 of 56 at 8K; 2 wrong number); loops are counted as cap since looped items hit the cap.
- Eligible items are biased to hard items (a2 acc on them 0.37 vs 0.80 overall); a0/a4 context is in tables.

## Calls
- 2026-12-09 · exec_1: read E-0068 raw gsm think jsonl (n_tokens > T_s = unfinished at T_s; correct/hit_cap/loop as E-0068's finalizer), wrote code/ceiling.py, results/tables.md, results/metrics.json, this report. Changed only files in experiments/E-0077/.
<!-- one line per executor call: date · what it did · files changed -->

## Breakdown and outputs
(no per-unit scorer: feasibility, no win/kill rows; no new generation, 0 GPU-h; per-item outputs live in E-0068)

n items paired a2/a3: 300

## Jointly unfinished at T_s (n_tokens > T_s in a2 AND a3), acc at 16K
| T_s | eligible | acc a2 | acc a3 | ceiling a2-a3 [95% CI] | a3 failures (cap/loop counted first, else wrong number) | 
|---|---|---|---|---|---|
| T=4000 | 127 | 0.669 | 0.409 | +0.260 [+0.173,+0.354] | {'cap': 73, 'wrong number': 2} | rate 0.423; proj/450 190
| T=6000 | 87 | 0.540 | 0.218 | +0.322 [+0.218,+0.437] | {'cap': 66, 'wrong number': 2} | rate 0.290; proj/450 130
| T=8000 | 62 | 0.371 | 0.097 | +0.274 [+0.161,+0.403] | {'cap': 54, 'wrong number': 2} | rate 0.207; proj/450 93
| T=10000 | 55 | 0.309 | 0.036 | +0.273 [+0.145,+0.400] | {'cap': 52, 'wrong number': 1} | rate 0.183; proj/450 82
| T=12000 | 46 | 0.196 | 0.000 | +0.196 [+0.087,+0.326] | {'cap': 45, 'wrong number': 1} | rate 0.153; proj/450 69

## Each arm alone: unfinished at T_s in that arm, acc at 16K, rate
| arm | T_s | eligible | acc | eligible rate |
|---|---|---|---|---|
| a0 | 4000 | 156 | 0.673 | 0.520 |
| a0 | 6000 | 112 | 0.562 | 0.373 |
| a0 | 8000 | 83 | 0.446 | 0.277 |
| a0 | 10000 | 65 | 0.292 | 0.217 |
| a0 | 12000 | 57 | 0.193 | 0.190 |
| a1 | 4000 | 155 | 0.710 | 0.517 |
| a1 | 6000 | 106 | 0.604 | 0.353 |
| a1 | 8000 | 72 | 0.458 | 0.240 |
| a1 | 10000 | 56 | 0.321 | 0.187 |
| a1 | 12000 | 48 | 0.229 | 0.160 |
| a2 | 4000 | 162 | 0.654 | 0.540 |
| a2 | 6000 | 118 | 0.525 | 0.393 |
| a2 | 8000 | 88 | 0.375 | 0.293 |
| a2 | 10000 | 77 | 0.286 | 0.257 |
| a2 | 12000 | 67 | 0.179 | 0.223 |
| a3 | 4000 | 182 | 0.495 | 0.607 |
| a3 | 6000 | 139 | 0.345 | 0.463 |
| a3 | 8000 | 118 | 0.229 | 0.393 |
| a3 | 10000 | 103 | 0.136 | 0.343 |
| a3 | 12000 | 98 | 0.092 | 0.327 |
| a4 | 4000 | 160 | 0.650 | 0.533 |
| a4 | 6000 | 112 | 0.509 | 0.373 |
| a4 | 8000 | 88 | 0.386 | 0.293 |
| a4 | 10000 | 76 | 0.289 | 0.253 |
| a4 | 12000 | 67 | 0.209 | 0.223 |
| a5 | 4000 | 166 | 0.657 | 0.553 |
| a5 | 6000 | 122 | 0.533 | 0.407 |
| a5 | 8000 | 94 | 0.404 | 0.313 |
| a5 | 10000 | 78 | 0.282 | 0.260 |
| a5 | 12000 | 67 | 0.194 | 0.223 |
| a6 | 4000 | 244 | 0.270 | 0.813 |
| a6 | 6000 | 233 | 0.236 | 0.777 |
| a6 | 8000 | 222 | 0.198 | 0.740 |
| a6 | 10000 | 208 | 0.149 | 0.693 |
| a6 | 12000 | 195 | 0.097 | 0.650 |

## Overall per arm (all items)
| arm | n | acc | cap rate | loop rate | closed | tokens mean |
|---|---|---|---|---|---|---|
| a0 | 300 | 0.827 | 0.143 | 0.000 | 0.857 | 6133 |
| a1 | 300 | 0.847 | 0.110 | 0.000 | 0.893 | 5748 |
| a2 | 300 | 0.803 | 0.173 | 0.027 | 0.833 | 6577 |
| a3 | 300 | 0.690 | 0.293 | 0.033 | 0.717 | 7870 |
| a4 | 300 | 0.807 | 0.170 | 0.000 | 0.843 | 6554 |
| a5 | 300 | 0.803 | 0.173 | 0.027 | 0.830 | 6658 |
| a6 | 300 | 0.403 | 0.587 | 0.130 | 0.443 | 12050 |

## Same with a0/a4 as context pairs (ceiling a_x - a3 on jointly unfinished)
| pair | eligible | acc x | acc a3 | diff | a3 fail |
|---|---|---|---|---|---|
| a0-a3 T=6000 | 82 | 0.573 | 0.195 | +0.378 [+0.244,+0.500] | {'cap': 63, 'wrong number': 3} |
| a0-a3 T=8000 | 59 | 0.475 | 0.102 | +0.373 [+0.220,+0.508] | {'cap': 51, 'wrong number': 2} |
| a0-a3 T=10000 | 44 | 0.386 | 0.023 | +0.364 [+0.227,+0.523] | {'cap': 42, 'wrong number': 1} |
| a4-a3 T=6000 | 88 | 0.432 | 0.273 | +0.159 [+0.057,+0.261] | {'cap': 62, 'wrong number': 2} |
| a4-a3 T=8000 | 68 | 0.294 | 0.147 | +0.147 [+0.029,+0.265] | {'cap': 56, 'wrong number': 2} |
| a4-a3 T=10000 | 61 | 0.262 | 0.098 | +0.164 [+0.049,+0.279] | {'cap': 54, 'wrong number': 1} |
<!-- score.py per-level table (every Breakdown factor); failure types counted in the outputs; 2-3 quoted examples per
arm (a win, a loss) with their signals -->

## Deviations from the prereg
<!-- each: what, registered, ran, does it change what the win / kill rows compare -->

## Problems / what a fix round needs

## Cleanup
Nothing created beyond code/ceiling.py and results/{tables.md,metrics.json}, all kept (cited). No temp files, no processes.
<!-- deleted (paths, size); left on purpose (path, why) -->

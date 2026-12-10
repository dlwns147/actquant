status: done        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0078

Three full jobs started 2026-12-09 23:41 UTC on gs15 (host 163f1ef530de) and were generating at 23:43. No accuracy result yet.

| run id | GPU | pid | problems |
|---|---|---|---|
| E-0078-full-kv4 | 1 | 414094 | 120 (2 batches of 60) |
| E-0078-full-kv2 | 2 | 414174 | same |
| E-0078-full-prog | 6 | 414254 | same |

- **Time:** about 1 h per arm, about 3 GPU-h in all (estimated from E-0068: 24 min per 50-problem batch at the 16K cap). Cap is 6.
- **What happens at the end:** each job runs `code/finalize.sh` when it ends, so the last one should write `results/tables.md` (items 1-4 and the decision rule), `metrics.json`, `outputs.jsonl`, `per_unit.jsonl` and `results/finalize.done`. This report is not updated automatically.
- **If `finalize.done` is missing:** read `results/finalize.log` and each log's EXIT line. `bash code/launch.sh` restarts all three arms and skips finished batches, so run it only when none is still running.

## Milestones
- [x] code written: `code/` (run78, kv78, items78, analysis78, unit78, job / launch / finalize)
- [x] sanity test: passed, apart from 0.04% rounding ties (below)
- [x] smoke through the production runner and analysis: 2 problems x 3 arms
- [x] full run launched
- [ ] done

## Smoke and sanity (`results/smoke/smoke.md`, code hash 4c888ce778b0a02a)
- Before the shrink, the progressive arm and static KV4 have identical tokens, margins and K/V.
- After the shrink, the cache equals a fresh KV2 quantization of the FP values in 99.96% of entries. The other 5,000 of 12,582,912 sit on a KV2 rounding threshold (median distance 5e-7 of a KV4 step), where float rounding picks the neighbouring level.
- Packed KV bytes equal the formula in all 7 measurements.
- `score.py`: lock ok, verdict "none", because a feasibility prereg has no predictions block.

## Items
120 of 2,276 eligible MATH test problems (level 4-5, boxed answer). All 500 MATH-500 problems were matched by text and excluded. Ids: `results/items.json`.

## Against published work

## Calls
- 2026-12-09 · exec_1: wrote `code/`, ran the sanity test and smoke, launched the three jobs. Changed files only in experiments/E-0078/.

## Breakdown and outputs
Pending: `results/tables.md` will have accuracy, cap rate, tokens and failure types by arm x level x subject, plus survivors at 8,192 and 6,000 (post hoc). Still to add here: 2-3 quoted examples per arm (texts and signals in `results/outputs.jsonl`).

## Deviations from the prereg and choices it leaves open
- No registered setting was changed.
- "Unfinished at T_s" means n_tokens > 8,192 in both KV4 and KV2.
- Item 4: the 2x2 carrier contrast is not run, so its half-width uses a proxy, the paired sd of progressive - KV2 on joint survivors. The two arms' survivor text also differs after T_s.
- At T_s = 6K the progressive arm still shrinks at 8,192, so its 6K gain is not the gain of a 6K schedule.
- Launched without a pre-launch check, as the brief says to run.

## Problems / what a fix round needs
None so far.

## Cleanup
Nothing deleted. Kept: `results/smoke/` (cited above), all logs.

## Result (PI, 2026-12-10 00:50 UTC; results/tables.md)
Decision rule outcome: "survivor-efficacy question only" (ceiling +.133, 311 of 450 eligible; carrier contrast half-width
.045 > .027, so the carrier test is not affordable). Feasibility after a post-result override (Q-017): exploratory.
- All 120 problems: KV4 .458, progressive .433, KV2 .325; progressive - KV2 +.108 [.033, .183] (17 / 4). Per-sequence KV
  peak at the 16K cap: progressive = KV2 = 97.8 MiB, KV4 162.0. The shrink reads the STORED KV4 values.
- Joint survivors at 8K (post-treatment selected): progressive - KV2 +.096 [.012, .181] (11 / 3).
- Split: Level 5 +.149 [.045, .254]; Level 4 +.057 [-.038, .151]; intermediate algebra all arms 0 of 21.
- 54-67% of runs hit the 16K cap in every arm, so accuracy is largely completion within the cap. One seed.

status: blocked        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report {id}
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

## Calls
<!-- one line per executor call: date · what it did · files changed -->

## Breakdown and outputs
<!-- score.py per-level table (every Breakdown factor); failure types counted in the outputs; 2-3 quoted examples per
arm (a win, a loss) with their signals -->

## Deviations from the prereg
<!-- each: what, registered, ran, does it change what the win / kill rows compare -->

## Problems / what a fix round needs

## Cleanup
<!-- deleted (paths, size); left on purpose (path, why) -->


## exec_2 (2026-12-11)
**Blocked before any job: the item premise is false.** Checked in this call (HuggingFaceH4/MATH-500 cache, E-0090 items.json, E-0090 code/prep90.py):
- MATH-500 level 3-5 = 367 items (L3 105, L4 128, L5 134), matching the prereg's n.
- The 200 E-0090 items are **not** a subset of it: prep90.py excludes every MATH-500 problem text (`m5`) when sampling, and the whitespace-normalised text overlap is 0 / 200.
- So "MATH-500 L3-5 minus E-0090 items" = all 367 items, not 167. E-0096's 200 fp / uniform rows are on other items and cannot be reused for the prereg's 367 units.
- Consequence: arms fp and kv3 over the 367 would cost ~2.2x the budgeted generation (prereg estimate ~9 GPU-h per 367-item arm; the "167 new items" line is wrong), and the 200 E-0090 items would add nothing unless the prereg also keeps them (n = 567).
- Not done: extra167.json, run96 copy, smoke, launch. No GPU used, no jobs.jsonl lines added.

What the PI must decide (smallest fixes): (a) the units are the 367 MATH-500 L3-5 items, and fp, kv3 (and any other reused uniform arm) are generated on all 367; or (b) the units stay the 200 E-0090 items (n = 200, review_1's power concern returns); or (c) both sets, n = 567. After the choice the code change is small: run96.py with `--items <json>` (same prompt SUF, seed 64000 + idx; MATH-500 has no test-set idx, so the idx must be the index in hendrycks_math test rows found by problem text, to keep the per-item seed rule).

Calls: 2026-12-11 · exec_2: verified item sets, no code or jobs · changed only this report.
Cleanup: nothing created.

## exec_2b (2026-12-11)
**New items listed, smoke passed, two runs launched (not waited for).**
- Item list `results/items/new200.json` (+ `new200_info.json`), built by `code/prep97.py` = continuation of E-0090 prep90's sampler: same pool (MATH test, level 3-5, boxed gold), same exclusions (MATH-500 texts, E-0078/85/87/89 idx + texts), plus E-0090's 200 and the 48 E-0094 calibration-candidate texts (calibration is MATH-train anyway); `random.Random(90091).sample(eligible=2642, 200)` (prep90: 90090, plain sample, no stratification, so the level mix is the pool's). Fields, `id = math|idx`, prompt SUF and per-item seed (64000 + idx, in the runner) as E-0090; assertion that E-0090's prompts are reproduced by the same rule.
- Counts (new200 / E-0090's 200): L3 81 / 67, L4 53 / 54, L5 66 / 79. Subjects: algebra 40 / 47, count&prob 15 / 21, geometry 12 / 20, interm. algebra 44 / 38, number theory 26 / 22, prealgebra 35 / 35, precalculus 28 / 17.
- Runner `code/run97.py` = run96.py copy; the only diff is `--items <json>` (default E-0090 items.json).
- Smoke `E-0097-smk2` (GPU 0, exit 0): arms fp and kv3, 2 new items (math|9, math|23), cap 64, B 2, out `/SSD/actquant_rloop/E-0097/smoke/`: 2 rows per arm, ids / idx as the list, 64 tokens each (hit cap, as set), W4 check 0 differing linears (kv3). Not a registered-metric smoke; this call only generates traces.
- Runs (detached, resume-safe by item id, out `/SSD/actquant_rloop/E-0097/raw/{fp,kv3}.jsonl`, cap 32768, batch from measured memory): `E-0097-new200-fp` GPU 0 pid 725431; `E-0097-new200-kv3` GPU 7 pid 725455; launch / submitted / end lines in jobs.jsonl. Code hash (code/, no __pycache__) 15ba8797f3d6f144 at launch.
- If a run dies, rerun the same command (rows already written are kept).
Calls: 2026-12-11 · exec_2b: built new200, run97.py, smoke, launched 2 runs · changed: code/prep97.py, code/run97.py, results/items/new200*.json, results/logs/*, jobs.jsonl, report.md.
Cleanup: removed duplicate code/job97.sh (mine). Left on purpose: /SSD/actquant_rloop/E-0097/smoke (2 rows x 2 arms, cited above), raw/ (running jobs).

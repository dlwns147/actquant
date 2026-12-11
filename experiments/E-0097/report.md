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

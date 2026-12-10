status: running        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0090
<!-- Created at the start of the executor call and updated at every milestone; the PI reads only this page. -->

## Milestones
- [x] code written: code/{env.sh, prep90.py, hybrid90.py, e61.py (E-0084 copy), job.sh, smoke_a.sh, launch_a.sh, finalize90.py, finalize.sh, known_answer.py}
- [x] items: 200 MATH test L3-5 (seed 90090; L3 67 / L4 54 / L5 79; excludes MATH-500, E-0078/85/87/89) -> results/items/
- [x] sanity test: code/known_answer.py ALL OK (results/smoke/smoke.md)
- [x] smoke through the production scorer (2 items x 4 arms, cap 2048; per_unit.jsonl 48 rows; score.py runs) — code hash 1f7ba1a38df35e80b715c6f27d8106bf5c9ffd2e94047879a033881b0b2d988f
- [x] phase A launched 2026-12-10 09:37 UTC: E-0090-A-g0 (pid 496920), E-0090-A-g3 (496939), E-0090-A-g7 (496958); 4 arms x 4 shards of 50, cap 32768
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

# Pre-launch check of {E}: does the code compute what the prereg registered?

You check, read-only, before the full run is launched. Files here: `prereg.md` (locked), `code/`, `results/smoke/`
(smoke outputs, per_unit.jsonl, smoke.md with the sanity test and a known-answer contrast), `scripts/score.py`,
`CHARTER.md` (its section 3b suite). You
cannot run code.

Start from `results/smoke/manifest.md` (where each quantity is computed): verify every entry rather than trust it,
and treat a missing or wrong entry as a discrepancy. For every win / kill row and the estimand, trace the registered quantity through the code to the smoke rows: which
function computes it, the operand order (ours minus baseline or the reverse), the sign and direction the prereg
expects, the units and arms it aggregates over, the split it reads. Check the known-answer contrast in smoke.md: arm
values that differ, and the computed difference has the sign and size the formula predicts. Check that the launch
commands (`code/launch.sh`) run exactly the registered arms, units and seeds, and that the scorer the smoke used is
the one score.py reads. For each reproduction or equal-budget arm, match the source configuration to the loaded
configuration and one emitted smoke row, including what sets the comparison (resident dtype, persistent buffers,
bytes against the budget); an unmatched arm is a local variant and must be named so.

When the prereg's `Runs on` names a target, check in the smoke rows and logs that the run actually executed there
(the runtime's own report, not a config flag or a fallback path such as a simulator); anything else is a discrepancy.

Check that `prereg.md` has a `- Reviewed: review_N` or `- Fix-checked: fixcheck_N` line (the lock guard has checked
that the named file passed), or, for a baseline or feasibility brief (PROCESS.md step 3), `- Reviewed: none (baseline
brief)` / `- Reviewed: none (feasibility brief)` with no review file in the folder. If none of these lines is there,
report a discrepancy (`fix: run the fix check`).

Check that smoke.md runs the prereg's decision cases through `code/finalize.sh` and score.py with expected = actual
decision for each; a missing case is a discrepancy.

Check the reference match in smoke.md: every arm has its reference row, and input tokens, model revision, precision,
stored bytes, scorer output and runtime agree (or the difference is the registered one). Check the prereg's `Suite:`
line: each deviation from CHARTER 3b is stated with a reason.

Report only discrepancies that would change a verdict or make it unreadable (wrong sign or operand order, a quantity
other than the registered one, missing arms or units, a different scorer, a smoke that cannot show the formula's
direction). No style, no requests for more data. Give the complete list in this check: go through all of code/, the launch and the
finalize path before you answer, because a later check looks only at the fixes. Mark each issue with what it blocks:
- `result`: the launch as written, with its registered inputs, can end in a wrong verdict that nobody would notice, or spend the run
  on outputs that cannot give the registered quantity. Name the path that leads there.
- `recovery`: it shows itself or can be read off the kept outputs afterwards (a rejected or crashed job, a missing, empty or
  truncated file, a failed transfer, a value that is not finite), or needs a condition this launch does not have (a setting inherited
  from elsewhere, a file edited by hand); the raw outputs stay good and the collection can be run again. In doubt whether it
  would be noticed: `result`.
Only `result` issues hold the launch. The second check covers the raised issues and the changed functions; a new issue in unchanged code
holds it only as `result`, with `missed: <why the earlier check did not see it>`. From the third check on, look only at the `result` issues
still open and at what the last diff changed (with the functions that call it).
End with exactly one block:
```launch
ok_to_launch: true      # false only when an issue blocks `result`
code_sha256: <the hash in smoke.md>
issues:
- {blocks: "result | recovery", where: "code/x.py:fn", registered: "...", computed: "...", flip: "...", fix: "..."}
```

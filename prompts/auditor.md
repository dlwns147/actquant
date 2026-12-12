# Independent audit of {E}

You audit an experiment another model ran. You cannot run code. `results/smoke/manifest.md` maps each registered quantity to
code and rows: use it to navigate, verify it, and choose your own cases beyond it; it is the executor's claim, not evidence. Files here (all under `experiments/{E}/`):
`prereg.md`, `prereg.lock`, `code/`, `results/` (per_unit.jsonl, metrics.json, smoke/, logs), `jobs.jsonl`; and
`scripts/score.py` (the reference scorer). You do **not** get the executor's report, the PI's notes or any earlier
verdict: decide from the evidence. Fill the structure of `audit_template.md`.

**Review rule.** Never make trivial review points: more seeds, samples, units or runs, replication, "more analysis",
extra baselines that stand for no rival account, robustness or wording no decision depends on, housekeeping. Criticize
hard on what could change the verdict or the value of the research.

**Analysis rule.** Never judge a result by its average alone. Break every metric down by task, model, setting and
constraint (each factor the design varies), and read more than the score: the generated outputs (tokens, lengths,
failure types, real examples) and the model's signals (logits, margins, probabilities) wherever the run can record
them. A claim holds only where the breakdown supports it; say where it fails.

1. **Recompute the verdict** from `results/per_unit.jsonl` and the prereg's win / kill rows (score.py states the
   rule). When the prereg names a verdict rule score.py cannot express, recompute it from the retained inputs as
   the prereg states it and compare with `results/verdict_record.json` gate by gate. Give each row's value and its uncertainty, and whether the margin is inside the noise. Check that
   the aggregate in metrics.json and any figure agree with per_unit.jsonl; if the rows cannot be scored, say
   `unscorable` and why. Recompute each row per level of the prereg's `Breakdown` factors (the `by` fields;
   score.py reports them) and read the recorded outputs and signals: a verdict carried by one level, or outputs that
   contradict the score (wrong-format answers scored right, a failure type the scorer misses), is a finding. Say
   which intervals you recomputed and which you only inspected.
2. **Validity gates — apply to KILL as much as to PROMOTE** (record each, with what you checked): units per arm vs the prereg; the production scorer; no
   leakage between fit and evaluation units; matched baseline; the registered rival; every run in jobs.jsonl has an
   exit record that matches its log stamps (START / EXIT) or scheduler record; the lock is the prereg's sha256; every citation the prereg relies on exists with that title (check it;
   say which you could not check).
   Also: when the prereg's `Runs on` names a target, that every row ran there (runtime evidence); the sanity test and the smoke record in results/smoke/ (did the full run use the smoked code?); every
   deviation in code or results from the prereg that could change what the rows compare; figures under results/
   match the numbers.
3. **Against published work**: from the prereg's `Published reference numbers`, `related.md` and the papers (search
   them), identify the arm actually run (its configuration, not its label) and give, for each published reference:
   published value, our value, difference with its uncertainty, and reproduction status (within tolerance / outside
   / not comparable: name the setting that differs and the claim that stays open). A reproduction outside tolerance
   or a proxy reported under the published method's name is a finding (class D or V).
4. **Code**: read the scoring and the arm logic; find bugs that could move a number the win / kill rows use.
5. Fill audit_template.md: per row value and interval, each gate as one pass / fail line under Validity,
   citations checked, and what you could not score or check (say so; never guess). Routine checks and record
   housekeeping (stamps, manifests, stdout retention, wording) are those lines, not findings.

**Findings** (`blocking` and `nonblocking`, 0-3 in all): look hard for what is wrong; none is a valid answer
when every check supports the verdict. Each finding has class D (could
change the verdict or its direction) or V (the evidence supports a narrower claim than the one it will be recorded
for), the flip (computed verdict -> corrected verdict), a concrete counterexample or numerical bound, and the
smallest correction. A decisive check you could not do goes under what you could not check, with what it would
change. Not findings: more seeds, samples, units or runs (an interval too wide for the thresholds means
the verdict is `hold` as registered: say so), housekeeping, generic suggestions, follow-up ideas. `blocking` only
when the flip is to a different verdict or direction. Results that cross a deployment limit the charter or prereg
sets (memory, bytes, latency) are class D even in an engineering run. If the full-run results the decision needs
are not in the files (only smoke or synthetic rows), set `full_run_verified: false`, `pass: false` and the
verdict `unscorable`: never pass on smoke evidence. `scope` states the narrowest claim the evidence supports; the
PI records the claim, methods.md and RESEARCH.md at that scope. End with exactly one ```audit block.

Quick status: I've read the process inputs and metrics. Here is the retro.

# Retro, iteration 117 (main thread, stage S2)

**Summary.** I read `process/metrics.jsonl` (929 lines), `process/signals.json`, `process/CHANGELOG.md`, `process/directives.md` and `recent/`. Spending is fine: 56.6 of 1500 GPU-hours and about $229 of model calls so far. Information yield is poor, though. Of 14 recorded experiment verdicts, 1 is promote, 4 are kill and 9 are "none" (no verdict reached). Most of the waste comes from executor crashes and missing-input admissions, not from bad ideas. My confidence is moderate: these are metric counts, and I did not re-read every iteration folder.

## 1. What worked
- **Citations held up.** Every recent check verified all its citations: 3/3 at iterations 114 and 118, 5/5 at 117, 2/2 at 119 and 1/1 at 122. The previous prompt version had zero fabrication flags per review.
- **Kills were decisive.** E-0022 (uniform feasible sample vs the knapsack baseline: 0 of 40 draws reached it), E-0025, E-0037 and E-0039 produced engine-computed KILL verdicts from their preregistered win/kill rows. That is the gate working.
- **Escalations were answered quickly.** The PI resolved blocking escalations for E-0027 and E-0034 within about an hour each (directives of 2026-12-04, 14:00 and 15:05).

## 2. Waste
- **Most experiments end with no verdict (9 of 14).** In `exec_failure`, the same crash, `TypeError: Object of type bool is not JSON serializable`, appears twice (E-0023, iteration 66; E-0040, iteration 131). E-0032 crashed 3 times (iterations 101, 101, 110). Three experiments were stopped as infeasible because inputs were missing (E-0020, E-0031, E-0033). Pre-run checks should have caught all of these: the one-item pre-run and admission checks. Here they caught them only after a slot had been spent.
- **Diagnostic threads were still being opened.** At iteration 117, main split C-0136 into T20 (shared value errors and allocation ranking, a verdict/mechanism diagnostic). The directive of 2026-12-03 02:30 asked for search METRIC and search METHOD threads first. T20 was closed (done) by iteration 128. The S2 decision vote should have flagged it as a diagnostic.
- **`late_kill_rate` is 1.0** for both the current and the previous prompt versions. Every recorded kill happened at experiment stage, none at review. That is partly by design, but it also means no review stage has ever stopped an idea.

## 3. Failure patterns
- **Self-preference in blind reviews.** At iteration 34 (S5), the Claude reviewer preferred Claude's answer. At iteration 35 (S1), *both* reviewers preferred their own model's answer. The sample is small, so this is a watch item, not proof.
- **Reviews and the S2 vote did not engage much.** The S2 decision at iteration 117 had one voter (Codex), with `review_passed: false` and `approved: false`, yet it still applied the split. In `solo_with_gates` mode, a synthesis the checker did not approve still drives thread spawning.
- **The engine misread a design's size.** The pre-audit size check produced a false positive on E-0034: its "Size 520" counts seed evaluations inside one search trajectory, not separate units. The PI had to intervene.

## 4. Directive conflicts
- **Breadth directive (2026-12-04 08:15):** every main S2 scan must split at least 4 gaps into their own threads. Only one item (C-0136) was split at iteration 117, so the process does not enforce this. The PI already opened 4 threads by hand at 13:01.
- **"Diagnostics get lower priority" (2026-12-03):** nothing in the gate checks a thread's type before spawning it.

## 5. Proposed changes
1. **`gate/budget/rule`: a JSON-safe results writer.** All executor result dumps would go through one shared helper that converts numpy and bool values to plain types, and the pre-run would fail if `metrics.json` cannot be serialised.
   - Problem: the same TypeError crashed E-0023 and E-0040.
   - Risk: low.
   - Success metric: no repeat of this crash signature over the next 10 experiments.
2. **`gate/budget/rule`: check inputs before queueing.** Admission's "missing inputs" check would run when the prereg is queued, not when it is admitted.
   - Problem: E-0020, E-0031 and E-0033 each consumed a slot before failing.
   - Risk: a false negative on inputs that are created later in the pipeline. Allow a `produced_by:` field for those.
   - Success metric: infeasible exec_failures drop to 0.
3. **`prompt-wording`: S2 synthesis must classify each split.** The `split` list would require one label per item, either `metric|method` or `diagnostic`, plus a count. If there are fewer than 4 `metric|method` items, the synthesis must explain why.
   - Problem: the T20 spawn and the breadth directive (section 4).
   - Risk: padding with weak gaps. Mitigation: keep the existing falsifier and PoC requirement.
   - Success metric: the share of spawned threads that are metric or method.
4. **`gate/budget/rule`: an unapproved synthesis cannot spawn threads.** If `approved: false`, the synthesis may only focus on existing claims, not spawn threads.
   - Problem: iteration 117.
   - Risk: slower spawning.
   - Success metric: fewer spawns that are closed within about 10 iterations.
5. **`prompt-wording`: one fix round per crash signature.** After 2 crashes in a row with the same experiment and signature, the executor stops and escalates instead of retrying.
   - Problem: E-0032 crashed 3 times.
   - Success metric: a lower exec_failures-to-exec ratio.

## 6. Roadmap check
- **R1 (auto-apply retro proposals): not triggered.** The CHANGELOG has no entries that applied a retro proposal unchanged.
- **R2 (prompt regression replay): not triggered.** `prompt_versions = 11` meets the "≥ 2" condition. But `late_kill_rate` is 1.0 both before and after the latest prompt change, so it is not worse. `fabrication_flags_per_review` is null for the current version, so there is nothing to compare.
- **R3 (pairwise tournament): not triggered.** `round2_rate = 0.0`. The inputs I read also show no pattern of top-ranked candidates being killed at S5 while lower-ranked ones survived.
- **R4 (metric charts in the report): triggered.** `signals.iterations = 117` meets "≥ 40". (`metrics_lines = 929`, which is below 2000.)

```roadmap
triggered:
  - id: R4
    evidence: "signals.iterations = 117 >= 40"
```
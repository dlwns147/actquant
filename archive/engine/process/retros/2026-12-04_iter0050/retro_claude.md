# Retro, iteration 50 (thread T07: "a small pool plus noise hides winners")

**Summary.** After 50 iterations the project has used 9.2 of its 1,500 GPU-hours (0.6%) but $146 and 176M input tokens of model calls. Its bottleneck is that experiments fail on validity before they run, not a shortage of compute. In the recent iterations, three comparators turned out invalid only after a design was written: the memory budget did not bind, the grid baseline was over its cap, and an input file was missing. Each of these could have been caught by a cheap mechanical check. Of the roadmap items, only R4 (metric charts) has its trigger met. I am fairly confident in the waste diagnosis. My evidence on prompt quality is thinner, because the metrics file mostly logs costs.

## 1. What worked
- **Iteration 48 (S2, gap finding)** caught that the grid comparator used 5.1797 and 5.7861 GiB against caps of 5.155 and 5.762 GiB, about 0.4–0.5% over. It escalated this and created thread T12 (grid comparator exceeds memory cap) rather than reporting an invalid win.
- **Iteration 49 (T07 analyze)** caught two fatal flaws in E-0013 (random allocations vs. knapsack on fresh items). First, at 5.762 GiB the random draws used about 5.3 GiB, roughly 0.45 GiB less than the knapsack (claim C-0078). Second, the json_kv format rule counted every correct knapsack output as a failure, because all of them hit the 100-token limit. Iteration 50 then redesigned the test to sample within 0.05 GiB below each budget.
- **The engine's pre-run input check** stopped E-0020 at 0 GPU-hours with a clear reason.

## 2. Waste
- **Tokens, not GPUs.** About 176M input tokens went to 50 iterations, while GPU use is 9.2 h of 1,500. That is far below the PI's directive of 2026-12-03 (GPUs are plentiful; run many PoCs in parallel). Most iterations end in analysis or redesign, not in a run.
- **Late validity failures.** C-0073 (grid over its memory cap) traces back to an old 0.5% picker tolerance, yet it surfaced only at iteration 48. Equal-memory checks belong in the prereg (P) stage. E-0013's non-binding budget should likewise have been caught at design time with a one-line check: the mean memory used by sampled configs vs. the budget.
- **E-0020 was queued on an input that did not exist yet** (`E-0013/results/panel/panel_items.jsonl`). The design stage (iteration 50) depended on an artifact without declaring the dependency.

## 3. Failure patterns
- **No cross-review.** The process mode is solo_with_gates, and `round2_rate` and `disagree_rate` are both 0.0. Every decision in `recent/` has `review_passed: false` and `rounds: 1`. Rule 4 ("agreement is not evidence") currently has no mechanism enforcing it.
- **Late kills.** `late_kill_rate` is 1.0 under the current prompt version (7 decisions): every kill came late. There is no comparison point, because the previous version shows null.
- **Fabrication.** I found no evidence of fabricated citations. The current version's fabrication-flags-per-review metric is null because no reviews ran, so this is unmeasured, not shown to be clean.

## 4. Directive conflicts
- **Parallelism vs. serial redesign.** The 2026-12-03 directive asks for up to 3 parallel GPU PoCs per synthesis. T07 has instead cycled through analyze → design → analyze on a single redesigned experiment. The queue room is 3 and only one experiment (E-0021) is running.
- **Memory as a hard cap.** The 2026-11-24 directive says "memory ≤ b for every arm". No gate enforces it, so the grid violation went unnoticed for many iterations.

## 5. Proposed changes

**P1 (gate/budget/rule): equal-memory check in the prereg.** Each prereg must report, for every arm and budget, the maximum and mean memory used and the gap to the budget b. P fails if any arm exceeds b, or if the arms' mean usage differs by more than 1% of b.
- **Fixes:** C-0073 (grid over its cap) and the non-binding budget in E-0013.
- **Risk:** some extra prereg text.
- **Success metric:** no invalidity kills at the analyze stage for memory reasons over the next 10 experiments.

**P2 (prompt-wording): declare inputs in the design prompt.** Add to the design-stage prompt: "List every input file; for each one that does not exist yet, name the experiment that produces it and set `depends_on`."
- **Fixes:** E-0020, which failed as infeasible on a missing input.
- **Risk:** low.
- **Success metric:** `infeasible` events in metrics.jsonl (currently 2) do not grow.

**P3 (gate/budget/rule): cross-check the PoC on the run gate.** Re-enable a single peer check (Codex) for P→run decisions only, not for analysis.
- **Fixes:** `disagree_rate` = 0 and `review_passed` = false on every decision.
- **Risk:** about +10% in token cost.
- **Success metric:** `fabrication_flags_per_review` becomes non-null, and the late kill rate falls below 1.0.

**P4 (prompt-wording): breadth rule in the analyze prompt.** Add to the analyze-stage prompt: "If queue room > 0 and GPU use < 10% of cap, propose at least one additional independent PoC rather than only redesigning."
- **Fixes:** the conflict with the 2026-12-03 parallelism directive.
- **Risk:** shallower PoCs.
- **Success metric:** GPU-hours per iteration rises above about 0.5.

## 6. Roadmap check
- **R1 (auto-apply retro proposals): not met.** The changelog shows no retro proposal applied unchanged; all entries are engine upgrades or PI actions.
- **R2 (prompt regression replay): not met.** `prompt_versions` = 9 satisfies the first condition. However, the previous version's `late_kill_rate` is null and `fabrication_flags_per_review` is null now, so "worse than before" cannot be computed.
- **R3 (pairwise tournament): not met.** `round2_rate` = 0.0, and I found no evidence that top-ranked candidates were repeatedly killed while lower-ranked ones survived.
- **R4 (metric charts in the report): met.** `signals.iterations` = 50 ≥ 40.

```roadmap
triggered:
  - id: R4
    evidence: "signals.iterations = 50 >= 40"
```
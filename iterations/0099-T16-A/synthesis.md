E-0031 (replay of compression-search batches at half the evaluation count) stopped at admission with zero jobs and zero GPU-hours. The engine recorded `none` for the verdict and `infeasible` for the audit, so C-0120 (feasible allocation coverage improves batch yield) remains hypothesized. [OBS:results_inbox/E-0031/audit.json] [OBS:results_inbox/E-0031/verdict.json]

The helper flagged by admission is readable at its absolute path in the search checkout. The evidence supports redesigning the replay’s input declaration and smoke-test setup while preserving the locked comparison. The engine’s path-resolution behavior remains unverified. [OBS:/login2-data/leesangjun/SJ/actquant/search/tests/analysis/pick_convergence.py] [OBS:results_inbox/E-0031/exec_report.md] [INFER]

## Analysis

**Registered comparison.** C-0114 (multi-budget compression-search efficiency) asks whether the search can recover useful calibration improvements with fewer evaluations. E-0031 would replay one Qwen3-8B trajectory at 16,384 tokens, with 520 seed evaluations followed by 200 batches of 50 proposals. Each policy would receive the same historical state and a budget of 25 complete evaluations per batch. Allocation coverage would compete against the first 25 archived proposals, memory-only coverage, the exact expectation for uniform selection, and a nearest-neighbor score ranker trained on earlier evaluations. The measurement is the percentage of available full-batch calibration gain recovered under the hard memory caps. [OBS:results_inbox/E-0031/prereg.md]

| Locked outcome | Rule |
|---|---|
| Promote | The minimum advantage over the strongest equal-count rival must be at least **10 percentage points** of available gain in all four slices. These are the overall pool, rounds 100–200 pooled, and rounds 100–200 separately at 5.155 and 5.762 gibibytes (GiB). Each minimum includes the full slice and every deletion of one whole round. |
| Kill | On valid, informative data, the maximum pooled advantage across the full slice and all whole-round deletions must be **at most 0 percentage points**. |
| Inconclusive | Other valid outcomes leave the hypothesis open. Fewer than five productive late rounds at either target cap or an undefined denominator suppresses machine scoring. Failed integrity or sanity checks also suppress scoring and send the design back for repair. |

The thresholds are inclusive and apply to unrounded values. The generated proof-of-concept summary displays `< 10` for the win rows and `< 0` for the kill row. Both displays differ from the locked rule, and the absence of metrics means neither discrepancy affected the verdict. [OBS:results_inbox/E-0031/prereg.md] [OBS:results_inbox/E-0031/poc.md]

**Raw evidence and decision.** The inbox contains no result files, and the engine audit records zero jobs and zero audit rounds. The replay therefore produced no per-seed or per-cap results, mean or spread, or completed sanity and known-answer tests. The executor report is consistent with the audit and verdict. Its `sanity_test_passed: false` field reflects an unrun test in this case. The locked rule yields no scientific ruling because admission prevented measurement. [OBS:results_inbox/E-0031/] [OBS:results_inbox/E-0031/audit.json] [OBS:results_inbox/E-0031/exec_report.md] [OBS:results_inbox/E-0031/verdict.json] [INFER]

**Execution deviation.** The locked preregistration lists `tests/analysis/pick_convergence.py` as an input and names a new runner in the one-round command. Admission reported the helper missing. I verified that the helper exists under the absolute search checkout, is absent relative to the analysis bundle, and contains the reference memory and round-boundary logic. The new runner was absent from the search checkout at inspection. Relative-path resolution or a difference between the admission and inspection environments could explain the rejection. The lowest-cost repair is to declare the actual runtime inputs at verified absolute paths, document the helper as a code reference, and ensure the new runner exists before the engine invokes its smoke test. [OBS:results_inbox/E-0031/prereg.md] [OBS:results_inbox/E-0031/exec_report.md] [OBS:/login2-data/leesangjun/SJ/actquant/search/tests/analysis/pick_convergence.py] [INFER]

## Open questions

- **Will the replay pass admission and sanity checks?** Verify the input declarations in the admission environment and run the one-round smoke test with the planted uniform-recovery, feasibility, and selection-invariance checks. Run the full replay only after validating the archive boundaries and reproducing the reference minima across all ten memory caps. [OBS:results_inbox/E-0031/prereg.md] [INFER]
- **Can the archive settle the comparison?** Proposal scarcity could leave too few productive late rounds. Memory feasibility, archived order, or historical score prediction could also explain recovery as well as allocation coverage. The repaired replay can distinguish these explanations within the logged trajectory. Between-search variability requires independent trajectories, and the shared full-batch history leaves the effect of reduced feedback in a live search unknown. [OBS:results_inbox/E-0031/prereg.md] [INFER]

## Ranked shortlist

1. **Redesign the replay for admission and smoke-test execution.** Preserve the policies, exact caps, evaluation counts, information gate, and decision thresholds. The registered budget is zero GPU-hours and up to two hours for the full central processing unit job after the smoke test. [OBS:results_inbox/E-0031/prereg.md] [INFER]
2. **Run a live equal-evaluation trial only if the replay earns promotion.** A live trial would test whether reduced evaluation feedback changes what the search proposes. The replay alone measures recovery on fixed proposals. [OBS:results_inbox/E-0031/prereg.md] [INFER]

## Knowledge updates

Keep C-0120 (feasible allocation coverage improves batch yield) hypothesized. E-0031 provides an operational record of admission failure and no experiment evidence for a scientific status change or a new observation claim. The queue has no waiting experiments to cancel. [OBS:knowledge/claims.jsonl] [OBS:results_inbox/E-0031/audit.json] [OBS:PROMPT.md] [INFER]

~~~brief
**What changed.** The half-batch replay stopped at admission, leaving the allocation coverage hypothesis untested.
**Question.** Can selecting 25 of 50 proposals by how well they cover distinct feasible allocations recover more calibration improvement than simpler policies with the same evaluation count?
**Result.** E-0031 (half-batch compression-search replay) launched zero jobs and used zero GPU-hours. C-0120 (feasible allocation coverage improves batch yield) remains hypothesized.
**Why we think so.** The engine audit and execution record confirm the admission failure. The helper flagged as missing is readable at its absolute checkout path. We don’t know yet how the admission checker resolved the relative path. The cheapest check is to verify input paths in the admission environment.
**What would prove it wrong.** In a valid replay with enough productive rounds, the strongest equal-count rival would match or beat coverage on pooled recovery even after removing the round least favorable to coverage.
**Disagreements.** None with the engine’s no-verdict call. Independent scientific review is pending a result.
**Next.** Repair the input declaration and smoke-test setup, then replay without changing the scientific rule. Budget zero GPU-hours and up to two hours for the full central processing unit job after the smoke test.
~~~

~~~research-md
# Finding useful compression allocations with fewer evaluations

## Problem

C-0114 (multi-budget compression-search efficiency) asks whether a search over weight precision, key and value cache precision and grouping, and pruning can reach the same or better calibration scores with fewer complete evaluations under hard memory caps. The project record reports that 162 of 200 batches in one Qwen3-8B trajectory improved none of the ten budgets and that final target-budget picks arrived in rounds 149–174. Those historical observations motivate testing whether the few productive batches contain improvements that can be found with fewer evaluations.

## What is established

E-0031 (half-batch compression-search replay) produced no scientific result. Its engine audit records an admission failure before any job launched. The admission report flagged a reference helper that is readable at its absolute path in the checkout. The reason the admission checker could not resolve that dependency remains unverified.

## Current hypotheses

C-0120 (feasible allocation coverage improves batch yield) remains hypothesized. It proposes choosing 25 out of every 50 logged proposals by their coverage of distinct allocations that fit the relevant memory caps. The equal-count rivals use archived order, random selection, coverage in memory size alone, or scores from similar allocations evaluated in earlier rounds.

Promotion requires at least 10 percentage points more recovered calibration gain than the strongest rival overall, over rounds 100–200 pooled, and in those late rounds at each of 5.155 and 5.762 gibibytes. Each advantage must survive removing any one round. On valid, informative data, a pooled advantage of zero percentage points or less even after the most favorable single-round deletion refutes the registered claim.

## Tried and dropped

G-0093 (four-axis surrogate proposal generation) produced the historical archive and its calibration minima. G-0124 (crossed weight and cache configurations) recovered winners on a small archived grid without a benchmark verdict. The pending replay uses intact logged proposals and changes which receive complete evaluations. The admission failure leaves the coverage hypothesis live.

## Open questions and next step

We don’t know yet whether the archive has enough productive late rounds at both target budgets or whether coverage beats the historical score predictor. The cheapest next step is to verify absolute runtime input paths in the admission environment, make the runner available for the one-round smoke test, and run the locked comparison. The full replay is budgeted for zero GPU-hours and up to two hours on a central processing unit after the smoke test.

A positive replay result would justify a live equal-evaluation search that measures what happens when the proposal generator receives fewer evaluations. Establishing downstream value would then require locked picks judged on fresh benchmark items against both grid and knapsack at equal memory.
~~~

```threads
threads:
  - problem: C-0114
    key_hypothesis: C-0120
    key_solution: null
    why: "The feasible allocation coverage hypothesis gives the thread a direct equal-evaluation comparison once the archive replay can run."
```

A redesign can resolve the immediate blocker without changing the policies or what counts as success. [INFER]

```vote
next: D
focus: [C-0120]
reason: "Repair the input paths and smoke-test setup for the half-batch replay so the feasible allocation coverage hypothesis can be tested under its locked decision rule."
est_cost_gpu_h: 0
unresolved_fatal: ["Admission rejected the archive replay before execution, and the runner required by the smoke test was absent at inspection."]
kill: []
park: []
kill_direction: false
exploration_exception: false
calibration_passed: null
split: []
priority: normal
escalate: false
escalate_reason: ""
```
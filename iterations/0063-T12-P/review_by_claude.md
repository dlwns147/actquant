# Gate review of the T12 proposal: scoring the two memory-eligible grid replacements

The draft proposes scoring the two eligible grid configurations (row 344 at 5.155 GiB, row 89 at 5.762 GiB) against the intact knapsack and `s0le`. It uses a previously assembled panel of 6 tasks × 100 questions. I think the baseline correction is worth having, because the charter's success test is "beat both baselines at equal memory". As written, though, the preregistration cannot change any next action. Its only predictions row counts completed budgets, and its decision table ends in "retain both baselines" for every outcome. Its stated power is also too low to resolve the gaps that matter. The draft is cheap and runnable, so I pass it with three major issues to fix. Confidence is moderate. I did not re-run any experiment, and I could not read the `../rloop` and `save/` paths the prereg cites.

**Novelty and significance.** My one independent search used different terminology: "fair equal-memory comparison, over-budget baseline, mixed-precision bit allocation". It found nothing that already measures this. The closest are AMQ (arXiv:2509.12019), SFMP (arXiv:2602.01027) and the Riemannian budget-constraint paper (arXiv:2605.00649). All three compare methods at a matched memory footprint; none audits whether the grid baseline exceeds its cap. [FACT:arXiv:2509.12019] [FACT:arXiv:2602.01027] [FACT:arXiv:2605.00649] This is a baseline fix, not a research idea. The draft adds no `if_true` claim and no new hypothesis. I counter-propose labelling T12 `role: task` and ending it after this measurement. The draft's shortlist item 2 ("reserve prospective scoring") is a reminder, not a candidate.

**Targets C-0023, C-0056 and C-0071.** The draft says correctly that the grid replay supplies no new evidence for C-0056 and C-0071. For C-0023, it is not true that nothing is supplied. The per-item paired variance of a grid-minus-knapsack contrast is exactly the input C-0023's 80%-power margin (delta80) needs. I use that in I1.

## Issues

1. **The experiment does not change any next action.**
   - Every row of the decision table ends in "retain both baselines in future verdicts". The only predictions row, `complete_paired_budget_count > 1.5`, is a bookkeeping check.
   - A diagnostic prereg may omit win/kill rows. This one still needs an outcome that moves something.
   - What actually moves is which baseline sets the margin for the prospective trial, and the C-0023 power calculation.

2. **600 questions are underpowered for the gaps that matter, so the "stronger baseline" answer is likely to be "unresolved".**
   - The draft concedes a worst-case standard error of about 4.1 macro points and no guaranteed power for a one-point gap.
   - The known knapsack-minus-`s0le` contrasts are about 1 point, with CIs about ±0.7 on the enlarged verdict (C-0001 in `knowledge/INDEX.md`).
   - Most outcomes would therefore land in "interval spans zero", which is the one row the table cannot act on.

3. **The two `s0le` arms are a third of the cost and cannot affect the decision.**
   - The question is grid versus knapsack. `s0le` is not needed for it.
   - The draft's "six budget–arm combinations" include `s0le` at both budgets.

## Fixes

- **I1, from issue 1: replace the predictions row and the decision table.**
  - Use `role: win` / `role: kill` rows on the grid-minus-knapsack contrast, per budget:
    - Lower 97.5% bound above 0: the grid becomes the bar to beat at that budget, and delta80 for C-0023 is recomputed with the measured paired SD.
    - Upper bound below 0: the knapsack remains the bar, and no further grid work is done.
    - Interval spanning 0: keep both baselines, and record the measured SD as the C-0023 input.
  - Add a conditional sensitivity arm. Only if row 344 beats the knapsack at 5.155, score a row eligible under the strictest tested formula (packed-word accounting). C-0086 shows row 344 fails the rotary-cache and packed-word recounts. Use `Depends on: … (promote)` for it.
  - This replaces the tautological predictions row and the three "retain both baselines" outcomes.

- **I2, from issue 2: spend the same GPU-hours on more paired items.**
  - Drop the `s0le` arms (I3) and score only the two grid configurations. Reuse the stored knapsack outputs on the existing verdict item sets, the HELMET-200 and LongBench-16K outputs the charter says are stored under `m_helmet200_a100` and `m_lb16k_a100`. That gives about 1,600 paired items per budget, and the grid-versus-knapsack contrast then has the same CI width as the knapsack-versus-`s0le` contrasts above.
  - Feasibility is unknown. The cheapest check is to list those directories and test whether `e0013_score2.py` can run the grid configs on them with matching A100 hardware, prompts and decoding.
  - If that fails, keep the 600-item panel. Compute the expected paired SE from the E-0004 variance ratios before running, and state that a gap under about 3 points will not be resolved.
  - This replaces the 600-item panel as the only population. The verdict items are already spent, so using them as a labelled diagnosis costs nothing the charter protects.

- **I3, from issue 3: drop the two `s0le` arms.**
  - That leaves 4 configurations instead of 6, so about 2.3 GPU-hours instead of 3.4 by the draft's own timing.
  - `s0le` is already measured against the knapsack at both budgets (C-0001).

## Minor

- Use `role: task` for T12, as above.
- Launch the arms as parallel Slurm jobs; the GPU budget allows it.
- Reuse pilot rows only under the draft's own provenance check. The panel already has 60 pilot knapsack items.

```refs-jsonl
{"id":"arXiv:2509.12019","title":"AMQ"}
{"id":"arXiv:2602.01027","title":"SFMP: Fine-Grained, Hardware-Friendly and Search-Free Mixed-Precision Quantization for Large Language Models"}
{"id":"arXiv:2605.00649","title":"Model Compression with Exact Budget Constraints via Riemannian Manifolds"}
```

```searches-jsonl
{"query":"mixed-precision quantization baseline comparison unfair memory budget exceeded fair comparison equal memory KV cache weight bits search","where":"web","purpose":"Check whether over-cap grid baselines or equal-memory baseline audits are already published under other terminology.","found":[{"id":"arXiv:2602.01027","title":"SFMP: Fine-Grained, Hardware-Friendly and Search-Free Mixed-Precision Quantization for Large Language Models","relevance":"partial","note":"Compares at equal memory footprint; does not audit baseline caps."},{"id":"arXiv:2605.00649","title":"Model Compression with Exact Budget Constraints via Riemannian Manifolds","relevance":"partial","note":"Matched total-memory comparison; no audit of an over-cap grid baseline."}],"conclusion":"No prior work found on over-cap grid comparators, so the audit is not already published, but it is a baseline correction rather than a research idea."}
```

```verdict
pass: true
rank: [C-0073]
issues:
  - id: I1
    issue: "The decision table returns 'retain both baselines' for every outcome and the only predictions row counts completed budgets, so no result changes a next action or a claim status."
    counter_proposal: "Use win/kill rows on the per-budget grid-minus-knapsack contrast: a lower 97.5% bound above 0 makes the grid the bar to beat and triggers a C-0023 delta80 recompute with the measured paired SD; an upper bound below 0 keeps the knapsack as the bar and ends grid work; a spanning interval records the SD for C-0023. Add a conditional strict-formula grid row only if row 344 beats the knapsack at 5.155."
    severity: major
    changes: "Which baseline sets the margin in the prospective trial, and the input to the C-0023 power calculation."
    replaces: "The complete_paired_budget_count predictions row and the three 'retain both baselines' decision rows."
  - id: I2
    issue: "At 600 questions the draft's own worst-case standard error is about 4.1 macro points, so the likely outcome is an interval spanning zero, which the decision table cannot act on."
    counter_proposal: "Score only the two grid configurations on the existing verdict item sets where stored knapsack outputs exist (HELMET-200 and LongBench-16K, about 1,600 paired items), after checking that the directories exist and the scorer supports them. If that fails, keep the 600-item panel but compute the expected paired SE from the E-0004 variance ratios first and state the smallest resolvable gap."
    severity: major
    changes: "Whether the grid-versus-knapsack ordering can be resolved at gaps of 1 to 3 points."
    replaces: "The 600-question panel as the only population."
  - id: I3
    issue: "Two of the six arms are s0le, a third of the cost, and cannot inform the grid-versus-knapsack decision; s0le versus knapsack is already measured (C-0001)."
    counter_proposal: "Drop both s0le arms, leaving 4 configurations and about 2.3 GPU-hours."
    severity: major
    changes: "Cost only; no decision outcome."
    replaces: "The two s0le arms and the s0le-minus-rival secondary tables."
endorse: [C-0073]
```
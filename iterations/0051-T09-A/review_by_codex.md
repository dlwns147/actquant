E-0014 (the archived Qwen3-8B comparison of two compression allocations) leaves open whether the knapsack allocation corrects more errors than the fidelity-selected allocation, `s0le`, and whether either allocation flips close decisions symmetrically. [OBS:E-0014] The primary data **do meet the registered falsifier for the preservation claim**: in every eligible task family, at least one target budget has a preservation upper bound of exactly zero. [OBS:E-0014] That is a verdict on the matched archive rows. The supplied bundle contains a completed rerun but no final audit or `verdict.json`, so the engine’s PROMOTE, KILL, or HOLD call is unknown for all three claims, and the required audit before a ledger change remains unverified. [OBS:results_inbox/E-0014]

### C-0041 — The knapsack corrects more 16-bit reference errors

An *exclusive win* is a question that exactly one compressed allocation answers correctly. A *correction* is an exclusive win on a question the uncompressed 16-bit floating-point reference (FP16) answered incorrectly. A *preservation* is an exclusive win on a question FP16 answered correctly. The table gives knapsack minus `s0le` for one archived run per arm and budget. I recounted the correction differences from the item-level discordances. The contribution estimates use the registered task weights, and brackets give the archived simultaneous 95% query-bootstrap bounds in percentage points (pp). Between-seed spread cannot be estimated from one run. [OBS:E-0014]

| Eligible family | Budget (GiB) | Net corrections (items) | Correction contribution (pp) | Preservation contribution (pp) |
|---|---:|---:|---:|---:|
| HELMET key-value recall | 5.155 | 0 | 0 [0, 0] | +2 [0, +10] |
| HELMET key-value recall | 5.762 | 0 | 0 [0, 0] | 0 [0, 0] |
| HELMET retrieval-augmented question answering | 5.155 | +1 | +1.79 [0, +8.93] | 0 [0, 0] |
| HELMET retrieval-augmented question answering | 5.762 | −1 | −3.57 [−17.86, 0] | +2.38 [−7.14, +12.80] |
| HELMET in-context classification, excluding TREC coarse | 5.155 | 0 | 0 [0, 0] | 0 [0, 0] |
| HELMET in-context classification, excluding TREC coarse | 5.762 | +1 | +0.93 [−3.70, +5.56] | +1.85 [0, +6.48] |
| LongBench few-shot classification | 5.155 | −2 | −1.00 [−4.50, +2.00] | −0.50 [−4.50, +3.00] |
| LongBench few-shot classification | 5.762 | +1 | +0.50 [−2.00, +3.50] | −0.50 [−2.50, 0] |

**Verdict: open.** Support requires positive simultaneous lower bounds for all three correction measures in the same family at both budgets: the fraction of exclusive wins that correct FP16, the net count, and the score contribution. Zero of four families qualify. Refutation requires every family to have a fraction upper bound at or below zero at one or both budgets, with both benchmarks represented. Zero families qualify. On the 200 LongBench questions, for example, the knapsack and `s0le` corrected FP16 on 1/3 versus 3/6 exclusive wins at 5.155 GiB, and 2/2 versus 1/2 at 5.762 GiB. Both fraction-difference intervals are unbounded because bootstrap samples can contain zero wins for an arm. The separate “joint prediction failed” row also does not apply: LongBench retains positive count and correction upper bounds at both budgets. [OBS:E-0014]

The executor’s numerical summary agrees with the recount. Its “four families not excluded” counts undefined fraction contrasts as unresolved. Only LongBench has a defined point estimate at both budgets. Neither interpretation establishes enrichment. HELMET TREC coarse had four knapsack-only corrections on 33 aligned items at 5.155 GiB and three at 5.762 GiB, with no `s0le`-only wins at either budget. The preregistration explicitly makes that task descriptive. [OBS:E-0014]

### C-0047 — The knapsack wins by preserving FP16-correct answers

**Verdict: refuted on the registered primary frame, pending audit.** Support requires a positive preservation lower bound and a nonpositive correction upper bound in one family at both budgets. No family qualifies. Refutation requires a nonpositive preservation upper bound at either budget in **every** family. The four decisive upper bounds are all 0 pp: recall at 5.762 GiB, retrieval-augmented question answering at 5.155 GiB, in-context classification at 5.155 GiB, and LongBench few-shot classification at 5.762 GiB. Equality counts under the locked rule. [OBS:E-0014]

The main uncertainty is coverage. Without an FP16 HELMET-200 run, the analysis used exact prompt matches to the A100 HELMET-50 reference. That left 7–14 questions per retrieval task and only 5 and 2 questions on two classification tasks. A bootstrap over rows with no observed preservation discordance returns a zero-width interval. The additional HELMET-50 sensitivity analysis does **not** meet the falsifier. The primary verdict therefore gives little assurance about preservation on the unmatched HELMET-200 questions. [OBS:E-0014] The cheapest direct follow-up for both correction and preservation is to identify missing FP16 outputs among archived knapsack–`s0le` discordances, replay those prompts on the original A100 setup, and retain the full aligned panel denominators and query clusters. On concordant binary items, both arms contribute the same amount regardless of the FP16 answer. [INFER]

### C-0048 — Compression corrects and spoils close decisions at equal rates

**Verdict: open.** Support requires every eligible arm–budget–margin cell’s simultaneous 90% interval for correction rate minus spoil rate to lie inside ±5 pp. One interval wholly outside that band refutes the claim. Eligibility requires at least 20 FP16-correct and 20 FP16-wrong items per cell. There were zero eligible cells. The available TREC coarse full-label scores came from L40S hardware, while the official answers came from A100 runs. Both decision metrics are undefined. [OBS:E-0014] The cheapest eligibility check is to score complete labels on the original A100 prompts and label map, verify agreement between the highest-scoring label and the official FP16 answer, and count both strata in each prespecified margin bin before running the equivalence test. [INFER]

**Checks and audit status.** The four-item scorer fixtures passed on both benchmarks, including reversal when the arm names were swapped. Correction plus preservation reproduced the paired score difference in all 80 checked cells. TREC coarse rescoring reproduced the archived aggregates, and the synthetic two-label margin fixture passed. Same-hardware FP16 repeatability remains unmeasured. The 10,000-replicate rerun produced complete numerical outputs after the missing decoding-source snapshots were restored. The supplied audit feedback documents the earlier crash, and the partial execution message predates completion. Neither records final audit acceptance. The next action is to recover the final audit and engine decision before applying the preservation status change. [OBS:E-0014]

```verdict
pass: false
claims:
  C-0041: open
  C-0047: refuted
  C-0048: open
issues:
  - issue: "The completed archive rerun meets the preservation falsifier, but the supplied experiment bundle contains neither a final audit disposition nor the engine verdict required to authorize and reconcile the status change."
    counter_proposal: "Recover the final audit and verdict for the completed 10,000-replicate run, or audit that run and regenerate the engine decision against the locked preregistration before updating the ledger."
    severity: major
  - issue: "Sparse overlap with the reference run leaves correction fractions undefined or unbounded and makes the preservation falsifier sensitive to which HELMET prompts are included."
    counter_proposal: "Complete A100 reference coverage for archived binary items on which the compressed arms disagree, verify a repeat subset, and recompute the registered contrasts using the full panel denominators."
    severity: minor
  - issue: "No same-hardware margin cell qualified for the symmetric-flipping analysis."
    counter_proposal: "Collect matched A100 full-label scores, verify agreement with official reference answers, and apply the registered equivalence rule only after checking the two stratum counts in each bin."
    severity: minor
```
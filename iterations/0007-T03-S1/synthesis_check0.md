# Phase C′ faithfulness check: T03 / C-0031 synthesis

**Summary.** I checked the synthesis against both candidate proposals and both reviews. C-0031 is the hypothesis that repeated queries make the archived 5.155 GiB interval for knapsack minus `s0le` too narrow. The synthesis is faithful. Every substantive item is kept, deliberately dropped with a stated reason, or turned into a resolving action. Neither review raised a fatal flaw that the synthesis ignored. I found no fabrication, and the machine-readable blocks are valid. I am fairly confident in approving it. The remaining problems are minor readability gaps that do not distort anything.

## 1. Dropped items
- **Candidate A's material.**
  - The cluster ladder (rows, prompt, query, document) and the leave-one-family-out check (P3) are both kept.
  - The repeat-run check (P2) is kept as an optional item, with its cost marked as an unverified estimate.
  - The `icctl_read2.py` reference is kept.
  - The design-effect bound of 1.14 is dropped with a counterexample.
  - The idea of making the chosen cluster unit mandatory for all later verdicts is dropped with a reason: a historical replay cannot fix how future verdicts must be sampled.
- **Candidate B's material.**
  - The separation of the pairing key from the clustering key is kept.
  - The draw-for-draw duplication check, the query keys frozen before inspecting scores, and the distinction between missing logits and a mismatched scored pair are all kept.
  - B's point that weighting each unique query equally would answer a different question is kept, rephrased in the Convergent section as "removing duplicate rows would change how much each question contributes".
- **One minor omission.** A mentioned BCa (bias-corrected and accelerated) intervals, and the synthesis drops them without saying so. This is harmless, because the prereg commits to the archive's own interval method.

## 2. Distortion or strengthening
None found.
- The arXiv:2411.00640 citation stays at general-rationale strength.
- The L40S log-probabilities (−6.06 against −6.10) are correctly described as cross-hardware evidence, as Review 1 and Review 2 both said.
- C-0031 stays hypothesized.

I checked the arithmetic, and all of it is correct:

| Quantity | Synthesis value | Check |
|---|---|---|
| Widening factor needed | 1.17 | 0.87 / 0.745 |
| Variance multiplier needed | 1.36 | 1.17² |
| Coarse-task multiplier | 1.25 | (150 + 25·4) / 200 |
| Fine-task multiplier | 1.48 | (104 + 48·4) / 200 |
| Shared-query covariance in the synthetic check | 1/18 | K ~ Bin(2, ½), so Var(K/3) = 1/18 |

## 3. Conflicts
All three conflicts are turned into zero-GPU resolving actions rather than settled by argument:
- Threshold versus endpoint: report the empirical endpoint together with the width and variance ratios.
- Query versus document clustering: tabulate query–document membership first, and decide only on the query endpoints.
- Four versus ten budgets: inventory all ten, and restrict the macro comparisons to the four HELMET-200 budgets.

## 4. Review flags
- **Review 2's fatal flags on A** (the threshold logic and misattribution to documents) are addressed: the decision rule uses query-clustered lower endpoints at both budgets.
- **Review 2's request for a cross-task draw check** is included as the exact covariance check.
- **Review 1's correction to the duplicate design effect** is included.
- **Review 1's point that only four budgets have HELMET-200 data** is included.

## 5. Machine-readable blocks
- The `refs-jsonl` and `matrix-csv` blocks are valid, and the citation is verified.
- No new claim IDs are added, so the next free ID, C-0035, is untouched.
- No claim is moved to supported or refuted.
- The prereg is complete: hypotheses with predictions, design, controls, known-answer checks, metrics, decision rule, budget, pseudocode and operations.

## 6. Readability
These gaps are minor and not grounds for rejection:
- "HELMET" (the long-context benchmark suite) is never expanded in the body.
- "Query-clustered" appears in the brief's falsifier sentence without a plain gloss. The brief's Result section does explain the idea earlier ("change which rows are drawn together").
- "Knapsack" is not glossed in the brief. It is the project's core method name, so the PI knows it.

The brief otherwise has every section, uses no evidence tags or candidate labels, is written in English, and does not overstate the evidence. It explicitly says the expected effect is reasoning only.

## 7. Research overview
The synthesis has no `research-md` block, so there is nothing to check here.

```verdict
approved: true
issues: []
```
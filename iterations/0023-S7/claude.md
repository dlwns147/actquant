I ran E-0010 (re-scoring archived answers under two panel weightings, plus a memory recount). Both registered predictions resolved, and all known-answer checks passed. It was a 0 GPU-h, CPU-only job that took about 2 minutes.

**Panel re-weighting (C-0036).** At both target budgets, the 95% interval for "six-task contrast minus eight-family contrast" covers zero:
- **5.155 GiB:** −0.03 points [−1.46, +1.38]
- **5.762 GiB:** −0.31 points [−1.35, +0.74]

So the registered count is 2 of 2 targets. Across all ten budgets only 4 contrasts keep the same sign under both panels (this count is descriptive only). Of the six mismatches, two are an exact zero on the six-task panel. The only budget where the interval excludes zero is 6.165 GiB, which is not a target.

**Memory recount (C-0037).** No configuration qualifies under the prereg's rule. The largest discrepancy is 0.12% of the budget; the threshold is 0.5%. The knapsack uses more memory than `s0le` at both targets under every accounting. One thing to know: the knapsack sits 1–51 KB under the rounded budget by the project formula. Under the independent recount it is 1.2–4.2 MiB over budget at 9 of 10 budgets, including both targets. That is far below the threshold.

**Deviations:**
- **Mixed panel sizes.** HELMET-200 outputs exist only at 4.548, 5.155, 5.357 and 5.762 GiB, so the other six budgets use HELMET-50. Both targets use HELMET-200, so the primary metric is unaffected.
- **Rounded budgets.** The exact budgets before rounding aren't stored, so I used the 3-decimal GiB values.
- **Knapsack memory.** The knapsack has no stored memory value, so its "reported" bytes come from the project's own memory formula.
- **Inconclusive auxiliary analyses.** Two prereg checks for the T09 thread could not run:
  - The FP16 win counts: no FP16 outputs are archived for HELMET-200 or LongBench-16K.
  - The stop analysis: no stored row has a stop record.

```exec-report
status: done
gpu_h_used: 0.0
results_dir: experiments/E-0010/results
sanity_test_passed: true
deviations:
  - "HELMET-200 outputs exist only at 4.548/5.155/5.357/5.762 GiB; the other six budgets use HELMET-50 + LongBench-16K (targets unaffected; ten-budget sign count is descriptive)."
  - "Integer budget before rounding is not archived; budget bytes = floor(published 3-decimal GiB x 2^30)."
  - "Knapsack archs.csv has no stored memory; its reported bytes are the project formula utils.func.compute_memory (n_token 16384, residual 128, sink 8)."
  - "FP16 exclusive-win counts not computed (no FP16 HELMET-200 / LongBench-16K outputs archived); stop diagnostic unresolved (no stop record in stored rows). Both marked inconclusive."
changed_files_outside_experiment:
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/e0010_panel_memory.py (new)
  - /login2-data/leesangjun/SJ/actquant/search/PROJECT.md (one pointer line appended per directives)
summary: "Six-minus-eight panel-difference 95% interval covers 0 at both targets (5.155: -0.03 [-1.46,+1.38]; 5.762: -0.31 [-1.35,+0.74]); memory recount discrepancies all <0.13% of budget, 0 qualifying configurations."
```

~~~brief
**What changed.** E-0010 ran. It checked whether the knapsack's lead over our search pick `s0le` survives a change of benchmark panel, and whether memory was miscounted. At both target budgets the difference between the two panels' contrasts is small, and its 95% interval includes zero: −0.03 points at 5.155 GiB and −0.31 points at 5.762 GiB. No memory miscount reaches the 0.5%-of-budget threshold.

**What was run.** A CPU-only re-analysis using no GPU time. It took the stored verdict answers of the knapsack and `s0le` (Qwen3-8B, 16K context) and scored them two ways. One is the official eight-family macro average. The other is an equal-weight average of the six tasks that still have fresh items: json_kv, three KILT question-answering tasks, Banking77 and Clinic150. Uncertainty comes from resampling unique questions, using the same draw for both arms, both panels and all budgets (3 seeds × 10,000 draws). Separately, every compared configuration's memory was recounted in exact bytes with an independent formula. That formula includes word padding, partial quantization groups and pruning masks, and the result was compared with the project's own memory formula.

**Result.**
- **Panel check.** The prediction was that the interval covers zero at both targets; it does at both (2 of 2).
  - At 5.155 GiB the knapsack-minus-`s0le` contrast is +0.87 points (eight-family) versus +0.83 (six-task).
  - At 5.762 GiB it is +1.06 versus +0.75.
  - Across all ten budgets the sign agrees at 4 of 10, and the difference interval excludes zero only at 6.165 GiB, which is not a target.
- **Memory check.** The prediction was at least one qualifying miscount; there are 0.
  - The largest discrepancy anywhere is 0.12% of the budget.
  - At both targets the knapsack uses more memory than `s0le` under every accounting, so the ordering never flips there.
  - Under the project formula the knapsack sits 1–51 KB under the budget at 9 of 10 budgets. Under the independent recount it is 1.2–4.2 MiB over budget at the same 9, including both targets. That is far below the 0.5% threshold (about 23–34 MiB).

**Checks.** All known-answer tests passed:
- The published contrasts (−1.31, +0.87, −0.74, +1.06 points) were reproduced.
- The TREC coarse accuracies were reproduced: knapsack 0.789, FP16 0.680.
- Identical weights gave exactly zero difference in every resample.
- Hand-counted byte fixtures matched, and the one-byte budget boundary behaved as expected.

Deviations from the plan:
- The larger 200-item HELMET verdict exists at only 4 of the 10 budgets, so the other 6 use the 50-item version. The two targets are not affected.
- The unrounded budget values are not stored, so the budgets were reconstructed from 3-decimal GiB values.
- The knapsack has no stored memory figure, so its "reported" bytes come from the project formula.

**Caveats.**
- Whether the knapsack truly exceeds its budget under the stricter recount depends on the unrounded budget, which we don't have. The cheapest check is to recover the exact budget values from the knapsack search run.
- Two auxiliary analyses for the thread on compression correcting FP16 errors could not be done:
  - Counting items only FP16 answers correctly needs FP16 outputs on these benchmarks, and none are archived.
  - The stop-versus-length-cutoff analysis needs stop records, and the stored rows have none. Every json_kv answer at the targets used the full 100 generated tokens.
~~~
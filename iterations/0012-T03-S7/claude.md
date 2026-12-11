E-0004 ran to completion. Under the main design, where all rows of the same underlying question are resampled together, the 95% lower bound for the knapsack's advantage over `s0le` stays above zero at both target budgets: +0.054 macro points at 5.155 GiB and +0.392 at 5.762 GiB. C-0031 (the claim that repeated questions made the archived interval too narrow) predicted the 5.155 GiB interval would include zero. Positive lower bounds at both budgets are the outcome the preregistration lists as its falsifier. Whether that refutes the claim is decided in S8. This was CPU-only work: 0 GPU-hours, two Slurm jobs of about 9 and 8 minutes.

**Checks**
- **Archive reproduced.** I re-ran the archived reader (`power_read.py`). All eight stored estimates and intervals came out identical at two decimals, e.g. 5.155 GiB: +0.8673 [+0.1129, +1.5973] against the archived +0.87 [+0.11, +1.60].
- **Archive method.** The archive did not resample shared questions together. It only collapsed identical prompts within a task.
- **Sanity tests.** All preregistered known-answer tests passed. The cross-task covariance test gave exactly 1/18, and a width ratio of 0.706 against 0.707 expected.
- **Pairing.** No unpaired rows, field mismatches or inconsistent duplicate scores at any of the ten budgets.

**Main results** (knapsack minus `s0le`, 8-family macro points, 3 seeds × 10,000 replicates pooled)

| Budget | Point estimate | Archive-style row resampling | Joint question resampling | Simulation-error bounds on the lower end |
|---|---|---|---|---|
| 5.155 GiB | +0.87 | [+0.091, +1.639] | [+0.054, +1.660] | [+0.045, +0.066] |
| 5.762 GiB | +1.06 | [+0.389, +1.734] | [+0.392, +1.723] | [+0.382, +0.403] |

- **Effect of clustering.** Interval widths changed by 0.99 to 1.10 times the row-resampling width across the four budgets. Clustering by LongBench source document gave a 5.155 GiB lower bound of +0.066.
- **Where shared questions come from.** Every shared question links different tasks: 143 clusters, almost all TREC questions shared between TREC coarse, TREC fine and LongBench TREC, plus 5 TriviaQA questions. No question repeats within a task once identical prompts are collapsed.
- **Variance sources.** At 5.155 GiB, most macro variance comes from msmarco rerank (33%), qasper (24%) and json_kv (10%). TREC coarse and fine contribute about 3% each.
- **Leave-one-family-out at 5.155 GiB.** The query-resampled interval includes zero when RAG, ICL or SDQA is dropped.

**Deviations from the preregistration**
- **No gold log-prob audit.** The stored logit files hold only 3 records per task, and they are not verified to cover these two configurations. The `gold_lp_rows` field in `discordant.json` is not a valid coverage figure.
- **Question keys reused from E-0001.** The HELMET question keys come from the cluster map produced by E-0001 (the fresh-item inventory), whose audit failed for other reasons. All rows mapped with no conflicts, but I did not re-derive the keys.
- **Draws shared across budgets.** Bootstrap draws are joint across the four budgets. The row-resampling numbers above are therefore not byte-identical to the archive; the separate exact replay is what matches.
- **Not yet recorded.** Nothing is in the knowledge ledger or the `search/PROJECT.md` pointer yet, because the preregistration requires the audit first.

I wrote one new script outside the experiment directory, `search/tests/rloop/e0004_cluster_boot.py`, as the directives require; a copy is in `experiments/E-0004/code/`. The full report is `experiments/E-0004/exec_report.md` and raw outputs are in `experiments/E-0004/results/full/`.

```exec-report
status: done
gpu_h_used: 0.0
results_dir: experiments/E-0004/results
sanity_test_passed: true
deviations:
  - "Gold-answer log-prob audit not performed: stored logit passes hold 3 records per task and are not verified to cover the s0le/knapsack discordant pairs; the gold_lp_rows counter in discordant.json is not a valid coverage figure."
  - "HELMET query keys taken from E-0001 round-1 cluster_map.json (E-0001's audit failed on other grounds); 100 % coverage, no conflicts, not independently re-derived."
  - "Bootstrap draws are shared across the four budgets and row-design units are the union over budgets, so the row design is not byte-identical to the archive; the exact archive replay is reported separately and matches."
  - "Within-task prompt clustering equals the archive row unit (the archive already deduplicates identical prompt hashes), so it is reported as the row design, not as a separate run."
  - "Knowledge-engine record and the PROJECT.md pointer are deferred until after the audit, as the prereg specifies."
changed_files_outside_experiment:
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/e0004_cluster_boot.py
summary: "Archive reproduced exactly; joint query-clustered 95% lower endpoints of knapsack minus s0le are +0.054 at 5.155 GiB and +0.392 at 5.762 GiB (3 seeds x 10k replicates, sim-error bounds [+0.045,+0.066] and [+0.382,+0.403]); all sanity tests passed."
```

~~~brief
**What changed.** E-0004 (a re-analysis of stored verdict outputs in which every repeat of the same underlying question is resampled together) ran. The knapsack's advantage over the prose-search pick `s0le` keeps a positive 95% lower bound at both target budgets: +0.054 macro points at 5.155 GiB and +0.392 at 5.762 GiB.

**What was run.** No new model inference was needed. We re-read the stored Qwen3-8B 16K outputs of the knapsack and `s0le` configurations on HELMET-200 and LongBench-16K. First we reproduced the archived confidence intervals exactly. Then we recomputed them under four resampling schemes: the archive's per-row scheme, a row scheme with the same grouping as the question scheme, the question scheme itself (all rows of one question drawn together across tasks and benchmarks), and a scheme that groups LongBench document tasks by source document. Each scheme used 3 seeds × 10,000 resamples. The comparison is the knapsack minus `s0le` on the 8-family macro score, with the archived weights and point estimates unchanged.

**Result.** At 5.155 GiB the point estimate is +0.87 points. The archived interval [+0.11, +1.60] becomes [+0.054, +1.660] under question resampling, with the simulation error of the lower end between +0.045 and +0.066. The prediction under test said this interval would include zero; it does not. At 5.762 GiB the estimate is +1.06, with an interval of [+0.392, +1.723]. Clustering changed interval widths by 0.99 to 1.10 times across the four budgets. The only shared questions are 143 that appear in more than one task: mostly TREC questions shared between TREC coarse, TREC fine and LongBench TREC, plus 5 TriviaQA questions. With one family left out at a time at 5.155 GiB, the interval includes zero when RAG, in-context learning or single-document QA is dropped.

**Checks.** All preregistered known-answer tests passed: singleton equality, duplicate invariance, the expected 1/√2 width shrink, and the exact cross-task covariance of 1/18. All eight archived estimates and intervals were reproduced to two decimals. There were no unpaired rows, field mismatches or inconsistent duplicate scores at any of the ten budgets.

**Caveats.** The gold-answer log-probability audit was not done, because stored logits cover only 3 prompts per task. The HELMET question identities come from the cluster map of E-0001 (the fresh-item inventory, whose audit failed for other reasons); every row was mapped without conflict, but the identities were not re-derived. Resamples are shared across budgets, so the row-scheme numbers differ slightly from the archive's 2,000-draw values; the exact replay matches. The results have not yet been audited or recorded in the knowledge ledger.
~~~
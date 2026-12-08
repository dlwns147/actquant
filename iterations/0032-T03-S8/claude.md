# S8 analysis: E-0004, thread T03 (C-0031: do repeated questions make the archived interval too narrow?)

## Summary

E-0004 (a CPU-only re-resampling of the stored knapsack and `s0le` verdict outputs) asked whether the archived 95 % interval for "knapsack minus `s0le`" at 5.155 GiB includes zero once all rows of the same underlying question are resampled together. Here `s0le` is our J-search pick. It does not include zero. The question-clustered lower endpoint is **+0.054 macro points** at 5.155 GiB, with simulation-error bounds of [+0.045, +0.066]. At 5.762 GiB it is **+0.392**, with bounds [+0.382, +0.403]. Both are positive, so the preregistered decision rule refutes C-0031. The audit passed, and I am confident in this result.

Two side findings matter more than the refutation itself:

- The archive's 2,000-draw bootstrap had enough Monte Carlo error to flip a significance call at 4.548 GiB.
- Rows of the same question do not tend to favour the same configuration. This explains why clustering barely matters.

## 1. Preregistered predictions and decision rule

- **C-0031 (hypothesis).** Dependence among repeated queries makes the archived confidence interval for the knapsack's advantage over `s0le` too narrow at 5.155 GiB.
- **Prediction.** With the point estimate and task weights unchanged, the question-clustered ("query") 95 % interval includes zero at 5.155 GiB.
- **Registered falsifier.** Positive query-clustered lower endpoints at both 5.155 and 5.762 GiB.
- **Decision rule, as written.**
  - Query interval includes zero at 5.155 → support C-0031.
  - Positive query lower endpoints at both targets → refute C-0031, and record any document-clustered crossing separately.
  - Only 5.762 crosses zero, or neither pattern applies → keep the claim as hypothesized.
  - Any validation or sanity failure, a task with only one cluster, or simulation error that could change the decision → inconclusive.

## 2. What the raw data shows

I read these directly from `results/final/endpoints.json`, `decision_inputs.json`, `sanity.json`, `archive_replay.json` and `per_task.json`. I also confirmed that `final/endpoints.json` is byte-identical to `fix1_full/endpoints.json`.

**Knapsack minus `s0le`, 8-family macro, in macro-score points.** Each design pools 3 seeds (17, 31, 53) × 10,000 replicates.

| Budget (GiB) | Point | Archive (2,000 draws) | Row, 30k draws | Query (primary) | Query lower-end sim. bounds | Query, per seed | Document |
|---|---|---|---|---|---|---|---|
| 4.548 | −1.310 | [−2.62, **+0.04**] | [−2.603, **−0.028**] | [−2.634, +0.032] | — | — | [−2.634, +0.040] |
| **5.155** | +0.867 | [+0.113, +1.597] | [+0.091, +1.639] | **[+0.054, +1.660]** | [+0.045, +0.066] | +0.066 / +0.047 / +0.054 | [+0.066, +1.657] |
| 5.357 | −0.744 | [−1.40, −0.07] | [−1.408, −0.080] | [−1.484, −0.019] | — | — | [−1.470, −0.020] |
| **5.762** | +1.056 | [+0.382, +1.753] | [+0.389, +1.734] | **[+0.392, +1.723]** | [+0.382, +0.403] | +0.393 / +0.397 / +0.389 | [+0.387, +1.724] |

[OBS:results_inbox/E-0004/results/final/endpoints.json] [OBS:results_inbox/E-0004/results/final/archive_replay.json]

**How much clustering widens the interval.** Query versus row, at 5.155 GiB:

- Width ratio 1.037 and variance ratio 1.08.
- Relative to the matched row control, the width ratio is 1.047.
- At 5.762 the variance ratio is 0.99, so there is no widening.
- The lower endpoint at 5.155 moves from +0.091 to +0.054, a drop of 0.036 points.

[OBS:results_inbox/E-0004/results/final/endpoints.json]

**Where the widening comes from.** Only two tasks have multi-row question clusters, and they carry almost all of the variance increase. The TREC cross-task clusters (143) change little.

- msmarco rerank: 123 rows over 41 questions, 3 rows each. Variance ratio 1.30.
- kilt_popqa: 200 rows over 134 questions. Variance ratio 1.30.

[OBS:results_inbox/E-0004/results/final/per_task.json]

**Sanity and known-answer tests: all pass.**

| Test | Expected | Observed |
|---|---|---|
| Singleton clusters: row and query draws | identical | identical |
| Rows duplicated under their own question ID | unchanged replicate | unchanged |
| Doubled independent rows: interval width ratio | ≈ 0.707 | 0.706 |
| Shared-query toy: exact covariance | 1/18 = 0.0556 | 0.0556 |
| Row control: each task's row count | fixed in every draw | fixed |

The archive's eight point estimates and endpoints were reproduced at 2 decimals. Pairing validation excluded 0 pairs at all four budgets, and the smallest question cluster count in any required task is 41 (msmarco). [OBS:results_inbox/E-0004/results/final/sanity.json] [OBS:results_inbox/E-0004/results/final/decision_inputs.json]

**Report vs raw data.** I formed this reading before opening `exec_report.md`. The report's numbers match the raw files. The report does not mention the 4.548 GiB sign difference between the archive and the 30k-draw row design (finding A in section 7).

## 3. Decision rule applied as written

- The query lower endpoints are +0.054 at 5.155 and +0.392 at 5.762. Both are positive, and both sets of simulation-error bounds exclude zero.
- All validation and sanity checks passed, and every task has more than one cluster.
- The document-clustered lower endpoint at 5.155 is +0.066, so there is no document-only crossing to record.

**Outcome: refute C-0031 under its registered falsifier.** [OBS:results_inbox/E-0004/results/final/decision_inputs.json]

I don't think the rule is wrong. One caveat stays separate from the rule: the 5.155 GiB advantage is fragile for reasons other than dependence. In the leave-one-family-out runs, the query lower endpoint goes negative when RAG (−0.18), ICL (−0.40) or SDQA (−0.30) is dropped. [OBS:results_inbox/E-0004/results/final/lofo_5155.json] So the honest reading is narrow:

- Repeated questions are not what makes the 5.155 GiB advantage look significant.
- The advantage is still small, and it rests on three of the eight families. [INFER]

## 4. Deviations from the prereg and their impact

| Deviation | Impact on the decision |
|---|---|
| No gold-answer log-prob audit: the stored logits do not cover the discordant pairs | None. The prereg lets verified scored pairs stand. |
| Question keys for 8 HELMET tasks come from E-0001's reconstructed prompt-hash map, with no independent source ID | Small. See alternative explanation (a) below. |
| Bootstrap draws are shared across budgets, so the row design is not byte-identical to the archive | None on the marginal intervals. The exact archive replay is reported separately and matches. |
| Per-family table, per-task width ratios, and per-task within-question agreement were not produced | None on the endpoints. Attribution to tasks relies on the per-task variance ratios and covariance contributions, which were produced. |
| The ten-budget per-task inventory uses 1 seed × 2,000 draws, not 3 × 10,000 | Descriptive only. Those intervals must not be cited as decisions. |
| Added a sensitivity that keeps the HELMET and LongBench frames separate | Lower endpoints +0.058 and +0.384, so the conclusion is the same. |

## 5. Alternative explanations

- **(a) Question keys under-merge true repeats, which would understate clustering.** Weak.
  - Full clustering moved the 5.155 lower endpoint by 0.036. Missed merges would need to roughly double that effect, in the same direction, to reach zero.
  - The tasks whose keys rest on the hash map (json_kv, the KILT tasks, TREC, banking77, clinic150) show query/row variance ratios between 0.98 and 1.03. That is the signature of near-independent rows. [INFER]
  - Cheapest check: cross-check the hash map against the original HELMET source IDs if they can be recovered.
- **(b) Simulation error.** Excluded. The exact order-statistic bounds on the pooled endpoint stay above zero, and all three seeds are positive.
- **(c) Pairing or scoring bug.** Weak. There were 0 excluded or unpaired rows, the archive replay was exact, and two full runs produced identical results.
- **(d) Wrong clustering unit (documents rather than questions).** Tested. The document design gives +0.066 at 5.155.

## 6. Proposed claim status changes

```json
[
  {"id": "C-0031", "status": "refuted",
   "evidence": [{"type": "experiment", "ref": "E-0004"}],
   "notes": "E-0004 (CPU re-resampling of the stored knapsack and s0le verdict outputs on HELMET-200 plus LongBench-16K, 3 seeds x 10,000 replicates) found that resampling all rows of an underlying question together leaves the 95% lower endpoint of knapsack minus s0le positive: +0.054 macro points at 5.155 GiB (simulation bounds +0.045 to +0.066) and +0.392 at 5.762 GiB (+0.382 to +0.403). This meets the registered falsifier. Question clustering raised the macro variance by only 8% at 5.155 GiB, mostly through msmarco rerank (3 rows per question) and kilt_popqa. The 5.155 GiB advantage remains fragile: the query-clustered lower endpoint turns negative when the RAG, ICL or SDQA family is left out."},
  {"id": "C-0064", "kind": "observation", "title": "Archive bootstrap Monte Carlo error flips 4.548 call", "status": "observed",
   "statement": "The archived 2,000-draw per-task row bootstrap of knapsack minus s0le at 4.548 GiB on Qwen3-8B reported an upper endpoint of +0.04 macro points (difference not significant). The same row bootstrap with 30,000 draws in E-0004 gives -0.028 (simulation bounds -0.048 to -0.005), meaning s0le is significantly better. The question-clustered bootstrap gives +0.032 (bounds +0.008 to +0.061). Whether the historical verdict shows a significant knapsack loss at 4.548 GiB therefore depends on the number of bootstrap draws and on the resampling unit.",
   "evidence": [{"type": "experiment", "ref": "E-0004"}], "parents": ["C-0031", "C-0023"],
   "predictions": ["A prospective verdict whose significance calls use fewer than about 10,000 bootstrap draws will show endpoint Monte Carlo error of a few hundredths of a macro point, enough to flip borderline calls."],
   "falsified_by": "A fresh 30,000-draw rerun of the exact archived row design at 4.548 GiB gives an upper endpoint above zero.",
   "source": "claude"},
  {"id": "C-0065", "kind": "observation", "title": "Repeated question rows rarely share a winner", "status": "observed",
   "statement": "In the historical Qwen3-8B verdict at 5.155 GiB, 41 question clusters contained two or more rows on which knapsack and s0le disagreed, and only 15 of them (37%) had the same arm win every disagreeing row. This is within the 25-50% expected if rows of a question were independent coin flips, so repeated rows of a question carry almost no shared preference for either configuration. msmarco rerank (104 of 123 rows disagree, split 53 to 51) and qasper together account for 57% of the question-clustered macro variance (0.097 of 0.169 squared macro points).",
   "evidence": [{"type": "experiment", "ref": "E-0004"}], "parents": ["C-0031"],
   "predictions": ["On fresh items, the per-row outcomes of high-disagreement continuous-score tasks such as msmarco rerank will be near-balanced between any two intact configurations of similar memory."],
   "falsified_by": "A fresh repeated-row panel shows a same-winner rate well above the independence expectation (for example above 70% across 40 or more clusters).",
   "source": "claude"}
]
```

[OBS:results_inbox/E-0004/results/final/per_task.json] [INFER]

## 7. New observations (seeds for S2/S3)

- **(A) The archive's significance calls carry Monte Carlo error that matters (C-0064).**
  - For the charter's rule of "no significant loss at any other budget", the prospective verdict must fix two things in its prereg: at least 30,000 bootstrap draws, and the resampling unit. [INFER]
  - This also makes the historical 4.548 GiB finding ("knapsack not significantly worse than `s0le`") less settled than the charter's table implies.
- **(B) Within-question outcomes look independent (C-0065).**
  - The per-row flips between two similar-memory configurations look like noise rather than question-level preference. [INFER]
  - This matters to C-0023 (main thread, verdict power). The fresh six-task verdict has singleton clusters in almost every task, so clustering will not cost power there. The variance is set by per-row disagreement rates. [INFER]
- **(C) msmarco rerank is a variance sink.** It contributes 33 % of the macro variance at 5.155 GiB and has no fresh items. On the historical panel it will dominate any interval. [OBS:results_inbox/E-0004/results/final/per_task.json]

## 8. Queued experiments and the most valuable next step

**Queued experiments.** This thread has none pending (`mine_pending` is empty). The queued E-0015 through E-0018 belong to T10 and T11, which work on answer-discriminating error directions and answer stability under shuffles. This result does not make any of them pointless, so I propose no cancellations.

**Next step for T03.** Close the thread. C-0031 was its only scope, and it is now resolved by an audited experiment. Further work on dependence would have low information value: clustering shifts endpoints by less than 0.04 points, and the fresh verdict is almost all singleton clusters. [INFER]

**For the main thread.** Pass two findings to the verdict design and the C-0023 power analysis (C-0023: whether paired variance and dependence keep the prospective verdict from reaching adequate power):

- **C-0064:** use at least 30,000 bootstrap draws and preregister the resampling unit.
- **C-0065:** variance comes from per-row disagreement, not from clustering.

The charter's priority is new search metrics and methods, so the freed capacity should go to threads T10, T11 and T07 rather than to more verdict-statistics diagnostics.

## Parking lot
- If someone recovers the original HELMET source IDs, a one-hour CPU check would close alternative explanation (a). It is not worth a dedicated experiment.
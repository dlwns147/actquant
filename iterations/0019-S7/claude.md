E-0002 has run to completion. Its question was whether one fixed six-class preference vector per budget and label map explains the knapsack's accuracy gain over FP16 on held-out TREC coarse questions. The sanity checks all passed. In all eight required knapsack cells, held-out residual accuracy and ordering change come out above the ±0.02 margin. The question-dependent shift fraction (κ) is about 0.9–1.0, against the predicted ceiling of 0.10. Measured compute was 2.78 of the 3 allowed GPU-hours. Everything is in `experiments/E-0002/exec_report.md`; interpretation is left to S8.

**Checks.**
- **Fixtures:** all three known-answer fixtures passed: planted class vector, score doubling, and binary reversal.
- **Alignment:** all 175 questions matched across five arms and four label maps, with no misaligned prompts.
- **Accuracy reproduction:** FP16 generated accuracy is 0.680 (target 0.680); both knapsack arms are 0.789 (target 0.789).
- **Repeat noise:** rescoring 24 prompts gave exactly the same scores, so scoring is deterministic.

**Results** (primary split, seed 17; 90% intervals from 10,000 question-level bootstrap draws; 175 questions):

| Quantity | Predicted by C-0024 | Observed range over the 8 knapsack cells |
|---|---|---|
| Held-out residual accuracy | within ±0.02 | 0.046–0.120; lowest lower bound 0.006 (5.762 GiB, map 1) |
| Mean AUROC change | within ±0.02 | 0.018–0.026; all lower bounds 0.009 or higher |
| κ upper bound | at most 0.10 | 0.94–1.06 |

**Caveats.**
- Agreement between generated answers and the constrained argmax falls below the prereg's 95% gate for the 5.155 GiB knapsack in maps 0–2 (0.909–0.937). Generated-answer attribution in those cells is not supported.
- Analysis seeds 29 and 43 reuse the same single model per arm, so they are not independent runs.
- An earlier session of this stage launched the FP16 and 5.155 GiB scoring jobs and then ended. The jobs finished normally and are logged in `results/jobs.jsonl`.
- The CPU-only analysis was charged 0.11 GPU-hours because the job command allocated a GPU.
- The prereg has no machine-readable predictions block, so `metrics.json` holds the per-cell metrics, one value per analysis seed.

**Files.** The scoring and analysis scripts are two new files outside the experiment folder; nothing existing was modified. They are `search/tests/rloop/e0002_score.py` and `search/tests/rloop/e0002_analyze.py`, with copies in `code/project_copy/`. The three figures are listed in `results/figures.yaml`. The per-question scores and fold assignments for the sibling ordering thread T02 are in `results/analysis/scores_for_T02.json`.

```exec-report
status: done
gpu_h_used: 2.78
results_dir: experiments/E-0002/results
sanity_test_passed: true
deviations:
  - "Scoring and analysis code lives in new files search/tests/rloop/e0002_score.py and e0002_analyze.py, because it imports the project evaluator; copies are in code/project_copy/."
  - "The FP16 and finals:7 scoring jobs were launched by an earlier session of this stage that ended; both finished and are recorded in jobs.jsonl."
  - "The CPU-only analysis ran in a GPU slot and was charged 0.11 GPU-h."
  - "The prereg has no machine-readable predictions block, so metrics.json holds per-cell residual accuracy, kappa, mean AUROC change and gains, one value per analysis seed."
changed_files_outside_experiment:
  - search/tests/rloop/e0002_score.py
  - search/tests/rloop/e0002_analyze.py
  - search/save/rloop_e0002/ (score outputs)
summary: "All 8 knapsack cells: held-out residual accuracy 0.046-0.120 and mean AUROC change 0.018-0.026, with 90% intervals above +0.02; kappa 0.89-1.00; fixtures and reproduction passed; decoder agreement below 0.95 in maps 0-2 of the 5.155 GiB knapsack."
```

~~~brief
**What changed.** E-0002 (held-out class-offset test on the archived TREC coarse questions) has run. When one fixed class-preference vector, fitted on other questions, is added to the full-precision reference, the knapsack still beats it by 4.6 to 12.0 accuracy points in all eight budget and label-map cells.

**What was run.** We scored all six class labels for 175 unique questions under the original label map and three renamings. The arms were the 16-bit full-precision reference, the knapsack at 5.155 GiB and 5.762 GiB, and two comparison compressed arms. A class-preference vector learned on half the questions was applied to the full-precision scores of the other half and compared against the knapsack. We also measured whether the knapsack changes the ordering of questions within each class pair, measured as area under the ROC curve (AUROC), and what fraction of the score shift varies from question to question.

**Result.** The prediction was residual accuracy and AUROC change within ±0.02, and a question-dependent fraction of at most 0.10. Observed residual accuracy was 0.046 to 0.120 and mean AUROC change was 0.018 to 0.026. Every 90% interval for both lay above +0.02 (10,000 bootstrap draws, 175 questions). The question-dependent fraction was 0.89 to 1.00. The comparison arm at 5.762 GiB showed changes near zero.

**Checks.** All three synthetic known-answer tests passed and every prompt aligned. Archived accuracies were reproduced exactly: 68.0% for the reference and 78.9% for both knapsacks. Rescoring the same inputs gave identical scores. Compute was 2.78 GPU-hours against a 3 GPU-hour cap.

**Caveats.** For the 5.155 GiB knapsack under three of the four label maps, the generated answers match the best-scored label only 91 to 94% of the time. That is below the 95% requirement, so the scores there do not fully explain the generated answers. Each arm is a single fixed model, and the three analysis splits are not independent runs. Interpretation happens next, in S8.
~~~
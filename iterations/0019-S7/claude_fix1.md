I've fixed all four blocking issues from audit round 0. While reconstructing the job history I also found a compute overrun: actual use was about **3.57 GPU-hours, over the 3 GPU-hour cap**. Round 0 had reported 2.78. Everything this round was CPU-only, run through the job command at 0 GPU-hours. I'm confident in the numbers below; interpretation is left to S8.

## What was fixed

**1. Overstated margin summaries.** All summaries are rewritten from the saved intervals in `cells.json`. A per-seed, per-cell classification is in `results/analysis/margin_classification.json`.

| Quantity (primary split, 8 knapsack cells) | Corrected result |
|---|---|
| Held-out residual accuracy | 6 of 8 intervals lie above +0.02. Two cross it: 5.762 GiB map 1 [0.006, 0.086] and map 3 [0.017, 0.103]. |
| Mean AUROC change | All 8 intervals lie above 0 (lower bounds 0.009–0.016). All 8 cross +0.02, so none is above it and none is within ±0.02. |
| κ (question-dependent shift fraction) | Every lower bound is above 0.10 (0.861 or higher). √κ gives the same classification everywhere. |

The other two analysis seeds change only how the questions are split into folds:
- Seed 29: 7 of 8 residual-accuracy intervals lie above +0.02.
- Seed 43: 6 of 8 lie above +0.02.

**2. Job provenance.**
- All runtime logs are present.
- `job_accounting.json` gives a disposition for every submission script, based on queue snapshots recorded at the time.
- **Requeue:** the FP16 scoring job (1701208) was requeued by the scheduler around 04:04. Its first run (about 0.79 GPU-hours) was never recorded, because the requeue erased its log and scheduler accounting (`sacct`) is not permitted for this user.
- **03:15:20 script:** the unmatched duplicate of the `finals:13` scoring job never ran.
- **Fixtures-only script:** cancelled before it started.
- **Score files:** each one is traced to the job that wrote it. The split of the combined `s0le` file was checked record by record.

**3. Decoder check.**
- The archived generator and the new scorer build the renamed prompts with identical code.
- Where the archive kept per-label log-probabilities (63–68 questions per arm and map), they match the new scores exactly: maximum difference 0.0 in all 20 arm–map cells.
- Mapped gold labels and correctness flags agree everywhere.
- The archived records are now included in `results/archived_inputs/`.
- The 5.155 GiB knapsack still fails the 95% generated-vs-constrained agreement gate on maps 0–2 (0.909–0.937), so only score-based results apply there.

**4. Optimal constant-offset ceiling.** This is the best constrained accuracy any constant class offset can reach on the same 175 questions, using their gold labels. It is solved exactly or bracketed within 1–3 questions.
- FP16 ceiling: 0.731–0.749 across maps, against raw FP16 accuracy of 0.680–0.720.
- Knapsack raw accuracy minus that ceiling: 0.017 to 0.063, as point estimates without intervals. The smallest is 0.017 at 5.762 GiB map 1.
- A held-out version (offsets fitted on one fold, applied to the other) is reported separately and flagged as unstable.

I also addressed the non-blocking items: the corrected 70.5% labelling, bfloat16 dtype, the question-dependent renaming rule, the original-map-only noise scope, and a list of changed project files.

```exec-report
status: done
gpu_h_used: 3.57
results_dir: experiments/E-0002/results
sanity_test_passed: true
deviations:
  - "GPU cap exceeded: about 3.57 GPU-h against a 3 GPU-h cap. FP16 scoring job 1701208 was requeued by the scheduler; its first allocation (03:16-04:04 on n86, 0.79 GPU-h) was not recorded, because the requeue truncated the log and sacct is not permitted. The jobs.jsonl total of 2.78 GPU-h is missing that allocation."
  - "Renamed maps 1-3 are question-dependent cyclic rotations (shift 1 + ((k-1)+i) mod 5), not single fixed permutations across questions. Offsets fitted in maps 1-3 are preferences over label strings averaged over those permutations."
  - "Repeat noise was measured on the original map only (24 prompts); the noise tolerance for maps 1-3 is extrapolated."
  - "No fixture run or timed extrapolation was recorded before full scoring. A one-item smoke job (11 s per question) passed, and the fixtures were validated with the later analysis."
  - "Scoring and analysis code lives in new project files search/tests/rloop/e0002_score.py and e0002_analyze.py, with copies in code/project_copy/. The audit-fix supplement is code/e0002_fix1.py."
  - "The round-0 CPU analysis ran in a GPU slot (0.106 GPU-h). One audit-fix CPU job (1702952, 0 GPUs) was cancelled after 74 s and rerun."
  - "The reference arm called FP16 actually runs in bfloat16."
  - "The prereg has no machine-readable predictions block; metrics.json holds per-cell metrics, one value per analysis seed."
changed_files_outside_experiment:
  - search/tests/rloop/e0002_score.py
  - search/tests/rloop/e0002_analyze.py
  - search/save/rloop_e0002/ (score outputs)
summary: "Primary knapsack cells: residual accuracy above +0.02 in 6 of 8 (5.762 GiB maps 1 and 3 cross); mean AUROC change above 0 but crossing +0.02 in all 8; kappa lower bounds above 0.10. Archived inputs verified identical; FP16 optimal-offset ceiling 0.731-0.749; decoder gate fails for 5.155 GiB maps 0-2; true compute about 3.57 GPU-h (cap 3)."
```

~~~brief
**What changed.** E-0002 (the held-out class-offset test on archived TREC coarse questions) has corrected summaries after audit, plus three new checks. The first report had overstated how clearly the results exceed the ±0.02 margins, and its compute total was too low.

**What was run.**
- **Original experiment.** We scored all six class labels for 175 questions under the original label map and three renamings. There were five arms: the full-precision reference, the knapsack allocation at 5.155 and 5.762 GiB, and two comparison compressed arms. A class-preference vector learned on half the questions was added to the reference's scores on the other half, and the result was compared with the knapsack.
- **This round.** No new model runs, only CPU analysis of the saved scores. It:
  - verified that the archived generated answers came from the same prompts as the new scores;
  - computed the best accuracy any constant class preference could give the reference if chosen with knowledge of the gold labels;
  - reconstructed the compute record.

**Result.** Each item below is tested by an experiment and reported with 90% intervals from 10,000 question-level bootstrap draws over 175 questions, using one model per arm.
- **Prediction.** If constant preferences explain the gain, residual accuracy and change in ordering quality should both lie within ±0.02, and the question-dependent share of the score shift should be at most 0.10.
- **Residual accuracy.** It is clearly above +0.02 (2 percentage points) in 6 of 8 knapsack cells. In the other two (5.762 GiB, label maps 1 and 3) the interval includes +0.02, with lower bounds of 0.006 and 0.017.
- **Ordering quality.** Ordering is measured as area under the ROC curve (AUROC). Its change is above zero in all 8 cells (0.018 to 0.026), but every interval includes +0.02.
- **Question-dependent share.** It is 0.89 to 1.00, with every lower bound far above 0.10.
- **Best-case constant offset.** Chosen with knowledge of the gold labels, it raises the reference's constrained accuracy from 0.68–0.72 to at most 0.73–0.75. The knapsack's constrained accuracy exceeds that ceiling by 0.017 to 0.063. These are point estimates with no intervals.

**Checks.**
- The synthetic known-answer tests passed, and every prompt aligned.
- Where the archive kept per-label log-probabilities, they match the new scores exactly. The renamed prompts are therefore the same inputs.
- The 5.155 GiB knapsack's generated answers match its best-scored label only 91–94% of the time on maps 0–2. That is below the 95% requirement, so only the score results apply there.

**Caveats.**
- **Compute.** True use was about 3.57 GPU-hours, over the 3 GPU-hour cap. A scheduler requeue of the reference scoring job went unrecorded, and the overrun was found only during this audit.
- **Renamings.** They vary from question to question, so preferences fitted under renamed maps are averaged over different permutations. If one fixed permutation across all questions was intended, that comparison was not measured.
- **Noise.** It was measured only on the original map.
- **Splits.** The three analysis splits reuse one model per arm, so they are not independent runs.
- **Ceiling.** The best-case offset ceiling is computed on the same questions it is evaluated on, so it is optimistic.
~~~
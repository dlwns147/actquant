E-0014 is done: no task family supports C-0041, and its falsifier is not met. The main limit is coverage: there is no FP16 generation run on HELMET-200 in the archive, only one on HELMET-50. That leaves most HELMET tasks with few or no aligned rows, so the HELMET part of the analysis is thin. All known-answer checks passed. It used 0 GPU-hours (CPU only).

- **How it ran:** one smoke run (200 bootstrap replicates) and one full run (10,000), on CPU through the job command.
- **Coverage gap:** the only stored A100 FP16 HELMET outputs are the HELMET-50 run in `axis_impact`. Joined to the HELMET-200 rows by prompt hash, it leaves:
  - json_kv: 50 rows;
  - kilt_popqa: 10;
  - kilt_triviaqa: 2;
  - TREC coarse: 2;
  - kilt_nq, kilt_hotpotqa, TREC fine, banking77, clinic150: 0.

  LongBench-16K is complete for all three arms. Only LongBench trec is binary-scored there; the other LongBench tasks are graded, so Few-shot is the only LongBench family in the test.
- **Extra frame, not in the prereg:** I added the HELMET-50 runs of all three arms (complete triples, 50 items per task) as a separately labelled sensitivity analysis. `metrics.json` uses the primary frame only.
- **C-0047:** its falsifier condition is formally met in the primary frame. It is not met in the HELMET-50 frame, and the primary-frame HELMET families behind it are nearly empty.
- **C-0048 not run:** no full-label FP16 scores are stored anywhere. E-0002's FP16 file is still empty, and the rename-probe files keep only some labels. Both C-0048 metrics are `null` in `metrics.json`.
- **Script fix:** the smoke run showed that percentile bounds next to ±∞ came out as NaN. I switched to non-interpolating percentiles before the full run.

```exec-report
status: done
gpu_h_used: 0.0
results_dir: experiments/E-0014/results
sanity_test_passed: true
deviations:
  - "No FP16 HELMET-200 run exists; the primary frame uses only HELMET-200 rows hash-matched to the A100 FP16 HELMET-50 run (kilt_nq, kilt_hotpotqa, TREC fine, banking77 and clinic150 have 0 rows; the ICL family is not eligible) plus complete LongBench-16K."
  - "Added a HELMET-50 sensitivity frame (complete triples of all three arms, A100), reported separately and not used for metrics.json."
  - "C-0048 secondary analysis disabled: no stored full-label FP16 scores; both C-0048 metrics are null."
  - "KA4 (second FP16 pass) only possible across hardware (H200, A5000); reported, not gated."
  - "The smoke-run wrapper hit the 10-minute tool limit while its SLURM job continued; the full run has a normal job record."
changed_files_outside_experiment:
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/e0014_exclusive_wins.py (new file)
  - /login2-data/leesangjun/SJ/actquant/search/PROJECT.md (one dated pointer line added, per directive)
summary: "No eligible family has positive bounds for fraction, count and correction at both 5.155 and 5.762 GiB; the C-0041 falsifier is not met; the C-0047 falsifier is met in the primary frame on near-empty HELMET families but not in the HELMET-50 frame; C-0048 not computable."
```

~~~brief
**What changed.** E-0014 (splitting the knapsack's and s0le's exclusive wins by whether the uncompressed FP16 model was right) ran on CPU. No task family showed the knapsack gaining specifically on FP16-wrong items at both 5.155 and 5.762 GiB, and the registered refutation was not met either. We also learned that the archive has no FP16 generation run on the HELMET-200 panel, only on HELMET-50.

**What was run.** For each item, the knapsack and s0le (the allocation picked by the prose-fidelity score) were compared, and each item that only one of them answered correctly was labelled by FP16 correctness. The knapsack-minus-s0le score was then split into a part from FP16-wrong items ("correction") and a part from FP16-correct items ("preservation"). Intervals come from a joint 10,000-draw bootstrap over deduplicated question clusters, Bonferroni-corrected.
- Main analysis: the preregistered panel, restricted to rows with an aligned FP16 output.
- Sensitivity analysis: the complete HELMET-50 runs of all three models, plus LongBench-16K.

**Result.** Scores are archived single runs; brackets are simultaneous 95% bounds; units are percentage points of the task score.
- **Few-shot (LongBench trec, 200 questions):**
  - 5.155 GiB: correction −1.0 [−4.5, +2.0], preservation −0.5 [−4.5, +3.0].
  - 5.762 GiB: correction +0.5 [−2.0, +3.5], preservation −0.5 [−2.5, 0.0].
- **HELMET-50 sensitivity analysis:**
  - Retrieval QA (RAG): correction +1.0 [−2.5, +5.0] at 5.155 and +1.5 [−1.5, +5.5] at 5.762.
  - In-context classification without TREC coarse (ICL): correction −2.7 [−7.4, 0.0] at 5.155 and +0.7 [−4.1, +5.5] at 5.762.
- **FP16-wrong share of exclusive wins:** every interval is unbounded, because exclusive wins are too few (often zero for one model).
- **Registered counts:** families supporting compression-corrects-FP16 (C-0041): 0, where the prediction was at least 1. Families supporting preservation (C-0047): 0. The C-0047 refutation condition is met in the main analysis, but only through near-empty HELMET families. It is not met in HELMET-50.
- **TREC coarse (descriptive only, HELMET-50, 50 questions):** all 5 of the knapsack's exclusive wins at 5.155 GiB, and 5 of 6 at 5.762 GiB, are items FP16 got wrong. s0le has 0 and 1 exclusive wins. Correction is +10 points at both budgets.

**Checks.** All known-answer tests passed:
- the four-item fixture, including reversed signs when the model names are swapped;
- correction plus preservation equalling the official score difference on every task and budget;
- TREC coarse totals matching the stored totals;
- the synthetic margin fixture.

A second FP16 pass exists only on other hardware (H200, A5000). It disagrees with the A100 pass on many LongBench answers (for example 48 of 200 trec answers on H200), so it was reported, not used as a gate.

The deviations from the preregistration:
- the HELMET-200 analysis is restricted to rows that have an FP16 output;
- the HELMET-50 analysis was added;
- the margin analysis for symmetric flipping (C-0048) could not run, because no complete FP16 scores over all labels are stored.

**Caveats.**
- In the main analysis, most HELMET tasks have 0 to 10 aligned questions, so the HELMET families say almost nothing.
- Exclusive wins number only 0 to 6 per task, so the FP16-wrong share is unresolved everywhere.
- An FP16 run on HELMET-200 (estimated 4–8 A100 GPU-hours, never measured) is the cheapest way to fill the gap. The full-label scores from the E-0002 FP16 run, once it finishes, would enable the margin analysis.
~~~
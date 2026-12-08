The extra re-run into `results/final/` has now finished and has its own measured record in `jobs.jsonl`: job `20261203-034046_e8bda6`, exit code 0, about 16 CPU-minutes, 0 GPU-hours. Its numbers match the fix run exactly, so the results, exec-report block and brief I gave above stand unchanged.

<!-- rloop: format repair -->
```exec-report
status: done
gpu_h_used: 0.0
results_dir: experiments/E-0004/results/final
sanity_test_passed: true
deviations: []
changed_files_outside_experiment: []
summary: "Re-run into results/final (job 20261203-034046_e8bda6, exit 0, ~16 CPU-min, 0 GPU-h) matches the fix run's numbers exactly; earlier conclusions unchanged."
```

<!-- rloop: format repair -->
~~~brief
**What changed.** The E-0004 re-run into `results/final/` (job 20261203-034046_e8bda6, exit 0, about 16 CPU-minutes, 0 GPU-hours) now has its own record in `jobs.jsonl`. It reproduced the fix run's numbers exactly. Under question-clustered resampling, the 95% lower bound of the knapsack minus `s0le` stays positive: +0.054 macro points at 5.155 GiB and +0.392 at 5.762 GiB.

**What was run.** This was a CPU-only re-analysis of the stored Qwen3-8B 16K outputs of the knapsack and `s0le` configurations on HELMET-200 and LongBench-16K. No new model inference was run. First, the archived `power_read.py` intervals were replayed. Then the knapsack-minus-`s0le` 8-family macro difference was bootstrapped under several resampling schemes. The archive-style row scheme was compared against these:
- a row control stratified by task and shared-question group;
- the preregistered scheme, which resamples every row of one question together across tasks and benchmarks;
- the same question scheme with HELMET and LongBench kept as separate sampling frames;
- a scheme that groups LongBench rows by source document.

Each scheme used 3 seeds (17, 31, 53) × 10,000 replicates.

**Result.** At 5.155 GiB the point estimate is +0.867 points. The archived interval [+0.11, +1.60] becomes [+0.054, +1.660] under question resampling, with simulation-error bounds on the lower end of [+0.045, +0.066]. The other schemes give these lower ends:
- row scheme: +0.091
- row control: +0.089
- separate frames: +0.058
- source-document grouping: +0.066

At 5.762 GiB the estimate is +1.056, with a question-resampled interval of [+0.392, +1.723] and simulation-error bounds of [+0.382, +0.403]. The prereg prediction under test (C-0031) said the 5.155 GiB question-resampled interval would include zero. It does not. Positive lower bounds at both target budgets are the outcome the prereg lists as the falsifier. Whether that refutes the claim is left to S8.

There are 143 questions shared across tasks: 138 TREC questions shared among TREC coarse, TREC fine and LongBench TREC, plus 5 TriviaQA questions. In the leave-one-family-out check at 5.155 GiB, the question-resampled interval includes zero when RAG, ICL or SDQA is dropped.

**Checks.**
- All preregistered known-answer tests passed: singleton equality, duplicate invariance, a width ratio of 0.706 against 0.707 expected, an exact cross-task covariance of 1/18, and fixed per-task counts in the row control.
- All 8 archived estimates and intervals were reproduced to two decimals.
- The raw inventory covered 452 files with 0 unscored or unparseable rows.
- No unpaired rows, inconsistent duplicates or excluded pairs at any budget.
- Key provenance checks passed: 113 cross-benchmark matches, all exact raw-text matches with none ambiguous, and 1 merge in LongBench TriviaQA.
- The final exec-report lists no prereg deviations.

**Caveats.**
- The gold-answer log-prob audit was not done, because the stored logits do not cover the discordant pairs. The prereg allows verified scored pairs to stand without them.
- The HELMET question keys come from the E-0001 inventory cluster map. They were checked against source provenance but not independently re-derived.
- Bootstrap draws are shared across budgets, so the row-scheme numbers differ slightly from the archive's 2,000-draw values. The exact replay matches.
- The margin at 5.155 GiB is small: its lower end is about +0.05, against a simulation error of ±0.01.
- The results have not yet passed audit or been recorded in the knowledge ledger.
~~~

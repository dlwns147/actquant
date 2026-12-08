The known-answer test passed, and the full census is now running as a detached CPU Slurm job. There are no census results yet.

- **Known-answer test:** this was the sanity job. I put 5 fake splices and 5 fake "correct earlier, then hit the cap" answers into a copy of the `knap7` file, plus 5 clean controls. All 10 fakes were caught, each fake splice pointed to the right other record, and none of the controls was flagged. Details are in `results/sanity/sanity_result.json`.
- **Census job:** it is running on all 42 E-0022 files (40 band draws plus `knap7` and `knap13`), and its log is `results/jobs/20261204-123155_fcc9bc_e0029_census.log`.
- **Missing compute record:** I ran the sanity job in the foreground, and my wait timed out after 10 minutes while the job was still in its cleanup step. The job itself finished, but the engine may not have recorded its measured compute (CPU only, 0 GPU-hours).
- **Changed file outside the experiment folder:** the new script `search/tests/rloop/e0029_census.py`. A copy is in `code/`, and the tokenizer files are copied into `configs/qwen3_8b_tokenizer/`.

```exec-report
status: running
gpu_h_used: 0.0
results_dir: experiments/E-0029/results
sanity_test_passed: true
infeasible: false
deviations: ["Known-answer sanity job's foreground wrapper hit the 10-min tool timeout while the job was in container cleanup (the job itself finished and printed SANITY PASS); its measured record in jobs.jsonl may be missing (CPU-only, 0 GPU-h)."]
changed_files_outside_experiment: ["search/tests/rloop/e0029_census.py (new)"]
summary: "Known-answer test passed (5/5 splices, 5/5 early-correct, 0/5 controls flagged); full 42-file CPU census job started detached."
```

~~~brief
**What changed.** The census code for E-0029 (archive count of lookup splices and of early-correct answers that hit the response cap) passed its known-answer test. The full count over the stored E-0022 outputs is now running.
**What was run.** A CPU-only script rebuilds every prompt and checks it against its stored hash. It then looks at each failed key-value lookup answer for a splice: the answer starts with the first 8 characters of the correct value and ends with text that appears in only one other record. For each wrong answer that hit the response cap, it re-scores three shorter versions: up to the first newline, the first sentence end, and the first 32 tokens. The random-allocation draws are counted the same way as the knapsack baseline.
**Result.** No census numbers yet; the job is still running. The prereg predicts that both counts are above 0 for the draws.
**Checks.** Known-answer test passed: all 5 fake splices were caught (each with the right other record), all 5 fake early-correct cap hits were caught, and none of the 5 clean controls was flagged. One deviation: the measured compute record of the sanity job may be missing because my foreground wait timed out (CPU only, 0 GPU-hours).
**Caveats.** The fake early-correct cases had to use the intent-label tasks, which score by exact match. The lookup and question-answering tasks score by whether the right answer appears anywhere in the output, so cutting an output short almost never turns a wrong answer into a right one. The census measures this monotonicity directly.
~~~
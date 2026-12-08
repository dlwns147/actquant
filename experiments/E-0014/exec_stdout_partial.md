The full 10,000-replicate run of E-0014 failed the first time, so I fixed the cause and restarted it. It is running now, so there are no results yet. E-0014 asks whether the knapsack's exclusive wins over the s0le allocation are mostly on items that FP16 got wrong.

- **Why it failed:** the job (SLURM 1711283) stopped after 952 s with a `FileNotFoundError`. The script needs three snapshot files of the decoding code from commit b6866a6. They were written in the earlier attempt, but the engine restart moved them into `attempts/attempt-1/`.
- **Fix:** I copied the three files back to `results/provenance/`. I checked both `.py` snapshots byte for byte against `git show b6866a6`, and they match. No code changed. The failed run's partial output is kept in `results/failed_full_r1_missing_provenance/`.
- **Rerun:** job `20261203-191920_601214_cpu_job` (SLURM 1711520), CPU only. It got past the step that failed and confirmed the decoding code matches HEAD. The same run took about 55 minutes before.
- **Report:** `exec_report.md` now describes the failure, the fix, and the copied files as deviation 5.

```exec-report
status: running
gpu_h_used: 0.0
results_dir: experiments/E-0014/results
sanity_test_passed: true
infeasible: false
deviations:
  - "No FP16 HELMET-200 run exists; the primary frame uses HELMET-200 rows hash-matched to the A100 FP16 HELMET-50 run plus complete LongBench-16K."
  - "Added a HELMET-50 sensitivity frame (complete triples of all three arms, A100), reported separately and not used for metrics.json."
  - "KA4 (second same-hardware FP16 pass) unassessed; only cross-hardware comparison possible."
  - "Rule 6a: 200-replicate smoke run results/smoke_r1 reused from attempts/attempt-1 (job 20261203-062232_35d2ac, rc 0, complete log); full run rerun because its job had no jobs.jsonl record."
  - "First full rerun (SLURM 1711283) failed with FileNotFoundError because the frozen provenance inputs had been moved to attempts/attempt-1/results/provenance; they were copied back to results/provenance (verified byte-identical to git b6866a6) and the full run was restarted unchanged as SLURM 1711520."
changed_files_outside_experiment: []
summary: "First full run failed on missing provenance inputs (moved by engine restart); inputs restored and verified against git b6866a6; 10,000-replicate full run restarted detached as SLURM 1711520 (CPU only)."
```

~~~brief
**What changed.** Nothing new is known about the result yet. The full run of E-0014 failed on its first try because three input files were missing. They were restored and the run was restarted. E-0014 splits the knapsack's exclusive wins over the s0le allocation by whether the full-precision FP16 model answered the item correctly.
**What was run.** The 10,000-draw full run (CPU only) stopped after about 16 minutes. It could not find its saved copies of the answer-decoding code from commit b6866a6. The earlier attempt had written them, but the engine restart moved them to the archive folder. They were copied back, checked byte for byte against the git commit (they match exactly), and the unchanged run was restarted.
**Result.** None yet. The restarted run has passed the step that failed before. It confirmed that the decoding code used is identical to the committed version. The same run took about 55 minutes last time.
**Checks.** In the reused 200-draw trial run, every known-answer test with a defined check passed. The same-hardware repeat check still cannot be run, because no second FP16 run on the same GPU type exists.
**Caveats.** As before, there is no FP16 run on the 200-item HELMET panel, so most HELMET tasks in the main analysis have few or no aligned questions. The restored input files are listed as a deviation from the preregistration. The failed run's partial output is kept separately.
~~~
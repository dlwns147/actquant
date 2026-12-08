I fixed the provenance gaps from the round-1 audit, which was its only blocking issue. This round changed records only: no analysis, simulation or result changed. The best estimate of GPU compute is still **0.19 L40S GPU-hours**. A new upper bound of **0.42 GPU-hours** now covers the parts that can't be measured. I'm confident in the cancellation evidence because it is the verbatim cluster output from the time, not reconstructed from missing files. While tracing it I found a gap the audit didn't mention: the smoke test was requeued once, and its first attempt left no log.

## What the audit asked for, and what was done

**1. Runtime logs.** All 30 SLURM output files that exist are in `results/jobs/`, including those for design job 1701667 and smoke job 1701694. Each is listed with its sha256 and its start/end time markers in `results/provenance/log_manifest.json`. The nine discovery jobs (1702224–1702232) have submission scripts but no logs, because they never started (point 3). There are no other logs: the cluster wrapper script is run with `bash`, not `sbatch`, so its own output setting never applies.

**2. Recovered rows for the two jobs missing from the job ledger.** I appended two rows to `results/jobs.jsonl`, written by `code/e0009_recover_rows.py`:
- design job 1701667: 1,255 s, CPU only;
- smoke job 1701694: 687 s on 1 GPU, 0.190833 GPU-hours.

Each row is marked `"recovered": true`, with the script that wrote it, the time and the basis. The exit code is set to null and the exit state to "unknown", because the job scripts never printed an exit code. The 37 original rows are byte-identical to before (hash checked against a saved copy), and running the script a second time adds nothing.

**3. Evidence that the nine discovery jobs were cancelled before starting.** The cluster can't confirm this any more: `sacct` is root-only, and `scontrol` returns "Invalid job id" for all 12 relevant jobs. That output is saved in `results/provenance/slurm_query.txt`. The remaining record is the round-0 executor's own session transcript, which captured the queue commands and their output word for word:
- At 04:42:25 KST, 11 s after submission, `squeue` listed all nine jobs as PENDING. The names match the ledger rows one to one.
- At 04:42:31 KST, `scancel` was run on all nine, and an immediate `squeue` showed none of them left.

`code/e0009_evidence.py` copies these excerpts into `results/provenance/transcript_excerpts.jsonl`, with the transcript's hash, line numbers and timestamps. The exit code of 0 the wrapper recorded for these jobs belongs to `sbatch --wait`, not to the jobs, and is now labelled that way.

**4. A missing log no longer counts as "never started".** `code/e0009_provenance.py` now marks a job as started only if its log has a start marker. It marks a job as not started only if there is a PENDING observation followed by a cancel and no log. Any other job is marked unknown. Each job's allocation time is reported as measured, as a point estimate with an upper bound, or as unknown.

**5. A gap the audit didn't flag.** At 04:09:30 KST the queue showed the smoke job finishing on node n86 with 0:00 elapsed and no log yet. By 04:19:44 it was queued again. The surviving log covers only the second attempt (04:37:35–04:49:02). The first attempt's time is unknown, at most 552 s (0.153 GPU-hours), and is counted only in the upper bound.

## GPU totals

| Measure | GPU-hours | What it contains |
|---|---|---|
| Point estimate | 0.191 | The measured smoke attempt only |
| Upper bound | 0.420 | Point estimate + 0.153 for the first smoke attempt + about 0.008 per discovery job for the 30 s window between the last PENDING observation and the wrapper's return |
| Job ledger sum | 0.296 | The recovered smoke row + 0.105 of queue time the wrapper logged for the cancelled discovery jobs; between the point estimate and the upper bound |

No GPU job has an allocation time that is unknown and also unbounded. The cap was 64 GPU-hours.

The round-2 commands are in `code/run_round2.sh`. They are short local bookkeeping scripts, so I ran them directly instead of through the job command. Round 2 changed no files outside the experiment directory; it only read the earlier session transcripts. I also updated `exec_report.md`, adding a section for the round-1 audit and replacing the old compute section.

```exec-report
status: done
gpu_h_used: 0.19
results_dir: experiments/E-0009/results
sanity_test_passed: true
deviations:
  - "Stopped at the sensitivity gate before GPU scoring (prereg rule: structural failure goes back to design); no discovery or hold-out responses, no s0le crossing inspection."
  - "Cutoff set reduced to 3 bits only, as forced by the below/at/above support rule with widths {2,3,4}; a nonempty model requires a strictly positive full-data coefficient."
  - "Known-answer 'threshold win' redefined as beating both controls (both point gains > 0 or both simultaneous lower bounds > 0); the two-module max case uses a pair with a unique discovery crossing pattern."
  - "Simulation uses 100 runs per cell (round 0: 24) and adds a 40 pp knee cell; noise scales are assumptions; joint four-bound success was not simulated."
  - "Smoke test not rerun after the stop-token fix; K/V group size fixed at 128; Bonferroni percentile intervals; design reads the s0le allocation only for a non-identity check."
  - "Round 2: two recovered rows (design 1701667, smoke 1701694; rc null, exit state unknown) appended to jobs.jsonl with the original 37 rows unchanged; ledger sums to 0.296 GPU-h (includes 0.105 GPU-h of queue time for nine discovery jobs cancelled while pending)."
  - "Round 2: smoke job 1701694 was requeued once; its first attempt's allocation is unknown (at most 552 s = 0.153 GPU-h) and appears only in the 0.420 GPU-h upper bound."
  - "Round 2 provenance scripts are local bookkeeping and were not run through the job command."
changed_files_outside_experiment:
  - search/tests/rloop/e0009_lib.py
  - search/tests/rloop/e0009_sim.py
  - search/tests/rloop/e0009_known.py
  - search/tests/rloop/e0009_fit.py
  - search/tests/rloop/e0009_eval.py
  - search/tests/rloop/e0009_probe.py
  - search/tests/rloop/e0009_design.py
summary: "Round 2 (provenance only): recovered ledger rows for jobs 1701667 and 1701694, verbatim squeue/scancel evidence that the nine discovery jobs were cancelled while pending, a requeued first smoke attempt found; GPU 0.191 h point, 0.420 h upper bound; scientific results unchanged (sensitivity gate failed, no GPU scoring)."
```

~~~brief
**What changed.** The compute records for E-0009 (the test of whether crossing a per-module precision cutoff predicts wrong answers at a fixed memory budget) are now complete. The best estimate is still 0.19 GPU-hours on L40S GPUs, and a new upper bound of 0.42 GPU-hours covers the parts that cannot be measured. The scientific results did not change. Under the preregistered sensitivity check, no planted cutoff effect of up to 40 percentage points of extra wrong answers reached 80 % detection power at either budget, so no model answers were collected.

**What was run.** Only record-keeping scripts on CPU, taking seconds; no experiment was run. Two jobs had run without a row in the job ledger: the second design job (1701667) and the GPU smoke test (1701694). Each now has a row marked as recovered, with exit code and exit state recorded as unknown. The 37 existing rows are unchanged. The cluster's own accounting is no longer readable: the accounting tool is restricted to administrators, and the job ids have expired. So the evidence for the nine discovery GPU jobs comes from the earlier executor session's verbatim queue output. All nine were listed as waiting in the queue 11 seconds after submission, were cancelled 6 seconds later, and were gone from the queue right after.

**Result.** GPU use, best estimate: 0.191 GPU-hours, all from the measured smoke test. Upper bound: 0.420 GPU-hours. This adds 0.153 for an earlier smoke-test attempt the cluster restarted, and about 0.008 per discovery job for a 30-second window in which a cancelled job could in principle have started. The job ledger itself sums to 0.296 GPU-hours, because it still holds 0.105 GPU-hours of queue waiting time for the cancelled jobs. All three figures are far below the 64 GPU-hour cap.

**Checks.** The recovered rows appear only once even if the script is rerun, and the original ledger lines are byte-identical to a saved copy. Each piece of queue evidence is stored with the source transcript's hash, line numbers and timestamps. The earlier known-answer checks and sensitivity results were not rerun or changed.

**Caveats.** Exit codes for the design and smoke jobs are unknown, because the job scripts never printed them; both logs end normally with no error trace. The cluster restarted the smoke test once, and the time used by its first attempt is unknown, at most 0.153 GPU-hours. That the discovery jobs never started rests on the earlier executor session's own captured queue output, not on cluster accounting, which can no longer be read.
~~~
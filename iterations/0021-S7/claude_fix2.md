I fixed both blocking issues from the round-1 audit. No new GPU work was needed. The experiment is still stopped at the preregistered feasibility gate. Its outcome is unchanged: the seed-0 replay does not reproduce the archived round-1 candidates, and the records cannot show that the work fits in the 64 GPU-h cap.

## Blocking issue 1: execution logs missing from the audit package
All five `.log` files have been in `experiments/E-0003/results/jobs/` since the runs. The auditor's package simply didn't include files with that extension. To make them inspectable:
- **Text copies.** Each log is copied byte-for-byte to `results/logs_text/<name>.log.txt`.
- **Embedded in JSON.** Each log's full text is also embedded as `log_text` in `results/provenance.json`, a file the auditor did receive. `code/provenance_and_cost.py` was extended to do this.
- **Hashes.** Each log's sha256 is computed over the raw bytes. It matches the round-0 values, the `.txt` copy and the embedded text.
- **Job ids.** The four logs with a row in `results/jobs.jsonl` (the measured-compute ledger) show the same SLURM job id as that row: 1700949, 1700950, 1700951 and 1700952. Their in-job durations equal the ledger seconds. Start and end epoch timestamps are now stored too.
- **Job 1700862** (the first seed-0 replay) still has no ledger row. Everything that depends on it is labelled **unverified** in the report and in `metrics.json`, where it is now its own named group. That covers its 1,110 s run time, its 0.3083 GPU-h, its 5/50 hit count and the seed-0 self-agreement comparison.
- **Compute.** The ledger-verified compute is 0.2456 GPU-h. The 0.554 GPU-h total is shown only with the unverified part flagged.

## Blocking issue 2: the pool check was described as a re-measurement
The search routine's print "pool check: 6/6 re-measured" is relabelled as an **archive-lookup consistency check**. The replay evaluator returns stored prose scores (log-J, the search objective) and never runs the model. Independent prose rescoring is stated as **not performed**.

## Non-blocking items also handled
- **Timestamps.** The bookkeeping now stores start and end timestamps, not only durations.
- **A100 job.** The A100 two-round batch script is now described as "no recorded result; execution status unverified" instead of "did not run".
- **Script checksum.** The deployed replay script `search/tests/rloop/e0003_replay.py` is byte-identical to `code/e0003_replay.py` (sha256 `ccdb4a12…3d03`).
- **`sacct`.** The earlier `sacct` attempt is acknowledged: the directives forbid it. It was not repeated, and nothing relies on it.

```exec-report
status: blocked
gpu_h_used: 0.2456
results_dir: experiments/E-0003/results
sanity_test_passed: false
deviations:
  - "Execution stopped at the feasibility gate: the seed-0 replay did not reproduce archived round-1 candidates (4/50 in the ledgered run) and affordability under 64 GPU-h could not be shown; no full searches, picks, prose repeatability band, benchmarks or bootstrap intervals were run."
  - "Only archived round 1 was replayed, not the first two rounds the prereg requires; the A100 two-round batch script has no recorded result and its execution status is unverified."
  - "The three registered known-answer tests for the outcome metrics (distance 0 for two serializations, range 0 for duplicated outputs, range 1 for a planted +1 point) were not run."
  - "The first seed-0 replay (SLURM job 1700862, 0.3083 GPU-h by in-job timestamps) ran without a jobs.jsonl ledger row; its result and compute are unverified."
  - "The per-miss cost was derived from recorded whole-search totals (31-48 GPU-h per ~10,000 evaluations) instead of trace timings, and the benchmark/check reserve is unpriced."
  - "The seed-pool check is an archive-lookup consistency check only; independent prose rescoring was not performed."
  - "Revision bookkeeping (provenance_and_cost.py, <1 CPU-second, no GPU) ran outside the job command."
changed_files_outside_experiment: []
summary: "Feasibility gate failed: ledgered seed-0 replay hit 4/50 archived round-1 candidates (an unverified unledgered run hit 5/50, different batch); new seeds hit 8, 5, 0 of 50; affordability not shown; 0.2456 GPU-h ledger-verified plus 0.3083 GPU-h unverified."
```

~~~brief
**What changed.** No new measurements. This revision makes the five execution logs of E-0003 (replaying the Qwen3-8B stage-2 search with new seeds) inspectable and verifies them. It also corrects how one check is described.

**What was run.** No new jobs. A small bookkeeping script, run on CPU only, now records each log's checksum, SLURM job id, start and end times and full text. It also checks each job id against the compute ledger. The earlier runs replayed only the first round of the archived search: two seed-0 runs (the baseline) and seeds 1, 2 and 3. Candidates were scored by looking them up in the archive, never by running the model.

**Result.** These are unchanged and come from audited files. The seed-0 run with a ledger entry reproduced 4 of the 50 archived first-round candidates. The registered prediction was 50 of 50 in the same order. An earlier seed-0 run without a ledger entry hit 5 of 50 with a different batch; it is unverified. New seeds 1, 2 and 3 hit 8, 5 and 0 of 50. Compute recorded in the ledger is 0.2456 GPU-hours. A further 0.3083 GPU-hours from the unledgered run is unverified. The cap is 64 GPU-hours.

**Checks.** The replay check failed. Four of the five logs carry the same job id as their ledger row, and their durations match exactly. The fifth has no ledger row. The check of six stored search-pool configurations before round 1 only confirms that the archive lookup returns the stored scores. The prose score was never independently re-measured. The three registered known-answer tests for the outcome metrics were not run.

**Caveats.** The self-agreement comparison between the two seed-0 runs relies on the unverified run. The cost to evaluate a candidate that is not in the archive comes from recorded whole-search totals, not per-evaluation timings. The reserve for benchmarks and confirmation checks is not priced. We don't know yet whether a different GPU type or determinism settings would make the replay reproduce the archive. The cheapest check is a two-round seed-0 replay of about 0.1 GPU-hours, which still has to evaluate every candidate the archive does not contain.
~~~
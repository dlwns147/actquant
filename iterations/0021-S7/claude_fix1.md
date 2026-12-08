## E-0003 audit fix (round 1)

I fixed all three blocking issues from the round-0 audit. The run is still stopped at the feasibility gate. The replay check fails, affordability cannot be shown from the records, and no searches, picks or benchmarks were run. No new GPU work was run in this round.

### Issue 1: provenance
- All five execution logs are in `experiments/E-0003/results/jobs/`. The new file `results/provenance.json` records, for each log:
  - its sha256 hash;
  - its SLURM job id, read from the log;
  - its in-job start and end timestamps;
  - whether `results/jobs.jsonl` has a row for it.
- For the four ledgered jobs, the in-job timestamps match the `jobs.jsonl` seconds exactly.
- The first seed-0 replay (SLURM job 1700862, 1,110 s in-job) has a log but no row in `jobs.jsonl`. I could not check it against scheduler accounting because `sacct` returns "Permission denied" for this user. Its result (5 of 50 hits) and the repeatability comparison that depends on it are now marked "unverified by the ledger".
- The two-round A100 replay was never run. Its batch script was written, but there is no log, no ledger row, no result file, the submit output is empty, and it is not in the queue. That script also has two conflicting `--partition` lines.

### Issue 2: status, compute and tests
- The sanity/known-answer replay check is reported as **failed**:
  - The archived seed-0 replay reproduced 5 of 50 and then 4 of 50 archived round-1 candidates.
  - The two seed-0 runs proposed different batches.
- Compute is split into two figures:
  - **Recorded:** 0.2456 GPU-h, from 4 ledgered jobs on 1 GPU each.
  - **Unrecorded:** 0.3083 GPU-h, taken only from the timestamps inside job 1700862's log.
- The three registered known-answer tests for the outcome metrics are marked **not run**. Their inputs (locked picks and benchmark outputs) do not exist.
- The previous status block ("sanity passed, 0 GPU-h, no deviations") came from an automated format repair and was wrong. It is replaced by the block at the end of this answer.

### Issue 3: cost claim
- I withdrew the earlier extrapolation from round-1 hit rates to the 199 rounds that were never observed. The prereg's registered stop for insufficient evidence of affordability now stands.
- What the records support:
  - **Hit cost:** 0 GPU-s, since a hit is an archive lookup.
  - **Proposal overhead:** 119–139 s per round on one L40S. This was measured for round 1 only.
  - **Miss cost:** not timed from traces, because the archive has no per-evaluation timestamps. The only figure available is 11.2–17.3 GPU-s per evaluation, derived from the ledger's recorded whole-search totals.
  - **Reserve for benchmarks and repeat scoring:** not priced. No recorded per-pick cost was found.
- `results/cost_sensitivity.json` shows that search alone fits under the 64 GPU-h cap only if the hit rate across all 200 rounds is 0.53–0.72. That figure covers search only and leaves nothing for benchmarks and repeat scoring. The new seeds' round-1 hit rates were 0.16, 0.10 and 0.00.

**Files changed:** all inside `experiments/E-0003`. `exec_report.md` was rewritten. `code/provenance_and_cost.py` is new and needs no GPU or model; I ran it directly, not through the job command, so its compute is not in the ledger. `results/provenance.json` and `results/cost_sensitivity.json` are new.

```exec-report
status: blocked
gpu_h_used: 0.554
results_dir: experiments/E-0003/results
sanity_test_passed: false
deviations:
  - "Stopped after the replay check and the cost step because affordability within 64 GPU-h could not be shown. Not run: full searches, prose repeatability band, three metric known-answer tests, pick locking, benchmarks, bootstrap intervals."
  - "Only round 1 of the archived seed-0 search was replayed, not the registered first two rounds. The two-round A100 replay script was written but never ran."
  - "The first seed-0 replay (SLURM job 1700862, 0.308 GPU-h from in-job timestamps) ran without a jobs.jsonl row and could not be reconciled with scheduler accounting (sacct permission denied)."
  - "The miss cost could not be priced from trace timings because the archive has no per-evaluation timings. The sensitivity analysis uses recorded whole-search totals (31-48 GPU-h per ~10,000 evaluations), and the benchmark reserve is unpriced."
  - "Replay ran on L40S; whether the archived search used the same GPU type is unknown."
changed_files_outside_experiment: []
summary: "Archived seed-0 replay reproduced 5/50 (unledgered run) and 4/50 (ledgered repeat) round-1 candidates, and the two batches differed. New seeds hit the archive in 8, 5 and 0 of 50 round-1 proposals. Affordability within 64 GPU-h was not shown (search alone needs a 0.53-0.72 hit rate over all rounds under derived costs), so execution stopped at the registered feasibility stop. Recorded compute: 0.246 GPU-h, plus 0.308 GPU-h unrecorded."
```

~~~brief
**What changed.** The E-0003 report (the seed-replay experiment for C-0033, "search seeds select distinct near-ties") was corrected after audit. The replay check is now reported as failed, compute is split into ledger-recorded and unrecorded usage, and the earlier conclusion that the cache cannot make the searches affordable was withdrawn. It is replaced by "affordability not shown from the available records".

**What was run.** No new GPU work. Earlier, the stored search was replayed against archived scores using a stub scorer that never runs the model. The seed that produced the archive (seed 0) was replayed twice and three new seeds (1, 2, 3) were run, each for the first of the 200 search rounds only. A new bookkeeping script now records a hash and timestamps for every job log, plus a cost-sensitivity table.

**Result.** The prereg predicted that the seed-0 replay would reproduce all 50 archived first-round candidates. It reproduced 5 of 50 and then 4 of 50, and the two runs proposed different batches. New seeds found 8, 5 and 0 of their 50 first-round proposals already in the archive. Model-scoring cost per new candidate is not recorded in the archive. Using recorded whole-search totals instead (31–48 GPU-hours per roughly 10,000 evaluations), three full searches fit the 64 GPU-hour cap only if 53–72% of all proposals across all 200 rounds are already in the archive. That would leave nothing for the benchmark runs, which are not priced. Recorded compute: 0.246 GPU-hours over 4 single-GPU jobs. One more job used about 0.308 GPU-hours, known only from timestamps in its own log.

**Checks.** The replay check failed. A pre-search check that six seed-pool configurations rescore exactly passed in all five runs. The three registered known-answer tests for the outcome metrics (allocation distance and benchmark range) were not run, because no picks or benchmark outputs exist. Deviations: only one of the two registered replay rounds was run; the planned A100 replay never ran; the first replay job is not in the compute ledger and could not be checked against scheduler accounting; scoring cost could not be priced from per-evaluation timings as the prereg requires.

**Caveats.** One side of the "two replays disagree" finding comes from the unledgered first job. The disagreement in the ledgered repeat (4 of 50) stands on its own. We don't know yet whether the replay mismatch comes from GPU type or from nondeterministic computation; the cheapest check is one two-round replay on the A100 partition (about 0.1 GPU-hours). The cost table assumes per-candidate scoring costs from older whole-search totals, and hit rates after round 1 were never observed.
~~~
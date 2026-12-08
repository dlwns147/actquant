I fixed both blocking audit issues for E-0002 without rerunning any model. No score, interval or metric changed; the changes are to provenance and to two claims that were too broad.

## What was wrong and what I did

**1. The auditor received no runtime logs.** All ten logs were in `results/jobs/` the whole time. The audit bundler drops every `*.log` file when it copies the experiment directory (`rloop/loop.py:228`), so none reached the auditor.
- **Logs copied.** A new CPU-only script, `code/e0002_fix2.py`, copies each log byte for byte to `results/job_logs/<name>.log.txt`. It also checks each log's start and end time stamps against the seconds recorded in `results/jobs.jsonl`. All nine completed jobs match to the second. Job 1702952 was cancelled, so its log has a start stamp only.
- **Record for the overwritten FP16 run.** The first run of the reference scoring job (1701208) was requeued by the scheduler, which overwrote its log. I extracted the verbatim scheduler status lines (`squeue`/`scontrol`) captured while the jobs were live from the earlier session transcripts. They are in `results/operator_record/squeue_snapshots.txt`, with the transcripts' sha256 hashes in `SOURCES.txt`.
- **Charge.** That first run lasted 47:15 to 47:55 (0.7875–0.7986 GPU-hours), so the total is 3.566–3.577 GPU-hours against the 3.0 cap. If two unobserved scheduler windows were also used, the worst case is 3.923.
- **Marked unverifiable.** What the first run actually produced cannot be checked. Scheduler accounting is not available to this user, and only a partial log tail captured at the time survives. `results/analysis/job_logs_reconciliation.json` holds all of this.

**2. The claim of identical inputs was broader than the evidence.** It is now narrowed (`results/analysis/input_identity_scope.json`):
- **Original label map:** archived and new inputs are shown identical for all 175 questions in all five arms, because both share one input sha256.
- **Renamed maps 1–3:** identity is shown only for the 63–68 questions per arm and map whose archived label scores match the new ones exactly. For the rest, no historical input hash exists, so identity is supported only by matching gold labels and identical code, not shown.
- **Mislabelled flag:** the code-identity flag `item_rebuild_identical` compared only a helper function and a row-selection line, not token sequences. It is renamed `fwd_helper_and_row_selection_identical`.
- **Failed agreement gates unchanged:** the 5.155 GiB knapsack scores 0.926, 0.909 and 0.937 on maps 0–2, below the 95% threshold.

**Non-blocking items also handled:**
- The gold-label offset ceiling contrasts now report both endpoints wherever the optimum is only bracketed (`results/analysis/offset_ceiling_endpoints.json`). This widened two ranges compared with round 1.
- The agreement measure is relabelled "parsed-class agreement", because the archive kept only the parsed class, not the generated tokens.

The new script ran through the job command as job 1703071 (CPU partition, 0 GPUs, 72 s). `exec_report.md` is updated with a new "What changed in audit round 2" section plus corrected compute, decoder-check, ceiling and file sections.

```exec-report
status: done
gpu_h_used: 0.0
results_dir: experiments/E-0002/results
sanity_test_passed: true
deviations:
  - "GPU-hour cap exceeded: about 3.57 GPU-hours (3.566–3.577; worst case 3.923 if two unobserved queue windows were used) against the registered 3.0. The first allocation of FP16 job 1701208 is reconstructed only from verbatim squeue snapshots; its runtime output is unverifiable."
  - "The renamed maps 1–3 are question-dependent cyclic rotations, not fixed permutations; results on those maps are limited to the observed rotations."
  - "Repeat noise was measured on the original map only (24 prompts); the tolerance applied to maps 1–3 is an extrapolation."
  - "No fixture run or timed budget extrapolation was recorded before full scoring; only a one-question smoke job ran first."
  - "The reference arm registered as FP16 ran in bfloat16."
  - "Scoring and analysis scripts were placed in project search/tests/rloop/; the round-0 CPU analysis was charged 0.106 GPU-hours in a 1-GPU slot."
  - "Input identity with the archived generations is shown for all 175 questions on the original map, but on maps 1–3 only for 63–68 of 175 questions per arm and map; generated token sequences are unavailable, so the 95% gate is a parsed-class agreement gate."
changed_files_outside_experiment:
  - "search/tests/rloop/e0002_score.py (new, round 0)"
  - "search/tests/rloop/e0002_analyze.py (new, round 0)"
  - "search/save/rloop_e0002/ (score outputs, round 0)"
summary: "Round 2 changed provenance only: the ten SLURM logs are mirrored as .log.txt because the audit bundler drops *.log; the overwritten first FP16 allocation (0.79–0.80 GPU-hours, total about 3.57 against a 3.0 cap) is backed by verbatim squeue snapshots and marked unverifiable; the input-identity claim is restricted to all 175 questions on map 0 and 63–68 questions on maps 1–3; ceiling contrasts are exported with both endpoints. No score or interval changed."
```

~~~brief
**What changed.** Nothing about the results; this round fixed the evidence trail. The runtime logs the auditor could not see now reach it. An extra compute allocation is documented from scheduler status snapshots taken at the time, but what it produced cannot be checked. The claim that the archived inputs are identical to the new ones is narrowed to the questions where that is actually shown.

**What was run.** One CPU-only job (no GPU, 72 seconds), plus a small extraction run on the login node. Together they:
- copy the logs;
- check each log's time stamps against the compute records;
- rebuild the timeline of the requeued reference run;
- tabulate, for each model variant and label map, how many questions have inputs shown identical to the archived generation run;
- report the "best constant class offset" ceiling comparisons with both ends of their uncertainty brackets.

No model was rerun.

**Result.** All previously reported numbers are unchanged. Examples:
- Held-out residual accuracy at 5.155 GiB, original map: +0.120, 90% interval [0.063, 0.154], 175 questions, one model per arm. The prediction was within ±0.02.
- The 5.155 GiB knapsack still fails the registered 95% agreement check between its generated and best-scored answers on label maps 0–2 (0.926, 0.909 and 0.937).

Inputs shown identical to the archived generation run:
- all 175 questions on the original label map, for every model variant;
- only 63–68 of 175 questions on each renamed map.

With both ends of the brackets reported, the knapsack's optimal-offset ceiling beats the uncompressed reference's ceiling by 0.074–0.097 accuracy at 5.155 GiB and 0.069–0.103 at 5.762 GiB. These are in-sample numbers with no interval.

**Checks.**
- Every completed job's log time stamps match its recorded run time to the second.
- The known-answer tests and the archived-accuracy reproduction passed in earlier rounds and were not affected.
- Compute was about 3.57 GPU-hours, against a registered cap of 3.0. At most 3.92 if two unobserved scheduler windows were also used.

**Caveats.**
- The overrun comes from a scheduler requeue that the job wrapper did not record. That first allocation is backed only by status snapshots; its output cannot be checked.
- On the renamed label maps, most questions have no historical input hash. Identity there rests on matching gold labels and identical code.
- The archive did not keep the generated tokens, only the parsed answer.
~~~
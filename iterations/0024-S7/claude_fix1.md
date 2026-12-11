## Summary

I fixed both blocking issues from the round-0 audit of E-0011, the test of whether compressed-model error lies along answer-discriminating directions. No new GPU work was needed. The primary result is unchanged: **0 of 2** target budgets show the predicted pattern, where 2 was predicted. Every energy number, confidence interval, known-answer fixture and figure is identical to round 0.

**Blocking issue 1: run provenance.** The logs existed on disk the whole time. The auditor never saw them because the rloop audit bundler skips files matching `*.log` (`rloop/loop.py`, `copy_any`). I left the engine alone. Instead, the new script `code/provenance.py` does three things:
- It copies all 30 Slurm logs to `results/job_logs_txt/*.log.txt`.
- It writes `results/provenance.{json,csv}`, with one row per `jobs.jsonl` entry: Slurm id, probe version, arm, return code, recorded and in-allocation seconds, GPU-hours, the failure cause read from the log, and the log's SHA-256.
- It reconciles the extra 03:55 smoke submission script (Slurm job 1701625). The executor's session transcript shows that a `timeout 590` killed the job wrapper while the job was still queued, so no `jobs.jsonl` row was written. The executor then ran `scancel` on it at 04:16:54 KST while it was still PENDING. No log was ever created, so the job never ran and used 0 GPU-hours.

Failure causes for the 18 failed attempts:
- **v1 attempts:** a gold answer that is two tokens in the Qwen3 tokenizer ("zebra"). Four of these jobs, on node n83, were cancelled.
- **v2 attempts:** E-0012 changed the format of the shared manifest while these jobs were queued.

`sacct` is not permitted for this user, so scheduler accounting is limited to rloop's timing markers and the `squeue` observations in the transcript.

**Blocking issue 2: the E-0012 join.** E-0012 is the shuffle-agreement experiment; this join is the secondary discordance comparison.
- **Archived inputs:** `code/archive_e0012.py` freezes E-0012's manifest and its 8 per-arm result files into `results/e0012_inputs/`, with `SHA256SUMS`.
- **Checks:** `analyze.py` now reads only that archive and stops unless every check passes: hashes, manifest-to-FP16 prompt identity, unique keys, the exact 8 arms × 201 prompts key set, order indices, per-record prompt hashes, and gold id against E-0011's FP16 gold. It also checks that every correctness flag equals (prediction == gold). All checks passed.
- **Prediction agreement:** E-0012's predictions match E-0011's own predictions in 96.5–99.6 % of the 804 prompt-orders per arm.
- **Robustness version:** a join computed from E-0011's own predictions only gives gaps of +0.13 / +0.33 / +0.13 / +0.18. The E-0012-based table is +0.11 / +0.34 / +0.18 / +0.16, unchanged from round 0.

**Non-blocking items, also fixed:**
- The failed-attempt compute was 2.615 GPU-hours, not "about 0.4".
- The smoke-test timing is about 1 s per base prompt with 4 orders. Peak GPU memory was not recorded.
- The hook-error bound now includes the FP16 reference: 1.70e-3 for the reference and 1.74e-3 over all arms.

```exec-report
status: done
gpu_h_used: 0.0
results_dir: experiments/E-0011/results
sanity_test_passed: true
deviations:
  - "Ran the full 201-prompt x 4-order panel directly (smoke: ~1 s per base prompt with 4 orders, i.e. ~0.25 s per prompt-order); the 32x2 pilot subset is reported separately and gives the same metric value."
  - "Adopted E-0012's regenerated shared manifest (single-token vocabulary) after the first manifest contained a two-token gold ('zebra'); the 18 failed v1/v2 attempts recorded 2.615 GPU-h (corrected from the round-0 '~0.4')."
  - "FP16-vs-itself known answer implemented as a repeated FP16 forward pass of order 0 inside the FP16 job."
  - "Correctness is the fraction of 4 orders correct (generalizes the prereg's 2-order 0.5 rule); discordance uses agreement over all 6 order pairs."
  - "Audit fix 1: the discordance join reads SHA256-pinned archived copies of the E-0012 inputs, enforces unique keys and gold/flag consistency, and computes correctness from prediction ids vs E-0011 gold; a version using only E-0011's own predictions is reported alongside."
changed_files_outside_experiment:
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/e0011_proj.py (new, round 0)
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/e0011_proj_v2.py (new, round 0)
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/e0011_proj_v3.py (new, round 0)
  - /login2-data/leesangjun/SJ/actquant/search/PROJECT.md (one dated pointer line, round 0)
summary: "Audit fix 1: logs restored as .log.txt copies with a job-by-job provenance table (orphan 03:55 smoke job 1701625 never ran, 0 GPU-h); E-0012 join inputs archived with hashes and fully reconciled (all checks pass); primary metric unchanged at 0/2, discordance gaps unchanged and reproduced from local predictions."
```

~~~brief
**What changed.** Both problems the auditor raised for E-0011 (the test of whether the knapsack's hidden-state error avoids the answer-deciding directions) are fixed. The main result did not change: 0 of 2 target budgets show the predicted pattern, where the prediction was 2.

**What was run.** No new GPU jobs. One CPU job re-ran the analysis on frozen copies of the inputs. A local bookkeeping script rebuilt the job history.
- **Missing logs.** The job logs had always existed. The audit packager skips files ending in `.log`, so the auditor never saw them. They are now also saved as `.log.txt` copies, together with a table that gives each job's Slurm id, script version, return code, run time, GPU-hours and failure cause.
- **Unexplained extra job.** One extra smoke-test submission from 03:55 had no record. It was killed while still waiting in the queue and never ran, so it used no GPU time.
- **Failed attempts.** 18 attempts failed. The first 9 hit an answer word ("zebra") that the Qwen3 tokenizer splits into two tokens. The next 9 failed because the shared prompt file changed format while they were queued.
- **Join with E-0012 (the shuffle-agreement experiment).** The secondary comparison now reads hash-pinned copies of E-0012's files. It stops if any prompt is duplicated or missing, if a prompt does not match, or if a correctness flag disagrees with the correct answer. All of these checks pass.

**Result.** Unchanged from the first report:
- **Answer-direction error, knapsack minus `s0le` (the J-search pick):** −5.3 at 5.155 GiB and −0.33 at 5.762 GiB. Total error is also lower for the knapsack: −869 and −31. These are mean squared norms over 201 prompts × 4 orders, one run per configuration.
- **Discordant prompts** (where lower answer-direction error and higher shuffle stability favor different configurations): the configuration with lower answer-direction error was correct in +11 to +34 percentage points more of the orders, using E-0012's predictions. Using only E-0011's own predictions gives +13 to +33. The two experiments' predictions agree on 96.5–99.6 % of prompt-orders.

**Checks.** All known-answer tests still pass. The failed-attempt compute is corrected to 2.6 GPU-hours, not "about 0.4". Total measured compute is 3.7 GPU-hours against an 8 GPU-hour cap.

**Caveats.**
- The cluster does not allow this user to read Slurm's accounting records (`sacct`). Compute figures come from timestamps written inside each job. For four cancelled jobs they come from the submitting wrapper's clock, which includes queue time and so overstates GPU use.
- Peak GPU memory was not recorded.
- Everything uses one synthetic prompt set. Retrieval prompts are a weak reference: FP16 answers them correctly only 14 % of the time.
~~~
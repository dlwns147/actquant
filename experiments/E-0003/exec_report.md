# E-0003 execution report — Full-budget seed replay (feasibility gate only), revised after audit rounds 0 and 1

## Summary
E-0003 asks whether three new stage-2 search seeds (1, 2, 3) on Qwen3-8B choose materially different compression allocations at 5.155 and 5.762 GiB. The allocations would need to tie on the prose score (log-J, the search objective) but differ by at least 1 macro point on the eight-family HELMET/LongBench benchmark panel. The target claim is C-0033 ("search seeds select distinct near-ties"). The prereg gates the full searches on two checks. First, an archive-lookup replay of the archived seed-0 search must reproduce the archived candidates. Second, a cost estimate must show the work fits in the 64 GPU-hour cap. **The replay check failed.** The ledger-recorded seed-0 replay reproduced 4 of the 50 archived round-1 candidates. An earlier seed-0 replay without a ledger row (unverified) reproduced 5 of 50 and proposed a different batch. **Affordability was not shown.** The archive has no per-evaluation timings, so a trace-based cost estimate is not possible. Following the prereg's budget clause, execution stopped with the feasibility result. No full searches, picks, prose repeatability measurements or benchmarks were run, and the three registered known-answer tests for the outcome metrics were not run. C-0033's seed question stays open.

## Changes in revision 2 (audit round 1, two blocking issues)
1. **Execution logs made inspectable and verified.** The auditor's package contained the batch scripts but none of the five `.log` files, although they exist on disk in `results/jobs/`. In this revision every log is also (a) copied byte-for-byte to `results/logs_text/<log name>.txt` and (b) embedded verbatim as `log_text` in `results/provenance.json`. For each log, `provenance.json` now records its sha256 (computed over the raw bytes; identical to the round-0 values and to the sha256 of the `.txt` copy and of the embedded text), the SLURM job id printed inside the log, the job id in the `jobs.jsonl` row, whether they match, and the in-job start and end epoch timestamps (`__RLOOP_T0`, `__RLOOP_T1`). All four ledgered logs carry the same job id as their ledger row (1700949, 1700950, 1700951, 1700952), and their in-job durations equal the ledger seconds. The fifth log (job 1700862, the first seed-0 replay) has no ledger row and was not reconciled against any scheduler record, so everything that depends on it (its 1,110 s, its 0.3083 GPU-h, its 5/50 hit count, and the seed-0 self-agreement comparison) stays labelled **unverified**. `results/metrics.json` now keeps that run in a separately named group. The only ledger-verified compute is **0.2456 GPU-h**.
2. **Pool check relabelled.** The check printed by the search routine as "pool check: 6/6 re-measured" is an **archive-lookup consistency check**. The replay evaluator returns the stored prose score for an archived allocation and never runs the model, so the six seed-pool configurations were looked up, not rescored. Equal values show only that the lookup returns the stored number. **Independent prose rescoring was not performed**, and numerical repeatability of the prose score is not established by this experiment.
3. Non-blocking items addressed: the bookkeeping now stores start and end timestamps, not only durations. The A100 batch script is described as "no recorded result; execution status unverified" instead of "did not run". The deployed replay script's sha256 is recorded. The round-0 revision ran `sacct`, which the PI's directives forbid. It returned "Permission denied" and was not run again. No reconciliation relies on it.

## Changes in revision 1 (audit round 0, three blocking issues)
1. **Provenance.** All five execution logs are present in `results/jobs/` (revision 2 adds verbatim copies; see above). The new file `results/provenance.json` records each log's sha256, SLURM job id, in-job start and end timestamps, and whether `results/jobs.jsonl` has a row for it. The first seed-0 replay (`replay_s0_r1`, SLURM job 1700862, log `jobs/20261203-022334_5e54ed_replay_s0_r1.log`) has a log but no row in `jobs.jsonl`. It also **could not be reconciled against scheduler accounting** (the `sacct` attempt, which the directives forbid, returned "Permission denied"). Its result and the repeatability comparison that depends on it are therefore marked **unverified by the ledger**. The earlier report said its log was in `results/jobs/`, which is correct. The earlier claim that this was its only provenance gap was incomplete.
2. **Status, compute and tests.** The status block now reports that the sanity/known-answer check failed. Compute is split into ledger-recorded and unrecorded usage. Every deviation is listed. The three registered known-answer tests for the outcome metrics are marked not run. The earlier stdout block ("sanity test passed, 0 GPU-h, no deviations") came from an automated format repair of an unrelated message and was wrong.
3. **Cost claim.** The earlier "≈ uncached cost" conclusion extrapolated round-1 hit rates to 199 unobserved adaptive rounds. That extrapolation is withdrawn. This revision keeps the prereg's registered stop for *insufficient evidence of affordability*. It does not claim a full cost estimate. A sensitivity table, built from measured proposal overhead and a per-miss cost derived from recorded whole-search totals, is given below with its limitations.

## What was run
- Script `code/e0003_replay.py` is a byte-identical copy of the deployed `search/tests/rloop/e0003_replay.py` (both sha256 `ccdb4a12…3d03`, checked in this revision; the deployed file was written before the first job and not changed since). It calls the archived stage-2 search routine (`tests/elite_search.py`, `product_bo3`). The routine's arguments come from the archive `search/save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats`, which holds 10,520 rows: 520 seed-pool configurations followed by 200 rounds × 50 candidates. The evaluator is a stub that never runs the model. For an exact allocation match (key = full sorted-JSON allocation) it returns the archived J. For a miss it returns NaN. Archived round 1 is rows 520–569.
- Baseline: the archived seed 0, replayed twice. Treatment: new seeds 1, 2 and 3. Each run covers round 1 only, the only round whose proposals do not depend on unmeasured scores.
- Command (from the repo root, through the job command; the cpu_job wrapper runs inside docker image actquant:260518 from `search/`). S is the seed and NAME the output name:
  ```
  <job_command> bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh 'pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/e0003_replay.py --seed S --rounds 1 --out /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0003/results/NAME.json'
  ```
- Environment: SLURM, partition L40S, 1× NVIDIA L40S per job, 4 CPUs, 64 GB RAM.
- Bookkeeping added in this revision: `python3 code/provenance_and_cost.py` (run from `experiments/E-0003`). It reads only the logs, `jobs.jsonl` and fixed constants, and needs no GPU or model. It was run directly rather than through the job command, so its compute (under 1 CPU-second) is not ledgered. It writes `results/provenance.json` and `results/cost_sensitivity.json`.

## Results (one run per row; raw per-candidate records in `results/<name>.json`)

| Run | SLURM job | In `jobs.jsonl`? | In-job time (s) | Round-1 archive hits (of 50) | Archive rows hit |
|---|---|---|---|---|---|
| seed 0 replay | 1700862 | **no** (log only, unverified) | 1,110 | 5 | 520, 521, 522, 527, 529 |
| seed 0 replay, repeat | 1700950 | yes | 178 | 4 | 521, 527, 529, 543 |
| seed 1 | 1700949 | yes | 248 | 8 | 520, 521, 522, 527, 529, 542, 543, 544 |
| seed 2 | 1700952 | yes | 197 | 5 | 521, 522, 529, 543, 544 |
| seed 3 | 1700951 | yes | 261 | 0 | none |

"In-job time" is the `__RLOOP_T1 − __RLOOP_T0` difference printed inside each job. For the four ledgered jobs it equals the `jobs.jsonl` seconds exactly. The replay script's own timer was 122–143 s per run.

| Registered check | Predicted | Observed | Outcome |
|---|---|---|---|
| Seed-0 replay reproduces archived round-1 candidate identities | 50/50, same order | 5/50 (unledgered run, unverified), 4/50 (ledgered repeat, verified); order not matched | **failed** |
| Repeated seed-0 replay agrees with itself (detects nondeterministic proposals) | identical batches | different batches (`positions` lists differ) | **failed**. **Unverified**: one side of this comparison is the unledgered run (job 1700862). |
| Seed-pool check before round 1 (**archive-lookup consistency only**) | 6/6 found, zero relative difference | 6/6 found in the archive and returned their stored values, in all five runs (one of them unverified). The model was never called. | lookup consistent; **independent prose rescoring not performed** |
| Two-round replay of the archived sequence | match | not run (see deviation 2) | not run |
| Known-answer test 1: two serializations of one allocation have distance 0 | 0 | — | **not run** |
| Known-answer test 2: identical benchmark outputs under two seed IDs give range 0 | 0 | — | **not run** |
| Known-answer test 3: a planted +1 point on every family score of one fictitious pick gives range 1 | 1 | — | **not run** |

The three metric known-answer tests are not run because no distance metric or range computation was implemented. Their inputs, locked picks and benchmark outputs, do not exist.

`results/metrics.json` stores the round-1 hit fractions. The seed-0 runs are split into `replay_seed0_ledgered_job_1700950` (0.08) and `replay_seed0_unledgered_job_1700862_unverified` (0.10). The prereg's outcome metrics (allocation distance, log-J repeatability band, macro range, bootstrap intervals) were not computed because no picks exist.

## Compute
- **Recorded** in `results/jobs.jsonl`: 4 jobs × 1 GPU, (248 + 178 + 261 + 197) s / 3600 = **0.2456 GPU-h**.
- **Unrecorded**: 1 job (1700862), 1,110 s in-job time × 1 GPU = 0.3083 GPU-h. This figure comes only from timestamps printed inside the job log. It is not in the ledger and not checked against scheduler accounting.
- Total including the **unverified** 0.3083 GPU-h: 0.554 GPU-h of the 64 GPU-h cap. The ledger-verified total is 0.2456 GPU-h.
- Revision 2 used no GPU. The bookkeeping script ran for under 1 CPU-second outside the job command.

## Cost evidence (factual; registered stop retained)
The prereg asks for hit and miss costs priced from trace timings, a reserve for benchmarks and checks, and sensitivity to later hit rates. What the records support:

- **Hit cost:** 0 GPU-seconds of model evaluation (archive lookup).
- **Proposal overhead:** 119–139 s per round on one L40S, measured for round 1 only in the five logs (one unverified) ("select" step 114–132 s). Later rounds fit the surrogate on more data and were not timed.
- **Miss cost:** **not trace-timed.** The archive (`iter_200.stats`, `iter_history.json`, `awq_logs/gpu0.log`) has no per-evaluation timestamps. The only recorded figure is the LEDGER's stage-2 row: "typical recorded cost 31–48 GPU-h/model" for about 10,000 evaluations. That works out to 11.2–17.3 GPU-seconds per evaluation, including the historical proposal overhead.
- **Benchmark / repeat-scoring / confirmation reserve:** **not priced.** This revision found no recorded per-pick cost for HELMET-200 + LongBench-16K or for repeat prose scoring.
- **Later-round hit rates:** unobserved. Round-1 hit rates for the new seeds were 0.16, 0.10 and 0.00.

Sensitivity of the search cost for three seeds × 200 rounds × 50 candidates (`results/cost_sensitivity.json`). The cost is modeled as proposal overhead plus (1 − hit rate) × miss cost. Adding overhead on top of a whole-search total that already includes it double-counts some overhead, so these numbers lean high.

| Exact-hit rate over all rounds | Search GPU-h (low–high) | GPU-h left in the 64 cap for benchmarks and checks |
|---|---|---|
| 0.00 | 112.8–167.2 | −103.2 to −48.8 |
| 0.10 | 103.5–152.8 | −88.8 to −39.5 |
| 0.16 | 98.0–144.1 | −80.1 to −34.0 |
| 0.30 | 84.9–124.0 | −60.0 to −20.9 |
| 0.50 | 66.3–95.2 | −31.2 to −2.3 |
| 0.75 | 43.1–59.2 | +4.8 to +20.9 |
| 1.00 | 19.8–23.2 | +40.8 to +44.2 |

Under these assumptions, search alone fits under 64 GPU-h only if the hit rate across all 200 rounds is at least 0.53–0.72. That threshold leaves nothing for the unpriced benchmark reserve. The records do not establish that such a hit rate is reached, so per the prereg the run finishes with the feasibility result.

## Deviations from the prereg
1. Execution stopped after the replay check and the cost step. The prereg branch `completion_estimate_within_cap` could not be shown true. Not run: full searches, the prose repeatability band, the three metric known-answer tests, pick locking, benchmarks, bootstrap intervals.
2. The prereg requires replaying "the first two archived rounds". Only round 1 was replayed. A two-round seed-0 replay on A100 (`jobs/20261203-023338_786ec0_replay_s0_r2_a100.sbatch`) was written but has no log, no `jobs.jsonl` row and no result file, and its submit output is empty. It was not in the queue when checked, so no recorded result exists; whether it executed is unverified. That sbatch script also has conflicting `--partition` lines (L40S, then A100-80GB).
3. The replay ran on L40S. The prereg's "matched GPU type" applies to benchmarks, but whether the archived search ran on the same GPU type is unknown. Whether a different GPU type or a CUDA/torch determinism setting would restore replay is unknown. The cheapest check is that single ~0.1 GPU-h two-round job.
4. The first seed-0 replay (job 1700862) ran outside the measured ledger. See Compute.
5. The miss cost could not be priced from trace timings as the prereg requires, because no per-evaluation timings exist. The sensitivity table uses recorded whole-search totals instead, and the benchmark reserve is unpriced.

## Files
- `code/e0003_replay.py`: the archive-lookup replay (unchanged).
- `code/provenance_and_cost.py`: new; writes `results/provenance.json` and `results/cost_sensitivity.json`.
- `results/{replay_s0_r1,replay_s0_r1_rep,newseed_s1_r1,newseed_s2_r1,newseed_s3_r1}.json`: per-candidate hit records, pool check, timer, GPU name.
- `results/jobs/*.log`, `*.sbatch`: execution logs and batch scripts. `results/logs_text/*.log.txt`: byte-identical copies of the logs. `results/provenance.json`: per-log sha256, job ids, timestamps and the full log text. `results/provenance_run.txt`: output of the bookkeeping script. `results/jobs.jsonl`: measured compute ledger (4 rows).
- No figures were produced: there are no outcome measurements to plot.

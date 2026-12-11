# E-0011 execution report: answer-direction error at matched decision positions (C-0039)

**Summary.** E-0011 asked whether the knapsack configuration has *lower* hidden-state error along answer-discriminating directions, and *higher* error orthogonal to them, than the J-search pick `s0le` at the two target budgets (5.155 and 5.762 GiB). On 201 synthetic base prompts × 4 orders, the registered metric came out **0 of 2** target budgets. The pilot subset (32 prompts × 2 orders) and each of the three generator seeds also gave 0. All three known-answer fixtures passed. This report is factual only; interpretation is left to S8.

## Question
C-0039 (error projected onto answer-discriminating directions) predicts that at 5.155 and 5.762 GiB the knapsack has smaller error energy in the span of FP16's gold-minus-competitor unembedding differences than `s0le`, while having larger orthogonal error. Does that hold?

## What was run
- **Model and arms.** Qwen3-8B (bf16 master) on L40S GPUs. The FP16 reference uses the `fp16` row of `save/awq_table/2611050500_Qwen3-8B_axis_impact/archs.csv`. The knapsack arms come from `…_finals` (idx 1/7/9/13) and the `s0le` arms from `…_s0le` (idx 0/3/4/6), at 4.548 / 5.155 / 5.357 / 5.762 GiB. These are the same intact configurations and loader as E-0012.
- **Prompts.** The frozen benchmark-free manifest shared with E-0012 (`experiments/E-0012/results/manifest.json`, version of 04:57) has 201 base prompts (67 for each of generator seeds 0, 1 and 2, interleaved so the first 32 form the pilot). There are two families. In `cls`, in-context word→letter classification with 64 demonstrations, the shuffle is the demo order (102 prompts). In `kv`, retrieval of a code word from 240 records, the shuffle is the record order (99 prompts). Every gold answer is a single token. Each prompt is rendered in 4 orders: the generator order, its reverse, and 2 seeded permutations. Prompt length is 544–3153 tokens. The probe recomputes every prompt and checks all 804 hashes against the manifest.
- **Measurement.** The probe prefills all prompt tokens except the last, then decodes the last token through the arm's quantized/pruned KV cache. A forward hook captures the output of the final RMSNorm at that position, which is the input to lm_head. Comparing W·h against the model's logits gives a maximum relative error of 1.74e-3 over all nine arms (FP16 reference alone: 1.70e-3; `summary.json` keys `hook_rel_err_max_all_arms` and `hook_rel_err_max_fp16_reference`), which is bf16 rounding. Let delta = h_arm − h_FP16. Q is an orthonormal basis (QR) of the 5 vectors W_gold − W_c, where c ranges over FP16's top-5 non-gold tokens at that same prompt and order. This basis is shared by all arms. The energies are proj = ‖Qᵀdelta‖², total = ‖delta‖² and orth = total − proj. They are averaged over orders within a base prompt, then over prompts. 95 % CIs come from a paired bootstrap over base prompts (10,000 resamples).
- **Baseline comparison.** Total squared error, as registered.

## Exact commands (from the repository root `/login2-data/leesangjun/SJ/actquant/rloop`)
```
JOB=".venv/bin/python -m rloop --root $PWD job --exp E-0011"
# smoke (1 prompt):
$JOB --slurm=--partition=L40S --slurm=--qos=normal -- bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/e0011_proj.py --arm knap:5.155 --smoke --out $PWD/experiments/E-0011/results/smoke"
# main, one job per arm A in fp16 knap:{4.548,5.155,5.357,5.762} s0le:{4.548,5.155,5.357,5.762}:
$JOB --slurm=--partition=L40S --slurm=--qos=normal -- bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "pip install ... && python3 -u tests/rloop/e0011_proj_v3.py --arm $A --out $PWD/experiments/E-0011/results/raw"
# analysis (CPU), as rerun in audit fix 1: freeze the E-0012 inputs, then analyse only the frozen copies:
E=$PWD/experiments/E-0011
$JOB --gpus 0 --slurm=--partition=cpu-max10 --slurm=--qos=nogpu --slurm=--mem=32G -- bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "python3 -u $E/code/archive_e0012.py $PWD/experiments/E-0012/results $E/results && python3 -u $E/code/analyze.py $E/results $E/results/e0012_inputs"
# provenance bookkeeping (file copies and parsing only, run locally):
python3 $E/code/provenance.py $E/results
```
(Round 0 ran `analyze.py` directly against `experiments/E-0012/results/raw`.)
The probe lives at `search/tests/rloop/e0011_proj_v3.py`. Copies of all three probe versions and the analysis script are in `code/`.

## Environment
The actquant docker image runs via `cpu_job.sh`, with transformers 4.51.3 and huggingface_hub 0.30.2 wheels. The evaluator flags are the same as E-0012 and the HELMET logit probe (awq_table W, KIVI + ThinK KV, kv rotation, residual 128, sink 8). The arm jobs used L40S nodes; analysis ran on cpu-max10.

## Sanity / known-answer tests (all passed)
| Test | Expected | Observed |
|---|---|---|
| FP16 vs itself (order 0 recomputed in the FP16 job) | total energy 0 | max 0.0 (bit-identical) |
| Gaussian noise planted inside the span | projected fraction 1 | min 0.99999999999999 |
| Isotropic Gaussian noise | mean projected fraction = rank/d = 5/4096 = 0.0012207 | 0.0012091 (SE 0.0000275; within 0.5 SE) |
| Span rank | 5 | 5 for every prompt × order |
| Hook = lm_head input | relative error ~bf16 | max 1.74e-3 over all 9 arms, including the FP16 reference (1.70e-3) |
| Smoke test (knap 5.155, 1 base prompt × 4 orders) | runs | completed, rc 0, no out-of-memory error; the probe's progress line reports 1 s (rounded to whole seconds) for the 4 orders of the base prompt, i.e. about 0.25 s per prompt-order; 296 s in-allocation including docker start-up and model load; peak GPU memory was not recorded |

## Results (201 base prompts × 4 orders; energies in squared L2 norm of the 4096-dimensional post-norm hidden state)
| Budget (GiB) | proj knap / s0le | orth knap / s0le | total knap / s0le | proj diff knap−s0le [95 % CI] | total diff knap−s0le [95 % CI] | predicted pattern? | proj ranks like total? |
|---|---|---|---|---|---|---|---|
| 4.548 (control) | 63.9 / 55.2 | 4375 / 5349 | 4439 / 5404 | +8.75 [+6.76, +10.74] | −966 [−1159, −773] | no | no |
| **5.155 (target)** | 14.8 / 20.1 | 3800 / 4664 | 3815 / 4684 | −5.29 [−7.49, −3.10] | −869 [−1396, −321] | **no** (orth lower) | yes |
| 5.357 (control) | 8.88 / 14.14 | 1527 / 1602 | 1536 / 1616 | −5.26 [−6.32, −4.28] | −80 [−125, −39] | no | yes |
| **5.762 (target)** | 4.38 / 4.71 | 952 / 983 | 956 / 988 | −0.33 [−0.74, +0.09] | −31 [−57, −4] | **no** (orth lower) | yes |

**Registered metric** (`target_budgets_with_lower_projected_and_higher_orthogonal_energy`, knapsack_vs_s0le): **predicted > 1 (i.e. 2); observed 0**. The pilot subset (32 × 2 orders) gave 0, and each generator seed (0, 1, 2) gave 0.

Accuracy here is argmax = gold, averaged over orders. FP16 scores 0.955 on `cls` and 0.144 on `kv` (0.555 overall). The arms' accuracies are as follows.
| Budget | knap cls / kv | s0le cls / kv |
|---|---|---|
| 4.548 | 0.576 / 0.005 | 0.642 / 0.048 |
| 5.155 | 0.936 / 0.207 | 0.939 / 0.056 |
| 5.357 | 0.949 / 0.073 | 0.949 / 0.051 |
| 5.762 | 0.944 / 0.205 | 0.953 / 0.078 |

**Discordance join with E-0012** (secondary comparison; shuffle agreement over 4 orders). Since audit fix 1 the join reads only frozen copies of E-0012's inputs, archived in `results/e0012_inputs/` (E-0012's `manifest.json` and its eight `raw/{knap,s0le}_<budget>.jsonl` files, with `SHA256SUMS`); see "Audit fix 1" below for the checks. A prompt is discordant when lower projected error and higher agreement favor different arms. "Correctness gap" is the fraction of correct orders for the projection-favored arm minus that of the agreement-favored arm, with a 95 % bootstrap CI over the discordant prompts.
| Budget | discordant / ties / concordant | correctness gap [95 % CI] |
|---|---|---|
| 4.548 | 36 / 120 / 45 | +0.111 [+0.042, +0.188] |
| 5.155 | 32 / 144 / 25 | +0.336 [+0.273, +0.406] |
| 5.357 | 11 / 136 / 54 | +0.182 [+0.068, +0.318] |
| 5.762 | 30 / 142 / 29 | +0.158 [+0.075, +0.242] |

Ties are mostly prompts where both arms have equal agreement, often 1.0.

The same join computed **only from E-0011's own predictions** (argmax ids in `results/raw/*.npz` for agreement and correctness, gold from `fp16.npz`) gives the following robustness version (`summary.json` key `discordance_local_predictions_only`):
| Budget | discordant / ties / concordant | correctness gap [95 % CI] |
|---|---|---|
| 4.548 | 37 / 117 / 47 | +0.128 [+0.047, +0.209] |
| 5.155 | 33 / 144 / 24 | +0.333 [+0.258, +0.409] |
| 5.357 | 10 / 137 / 54 | +0.125 [+0.025, +0.225] |
| 5.762 | 30 / 145 / 26 | +0.183 [+0.100, +0.267] |

## Deviations from the prereg
1. **Panel size.** The prereg said to start with 32 prompts × 2 orders and extend to about 200 × 4 if timing allowed. The smoke test took about 1 s for one base prompt with its 4 orders (about 0.25 s per prompt-order), so the full panel ran directly; in the final runs each arm processed the 201 base prompts × 4 orders in 195–235 s after model load (from the probes' progress lines). The pilot subset (first 32 prompts, orders 0 and 1) is reported separately and gives the same metric value (0).
2. **Manifest version.** The first E-0011 runs failed because one retrieval gold ("zebra") is two tokens in the Qwen3 tokenizer. While E-0011 was running, the E-0012 executor regenerated the shared manifest with single-token-only vocabularies (74 code words, 24 letters). E-0011 adopted that frozen manifest (probe v3), so both probes use identical prompts. The 18 failed v1/v2 attempts recorded 2.615 GPU-h in `results/jobs.jsonl` (v1: 2.350 GPU-h over 9 jobs; v2: 0.266 GPU-h over 9 jobs). The round-0 report's "about 0.4 GPU-h" was wrong. Of the v1 figure, 2.020 GPU-h comes from four `s0le` jobs that Slurm had to cancel on node n83 (see Audit fix 1); for those the in-allocation end marker is missing, so the recorded time is the wrapper's wall time including queue wait, an over-estimate. No prompt was excluded in the final run.
3. **Known answer "FP16 against itself".** This was implemented as a second FP16 forward pass of order 0 inside the FP16 job, not as a separate FP16 arm.
4. **Correctness.** Correctness is the fraction of the 4 orders answered correctly. The prereg's "0.5 if one of two orders" rule is the 2-order special case. Discordance uses agreement over all 6 order pairs of the 4 orders.

## Compute
The measured total in `results/jobs.jsonl` is 3.69 GPU-h: smoke test 0.082, failed v1 attempts 2.350, failed v2 attempts 0.266, final v3 runs 0.993, and two CPU analysis jobs 0.0 (`results/provenance.json`, `totals_by_group`). The cap was 8. Wall-clock was dominated by the queue.

## Files
- `results/raw/*.npz`: per arm, the hidden states [201, 4, 4096], argmax ids, hook error and token counts. `fp16.npz` also holds gold ids, the competitor ids, the lm_head rows and the repeat pass.
- `results/summary.json`: all numbers above, including per-family energies and the pilot panel.
- `results/per_prompt.csv`: per-prompt, order-averaged energies and accuracy.
- `results/metrics.json`, `results/figures/*.png`, `results/figures.yaml`.
- `results/jobs/`: the Slurm submission scripts (`*.sbatch`) and stdout/stderr logs (`*.log`) for every job.
- `results/job_logs_txt/*.log.txt`: byte-identical copies of every `results/jobs/*.log`. The audit bundler skips files that match `*.log`, so the round-0 auditor never saw the logs.
- `results/provenance.json`, `results/provenance.csv`: one row per `jobs.jsonl` entry (Slurm id, probe version, arm, return code, recorded and in-allocation seconds, GPU-h, failure cause read from the log, log SHA-256), the orphan submission and its explanation, and GPU-h subtotals.
- `results/e0012_inputs/`: frozen copies of the E-0012 inputs to the discordance join, with `SHA256SUMS`.
- `code/provenance.py`, `code/archive_e0012.py`: the scripts that produce the two items above.

## Audit fix 1 (response to `audit_feedback.md`, round 0)

**Blocking issue 1: run provenance.** The logs were never missing on disk. Every job wrote its stdout/stderr to `results/jobs/<name>.log`, but the rloop audit bundler copies directories with `ignore_patterns("*.log")` (`rloop/loop.py`, `copy_any`), so the auditor received only the `.sbatch` files. I did not change the engine. Instead `code/provenance.py` copies all 30 logs to `results/job_logs_txt/<name>.log.txt` and reconciles the three records:
- `results/jobs.jsonl` has 30 rows, one per completed `rloop job` call: 1 smoke test, 9 v1 and 9 v2 failed main attempts, 9 v3 final main runs, the round-0 analysis, and this round's analysis. Each row has a matching `.sbatch` and `.log` file.
- One `.sbatch` file has no `jobs.jsonl` row: `20261203-035553_939f05_cpu_job` (Slurm job 1701625), the first smoke submission. The executor's session transcript records what happened. The executor ran the job command under `timeout 590`, and the job was still queued when the timeout killed the wrapper (shell exit 143), so no row was written. `squeue` showed 1701625 at elapsed 0:00 at 04:05:47 KST and back in PENDING at 04:16:51 KST. The executor cancelled it with `scancel 1701625` at 04:16:54 KST, while it was still pending. No log file exists, and Slurm creates the log only when a job starts, so the job never ran and used no GPU time. The smoke test that did run is `20261203-040553_137536_cpu_job` (Slurm job 1701770).
- `sacct` cannot be used for this cross-check: it is not permitted for this user (`/usr/bin/sacct: Permission denied`). The GPU-hours therefore come from rloop's in-allocation timing markers (`__RLOOP_T0`/`__RLOOP_T1` in each log), or from the wrapper's wall time when the end marker is missing.
- Failure causes read from the logs (`provenance.csv`, column `failure_cause`):
  - **v1, 9 jobs.** Eight jobs stopped at the assertion `answer not single-token 'zebra'`, after base prompt 21. The ninth, `s0le:5.762`, was still running when it was cancelled.
  - **v1, four `s0le` jobs on n83.** Three of them had already crashed on the same assertion, but their jobs did not end (the container did not exit); the fourth (`s0le:5.762`) was still running. The executor cancelled all four, and Slurm logged the cancellation at 04:57:02 KST. Because the end marker is missing, those rows record wrapper wall times of about 1,800 s each.
  - **v2, 9 jobs.** All failed before any prompt ran, at `assert len(MAN) == len(BASE)`. The cause was that E-0012 had rewritten the shared `manifest.json` from a list into a dict `{letters, values, prompts}`. v3 reads the new format.
  - **v3, 9 jobs.** All finished with rc 0 after processing 201/201 base prompts.
  - **Docker messages.** Some logs contain `Error response from daemon: rw layer snapshot not found`. These come from container cleanup after the Python process had exited. They did not affect any return code or result.
- Other jobs visible in `squeue` with ids in the same range (for example 1702481–1702487 and 1702604/1702606) belong to other experiments. No E-0011 `.sbatch` file names them.

**Blocking issue 2: the E-0012 join.**
- `code/archive_e0012.py` copies E-0012's `manifest.json` and its eight per-arm `raw/*.jsonl` files into `results/e0012_inputs/` and writes `SHA256SUMS`.
- `analyze.py` now reads only that archive. It aborts unless all of these hold:
  - every SHA-256 matches;
  - the manifest's (seed, j, 4 order hashes) equal the E-0011 FP16 archive for all 201 prompts;
  - every (arm, seed, j) key is unique, and the arm field equals the file name;
  - the key set is exactly 8 arms × 201 prompts (1,608 records, all present);
  - orders 0–3 appear in order;
  - each record's prompt hashes equal E-0011's;
  - each record's `gold_id` equals the gold token in E-0011's `fp16.npz`, and its gold string equals the manifest's;
  - every `ok` flag equals `pred_id == gold_id`.

  All checks passed. Correctness in the join is now computed from predicted ids and the E-0011 gold ids, not from E-0012's flags.
- **Reconciliation with local predictions** (`summary.json`, `e0012_reconciliation.pred_match_local`). E-0012's order-0–3 predictions equal E-0011's own argmax ids for the same arm and prompt in 96.5–99.6 % of the 804 prompt-orders per arm. The mismatches per arm are knap 12 / 7 / 7 / 3 and s0le 13 / 4 / 28 / 17 at 4.548 / 5.155 / 5.357 / 5.762 GiB. The two probes are separate programs and separate GPU jobs, so the mismatches are reported, not forced to zero. Accuracy differs by at most 0.5 percentage points between the two sources for every arm.
- **Discordance results.** The discordance table computed from E-0012 predictions is identical to round 0, as are the confidence intervals. A version computed only from E-0011's own predictions is reported next to it (see Results).

**Non-blocking items.**
- **Compute subtotal.** The failed-attempt subtotal is corrected to 2.615 GPU-h (see Deviations and Compute).
- **Smoke timing.** The smoke timing basis is now stated: one base prompt with 4 orders took 1 s, rounded. Peak memory was not recorded.
- **Hook error.** The hook-error bound now includes the FP16 reference: max 1.70e-3 for the reference and 1.74e-3 over all arms.

**Reruns.** This round ran no GPU jobs. One CPU job (`20261203-055911_9f41fb_cpu_job`, Slurm `cpu-max10`, 69 s, 0 GPU-h) ran `archive_e0012.py` and then the revised `analyze.py`:
```
JOB=".venv/bin/python -m rloop --root $PWD job --exp E-0011"; E=$PWD/experiments/E-0011
$JOB --gpus 0 --slurm=--partition=cpu-max10 --slurm=--qos=nogpu --slurm=--mem=32G -- bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "python3 -u $E/code/archive_e0012.py $PWD/experiments/E-0012/results $E/results && python3 -u $E/code/analyze.py $E/results $E/results/e0012_inputs"
python3 experiments/E-0011/code/provenance.py experiments/E-0011/results   # file bookkeeping only, run locally after all jobs
```
The primary metric, all energy means, all energy confidence intervals, the known-answer fixtures and the figures are unchanged from round 0, because the same raw arrays and the same bootstrap seed were used. `provenance.py` performs file copies and parsing only, so it was run locally and not through the job command.

# E-0004 execution report (audit-fix rounds 1 and 2): resampling all rows of a repeated question together in the archived knapsack − s0le verdict

## Summary
E-0004 asks whether the archived 95 % interval for "knapsack minus `s0le`" becomes wide enough to include zero at 5.155 GiB when all evaluation rows of the same underlying question are resampled together. The score is the 8-family macro of Qwen3-8B at 16K. This round fixes the four blocking issues from audit round 0 and reruns everything. The archived intervals were still reproduced exactly at all four budgets with the larger evaluation (HELMET-200). All known-answer tests passed, including a new test that the row control keeps each task's row count fixed. Under joint question resampling, the lower endpoint at 5.155 GiB is +0.054 macro points (simulation-error bounds [+0.045, +0.066]). At 5.762 GiB it is +0.392 ([+0.382, +0.403]). These values are unchanged from round 0, because the paired set did not change. No interpretation is made here; that happens in S8.

**Audit round 1 fix (this revision).** The one blocking issue was that the six scheduler logs named in `results/jobs.jsonl` were missing from the audit package. They were never missing on disk: the engine copies experiment directories into the audit bundle with a filter that drops every `*.log` file (`rloop/loop.py`, function `copy_any`, `ignore_patterns("*.log")`). Each log now also has an audit-visible copy `results/jobs/<name>.log.txt`, and `results/jobs/log_register_check.json` checks every register line against its log and submission script. All six pass. No experiment was rerun, and no number in this report changed.

## Question
With the paired observations and the archived task and family weights held fixed, does resampling underlying questions jointly widen the knapsack − `s0le` macro interval enough to include zero at 5.155 GiB? The second target is 5.762 GiB.

## Fixes for the audit round-0 blocking issues
1. **The row control pooled tasks inside shared-question groups.** Control rows are now stratified by (task, question-membership group). For example, the 30 questions shared by TREC coarse and fine become two strata of 30 rows each, one per task. This gives 29 strata over 4,050 rows (`results/fix1_full/log.txt` line 67).
   - New known-answer test KA5: on the shared-question toy, each task's row count is identical in every draw. Under the old pooled scheme the TREC-coarse count ranged over 16–44 (`sanity.json`).
   - `row_control_check.json` confirms one task per stratum for every task at all four budgets.
   - The control was rerun at seeds 17 / 31 / 53. At 5.155 the corrected control interval is [+0.089, +1.623], against [+0.094, +1.629] before the fix. The query/row-control width ratio is now 1.047 (1.045 before the fix).
2. **Pair validation.**
   - The script now inventories raw rows before any filtering (`raw_inventory.json` and `inventory_files.json`). It found 452 files, 0 unscored rows, 0 unparseable rows, and 0 files missing a required field.
   - Missing fields count as failures; they are no longer treated as equal.
   - Each task records its scorer field, gold-answer source and variant, and the configuration hash of each arm (`pairing_validation.json`).
   - HELMET rows store no gold field. Gold identity rests on prompt hash + task + dataset variant + source id, and this limitation is stated per task.
   - Results at all 14 (budget × evaluation-size) combinations: 0 excluded pairs, 0 unpaired rows, and 0 duplicate rows with inconsistent scores. The paired set is unchanged, so no downstream number changed.
3. **Question-key provenance** (`key_provenance.json`, log line 35).
   - **Source-id checks.** Per task, the source ids were checked against the frozen question keys. There were 0 splits. There was 1 merge, in LongBench triviaqa: two source ids carry the same question "what is the flavouring of the liqueur amaretto". It is reported and kept as one cluster.
   - **Tasks without source ids.** For json_kv, kilt_nq, kilt_triviaqa, kilt_hotpotqa, TREC coarse/fine, banking77 and clinic150, the stored id is just the row position. Their identity rests on E-0001's prompt-hash map, which was produced by re-running the HELMET loader; this is stated.
   - **TREC sampling frame.** All 200 LongBench-trec questions and 270 of the 275 HELMET-TREC keys are in the TREC test split; the other 5 HELMET keys come from the train split. The normalization collides 5 times in the TREC train split (examples listed) and 0 times in the test split.
   - **Cross-benchmark joins.** All 113 cross-benchmark joins are exact raw-text matches, with 0 ambiguous.
   - **Separate frames.** As the audit requested, the target endpoints were also computed with the HELMET and LongBench frames kept separate (`query_sepframe`). This gives 3,844 units, and the only multi-task group left is TREC coarse+fine (57 questions).
4. **Job logs.**
   - **Round 0.** Both round-0 scheduler logs are on disk in `results/jobs/`: smoke `20261203-023248_657baa_cpu_job.log` (Slurm 1700943) and full `…024244_cd7100…` (Slurm 1701004). Because the audit bundle drops `*.log` files, the auditor could not see them; see the round-1 fix below.
   - **Fix-round outputs.** Every fix-round output directory contains `run_manifest.json`, which records the script path, its sha256, argv and output directory. The sha256 of the executed script is `b25d1c31…98ba0`, identical to `code/e0004_cluster_boot.py`.
   - **Job records.** The `fix1_full` run has a measured record in `jobs.jsonl`: Slurm 1701280, rc 0, 920 s, log `…032520_e89602_cpu_job.log`. The record was written only when that job command returned.
   - **Re-run.** The same script was also run again through the job command into `results/final/`. Its endpoints are identical to `fix1_full` for every design and budget (maximum absolute difference 0.0), and its script sha256 is the same.

## Fix for the audit round-1 blocking issue (job-log provenance)
**Cause.** All six `*.log` files named in `results/jobs.jsonl` exist in `results/jobs/` and were written by Slurm through each submission script's `#SBATCH --output=` line. The engine strips `*.log` when it copies the experiment into the audit bundle, so only the six `.sbatch` files reached the auditor. The round-0 report sentence "the original logs are present" was true on disk but not in the bundle.

**Fix.** `code/e0004_verify_job_logs.py` (new, CPU-only, seconds) does two things. It writes `results/jobs/<name>.log.txt` for each register row; these are byte-for-byte the same text as the `.log` files, because no line matched the `HF_TOKEN` filter. It then writes `results/jobs/log_register_check.json`, which records each log's sha256 and the checks below. It was run once with `python3 -I experiments/E-0004/code/e0004_verify_job_logs.py`, locally and not through the job command. It is bookkeeping, not an analysis run, and running it as a job would add a seventh log that the bundle also drops.

**Checks per register line (all six pass).**

| Register line | Slurm job ID | Output directory | Log T1 − T0 (s) | Register secs | RUN MANIFEST |
|---|---|---|---|---|---|
| 1 | 1700943 | `results/smoke` (200 draws) | 561 | 561 | not printed by the round-0 script |
| 2 | 1701004 | `results/full` | 465 | 465 | not printed by the round-0 script |
| 3 | 1701121 | `results/fix1_smoke` (200 draws) | 654 | 654 | script sha256 `03ebd7d8…` (an earlier fix-round version, superseded) |
| 4 | 1701206 | `results/fix1_smoke2` (200 draws) | 600 | 600 | `b25d1c31…`, equal to `code/e0004_cluster_boot.py` |
| 5 | 1701280 | `results/fix1_full` (10,000 draws) | 920 | 920 | `b25d1c31…`, equal to the code copy |
| 6 | 1701430 | `results/final` (10,000 draws) | 971 | 971 | `b25d1c31…`, equal to the code copy |

For every line the script verifies five things:
- The `.sbatch` `--output=` path is exactly the log file named in the register.
- The `.sbatch` command line parses to the register's `cmd`.
- The log's `[cpu_job] <container>: <command>` line repeats the register command, and its container name (`leesangjun_actquant_<jobid>_<pid>`) contains the register's Slurm job ID. The same container name appears again at the end of the log, where the wrapper cleans up.
- The log's `__RLOOP_T1 − __RLOOP_T0` equals the register's measured seconds.
- The output-directory argument exists.

For lines 3–6 it also verifies that the log's RUN MANIFEST `out_dir` and `argv` equal that argument. It also checks that the results directory's `log.txt` first line and `run_manifest.json` equal the manifest printed in the scheduler log.

**Why `slurm_job_id` is null in `run_manifest.json`.** The analysis runs inside a docker container started by `cpu_job.sh`. `SLURM_JOB_ID` is not passed into that container, so the manifest's `host` field is the container's short ID. The link from manifest to Slurm job goes through the scheduler log instead. The scheduler log carries both the Slurm job ID (in the container name) and the identical RUN MANIFEST line.

## What was run (unchanged design)
- **Data.** Stored outputs only, with no new inference.
  - `s0le` arm: `save/awq_table/2611231600_Qwen3-8B_…_s0le`.
  - Knapsack arm: `save/awq_table/2611101700_Qwen3-8B_…_finals`.
  - Evaluations: `m_helmet200_a100`, `m_helmet50_a100` and `m_lb16k_a100`.
- **Archive reader.** `search/tests/analysis/power_read.py`. It resamples each task independently, using `rng(0)` and 2,000 draws.
- **Resampling designs.** In every design, each stratum's units are drawn with replacement. Every row of a unit takes that unit's multiplicity in both arms and all budgets. Task means are row-weighted, and then the archived macro weights are applied.

| Design | Unit | Strata | Role |
|---|---|---|---|
| `row` | Task row | Task | Archive-style |
| `row_control` | Task row | Task × membership group | Fixed in this round |
| `query` | Underlying question | Membership group | Primary |
| `query_sepframe` | Underlying question | HELMET and LongBench frames kept separate | New in this round |
| `document` | Source context for LongBench document tasks; query key otherwise | Membership group | Sensitivity |

- **Seeds.** 17, 31 and 53, with 10,000 replicates each (30,000 pooled). Endpoint simulation-error bounds are exact binomial order-statistic 95 % bounds.
- **Code.** `search/tests/rloop/e0004_cluster_boot.py`, with an identical copy in `code/`. `code/e0004_figures.py` builds `metrics.json` and the figure.

## Commands (repository root, job command, CPU, 0 GPUs)
```
.venv/bin/python -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop job --exp E-0004 --gpus 0 \
  --slurm=--partition=cpu-max10 --slurm=--qos=nogpu --slurm=--mem=32G -- \
  bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "python3 -u tests/rloop/e0004_cluster_boot.py <out_dir>"
# smoke runs: prefix E4_NR=200; out_dir = results/{smoke,fix1_smoke,fix1_smoke2}
# full runs:  results/full (round 0), results/fix1_full (fix round), results/final (re-run for job record)
python3 experiments/E-0004/code/e0004_figures.py experiments/E-0004/results fix1_full
```
**Environment.** The actquant docker image on cpu-max10, with numpy and scipy. Compute: 0 GPU-h; each full run takes about 10 CPU-minutes.

## Sanity / known-answer tests (all passed; `results/fix1_full/sanity.json`)
| Test | Expected | Observed |
|---|---|---|
| KA1: one ID per row; row vs query replicates | identical | identical |
| KA2: rows doubled under their own ID | unchanged | unchanged |
| KA3: independent rows doubled; width ratio | ≈ 0.707 | 0.706 |
| KA4: shared-query toy; task means | K/3 in every draw | yes |
| KA4: exact covariance | 1/18 = 0.0556 | 0.0556 (engine Monte Carlo 0.0555) |
| KA4: covariance with independent per-task draws | ≈ 0 | 0.00004 |
| KA5 (new): row-control task counts in the toy | fixed per task | fixed (old pooled scheme: 16–44) |

**Archive replay** (`archive_replay.json`). All 8 archived estimates and endpoints were reproduced at 2 decimals. For example, 5.155 GiB gives +0.8673 [+0.1129, +1.5973], against the archived +0.87 [+0.11, +1.60].

## Results: knapsack − s0le, 8-family macro (points), 30,000 pooled replicates (`results/fix1_full/endpoints.json`)
| Budget | Point | Row | Row control (fixed) | **Query (primary)** | Query lower-endpoint simulation bounds | Query, separate frames | Document |
|---|---|---|---|---|---|---|---|
| 4.548 | −1.310 | [−2.603, −0.028] | [−2.601, −0.013] | [−2.634, +0.032] | [−2.655, −2.615] | [−2.626, +0.007] | [−2.634, +0.040] |
| **5.155** | **+0.867** | [+0.091, +1.639] | [+0.089, +1.623] | **[+0.054, +1.660]** | **[+0.045, +0.066]** | [+0.058, +1.664] | [+0.066, +1.657] |
| 5.357 | −0.744 | [−1.408, −0.080] | [−1.413, −0.077] | [−1.484, −0.019] | [−1.496, −1.474] | [−1.481, −0.020] | [−1.470, −0.020] |
| **5.762** | **+1.056** | [+0.389, +1.734] | [+0.396, +1.715] | **[+0.392, +1.723]** | **[+0.382, +0.403]** | [+0.384, +1.720] | [+0.387, +1.724] |

**Seed-specific lower endpoints.** Query design at 5.155: +0.066 / +0.047 / +0.054. At 5.762: +0.393 / +0.397 / +0.389 (seeds 17 / 31 / 53). With frames kept separate, 5.155: +0.078 / +0.051 / +0.049.

**Query/row-control width ratios.** 1.030 at 4.548, 1.047 at 5.155, 1.096 at 5.357, and 1.009 at 5.762 GiB.

**Prereg prediction vs observation (factual).** C-0031 is the claim that repeated questions make the archived knapsack advantage look more precise than it is at 5.155 GiB. It predicted that the 5.155 GiB query-clustered interval includes zero; the observed lower endpoint is +0.054, which is positive and resolved by its simulation bounds. The registered falsifier is a positive query-clustered lower endpoint at both 5.155 and 5.762 GiB. Observed: +0.054 and +0.392.

**Unchanged from round 0.**
- Cluster structure: 143 cross-task clusters (TREC coarse/fine/LongBench-trec and 5 triviaqa questions).
- Shares of macro variance: msmarco rerank 33 % and qasper 24 % at 5.155 GiB.
- Leave-one-family-out at 5.155 GiB: the query-design lower bound crosses zero when RAG, ICL or SDQA is dropped (−0.184, −0.396, −0.296) and stays positive otherwise (`lofo_5155.json`).
- Discordant-pair listings: `discordant.json`.

**Final run.** `results/final/` holds a re-run of the same script and seeds through the job command. Its results are identical to `fix1_full`.

**Figure.** `results/figures/intervals_by_design.png` shows all five intervals per budget (`figures.yaml`). `results/metrics.json` holds per-seed lower endpoints per design at both targets.

## Deviations from the prereg
1. **No gold-answer log-prob audit.** The stored logit passes do not cover the `s0le` / knapsack discordant pairs. The prereg lets verified scored pairs stand without logits.
2. **HELMET question keys come from E-0001's prompt-hash map**, which was made by re-running the HELMET loader. For 8 HELMET tasks, no stored source id exists to cross-check them.
3. **Bootstrap draws are shared across the 4 budgets.** The row design is therefore not byte-identical to the archive's per-budget design. The exact archive replay is reported separately and matches.
4. **No separate within-task prompt clustering.** It is identical to the archive's row unit, because the archive deduplicates identical prompt hashes.
5. **Extra run.** The redundant `results/final/` re-run adds about 15 CPU-minutes and changes no number.
6. **Not yet recorded** in the knowledge engine or in the `search/PROJECT.md` pointer. The prereg requires the audit to come first.
7. **Diagnostics reported at task level only.** `per_task.json` reports per-task counts, unique IDs, cluster sizes, row and cluster variances, variance ratios, and covariance contributions to macro variance. Winner agreement is reported in aggregate. The prereg also asks for a per-family table and per-task interval-width ratios; these were not produced. The primary endpoints do not depend on them.
8. **Ten-budget per-task inventory at reduced precision.** `ten_budget_per_task.json` uses one seed (17) and 2,000 independent row-bootstrap draws per task. It does not use the registered 3 × 10,000 schedule, and a code comment saying 10,000 is wrong. These are auxiliary descriptive intervals and are not used for any decision.
9. **Within-task prompt clustering and budget sharing.** Within-task prompt clustering is represented by the archive's deduplicated prompt rows (item 4). Draws are shared across the four budgets (item 3).
10. **Extra sensitivity.** The separate-benchmark-frame sensitivity (`query_sepframe`) was added in round 1 at the auditor's request.

## Files changed outside the experiment directory
- `search/tests/rloop/e0004_cluster_boot.py`, created by the executor at the location the prereg names for new analysis code. The executed version (sha256 `b25d1c31…98ba0`) is identical to `code/e0004_cluster_boot.py`; an earlier version (`03ebd7d8…`) ran only in the `fix1_smoke` smoke run. No other project file was modified. The round-1 machine-readable report wrongly listed no outside changes and no deviations; this list and the deviations above replace it.

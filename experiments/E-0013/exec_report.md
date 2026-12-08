# E-0013 exec report (iteration 46, S7, attempt 3) — interim, status: running (pilot stage)

## Question
E-0013 asks how many configurations drawn uniformly from all memory-feasible compression allocations of Qwen3-8B at 16K context match or beat the knapsack baseline on fresh six-task items. The memory budgets are 5.155 and 5.762 GiB. It also asks whether that count survives a cluster bootstrap over items. The design is in `prereg.md`, which is unchanged.

## Where things stand
- **Attempt 1** (iteration 26, report in `attempts/attempt-1/exec_report.md`) stopped at sanity test 3, the token-for-token replay of the archived knapsack run.
- **Attempt 2** (iteration 38, report in `attempts/attempt-2/exec_report.md`) passed sanity test 3. The new scorer `code/e0013_score2.py --w_method awq --seed 0` builds weights with online AWQ (activation-aware weight quantization run fresh for each configuration), which is how the archive was produced. It matched all 20 archived HELMET-200 items on prompt hash, generated-token count and output text (SLURM 1711331, 0.61 GPU-h measured). An engine restart then killed attempt 2's pilot chain while its first step, panel prep (CPU only), was still running. No panel, draws, smoke test or pilot output was produced.
- **This attempt** starts clean in `results/` and relaunches the pilot chain. No main-sample scoring has been done, and no `lock.json` exists yet.

## Reused from earlier attempts (finished jobs with rc 0 and complete logs)
| Directory | Source job | Content |
|---|---|---|
| `results/frame/` | attempt 1, job 1701990 | Frozen frame (legal choices, byte costs, N_b bounds) and the outcomes of sanity test 1 (sampler uniformity) and the byte-formula test (both pass) |
| `results/fresh/` | attempt 1, job 1701973 | Verified-fresh cluster keys of the six tasks |
| `results/replay_awq/` | attempt 2, job 1711331 | Sanity test 3 rows (20/20 match) and timing; log copied to `results/logs/reused_replay_awq_job1711331.log` |

Earlier attempts' job records, totalling 1.19 GPU-h measured, are copied to `results/prior_attempts_jobs.jsonl` so that the prereg's spend tracking ("spent_so_far") counts them.

## What is running now (detached chain `code/run_pilot_chain.sh`, log `results/logs/pilot_chain.nohup`)
1. **Panel prep, in parallel.** Six CPU jobs run at once, one per task: `e0013_prep.py ... --max_m 100 --tasks <task>`, output in `results/panel/part_<task>/`. They run alongside one CPU job that makes the pilot draws (seed 9001, one per budget; these are excluded from all counts) and the 4-run config list `results/draws/cfgs_pilot4.json` (knap7 at 5.155 GiB, knap13 at 5.762 GiB, and the two pilot draws). SLURM jobs 1712103–1712109 started at 21:29.
2. **Merge.** `e0013_prep_merge.py` writes `results/panel/split.json` and `results/panel/panel_items.jsonl`, with tasks in the fixed order.
3. **Smoke test** (A100-80GB). Knapsack at 5.155 GiB on 1 panel item per task, output in `results/smoke/`.
4. **Timing pilot** (A100-80GB). The 4 runs at m = 10 clusters per task, output in `results/pilot/`.

Exact commands are in `code/run_pilot_chain.sh`. Every job goes through the rloop job command. The scorer for every arm is `e0013_score2.py --w_method awq --seed 0`.

After the pilot comes the projection T(n, m) = spent + (2n + 2)·(c_load + 6m·c_item) + replay. Then the ladder is chosen, the main seeds are fixed, `lock.json` is written, and the main runs, analysis and figures follow, all as the prereg specifies.

## Changes in this attempt
- `code/e0013_prep.py` has a new `--tasks` option, so each task can run in its own job. The per-task logic is unchanged. It calls `random.seed(42)` before each task load and uses the same hash split, so a task's output does not depend on which other tasks run in the same process. The reason: a single job spends about 65 minutes per QA task in HELMET's `load_data` map, more than 4 hours in total.
- New `code/e0013_prep_merge.py` concatenates the per-task outputs. It only manipulates files.
- Stale SLURM job 1711637 was cancelled. It was attempt 2's single-process panel prep and had survived the restart. It wrote to the same `results/panel/` path, so it could have raced with the merge.

## Deviations from the prereg (cumulative)
1. The sampler is floor-DP plus exact-byte rejection, with the same uniform target, and the canonical map is the identity. Both are carried over from attempt 1; the reasons are in that report.
2. All arms use online AWQ (`--w_method awq`), the archive's weight path, instead of the AWQ-table path. This is required for sanity test 3 to pass.
3. Results from earlier attempts are reused, as listed in the table above.
4. Panel prep runs as six per-task jobs that are then merged. The intended output is the same as a single all-task run. This has not been checked by comparison, because the single run never finished.

## Results so far
| Check | Predicted / required | Observed |
|---|---|---|
| Sanity 1: sampler uniformity (toy space) | chi-square p > 0.01 | pass (attempt 1) |
| Sanity 3: archived replay, 20 items | 20/20 token match | 20/20 match (attempt 2); mean score 0.750 |
| Sanity 2 (self-comparison), sanity 4 (planted effect) | exact zero; recovered | not run yet (analysis stage) |
| panel_winners_max_over_budgets | above 0.5 if C-0038 holds | no data yet |
| c0046_exceedance_flag | below 0.5 if C-0046 holds | no data yet |

## Files changed outside the experiment directory
- `search/tests/rloop/e0013_prep.py` (now has `--tasks`)
- `search/tests/rloop/e0013_prep_merge.py` (new)
- Earlier attempts added `search/tests/rloop/e0013_score2.py`, `e0013_mkcfgs.py` and the other `e0013_*.py` files.

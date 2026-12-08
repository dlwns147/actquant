# E-0023 exec report — paired scoring of the hard-cap grid and the knapsack (status: done)

We scored four configurations on the same 600 fresh diagnostic questions on A100-80GB, with seed 0 and greedy decoding. At each primary memory cap, the hard-cap grid pick was compared with the intact knapsack final. At both caps the 97.5% paired interval for "grid minus knapsack" includes zero:
- 5.155 GiB: −0.33 pp, interval −2.67 to +2.00
- 5.762 GiB: +0.50 pp, interval −1.17 to +2.33

All integrity, provenance, logit and known-answer checks passed. Nine first-token/argmax mismatches were investigated and all are exact bf16 logit ties.

**Question.** At each primary cap, which configuration leads on the six-task diagnostic panel, and how precisely is the lead estimated? The grid arm is the hard-cap grid pick from E-0021 (grid-cap replay). The knapsack arm is the intact knapsack final.

## What was run
| cap (GiB) | cap bytes | grid arm | grid bytes | knapsack arm | knapsack bytes |
|---|---|---|---|---|---|
| 5.155 | 5,535,139,102 | grid344 (`iter_0.stats` archive[344]) | 5,533,326,336 | knap7 (finals idx 7) | 5,535,126,336 |
| 5.762 | 6,186,900,389 | grid89 (archive[89]) | 6,175,729,248 | knap13 (finals idx 13) | 6,186,885,792 |

Source: `results/prep/manifest.json`. All four configurations are at or below their caps.

Within a budget, only the architecture differs between the two arms. Everything else is fixed:
- Qwen3-8B with a 16,384-token context
- online AWQ (`--w_method awq`) and KIVI+ThinK KV-cache quantization
- seed 0, greedy decoding, native HELMET scorers
- the E-0013 panel: 100 clusters for each of json_kv, kilt_nq, kilt_triviaqa, kilt_hotpotqa, icl_banking77 and icl_clinic150

Each configuration was decoded once.

## Commands
Run from the search root (`/NAS/SJ/actquant/search` in the container), through `python -m rloop job … -- bash cpu_job.sh "<cmd>"`. GPU steps used A100-80GB with QOS add_hpgpu; CPU steps used cpu-max10 with QOS nogpu.
```
python3 -u <E>/code/prep.py --out <E>/results/prep                                    # CPU: lock + verify
python3 -u <E>/code/analyze.py --exp <E> --known_only                                 # CPU: known-answer tests
python3 -u tests/rloop/e0013_score2.py --w_method awq --seed 0 --cfgs /tmp/t12_grid_smoke.json \
   --panel ../rloop/experiments/E-0013/results/panel/panel_items.jsonl --tasks json_kv --m 1 --out /tmp/t12_grid_smoke_out   # smoke
python3 -u tests/rloop/e0013_score2.py --w_method awq --seed 0 --cfgs <E>/results/prep/cfg_<cfg>.json \
   --panel ../rloop/experiments/E-0013/results/panel/panel_items.jsonl --m 100 --out <E>/results/runs/<cfg>                  # x4
python3 -u <E>/code/analyze.py --exp <E>                                              # CPU: analysis + figures
python3 <E>/code/tie_check.py <E>                                                     # first-token tie resolution
```
`code/driver.sh` runs the smoke test, checks it with `code/check_smoke.py`, and only then launches the four full runs.

The scorer is `tests/rloop/e0013_score2.py`, unchanged. No file outside the experiment directory was changed.

## Checks
- **Prep:** 39 of 39 checks passed (prep job log).
  - Grid hashes and bytes match E-0021, and all arms are within their caps.
  - Each task has 100 unique clusters, and they are the first 100 of `panel_order`.
  - The reserved set, recomputed from `fresh_keys.json`, matches `reserved_sha256`, and no panel cluster is in it.
  - No query is shared across tasks.
- **Known-answer tests:** 3 of 3 passed (`results/analysis/known_answer.json`).
  - Identical arms give 0 in all 10,000 draws.
  - Changing one of 100 synthetic zeros to one raises the macro by exactly 1/6 pp.
  - A changed prompt hash rejects the pair.
- **Smoke:** passed (`results/smoke/smoke_check.json`). All expected fields are present, including memory_bytes 5,533,326,336 and finite top-20 logits.
- **Full-run integrity** (`results/analysis/summary.json`):
  - Each arm has 600 of 600 rows, and memory bytes match the manifest.
  - Prompt hashes are identical across all 4 arms for every item, so 0 pairs were rejected.
  - There are 0 nonfinite or placeholder logit rows and 0 empty generations.
- **Pilot reproduction:** E-0013 pilot knap7 and knap13 (60 rows each) match the new runs exactly on 60 of 60 rows each, for prompt hash, text and score.
- **First token vs. argmax:** 9 of 2,400 rows had a first generated token different from `top20_ids[0]`: 4 kilt_nq rows in knap7/grid344 and 5 rows across the 5.762 GiB arms. In all 9 the generated token's logit exactly equals the maximum logit, a bf16 tie (`results/analysis/first_token_ties.json`). They are resolved, kept, and not excluded.

## Results
Primary metric: grid minus knapsack in percentage points, as the equal-weight mean of six task differences. There are 100 clusters per task and one decoding run per configuration (seed 0). Intervals are two-sided marginal 97.5% percentile intervals from 10,000 paired cluster-bootstrap draws (seed 0, stratified by task, with the same draws for both budgets and arms). Sources: `results/metrics.json` and `results/analysis/summary.json`.

| cap | grid − knapsack (pp) | 97.5% interval (pp) | bootstrap SD (pp) | prereg readout | observed outcome |
|---|---|---|---|---|---|
| 5.155 GiB | −0.33 | [−2.67, +2.00] | 1.05 | lower > 0 → grid leads; upper < 0 → knapsack leads | interval includes zero |
| 5.762 GiB | +0.50 | [−1.17, +2.33] | 0.77 | same | interval includes zero |

Per task, native score % for grid / knapsack, and difference in pp (`results/analysis/task_table.csv`):

| task | 5.155: grid344 / knap7 (diff) | 5.762: grid89 / knap13 (diff) |
|---|---|---|
| json_kv | 100 / 99 (+1) | 100 / 100 (0) |
| kilt_nq | 39 / 39 (0) | 46 / 46 (0) |
| kilt_triviaqa | 80 / 82 (−2) | 87 / 84 (+3) |
| kilt_hotpotqa | 43 / 42 (+1) | 46 / 47 (−1) |
| icl_banking77 | 82 / 84 (−2) | 85 / 83 (+2) |
| icl_clinic150 | 89 / 89 (0) | 95 / 96 (−1) |

Output types and truncation:
- All 2,400 outputs were parsed.
- json_kv hits max_new_tokens = 100 in all rows for every arm; it is scored by substring exact match.
- Truncation (hit_max) at 5.155 GiB, grid vs knapsack: kilt_nq 13 vs 6, hotpotqa 10 vs 4, triviaqa 3 vs 3.
- Truncation at 5.762 GiB: kilt_nq 7 vs 6, hotpotqa 3 vs 6, triviaqa 3 vs 2.
- There is no truncation on the ICL tasks.

Planning inputs (`summary.json` → `covariance`):
- RMS within-task paired SD: 0.259 at 5.155 GiB and 0.187 at 5.762 GiB (unit score scale). The prereg's precision condition for a 3-point gap was below about 0.33.
- Correlation of the macro across budgets over the bootstrap draws: −0.010.
- Task-level paired variances and cross-budget covariances are listed in the same file.

Timing (`results/runs/*/timing_x.json`): load (sample) took 475–588 s and the 600 items took 1,437–1,519 s per configuration.

Not scored here: the other eight budgets and the historical eight-family verdict.

## Compute
Measured in `results/jobs.jsonl`:

| job | GPU-h |
|---|---|
| smoke | 0.154 |
| full_grid344 | 0.668 |
| full_knap7 | 0.607 |
| full_grid89 | 1.782 |
| full_knap13 | 1.781 |
| **total** | **≈ 4.99** |

The CPU jobs used 0 GPU-h. The total is under the 8 GPU-h cap.

The grid89 and knap13 job records (≈ 6,414 s each) are much longer than their in-job timing (about 2,000 s). The wrapper's recorded time probably includes time spent waiting for the cluster.

## Deviations from the prereg
- **One-item run:** the engine's automatic one-item run failed (rc 127) because it executed the prereg's prose description as a command. The actual one-item command was then run as written and passed.
- **Cancelled job:** a first foreground smoke submission (SLURM 1714993) was cancelled while still pending, before it used any compute, after my tool timed out. It was resubmitted through the detached driver.
- **Pilot rows:** E-0013 pilot rows were not reused. All 600 items were rescored for all four arms, and the pilot rows serve only as a reproducibility check (60 of 60 exact matches per knapsack arm).
- **Interval type:** the prereg calls the intervals both "simultaneous" and "two-sided 97.5% marginal". Marginal 97.5% intervals were computed, which give Bonferroni-simultaneous 95% across the two budgets.
- **Crashed job record:** `jobs.jsonl` keeps a failed row (`20261204-043815_8f182d_known_answer`, rc 1). The analysis script put numpy booleans into `known_answer.json`, giving `TypeError: Object of type bool is not JSON serializable`. The fix wraps those values in `bool(...)` (`code/analyze.py` lines 49-57). The known-answer test was rerun through the job command (`..._known_answer2`, rc 0) before the real analysis (`..._analyze`, rc 0). The crash came before any results existed, so no result was affected and no run was repeated.
- **Extra outputs:** `metrics.json` also includes `grid_minus_knapsack_macro_pp`, the exact panel value. `per_unit.jsonl` holds per-cluster scores for each arm and per-cluster paired differences in pp.
- **Local runs:** the tie check (`code/tie_check.py`) and one known-answer test were run on the login node as trivial file reads. The known-answer test was also rerun through the job command.

## Figures
Listed in `results/figures.yaml`:
- `figures/paired_diff.png`: per-task and macro differences with 97.5% intervals.
- `figures/task_scores.png`: native score per arm.

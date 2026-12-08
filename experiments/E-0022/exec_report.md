# E-0022 exec report (final)

E-0022 (band-uniform random allocations vs the knapsack, redesign of E-0020/E-0013) ran in full on panel P1. On 600 fresh items (100 clusters x 6 tasks), none of the 20 random
allocations per budget matched or beat the knapsack, at 5.155 GiB or at 5.762 GiB, so there was nothing to replicate on panel P2. All sanity tests passed.
Measured compute: 26.39 GPU-h (sum of `gpu_h` in `results/jobs.jsonl`). The prereg's P1 estimate was about 26 GPU-h, with a 45 GPU-h hard stop.

**Question.** On two frozen, disjoint fresh six-task panels, how many of 20 band-uniform random allocations per budget (memory within 0.05 GiB below 5.155 / 5.762 GiB)
match or beat the knapsack, and does that count survive item resampling and replication?

## What was run
- **Treatment ("band_uniform"):** 20 random draws per budget, uniform over the allocations whose memory is within 53,687,091 B below b = floor(budget x 2^30) bytes.
  Seeds: 515501 (5.155 GiB) and 576201 (5.762 GiB). Draws are in `results/draws/draws_band_<b>.json`. Deficits from b range from 431,518 B to 53,386,949 B (`results/analysis/per_config.csv`).
- **Baseline:** the knapsack, `archs.csv` row 7 (5.155 GiB, 5,535,126,336 B) and row 13 (5.762 GiB, 6,186,885,792 B). It saw the same items in the same order.
- **Model and scorer:** Qwen3-8B, 16K context, AWQ weights + KIVI/ThinK KV, scorer `tests/rloop/e0013_score2.py --w_method awq --seed 0` (unchanged), one seed (0), A100-80GB.
- **Metric:** D = equal-weighted six-task mean of the per-cluster paired difference (draw minus knapsack of the same budget). An apparent winner has D_P1 >= 0.
  Bootstrap: B = 2,000 resamples of P1 clusters within each task, shared across all configurations.

## Commands (from the repository roots)
- Step 0 (CPU, Slurm job 1714738): `tests/rloop/e0013b_build.py` through `rloop job --gpus 0 --slurm=--partition=cpu-max10 ...`. Log: `results/jobs/20261204-032646_c47342_step0.log`.
- Archived replay: job `20261204-060713_eba2ae_replay`. One-item smoke run: `..._smoke` (prereg one-item command, `--m 1`).
- P1 scoring: `python3 code/launch_scoring.py p1`. This launched 15 jobs through the job command (14 jobs x 3 configurations, plus 1 determinism repeat). All 15 ended with rc = 0, and every output has 600 rows (`results/p1/*.jsonl`, `results/p1_rep/`).
- Analysis (CPU, local): `cd search && python3 -u tests/rloop/e0013b_analyze.py <exp>/results`. Log: `results/logs/analyze_p1.txt`. Outputs: `results/analysis/analysis.json`,
  `per_config.csv`, `bootstrap_W.npz`, `nominees.json` (empty), `results/metrics.json`.
- Figures and per-unit file: `python3 code/make_figures.py`, which reads only `analysis.json` and `metrics.json`.

## Sanity / known-answer tests (all passed)
| Test | Result | Source |
|---|---|---|
| 1 toy band uniformity, 2 band count float64 vs big-integer, KA-memory (52 configurations, max diff 0 B), 3 all 40 draws in band, bytes equal `get_net_info` | pass | `results/step0/frame.log`, `results/step0/draw_*.log` |
| 4 archived replay, knapsack row 7 on 20 HELMET-200 items | `REPLAY PASS` | `results/jobs/20261204-060713_eba2ae_replay.log` |
| 5 self-comparison (both knapsacks) | D = 0, max task diff 0, max bootstrap 0, counts as match | `analysis.json` `sanity` |
| 6 planted +2 points | D_obs = 0.0200, 95% interval [-0.0133, 0.0517] contains 0.02 | same |
| 7 determinism (band_5.155_00 run twice) | 600 of 600 scores and 600 of 600 token sequences identical | same |
| 8 panel checks | P1 rebuild hash equal; no overlap with historical items; P1 and P2 disjoint; 100 clusters per task | `results/panels.json` |

## Results (one scoring seed, 20 draws per budget, P1 = 100 clusters per task; scores are fractions, and "points" = x100)
| Quantity | 5.155 GiB | 5.762 GiB | Source |
|---|---|---|---|
| Apparent winners W_P1 (of 20) | 0 | 0 | `analysis.json` `budget_*` |
| Bootstrap share with W = 0 | 1.000 | 0.9975 | same |
| D_P1 over draws: min / median / max | -0.273 / -0.200 / -0.138 | -0.180 / -0.086 / -0.037 | same |
| Nearest miss (95% bootstrap interval) | band_5.155_05: -0.138 [-0.173, -0.103] | band_5.762_13: -0.037 [-0.060, -0.012] | `per_config` |
| Prevalence, one-sided 95% upper bound (exact) | 13.9% | 13.9% | same |
| Knapsack task means P1 (json_kv, nq, triviaqa, hotpotqa, banking77, clinic150) | 0.99, 0.39, 0.82, 0.42, 0.84, 0.89 | 1.00, 0.46, 0.84, 0.47, 0.83, 0.96 | same |
| Confirmed winners (P2) | 0 (no nominees) | 0 (no nominees) | `nominees.json` |

Prediction-block metrics (`results/metrics.json`, a single value each):
| Metric | Prereg threshold | Observed |
|---|---|---|
| c0038_refuted_flag (kill C-0038) | above 0.5 | 1 (W = 0 at both budgets, joint reproduction 0.9975) |
| c0038_supported_flag (win C-0038) | above 0.5 | 0 |
| c0046_refuted_flag (kill C-0046) | above 0.5 | 0 (0 confirmed winners) |
| jsonkv_nearmiss_share (C-0079, C-0055) | above 0.5 | 0.703 (1,126 of 1,602 failed json_kv outputs over the 40 draws) |
| jsonkv_rival_value_share (C-0043) | above 0.25 | 0.058 (93 of 1,602) |

Secondary results (`analysis.json`):
- **json_kv failure typology by budget.** Failed outputs: 1,238 of 2,000 at 5.155 GiB and 364 of 2,000 at 5.762 GiB.
  Near-miss share: 0.683 at 5.155 GiB and 0.772 at 5.762 GiB. Other-record-value share: 0.040 and 0.118. Degenerate-repetition share: 0.318 and 0.148.
  The contexts of all items could be parsed (not_assessable = 0).
  Knapsacks: 1 failed of 100 at 5.155 GiB (a near-miss) and 0 failed of 100 at 5.762 GiB.
- **Format failures per task (knapsack vs mean over draws).** At 5.155 GiB: kilt_nq 6 vs 17.4, kilt_triviaqa 3 vs 14.35, kilt_hotpotqa 4 vs 22.15, json_kv 0 vs 7.65.
  At 5.762 GiB: kilt_nq 6 vs 19.4, kilt_hotpotqa 6 vs 17.45, kilt_triviaqa 2 vs 7.6. Banking77 and clinic150 stay at or below 0.25 on average.
  No winner exists, so no draw is flagged "format-driven". The nearest-miss qualification is in `analysis.json` `qualification`.
- **Per-task differences.** At 5.762 GiB the best single-task difference is +0.02 (banking77) and +0.01 (kilt_nq, kilt_triviaqa). At 5.155 GiB every per-task maximum is below 0.
  The largest losses are on json_kv: median -0.665 at 5.155 GiB and -0.17 at 5.762 GiB.

Figures (`results/figures.yaml`): `figures/draw_vs_knapsack.png`, `figures/per_task_diff.png`, `figures/jsonkv_typology.png`.

## Deviations from the prereg
1. **Restarts.** Engine restarts killed the local launchers (`run_phase1.sh`, then `run_phase1b.sh`). The runs resumed with the same commands.
   The step-0 job (Slurm 1714738) and a CPU-only placeholder job `code/wait_step0.sh` (Slurm 1715366, computes nothing; it only let the engine wait for step 0) lost their
   `rloop job` wrappers, so they have no `jobs.jsonl` rows. Both were CPU-only (0 GPU-h).
2. **No P2 scoring.** There were no apparent winners, so nothing was run on P2, including the knapsacks on P2. The prereg's replication step only exists to confirm
   nominees, and no flag depends on it when W = 0.
3. **Analysis run locally.** The analysis (CPU, a few seconds) ran directly, not through the job command.

## Files changed outside the experiment directory (all new; no existing probe edited)
`search/tests/rloop/e0013b_frame.py`, `e0013b_sample.py`, `e0013b_build.py`, `e0013b_analyze.py`.

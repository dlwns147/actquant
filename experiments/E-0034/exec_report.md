# E-0034 exec report — Pooled recovery from half-batch compression search

The replay ran on one logged Qwen3-8B compression search (200 batches of 50 proposals, ten memory caps). Five policies each picked 25 of every 50 proposals before seeing their scores. All 22 sanity and integrity checks passed. Allocation coverage, the policy behind claim C-0126, recovered less pooled gain than the strongest rival in every slice and under every single-round deletion. The prereg's kill indicator is 1 and both win indicators are 0.

**Question.** Does allocation coverage (C-0126: pooled allocation-distance coverage improves gain recovery) recover at least 10 percentage points (pp) more of the available calibration gain than the strongest equal-count rival, in both the overall and the late (rounds 100–200) pooled slices, after any single-round deletion?

## What was run
- **Runner:** `/login2-data/leesangjun/SJ/actquant/search/tests/rloop/pooled_feasible_cover_replay.py` (new file, outside the experiment directory). It is a CPU-only replay. Memory comes from `utils.func.compute_memory` with these settings: weight group 128, 16,384-token context, residual 128, ThinK residual 32, attention sink 8.
- **Policies, 25 of 50 rows per batch:**
  - `allocation_cover`: the claimed policy, greedy max-min normalized Hamming coverage across the caps each row fits.
  - `gib_cover`: the same algorithm with absolute GiB distance.
  - `first25`: the first 25 archived rows.
  - `uniform`: the exact expectation over a uniform random subset, computed with rank weights.
  - `score_rank`: ranks rows by the mean calibration score of the nearest earlier rows by Hamming distance.

  The comparison point is the full batch of 50. Recovered gain for one cap and round is (I − min(I, J_s))/I, where I is the entering incumbent score and J_s is the best feasible selected score. Pooled recovery is summed recovered gain divided by summed full-batch gain, × 100.
- **Commands** (from `/login2-data/leesangjun/SJ/actquant/rloop`):
  - Smoke: `python -m rloop job --exp E-0034 --gpus 0 --slurm=--partition=cpu-max10 --slurm=--qos=nogpu --slurm=--mem=32G -- bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "cd /login2-data/leesangjun/SJ/actquant/search && python3 -B -u tests/rloop/pooled_feasible_cover_replay.py --round 1"` → `results/smoke_round1/`
  - Full: the same command with `--all-rounds` → `results/` (Slurm job 1718273, rc 0, 232 s wall, 49.8 s of compute).
  - Post-processing: `python3 experiments/E-0034/code/finalize.py`, which reads `results/summary.json` and writes `metrics.json`, `per_unit.jsonl` and the figures.
- **Environment:** Slurm `cpu-max10` partition, host n4, no GPU, git b6866a6. Input SHA-256 hashes are in `results/jobs.jsonl`.

## Sanity checks (`results/summary.json` → `checks`): all 22 pass
- **Archive integrity:** 520 seed rows, all 200 append boundaries, exactly ten caps, and all ten final minima matching `archs.csv`.
- **Planted row:** one feasible improving row gives exactly 50% expected uniform recovery.
- **Eligibility:** exact-cap eligibility, exclusion of an over-cap representative, incumbents within cap, and positive feasible entering scores.
- **Selections:** 25 unique IDs per policy; selections unchanged when current scores are permuted and when row order is permuted.
- **Decision rule:** the +10 pp and 0 pp boundaries are inclusive.

## Results (one search trace, n = 1; source: `results/summary.json`, `results/metrics.json`)
| Quantity | Predicted for win | Observed |
|---|---|---|
| Overall, minimum advantage over the strongest rival, all deletions (pp) | ≥ +10 | −53.40 |
| Overall, maximum advantage (pp) | > 0 (kill if ≤ 0) | −18.71 |
| Overall, no deletion (pp), strongest rival = `score_rank` | — | −35.39 |
| Late, minimum advantage (pp) | ≥ +10 | −84.34 |
| Late, maximum advantage (pp) | — | −70.81 |
| Late, no deletion (pp), strongest rival = `score_rank` | — | −76.81 |
| `overall_margin_met` / `late_margin_met` / `overall_no_advantage` | 1 / 1 / 0 | 0 / 0 / 1 |

Pooled recovery in the full slices, in % of full-batch gain:

| Slice | allocation_cover | gib_cover | first25 | uniform | score_rank |
|---|---|---|---|---|---|
| Overall | 34.95 | 55.09 | 38.84 | 51.39 | 70.34 |
| Late | 9.15 | 33.80 | 39.69 | 50.00 | 85.96 |

Secondary results:
- **Productive rounds** (rounds with any full-batch gain): 38 overall and 12 late. The largest single round supplies 20.5% of the overall gain (round 3) and 20.6% of the late gain (round 169).
- **Per-cap recoveries** are in `summary.json` → `per_cap`. Cap 6.165 GiB has no available gain, so its ratio is marked undefined (null).
- **Target-cap rounds** (`target_final_rounds`):
  - 5.155 GiB, round 174: allocation_cover recovers 0. gib_cover, first25 and score_rank each recover the full 0.0166 gain.
  - 5.762 GiB, round 149: allocation_cover and score_rank recover the full 0.0115 gain. gib_cover and first25 recover 0.

Raw data:
- Per round, cap and policy: `results/round_cap_policy.csv`.
- Selected row IDs: `results/selections.jsonl`.
- Per-deletion advantages: `results/per_unit.jsonl`.
- Figures: `results/figures/pooled_recovery.png` and `results/figures/deletion_advantage.png`.

## Deviations
1. **Smoke-job compute record.** The smoke job's wrapper was stopped by a 10-minute shell timeout while Slurm sat in the `cpu_job.sh` cleanup step; the Python part had finished in 6.6 s. The engine later adopted the job into `jobs.jsonl` as `gpus: 1, gpu_h: 0.243`, but the job ran on the CPU partition with no GPU. The real GPU use is 0.
2. **Uniform-expectation arithmetic.** After the smoke test, the uniform expectation was changed to Σw_k(I−s_k)/I instead of (I−Σw_k s_k)/I. The two are mathematically identical; the change removes a −2e-16 rounding artifact.
3. **Precheck unit count.** The precheck reports that each indicator has 1 unit, against "520" taken from the prereg's Size line. The prereg defines one search trace, and its indicators are single pooled values, so there is exactly one unit; 520 is the number of seed evaluations. I did not add artificial units. The per-deletion advantages are in `per_unit.jsonl`.

## Changed files outside the experiment
- `/login2-data/leesangjun/SJ/actquant/search/tests/rloop/pooled_feasible_cover_replay.py` (new)

## Fix round 1 (precheck: indicators have 1 unit, Size line says 520)
No rerun and no change to results. The registered design is one search trace (Size: "One independent search trace, with 520 seed evaluations and 200 batches"). Each of the three decision indicators is a single pooled value by the prereg's own definition, so 1 unit is the registered size. The 520 counts seed evaluations, which are sanity-checked (`seed_rows_520`: true) but are not units of the indicators. I did not pad `metrics.json` with artificial units. This is reported as deviation 3 above. The finer-grained evidence is in `results/per_unit.jsonl`: 39 overall and 13 late deletion rows, plus per-policy pooled recoveries.

## Fix round 2 (same flag, round 1 of the pre-audit check)
No rerun; results are unchanged. The check (`rloop/viz.py`, `recheck`) reads the first number followed by a unit word in the prereg's Size line. That is "520 seed" (seed evaluations), and it requires 520 per-unit values for each indicator. Each indicator is one pooled value over one trace by the prereg's definition (`results/metrics.json` has one value; `per_unit.jsonl` has one row each). Repeating or copying that value 520 times would be invented data, so I did not do it. The check's own message allows "report the deviation", which is done here (deviation 3). The engine's recomputed verdicts agree with `metrics.json`: the check reports no metrics-vs-per_unit mismatch.

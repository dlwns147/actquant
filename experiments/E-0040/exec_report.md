# E-0040 exec report — Batch gain at deployment caps (C-0139)

E-0040 replays two logged compression-search trajectories (Llama-3.1-8B-Instruct, 199 rounds; Qwen3-8B, 200 rounds). In each round,
seven selection rules shortlist the same number of proposals, k = min(25, round size), before the scores are revealed. The replay then
counts how many complete evaluations each rule needs before its shortlist contains the archived best feasible score at the 5.155 GiB and
5.762 GiB memory caps. All input and sanity checks passed. The preregistered decision indicators are **withheld**: on Llama the 5.762 GiB
target is already in the 520-row seed set, so that cell is uninformative. In the three informative cells, the joint cap-gain rule missed
two targets and tied the fastest rival in the third.

## Question
Does greedy joint cap gain reach both archived target scores, on both trajectories, at least one nominal shortlist (25 evaluations)
earlier than the fastest comparator?

## What was run
- Script (new, outside the experiment dir as the prereg's one-item command requires):
  `/login2-data/leesangjun/SJ/actquant/search/tests/rloop/deployment_cap_gain_replay.py` (identical copy: `code/deployment_cap_gain_replay.py`).
  Output post-processing: `code/make_outputs.py`. Input inspection: `code/inspect_inputs.py`.
- Policies per round, all locked before the round's scores are revealed. Every policy sees the same prior rows, entering incumbents and forecast.
  The forecast is the mean score of the prior rows at minimum Hamming distance over per-layer settings.
  - `cap_gain` (treatment): greedy maximization of the sum over 10 caps of max_i g_ic, where g_ic = max(0, 1 − forecast_i / I_c) for rows within cap c.
  - Rivals (fastest per cell): `cap_gain_rank` (singleton rank by the sum of g_ic), `score_rank` (forecast ascending, rows fitting any cap
    first), `cap_proximity` (smallest slack below the tightest cap a row fits), `first_k` (archived order) and `hv_mag` (greedy
    magnitude hypervolume improvement). `hv_mag` ports `tests/elite_search.py --hvi_value mag --hvi_space 4d`: axes are attention bits, MLP bits,
    effective KV bits and ln score; a 17-node quantile grid per cost axis; prior-only staircase; reference = max prior ln score; Kriging believer.
  - Controls reported separately: `bytes_under_cap` (per cap, the k rows with the most bytes under that cap, blind to score), `oracle`
    (the k best realized feasible scores of the batch) and `full_batch` (all proposals of every round).
- Ties: SHA-256 of the canonical allocation JSON, then row ID.
- Bytes are recomputed with `utils.func.compute_memory` at 16,384 tokens, residual 128, ThinK residual 32, sink 8 and weight group 128.
  Caps are floor(CSV budget × 2^30) bytes.
- Target per cap: the minimum score among feasible rows in the verified prefix (Llama rows 0–10469, i.e. 199 logged rounds; Qwen rows 0–10475).
- Timing: the cumulative number of shortlisted evaluations (Σ k) at the end of the first round whose shortlist contains a row at or below the target.
  The total replay cost is H = 4975 (Llama) and H = 5000 (Qwen) evaluations.

## Commands (from `/login2-data/leesangjun/SJ/actquant/rloop`)
```
python3 -m rloop --root . job --exp E-0040 --gpus 0 --slurm=--partition=cpu-max10 --slurm=--qos=nogpu --slurm=--mem=32G -- \
  bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "cd /login2-data/leesangjun/SJ/actquant/search && python3 -B -u tests/rloop/deployment_cap_gain_replay.py --archive qwen-genome --round 1 --smoke"
python3 -m rloop --root . job --exp E-0040 --gpus 0 --slurm=--partition=cpu-max10 --slurm=--qos=nogpu --slurm=--mem=32G -- \
  bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "cd /login2-data/leesangjun/SJ/actquant/search && python3 -B -u tests/rloop/deployment_cap_gain_replay.py --archive all"
python3 experiments/E-0040/code/make_outputs.py experiments/E-0040/results
```
Environment: Slurm CPU partition, 0 GPUs. The full replay took 104.9 s of wall time (`results/summary.json` runtime_s).
Job logs: `results/jobs/20261204-165128_a2826b_cpu_job.log` (smoke) and `results/jobs/20261204-165301_094172_cpu_job.log` (full).
The engine's first one-item pre-run (rc 2) failed only because the script did not exist yet. A second smoke attempt crashed on JSON
encoding of NumPy booleans and was fixed.

## Checks (all from `results/summary.json`; `all_checks_passed: true`)
- Known answer: greedy picks candidates 0 and 2 with a value of 1.6. Exact-cap inclusion holds. A planted late hit gives a lead of 25. A
  right-censored miss cannot win. The decision boundary is inclusive. Hypervolume quadrature = exact union of boxes = 16.325.
- Inputs: the protocol is constant across rounds. The 520 seed rows match the seed file named in each archive. The first round has 50 rows,
  append boundaries increase and every round has ≤ 50 rows. Llama has 10520 rows = the 199-round prefix plus an unlogged 50-row tail; Qwen
  has 10476 rows = its prefix. All scores are finite and positive. The 10 CSV caps are present, and CSV memory recomputes within 1e-3 GiB.
  The archived weight bits = the numel-weighted split + 0.25 bit (group-128 scale overhead).
- Replay: selections are unique, selections are invariant to permuting current and later scores (checked every 10th round), entering
  incumbents are positive and within their caps.
- Llama tail sensitivity: the unlogged 50-row tail does not change the target at either primary cap (`tail_changes_target: false`).

## Results (one deterministic replay per trajectory; no seeds; evaluations = post-seed complete evaluations)

| Cell | Target score | First available round | cap_gain T | Fastest rival (T) | Lead vs fastest | bytes_under_cap T | oracle T | Informative |
|---|---|---|---|---|---|---|---|---|
| Llama @ 5.155 GiB | 0.025562 | 126 | never (censored at 4975) | score_rank / cap_proximity (3150) | none (cap_gain misses) | 3150 | 3150 | yes |
| Llama @ 5.762 GiB | 0.011301 | target in seed set | never | — | — | never | never | **no** |
| Qwen @ 5.155 GiB | 0.044014 | 197 | never (censored at 5000) | cap_proximity / first_k (4925) | none (cap_gain misses) | 4925 | 4925 | yes |
| Qwen @ 5.762 GiB | 0.017506 | 177 | 4425 | cap_gain_rank (4425) | 0 | 4425 | 4425 | yes |

| Prediction | Predicted | Observed |
|---|---|---|
| both_targets_both_traces_save_one_batch (win) | > 0.5 | withheld (written as 0; decision_withheld = 1) |
| no_target_cell_has_evaluation_lead (kill) | > 0.5 | withheld (written as 0; per trajectory: Qwen 1, Llama 0 because it is uninformative) |

Secondary results (all in `results/summary.json`):
- Final selected score at the primary caps:
  - Llama @ 5.155: cap_gain 0.025612 vs target 0.025562.
  - Qwen @ 5.155: cap_gain 0.044022 vs target 0.044014.
  - Qwen @ 5.762: every policy reached 0.017506.
- Pooled within-round gain recovery over all 10 caps (% of full-batch gain):
  - Llama: cap_gain 74.3, cap_gain_rank 74.3, score_rank 87.0, cap_proximity 100.0, first_k 18.8, hv_mag 50.8, bytes_under_cap 100.0.
  - Qwen: cap_gain 68.1, cap_gain_rank 68.1, score_rank 82.0, cap_proximity 100.0, first_k 36.6, hv_mag 58.6, bytes_under_cap 100.0.
- Over all 10 caps, cap_gain never leads its fastest rival in any cell where it hits; the lead is 0 in each of 3 such cells per trajectory.
  The per-cap table is in `summary.json`.
- List identity (`results/list_identity.json`): cap_gain's list equals cap_gain_rank's as a set in 197 of 199 Llama rounds and in 200 of
  200 Qwen rounds. It equals hv_mag's in 0 of 199 Llama rounds and 64 of 200 Qwen rounds.
- CPU time over the replay (s, Llama / Qwen): cap_gain 0.7 / 0.7, hv_mag 3.1 / 2.9, shared forecast 31.4 / 41.7.
- Archive differences: the Llama trajectory comes from the bo3 eps-product sampler with moo selection and the segp model. The Qwen
  trajectory comes from the elites genome-mutation sampler (acq ei, rbf). Both use the same gov_report JSD protocol, weight bits {2,3,4}
  and KV groups {32,64,128}.

Raw outputs: `results/hits_<archive>.csv` (hit flag, cumulative evaluations and recovered gain per round × cap × policy),
`results/selections_<archive>.jsonl`, `results/rounds_<archive>.jsonl` (bounds, entering incumbents, forecasts, candidate bytes) and
`results/per_unit.jsonl`. Figures: `results/figures/timing_primary.png` and `results/figures/gain_recovery_by_cap.png`.

## Deviations
1. The hypervolume tie threshold is 0, where `elite_search.py` uses 1%. This keeps strict improvement as in cap_gain and adds no tunable
   parameter. It does not affect the decision.
2. To verify the seed boundary, the script read each archive's own `seed_stats` file, which is not in the prereg input list. The read
   only checks the boundary.
3. The prereg says to omit the win and kill indicators when a cell is uninformative. The engine requires values, so they are written as 0
   with `decision_withheld: 1`. The outcome matches the prereg's "uninformative cell → keep hypothesized" row.

## Files changed outside the experiment directory
- `/login2-data/leesangjun/SJ/actquant/search/tests/rloop/deployment_cap_gain_replay.py` (new)
- `/login2-data/leesangjun/SJ/actquant/search/PROJECT.md` (one dated pointer line, as the operations directive requires)

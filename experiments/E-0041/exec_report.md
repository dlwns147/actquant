# E-0041 exec report — one-edit repair from the next larger cap (C-0140)

**Summary.** I replayed two logged seed-0 compression-search trajectories: Llama-3.1-8B `eps_moo4_keep` (verified prefix of 199 rounds) and Qwen3-8B `elites_genome` (200 rounds). At the two primary memory caps (5.155 and 5.762 GiB), the runner looked for a pair of proposals with the same byte count: one that is a single legal edit from the incumbent at the next larger cap, and one that is a single legal edit from the tight-cap incumbent. It found **0 such pairs in all 798 round × cap opportunities**. No round on either trajectory contained even one within-cap proposal exactly one edit from either incumbent. The known-answer test and every input-integrity check passed. Because no discordant record pair exists at any target cap, the prereg's guard fails; both decision indicators are recorded as 0 (condition not established). This matches the prereg's "Sparse matches" outcome row.

## Question
Does a one-edit repair of the larger-cap incumbent set more new tight-cap records than a one-edit mutation of the tight-cap incumbent, at equal child bytes and an equal number of evaluations?

## What was run
- Runner (new): `/login2-data/leesangjun/SJ/actquant/search/tests/rloop/cross_cap_repair_replay.py`. It reuses the feature encoding and `compute_memory` call from `tests/rloop/pooled_feasible_cover_replay.py`.
  - **Coordinates:** weight bits per (linear, layer); KV cache `(bits, group)` tuple per (k|v, layer); pruning dimension per (k|v, layer). That gives 352 coordinates for Llama and 396 for Qwen3.
  - **Bytes:** integer bytes from `compute_memory` at n_token=16384, residual 128, ThinK residual 32, sink 8, weight group 128.
  - **Caps:** the CSV `budget` column of the s0le `archs.csv`, compared exactly as bytes ≤ budget·2^30 using rational arithmetic.
  - **Rounds:** seed = 520 rows; round k = rows [n_archive[k−1], n_archive[k]).
  - **Parents:** best prior score (ties → earliest row) within the tight cap, and within the next larger CSV cap (5.155→5.357, 5.762→5.964).
  - **Arms:** repair = a current-round child exactly one coordinate from the larger-cap parent and within the tight cap, used only if that parent exceeds the tight cap. Direct = a child exactly one coordinate from the tight-cap parent and within the tight cap.
  - **Exclusions:** children that qualify for both arms, allocations evaluated before the round, and repeats within the round.
  - **Pairing:** one exact-byte pair per round and cap, locked by lexicographic order of (hash_r, id_r, hash_d, id_d) before any current score is read.
  - **Scoring:** record = 1[J < entering tight-cap score]. Primary metric = per-trajectory sum of paired differences, reported for the full trace and for every single-round deletion.
- Secondary diagnostic (new): `/login2-data/leesangjun/SJ/actquant/search/tests/rloop/cross_cap_repair_distance_diag.py`. For each round it records the minimum and median edit distance of the round's proposals to both parents and to the nearest prior row. It does not use scores.
- Output builder: `code/make_outputs.py` writes metrics.json, per_unit.jsonl, secondary_counts.json and the figure.

## Commands (from the repository root `/login2-data/leesangjun/SJ/actquant/rloop`)
```
JOB="/usr/bin/python3 -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop job --exp E-0041 --gpus 0 --slurm=--partition=cpu-max10 --slurm=--qos=nogpu --slurm=--mem=32G --"
$JOB bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "cd /login2-data/leesangjun/SJ/actquant/search && python3 -B -u tests/rloop/cross_cap_repair_replay.py --archive qwen-genome --round 1 --smoke"
$JOB bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "cd /login2-data/leesangjun/SJ/actquant/search && python3 -B -u tests/rloop/cross_cap_repair_replay.py --archive both --all-rounds"
$JOB bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "cd /login2-data/leesangjun/SJ/actquant/search && python3 -B -u tests/rloop/cross_cap_repair_distance_diag.py"
python3 experiments/E-0041/code/make_outputs.py
```
Jobs (`results/jobs.jsonl`):
- The engine's one-item prerun failed (rc 2) because the runner did not exist yet.
- My first smoke run failed (rc 1) on a hashing bug in the protocol check. I fixed it and the second smoke run passed.
- The full run (302 s) and the diagnostic (329 s) both finished with rc 0 on CPU.

Measured GPU time is 0 except the engine's prerun, which held 1 GPU for 0.054 GPU-h.

## Environment
- Slurm partition cpu-max10, QOS nogpu, 32 GB of memory, through `cpu_job.sh`.
- Python 3 with numpy, plus `utils.func.compute_memory` from the search repository.

## Checks (all from `results/summary.json`)
- **Known-answer / sanity test (`sanity_checks`, all true):**
  - A planted above-cap larger parent and a same-byte pair exactly at the cap match.
  - Moving the repair child one byte over the cap discards it.
  - A second changed coordinate discards the child.
  - An illegal value, a previously evaluated allocation, and a larger parent already within the cap are each excluded or skipped.
  - Swapping current scores keeps the same chosen pair and reverses the signed difference (+1 → −1).
  - The record test is strict.
  - A dual-eligible child is excluded.
  - Deletion min and max are correct on a planted trace.
- **Input integrity (`input_checks`, all true for both archives):**
  - The history covers the expected rounds (199 for Llama, 200 for Qwen3).
  - Append boundaries are monotone, with at most 50 rows per round.
  - The 520 seed rows match the seed-grid stats file.
  - sink = 8 and residual = 128, with the protocol constant across rounds.
  - Scores are finite and positive; byte counts are integers.
  - The Qwen archive length equals the last n_archive. The Llama archive has exactly 50 unlogged tail rows, which are excluded.
  - Memory reproduced the CSV `memory_gib` for all 10 CSV rows; the CSV has 10 sorted caps.
- **Pair-level checks:** vacuous, because there are no pairs. The smoke run on Qwen round 1 emitted a valid zero count with all expected fields (`results/smoke_qwen-genome_round1/`).

## Results (factual)
One trajectory per model (seed 0). Units: counts of rounds or children. Sources: `results/summary.json`, `results/secondary_counts.json`, `results/distance_diag_summary.json`.

| Trajectory @ target cap | Round opportunities | Larger parent above tight cap | Feasible 1-edit children of tight parent | Feasible 1-edit children of larger parent | 1-edit children of larger parent over tight cap | Exact-byte matches | Matched pairs | Discordant pairs |
|---|---|---|---|---|---|---|---|---|
| Llama @ 5.155 GiB | 199 | 199 | 0 | 0 | 0 | 0 | 0 | 0 |
| Llama @ 5.762 GiB | 199 | 199 | 0 | 0 | 0 | 0 | 0 | 0 |
| Qwen3 @ 5.155 GiB | 200 | 200 | 0 | 0 | 3 | 0 | 0 | 0 |
| Qwen3 @ 5.762 GiB | 200 | 200 | 0 | 0 | 0 | 0 | 0 | 0 |

Every opportunity was lost to "no one-edit repair child". Dual-eligible exclusions = 0, previously evaluated exclusions = 0 and within-round repeats = 0 everywhere.

**Primary metric (paired record difference, sum over rounds):** 0 on both trajectories. Its minimum and maximum over the full trace and all single-round deletions are also 0.

| Prediction (prereg) | Predicted | Observed |
|---|---|---|
| robust_extra_record_on_both_traces (win) | above 0.5 | 0 (guard failed: 0 discordant pairs at every target cap; not a measured negative) |
| neither_trace_has_positive_record_advantage (kill) | above 0.5 | 0 (guard failed: 0 discordant pairs at every target cap; not a measured negative) |

**Edit-distance structure** (`results/distance_diag_summary.json`; figure `results/figures/edit_distance_to_parents.png`). The table gives the minimum over rounds of the closest proposal's distance to each parent, and in parentheses the median over rounds of that per-round minimum, in coordinates.

| Trajectory @ cap | To tight-cap parent | To larger-cap parent | Median distance between the two parents |
|---|---|---|---|
| Llama @ 5.155 | 11 (53) | 18 (64) | 63 |
| Llama @ 5.762 | 24 (71) | 24 (104) | 87 |
| Qwen3 @ 5.155 | 2 (53) | 1 (15) | 92 |
| Qwen3 @ 5.762 | 2 (56) | 22 (45) | 58 |

Proposals that sit exactly one edit from *some* prior row: 1 of 9,950 for Llama and 4,711 of 9,956 for Qwen3. The median over rounds of the median nearest-prior distance is 19 coordinates for Llama and 2 for Qwen3. The incumbents rarely change: the number of distinct tight-cap parents across rounds is 4 and 1 for Llama (5.155 and 5.762 GiB) and 3 and 2 for Qwen3.

## Deviations
- **Seed-file check (adds a validation only).** I verified the seed boundary of 520 rows against each archive's seed-grid stats file (`save/awq_table/rescored/*_seed_grid512_gjsdlogkeep_reg/iter_0.stats`). That file is not in the prereg's input list. It is used only for this check and does not change any number.
- **Extra diagnostic beyond the prereg's secondary list.** I added the edit-distance diagnostic (separate script, scores not used).
- **Decision indicators written as 0 with a guard note (fix round 2).** The prereg says to write the 0/1 decision metrics only if both traces pass the matched-opportunity checks. They do not (0 discordant pairs at every target cap). The engine's precheck skips non-numeric values and reported `per_unit.jsonl` as missing, so `metrics.json` now holds `[0, 0]` (one per trajectory) and `per_unit.jsonl` has value 0 per trajectory and metric, each line with a `note`: guard failed, 0 means "condition not established", not a measured negative. Neither the win nor the kill threshold (0.5) is met, so the outcome row stays "sparse matches: keep hypothesized". The engine precheck now passes.
- **Changes outside the experiment directory:**
  - two new scripts under `search/tests/rloop/` (required by the prereg's one-item command and by the directive on executor script locations);
  - a one-line pointer appended to `search/PROJECT.md` (required by the directives).

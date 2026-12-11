# E-0021 exec report — Replay the grid and lock hard-cap comparators

The archived "grid" comparator selections for Qwen3-8B (the lowest stored calibration score J among the 520 seed-grid
architectures inside a memory box at each of ten budgets) were replayed on CPU from stored artifacts only, and a second rule
was applied that picks the lowest-J grid row whose repository-formula memory is at or below each hard cap. The replay
reproduced all 10 archived architectures, scores and band counts; none of the 10 archived picks fits its cap, while the
hard-cap rule finds an eligible grid row at all 12 caps, including both primary caps (5.155 and 5.762 GiB). All fixtures,
input-integrity checks and the manifest verification passed.

**Question.** Which archived grid identities does the saved historical rule reproduce, and which original grid architectures are eligible at the charter caps under `memory <= cap`?

## What was run
- Runner: `search/tests/rloop/grid_cap_replay.py` (new file; copy in `code/grid_cap_replay.py`). It extracts the grid branch of
  `tests/analysis/rashomon_select.py` (filter `float(b) <= mem_GiB <= 1.005*float(b)`, `min()` first-minimum tie) without running
  that script, and reuses E-0010's recount functions and constants (`packed_bytes`, `kivi_packed_bytes`, `group_meta_bytes`,
  `mask_bytes`, `recount`, `NT, RES_L, SINK, GS`) by AST extraction from `E-0010/code/e0010_panel_memory.py` (no top-level code runs).
- Rules compared (manipulated variable): historical box rule vs hard cap `repo_bytes <= floor(Decimal(b) * 2**30)`.
- Fixed: 520 rows in archive order from `iter_0.stats`, stored J, Qwen3-8B, 16,384 tokens, group size 128, residual 128, sink 8.
- Budgets: 10 historical labels (from the p2sel_moo4_keep `archs.csv`, first 10 rows) under the historical rule; 12 caps under the
  hard-cap rule (10 charter caps + distinct historical labels 5.559 and 6.165).
- Memory conventions per pick: repository formula (`get_net_info`), and E-0010 recounts `recount_rotary_cache`, `recount_inv_freq_only`, `recount_kivi_word`.
- One deterministic enumeration; zero random seeds; 0 GPU-hours.

## Commands (from `/login2-data/leesangjun/SJ/actquant/search`)
1. One item (foreground, login node): `python3 -B tests/rloop/grid_cap_replay.py --budget 5.155 --out /tmp/grid_cap_smoke_5155` → `results/one_item_5155.json`, `results/one_item_stdout.txt`. All 13 expected fields present.
2. Full run (through the job command, CPU partition, docker image via `cpu_job.sh`):
   `python -m rloop --root .../rloop job --exp E-0021 --gpus 0 --slurm=--partition=cpu-max10 --slurm=--qos=nogpu --slurm=--mem=32G -- bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "python3 -u -B tests/rloop/grid_cap_replay.py --out /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0021/results"` (Slurm job 1714686).
3. Figure: `python3 code/fig_grid_caps.py` (from the experiment dir).

## Sanity / known-answer tests (all passed; `results/grid_cap_manifest.json` → `fixtures`)
- Cap 10,000 B, rows 9,999/10,000/10,001/10,051 B with J 2/3/1/0: historical rule picks 10,001 B, hard cap picks 9,999 B.
- Score tie → first row wins; exact-cap row (10,000 B) is eligible and wins; empty feasible set → no pick, min cost reported.
- `cap_bytes('5.155') = 5,535,139,102` (= floor of 5,535,139,102.72); E-0010 packing helpers return their hand values.
- Input integrity: 520 rows, all J finite, 520 unique architectures, historical labels identical in both CSVs, no fractional repository byte values.
- Verification pass: all 22 picks re-derived from the source rows (hash, J, bytes, cap) — `verification.all_ok = true`.

## Results (source: `results/metrics.json`, `results/grid_cap_manifest.json`, `results/selections.csv`)

| Metric (group) | Predicted | Observed |
|---|---|---|
| archived_identity_matches (historical_box) | above 9.5 | 10 of 10 |
| feasible_target_count (hard_cap_grid) | above archived_grid by > 1.5 | 2 of 2 primary caps |
| feasible_target_count (archived_grid) | — | 0 of 2 primary caps |

Historical replay (repository bytes; slack = cap_bytes − repo_bytes): stored J and band count also match the archive at all 10 labels.
Archived picks are over the cap at all 10 labels, e.g. 5.155: row 314, 5,561,637,888 B, slack −26,498,786 B; 5.762: row 350,
6,212,803,584 B, slack −25,903,195 B. Under `recount_inv_freq_only` the archived picks at 4.953, 5.964 and 6.368 would fit, and at
6.368 also under `recount_kivi_word` (other labels: infeasible under every convention).

Hard-cap picks (eligible count of 520 / source row / stored J / slack bytes under repository formula):

| cap (GiB) | eligible | row | J | slack (B) | recount crosses cap? |
|---|---|---|---|---|---|
| 4.548 | 5 | 32 | 0.138672 | 13,815,383 | no |
| 4.750 | 29 | 194 | 0.095398 | 21,324,800 | no |
| 4.953 | 86 | 326 | 0.064575 | 1,447,862 | yes (rotary_cache −673,098; kivi_word −6,418,762) |
| 5.155 | 163 | 344 | 0.044205 | 1,812,766 | yes (rotary_cache −308,194; kivi_word −6,053,858) |
| 5.357 | 230 | 362 | 0.031502 | 1,129,095 | yes (rotary_cache −991,865; kivi_word −6,737,529) |
| 5.559 | 285 | 202 | 0.027481 | 40,635,375 | no |
| 5.560 | 286 | 202 | 0.027481 | 41,709,117 | no |
| 5.762 | 357 | 89 | 0.017532 | 11,171,141 | no (kivi_word slack 973,733) |
| 5.964 | 442 | 221 | 0.013186 | 1,091,022 | yes (kivi_word −10,413,810) |
| 6.165 | 498 | 239 | 0.009695 | 5,625,064 | yes (kivi_word −5,879,768) |
| 6.166 | 498 | 239 | 0.009695 | 6,698,806 | yes (kivi_word −4,806,026) |
| 6.368 | 519 | 387 | 0.008696 | 58,489,951 | no |

No cap had an empty feasible set, so no shortfall is reported. Stored J of the hard-cap pick vs the archived pick at the primary
caps: 0.044205 vs 0.042030 (5.155) and 0.017532 vs 0.017105 (5.762). Full architectures and hashes are in the manifest.

Stored J difference (hard-cap minus historical) is budget-dependent: the hard-cap pick has a lower J at 4.548 GiB
(0.138672 vs 0.139435) and 6.165 GiB (0.009695 vs 0.009720) and a higher J at the other 8 labels (from `results/selections.csv`).

Figure: `results/figures/grid_caps.png` (listed in `results/figures.yaml`): (a) all 520 rows over the full memory range
(4.32–6.38 GiB) with all 10 caps and both selection sets, (b) signed slack per budget, (c) signed J difference per budget.

## Audit round 0 fix
The earlier figure clipped the memory axis at 4.8 GiB (hiding the 4.548 and 4.750 GiB selections) and its reading guide implied
a uniform score penalty for the hard-cap rule. `code/fig_grid_caps.py` was rewritten to plot the full range with a cap marker
for every budget, a signed-slack panel and a signed score-difference panel, and was rerun from the existing
`results/selections.csv` and `results/grid_rows.json` (no experiment job rerun; no result numbers changed). The caption and
reading guide in `results/figures.yaml` now describe the score difference as budget-dependent.

## Provenance
- SHA-256 of every input and source file and their mtimes: manifest → `provenance.source_sha256`.
- Git inside the container returned nothing; host git (`results/provenance_host.txt`): HEAD b6866a6; `tests/analysis/rashomon_select.py`
  has no git history (not tracked), `utils/func.py` is modified in the working tree and `config/qwen3.json` is untracked, so the
  picker/formula revision used in November is identified only by current file hashes, not by a commit.

## Deviations
- The foreground job-command call (sbatch --wait) was killed by my 10-minute tool timeout while the Slurm job sat in the
  container cleanup step (`script/cleanup.sh activated`); the Python run itself had completed at 03:15 with all outputs written.
  After the wait, the engine adopted the job: `results/jobs.jsonl` has its row (job 1714686, rc 0, 1,027 s wall). That row
  records `gpus: 1` / `gpu_h: 0.285` because the adopted record uses the default GPU count; the job ran on the CPU
  partition (`cpu-max10`, `--gpus 0`), so actual GPU use was 0. Wall time includes about 16 minutes of container cleanup after
  the Python run finished at 03:15 (job log `results/jobs/20261204-031504_9bdde3_cpu_job.log`).
- The one-item check ran on the login node (outside the job command), as the prereg's one-item command specifies.
- New file outside the experiment dir: `search/tests/rloop/grid_cap_replay.py` (required by the prereg's Start-from).
- Per the PI directives, a one-line pointer was added to `search/PROJECT.md` (outside the experiment dir).

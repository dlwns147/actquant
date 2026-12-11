# E-0014 exec report (attempt 2, iteration 39, S7) — status: done

**Summary.** The 10,000-replicate full run of `code/e0014_exclusive_wins_v2.py` finished cleanly (SLURM 1711520, rc 0, 3,410 s, CPU only, 0 GPU-hours). All known-answer checks with a defined test passed; the same-hardware FP16 repeat check (KA4) could not be assessed. The run's `metrics.json` and every per-family interval are identical to those of the interrupted attempt-1 run, so the result is reproducible. No family met any registered support rule, and the C-0048 (symmetric near-tie flipping) metrics are undefined because no margin cell had enough items. Interpretation is left to S8.

**Question.** At the 5.155 and 5.762 GiB target memory budgets, are the knapsack allocation's exclusive wins over the `s0le` allocation enriched for items that the FP16 (uncompressed) model got wrong, in the same task family at both budgets?

## What was run
The script joins archived per-item outputs of three arms (FP16, knapsack, `s0le`) by prompt hash, rescores them with the official HELMET/LongBench scorers, splits each knapsack-minus-`s0le` paired score difference into an FP16-wrong part ("correction") and an FP16-correct part ("preservation"), and puts simultaneous (Bonferroni) 95% query-cluster bootstrap bounds on the fraction, count and contribution differences per task family and budget. No model was run; everything is re-scoring of archived outputs.

Command (from the repository root, through the job recorder):
```
/usr/bin/python3 -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop job --exp E-0014 --gpus 0 \
  --slurm=--partition=cpu-max10 --slurm=--qos=nogpu --slurm=--mem=32G -- bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh \
  "python3 -u /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0014/code/e0014_exclusive_wins_v2.py /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0014/results/full_r1 10000"
```
Figure: `python3 code/figs.py results/full_r1/results.json` (from the experiment directory).

Environment: SLURM CPU partition `cpu-max10`, 32 GB RAM, system `python3`; decoding code verified identical to git commit b6866a6 (`results/full_r1/run_provenance.json`); all archived arm outputs come from A100-SXM4-80GB eval jobs.

## Job history in this attempt
| Job | SLURM | rc | Time | Note |
|---|---|---|---|---|
| `20261203-185804_ddabea_cpu_job` | 1711283 | 1 | 952 s | `FileNotFoundError`: provenance snapshots had been moved into `attempts/attempt-1/` by the engine restart. Partial output in `results/failed_full_r1_missing_provenance/`. |
| `20261203-191920_601214_cpu_job` | 1711520 | 0 | 3,410 s | Full run after copying the snapshots back (byte-identical to `git show b6866a6`). Outputs in `results/full_r1/`. |

## Sanity / known-answer checks (`results/full_r1/sanity.json`)
- KA1 (HELMET and LongBench four-item fixtures scored by the official scorers): pass.
- KA2 (correction + preservation = official paired difference): pass.
- KA3 (TREC coarse aggregates recomputed from stored outputs = stored totals): pass.
- KA5 (synthetic two-label margin fixture): pass.
- KA4 (second same-hardware FP16 pass): unassessed, none exists.
- Rescore failures: none.

## Results (primary frame; prereg metrics, single archived run per arm, 10,000 bootstrap replicates)
| Metric (claim) | Predicted if hypothesis true | Observed |
|---|---|---|
| `c41_n_families_fraction_count_contribution_lb_pos_both_budgets` (C-0041) | > 0.5 | 0 |
| `c41_n_families_not_fraction_excluded` (C-0041) | > 0.5 | 4 (all four families have an unresolved or unbounded fraction interval; strict count, requiring a defined fraction with upper bound > 0 at both budgets: 1, Few-shot) |
| `c46_n_families_pres_lb_pos_and_corr_ub_nonpos_both_budgets` (C-0047) | > 0.5 | 0 |
| `c47_n_cells_resolved_outside_equivalence` (C-0048) | < 0.5 | undefined (0 eligible margin cells) |
| `c47_all_cells_within_equivalence` (C-0048) | > 0.5 | undefined (0 eligible margin cells) |

Eligible families: Recall (json_kv), RAG (KILT nq/triviaqa/hotpotqa/popqa), ICL (TREC fine, banking77, clinic150) from HELMET-200, and Few-shot (LongBench `trec`). In the primary frame, aligned FP16 rows per HELMET task are small (e.g. RAG 7–14 items per task, banking77 5, clinic150 2), because only HELMET-200 rows hash-matching the FP16 HELMET-50 run are usable.

Per-family point estimates and simultaneous 95% bounds (knapsack − `s0le`; contributions in percentage points of task score, counts in items):

| Family | Budget (GiB) | Count diff | Correction contribution | Preservation contribution |
|---|---|---|---|---|
| Recall | 5.155 | 0 [0, 0] | 0.00 [0, 0] | +2.00 [0, +10.0] |
| RAG | 5.155 | +1 [0, +5] | +1.79 [0, +8.93] | 0.00 [0, 0] |
| ICL | 5.155 | 0 [0, 0] | 0.00 [0, 0] | 0.00 [0, 0] |
| Few-shot | 5.155 | −2 [−9, +4] | −1.00 [−4.5, +2.0] | −0.50 [−4.5, +3.0] |
| Recall | 5.762 | 0 [0, 0] | 0.00 [0, 0] | 0.00 [0, 0] |
| RAG | 5.762 | −1 [−5, 0] | −3.57 [−17.86, 0] | +2.38 [−7.14, +12.80] |
| ICL | 5.762 | +1 [−4, +6] | +0.93 [−3.70, +5.56] | +1.85 [0, +6.48] |
| Few-shot | 5.762 | +1 [−4, +7] | +0.50 [−2.0, +3.5] | −0.50 [−2.5, 0] |

Fraction-difference intervals are either undefined (no exclusive wins in one arm) or (−inf, +inf) in every cell. The C-0047 falsifier indicator (`c47_falsifier_met` in `results/full_r1/results.json`, "each family has a preservation upper bound ≤ 0 at one or more budgets") is true in the primary frame and false in the HELMET-50 sensitivity frame. The HELMET-50 sensitivity frame (deviation 2; full 50 items per HELMET task) also gives 0 for both support-rule counts; its rows are in `results/full_r1/log.txt` and `results.json["h50"]`.

C-0048 secondary analysis: 0 eligible cells. The only task with FP16 full-label scores is TREC coarse (175 items), which fails the same-hardware (A100) requirement; see `results/full_r1/secondary_inventory.json`.

Reproducibility: `results/full_r1/metrics.json` and all per-family interval lines in the log are identical to the attempt-1 full run (`attempts/attempt-1/results/full_r1/`).

## Files
- `results/metrics.json` — prereg metrics (copy of `results/full_r1/metrics.json`).
- `results/full_r1/` — raw outputs: `results.json` (all intervals, both frames), `per_task.json`, `rescore.json`, `inventory.json`, `sanity.json`, `run_provenance.json`, `log.txt`.
- `results/figures/contributions.png`, listed in `results/figures.yaml`.
- `results/jobs.jsonl`, `results/jobs/` — measured job records and logs.

## Deviations from the prereg
1. No FP16 HELMET-200 run exists; the primary frame uses only HELMET-200 rows hash-matched to the A100 FP16 HELMET-50 run, plus complete LongBench-16K rows.
2. A HELMET-50 sensitivity frame was added; reported separately, not used for `metrics.json`.
3. KA4 could only be checked across hardware, so it is reported but not used as a gate.
4. Rule 6a: the 200-replicate smoke run (`results/smoke_r1/`) was reused from attempt 1 (job `20261203-062232_35d2ac`, rc 0, complete log; row in `results/reused_from_attempt1/`). The full run was rerun because it had no job record.
5. The provenance snapshots in `results/provenance/` were copied from `attempts/attempt-1/results/provenance/` (inputs, verified byte-identical to git b6866a6) after the first rerun failed without them.
6. `c41_n_families_not_fraction_excluded` counts families with an unresolved fraction as not excluded (definition recorded in `results.json`); the strict count is reported next to it.
7. The two C-0048 metrics are `null` in `metrics.json` because no margin cell met the ≥ 20-items-per-stratum eligibility rule.

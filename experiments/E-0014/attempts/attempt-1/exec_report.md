# E-0014 exec report: exclusive wins of the knapsack vs `s0le`, split by FP16 correctness (iteration 29, S7)

**Summary.** I ran the 0-GPU-hour decomposition on CPU through the job command, with 10,000 joint query-cluster bootstrap replicates. All known-answer checks passed (KA1–KA5). The main limitation is coverage. The archive has **no FP16 generation run on HELMET-200**: the only A100 FP16 HELMET outputs are a HELMET-50 run. Joining it to the HELMET-200 rows of the two compressed arms by prompt hash leaves 50 json_kv rows, 2 kilt_triviaqa rows, 10 kilt_popqa rows, 2 TREC coarse rows and 0 rows for kilt_nq, kilt_hotpotqa, TREC fine, banking77 and clinic150. LongBench-16K is complete (2,200 rows per arm and budget).

Under the registered rules on this primary frame:
- No family supports C-0041.
- The C-0041 falsifier is not met.
- C-0047's falsifier condition is met, but it rests on near-empty HELMET families.

A HELMET-50 sensitivity frame (a deviation from the prereg; complete triples, 50 items per task) gives no support for C-0041 or C-0047, and neither falsifier is met there. The secondary C-0048 analysis is disabled because no stored full-label FP16 scores exist. Interpretation is left to S8.

**Question.** At 5.155 and 5.762 GiB, is the knapsack's set of exclusive wins over `s0le` enriched for items that FP16 got wrong, in the same task family at both budgets?

## What was run
- **Arms.** All runs are on A100, Qwen3-8B, 16K, and are archived single runs:
  - FP16: `save/awq_table/2611050500_Qwen3-8B_axis_impact`, idx 0. Its archs.csv row 0 has every weight at 16 bit, K/V at 16 bit and no pruning.
  - Knapsack: `..._finals`, idx 2b+1.
  - `s0le`: `..._s0le`, idx b.
  - Budget indices b: 4.548 → 0, 5.155 → 3, 5.357 → 4, 5.762 → 6.
- **Join.** Rows are joined on prompt sha256, keeping the last row per hash as the archive does. Rows are dropped if the task, dataset, id or (for LongBench) `_id`, answers, all_classes or length differ between arms, or if the scorer check fails. The scorer checks are the HELMET registered metric and a LongBench `score_one` rescore. No rows failed.
- **Binary tasks.** A task counts as binary if every score at both target budgets is 0 or 1. Graded tasks are reported by FP16 zero, partial and full credit in `per_task.json`.
- **Frozen before any win was examined.** `manifest_frozen.json` holds the sha256 of every input file, the script hash, families, weights, bins and the bound procedure. `eligibility_frozen.json` holds the eligibility lists.
- **Clusters.** HELMET query keys come from the E-0001 `cluster_map.json`, and LongBench keys follow the E-0004 rule. One bootstrap draws over all tasks and all four budgets jointly. Strata are cluster-membership groups, as in E-0004's query design.
- **Bounds.** Two-sided percentile bounds with Bonferroni correction over (eligible families) × 2 budgets × 4 contrasts: m = 24 in the primary frame and 32 in the HELMET-50 frame.
  - Non-interpolating order statistics are used. A replicate where a task in the frozen defined set has an undefined fraction counts as −∞ for the lower bound and +∞ for the upper bound.

## Commands (repo root `/login2-data/leesangjun/SJ/actquant/rloop`)
```
.venv/bin/python -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop job --exp E-0014 --gpus 0 \
  --slurm=--partition=cpu-max10 --slurm=--qos=nogpu --slurm=--mem=32G -- bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh \
  "python3 -u tests/rloop/e0014_exclusive_wins.py /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0014/results/<smoke 200 | full 10000>"
python3 code/figs.py      # figure from results/full/results.json
```
- **Smoke run, 200 replicates (`results/smoke/`).**
  - It exposed a bug: interpolating percentiles next to ±∞ returned NaN. I switched to `method='lower'/'higher'`.
  - The local wrapper waiting on this job hit the tool's 10-minute limit while the SLURM job kept running. Its job record may lack measured time.
- **Full run (`results/full/`).** Completed with rc 0 and has a job record in `results/jobs.jsonl`.
- **Code.** `search/tests/rloop/e0014_exclusive_wins.py` is a new file, with a copy in `code/`. The script hash is in `results/full/run_manifest`, in the `MAN` entry of `manifest_frozen.json`.

## Known-answer / sanity checks (`results/full/sanity.json`)

| check | outcome |
|---|---|
| KA1: four-item fixture through the real join and scorer | Fractions 2/2 and 0/1; contributions +50, −25 and +25 pp; swapping arm names reverses every sign. **Pass.** |
| KA2: correction + preservation = official paired difference, every task and budget | **Pass** |
| KA3: TREC coarse aggregate recomputed from stored rows = stored `result.json` (both arms, all budgets, HELMET-200 and HELMET-50, plus FP16) | **Pass** |
| KA4: second FP16 pass | No second FP16 pass exists on the same hardware. Across hardware on LongBench-16K, FP16 predictions differ on many rows (A100 vs H200, then A100 vs A5000): trec 48/200 and 44/200, qasper 21/200 and 14/200, multi_news 196/200 and 199/200. Reported, not gated. |
| KA5: synthetic two-label margin fixture (10,000 items) | Symmetric noise gives correction − spoil within ±2 pp in every bin; a +0.5 nat gold shift gives correction > spoil in the lowest bin. **Pass.** |

## Deviations from the prereg
1. **FP16 coverage of HELMET-200.** FP16 was never run on HELMET-200, so the primary frame uses only HELMET-200 rows with a hash-identical FP16 row from the A100 HELMET-50 run. kilt_nq, kilt_hotpotqa, TREC fine, banking77 and clinic150 have 0 such rows; kilt_triviaqa has 2 and kilt_popqa 10. The ICL family is therefore not eligible in the primary frame.
2. **Added HELMET-50 sensitivity frame.** This frame uses the A100 HELMET-50 runs of all three arms, with complete triples of 50 items per task (48 for TREC fine), plus LongBench-16K. It is not in the prereg, is reported separately and is not used for `metrics.json`.
3. **C-0048 secondary analysis disabled.** No complete full-label FP16 scores are stored:
   - `save/rloop_e0002/fp16.jsonl` is empty, because E-0002 is still running.
   - The rename-probe files store only some labels per map, and on L40S.
   - `save/logit/*` holds gold log-probs only.

   The prereg's missing-logit rule applies to every cell, so both C-0048 metrics are `null`. Route and token reporting covers discordant items of the primary analysis only.
4. **KA4 across hardware.** The second-FP16-pass check could only compare across hardware (see the table above).

## Results (factual)

**Eligible families.**
- Primary frame:
  - Recall: json_kv.
  - RAG: kilt_triviaqa and kilt_popqa.
  - Few-shot: LongBench trec.
- HELMET-50 frame: Recall, RAG (4 tasks), ICL (TREC fine, banking77, clinic150), and Few-shot (LongBench trec).
- Re-rank, SDQA, Summ and Code have no binary task. TREC coarse is descriptive only.

**Primary frame, target budgets.** Points are archived single runs; brackets are simultaneous 95% bounds. Fraction = FP16-wrong share of exclusive wins (knapsack − `s0le`). "undef" means at least one arm had zero exclusive wins in every task, so the defined set is empty and the fraction is unresolved.

| family | GiB | fraction diff | count diff | correction pp | preservation pp |
|---|---|---|---|---|---|
| Recall | 5.155 | undef | 0 [0, 0] | 0.00 [0, 0] | +2.00 [0.00, +10.00] |
| Recall | 5.762 | undef | 0 [0, 0] | 0.00 [0, 0] | 0.00 [0, 0] |
| RAG | 5.155 | undef | 0 [0, 0] | 0.00 [0, 0] | 0.00 [0, 0] |
| RAG | 5.762 | undef | 0 [0, 0] | 0.00 [0, 0] | 0.00 [0, 0] |
| Few-shot | 5.155 | −0.17 [−∞, +∞] | −2 [−9, +4] | −1.00 [−4.50, +2.00] | −0.50 [−4.50, +3.00] |
| Few-shot | 5.762 | +0.50 [−∞, +∞] | +1 [−4, +7] | +0.50 [−2.00, +3.50] | −0.50 [−2.50, 0.00] |

**HELMET-50 sensitivity frame, target budgets.**

| family | GiB | fraction diff | count diff | correction pp | preservation pp |
|---|---|---|---|---|---|
| Recall | 5.155 / 5.762 | undef / undef | 0 / 0 | 0.00 / 0.00 | +2.00 [0, +10.00] / 0.00 |
| RAG | 5.155 | −0.22 [−∞, +∞] | +2 [−5, +10] | +1.00 [−2.50, +5.00] | +1.50 [−2.50, +6.00] |
| RAG | 5.762 | 0.00 [−∞, +∞] | +3 [−3, +11] | +1.50 [−1.50, +5.50] | +0.50 [−4.00, +4.50] |
| ICL (no coarse) | 5.155 | −0.67 [−∞, +∞] | −4 [−11, 0] | −2.69 [−7.42, 0.00] | +0.64 [−5.36, +6.64] |
| ICL (no coarse) | 5.762 | −0.50 [−∞, +∞] | +1 [−6, +8] | +0.69 [−4.11, +5.53] | +3.39 [0.00, +8.81] |
| Few-shot | 5.155 / 5.762 | same as primary | | | |

**Descriptive: TREC coarse, HELMET-50 frame, 50 items.**
- 5.155 GiB: the knapsack has 5 exclusive wins, all on FP16-wrong items; `s0le` has 0. Correction is +10 pp and preservation 0 pp.
- 5.762 GiB: the knapsack has 6 exclusive wins (5 FP16-wrong); `s0le` has 1 (FP16-correct). Correction is +10 pp and preservation 0 pp.
- Primary frame: only 2 rows, with no discordance.

**Fraction intervals.** Every fraction-difference interval is unbounded (−∞, +∞). Undefined replicates exceed the Bonferroni tail mass; the shares are in `results.json` (`undefined_share`).

**Registered indicators** (primary frame → `results/metrics.json`), with the prediction next to the observed value:

| metric | predicted | observed |
|---|---|---|
| c41_n_families_fraction_count_contribution_lb_pos_both_budgets | > 0.5 | 0 |
| c41_n_families_not_fraction_excluded | > 0.5 | 3 (Recall and RAG count only because their fraction is unresolved) |
| c46_n_families_pres_lb_pos_and_corr_ub_nonpos_both_budgets (C-0047 support) | > 0.5 | 0 |
| C-0047 falsifier (each eligible family has a preservation upper bound ≤ 0 at one or more budgets) | — | met in primary (Recall 5.762, RAG both budgets, Few-shot 5.762 with upper bound exactly 0.00); not met in HELMET-50 (RAG and ICL) |
| c47_n_cells_resolved_outside_equivalence | < 0.5 | null (0 eligible cells, secondary disabled) |
| c47_all_cells_within_equivalence | > 0.5 | null |

**Raw outputs.** Everything is under `results/full/`:
- `inventory.json` (per frame × budget × task alignment);
- `per_task.json` (E, W, fractions, contributions, routes, and per-discordant-item outputs and generated tokens);
- `results.json` (all bounds, including the 4.548 and 5.357 descriptive budgets);
- `sanity.json`, `manifest_frozen.json`, `eligibility_frozen.json` and `log.txt`.

**Figure.** `results/figures/contributions.png`.

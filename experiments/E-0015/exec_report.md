# E-0015 execution report: agreement decomposition of E-0012 shuffle outputs

**Summary.** E-0012 decoded 201 synthetic prompts in 4 answer-preserving orders with two compressed Qwen3-8B configurations at four memory budgets. The two configurations are the knapsack baseline (multiple-choice knapsack allocation) and `s0le` (the project's J-search pick). E-0012 measured how often each configuration repeats its own answer across orders ("shuffle agreement"). This CPU-only analysis splits each agreement difference into four parts: pairs of orders with the same correct answer (SC), the same wrong answer (SW), different answers (D), and invalid output (INV).

- At 5.155 GiB, where `s0le` is the more stable arm, the extra agreement is all same-wrong pairs: excess SW − SC = +0.142 [+0.091, +0.197], against a prediction of above 0. The more stable arm's accuracy is also lower.
- At 5.762 GiB the agreement difference is not significant (+0.003 [−0.032, +0.039]), so the prereg's "more stable arm" is not defined and the registered metric `sw_minus_sc_excess_5762` is **not estimable**; it is omitted from `metrics.json`. The fixed-direction descriptive contrast (knapsack − `s0le`) of ΔSW − ΔSC is −0.055 [−0.105, −0.007]; it has no registered orientation.
- C-0049 (fidelity to the 16-bit (FP16) model) cannot be estimated, because E-0012 has no FP16 arm. Under the prereg's Step 0 rule a missing arm is a **coverage gap**, so this is routed to design review (S1). The two-arm comparisons are unaffected.
- The demonstration-order (cls) difference at 5.762 GiB is |Δ| = 0.013, against a prediction of below 0.01. The registered gold-position assessment is **not estimated**, because E-0012 did not save gold positions; an exploratory profile from reconstructed positions is reported separately.
- Tally of the five registered numerical predictions: one met its threshold (`sw_minus_sc_excess_5155`), one missed (`abs_demo_generator_delta_5762`), three are not estimable (`sw_minus_sc_excess_5762` and both C-0049 intercepts). Whether repeated wrong answers carry the gap at both targets (the two-budget C-0050 rule) is unresolved.
- The raw tokens show a fact relevant to the SW finding: in the kv (record-lookup) family almost every same-wrong pair is the format token " The", not a wrong code word.

All fixtures passed, and E-0012's agreement was reproduced exactly (error 0). Interpretation is left to S8.

## Question
Is the knapsack-minus-`s0le` shuffle-agreement difference in E-0012 carried by repeated correct answers, repeated wrong answers, FP16 matching, or gold-document position?

## What was run
- **Data.** E-0012's locked raw outputs, `experiments/E-0012/results/raw/{knap,s0le}_{4.548,5.155,5.357,5.762}.jsonl` (8 arms × 201 items × 5 decodes), plus its `manifest.json`, `per_prompt.csv` and `summary.json`. There was no new decoding and no GPU use.
- **Script.** `code/e0015_decompose.py`, one file, run as a CPU Slurm job in the project docker image:
  1. It runs the known-answer fixtures and stops if any fails.
  2. It records the Step 0 schema.
  3. It decomposes each (item, arm, budget) into SC/SW/D/INV over the 6 unordered pairs of the 4 orders. Order index 4 is E-0012's identical repeat and is excluded, as in E-0012.
  4. It reconstructs E-0012's agreement and asserts an error of at most 1e-9.
  5. It runs a paired item bootstrap: 2000 resamples of whole items, `numpy.default_rng(0)`, 95 % percentile intervals.
  6. It runs the C-0050 and C-0051 analyses, logit reading B, the repeated-wrong token lists, the parser audit, and the figures.
- **Comparison.** Every difference is knapsack minus `s0le` on identical items and orders. The "more stable arm" at a budget is the arm with higher agreement. The prereg defines it only when the agreement interval excludes 0.

## Step 0: schema of E-0012 (`results/step0_schema.json`)
| Item | Found |
|---|---|
| Generators | cls: in-context classification, where shuffles reorder 64 labelled demonstrations (the "demonstration generator", 102 items). kv: record lookup, where shuffles reorder 240 records (the "document generator", 99 items). |
| Budgets | All four: 4.548, 5.155, 5.357 and 5.762 GiB |
| Arms | knapsack and `s0le`. There is **no FP16 arm** (a coverage gap, see below). There is no damaged arm; the prereg makes it optional ("any damaged arm"), so its absence is not a gap and none was manufactured. |
| Items × shuffles | 201 × 4 orders (o0 generator order, o1 its reverse, o2 and o3 seeded permutations), from generator seeds 0, 1 and 2 |
| Item id / permutation id | Yes, as (seed, j) and the order index k |
| Raw generated tokens | Yes. The whole output is one greedy argmax token (`pred_id`, decoded `pred`). |
| Parsed answer | `pred_id`. E-0012 compares token ids directly and has **no invalid category**, so INV = 0 under its parser. |
| Gold answer | Yes (`gold`, `gold_id`) |
| FP16 answer on the same permutation | **Missing**, so C-0049 cannot be estimated |
| Gold-document position | Not stored, so the registered position assessment is not estimated. Positions were reconstructed from E-0012's locked generator for an exploratory analysis only (see Deviations). |
| Logits | Partial: the top-1 minus top-2 log-prob margin and the gold log-prob for each shuffle |
| Coverage gaps (budget, arm, generator, item rows) | **One: the FP16 arm is absent.** All four budgets, both compressed arms, both generators and all item rows are present. Per the prereg's Step 0 rule, a missing arm is a coverage gap (not a missing field), so the coverage decision is routed to design review (the thread returns to S1 to consider a rerun that adds an FP16 arm; the prereg cites about 37 GPU-h with safeguard B7). The knapsack-vs-`s0le` comparisons below stay valid, and E-0012 did not need FP16 for its own primary ranking. Recorded in `step0_schema.json` → `coverage_gaps`. |

## Exact command (from the rloop repository root)
```
.venv/bin/python -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop job --exp E-0015 --gpus 0 \
  --slurm=--partition=cpu-max10 --slurm=--qos=nogpu --slurm=--mem=32G -- \
  bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "python3 -u /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0015/code/e0015_decompose.py \
  /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0012/results /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0015/results"
```
- **Run 1** (job `20261203-060718_b37044`, 85 s): the preregistered analysis.
- **Run 2** (job `20261203-060941_739418`, 199 s): the same script plus one appended supplementary section. Its random draws come after all primary draws, and every primary entry of `decomposition.json` is identical to run 1, which is kept in `results/logs/decomposition_run1.json`.
- **Cancelled submission** (job `20261203-061859_155025`, Slurm id 1703017): submitted without the `--slurm` partition flags, so it waited on a GPU partition with 0 GPUs (`QOSMinGRES`) and never started; it was cancelled with `scancel`. Its `jobs.jsonl` record shows rc 0 and 618 s of queue time only; no analysis ran.
- **Run 3** (job `20261203-062915_ce4e1b`, Slurm id 1703080, 46 s, rc 0): the audit-round-0 fixes (reporting only). Every statistic in `decomposition.json` is identical to run 2 apart from the added fields (checked programmatically against `results/logs/decomposition_run2_pre_audit.json`); the pre-audit `metrics.json` is kept as `results/logs/metrics_run2_pre_audit.json`.

Environment: docker image `actquant:260518` (python3, numpy, matplotlib), CPU partition `cpu-max10`, 0 GPU-h.

## Known-answer tests (`results/fixtures.json`)
| Test | Result |
|---|---|
| 1. Gold A. Outputs A,A,B give SC=1/3, SW=0, D=2/3, and outputs B,B,A give SC=0, SW=1/3, D=2/3. Both have agreement 1/3, and reversing row order changes nothing. | passed |
| 2. Outputs A, INV, INV (identical invalid strings): INV = 1 and INV_same = 1/3. The exclude-invalid convention is undefined (no valid pair), and the count-identical-invalid convention gives 1/3. | passed |
| 3. Planted FP16 fixture with Δagree_i = Δfid_i on 200 items: OLS gives β1 = 1 and β0 = 0 | passed (β1 = 1, β0 ≈ 0 within 1e-9) |
| Reconstruction of E-0012 agreement, per item and per arm-budget mean | max absolute error **0.0** (tolerance 1e-9) |
| Regenerated prompts: SHA-256 prefixes of all 4 orders equal E-0012's stored hashes | 201 / 201 items |

## Results (one deterministic run per arm, 201 items; 95 % item-bootstrap intervals)

### Prereg predictions vs observed
| Metric (claim) | Predicted | Observed | Note |
|---|---|---|---|
| `sw_minus_sc_excess_5155` (C-0050) | above 0 | **+0.142 [+0.091, +0.197]** | The more stable arm is `s0le` (Δagreement −0.084 [−0.119, −0.048]). Its accuracy is lower by 0.076 [0.051, 0.103]. |
| `sw_minus_sc_excess_5762` (C-0050) | above 0 | **not estimable** | The agreement difference is +0.003 [−0.032, +0.039], so the prereg's more stable arm is **not defined** and the metric has no registered orientation. It is omitted from `metrics.json`. Descriptive only: knapsack − `s0le` of ΔSW − ΔSC = −0.055 [−0.105, −0.007] (`descriptive_knap_minus_s0le_SW_minus_SC` in `decomposition.json`). |
| `abs_adjusted_intercept_5155` / `_5762` (C-0049) | below 0.01 | **not estimable** | No FP16 arm (coverage gap). The values are left out of `metrics.json`. |
| `abs_demo_generator_delta_5762` (C-0051) | below 0.01 | **0.013** (signed +0.013 [−0.003, +0.033]) | This is the cls-family agreement difference; it does not need positions. |

Tally: 1 met, 1 missed, 3 not estimable.

### Decomposition, all 201 items (knapsack / `s0le`; Δ = knapsack − `s0le`)
| Budget (GiB) | Δ agreement | Δ SC | Δ SW | Δ D | Δ INV | Δ accuracy |
|---|---|---|---|---|---|---|
| 4.548 | +0.061 [+0.020, +0.104] | −0.041 [−0.070, −0.011] | +0.101 [+0.068, +0.139] | −0.061 [−0.104, −0.020] | 0 | −0.052 [−0.077, −0.030] |
| 5.155 | −0.084 [−0.119, −0.048] | +0.029 [+0.008, +0.051] | −0.113 [−0.153, −0.074] | +0.084 [+0.048, +0.119] | 0 | +0.076 [+0.051, +0.103] |
| 5.357 | +0.135 [+0.095, +0.177] | +0.008 [−0.001, +0.019] | +0.127 [+0.087, +0.166] | −0.135 [−0.177, −0.095] | 0 | +0.016 [+0.005, +0.029] |
| 5.762 | +0.003 [−0.032, +0.039] | +0.029 [+0.012, +0.047] | −0.026 [−0.065, +0.014] | −0.003 [−0.039, +0.032] | 0 | +0.057 [+0.035, +0.081] |

INV is 0 under E-0012's parser, so the denominator change Δ(1 − INV) is 0 at every budget.

C-0050 quantities, oriented as the more stable arm minus the other arm. The 5.762 GiB row is oriented to the point-estimate winner only because the registered "more stable arm" is undefined there; it is descriptive, not a registered estimate:

| Budget (GiB) | More stable arm (interval excludes 0?) | Excess SW | Excess SC | Excess SW − SC | Accuracy, more stable minus other |
|---|---|---|---|---|---|
| 4.548 | knapsack (yes) | +0.101 [+0.068, +0.139] | −0.041 [−0.070, −0.011] | +0.142 [+0.095, +0.192] | −0.052 [−0.077, −0.030] |
| 5.155 | `s0le` (yes) | +0.113 [+0.074, +0.153] | −0.029 [−0.051, −0.008] | +0.142 [+0.091, +0.197] | −0.076 [−0.103, −0.051] |
| 5.357 | knapsack (yes) | +0.127 [+0.087, +0.166] | +0.008 [−0.001, +0.019] | +0.119 [+0.078, +0.158] | +0.016 [+0.005, +0.029] |
| 5.762 | knapsack by point estimate (no) | −0.026 [−0.065, +0.014] | +0.029 [+0.012, +0.047] | −0.055 [−0.105, −0.007] | +0.057 [+0.035, +0.081] |

The secondary measure is the conditional repeat rate P(same | both outputs wrong), on items with at least 2 wrong outputs in both arms. Δ is knapsack − `s0le`:

| Budget (GiB) | Δ conditional repeat rate | Eligible items |
|---|---|---|
| 4.548 | +0.098 [+0.053, +0.145] | 132 |
| 5.155 | −0.002 [−0.049, +0.043] | 92 |
| 5.357 | +0.319 [+0.249, +0.387] | 103 |
| 5.762 | +0.145 [+0.082, +0.213] | 94 |

### Per prompt family (Δ agreement and Δ SW; Δ = knapsack − `s0le`)
| Budget (GiB) | cls Δ agreement | cls Δ SW | kv Δ agreement | kv Δ SW | kv Δ SC |
|---|---|---|---|---|---|
| 4.548 | −0.049 [−0.105, +0.010] | +0.028 [−0.011, +0.067] | +0.173 [+0.120, +0.226] | +0.177 [+0.121, +0.231] | −0.003 [−0.008, 0.000] |
| 5.155 | −0.021 [−0.049, +0.007] | −0.008 [−0.025, +0.005] | −0.148 [−0.207, −0.088] | −0.221 [−0.291, −0.153] | +0.072 [+0.044, +0.106] |
| 5.357 | +0.010 [−0.008, +0.029] | +0.007 [−0.003, +0.020] | +0.264 [+0.195, +0.332] | +0.251 [+0.178, +0.320] | +0.013 [+0.003, +0.025] |
| 5.762 | +0.013 [−0.003, +0.031] | +0.015 [+0.002, +0.033] | −0.007 [−0.081, +0.066] | −0.067 [−0.150, +0.012] | +0.061 [+0.030, +0.099] |

kv accuracy is 0.005–0.217 for every arm, and cls accuracy is 0.94–0.95 above 4.548 GiB. Full per-family tables, including the C-0050 orientation and conditional repeat rate within each family, are in `results/decomposition.json` under `cls` and `kv`.

### Raw tokens of repeated wrong outputs (`repeated_wrong_tokens_top15` in `decomposition.json`)
- **kv family.** The repeated wrong output is almost always the token " The", the start of a sentence rather than a code word. Items with a repeated " The":

  | Arm | 4.548 GiB | 5.155 GiB | 5.357 GiB | 5.762 GiB |
  |---|---|---|---|---|
  | knapsack | 99 | 87 | 97 | 88 |
  | `s0le` | 98 | 99 | 70 | 87 |

  `s0le` also repeats " Record" on 35 items at 5.357 GiB and 15 items at 5.762 GiB.
- **Outputs outside the answer vocabulary.** Per arm, out of 804 outputs: 304–398 for the knapsack and 362–376 for `s0le`. All but 5 of these (5 cls outputs in total across the 8 arms) are in the kv family.
- **cls family.** Repeated wrong outputs are ordinary label letters, on at most 7 items per arm.

### Supplementary sensitivity (not preregistered; primary results unchanged)
Here an output counts as invalid when it is not in the family's answer vocabulary (so " The" and " Record" are invalid). Identical invalid strings form INV_same. Δ is knapsack − `s0le`, over all items:

| Budget (GiB) | Δ SC | Δ SW | Δ D | Δ INV_same | Agreement, invalid pairs excluded: Δ (items) |
|---|---|---|---|---|---|
| 4.548 | −0.041 | +0.012 [−0.007, +0.033] | +0.020 | +0.090 [+0.061, +0.120] | −0.048 [−0.102, +0.010] (101) |
| 5.155 | +0.029 | −0.004 [−0.012, +0.002] | +0.011 | −0.109 [−0.148, −0.069] | −0.020 [−0.049, +0.008] (106) |
| 5.357 | +0.008 | +0.003 [−0.002, +0.011] | −0.002 | +0.124 [+0.085, +0.163] | +0.010 [−0.006, +0.027] (105) |
| 5.762 | +0.029 | +0.007 [+0.001, +0.017] | −0.006 | −0.033 [−0.074, +0.007] | +0.012 [−0.003, +0.029] (110) |

In kv, valid same-wrong pairs are 0.000 for both arms at every budget under this definition. Full output is in `decomposition.json` → `SUPPLEMENTARY_off_vocab_as_invalid`.

### C-0051: gold-record position (kv) and generator contrast
The registered position assessment is **not estimated**: the prereg gates it on saved gold-document positions, which E-0012 did not save. The quintile profile and middle-minus-edge contrast below are **exploratory**, computed from reconstructed positions (prompt hashes match for all items and orders). A middle-minus-edge interval that includes 0 leaves that contrast unresolved; it does not show the profile is flat across the five quintiles (at 5.762 GiB the quintile point estimates range from −0.135 to +0.062). The kv and cls deltas and the generator contrast do not need positions and are measured as registered.

| Budget (GiB) | Δ agreement by quintile 1→5 (exploratory) | Middle − edge (exploratory) | kv Δ | cls Δ | Contrast, kv − cls (independent bootstraps) |
|---|---|---|---|---|---|
| 4.548 | +0.217, +0.123, +0.169, +0.178, +0.173 | −0.038 [−0.108, +0.032] | +0.173 | −0.049 | +0.222 [+0.143, +0.301] |
| 5.155 | −0.170, −0.140, −0.179, −0.096, −0.152 | +0.023 [−0.067, +0.114] | −0.148 | −0.021 | −0.127 [−0.194, −0.058] |
| 5.357 | +0.217, +0.259, +0.290, +0.329, +0.243 | +0.063 [−0.033, +0.148] | +0.264 | +0.010 | +0.255 [+0.184, +0.325] |
| 5.762 | −0.058, +0.049, −0.135, +0.041, +0.062 | −0.017 [−0.115, +0.084] | −0.007 | +0.013 | −0.020 [−0.092, +0.051] |

The pair weights per quintile are 138, 121.5, 103.5, 109.5 and 121.5 pair-units, out of 99 items × 6 pairs. cls has no single gold document, so the position profile is computed for kv only.

### Logit readings (`logit_reading_B_margin_by_output_type`)
- **Reading A** (gold minus repeated-wrong logit gap) is **unavailable**. The wrong token's log-prob was not stored.
- **Reading B** is the mean top-1 minus top-2 log-prob margin per output:

  | Budget (GiB) | Correct outputs, knapsack / `s0le` | Repeated-wrong outputs, knapsack / `s0le` |
  |---|---|---|
  | 4.548 | 2.71 / 3.39 | 2.26 / 1.75 |
  | 5.155 | 10.35 / 11.96 | 1.77 / 1.91 |
  | 5.357 | 11.92 / 11.62 | 1.14 / 0.81 |
  | 5.762 | 10.66 / 11.15 | 1.35 / 0.85 |

### Parser / scoring audit
Two outputs carry the correct code word with a capital letter and are scored wrong because their token id differs from the gold's:
- `s0le` at 4.548 GiB, item (seed 2, j 55), order 1: " Shadow" vs gold "shadow";
- `s0le` at 5.357 GiB, item (seed 0, j 37), order 2: " Velvet" vs gold "velvet".

## Deviations from the prereg
1. **Gold positions reconstructed, not read; position analysis exploratory.** E-0012 did not save gold-record positions, so the registered position assessment is left unestimated. Positions were recomputed with a verbatim copy of E-0012's locked `gen_prompt`/`orders` logic and its frozen vocabularies (rendered prompt hashes matched E-0012's stored SHA-256 prefixes for all 4 orders of all 201 items), and the resulting profile is reported as exploratory only.
2. **More stable arm undefined at 5.762 GiB.** The agreement interval includes 0, so `sw_minus_sc_excess_5762` is not estimable and is omitted from `metrics.json`. A fixed-direction descriptive contrast (knapsack − `s0le`) is kept in `decomposition.json`.
3. **FP16 arm absent: coverage gap; C-0049 not run on real data.** Under the prereg's Step 0 rule a missing arm is a coverage gap, recorded in `step0_schema.json` and routed to design review (S1). Its two metrics are left out of `metrics.json`, and only fixture 3 was run.
4. **Logit reading A unavailable**, because of a missing field.
5. **Supplementary off-vocabulary-as-invalid decomposition added.** It is not preregistered and was added after seeing the raw tokens. It is reported separately and does not alter any primary number (verified identical to run 1).
6. **Separate bootstrap draws per scope.** The all, cls and kv scopes, the position profile, and the two families of the generator contrast each use their own item-resample draws from one seed-0 stream. Draws are paired across arms within each.

## Changes after audit round 0 (`audit_feedback.md`)
All three blocking issues were fixed in `code/e0015_decompose.py`, and the script was rerun once (run 3, see below). The changes are reporting-only; no statistic is computed differently and no new random draws were added before existing ones.
1. **Undefined primary metric at 5.762 GiB.** `metrics.json` now writes `sw_minus_sc_excess_<budget>` only when the more stable arm is defined (agreement interval excludes 0). It now holds `sw_minus_sc_excess_5155` and `abs_demo_generator_delta_5762` only. `decomposition.json` → `C0050` adds `primary_excess_SW_minus_SC` (null when undefined), `descriptive_knap_minus_s0le_SW_minus_SC` with its interval, and a `note`. The stdout summary's prediction tally is corrected to 1 met, 1 missed, 3 not estimable.
2. **Position figure.** The figure title and `figures.yaml` caption now say EXPLORATORY and that the registered position test is not estimated. Each panel title gives the middle-minus-edge contrast with its 95 % interval, and the "roughly flat" wording is removed. `decomposition.json` → `C0051_status` records which C-0051 quantities are registered, exploratory or not estimated.
3. **Step 0 coverage.** `step0_schema.json` → `coverage_gaps` now records the absent FP16 arm and routes the coverage decision to design review; the optional damaged arm is listed under `optional_arms_absent`, not as a gap.

## Files
- `code/e0015_decompose.py`: the whole analysis.
- `results/step0_schema.json`: Step 0 record.
- `results/fixtures.json`: known-answer tests.
- `results/per_item_components.csv`: per budget × arm × item, the SC/SW/D/INV shares, agreement, accuracy, wrong count, conditional repeat, off-vocabulary count, the 4 raw answers and the kv gold positions.
- `results/decomposition.json`: every statistic and interval.
- `results/metrics.json`: the prereg metrics for the engine.
- `results/figures/`, `results/figures.yaml`: the 2 figures.
- `results/jobs/`, `results/jobs.jsonl`: job logs and measured compute (0 GPU-h).
- `results/logs/`: submit output, the run-1 `decomposition.json`, and the pre-audit run-2 `decomposition.json` and `metrics.json`.

No files outside `experiments/E-0015/` were changed.

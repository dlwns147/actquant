# E-0019 execution report

**Summary.** E-0019 ran all 9 passes on both 16-document sets. The passes were the FP16 reference plus the knapsack and `s0le` (the J-search pick) at 4.548, 5.155, 5.357 and 5.762 GiB. All five preregistered sanity tests passed. At both target budgets (5.155 and 5.762 GiB), the knapsack-minus-`s0le` difference in projected error A has a 95% bootstrap interval entirely above zero, on the held-out documents (primary) and on the selection documents (secondary). The analysis script's first matching row of the preregistered decision table is therefore "A interval resolved above 0 at either target" (`KILL`) for both sets. Interpretation is left to S8.

## Question
At 5.155 and 5.762 GiB, does the knapsack configuration have lower error than `s0le` in the final hidden state projected onto each scored position's own answer-versus-competitor directions, while having higher total hidden-state error (C-0039, decision-subspace protection)?

## What was run
- **Model and arms.** Qwen3-8B.
  - FP16 reference: the all-16-bit config of the J plan (`twin/jr4k_plan_Qwen3-8B.json`, `reference`). It runs through the same cache path as the arms.
  - Knapsack: `save/awq_table/2611101700_Qwen3-8B_…_finals`, idx 1/7/9/13.
  - `s0le`: `save/awq_table/2611231600_Qwen3-8B_…_s0le`, idx 0/3/4/6.
  - Both arms are at 4.548 / 5.155 / 5.357 / 5.762 GiB and use the E-0011 configs and loader.
- **Documents.**
  - Primary: J's 16 held-out gov_report documents (ids 5, 17, 30, 33, 34, 39, 51, 56, 85, 97, 105, 106, 109, 112, 122, 127; drawn with seed 1).
  - Secondary: J's 16 selection documents (ids 1, 4, 8, 21, 31, 36, 58, 62, 72, 76, 79, 93, 96, 99, 113, 123).
  - Ids and token hashes are frozen in `results/frozen_docs.json`.
- **Positions.** The unchanged J evaluator (`utils.eval.eval_loss`) runs on 4,096 tokens: a 3,584-token prefill, then four 128-token chunks through the KIVI + ThinK cache with KV rotation. A forward hook on `model.model.norm` captures the post-norm states. The evaluator's `get_loss_mask` then selects the 512 scored positions per document, which include the final prefill state.
- **Metrics (float64, per position, then averaged per document).**
  - e = h_arm − h_FP16.
  - V = W[top1] − W[top_k] for k = 2..6, using the FP16 top-6.
  - A = ‖P e‖², where P is the orthogonal projector onto the span of V.
  - T = ‖e‖² (total error).
  - L = ‖V e‖² (logit-scale competitor error).
  - J and TR (from the probe), plus the top-1 change rate.
- **Statistics.** Knapsack minus `s0le` is paired per document. Intervals come from a 10,000-replicate bootstrap (seed 11) that resamples whole documents, with one index draw shared by all metrics and budgets.
- **Code.**
  - Probe: `search/tests/rloop/e0019_probe.py` (copy in `code/e0019_probe.py`).
  - Analysis: `code/analyze.py`.
  - Figures: `code/figs.py`.

## Commands (from `/login2-data/leesangjun/SJ/actquant/rloop`)
```
JOB="/usr/bin/python3 -m rloop --root $PWD job --exp E-0019"; E=$PWD/experiments/E-0019
PIP="pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl"
# smoke (1 held-out document, FP16 + knapsack 5.155):
$JOB --name e0019smoke --slurm=--partition=L40S --slurm=--qos=normal -- bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "$PIP && python3 -u tests/rloop/e0019_probe.py --docset heldout --arms fp16,knap:5.155 --ndoc 1 --out $E/results/smoke --freeze $E/results/frozen_docs.json"
# full, DS in heldout selection:
$JOB --name e0019_$DS --slurm=--partition=L40S --slurm=--qos=normal -- bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "$PIP && python3 -u tests/rloop/e0019_probe.py --docset $DS --arms fp16,knap:4.548,s0le:4.548,knap:5.155,s0le:5.155,knap:5.357,s0le:5.357,knap:5.762,s0le:5.762 --out $E/results/raw --freeze $E/results/frozen_docs.json"
# analysis (CPU, ~2 min) and figures:
python3 $E/code/analyze.py $E/results && python3 $E/code/figs.py $E/results
```
- **Environment.** L40S GPU (SLURM), transformers 4.51.3, huggingface_hub 0.30.2.
- **Compute.** Measured GPU time is 0.30 GPU-hours in total, recorded in `results/jobs.jsonl`. That total covers 3 smoke attempts and 2 full runs of about 285 s each.

## Sanity tests (all must pass before results are read)
| # | Test | Outcome |
|---|---|---|
| 1 | FP16 against a repeat FP16 pass gives A = T = L = 0 | Pass on both sets: max A, T, L and max abs state difference were all 0.0 |
| 2 | Isotropic Gaussian A/T ≈ 5/4096 = 0.0012207 within 3 Monte Carlo SE; in-span A/T = 1 | Pass: 0.0011925 / 0.0012018 / 0.0011953 (seeds 11/23/47, z = −0.81 / −0.55 / −0.77); in-span ratio within 1.2e-14 of 1 |
| 3 | Positions match the evaluator (512 per document); gaps rebuilt from the states match the logits within the fixed tolerance | Pass for every arm and document on both sets: 0 gap violations; max abs gap difference 0.24 logits |
| 4 | J at 5.155 GiB on the selection documents within 2% of the archive | Pass: `s0le` J_eval 0.041870 vs archived search J 0.041588 (+0.68%); knapsack J_ref 0.044875 vs archived jr4k J 0.044707 (+0.37%) |
| 5 | Decision-table fixtures | Pass: PROMOTE, KILL, HOLD, HOLD_A_ONLY and INCONCLUSIVE as designed |

On the held-out documents, recomputed J_ref also matches the held-out archive: knapsack 5.155 −0.20% and `s0le` 5.155 +0.07%. This comparison is descriptive.

## Results: knapsack minus `s0le`, mean of 16 paired documents [95% bootstrap interval]
**Held-out documents (primary).**

| Budget | A (projected) | T (total) | L (logit-scale) | J_ref | Top-1 change rate |
|---|---|---|---|---|---|
| 4.548 | +0.896 [+0.557, +1.232] | +386.9 [+311.4, +461.1] | +5.00 [+2.44, +7.95] | +0.0186 [+0.0159, +0.0213] | +0.0295 [+0.0221, +0.0367] |
| **5.155** | **+0.534 [+0.273, +0.772]** | +116.8 [+70.5, +171.3] | +3.64 [+2.66, +4.64] | +0.00384 [+0.00221, +0.00552] | +0.0012 [−0.0056, +0.0087] |
| 5.357 | +0.124 [−0.148, +0.346] | +31.4 [+3.1, +59.5] | +0.80 [−0.09, +1.66] | +0.00105 [+0.00005, +0.00200] | +0.0035 [−0.0002, +0.0071] |
| **5.762** | **+0.503 [+0.225, +0.848]** | +37.9 [+17.4, +61.0] | +2.12 [+1.15, +3.15] | +0.00018 [−0.00060, +0.00097] | −0.0032 [−0.0084, +0.0026] |

Absolute held-out A values (knapsack / `s0le`) were 5.82 / 5.29 at 5.155 GiB and 2.89 / 2.38 at 5.762 GiB. The matching T values were 1605 / 1488 and 705 / 668.

**Selection documents (secondary).**

| Budget | A | T | L | J_ref |
|---|---|---|---|---|
| 4.548 | +1.058 [+0.590, +1.529] | +369.1 [+304.0, +451.7] | +4.64 [+1.93, +7.28] | +0.0202 [+0.0177, +0.0226] |
| 5.155 | +0.835 [+0.537, +1.140] | +89.5 [+48.8, +134.3] | +3.34 [+2.19, +4.58] | +0.00270 [+0.00140, +0.00398] |
| 5.357 | +0.217 [−0.058, +0.490] | +39.6 [+22.6, +55.1] | +0.97 [−0.02, +1.93] | +0.00182 [+0.00062, +0.00305] |
| 5.762 | +0.240 [+0.113, +0.367] | +19.3 [+0.2, +37.1] | +1.52 [+0.88, +2.20] | +0.00057 [−0.00052, +0.00155] |

**Predictions vs observed (held-out, from `results/metrics.json`).**

| Prediction (C-0039) | Role | Predicted | Observed |
|---|---|---|---|
| A upper bound, 5.155 | win | < 0 | +0.772 |
| A upper bound, 5.762 | win | < 0 | +0.848 |
| T lower bound, 5.155 | win | > 0 | +70.5 |
| T lower bound, 5.762 | win | > 0 | +17.4 |
| A lower bound, 5.155 | kill | > 0 | +0.273 |
| A lower bound, 5.762 | kill | > 0 | +0.225 |

The first matching decision-table row, applied mechanically by `analyze.py`, is "A interval resolved above 0 at either target". The script outputs `KILL` for the held-out set (primary) and also for the selection set. On both sets, the signs of A, T and L agree at all four budgets (the C-0071 descriptive check). A was not resolved below zero at any budget, so the C-0072 check has no applicable budget.

## Deviations from the prereg
1. FP16 and all eight arms run in one job per document set (two jobs) instead of nine separate jobs. Each arm is still its own evaluator pass.
2. J is recorded two ways:
   - J_eval: JSD against the dense HF FP16 teacher. This is the definition the search archive used.
   - J_ref: JSD against the FP16 reference pass through the same cache path. This is the definition the ctxfid archives used.

   Sanity 4 compares each arm with the archive that used the matching definition.
3. The first two smoke attempts failed on probe code bugs: a `.numpy()` call on a tensor that required grad, and an undefined variable. They were fixed before the third attempt, which passed. Their GPU time is included in `jobs.jsonl`.
4. The CPU analysis and figure scripts ran directly on the head node, not through the job command. They use no GPU and took about 2 minutes, so their compute is not in `jobs.jsonl`.
5. The prereg's "permitted-pool retrospective upper bound" applies only before a selector proposal. It belongs to the PROMOTE branch and was not computed.

## Files
- `results/raw/`: per-arm post-norm states (`{set}_{arm}.npz`, float16, [16, 512, 4096]); FP16 top-6 ids and output-weight rows (`*_fp16_meta.npz`); per-document J, TR, top-1 change and gap checks (`*_summary.json`).
- `results/analysis.json`: every table above, per-document differences, sanity details and decisions.
- `results/metrics.json`: prediction-keyed metrics (held-out set).
- `results/figures/diff_by_budget.png`, `results/figures/per_doc_A_vs_T.png`, listed in `results/figures.yaml`.
- `results/jobs/`: SLURM logs. `results/logs/analyze.txt`: analysis stdout.

## Changed files outside the experiment
- `search/tests/rloop/e0019_probe.py` (new; required by the prereg).

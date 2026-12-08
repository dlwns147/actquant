# E-0055 — Does per-item contextual calibration remove the knapsack's ICL advantage? (C-0147, decisive)

- Id: E-0055
- Gap: near FP16, fidelity metrics misrank allocations on class-decision tasks; whether the deciding error is a prompt-independent label-prior shift (contextual calibration, Zhao et al. 2021, PMLR 139) or prompt-specific error is untested for quantized allocations (arXiv:2606.19558 shows KL decouples from benchmark score near baseline but not why)
- Parent: C-0147 (PARK -> feasibility E-0053 holds for the pooled 4-task knapsack-vs-s0le gap at 5.762); E-0002 is not a valid prior test (label-string offsets under HELMET's per-item label permutation, fitted on verdict prompts)
- Premises: E-0053 (feasibility, no audit): pooled net +35 unique items knapsack vs s0le at 5.762 on stored R17 generations; constrained argmax = stored generation on 9-12/12 smoke items per arm on tf5; 2.3 GPU-h per arm for 727 items. The tf5 gap is re-measured here (precondition below).
- Strongest comparator: the volume / fidelity account (prompt-specific error; arXiv:2606.19558's reading) and Batch Calibration (Zhou et al., ICLR 2024) as the alternative label-bias estimator (secondary arm, same items, no verdict labels)
- Estimand: fraction f of the pooled knapsack-minus-s0le accuracy gap (4 HELMET ICL tasks, 5.762 GiB, Qwen3-8B 16K) removed by per-item, per-arm contextual calibration: f = 1 - gap_cal / gap_raw
- Hypothesis: each allocation adds a near-constant shift to the label log-odds; the knapsack's shift partly cancels FP16's own bias, so per-arm calibration removes most of the gap (f >= 0.3 with its lower bound) and (i) the knapsack's content-free class distribution is closer to uniform than FP16's and s0le's
- Rival mechanism: prompt-specific errors: calibration removes a common bias from every arm, so the gap survives (upper bound of f < 0.3) and the content-free distributions do not order the arms
- Code change: new (extends experiments/E-0053/code/labelset_smoke.py; Opus executor)
- Inputs: HELMET ICL data and prompts at /SSD/actquant_rloop/E-0053/HELMET (trec_coarse 175, trec_fine 152, banking77 200, clinic150 200 unique questions = E-0053's item set), class maps experiments/E-0053/code/class_map.py, Qwen3-8B /SSD/huggingface/Qwen/Qwen3-8B, configs FP16 / knapsack finals:13 / s0le:6 at 5.762 (archs in /SSD/actquant_rloop/E-0053/archs; knapsack an unchanged comparator)
- Units: unique question (item), 727 per arm
- Units per arm: 727
- Pairing: paired (same items, same prompts, all arms on one stack: tf5, gs15, sdpa, KIVI cache path)
- Arms: FP16, knapsack, s0le at 5.762; each raw and calibrated (contextual: p_cal(c) ∝ p(c|x) / p(c|content-free x'), x' = same demos and label mapping, question replaced by "N/A"); secondary calibration: Batch Calibration (mean label log-prob over the arm's own 727 real prompts per task, subtracted)
- Scorer: full label-set scoring, score(label) = log P(" " + label tokens) + log P(newline) (sum; E-0053 smoke path), argmax = prediction; accuracy against gold in class space
- Breakdown: task (4), class, arm, raw vs calibrated, items whose own question is in their demos (2/1/1/2) in or out
- Recorded: per item x arm: full label-set scores for the real and the content-free prompt, prediction raw / calibrated / batch-calibrated, gold, class; tokens of the prompt hash
- Sanity test: (a) constrained raw argmax equals E-0053's smoke predictions on its 36 items (exact); (b) known answer: adding a constant to one label's real AND content-free score leaves the calibrated prediction unchanged (|diff| < 1e-9) and moves the raw one
- Threshold basis: 0.3 is the gate's bound (scouts/261208-2127-prGv): with ~35 net items the SE of f is ~0.2, so a lower bound > 0.3 needs f around 0.7; a kill needs the upper bound < 0.3
- Precondition: the raw tf5 pooled gap must be >= +20 net items (knapsack-only minus s0le-only); else the result is HOLD (gap not reproduced on one stack), and f is reported but not decided
- Budget: 10 GPU-h; executor $10
- Where: gs15 GPU 7 (+ GPU 4 when E-0054 releases it)
- Actions: win -> C-0147 supported on pooled ICL at 5.762: a prospective trial of a content-free label-bias term as the class-decision component of a per-benchmark score (T-1); kill -> the label-prior account is retired for these tasks (graveyard with revive_if: a task whose labels are not permuted per item), and the class-decision gap is prompt-specific; hold -> no follow-up at a larger size
- Bootstrap: paired, stratified by task, B 10,000, seed 55; f per replicate from the replicate's gap_raw and gap_cal (replicates with gap_raw <= 0 counted as f = 0)

```predictions
- {role: win, metric: f_removed, group: knapsack, vs: s0le, direction: above, threshold: 0.3, stat: lower95}
- {role: win, metric: cf_kl_to_uniform_gap, group: knapsack, vs: fp16_and_s0le, direction: below, threshold: 0.0, stat: upper95}
- {role: kill, metric: f_removed, group: knapsack, vs: s0le, direction: below, threshold: 0.3, stat: upper95}
```

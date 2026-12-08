# E-0032 — Long-context passage-order ranking against measured prose divergence

**HOLD (engine)** · audit ✓ passed · 1.59 GPU-h (measured)

- Tests **C-0121** (hypothesis, now hypothesized): Among intact memory-feasible Qwen3-8B allocations in the historical four-budget panel, a counterbalanced passage-order score under long-context cache use ranks benchmark decisions better than prose Jensen–Shannon divergence from FP16 and improves ranking on copying and question-answering tasks.

## 1. What the idea changes

_No concept diagram (the S1/S6 synthesis writes one in a `concept` block)._

## 2. Prediction vs result

- **not met** [win] — pooled_concordance_gain (passage_order vs measured_J) = -0.02174, predicted > 0.05 · The fixed-panel gain must exceed five concordance percentage points.

![pooled_concordance_gain](figures/prediction-1.svg)

- **not met** [win] — pooled_lower95 (passage_order vs measured_J) = -0.1522, predicted > 0.0 · The pooled improvement must survive shared document and verdict-question uncertainty.

![pooled_lower95](figures/prediction-2.svg)

- **not met** [win] — minimum_target_or_map_gain (passage_order vs measured_J) = -0.04762, predicted > 0.0 · Both target budgets and both pooled label maps must show positive point gains.

![minimum_target_or_map_gain](figures/prediction-3.svg)

- **not met** [win] — bridge_gain (passage_order vs measured_J) = -0.01449, predicted > 0.0 · The mean of the copying and question-answering concordance gains must be positive.

![bridge_gain](figures/prediction-4.svg)

- **not met** [kill] — pooled_upper95 (passage_order vs measured_J) = 0.1304, predicted < 0.05 · The data rule out the minimum worthwhile fixed-panel improvement.

![pooled_upper95](figures/prediction-5.svg)

- **not met** [kill] — bridge_upper95 (passage_order vs measured_J) = 0.1014, predicted < 0.0 · The proposed mechanism fails on its registered copying and question-answering bridge.

![bridge_upper95](figures/prediction-6.svg)

- **not met** [kill] — fp16_reversal_detected (passage_order) = 0, predicted > 0.5 · A compressed candidate reliably improves on FP16 in calibration while the same-budget J pick reliably beats it on bridge utility.

![fp16_reversal_detected](figures/prediction-7.svg)

## 3. Figures from the run

### Concordance with the verdict macro, passage-order M vs measured J

![Concordance with the verdict macro, passage-order M vs measured J](results/figures/concordance.png)

Point estimates on the fixed 25-configuration panel; one panel, seed 95; pairs are within budget (10, 28, 10, 21 pairs at 4.548, 5.155, 5.357, 5.762 GB). **How to read:** Higher bar = ranks configurations in the same order as the archived verdict macro; 0.5 is chance.

## Model usage

- Running and auditing: Claude 12 calls · ≈$15.95 · 8.53M tok | Codex 2 calls (6.2-sol 2) · 137.5k fresh of 1.37M tok
- The iteration that designed it (shared with any other experiment it designed): Claude 1 calls · ≈$0.34 · 695.1k tok | Codex 2 calls (6.2-astra 1 · 6.2-sol 1) · 130.7k fresh of 1.78M tok

_Tokens and calls; ≈$ is an API-equivalent estimate, not a bill._

---
_Built by the engine from `prereg.md`, `results/metrics.json`, `results/figures.yaml`, `concept.mmd` and `audit.json`. Raw report: [exec_report.md](exec_report.md)._

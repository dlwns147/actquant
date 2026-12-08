# E-0043 — Matched-memory disagreement between independent-head and joint value screens

**prediction not checked** · audit ✗ failed · 1.29 GPU-h (self_reported)

- Tests **C-0141** (hypothesis, now parked): Among byte-matched pairs of intact joint weight, cache and pruning allocations on which an independent-head value-error screen and a joint-head value-error screen choose opposite members, the member the joint screen prefers gives higher complete-answer exact match on fresh lookup prompts, with a signed gold-versus-rival logit margin that moves in the same direction.

## 1. What the idea changes

_No concept diagram (the S1/S6 synthesis writes one in a `concept` block)._

## 2. Prediction vs result

- **no data** [win] — em_diff_ci_lower_min_over_pairs (joint_choice) = –, predicted < 0.0 · In both pairs the joint-screen choice beats the independent-head choice with the 95 percent interval above zero.
- **no data** [win] — em_diff_min_over_pairs (joint_choice) = –, predicted < 0.05 · The smaller of the two paired gains is at least 5 points, the least that would make an allocator switch screens.
- **no data** [kill] — em_diff_ci_upper_max_over_pairs (joint_choice) = –, predicted < 0.03 · Both pairs exclude a gain of 3 points, a precise null, so the independent-head screen loses nothing.
## 3. Figures from the run

_None listed in `results/figures.yaml`._

## Model usage

- Running and auditing: Claude 2 calls · ≈$6.72 · 4.32M tok | Codex –
- The iteration that designed it (shared with any other experiment it designed): Claude 2 calls · ≈$1.99 · 2.29M tok | Codex 1 calls (6.2-sol 1) · 74.2k fresh of 622.0k tok

_Tokens and calls; ≈$ is an API-equivalent estimate, not a bill._

---
_Built by the engine from `prereg.md`, `results/metrics.json`, `results/figures.yaml`, `concept.mmd` and `audit.json`. Raw report: [exec_report.md](exec_report.md)._

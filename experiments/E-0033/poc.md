# E-0033 — Skipped-position calibration versus ordinary short calibration

**prediction not checked** · audit ✗ failed · 0 GPU-h (measured)

- Tests **C-0122** (hypothesis, now hypothesized): For a frozen byte-matched pool of eight Qwen3-8B joint compression allocations at 5.762 GiB, calibrating with skipped rotary positions improves agreement with the dense 24,576-token synthetic retrieval ranking and improves the selected allocation's exact-match accuracy relative to ordinary short calibration.

## 1. What the idea changes

_No concept diagram (the S1/S6 synthesis writes one in a `concept` block)._

## 2. Prediction vs result

- **no data** [win] — pick_gain_pp (transfer) = –, predicted < 10 · The skipped selector yields a practically meaningful dense exact-answer gain over the ordinary short selector.
- **no data** [win] — pick_gain_lcb_pp (transfer) = –, predicted < 0 · The paired dense verdict excludes zero gain.
- **no data** [win] — rho_skipped (transfer) = –, predicted < 0.6 · Skipped calibration substantially agrees with the dense ranking.
- **no data** [win] — rho_gain (transfer) = –, predicted < 0.2 · Skipped positions add substantial rank agreement over the ordinary short rival.
- **no data** [kill] — pick_gain_ucb_pp (transfer) = –, predicted < 0 · The skipped selector reliably loses to the measured rival on dense answers.
- **no data** [kill] — same_pick (transfer) = –, predicted < 0.5 · Identical locked picks make the positional intervention unable to improve the tested decision.
## 3. Figures from the run

_None listed in `results/figures.yaml`._

## Model usage

- Running and auditing: Claude – | Codex –
- The iteration that designed it (shared with any other experiment it designed): Claude 1 calls · ≈$0.29 · 473.5k tok | Codex 2 calls (6.2-astra 1 · 6.2-sol 1) · 120.6k fresh of 1.31M tok

_Tokens and calls; ≈$ is an API-equivalent estimate, not a bill._

---
_Built by the engine from `prereg.md`, `results/metrics.json`, `results/figures.yaml`, `concept.mmd` and `audit.json`. Raw report: [exec_report.md](exec_report.md)._

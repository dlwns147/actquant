# E-0035 — Skipped-position calibration transfer

**prediction not checked** · not run yet

- Tests **C-0122** (hypothesis, now hypothesized): For a frozen byte-matched pool of eight Qwen3-8B joint compression allocations at 5.762 GiB, calibrating with skipped rotary positions improves agreement with the dense 24,576-token synthetic retrieval ranking and improves the selected allocation's exact-match accuracy relative to ordinary short calibration.

## 1. What the idea changes

```mermaid
flowchart LR
  P[Same short prompts] --> O[Ordinary positions]
  P --> S["8,192-position gap (changed)"]
  O --> A[Lock ordinary pick]
  S --> B[Lock skipped pick]
  A --> D[Independent dense prompts]
  B --> D
  D --> M[Exact-match gain and rank agreement]
```

## 2. Prediction vs result

- **no data** [win] — pick_gain_pp (transfer) = –, predicted < 10 · Skipping positions yields a practically meaningful gain in dense exact match over ordinary calibration.
- **no data** [win] — pick_gain_lcb_pp (transfer) = –, predicted < 0 · The paired 95% interval resolves a positive gain.
- **no data** [win] — rho_skipped (transfer) = –, predicted < 0.6 · Skipped calibration agrees with the dense allocation ranking.
- **no data** [win] — rho_gain (transfer) = –, predicted < 0.2 · Skipped calibration substantially improves rank agreement over ordinary calibration.
- **no data** [kill] — pick_gain_ucb_pp (transfer) = –, predicted < 0 · The paired 95% interval resolves a loss for the skipped selector.
- **no data** [kill] — same_pick (transfer) = –, predicted < 0.5 · The two selectors make the same allocation decision in this pool.
## 3. Figures from the run

_None listed in `results/figures.yaml`._

## Model usage

- Running and auditing: Claude 3 calls · ≈$2.69 · 2.14M tok | Codex –
- The iteration that designed it (shared with any other experiment it designed): Claude – | Codex 1 calls (6.2-sol 1) · 96.0k fresh of 1.10M tok

_Tokens and calls; ≈$ is an API-equivalent estimate, not a bill._

---
_Built by the engine from `prereg.md`, `results/metrics.json`, `results/figures.yaml`, `concept.mmd` and `audit.json`. Raw report: [exec_report.md](exec_report.md)._

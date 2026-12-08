# E-0031 — Recovering feasible batch improvements at half cost

**prediction not checked** · audit ✗ failed · 0 GPU-h (measured)

- Tests **C-0120** (hypothesis, now hypothesized): In one logged Qwen3-8B joint weight, key/value cache and pruning search, evaluating 25 proposals chosen by cap-feasible allocation coverage recovers more of the full 50-proposal batch's available calibration-score gain than the best equal-count ordering policy, including a historical nearest-neighbor score ranker.

## 1. What the idea changes

_No concept diagram (the S1/S6 synthesis writes one in a `concept` block)._

## 2. Prediction vs result

- **no data** [win] — overall_advantage_lower_pp (allocation_cover) = –, predicted < 10 · A ten-point minimum advantage establishes a material pooled improvement on the archive.
- **no data** [win] — late_advantage_lower_pp (allocation_cover) = –, predicted < 10 · A ten-point minimum advantage in rounds 100–200 rules out a win confined to early rounds.
- **no data** [win] — late_5155_advantage_lower_pp (allocation_cover) = –, predicted < 10 · A ten-point minimum advantage at the 5.155 GiB cap makes the late result relevant at the first target.
- **no data** [win] — late_5762_advantage_lower_pp (allocation_cover) = –, predicted < 10 · A ten-point minimum advantage at the 5.762 GiB cap makes the late result relevant at the second target.
- **no data** [kill] — overall_advantage_upper_pp (allocation_cover) = –, predicted < 0 · A zero or negative advantage even after removing the most unfavorable round defeats the registered pooled claim.
## 3. Figures from the run

_None listed in `results/figures.yaml`._

## Model usage

- Running and auditing: Claude – | Codex –
- The iteration that designed it (shared with any other experiment it designed): Claude 1 calls · ≈$0.35 · 583.0k tok | Codex 2 calls (6.2-astra 1 · 6.2-sol 1) · 73.6k fresh of 682.6k tok

_Tokens and calls; ≈$ is an API-equivalent estimate, not a bill._

---
_Built by the engine from `prereg.md`, `results/metrics.json`, `results/figures.yaml`, `concept.mmd` and `audit.json`. Raw report: [exec_report.md](exec_report.md)._

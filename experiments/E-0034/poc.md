# E-0034 — Pooled recovery from half-batch compression search

**prediction not met** · audit ✗ failed · 0.243 GPU-h (measured)

- Tests **C-0126** (hypothesis, now hypothesized): On the logged Qwen3-8B joint compression search, evaluating 25 of each 50 proposals selected by cap-feasible allocation coverage recovers at least 10 percentage points more available calibration gain than the strongest equal-count rival across ten memory caps, both overall and in rounds 100–200, including after any single-round deletion.

## 1. What the idea changes

```mermaid
flowchart LR
  H[Prior archive scores] --> S["Choose 25 proposals (changed)"]
  P[50 proposals and hard caps] --> S
  S --> G[Recovered calibration gain]
  P --> F[Full-batch available gain]
  F --> G
  G --> C[Compare equal-count policies]
```

## 2. Prediction vs result

- **not met** [win] — overall_margin_met (allocation_cover) = 0, predicted > 0.5 · The smallest overall advantage is at least 10 percentage points of available gain.

![overall_margin_met](figures/prediction-1.svg)

- **not met** [win] — late_margin_met (allocation_cover) = 0, predicted > 0.5 · The smallest advantage in rounds 100–200 is at least 10 percentage points of available gain.

![late_margin_met](figures/prediction-2.svg)

- **met** [kill] — overall_no_advantage (allocation_cover) = 1, predicted > 0.5 · Even the largest overall advantage is at most zero percentage points of available gain.

![overall_no_advantage](figures/prediction-3.svg)

## 3. Figures from the run

### Pooled recovered gain by 25-of-50 selection policy

![Pooled recovered gain by 25-of-50 selection policy](results/figures/pooled_recovery.png)

One logged Qwen3-8B search trace, pooled over ten memory caps; 100% = what scoring all 50 proposals recovers. **How to read:** Higher bars recover more of the full-batch gain; allocation_cover is the claimed policy, the others are equal-count rivals.

### Coverage advantage over the strongest rival under single-round deletions

![Coverage advantage over the strongest rival under single-round deletions](results/figures/deletion_advantage.png)

Point 0 is the full slice; each later point deletes one productive round from the pooled sums. **How to read:** Win needs every point at or above the green line in both slices; kill holds if every overall point is at or below the red line.

## Model usage

- Running and auditing: Claude 4 calls · ≈$2.64 · 1.19M tok | Codex –
- The iteration that designed it (shared with any other experiment it designed): Claude 1 calls · ≈$0.14 · 267.3k tok | Codex 2 calls (6.2-sol 2) · 126.9k fresh of 2.05M tok

_Tokens and calls; ≈$ is an API-equivalent estimate, not a bill._

---
_Built by the engine from `prereg.md`, `results/metrics.json`, `results/figures.yaml`, `concept.mmd` and `audit.json`. Raw report: [exec_report.md](exec_report.md)._

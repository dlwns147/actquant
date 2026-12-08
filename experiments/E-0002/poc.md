# E-0002 — Held-out class offsets on archived TREC coarse questions

**prediction not checked** · audit ✗ failed · 1.57 GPU-h (measured)


## 1. What the idea changes

_No concept diagram (the S1/S6 synthesis writes one in a `concept` block)._

## 2. Prediction vs result

_No machine-readable prediction in the prereg (`predictions` block)._

## 3. Figures from the run

### Constant-offset margins in the eight knapsack cells

![Constant-offset margins in the eight knapsack cells](results/figures/c0024_margins.png)

Each row is one cell: a budget (5.155 or 5.762 GiB) and one label map (map0 is the original; maps 1-3 rename the labels). It shows held-out residual accuracy, the mean pairwise AUROC change and the question-dependent shift fraction kappa for that cell. Points use the seed-17 two-fold split; bars are 90% intervals from 10,000 question-level bootstrap draws. **How to read:** The grey band marks the +-0.02 margin for residual accuracy and AUROC change; the dashed line marks kappa = 0.10. C-0024 predicts that every interval sits inside the grey band and every kappa interval sits left of the dashed line.

### Fitted class-preference offsets, original label map

![Fitted class-preference offsets, original label map](results/figures/offsets_map0.png)

Knapsack-minus-FP16 log scores for the six classes, centered within each question and averaged over all 175 questions. One bar group per budget. **How to read:** A bar shows how much the knapsack favors that class relative to FP16 (in nats) after removing each question's mean shift.

### Pairwise AUROC, FP16 vs knapsack

![Pairwise AUROC, FP16 vs knapsack](results/figures/pair_auroc_map0.png)

Each point is one of the 15 class pairs. The axes give that pair's AUROC when questions of its two gold classes are ranked by log odds. Original label map, both budgets. **How to read:** Points above the diagonal are class pairs whose questions the knapsack orders better than FP16.

## Model usage

- Running and auditing: Claude 3 calls · ≈$8.71 · 13.21M tok | Codex 3 calls (CLI default 3) · 93.3k fresh of 726.3k tok
- The iteration that designed it (shared with any other experiment it designed): Claude – | Codex –

_Tokens and calls; ≈$ is an API-equivalent estimate, not a bill._

---
_Built by the engine from `prereg.md`, `results/metrics.json`, `results/figures.yaml`, `concept.mmd` and `audit.json`. Raw report: [exec_report.md](exec_report.md)._

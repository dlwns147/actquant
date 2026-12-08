# E-0037 — Transferred query moments versus the same document's full-prompt mask (C-0124)

**KILL (engine)** · audit ✓ passed · 0.716 GPU-h (measured)

- Tests **C-0124** (hypothesis, now killed): A ThinK channel mask built from per-layer query second moments pooled on other documents (combined with the new document's key moments) gives lower held-out decode-time attention-output error than the mask fitted on the last 32 prompt queries at the same prune depth, so prompt-tail pricing used by J and the knapsack's sensitivities hides a pruning cost.

## 1. What the idea changes

```mermaid
flowchart LR
  D[gov_report doc 8K] --> K[post-RoPE keys, one layer]
  K --> P["mask source: full prompt / transferred (changed in B)"]
  P --> R["rotate + quantize K at 2/3/4 bits"]
  R --> F["final mask on / off (changed in A)"]
  F --> C["decode replay: old keys + FP recent"]
  C --> E[post-o_proj error vs FP16]
```

## 2. Prediction vs result

- **not met** [win] — transfer_vs_full_ratio_cont (p64_k2) = 0.9976, predicted > 1.08 · The full-prompt mask costs at least 8% more continuation error than the transferred mask, so transfer helps beyond using more queries.

![transfer_vs_full_ratio_cont](figures/prediction-1.svg)

- **not met** [win] — switch_gain (transfer_vs_full_cap) = 0.005945, predicted > 0.05 · The transferred source picks a different option that lowers held-out error by at least 5% under the common byte cap.

![switch_gain](figures/prediction-2.svg)

- **met** [kill] — transfer_vs_full_ratio_cont (p64_k2) = 0.9976, predicted < 1.03 · The full-prompt mask is as good as the transferred mask, so cross-document transfer adds nothing.

![transfer_vs_full_ratio_cont](figures/prediction-3.svg)

## 3. Figures from the run

### Full-prompt mask error over transferred mask error, per layer (2-bit keys, prune 64)

![Full-prompt mask error over transferred mask error, per layer (2-bit keys, prune 64)](results/figures/ratio_by_layer.png)

Pooled over the 8 evaluation documents (8-15), 64 continuation queries each; one run (deterministic, no seeds). Dashed lines at 1.08 (win) and 1.03 (kill) thresholds. **How to read:** Points above 1 mean the transferred-moment mask gives lower post-o_proj error than the document's own full-prompt mask in that layer; the preregistered statistic is the median of the circles.

### Median-over-layers error ratios between mask sources, by key bits and prune depth

![Median-over-layers error ratios between mask sources, by key bits and prune depth](results/figures/ratio_by_depth.png)

Evaluation documents 8-15; ratios above 1 mean the second-named source has lower error. **How to read:** Compare the full/transferred curve with 1.0 across bit widths and depths; window/full shows how much the last-32-query ThinK mask loses against using all prompt queries.

## Model usage

- Running and auditing: Claude 3 calls · ≈$3.58 · 3.37M tok | Codex 1 calls (6.2-sol 1) · 68.1k fresh of 716.8k tok
- The iteration that designed it (shared with any other experiment it designed): Claude 2 calls · ≈$0.97 · 1.29M tok | Codex 1 calls (6.2-sol 1) · 71.9k fresh of 1.10M tok

_Tokens and calls; ≈$ is an API-equivalent estimate, not a bill._

---
_Built by the engine from `prereg.md`, `results/metrics.json`, `results/figures.yaml`, `concept.mmd` and `audit.json`. Raw report: [exec_report.md](exec_report.md)._

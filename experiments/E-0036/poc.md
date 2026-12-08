# E-0036 — Final-mask noise deletion as an allocation choice (C-0123)

**HOLD (engine)** · audit ✓ passed · 0.375 GPU-h (measured)

- Tests **C-0123** (hypothesis, now hypothesized): In the deployed ThinK+KIVI fake-quant path (mask, Hadamard-rotate, per-channel quantize, un-rotate, mask), the second mask deletes the rotated quantization noise on pruned key channels, so at 2-bit keys a frozen moderate prune depth lowers decode-time attention-output error, while at 4-bit keys it does not and with the final mask disabled the 2-bit gain disappears.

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

- **met** [win] — joint_gain_mask_on (joint_vs_simple) = 0.5452, predicted > 0.1 · The joint choice lowers held-out error by at least 10% against the depth-from-4-bit policy at the same byte cap.

![joint_gain_mask_on](figures/prediction-1.svg)

- **not met** [win] — joint_gain_mask_off (joint_vs_simple) = 0.5384, predicted < 0.05 · With the final mask off for both choices the advantage largely disappears, which ties the gain to noise deletion.

![joint_gain_mask_off](figures/prediction-2.svg)

- **not met** [kill] — joint_gain_mask_on (joint_vs_simple) = 0.5452, predicted < 0.03 · The joint choice gains under 3%, so noise deletion does not change the equal-memory allocation.

![joint_gain_mask_on](figures/prediction-3.svg)

## 3. Figures from the run

### Per-layer key bits and prune depth: joint vs simple

![Per-layer key bits and prune depth: joint vs simple](results/figures/choices.png)

Choices frozen on documents 0-7 with the final mask on, each under the per-layer cap (bytes of 3-bit, depth 0). 16-bit drawn at 5. **How to read:** Where the two lines differ, the joint choice picks a different bits/depth pair than the depth-from-4-bit policy.

### Joint gain per held-out document, final mask on vs off

![Joint gain per held-out document, final mask on vs off](results/figures/gain_per_doc.png)

Gain = 1 - summed (36 layers) post-o_proj error of the joint choice / that of the simple choice; documents 8-15, one run. **How to read:** Green dotted = 10% win threshold, red = 3% kill threshold (mask on); black = 5% mask-off threshold.

## Ruled out on the way

- C-0124 (killed): A ThinK channel mask built from per-layer query second moments pooled on other documents (combined with the new document's key moments) gives lower held-out decode-time attention-output error than the mask fitted on the last 32 prompt queries at the same prune depth, so prompt-tail pricing used by J and the knapsack's sensitivities hides a pruning cost.
  - G-0158: E-0037 (audited) found the same-document full-prompt mask error over transferred-mask error at 64 pruned channels and 2-bit keys to be 0.998 (95% CI 0.983-1.015) on 8 held-out gov_report documents at 8K context with 64 continuation queries, below the 1.03 kill threshold, and no layer changed its chosen option under the common byte cap.
  - G-0159: killed at iter 115 by both voters: E-0037 refuted the transferred-query-mask idea (C-0124); wait for the running E-0036 probe of whether ThinK pruning deletes 2-bit key quantization noise (C-0123), then close this pruning-coupling thread if it also misses.

## Model usage

- Running and auditing: Claude 7 calls · ≈$7.02 · 5.09M tok | Codex 2 calls (6.2-sol 2) · 120.5k fresh of 1.32M tok
- The iteration that designed it (shared with any other experiment it designed): Claude 2 calls · ≈$0.97 · 1.29M tok | Codex 1 calls (6.2-sol 1) · 71.9k fresh of 1.10M tok

_Tokens and calls; ≈$ is an API-equivalent estimate, not a bill._

---
_Built by the engine from `prereg.md`, `results/metrics.json`, `results/figures.yaml`, `concept.mmd` and `audit.json`. Raw report: [exec_report.md](exec_report.md)._

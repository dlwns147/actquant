# E-0027 — Does a second gold copy reverse a cache-lean vs weight-lean ranking? (E-0026 redesign)

**prediction not met** · audit ✗ failed · 18 GPU-h (self_reported)

- Tests **C-0099** (hypothesis, now parked): On Qwen3-8B at 16K tokens and a 5.155 GiB cap, a cache-lean and a weight-lean allocation have opposite signs of complete-answer exact-match gap when the gold record appears once versus twice, so single-source retrieval can misrank memory-matched allocations for workloads with redundant evidence.

## 1. What the idea changes

```mermaid
flowchart LR
  P["16K UUID records: gold once (early or late) or twice (changed)"] --> M[Qwen3-8B]
  A["Rung A 5.155 GiB: weights 2/3-bit (changed), K/V 4-bit vs 2-bit"] --> G{"30-item pilot gate: both arms 15-85% exact match"}
  B["Rung B 5.762 GiB: weights 3/4-bit (fallback)"] --> G
  G --> M
  F[FP16 reference] --> E
  M --> E[exact match per condition]
  E --> I["R minus S interaction, 95% bootstrap"]
```

## 2. Prediction vs result

- **not met** [win] — reversal_resolved (contrast) = 0, predicted > 0.5 · The cache-lean minus weight-lean gap has resolved opposite signs with one gold copy and with two.

![reversal_resolved](figures/prediction-1.svg)

- **met** [win] — interaction_dist_lo (contrast) = 0.1167, predicted > 0.05 · The 95% interval for R minus S lies wholly outside plus or minus 5 points, so the interaction is practically important and not a rounding effect.

![interaction_dist_lo](figures/prediction-2.svg)

- **not met** [kill] — interaction_abs_hi (contrast) = 0.3667, predicted < 0.05 · The whole 95% interval for R minus S lies inside plus or minus 5 points, so a practically important ranking interaction is ruled out for this pair.

![interaction_abs_hi](figures/prediction-3.svg)

## 3. Figures from the run

_None listed in `results/figures.yaml`._

## Ruled out on the way

- C-0100 (parked): On Qwen3-8B at 16K tokens and 5.155 GiB, a second identical copy of the gold record shrinks the FP16-referenced gold-answer log-probability damage of the weight-lean and cache-lean allocations by the same fraction, so any exact-match ranking change under redundancy is a ceiling artifact.
- C-0101 (parked): On Qwen3-8B at 16K tokens and 5.155 GiB, the exact-match accuracy of each allocation with two gold copies equals its accuracy with the gold record at the better single placement, so redundancy gains are positional recency effects rather than evidence aggregation.

## Model usage

- Running and auditing: Claude 4 calls · ≈$2.70 · 1.57M tok | Codex –
- The iteration that designed it (shared with any other experiment it designed): Claude 1 calls · ≈$0.78 · 1.20M tok | Codex –

_Tokens and calls; ≈$ is an API-equivalent estimate, not a bill._

---
_Built by the engine from `prereg.md`, `results/metrics.json`, `results/figures.yaml`, `concept.mmd` and `audit.json`. Raw report: [exec_report.md](exec_report.md)._

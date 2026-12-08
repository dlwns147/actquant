# E-0026 — Does a second gold copy reverse a cache-lean vs weight-lean ranking at 5.155 GiB?

**prediction not checked** · audit ✗ failed · 0.0847 GPU-h (measured)

- Tests **C-0099** (hypothesis, now parked): On Qwen3-8B at 16K tokens and a 5.155 GiB cap, a cache-lean and a weight-lean allocation have opposite signs of complete-answer exact-match gap when the gold record appears once versus twice, so single-source retrieval can misrank memory-matched allocations for workloads with redundant evidence.

## 1. What the idea changes

```mermaid
flowchart LR
  P["16K records: gold once (early or late) or twice (changed)"] --> M[Qwen3-8B]
  A["Cache-lean vs weight-lean at 5.155 GiB"] --> M
  F[FP16 reference] --> E
  M --> E[complete-answer exact match]
  E --> S["gap S (one copy)"]
  E --> R["gap R (two copies)"]
  S --> I["R minus S with 95% interval"]
  R --> I
```

## 2. Prediction vs result

- **no data** [win] — interaction_R_minus_S (KVq_lean vs W_lean) = –, predicted < 0.05 · The cache-lean minus weight-lean exact-match gap changes by more than 5 percentage points between single-copy and two-copy conditions, with opposite signs resolved by simultaneous 95% intervals.
- **no data** [kill] — interaction_R_minus_S (KVq_lean vs W_lean) = –, predicted < 0.05 · The 95% interval for R minus S lies entirely inside plus or minus 5 percentage points, so a practically important ranking interaction is ruled out for this allocation pair.
## 3. Figures from the run

_None listed in `results/figures.yaml`._

## Ruled out on the way

- C-0100 (parked): On Qwen3-8B at 16K tokens and 5.155 GiB, a second identical copy of the gold record shrinks the FP16-referenced gold-answer log-probability damage of the weight-lean and cache-lean allocations by the same fraction, so any exact-match ranking change under redundancy is a ceiling artifact.
- C-0101 (parked): On Qwen3-8B at 16K tokens and 5.155 GiB, the exact-match accuracy of each allocation with two gold copies equals its accuracy with the gold record at the better single placement, so redundancy gains are positional recency effects rather than evidence aggregation.

## Model usage

- Running and auditing: Claude 1 calls · ≈$0.39 · 398.0k tok | Codex –
- The iteration that designed it (shared with any other experiment it designed): Claude 2 calls · ≈$3.06 · 4.04M tok | Codex 1 calls (6.2-sol 1) · 82.9k fresh of 581.4k tok

_Tokens and calls; ≈$ is an API-equivalent estimate, not a bill._

---
_Built by the engine from `prereg.md`, `results/metrics.json`, `results/figures.yaml`, `concept.mmd` and `audit.json`. Raw report: [exec_report.md](exec_report.md)._

# E-0016 — Shuffle stability on archived discordant verdict items

**prediction not checked** · audit ✓ passed · 0 GPU-h (measured)

- Tests **C-0053** (hypothesis, now parked): On archived HELMET ICL and RAG verdict items rerun under answer-preserving shuffles at 5.155 and 5.762 GiB, the knapsack baseline (unchanged MCKP comparator) has higher shuffle agreement than s0le (the J-search pick) on the same items within each original-correctness stratum, so its archived wins coincide with greater intrinsic stability.

## 1. What the idea changes

```mermaid
flowchart LR
  G[synthetic items from E-0012] --> S["demo / document order (changed)"]
  S --> K[knapsack arm]
  S --> L[s0le arm]
  S --> F[FP16 reference]
  K --> P[pairs of shuffled answers]
  L --> P
  P --> D["same-correct / same-wrong / different / invalid"]
  F --> M[FP16-match adjustment]
  D --> R[ranking test vs archived sign]
  D --> X[mechanism: C-0049 C-0050 C-0051]
  M --> X
```

## 2. Prediction vs result

- **no data** — delta_agree_both_wrong_5762 (knapsack_minus_s0le_5762) = –, predicted < 0.0 · At 5.762 GiB, higher knapsack agreement on items both arms got wrong means its stability is not a by-product of being correct.

![delta_agree_both_wrong_5762](figures/prediction-1.svg)

- **no data** — delta_agree_both_wrong_5155 (knapsack_minus_s0le_5155) = –, predicted < 0.0 · At 5.155 GiB, higher knapsack agreement on items both arms got wrong means its stability is not a by-product of being correct.

![delta_agree_both_wrong_5155](figures/prediction-2.svg)

- **no data** — delta_agree_both_correct_5762 (knapsack_minus_s0le_5762) = –, predicted < 0.0 · At 5.762 GiB, higher knapsack agreement on items both arms got right means greater stability at equal original correctness.

![delta_agree_both_correct_5762](figures/prediction-3.svg)

## 3. Figures from the run

_None listed in `results/figures.yaml`._

## Ruled out on the way

- C-0049 (parked): On E-0012's synthetic shuffle prompts, the difference in shuffle agreement between the knapsack baseline (multiple-choice knapsack over FP16-referenced per-layer sensitivities, used unchanged) and s0le (the project's J-search pick) at 5.155 and 5.762 GiB is explained by each arm's rate of matching the 16-bit (FP16) model's answer on the same shuffles.
- C-0050 (parked): On E-0012's synthetic shuffle prompts at 5.155 and 5.762 GiB, the excess shuffle agreement of the more stable of the knapsack baseline and s0le (the J-search pick) comes from repeating the same wrong answer across shuffles, not from repeating the correct answer.
- C-0051 (parked): On E-0012's synthetic prompts, the knapsack-minus-s0le shuffle agreement difference (knapsack = unchanged MCKP baseline, s0le = J-search pick) arises from document-order shuffles and depends on the gold document's position quintile, while demonstration-order shuffles show no arm difference.
- C-0052 (parked): Among uniformly sampled memory-feasible Qwen3-8B 16K configurations at 5.155 and 5.762 GiB (E-0013's pool, independent of the knapsack), a configuration's synthetic shuffle agreement rank-correlates positively with its fresh six-task verdict score, and more strongly than negative J (token-averaged JSD to FP16 on 16 gov_report documents, lower is better).

## Model usage

- Running and auditing: Claude 2 calls · ≈$1.40 · 1.58M tok | Codex 2 calls (CLI default 2) · 35.2k fresh of 289.2k tok
- The iteration that designed it (shared with any other experiment it designed): Claude 5 calls · ≈$3.52 · 2.11M tok | Codex 5 calls (CLI default 5) · 97.2k fresh of 653.2k tok

_Tokens and calls; ≈$ is an API-equivalent estimate, not a bill._

---
_Built by the engine from `prereg.md`, `results/metrics.json`, `results/figures.yaml`, `concept.mmd` and `audit.json`. Raw report: [exec_report.md](exec_report.md)._

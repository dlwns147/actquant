# E-0017 — Shuffle agreement versus verdict across a uniform configuration pool

**prediction not checked** · not run yet

- Tests **C-0052** (hypothesis, now parked): Among uniformly sampled memory-feasible Qwen3-8B 16K configurations at 5.155 and 5.762 GiB (E-0013's pool, independent of the knapsack), a configuration's synthetic shuffle agreement rank-correlates positively with its fresh six-task verdict score, and more strongly than negative J (token-averaged JSD to FP16 on 16 gov_report documents, lower is better).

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

- **no data** — mean_spearman_agree_verdict (pool_mean_over_5155_5762) = –, predicted < 0.0 · A positive mean rank correlation between agreement and fresh six-task score means agreement ranks configurations the way the benchmark does.
- **no data** — mean_spearman_agree_minus_negJ (pool_mean_over_5155_5762) = –, predicted < 0.0 · A positive excess over the negative-J correlation means agreement ranks the pool better than the existing FP16-divergence score.
## 3. Figures from the run

_None listed in `results/figures.yaml`._

## Ruled out on the way

- C-0049 (parked): On E-0012's synthetic shuffle prompts, the difference in shuffle agreement between the knapsack baseline (multiple-choice knapsack over FP16-referenced per-layer sensitivities, used unchanged) and s0le (the project's J-search pick) at 5.155 and 5.762 GiB is explained by each arm's rate of matching the 16-bit (FP16) model's answer on the same shuffles.
- C-0050 (parked): On E-0012's synthetic shuffle prompts at 5.155 and 5.762 GiB, the excess shuffle agreement of the more stable of the knapsack baseline and s0le (the J-search pick) comes from repeating the same wrong answer across shuffles, not from repeating the correct answer.
- C-0051 (parked): On E-0012's synthetic prompts, the knapsack-minus-s0le shuffle agreement difference (knapsack = unchanged MCKP baseline, s0le = J-search pick) arises from document-order shuffles and depends on the gold document's position quintile, while demonstration-order shuffles show no arm difference.
- C-0053 (parked): On archived HELMET ICL and RAG verdict items rerun under answer-preserving shuffles at 5.155 and 5.762 GiB, the knapsack baseline (unchanged MCKP comparator) has higher shuffle agreement than s0le (the J-search pick) on the same items within each original-correctness stratum, so its archived wins coincide with greater intrinsic stability.

## Model usage

- Running and auditing: Claude – | Codex –
- The iteration that designed it (shared with any other experiment it designed): Claude 5 calls · ≈$3.52 · 2.11M tok | Codex 5 calls (CLI default 5) · 97.2k fresh of 653.2k tok

_Tokens and calls; ≈$ is an API-equivalent estimate, not a bill._

---
_Built by the engine from `prereg.md`, `results/metrics.json`, `results/figures.yaml`, `concept.mmd` and `audit.json`. Raw report: [exec_report.md](exec_report.md)._

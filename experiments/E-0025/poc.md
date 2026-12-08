# E-0025 — Do task-specific allocation gains transfer?

**KILL (engine)** · audit ✓ passed · 0.0306 GPU-h (measured)

- Tests **C-0096** (hypothesis, now killed): At 5.762 GiB on Qwen3-8B at 16,384 tokens, selecting one of 20 frozen band-uniform allocations separately for each of six tasks on 50 question clusters per task yields at least two equally weighted six-task percentage points of expected held-out advantage over selecting the best common allocation on the same question clusters.

## 1. What the idea changes

_No concept diagram (the S1/S6 synthesis writes one in a `concept` block)._

## 2. Prediction vs result

- **not met** [win] — win_flag (heldout_5.762) = 0, predicted > 0.5 · The valid primary lower bound reaches two percentage points over the locked common-allocation rival.

![win_flag](figures/prediction-1.svg)

- **met** [kill] — kill_flag (heldout_5.762) = 1, predicted > 0.5 · The valid primary upper bound falls below two percentage points over the locked common-allocation rival.

![kill_flag](figures/prediction-2.svg)

## 3. Figures from the run

### Task-specific minus common allocation, selection half vs held-out half

![Task-specific minus common allocation, selection half vs held-out half](results/figures/gap_selection_vs_heldout.png)

Exact paired differences over 50 question clusters per task per half (one greedy run per allocation, one frozen pool of 20 draws per cap). Black = held-out half with approximate 95% intervals (per task normal; 6-task mean Welch t, choices held fixed). Open grey diamonds = selection half, shown as point values only; these scores chose the allocations, so they are descriptive and carry no interval or coverage claim. The red +2 pp criterion applies only to the primary cap, 5.762 GiB. **How to read:** The grey selection-half values are biased upward by selection and are not evidence of transfer. Only the black held-out 6-task interval is the test. At 5.762 GiB its upper bound (+0.26 pp) lies below the +2 pp line, which is the preregistered KILL outcome. At 5.155 GiB (secondary) no decision threshold is applied.

### Held-out six-task contrasts against each other and against the knapsack

![Held-out six-task contrasts against each other and against the knapsack](results/figures/heldout_contrasts.png)

Six-task equal-weight mean paired difference on the held-out half (50 clusters per task), 95% Welch-Satterthwaite intervals; knapsack = knap7 at 5.155 GiB, knap13 at 5.762 GiB. The dashed zero line is a sign reference only; the red dotted +2 pp mark is the preregistered criterion for the primary task-specific-minus-common contrast at 5.762 GiB. **How to read:** Position relative to zero shows the sign of each difference (an interval crossing zero leaves the sign unresolved). The primary decision is read only against the +2 pp mark at 5.762 GiB; there the task-specific-minus-common interval (-6.26 to +0.26 pp) crosses zero but its upper bound is below +2 pp, which meets the KILL criterion. The knapsack contrasts are pointwise secondary comparisons with no decision threshold.

## Ruled out on the way

- C-0135 (killed): For Qwen3-8B at 16,384 tokens and a 5.762 GiB hard cap, proposing compound exchanges that fund a one-bit weight upgrade with up to four cache-option changes yields a locked pick at least two fresh six-task percentage points better than ordinary weight and cache edits followed by greedy cap-fill at the same deployed bytes and evaluation count.
  - G-0163: engine KILL verdict of E-0039: kill condition met: macro_delta_upper_pp compound_vs_repaired = 0 (< 2.0: met)

## Model usage

- Running and auditing: Claude 2 calls · ≈$3.00 · 1.43M tok | Codex 2 calls (6.2-sol 2) · 112.9k fresh of 1.19M tok
- The iteration that designed it (shared with any other experiment it designed): Claude 1 calls · ≈$0.35 · 557.1k tok | Codex 2 calls (6.2-astra 1 · 6.2-sol 1) · 90.6k fresh of 986.2k tok

_Tokens and calls; ≈$ is an API-equivalent estimate, not a bill._

---
_Built by the engine from `prereg.md`, `results/metrics.json`, `results/figures.yaml`, `concept.mmd` and `audit.json`. Raw report: [exec_report.md](exec_report.md)._

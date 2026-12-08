# E-0013 — Uniform feasible sample versus knapsack on a frozen fresh six-task panel

**prediction not checked** · not run yet

- Tests **C-0038** (hypothesis, now killed): At least 10% of uniformly sampled memory-feasible Qwen3-8B 16K configurations at each of 5.155 and 5.762 GiB score at or above the knapsack on fresh six-task items, so the five archived J-selected arms were too few to contain one.
- Tests **C-0046** (hypothesis, now parked): At each of 5.155 and 5.762 GiB, at most 1% of uniformly sampled memory-feasible Qwen3-8B 16K configurations score at or above the knapsack baseline on fresh six-task items, so pool size alone cannot explain why calibration-selected configurations lose to the knapsack.

## 1. What the idea changes

```mermaid
flowchart LR
  S["feasible W/KV/ThinK space, memory ≤ b"] --> U["uniform sampler, n per budget (changed)"]
  U --> C[sampled configs]
  K[knapsack baseline, unchanged] --> M
  C --> M[Qwen3-8B 16K, A100]
  P["frozen fresh six-task panel"] --> M
  M --> D[per-cluster paired differences]
  D --> W["panel-winner count per budget"]
  D --> G["joint cluster bootstrap: item-precision gate"]
```

## 2. Prediction vs result

- **no data** — panel_winners_max_over_budgets (uniform_sample) = –, predicted < 0.5 · Zero panel winners at both budgets (max below 0.5) would refute the at-least-10% hypothesis on this panel, an event of probability at most 0.9^(2n) under that hypothesis.
- **no data** — c0046_exceedance_flag (uniform_sample) = –, predicted < 0.5 · The flag is 1 when either budget has at least k(n) panel winners (k = 2 for n = 15 or 20, k = 3 for n = 30), which has probability at most 3.34% if prevalence is at most 1% at each budget.
## 3. Figures from the run

_None listed in `results/figures.yaml`._

## Ruled out on the way

- C-0039 (killed): At 5.155 and 5.762 GiB the knapsack has larger total final-hidden-state error than s0le but smaller error energy in the subspace spanned by unembedding differences between the answer and its top competitors, which FP16-fidelity scores do not separate.
- C-0041 (parked): Part of the knapsack's target-budget advantage over s0le comes from items where the 16-bit reference model is wrong and the knapsack is right, so FP16-referenced metrics score that gain as damage.
- C-0044 (parked): Compression preserves correct key addressing but causes the model to emit the superseded value of a key that was updated later in the context.
- C-0045 (parked): Compression raises the end-of-sequence logit above the required next token after a correct proper prefix of the gold answer, causing exact-match losses under greedy decoding.
  - G-0149: The zero-GPU archive split in E-0014 could not resolve either claim: FP16-aligned binary items were too few (7 to 50 per HELMET task) to bound the FP16-wrong fraction, no margin cell had full-label FP16 scores from A100 hardware, and the descriptive counts showed no higher FP16-wrong share among knapsack exclusive wins (5 of 17 vs 9 of 17 at 5.155 GiB, 9 of 18 vs 4 of 8 at 5.762 GiB).
  - G-0151: In E-0019 on 16 held-out 4,096-token gov_report documents, the knapsack-minus-s0le projected error was resolved above zero at 5.155 GiB (+0.534, interval +0.273 to +0.772) and 5.762 GiB (+0.503, +0.225 to +0.848), meeting the preregistered kill row, with the same signs on J's 16 selection documents; the earlier synthetic-prompt test E-0011 was also adverse, so the metric ranks the knapsack wrongly on both prose and task prompts (pending the formal audit of E-0019).
  - G-0152: killed at iter 52 by both voters: E-0019 refutes C-0039 (knapsack error avoids answer-separating directions) at both target budgets on two 16-document prose sets, E-0018 had no data, and the follow-ups stay parked; close this thread once the zero-GPU-hour audit of E-0019 confirms the run.

## Model usage

- Running and auditing: Claude 3 calls · ≈$3.31 · 4.52M tok | Codex 3 calls (6-luna 3) · 63.1k fresh of 341.3k tok
- The iteration that designed it (shared with any other experiment it designed): Claude 3 calls · ≈$1.63 · 1.20M tok | Codex 3 calls (CLI default 3) · 57.2k fresh of 350.2k tok

_Tokens and calls; ≈$ is an API-equivalent estimate, not a bill._

---
_Built by the engine from `prereg.md`, `results/metrics.json`, `results/figures.yaml`, `concept.mmd` and `audit.json`. Raw report: [exec_report.md](exec_report.md)._

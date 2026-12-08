# E-0030 — Are incumbent precision profiles rare under placement sampling?

**prediction met** · audit ✓ passed · 0.753 GPU-h (measured)

- Tests **C-0094** (problem, now open): At a fixed full-document evaluation budget and hard memory cap, it is open whether joint weight, cache and channel-pruning search loses downstream quality through limited candidate proposal coverage, unstable calibration comparisons or a stable calibration objective that misorders candidates on fresh tasks.

## 1. What the idea changes

_No concept diagram (the S1/S6 synthesis writes one in a `concept` block)._

## 2. Prediction vs result

- **met** — rarity_percentile (corrected_grid_5_762) = 0, predicted < 0.1 · Corrected grid occupies a low-mass profile at 5.762 GiB if fewer than one in ten placements in that band have a profile of equal or lower multiplicity.

![rarity_percentile](figures/prediction-1.svg)

- **met** — rarity_percentile (s0le_5_762) = 0, predicted < 0.1 · The existing benchmark-free pick occupies a low-mass profile at 5.762 GiB if fewer than one in ten placements in that band have a profile of equal or lower multiplicity.

![rarity_percentile](figures/prediction-2.svg)

## 3. Figures from the run

_None listed in `results/figures.yaml`._

## Ruled out on the way

- C-0018 (parked): Did late J incumbents move substantially in allocation for sub-noise improvements at the target budgets?

## Model usage

- Running and auditing: Claude 2 calls · ≈$0.48 · 727.6k tok | Codex 2 calls (6-luna 1 · 6.2-sol 1) · 66.9k fresh of 541.7k tok
- The iteration that designed it (shared with any other experiment it designed): Claude 1 calls · ≈$0.43 · 440.2k tok | Codex 2 calls (6.2-astra 1 · 6.2-sol 1) · 107.4k fresh of 1.40M tok

_Tokens and calls; ≈$ is an API-equivalent estimate, not a bill._

---
_Built by the engine from `prereg.md`, `results/metrics.json`, `results/figures.yaml`, `concept.mmd` and `audit.json`. Raw report: [exec_report.md](exec_report.md)._

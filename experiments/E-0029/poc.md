# E-0029 — Archive census of lookup splices and early-correct cap hits

**prediction not met** · audit ✓ passed · 0 GPU-h (self_reported)

- Tests **C-0110** (problem, now open): Archived key-value lookup failures need an output-provenance count that identifies whether near-miss copies join a marker unique to the target record to an ending unique to an incorrect record.
- Tests **C-0111** (problem, now parked): The archived retrieval outputs need a frozen-parser recount to establish whether any wrong draw-only cap hits had already produced a scorable correct answer at an earlier response boundary.

## 1. What the idea changes

```mermaid
flowchart LR
  P["fixed lookup prompt (tokens and positions frozen)"] --> K["fp16 keys"]
  K --> S["swap key slots between blocks (changed): outlier span with answer block or away"]
  S --> Q["per-block key quantizer, then restore token order"]
  Q --> A1["2-bit-key allocation"]
  Q --> A2["4-bit-key allocation, byte-matched"]
  A1 --> E["exact match per layout"]
  A2 --> E
  E --> R["reversal S"]
```

## 2. Prediction vs result

- **met** — verified_splice_count (draws) = 143, predicted > 0.0 · Any token-hash-verified splice shows an output that matches parts of two source records.

![verified_splice_count](figures/prediction-1.svg)

- **not met** — verified_early_correct_count (draws) = 0, predicted > 0.0 · Any verified case shows a correct answer earlier in an output that then hit the cap.

![verified_early_correct_count](figures/prediction-2.svg)

## 3. Figures from the run

### E-0029 archive census - lookup splices and early-correct cap hits (after audit fix)

![E-0029 archive census - lookup splices and early-correct cap hits (after audit fix)](results/figures/census.png)

Left, json_kv failures in the 40 random-allocation draw files (20 per budget) split by provenance; right, eligible wrong cap hits per task (both budgets summed) and how many scored correct at the first newline, first sentence end or first 32 tokens. Source results/census_summary.json. **How to read:** The bottom (verified splice) segment on the left is the C-0110 count per budget; the right-hand bars of 0 are the C-0111 count.

## Ruled out on the way

- C-0136 (parked): It is open whether a quantization error in a value shared by several query heads makes independent-head sensitivity assessments discard the better complete-answer configuration among equally feasible joint weight, cache and channel-pruning allocations.
  - G-0162: Zero active per-head value screens in the traced paths: the s0le lineage, the stage-1 and bo3 archives, second_search_new.py and baseline_search.py are all per-layer or whole-model. Archives carry no per-head field.

## Model usage

- Running and auditing: Claude 4 calls · ≈$3.48 · 2.57M tok | Codex 2 calls (6.2-sol 2) · 108.0k fresh of 1.14M tok
- The iteration that designed it (shared with any other experiment it designed): Claude 2 calls · ≈$2.30 · 3.01M tok | Codex 1 calls (6.2-sol 1) · 84.8k fresh of 1.03M tok

_Tokens and calls; ≈$ is an API-equivalent estimate, not a bill._

---
_Built by the engine from `prereg.md`, `results/metrics.json`, `results/figures.yaml`, `concept.mmd` and `audit.json`. Raw report: [exec_report.md](exec_report.md)._

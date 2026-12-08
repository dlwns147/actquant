# E-0028 — Packing-swap reversal screen for one allocation pair

**HOLD (engine)** · audit ✓ passed · 0.88 GPU-h (measured)

- Tests **C-0113** (hypothesis, now hypothesized): On Qwen3-8B at 16K tokens and 5.762 GiB, with the tokenized prompt held fixed, moving an extreme-key-range span into the same key quantization block as a lookup record's answer reverses the complete-answer exact-match ordering of a byte-matched 2-bit-key allocation and a 4-bit-key allocation by at least 10 percentage points on each side, because the shared per-channel range coarsens the evidence keys.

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

- **not met** [win] — reversal_S_lower95 (key_lean vs key_rich) = -25.99, predicted > 10.0 · The simultaneous paired lower bound on the smaller of the two oriented gaps exceeds 10 points, so the ordering of the two allocations reverses materially with layout.

![reversal_S_lower95](figures/prediction-1.svg)

- **not met** [win] — exposure_ratio (key_lean) = 1.139, predicted > 2.0 · The swap must actually raise the packed key range at the answer tokens by 2x or more, otherwise the test is void.

![exposure_ratio](figures/prediction-2.svg)

- **no data** [kill] — reversal_S_upper95_if_exposed (key_lean vs key_rich) = –, predicted < 10 · With verified exposure, an upper bound below 10 points means no material reversal for this pair.

![reversal_S_upper95_if_exposed](figures/prediction-3.svg)

## 3. Figures from the run

### Exact match of the two byte-matched allocations in each key layout

![Exact match of the two byte-matched allocations in each key layout](results/figures/em_by_layout.png)

100 synthetic json_kv items at about 16K tokens, one greedy run each; points = exact match, bars = 95% Wilson interval; y axis starts at 0; dashed line = unquantized FP16 (native layout only). **How to read:** Gap key_lean minus key_rich in points: native -17, apart -17, together -23. A reversal would need key_lean above key_rich in apart and below it in together.

### How much the swap widened the answer block's key range

![How much the swap widened the answer block's key range](results/figures/exposure_ratio.png)

Per item, the answer block's key range (rotated basis, averaged over layers, KV heads and channels) in the together layout divided by the same block in the apart layout; grey = largest-channel variant. **How to read:** Mean ratio 1.139 (range 1.119-1.161); max-channel variant mean 1.127. The prereg requires 2.0; below 1.5 the swap counts as no material exposure.

## Model usage

- Running and auditing: Claude 10 calls · ≈$32.27 · 10.85M tok | Codex 4 calls (6.2-sol 4) · 286.5k fresh of 2.31M tok
- The iteration that designed it (shared with any other experiment it designed): Claude 2 calls · ≈$2.30 · 3.01M tok | Codex 1 calls (6.2-sol 1) · 84.8k fresh of 1.03M tok

_Tokens and calls; ≈$ is an API-equivalent estimate, not a bill._

---
_Built by the engine from `prereg.md`, `results/metrics.json`, `results/figures.yaml`, `concept.mmd` and `audit.json`. Raw report: [exec_report.md](exec_report.md)._

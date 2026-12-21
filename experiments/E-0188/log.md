# E-0188 (lab investigation)
- Question: Can a write-time-computable codec or correction (from published methods: lookahead/observability-weighted quantization, error feedback restricted to a predicted read subspace, deferred commit, read-time correction) recover most of the oracle future-read gain (E-0185 X/F 0.87-0.97) on Qwen3.5-4B GDN state at equal measured memory, closing the gap between causal bases (0.54-0.86) and the oracle?
- Goal line: G-80: our per-head state cost model / codec beats published state methods (GGA+PW, STEP, PACE) at equal measured memory on long output (MATH, ZebraLogic, cap 16,384)
- Budget: 24 GPU-h
- Opened: 2026-12-22 01:36

## Notebook
- 2026-12-22 01:36 ideas i1 started, blind, input only: decision=Claude Opus, design=Claude Fable, outside=Codex astra -> experiments/E-0188/ideas/i1/<angle>/answer.md; note what you take, set aside and why
- 2026-12-22 01:44 plan v1 from ideas i1: take all three (H1 QERA-criterion Bayes correction, H2 exact value-side sidecar, H3 LMMSE read shrinkage) as independent stage-1 arms in the E-0185 harness; set aside deferral (E-0187), diagonal Gramian allocation (2609.30950 prior; price tests failed), stochastic rounding (E-0186 swamping failed), lookahead queries (until H1 arm 2 vs 4 says estimation matters)
- 2026-12-22 01:44 review v1 started on plan.md (Codex astra low)

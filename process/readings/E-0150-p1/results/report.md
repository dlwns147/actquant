# E-0150 report

## p1 (status: done) — answer: no model is shown to predict equal-byte plan/exchange order; results/probes/p1.md (Korean)
- 2026-12-18: records-only retrodiction, CPU. Joint DP (measured unit JSD sums + KV costs), 29 single-L plans from E-0128 p8: Spearman 0.98 [0.93, 0.99], pairwise sign 365/380 [0.94, 0.98], but confounded by budget order; calibration slope 0.42, predicted/measured 0.70, prediction → 0 at high budget while measured excess floors at ~0.07e-3. Same-memory joint vs fixed-split accuracy pairs: 4, sign 3/4. Eq. 8: unit-level Spearman only (head 0.38–0.45, n=768; group 0.72–0.91, n=96; Fisher CIs from recorded scalars) → "not shown" (no sign accuracy); same-byte exchanges 2 (E-0147 p2 tie, E-0139 p4 sign match, CI includes 0). cak1 and GGA+PW: 0 usable pairs → inventory only.
- Caveats: predicted horizon (DP L) ≠ measured whole-trace JSD; no new measurements.
- Calls: wrote code/p1.py, results/p1_dp_pairs.json, results/probes/p1.md; no files outside experiments/E-0150; no temp files.

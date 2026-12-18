status: ready

# E-0151 report (p1)
**Answer:** On the single E-0149 document (tokens 2,049-16,384), under the pre-set rule (sign-accuracy CI lower bound > 0.5 and Spearman CI > 0) only C_diag (cak1, per-unit sum) and the label-averaged gradient G pass; kvl1 C_joint (all cross terms), KVTuner e_o and DEFECT key-weighting do not. The sign criterion is weak: 14 of 15 exchanges are measurably worse than K3V3, so an always-worse predictor scores 14/15 too. Spearman over the 16 plans is at best 0.55 (G, CI [0.48, 0.69]); C_joint 0.49, C_diag 0.43, DEFECT 0.53, e_o -0.19.
- E-0149 pair recomputed on 2,049-16,384: K3V3 4.08e-3, odd-layer K4V2 6.56e-3, diff +2.49e-3 [+2.06, +2.94]e-3. Forecast/measured: C_joint 10.2x / 10.5x / diff 11.0x; C_diag 7.9x / 7.9x / 7.9x (right order, magnitude ~8x too large); DEFECT (keys only) predicts the wrong order for the pair.
- C is a local quadratic: at full residual the real JSD saturates (shadow JSD 6.4e-3 vs slope-limit C 0.042 on calibration tokens), and adding cross terms (C_joint) ranked worse than the diagonal sum (7/15 vs 14/15 signs).
- Limits: one document, one seed, calibration on first 2,048 positions in an HF fp32 shadow (no sealing lag, bf16 vs fp32), DEFECT keys-only/per-channel, JVP by central finite difference, cak1 cross terms not separately computed (C_diag = diagonal approximation). FD step t=0.01 fixed before any new JSD (t=0.05 first attempt dropped after a linearity check; logs kept).
- Forecasts committed before measuring: d8550fcb. Details: results/probes/p1.md (Korean), results/scores.json, results/forecasts.json, results/measured_jsd_2049_16384.json.
- Cost about 1.0 GPU-h (GPU 1). Stop condition not triggered.

## Calls
- 2026-12-18 · exec_p1 · calibration + frozen forecasts + 15-plan replay + scores · results/, code/, report.md

## Cleanup
Scratch (replay .pt, logs) in the session scratchpad removed; GPU 1 released.

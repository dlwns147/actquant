```
VERDICT: GO — no published work re-takes a per-head KV/state price at the plan already reached under a runtime-memory cap. The only measured gain from re-linearizing is +0.95 pp on a ViT (LampQ Table 6). For GGA+PW on KV+state the size is unknown, so the first measurement is held-out KL and accuracy of GGA's full-precision-point DP vs. at-plan prices at the same cap.

Closest works:
- ScaleBITS, arXiv:2602.17698 (2026-02; HTML, App. E.1 not read). §3.1 Eq. 3 expands the loss "around the quantized model (with weights w^Q)"; Fig. 3 says the full-precision estimate "fails to produce meaningful rankings". Alg. 1 recomputes the price every iteration on a fresh batch and rejects an update if loss rises. Shared: steps 1–3 (prices taken at the current plan, measured check). Differs: weights only; |g·Δw|, not the signed term plus the squared sampled-label term; no codec running through time; no KV/state cap.
- LampQ, arXiv:2511.10004 (2025-11; HTML opened, PDF would not). §4.3: "quantized models show different sensitivity patterns compared to full-precision models". Its iterative bit update runs "until the model accuracy on the sample dataset stops improving". Table 6: +0.95 pp (DeiT-S, 3 bit). Shared: re-pricing at the plan plus a measured stop rule. Differs: ViT layers, reconstruction error.
- GGA+PW, arXiv:2610.39931 (2026-10; last ~21K characters not read). §4.2.1: "On an unquantized calibration trajectory, we use the next-token language-model loss". Eq. 8 is squared, diagonal and fixed. §4.2.3: global DP, costs computed once. App. B.5 leaves KV out. Differs at step 1 (where the price is taken).
- arXiv:2611.38968 (2026-11). Uniform widths on a grid. §7.1: KV and state errors nearly additive (4B KV4/S6 +0.003 nats), "allocated almost independently". This lowers the expected gain across the two memories, not within state at 2–3 bit.

Ids from the files:
2610.39931 part (step 1: priced at the full-precision point) | 2505.18610 PM-KVQ part (progressive, first-order, fixed) | 2610.18642 MultiAlloc part (additive gradient price) | 2509.12019 AMQ part (predictor fitted to measured JSD = our correction loop; weights) | 2610.25431 MOSAIC part (learned predictor, eviction) | 2609.25916 CASA part (local search on end-to-end loss; weights) | 2607.17568 CoCurve part (held-out KL re-check; pruning) | 2606.09899 part (multi-step HVP along the path beats one linearization) | 2611.23388 QDA part (closed loop on KL; no KV/state) | 2612.21564 LoopDelta part (coupled precision; Ouro) | 2611.38968, 2506.08018, 2611.35589, 2604.13440, 2609.24298, 2612.22714, 2605.08317, 2611.10096, 2611.37751, OpenReview:34VlQmtqkM, 2611.07552, 2612.28739, 2602.04852, 2612.12939, 2610.15709: different (one-shot price, other unit or no KV/state).

Need: real. Serving hybrids (Qwen3.5 GDN) at a fixed per-request cap. Today they price once (GGA, PM-KVQ) or use uniform widths (2611.38968, KIVI).

Strongest baseline: GGA+PW DP with KV at 2 bit (arm G), plus PM-KVQ. Add a ScaleBITS-style arm (|g·Δ| at the plan, accept/reject) so the signed+squared term is tested on its own. Novelty is limited to the KV/state cap and the recurrent codec, not to re-linearizing.

Settings:
- Sampling, same seeds in all arms: RER-Q (zenodo:23137174) finds a fixed seed gives ~12x the per-token KL of fresh draws, so seed choice can move KL rankings. Inherited, OPEN.
- Error feedback left out: 2611.38968 shows it moves 6-bit state accuracy .105 → .560 (GSM8K, 4B). Rule inherited.
- Exact window: PM-KVQ keeps the first token exact as well. Inherited.
- Price loss: GGA uses CE on the full-precision trajectory, not KL. Ours departs.
- Others (W4 AWQ, cap ledger, KIVI g128 + Hadamard, PW queue 8, item selection, natural-end metric): no published work sets them otherwise.

Listing only (not opened): EvoPress 2410.14649, KVTuner 2502.04420, IMPQ, QBitOpt 2307.04535, IterQuant (DATE 2026), NVIDIA AutoQuant KV.
```

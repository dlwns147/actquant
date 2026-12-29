# Codex: GO
```text
VERDICT: GO — Whether repricing both memories at the actual compressed trajectory improves naturally completed correct answers at equal peak memory over joint grid search and frozen allocation remains unmeasured. Size unknown.

METHOD
1. Run the current joint plan with real recurrent writeback.
2. Score each downgrade by signed teacher-KL gradient along the codec-error difference plus sampled-label directional Fisher curvature.
3. Resume memory-driven allocation, periodically recomputing prices.
4. Measure selected plans on fresh whole texts, update the predictor and stop when measured KL plateaus.

CLOSEST FULL TEXTS

[Joint quantization](https://arxiv.org/pdf/2611.38968), November 2026, §4: “We answer it by measuring L on a grid of (bkv,bs) pairs”. Same budget decision, uniform widths. §6 reports Qwen3.5-4B GSM8K joint KV4/S6 improving from .100 to .555 with feedback. Feedback costs another 16 bits/state value (§4).

[GGA+PW](https://arxiv.org/pdf/2610.39931), October 2026, Appendix B.3: “the historical states of non-pivot heads are stored in FP32”. Even PW-aware @6 calibration retains high-precision history. Equation 8 uses squared coordinate gradients. Table 1 shows @4+PW 69.83 versus STEP+PW 63.67. No joint repricing.

[PM-KVQ](https://arxiv.org/pdf/2505.18610), July 2026 revision, §3.2 Eq.5 uses absolute gradient-weighted residuals. §3.4: “solve the Integer Programming problem to set the proper Fbit for each transformer block”. Width reduction follows predetermined targets.

[MixQuant](https://arxiv.org/pdf/2607.23047), December 2026 revision, §4.1: “The resulting table depends on (ℓ, b) alone and serves every budget.” Quantized upstream contexts are sampled and averaged away before greedy allocation.

[AMQ](https://arxiv.org/pdf/2509.12019), September 2025, §3.5: “The quality predictor is retrained on this updated archive”. Same measurement-feedback loop for weights, fixed iterations. Appendix G Table 12 gives 65.59 versus greedy 62.57 at three bits.

FILES — full texts above, remaining classifications from listings only. No attempted full text failed.

2611.38968 | part | joint uniform grid
2610.39931 | part | reference-trajectory state costs
2505.18610 | part | progressive KV reduction
2505.18610v2 | part | predetermined final widths
2607.23047 | part | averages quantized contexts
2509.12019 | part | iterative predictor correction
2609.02029 | part | earlier KV choices retained during calibration
OpenReview:Ha1JYBbjAn | part | serial KV interactions
2610.25431 | part | predictor-guided eviction search
2611.23388 | part | whole-model feedback for recipe search
2602.22268 | different | adapter training
2612.21564 | part | coupled residual allocation and held-out KL
2609.24298 | part | calibrated bit-rank objective
2609.07966 | part | admission-time plan prediction
2609.37988 | different | trained contextual selector
2611.07217 | part | gradient-based tile selection
2611.35589 | part | Fisher trace allocation
OpenReview:34VlQmtqkM | part | compositional accuracy prediction
2611.28318 | part | equal-byte evolutionary search
2609.33923 | part | fixed random-probe scores
2609.25916 | part | curvature allocation plus measured local search
2610.19605 | part | key-pair norm prices
2510.08525 | part | learned head compression
OpenReview:yjr2jX41qO | part | channel protection
Choi:WarpQuant | part | diagonal output Fisher
release:WarpQuant | part | Fisher-guided weight recovery
2509.08315 | part | measured eviction-profile search
2604.13440 | part | forward-KL sensitivity
2605.18475 | part | global weight allocation
2610.06479 | part | future-logit KL eviction
2608.23599 | part | graded rate-distortion allocation
2609.36654 | part | curvature-based weight quantization
2502.04420 | part | whole-model KV plan search
2608.28911 | part | precision cliff selection
2609.38169 | part | state error propagation
2610.36617 | part | state rank allocation
2609.30950 | part | Gramian-weighted state errors
2208.11580 | part | sequential compression with compensation
2605.08317 | part | joint eviction and precision
2612.12939 | part | finite-window Fisher correction
2611.37751 | part | termination-sensitive Fisher knapsack
2608.27513 | part | decay-based state allocation
2607.17568 | part | dense-reference joint Fisher curvature
2607.00908 | part | task-sensitive additive allocation
2609.01587 | part | restoration on compressed weights
2610.22130 | part | joint eviction perturbations
2611.10096 | part | coordinated KV precision
2612.22714 | part | query-weighted key distortion
2606.24033 | part | separable rotary-key pricing
1811.08886 | part | measured hardware feedback
2512.19206 | part | query-conditioned KV salience
2609.18916 | part | within-layer joint Fisher pruning
2410.14649 | part | budget-preserving measured search
2612.14202 | different | policy execution backend
2506.08018 | part | static gradient layer importance
2605.06675 | part | separable rate-distortion prices
2610.18642 | part | additive gradient-weighted KV costs
2611.40077 | different | changes forgetting dynamics
2402.02750 | different | underlying codec

NEED AND COMPARISON
Hybrid serving operators already face a real split decision. Joint quantization Table 1 shows KV4 alone retains .595 versus .600 baseline. State precision can dominate reasoning despite small language-model loss.

Compare against an equal-evaluation-budget AMQ/EvoPress-style direct joint search, frozen GGA+PW combined with MultiAlloc, and an exhaustively remeasured uniform grid. Isolate repricing and predictor correction separately. Measure locked natural-end accuracy and packed peak alongside KL.

SETTINGS
Weights — Joint §5 uses BF16. W4 interaction unknown.
Items — Joint §5 uses 200 fixed GSM8K problems, 4096 tokens. Completion-selection effect unknown.
Sampling — inherited, Joint §5 matches 1/.95/20. Engine unverified.
Cap — Joint §4 extrapolates 512-token loss to 4K/32K. Peak effect unknown.
Exact window — PM §2 additionally preserves first token. Effect unknown.
KV code — PM Table 4 equivalent versus direct shifting gives 38.33 versus 12.08 AIME pass@1.
State — inherited PW8, GGA Appendix B.3 uses FP32 history during @6 calibration. Inherited clip/lambda unverified.
Forgetting — 2611.40077 listing, doubled decay shortens reasoning 11.7–18.6%.
PM — 16→8→4→2 and learned scaling. Port penalty unknown.
G — published pivots and state-only budget. Joint effect unknown.
S — published state grid bottoms at four bits. Feedback effect above.
Metric — PM Appendix C.3 truncates at exhaustion. Natural-end scoring difference unknown.
```

# Claude: GO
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


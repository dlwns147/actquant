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
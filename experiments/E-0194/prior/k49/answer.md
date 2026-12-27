# Codex: GO
```text
VERDICT: GO — Whether accounting for signed accumulation changes which memory to compress next and improves accuracy at equal resident bytes remains unmeasured. Size unknown.

Decision sequence
1. Estimate each candidate downgrade’s effect on subsequent log-probabilities.
2. For recurrent writes use ½ max(Σe²,(Σe)²), preserving coherent drift and flooring cancellation. For KV use ½e².
3. Compare incremental damage per actual byte released across state heads and separate K/V heads.
4. When memory fills, perform the cheapest downgrade and repeat.

Closest full texts

Shin, Joint KV-Cache and Recurrent-State Quantization (2026-11)
https://arxiv.org/pdf/2611.38968
§2, p.3: “use uniform group quantization within each memory and leave the composition with intra-memory schemes to future work.”
Already establishes the shared budget and measures its frontier. Stops before head-level exchange.

Global Gradient-aware Allocation (2026-10)
https://arxiv.org/pdf/2610.39931
§4.2.2, Eq.8: “This cost assigns greater weight to quantization residuals at loss-sensitive coordinates and averages over the calibration snapshots.”
Already propagates future-loss gradients through forgetting and selective erasure. Squares coordinate contributions separately, omitting signed temporal interactions. Allocates offline within recurrent state.

Kotlar, Shrinking my transformer's KV cache (2026-10, technical blog)
https://huggingface.co/blog/kotlarmilos/kv-cache-kl-budget
“Allocating precision under a calibration budget”: “The allocator chooses the feasible transition with the lowest estimated increase per byte saved, updates the policy, and repeats.”
The greedy rule exists. Uses measured isolated KL, coupled K/V heads and a distortion budget.

STEPQuant (2026-09, revised November)
https://arxiv.org/pdf/2609.38169
Appendix B.1: “repeated injections can accumulate under a non-expansive transition.”
Models propagation explicitly. Allocation uses lifetime-weighted reconstruction distortion rather than signed output effects.

MultiAlloc (2026-10)
https://arxiv.org/pdf/2610.18642
§4.2, Eq.8: “the magnitude of the first-order contribution over calibration samples”
Uses gradient-weighted absolute KV errors and layer/token allocation. No recurrent exchange.

Need and decisive comparison

Hybrid inference operators already face this choice. Shin, p.9, Qwen3.5-4B GSM8K reports 60.0% BF16, 59.5% KV4 and 34.5% state8 despite only +0.004 NLL for state8. This also cautions against assuming log-probability distortion predicts reasoning accuracy.

Compare against an optimized split between GGA+PW-S8 and independently calibrated KV precision, plus Shin’s error-feedback frontier. GGA Table 1 reports 69.83 versus STEP+PW’s 63.67 at nominal four bits on 4B. Count queues, scales and residuals. First measure held-out downgrade-ranking regret and generated accuracy against the identical allocator without temporal cross terms. The maximum rule itself needs validation.

File IDs (listing-only unless opened above)
arXiv:2611.38968 | part | shared budget, uniform widths
arXiv:2610.39931 | part | future adjoint, diagonal cost
arXiv:2609.38169 | part | propagation, lifetime weighting
arXiv:2610.18642 | part | gradient-based KV allocation
OpenReview:Ha1JYBbjAn | part | isolated head sensitivity and K/V interactions, PDF browser challenge
arXiv:2608.27513 | part | decay-based state precision
arXiv:2609.30950 | part | readout Gramian distortion
arXiv:2612.29580 | part | slow-head precision protection
arXiv:2611.12127 | part | recurrent rounding drift
arXiv:2610.15139 | part | repeated scale-state feedback
NeurIPS2026-LCFM-173810 | part | same feedback mechanism
arXiv:2610.15709 | part | directional write errors
arXiv:2609.39185 | part | temporal error cancellation
arXiv:2609.04490 | part | repeated writeback damage
arXiv:2609.38166 | different | buffers writes
arXiv:2610.29545 | different | periodic state encoding
arXiv:2612.12939 | part | horizon-corrected Fisher pruning
arXiv:2611.07552 | part | heterogeneous state ranks
arXiv:2612.28739 | part | head-specific energy thresholds
arXiv:2610.36617 | part | spectral state allocation
arXiv:2608.30386 | part | decay-based checkpoint compression
arXiv:2607.17568 | part | Fisher cross terms across pruning units
arXiv:2611.35589 | part | diagonal Fisher allocation
arXiv:2609.25916 | part | curvature and interacting modules
arXiv:2609.33923 | part | budgeted sensitivity estimates
arXiv:2605.18475 | part | global weight-bit allocation
Choi:WarpQuant | part | output-Fisher recovery per byte
release:WarpQuant | part | same weight allocation
arXiv:2609.24298 | part | KL-based KV bit/rank allocation
arXiv:2610.06479 | part | future-logit KL eviction
arXiv:2605.06675 | part | separable KV rate-distortion
arXiv:2605.08317 | part | eviction and precision allocation
arXiv:2608.23599 | part | KV distortion equalization
arXiv:2506.08018 | part | gradient-based KV importance
arXiv:2502.04420 | part | layerwise K/V search
arXiv:2505.18610 | part | progressive KV precision
arXiv:2505.18610v2 | part | progressive KV precision
arXiv:2512.19206 | part | query-aware KV precision
arXiv:2606.24033 | part | key-only distortion allocation
arXiv:2612.22714 | part | query-calibrated key precision
arXiv:2609.02029 | part | budgeted head residency
arXiv:2610.25431 | part | decoder-layer cache allocation
arXiv:2612.18060 | part | runtime KV downgrade
arXiv:2612.14202 | different | executes mixed KV policies
arXiv:2603.08727 | part | constrained KV management
arXiv:2611.29497 | part | constant-budget KV utility
arXiv:2612.07603 | different | compresses inactive state slots
arXiv:2610.14754v2 | different | state guides KV eviction
OpenReview:b47jrUdTcU | different | hybrid KV compression
```

# Claude: GO
```
VERDICT: GO
Nobody has published a check of whether a "coherent" (signed-sum) term in per-head state damage, or one per-byte ranking shared by state heads and KV units, beats the best current recipe at a fixed memory cap. The recipe is GGA state allocation plus uniform KV4, where 4-bit KV costs ≤0.03 nats (2611.38968 §6.1). Size unknown, so the first measurement is how much the head ranking changes versus GGA, then accuracy at a matched packed peak.

Closest works:
- GGA (arxiv.org/abs/2610.39931, 2026-10), Eq. 8: C = (1/2N) Σ_t ‖G ⊙ ΔS‖²_F. A sum of squared, gradient-weighted single-perturbation residuals: the "independent" half of the proposal. Solved by global DP (dynamic programming) over a bit sum, not greedy. App. B.5 leaves full-attention KV out of the budget. Differs at: no signed-sum term, no KV.
- Joint KV/state quantization (arxiv.org/abs/2611.38968, 2026-11). §4.5 Eq. 14 states the shared-budget problem, but it is answered "by measuring ℒ on a grid… rather than by solving (14)". Widths are uniform; "We leave a mixed-precision scheme to future work" (§7.2). An additivity index says the two memories "can be allocated almost independently". Differs at: per-unit allocation.
- Quantizing recurrent LMs (arxiv.org/abs/2611.01864, 2026-11), §4.3 Prop. 3: "rounding errors from different steps can reinforce one another under RTN". Fig. 3d cross terms are "predominantly positive". Not used for allocation, which ranks heads by decay; no gradient; no sizes given. Differs at: the decision step.
- Low-bit recurrent states (arxiv.org/abs/2609.30950, 2026-09), §2: assumes noise "uncorrelated across rows and write-backs". In simulation it "overestimates the gain over uniform four-bit allocation by 1.7–2.6 times". This is the only measured cost of ignoring correlation, and it is synthetic. Differs at: Gramian MSE, not log-probability.
- STEPQuant (2609.38169) and DAMP (2608.27513, Eq. 15): decay-weighted sums of squared errors, state only. STEPQuant App. A.2: cross-row terms are ≤3.1% at H=1024 (cross-row, not cross-time).

Ids from the files:
2611.01864 part (shows the coherence, does not allocate)
2611.38968 part (shared budget posed, not solved per unit)
2610.15139 part (says coherent accumulation, per layer, not separated)
2612.29580 part (slow heads to fp32, no score)
2610.15709 different (fixes the rounding rule, not the allocation)
2611.35589 part (Fisher knapsack, weights only)
2609.25916 part (cross terms in the Hessian, weights only)
OpenReview:Ha1JYBbjAn part (per-head K/V only)
2603.08727 part (cap-triggered demotion, token level, KV only)
2611.29497 part (utility comparison under a cap, KV only)
2608.23599 part (one-way page demotion, KV only)
2612.18060 different (systems reclaim)
1901.06588 different (accumulator swamping)
2612.28739 / 2611.07552 different (rank, not precision)
NeurIPS2026:173810 part (learned per-layer allocation ≈ discarding the state)

Is the need real? Yes. GGA, STEPQuant and DAMP all allocate state bits on hybrid reasoning models (Qwen3.5/3.6, Kimi). Today people allocate the state alone at a fixed bits-per-element, and keep KV uniform or allocate it separately (RateQuant, 2605.06675: per-head gradient weights, seen only in search snippets). Risk: 2611.38968's near-additivity and cheap KV4 suggest the joint part may rarely move bytes. The coherent term is the more likely source of any gain.

Baseline a plan must beat: GGA (+PW) state allocation via DP, plus uniform KV4 (or RateQuant per-head KV), at an equal measured packed peak.

PDFs would not open as text; read via HTML instead. GGA's last ~21K chars and 2611.01864's appendix were not read. RateQuant and the KVmix/Argus/Elastic Precision results were seen only in search listings.
```


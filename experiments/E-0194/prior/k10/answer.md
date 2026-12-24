# Codex: GO
```
VERDICT: GO — Whether optimizing forgetting improves reasoning completion over gradient-only allocation at equal state bytes and capped estimated damage remains unmeasured (size unknown).

Decision sequence
1. During calibration, estimate each head’s effective forgetting at each candidate precision and its contribution to ending reasoning.
2. Estimate candidate damage from squared loss gradients and quantization residuals.
3. Before inference, maximize aggregate stopping benefit subject to memory and damage constraints, without task-accuracy feedback.

Closest full texts

Cannot Forget, Cannot Stop (2026-12)
https://arxiv.org/pdf/2612.29580
Table 1, Qwen3.5-9B: “Slowest 10% 77 +2.6 −3.0 88 [77, 99]”. Protecting 77 heads in FP32 removes 88% of BF16 excess budget hits. Appendix D, Table 11 measures a −1.87-nat closing-token log-probability change. Establishes the mechanism and a practical allocation heuristic, without candidate-specific constrained optimization.

Low-Bit GDN (2026-10)
https://arxiv.org/pdf/2610.39931
§4.2.2: “This cost assigns greater weight to quantization residuals at loss-sensitive coordinates and averages over the calibration snapshots.” Equations 8–10 and Appendix B.2 already supply gradient scoring and global allocation. Damage is minimized directly.

DAMP (2026-08)
https://arxiv.org/pdf/2608.27513
§5.1: “We use the same count across layers and heads to maintain a uniform memory layout and simplify fused recurrent updates.” Uses decay to estimate accumulated error within heads, without predicting termination.

Forget Faster, Think Shorter (2026-11)
https://arxiv.org/pdf/2611.40077
§4.3: “The edit shortened thinking for all three models, by 11.7%, 17.2% and 18.6%”. Directly changes decay globally. This does not establish equivalent effects from changing bit widths.

RTAQ (2026-11)
https://arxiv.org/pdf/2611.37751
§3, Fig. 2b: “dropping the protection lengthens generations from 37.5K to 43.1K tokens.” Protects termination experts before Fisher allocation. Closest conceptual precedent, using expert activation and fixed protection.

On-file IDs (arXiv unless specified; † listing only)
2612.29580 | part | stopping intervention and head selection
2610.39931 | part | gradient cost and global allocation
2608.27513 | part | decay-weighted channel protection
2611.40077 | part | direct forgetting intervention
2611.37751 | part | termination protection plus Fisher allocation
2611.12127† | part | rounding and reasoning duration
2609.38169† | part | lifetime-weighted state allocation
2609.30950† | part | propagated readout damage
2612.12939† | part | memory-length-adjusted Fisher pruning
2610.15139† | part | recurrent quantization feedback
NeurIPS2026:173810† | part | same feedback study
NeurIPS2026-LCFM-173810† | part | same feedback study
2611.01864† | part | correlated rounding damage
2610.15709† | part | preserving state updates
2609.39185† | part | rounding intervention
2611.38968† | part | state error feedback
2608.30386† | part | decay-guided checkpoint compression
2611.07552† | part | per-head rank allocation
2612.28739† | part | per-head rank selection
2610.36617† | part | spectral rank allocation
2612.07603† | different | active versus resting precision
2609.38166† | different | writeback frequency
2610.29545† | different | state encoding
2609.04098† | different | weight and activation precision
2612.11997† | part | compression-induced nontermination
2610.19934† | part | recovering stopping after pruning
2612.12635† | different | forced termination
2612.12491† | different | answer probing
2606.25519† | part | quantization-induced length inflation
2606.00206† | part | excessive reasoning duration
2609.03633† | different | injected closing token
sglang#51531† | part | deployment truncation evidence
github:Jeevash23/inside-deltanet-hybrids† | part | imposed memory half-life
2611.35589† | part | Fisher rate allocation
2506.08018† | part | gradient-based KV allocation
2605.18475† | part | global reconstruction allocation
2605.08317† | part | rate-distortion KV allocation
2605.06675† | part | rate-distortion KV precision
2610.19605† | part | saliency-based key precision
OpenReview:Ha1JYBbjAn† | part | per-head KV precision interactions
2504.07389† | part | circuit-specific precision protection
2510.08525† | different | reward-guided head selection
2610.25431† | different | task-scored cache search
2510.01290† | part | reasoning-aware KV compression

No selected full text failed to open.

Need and decisive comparison

Hybrid-model serving operators already face excess truncation and can use stochastic rounding or selective FP32. At low bits, compare against GGA+PW-S8 (Table 1, 4B @4: 69.83 versus STEP+PW’s 63.67), plus slow-head protection and DAMP.

First measure whether candidate-specific forgetting predicts held-out natural completion beyond gradient risk. Match packed bytes, codec and damage ceiling. Report budget hits, premature endings and answer accuracy separately. If the resulting allocation cannot outperform those controls, the additional objective has no demonstrated practical value.
```

# Claude: GO
```
VERDICT: GO
Open loss (size unknown, so it is the first measurement): no published work sets per-head state widths
to gain a forgetting benefit. The best allocator, GGA+PW (2610.39931), treats every rounding residual as
damage, but it still leaves capped or repeating responses, and its §6 says the cause "require[s] further
study". Separately, a single global 2x decay edit cut thinking length 12–39% with no accuracy loss
(2611.40077). Nobody has measured how much of that gain a per-head width choice can capture.

Closest works:
- arxiv.org/abs/2611.40077 (2026-11), "Forget Faster, Think Shorter", HTML opened. §3: "For every
  recurrent head in every recurrent layer we set Ah ← Ah + ln κ." Limitations ask for "edits restricted
  to some layers". Shared: forgetting helps reasoning finish. Differs at step 1: it uses one global
  weight edit with FP32 state, "no rounding", and no width or budget.
- arxiv.org/abs/2612.29580 (2026-12), "Cannot Forget, Cannot Stop", HTML opened. App. A: fp32 heads are
  "chosen by the share of fp32 decode updates bf16 would discard". Table 1: the slowest 10% of heads
  remove 88% of excess budget hits. Shared: per-head width restores forgetting. Differs: 16/32-bit
  only, one fixed 10% share, no gradient term, no budget search. Its direction matters for the plan:
  coarser rounding *removes* forgetting in slow heads, so the "benefit" sign per width is not given.
- arxiv.org/abs/2610.39931 (2026-10), GGA, HTML opened. §4.2.3: "Both stages are solved by global
  dynamic programming". Eq. 8 weights residuals by a squared writeback gradient. Shared: per-head
  widths, gradient cost, budget, no task accuracy. Differs at the objective: it has no benefit term.
  Quantization is only harmful, and the shorter outputs are not attributed to forgetting.
- arxiv.org/abs/2608.27513 DAMP (2026-08), abstract only. Decay-based error retention plus quantization
  error under a storage budget. Differs: retention counts as damage, and it allocates FP16 or INT8
  key channels, not head widths.

Ids:
2611.40077 part (benefit of forgetting; step 1 width)
2612.29580 part (per-head width vs forgetting; step 2 objective)
2610.39931 part (damage term and DP = our cap; no benefit term)
2608.27513 part (decay in the criterion, as damage)
2609.30950 part (decay-driven FP16 rows; listing only)
QBitDelta researchsquare rs-12098009 part (retention-aware head bits; listing only, body would not open)
2610.29545 PACE different (retained-error head widths; listing only)
2609.38169 STEPQuant different (lifetime as damage)
2611.12127 different (bf16 vs FP32, no allocation)
2609.04098 different (weights, delta-rule forgetting explains robustness)
2610.15139 / NeurIPS173810 different (scale feedback, per layer)
2611.38968 different (uniform widths)
github inside-deltanet-hybrids different (imposed half-life, no quantization)
2611.35589, 2208.11580 different (weight knapsack)

Is the need real: yes. Low-bit state lengthens reasoning traces (2606.02011, 2611.12127, GGA §1).
Today, practitioners use GGA+PW, DAMP/PACE-style retention allocation, or fp32 for the slowest heads.
All of them minimise damage, and none exploits forgetting.

Baseline to compare with: GGA+PW-S8 at an equal budget (4B 69.83%, 9B 78.63% seven-task macro).
Also run two controls: the global κ=2 edit on top of the same codec (2611.40077) and slowest-10% fp32
(2612.29580). First check, per head and per width, whether rounding speeds or stalls effective decay.
```

Sources: [2611.40077](https://arxiv.org/html/2611.40077), [2612.29580](https://arxiv.org/html/2612.29580), [2610.39931](https://arxiv.org/html/2610.39931), [2608.27513](https://arxiv.org/abs/2608.27513), [QBitDelta](https://www.researchsquare.com/article/rs-12098009/v1), [2609.30950](https://arxiv.org/pdf/2609.30950), [2610.29545](https://arxiv.org/pdf/2610.29545), [2609.38169](https://arxiv.org/pdf/2609.38169), [2609.04098](https://arxiv.org/html/2609.04098), [2611.12127](https://arxiv.org/pdf/2611.12127), [2611.38968](https://arxiv.org/pdf/2611.38968), [carrykernel](https://github.com/tomalmog/carrykernel)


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
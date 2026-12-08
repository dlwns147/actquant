# Round 12 — Claude (before reading R12_codex.md): pricing attention W vs MLP W without benchmarks
## Observation
At 4.548, json_kv exact recall is carried by attention-W bits: s0le -6.06, with the knapsack's attention W -1.74 (q/k -3.25, v/o -4.30); MLP W -8.74; K / V cache no effect. TREC ICL at 5.155 / 5.762 is carried by MLP W. J ranks the attention-W hybrid worse than s0le. So J's implicit exchange rate between attention-W bits and MLP-W bits is wrong, in opposite directions at different budgets.
## Research gap
- The transformer-circuits algebra (Elhage et al. 2021; QK / OV circuits; induction heads, Olsson et al. 2209.11895) gives exact linear maps for how a head copies a token: OV = W_U W_O W_V and QK = W_Q^T W_K.
- Mixed-precision allocation papers price modules by output divergence on text (J-like; EvoPress 2410.14649, AMQ 2509.12019) or by Hessian / Fisher traces (HAWQ).
- None price a module by the distortion of the CIRCUIT MAP it implements, projected onto the vocabulary contrasts that a copy or a label decision reads. Recent quantization-interpretability work (e.g. 2404.xxxx-style attention-sink analyses) studies outliers, not allocation. Novelty unverified beyond this.
## Hypothesis (derivation)
For layer l, let x ~ D be the block input on generic calibration text, with second moment Sigma_l = E[x x^T], measured ONCE on FP16 and benchmark-free.
- Value/copy path of head h: the error in what it writes to the residual stream is dO_h = (W_O + dW_O)(W_V + dW_V) - W_O W_V.
- Read through the unembedding with centering P: Delta^OV_lh = P U dO_h.
- MLP: Delta^MLP_l = P U dW_down Diag(a) (first order in the down projection, a = the gated activation second moments); gate / up enter through the activation error, measured the same way.
- Direct-path error energy (DPE): E(c) = sum_l [ sum_h tr(Delta^OV_lh Sigma_l Delta^OV_lh^T) + tr(Delta^MLP_l Sigma^a_l Delta^MLP_l^T) ].
- Per weight tuple, dW is the ACTUAL AWQ-table quantization error (exact per (b_q, b_k, b_v) scale tuple and MLP tuple). So E is a sum of per-layer table entries: zero forward per config, microseconds per evaluation.
- Why J mis-prices it. J = Var_p[dz]/8 summed over prose tokens (R10 section 0), which discounts errors at confident tokens by about their tail mass. Copy and label tokens are confident. DPE weighs every vocabulary contrast equally through P U, so it does not apply that discount.
- QK side: the score-noise term of EVR (variance q^T dW_K Sigma dW_K^T q + k^T dW_Q Sigma dW_Q^T k, same Sigma) covers the ~60 % score-channel share. The DPE + QK pair covers both attention channels and MLP.
- Exchange rate: the metric's implied price ratio between attention-W and MLP-W bits at equal memory is dE/d(bits) per part, a property of the weights and Sigma, not of benchmarks.
## Falsification (committed now)
- Signs: E(attention-W hybrid) < E(s0le) at 4.548 (trivially true if it has more attention bits, so it is not decisive alone). The decisive test is the EQUAL-MEMORY exchange: the panel pairs at 5.155 / 5.762 where configs trade attention for MLP bits.
- Concordance: DPE + QK (sum of the two energies, no weight, both in logit^2 units) all-pair concordance >= 0.55 at 5.155 and >= 0.55 at 5.762 (J 0.31 / 0.45), and not below J by more than 0.05 at 4.548 / 5.357.
- Direction: the implied attention/MLP price ratio must favour attention W more than J does at 4.548, and MLP W more than J does at 5.155 / 5.762. If the ratio does not move in OPPOSITE directions across budgets, the theory cannot explain the sign change and fails even if concordance passes.
## Minimal PoC
- One GPU pass on FP16 (gov_report TRAIN, 16 docs x 4K) for Sigma_l and the MLP activation moments.
- dW per tuple from the AWQ table (CPU / GPU, no model forward).
- Scoring the 40 panel configs and the 10,520 archive configs is CPU only. About 1 GPU-h in total.
## Red team
- Direct path only: it ignores composition through later layers, which induction circuits need (a previous-token head composes with the induction head). Errors that matter via composition are invisible.
- The P U projection treats all vocabulary contrasts equally: the opposite extreme to J. Benchmarks read a few contrasts; S (pending) takes the worst one. Neither may be right.
- Summing OV / MLP / QK energies without a weight assumes they share one scale of harm. The swap data say the q/k share is 60 % and v/o 40 % for copy; whether logit^2 energy reproduces that split is itself a test.

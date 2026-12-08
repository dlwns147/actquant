# Round 14 — Claude (sealed; written after reading LEDGER.md, before reading R14_codex.md)
## Proposal: self-noise nonlinearity index NL(c) — is the config in the linear-response regime of its own quantization noise?
Nearest ledger rows:
- A "tangent / Jacobian preservation of Norm+MLP" (12-01): compares a derivative to FP16's, i.e. fidelity.
- A "H15 dispersion of propagated error" (Nov 17): spread of the propagated error.
- B "R1 joint SwiGLU rounding / covariance pricing" (12-01).
None of these measures how a config's output responds to a SECOND, independent copy of its own quantization noise.

Where NL and those rows predict differently: two configs with equal J (equal first-order damage) but different curvature. Tangent and dispersion scores tie them; NL separates them.

### Observation (from the ledger, no new knapsack experiment)
- J, TR, S and H3 all rank the knapsack below s0le at the target budgets (ledger rows 99-104, 199). Yet the knapsack wins downstream.
- The knapsack prices modules by single-layer damage measured ALONE (a linear-regime assumption).
- J measures the realized joint damage on prose.
- Downstream tasks are an input-distribution shift from prose (copy, labels, code).
- In a learning-theory reading (sharpness / flatness bounds, e.g. PAC-Bayes; Foret et al. 2010.01412 SAM; Andriushchenko et al. 2302.07011), equal in-distribution loss with lower curvature transfers better under shift.

### Research gap
Mixed-precision allocation scores fidelity at the quantized point: J, Hessian traces of the FP model (HAWQ), our 70 reweightings. None asks whether the quantized point sits where the response to perturbation is still linear. If it does not, a small change of the input distribution (a benchmark) moves the output by more than calibration predicts. Quantization-robustness work (e.g. 2002.07520 robust quantization; 2410.xxxx flatness of LLM quantization, unverified) studies training-time flatness, not allocation selection.

### Hypothesis (math)
- Let theta be the FP16 weights and delta_c the config's quantization error (weights; KV through its fake-quant noise).
- Draw delta' as an INDEPENDENT copy with the same per-module second moments (Gaussian, per-linear variance = |W_q - W|^2 / numel, the config's own measured error, so there is no free scale).
- To second order, with z the centred logits on calibration text:
  - z(theta + delta_c) - z(theta) = g delta_c + 1/2 delta_c H delta_c;
  - z(theta + delta_c + delta') - z(theta + delta_c) = g delta' + delta_c H delta' + 1/2 delta' H delta'.
- Define NL(c) = E|z(theta_c + delta') - z(theta_c)|^2 / E|z(theta_c) - z(theta)|^2 (both are TR-form logit energies on J's tail).
  - In the linear regime (H negligible), with independent equal-variance noise, NL -> 1.
  - NL > 1 means the cross term delta_c H delta' is large: the config sits on a curved part of the landscape, where a shift of inputs changes its error superlinearly.
- Prediction: within budget, lower NL means better downstream at equal J. Lower NL is also a property the knapsack's linear pricing implicitly favours, which would explain its win without copying it.
- NL is scale-free: it needs no constants and no benchmark data, and it is one procedure for any model and length.
- KV: inject an independent fake-quant-noise copy through the same cache path (a second rounding with a random dither of the same group-wise step).

### Falsification (committed now)
1. On the 40-config panel, NL all-pair concordance (lower = better) >= 0.60 at BOTH 5.155 and 5.762 (J 0.31 / 0.45) and >= 0.75 at 5.357.
2. The selector test (the one TR failed): the lowest-NL config at 5.155 and 5.762 must not lose to the knapsack by more than 0.5 macro.
3. Mechanism: NL must add to TR. Among pairs with |ln TR gap| < 0.05, NL concordance > 0.6.
Any of 1-3 failing closes NL.

### Minimal PoC
- 2 extra forwards per config (one noisy copy, two seeds) on J's 16 x 512 tail, on top of the intact state already stored by spec_probe.
- Weight noise needs dW per linear from the AWQ build. KV dither through fake_quant.
- About 1 L40S-h for FP16 + 40 panel configs.
- The panel judge is debugging-level only; adoption needs the fresh trial.

### Red team
- Gaussian iid noise per module is not the real rounding error: rounding is deterministic and structured (outliers, AWQ scales). The second-copy statistics may not match.
- NL may simply track total error magnitude (configs with larger delta_c have larger curvature effects). Then it duplicates TR / J. Test 3 is there for that.
- The flatness-generalization link is contested for LLMs (Andriushchenko 2302.07011 shows sharpness often fails to predict generalization). So the theory is a hypothesis, not a guarantee.

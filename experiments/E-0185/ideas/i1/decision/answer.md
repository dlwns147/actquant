I've read the files and the opened papers; the answer is below.

# E-0185 · decision angle: pricing state widths under the codec that is actually served

## 1. Evidence

**Our records**
- The incumbent is the HX1017 widths with quad subtractive dither. It scores MATH 77.8 % vs 66.2 % and Zebra 85.9 % vs 78.2 % (tried.md:35, E-0173). HX1017 was picked by the empty-history exit-rate selector, whose prices come from the nearest-rounding codec (tried.md:34; `E-0169/results/probes/p5.md:31`). The widths were priced under one codec and are served under another. The user named exactly this as the missing step: "a width cost derived under subtractive dither" (user_words.md:144).
- Quad's gain comes almost entirely through fewer caps. Among finished MATH items the arms are level: DB7 97.4 % and quad 96.0 % (`E-0170/results/probes/fin.md:11`).
- State error explains 0.95 [0.78, 1.14] of the cap gap on MATH and 0.91 on Zebra (tried.md:7; `E-0176/results/probes/p1.md:16,22`).
- One width exchange perturbs every long generation (W = 1.000, tried.md:46). Batched exit probabilities differ by about 1e-5 (tried.md:32).
- irl1: for a fixed network, any read-based cost reduces to a weighted readout MSE (observability-Gramian family) (tried.md:24).
- lup1: the cross-write products of the nearest residual are already inside C_w, and 0.681 vs Eq. 8's 0.638 is unresolved (tried.md:17).

**Published**
- **GGA Eq. 8** ([2610.39931](https://arxiv.org/html/2610.39931)): C = (1/2N) Σ_t ‖G^wb_t ⊙ ΔS^(b)_t‖²_F. Here ΔS^(b) is the nearest-rounding residual of the candidate width on the unquantized trajectory. The adjoint carries future reads through J = q gᵀ + G^wb. The paper says the long or repetitive outputs are "not yet characterized".
- **STEPQuant** ([2609.38169](https://arxiv.org/html/2609.38169)): readout error is ŷ_t − y_t = E_{t−1}ᵀ A_tᵀ q_t (Prop. 1). Allocation minimises Σ_u L_u d_u(b), where d_u is reconstruction distortion (size) and L_u is lifetime from retention. The query does not enter the price.
- **SQuat** ([2503.24358](https://arxiv.org/html/2503.24358v2)): this is for KV, not state. It keeps the key residual orthogonal to a prompt-query subspace, at uniform 2-bit with no allocation. Its Theorem 1 bounds output error by |q(k − deq k)ᵀ|.
- **Subtractive dither:** it makes the total error statistically independent of the input. Non-subtractive dither only fixes moments ([Lipshitz 1992](https://hajim.rochester.edu/ece/sites/zduan/teaching/ece472/reading/Lipshitz_1992.pdf); Gray & Stockham 1993, IEEE TIT 39(3), record only, full text not opened).

## 2. Gap

Every published per-head state price puts a size statistic of the nearest-rounding residual into the cost: GGA's ΔS^(b) and STEP's d_u(b). Under subtractive dither the stored error no longer depends on the signal. Its per-element variance is set by the step Δ_u(b) and the dither law alone, and its cross-step correlation is set by the dither schedule, not by the state's movement.

The nearest residual is small wherever values sit near a level, for example the near-zero mass of heavy-tailed heads at 2 bits. Dither error stays at full variance there. So the cost ordering of two heads can flip when the codec changes from nearest to quad. No paper prices widths under subtractive dither, and the incumbent never did either.

The E-0185 question (does the read-visible component of the residual carry the damage, rather than its size?) is the same issue within one head.

**Gain ceiling:** about 3 pp MATH. FP32 state at K3 scores 80.97 % (`E-0176 p1.md:16`) against 77.8 % for the incumbent. The two item sets are not matched, so this is an estimate, not a measured paired bound. The cheapest verdict scorer has a paired 95 % half-width of about ±2.2 pp on MATH (fin.md:26). The ceiling is only about 1.4× the noise, so this matters for the model, but any accuracy win will be marginal. The Zebra ceiling is unknown from my files.

## 3. Hypothesis

**Mine (H-RV).** Under quad, the first-order damage that state error does to a head's readout is

  D_u(b) = σ²_d · Δ_u(b)² · Σ_k c_k · tr(R_u^(k)),

where:
- R_u^(k) = E_t[ Φ_{t+k,t}ᵀ q_{t+k} q_{t+k}ᵀ Φ_{t+k,t} ] is the read Gramian of future queries transported by A = (I − β k kᵀ)D (STEP Prop. 1);
- c_k is the lag autocorrelation of the quad dither sequence;
- σ²_d is its per-step variance.

D_u has no dependence on the signal and no cross terms with the state trajectory. GGA's functional form therefore becomes exact at first order under subtractive dither, but with the dither variance in place of the nearest residual. Damage to exit and answer format follows D_u, not ‖ΔS‖.

The weighting is gradient-free (read Gramian times output gain ‖W_o-column‖), which stays clear of the rejected "gradient as ours" (tried.md:10). If scales are per key row, the within-head version replaces Δ² tr R with Σ_r Δ_r² R_rr. In that version, the read-visible and size orderings differ by how anisotropic the queries are.

**Rival (chaos).** Once a long trajectory diverges, any perturbation of a given size does similar damage, whichever direction it points (E-0146, W = 1.000; memory note p74: "replay = chaos not bug").

**The 2×2 anomaly** (all-layer restore < restore of layers 11, 12, 14):
- H-RV is monotone at first order: restoring more layers can only remove read-visible error. It therefore predicts the anomaly is trajectory noise, so the order of the two restores should flip across seeds and items.
- A second rival is that dither in the other layers does useful work by breaking repetition. It predicts the order holds across seeds, and that putting iid noise of equal D_u back into the restored layers recovers the 3-layer result.

**Cheapest separating test (one GPU slice, teacher-forced, same batch):**
1. On fp generations, at positions where the fp model emits the exit or format token, inject at one HX1017 2-bit head an error of fixed Frobenius size.
2. Use two directions: (a) inside the top read subspace of R_u; (b) in its orthogonal complement.
3. Measure the change in exit-token log-probability against a same-batch baseline (tried.md:32 requires this). Use 20 heads and 64 positions.

**Kills H-RV:** damage from (b) is ≥ 0.5× damage from (a) at equal size, or the ranking of heads by D_u correlates with damage less well than the ranking by ‖ΔS_nearest‖ (paired bootstrap on the 20 heads).

The anomaly test is three seeds of the 2×2 plus an arm that restores all layers and re-injects iid noise.

## 4. Idea (conditional): pricing widths under the codec that is served

**Rule.** Keep the decision (one width per head from the menu at fixed bytes) and the exact per-head DP. Replace the price: use D_u(b) from §3 with Δ_u(b) taken from quad's own scale rule and c_k computed offline from the quad schedule. Compute R_u once, without gradients, by forward replay of the fp state transitions on the existing calibration traces (CPU or one GPU-hour).

**Where it decides differently.** It decides differently wherever ρ_u(b) = D_u(b) / (Eq.-8-form cost with ΔS_nearest) varies across heads. That happens for heavy-tailed heads, where ρ ≫ 1 and widening is under-priced by the nearest-based selector, and for heads with large dither lag correlation.

**No concrete case yet.** None of my files contain per-head residual or read-Gramian values, so I cannot show a head pair where the existing method picks x and this one picks y. Until the ρ_u table exists (CPU, existing snapshots, about 1 h), this is the same method by the prompt's rule. If no equal-byte pair of HX1017 heads has a ρ ratio above 2, retire it.

**Cost.** Run time: none, since only the widths change and the bytes are identical. Offline: one replay pass.

**Predicted scores.**
- Incumbent: 77.8 % MATH / 85.9 % Zebra (E-0173).
- This idea: unknown. Measure first the ρ_u spread and the number of width moves it induces relative to HX1017. The ceiling is about +3 pp MATH (§2).

**Retired by:**
- the §3 kill; or
- re-solved widths that tie HX1017+quad within ±2.2 pp on the E-0170 item set.

**Simplest control.** Re-solve with the same DP using size only (σ²Δ², no R_u). If that control gains as much, the gain comes from re-pricing for dither, not from read-visibility.

**Nearest published method by decision.** GGA Eq. 8 (per-head width from a weighted squared residual, [2610.39931](https://arxiv.org/html/2610.39931)). The difference: the residual statistic is the codec's signal-independent dither variance with its lag correlation, and the weight is a gradient-free transported query Gramian. STEPQuant ([2609.38169](https://arxiv.org/html/2609.38169)) prices size × retention lifetime with no queries.

**Relation to tried.md.**
- Not lup1 (G-0179): lup1 priced coherent cross-write products of nearest rounding. Under subtractive dither those cross terms vanish in expectation, which is the new assumption here.
- Not A2 (1220-0719): A2 switched the rounding mode per head; this keeps quad everywhere and changes only the widths.

Sources:
- [Low-Bit GDN Recurrent-State Quantization (GGA+PW), arXiv 2610.39931](https://arxiv.org/html/2610.39931)
- [STEPQuant, arXiv 2609.38169](https://arxiv.org/html/2609.38169)
- [SQuat, arXiv 2503.24358](https://arxiv.org/html/2503.24358v2)
- [Lipshitz et al. 1992, quantization and dither](https://hajim.rochester.edu/ece/sites/zduan/teaching/ece472/reading/Lipshitz_1992.pdf)

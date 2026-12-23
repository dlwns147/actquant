**HX1017’s likely advantage is selective forgetting that promotes stopping, combined with preservation of writes needed for solving.** The evidence supports both components separately. It does not yet establish a predictive rule.

### A. Why (17,28)?

My leading hypothesis is **recency sharpening at decision boundaries**. Old values dilute a recent signal that the answer is complete. Forgetting rotates the normalized readout toward that signal. The strongest rival is that old values themselves actively promote continued reasoning.

Memory lifetime alone cannot explain the sign. (17,28) goes from 148 to 20 writes, whereas (18,18) goes from 134 to 17 and has the opposite effect. (10,12) goes from 2,286 to 15 with a much smaller effect.

Cheapest discriminator:

- At high-hazard tokens and matched low-hazard tokens, decompose the exact readout into old \(O\) and recent \(R\), using propagated keys, query overlaps and values.
- Compute the downstream gradient of the close log-odds through projection and gate. Measure each component’s projection before normalization, then the change after normalization.
- Replace \(O\) with matched-norm, scrambled old content. If dilution survives scrambling and recent values strongly favor closing, sharpening wins. If the original old values uniquely oppose closing, active continuation wins.

Use (18,18) and (22,31) as negative and null controls.

### B. Gradient measurement

Yes, as a screening statistic. For each objective \(J\), contract the full future-state adjoint with the three actual write-error directions:

\[
D_h^J=\sum_t\langle\nabla_{S_t}J,\,
a_hM_{t-1}+b_h(A_t-M_{t-1})+c_hE_t\rangle.
\]

Respect the eight-write queue and inject **after** the current readout, as `lin194r.py` does. `grad154.py`’s diagonal backward cuts essential temporal paths. Its full backward uses FP KV. Verify against deployed replay. Two independent objectives require two gradient seeds.

Repeated 4.3% losses saturate. RMSNorm removes radial changes and introduces curvature. Check infinitesimal, half-dose and full-dose replay on all 22, including signed rankings and aggregate error. Use integrated gradients if necessary. Validate on unselected texts and free generation.

### C. Predictive rule

Freeze per-width coefficients on separate calibration texts. Sum signed effects per prompt and time interval. Convert adjusted conditional hazards to closing probability using survival products.

For correctness, weight each interval’s first-close probability by answer readiness at that time. Estimate readiness changes using forced-box answer likelihood on independent reference solutions. Include residual write-noise damage through measured replay KL or second-order loss. Own-token likelihood alone confounds useful behavioral changes with solving damage.

Step 4a’s 84-head repair recovered 6.2 points right. Step 1d shows DB7’s slower intermediate progress. Both justify this separate term.

Preregister unseen equal-byte reciprocal width swaps involving (17,28), matched null and opposite-sign heads, plus independent within-layer permutations preserving width histograms. Include plans holding (17,28) fixed. Freeze rankings before accuracy and compare against decay-only and single-head predictors.

### D. Closest work

[NEAT](https://arxiv.org/abs/2602.02010) identifies exit neurons. [The Halt Vector](https://arxiv.org/abs/2608.28859) causally steers stopping. [Cannot Forget, Cannot Stop](https://arxiv.org/abs/2612.29580) intervenes on recurrent head groups. [DAMP](https://arxiv.org/abs/2608.27513) addresses decay-aware precision. I found no verified equivalent of signed individual-head memory sensitivity predicting both outcomes.

### E. Unsupported claims

- 52% concerns the **log hazard ratio** on 32 selected texts. The raw increase share is approximately 43%.
- Step 6d’s frozen verdict is SPREAD. Doubt differs significantly from matched content. Amount alone remains unproved.
- Near-additivity is approximate. The source interventions show substantial interaction.
- Width swaps change multiple error components and bytes. The retrospective association establishes neither necessity nor sufficiency. HX1017’s root cause remains open pending prospective prediction.
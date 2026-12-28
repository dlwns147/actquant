Yes. Spend the 1.5 GPU-hours. E-0173 measured the benefit of 2-bit dither with write correction off. This paired run tests whether dither still earns its place in X. The 3-bit result supports keeping nearest at 3 bits, but tells us little about that interaction at 2 bits.

Run both variants on the same 400 texts at N4, .50, with the realized head-width schedule fixed. Refit the nearest-rounding gains on separate calibration data using the same fitting protocol and budget as X, then freeze them before scoring. Nearest has lower replay read error, and correction could offset its large write losses. But matching average losses can still miss head-specific drift. Inspect the high-growth tail as a diagnostic and keep it out of the accuracy decision.

Use **non-inferiority with a 3 percentage-point margin**, if that is the most accuracy you would trade for one rounding rule at every width. Freeze the margin and analysis before scoring. Let Δ be nearest minus X in accuracy and compute a paired 95% confidence interval by resampling texts.

- If the lower bound exceeds −3 points, switch to nearest at every width. If it also exceeds zero, nearest wins on accuracy.
- If the upper bound is below −3, retain dither with evidence that it earns its place at this setting.
- Otherwise, retain X provisionally. The run is inconclusive on the proposed tradeoff.

My forecast is **−2 points**, with a plausible range of **−7 to +3**. Correction should shrink the earlier dither advantage, but the head-growth tail could preserve some of it. At 400 texts, a near tie may still leave the interval crossing −3, so the run can be worth doing even if it does not settle the choice.
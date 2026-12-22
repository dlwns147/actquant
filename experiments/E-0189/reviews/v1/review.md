**Keep the 2×2 design, but add the missing G7M3 arm on the original E-0177 MATH panel.** That is the cheapest way to explain the earlier +22.7 pp result. The proposed fresh panel answers a useful generalization question, but cannot directly decompose that result.

### What the evidence already says

- `E-0177/results/p1_analysis.md` reports nearest-rounding accuracy of 24.9% for G7 and 47.6% for DB7 across 441 MATH items and two seeds. Their cap rates were 74.1% and 51.0%. Almost the entire accuracy gap corresponds to failure to finish.
- `E-0189/facts.md` records an existing menu-only comparison without forced FP16 heads. Adding 3-bit gained 4.2 pp on MATH and 2.5 pp on Zebra in E-0156. This supports a modest menu effect under DP, while leaving its effect under GGA+PW unresolved.
- The allocation evidence favors the proposed hypothesis. Adding 3-bit reduces GGA's Eq. 8 sum from 12.63 to 11.63. Removing the forced-head rule reduces it further to 1.87. Accuracy still needs measurement.

### What to change before launch

**1. Recover the historical decomposition directly.** Run nearest G7M3 on the original 882 MATH item-seed pairs, reproducing E-0177's engine and evaluation protocol. Reuse its G7 and DB7 outputs. Bootstrap paired items with both seeds together. This adds approximately 2.8 GPU-h at the proposed throughput, bringing the total to approximately 12.8 of 14 GPU-h. Confirm throughput in the smoke run.

**2. Narrow the causal interpretation.** I checked `E-0189/code/bits_G7.npy` and `bits_G7M3.npy`. Only **15 of the 32 FP16 heads remain the same** after adding 3-bit. The MENU contrast therefore measures the full published rule's response to menu expansion, including pivot reselection. That is the right comparison for the user's question.

The FP16 contrast also changes the optimizer from two-stage nominal-bit allocation to one-stage byte-aware DP (`E-0189/code/mkbits189.py`, `E-0156/code/mkplans156.py`). Call it the **residual allocation-rule gap**. To isolate forced FP16 specifically, first compute a byte-aware DP with G7M3's 32 pivots fixed. If it reproduces G7M3, the optimizer confound disappears for that contrast. Otherwise, reserve the stronger causal claim for a matched accuracy comparison.

**3. Make the decision task-specific.** The fresh pool is 86% Zebra. E-0177's nearest advantage was +50.8 pp on Zebra versus +22.7 pp on MATH (`E-0177/report.md`). Report both decompositions separately, including cap-rate differences and the interaction. Define equivalence before superiority so a small significant gain inside ±3 pp has an unambiguous interpretation.

Keep the quad-matched HX1017 comparison. Under G-80/G-81 in `process/goal_sources.md`, it establishes whether an allocation advantage survives a strengthened baseline. It cannot alone establish superior cost modeling, since HX1017 also incorporates accuracy-selected layer structure (`E-0187/log.md`).

```text
next: change the step: retain the fresh 2×2 and quad comparison, add G7M3 nearest on the original E-0177 MATH panel, and check fixed-pivot byte-aware DP before attributing the residual to FP16.
why: E-0177/results/p1_analysis.md already supplies both historical endpoints. E-0189/code/bits_G7*.npy share only 15/32 pivots. E-0156/code/mkplans156.py and E-0189/code/mkbits189.py show the optimizer changes too.
test: CPU fixed-pivot DP check, then one historical arm (~2.8 GPU-h estimated, ~12.8 total). If G7M3 approaches DB7, credit menu expansion. If it stays near G7, credit the residual allocation-rule change. An intermediate result quantifies both. Use the fresh factorial to test generalization and interaction.
blocker: step.md's fresh pooled contrast cannot decompose the historical MATH +22.7 pp, and its FP16 contrast cannot independently identify the forced-head effect unless the optimizer check establishes equivalence.
```
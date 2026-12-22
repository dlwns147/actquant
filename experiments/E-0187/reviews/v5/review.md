**Run the head-group experiment, but change the decision rules and make the timing experiment conditional.** The strongest next step toward G-80 is to determine whether the effect of state precision on reasoning length is separable across head groups. The proposed four width configurations already support a factorial test of that question.

### What the evidence supports

The exact-state result establishes a substantial target for recovery. Across 634 items, HX loses 8.7 accuracy points and adds 7.1 percentage points of caps relative to EE (`results.jsonl`, r44). The 1,114-token difference among jointly completed items also supports investigating length.

The attribution to two-bit heads remains open. Q9/HX error ratios measure relative improvement within each width. They do not establish how much absolute error each group contributes or how consequential that error is. Moreover, the two-bit replay prediction failed in both strata (r31). The opposing closing-probability interventions (r35) make the wider-head rival particularly credible.

The nearest prior is `../E-0185/results.jsonl`, Phase A and r40. Selective layer repair sometimes outperformed full repair, and every tested write-time price failed the plan-level rejection test. Together these results give a concrete reason to measure interactions before investing in another additive cost model.

### Use the factorial design already available

Let \(L_X\) denote mean capped generation length. Estimate the following paired contrasts directly in tokens.

| Contrast | What it measures |
|---|---|
| \(L_{HX}-L_{P2}\) | Benefit of raising two-bit heads alone |
| \(L_{HX}-L_{PW}\) | Benefit of raising wider heads alone |
| \(L_{HX}-L_{A8}\) | Joint benefit |
| \(L_{HX}-L_{P2}-L_{PW}+L_{A8}\) | Departure from additive recovery |

Bootstrap the interaction alongside the group difference. Positive interaction indicates overlapping benefits, negative interaction indicates complementary benefits. Report both conditional effects for each group and preserve an unresolved outcome when intervals cannot distinguish practically important alternatives.

The proposed `BOTH_NEEDED` and `EITHER` rules cannot establish their labels. For example, \(R(P2)=R(PW)=0.4\) and \(R(A8)=0.8\) satisfy `EITHER` under the proposed rule, despite perfectly additive recovery and neither intervention individually recovering the joint benefit. A null group difference also leaves both effects potentially negligible.

Keep accuracy, caps and finished-wrong rates alongside every contrast. Shortening reasoning through premature wrong answers would invalidate length as a useful allocation objective. Treat the A8 gate as evidence of substantial recovery only. Its current threshold cannot establish equivalence to exact state.

### Timing and the alternative idea

Defer L4 until the width results identify a useful intervention. `code/br184b.py:14` explicitly says `stopq` retains accumulated error. Failure to recover after 4,096 tokens therefore leaves at least two explanations open, persistent state corruption and an already diverted reasoning trajectory. It cannot establish that early protection is sufficient.

If timing is pursued, compare matched continuations from saved HX prefixes, with one continuing HX and the other applying `stopq`. Require prefix identity for that causal comparison. The existing HX references include RTXPro6000 runs (`log.md:114`), while the proposed intervention uses L40S. The 90% fallback mixes prefix divergence into the timing estimate. Also define the remaining-length denominator explicitly, since selecting on HX survival changes the population relative to EE.

The ideas-round closing-probability substitution is a worthwhile rival mechanism test. Its strongest contribution is the inexpensive conditional rescue bound. However, the 33 HX-only successes concern Q9 versus HX, whose accuracy difference remains inconclusive (r32). The larger established gap is HX versus EE. I would reserve the sampler intervention for a result where width repair changes closing behavior without improving correct completion. Published GGA and PACE comparisons cited in the ideas round motivate studying precision maintenance, but neither resolves this attribution question.

The three width arms cost approximately 5.4 GPU-hours, bringing cumulative use to 33.1 of 34 GPU-hours. This fits the existing envelope before smoke-test overhead and avoids a budget increase for an ambiguous timing result.

```
next: change the step: run A8, P2 and PW as a paired factorial experiment, replace BOTH_NEEDED/EITHER with an interaction estimate, and defer L4.
why: E-0187/results.jsonl r31, r35, r44 establish failed two-bit prediction, opposing closing effects and a real exact-state recovery target. E-0185/results.jsonl Phase A and r40 make nonadditivity a serious rival.
test: ~5.4 GPU-h. Run A8 first. Weak recovery limits attribution to the 8-bit codec. Strong recovery warrants P2/PW. Dominant group effects direct subsequent equal-byte tests, substantial interaction motivates conditional costs, and additive recovery supports testing summed costs. Require agreement with correct completion.
blocker: step.md's group classification cannot distinguish additivity from redundancy or complementarity. Its EARLY inference is unidentified because code/br184b.py:14 preserves past state error and the proposed prefix-mismatch fallback changes the comparison.
```
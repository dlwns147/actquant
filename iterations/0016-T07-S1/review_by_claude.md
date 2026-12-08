# Blind review: iteration 16, stage S1 (diagnose), thread T07, claim C-0038

**Summary.** Both candidates address C-0038, the hypothesis that at least 10% of uniformly sampled, memory-feasible Qwen3-8B 16K configurations score at or above the knapsack at 5.155 and 5.762 GiB. Candidate A proposes one paired uniform-sample experiment. Its statistics are correct, but it never addresses the graveyard entry G-0091 (the R15 archive witness test that was not run because it would cost about 300 A100-h), and its design very likely breaks the 64 GPU-h per-experiment cap. Candidate B handles the graveyard and the budget properly and offers a ranked portfolio. However, its top proposal rests on a false claim that the estimate is "biased in C-0038's favour", and its pilot is statistically very weak. I prefer B, with moderate confidence, because its problems can be fixed and A's cannot without a redesign.

---

## Candidate A

**Fatal flaws**
1. **The cost is very likely infeasible, and that is the central problem.** A plans 60 uniform configurations plus 2 knapsack runs on a fresh six-task panel, all within 64 GPU-h, which means at most about 1.03 GPU-h per complete arm-panel run. The only throughput on record is R15's: about 105 A100-h for 24 verdict rows, or about 4.4 A100-h per row (`context/PROJECT_recent.md`, 12-02 05:39). A six-task panel is smaller than a full row, but nothing suggests it is four times cheaper. A treats the cost as "conditional" and falls back to "remain in S1" if it does not fit. That makes the only proposal a plan that will probably not run, which gives little information per unit of cost.
2. **It ignores the graveyard (Rule 3).** G-0091 is the R15 archive witness test: uniform draws, a witness count, and an estimated ~1% prevalence at ~300 A100-h. It was not run because of cost. A's design is essentially that experiment moved from the search archive to the full feasible space. A never names G-0091 and never argues that its `revive_if` condition ("a new mechanism with a stated prediction that differs on a named observation") is met.

**Evidence problems.** None fabricated. The binomial figures check out:
- 1 − 0.9³⁰ ≈ 0.958.
- A zero-of-30 one-sided 95% upper bound is 9.50%.
- The Bonferroni two-budget bound is about 11.6%.

The text tagged `[OBS:CHARTER.md]` (best-of-five gaps of 1.01 and 0.92) is accurate.

**Fixable weaknesses**
- A leaves out the rival hypothesis of a "far tail" with about 1% prevalence, which is Codex's R15 forecast. It also does not say how likely each outcome is under that rival. Under that forecast, a zero-hit result is the modal outcome, and that is exactly why R15 was not run.
- A gives no fallback ranking and no cheaper first step.

**Unique value**
- A requires a sampler with demonstrably equal inclusion probabilities, checked against exact enumeration on a small space where the number of feasible completions per first choice is unequal. This is a real and easily missed pitfall.
- It separates the exact-panel count from fresh-item reproducibility by jointly resampling clusters across configurations and the shared baseline.
- It correctly warns that a simultaneous two-budget bound must not reuse the unadjusted single-budget bound.

All three should be carried into the synthesis.

**Clarity.** Readable. "The nearest previous attempt" is never named as R15/G-0091, and it should be.

---

## Candidate B

**Fatal flaws**
1. **Proposal 1's one-sided logic is wrong.** B states that because J-selected arms are better than uniform draws, the implied prevalence 1 − Φ(z) is an upper bound, so "a large z kills C-0038." Selection does more than raise the mean, which lowers z. It also shrinks the spread, because selected arms cluster near the top, and a smaller σ_true inflates z. The net direction is unknown. So z ≥ 2.3 does not justify `refuted-likely`.

   Two further problems compound this:
   - σ_true is estimated from about five arms per budget, so its interval is extremely wide.
   - The normal-tail assumption is untested for a tail-prevalence question.

   As written, the rule for moving C-0038 to the graveyard is unsupported. Proposal 1 is still useful as a descriptive measure of signal versus noise, but not as a refutation screen.

**Evidence problems**
- The costs (≈105 A100-h per 24 rows, ≈300 A100-h for R15) are accurate.
- The description of C-0004 (no uniform sample has ever been verdict-scored) is accurate.
- The archived gaps +0.87 and +1.06 with their CIs match the charter.
- No suspect citations.

**Fixable weaknesses**
- **Proposal 2 is weak.** It uses n = 6 draws per target. B rightly says the hit count is uninformative (a 47% chance of zero hits even under C-0038) and shifts the readout to z. But z needs the SD of six draws, and its interval will almost certainly span both the ≤1.28 and ≥2.3 thresholds. B should report the expected interval width at n = 6 before claiming the proposal discriminates.
- **The memory floor is unjustified.** "Memory ≥ b − 1 grid step" is reasonable, but "grid step" is undefined for a joint W/KV/ThinK space. It needs a definition that does not depend on a hand-chosen constant.
- **Proposal 1 mixes endpoints.** It runs on the archived eight-family verdict, while C-0038 is stated on fresh six-task items. B should cross-reference C-0036 (whether the six-task subset reproduces the eight-family contrasts) as a precondition, not as a side effect.
- **Proposal 3 is off-scope for C-0038.** It tests the noise in knapsack-minus-s0le, not winner prevalence. B admits this, but it then belongs in thread T05 (seed near-ties, C-0033) or the main thread.

**Unique value**
- Explicit handling of G-0091 and its revive condition.
- A three-hypothesis framing: common winners, far tail, and item noise.
- A 0-GPU-h first step.
- The smoke-test-then-shrink rule for cost.
- Shared fresh-item rows between Proposals 2 and 3.
- Known-answer checks: label permutation, synthetic +2-point shift, and a token-for-token rescore against archived outputs.

**Clarity.** Good. Every ID is explained at first use. H1, H2 and H3 are defined before the tables.

---

## Head-to-head
B is more useful for the next step. It respects the cost cap and the graveyard, it gives a cheap first measurement, and its flaws can be fixed: drop the "upper bound" claim, make Proposal 1 descriptive, and size Proposal 2's z interval. A's single experiment repeats a graveyard item without a revive argument and probably cannot fit within 64 GPU-h. The synthesis should take B's structure and merge in A's sampler-validation check, joint cluster resampling and simultaneous-bound rules.

```verdict
preferred: B
fatal:
  A: ["single proposal very likely exceeds 64 GPU-h cap (62 arm-panel runs at <=1.03 GPU-h each vs ~4.4 A100-h per recorded verdict row)", "re-proposes the G-0091 uniform-sample witness design without naming it or arguing its revive_if is met"]
  B: ["Proposal 1 claims the J-selected-arm prevalence is an upper bound for uniform sampling; selection also shrinks spread, so the bias direction is unknown and the z>=2.3 refutation rule is unsupported"]
fabrication_suspected:
  A: []
  B: []
```
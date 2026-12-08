**What changed.** The common-winners question now has a single test that can be run, aimed against a named rival: the knapsack sits in a far tail of 1% or less, recorded as C-0046. Nothing has been measured yet.

**Question.** Are configurations that match or beat the knapsack common (at least 10%, C-0038) or very rare (1% or less), among all compression allocations that fit the 5.155 and 5.762 gibibyte budgets?

**Result.** One experiment. Draw 15, 20 or 30 configurations uniformly at random per budget, using an exactly uniform sampler. Score them and the unchanged knapsack on the same frozen fresh six-task panel. Count the winners. A cluster bootstrap checks whether the conclusion would hold on other items. This tests a different population from the shelved archive witness test (G-0091). It cannot explain why the five historical calibration-selected configurations lost.

**Why we think so.** Reasoning only. On this fixed panel, finding no winner at either budget would be unlikely if 10% were winners: 4.24% or less with 15 draws per budget.

**What would prove it wrong.** C-0038 is refuted on the panel if there are no winners at either budget. C-0046 is refuted if there are two or more winners at either budget (three or more if 30 draws). Either verdict carries over to fresh items only if at least 80% of item resamples agree.

**Disagreements.** One model wanted a free archive analysis first. Both reviews found that it cannot bound the prevalence, so it was dropped. Whether the experiment fits the cap is still disputed.

**Next.** Feasibility is pending the timing test and the item-precision check: a smoke test and timing pilot of about 1–3 A100 GPU-hours, then a locked run of at most 64.

_Synthesis by claude, checked by codex — not approved by the faithfulness check (codex); read with care._

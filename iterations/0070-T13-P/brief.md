**What changed.** We withdrew the comparison of two grid runner-ups and replaced it with a sample-size calculation for a future method trial.

**Question.** Does joint compression search miss promising allocations, choose differently when calibration documents change, or consistently prefer allocations that perform worse downstream?

**Result.** We do not know yet. Comparing runner-ups against grid winners could show that the grid overlooked a better allocation. It would take a separate calibration comparison to explain the reversal, and the proposed benchmark panel would often leave a two-percentage-point gain unresolved.

**Why we think so.** E-0023 (the audited comparison of the intact grid and knapsack baselines) used 100 paired question clusters per task across six tasks and one greedy run per allocation. It provides measured question variability. Its precision is a planning reference for other comparisons.

**What would prove it wrong.** Reliable measurements of new method-versus-baseline pairs could show that their scores are substantially less variable than the archived baseline differences.

**Disagreements.** The review proposed a cheaper historical trial and a wider tie margin. We retained the two-point planning effect because a wider margin would answer a different question.

**Next.** Estimate how many paired questions a future method comparison needs at both caps. The calculation costs zero graphics processing unit hours and up to ten minutes of central processing unit time.

_Written by codex, checked by claude._

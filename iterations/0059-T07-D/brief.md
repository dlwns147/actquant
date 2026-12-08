**What changed.** Nothing about the science yet; the test that never ran (E-0020) is redesigned so it builds its own item panels first and cannot fail on a missing file again.

**Question.** If we draw allocations at random that spend within 0.05 GiB of the memory budget (5.155 and 5.762 GiB), how often do they score at or above the knapsack on fresh items?

**Result.** The new experiment first builds and fingerprints two disjoint sets of fresh items on CPU, then scores 20 random allocations per budget plus the knapsack on the first set. Any random allocation that ties or beats the knapsack is re-scored on the second set, so a lucky result is not counted as a win. The cost is about 26 GPU-hours, at most about 34.

**Why we think so.** The design rests on reasoning and arithmetic only. No experiment has measured this. The earlier pilot (one random allocation per budget, 60 items) lost heavily, but it was not matched to the budget.

**What would prove it wrong.** Zero winners at both budgets rules out "at least 10% of random allocations match the knapsack". Two or more confirmed winners at one budget rule out "at most 1% do".

**Disagreements.** None yet. The other model will review the design at the gate. I replaced the earlier split-half idea with replication on new items because splitting halves the precision.

**Next.** Queue and run the redesigned test, about 26 to 34 GPU-hours on A100.

_Written by claude (owner, no review this stage)._

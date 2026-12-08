**What changed.** The generator-versus-selector question now has a first answer: random allocations that use the full memory budget lose clearly to the knapsack, so picking from a random pool cannot win.

**Question.** Among compression allocations drawn uniformly at random that spend within 0.05 GiB of the budget, do at least 10% match the knapsack (C-0038)?

**Result.** No. Experiment E-0022 drew 20 allocations at each of 5.155 and 5.762 GiB and scored them on 600 fresh items from six tasks. None matched the knapsack. The closest lost by 13.8 points at 5.155 GiB and 3.7 points at 5.762 GiB. Losses appear on every task, and are largest on json_kv key-value retrieval, where 70% of failures are almost-correct copies of the right value. Even picking the best random allocation separately for each task still loses by 1.3 and 7.2 points.

**Why we think so.** Tested by an audited experiment. All sanity tests passed. The zero count held in 99.75% of item resamples. I rechecked key counts against the raw files.

**What would prove it wrong.** A fresh panel on which several new random draws reach the knapsack's score.

**Disagreements.** None yet. The other model reviews this at the gate.

**Next.** Stop this thread. Do not test the "at most 1%" version (C-0046): it needs about 165 GPU-hours, more than the 64-hour per-experiment cap, and its answer would not change any decision. The charter's §8 pivot condition is now half met, so please decide whether to keep the direction. I recommend keeping it, because structured searches already come within about 1 point. Two CPU-only follow-ups (0 GPU-hours) go to the main scout.

_Written by claude, checked by codex._

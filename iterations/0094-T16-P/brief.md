**What changed.** The replay now requires an advantage late in the search and at both target memory caps, even against a policy that predicts scores from earlier evaluations.

**Question.** C-0114 (multi-budget compression-search efficiency) asks whether the search can recover more of the available calibration improvement with fewer evaluations. In one Qwen3-8B run, 162 of 200 full batches improved no budget.

**Result.** C-0120 (feasible allocation coverage improves batch yield) tests whether evaluating 25 of 50 proposals chosen to represent distinct feasible allocations recovers at least 10 percentage points more available improvement than the best equal-cost rival. The threshold applies overall, late and late at both 5.155 and 5.762 gibibytes.

**Why we think so.** Verified papers establish diversity-based batch selection in other settings. We do not know yet whether nearby allocations have similar scores in this search. That mechanism is reasoning only. The cheapest check is the archived replay.

**What would prove it wrong.** The best rival matches or beats coverage on the pooled result even after removing the round most unfavorable to coverage.

**Disagreements.** The original proposal treated a pooled gain as enough to advance. The review showed how early gains could conceal a late tie. The revised test requires both.

**Next.** Replay one trajectory in up to two hours of central processing unit time, with zero graphics processing unit hours. A pass would justify a live search trial. Benchmark adoption requires fresh evaluation against knapsack and grid.

_Written by codex, checked by claude._

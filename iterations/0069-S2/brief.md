**What changed.** The review shifted the research priority from an archive result about increasing precision with memory to a question about why joint compression search misses better configurations.

**Question.** At a fixed compute budget, does search fall short because it proposes too few promising allocations, because calibration rankings change across data draws, or because stable rankings disagree with benchmark quality?

**Result.** We have one research question ready for a separate thread. The two archive winners at 5.155 and 5.762 gibibytes preserve or increase every measured bit width and retained-channel count, while six cache group sizes change. We don't know yet whether that compatibility preserves benchmark quality.

**Why we think so.** A direct archive recount confirmed the calibration result. Verified papers study proposal breadth, score variance and multi-budget allocation in related settings. The effect of each explanation on this project's downstream scores remains untested.

**What would prove it wrong.** Precise matched-cost tests would remove the concern if wider proposals yielded no meaningful benefit, independent calibration sets agreed on the winner, and the calibration order predicted fresh benchmark scores.

**Disagreements.** One model read MixQuant as producing one nested path across budgets. The paper specifies a separate greedy solve at each budget.

**Next.** Reconcile the existing shuffle experiment's audit records and inventory independent calibration repeats in parallel. Both checks require zero graphics processing unit hours. The saved lookup outputs still leave complete-answer correctness unknown.

_Written by codex, checked by claude — not approved by the review (claude); read with care._

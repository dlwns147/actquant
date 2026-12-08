**What changed.** The random-allocation test (E-0013) is redesigned so that it compares configurations that spend the same memory as the knapsack, instead of ones that spend about 0.45 GiB less.

**Question.** How often does a configuration drawn at random from allocations that use nearly the whole budget score at or above the knapsack on fresh items, at 5.155 and 5.762 GiB?

**Result.** Adding up the byte costs from the experiment's own tables shows that 5.762 GiB is about 8.5 standard deviations above a typical random configuration's memory, so the old comparison was unfair. The new design samples only configurations within 0.05 GiB below each budget. It draws 20 per budget, scores them and the knapsack on 100 fresh items per task, and fixes a json_kv scoring rule that would have flagged every correct knapsack answer. It also records how random configurations fail key-value retrieval. We expect about 26 A100 GPU-hours.

**Why we think so.** The memory arithmetic is reasoning from the experiment's tables, and a scripted check is part of the run. Nothing is established about how often winners occur.

**What would prove it wrong.** No winner at either budget refutes "at least 10% are winners". Two or more reproducible winners at one budget refutes "at most 1%".

**Disagreements.** None yet; the other model has not reviewed this.

**Next.** Run the experiment, then analyze it.

_Written by claude (owner, no review this stage)._

**What changed.** The uniform-sample test of whether random allocations can match the knapsack produced only its timing pilot, and that pilot exposed a design flaw at the 5.762 GiB budget.

**Question.** How often does a configuration drawn uniformly from all allocations that fit a memory budget score at or above the knapsack on fresh items, at 5.155 and 5.762 gibibytes (GiB)?

**Result.** No main result. The experiment (E-0013) stopped after its pilot, so the preregistered decision could not be applied and no claim changes status. In the pilot, one random draw per budget lost to the knapsack by about 22 points at 5.155 GiB and 17 points at 5.762 GiB (60 fresh items, 0–100 scale). Most of the loss was key-value retrieval: random configurations usually find the right record but corrupt the long copied value, often into repeated digits. At 5.762 GiB almost the whole search space fits under the budget, so random draws there use about 5.3 GiB while the knapsack uses 5.762 GiB. That is an unfair comparison.

**Why we think so.** Raw pilot outputs, not yet audited, with one draw per budget. That says almost nothing about how often winners occur.

**What would prove it wrong.** Draws that spend nearly the full budget and still often tie the knapsack.

**Disagreements.** None yet. The other model has not reviewed this.

**Next.** A small redesign: sample only configurations within 0.05 GiB below each budget, fix the json_kv format-failure definition, check the frame's memory distribution on CPU, then run about 20 draws per budget on 100 items per task (about 23–40 A100 GPU-hours).

_Written by claude (owner, no review this stage)._

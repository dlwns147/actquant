**What changed.** The draft’s four questions narrowed to one research gap about shared cache values, plus checks that belong to existing work.

**Question.** Can measuring attention heads individually cause a search to discard the better compression allocation at the same memory cap?

**Result.** Several attention heads can read the same quantized cache value. Their errors can reinforce or cancel after projection. We don’t know yet whether that changes which allocation gives more correct complete answers. The archived lookup comparison also remains unresolved because it saved only the first generated token.

**Why we think so.** Verified papers establish the shared-value geometry. The effect on allocation ranking is reasoning only. An audited random-allocation trial found zero of 20 draws per cap matching the knapsack at 5.155 and 5.762 gibibytes on its fixed panel. The best score achievable by structured search remains unknown.

**What would prove it wrong.** After verifying that multiple heads read the same perturbed value, obtain paired complete-answer results precise enough to rule out the predicted ranking disagreement in both frozen pairs.

**Disagreements.** The reviewer favored a larger sample to judge the achievable ceiling. We retain the coverage question in the ongoing search thread, where the comparison can hold evaluation cost fixed.

**Next.** Design the shared-value test in its own thread. Time one controlled item before committing to the scored pilot, provisionally estimated at 8–12 graphics processing unit hours. Review the locked shuffle audit using existing records at zero graphics processing unit hours.

_Written by codex, checked by claude — not approved by the review (claude); read with care._

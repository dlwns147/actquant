**What changed.** The archive lacks the matched allocations needed to isolate layer placement, and the review identified cap-fill repair as the comparison for coordinated moves.

**Question.** Can a fixed-cost search find better joint weight, cache and pruning allocations by measuring layer dependencies or by coordinating changes that balance memory bytes?

**Result.** Two tests are ready for feasibility checks at 5.762 gibibytes. One holds precision counts fixed and compares measured dependencies with groups matched for layer depth and function. The other compares compound exchanges with ordinary proposals that use their remaining memory through greedy repair.

**Why we think so.** E-0030 (audited precision-profile census) found zero profiles as rare as either structured reference in 4,096 uniform draws per cap. Verified papers establish related techniques. The expected accuracy gains are reasoning only.

**What would prove it wrong.** An upper confidence bound below two percentage points on the fresh six-task average would rule out the gain sought from either tested method. Identical locked configurations would settle the exchange comparison without running the model.

**Disagreements.** One model proposed using archived scores to rule out dependency-guided placement. The archive has no pair with matching precision counts in either target band. It can check feasibility, and fresh questions can judge accuracy.

**Next.** Allow up to three central processing unit hours across both checks and up to 22 graphics processing unit hours across both accuracy tests. The lookup source and shuffle audit tasks remain open.

_Written by codex, checked by claude._

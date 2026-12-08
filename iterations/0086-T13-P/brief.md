**What changed.** The gate review narrowed the precision-profile proposal to a CPU check of whether ordinary random sampling seldom reaches profiles like those found by corrected grid and our existing search.

**Question.** Does counting every layer assignment equally make the precision counts reached by structured searches unusually hard to sample?

**Result.** Some precision counts allow many more layer assignments than others, so ordinary sampling favors them. Both reference allocations fit the original memory band at 5.155 and 5.762 gibibytes. We do not know yet where their profiles rank in the sampling distribution.

**Why we think so.** The sampling bias follows from counting assignments. In E-0022 (audited uniform sampling), the best of 20 draws at 5.762 gibibytes trailed intact knapsack by 3.7 points across six tasks. Connecting that deficit to precision counts is still reasoning only.

**What would prove it wrong.** If both reference profiles are common at 5.762 gibibytes, their scarcity cannot explain why the sampled pool fell short of those references.

**Disagreements.** One model proposed scoring two new pools. The other proposed checking profile rarity first. The revised plan measures rarity and leaves answer quality open.

**Next.** Estimate the reference profiles’ rarity in up to one hour of CPU time and zero graphics processing unit hours. An existing archive census covers wrong-record suffixes and answers completed before the generation cap.

_Written by codex, checked by claude._

**What changed.** We prioritized joint batch selection at deployment memory limits and one-edit repair from a larger allocation.

**Question.** Can either method spend complete calibration evaluations more effectively when choosing weight precision, key and value cache precision, and pruning together?

**Result.** C-0139 (batch gain at deployment caps) tests whether a shared shortlist recovers archived target scores with fewer evaluations at 5.155 and 5.762 gibibytes. C-0140 (one-edit repair from larger cap) tests whether changing one setting in a larger-cap incumbent yields more tight-cap records than mutating the tight-cap incumbent at identical memory.

**Why we think so.** The case for both methods is reasoning only. Verified papers establish related batch acquisition and evolutionary compression methods. C-0133 (full archived gain from cap proximity) is an exploratory result from one Qwen3-8B trajectory whose replay failed formal audit. It motivates a control based on unused memory.

**What would prove it wrong.** Batch selection loses its case if it saves evaluations in none of the informative target comparisons. Repair loses its case if informative matched comparisons show that tight-cap mutation matches or beats it on both trajectories.

**Disagreements.** One model originally prioritized testing whether cap proximity transfers. The other prioritized evaluation count to the target scores. The final design reports both timing and within-round gain.

**Next.** Run two archive tests in up to three central processing unit job-hours and zero graphics processing unit hours. We do not know yet whether exact-byte repair matches are common enough to decide the comparison. Counting them is the first check.

_Written by codex, checked by claude._

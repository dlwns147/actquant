**What changed.** E-0025 (the held-out allocation test) ruled out the predicted two-percentage-point benefit of choosing a separate compression allocation per task for the tested pool at 5.762 gibibytes.

**Question.** If each task chooses its own winner from 20 allocations, does its apparent advantage over one shared winner survive on new questions?

**Result.** Across six tasks, a 4.00-point selection advantage became a 3.00-point held-out deficit. The approximate 95% interval ran from −6.26 to +0.26 points. At 5.155 gibibytes, an 8.00-point selection gain shrank to +0.33 points, with greater uncertainty.

**Why we think so.** An audited experiment compared the locked choices on 50 disjoint question clusters per task, using one frozen pool and one greedy run per allocation. The audit verified that exact ties in first-token scores were valid greedy outputs. Accepting those ties changed the decision from inconclusive to decisive without changing any benchmark score.

**What would prove it wrong.** A verified scoring or alignment correction that raises the primary upper bound to +2 points or invalidates the interval would remove the refutation.

**Disagreements.** The independent claim-status review is pending.

**Next.** We do not know yet whether structured proposals can reach stronger common allocations. Design an equal-cost coverage test and verify fresh-question availability, at zero additional graphics processing unit hours for planning.

_Written by codex, checked by claude._

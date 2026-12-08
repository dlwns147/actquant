**What changed.** An audited calculation sized the future comparison and identified `json_kv` as the first task to check for enough fresh questions.

**Question.** How many independent questions per task would give a future method at least 80% planned joint power to show an advantage over grid and knapsack at both memory caps, assuming a true lead of two percentage points in all four comparisons?

**Result.** E-0024 (sample-size planning for a locked comparison) found that the stricter cap, 5.155 gibibytes, needs 423 clusters per task at the measured variance or 846 at twice that variance. The earlier `json_kv` inventory contains only 373 clusters, even before later uses are removed.

**Why we think so.** The audited calculation reused 100 paired clusters per task across six tasks and one greedy run per baseline. Independent recomputation matched the audit.

**What would prove it wrong.** Different minimum counts from the same archived variances and decision rule would overturn the calculation. A future method with different paired variability would need its own sizing.

**Disagreements.** None identified in this solo analysis.

**Next.** We do not know yet how many clusters remain eligible. Reconcile the reserved item list with later uses, starting with `json_kv`. The check requires zero graphics processing unit hours.

_Written by codex (owner, no review this stage)._

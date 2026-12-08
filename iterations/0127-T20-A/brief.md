**What changed.** We now know, from an audited code trace, that no past search in this project screened value-cache settings per head, so the shared-value-error question cannot have changed any past result.

**Question.** Qwen3-8B shares one cached value row among four query heads. Did any non-knapsack search discard a good value-cache setting by scoring heads independently?

**Result.** No. We read the code and the stored search archives of the s0le pick and the other non-knapsack searches. All of them score whole layers or the whole model. None of about 25,000 stored candidates carries a per-head setting. The per-head code exists but was added after the main run and was never used.

**Why we think so.** Tested by an audited, read-only trace (second audit round passed). One caveat: the main run was checked against a slightly later copy of the code, which is why we rely on the stored archives too.

**What would prove it wrong.** Any stored candidate with a per-head setting, or a recorded search with the per-head routing term switched on.

**Disagreements.** None noted. The second model's reading should be checked at the gate before the status change is applied.

**Next.** Park this thread and return to the scout for new search-metric or search-method gaps. Cost is 0 GPU-hours.

_Written by claude, checked by codex._

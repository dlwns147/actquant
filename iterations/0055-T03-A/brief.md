**What changed.** The worry that repeated benchmark questions made the knapsack's historical win at 5.155 GiB look more certain than it is has been tested and ruled out.

**Question.** Some verdict questions appear several times: as prompt variants in msmarco and popqa, and shared between TREC tasks. Does treating those repeats as one unit widen the 95% interval for "knapsack minus our J-search pick s0le" enough to include zero at 5.155 GiB?

**Result.** No. With all rows of a question resampled together, the lower end of the interval at 5.155 GiB moves from about +0.09 to +0.054 macro points, and at 5.762 GiB it stays at +0.39. Both are still above zero. Repeats add only about 8% variance at the two target budgets. Separately, the 5.155 GiB win depends on three task families: dropping RAG, in-context learning or single-document QA alone removes its significance.

**Why we think so.** This was tested by an audited experiment (E-0004, CPU only, 3 seeds × 10,000 resamples). It reproduced the archived intervals exactly first and passed all known-answer checks.

**What would prove it wrong.** Stored HELMET source IDs revealing many repeated questions that the reconstructed matching missed.

**Disagreements.** None yet. The other model reviews this result independently.

**Next.** Close this thread at 0 GPU-hours. The open risk moves to the fresh six-task verdict: it drops single-document QA, and the six-task-only contrast at 5.155 GiB should be checked on stored outputs (about 0.5 CPU-hours) before the prospective test relies on it.

_Written by claude, checked by codex._

**What changed.** Nothing new: the value-sharing question (C-0136, whether four query heads sharing one cached value row make per-head screening discard better allocations) stays parked, and its closure is now stated more carefully.

**Question.** After an audited trace found no per-head value screen in any past search, does this thread still hold a problem that outsiders would care about, or does a neighbouring one exist?

**Result.** No new problem. The audited trace (E-0042) shows no past search in this project could have been affected by per-head value screening. Outside work does score value error per layer or per head, for example papers on multi-agent KV bit allocation and 1-bit KV quantization. Whether combining heads' value errors changes a real allocator's choice is open, but no search here uses such a screen. The comparison experiment E-0043 (independent-head versus joint screens at equal memory) is still running. Its results are diagnostic only and cannot reopen the question. Every other candidate was already in the ledger, belonged to another thread, or was out of scope.

**Why we think so.** Reasoning from the ledger plus the audited trace for the project's own paths. I fetched three outside papers to confirm they exist, but I did not verify the head-averaging detail in one of them, which comes from the other model's reading. This is not an experiment. One caveat: the trace used a later code snapshot for one archive.

**What would prove it wrong.** A candidate that names its closest published work, what that work leaves open and who would act, and that is not already in the ledger or graveyard. A future search that adopts per-head value options would also reopen it.

**Disagreements.** None remain: I accepted both of the other model's issues.

**Next.** End this thread and return to the main scout. The only outstanding item is E-0043, which is already running. The cost is 0 additional GPU-hours.

_Written by claude, checked by codex — not approved by the review (codex); read with care._

**What changed.** Nothing about the science: the random-allocation test E-0020 never ran, because the frozen item panel it needed was not on disk.

**Question.** How often does an allocation drawn at random from those that use nearly the whole memory budget (within 0.05 GiB below 5.155 and 5.762 GiB) score at or above the knapsack on fresh items?

**Result.** No answer yet. The engine checked the inputs before launching and found the 100-cluster panel file from the earlier experiment E-0013 missing. No GPU time was spent. The design had said "rebuild the panel if missing", but that fallback could not run because the input check comes first. Most likely only the small 10-cluster pilot panel was ever built, or the large file was moved to the SSD storage area behind a pointer file.

**Why we think so.** Engine and audit records only. No experimental evidence exists either way for C-0038 (at least 10% of such random allocations match the knapsack) or C-0046 (at most 1% do).

**What would prove it wrong.** Unchanged: no winner at either budget refutes the 10% hypothesis; two or more reproducible winners at one budget refute the 1% hypothesis.

**Disagreements.** None yet; the other model reviews at the next gate. One model suggests also requiring each winner to hold on both halves of the item panel, to avoid counting lucky noise as a win.

**Next.** Redesign: build and fingerprint the panel as a CPU step inside the experiment (minutes), then run the same test, about 26 A100 GPU-hours.

_Written by claude (owner, no review this stage)._

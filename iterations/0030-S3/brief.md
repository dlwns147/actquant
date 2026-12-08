**What changed.** The json_kv retrieval failure (a synthetic task asking for the value stored under a key) now has four competing mechanisms: wrong record selected, favored context position, broken copying of the value, and returning an outdated value. There is also the possibility that retrieval barely matters at the two target memory budgets. Nothing was tested this iteration.

**Question.** Why does the knapsack baseline beat our search pick s0le on Qwen3-8B at a 16K-token context, at 5.155 and 5.762 gibibytes (GiB)? Specifically: is memory miscounted, and why does compression make the model return the wrong value?

**Result.** One model proposes a synthetic test that swaps values and positions independently, separating wrong record, position preference and copy corruption. The outdated-value idea needs its own test with repeated updates to one key. The other model notes that only TREC (question classification) and two summarization tasks, not json_kv, showed significant gains at the targets.

**Why we think so.** Reasoning only, plus one verified paper showing that retrieval accuracy depends on position in uncompressed models.

**What would prove it wrong.** Memory miscounting dies only if, at both target budgets, every archived configuration matches an independent byte recount within 0.5% of the budget, no configuration changes eligibility, and the two configurations keep their memory ordering. Retrieval stops mattering at the targets if json_kv's share of the gap is reliably below a threshold fixed in advance.

**Disagreements.** One model ranks the synthetic test highest for telling the mechanisms apart (cost unknown until one prompt is timed). The other prefers a free tally of archived errors, which a reviewer judged unable to separate wrong record from position.

**Next.** Free archive checks: json_kv's share of the gap, the running memory recount, an error tally and a repeated-key search. Then time one synthetic prompt on an L40S GPU (graphics processing unit).

_Synthesis by claude, checked by codex — not approved by the faithfulness check (codex); read with care._

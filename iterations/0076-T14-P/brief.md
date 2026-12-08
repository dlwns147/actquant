**What changed.** The redundant-evidence question is now a direct test of whether a second copy reverses the ranking of two equal-memory configurations, after the reviewing model showed that my first metric could pass without any ranking change.

**Question.** When a second passage that independently answers the question is added, does the ordering of a cache-lean and a weight-lean compressed configuration of Qwen3-8B at 5.155 GiB change?

**Result.** One experiment compares the two configurations and the full-precision model on complete-answer accuracy, with the gold record once (early or late) or twice, on 400 fresh 16K-token lookup prompts. It is reported with intervals. The explanation of why (independent cache noise averaging out) is deferred to a follow-up that runs only if the ranking flips.

**Why we think so.** Reasoning only. A published analysis models per-token cache error as independent, but no paper we found tests duplicate evidence under compression at equal memory. A rival explanation is that a second copy simply raises attention to the answer.

**What would prove it wrong.** The change in the accuracy gap between the two configurations stays within plus or minus 5 percentage points, with the full-precision model answering correctly on at least 90% of items.

**Disagreements.** Resolved: the other model's critique was accepted in full. The remaining uncertainty is that 400 items may not be enough to rule an effect out, in which case the answer is "unresolved".

**Next.** Run it, about 10 GPU-hours on L40S, then analyze.

_Written by claude, checked by codex._

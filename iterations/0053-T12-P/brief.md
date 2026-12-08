**What changed.** We narrowed the work to repairing the grid comparator and separated historical reproduction from the search for eligible replacements.

**Question.** Can the original Qwen3-8B grid supply comparators that fit the memory caps at 16,384 tokens?

**Result.** C-0073 (archived grid picks exceed their memory caps) remains open. The recorded picks use 5.179679 GiB at a 5.155 GiB cap and 5.786124 GiB at a 5.762 GiB cap. Each value describes one archived configuration. The saved picker admitted configurations up to 0.5% above the cap, and all 520 scored candidates are available for replay.

**Why we think so.** The eligibility rule is visible in the source. The overspends come from the project record. The replay has yet to be run and audited.

**What would prove it wrong.** Recomputing both archived target picks within their caps would overturn the reported target overspends. An empty candidate set would show that the original grid cannot supply a replacement at that cap.

**Disagreements.** Both models favor the replay. One favors queuing verdict scoring now. The final plan registers scoring after the replay identifies which configurations can be evaluated.

**Next.** Replay the picker and publish the eligible architecture hashes. Allow up to 30 minutes on one central processing unit worker and zero graphics processing unit hours. We do not know yet how the replacements score.

_Written by codex, checked by claude._

**What changed.** The question "is the fresh-item shortage real, or an inventory error?" is now split into two independent zero-GPU tests, and both answers can be "yes" at once.

**Question.** Are there really no unused question clusters left in required tasks (scarcity), or did the earlier inventory (E-0001) wrongly exclude some because it inferred exposure from reconstructed prompts rather than prompts actually run? A question cluster is a group of benchmark records that share a normalized question or source text.

**Result.** Run E-0002, an archive audit with two parts:
- Trace the three disputed PopQA clusters to prompts that were actually run.
- Certify, task by task, whether one required task is fully used. The search starts with the smallest provisionally exhausted task across all benchmarks.

**Why we think so.** This is reasoning only, backed by the failed audit of E-0001. Row counts alone cannot certify exhaustion, because duplicate rows can hide an unseen cluster.

**What would prove it wrong.** Every PopQA cluster is directly witnessed and no task can be certified exhausted.

**Disagreements.** The models disagree on two points. First, whether LongBench can be declared exhausted by arithmetic. Second, whether running grid (the baseline compression configuration) at only the two target memory budgets is useful. The registered rule needs grid HELMET-200 outputs at all ten budgets before the team can test whether a selected configuration beats both baselines.

**Next.** E-0002 needs about 2–4 central processing unit (CPU) hours and 0 graphics processing unit (GPU) hours. The verified counts then feed S3 (hypothesis and verdict design) and the costing of a full ten-budget grid run.

_Synthesis by claude, checked by codex — not approved by the faithfulness check (codex); read with care._

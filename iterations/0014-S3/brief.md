**What changed.** The knapsack's lead over our search pick now has nine competing explanations with distinct predictions, instead of one open question.

**Question.** Does a configuration pool built without the knapsack allocator (a sensitivity-based baseline) contain one that beats both the knapsack and a preset grid at 5.155 and 5.762 GiB? If not, why does the knapsack win?

**Result.** Two explanations are mundane: memory is miscounted, or the five configurations judged so far are too few. Four concern how compression error reaches decisions: error along answer-separating directions, a few modules with hard precision thresholds, compression fixing mistakes of the uncompressed 16-bit (FP16) model, and answer stability under shuffled inputs. Three concern retrieval generations: colliding keys, outdated values, and early stopping. Early stopping is parked.

**Why we think so.** All of this is reasoning only. One archived comparison supports the fourth. On TREC, a question-classification task, the knapsack scores 0.789 accuracy against 0.680 for FP16.

**What would prove it wrong.** Each idea has its own test. Recomputed memory matching reported memory kills miscounting.

**Disagreements.** The models disagree on whether the retrieval ideas matter at the target budgets, because archived gains there are in TREC. They also disagree on which GPU probe to run first.

**Next.** First, free checks of the archive: memory, FP16 overlap, and the target-budget retrieval share. Then timing tests of both probes, about 2–4 GPU-hours. Literature checks must come before any preregistration.

_Synthesis by claude, checked by codex — not approved by the faithfulness check (codex); read with care._

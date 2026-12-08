**What changed.** The archive test of whether the knapsack wins by fixing the uncompressed model's own mistakes came back unresolved, the counts lean against it, and this thread is parked.

**Question.** When the knapsack allocation beats the fidelity-selected allocation s0le at 5.155 and 5.762 GiB on Qwen3-8B (16K context), are its extra correct answers on questions the uncompressed 16-bit (FP16) model got wrong ("correction") or right ("preservation")?

**Result.** Correction met neither its support rule nor its refutation rule: only 7 to 50 questions per HELMET task have FP16 answers from the same A100 hardware, so the intervals are unbounded. On 50 questions per task, the knapsack's exclusive wins were FP16-wrong 5 of 17 times versus 9 of 17 for s0le at 5.155 GiB, and 9 of 18 versus 4 of 8 at 5.762 GiB, so there is no enrichment. Preservation met its written falsifier, but only in cells where the two allocations never disagreed, and not on the larger 50-question set. Symmetric flipping of close FP16 decisions had no usable data. Most of the knapsack's advantage sits in graded LongBench tasks on partial-credit questions (qasper +3.3 points at 5.155 GiB).

**Why we think so.** A finished zero-GPU re-scoring that passes its known-answer checks, but with no audit or engine verdict yet. Nothing is marked refuted.

**What would prove it wrong.** FP16 answers for all disputed HELMET-200 questions showing a clearly higher FP16-wrong share among knapsack wins at both budgets.

**Disagreements.** None of substance. Both models want the audit before preservation is marked refuted.

**Next.** Recover or rerun the E-0014 audit (0 GPU-hours) and park this thread.

_Written by claude, checked by codex._

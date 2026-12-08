**What changed.** The archive counts for this thread are settled: wrong-record splices exist in random-allocation lookup failures, and no capped wrong answer had already been correct earlier.

**Question.** Among stored failures from 40 random allocations, how many lookup failures join the target record's start to another record's ending, and how many capped wrong answers were already correct at an earlier cutoff?

**Result.** 143 of 1,586 eligible lookup failures (9.0%) are verified splices, 7.7% at 5.155 GiB and 13.4% at 5.762 GiB. The knapsack allocation had none, but it had only one eligible failure. None of 3,178 eligible capped wrong answers scored correct at the first newline, first sentence end or first 32 tokens.

**Why we think so.** Tested by an audited experiment that passed its planted-case tests. It is a count on stored outputs and does not show a mechanism.

**What would prove it wrong.** A random-corruption null model that gives about 9% splices by chance would mean the count reflects shared record endings. Any verified early-correct capped answer would overturn the second count.

**Disagreements.** None yet. The other model reviews this only if a status change is gated.

**Next.** Wait for E-0028, the screen of whether sharing a key-quantization block reverses allocation order (C-0113), then analyze it. Cost: already running, at most 10 GPU-hours.

_Written by claude (owner, no review this stage)._

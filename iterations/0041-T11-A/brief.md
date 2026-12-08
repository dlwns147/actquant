**What changed.** Answer agreement under shuffles is ruled out as a search metric: it ranked the knapsack and the search pick against the benchmark at three of four memory budgets, and half of its probe scored a preamble token rather than an answer.

**Question.** Does a compressed configuration's agreement with its own answers, across reorderings that leave the correct answer unchanged, rank configurations the way the benchmark does, and if not, why?

**Result.** In E-0012 (synthetic shuffle probe, audited), the more stable configuration was the benchmark loser at 4.548, 5.155 and 5.357 GiB, which meets the preregistered falsifier. E-0015 (zero-GPU breakdown, audited) found that on the code-word lookup prompts both configurations almost always started with the word "The", so agreement there measured answer format. On the classification prompts agreement was 0.93 to 0.97 and did not separate the two configurations. E-0016 (rerun on archived benchmark items) was cancelled by its gate.

**Why we think so.** Tested by audited experiments, one deterministic run per configuration, item-bootstrap intervals; the structural reason (agreement is maximal for a constant answer) is reasoning only.

**What would prove it wrong.** An answer-span agreement measure on fresh prompts that orders the two configurations with the benchmark at both 5.155 and 5.357 GiB.

**Disagreements.** None yet; the other model reviews this at the analysis gate.

**Next.** Cancel queued E-0017 (saves up to 64 GPU-hours), park the five dependent mechanism claims, stop this thread, and pass the preamble-token finding to the problem search and to the error-subspace thread. Cost: 0 GPU-hours.

_Written by claude, checked by codex._

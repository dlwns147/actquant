**What changed.** We now have a test for whether repeated questions account for the apparent precision of the lower-budget verdict. The verdict itself has not changed.

**Question.** Would the knapsack configuration’s advantage over the configuration selected for prose fidelity still exclude zero if all occurrences of each question were sampled together?

**Result.** At 5.155 GiB, one archived comparison gave knapsack a 0.87-point advantage on the eight-family average, with a 95% confidence interval of +0.11 to +1.60 points. We will keep every score and weight, reproduce that interval, and change which rows are drawn together. A synthetic calculation checks that a question shared by two classification tasks receives the same draw count in both.

**Why we think so.** The archive documents duplicate prompts and shared questions. Whether they consistently favor the same configuration is unknown. The expected effect on the interval is reasoning only.

**What would prove it wrong.** C-0031 (repeated questions erase the lower-budget result) is falsified if the query-clustered lower bounds stay positive at both 5.155 and 5.762 GiB.

**Disagreements.** One model emphasized variance inflation and shared documents. Both are informative diagnostics, but the registered decision uses the measured query-level endpoints.

**Next.** Lock the design, replay the stored scores, and audit the result. Estimated cost is a few CPU-hours and zero GPU-hours.

_Synthesis by codex, checked by claude._

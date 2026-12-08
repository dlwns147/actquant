**What changed.** Nothing in the results. The crash named in the feedback was a bug in the first known-answer test of the analysis code. It had already been fixed and rerun before any results were computed.

**What was run.** Nothing new this round. I checked that the fix is in the code, that the known-answer rerun and the real analysis both finished successfully, and that the engine's file check passes. I added a note about the crashed job to the report.

**Result.** Unchanged from the completed run of E-0023 (paired scoring of the hard-cap grid against the knapsack). Grid minus knapsack was −0.33 percentage points at the 5.155 gibibyte cap (97.5% interval −2.67 to +2.00) and +0.50 at the 5.762 gibibyte cap (−1.17 to +2.33). Both intervals include zero, so neither configuration leads. Each configuration was decoded once, with seed 0, over 600 questions.

**Checks.** The known-answer tests pass: identical arms give zero in every resample, one changed score moves the average by exactly one-sixth of a percentage point, and a changed prompt rejects its pair. The one-question smoke test and the engine's file check also pass. The only deviation added this round is the crashed first job.

**Caveats.** The failed job record (exit code 1) stays in the job log, because I did not delete it. The earlier caveats still apply: a single seed and one decoding run per configuration, so the intervals reflect question sampling only.

_E-0023 executed by claude. Codex audit: PASSED after 2 round(s); compute 0 GPU-h (measured). Interpretation happens in S8._

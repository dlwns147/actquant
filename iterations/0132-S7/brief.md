**What changed.** Nothing new was measured. E-0041 (one-edit repair from the next larger memory cap) still has 0 matched pairs in 798 round-and-cap slots. This round fixed only how the withheld decision values are recorded, so the engine's file check passes.

**What was run.** No new experiment jobs. I regenerated the result files so that both decision metrics are recorded as 0 for each of the two trajectories. Each entry notes that 0 means "not established because there were no matched pairs", not a measured negative.

**Result.** Both predictions (repairs set at least one more record on each trajectory; no positive advantage on either) stay unmet. The outcome stays "sparse matches, keep the claim hypothesized". The baseline is the direct edit of the tight-cap best allocation, and there is one seed-0 run per model.

**Checks.** The engine's file check passes. The known-answer test and the input-integrity checks passed earlier and are unchanged. The one deviation: the preregistration says to withhold the values, and I wrote 0 so the engine can read them.

**Caveats.** A 0 here is "not established", not a negative result, and an automated reader could mistake it for one. The result reflects how these two logged searches generated proposals, and there is only one run per model.

_E-0041 executed by claude. Codex audit: PASSED after 3 round(s); compute 0 GPU-h (measured). Interpretation happens in S8._

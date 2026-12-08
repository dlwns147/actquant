**What changed.** The trace now follows how the s0le configurations were actually chosen. That path also has no per-head value-cache screen: the count is 0, the same as before.

**What was run.** A read-only trace of how s0le was chosen. The selection script picks from the bo3 search archive. That archive draws its key/value settings as whole units from a re-scored pool, which came from a first-stage key/value search. A small script read all three archives and counted any per-head settings.

**Result.** No per-head value screens were found, as predicted if C-0142 (no per-head value screen is active) is true. None of the entries in the three archives (10520, 5196 and 9767) has per-head precision. Every value setting is per layer (36 entries). The per-head routing term was switched off in all three runs. There were no seeds, because this is a diagnostic. The baseline does not apply.

**Checks.** The sanity check passed: the layer-wise knapsack measurement was located in the code. The engine's file check passed. Deviations: the project-notes pointer was not added, one script was searched rather than read in full, and the small trace script was not run through the job command.

**Caveats.** The bo3 run (14 November) was checked against newer copies of its code, because the exact version that ran was not kept. The recorded run settings and archive contents were used instead. Per-head precision code exists but was added on 30 November, after these runs.

_E-0042 executed by claude. Codex audit: PASSED after 2 round(s); compute 0 GPU-h (self_reported). Interpretation happens in S8._

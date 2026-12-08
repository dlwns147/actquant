**What changed.** Nothing about the result changed. The reported crash came from the engine's first automatic try of the one-item command, which ran before the script existed. The registered command now runs cleanly.

**What was run.** I reran the one-item command exactly as registered, including the library install step, on a CPU node. I did not rerun the full certificate run, because the script is unchanged since then.

**Result.** The outcome is the same as in the earlier report. No exact compound exchange exists at the 5.762 GiB incumbent, so both arms keep the same configuration. The lower and upper bounds on the six-task gain are both exactly 0 percentage points, against the prediction of a lower bound above 2 points to win and an upper bound below 2 points to kill. One search seed; 0.0 GPU-hours used.

**Checks.** The toy-example test passed, and the engine's file check passes. No new deviations from the prereg.

**Caveats.** The earlier caveats stand. The certificate covers one starting configuration, one cap, at most four cache changes and exact byte balance only. The failed pre-run charged 0.054 GPU-hours.

_E-0039 executed by claude. Codex audit: PASSED after 2 round(s); compute 0 GPU-h (measured). Interpretation happens in S8._

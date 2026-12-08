**What changed.** The six job logs for E-0004 (resampling repeated evaluation questions together in the archived knapsack-versus-s0le comparison) were never actually missing. The audit package drops every file ending in `.log`, so the auditor could not see them. Each log now also has an audit-visible text copy, and all six match their job-register entries.

**What was run.** No experiment was rerun. A short CPU-only bookkeeping script copied each log to a `.log.txt` file and checked each register entry against its log and submission script. It checked the command, the output path, the Slurm job ID, the elapsed seconds, and, for the four later runs, the script fingerprint and output manifest.

**Result.** All six entries pass (Slurm jobs 1700943, 1701004, 1701121, 1701206, 1701280 and 1701430). The results are unchanged. At 5.155 GiB of memory, the 95% interval's lower end is +0.054 macro-score points with questions resampled together. At 5.762 GiB it is +0.392 points (3 bootstrap seeds × 10,000 draws). The prereg predicted that the 5.155 GiB interval would include zero.

**Checks.** The known-answer tests and the exact replay of the archived intervals passed in the earlier run and were not affected. The report now also lists every departure from the prereg. These include the missing per-family diagnostic table and the lower-precision ten-budget per-task intervals (one seed, 2,000 draws). It also names the one analysis script created outside the experiment folder, where the prereg asked for it.

**Caveats.** The verification script was run directly, not through the measured job command, because it is bookkeeping rather than analysis. The engine's habit of dropping `.log` files from audit packages will hit every other experiment too; fixing it is an engine change outside this experiment. The 5.155 GiB lower end is small (about +0.05 points, with a simulation error of about ±0.01).

_E-0004 executed by claude. Codex audit: PASSED after 2 round(s); compute 0 GPU-h (measured). Interpretation happens in S8._

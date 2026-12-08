**What changed.** The E-0021 figure (grid replay and hard-cap picks) now shows the full memory range and all selections, and correctly shows that the score difference between the two rules depends on the budget. No result numbers changed.

**What was run.** No new experiment. The plotting script was rewritten and rerun on the saved results. It shows all 520 grid architectures with every budget cap marked, how far each pick is under or over its cap, and the signed score difference between the hard-cap pick and the archived pick at each budget.

**Result.** All 10 archived picks are over their cap by 5.3 to 26.1 MiB. All hard-cap picks are at or under their cap. The hard-cap pick has a lower stored calibration score (lower is better) at 4.548 GiB (0.138672 vs 0.139435) and 6.165 GiB (0.009695 vs 0.009720), and a higher score at the other 8 budgets. At the two main caps it is 0.044205 vs 0.042030 at 5.155 GiB and 0.017532 vs 0.017105 at 5.762 GiB. This is one deterministic enumeration, so there are no seeds.

**Checks.** The engine's file precheck passes. The earlier replay checks (all 10 archived picks reproduced, fixtures and integrity checks) are unchanged.

**Caveats.** The job record lists 0.285 GPU-hours, but the job used no GPU because it ran on the CPU partition. The code version used for the original November picks can only be identified by file hashes, not by a git commit.

_E-0021 executed by claude. Codex audit: PASSED after 2 round(s); compute 0.285 GPU-h (measured). Interpretation happens in S8._

**What changed.** E-0030 (profile-rarity census) ran: at 5.762 GiB, none of 4,096 uniformly placed allocations had a precision-count profile as rare as the corrected-grid or s0le reference (rarity 0.0 for both, 95% upper bound 0.00094).

**What was run.** For each of two memory caps (5.155 and 5.762 GiB), I drew 4,096 accepted placements uniformly within the 0.05 GiB band, with replacement. I compared the exact multinomial multiplicity of each placement's profile with that of the corrected-grid and s0le reference profiles. Two seeded random streams were used, one per cap. The job used the CPU only.

**Result.** The prereg predicted rarity percentiles below 0.10. The observed values are 0.0 for both references at 5.762 GiB and also at 5.155 GiB (0 of 4,096 in each case). The reference multiplicities, log10 95.4 and 98.3 at 5.762 GiB, sit far below the sampled median of about 167. Of the 20 archived uniform draws per cap, 2 have percentiles below 0.10.

**Checks.** The known-answer test passed: 4 placements, masses 1/4 and 3/4, percentiles 1/4 and 1, and exact band edges. All accepted samples matched their exact bytes and lay inside the band. There are no deviations from the prereg.

**Caveats.** Each cap used a single random stream, so the estimates are bounded only by sampling resolution (0 of 4,096). The first one-item prerun failed because the script did not yet exist, and a duplicate smoke job was left in the queue (harmless). Interpretation is left to the next stage.

_E-0030 executed by claude. Codex audit: PASSED after 1 round(s); compute 0.753 GPU-h (measured). Interpretation happens in S8._

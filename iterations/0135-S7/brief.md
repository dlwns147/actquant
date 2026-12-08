**What changed.** Nothing new was measured. The crash in this fix round is an old failure that has already been resolved.

**What was run.** No rerun. The failed job (1717990) was the engine's first one-document check. It ran before the probe script had been written, so Python could not open the file. The script now exists, and every later job finished successfully, including the one-document check and the full 16-document run.

**Result.** The earlier results stand. The joint key-bits-and-prune-depth choice lowered attention-output error by 54.5% with the final mask on and 53.8% with it off, across 8 held-out documents in one deterministic run. The prereg predicted at least 10% with the mask on and below 5% with it off.

**Checks.** All three sanity checks passed in the full run, and 144 of 144 comparisons with the real cache matched exactly. I ran the engine's file check on these results earlier, and it passed. I did not rerun it this round.

**Caveats.** The probe file is not present under the `/NAS/SJ/actquant/search/` path named in the old error, but later jobs found and ran it, so this does not block anything. Recorded compute is 2.41 of 3 GPU-hours, including 1.25 hours logged for a cancelled job that was mostly queue waiting.

_E-0036 executed by claude. Codex audit: PASSED after 2 round(s); compute 0.375 GPU-h (measured). Interpretation happens in S8._

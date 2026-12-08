**What changed.** Nothing new this round. The reported crash was already fixed before the full run, so the E-0040 (batch gain at deployment memory caps) results stand as reported.

**What was run.** No new run. I confirmed that the crash came from the sanity-test printout failing to write a NumPy true/false value as text. The fix was already in the script that produced the full replay of 199 Llama-3.1-8B and 200 Qwen3-8B rounds.

**Result.** Unchanged. The decision is withheld because the Llama target at 5.762 GiB is already in the starting rows. Joint cap gain missed two targets and tied the fastest comparator in the third, with a lead of 0 evaluations.

**Checks.** The full replay finished with exit code 0 and all sanity and input checks passed. The engine's file check passes.

**Caveats.** There is one trajectory per model and no repeat runs. Deviations are as listed in the report.

_E-0040 executed by claude. Codex audit: PASSED after 2 round(s); compute 0 GPU-h (measured). Interpretation happens in S8._

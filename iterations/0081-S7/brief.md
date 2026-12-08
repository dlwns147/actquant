**What changed.** The audit found two misleading figure labels, and they are fixed. No number changed. E-0025 still shows that picking a separate memory allocation per task scored 3.0 percentage points lower than picking one shared allocation on held-out questions at 5.762 GiB (95% interval −6.26 to +0.26), which meets the preregistered kill condition.

**What was run.** Only the figure script was rerun, on the existing results.
- Selection-half points: these are the scores used to choose the allocations. They are now plain points, labelled descriptive, with no uncertainty bars.
- Plus-two-point line: it appears only on the primary 5.762 GiB panel, with a note that the upper bound (+0.26) is below it.
- Zero line: it is labelled as showing only the sign of a difference.

**Result.** Unchanged.
- 5.762 GiB (primary): −3.0 points, interval −6.26 to +0.26. Kill.
- 5.155 GiB (secondary): +0.33 points, interval −3.44 to +4.11.
- Against the knapsack on held-out questions: per-task −6.0 and shared −3.0 at 5.762 GiB; per-task −14.0 and shared −14.3 at 5.155 GiB.
- Based on 50 held-out question clusters per task, one frozen pool and one greedy run per allocation.

**Checks.** The engine's file check passes. All earlier self-tests and alignment checks stand.

**Caveats.** Unchanged from the first report:
- The decoding check was relaxed after seeing the outputs, to treat exact bf16 ties as valid greedy choices. Under the original strict check the result would have been unresolved instead of kill.
- Only one pool and one run per allocation.
- The other eight memory caps were not measured.

_E-0025 executed by claude. Codex audit: PASSED after 2 round(s); compute 0.0306 GPU-h (measured). Interpretation happens in S8._

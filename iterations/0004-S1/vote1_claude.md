Vote: move the main thread to S3 (Hypothesis) to propose new search metrics and methods, rather than running the locked E-0007 archive audit (S7).

- **What the directive requires.** The PI's newest directive (2026-12-03) says that before any more diagnostics, the next S2/S3 answer must propose at least three competing search metrics or search methods. Each must be mathematically derived from a stated model of how weight, KV-cache or pruning error reaches a scored decision. Each needs a falsifier and a minimal GPU proof of concept on fresh items, and each gets its own thread. Six threads are open now, and all of them study the verdict or a mechanism; none proposes a metric or method, which is the charter goal.
- **What E-0007 is.** E-0007 is the locked, CPU-only archive audit. It tests C-0029 (some of E-0001's PopQA exclusions are wrong because exposure was inferred from reconstructed prompts, not witnessed in run prompts) and C-0022 (at least one required task has no fresh question clusters left). S7 would be a valid vote because the preregistration is locked, but it is another diagnostic.
- **Why C-0022 can be parked.** The PI answered the Charter section 7 question: the prospective verdict uses the "fresh six-task" panel, and families with no fresh items are reported only on the historical panel. A certificate that a task is exhausted therefore no longer changes the verdict design.
- **What stays.** C-0029 is a cheap audit and E-0007 stays locked, so it can run later at low priority. C-0014 (what effect the prospective joint verdict can resolve against both the knapsack and grid baselines) stays open.

```vote
next: S3
focus: [C-0014, C-0029]
reason: "Per the PI's 2026-12-03 directive, stop adding diagnostics and propose at least three competing, derived search metrics or methods, each with a falsifier and a minimal GPU proof of concept on fresh items. Park C-0022 (some required task has no fresh items), because the PI's fresh six-task verdict decision makes certifying exhaustion unnecessary. The E-0007 archive audit stays locked to run later at low priority."
est_cost_gpu_h: 0
unresolved_fatal: []
kill: []
park: [C-0022]
kill_direction: false
exploration_exception: false
calibration_passed: null
split: []
priority: high
escalate: false
escalate_reason: ""
```
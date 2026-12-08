Every thread now is a diagnostic. The PI's 2026-12-03 directive says the next work must propose new search metrics and methods, and those threads should outrank diagnostics. So I raise `main` to high, because it is the thread that has to produce them. I keep the cheap zero-GPU diagnostics (T01, T03) at low priority. T02 and T04 should wait. T02's question is answered as a side output of T01's held-out test. T04 is a calibration diagnostic with no locked design, and it would compete with the metric work. I pause T05 because its registered three-seed design needs about 93–144 GPU-hours, which is over the 64 GPU-hour limit per experiment. I pause T06 because the PI ruled that C-0034 (lower key bits predict retrieval loss) is a monotone heuristic. It must be restated as a derived quantity or dropped before more work on it.

```queue
threads:
  - id: main
    priority: high
    action: keep
    reason: "The PI's 2026-12-03 directive requires at least three new, mathematically derived search metrics or search methods split into their own threads, and only the main thread can produce them; no current thread addresses the charter goal directly."
  - id: T01
    priority: low
    action: keep
    reason: "The class-preference offset test for the knapsack's TREC coarse gain is a cheap analysis of stored scores (zero to about three GPU-hours), so it can finish, but it is a diagnostic that the PI ranked below new metric and method work."
  - id: T02
    priority: low
    action: pause
    reason: "Whether compression improves within-pair question ordering on TREC coarse is measured directly by T01's held-out offset test, which reports ordering changes, so T02 should wait for that result rather than duplicate it."
  - id: T03
    priority: low
    action: keep
    reason: "Re-sampling archived scores by query cluster costs zero GPU-hours and tells us whether the 0.87-point lower-budget advantage of the knapsack over the prose-fidelity pick is real, which affects how every later verdict is read."
  - id: T04
    priority: low
    action: pause
    reason: "The calibration-draw diagnostic has no locked design yet and would need new GPU searches, so under the PI's directive it should wait until the new metric and method threads are running."
  - id: T05
    priority: low
    action: pause
    reason: "The registered three-seed search comparison needs roughly 93 to 144 GPU-hours before benchmarking, above the 64 GPU-hour per-experiment limit, and it is a diagnostic that the PI ranked below new metric and method work."
  - id: T06
    priority: low
    action: pause
    reason: "The PI ruled that 'lower key bits predict retrieval loss' is a monotone heuristic that must be restated as a derived quantity or dropped, so the thread should not run its analysis until the main thread restates or drops it."
```
I read the charter, the PI directives and `threads.yaml`. The PI's 2026-12-03 directive decides most of this. All six threads are diagnostics, while the charter's goal is new search metrics and methods. The PI said those should come first, diagnostics T01–T04 should get lower priority, and C-0034 must be restated as a derived quantity or dropped.

- **main → high.** It is the only thread that can create the search-metric and search-method threads the PI now requires.
- **T01, T03 → low, keep.** Both are cheap, nearly finished checks on archived data (about 3 GPU-hours and 0 GPU-hours) that are already locked.
- **T02, T04 → low, pause.** Neither has started. Both are diagnostics that should wait for the T01 result (T02) and for the new metric threads (T04).
- **T05 → low, pause.** Its locked 3-seed design needs about 93–144 GPU-hours, which is over the 64 GPU-hour limit per experiment.
- **T06 → low, keep.** E-0005 is a CPU-only test that has already been preregistered, so finishing it is nearly free. C-0034 still has to be restated as a derived quantity, as the PI requires.

```queue
threads:
  - id: main
    priority: high
    action: keep
    reason: "The PI directive requires at least three mathematically derived search metrics or methods split into threads, and only the main thread can produce them, which is the charter's actual goal."
  - id: T01
    priority: low
    action: keep
    reason: "This diagnostic of a constant class-preference offset is cheap (zero to about three GPU-hours) and already locked, but the PI ranked diagnostics below metric and method work."
  - id: T02
    priority: low
    action: pause
    reason: "This class-ordering diagnostic has not started and is the complementary explanation to T01, so it should wait for T01's offset result rather than use slots now."
  - id: T03
    priority: low
    action: keep
    reason: "Re-drawing archived intervals by query costs zero GPU-hours and is already designed, so finishing it is nearly free, though it is a diagnostic and not a new metric."
  - id: T04
    priority: low
    action: pause
    reason: "This calibration-sensitivity diagnostic has not started and matters most once new metric threads exist whose calibration it would inform, so it should wait."
  - id: T05
    priority: low
    action: pause
    reason: "The registered three-seed search replication needs roughly 93 to 144 GPU-hours, above the 64 GPU-hour per-experiment limit, so it should wait for a cheaper redesign."
  - id: T06
    priority: low
    action: keep
    reason: "The locked key-versus-weight precision audit costs zero GPU-hours and can finish, but the PI judged its claim a monotone heuristic that must be restated as a derived metric or dropped."
```
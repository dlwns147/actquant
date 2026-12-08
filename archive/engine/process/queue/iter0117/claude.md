Queue review: no thread changes status. The two threads aimed at a new search method or metric (T16, T17) go to high priority. I judged this from `threads.yaml` progress counts and the PI directives in `process/directives.md`. I did not open `CHARTER.md`, the claims ledger or the experiment folders.

- **Raised to high:** The 2026-12-03 and 2026-12-04 directives make new search metrics and methods the top priority. T16 (search method) has the PI's reading of E-0034, which says the search's productive proposals cluster near high-scoring incumbents. That gives it a concrete next design. T17 (search metric) has one iteration and fresh results from the failed metric PoCs (E-0011, E-0012) to build on.
- **Kept at normal:** T13, T15 and T19 all show recent progress. T13 and T15 are both tied to the active search-limits work, and T19 covers length transfer, which the charter requires.
- **Kept at low:** T18 (pruning coupling) is productive but not on the main metric/method line. T14 is already done and set to low by directive.
- **Paused threads (T02, T04, T05):** These are low-priority diagnostics with no concrete next step from new results. They stay paused rather than resumed.
- **Not stopped:** T02, T04 and T05 cost nothing while paused, and the ledger can't yet say whether they are duplicates.
- **Main:** It stays at normal. Each S2 scan must still split at least four independent metric or method gaps into threads.

```queue
threads:
  - id: main
    priority: normal
    action: keep
    reason: "The scout must keep splitting at least four independent search-metric or search-method gaps into their own threads, as the PI directed on 2026-12-04."
  - id: T02
    priority: low
    action: pause
    reason: "This class-discrimination diagnostic is not a search metric or method, and its experiment was cancelled, so it should stay paused."
  - id: T04
    priority: low
    action: pause
    reason: "The calibration-draw diagnostic has no new result giving it a concrete next step, so it stays paused behind the metric and method threads."
  - id: T05
    priority: low
    action: pause
    reason: "The search-seed near-tie diagnostic is subsumed by the search-method work in T13 and T16, so it stays paused."
  - id: T13
    priority: normal
    action: keep
    reason: "It has run 11 iterations and still produces claims, and it holds the cost-matched question about what limits fixed-cost joint search."
  - id: T15
    priority: normal
    action: keep
    reason: "The shared-key-scale thread produced new claims in each of its last two iterations and feeds the allocation-ranking theory behind new metrics."
  - id: T16
    priority: high
    action: keep
    reason: "It targets a search-method gap, and the E-0034 reading, where coverage is worse than chance and proposals concentrate near incumbents, gives a cheap derived next design."
  - id: T17
    priority: high
    action: keep
    reason: "It targets the search-metric gap that the charter and PI directives name as the main goal, and the refuted metric PoCs (E-0011, E-0012) leave a clear opening for a derived replacement."
  - id: T18
    priority: low
    action: keep
    reason: "Pruning coupling is productive but secondary to the metric and method threads, so it should use only spare slots."
  - id: T19
    priority: normal
    action: keep
    reason: "The charter requires one procedure across lengths, and this thread still has open work, though its latest iteration made little progress."
```
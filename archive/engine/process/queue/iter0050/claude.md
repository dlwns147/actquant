Eleven threads need no change. I propose pausing T05 and raising T12 to high priority. This is from the thread table only, so the PI-facing reasons rest on progress counts, not on re-reading each thread's evidence.

- **T07** (small pool plus noise hides winners) stays high. Its experiment E-0020 is waiting in the inbox, and the result bears on how the knapsack comparisons are read.
- **T12** (grid comparator exceeds its memory cap) goes up to high. It has run 0 iterations. The grid baseline is over its cap at all ten budgets, and it has to be re-picked under an exact cap before the final test. The recompute is cheap and runs on CPU.
- **T10** (error projected onto answer-discriminating directions) stays normal. Its recent progress is rising, with 1, then 7, then 10 claims changed.
- **T09** (compression corrects FP16 reference errors) stays normal. It is active, and its one iteration changed 3 claims.
- **T05** (search seeds select distinct near-ties) is paused. It has had no progress since iteration 21, only one claim changed, and low priority, so it shouldn't use slots now.
- **main** stays at normal. It is still finding gaps, and its 3, 4, 4 progress counts are healthy.
- **T01, T03 and T11** are finished, and **T06 and T08** are already stopped, so I keep them as they are.
- **T02 and T04** stay paused. Nothing in the data gives either a new concrete next step.

```queue
threads:
  - id: main
    priority: normal
    action: keep
    reason: "The scout thread is still producing new gaps, with 3 to 4 claims changed per iteration, so it should keep running at normal priority."
  - id: T01
    priority: low
    action: keep
    reason: "This thread is already finished, so nothing changes."
  - id: T02
    priority: low
    action: keep
    reason: "It stays paused, because no new result gives it a concrete next step."
  - id: T03
    priority: low
    action: keep
    reason: "This thread is already finished, so nothing changes."
  - id: T04
    priority: low
    action: keep
    reason: "It stays paused, because no new result gives it a concrete next step."
  - id: T05
    priority: low
    action: pause
    reason: "It has made no progress since iteration 21 and only changed one claim in two iterations, so slots should go to higher-value threads."
  - id: T06
    priority: low
    action: keep
    reason: "This thread is already stopped, so nothing changes."
  - id: T07
    priority: high
    action: keep
    reason: "Its experiment E-0020 is waiting in the inbox, and the result affects how the knapsack comparisons are read."
  - id: T08
    priority: normal
    action: keep
    reason: "This thread is already stopped, so nothing changes."
  - id: T09
    priority: normal
    action: keep
    reason: "It is active and its one iteration so far changed 3 claims, so it keeps its slot at normal priority."
  - id: T10
    priority: normal
    action: keep
    reason: "Progress is rising, with 1, then 7, then 10 claims changed, so it should continue at normal priority."
  - id: T11
    priority: low
    action: keep
    reason: "This thread is already finished, so nothing changes."
  - id: T12
    priority: high
    action: keep
    reason: "The grid baseline exceeds its memory cap at all ten budgets and must be re-picked under an exact cap before the final test, which is a cheap CPU recompute that blocks other comparisons."
```
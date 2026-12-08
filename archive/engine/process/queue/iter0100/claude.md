I've read the thread list and have enough to decide, so I'm writing the queue review now.

**Summary.** Seven threads are active (T13–T19) and three more are paused at low priority (T02, T04, T05). T13, T15, T16, T17, T18 and T19 each produced new claims or preregistered experiments recently, so I'm leaving them at their current priority. T14 (redundant evidence) keeps its low priority. The five experiments already running (E-0027, E-0028, E-0030, E-0032, E-0034) take most of the compute slots, so I'm not raising anything to high. The paused T02, T04 and T05 have no new results that would justify resuming them. The done and stopped threads need no change.

```queue
threads:
  - id: main
    priority: normal
    action: keep
    reason: "The scout thread keeps finding gaps, and its recent iterations still produced new claims."
  - id: T01
    priority: low
    action: keep
    reason: "This thread is already finished and needs no change."
  - id: T02
    priority: low
    action: keep
    reason: "The thread stays paused because nothing new gives its diagnostic a concrete next step."
  - id: T03
    priority: low
    action: keep
    reason: "This thread is already finished and needs no change."
  - id: T04
    priority: low
    action: keep
    reason: "The thread stays paused because its experiment is expensive and no result has made it more urgent."
  - id: T05
    priority: low
    action: keep
    reason: "The thread stays paused because no new evidence makes the seed near-tie question more urgent."
  - id: T06
    priority: low
    action: keep
    reason: "This thread is already stopped and needs no change."
  - id: T07
    priority: low
    action: keep
    reason: "This thread is already finished and needs no change."
  - id: T08
    priority: normal
    action: keep
    reason: "This thread is already stopped and needs no change."
  - id: T09
    priority: normal
    action: keep
    reason: "This thread is already finished and needs no change."
  - id: T10
    priority: normal
    action: keep
    reason: "This thread is already finished and needs no change."
  - id: T11
    priority: low
    action: keep
    reason: "This thread is already finished and needs no change."
  - id: T12
    priority: normal
    action: keep
    reason: "This thread is already finished and needs no change."
  - id: T13
    priority: normal
    action: keep
    reason: "It has made steady progress over seven iterations on what limits fixed-cost search, and an experiment is running."
  - id: T14
    priority: low
    action: keep
    reason: "It is still producing claims, but its question about redundant evidence is less central than the search-method and metric gaps."
  - id: T15
    priority: normal
    action: keep
    reason: "It produced three new claims in each of its last two iterations."
  - id: T16
    priority: normal
    action: keep
    reason: "Its latest iteration produced two new claims after one quiet iteration, and its search-efficiency question is central."
  - id: T17
    priority: normal
    action: keep
    reason: "It is young but already produced claims, and the question of whether the search metric matches decision-level outcomes could change other threads."
  - id: T18
    priority: normal
    action: keep
    reason: "It has just reached the preregistration stage after three new claims, so it should keep moving."
  - id: T19
    priority: normal
    action: keep
    reason: "It is at the design stage, and its latest iteration produced no new claims, but it has no reason to pause yet."
```
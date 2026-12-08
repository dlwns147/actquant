The queue is stable, so I propose no changes. I haven't read `RESEARCH.md`, `HISTORY.md` or the claims ledger. Every decision below rests on the thread summaries in `threads.yaml`.

- **Active:** T07 (E-0022, about 26–34 GPU-hours) is the only thread running a decisive experiment. T13 is a zero-GPU planning calculation. Both keep their current priority.
- **Paused (T02, T04, T05):** these are low-priority diagnostics with no new result that gives them a concrete next step. T04 would cost about 26–42 GPU-hours. About 1490 GPU-hours remain, so budget is not the constraint. The rest of the work is in T07 and T13, which compete for the same GPU slots. I don't stop them, because nothing shows they are answered elsewhere or duplicates.
- **Already ended (T01, T03, T09–T12 done; T06, T08 stopped):** nothing to change. The earlier pause and resume decisions were made on evidence I haven't re-checked here.

```queue
threads:
  - id: main
    priority: normal
    action: keep
    reason: "The scout thread keeps calibrating and looking for new gaps, and its recent iterations each added several claims."
  - id: T01
    priority: low
    action: keep
    reason: "This thread is already finished, and no new evidence justifies reopening it."
  - id: T02
    priority: low
    action: keep
    reason: "This low-priority diagnostic stays paused because nothing new gives it a concrete next step while GPU slots go to higher-priority work."
  - id: T03
    priority: low
    action: keep
    reason: "This thread is already finished, since repeated questions were tested and ruled out as a concern."
  - id: T04
    priority: low
    action: keep
    reason: "It stays paused because the calibration-draw test costs about 26 to 42 GPU-hours and has no new reason to run ahead of the active threads."
  - id: T05
    priority: low
    action: keep
    reason: "It stays paused because the seed-replay check failed and no cheaper next step has appeared."
  - id: T06
    priority: low
    action: keep
    reason: "This thread is already stopped, and nothing new changes that."
  - id: T07
    priority: high
    action: keep
    reason: "Its running experiment E-0022 could confirm or kill the small-pool-plus-noise explanation at a moderate GPU cost, so it should keep first claim on GPU slots."
  - id: T08
    priority: normal
    action: keep
    reason: "This thread is already stopped after its audit failed, and nothing new justifies resuming it."
  - id: T09
    priority: normal
    action: keep
    reason: "This thread is already finished, since the archive test of FP16 error correction was parked as unresolved."
  - id: T10
    priority: normal
    action: keep
    reason: "This thread is already finished, since the error-direction idea was refuted on prose."
  - id: T11
    priority: low
    action: keep
    reason: "This thread is already finished, since answer agreement under shuffling was ruled out as a search metric."
  - id: T12
    priority: normal
    action: keep
    reason: "This thread is already finished, and its paired grid-versus-knapsack intervals feed the planning in T13."
  - id: T13
    priority: normal
    action: keep
    reason: "Its zero-GPU sample-size calculation is cheap and sets the precision needed for the future method trial, so it should continue at its current priority."
```
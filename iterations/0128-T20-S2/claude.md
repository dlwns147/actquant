## Summary

I scanned for new problems from thread T20 (shared value errors and allocation ranking). I found **no new research gap**, so I am returning zero gaps. T20's own question (C-0136, whether four query heads sharing one cached value row make per-head screening discard better allocations) is parked. The audited zero-GPU trace E-0042 found no per-head value screen in any past search, so none could have changed an allocation (C-0142, supported pending gate). I read the ledger index, the graveyard summaries, the 189 logged searches, the T20 write-up, the directives and the recent decisions. I ran no new web searches, and nothing below cites a new paper. Confidence that zero gaps is right: moderate. Every idea I could generate was already in the ledger or graveyard, or fell outside the charter.

## Analysis

The scan lens was assumption mining; Run info gave none. I asked what the allocation search and the allocation metrics implicitly assume, and I checked each answer against the project record.

| Candidate | Why it fails the gap floor | Nearest earlier work |
|---|---|---|
| Per-head value-error screen or joint-head value pricing | No past search applied a per-head screen, so the answer cannot change any decision [OBS:E-0042]. | C-0136, C-0141 (both parked), C-0142, C-0143 |
| The fixed 128-token full-precision residual window and 8-token sink as searched axes | They are fixed memory-accounting constants. Searching them is a search-space change, and the PI said not to raise a space pivot on the E-0022 evidence alone (directive of 12-04 11:55). Tuning them would also be the hand-tuned-constant heuristic the charter excludes. [INFER] | The grid cap bug (C-0073) shows the accounting matters, but it is a comparator fix, not a research question. |
| Why the knapsack beats FP16 on TREC coarse (class-preference offset or class-pair ordering) | These are follow-ups on our own finding, and their answers matter only for our verdict. The questions are already open in other threads. | C-0008, C-0020, C-0024, C-0025, C-0026 |
| Cross-axis error interaction between weights and KV (additivity or decomposition) | The charter puts additivity and decomposition analyses out of scope. | Graveyard: additivity regime at length; H3 additive single-module price |
| Decision-margin or Bayes-risk reading of error | It re-derives metrics the graveyard already holds. | Graveyard: margin crossing C and Bayes risk, margin shift, EVR |
| Nested-budget paths across the ten budgets | The search already covers this, and the one-edit repair from a larger cap already exists. | C-0140, C-0139 and the nested-budget literature searches |
| Search efficiency and exploitation structure | Thread T16 owns it, and the PI directive points it at the archive's exploitation structure. | C-0114, C-0120, C-0126, C-0128, C-0132, C-0133 |
| Search-metric gap at decision level, pruning coupling, length transfer | Threads T17, T18 and T19 own them. | C-0115, C-0116, C-0117 |

**Ranking.** There are no gaps to rank.

**Why not a padded list.** The directive that every main scan splits at least four gaps applies to the main thread's scout scan, not to a parked sub-thread. The common rules say a target with nothing new gets one line saying so. Four weak gaps would only reopen settled questions.

**Support for the zero-gap answer.** Support is the ledger itself: reasoning only, no new experiment [INFER]. A refuting observation would be a candidate that passes the floor (closest work, open difference, who acts) and is not already a claim or graveyard entry.

## Open questions

- **Backend caveat on C-0142.** The bo3 run was traced against a later source snapshot (the archive was Bayesian-optimization stage 3). If that code differed, a per-head screen could still have existed. The cheapest check is a read of the run's recorded spec, at zero GPU-hours.
- **Revive condition for C-0141.** Revive it only if a new search method adopts per-head value options. Then the independent-head versus joint-head comparison would have a decision to change.
- **Parking-lot item.** A search-space question (making the full-precision window or sink length a searched variable) belongs to the human-level pivot decision, not to this scan.

No claim, reference, matrix, graveyard or search lines are added. The ledger already reflects this thread's state.

~~~brief
**What changed.** Nothing new: we re-checked the value-sharing question and found no further problem worth its own thread.
**Question.** After the audited trace showed that no past search screened value-cache precision per head, does this thread still hold an open problem that outsiders would care about, or does a neighbouring one exist?
**Result.** No. The shared-value-error question (C-0136, whether four query heads sharing one cached value row make per-head screening discard better allocations) stays parked. No past allocation choice could have been affected, as the audited trace E-0042 (C-0142) showed. Every other candidate was already a ledger claim, a graveyard item, another thread's topic (search efficiency, decision-level metrics, pruning coupling, length transfer), or outside the charter (additivity analyses, hand-set constants, search-space changes).
**Why we think so.** This rests on reading the ledger, the graveyard and the earlier literature searches. It is reasoning only, with no new experiment and no new search. The one caveat is that the trace used a later code snapshot for one archive.
**What would prove it wrong.** A candidate that names its closest published work, what that work leaves open, and who would act on the answer, and that is not already in the ledger or graveyard.
**Disagreements.** None; this answer was written by one model, and the other model sees it only at the gate.
**Next.** Close this thread and return to the main scout. The cost is 0 GPU-hours.
~~~

## Vote

This thread has no open problem, no live hypothesis and no queued experiment of its own. The other threads run the open metric and method questions. The only guard is that STOP is meant for a supported solution. I still prefer it to looping T20 through S2 again, since this thread has nothing left to find.

```vote
next: STOP
focus: [C-0136]
reason: "This thread's question (whether shared value errors in the four query heads that share one cached value row make per-head screening discard better allocations) is parked, because the audited trace showed no past search used a per-head value screen. The scan found no new gap, so the thread should end and the main scout should continue finding metric and method gaps."
est_cost_gpu_h: 0
unresolved_fatal: []
kill: []
park: []
kill_direction: false
exploration_exception: false
calibration_passed: null
split: []
priority: low
escalate: false
escalate_reason: ""
```
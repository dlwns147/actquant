## Summary

This is the final answer for thread T20 (shared value errors and allocation ranking). I am still returning **zero new gaps**. C-0136 (whether four query heads sharing one cached value row make per-head screening discard better allocations) and C-0141 (whether a joint-head value screen beats an independent-head screen at equal memory) stay parked. I accept both of the reviewer's major issues. The closure record now lists E-0043 as outstanding, and the zero-gap conclusion is scoped to the project's own search paths. I ran no new searches. I only confirmed that three papers the reviewer cited exist, by fetching their arXiv pages. My confidence that zero gaps is right is moderate, and it rests on reasoning only.

## Analysis

The lens was assumption mining. I asked what the allocation search and the allocation metrics implicitly assume, and checked each answer against the ledger, the graveyard and the earlier searches.

**What the project's own record shows.** E-0042 was an audited, zero-GPU trace of seven code and archive paths. It found no per-head value screen in any non-knapsack search path. All 10,520 bo3 entries (the Bayesian-optimization archive behind the s0le pick), 5,196 rescored-pool entries and 9,767 stage-1 entries carry 36 per-layer value entries and no per-head field. The per-head Fisher routing term is empty or disabled in every recorded run spec (C-0142, C-0143). [OBS:E-0042] The caveat remains. The bo3 run (11-14) was traced against a later source snapshot (11-30), so for that archive the conclusion rests on archive contents rather than on the code that produced them. [INFER]

**Scope of that finding.** C-0142 covers the project's own past searches. It says nothing about whether outside allocator designers face the question. The reviewer reports that *Coordinated Mixed-Precision KV Cache Quantization for Efficient LLM-based Multi-agent Systems* averages squared local error bounds over query heads before assigning layer bit widths, and that its Appendix E distinguishes that average from error after the heads are combined. I confirmed the paper exists but did not read that appendix. The page I fetched describes a local attention-error bound and joint agent-layer bit-width allocation, and it does not mention head averaging. So the head-averaging detail is the reviewer's reading, not something I verified. [FACT:arXiv:2611.10096] *Tailoring the Quantization Space for 1-Bit KV Cache Compression* (TaSQ) derives a projected value-error criterion within a head, and *CoKV: Optimizing KV Cache Allocation via Cooperative Game* models cooperation among heads for token retention. Both papers exist as titled. [FACT:arXiv:2610.03027] [FACT:arXiv:2502.17501]

**Why this is still not a gap for us.** A gap needs a closest work, an open difference and a party who would act. The open difference here is real and can be stated. It is whether combining the heads' projected responses to a shared value error changes a layer-wise allocator's choice and improves complete-answer accuracy at the same byte budget. No search in this project uses such a screen or plans to search per-head value options. The decision it would inform therefore belongs to external allocator designers, not to this project's CHARTER goal of a better search metric or method. It is also already held as parked claims C-0136 and C-0141. Opening a duplicate thread would add nothing. [INFER]

| Candidate | Why it is not a gap | Nearest earlier work |
|---|---|---|
| Per-head value-error screen or joint-head value pricing | No project search used a per-head screen. The external precedent is layer-wise, and the question is already parked. | C-0136, C-0141, C-0142, C-0143 |
| Fixed 128-token full-precision residual window and 8-token sink as searched axes | This is a search-space change, which the PI directive of 12-04 11:55 reserves for a human pivot decision. Tuning them is also the hand-tuned-constant heuristic the charter excludes. The reviewer's search found direct prior work on residual-window length: *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache* ablates it. [FACT:arXiv:2402.02750] | C-0073 |
| Why the knapsack beats FP16 on TREC coarse | This is a follow-up on our own finding, already open in other threads. | C-0008, C-0020, C-0024, C-0025, C-0026 |
| Cross-axis weight–KV error interaction | Additivity and decomposition analyses are out of scope. | Graveyard: additivity entries |
| Decision-margin or Bayes-risk reading of error | The graveyard already holds it. | Graveyard: margin crossing, Bayes risk, EVR |
| Nested-budget paths | Already covered. | C-0139, C-0140 |
| Search efficiency, decision-level metric, pruning coupling, length transfer | Other threads own them. | T16, T17, T18, T19 (C-0114, C-0115, C-0116, C-0117) |

**Ranking.** There are no gaps to rank.

**Outstanding experiment.** E-0043 (the matched-memory comparison of independent-head and joint value screens, for C-0141 and C-0136) is still listed as running for this thread. Its preregistration made the run conditional on E-0042 finding a per-head screen or being unable to verify that premise, and E-0042 found none. Running experiments are never cancelled, so I leave it undisturbed. Any outputs it produces are diagnostic only and give no basis to promote C-0136 or C-0141 beyond parked. If a future search adopts per-head value options, C-0141 can be revived. Before spending GPU time on answer scoring, first replay that search's admission rule on a frozen feasible pool and identify an admissible configuration whose admission changes. [INFER]

## Open questions

- **E-0043 outputs.** Whether the engine will cancel the run or let it finish is unknown. The cheapest check is its progress file, at zero GPU-hours.
- **Backend caveat on C-0142.** A read of the bo3 run's recorded spec would close the code-version gap, at zero GPU-hours.
- **Parking lot.** Making the full-precision window or sink length a searched variable is a search-space question for the human-level pivot decision, not this scan.

No claim, reference, matrix, graveyard or search lines are added. The reviewer's search lines are already recorded by the engine.

```response
- id: I1
  issue: "The closure vote said the thread has no experiment of its own, but the run snapshot lists E-0043 (matched-memory independent-head versus joint value screen comparison) as running and pending for this thread."
  decision: accept
  reason: "The reviewer is right that the snapshot shows E-0043 outstanding, and running experiments are never cancelled. A thread-local STOP is still allowed while the main scout continues, and E-0043's outputs cannot promote the parked claims because E-0042 found no per-head screen."
  changed: "Final Analysis section 'Outstanding experiment' and the vote reason now record E-0043 as outstanding and diagnostic-only; C-0136 and C-0141 stay parked, and no claim lines were changed."
- id: I2
  issue: "The draft generalized from the project's historical trace to external relevance, although CoMixKV averages per-query-head error bounds for layer-wise bit-width decisions."
  decision: accept
  reason: "The trace covers only this project's search paths, and an external layer-wise precedent does exist. I confirmed the three cited papers exist, but I could not confirm the head-averaging detail from the CoMixKV page I fetched, so I attribute it to the reviewer. The scoped conclusion is more accurate and still gives no new gap, because the open difference is already held as the parked claims C-0136 and C-0141."
  changed: "Final Analysis now scopes C-0142 to the traced project paths, cites arXiv:2611.10096, arXiv:2610.03027 and arXiv:2502.17501, and adds the replay-first revive condition for C-0141; no new claim was added."
```

~~~brief
**What changed.** Nothing new: the value-sharing question (C-0136, whether four query heads sharing one cached value row make per-head screening discard better allocations) stays parked, and its closure is now stated more carefully.
**Question.** After an audited trace found no per-head value screen in any past search, does this thread still hold a problem that outsiders would care about, or does a neighbouring one exist?
**Result.** No new problem. The audited trace (E-0042) shows no past search in this project could have been affected by per-head value screening. Outside work does score value error per layer or per head, for example papers on multi-agent KV bit allocation and 1-bit KV quantization. Whether combining heads' value errors changes a real allocator's choice is open, but no search here uses such a screen. The comparison experiment E-0043 (independent-head versus joint screens at equal memory) is still running. Its results are diagnostic only and cannot reopen the question. Every other candidate was already in the ledger, belonged to another thread, or was out of scope.
**Why we think so.** Reasoning from the ledger plus the audited trace for the project's own paths. I fetched three outside papers to confirm they exist, but I did not verify the head-averaging detail in one of them, which comes from the other model's reading. This is not an experiment. One caveat: the trace used a later code snapshot for one archive.
**What would prove it wrong.** A candidate that names its closest published work, what that work leaves open and who would act, and that is not already in the ledger or graveyard. A future search that adopts per-head value options would also reopen it.
**Disagreements.** None remain: I accepted both of the other model's issues.
**Next.** End this thread and return to the main scout. The only outstanding item is E-0043, which is already running. The cost is 0 additional GPU-hours.
~~~

## Vote

This thread has no open problem and no live hypothesis. Its only experiment, E-0043, is running and diagnostic, and it cannot change the parked status. The other threads cover the open metric and method questions. I prefer a thread-local STOP to looping T20 through S2 again.

```vote
next: STOP
focus: [C-0136]
reason: "This thread's question (whether four query heads sharing one cached value row make per-head value screening discard better allocations) is parked, because the audited trace showed no past search used a per-head value screen. The scan found no new gap, so the thread should end and the main scout should continue; the already-running comparison E-0043 stays outstanding and its results are diagnostic only."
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
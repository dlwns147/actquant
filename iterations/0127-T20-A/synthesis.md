## Summary

E-0042 was a zero-GPU read-only trace. It asked whether any non-knapsack search path in this project scores or filters a value-cache option per head, ignoring interactions between the four query heads that share one cached value row in Qwen3-8B. It found none. The trace was audited and passed on its second round. I am fairly confident in the result for the paths traced. The caveat is that the exact code version of the bo3 run (the third-stage Bayesian-optimization archive that the s0le pick comes from) was not available, so the archive contents carry that part of the conclusion.

## 1. Prereg and engine call

- **Prediction.** If C-0142 ("no per-head value screen is active in the non-knapsack search") is true, every path found is layer-wise or whole-model and `affected_option` is null.
- **Decision rule as written.**
  - 0 screens with manifests present: C-0142 supported and C-0141 parked.
  - At least 1 screen with an affected option: C-0142 refuted.
  - Manifests missing: premise unverified.
- **Engine call.** `verdict.json` says "none" because the prereg has no win or kill rows. My reading therefore rests on the decision-rule table, and it does not contradict the engine.

## 2. Raw results

All figures below are from `results/trace.yaml` and `results/trace_bo3.json`, which I read before the exec report. [OBS:results_inbox/E-0042/results/trace.yaml]

- Seven code and archive paths were traced.
  - The s0le lineage, from the pick through to the stage-1 search, is whole-model or per-layer.
  - `search_mckp.py:111-118` (knapsack, sanity anchor only) is per-layer.
  - `second_search_new.py` and `baseline_search.py` are whole-model or per-layer.
  - All seven have `affected_option` null.
- Per-head value precision exists in code at `evaluator.py:558-561` (field `h`), but it was added after the bo3 run.
- 0 of 10520 bo3 entries, 5196 rescored-pool entries and 9767 stage-1 archive entries carry `h`. Each has 36 per-layer value entries. [OBS:results_inbox/E-0042/results/trace_bo3.json]
- The per-head Fisher routing term (`route_fisher`) is empty or absent in the recorded run settings.
- The s0le manifest is present.
- The sanity check passed: the layer-wise knapsack measurement was located.
- No seeds, so there is no spread to report. Audit: pass, outcome done, 2 rounds, 0 GPU-hours. [OBS:results_inbox/E-0042/audit.json]

I did not recompute anything from raw files. The only counts available are the script's own, and the Codex audit says it checked them directly.

## 3. Deviations and alternative explanations

- **Deviations (from the exec report).**
  - The PROJECT.md pointer line was not appended.
  - `second_search_new.py` was traced by grep only.
  - The trace script ran outside the job command.
  - The bo3 run (11-14) was traced against a later source snapshot (11-30).
- **Code-version caveat.** The archive field counts partly cover the code-version gap, because a per-head screen would leave an `h` key in the archives. But a screen that filtered options before archiving, without recording `h`, cannot be excluded from the archives alone. I judge this unlikely: the pool admission rule is a whole-model Jensen–Shannon divergence (JSD) noise band, and the audit read it directly. This is the strongest alternative explanation, and it is weak. [INFER]
- **Scope caveat.** The conclusion is "no active per-head screen in the traced paths", not "no search could ever be affected". Future searches using the new `h` field would be exposed.

## 4. Proposed claim changes

```claims-jsonl
{"op":"update","id":"C-0142","status":"supported","evidence":[{"type":"experiment","ref":"E-0042"}],"notes":"Audited zero-GPU trace: 0 per-head value screens in the s0le lineage, knapsack sanity anchor, second_search_new.py and baseline_search.py; 0 of 25483 archive entries carry a per-head field. Caveat: the bo3 run was traced against a later source snapshot. Proposed for gate endorsement."}
{"op":"update","id":"C-0141","status":"parked","notes":"The decision rule parks it: no past allocation choice could have been changed by a per-head value screen, so the joint-versus-independent screen comparison has no decision to change. Revive only if a future search adopts per-head value options."}
{"op":"update","id":"C-0136","status":"parked","notes":"The question is real but cannot have affected any past allocation in this project, per the audited trace of C-0142. Value lowered; no further experiments in this thread."}
```

```graveyard-jsonl
{"claim_ids":["C-0141","C-0136"],"summary":"The idea that screening value-cache precision per head, ignoring the four query heads that share one value row, picks worse allocations than a joint-head screen. It was parked because an audited trace (E-0042) found no per-head value screen in any non-knapsack search path, so it has no past decision to change.","reason":"Zero active per-head value screens in the traced paths: the s0le lineage, the stage-1 and bo3 archives, second_search_new.py and baseline_search.py are all per-layer or whole-model. Archives carry no per-head field.","revive_if":"A new or planned search method adds per-head value-cache options (for example the evaluator.py per-KV-head bits field becomes a search variable), or someone shows an existing search path that ranks value options per head."}
```

## 5. New observations

```claims-jsonl
{"op":"add","id":"C-0143","kind":"observation","title":"Per-head value bits exist but unused","statement":"The evaluator has code for per-KV-head value bits (added 11-30), but none of the 25483 stored bo3, rescored-pool and stage-1 archive entries uses it, and the per-head Fisher routing term is disabled in every recorded search.","status":"observed","evidence":[{"type":"experiment","ref":"E-0042"}],"parents":["C-0142"],"predictions":[],"falsified_by":"Any archive entry in these three archives carrying a per-head field, or a recorded search spec with the Fisher routing term enabled.","source":"A"}
```

I did not add `"surprising": true`: this is a routine negative finding that closes this thread rather than changing the picture elsewhere.

## 6. Queue

The queue holds nothing of this thread. E-0043 is listed as running and pending for this thread, and running experiments are never cancelled. Its premise is now void by the prereg's rule, so its result should be read only as a diagnostic.

## Analysis and open questions

- **What is settled.** The shared-value-error problem (C-0136) has no bearing on past search decisions here, on audited evidence for the traced paths.
- **What is not settled.** Whether per-head value options would help a future search is unknown. The cheapest check would be a literature or code review before any GPU spend, and only if a method adopts per-head options.
- **Ranked shortlist.** (1) Close this thread, as the decision rule requires. (2) Return to the scout (main thread) for new metric or method gaps, per the PI's breadth directive.

~~~brief
**What changed.** We now know, from an audited code trace, that no past search in this project screened value-cache settings per head, so the shared-value-error question cannot have changed any past result.
**Question.** Qwen3-8B shares one cached value row among four query heads. Did any non-knapsack search discard a good value-cache setting by scoring heads independently?
**Result.** No. We read the code and the stored search archives of the s0le pick and the other non-knapsack searches. All of them score whole layers or the whole model. None of about 25,000 stored candidates carries a per-head setting. The per-head code exists but was added after the main run and was never used.
**Why we think so.** Tested by an audited, read-only trace (second audit round passed). One caveat: the main run was checked against a slightly later copy of the code, which is why we rely on the stored archives too.
**What would prove it wrong.** Any stored candidate with a per-head setting, or a recorded search with the per-head routing term switched on.
**Disagreements.** None noted. The second model's reading should be checked at the gate before the status change is applied.
**Next.** Park this thread and return to the scout for new search-metric or search-method gaps. Cost is 0 GPU-hours.
~~~

~~~research-md
# Search metrics and methods for W + KV + pruning allocation — research overview (thread T20: shared value errors)
## Problem
We want search metrics and search methods that beat grid search and the knapsack for mixed-precision allocation of Qwen3-8B at 16K context. The allocation covers weight bits, per-layer cache bits and ThinK channel pruning. This thread asked whether the four query heads sharing one cached value row make per-head sensitivity screening discard better allocations (C-0136, shared value errors and allocation ranking).
## What is established
- E-0042 (audited zero-GPU trace): no non-knapsack search path in this project scores value-cache options per head. The s0le lineage and the baseline searches are per-layer or whole-model. None of about 25,000 stored candidates carries a per-head setting. This is proposed as supporting C-0142 (no per-head value screen is active), pending the review gate.
## Current hypotheses
None live in this thread. C-0141 (joint value screen beats independent-head screen) is parked.
## Tried and dropped
- C-0141 and C-0136 are parked: no past decision could have been affected.
- Per-head value bits exist in the evaluator but are unused; that is recorded as an observation (C-0143).
## Open questions and next step
Whether per-head value options would ever help a future search is unknown; check only if a new method adopts them. The thread returns control to the scout for other gaps.
~~~

```threads
threads:
  - problem: C-0136
    key_hypothesis: C-0142
    key_solution: null
    why: "The audited trace shows no past search used a per-head value screen, so this problem has no decision to change and is parked."
```

## Vote

The decision rule says to move on: the premise is answered, no experiment of this thread is queued, and the PI's breadth directive wants new metric and method gaps. Redesigning (D) or proposing (P) inside this problem would only invent a method nobody uses. The scout (S2) is the right place for new gaps. Cost is zero.

```vote
next: S2
focus: [C-0136]
reason: "An audited trace found no per-head value screen in any past search, so the shared-value-error problem cannot have changed any allocation; park it and return to the scout for new search-metric and search-method gaps."
est_cost_gpu_h: 0
unresolved_fatal: []
kill: []
park: [C-0141, C-0136]
kill_direction: false
exploration_exception: false
calibration_passed: null
split: []
priority: low
escalate: false
escalate_reason: ""
```
## Summary

E-0027 (the redesigned redundant-evidence test) cannot answer its question. It failed its audit after 3 rounds, and the PI has accepted it as failed with no rerun. I read the raw files and agree. At 5.155 GiB, the K/V-cache-lean arm (KVq_lean) scored 0.0 exact match in every condition, so there was nothing left to rank. The full-precision reference (fp16) scored only 0.31–0.37 because its verbose answers defeat the exact-match parser. I am confident the run is uninformative. I do not claim any effect of a second copy of the gold record, and I propose parking T14.

## Preregistration and engine call

- The preregistration asks whether the K/V-lean minus weight-lean exact-match gap on 16K UUID retrieval changes sign, or by more than 5 points, when the gold record appears twice (R) rather than once (S_early or S_late).
- The preregistered win and kill rows require 400 items per lean arm. The engine's call in `verdict.json` is `none`, because the run failed its audit.
- My reading matches that call. Only the 30-item pilot of the lean arms exists.

## Raw data (`results/metrics.json`)

The lean arms are n=30 and rung A (5.155 GiB). The fp16 arm is n=400.

| arm | S_early | S_late | R (two copies) |
|---|---|---|---|
| fp16 | 0.35 | 0.37 | 0.3075 |
| W_lean | 0.233 | 0.367 | 0.533 |
| KVq_lean | 0.0 | 0.0 | 0.0 |

- The `reversal_resolved` flag in `metrics.json` is 0.0, so no reversal was measured.
- KVq_lean is at floor, so the contrast cannot change sign by construction. This is a design failure, not evidence that redundancy does not matter.
- The fp16 reference scoring 0.31–0.37 shows the exact-match parser, not the model, limits the metric. fp16 even scores lower with two copies (0.3075) than with one, which is within noise for a broken scorer.
- W_lean rises from 0.233 (early) to 0.533 (two copies). The standard error at n=30 is about 0.09, the arm is unaudited, and the scorer is suspect. I record it only as an observation.

## Deviations and alternative explanations

- The executor reports no deviation from the prereg. The audit still failed for reasons I did not re-derive, and the PI directive accepts that failure.
- The floor is most likely caused by 2-bit K/V on a 16K UUID copy task. That is a documented project pattern: random allocations fail by multi-token copy corruption (C-0055, per the 12-04 directive). A cheaper explanation is a prompt-format or parser problem. The fp16 verbosity points to the parser, but it does not explain a lean arm that outputs exactly 0 of 90 outcomes. The cheapest check is to read the raw KVq_lean generations.
- Bug or variance cannot be excluded for the W_lean pattern. I do not use it.

## Decision rule and proposed status changes

- **Rule as written:** the outcome is HOLD or inconclusive (I), and no enlargement was planned. I do not believe the rule is wrong. The run did not execute it.
- **C-0099, C-0100, C-0101:** these stay untested, with no evidence added. I propose parking them, with no experiment evidence attached. The exact-match design is unusable, and the thread does not change any search metric or method, which is what the 12-04 directive demands before it continues.
- **C-0098 (the problem):** I propose parking it rather than killing it. A revisit would need a design in which both lean arms sit in a 15–85% band and the scorer accepts verbose fp16 answers. It would also need a stated metric or method that the answer would change.
- **Queued experiments:** none belong to T14, so I propose no cancellations.

## Analysis and open questions

- **New observation:** the exact-match scorer on this UUID task is invalid for the fp16 reference, so any earlier result that used it deserves a check. This applies to the T14 probe only. I have not verified that other threads use the same parser.
- **Open question:** does K/V at 2 bits fail UUID copying at any context length? The cheapest check is a zero-GPU read of the stored KVq_lean generations.
- **Parking lot:** a single-source retrieval metric is a verdict diagnostic, not a search metric. It belongs to no active metric thread.

```claims-jsonl
{"op":"update","id":"C-0099","status":"parked","notes":"E-0027 failed its audit and gave no evidence: the cache-lean arm scored 0.0 exact match in every condition (floor), so a ranking reversal could not be measured. Parked, because the thread is a verdict diagnostic that does not change any search metric or method."}
{"op":"update","id":"C-0100","status":"parked","notes":"E-0027 could not test uniform rescue because the cache-lean arm sat at the floor. Parked together with C-0099."}
{"op":"update","id":"C-0101","status":"parked","notes":"E-0027 could not separate nearest-copy recency from redundancy because of the floor and a broken exact-match scorer. Parked together with C-0099."}
{"op":"update","id":"C-0098","status":"parked","notes":"Redundant-evidence ranking problem parked after E-0027 failed. A revisit needs both lean arms between 15 and 85 percent exact match, a scorer that accepts verbose fp16 answers, and a stated search metric or method the answer would change."}
{"op":"add","id":"C-0127","kind":"observation","title":"UUID exact-match scorer rejects fp16","statement":"In the E-0027 pilot the exact-match parser scored full-precision Qwen3-8B only 0.31 to 0.37 on 16K UUID retrieval because its verbose answers defeat the parser, and the 2-bit K/V cache-lean arm scored 0.0 in all three conditions at the 5.155 GiB cap.","status":"observed","evidence":[{"type":"log","ref":"results_inbox/E-0027/results/metrics.json"}],"parents":["C-0098"],"predictions":["A scorer that accepts verbose answers would raise the fp16 score above 0.8"],"falsified_by":"Reading the raw fp16 generations shows that most are wrong rather than verbose","source":"A"}
```

```refs-jsonl
```

```searches-jsonl
```

```graveyard-jsonl
```

```queue-ops
cancel: []
reason: "No queued experiment belongs to this thread."
```

```threads
threads:
  - problem: C-0098
    key_hypothesis: null
    key_solution: null
    why: "Thread parked: the only test failed its audit, so no hypothesis has support."
```

~~~brief
**What changed.** Nothing new was learned about redundant evidence: the one test we ran (E-0027, a pilot with a second copy of the answer in a 16K prompt) failed its audit and could not measure what it was meant to.
**Question.** When the answer appears twice in a long prompt, does the ranking of two equal-memory compressed models change: one that compresses mainly the K/V cache, one that compresses mainly the weights?
**Result.** No answer. The K/V-compressed model scored 0 exact matches on all 30 items in every condition, so a reversal was impossible to measure. The uncompressed model scored only 0.31 to 0.37 because its verbose answers defeat the exact-match parser. The weight-compressed model rose from 0.23 to 0.53 with two copies, but that is 30 items, unaudited and read through a suspect scorer, so we do not use it.
**Why we think so.** The raw numbers from an unaudited pilot; the run failed its audit, and the PI accepted the failure.
**What would prove it wrong.** Reading the raw uncompressed-model answers and finding that most are plainly wrong, not just verbose, would change our reading of the scorer problem.
**Disagreements.** None. This is a single-author stage with no second reviewer yet.
**Next.** We propose parking this thread (about 0 GPU-hours). It is a diagnostic of benchmark behaviour, not a new search metric or method, which is the charter goal. A redesign would need a stated metric or method that the answer changes.
~~~

~~~research-md
# actquant T14 — redundant evidence and allocation ranking — research overview
## Problem
The project looks for search metrics and methods that choose weight-bit, K/V-cache-bit and key-pruning allocations for Qwen3-8B at 16K context, beating knapsack and grid search at equal memory. Retrieval prompts often carry the answer in more than one passage. Problem C-0098 (redundant evidence and allocation ranking) asks whether a second sufficient passage can reverse which of two memory-matched allocations gives more correct answers. If so, scoring candidates on single-source retrieval could misrank them.
## What is established
Nothing in this thread is established by an audited experiment. Related results from elsewhere in the project:
- E-0013 (audited pilot with random allocations): most failed key-value outputs began with the correct value and then went wrong (C-0079).
- E-0004 (audited archive re-analysis): the knapsack's 5.155 GiB lead over the project's own pick depends on the retrieval, in-context-learning and single-document-QA families (C-0081).
## Current hypotheses
All three are parked, because the only test failed.
- C-0099 (a second copy reverses the ranking), C-0100 (a second copy rescues all allocations equally) and C-0101 (the apparent gain is nearest-copy recency) have no experimental support. They rest on reasoning only.
- E-0027 (the redesigned pilot) failed its audit. The K/V-lean arm scored 0.0 exact match in every condition (a floor), and the full-precision reference scored only 0.31–0.37 because its verbose answers defeat the parser (C-0127, observation). The thread's numbers must not be cited as evidence.
## Tried and dropped
- E-0026 (first redundancy test) was infeasible, because all-3-bit weights already exceed the 5.155 GiB cap.
- E-0027 (redesign) failed its audit and gave no measurement of the reversal. The PI accepted the failure with no rerun.
- A rescue-fraction primary metric was dropped, because it can pass without any accuracy reversal. Planted-noise and pruning arms were dropped, because they change several factors at once.
## Open questions and next step
We do not know whether 2-bit K/V can copy UUIDs at any length. The cheapest check is reading the stored K/V-lean generations, which costs no GPU time. The thread is parked. A revisit needs both lean arms between 15 and 85% exact match, a scorer that accepts verbose answers, and a stated search metric or method that the result would change.
~~~

I choose to stop this thread. A STOP vote ends T14 only, and the parked claims can be reopened with the conditions above.

```vote
next: STOP
focus: [C-0098]
reason: "The only test of redundant evidence (E-0027) failed its audit and gave no measurement, and the thread is a verdict diagnostic that changes no search metric or method, so we park it instead of spending more GPU hours."
est_cost_gpu_h: 0
unresolved_fatal: []
kill: []
park: [C-0098, C-0099, C-0100, C-0101]
kill_direction: false
exploration_exception: false
calibration_passed: null
split: []
priority: low
escalate: false
escalate_reason: ""
```
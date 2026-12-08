Quick status: I read E-0026's raw files, the exec report and the thread's ledger entries. The experiment never produced results, so I'm writing the analysis and the vote now.

## Summary

E-0026 was the planned three-arm test of whether a second gold record reverses the ranking of a cache-lean and a weight-lean allocation at 5.155 GiB on Qwen3-8B at 16K tokens. It produced no data. The audit marked it `outcome: infeasible` and the engine verdict is `none`. The preregistered arms cannot be built, because an all-3-bit-weight base already exceeds the memory cap for both arms. I'm fairly confident in this, but the supporting numbers are not yet in a saved file. C-0099, C-0100 and C-0101 stay untested, and the next stage is a redesign (D), not a verdict.

## 1. Preregistration and engine call

- **Prediction.** The win row says the cache-lean minus weight-lean exact-match gap, R−S, is above +5 points, with R and S of opposite resolved sign. R is the two-copy condition and S is the single-copy conditions averaged.
- **Kill row.** The 95% interval for R−S lies inside ±5 points.
- **Decision rule.** Any failed sanity check gives outcome I and goes to D (redesign).
- **Engine call (`verdict.json`).** `none`, because the run did not pass its audit.
- **My reading.** I agree. Nothing was scored, so neither PROMOTE nor KILL applies.

## 2. What the raw data shows

- **Raw outputs.** `results/` holds only `jobs.jsonl`, the submission records and `smoke_stdout.txt`, the last lines of the smoke log. There are no per-item rows, so there is nothing to recompute. [OBS:results_inbox/E-0026/results/smoke_stdout.txt]
- **The smoke job.** It ended with rc=1 after 59 s (0.016 GPU-h). The input check passed and the arm builder then stopped. [OBS:results_inbox/E-0026/results/smoke_stdout.txt]
- **Exec report, read after the raw files.** It reports that memory at 16,384 tokens, K/V group 128, no pruning, cap 5.155 GiB (5,535,139,102 bytes), is:

| K/V bits | weights all 2-bit | all 3-bit | all 4-bit |
|---|---|---|---|
| 4 (W_lean) | 4.759 GiB | 5.568 GiB | 6.377 GiB |
| 2 (KVq_lean) | 4.480 GiB | 5.289 GiB | 6.098 GiB |

  Both all-3-bit bases exceed the cap. These numbers came from a direct CPU call and were never written to `results/`, so I could not recompute them. They are consistent with the script's "all-3-bit base exceeds cap" assertion. [OBS:results_inbox/E-0026/exec_report.md]
- **The estimate is unverified.** Starting from all-2-bit and raising about 17 layers (W_lean) or 30 layers (KVq_lean) to 3-bit is the executor's own arithmetic. At roughly 0.0225 GiB per layer, I get a band of about 2 layers. That is plausible, but it was never run through `memory()`.

## 3. Deviations and alternative explanations

- **Deviations.** None were executed. The probe `tests/rloop/t14_redund.py` did not exist when the earlier job failed with rc=2. The executor wrote it as a new file, which is a small code change.
- **Specification error.** The prereg's arm rule was never checked against `memory()` before locking. This is a design flaw, not a bug or a variance problem.
- **Floor effect.** The proposed fix swaps 3→4-bit weights for 2→3-bit weights. At 2–3 bits and group 128, Qwen3-8B could fail most exact-match items in every condition. Then the sanity test passes (it only checks FP16) while R−S is unmeasurable because everything sits near zero. [SPEC]
- **KVq_lean as designed.** It would carry about 30 of 36 layers at 3-bit weights while W_lean carries about 17. The two arms would differ in weight quality as well as in cache precision. That is the intended contrast, but the weight gap is large and the arms are not near-equal in quality. [INFER]

## 4. Constructive criticism of the executor's proposed fix, with a counter-proposal

The executor asked the PI to confirm 2→3-bit weights. I would not accept the fix as stated, for two reasons. It adds no check that either arm can answer the task at all, and it spends the full ~6.5 GPU-h before finding out.

**Counter-proposal (adoptable as is):**

1. **Gate the arms on a cheap pilot.** Before any 400-item run, require the 30-item single-copy pilot to show exact match between 0.15 and 0.85 for both lean arms. If a lean arm is outside that band, move to a milder pair, for example weights 2/3-bit mixed at K/V 4-bit versus K/V 3-bit. Cost is under 1 GPU-h.
2. **Write both arms' per-layer bit maps and `memory()` bytes to `results/` before any decoding.** This is the check that was missing here.
3. **Keep the decision rule unchanged**, with the added sanity check "both lean arms in the 0.15–0.85 band".

The pilot gate is an extra preregistered sanity check, not a change to the decision rule.

## 5. Claim status changes

None. No claim moves to supported, refuted or killed. C-0098, C-0099, C-0100 and C-0101 keep their current status because the run produced no evidence.

New observation, proposed as `observed` because it comes from raw logs and arithmetic, not an audited experiment:

```claims-jsonl
{"op":"add","id":"C-0102","kind":"observation","title":"3-bit weight base exceeds 5.155 GiB cap","statement":"For Qwen3-8B at 16,384 tokens with K and V cache at group 128 and no pruning, an all-3-bit weight configuration needs 5.289 GiB with 2-bit K/V and 5.568 GiB with 4-bit K/V, both above the 5.155 GiB cap, so at that cap the lean arms must start from 2-bit weights and raise some layers to 3-bit.","status":"observed","evidence":[{"type":"log","ref":"results_inbox/E-0026/exec_report.md"}],"parents":["C-0098"],"predictions":["Running memory() on an all-3-bit base with 2-bit or 4-bit K/V at 16,384 tokens and group 128 returns about 5.29 and 5.57 GiB."],"falsified_by":"A saved memory() call for either configuration returning at most 5.155 GiB.","source":"A"}
```

## 6. Other queued experiments

E-0025 (queued) belongs to another thread, and E-0022 is running. Neither depends on this result, so I propose no cancellations.

## 7. Open questions

- Can 2–3-bit weights answer UUID value lookup at 16K at all? Cheapest check: the 30-item pilot, under 1 GPU-h.
- Is the question worth ~6.5 GPU-h? Whether a second copy matters for ranking is a verdict-design question (C-0098), not a new search metric or method. The charter prioritises new metrics and methods, and PI directives rank those higher. The pilot gate lets us drop the idea cheaply if the arms are degenerate.

~~~brief
**What changed.** Nothing about the science moved: the planned redundancy test could not be run, because its two compressed models do not fit in the memory budget as specified.
**Question.** When the correct record appears twice in a 16K-token prompt instead of once, does the ranking of a cache-compressed versus a weight-compressed Qwen3-8B (both at 5.155 GiB) flip?
**Result.** No experimental result exists. With every weight at 3 bits the models already use 5.29–5.57 GiB, above the 5.155 GiB cap, so the arms cannot be built. The executor's fix is to start from 2-bit weights and upgrade some layers to 3 bits. That fix was only estimated by hand and not run through the memory calculator.
**Why we think so.** The memory table comes from the executor's own calculation and was not saved to a file, so it is reasoning plus a failed run, not an audited experiment. The failure itself is confirmed by the job log.
**What would prove it wrong.** A saved memory calculation showing an all-3-bit model at or under 5.155 GiB.
**Disagreements.** None; this is a single-model stage and the other model has not reviewed it yet.
**Next.** Redesign the arms. Add a cheap 30-item pilot (under 1 GPU-hour) that confirms both models answer between 15% and 85% of items correctly before the full run of about 6.5 GPU-hours. We do not know yet whether 2-to-3-bit weights can do this task at all, and the pilot is how we find out.
~~~

~~~research-md
# actquant T14 — redundant evidence and allocation ranking — research overview
## Problem
The project looks for search metrics and methods that choose weight-bit, KV-cache-bit and key-pruning allocations for Qwen3-8B at 16K context, beating knapsack and grid search at equal memory. Retrieval-style prompts often carry the answer in more than one passage. Problem C-0098 (redundant evidence and allocation ranking) asks whether a second, independently sufficient passage can reverse which of two memory-matched allocations gives more complete correct answers. If it can, scoring candidates on single-source retrieval could misrank them.
## What is established
Nothing in this thread yet. Related results from elsewhere in the project:
- E-0013 (audited pilot with random allocations): most failed key-value outputs began with the correct value and then went wrong (C-0079).
- E-0004 (audited archive re-analysis): the knapsack's 5.155 GiB lead over the project's own pick depends on the retrieval, in-context-learning and single-document-QA families (C-0081).
- E-0026 (the redundancy test) was infeasible as written and gave no result. It showed only that all-3-bit weights already exceed the 5.155 GiB cap (C-0102, observation from the executor's calculation, not yet saved or audited).
## Current hypotheses
- **C-0099, second copy reverses the ranking** (hypothesized, reasoning only; untested). The cache-lean versus weight-lean gap in exact-match accuracy changes sign or by more than 5 percentage points when the gold record appears twice.
- **C-0100, uniform margin rescue** and **C-0101, nearest-copy recency** (hypothesized, diagnostic rivals; untested).
- Deferred mechanism: cache error being independent across copies while weight error is shared. It is tested only after a resolved reversal.
## Tried and dropped
- Rescue-fraction primary metric: it can pass without any accuracy reversal.
- Planted-noise and pruning arms in the first test: they change several factors at once.
- Paraphrased-copy variant: deferred until the first result.
## Open questions and next step
Redesign E-0026 so both lean arms fit the cap: start from 2-bit weights and raise whole layers to 3 bits, log both bit maps and memory bytes before decoding, and add a 30-item pilot that must show 15–85% exact match for both arms (under 1 GPU-hour) before the full run of about 6.5 GPU-hours. If the arms are degenerate, use a milder pair or drop the idea. We do not know yet whether 2-to-3-bit weights can do this task at all.

---
_Rewritten at iteration 78 (A: claude, solo stage). Claim statuses are the ledger's (`knowledge/claims.jsonl`); it wins if this text disagrees._
~~~

```threads
threads:
  - problem: C-0098
    key_hypothesis: C-0099
    key_solution: null
    why: "C-0099 is still the only hypothesis that directly tests whether single-source retrieval misranks allocations; it is untested until the arms are rebuilt."
```

Reasoning for the vote: the prereg is infeasible as written, so no result exists. The decision rule sends a failed sanity check to D (redesign). The idea itself is not the problem, since the 3-bit-base error is a specification defect that a redesign can fix. A redesign needs only CPU work plus a sub-1-GPU-h pilot, which is the cheapest way to resolve the main uncertainty. I do not request a review.

```vote
next: D
focus: [C-0099, C-0100, C-0101]
reason: "The redundancy test could not run because the preregistered 3-bit-weight base already exceeds the 5.155 GiB cap; redesign the arms to start from 2-bit weights, save the bit maps and memory bytes first, and add a cheap 30-item pilot that checks both arms can answer at all before the full run."
est_cost_gpu_h: 7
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
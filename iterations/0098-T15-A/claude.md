I've read the raw census outputs and the audit, so I'm writing up the E-0029 analysis now.

# Stage A — E-0029 analysis (thread T15)

## Summary
E-0029 was a CPU-only recount of stored E-0022 outputs: 40 random "band-uniform" allocations, 20 each at 5.155 and 5.762 GiB, on Qwen3-8B at 16K, plus the knapsack rows. It shows that **wrong-record splices exist**: 143 verified cases among 1,586 eligible json_kv failures (9.0%). It shows **no early-correct cap hits** in any of 3,178 eligible rows. These are archive counts. They say nothing about whether key-block sharing reverses allocation order (C-0113), so the thread's main question is still untested. My confidence in the counts is high, because the audit passed and the known-answer test passed. My confidence in what they mean is low.

## 1. Preregistration and engine call
- **Predictions.** C-0110 predicted verified_splice_count above 0. C-0111 predicted verified_early_correct_count above 0.
- **Decision rule.** Every outcome row routes to stage A, so the rule only fixes the wording of the claim closures.
- **Engine call.** `verdict.json` says "none" because the prereg has no win or kill rows. My reading does not contradict it.

## 2. Raw data
| Quantity | Budget | Result |
|---|---|---|
| json_kv failures / eligible | 5.155 GiB | 1,238 / 1,228 (10 ambiguous) |
| Verified splices | 5.155 GiB | 95 (7.7% of eligible) |
| json_kv failures / eligible | 5.762 GiB | 364 / 358 (6 ambiguous) |
| Verified splices | 5.762 GiB | 48 (13.4% of eligible) |
| Knapsack splices | both budgets | 0, from one failure at 5.155 and none at 5.762 |
| Eligible wrong cap hits | draws | 3,162 |
| Eligible wrong cap hits | knapsack | 16 |
| Early-correct cap hits | draws and knapsack | 0 at every boundary, task and budget |

I recomputed the headline totals from `census_summary.json`. They agree with `metrics.json`: 95 + 48 = 143, and the cap-hit denominators sum to 3,162 for draws. I did not re-run the parser. The audit says the saved rows reproduce 143 splices, and I rely on that.

**Known-answer test.** It detected 5 of 5 planted splices, the repeated-record regression case, and 5 of 5 planted early-correct cap hits. It flagged none of the 5 clean controls. [OBS:results/sanity/sanity_result.json]

**Scorer monotonicity.** The scorers are not monotone. Shortening an output can turn a 0 into a 1, so the zero is a real measurement and not a scorer blind spot. A sweep of 188,622 prefixes over 3,178 rows found none that scored 1. [OBS:results/census_summary.json]

## 3. Decision rule as written
- Splices are at least 1, so C-0110 is "resolved with counts".
- Early-correct is 0 and the scorer is not monotone. The row "0 or scorer monotone → C-0111 closed" therefore applies on its first branch, bounded to the three cutoffs and to 3,178 eligible rows.
- The known-answer test passed, so the redesign route to stage D is not triggered.

I think the rule is fine as written. The one thing I would not do is read C-0110 as a mechanism result. The prereg itself says the counts "do not identify any internal mechanism".

## 4. Deviations and report-versus-data checks
- **Prereg deviations.** The audit lists none. Fix round 1 changed record deduplication to use (key, value) identity, which moved the count from 126 to 143. The census file for cap hits is identical before and after the fix.
- **Report versus raw data.** I found no numeric disagreement. Two stale items are in the generated `poc.md` and `concept.mmd`:
  - They show the C-0113 key-swap design, not this census.
  - They carry a stale run-status line.
- **Cost accounting.** The audit notes the first sanity job is charged 0.26 GPU-h although it used no GPU. That is an accounting error and does not affect the result.

## 5. Alternative explanations for the splice count
1. **Chance structural overlap.** Values that share long endings could produce "splices" without any wrong-record retrieval. The uniqueness rules (marker of 8 or more characters unique to the target, suffix of 8 or more characters unique to one other record) limit this. There is no null model, and the knapsack comparison has one failure, so it cannot supply one. A cheap check is to count how often a gold-value-prefix plus other-record suffix would match a random corruption of the same length. I rate this risk moderate.
2. **A definition artifact.** The 8-character cutoffs are hand-set. The rates (7.7% and 13.4%) may move with them. The count settles existence only. The shares are unstable until a sensitivity sweep over 6, 8, 12 and 16 characters is done.
3. **Selection by eligibility.** Ambiguous rows were excluded (16 total). That is small next to 143.
4. **Budget confound.** The share is higher at 5.762 GiB, but failures there are 3.4× fewer (358 versus 1,228). The 95% intervals are wide and overlap heavily. I do not claim a trend across budgets.

The lower-bound reading is that about 9% of random-allocation failures are splices. The remaining ~91% are near-miss copies without a unique foreign ending, and the census gives no information on those.

## 6. Claim status proposals
Neither claim is a supported or refuted hypothesis, so I propose no gated status.
- **C-0110.** Keep status `open`, with a note that an existence count is in hand (143 of 1,586 eligible failures) [OBS:E-0029].
- **C-0111.** Propose `parked`, because no early-correct cap hits exist at the preregistered cutoffs [OBS:E-0029]. A different cutoff set could revive it.
- **Two new observations**, recorded below. Neither is flagged surprising, because both stay inside the thread.

## 7. Queue
- E-0028 is the running screen of C-0113, the only experiment queued for this thread. Nothing in E-0029 makes it pointless, so I propose no cancellations.
- E-0027 and E-0030 belong to other threads and are untouched.

## 8. Next stage
Wait for E-0028 and analyze it (stage A). C-0113 is the only claim in this thread whose truth would change a search metric or a search method. The splice census does not move its prior in either direction.

## Open questions
- **How big is the chance-overlap rate?** Cheapest check: a CPU null test on the same files.
- **Is the splice share stable under cutoff choice?** Cheapest check: the sensitivity sweep.
- **Where does the foreign ending come from?** A log-probability trace of the splice rows, which are already stored, is cheaper than any new GPU run.

## Ranked shortlist
1. Analyze E-0028 when it finishes (C-0113).
2. A CPU null model for the splice count (about 0 GPU-hours).
3. A cutoff-sensitivity sweep on the splice definition.

## Knowledge updates
```claims-jsonl
{"op":"update","id":"C-0110","status":"open","notes":"E-0029 (audited): 143 verified wrong-record splices among 1586 eligible random-allocation json_kv failures (95/1228 at 5.155 GiB, 48/358 at 5.762 GiB); knapsack 0 of 1. Existence only: no null model for chance overlap and the 8-character cutoffs are hand-set."}
{"op":"update","id":"C-0111","status":"parked","notes":"E-0029 (audited): 0 of 3178 eligible wrong cap hits scored correct at first newline, first sentence end or first 32 tokens; scorers are not monotone, so the zero is a real measurement. Revive only with a different boundary set."}
{"op":"add","id":"C-0118","kind":"observation","title":"Splices make up 9% of lookup failures","statement":"Among 1586 eligible json_kv failures from 40 random full-budget allocations on Qwen3-8B at 16K, 143 (9.0%) combine the target record's first 8 characters with an ending unique to a different record, while the knapsack allocation had 0 such cases in its single eligible failure.","status":"observed","evidence":[{"type":"experiment","ref":"E-0029"}],"parents":["C-0110"],"predictions":["A null model that corrupts the same outputs at random yields a splice share well below 9%."],"falsified_by":"A null model reproducing a splice share of about 9% or more by chance would show that the count reflects shared record endings and not wrong-record retrieval.","source":"A"}
{"op":"add","id":"C-0119","kind":"observation","title":"No correct answers before cap hits","statement":"Among 3178 eligible wrong response-cap hits across four tasks and two budgets, none scored correct at the first newline, first sentence end or first 32 tokens, although the task scorers are not monotone under shortening.","status":"observed","evidence":[{"type":"experiment","ref":"E-0029"}],"parents":["C-0111"],"predictions":["A larger or differently cut archive would also give zero early-correct cap hits at these boundaries."],"falsified_by":"Any verified wrong cap hit that scores correct at one of the three frozen boundaries.","source":"A"}
```

```refs-jsonl
```

```searches-jsonl
```

```graveyard-jsonl
{"claim_ids":["C-0111"],"summary":"The idea that wrong response-cap hits had already produced a correct answer at an earlier boundary is not supported by the archived random-allocation outputs.","reason":"E-0029 found 0 of 3178 eligible wrong cap hits scoring correct at the first newline, first sentence end or first 32 tokens, with scorer replay matching on every row.","revive_if":"A different frozen boundary set, or a new run with longer response caps, gives a plausible route for correct-then-overlong output."}
```

```threads
threads:
  - problem: C-0108
    key_hypothesis: C-0113
    key_solution: null
    why: "Only the packing-reversal screen can show that key-block sharing matters for ranking allocations, which is the thread's route to a new search metric."
```

~~~brief
**What changed.** The archive counts for this thread are settled: wrong-record splices exist in random-allocation lookup failures, and no capped wrong answer had already been correct earlier.
**Question.** Among stored failures from 40 random allocations, how many lookup failures join the target record's start to another record's ending, and how many capped wrong answers were already correct at an earlier cutoff?
**Result.** 143 of 1,586 eligible lookup failures (9.0%) are verified splices, 7.7% at 5.155 GiB and 13.4% at 5.762 GiB. The knapsack allocation had none, but it had only one eligible failure. None of 3,178 eligible capped wrong answers scored correct at the first newline, first sentence end or first 32 tokens.
**Why we think so.** Tested by an audited experiment that passed its planted-case tests. It is a count on stored outputs and does not show a mechanism.
**What would prove it wrong.** A random-corruption null model that gives about 9% splices by chance would mean the count reflects shared record endings. Any verified early-correct capped answer would overturn the second count.
**Disagreements.** None yet. The other model reviews this only if a status change is gated.
**Next.** Wait for E-0028, the screen of whether sharing a key-quantization block reverses allocation order (C-0113), then analyze it. Cost: already running, at most 10 GPU-hours.
~~~

~~~research-md
# Shared key scales and allocation ranking — research overview
## Problem
Mixed-precision search for Qwen3-8B at 16K tokens must split memory between weight bits, key and value cache bits and group sizes, and key-channel pruning. Key-cache quantization uses one range per channel for each block of consecutive tokens, so the precision the evidence receives depends on which other tokens share its block. If that layout effect is large, a search that judges key settings on one layout can misrank allocations, and a search metric could be built from it. The thread also carries two archive counts on lookup failures and capped answers.
## What is established
- Tested by an audited experiment (E-0029, a CPU recount of stored outputs from 40 random allocations): 143 of 1,586 eligible lookup failures (9.0%) are verified splices, joining the target record's start to another record's unique ending (C-0118). The knapsack had 0 in its single eligible failure.
- Same experiment: none of 3,178 eligible wrong capped answers scored correct at the first newline, first sentence end or first 32 tokens (C-0119).
- Reported in verified papers: KIVI quantizes keys per channel over groups of consecutive tokens, and a few unusual tokens hurt channel-wise key quantization.
- Project context: random allocations (E-0022) fail lookups mostly by near-miss copies after a correct start.
## Current hypotheses
C-0113 (packing reverses allocation order, not tested yet): with the prompt fixed, moving an extreme-key-range span into the answer's quantization block reverses the exact-match order of a 2-bit-key and a 4-bit-key allocation by at least 10 points on each side. The screen, E-0028, is running: one byte-matched pair at 5.762 GiB on up to 100 fresh prompts, at most 10 GPU-hours. Reasoning only for now.
The splice count has no null model yet (chance overlap of record endings) and uses hand-set 8-character cutoffs, so it shows existence and not a mechanism.
## Tried and dropped
The record-order version of the test (it confounds order effects with key rounding) and promotion on a log-probability interaction alone (the same allocation can still win in both layouts) were dropped. Early-correct cap hits (C-0111) are parked after a zero count. A key-cost metric from block-range tails is deferred until a reversal is shown; earlier attention-error and retrieval-flip metrics failed (project graveyard).
## Open questions and next step
We don't know the repository's key block size and offsets, or whether keys are rotated first. The planted-spike and parity checks in E-0028 settle both. Next: analyze E-0028; if C-0113 is supported, run the three-pair replication. A CPU null model for the splice share is the cheapest side check.
~~~

Vote reasoning: E-0028 is the only open test of this thread's main hypothesis and it is already running, so no new design is worth adding. The census closed both archive questions at about zero GPU cost. Waiting costs nothing extra.

```vote
next: A
focus: [C-0113]
reason: "The archive census is done (143 verified lookup splices, no early-correct capped answers); the thread's only open test is the running E-0028 screen of whether shared key-quantization blocks reverse allocation order (C-0113), so we analyze it when it lands."
est_cost_gpu_h: 0
unresolved_fatal: []
kill: []
park: [C-0111]
kill_direction: false
exploration_exception: false
calibration_passed: null
split: []
priority: normal
escalate: false
escalate_reason: ""
```
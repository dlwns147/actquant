# T11 analysis (A stage, iteration 41): E-0015 and E-0016, shuffle-agreement thread

**Summary.** I looked at the two finished experiments in this thread's inbox and checked them against E-0012, the audited 1.36 GPU-h synthetic shuffle probe that both depend on.

- **E-0015** is a zero-GPU breakdown of E-0012's agreement. It passed audit.
- **E-0016** was cancelled before it ran, as its preregistration required.

E-0012's locked rule falsifies C-0042, the claim that answer agreement under shuffles ranks compressed configurations. Agreement ordered the knapsack and `s0le` against the archived verdict at 3 of 4 budgets. The raw tokens show a further problem: in the key-value half of E-0012, nearly every scored output is the format token " The", not an answer. So agreement there measured whether the model starts with a preamble, not whether it recalls the same record. In the valid classification half, agreement is close to its ceiling and the arm differences are not resolved. I am confident C-0042 fails as a ranking metric, and moderately confident that no corrected version would rescue it.

I propose four things:
- mark C-0042 refuted;
- park the five mechanism claims that depend on it (C-0049 to C-0053);
- cancel the queued E-0017, saving up to 64 GPU-h;
- stop this thread.

---

## Analysis

### 1. Preregistered predictions and decision rules

**E-0012 locked rule for C-0042.** C-0042 is falsified if either of these holds:
- the knapsack-minus-`s0le` agreement sign is opposite to the archived verdict sign at two or more of 4.548, 5.155, 5.357 and 5.762 GiB;
- every arm's agreement exceeds 0.98.

**E-0015** (CPU breakdown of E-0012's outputs into pair types) registered five predictions:

| Prediction | Claim | Threshold |
|---|---|---|
| `sw_minus_sc_excess_5155`, `_5762`: excess of same-wrong over same-correct pair share in the more stable arm | C-0050 (extra agreement is repeated wrong answers) | above 0 |
| `abs_adjusted_intercept_5155`, `_5762`: agreement gap left after adjusting for matching the 16-bit (FP16) model's answers | C-0049 (the gap is FP16 fidelity) | below 0.01 |
| `abs_demo_generator_delta_5762`: arm difference under demonstration-order shuffles | C-0051 (the gap depends on gold-document position) | below 0.01 |

The "more stable arm" exists only where the agreement interval excludes 0. A rule that is "mixed across budgets" leaves the claim unchanged. A missing arm counts as a coverage gap.

**E-0016** (shuffle reruns on archived HELMET ICL and RAG verdict items, for C-0053) had a gate: it is cancelled unrun if E-0012's locked rule falsifies C-0042.

### 2. Raw data

Every arm has one deterministic greedy run. There are 201 synthetic base prompts, each decoded in 4 orders, giving 6 order-pairs per prompt:
- 102 prompts are in-context classification, where shuffles reorder 64 labelled demonstrations ("cls");
- 99 prompts are code-word lookup among 240 records, where shuffles reorder the records ("kv").

Intervals below are 95% item bootstraps (2000 resamples). Python and awk execution needed approval in this session, so I could not rerun the bootstrap myself. Instead I checked the raw JSON:
- the identity SC + SW = agreement holds in every arm and budget (for example, knapsack at 4.548 GiB: 0.2313 + 0.5920 = 0.8234);
- E-0015 reproduced E-0012's agreement with error 0;
- all three known-answer fixtures passed [OBS:results_inbox/E-0015/results/fixtures.json].

**Agreement, knapsack minus `s0le`** [OBS:results_inbox/E-0016/results/gate_verification.json]

| Budget (GiB) | Archived 8-family macro winner (C-0001) | Agreement knap / s0le | Δ agreement [95% CI] | Matches archived sign? |
|---|---|---|---|---|
| 4.548 | s0le (interval crosses 0) | 0.823 / 0.763 | +0.061 [+0.018, +0.104] | no |
| 5.155 | knapsack | 0.814 / 0.898 | −0.084 [−0.119, −0.050] | no |
| 5.357 | s0le | 0.902 / 0.767 | +0.135 [+0.096, +0.176] | no |
| 5.762 | knapsack | 0.848 / 0.845 | +0.003 [−0.033, +0.040] | yes, but unresolved |

**Breakdown by task family** [OBS:results_inbox/E-0015/results/decomposition.json]

| Budget | Family | Δ agreement | Δ SC | Δ SW | Δ first-token accuracy |
|---|---|---|---|---|---|
| 5.155 | cls | −0.021 [−0.049, +0.007] | −0.013 | −0.008 | −0.005 |
| 5.155 | kv | −0.148 [−0.207, −0.088] | +0.072 | −0.221 | +0.159 [+0.116, +0.202] |
| 5.762 | cls | +0.013 [−0.003, +0.031] | −0.002 | +0.015 | −0.010 |
| 5.762 | kv | −0.007 [−0.081, +0.066] | +0.061 | −0.067 | +0.126 [+0.086, +0.169] |
| 4.548 | kv | +0.173 [+0.120, +0.226] | −0.003 | +0.177 | −0.043 |
| 5.357 | kv | +0.264 [+0.195, +0.332] | +0.013 | +0.251 | +0.033 |

SC is the share of order-pairs that repeat the correct answer; SW is the share that repeat the same wrong answer.

**Tokens.** The most frequent repeated wrong kv output is " The" in every arm and budget. It appears on 87 to 99 of the 99 kv items, plus "Record" on 35 items for `s0le` at 5.357 [OBS:results_inbox/E-0015/results/decomposition.json, repeated_wrong_tokens_top15].

When non-code-word first tokens are counted as invalid, the share of kv pairs with two valid answers is 0 to 8%. For example, it is 0.000 for the knapsack at 4.548, where 99 of 99 items output " The" in every order, giving agreement 0.990 with accuracy 0.005 [OBS:results_inbox/E-0015/results/decomposition.json, SUPPLEMENTARY_off_vocab_as_invalid].

**Logits.** The only stored logit reading is the top-1 minus top-2 log-prob margin, in nats.
- At 5.155 GiB and above, correct outputs average 10.3 to 12.0 nats; wrong outputs average 0.8 to 2.0 nats.
- At 4.548 GiB, correct outputs average 2.7 (knapsack) and 3.4 (`s0le`); wrong outputs average 2.1 and 1.7.
- The gold-minus-wrong logit gap could not be computed, because the log-prob of the wrong token was not stored.

### 3. Decision rules applied as written

- **C-0042 (E-0012 locked rule).** Signs are opposite at 3 of 4 budgets, and the highest agreement is 0.902, so the ceiling condition does not apply. The falsifier is met, so C-0042 is proposed refuted. Leaving out 4.548 GiB, whose archived interval crosses 0, still gives 2 opposite budgets (5.155 and 5.357), and both of those have resolved archived intervals [OBS:results_inbox/E-0016/results/gate_check.json].
- **C-0050 (E-0015).**
  - At 5.155 GiB, `s0le` is the more stable arm. Its excess SW is +0.113 [+0.074, +0.153], excess SW − SC is +0.142 [+0.091, +0.197], and its accuracy is lower by 0.076 [0.051, 0.103]. The 5.155 condition holds.
  - At 5.762 GiB the agreement interval contains 0, so no more stable arm is defined and the metric cannot be estimated.
  - This matches the "mixed across budgets" row, so **C-0050 is unchanged.**
- **C-0049 (E-0015).** E-0012 has no FP16 arm. This is a coverage gap, and the preregistration routes it to a rerun of about 37 GPU-h. **C-0049 is unchanged.** I recommend against that rerun (see section 8). This departs from the preregistration's routing, and I state it openly rather than make it silently.
- **C-0051 (E-0015).** The "all criteria met at both targets" row is not met:
  - the demonstration-order arm difference at 5.762 GiB is 0.013 [−0.003, +0.033], above the 0.01 threshold;
  - the generator contrast at 5.762 GiB is −0.020 [−0.092, +0.051].

  The falsifier is not met either: the demonstration difference does not exclude 0 with the document-shuffle sign at both budgets. **C-0051 is unchanged.** The registered position analysis was not estimated, because E-0012 did not save gold positions.
- **C-0053 (E-0016).** The gate was met, so E-0016 was cancelled unrun at 0 GPU-h. There is no data, and **C-0053 is unchanged.**

### 4. Deviations from preregistration and their impact

- **E-0015 position analysis.** The C-0051 position profile uses positions reconstructed from E-0012's locked generator. All four order hashes match, but the analysis is labelled exploratory. It has no effect on any decision.
- **E-0015 metrics file.** `metrics.json` lists only 2 of the 5 registered predictions; the other 3 could not be estimated. This is reported correctly, not hidden. One prediction was met, one missed and three were not estimable.
- **E-0016 audit package.** The audit notes that one cited execution log is missing from the package. This is non-blocking: the gate is fully recomputable from hash-verified copies.
- **Exec reports versus raw data.** I read the reports after forming my own reading. Both reports match the raw files. E-0015's report already flags the " The" finding, but it is not framed there as a measurement-validity problem for E-0012.

### 5. Alternative explanations for C-0042's failure

1. **Measurement validity (strong for the kv half).** E-0012 scored one greedy first token. On kv prompts that token is mostly a preamble, so kv agreement and kv "accuracy" measure whether the model answers directly, not which record it retrieves. This voids the kv half as a test of answer stability. However, it does not rescue C-0042:
   - in the valid cls half, the point-estimate signs are still opposite to the archive at 5.155 (−0.021) and 5.357 (+0.010);
   - no cls interval is resolved;
   - cls agreement is 0.93 to 0.97 at 5.155 GiB and above, close to the 0.98 ceiling.
   
   So the valid half does not separate the two configurations either [INFER].
2. **Agreement rewards degenerate behaviour (structural, strong).** Agreement is maximized by a constant output. The knapsack at 4.548 GiB reaches 0.99 kv agreement while being correct 0.5% of the time. Without a correctness anchor, self-consistency cannot tell stable-and-right from stable-and-wrong. This is the theoretical reason C-0042 fails, and it predicts the inverse ordering seen at 4.548 and 5.357 [INFER].
3. **Variance.** Each arm is one configuration with one deterministic run. Item-bootstrap intervals cover item sampling, not variation between configurations. This weakens claims to generalize in either direction, but it cannot turn three resolved sign reversals into agreement with the archive [INFER].
4. **Bug.** Unlikely: reconstruction error is 0, fixtures passed, and two audits passed [OBS:results_inbox/E-0015/audit_codex.md].

### 6. New observations (seeds for the main thread's problem search)

- **C-0068: the first token in E-0012's code-word lookup is a format preamble** (marked surprising). This matters beyond this thread. E-0011 (thread T10's test of C-0039, error in the subspace that separates the model's own top competitor tokens) used the same generator: 201 prompts in 4 orders, word-to-letter classification plus code-word lookup among 240 records [OBS:knowledge/claims.jsonl C-0064]. If E-0011's "gold-anchored decision position" is the first generated position rather than a teacher-forced gold position, its kv half has the same defect. The cheapest check is to read E-0011's probe code, at zero GPU cost [SPEC].
- **C-0069: synthetic first-token accuracy tracks the archived sign at 3 of 4 budgets.** The knapsack-minus-`s0le` differences are −0.052, +0.076, +0.016 and +0.057 at 4.548, 5.155, 5.357 and 5.762 GiB. All four intervals exclude 0; 5.357 GiB has the wrong sign. The effect is mostly the knapsack answering the code word directly on kv prompts. It is in-sample, it compares one pair of configurations, and it sits next to closed synthetic-retrieval selectors (G-0065, G-0073, G-0083), so I record it as an observation and do not propose it as a metric.
- **C-0070: agreement on valid classification prompts is near ceiling and does not separate the arms.**

### 7. Effect on other threads

- **T10:** see C-0068 above.
- **T07 / E-0013** (uniform feasible sample against the knapsack on fresh six-task items) is unaffected, but E-0017 was waiting on it; that wait ends with the cancellation.

### 8. Most valuable next step

This thread's hypothesis is refuted. All of its mechanism follow-ups (C-0049 to C-0053) explain a metric that does not rank. A rerun with an FP16 arm (about 37 GPU-h) or E-0017 (up to 64 GPU-h) would cost a lot of compute and could not change that. In line with the PI directive of 12-03 06:45, the next metric candidates should not be shuffle-agreement variants. They belong to the main thread's problem search, seeded by C-0068 to C-0070. I vote to stop T11.

## Open questions

- **Does E-0011's decision position fall on the preamble token?** Cheapest check: read its probe code, zero GPU (thread T10).
- **Would answer-span agreement (multi-token decoding, scored on the parsed code word) reverse E-0012's ordering?** We don't know. It would cost about 1.4 GPU-h, but the structural argument in alternative 2 predicts it would not help. I do not recommend it.

## Ranked shortlist

1. **Cancel E-0017.** Its preregistered gate is met, and it would spend up to 64 GPU-h ranking a pool with a refuted, format-dominated measure.
2. **Pass C-0068 to the main thread and T10.** It is a measurement-validity check on a shared synthetic generator, at zero GPU cost.
3. **Park C-0049 to C-0053.** They are mechanism and generalization questions about a refuted metric.

## Knowledge updates

```claims-jsonl
{"op":"update","id":"C-0042","status":"refuted","evidence":[{"type":"experiment","ref":"E-0012"},{"type":"experiment","ref":"E-0015"}],"notes":"Iteration 41 (T11, A): E-0012's audited locked rule is met. Knapsack-minus-s0le shuffle agreement was +0.061 [+0.018,+0.104], -0.084 [-0.119,-0.050], +0.135 [+0.096,+0.176] and +0.003 [-0.033,+0.040] at 4.548, 5.155, 5.357 and 5.762 GiB, opposite to the archived verdict sign at three budgets, with maximum agreement 0.902. E-0015 showed that the code-word-lookup half of E-0012 scored a format token (' The') rather than an answer, but the valid classification half also ordered the arms against the archive at 5.155 and 5.357 GiB (unresolved, near ceiling at 0.93-0.97), so the refutation does not rest on the defective half."}
{"op":"update","id":"C-0049","status":"parked","notes":"Iteration 41: not estimable because E-0012 stored no FP16 answers. The preregistered rerun with an FP16 arm (about 37 GPU-h) is not recommended, because C-0042 is refuted and the FP16-fidelity decomposition of a non-ranking metric cannot inform metric choice."}
{"op":"update","id":"C-0050","status":"parked","evidence":[{"type":"experiment","ref":"E-0015"}],"notes":"Iteration 41: E-0015 met the 5.155 GiB condition (s0le more stable; excess same-wrong share +0.113 [+0.074,+0.153]; excess same-wrong minus same-correct +0.142 [+0.091,+0.197]; accuracy 0.076 lower), but at 5.762 GiB no more stable arm was defined, so the two-budget rule is unresolved. Nearly all of the 5.155 GiB same-wrong excess is the format token ' The' on code-word-lookup prompts, not repeated wrong answers. Parked because C-0042 is refuted."}
{"op":"update","id":"C-0051","status":"parked","evidence":[{"type":"experiment","ref":"E-0015"}],"notes":"Iteration 41: registered position analysis not estimable (positions not saved). Demonstration-generator difference at 5.762 GiB was 0.013 [-0.003,+0.033], above the 0.01 threshold; generator contrast at 5.762 GiB was -0.020 [-0.092,+0.051]; exploratory middle-minus-edge intervals included zero at every budget. Neither the support row nor the falsifier was met. Parked because C-0042 is refuted and the document-shuffle agreement measured a format token."}
{"op":"update","id":"C-0052","status":"parked","notes":"Iteration 41: its test E-0017 is cancelled by its own preregistered gate (E-0012 falsified C-0042). Ranking a uniform pool by a first-token agreement that is dominated by a format token on half the prompts would not test a derived metric."}
{"op":"update","id":"C-0053","status":"parked","notes":"Iteration 41: its test E-0016 was cancelled unrun by its preregistered gate because E-0012 falsified C-0042; no data were collected."}
{"op":"add","id":"C-0068","kind":"observation","title":"Synthetic code-word lookup scores a preamble token","statement":"In E-0012's 99 synthetic code-word-lookup prompts (240 shuffled records, first greedy token scored), both the Qwen3-8B knapsack and s0le emitted the format token ' The' as the first token on 87 to 99 of 99 prompts at every budget from 4.548 to 5.762 GiB, and only 0 to 8 percent of order-pairs contained two code-word answers, so first-token agreement and accuracy on these prompts measure whether the model answers directly rather than which record it retrieves.","status":"observed","evidence":[{"type":"experiment","ref":"E-0015"}],"parents":["C-0042","C-0050"],"predictions":[],"falsified_by":"","source":"A","surprising":true}
{"op":"add","id":"C-0069","kind":"observation","title":"Synthetic first-token accuracy tracks archived sign","statement":"On E-0012's 201 synthetic prompts, knapsack-minus-s0le mean first-token accuracy was -0.052 [-0.077,-0.030], +0.076 [+0.051,+0.103], +0.016 [+0.005,+0.029] and +0.057 [+0.035,+0.081] at 4.548, 5.155, 5.357 and 5.762 GiB (one run per configuration, item-bootstrap intervals), matching the archived eight-family verdict sign at three of four budgets (wrong at 5.357 GiB), and the target-budget gains come mostly from the knapsack emitting the code word directly instead of the preamble ' The' on lookup prompts.","status":"observed","evidence":[{"type":"experiment","ref":"E-0015"}],"parents":["C-0042"],"predictions":[],"falsified_by":"","source":"A"}
{"op":"add","id":"C-0070","kind":"observation","title":"Classification shuffle agreement near ceiling, unresolved","statement":"On E-0012's 102 synthetic in-context classification prompts (64 shuffled labelled demonstrations), Qwen3-8B knapsack and s0le first-token agreement across four orders was 0.93 to 0.97 at 5.155, 5.357 and 5.762 GiB, and the knapsack-minus-s0le difference had a 95% item-bootstrap interval containing zero at every budget (-0.049 [-0.105,+0.010] at 4.548, -0.021 [-0.049,+0.007] at 5.155, +0.010 [-0.008,+0.029] at 5.357, +0.013 [-0.003,+0.031] at 5.762 GiB).","status":"observed","evidence":[{"type":"experiment","ref":"E-0015"}],"parents":["C-0042"],"predictions":[],"falsified_by":"","source":"A"}
```

```graveyard-jsonl
{"claim_ids":["C-0042"],"summary":"Reference-free search metric that ranks compressed Qwen3-8B configurations by how often each configuration repeats its own first-token answer across answer-preserving shuffles of demonstrations or records on synthetic prompts.","reason":"In audited E-0012 the knapsack-minus-s0le agreement sign was opposite to the archived verdict at 4.548, 5.155 and 5.357 GiB (all three intervals excluding zero), so the locked falsifier was met. Agreement is maximized by a constant output (the knapsack reached 0.99 agreement with 0.5 percent accuracy on lookup prompts at 4.548 GiB), half of the probe scored a preamble token instead of an answer (E-0015), and the valid classification half sat near ceiling without resolving the arms.","revive_if":"A self-consistency measure that is scored on the parsed answer span, is provably not maximized by a constant output, and orders the knapsack and s0le with the archived verdict sign at both 5.155 and 5.357 GiB with intervals excluding zero on fresh synthetic prompts."}
```

```queue-ops
cancel: [E-0017]
reason: "E-0017's own preregistered gate cancels it when E-0012 falsifies C-0042, which the audited E-0012 result did, so ranking a uniform pool by shuffle agreement would spend up to 64 GPU-h on a refuted, format-dominated measure."
```

```threads
threads:
  - problem: C-0011
    key_hypothesis: C-0042
    key_solution: null
    why: "Shuffle agreement was the thread's candidate reference-free metric and is now refuted; its new observations about the synthetic probe's first token pass to the main thread and T10."
```

~~~brief
**What changed.** Answer agreement under shuffles is ruled out as a search metric: it ranked the knapsack and the search pick against the benchmark at three of four memory budgets, and half of its probe scored a preamble token rather than an answer.
**Question.** Does a compressed configuration's agreement with its own answers, across reorderings that leave the correct answer unchanged, rank configurations the way the benchmark does, and if not, why?
**Result.** In E-0012 (synthetic shuffle probe, audited), the more stable configuration was the benchmark loser at 4.548, 5.155 and 5.357 GiB, which meets the preregistered falsifier. E-0015 (zero-GPU breakdown, audited) found that on the code-word lookup prompts both configurations almost always started with the word "The", so agreement there measured answer format. On the classification prompts agreement was 0.93 to 0.97 and did not separate the two configurations. E-0016 (rerun on archived benchmark items) was cancelled by its gate.
**Why we think so.** Tested by audited experiments, one deterministic run per configuration, item-bootstrap intervals; the structural reason (agreement is maximal for a constant answer) is reasoning only.
**What would prove it wrong.** An answer-span agreement measure on fresh prompts that orders the two configurations with the benchmark at both 5.155 and 5.357 GiB.
**Disagreements.** None yet; the other model reviews this at the analysis gate.
**Next.** Cancel queued E-0017 (saves up to 64 GPU-hours), park the five dependent mechanism claims, stop this thread, and pass the preamble-token finding to the problem search and to the error-subspace thread. Cost: 0 GPU-hours.
~~~

~~~research-md
# Mixed-precision search for long-context models — research overview

## Problem
We seek a benchmark-free method for choosing weight precision, key/value cache precision and pruning under a fixed memory budget. A locked allocation must beat both a sensitivity-based knapsack and a preset grid. On archived Qwen3-8B inputs of up to 16,384 tokens, with one model per allocation and budget, the knapsack beat `s0le` (the archived pick of a search that minimizes output divergence from the 16-bit model on prose) by 0.87 eight-family macro points at 5.155 gibibytes (GiB) (paired 95% interval +0.11 to +1.60) and by 1.06 at 5.762 GiB (+0.38 to +1.75). It lost by 1.31 at 4.548 GiB despite gaining 19 points on synthetic key/value retrieval, and lost by 0.74 at 5.357 GiB.

C-0003 (the archived candidate-pool ceiling) records that even perfect retrospective selection among five independent configurations fell short of the knapsack by 1.01 and 0.92 macro points at the target budgets. Prospective success requires positive lower bounds against both baselines on fresh items from six task families (synthetic retrieval, three knowledge question-answering tasks, two classification tasks), plus no significant loss on the historical panel.

## What is established
E-0003 (audited Qwen3-8B search replay) recovered 4 of 50 archived first-round proposals with the recorded seed and 8, 5 and 0 of 50 with three new seeds. No run selected a final allocation, so variation across search replicates is unknown.

E-0012 (audited synthetic shuffle probe, 201 prompts in 4 orders, one run per configuration) and E-0015 (audited zero-GPU breakdown of its outputs) refute C-0042 (shuffle agreement as a ranking metric). The configuration that repeated its own answers more often was the benchmark loser at 4.548, 5.155 and 5.357 GiB. On the code-word lookup prompts both configurations almost always began with the word "The", so the first-token score there measured answer format (C-0068). On classification prompts agreement was 0.93 to 0.97 and did not separate the configurations (C-0070). First-token accuracy on the same prompts matched the benchmark's sign at three of four budgets (C-0069), mostly because the knapsack more often answered the code word directly. That is a one-pair, in-sample observation, not a proposed metric.

Verified papers report weak correlations between long-context task categories and position-dependent accuracy, which motivates per-task and per-position reporting. [HELMET, arXiv:2410.02694](https://arxiv.org/abs/2410.02694) · [LongBench, arXiv:2308.14508](https://arxiv.org/abs/2308.14508) · [Lost in the Middle, arXiv:2307.03172](https://arxiv.org/abs/2307.03172)

## Current hypotheses
- **C-0039** (quantization error along the directions that separate the model's own likely next tokens): hypothesized. Its synthetic test E-0011 did not show the predicted pattern (C-0064). Archived prose logit-gap error favours `s0le` (C-0065). Follow-ups C-0057 to C-0063 rest on reasoning only. E-0011 used the same synthetic generator as E-0012, so whether its decision position falls on the preamble token should be checked first, from its code, at zero GPU cost.
- **C-0046** (the knapsack sits in the far tail of a uniform feasible sample): tested by E-0013, which is running.
- **C-0033** (searches pick different near-tied allocations): hypothesized; not yet measured.
- Retrieval mechanisms C-0043 (compressed keys collide), C-0054 (position-dependent access) and C-0055 (payload copy corrupted after the correct record), and C-0056 (retrieval contributes little at target budgets): hypothesized, awaiting a two-record probe and an archived contribution bound.
- Lower-priority diagnostics cover correction of FP16 errors, class preference, repeated queries and calibration draws.

## Tried and dropped
Closed directions:
- reweighted prose divergence;
- margin and spectral selectors;
- synthetic retrieval selectors;
- reference-based context-response scores;
- format-failure explanations;
- shuffle-agreement self-consistency (C-0042; mechanism claims C-0049 to C-0053 parked, queued E-0017 cancelled). Agreement is maximized by a constant answer, so without a correctness anchor it rewards stable errors.

Part swaps and knapsack hybrids are outside scope. Early stopping after a correct prefix remains parked.

## Open questions and next step
The direction needs new theory-derived search metrics or search methods that are not divergence variants and not self-consistency variants, proposed by the main thread's problem search. The lessons from this thread are that a reference-free score needs a correctness anchor, and that synthetic probes must score the answer span, not the first generated token. We don't know yet whether any admissible configuration beats the knapsack. E-0013's uniform sample answers that, and is the highest-value pending result.
~~~

## Vote

The thread's single hypothesis, C-0042, is refuted by an audited locked rule. All five dependent claims explain a metric that does not rank. The remaining queued experiment, E-0017, is cancelled by its own gate. The new observations C-0068 to C-0070 are problem seeds for the main thread's problem search (C-0068 is flagged surprising) and a zero-cost check for T10. They are not hypotheses this thread owns. The PI asked for new metric candidates rather than variants of shuffle agreement, and those belong to the main thread's problem search, not to more T11 iterations. Stopping saves model calls and up to 64 GPU-h.

```vote
next: STOP
focus: [C-0042]
reason: "Shuffle agreement (C-0042) is refuted by the audited E-0012 rule and half of its probe scored a preamble token; its dependent claims are parked, E-0017 is cancelled, and new metric ideas belong to the main problem search."
est_cost_gpu_h: 0
unresolved_fatal: []
kill: []
park: [C-0049, C-0050, C-0051, C-0052, C-0053]
kill_direction: false
exploration_exception: false
calibration_passed: null
split: []
priority: low
escalate: false
escalate_reason: ""
```
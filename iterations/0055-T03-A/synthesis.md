# E-0004 analysis: does resampling repeated questions together remove the archived knapsack advantage? (Thread T03, claim C-0031)

**Summary.** E-0004 tested whether the archived 95% interval for "knapsack minus `s0le`" was too narrow. The worry was that some benchmark questions appear several times in the verdict, so the rows are not independent. I worked from the raw files in `results_inbox/E-0004/results/final/`: `endpoints.json` (interval endpoints per resampling design), `sanity.json` (known-answer tests), `archive_replay.json`, `per_task.json`, `lofo_5155.json`, `discordant.json` and `key_provenance.json`. When all rows of a question are resampled together, the lower endpoint at 5.155 GiB falls from about +0.09 to +0.054 macro points but stays above zero. At 5.762 GiB it is unchanged at +0.39. Both endpoints are positive across their simulation-error bounds, which is the registered falsifier, so C-0031 is refuted. I am confident in the numbers: the archive was reproduced, all sanity checks passed and the audit passed. The 5.155 GiB advantage stays fragile for other reasons, described below.

## Analysis

### 1. Prereg predictions, decision rule, and engine call
- **Claim under test.** C-0031 says that dependence among repeated queries makes the archived interval for "knapsack minus `s0le`" (`s0le` is the J-search pick, J being token-averaged JSD to FP16 on gov_report prose) too narrow at 5.155 GiB. It predicted that the query-clustered 95% interval would include zero at 5.155 GiB.
- **Decision rule as written:**
  - If the query-clustered lower bound is positive at both 5.155 and 5.762 GiB, C-0031 is refuted.
  - If it crosses zero at 5.155 GiB, with the original bound positive and the point estimate preserved, C-0031 is supported.
  - Other patterns retain the claim. Failed validation means inconclusive.
- **Engine call.** There is no `verdict.json` in `results_inbox/E-0004/`, and the prereg has no machine-readable `predictions` block. The engine therefore made no PROMOTE/KILL/HOLD call, and `poc.md` says "prediction not checked". My reading comes from applying the written table directly. The PI should know that the engine's automatic check did not run for this experiment. [OBS:results_inbox/E-0004/poc.md]

### 2. What the raw data shows
The values below are knapsack minus `s0le` on the 8-family macro in points (Qwen3-8B, 16K, HELMET-200 + LongBench-16K). Each is pooled over 3 bootstrap seeds (17/31/53) × 10,000 replicates. [OBS:results_inbox/E-0004/results/final/endpoints.json]

| Budget (GiB) | Point | Row (archive-style) 95% CI | Query-clustered (primary) 95% CI | Query lower-bound sim. error | Query/row variance ratio |
|---|---|---|---|---|---|
| 4.548 | −1.310 | [−2.603, −0.028] | [−2.634, +0.032] | [−2.655, −2.615] | 1.053 |
| **5.155** | **+0.867** | [+0.091, +1.639] | **[+0.054, +1.660]** | **[+0.045, +0.066]** | 1.081 |
| 5.357 | −0.744 | [−1.408, −0.080] | [−1.484, −0.019] | [−1.496, −1.474] | 1.198 |
| **5.762** | **+1.056** | [+0.389, +1.734] | **[+0.392, +1.723]** | **[+0.382, +0.403]** | 0.991 |

**Robustness across seeds and designs.**
- The query lower endpoints per seed at 5.155 GiB are +0.066, +0.047 and +0.054. At 5.762 GiB they are +0.393, +0.397 and +0.389. Every seed is positive. [OBS:results_inbox/E-0004/results/metrics.json]
- Two sensitivity designs agree. With HELMET and LongBench resampled as separate frames, the lower endpoints are +0.058 and +0.384. With LongBench documents clustered by source context, they are +0.066 and +0.387. [OBS:results_inbox/E-0004/results/final/decision_inputs.json]

**Where the dependence lives.** Clustering matters in only a few places [OBS:results_inbox/E-0004/results/final/per_task.json] [OBS:results_inbox/E-0004/results/final/strata.json]:
- msmarco rerank: 123 rows are 41 queries × 3 variants. Its query/row variance ratio is 1.25 at 4.548 GiB.
- kilt_popqa: 200 rows are 134 queries, 66 of them duplicated. Its variance ratio is 1.16 at 4.548 GiB.
- 143 TREC questions are shared across HELMET TREC coarse, TREC fine and LongBench-trec.
- 5 triviaqa questions are shared across HELMET and LongBench.
- Every other task has one row per question.

So the macro variance inflation is only 0.99–1.20× [INFER]. The exec report says msmarco and qasper carry 33% and 24% of macro variance at 5.155 GiB. I could not recompute those shares from the per-task file within this stage, so I take them from the report.

**Known-answer tests: all pass.** [OBS:results_inbox/E-0004/results/final/sanity.json]
- Singleton clusters give the same replicates under row and query resampling.
- Duplicating rows under their own question ID leaves the result unchanged.
- Doubling independent rows narrows the interval by a factor of 0.706 (expected 0.707).
- The exact shared-query covariance is 1/18 (engine Monte Carlo 0.0555). With independent per-task draws it is about 0.
- The row control keeps each task's row count fixed.

**Archive replay.** All 8 archived estimates and intervals were reproduced to 2 decimals. At 5.155 GiB the replay gives +0.867 [+0.113, +1.597]. Validation excluded 0 pairs and found 0 unpaired rows. [OBS:results_inbox/E-0004/results/final/archive_replay.json]

**One small discrepancy.** The archive's own lower bound at 5.155 GiB is +0.113, from 2,000 independent per-task draws with rng(0). E-0004's archive-style row design gives +0.091, with simulation bounds [+0.079, +0.102] that do not cover +0.113. The likely causes are the archive's larger simulation error at 2,000 draws, plus E-0004 sharing draws across budgets (disclosed as deviation 3) [INFER]. So the clustering effect on the 5.155 lower bound is about −0.037 points against the matched row design, or about −0.06 against the archive's printed value. Either way the decision does not change.

### 3. Decision rule applied as written
The query-clustered lower bounds are positive at both targets (+0.054 and +0.392), and simulation error is resolved. This is the "refute C-0031" row of the decision table. The rule still looks appropriate to me.

### 4. Deviations from the prereg and their impact
- **No gold log-prob audit of discordant pairs.** The stored logit passes do not cover these pairs. The prereg allows verified scored pairs to stand without logits. This has no impact on the endpoints, but it leaves the directive's "logit reading" requirement unmet for this diagnostic.
- **HELMET question identity for 8 tasks rests on E-0001's reconstructed prompt-hash map**, not on stored source IDs. A missed merge would only add clusters. Clusters already present (msmarco, popqa, TREC) changed variance by at most about 20%, so a few missed merges are unlikely to move +0.054 below zero [INFER]. This is weak to moderate evidence, and the cheapest check would be source IDs from the HELMET loader.
- **Shared draws across budgets**, a single-seed 10-budget inventory, and missing per-family tables. None of these feed the decision.

### 5. Alternative explanations
- **Bug.** This is unlikely. The archive replay, the exact covariance test and the duplication invariance would catch the plausible bugs.
- **Variance.** This is controlled: 3 seeds and order-statistic bounds all sit above zero.
- **Missed clustering.** This is possible but small, as explained in section 4.
- **A real limit of this result.** It concerns only *sampling* uncertainty over questions on the historical panel. It says nothing about the second source of fragility. In the leave-one-family-out analysis at 5.155 GiB, dropping RAG, ICL or single-document QA (SDQA) pushes the query lower bound below zero: −0.184, −0.396 and −0.296. The 5.155 GiB advantage therefore rests on three families. [OBS:results_inbox/E-0004/results/final/lofo_5155.json]

### 6. Implications for other threads
- **C-0023** (paired variance and dependence limit the prospective joint verdict; status `hypothesized`). On the historical panel, dependence adds at most about 8% variance at the target budgets. If a power limit exists, it comes from per-item variance and the number of fresh items, not from clustering. The fresh six-task verdict has no msmarco and no TREC, the two main clustering sources, so clustering should matter even less there [INFER].
- **C-0036** (does the six-task subset reproduce the 8-family contrasts) and **T07/C-0038** (a uniform feasible sample vs the knapsack on fresh items). The six-task verdict drops SDQA, and dropping SDQA alone already removes significance at 5.155 GiB on the archive. That is a warning for the prospective test. The fresh six-task contrast should be checked directly rather than assumed to inherit the 8-family result [INFER].

## Open questions
- **Does the knapsack-minus-`s0le` sign at 5.155 GiB survive on the six-task macro alone?** The cheapest check is C-0036's CPU replay on stored outputs, about 0.5 CPU-h. That belongs to whichever thread owns C-0036, not T03.
- **Do stored HELMET source IDs confirm the reconstructed prompt-hash clusters?** This is a CPU check, and only worth running if someone cites the clustered interval as decisive.

## Ranked shortlist
1. Record C-0031 as refuted and close T03. This thread has no further experiment worth its cost.
2. Hand the two observations below to the threads that own C-0023 and C-0036, at no cost.

## Knowledge updates

```claims-jsonl
{"op":"update","id":"C-0031","status":"refuted","evidence":[{"type":"experiment","ref":"E-0004"}],"notes":"E-0004 (joint resampling of all rows of an underlying question, 3 seeds x 10,000 replicates, audited pass) kept the knapsack-minus-s0le 8-family macro lower 95% bound positive at both targets: +0.054 [sim bounds +0.045,+0.066] at 5.155 GiB and +0.392 [+0.382,+0.403] at 5.762 GiB, meeting the registered falsifier; separate-frame and document-clustered sensitivities agree."}
{"op":"add","id":"C-0080","kind":"observation","title":"Question clustering barely widens archived intervals","statement":"On the archived Qwen3-8B 16K knapsack-minus-s0le 8-family macro, resampling all rows of an underlying question together changes the bootstrap variance by a factor of only 1.05, 1.08, 1.20 and 0.99 at 4.548, 5.155, 5.357 and 5.762 GiB relative to independent row resampling, because repeated questions exist only in msmarco rerank (41 queries x 3 variants), kilt_popqa (66 of 134 queries duplicated) and 143 TREC / 5 triviaqa questions shared across benchmarks.","status":"observed","evidence":[{"type":"experiment","ref":"E-0004"}],"parents":["C-0031"],"predictions":["On the fresh six-task verdict (json_kv, kilt_nq, kilt_triviaqa, kilt_hotpotqa, banking77, clinic150), which contains neither msmarco nor TREC, the query-clustered over row-bootstrap variance ratio stays below 1.1 at both target budgets."],"falsified_by":"A query-clustered over row-bootstrap variance ratio above 1.2 for the knapsack-minus-arm macro on the fresh six-task verdict at 5.155 or 5.762 GiB.","source":"A"}
{"op":"add","id":"C-0081","kind":"observation","title":"5.155 GiB knapsack edge rests on three families","statement":"In the archived Qwen3-8B 16K verdict, the knapsack-minus-s0le 8-family macro advantage at 5.155 GiB (+0.87 points) loses its positive query-clustered 95% lower bound when any one of the RAG, ICL or single-document-QA families is dropped (lower bounds -0.18, -0.40, -0.30), while dropping any other family leaves it positive.","status":"observed","evidence":[{"type":"experiment","ref":"E-0004"}],"parents":["C-0031"],"predictions":["A six-task macro that omits single-document QA gives a knapsack-minus-s0le lower 95% bound at or below zero at 5.155 GiB on the archived outputs."],"falsified_by":"A positive query-clustered lower 95% bound for knapsack minus s0le at 5.155 GiB on the archived six-task macro (json_kv, kilt_nq, kilt_triviaqa, kilt_hotpotqa, banking77, clinic150).","source":"A"}
{"op":"update","id":"C-0023","notes":"E-0004 shows question-level dependence inflates paired macro variance by at most about 8% at the target budgets on the historical panel (query/row variance ratio 1.08 at 5.155, 0.99 at 5.762 GiB); any power limit must come from per-item variance and fresh-item counts rather than clustering."}
```

```graveyard-jsonl
{"claim_ids":["C-0031"],"summary":"Hypothesis that repeated evaluation questions make the archived 95% interval for the knapsack-minus-s0le 8-family macro advantage on Qwen3-8B 16K too narrow, so that the 5.155 GiB advantage is not significant once questions are resampled jointly.","reason":"Audited experiment E-0004 resampled all rows of each underlying question together (3 seeds x 10,000 replicates) and the lower 95% bound stayed positive at 5.155 GiB (+0.054 macro points, simulation bounds +0.045 to +0.066) and 5.762 GiB (+0.392), with question clustering changing variance by only about 8% at the target budgets.","revive_if":"Stored HELMET source identifiers reveal substantial question merges missed by the reconstructed prompt-hash map (enough to raise the 5.155 GiB query/row variance ratio above about 1.3), or a new verdict panel contains many repeated questions or prompt variants per query."}
```

```threads
threads:
  - problem: C-0014
    key_hypothesis: C-0023
    key_solution: null
    why: "Repeated questions are ruled out as the reason the historical knapsack edge looks significant, so whether the fresh six-task verdict can resolve the target effects now depends on per-item variance and fresh-item counts (C-0023)."
```

No new literature searches were run in this stage (pure re-analysis of stored outputs). No queued experiments of this thread exist, so no queue cancellation.

~~~brief
**What changed.** The worry that repeated benchmark questions made the knapsack's historical win at 5.155 GiB look more certain than it is has been tested and ruled out.
**Question.** Some verdict questions appear several times: as prompt variants in msmarco and popqa, and shared between TREC tasks. Does treating those repeats as one unit widen the 95% interval for "knapsack minus our J-search pick s0le" enough to include zero at 5.155 GiB?
**Result.** No. With all rows of a question resampled together, the lower end of the interval at 5.155 GiB moves from about +0.09 to +0.054 macro points, and at 5.762 GiB it stays at +0.39. Both are still above zero. Repeats add only about 8% variance at the two target budgets. Separately, the 5.155 GiB win depends on three task families: dropping RAG, in-context learning or single-document QA alone removes its significance.
**Why we think so.** This was tested by an audited experiment (E-0004, CPU only, 3 seeds × 10,000 resamples). It reproduced the archived intervals exactly first and passed all known-answer checks.
**What would prove it wrong.** Stored HELMET source IDs revealing many repeated questions that the reconstructed matching missed.
**Disagreements.** None yet. The other model reviews this result independently.
**Next.** Close this thread at 0 GPU-hours. The open risk moves to the fresh six-task verdict: it drops single-document QA, and the six-task-only contrast at 5.155 GiB should be checked on stored outputs (about 0.5 CPU-hours) before the prospective test relies on it.
~~~

~~~research-md
# Repeated queries and the archived knapsack interval — research overview
## Problem
The charter's success test needs a positive lower 95% bound against the knapsack baseline at 5.155 and 5.762 GiB (Qwen3-8B, 16K). The historical knapsack-minus-s0le advantage at 5.155 GiB was barely significant: +0.87 macro points, interval [+0.11, +1.60]. (s0le is the configuration picked by our J search, where J is the average divergence from the FP16 model on prose.) Some verdict questions appear several times: msmarco has 3 prompt variants per query, popqa has duplicates, and TREC questions are shared across three tasks. If those repeats were treated as independent rows, the interval would be too narrow. That would change how we read the historical baseline gap and how we plan the prospective verdict.
## What is established
- E-0004 (joint resampling of repeated questions, audited, CPU only) refuted claim C-0031 (repeated queries make the archived interval too narrow).
  - Resampling all rows of a question together keeps the lower bound positive: +0.054 points at 5.155 GiB and +0.392 at 5.762 GiB.
  - Separate-benchmark and source-document sensitivities agree.
- C-0080 (question clustering barely widens intervals): clustering changes the paired-score variance by a factor of 1.05–1.20 across the four budgets, and by 1.08 and 0.99 at the two targets. This was tested by the same audited experiment.
- C-0081 (the 5.155 GiB edge rests on three families): dropping RAG, in-context learning or single-document QA alone pushes the clustered lower bound below zero (−0.18, −0.40, −0.30). Dropping any other family leaves it positive. Same audited experiment.
## Current hypotheses
None remain in this thread. The question behind C-0031 now feeds C-0023 (paired variance and dependence limit the prospective joint verdict; hypothesized, owned elsewhere). Dependence is no longer a plausible main limiter, so per-item variance and the number of fresh items are what decide power.
## Tried and dropped
- C-0031, repeated-query dependence: refuted by E-0004. It would only be revived if stored HELMET source IDs show many missed question merges, or if a new panel has many variants per query.
## Open questions and next step
- The fresh six-task verdict (json_kv, three KILT RAG tasks, banking77, clinic150) drops single-document QA. On the archive, dropping that family alone removes significance at 5.155 GiB. We don't know yet whether the six-task contrast keeps its sign at 5.155 GiB. The cheapest check is a CPU replay on stored outputs (claim C-0036, about 0.5 CPU-hours), run by whichever thread owns C-0036.
- HELMET question identity for 8 tasks comes from a reconstructed prompt-hash map. Cross-checking it against stored source IDs is only worth doing if someone treats the clustered interval as decisive.
- Next step for this thread: stop.
~~~

## Vote
E-0004 answered this thread's only hypothesis with a clean, audited, decision-rule refutation. This thread has nothing queued and no further cheap experiment would change the picture, so it should stop. The two observations go to the threads that own C-0023 (verdict power) and C-0036 (six-task subset). C-0081 is the most useful hand-off: it warns that the fresh six-task verdict may not inherit the 5.155 GiB significance. The refutation needs the reviewer's independent verdict at this A gate. I am not escalating, because the result is negative, cheap, and does not change any charter-level decision.

```vote
next: STOP
focus: [C-0031]
reason: "E-0004 (audited) refuted C-0031: resampling repeated questions together keeps the knapsack's lower 95% bound positive at 5.155 (+0.054) and 5.762 GiB (+0.392), so this thread is finished."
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
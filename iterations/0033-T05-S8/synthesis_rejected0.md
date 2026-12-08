E-0003 (replay of the Qwen3-8B compression search) stopped at its preregistered feasibility gate. The ledger-recorded replay recovered 4 of 50 archived first-round proposals, and the available timings did not establish that three complete searches and their benchmarks would fit within 64 GPU-hours. [OBS:E-0003] **C-0033 (independent search seeds select distinct allocations that tie on prose fidelity but differ on benchmarks) remains hypothesized at both memory targets.** The audit passed for the feasibility result. No run selected a final allocation. [OBS:experiment/audit.json] [OBS:experiment/results]

## 1. Convergent

**Registered decision.** At each of 5.155 and 5.762 gibibytes (GiB), seeds 1, 2 and 3 were to complete 200 rounds of 50 proposals. Support required distinct picks, each more than 0.3 standardized allocation units from the archived pick and within the measured repeatability band for log-J, the prose-fidelity score. The best and worst new picks also had to differ by at least 1 macro point on the historical eight-family HELMET-200 and LongBench-16K benchmark panel. A paired 95% query-bootstrap interval extending below 1 point would weaken support even if the observed range met the threshold. [OBS:experiment/prereg.md]

Identical picks across the three seeds would defeat distinctness. A range below 0.4 macro points among distinct near-ties would defeat the predicted benchmark spread. A confirmed prose gap outside repeatability would reopen the question of search convergence. Insufficient distance, an intermediate range, failed checks or incomplete runs leave the corresponding clauses unresolved. [OBS:experiment/prereg.md]

**Raw result.** An archive hit means that a proposal's serialized allocation matched a stored key. All hits were in historical round-one rows 520–569. The known-answer baseline for seed 0 was all 50 candidates in their original order. The following counts come from recounting the saved proposal positions. [OBS:experiment/results]

| Seed and first-round run | Exact archive hits | Historical rows recovered |
|---|---:|---|
| 0, ledger-recorded | 4/50 (8%) | 521, 527, 529, 543 |
| 0, earlier run without a job-ledger entry | 5/50 (10%) | 520, 521, 522, 527, 529 |
| 1 | 8/50 (16%) | 520, 521, 522, 527, 529, 542, 543, 544 |
| 2 | 5/50 (10%) | 521, 522, 529, 543, 544 |
| 3 | 0/50 (0%) | None |

Across the three new-seed batches, mean exact reuse was **8.7%, with a sample standard deviation of 8.1 percentage points**. These proposals precede feedback from any new model evaluation. They measure first-round reuse only. A serialized miss can still represent a nearby or equivalently encoded allocation. [OBS:experiment/results] [INFER]

All six starting-pool lookups returned the cached scores in every saved run. This establishes successful retrieval for those six keys. Independent prose rescoring and all three outcome sanity tests remained unperformed: zero distance for equivalent serializations, zero range for identical outputs, and a one-point range after planting a one-point increase. The uncompleted two-round A100 submission has no saved result establishing its execution status. [OBS:experiment/results] [OBS:experiment/exec_report.md]

**Decision at each target.** At **5.155 GiB**, the incomplete-run rule applies. At **5.762 GiB**, the same rule applies independently. Neither target produced picks, allocation distances, a prose-repeatability band, per-task outputs, a benchmark range or a paired interval. Consequently, neither support nor either scientific falsifier was observed. No pending experiment belongs to this thread, so no cancellation follows. [OBS:experiment/prereg.md] [OBS:experiment/results] [OBS:PROMPT.md]

## 2. Divergent

- **A — The repeated-seed gate also failed in the saved outputs.** The two seed-0 attempts shared three archived hits. Starting from the same 520 measured configurations, their logs already differed in the number of candidates on the predicted front, the set judged competitive before final selection: 15,308,028 in the unledgered attempt versus 15,255,604 in the ledgered one. Both used the same reported script, image and L40S GPU type. This locates an intermediate discrepancy before model evaluation. One side has a saved log and checksum but lacks job-ledger verification. The historical replay failure stands on the ledgered run alone. [OBS:experiment/results/logs_text] [OBS:experiment/results/provenance.json]
- **A — The archived baseline has an unmeasured source of uncertainty.** `s0le` is the allocation selected by one archived prose-fidelity search. Its measured comparison with knapsack remains valid for those particular allocations. How much that comparison varies over independent search runs is unknown. Future method comparisons need independent replicates or verified reproducibility. The uniform-sampling thread asks a different question and can continue. [OBS:knowledge/claims.jsonl] [INFER]
- **A — Two affordability calculations give different thresholds.** At zero reuse, the executor estimated **112.8–167.2 GPU-hours** for three searches before benchmarks. It added proposal time to a per-miss proxy derived from whole-search time, which already includes some proposal work. A sensitivity calculation subtracting 200 rounds of proposal overhead at 119–139 seconds per round gives approximately 8.8–14.5 seconds per miss and **93–144 GPU-hours** at zero reuse. Search alone would need roughly **53–72%** reuse under the first model or **40–66%** under the second to fit in 64 GPU-hours. The correction transfers first-round L40S timing to a historical run of unknown GPU type. Neither calculation measures later reuse, actual miss cost, or the benchmark and repeat-scoring reserve. [OBS:experiment/results/cost_sensitivity.json] [INFER]
- **A — Reconcile the compute charge.** The audit and budget record show 0.7996 GPU-hours. Four ledgered jobs sum to 0.2456 GPU-hours, with a further 0.3083 GPU-hours attributed to the unverified attempt. Counting each listed amount once gives about 0.554 GPU-hours. Counting the ledgered subtotal twice nearly reproduces the charge. This identifies a specific reconciliation check, but the arithmetic alone cannot establish which jobs should be charged. [OBS:experiment/audit.json] [OBS:experiment/results/provenance_run.txt] [OBS:prev/decision.yaml] [INFER]
- **B — The cache explanation has a concrete limit.** Duplicate rows can change which historical position is reported for a hit. They cannot explain the 46 serialized keys absent in the ledgered replay. Equivalent effective allocations with different encodings remain possible because the identity test was skipped. The cache also omitted scoring provenance. Its six successful lookups do not validate score compatibility. [OBS:experiment/code/e0003_replay.py] [OBS:experiment/results/replay_s0_r1_rep.json] [INFER]
- **B — The execution summaries differ in reliability.** The revised report agrees with the raw recount and the incomplete-run decision. The earlier summary's claims of passed sanity checks and zero GPU usage conflict with the saved records. The suggested 0.1 GPU-hours for a two-round diagnostic that actually evaluates misses lacks a timing basis. A additionally identified that the existing script returns a missing value on a miss and has conflicting partition settings. Resubmitting it unchanged would not yield an interpretable adaptive second round. [OBS:experiment/exec_report.md] [OBS:experiment/results] [OBS:experiment/code/e0003_replay.py] [INFER]

## 3. Conflicts

| Question | Surviving disagreement | Cheapest resolving action and cost |
|---|---|---|
| How reproducible is the search at fixed seed? | A treats the differing logs as evidence of run-to-run variability. B emphasizes unresolved encoding, random-state and environment differences. The saved outputs disagree, but only one seed-0 attempt is ledger-verified. [OBS:experiment/results/provenance.json] | Compare recorded code hashes, archived seed, initialization, encodings and environments at **0 additional GPU-hours**. If reproducibility matters to a method comparison, ledger a same-input replay and compare complete proposal identities and intermediate front counts. A's deterministic-settings and CPU-surrogate check was estimated at **about 0.2 GPU-hours**, provisionally. [INFER] |
| Can the full experiment fit? | A's corrected historical-rate model makes fitting look unlikely at the observed first-round reuse. B retains the registered conclusion that affordability was unestablished. Neither has a measured 200-round reuse trajectory. [OBS:experiment/results/cost_sensitivity.json] | Inspect archived search and benchmark timing records at **0 additional GPU-hours**. If insufficient, time actual misses and price repeats and up to six benchmarked picks before estimating completion. The GPU cost of that diagnostic remains unknown. [INFER] |
| Which question should be pursued next? | B prioritizes reproducing the search. A prioritizes asking whether *existing* distant allocations tied on prose differ on benchmarks. The latter cannot tell us whether independent searches select those allocations. [OBS:candidates/A.md] [OBS:candidates/B.md] | At **0 additional GPU-hours**, check whether a method thread needs replay and whether archived timings can price the separate near-tie diagnostic, including its missing prose-repeatability band. Those checks determine which proposal merits a preregistration. [INFER] |

## 4. Dropped

- **Absolute infeasibility and the combined 93–167 GPU-hour range.** The first claim exceeds the measurements. The combined range mixes endpoints from different zero-reuse models. The registered stop requires only failure to establish affordability. [OBS:experiment/prereg.md] [OBS:experiment/results/cost_sensitivity.json]
- **A particular CUDA operation as the established cause, variability “on every run,” and equal within-seed and across-seed variation.** An unseeded generator or ordering difference is also plausible. Missing archive positions conceal overlap among unarchived proposals. Recurring rows 521 and 529 are real, but attributing them to a deterministic front-swap component remains speculative. [OBS:experiment/results/logs_text] [OBS:experiment/results] [INFER]
- **An immediate budget correction or a definitive 0.554 GPU-hour total.** One attempt's provenance and the source of the posted charge still require reconciliation. [OBS:experiment/results/provenance_run.txt] [OBS:experiment/audit.json]
- **Using an archive subset to decide C-0033.** A locked subset could diagnose benchmark spread conditional on prose ties. It cannot test search selection or establish a new allocation method. G-0091 (the parked archive test for the prevalence of knapsack-beating configurations, estimated at about 300 A100 GPU-hours) stays parked. No fabricated citation was identified in either candidate. [OBS:knowledge/graveyard.jsonl] [OBS:reviews/R1.md] [OBS:reviews/R2.md] [INFER]

## 5. Ranked shortlist

1. **Return this thread to low-priority feasibility planning.** Inspect replay provenance, the first divergent front count, timing traces and the budget entry. These checks cost zero additional GPU-hours and address the actual reasons the run stopped. [INFER]
2. **Verify same-seed replay if a search-method comparison needs it.** Save complete identities for both batches and use logged replicates to distinguish run variability from archive drift. Following misses into round two requires real scores. [INFER]
3. **Price a separate archive near-tie diagnostic.** Under a locked selection rule, about three allocations per target from the 10,520-configuration archive could test for a one-point benchmark range among distant prose ties. Include repeat scoring and benchmarks in the estimate. A proposes pausing if six configurations exceed about 30 GPU-hours. This is a suggested diagnostic budget, not a registered gate. Metric and method threads retain priority. [OBS:candidates/A.md] [INFER]

## 6. Knowledge updates

```claims-jsonl
{"op":"update","id":"C-0033","status":"hypothesized","evidence":[{"type":"experiment","ref":"E-0003"}],"notes":"The audited replay stopped at the feasibility gate at both 5.155 and 5.762 GiB. No complete search selected an allocation, so distinctness, distance, prose equivalence and benchmark spread all remain untested."}
{"op":"add","id":"C-0064","kind":"observation","title":"Archived first-round proposals failed exact replay","statement":"In the Qwen3-8B archive-only replay on L40S, the ledgered seed-0 run matched 4 of 50 archived proposals, an earlier unledgered seed-0 output matched 5 with 3 hits shared, and new seeds 1, 2 and 3 matched 8, 5 and 0 respectively out of 50 proposals each.","status":"observed","evidence":[{"type":"experiment","ref":"E-0003"}],"parents":["C-0033"],"predictions":["Recounting exact serialized hits in the ledgered seed-0 output returns 4 of 50 against the historical requirement of 50 in order."],"falsified_by":"A provenance-verified recount showing a different hit count for any named saved batch would contradict the corresponding count.","source":"both"}
{"op":"add","id":"C-0065","kind":"observation","title":"Full search affordability remains unverified","statement":"For three 200-round Qwen3-8B searches, two historical-rate cost models give zero-reuse search-only estimates of 112.8–167.2 and 93–144 GPU-hours, while later-round reuse, actual miss timings and benchmark reserves remain unmeasured against a 64 GPU-hour total cap.","status":"observed","evidence":[{"type":"experiment","ref":"E-0003"}],"parents":["C-0033"],"predictions":["Under the overhead-adjusted assumptions, search alone requires approximately 40–66 percent exact reuse to fit in 64 GPU-hours."],"falsified_by":"Recalculation from the stated historical rates and proposal-overhead assumptions yielding different zero-reuse totals would invalidate the corresponding model arithmetic.","source":"A"}
```

```threads
threads:
  - problem: C-0011
    key_hypothesis: C-0033
    key_solution: null
    why: "Independent search replicates would show whether the archived prose-score winner is representative, but the replay stopped before either target produced a pick."
  - problem: C-0014
    key_hypothesis: C-0031
    key_solution: null
    why: "Clustering repeated queries tests whether the historical verdict overstates precision."
  - problem: C-0015
    key_hypothesis: C-0032
    key_solution: null
    why: "Repeating calibration at fixed allocations isolates variation due to the calibration draw."
  - problem: C-0016
    key_hypothesis: C-0041
    key_solution: null
    why: "Paired answer transitions reveal whether compression corrects reference errors."
  - problem: C-0019
    key_hypothesis: C-0055
    key_solution: null
    why: "A record-selection and payload-copy probe can distinguish two sources of retrieval failure."
  - problem: C-0020
    key_hypothesis: C-0025
    key_solution: null
    why: "Within-pair ordering tests whether the classification gain includes improved discrimination."
  - problem: C-0021
    key_hypothesis: C-0027
    key_solution: null
    why: "Blinded entity adjudication can test whether the retrieval-assisted answering advantage survives rescoring."
  - problem: C-0035
    key_hypothesis: C-0034
    key_solution: null
    why: "Opposing key- and weight-precision rankings would make a retrieval comparison informative."
  - problem: C-0036
    key_hypothesis: null
    key_solution: null
    why: "The six-task and historical eight-family contrasts require a direct comparison on aligned outputs."
```

~~~brief
**What changed.** E-0003 (the Qwen3-8B search replay) established that the archived first round failed exact replay, while the effect of search seeds on final performance remains unknown.

**Question.** Do independent compression searches select different allocations that tie on prose fidelity but differ by at least one benchmark macro point?

**Result.** C-0033 (seed-dependent selection of distant prose-score near-ties) remains a hypothesis at 5.155 and 5.762 gibibytes. No run produced a final pick at either budget.

**Why we think so.** In the audited feasibility experiment, the ledger-recorded original-seed replay matched 4 of 50 historical proposals. An earlier same-seed output matched 5, including 3 shared hits, but lacked a job-ledger entry. Three new seeds matched 8, 5 and 0 proposals out of 50 each. We do not know later reuse or total benchmark cost, so completion within 64 graphics processing unit hours was unverified.

**What would prove it wrong.** Three complete searches selecting the same allocation would defeat distinctness. A spread below 0.4 macro points among distinct prose ties would defeat the predicted benchmark spread at that target.

**Disagreements.** One model prioritizes replay diagnosis. The other favors measuring benchmark spread among archived prose ties, which answers a separate question.

**Next.** Inspect saved code, random-state settings and timing records, and reconcile the 0.7996-hour charge with 0.2456 ledgered hours and 0.3083 additional unverified hours. These checks require zero additional graphics processing unit hours.
~~~

~~~research-md
# Mixed-precision search for long-context models — research overview

## Problem

We seek a benchmark-free method for allocating weight precision, key/value cache precision and pruning under a hard memory limit. A locked allocation must beat both a sensitivity-based knapsack and a preset grid on fresh items at 5.155 and 5.762 gibibytes, with no significant loss on the historical panel. The fresh verdict covers synthetic retrieval, three knowledge-intensive question-answering tasks and two classification tasks.

C-0001 (archived eight-family comparison) records one allocation per method at each budget. Knapsack beat the archived Qwen3-8B prose-search pick by 0.87 macro points at 5.155 gibibytes (paired 95% interval +0.11 to +1.60) and 1.06 at 5.762 (+0.38 to +1.75). At 4.548 gibibytes it lost 1.31 macro points despite gaining 19 points on synthetic retrieval. C-0003 (the existing pool's retrospective ceiling) records that even perfect selection among five independent candidates fell short of knapsack by 1.01 and 0.92 macro points at the two target budgets.

## What is established

E-0003 (audited first-round search replay) established a reproducibility limit. The ledger-recorded original-seed replay recovered 4 of 50 historical proposals. Three new seeds recovered 8, 5 and 0 of 50. A second saved original-seed output differed before final proposal selection, but lacks a measured-job ledger entry. The archived baseline comparisons remain measurements of the selected allocations. Variation across final search picks has never been measured.

Previously verified literature supports reporting long-context tasks and retrieval positions separately because capabilities can vary by task and information position. No audited project experiment has established why knapsack wins. E-0001 (fresh-item and baseline-output audit) ended inconclusively because the required 200-item grid evaluation was unavailable. Its preliminary counts range from 373 fresh synthetic-retrieval clusters to 2,392 clinic-classification clusters. The archived long-context benchmark, passage reranking and question-classification tasks had no fresh clusters in that audit.

## Current hypotheses

C-0033 (search seeds select distant prose-score near-ties) remains hypothesized. Three completed independent searches per registered comparison would test whether the picks differ in allocation, tie within measured prose repeatability and span at least one benchmark macro point. The replay reached none of these measurements.

C-0039 (compression error along likely-token distinctions) predicts greater total hidden-state error for knapsack but less error along directions distinguishing the leading token from competitors. E-0011 (full prose projection test) checks both orderings against the same 16-bit reference. Archived aggregate logit error favors the prose-search pick at both budgets. If the projected ordering reverses, E-0018 (matched competitor substitution) asks whether the effect follows the current competitors, the leading token or geometry shared among plausible tokens. Confidence, document sampling, extreme observations and context position are competing explanations. All remain hypotheses.

Other live tests ask whether a uniform feasible sample contains competitive configurations, whether shuffling answer-preserving inputs predicts allocation quality, whether module precision thresholds explain damage, and whether compression corrects reference errors. Memory accounting, task weights, calibration draws, repeated queries and classification preference shifts remain open. At the lowest budget, a two-record probe can separate similar-key confusion, position preference and corruption while copying the selected payload. Returning an obsolete value requires a repeated-key test.

## Tried and dropped

Closed directions include reweighting prose divergence, margin and spectral selectors, synthetic retrieval selectors, reference-based context-response scores and format-failure explanations. Part swaps and knapsack hybrids are outside scope. G-0091 (the archive search for knapsack-beating configurations) remains parked at an estimated 300 A100 graphics processing unit hours. Early stopping after a correct prefix remains parked pending stored stop decisions.

## Open questions and next step

We do not know whether the archived search pick is representative. First inspect saved proposal code, encodings, random-state initialization, environment and timing records at zero additional graphics processing unit hours. Reconcile the posted compute charge. If a search-method comparison needs verified reproducibility, repeat the original seed with complete proposal identities. Benchmarking a few archived prose ties could diagnose score ambiguity, but requires a separately priced repeatability band and cannot establish which configurations a search selects.

Higher-priority metric and method work can continue. Check the archived top-two token-gap ordering and availability of aligned hidden states, then read the audited projection result. Memory recounting, retrieval's contribution to the score gap, and repeated-key and position coverage remain independent checks.
~~~
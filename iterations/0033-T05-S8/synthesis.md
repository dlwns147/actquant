E-0003 (the Qwen3-8B compression-search replay) stopped before any search selected a final allocation. The ledger-recorded replay recovered 4 of 50 archived first-round proposals, and the available timings did not establish that the full experiment would fit within 64 GPU-hours. The audit supports that feasibility decision. **C-0033 (independent searches select different allocations that tie on prose fidelity but differ on benchmarks) remains hypothesized at both memory targets.** [OBS:results_inbox/E-0003/audit_codex.md] [OBS:results_inbox/E-0003/results/replay_s0_r1_rep.json]

## Convergent

**Registered test.** At each of 5.155 and 5.762 gibibytes (GiB), three new seeds were to complete 200 rounds of 50 proposals. Support required distinct final picks, each more than 0.3 standardized allocation units from the archived pick and within the measured repeatability band of its log-J score. J measures how closely the compressed model reproduces the 16-bit reference model’s next-token predictions on prose. The highest and lowest new picks also had to differ by at least 1 macro point on the eight-family historical HELMET-200 and LongBench-16K panel. A paired 95% query-bootstrap interval extending below 1 point would weaken support even if the observed range reached 1. [OBS:results_inbox/E-0003/prereg.md]

Convergence of all three picks would defeat the distinct-allocation prediction. For distinct near-ties, a range below 0.4 points would defeat the spread prediction on this panel, with generalization unresolved if the interval included 1 point. A confirmed prose gap beyond repeatability would send objective convergence back to hypothesis development. Intermediate results, failed checks, or incomplete runs leave unresolved clauses open. Before proceeding, the replay had to reproduce archived identities in order, agree with a repeat, and justify the full cost including checks and benchmarks. [OBS:results_inbox/E-0003/prereg.md]

**Raw replay results.** Each saved L40S run began from 520 measured configurations. An exact serialized allocation match retrieved a stored J score from the 10,520-row archive. A miss returned a missing value. The archived first-round batch occupied rows 520–569. The table recounts nonmissing positions in the five saved proposal files. [OBS:results_inbox/E-0003/code/e0003_replay.py] [OBS:results_inbox/E-0003/results]

| Seed and run | Exact archive hits / 50 proposals | Archive row positions recovered | Job-ledger provenance |
|---|---:|---|---|
| 0, first | 5/50 | 520, 521, 522, 527, 529 | A hashed log exists, but the job has no ledger row. |
| 0, repeat | 4/50 | 521, 527, 529, 543 | Recorded |
| 1 | 8/50 | 520, 521, 522, 527, 529, 542, 543, 544 | Recorded |
| 2 | 5/50 | 521, 522, 529, 543, 544 | Recorded |
| 3 | 0/50 | None | Recorded |

The recorded seed-0 replay alone fails the historical known-answer check, which required all 50 proposals in order. Across three new seeds, first-round reuse averaged **8.7%**, with a sample standard deviation of **8.1 percentage points**. All six starting-pool lookups returned their stored scores in each saved run. That verifies retrieval only. The evaluator never independently rescored prose, and the three outcome checks remained untested: zero distance for equivalent serializations, zero score range for identical outputs, and a one-point range after planting a one-point increase. [OBS:results_inbox/E-0003/results] [OBS:results_inbox/E-0003/exec_report.md]

| Target | Decision under the registered rule |
|---|---|
| 5.155 GiB | Incomplete. No locked picks, allocation distances, fixed-input prose repeatability, benchmark range, or paired interval were obtained. C-0033 stays hypothesized. [OBS:results_inbox/E-0003/results/metrics.json] |
| 5.762 GiB | Incomplete. The same first-round stop preceded selection at this target. Convergence and all three support thresholds remain untested here as well. [OBS:results_inbox/E-0003/results/metrics.json] |

The second archived round and the two final archived picks were never verified. A two-round A100 submission has no recorded result, and its execution status is unknown. The revised execution report agrees with the raw hit counts and the incomplete outcome. The thread has no pending experiment to cancel. [OBS:results_inbox/E-0003/exec_report.md] [OBS:STATE.yaml]

## Divergent

- **A — fixed-seed self-agreement.** The seed-0 attempts used the same recorded inputs, seed, script and GPU type. They shared three archived hits, rows 521, 527 and 529, but proposed different batches. Their logs already differed before final selection: the model-predicted trade-off front contained 15,308,028 candidates in the first attempt and 15,255,604 in the ledger-recorded repeat. The saved comparison therefore fails self-agreement, with one side unverified. The logs give a specific intermediate result to inspect. They do not distinguish nondeterministic GPU computation from an uncontrolled random generator or ordering difference. [OBS:results_inbox/E-0003/results/provenance.json] [OBS:results_inbox/E-0003/results/logs_text] [INFER]
- **A — meaning for the baseline.** `s0le` is the archived allocation selected by the J search. Its historical gap against the sensitivity-based knapsack is a comparison of fixed allocations from one search draw. The benchmark variation across independent searches is unknown. Future method comparisons should measure independent runs, including repeats within seed if seed effects matter. This caveat also applies when interpreting the uniform-feasible-sampling thread’s baseline, without changing that thread’s design. Rows 521 and 529 recur in four of five attempts, suggesting a recurrent subset of proposals. Whether front swaps explain that subset is speculation. [OBS:results_inbox/E-0003/results] [INFER] [SPEC]
- **A — cost sensitivity.** The executor added 119–139 GPU-seconds of proposal work per round to a miss-cost proxy derived from **whole-search** costs of 31–48 GPU-hours per roughly 10,000 evaluations. That calculation gives **112.8–167.2 GPU-hours** for three searches at zero reuse and requires **53–72%** reuse for search alone to fit. Subtracting estimated historical proposal work first gives approximately 8.8–14.5 seconds per miss under the paired endpoint assumptions, **93–144 GPU-hours** at zero reuse, and a **40–66%** required reuse rate. This second calculation assumes first-round L40S timings represent 200 historical rounds on hardware of unknown type. Both calculations exclude benchmarks and repeat scoring. [OBS:results_inbox/E-0003/results/cost_sensitivity.json] [OBS:results_inbox/E-0003/results/provenance_run.txt] [INFER]
- **A — accounting discrepancy.** The audit and project budget carry **0.7996 GPU-hours**. Four recorded jobs total **0.2456 GPU-hours**. A fifth, unledgered job contributes an estimated **0.3083 GPU-hours**, giving about **0.554 GPU-hours** if included once. Counting the ledgered subtotal twice gives approximately the booked charge. The arithmetic warrants reconciliation with scheduler records before changing the budget. [OBS:results_inbox/E-0003/audit.json] [OBS:results_inbox/E-0003/results/provenance_run.txt] [OBS:STATE.yaml] [INFER]
- **B — limits of exact matching.** Duplicate keys can change which archive row is reported for a hit. They cannot explain 46 proposed serialized keys absent from the entire archive in the recorded seed-0 replay. Different encodings of effectively equivalent allocations remain possible because the identity check was skipped. The cache also omitted scoring provenance. Code, environment, hardware, or archived-seed differences could contribute to the historical mismatch. The within-seed log difference requires its own check. [OBS:results_inbox/E-0003/code/e0003_replay.py] [OBS:results_inbox/E-0003/results/replay_s0_r1_rep.json] [INFER]
- **B — execution-report corrections.** The earlier stdout summary’s claims of passed sanity checks and zero GPU-hours conflict with the saved results and job ledger. The revised report’s estimate of about 0.1 GPU-hours for a two-round diagnostic with real miss evaluations lacks a measured miss time. A separately identified obstacle is that the existing script returns missing values on misses, so advancing it unchanged would feed those values into round two. Its A100 submission also contains conflicting partition settings. [OBS:results_inbox/E-0003/exec_stdout.md] [OBS:results_inbox/E-0003/exec_report.md] [OBS:results_inbox/E-0003/results/jobs] [OBS:results_inbox/E-0003/code/e0003_replay.py]

## Conflicts

| Question | Surviving disagreement | Cheapest resolving action and cost |
|---|---|---|
| How reproducible is a fixed seed? | A interprets the two saved attempts as evidence of run-to-run nondeterminism. B emphasizes the single ledger-recorded attempt and the unresolved historical environment. Both saved batches and front counts differ, but the frequency and cause are unknown. [OBS:results_inbox/E-0003/results/provenance.json] | Compare code hashes, encoding, seed initialization and recorded environments at zero additional GPU-hours. If reproducibility matters to a method comparison, record two same-seed replays with full ordered proposals and intermediate front counts. A estimated about 0.2 GPU-hours for a small determinism diagnostic. A central processing unit surrogate with deterministic algorithms enabled tests a specific explanation. [INFER] |
| Can the complete test fit? | A expects the measured reuse rates to put three searches over budget. B concludes only that affordability was unproven. First-round reuse precedes adaptive feedback, and neither miss latency nor the benchmark reserve was measured. [OBS:results_inbox/E-0003/results/cost_sensitivity.json] | Read stored trace and benchmark timings at zero additional GPU-hours. If they are inadequate, time a real miss before pricing any multi-round trial. Full-run cost remains unknown. [INFER] |
| What should low-priority diagnostic work answer next? | B prioritizes faithful replay. A proposes a separate question about benchmark spread among archived J near-ties, which can inform metric design even if replay remains unreliable. [OBS:candidates/A.md] [OBS:candidates/B.md] | At zero additional GPU-hours, inspect provenance and estimate the price of a repeatability band plus up to six benchmarked allocations. These checks establish which question can be answered economically. [INFER] |

## Dropped

- **Absolute infeasibility and the combined 93–167 GPU-hour range.** The first is an unsupported extrapolation. The second mixes endpoints from two different zero-reuse models. The registered affordability stop requires neither claim. [OBS:results_inbox/E-0003/prereg.md] [INFER]
- **“Different on every run,” equal within-seed and between-seed variation, and a specific GPU-kernel cause.** One fixed-seed attempt lacks ledger provenance. The files identify archive hits but omit the identities of misses, so full-batch overlap cannot be computed. A difference in predicted-front size localizes an observable discrepancy without identifying its cause. [OBS:results_inbox/E-0003/results/provenance.json] [INFER]
- **An immediate correction to the booked charge.** Double counting fits the arithmetic. The source of the charge and the unledgered job still need reconciliation. [OBS:results_inbox/E-0003/results/provenance_run.txt] [INFER]
- **Replacing the seed-selection claim with the archive near-tie question.** A’s proposed diagnostic survives as a separate question. Benchmarking chosen archive entries measures their spread, while the registered claim concerns which entries independent searches actually select. [OBS:candidates/A.md] [OBS:results_inbox/E-0003/prereg.md] [INFER]

## Ranked shortlist

1. **Return this thread to S1 for a low-priority replay and accounting diagnostic.** Inspect stored provenance and scheduler accounting first, at zero additional GPU-hours. Preserve a fully recorded same-seed comparison as the next measurement if a search-method thread needs it. [INFER]
2. **Price the original independent-run test.** Measure or recover miss timings and reserve the cost of repeat scoring and all benchmarks before a new submission. Independent search replicates, with seed recorded, are the experimental units. Reusing a seed alone did not ensure identical first-round proposals in the saved attempts. [OBS:results_inbox/E-0003/results] [INFER]
3. **Price a separate archive near-tie diagnostic.** Under a locked rule, select about three allocations per target that are distant from `s0le` yet within its measured J-repeatability band. A historical spread of at least 1 macro point would diagnose a distinction J misses. The small panel can reject a selector or motivate a metric, but adoption still requires fresh items. Price both the band and up to six benchmark runs from stored timings. A suggested pausing if six configurations alone exceed about 30 GPU-hours. This asks about spread among selected near-ties, unlike the dropped archive-wide winner-prevalence test. [OBS:candidates/A.md] [OBS:CHARTER.md] [INFER]

## Knowledge updates

```claims-jsonl
{"op":"update","id":"C-0033","status":"hypothesized","evidence":[{"type":"log","ref":"context/LEDGER.md"},{"type":"experiment","ref":"E-0003"}],"notes":"The audited feasibility replay ended before final selection at either 5.155 or 5.762 GiB, leaving prose repeatability, allocation distance and benchmark spread unmeasured. Because two saved attempts with the same seed proposed different first-round batches, one with incomplete job provenance, a future test should vary independent search runs and record seed values, with within-seed repeats to distinguish seed effects from run-to-run variation."}
{"op":"add","id":"C-0066","kind":"observation","title":"Fixed-seed first-round replay disagreement","statement":"Two Qwen3-8B seed-0 first-round replays with identical recorded inputs on L40S logged predicted-front counts of 15,308,028 and 15,255,604 candidates and recovered different sets of five and four archived proposals out of 50, sharing three hits, with no job-ledger entry for the first run.","status":"observed","evidence":[{"type":"experiment","ref":"E-0003"}],"parents":["C-0033"],"predictions":["If deterministic execution of the surrogate and proposal routine controls the observed discrepancy, two ledger-recorded seed-0 replays using a CPU surrogate and deterministic algorithms will produce identical ordered batches of all 50 proposals."],"falsified_by":"Any ordered proposal difference between two such controlled replays falsifies the proposed determinism prediction while leaving the historical log discrepancy intact.","source":"A"}
{"op":"add","id":"C-0067","kind":"observation","title":"Limited first-round archive reuse","statement":"In three ledger-recorded Qwen3-8B first-round replays on L40S, new seeds 1, 2 and 3 reused archived scores for 8, 5 and 0 of 50 proposals respectively, and the available timings did not establish completion of three 200-round searches plus benchmarks within 64 GPU-hours.","status":"observed","evidence":[{"type":"experiment","ref":"E-0003"}],"parents":["C-0033"],"predictions":[],"falsified_by":"","source":"both"}
```

```refs-jsonl
{"id":"arXiv:2410.02694","title":"HELMET: How to Evaluate Long-Context Language Models Effectively and Thoroughly"}
{"id":"arXiv:2308.14508","title":"LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding"}
{"id":"arXiv:2307.03172","title":"Lost in the Middle: How Language Models Use Long Contexts"}
```

```threads
threads:
  - problem: C-0011
    key_hypothesis: C-0033
    key_solution: null
    why: "Independent search replicates are needed to learn whether the benchmark gap against the archived search pick depends on which near-tied allocation the search selects."
  - problem: C-0014
    key_hypothesis: C-0023
    key_solution: null
    why: "Paired variance and fresh-item coverage determine which advantages the prospective joint verdict can resolve."
  - problem: C-0015
    key_hypothesis: C-0032
    key_solution: null
    why: "Changing the calibration sample tests whether paired allocation advantages persist."
  - problem: C-0016
    key_hypothesis: C-0041
    key_solution: null
    why: "Counting reference errors corrected and introduced separates two sources of benchmark differences."
  - problem: C-0019
    key_hypothesis: null
    key_solution: null
    why: "The composition of generation failures remains open and the stored stopping decisions needed to test premature termination are unavailable."
  - problem: C-0020
    key_hypothesis: C-0024
    key_solution: null
    why: "A fixed preference shift predicts a different within-pair ordering signature from improved discrimination."
  - problem: C-0021
    key_hypothesis: C-0027
    key_solution: null
    why: "Blinded entity adjudication can determine whether the apparent answer advantage survives scorer disagreement."
  - problem: C-0035
    key_hypothesis: C-0037
    key_solution: null
    why: "Recounting memory tests whether the compared allocations satisfy the same target constraint."
  - problem: C-0036
    key_hypothesis: C-0056
    key_solution: null
    why: "The weighted retrieval contribution shows how much of the target-budget score difference a retrieval mechanism could explain."
```

~~~brief
**What changed.** The audited replay found that repeating the archived search settings failed to recover the first batch, leaving the final benchmark effect of search variation unknown.

**Question.** Does C-0033 (different searches select different allocations with similar prose fidelity but different benchmark scores) hold? Prose fidelity measures how closely a compressed model reproduces the 16-bit model’s next-token predictions on ordinary text.

**Result.** E-0003 (the Qwen3-8B search replay) stopped before selecting an allocation at either 5.155 or 5.762 gibibytes. The hypothesis remains open.

**Why we think so.** The ledger-recorded replay recovered 4 of 50 archived proposals. Two attempts with the same seed proposed different batches, although one lacks a job-ledger entry. Three new seeds recovered 8, 5 and 0 of 50 proposals. These audited first-round records cannot establish the cost or outcome of 200 rounds.

**What would prove it wrong.** At either target, convergence of all three final picks or a benchmark range below 0.4 macro points among distinct near-ties would defeat the registered prediction there.

**Disagreements.** The models differ on how strongly the two attempts establish fixed-seed variability, whether full runs would exceed 64 GPU-hours, and whether replay or archived near-ties deserve the next measurement.

**Next.** Inspect saved code, timings and scheduler records at zero additional GPU-hours. The 0.7996 GPU-hour charge already in the project budget matches counting the ledgered jobs twice plus the unverified run, within rounding. Confirm the source before correcting it.
~~~

~~~research-md
# Mixed-precision search for long-context models — research overview

## Problem

We seek a benchmark-free method for choosing weight precision, key/value cache precision and pruning under a fixed memory budget. A locked allocation must beat both a sensitivity-based knapsack and a preset grid. On archived Qwen3-8B inputs of up to 16,384 tokens, with one model per allocation and budget, knapsack beat `s0le`, the archived prose-search pick, by 0.87 eight-family macro points at 5.155 gibibytes (paired 95% interval +0.11 to +1.60) and 1.06 at 5.762 gibibytes (+0.38 to +1.75). At 4.548 gibibytes it lost 1.31 macro points despite gaining 19 points on synthetic key/value retrieval.

C-0003 (the archived candidate-pool ceiling) records that even perfect retrospective selection among five independent configurations fell short of knapsack by 1.01 and 0.92 macro points at the target budgets. Prospective success requires positive lower bounds against both baselines on fresh synthetic retrieval, three knowledge-intensive question-answering tasks and two classification tasks, plus no significant loss on the historical panel.

## What is established

E-0003 (the audited Qwen3-8B search replay) recovered 4 of 50 archived first-round proposals in the ledger-recorded seed-0 run. Three new seeds recovered 8, 5 and 0 of 50. A second saved seed-0 attempt produced a different model-predicted front and proposal batch, although it lacks a job-ledger entry. No run selected a final allocation. The archived knapsack comparison is therefore informative about those fixed models, while variation across search replicates remains unknown.

Verified papers report weak correlations between some long-context task categories, document the diversity of long-context capabilities, and show that moving relevant information changes accuracy. These findings motivate separate task and position results. [HELMET: How to Evaluate Long-Context Language Models Effectively and Thoroughly, arXiv:2410.02694](https://arxiv.org/abs/2410.02694) · [LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding, arXiv:2308.14508](https://arxiv.org/abs/2308.14508) · [Lost in the Middle: How Language Models Use Long Contexts, arXiv:2307.03172](https://arxiv.org/abs/2307.03172)

## Current hypotheses

C-0033 (searches select distinct prose-score near-ties with different benchmark scores) remains hypothesized. Independent full searches must select allocations within prose-score repeatability, more than 0.3 standardized allocation units from the archived pick, and spanning at least 1 historical macro point at each target. The replay measured none of these outcomes.

C-0039 (error along likely-token distinctions) remains hypothesized. E-0011 (full prose projection test) asks whether knapsack has greater total hidden-state error but less error along leading-token-versus-competitor directions than the search pick at both budgets. Archived aggregate logit error favors the search pick at both. If the predicted reversal holds, E-0018 (matched competitor substitution) tests C-0057 (current competitors), against C-0058 (a shared leading token) and C-0059 (shared plausible-token geometry). C-0060 (confidence strata), C-0061 (document sampling), C-0062 (extreme observations) and C-0063 (long-context accumulation) predict different responses to stratification, resampling, trimming and position. These explanations currently rest on reasoning.

Other live tests examine uniform feasible sampling, module precision thresholds, answer stability under shuffling, correction of reference errors, memory accounting, task weights, class preference, repeated queries and calibration draws. At the lowest budget, a two-record probe could distinguish similar-key confusion, capture by a favored position and copying errors. Outdated values need a separate repeated-key test.

## Tried and dropped

Closed directions include reweighted prose divergence, margin and spectral selectors, synthetic retrieval selectors, reference-based context-response scores and format-failure explanations. Part swaps and knapsack hybrids are outside scope. G-0091 (the graveyard entry for the archive winner-prevalence test) records an estimated 300 A100 GPU-hours. Revival requires a new mechanism with a distinct prediction on a named observation, checked against that entry’s outcome. Early stopping after a correct prefix remains parked pending stored stop decisions.

## Open questions and next step

E-0001 (fresh-item and baseline-output audit) ended inconclusively because the 200-item grid verdict was unavailable. Preliminary counts ranged from 373 fresh retrieval clusters to 2,392 clinic classification clusters. Historical LongBench, reranking and question-classification tasks had zero fresh clusters in that audit. Prospective power remains uncertain.

We do not know yet whether seed effects survive independent replication. Inspect stored replay provenance, benchmark timings and the compute charge first, at zero additional GPU-hours. Price prose repeats before considering a separate archived near-tie spread diagnostic. Higher-priority work can check archived top-two gap ordering and stored normalized states, read the audited projection test, recount memory, bound retrieval’s contribution, and verify repeated keys and position coverage before timing a retrieval probe.
~~~
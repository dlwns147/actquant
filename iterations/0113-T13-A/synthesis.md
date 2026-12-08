E-0030 (precision-profile rarity census) found that uniform placement seldom reaches the precision-count profiles used by corrected grid and `s0le`, the existing benchmark-free search pick. At the primary 5.762 GiB cap, both references had zero hits in 4,096 draws, with pointwise 95% upper bounds of 0.0937% against the preregistered 10% cutoff. A read-only replay reproduced the counts. The rarity result is strong for the registered sampling band, while its effect on downstream accuracy remains open. [OBS:E-0030] [INFER]

## Analysis

### Registered predictions and decision

A **precision-count profile** records how many of the 36 Qwen3-8B layers use each legal setting for each of seven weight projections and the key and value caches. A profile’s multiplicity is the number of layer assignments with those counts. Because option costs are identical across layers within each role, all placements of a given profile use the same number of bytes in the registered accounting. Uniform sampling of placements therefore weights feasible profiles by their multiplicity. The rarity percentile is the probability of drawing a placement whose profile has multiplicity less than or equal to the reference’s. [OBS:results_inbox/E-0030/prereg.md] [INFER]

The locked preregistration predicted a rarity percentile below 10% for each reference at 5.762 gibibytes (GiB), with 5.155 GiB secondary. The decision table calls for recording undercoverage if both primary 95% Wilson upper bounds are below 10%, retiring this explanation for the two references if both lower bounds are at least 10%, reporting a mixed or unresolved result if the bounds disagree or overlap the cutoff, and withholding interpretation if inputs, fixtures, or estimates are invalid. Both primary upper bounds were below 10%, so the first row applies. C-0094 (what limits fixed-cost joint compression search) stays open. The engine recorded `none` because the preregistration had no machine-readable win or kill rows. The diagnostic decision is consistent with that engine record. [OBS:results_inbox/E-0030/prereg.md] [OBS:results_inbox/E-0030/verdict.json] [OBS:E-0030]

### Raw results and replay

Each cap used one pseudorandom stream and 4,096 accepted draws with replacement from the 0.05 GiB band below the cap. The two references at a cap share the same draws. The intervals quantify within-stream Monte Carlo uncertainty. Between-seed spread at either cap is unmeasured. [OBS:results_inbox/E-0030/results/census.json]

| Cap and seed | Reference | Hits / accepted | Estimate and 95% Wilson interval | Log₁₀ multiplicity | Bytes below cap |
|---|---|---:|---:|---:|---:|
| 5.762 GiB, 8605762 | Corrected grid | 0 / 4,096 | 0.000% [0, 0.0937%] | 95.43 | 11,171,141 |
| 5.762 GiB, 8605762 | `s0le` | 0 / 4,096 | 0.000% [0, 0.0937%] | 98.34 | 4,386,629 |
| 5.155 GiB, 8605155 | Corrected grid | 0 / 4,096 | 0.000% [0, 0.0937%] | 106.41 | 1,812,766 |
| 5.155 GiB, 8605155 | `s0le` | 0 / 4,096 | 0.000% [0, 0.0937%] | 111.98 | 4,608,382 |

I recomputed the reference multiplicities from the saved role counts and the Wilson intervals from the hit counts. Using the hash-matched sampler and registered seeds, I independently tallied the regenerated placements and reproduced all four counts, the reported multiplicity quantiles, and all 40 archived-draw percentiles. At 5.762 GiB, 4,096 of 4,480 proposals were accepted and 384 were below band. At 5.155 GiB, 4,096 of 5,348 were accepted, with 1,249 above band and three below. The saved run recorded zero byte mismatches across 8,192 accepted placements. [OBS:results_inbox/E-0030/results/census.json] [OBS:results_inbox/E-0030/results/metrics.json] [OBS:results_inbox/E-0030/results/per_unit.jsonl]

Among the 20 archived draws per cap, the rarity percentile averaged 51.05% ± 32.49 percentage points at 5.762 GiB and 44.18% ± 20.93 percentage points at 5.155 GiB, using the sample standard deviation across allocations. Two of 20 fell below 10% at each cap. The census contains each archived draw’s percentile and byte slack, along with the input hashes. [OBS:results_inbox/E-0030/results/census.json] [Census data](/tmp/fl_cp5dxld9/results_inbox/E-0030/results/census.json)

The known-answer test passed in the smoke and full runs. It enumerated four legal toy placements, recovered profile masses of 25% and 75% and rarity percentiles of 25% and 100%, and checked inclusive band edges and rejection one byte outside them. The fixture uses a separate toy calculation. The read-only tally checks the production result independently of that toy calculation, while sharing the sampler and random streams. [OBS:results_inbox/E-0030/results/smoke.json] [OBS:results_inbox/E-0030/audit_codex.md]

### Deviations and interpretation

- The raw numbers agree with the executor’s report. The execution record corrects two details. The scheduler charged **0.752639 allocated GPU-hours** across four jobs against a zero-GPU-hour preregistration, although the census computation ran on the CPU. The job records identify `1718787` as the full run and `1718788` as the successful smoke. The initial smoke failed because the script was absent, and a duplicate smoke also ran. These deviations affect cost and provenance. The full results passed audit. [OBS:results_inbox/E-0030/exec_report.md] [OBS:results_inbox/E-0030/results/jobs.jsonl] [OBS:results_inbox/E-0030/audit.json]
- The original census saved aggregates, and the diagnostic script lacks a job-time fingerprint. The replay makes a counting or transcription error less plausible. The two checks share the sampler, so a common sampler defect would require an independently implemented sampling check to detect. [OBS:results_inbox/E-0030/audit_codex.md] [INFER]
- **Actual byte use is a plausible confound for downstream comparisons.** At 5.762 GiB, all 20 archived draws left 35.5–53.4 million bytes unused, versus 4.4–11.2 million for the two references. In an exploratory check on the replay, only three of 4,096 placements used at least as many bytes as corrected grid, and only one used at least as many as `s0le`. The registered result describes the full band. The primary run gives little precision about rarity among placements that spend as much memory as the references. [OBS:results_inbox/E-0030/results/census.json] [INFER]
- **Layer placement and selection remain live explanations.** The two references were fixed outputs of structured searches. The census produced no new task scores, generated tokens, or logits, and it did not measure how late search incumbents moved across layers. The result qualifies how the scout and T16, the search-batch efficiency thread, can generalize from uniform draws or archived batches. Coverage within a logged batch and sampling probability for complete placements answer different questions. [OBS:E-0030] [OBS:results_inbox/E-0030/poc.md] [INFER]

## Open questions

The cheapest next check is to estimate rarity in a tighter, predeclared byte band and inventory intact, independently generated archive candidates that support comparisons at matched actual memory. This is a CPU check. If it yields suitable candidates, a subsequent test can compare placements with the same counts and byte cost and ask whether a benchmark-free proposal rule predicts which placement preserves the full answer. Any fresh task evaluation should follow locked picks and retain per-task scores, generated tokens, and logits. The earlier profile-uniform pool proposal was withdrawn because it could leave placement and selection unresolved. The new result establishes its sampling premise only. [OBS:research/T13.md] [OBS:E-0030] [INFER]

*EvoPress: Accurate Dynamic Model Compression via Evolutionary Search* provides a precedent for memory-preserving level-switch proposals with staged fitness evaluation. It does not isolate precision-count weighting under the same full-document evaluation cost or establish a fresh-task advantage for rare profiles. [FACT:arXiv:2410.14649] [EvoPress paper](https://arxiv.org/abs/2410.14649)

## Ranked shortlist

1. **P — Develop a placement hypothesis for C-0094.** First check actual-byte overlap and archive support. Advance a proposal only if it predicts a scored decision under matched memory and equal full-document evaluation cost. Estimated cost for the initial check is up to one CPU hour and zero GPU-hours. [INFER]
2. **Retain calibration instability and stable misordering as competing explanations.** Disjoint full-document calibration panels can distinguish the two once the candidate pool shows credible downstream headroom. [OBS:research/T13.md] [INFER]

There are no queued or pending experiments owned by this thread to cancel. [OBS:PROMPT.md]

## Knowledge updates

```claims-jsonl
{"op":"add","id":"C-0128","kind":"observation","title":"Uniform placements seldom reach incumbent profiles","statement":"For Qwen3-8B at 16,384 tokens, zero of 4,096 uniform placements per cap in the 0.05 GiB bands below 5.155 and 5.762 GiB had a precision-count profile with multiplicity at or below either corrected grid or the existing benchmark-free search pick s0le, giving a pointwise 95% Wilson upper bound of 0.0937% for each reference.","status":"observed","evidence":[{"type":"experiment","ref":"E-0030"}],"parents":["C-0094"],"predictions":["A replay using the registered frame, reference architectures, and pseudorandom seed for each cap reproduces zero hits for both references among 4,096 accepted placements at each cap."],"falsified_by":"A verified replay of the registered draws with exact integer multiplicity comparisons recovers a nonzero hit count for any reference, or a byte or architecture identity check invalidates one of the registered references.","source":"A","surprising":true}
{"op":"update","id":"C-0094","status":"open","evidence":[{"type":"experiment","ref":"E-0030"}],"notes":"The audited precision-profile census found a 0.0937% pointwise 95% upper bound for the probability of drawing a profile at least as rare as either structured reference at either cap under the registered placement law. Whether a proposal rule that reaches such profiles improves fresh downstream scores at the same actual memory and evaluation cost remains open."}
```

```refs-jsonl
{"id":"arXiv:2410.14649","title":"EvoPress: Accurate Dynamic Model Compression via Evolutionary Search"}
```

```searches-jsonl
{"query":"EvoPress 2410.14649 arxiv accurate dynamic model compression evolutionary search mutations budget full candidate evaluations quantization pruning","where":"web","purpose":"Verify the nearest compression-search precedent for interpreting the precision-profile rarity census.","found":[{"id":"arXiv:2410.14649","title":"EvoPress: Accurate Dynamic Model Compression via Evolutionary Search","relevance":"high","note":"The authors use budget-preserving level-switch mutations and progressively evaluate survivors on more calibration tokens."}],"conclusion":"EvoPress provides a precedent for structured feasible proposals and leaves the downstream value of changing precision-count profile weights under equal full-document evaluation cost untested."}
```

```matrix-csv
arXiv:2410.14649,"EvoPress: Accurate Dynamic Model Compression via Evolutionary Search","Dynamic language-model compression","Discrete compression levels under a fixed constraint","Budget-preserving level-switch proposals with staged fitness evaluation","Theory and model experiments","Does not isolate profile weighting with matched bytes and equal full-document evaluations","Nearest search-method precedent for the precision-profile census"
```

```threads
threads:
  - problem: C-0094
    key_hypothesis: null
    key_solution: null
    why: "The audited census establishes that uniform placement seldom reaches the reference profiles, and the next hypothesis must explain which layer assignments preserve scored answers at matched memory."
```

~~~brief
**What changed.** An audited census showed that uniform sampling of layer assignments almost never reaches precision counts as rare as those used by corrected grid and the existing search pick.

**Question.** How often does uniform placement reach those precision counts within 0.05 gibibytes of each memory cap?

**Result.** In E-0030 (precision-profile rarity census), none of 4,096 draws per cap reached a profile as rare as either reference at 5.155 or 5.762 gibibytes. Each 95% upper bound was 0.094%, below the registered 10% cutoff. C-0094 (what limits fixed-cost joint compression search) stays open.

**Why we think so.** The audit passed and a read-only replay reproduced the counts. At 5.762 gibibytes, only three draws used as much memory as corrected grid. We do not know yet whether changing the proposal distribution improves answers at matched memory. The scheduler charged 0.753 graphics processing unit hours for the central processing unit computation, exceeding the registered zero graphics processing unit budget.

**What would prove it wrong.** An independently verified implementation of the same sampling law that places either primary reference at or above 10% with adequate precision would overturn the two-reference rarity conclusion.

**Disagreements.** The independent analysis agrees with the audit on the rarity decision. There is no second interpretation in this stage yet.

**Next.** Check a tighter byte band and inventory matched archive candidates in up to one central processing unit hour before designing a fresh task test.
~~~

~~~research-md
# What limits fixed-cost joint compression search?

## Problem

C-0094 (what limits fixed-cost joint compression search) asks whether a long-context language model loses downstream accuracy because it rarely proposes good candidates, because calibration choices fluctuate, or because a stable calibration objective favors weaker allocations. Each candidate assigns weight precision, key and value cache precision and grouping, and channel pruning under a hard memory cap.

## What is established

E-0021 (audited grid replay) recovered corrected grid winners under the project’s byte accounting. E-0023 (audited grid-versus-knapsack comparison) measured corrected grid minus knapsack at −0.33 and +0.50 equal-weight six-task percentage points at 5.155 and 5.762 gibibytes, respectively, using 100 paired questions per task and one greedy decoding run per allocation. Both intervals included zero.

E-0022 (audited uniform sampling) found that none of 20 allocations drawn per cap reached knapsack on the first diagnostic panel. The best draws trailed by 13.8 six-task percentage points at 5.155 gibibytes and 3.7 at 5.762 gibibytes. E-0029 (audited archived-output census) found identifiable wrong-record suffixes in 143 of 1,586 eligible lookup failures from those uniform draws. That count establishes that the pattern occurs. Its chance frequency remains unknown.

E-0030 (audited precision-profile rarity census) compared corrected grid and `s0le`, the existing benchmark-free search pick, against 4,096 uniform layer assignments per cap in a 0.05-gibibyte band. A profile counts how often each setting occurs within each weight or cache role. C-0128 (uniform placements seldom reach incumbent profiles) records zero draws at least as rare as either reference at either cap, with a pointwise 95% upper bound of 0.094% for each reference. At the primary 5.762-gibibyte cap, only three replayed draws used at least as much memory as corrected grid. The full-band rarity estimate is precise, while the comparison at matched byte use is sparse.

E-0024 (audited trial-size planning) estimated 423 and 221 independent questions per task, respectively, for 80% planned joint power to detect a true two-percentage-point lead, conditional on the archived grid-versus-knapsack variances.

## Current hypotheses

Candidate coverage remains open. The audited census establishes that the uniform placement generator assigns little probability to profiles like those found by the two structured searches. The proposed mechanism would require evidence that a benchmark-free rule can reach placements that improve fresh answers at matched memory and equal evaluation cost.

C-0032 (calibration draw changes paired advantage) remains a hypothesis in another thread. Stable calibration misordering is also possible. Once a pool shows credible downstream headroom, independent full-document calibration panels can distinguish changing picks from a reproducible preference for a weaker allocation.

## Tried and dropped

E-0025 (audited task-specific selection) retired C-0096 (task-specific allocation gains transfer) for the tested pool. At 5.762 gibibytes, separate task winners from 20 draws gained four six-task percentage points over one common winner on 50 selection questions per task. They lost three points on 50 held-out questions per task, with an approximate 95% interval of −6.26 to +0.26 points. The registered two-point transfer prediction failed.

The comparison of randomly placed profile pools was withdrawn because its hindsight result could leave both layer placement and benchmark-free selection unresolved. Earlier work closed calibration-uncertainty tiebreaking and additive rate-distortion guidance.

## Open questions and next step

We do not know yet whether rare precision counts help at matched actual memory or whether particular assignments of those counts to layers produce the useful behavior. The cheapest check is to estimate rarity in a tighter byte band and inventory intact archive candidates with comparable byte use. A subsequent experiment would need a prediction about which layer placements preserve an answer, the same number of complete calibration evaluations for each search arm, and fresh questions scored after the picks are locked.
~~~

The first preregistered decision row applies. The next proposal should address the link from layer placement to scored decisions, with actual byte use controlled. [OBS:E-0030] [INFER]

```vote
next: P
focus: [C-0094]
reason: "For C-0094 (what limits fixed-cost joint compression search), develop a benchmark-free placement hypothesis after checking whether rare profiles remain scarce at matched byte use and whether the archive supports a controlled comparison."
est_cost_gpu_h: 0
unresolved_fatal: []
kill: []
park: []
kill_direction: false
exploration_exception: false
calibration_passed: null
split: []
priority: normal
escalate: false
escalate_reason: ""
```
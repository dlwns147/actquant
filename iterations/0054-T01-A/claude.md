# S8 analysis — thread T01, experiment E-0002 (does a constant class-preference offset explain the knapsack's TREC coarse gain?)

**Summary.** I analyzed E-0002, a 0-GPU-h-planned diagnostic (about 1.6 GPU-h used). It rescored 175 archived TREC coarse questions under FP16, the knapsack and s0le at 5.155 and 5.762 GiB. The question was whether one fixed six-class preference vector per label map explains why the knapsack beats FP16 on this task (C-0024). The audit failed after three rounds. The 2026-12-03 06:45 PI directive says to accept E-0002 as failed, run no more fix rounds, keep its claims untested and not cite its numbers. So E-0002 cannot change any claim status. My own reading of the raw files, which agrees with the executor's report, points the same way in every cell: a constant offset does not account for the gain. That reading is unaudited and is used here only to decide what to do next. I propose parking C-0024 and stopping this low-priority diagnostic thread, so its slot goes to the metric and method threads the PI prioritized.

## Analysis

### 1. Preregistered predictions, decision rule and engine call
- **C-0024 (constant class preference explains the gain)** predicted three things in every required cell, each a paired 90% interval (seed 17 is the primary split):
  - residual accuracy after held-out offset correction within ±0.02;
  - change in pairwise AUROC (area under the ROC curve, i.e. how well the model orders questions within a class pair) within ±0.02;
  - an upper bound on κ_q of at most 0.10. κ_q is the share of the score shift that depends on the question.
- **Decision rule.**
  - All margins pass → support.
  - Any interval resolves beyond a margin → refute universal offset sufficiency.
  - Insufficient decoder agreement or precision → record the limitation and keep the score-only results.
- **Engine call.** None. There is no `verdict.json` in `results_inbox/E-0002/`, and the prereg has no machine-readable `predictions` block, so no PROMOTE/KILL/HOLD was computed [OBS:experiment/exec_report.md:333]. The audit result is `pass: false` after 3 rounds [OBS:experiment/audit.json].

### 2. What the raw data shows (unaudited; not citable under the PI directive)
I read `results/metrics.json` and `results/analysis/cells.json`, `repeat_noise.json` and `offset_ceiling.json` directly, before reading the exec report. In qualitative terms:
- **Residual accuracy.** After a held-out constant offset is applied to FP16, the knapsack is still ahead in all 8 budget × label-map cells and under all three analysis seeds. Most intervals sit wholly above the +0.02 margin, which would refute C-0024 under the written rule [OBS:experiment/results/metrics.json].
- **κ_q (question-dependent share).** It is close to 1 everywhere, and the identical-input repeat noise is exactly zero, so no noise floor needs subtracting [OBS:experiment/results/analysis/repeat_noise.json]. The score shift is almost entirely question-dependent, not a class constant [INFER].
- **Gold-informed offset ceiling.** Even the best in-sample offset, chosen with gold labels, leaves FP16 below the knapsack's raw constrained accuracy on every map [OBS:experiment/results/analysis/offset_ceiling.json]. No constant offset can close the gap on this sample [INFER].
- **Ordering (AUROC change).** Small and positive for the knapsack. Every interval lies above 0 and contains +0.02.
- **Raw files vs exec report.** I found no disagreement in the cells I compared.

### 3. Decision rule as written
On the raw numbers, the "interval resolves beyond an offset margin" row would fire and refute C-0024. Two things stop that from being applied:
- The audit failed. Its single blocker was a reporting error: score-matched renamed inputs were described as hash-identical. That blocker concerns maps 1–3, not the original-map score results.
- The PI directive overrides the rule here.

C-0024 therefore stays formally untested. I do not think the rule itself is wrong.

### 4. Deviations from the prereg (from the audit) and their impact
- **Label maps.** The three "fixed" renamings were implemented as rotations that vary by question, so only map 0 is a true fixed-map test. The cross-map results are weaker than registered.
- **Decoder agreement.** Agreement between the generated answer and the constrained argmax was 91–94%, below the registered 95% gate. Any conclusion is about constrained label scores, not generated answers.
- **Reference precision.** The "FP16" reference ran in bfloat16.
- **Budget.** The run went over its GPU-hour cap by about 0.6–0.9 GPU-h. This has no effect on the inference.
- **Noise coverage.** Repeat noise was measured on map 0 only.

### 5. Alternative explanations
- **Bug.** Weak. The fixtures passed, an independent spot check of the primary cell's ratio matched, and the auditor's blocker was about wording, not computation.
- **Variance.** Weak for the residual accuracy; it holds across seeds and maps.
- **Confound: κ_q is not specific to the gain.** This is the strongest caveat. κ_q is near 1 for the s0le arm at 5.762 GiB too, and that arm has no gain [OBS:experiment/results/metrics.json]. Any compression produces mostly question-dependent shifts. A high κ_q alone therefore cannot distinguish C-0026 (question-dependent shifts that preserve ordering) from a generic perturbation [INFER].
- **The ordering gain is not knapsack-specific.** The s0le arm at 5.155 GiB shows a similar small positive AUROC change [OBS:experiment/exec_report.md:179]. This matters to thread T02, which owns C-0025 (compression improves within-pair ordering) [INFER].

### 6. Claim status changes
- **C-0024:** park. It cannot be refuted without an audited experiment. The only experiment that tested it failed audit, the PI has ruled out further fix rounds, and the thread is a low-priority diagnostic.
- **C-0025 and C-0026:** no status change. T02 owns C-0025. C-0026 stays hypothesized.

### 7. New observations
None are recorded as ledger claims, because each would have to cite E-0002 numbers. The unaudited patterns above are seeds only:
- κ_q is generic to compression;
- a small ordering gain appears for both compressed arms at 5.155 GiB.

## Open questions
- **Is C-0024 actually false?** We don't know formally. The cheapest check is a 0-GPU-h re-audit of the existing map-0 outputs with the input-identity wording corrected. That needs PI approval, because it is effectively a fix round.
- **Does the generated-answer gain follow the constrained-score gain?** This is unresolved because decoder agreement was below 95%. The only check is a regeneration that keeps tokens (≈1–3 L40S GPU-h). It is not worth doing for a low-priority thread.

## Ranked shortlist
1. **Park C-0024 and stop T01.** A diagnostic of a single task does not produce a search metric, and the PI has deprioritized it.
2. **Optional, PI's call:** a 0-GPU-h re-audit of the map-0 E-0002 outputs, which could turn C-0024 into an audited refutation.

## Knowledge updates

```claims-jsonl
{"op":"update","id":"C-0024","status":"parked","notes":"Iteration 54 S8 (thread T01): E-0002, the held-out class-offset diagnostic on 175 archived TREC coarse questions, failed its audit after three rounds and per the 2026-12-03 06:45 PI directive is accepted as failed with no further fix rounds and its numbers not citable. Its unaudited raw outputs point uniformly against constant-offset sufficiency in all eight budget-by-map cells (residual knapsack advantage persists after offset correction; question-dependent shift share near one; even a gold-informed in-sample constant offset leaves FP16 below the knapsack). The claim is parked untested; it can be refuted by an audited re-analysis of the stored original-map E-0002 scores with corrected input-identity wording, at zero GPU-hours, if the PI approves."}
```

```threads
threads:
  - problem: C-0020
    key_hypothesis: C-0024
    key_solution: null
    why: "The only test of the constant-offset explanation failed its audit; its unaudited data point against it, so the thread is parked and attention moves to metric/method threads."
```

~~~brief
**What changed.** The constant class-preference explanation for the knapsack's TREC coarse gain over the 16-bit reference is parked untested, because its only experiment failed audit and the PI ruled out further fixes.
**Question.** Does one fixed preference vector over the six TREC coarse labels (per budget and label map) explain why the knapsack beats the unquantized reference on this task (C-0024)?
**Result.** E-0002 (held-out class-offset rescoring of 175 archived TREC coarse questions at 5.155 and 5.762 GiB) ran, but its audit failed. The blocker was a reporting error about whether renamed inputs were token-identical. Per the PI directive the experiment counts as failed and its numbers are not used. Read without an audit, the stored outputs point against the constant-offset explanation in every cell: the knapsack stays ahead after the offset correction, and the score shifts depend almost entirely on the question.
**Why we think so.** Reasoning from unaudited data only. Nothing is established.
**What would prove it wrong.** An audited re-analysis in which the offset-corrected residual falls within ±2 accuracy points and the question-dependent share falls to 10% or less.
**Disagreements.** None in this solo stage.
**Next.** Stop this low-priority diagnostic thread. Optionally, the PI could approve a zero-GPU-hour re-audit of the stored original-map outputs, which would turn this into an audited refutation.
~~~

~~~research-md
# TREC coarse knapsack gain — constant-offset thread (T01) — research overview
## Problem
On TREC coarse question classification, the knapsack allocation (the unchanged comparator) scores above the unquantized model itself. On TREC fine and Banking77 it only matches it. This thread asked whether a simple constant preference for some labels explains that gain (C-0024, under question C-0020: is the gain better question ordering or a class-preference shift?). If it did, the gain would be a label-bias artifact rather than better decisions, which would matter for any benchmark-free metric built on answer decisions.
## What is established
Nothing new. E-0002 (held-out class-offset rescoring of 175 archived TREC coarse questions, 5.155 and 5.762 GiB, four label maps) failed its audit after three rounds. The PI directed that it be accepted as failed and that its numbers not be cited.
## Current hypotheses
- C-0024 (constant class-preference offset explains the gain): now parked, untested. The unaudited outputs point against it: the gain survives held-out offset correction, the score shifts are almost entirely question-dependent, and even the best gold-chosen offset leaves the reference behind.
- C-0025 (compression improves within-pair ordering): owned by thread T02; not changed here.
- C-0026 (question-dependent shifts that preserve ordering): hypothesized. Caveat: any compressed arm, including one with no gain, shows mostly question-dependent shifts, so that measure alone cannot support it.
## Tried and dropped
TREC whole-part swaps and hybrids with knapsack parts (forbidden: the knapsack is a baseline only).
## Open questions and next step
We don't know formally whether C-0024 is false. The cheapest way to find out is a zero-GPU-hour re-audit of the stored original-map scores with the input-identity wording corrected, subject to PI approval. Otherwise the thread stops and its resources go to search-metric and search-method threads.
~~~

## Vote

E-0002 is the only test of C-0024, and the PI's directive forbids further fix rounds and citing its numbers. Redesigning it (D) would amount to a fix round, and T01 is an explicitly low-priority diagnostic that cannot produce a search metric or search method by itself. P would be outside this thread's scope, which is a single hypothesis. The unaudited data point clearly against C-0024, so parking it costs little information. Stopping frees model-call slots for the metric and method threads. I flag the zero-GPU-hour re-audit as a non-blocking escalation, since only the PI can lift the no-fix-rounds rule.

```vote
next: STOP
focus: [C-0024]
reason: "The only test of the constant label-preference explanation (C-0024) for the knapsack's TREC coarse gain failed its audit and may not be fixed or cited per PI directive; its unaudited data point against it, so park it and stop this low-priority diagnostic thread."
est_cost_gpu_h: 0
unresolved_fatal: ["E-0002 audit blocker: renamed-map input identity was claimed from score matches, not token hashes"]
kill: []
park: [C-0024]
kill_direction: false
exploration_exception: false
calibration_passed: null
split: []
priority: low
escalate: true
escalate_reason: "E-0002 failed audit only on a wording issue (score-matched renamed inputs called hash-identical); its unaudited outputs uniformly contradict the constant-offset explanation C-0024. If you want an audited refutation, approve a zero-GPU-hour re-audit of the stored original-map scores; otherwise C-0024 stays parked."
```
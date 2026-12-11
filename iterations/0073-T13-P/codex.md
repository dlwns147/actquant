C-0094 (what limits fixed-cost joint compression search) has a testable distinction that a count of winning allocations misses. A pool can contain no allocation that beats knapsack on average even when it contains allocations that beat knapsack on different tasks. I propose measuring how much six-task score is lost by requiring one allocation to serve every task, using the allocations already being evaluated. Confidence in the distinction is high because it follows from the score definition. Whether the loss is large enough to matter is unknown. [OBS:CHARTER.md] [OBS:research/T13.md] [INFER]

## Analysis

### C-0094 — What limits fixed-cost joint compression search

E-0022 (the running trial of uniformly sampled, memory-feasible allocations) fixes 20 independent-of-knapsack draws per cap before scoring them on the same questions. Its primary result concerns the prevalence of allocations that match intact knapsack. Its **first panel scores every draw**. Its replication panel scores selected nominees, so it cannot supply an unbiased comparison of all draws. The first panel makes a complementary diagnostic possible at zero additional graphics processing unit (GPU) hours. [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0022/prereg.md] [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0022/code/launch_scoring.py]

Let \(s_{it}\) be the expected downstream score in percentage points of allocation \(i\) on task \(t\), relative to intact knapsack on paired questions at the same cap. For the 20 frozen allocations and six equally weighted tasks, define

\[
 F=\max_i\frac{1}{6}\sum_t s_{it},\qquad
 T=\frac{1}{6}\sum_t\max_i s_{it},\qquad
 G=T-F.
\]

\(F\) is the best score attainable with one intact allocation from the pool. \(T\) is a labelled diagnostic upper bound obtained by allowing a different intact allocation for each task. \(G\) is the price of requiring a common allocation. Knapsack cancels algebraically from \(G\), but it gives \(F\) and \(T\) a meaningful zero. A large \(G\) with negative \(T\) would still leave the pool behind knapsack. A positive \(T\) with negative \(F\) would identify a different limitation: the pool contains competitive task-level performance that no single draw combines. [INFER]

**C-0096 (task tradeoffs limit common-allocation headroom)** is the new hypothesis. Weight precision, cache precision and pruning compete for the same bytes. Different allocations can therefore preserve different output decisions. For this frozen pool, the prediction is that the task-specific upper bound clears knapsack, and requiring a common allocation costs at least two six-task percentage points at both caps. The two-point threshold carries forward the project’s existing practically relevant effect. This is a hypothesis about downstream performance in a specified pool. It makes no claim that task-conditioned deployment is available or admissible. [OBS:CHARTER.md] [OBS:experiment/results/sizing.json] [SPEC]

| Explanation | Prior and existing evidence | Distinguishing measurement | What would count against it |
|---|---|---|---|
| **Task tradeoffs** | Moderately plausible. At 4.548 gibibytes (GiB), the archived knapsack comparison gained on lookup and lost on question answering and code. That comparison used different allocations and a different cap from the proposed test. [OBS:CHARTER.md] | At both target caps, \(G\ge2\) points and \(T>0\) versus intact knapsack after allowing for comparisons across all draws. [SPEC] | A simultaneous upper bound below two points for \(G\), or at or below zero for \(T\), at either cap refutes the stated two-cap claim. [INFER] |
| **Insufficient proposal coverage** | Plausible. Even the best of five previously scored independent arms lost to knapsack at both target caps. The 20 new draws come from another pool. [OBS:CHARTER.md] | A negative upper bound for \(T\) means that even granting a separate choice per task cannot rescue this pool against knapsack. The uniform trial separately measures winner prevalence. [INFER] | A positive lower bound for \(F\) gives a single-allocation counterexample within the sampled pool at that cap. [INFER] |
| **Question noise creates apparent specialists** | Plausible. E-0023 (audited hard-cap grid-versus-knapsack comparison) found paired task standard deviations as high as 30.13 points, with 100 questions per task and one greedy run per allocation. Maximizing across 20 noisy estimates favors upward errors. [OBS:experiment/results/per_task_sd.csv] [INFER] | The empirical \(G\) can be large while simultaneous lower bounds remain small. Independently scored question halves should also show weak transfer of apparent task advantages. [INFER] | A simultaneous positive result at the practical thresholds rejects noise alone under the registered question-sampling assumptions. [INFER] |
| **Calibration instability or stable proxy misordering** | Both remain plausible. The existing calibration statistic measures agreement with a full-precision model on prose. The downstream tasks score generated answers. C-0032 (calibration draw changes paired advantage) already owns the repeatability question. [OBS:CHARTER.md] [OBS:knowledge/INDEX.md] | If \(F\) clears knapsack, compare a prospectively locked calibration pick with that attainable score. Disjoint complete calibration draws would distinguish changing choices from a reproducible wrong preference. [INFER] | A tight upper bound \(F\le0\) excludes either calibration explanation as a sufficient remedy for beating knapsack **inside these 20 draws**. [INFER] |

**Highest information per additional GPU-hour:** compute \(F,T,G\) together from the complete first panel. A prevalence count cannot distinguish unavailable task-level quality from available quality distributed across allocations. Conversely, a large empirical gap alone is weak evidence because the same questions identify and score the maxima. Simultaneous uncertainty bounds are therefore part of the primary measurement. [INFER]

The nearest archived attempts are G-0091 (extrapolating attainable headroom from archive witnesses) and G-0062 (fitting task-average or worst-group objectives). This proposal neither extrapolates beyond the sampled draws nor fits an objective. Its new prediction concerns the difference between two attainable bounds on the **same** draws. The earlier two-runner-up proposal could reveal one reversal without identifying its source. Keeping every prespecified draw supplies the missing comparison. [OBS:knowledge/graveyard.jsonl] [OBS:research/T13.md] [INFER]

Two verified precedents delimit the contribution. *EvoPress: Accurate Dynamic Model Compression via Evolutionary Search* studies interacting compression choices. *NAS-Bench-101: Towards Reproducible Neural Architecture Search* uses repeated evaluations of a defined candidate space to compare search algorithms. The proposed contribution is narrower: distinguishing two sources of downstream headroom inside a fixed joint weight, cache and pruning pool, with intact knapsack as the measured reference. [FACT:arXiv:2410.14649] [FACT:arXiv:1902.09635] [INFER] [EvoPress](https://arxiv.org/abs/2410.14649) · [NAS-Bench-101](https://arxiv.org/abs/1902.09635)

### C-0089 — Inventory upgrade-compatible allocation pairs

This remains a supporting task. A paired inventory requires verified memory counts, scored configuration hashes and a componentwise compatibility definition. Compatibility across caps cannot determine whether a single allocation sacrifices task-level performance **within** a cap, so it adds no prerequisite to the proposed test. [OBS:knowledge/claims.jsonl] [INFER]

### C-0090 — Classify stored answer failures

This also remains a supporting task. E-0022 already records generated outputs and first-step logits. Its lookup analysis distinguishes a partially copied value from a value copied from another record. Preserve those counts by allocation and cap, including the number of eligible failures, before considering a separate recount. [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0022/prereg.md] [INFER]

## Open questions

- **Can the existing panel resolve two points?** E-0024 (audited sample-size planning for a locked comparison) estimated six-task standard errors of 1.058 and 0.765 points at 5.155 and 5.762 GiB for one baseline contrast using 100 clusters per task. Maximization creates additional uncertainty. The proposed test can detect a pronounced tradeoff or a sufficiently uniform pool, but a result near two points will likely remain unresolved. It consumes no new verdict items. [OBS:experiment/results/sizing.json] [INFER]
- **How much fresh supply is reserved for a later prospective trial?** I checked the split itself. For `json_kv`, E-0013 (the original fresh-panel preparation) recorded 373 initially fresh clusters, allocated 124 to the panel-eligible partition, and reserved **249**. That is the initial reserve ceiling before later exposures, already 174 short of the 423-per-task equal-count plan at the stricter cap. The cheapest remaining check is to reconcile exact keys and later exposures before requesting new items. [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0013/results/panel/split.json] [OBS:experiment/results/sizing.json] [INFER]

## Ranked shortlist

1. **Test task tradeoffs on the complete uniform panel.** The same run can distinguish a weak pool, a pool containing different task specialists, and a pool containing a strong common allocation. [INFER]
2. **Test calibration preference only if a strong common allocation exists.** That result would establish attainable within-pool headroom for a benchmark-free selector. A calibration repeat before establishing headroom cannot show whether a better selector could beat the comparator. [INFER]
3. **Maintain the fresh-cluster inventory for the prospective trial.** The reserve ceiling already rules out one equal-count design. Inventory work can proceed independently of this diagnostic. [INFER]

## Knowledge updates

```claims-jsonl
{"op":"add","id":"C-0096","kind":"hypothesis","title":"Task tradeoffs limit common-allocation headroom","statement":"Among the 20 frozen band-uniform Qwen3-8B allocations per cap at 16,384 tokens, the six-task upper bound allowing a separate intact allocation per task exceeds intact knapsack, and requiring one common allocation costs at least two equally weighted six-task percentage points at both 5.155 and 5.762 GiB.","status":"hypothesized","evidence":[],"parents":["C-0094"],"predictions":["At each cap, the mean of the six best task-specific paired advantages over knapsack is positive, and it exceeds the best single allocation's six-task paired advantage by at least two percentage points."],"falsified_by":"A simultaneous upper bound below two percentage points for the common-allocation penalty, or at or below zero for the task-specific upper bound relative to intact knapsack, at either cap refutes the two-cap hypothesis.","if_true":"Designers of fixed-memory compression searches would measure whether one feasible allocation can combine the available task gains before investing in a more accurate scalar ranking of the same candidate pool.","source":"A"}
```

```refs-jsonl
{"id":"arXiv:2410.14649","title":"EvoPress: Accurate Dynamic Model Compression via Evolutionary Search"}
{"id":"arXiv:1902.09635","title":"NAS-Bench-101: Towards Reproducible Neural Architecture Search"}
```

```searches-jsonl
{"query":"https://arxiv.org/abs/2410.14649","where":"arXiv","purpose":"Verify the compression-search precedent for C-0094.","found":[{"id":"arXiv:2410.14649","title":"EvoPress: Accurate Dynamic Model Compression via Evolutionary Search","relevance":"partial","note":"Studies interacting compression choices and evolutionary optimization."}],"conclusion":"The paper supplies a compression-search precedent; its abstract does not establish the proposed six-task common-allocation penalty."}
{"query":"https://arxiv.org/abs/1902.09635","where":"arXiv","purpose":"Verify the repeated-evaluation search-space precedent for C-0094.","found":[{"id":"arXiv:1902.09635","title":"NAS-Bench-101: Towards Reproducible Neural Architecture Search","relevance":"partial","note":"Uses repeated evaluations of a fixed convolutional architecture space."}],"conclusion":"The paper motivates conditioning a comparison on a defined candidate pool."}
```

```matrix-csv
arXiv:2410.14649,"EvoPress: Accurate Dynamic Model Compression via Evolutionary Search","Dynamic model compression","Feasible non-uniform compression profiles","Evolutionary search over interacting compression choices","Compression experiments","Transfer to the present joint pool is untested","Closest compression-search precedent"
arXiv:1902.09635,"NAS-Bench-101: Towards Reproducible Neural Architecture Search","Convolutional architecture search","Fixed enumerated space with repeated evaluations","Query stored evaluations to compare searches","Repeated architecture training","Different space and downstream tasks","Precedent for finite-pool comparisons"
```

~~~prereg
# Preregistration — Does requiring one allocation hide attainable task gains?

**In plain words.** On the same 20 frozen allocations, compare the best six-task score available from one allocation with the upper bound available if each task could use its own allocation. Measure both against the intact knapsack already scored on the same questions. The result informs whether a better scalar selector could plausibly suffice within this pool. [INFER]

- Type: discriminative
- Target claims: C-0096 (task tradeoffs limit common-allocation headroom), under C-0094 (what limits fixed-cost joint compression search).
- Code change: small
- Depends on: E-0022 (done)
- Size: One frozen set of 20 draws per cap, one greedy run per allocation, and 100 paired question clusters per task across six tasks. Inference conditions on these draws. The measured single-question paired standard deviation ranges from 0 to 30.13 percentage points for the archived baseline pair. At the high end, one task mean has about 3 points of standard error before multiplicity correction. Two points is the decision threshold; the existing panel is an inexpensive screen for effects well away from that boundary. [OBS:experiment/results/per_task_sd.csv] [INFER]
- Inputs: The existing host root is `/login2-data/leesangjun/SJ/actquant/rloop/experiments`. Under it I verified `E-0022/results/draws/draws_band_5.155.json`, `E-0022/results/draws/draws_band_5.762.json`, `E-0023/code/analyze.py`, `E-0023/results/runs/grid344/grid344.jsonl`, and `E-0023/results/runs/knap7/knap7.jsonl`. The last two files supply the independent alignment smoke fixture. The dependency produces `E-0022/results/panel/panel_items.jsonl`, `E-0022/results/p1/{draw-name}.jsonl` for the 40 named draws, and `E-0022/results/p1/{knap7,knap13}.jsonl`. Require the upstream audit and complete first panel before production. The listed wrapper exists on the host. [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0022/code/launch_scoring.py]
- Start from: `E-0023/code/analyze.py` for the paired-question scoring convention. Implement the simultaneous envelope in a new standalone `tests/rloop/task_tradeoff_bounds.py` using the standard library and NumPy.
- One-item command: `bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "python3 -u tests/rloop/task_tradeoff_bounds.py --smoke-pair /NAS/SJ/actquant/rloop/experiments/E-0023/results/runs/grid344/grid344.jsonl /NAS/SJ/actquant/rloop/experiments/E-0023/results/runs/knap7/knap7.jsonl --task json_kv --limit 1"`
- Expected fields: `task`, `cluster`, `input_sha256`, both configuration names, both original scores, paired difference in percentage points, generated-token counts, first-step top-token IDs, and fixture pass flags.
- Question: At both caps, is the task-specific upper bound above intact knapsack, with a penalty of at least two six-task points for requiring one allocation?

## Machine-readable predictions
```predictions
- claim: C-0096
  role: win
  metric: supported_flag
  group: frozen_pool
  direction: above
  threshold: 0.5
  why: "The flag equals one only if the simultaneous lower bound on the common-allocation penalty is at least two points and the lower bound on the task-specific advantage over intact knapsack is positive at both caps."
- claim: C-0096
  role: kill
  metric: refuted_flag
  group: frozen_pool
  direction: above
  threshold: 0.5
  why: "The flag equals one if either cap has a simultaneous upper bound below two points for the penalty or at or below zero for the task-specific advantage over intact knapsack."
```

## Hypotheses under test and predictions

| Explanation | Predicted result |
|---|---|
| Task tradeoffs limit the common allocation | The penalty and task-specific advantage meet both win criteria. |
| The sampled pool lacks sufficient task-level quality | Even the upper confidence bound for task-specific advantage falls at or below zero at a cap. |
| One allocation combines the gains | The penalty's upper bound falls below two points at a cap; the common allocation itself may still beat knapsack. |
| Question noise or limited resolution | Empirical specialists appear, but the bounds cross the decision thresholds. |

## Design

- Manipulated variable: Apply a common-allocation constraint or a task-specific choice to the identical matrix of stored downstream scores. This is a labelled bound. No selected allocation enters deployment or calibration.
- Controlled variables: Identical 20 draws, six equal task weights, first-panel clusters, prompts, greedy decoding, hardware class, full allocation and hard cap in both calculations. No partial configurations or nominee-panel data.
- Strongest simple baseline: The highest six-task mean among **all 20** common allocations, with exactly the same evaluation cost. Intact knapsack supplies a separately measured absolute reference. Grid is outside the hypothesis; a charter win still requires a fresh comparison with both baselines.
- Model and data: Qwen3-8B, 16,384 tokens, at 5.155 and 5.762 GiB. Use `json_kv`, `kilt_nq`, `kilt_triviaqa`, `kilt_hotpotqa`, `icl_banking77`, and `icl_clinic150`.
- Seeds and units: Preserve the upstream draws and scorer seed. Use seed 0 for 20,000 paired bootstrap draws. Reuse each sampled cluster across all arms and caps. Validate that clusters are disjoint across tasks as assumed by stratification; unresolved shared clusters invalidate the run. Do not generalize across search seeds.
- Known-answer tests: With two tasks and two draws scoring paired advantages `(6,−2)` and `(−2,6)` points, recover `F=2`, `T=6`, `G=4`. With identical draws, recover `G=0` exactly. A common permutation of arm names must preserve all metrics. Reject a missing row, duplicate key, over-cap draw or mismatched prompt hash.

## Metrics and statistical criterion

For each cap, compute the six-task mean for each draw and each of its six task means relative to knapsack. Construct one approximate simultaneous 95% paired bootstrap envelope over the 280 means across both caps (two caps × 20 draws × seven means). In each bootstrap replicate take the maximum absolute displacement from the observed mean across all 280 cells. Apply its 95th percentile as a common half-width, in percentage points. Using unstudentized displacements avoids division by zero. Report the half-width and the bootstrap assumptions. [INFER]

Take maxima of the common-allocation lower and upper endpoints to bound `F`. Take the mean of the six taskwise maximum lower and upper endpoints to bound `T`. Bound `G` by `[max(0,T_lower−F_upper), T_upper−F_lower]`. This conservative construction accommodates ties and uses the uncertainty in the strongest common rival. The pointwise maximum on observed data alone cannot trigger promotion. [INFER]

Report per-task and per-cap scores, empirical winners and ties, and the same-task second-best gap. For discordant outputs, retain raw generated tokens, official parsed score, and first-step top-token identities and logits. Report counts of lookup prefix failures, wrong valid class labels, and other outputs with denominators. If equal prompt hashes have conflicting gold answers, inconsistent scorer conventions, or first-step token IDs incompatible with recorded greedy generation after applying the documented decoding rules, invalidate the affected comparison and return HOLD. Mark the other eight caps unmeasured.

## Decision rule

| Outcome | Interpretation | Claim status proposed at analysis | Next stage |
|---|---|---|---|
| Both lower-bound conditions pass at both caps | Different tasks admit gains that a common allocation cannot fully combine. | Support C-0096 within the frozen pool. | P, to design a search method that proposes common allocations combining the gains. |
| Either upper-bound condition fails at either cap | The stated two-cap hypothesis fails. Report separately whether task headroom or the common-allocation penalty was too small. | Refute C-0096 at its stated scope. | P, using `F` to distinguish reachable common quality from limited pool coverage. |
| Bounds overlap, audit fails, or first-panel data are incomplete | Available evidence cannot resolve the practical threshold. | Retain hypothesized status; emit neither decision flag. | A for the uncertainty report; D only if a specific repair can change the decision. |

## Budget

- Max GPU-hours: 0 additional. Reuse E-0022's already scheduled scoring.
- Max wall-clock: 2 CPU-hours after the dependency completes. Run on the CPU partition. No new model inference.

## Pseudocode
```text
freeze expected draw names and byte caps from the two upstream manifests
join all first-panel scores to their task, cluster, prompt hash and intact rival
require complete six-task rectangles and pass fixtures and output alignment checks
compute paired task means, equal-weight common means, F, T and G
resample paired question clusters and construct one joint envelope
apply the two-cap flags, export task tables, raw-output references and bounds
```
~~~

~~~brief
**What changed.** We can now distinguish a pool with too little task-level quality from one in which different allocations do well on different tasks, using an experiment already running.

**Question.** How much downstream score does the search give up by requiring one compression allocation to serve all six tasks?

**Result.** C-0096 (task tradeoffs limit common-allocation headroom) predicts that the best available choice for each task would collectively beat intact knapsack, and that requiring one allocation would cost at least two percentage points at both memory caps. The comparison uses the same 20 allocations on both sides.

**Why we think so.** This is reasoning only. Earlier results showed lookup gains alongside losses on other tasks, but on different allocations. Selecting the largest of 20 noisy scores can itself create apparent task specialists, so the proposed test accounts for all comparisons together.

**What would prove it wrong.** At either cap, a sufficiently precise result showing a penalty below two points, or showing that even the task-specific upper bound cannot beat knapsack, would refute the prediction.

**Disagreements.** None recorded in this solo proposal. Independent gate review is pending.

**Next.** We do not know yet whether the tradeoff is large. Analyze the complete first panel of E-0022 (the running uniform-allocation trial) after audit. This costs zero additional graphics processing unit hours and up to two hours of central processing unit time.
~~~

~~~research-md
# What limits fixed-cost joint compression search?

## Problem

C-0094 (what limits fixed-cost joint compression search) asks why a fixed number of complete calibration evaluations may fail to find a strong compression allocation. The search chooses weight precision, key and value cache precision and grouping, and channel pruning under a hard memory cap. A useful method must choose its allocation without benchmark answers and beat intact grid and knapsack on fresh questions.

## What is established

E-0021 (audited hard-cap grid replay) identified the legal winners of a 520-configuration Qwen3-8B grid at 16,384 tokens. Its runner-ups use 46,661,632 fewer bytes at 5.155 gibibytes and 16,850,848 fewer bytes at 5.762 gibibytes than their respective winners. Their downstream scores remain unknown.

E-0023 (audited comparison of intact grid and knapsack) supports C-0088 (unresolved baseline ordering). With 100 paired questions per task across six tasks and one greedy run per allocation, grid minus knapsack averaged −0.33 percentage points at 5.155 gibibytes and +0.50 at 5.762 gibibytes. Both intervals included zero.

E-0024 (audited sample-size planning) supports C-0095 (conditional trial size from archived variance). At the measured baseline variability, a locked method with a true two-point lead over both baselines needs 423 and 221 independent clusters per task at the respective caps for the planned simultaneous decision. At twice that variance, the estimates rise to 846 and 442. They condition on fixed allocations and an approximate sampling model.

## Current hypotheses

C-0096 (task tradeoffs limit common-allocation headroom) is proposed as hypothesized. A search can sample good performance for each task without finding one allocation that combines those gains. E-0022 (the running uniform-allocation trial) scores all 20 draws per cap on its first panel. The proposed analysis compares the best attainable common score with the upper bound obtained by allowing each task its own allocation. It accounts for the upward bias that comes from inspecting many noisy scores. The practical prediction is a penalty of at least two six-task points and a task-specific upper bound above knapsack at both caps.

The other explanations remain open. The proposal distribution may miss competitive configurations entirely. C-0032 (calibration draw changes paired advantage), owned by another thread, concerns a choice that changes with the calibration documents. A further possibility is that a reproducible calibration preference favors a worse downstream allocation. These last two explanations matter for selection only where the pool actually contains a stronger common allocation.

## Tried and dropped

The project closed uncertainty-band tiebreaking and a held-out calibration winner’s-curse test. A proposed comparison of two grid runner-ups was withdrawn because one reversal could not identify its cause. The cross-cap compatibility inventory and counts of stored answer failures remain supporting tasks.

## Open questions and next step

We do not know yet whether the uniform pool contains a competitive common allocation, only task-specific gains, or neither. The cheapest check reuses all first-panel outputs at zero additional graphics processing unit hours. A wide interval leaves the question open.

For a later prospective trial, the original lookup split reserved 249 of 373 initially fresh clusters. That reserve was already below the 423 per task needed by the stricter equal-count plan. Reconcile exact keys against later use before assigning a fresh sample size. A charter-level result still needs a locked benchmark-free choice, fresh comparisons against both baselines at both caps, and the historical checks at the other budgets.
~~~

```threads
threads:
  - problem: C-0094
    key_hypothesis: C-0096
    key_solution: null
    why: "The complete uniform panel can show whether different tasks admit gains that a single fixed allocation cannot combine."
  - problem: C-0089
    key_hypothesis: null
    key_solution: null
    why: "Cross-cap compatibility remains an archive inventory task."
  - problem: C-0090
    key_hypothesis: null
    key_solution: null
    why: "Stored answer-failure counts remain a supporting task with relevant outputs already scheduled."
```

The proposed ticket depends on the complete first panel. Its result can change the search decision without consuming fresh questions or duplicating the running uniform trial. [INFER]

```vote
next: A
focus: [C-0096, C-0094]
reason: "The pending uniform-allocation trial can distinguish unavailable task-level quality from gains spread across incompatible choices by comparing the best common allocation with a task-specific upper bound at both memory caps."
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
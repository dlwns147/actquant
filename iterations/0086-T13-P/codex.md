The strongest reason to change candidate generation is that even hindsight could not find a competitive allocation among the 20 uniformly sampled configurations at either memory cap. Choosing a separate winner for each task also failed its held-out transfer criterion. I propose testing whether uniform sampling misses useful allocations because it gives much more probability to some precision profiles than to others. The counting argument is exact. Its connection to downstream accuracy is an untested hypothesis. [OBS:E-0022] [OBS:E-0025] [INFER]

## Analysis

### C-0094 — What limits fixed-cost joint compression search?

In E-0022, the audited band-uniform sampling experiment on Qwen3-8B at 16,384 tokens, the best of 20 allocations trailed intact knapsack by 13.8 six-task percentage points at 5.155 GiB and 3.7 points at 5.762 GiB on the first diagnostic panel. In E-0023, the audited hard-cap baseline comparison, corrected grid minus knapsack was −0.33 and +0.50 points respectively, with both intervals crossing zero. Each allocation had one greedy decoding run. These results make corrected grid a serious rival and establish a retrospective upper bound for any selector restricted to the uniform pool on that panel. [OBS:E-0022] [OBS:E-0023]

**C-0113 (uniform sampling of precision profiles)** concerns what a generator counts. For one projection type repeated across \(L\) layers, let \(h_j\) count how many layers receive legal option \(j\). A profile \(h\) has \(L!/\prod_j h_j!\) distinct placements. Sampling complete allocations uniformly therefore favors profiles with many placements. The same counting applies to a cache role when one option specifies bits, group size, and pruning together. On the verified Qwen3 frame, a role’s option has the same byte cost at every depth, so conditioning on the memory band preserves the multiplicity difference among feasible profiles. [OBS:/login2-data/leesangjun/SJ/actquant/search/tests/rloop/e0013_frame.py] [INFER]

The proposed generator gives each feasible tuple of role profiles equal probability, then samples a placement uniformly within each role. The downstream rationale is conditional. If a scored answer depends on preserving a repeated operation across depth, distributing low precision across several instances of that operation can interrupt the computation even when individually damaged instances have small errors. A profile that protects more instances of one role can be scarce under placement-uniform sampling. The proposal neither estimates a per-layer loss nor assumes which role deserves protection. Its main weakness is equally concrete: if **which layers** receive protection matters much more than the counts, random placement can waste the extra profile coverage. I assign moderate plausibility to altered coverage and low plausibility to an immediate win over both strong baselines. [INFER] [SPEC]

The closest project attempt is E-0022, which sampled placements uniformly within the same hard band. The closest verified search precedent located here, *EvoPress: Towards Optimal Dynamic Model Compression via Evolutionary Search*, searches nonuniform compression assignments and documents failures of summed local errors. The proposed test changes the initial probability assigned to each feasible profile, uses complete candidates, and compares intact downstream outputs at equal pool size. The search establishes a relevant precedent but does not establish priority for this sampling law. [FACT:arXiv:2410.14649] [OBS:E-0022] [INFER] [EvoPress](https://arxiv.org/abs/2410.14649)

| Explanation and prior | Equal-cost candidate pools on held-out questions | Disjoint full-document calibration panels | Observation that would defeat the explanation in the tested setting |
|---|---|---|---|
| **Profile multiplicity limits coverage.** The combinatorial bias is certain, but a downstream benefit is speculative. [INFER] | A locked profile-uniform pool contains a common allocation with material headroom over the placement-uniform pool and both fixed baselines. | A coverage gain can occur even with perfectly repeatable calibration rankings. | A simultaneous upper bound excludes the practical headroom for every profile-uniform candidate. |
| **Calibration sampling noise.** C-0032 (calibration draw changes paired advantage) remains plausible because candidates are compared on a finite document panel. The previous task-specific test varied labeled questions, not calibration documents. [OBS:research/T13.md] [INFER] | The pool can contain headroom without a reproducible benchmark-free pick. | Independent panels select different allocations with materially different held-out scores. | Independent panels repeatedly select the same allocation, or select allocations with tightly equivalent downstream scores. |
| **Stable objective misordering.** A repeatable prose-fidelity preference can favor an allocation that answers fewer questions correctly. The historical structured pick’s target-cap deficits motivate this rival. [OBS:CHARTER.md] [INFER] | Hindsight finds a good common allocation, but the frozen calibration objective chooses a weaker one. | Independent panels reproduce the same preference against the held-out winner. | A benchmark-free pick consistently realizes the available headroom on independent pools and questions. |
| **Ordinary question noise.** Maximizing several noisy scores can manufacture apparent headroom. E-0025, the audited task-transfer test, makes this a strong rival for a small observed lead. [OBS:E-0025] [INFER] | A point-estimate winner appears, but the simultaneous interval includes negligible gain. | A change of calibration panel is unnecessary to produce the apparent gain. | A simultaneous lower bound clears the practical threshold on questions kept out of design and selection. |

The highest-value first measurement is the **attainable six-task score of two equally sized, frozen pools**, including uncertainty from looking at every candidate. A precise negative result eliminates the proposed pool before anyone spends a full search budget ranking it. A positive result justifies developing a benchmark-free way to realize its headroom. Neither outcome identifies calibration instability by itself. [INFER]

### C-0108 — Shared key scales and allocation ranking

Thread T15 already owns the intervention that changes whether irrelevant tokens share a key-cache scale with evidence. The proposed coverage test leaves that intervention to T15. A positive coverage result would identify intact allocations worth studying, but would supply no evidence that shared scales caused their advantage. [OBS:knowledge/threads.json] [OBS:knowledge/claims.jsonl] [INFER]

### C-0110 — Trace wrong-record suffixes in lookup outputs

A near-miss copy is insufficient evidence that generation switched records. The cheapest resolving action is a CPU join between each failed output and the values in its own prompt. Count a splice only when the prefix identifies the target uniquely and the exact suffix identifies one distinct donor uniquely. Report ambiguous, absent, and uniquely identified donors separately, retaining the generated tokens. The existing ledger records near-miss copies, but contains no verified count under this stricter definition. This remains a supporting task. [OBS:knowledge/claims.jsonl] [OBS:E-0022] [INFER]

## Open questions

We do not know whether equal profile weighting puts useful allocations within an eight-candidate budget. We also do not know whether any observed benefit would recur across generator seeds. The ticket below tests a finite, reproducible pool. A new seed would be necessary before making a claim about typical search runs. [SPEC] [INFER]

## Ranked shortlist

1. **Test precision-profile sampling against placement-uniform sampling and the intact baselines.** This directly tests candidate coverage on the goal metric and can retire the proposed generator with one panel. [INFER]
2. **Test calibration repeatability only after establishing headroom.** Disjoint full-document panels could distinguish noisy selection from stable misordering once there is a worthwhile choice to recover. [INFER]
3. **Keep suffix provenance as a CPU diagnosis.** Identifying a wrong donor would refine the description of a failure without establishing a search rule. [INFER]

## Knowledge updates

```claims-jsonl
{"op":"add","id":"C-0113","kind":"hypothesis","title":"Uniform precision profiles improve candidate coverage","statement":"At 5.762 GiB on Qwen3-8B at 16,384 tokens, the specified eight-draw pool sampled uniformly over feasible precision-count profiles contains a common allocation whose expected six-task score exceeds the best of eight placement-uniform draws, corrected grid, and intact knapsack by at least two percentage points.","status":"hypothesized","evidence":[],"parents":["C-0094"],"predictions":["On a disjoint question panel at 5.762 GiB, the best common allocation in the locked profile-uniform pool has at least two percentage points of six-task headroom over the strongest locked rival."],"falsified_by":"A valid simultaneous upper confidence bound below two six-task percentage points for the best profile-uniform allocation's lead over the strongest rival refutes the practical coverage claim for the locked pool.","if_true":"Designers of fixed-memory mixed-precision searches would sample precision-count profiles explicitly before spending their full-document evaluation budget on individual layer assignments, and test whether benchmark-free selection can recover the resulting headroom.","source":"A"}
```

```refs-jsonl
{"id":"arXiv:2410.14649","title":"EvoPress: Towards Optimal Dynamic Model Compression via Evolutionary Search"}
```

```searches-jsonl
{"query":"site:arxiv.org mixed precision quantization search distribution layerwise bit allocation random sampling EvoPress candidate generation LLM compression","where":"web","purpose":"Locate the closest whole-allocation search precedent for C-0113.","found":[{"id":"arXiv:2410.14649","title":"EvoPress: Towards Optimal Dynamic Model Compression via Evolutionary Search","relevance":"high","note":"Evolutionary compression search addresses nonuniform assignments and interactions. The located record does not test uniform feasible count profiles against uniform placements."},{"id":"arXiv:2405.14917","title":"SliM-LLM: Salience-Driven Mixed-Precision Quantization for Large Language Models","relevance":"partial","note":"The search result describes salience-driven bit allocation within weights rather than a sampling law over joint weight, cache, and pruning allocations."}],"conclusion":"The search located related nonuniform allocation methods and did not establish an earlier test of the specified two sampling laws on the six-task endpoint. Global novelty remains uncertain."}
```

```matrix-csv
arXiv:2410.14649,"EvoPress: Towards Optimal Dynamic Model Compression via Evolutionary Search","Dynamic language-model compression","Search over variable compression levels subject to a global constraint","Evolutionary whole-model search","Theory and compression experiments","Summed local error can misorder compressed models","Closest search precedent; the proposed test isolates combinatorial weighting of feasible precision profiles."
```

~~~prereg
# Preregistration — Does counting precision profiles change attainable quality?

Eight candidates per generator receive the same complete evaluation. We ask whether the best possible common choice from the new pool clears the strongest measured rival. This is a labeled coverage experiment. It licenses no benchmark-selected deployment pick.

- Type: discriminative
- Target claims: C-0113
- Code change: small
- Depends on: none
- Size: Two fixed pools of eight candidates plus corrected grid and intact knapsack per cap, one greedy run per allocation. Use ranks 1–99 inclusive from each of six tasks on the second panel, giving 594 question clusters per cap before integrity checks. Exclude rank zero because a lookup prompt was inspected during design. On the first panel, held-out macro-score standard deviations across 20 uniform draws were 3.84 and 3.94 points at 5.155 and 5.762 GiB. These describe allocation spread. For question noise, the audited grid comparison with 100 clusters per task had interval half-widths of approximately 2.34 and 1.75 points respectively for a single contrast. Simultaneous limits will be wider. This size can retire a substantially inferior pool or detect a large lead. Effects near two points can give HOLD. [OBS:experiment/results/analysis/all_draws_task_scores.csv] [OBS:E-0023]
- Inputs: Host root `S=/login2-data/leesangjun/SJ/actquant/search`, experiment root `X=/login2-data/leesangjun/SJ/actquant/rloop/experiments`. Existing inputs are `S` (scorer, evaluator, model, quantization and utility modules, `config/qwen3.json`, and `save/awq_table/Qwen3-8B_w234_g128_pileval128x512_asym_bf16/`), `/data-store1/leesangjun/SSD/huggingface/Qwen/Qwen3-8B/` (checkpoint and tokenizer), `/login2-data/leesangjun/SJ/HELMET/` (task loaders, templates and data), `X/E-0022/results/draws/cfgs_band_{5.155,5.762}.json`, `X/E-0022/results/panel2/panel_items.jsonl`, `X/E-0022/results/panels.json`, `X/E-0022/results/panel/` (first panel for smoke only), `X/E-0023/results/prep/` (four intact comparator files and manifest), `/login2-data/leesangjun/sbatch/actquant/cpu_job.sh`, and the two wheels named in the command under host `/login2-data/leesangjun/SJ/wheels/`. The directories and named artifacts are present. The second panel was built and left unscored by the uniform trial. [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0022/exec_report.md]
- Start from: `tests/rloop/e0013_frame.py` for legal options, exact bytes, and architecture encoding, and `tests/rloop/e0013_score2.py` for HELMET tokenization, generation and native scoring. Implement `tests/rloop/t13_profile_coverage.py` as a new entry point. Use the existing precomputed activation-aware weight quantization table identically in all arms, with evaluation datasets empty at model construction so there is no calibration-corpus read. Remeasure all rivals on the same device type and deployment path.
- One-item command: `bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/t13_profile_coverage.py --smoke --cap 5.762 --seed 113 --out /tmp/t13_profile_smoke"`
- Expected fields: The smoke command constructs its own profile candidate and loads the fixed grid from the manifest. For one first-panel lookup item it emits role counts, configuration hashes, exact bytes, cluster and prompt hashes, native scores, generated token IDs and text, first-token top logits, device, and elapsed time for both arms.
- Question: Does the new pool have at least two points of attainable common-allocation headroom at the primary cap of 5.762 GiB?

## Machine-readable predictions

```predictions
- claim: C-0113
  role: win
  metric: coverage_win
  group: primary_5.762
  direction: above
  threshold: 0.5
  why: "A valid simultaneous lower bound above two points establishes practical headroom over every rival for at least one common candidate."
- claim: C-0113
  role: kill
  metric: coverage_kill
  group: primary_5.762
  direction: above
  threshold: 0.5
  why: "A valid simultaneous upper bound below two points excludes the registered headroom for every candidate in the locked pool."
```

## Hypotheses under test and predictions

Profile multiplicity predicts a competitive candidate at the primary cap. Pure selection noise predicts that a favorable sample maximum will lose its apparent advantage after simultaneous inference. If independent layer placement destroys useful structure, even the hindsight best can remain well below grid or knapsack. A positive result leaves the practical benchmark-free selection question open. [INFER]

## Design

- **Manipulation.** For each of seven weight projection roles and each of the two cache roles, sample a weak composition of 36 into its legal option count uniformly by stars and bars. For each cache role, treat the entire legal `(bits, group, prune)` tuple as one option. Draw roles independently, reject the complete tuple unless exact bytes lie in the original 0.05 GiB band immediately below the cap, and uniformly permute each accepted role’s multiset over depths. Lock the first eight distinct configurations per cap. Use NumPy PCG64 seed 113 with separate `SeedSequence([113,5155])` and `SeedSequence([113,5762])` streams, the frame’s option order, and no outcome-dependent retries.
- **Controls and rivals.** Use entries 0–7 in original file order from each audited placement-uniform pool. All 16 candidates per cap have the same band, tuning budget of zero, question clusters, deployment path and decoding settings. Include the intact corrected grid and knapsack from the baseline manifest solely as comparators. Lock hashes before reading verdict outputs. The best of all ten rivals defines the comparison. The same candidate must serve every task.
- **Freshness and validity.** Verify second-panel keys and prompt hashes against the saved inventory and subsequent completed or running experiment manifests before scoring. Record which manifests were checked. Unresolved exposure, a missing pair, a memory violation, mismatched prompt or metric, or incompatible model settings forces HOLD. Use Qwen3-8B at 16,384 tokens and A100-80GB throughout. Do not substitute a more favorable panel or seed.
- **Known answers.** Enumerate three binary layers. Before conditioning, the four count profiles must each have mass \(1/4\) under the new law and masses \(1/8,3/8,3/8,1/8\) under uniform placements. Repeat with a band retaining only counts 0 and 1 and verify conditional masses \(1/2,1/2\) versus \(1/4,3/4\). Verify integer bytes after placement, including both band edges. On synthetic paired score arrays, plant a common winner, a losing pool, tied candidates, and an invalid lower-logit greedy output. Require WIN, KILL, HOLD at the boundary, and invalid/HOLD respectively.

## Metrics

For each candidate \(i\) and rival \(j\), compute the equally weighted mean of the six native task-score differences in percentage points, \(d_{ij}\). The estimand is \(H=\max_i\min_j d_{ij}\). Form simultaneous paired 95% intervals across all 80 contrasts at the primary cap using 20,000 task-stratified cluster bootstrap replicates, seed 114. Resample each underlying question once per replicate and carry all arms together. Use the 95th percentile of the largest absolute centered contrast error as the common half-width. Transform the lower and upper endpoints separately through the same max–min operation. Report the secondary cap identically, labeled exploratory. The bounds concern these fixed pools and conditional question sampling.

Publish the full task-by-cap table, budget in bytes, each generated answer and its token IDs, output type, first-token top logits, and a paired disagreement example per nonempty task and cap. A generated first token below the stored maximum invalidates the comparison. An exact tie at the maximum is valid. Keep the best uniform, grid, and knapsack contrasts visible separately.

## Decision rule

| Outcome | Interpretation | Claim action | Next stage |
|---|---|---|---|
| Valid primary lower bound > +2 points | A common candidate clears every rival. | Propose support for the locked-pool claim. | A, then design a benchmark-free selection trial. |
| Valid primary upper bound < +2 points | The tested pool lacks practical headroom. | Propose refutation for this pool. | A, then retire this generator at this draw budget. |
| Otherwise, including invalid data | The experiment cannot resolve the threshold. | Retain hypothesized status. | A for uncertainty, or D for a recoverable execution failure. |

Emit integer flags for the first two rows, both zero on HOLD. Also emit the raw estimate, bounds and every rival contrast so the flags can be independently reconstructed.

## Budget

- Max GPU-hours: 32 A100-80GB hours, including smoke and setup. The audited uniform trial used 26.39 GPU-hours for its broader first-panel run. Here 36 allocation-cap evaluations at 594 items each suggest roughly 22–24 GPU-hours if throughput transfers. Enforce the ceiling using smoke timing and measured job consumption. [OBS:E-0022] [INFER]
- Max wall-clock: 12 execution hours with parallel jobs, excluding scheduler wait. Limit CPU profile construction to one hour per cap. An unfinished pool gives HOLD before GPU submission.

## Pseudocode

```text
check the frame, input hashes, exposure manifests, and synthetic fixtures
build and hash both candidate pools and the intact comparator identities
smoke-test one first-panel item and verify scores, logits, bytes, and timing
for each cap and locked allocation, decode all eligible second-panel items
join arms by task, cluster and prompt hash and verify complete paired support
compute all task scores, paired contrasts, simultaneous limits and decision flags
```
~~~

~~~brief
**What changed.** We specified a test of whether the way a search counts allocations prevents it from reaching competitive ones.

**Question.** At fixed memory and candidate count, would the search reach better answers if it first chose how many layers receive each precision setting, then chose their positions?

**Result.** The proposed experiment compares eight candidates from this rule with eight ordinary random candidates, corrected grid, and intact knapsack. One allocation must work across all six tasks.

**Why we think so.** In E-0022 (audited uniform sampling), the best of 20 draws at 5.762 gibibytes trailed knapsack by 3.7 percentage points. Basic counting shows that ordinary sampling favors precision profiles with many possible placements. Whether the neglected profiles produce better answers is reasoning only.

**What would prove it wrong.** At 5.762 gibibytes, an upper confidence bound below a two-point six-task lead over the strongest rival would refute the prediction for the locked pool.

**Disagreements.** None recorded. Independent review of the proposal is pending.

**Next.** Lock the candidates, verify that the second question panel remains unused, and score every arm. We do not know yet whether this changes attainable quality. The experiment has a ceiling of 32 graphics processing unit hours.
~~~

~~~research-md
# What limits fixed-cost joint compression search?

## Problem

C-0094 (what limits fixed-cost joint compression search) asks whether a long-context language model loses downstream accuracy because search generates weak candidates or because calibration picks the wrong candidate. Each candidate allocates weight precision, key and value cache precision and grouping, and channel pruning under a hard memory cap.

## What is established

E-0021 (audited grid replay) identified the legal grid winners at 5.155 and 5.762 gibibytes. E-0023 (audited grid-versus-knapsack comparison) found differences of −0.33 and +0.50 six-task percentage points respectively, using 100 paired questions per task and one greedy run per allocation. Both intervals included zero. Either baseline can therefore matter when judging a new candidate.

E-0022 (audited uniform sampling) found that none of 20 randomly drawn allocations per cap reached intact knapsack on the first panel. Even the best draws trailed by 13.8 points at 5.155 gibibytes and 3.7 points at 5.762 gibibytes. This measures the sampled pools. The competitive tail of the full space remains unresolved.

E-0025 (audited task-specific selection) tested C-0096 (task-specific gains transfer to new questions). At 5.762 gibibytes, choosing separate task winners from the same 20 draws gained four points over one common choice on 50 selection questions per task, then lost three points on 50 held-out questions per task. The approximate 95% interval was −6.26 to +0.26 points. Independent review endorsed retiring the two-point transfer prediction for those choices.

E-0024 (audited trial-size planning) estimated that a later locked trial would need 423 and 221 independent questions per task at the respective caps for 80% planned joint power to detect a true two-point lead, conditional on the archived baseline variances. The proposed coverage experiment uses a smaller panel to detect large differences or retire a weak generator.

## Current hypotheses

C-0113 (uniform precision profiles improve candidate coverage) is proposed and untested. Two allocations can use the same counts of precision settings but put them in different layers. Some count profiles permit vastly more placements than others. Ordinary uniform sampling favors these common profiles. A generator that samples count profiles uniformly may reach a configuration that preserves a repeated operation across depth. Random placement could still lose the layers that matter most.

The test locks eight candidates per generator and compares their attainable six-task scores with corrected grid and intact knapsack. Confidence limits account for examining all candidates. A positive result would establish headroom for these draws. A deployable method would still need to pick the winning allocation without benchmark answers.

C-0032 (calibration draw changes paired advantage) remains a separate explanation in another thread. Stable calibration misordering is also possible. The candidate-generation experiment isolates what a pool contains.

## Tried and dropped

The held-out test retired task-specific selection from the uniform pool at the primary cap. Earlier work closed calibration-uncertainty tiebreaking and additive rate-distortion guidance. A two-runner-up comparison was withdrawn because a reversal would leave its cause unresolved.

## Open questions and next step

We do not know yet whether count profiles or their layer positions dominate attainable downstream quality. The cheapest direct test uses the already constructed second panel, after an exposure check, and measures both frozen pools under the same inference settings. The ceiling is 32 graphics processing unit hours. A second generator seed and a fresh benchmark-free selection trial would be justified only after the first pool shows practical headroom.
~~~

```threads
threads:
  - problem: C-0094
    key_hypothesis: C-0113
    key_solution: null
    why: "A matched comparison of two candidate pools can establish whether changing how allocations are sampled creates downstream headroom."
  - problem: C-0108
    key_hypothesis: null
    key_solution: null
    why: "The shared-key-scale intervention belongs to thread T15, and candidate coverage alone cannot identify its mechanism."
  - problem: C-0110
    key_hypothesis: null
    key_solution: null
    why: "An exact join between generated suffixes and prompt records can settle the archived provenance question."
```

The next decision requires complete paired outputs from the proposed experiment. Another calibration hypothesis would leave the candidate-coverage question unanswered. [INFER]

```vote
next: A
focus: [C-0094, C-0113]
reason: "Analyze whether eight allocations drawn by precision-count profile contain a common choice with a two-point six-task lead over placement-uniform sampling, corrected grid, and intact knapsack at 5.762 GiB."
est_cost_gpu_h: 32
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
I’m advancing two search methods for C-0114 (multi-budget compression-search efficiency). The first tests whether choosing proposals jointly for the deployment caps recovers archived target picks in fewer complete evaluations. The second tests whether a single legal edit to a strong larger-cap allocation yields better tight-cap proposals than mutating the tight-cap incumbent. Both are fixed-archive tests with limited replication. [OBS:draft.md] [OBS:review.md] [INFER]

```response
- id: I1
  issue: "Cap proximity can reflect memory monotonicity, and historical score ranking already reached the target-cap ceiling on the discovery trace."
  decision: alternative
  reason: "Use cap proximity and a cap-specific most-bytes control throughout the held-out replay. Restricting the primary comparison to rounds with under 90% realized recovery would select the test subset using the outcomes."
  changed: "C-0139 preregistration, Strongest simple baseline and Metrics. Added both byte-only comparators and retained all eligible rounds."
- id: I2
  issue: "Within-batch gain recovery does not measure the evaluation cost of reaching the late target picks."
  decision: alternative
  reason: "Use evaluations to first selection of the archived target score on both traces. Also report its first available round and keep that round fixed across policies, because archived replay cannot measure when a different live search would generate the pick."
  changed: "C-0139 preregistration, Inputs, Metrics, and all prediction rows. Time to target is primary and pooled gain recovery is secondary."
- id: I3
  issue: "Equal-byte locality may have too few informative pairs, while batch gain and cross-cap repair test distinct methods."
  decision: accept
  reason: "Advance batch gain first and repair second. Repair also faces sparse matching, so count support before opening current scores and require informative matched opportunities before interpreting a null."
  changed: "Ranked shortlist and the new claims C-0139 and C-0140. The C-0140 preregistration adds a score-blind overlap count and an explicit HOLD outcome."
- id: I4
  issue: "An unspecified joint score forecast would confound the comparison."
  decision: accept
  reason: "Use the historical nearest-neighbor predictor for all forecast-based arms. Its point prediction is a degenerate joint forecast and is sufficient to test the effect of selecting a set."
  changed: "C-0139 preregistration, Controlled variables and Pseudocode."
```

## Analysis

### Convergent

C-0133 (cap proximity recovers all archived gain) comes from E-0034 (the half-batch compression-search replay). On one Qwen3-8B trajectory, a shared shortlist of 25 of 50 proposals recovered all available calibration gain across 39 productive cap–round cells. Historical nearest-neighbor score ranking recovered 70.34% of pooled gain and 100% at each of the two primary caps, 5.155 and 5.762 gibibytes (GiB). The run failed its formal audit, and a re-audit of existing artifacts was approved. These exploratory results motivate a strong byte-only control. [OBS:knowledge/claims.jsonl] [OBS:experiment/audit.json] [OBS:process/directives.md] [OBS:draft.md] [OBS:review.md]

Batch selection targets redundancy across deployment caps. Each additional candidate contributes only the improvement beyond the best already selected candidate at each cap it fits. As the selected set grows, that contribution can only decrease. The sum across caps is therefore monotone submodular, and taking its expectation preserves that property. Greedy selection under a fixed evaluation count guarantees at least \(1-1/e\) of the optimal **forecast** objective. The empirical question is whether that objective buys earlier recovery on realized scores. Joint batch acquisition and preference-shaped improvement are established precedents. The project comparison is whether putting the utility at the deployment caps improves on its existing resource-axis acquisition at equal count. [INFER] [OBS:draft.md] [OBS:review.md] [FACT:arXiv:2006.05078] [FACT:arXiv:2605.28746] [Parallel expected hypervolume improvement](https://arxiv.org/abs/2006.05078), [Preference-shaped expected improvement](https://arxiv.org/abs/2605.28746).

One-edit repair asks a separate question about proposal generation. It keeps all but one setting from a strong larger-cap parent and uses the memory calculator to check the resulting allocation. The closest project precedent is G-0110 (unrestricted evolutionary genome search), which lost to the product search on calibration score at eight of ten budgets in its logged comparison. EvoPress establishes evolutionary compression with nonuniform precision. The proposed test isolates whether the **choice of parent** helps at equal child memory within the same generator and round. [OBS:knowledge/graveyard.jsonl] [OBS:draft.md] [OBS:review.md] [FACT:arXiv:2410.14649] [INFER] [EvoPress](https://arxiv.org/abs/2410.14649).

### Divergent

- **A** proposed testing cap-proximity transfer on a Llama trajectory from a similar acquisition family and a Qwen3 trajectory from a different generator and proposal space. The distinction survives review and matters when interpreting differences between traces. [OBS:draft.md]
- **B** proposed measuring the number of evaluations to the final archived target pick. That endpoint makes the ceiling visible at each primary cap and distinguishes faster recovery from greater pooled within-batch gain. [OBS:review.md] [INFER]

### Conflicts

- **Portfolio priority.** A ranked cap proximity and allocation locality first. B ranked batch gain and one-edit repair first because the discovery run leaves no headroom for score rank at the two primary caps, and locality may yield sparse exact-byte pairs. The cheapest empirical check is a zero-graphics-processing-unit-hour replay with byte-only controls plus a score-blind count of comparable one-edit proposals. [OBS:draft.md] [OBS:review.md]
- **Primary outcome.** A prioritized pooled gain recovery. B prioritized evaluation count to each final target pick. Report both on the same replay at no additional evaluation cost. A disagreement between them tells us whether increased within-batch gain translates into recovering the archived target sooner. [OBS:draft.md] [OBS:review.md] [INFER]

### Dropped

- **Cap-proximity transfer as a standalone experiment.** It remains a control because memory alone can explain the exploratory result, and the discovery trace has a ceiling at the two primary caps. [OBS:review.md]
- **Equal-byte allocation locality as a standalone experiment.** The review found weak decision value when valid matches may be sparse. The repair experiment uses exact-byte matching to answer a specific generator decision. Neither candidate received a terminal ledger status. [OBS:review.md] [INFER]

## Open questions

- Can a selector recover the target scores more cheaply on both fixed proposal streams? The Llama file contains 199 logged append boundaries and 50 further rows in the final snapshot. The primary replay uses the verified prefix and reports target sensitivity to the tail separately. The Qwen3 archive has variable batch lengths, so evaluation counts use actual shortlist sizes. [OBS:draft.md] [OBS:/login2-data/leesangjun/SJ/actquant/search/save/awq_table/bo3/Llama-3.1-8B-Instruct_eps_moo4_keep/iter_history.json] [OBS:/login2-data/leesangjun/SJ/actquant/search/save/awq_table/bo3/Llama-3.1-8B-Instruct_eps_moo4_keep/iter_200.stats] [OBS:/login2-data/leesangjun/SJ/actquant/search/save/awq_table/bo3/Qwen3-8B_elites_genome/iter_history.json]
- Does the archive contain enough exact-byte, one-edit matches for repair? Count eligible pairs without reading current-round scores. Where support is sparse, the retrospective result stays inconclusive. [OBS:review.md] [INFER]

## Ranked shortlist

1. **C-0139 (batch gain at deployment caps).** It tests the value of buying complementary evaluations against several simpler policies on a common forecast. [OBS:review.md] [INFER]
2. **C-0140 (one-edit repair from larger cap).** It tests a distinct generator change with an inexpensive check of whether the archive supports the comparison. [OBS:review.md] [INFER]

## Knowledge updates

```claims-jsonl
{"op":"add","id":"C-0139","kind":"solution","candidate":"batch-gain-at-deployment-caps","title":"Batch gain at deployment caps","statement":"Greedy selection by joint forecast improvement at hard deployment caps recovers late feasible calibration targets with fewer complete evaluations than equal-count singleton, byte-only, or resource-axis selection on fixed joint compression proposal streams.","status":"hypothesized","evidence":[],"parents":["C-0114","C-0133"],"predictions":["On each of two archived trajectories and at both 5.155 and 5.762 GiB, greedy cap gain reaches the verified archived target and saves at least 25 complete evaluations over the fastest comparator, with censoring handled conservatively."],"falsified_by":"On valid and informative fixed-stream replays, greedy cap gain has no evaluation-count lead over the fastest comparator in any of the four trajectory and target-cap comparisons.","if_true":"Developers of multi-objective compression searches using joint expected hypervolume improvement would have reason to test acquisition concentrated at their actual deployment caps in a live search before adopting it.","source":"A"}
{"op":"add","id":"C-0140","kind":"solution","candidate":"one-edit-repair-from-larger-cap","title":"One-edit repair from larger cap","statement":"A one-setting feasible repair of the previously measured incumbent at the next larger memory cap produces more tight-cap calibration improvements than an exact-byte-matched one-setting mutation of the tight-cap incumbent.","status":"hypothesized","evidence":[],"parents":["C-0114"],"predictions":["On each of two archived trajectories, larger-cap repair yields at least one additional record-improving child across the two target caps after deleting any one matched round, with informative matches at both caps."],"falsified_by":"On both archived trajectories with informative matched opportunities at both target caps, even the most favorable single-round deletion or undeleted analysis leaves no net increase in record-improving children from larger-cap repair.","if_true":"Developers of EvoPress-style evolutionary compression searches would have reason to test cross-budget parent selection via a single feasible edit instead of seeding every tighter-budget mutation from its own incumbent.","source":"A"}
```

```refs-jsonl
{"id":"arXiv:2006.05078","title":"Differentiable Expected Hypervolume Improvement for Parallel Multi-Objective Bayesian Optimization"}
{"id":"arXiv:2605.28746","title":"Preference-Shaped Expected Hypervolume and R2 Improvement: Exact Computation and Monotonicity"}
{"id":"arXiv:2410.14649","title":"EvoPress: Accurate Dynamic Model Compression via Evolutionary Search"}
```



~~~brief
**What changed.** We prioritized joint batch selection at deployment memory limits and one-edit repair from a larger allocation.

**Question.** Can either method spend complete calibration evaluations more effectively when choosing weight precision, key and value cache precision, and pruning together?

**Result.** C-0139 (batch gain at deployment caps) tests whether a shared shortlist recovers archived target scores with fewer evaluations at 5.155 and 5.762 gibibytes. C-0140 (one-edit repair from larger cap) tests whether changing one setting in a larger-cap incumbent yields more tight-cap records than mutating the tight-cap incumbent at identical memory.

**Why we think so.** The case for both methods is reasoning only. Verified papers establish related batch acquisition and evolutionary compression methods. C-0133 (full archived gain from cap proximity) is an exploratory result from one Qwen3-8B trajectory whose replay failed formal audit. It motivates a control based on unused memory.

**What would prove it wrong.** Batch selection loses its case if it saves evaluations in none of the informative target comparisons. Repair loses its case if informative matched comparisons show that tight-cap mutation matches or beats it on both trajectories.

**Disagreements.** One model originally prioritized testing whether cap proximity transfers. The other prioritized evaluation count to the target scores. The final design reports both timing and within-round gain.

**Next.** Run two archive tests in up to three central processing unit job-hours and zero graphics processing unit hours. We do not know yet whether exact-byte repair matches are common enough to decide the comparison. Counting them is the first check.
~~~

~~~research-md
# Finding useful compression allocations with fewer evaluations

## Problem

C-0114 (multi-budget compression-search efficiency) asks how to allocate complete evaluations when searching over model-weight precision, key and value cache settings, and pruning under hard deployment memory limits. In one Qwen3-8B search record, 162 of 200 batches improved none of the ten memory limits. The final improvements at the 5.155 and 5.762 gibibyte limits arrived in rounds 149 and 174. A more efficient procedure would spend fewer evaluations reaching strong allocations, which could leave more evaluations available for further search.

## What is established

Verified papers establish parallel expected hypervolume improvement as a way to choose a batch jointly and EvoPress as an evolutionary method for nonuniform compression. The deployment-cap comparison and the cross-cap parent comparison remain open.

This thread has no formally audited replay result. E-0034 (half-batch compression-search replay) completed, but the audit gate misread 520 seed evaluations within one Qwen3-8B trajectory as 520 independent units. A re-audit of existing artifacts was approved. In exploratory results, historical score rank recovered 70.34% of the available calibration gain overall, compared with 34.95% for allocation coverage, with 25 of 50 proposals per round in each arm. C-0133 (cap proximity recovers all archived gain) records an exploratory finding of 100% recovery from a shortlist based on unused memory, across 39 productive combinations of cap and round on that trajectory. Historical score rank also recovered 100% at each primary cap.

## Current hypotheses

C-0139 (batch gain at deployment caps) is hypothesized. It chooses proposals by how much they jointly improve the predicted best feasible score at the actual deployment limits. Diminishing returns gives a greedy optimization guarantee for the forecast. An archive test measures evaluations to the target scores against byte-only selection, historical score rank, and resource-axis hypervolume selection using the same proposal streams.

C-0140 (one-edit repair from larger cap) is hypothesized. It tries to preserve useful precision placement from the best allocation at the next larger cap by changing just one setting. The first comparison tests archived repairs against mutations of tight-cap incumbents at identical child memory and evaluation count. The test first checks whether enough comparable proposals exist.

C-0120 (feasible allocation coverage improves batch yield) and C-0126 (pooled allocation coverage improves gain recovery) remain hypothesized in the ledger. The exploratory replay disfavors coverage, with formal interpretation pending audit.

## Tried and dropped

E-0031 (first half-batch compression-search replay) failed admission before launch. G-0093 (surrogate-guided product search) supplies a historical search comparator. G-0110 (unrestricted evolutionary genome search) was closed after worse calibration results at eight of ten caps versus product search. The cap-proximity rule now serves as a control. The standalone allocation-locality test was left out of the two-experiment portfolio because exact-memory matches may be sparse and its decision value was weaker.

## Open questions and next step

We do not know yet which batch selector reaches the archived target scores with fewer evaluations, or whether enough exact-memory pairs exist to assess repair. The cheapest checks use the saved Llama and Qwen3 trajectories and require zero graphics processing unit hours. Each archive is a single search run. A positive batch replay would justify a live test where each policy updates the search using its own evaluated proposals. A positive repair replay would justify generating new matched proposals. Eventual benchmark adoption requires locking picks before testing on fresh items against both grid and knapsack at equal memory.
~~~

The two preregistrations provide separate comparisons at zero GPU-hours. Move to A once the tickets are queued, and assess the results within the fixed-archive scope. [INFER]

```vote
next: A
focus: [C-0139, C-0140]
reason: "Once the tickets are queued, analyze C-0139 (batch gain at deployment caps) and C-0140 (one-edit repair from larger cap) to decide whether either warrants a live search trial."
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

~~~prereg
# Preregistration — Batch gain at deployment caps

**In plain words.** Replay fixed streams of compression proposals at the same evaluation allowance per policy. Test whether buying a set of proposals with complementary predicted gains saves complete evaluations on the way to the best archived scores at the two primary memory caps.

- Type: poc
- Target claims: C-0139 (batch gain at deployment caps).
- Code change: new
- Depends on: none
- Size: Two independently generated seed-0 search trajectories, one Llama-3.1-8B trajectory with 199 logged rounds and one Qwen3-8B trajectory with 200. Rounds and caps are repeated measurements within each trajectory. Replay is deterministic, so within-file sampling noise is zero. A single missed late pick can dominate the result, and between-run variation is unknown. Require a full 25-evaluation nominal batch of savings in every primary cell.
- Inputs: `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/bo3/Llama-3.1-8B-Instruct_eps_moo4_keep/iter_200.stats`, `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/bo3/Llama-3.1-8B-Instruct_eps_moo4_keep/iter_history.json`, `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/bo3/Qwen3-8B_elites_genome/iter_200.stats`, `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/bo3/Qwen3-8B_elites_genome/iter_history.json`, `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/2611231600_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_s0le/archs.csv`, `/login2-data/leesangjun/SJ/actquant/search/config/llama.json`, `/login2-data/leesangjun/SJ/actquant/search/config/qwen3.json`, `/login2-data/leesangjun/SJ/actquant/search/utils/__init__.py`, `/login2-data/leesangjun/SJ/actquant/search/utils/func.py`, `/login2-data/leesangjun/sbatch/actquant/cpu_job.sh`.
- Start from: Use `tests/rloop/pooled_feasible_cover_replay.py` as a reference for feature encoding, memory, and score ranking. Port the magnitude-based four-objective acquisition geometry from `tests/elite_search.py` into the new replay. The references are used during implementation.
- One-item command: `bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "cd /login2-data/leesangjun/SJ/actquant/search && python3 -B -u tests/rloop/deployment_cap_gain_replay.py --archive qwen-genome --round 1 --smoke"`
- Expected fields: Archive, round, seed and append bounds, cap bytes, candidate bytes, forecast, entering score, policy, selected row IDs, shortlist size, cumulative evaluations, first availability, hit status and sanity checks.
- Question: Does joint cap gain recover both archived target scores at least one nominal shortlist earlier than the fastest comparator on each trace?
- Rival mechanism: Historical score or byte rank already concentrates evaluations on the relevant candidates, or resource-axis hypervolume already provides the requisite diversity. The fastest comparator should then reach the same scores at least as cheaply on the same proposals.
- Threshold basis: Twenty-five complete evaluations are the cost of one nominal shortlist. A saving of that size at both primary caps on both traces warrants testing the policy in a live feedback loop. Zero savings everywhere leaves the simpler policy sufficient for this replay.

```predictions
- claim: C-0139
  role: win
  metric: both_targets_both_traces_save_one_batch
  group: cap_gain
  direction: above
  threshold: 0.5
  why: "The policy reaches all four targets and leads the fastest comparator in every cell by at least 25 complete evaluations."
- claim: C-0139
  role: kill
  metric: no_target_cell_has_evaluation_lead
  group: cap_gain
  direction: above
  threshold: 0.5
  why: "No informative target cell shows a lead over the fastest comparator."
```

## Hypotheses under test and predictions

| Explanation | Prediction |
|---|---|
| Joint cap utility finds complementary candidates | At the same shortlist size, the policy reaches both target scores earlier in evaluation count than the best rival on both archives. |
| Score or memory rank already finds the target candidates | One of the simple selectors or resource-axis hypervolume matches or beats joint cap utility. |

## Design

- Manipulated variable: Acquisition rule. For predicted score \(\hat J_i\) and entering feasible incumbent \(I_c>0\), set \(g_{ic}=\max(0,1-\hat J_i/I_c)\) for candidates within cap \(c\), and zero otherwise. Greedily maximize the sum over all ten caps of the maximum selected \(g_{ic}\). Use canonical allocation hash and stable row ID for ties, including zero marginal gains.
- Controlled variables: Use the same logged pool, allowance \(k=\min(25,n_{\rm round})\), prior rows, and entering incumbents per round. Fit no tunable parameters. Predict a candidate’s point score as the mean of all minimum-Hamming-distance prior scores, using intact per-layer settings and excluding every current-round score. Commit all lists before revealing the full batch and advancing common history. Apply hard cap bytes derived from the CSV budget column. Recompute bytes from model metadata at 16,384 tokens and the archived grouping, sink, and residual conventions. Use only the CSV budget column.
- Strongest simple baseline: Fastest per-cell policy among singleton score rank, singleton cap-gain rank, cap proximity, first \(k\) in archived order, and greedy magnitude hypervolume improvement on the project’s attention-bit, multilayer-perceptron-bit, effective-cache-bit, and score axes. Give hypervolume the same forecast and prior-only resource front and reference rule. Report the realized-score oracle over each full batch and the original full-batch evaluation count separately. Also report a cap-specific most-bytes-under-cap shortlist as a strong score-blind control for each cap. Each cap-specific list receives \(k\) slots in its own comparison.
- Model / data and units: One trajectory per archive. Verify protocols, finite complete scores, append boundaries and archive row counts. Use the verified 199-round Llama prefix for timing, with an explicit sensitivity report of whether its unlogged tail changes the target score. Use all verified Qwen3 rounds with their actual lengths. Document the archived model, generator and proposal-space differences.
- Known-answer / sanity test: With two caps and three candidates having forecast gain vectors \((0.9,0),(0.8,0),(0,0.7)\) and two slots, greedy selects the first and third and obtains \(1.6\) within \(0.1\). Check exact-cap inclusion, unique selections, score-permutation invariance before reveal, and a planted late hit versus a right-censored miss. Verify the hypervolume implementation on a small exact union of boxes.

## Metrics

- Primary: Number of post-seed complete evaluations by the end of the first selected round that reaches the minimum feasible score in the verified archive prefix, separately by trajectory and primary cap. A tied feasible minimum counts. Report the first available round and oracle headroom. With equal total replay cost \(H\), credit a reached target against a censored rival only with the conservative lead \(H-T_{\rm hit}\). A missed target cannot count as a win. A cell where every shortlist misses or the target is already in the seed set is uninformative. Omit win and kill indicators unless all four cells are informative and input checks pass.
- Secondary: Raw timing and censoring for all rivals and all caps, pooled and per-cap within-round gain recovery, final selected score, and CPU acquisition time. Write Boolean decision metrics as 0 or 1 in `results/metrics.json` and one summary unit per trajectory.

## Decision rule

| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| Targets reached with at least 25 evaluations saved in all four cells | The policy merits a test with its own live search feedback. | Seek audited support for fixed-stream recovery. | A |
| No lead in any of four informative cells | The strongest rival suffices across the measured targets. | Seek audited refutation of C-0139 for this setting. | A |
| Mixed results or an uninformative cell | The traces do not establish a transferable lead. | Keep hypothesized. | A |
| Integrity or sanity failure | Timing is invalid. | Withhold decision indicators. | D if recoverable |

## Budget

- Max GPU-hours: 0.
- Max wall-clock: Two CPU hours, excluding queue wait.

## Pseudocode

```text
validate inputs, protocols, bytes and append boundaries
for archive:
    define verified prefix and offline target scores for evaluation
    initialize common history from seed rows
    for logged batch:
        forecast from common history
        lock equal-count policy lists using features, bytes and forecasts
        reveal complete scores and update timing, gains and common history
    compare timing with the fastest rival per cap using censoring bounds
emit per-trajectory summaries and the guarded decision indicators
```
~~~

~~~prereg
# Preregistration — One-edit repair from the next larger cap

**In plain words.** Compare two proposals from the same logged round that use exactly the same memory. One must be a single legal edit from the incumbent at the next larger cap, and the other a single legal edit from the incumbent at the tight cap. Count usable matches before comparing their stored calibration scores.

- Type: poc
- Target claims: C-0140 (one-edit repair from larger cap).
- Code change: new
- Depends on: none
- Size: The same two seed-0 archives, with at most one matched pair per target cap and round. The independent unit is the trajectory. Each round contributes at most two paired record comparisons. Their frequency and between-run variation are unknown. Require the decision to survive deletion of any whole round and require a discordant record outcome at each primary cap for each archive.
- Inputs: `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/bo3/Llama-3.1-8B-Instruct_eps_moo4_keep/iter_200.stats`, `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/bo3/Llama-3.1-8B-Instruct_eps_moo4_keep/iter_history.json`, `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/bo3/Qwen3-8B_elites_genome/iter_200.stats`, `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/bo3/Qwen3-8B_elites_genome/iter_history.json`, `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/2611231600_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_s0le/archs.csv`, `/login2-data/leesangjun/SJ/actquant/search/config/llama.json`, `/login2-data/leesangjun/SJ/actquant/search/config/qwen3.json`, `/login2-data/leesangjun/SJ/actquant/search/utils/__init__.py`, `/login2-data/leesangjun/SJ/actquant/search/utils/func.py`, `/login2-data/leesangjun/sbatch/actquant/cpu_job.sh`.
- Start from: Use the feature encoding and memory calculation in `tests/rloop/pooled_feasible_cover_replay.py` as implementation references. Build a separate runner for incumbent and one-edit matching.
- One-item command: `bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "cd /login2-data/leesangjun/SJ/actquant/search && python3 -B -u tests/rloop/cross_cap_repair_replay.py --archive qwen-genome --round 1 --smoke"`
- Expected fields: Archive, round, adjacent caps, prior parent IDs and scores, eligible child counts, exact-byte match count, selected pair IDs, edited coordinate, feasibility checks, and record-improvement flags after reveal. A real round with zero matches should emit a valid zero count.
- Question: Does a larger-cap parent produce more new tight-cap records than direct mutation at equal child bytes and evaluation count?
- Rival mechanism: The larger parent depends on the capacity removed by the feasibility edit. At matched bytes and equal evaluation count, direct tight-cap mutation should match or exceed the repair record rate.
- Threshold basis: One additional incumbent replacement is the smallest observable event that changes the archive's search state. Require at least one net replacement on each trace after any one-round deletion before paying for newly generated proposals.

```predictions
- claim: C-0140
  role: win
  metric: robust_extra_record_on_both_traces
  group: cross_cap_repair
  direction: above
  threshold: 0.5
  why: "Each informative trace has at least one more record-improving repair after every whole-round deletion and in the full sample."
- claim: C-0140
  role: kill
  metric: neither_trace_has_positive_record_advantage
  group: cross_cap_repair
  direction: above
  threshold: 0.5
  why: "Neither informative trace shows a positive net record gain under any whole-round deletion or in the full sample."
```

## Hypotheses under test and predictions

| Explanation | Prediction |
|---|---|
| Larger-cap incumbents transfer useful joint precision placements | Repaired children set more new tight-cap records than the matched direct mutations. |
| Direct feasible mutation already captures the useful local variation | Matched direct mutations tie or beat repairs in record count. |

## Design

- Manipulated variable: Parent source. For each round and each target cap, identify the best previously scored feasible tight-cap allocation and the best previously scored feasible allocation at the immediately larger CSV cap. Break parent ties by earliest row. Test transfer only if the larger incumbent exceeds the tighter cap.
- Strongest simple baseline: A child exactly one legal edit from the tight-cap incumbent. Count a weight setting, a cache `(bits, group size)` tuple, or a pruning setting at one coordinate as one edit. Use the same encoding and legality checks for both arms. Exclude children qualifying for both arms and allocations already evaluated before the round.
- Controlled variables: Compare within archive, round, target cap, and exact child bytes. Choose one pair by lexicographic order of canonical allocation hashes and row IDs among exact-byte matches, before revealing current scores. Record zero-match rounds and all available match counts. Update both incumbents only after reveal using the common history. Use project-search parents only. Validate and use the same logged archive prefixes, memory parameters, and cap source as C-0139.
- Seeds / independent items: Two trajectories. Count structural overlap first. For outcome interpretation, require at least one discordant record pair at each target cap in each trajectory. Keep repeated caps and reused rows within their trajectory and delete entire rounds jointly.
- Known-answer / sanity test: A larger parent above cap and a same-byte pair exactly at cap, both one legal edit from their respective parents, must match. Moving one child one byte above cap or changing a second coordinate must discard it. Swapping current scores must preserve the chosen pair and reverse the signed difference for a discordant record.

## Metrics

- Primary: On each trajectory, sum paired differences of the indicator that a child strictly beats the common entering tight-cap score. Compute the minimum and maximum over the undeleted trace and every single-round deletion. Write the decision metrics as 0 or 1 only if both traces pass integrity and matched-opportunity checks.
- Secondary: Per-cap discordant counts, overlap counts, excluded dual-eligible counts, and paired fractional incumbent gain. Report opportunities lost to a larger incumbent that already fits the tight cap, lack of a one-edit child, or lack of an equal-byte counterpart.

## Decision rule

| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| Robust net gain of at least one record on each informative trace | Cross-cap parent choice warrants a prospective matched generation trial. | Seek audited support for the archive comparison. | A |
| Best net gain is at most zero on both informative traces | Direct mutation is sufficient on the matched support. | Seek audited refutation of C-0140 on that support. | A |
| Sparse matches, no discordant records at a target, or mixed effects | The archive cannot decide whether to adopt the generator. | Keep hypothesized. | A |
| Integrity or sanity failure | The matched comparison is invalid. | Withhold decision indicators. | D if recoverable |

## Budget

- Max GPU-hours: 0.
- Max wall-clock: One CPU hour, excluding queue wait.

## Pseudocode

```text
validate histories and compute integer bytes and canonical setting vectors
for archive, round and target cap:
    choose entering parents from prior scores
    identify exclusive legal one-edit children from current allocation vectors
    count and lock one exact-byte pair without using current scores
    reveal scores, record paired incumbent replacements and advance history
apply opportunity checks and whole-round deletion within each archive
emit per-trajectory summaries and the guarded decision indicators
```
~~~

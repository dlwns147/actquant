I revised the proposal for C-0114 (multi-budget compression-search efficiency) to test whether allocation coverage recovers more calibration improvement from the same proposals at half the evaluation count. The replay now compares coverage with a predictor trained on earlier evaluations and requires an advantage late in the search and at both target memory caps. I verified that the listed archive inputs exist and that the history contains 200 batches of 50 proposals following 520 seed evaluations. The coverage effect remains untested. [OBS:review.md] [OBS:save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_history.json] [INFER]

```response
- id: I1
  issue: "Early gains can dominate the pooled recovery metric."
  decision: alternative
  reason: "Require the same advantage on rounds 100–200 and on each target cap within that window. Report first attainment of the final archive minimum separately because the two target arrivals cannot support a stable aggregate threshold."
  changed: "Added late pooled and two late target-cap win rows, plus a final-minimum first-attainment report."
- id: I2
  issue: "Allocation distance may be uninformative and the registered rivals omit score-aware selection."
  decision: alternative
  reason: "The archived prefix already measures the value of logged order and should run regardless of its correlation with score. A historical nearest-neighbor rival tests exploitation at the same evaluation count. A surrogate win defeats the proposed policy on this trace while leaving open whether redundant evaluations exist."
  changed: "Added a prior-round nearest-neighbor top-25 rival, within-batch distance spread, archived-position rank correlation, and explicit score masking."
- id: I3
  issue: "Nested caps reuse configurations, and one adaptive trace cannot establish across-search uncertainty."
  decision: alternative
  reason: "Require both target-cap results and at least five productive rounds for each. An independent-round bootstrap would assume independence despite the shared adaptive history. Deleting one whole round at a time measures sensitivity to an influential batch while keeping each batch's cap results together."
  changed: "Added late target-cap co-primary rows, a minimum-information gate, and leave-one-round-out win and kill bounds."
- id: I4
  issue: "The Lipschitz bound could be mistaken for empirical support."
  decision: accept
  reason: "The bound is conditional motivation and supplies no evidence of useful geometry on this trace. Measure empirical nearest-neighbor score gaps alongside coverage radii."
  changed: "Qualified the geometric bound and added distance-versus-score-gap diagnostics."
- id: I5
  issue: "The practical implication repeats a familiar batch-selection result."
  decision: accept
  reason: "The practical question is whether the hard-cap implementation improves evaluation efficiency even against score-aware ordering."
  changed: "Rewrote the if_true field of C-0120, the feasible-allocation-coverage hypothesis, to condition a live comparison on beating the historical-score surrogate."
```

## Analysis

### Convergent

Both the draft and the review support a replay that gives every policy the same 50 proposals and a budget of 25 complete evaluations per historical batch. The score \(J\) is the token-averaged Jensen–Shannon divergence from the 16-bit floating-point reference on 16 calibration documents. The archived selection rule, `s0le`, already finds the lowest measured feasible \(J\) at all ten caps. The replay tests how much of the available improvement a policy recovers per evaluation. [OBS:draft.md] [OBS:review.md] [OBS:context/INDEX.md]

The downstream hurdle remains open. On the historical enlarged verdict, knapsack leads `s0le` by 0.87 macro-score points at 5.155 gibibytes (GiB) and 1.06 points at 5.762 GiB. The respective paired 95% intervals are [0.11, 1.60] and [0.38, 1.75] points. A successful replay would justify testing feedback from a smaller batch in a live search. Benchmark adoption would require locked picks evaluated on fresh items against unchanged knapsack and hard-cap grid comparators. [OBS:CHARTER.md] [INFER]

### Divergent

- **Draft.** C-0120 (feasible allocation coverage improves batch yield), revised from draft identifier C-0118, tests whether nearby intact allocations are sufficiently redundant that representatives fitting the same cap can preserve improvements. If \(J\) is \(L\)-Lipschitz under the allocation distance, then at any cap the gap between the best evaluated score and the full-batch minimum is at most \(L\) times the largest feasible nearest-representative distance, with the incumbent available to both. This conditional bound supplies motivation. Its usefulness depends on empirical score differences at short distances. [OBS:draft.md] [INFER]
- **Review.** *Batch Bayesian Optimization via Local Penalization* uses a Lipschitz assumption to penalize nearby batch selections. *Batched Gaussian Process Bandit Optimization via Determinantal Point Processes* models batch diversity and gives regret bounds for its procedure. The specific replay question here is whether hard-cap representatives of intact compression allocations outperform equal-cost ordering policies. [FACT:arXiv:1505.08052] [FACT:arXiv:1611.04088] [Local penalization](https://arxiv.org/abs/1505.08052) · [Determinantal batch selection](https://arxiv.org/abs/1611.04088)
- **Draft.** *Active Learning for Convolutional Neural Networks: A Core-Set Approach* provides a geometric selection precedent. *EvoPress: Accurate Dynamic Model Compression via Evolutionary Search* provides a whole-configuration compression precedent and reports interactions among compression choices. The near-neighbor score relationship for this archive remains an empirical question. [FACT:arXiv:1708.00489] [FACT:arXiv:2410.14649] [Core-set selection](https://arxiv.org/abs/1708.00489) · [EvoPress](https://arxiv.org/abs/2410.14649)

### Conflicts

The draft would advance coverage on a pooled ten-point gain. The review shows how that could happen through early batches alone. The replay can resolve this at the same evaluation cost by scoring rounds 100–200 and each target cap within that window. [OBS:draft.md] [OBS:review.md] [INFER]

The draft's geometry may help if similar allocations produce similar scores. The review points out that distance concentration or effective archived ordering could erase the advantage. Distance spread, score-gap diagnostics and the comparison with a historical nearest-neighbor ranker use the same CPU replay. [OBS:draft.md] [OBS:review.md] [INFER]

### Dropped

The preregistration drops the independent-round bootstrap because batches share an adaptive search history. It also drops the characterization of cap-aware coverage as a new general batch-selection mechanism given the verified Bayesian optimization precedents. The proposed replay keeps allocations intact and changes which rows receive complete evaluations. It does not reopen G-0093 (four-axis proposal generation) or G-0124 (crossed weight and cache configurations). [OBS:knowledge/graveyard.jsonl] [OBS:review.md] [INFER]

### Ranked shortlist

| Rank | Explanation | Discriminating outcome |
|---|---|---|
| 1 | Feasible allocation coverage recovers improvements lost to redundant evaluations. The prior is moderate to low because the score geometry is unvalidated. [SPEC] | At half-batch cost, coverage clears the registered threshold against every rival overall, late and at both late target caps. |
| 2 | Memory feasibility or score-aware ordering explains what the simpler comparison attributed to coverage. Nested caps and the historical score data make these plausible rivals. [INFER] | Memory-only coverage, the archived prefix or the historical ranker matches or beats allocation coverage. |
| 3 | The proposal generator seldom supplies a new record. The charter reports 162 of 200 batches with zero available improvement at every cap in one search. [OBS:CHARTER.md] | Even full-batch evaluation yields zero on those rounds. A strong half-batch win on productive rounds would still identify ordering as a second source of waste. |

### Open questions

The cheapest decisive measurement is the fraction of the full-batch feasible improvement recovered at equal evaluation count. The replay can assess that fraction conditional on the logged proposals and incumbents. How a live generator would respond to fewer observations requires a separate run. [INFER]

## Knowledge updates

```claims-jsonl
{"op":"add","id":"C-0120","kind":"hypothesis","title":"Feasible allocation coverage improves batch yield","statement":"In one logged Qwen3-8B joint weight, key/value cache and pruning search, evaluating 25 proposals chosen by cap-feasible allocation coverage recovers more of the full 50-proposal batch's available calibration-score gain than the best equal-count ordering policy, including a historical nearest-neighbor score ranker.","status":"hypothesized","evidence":[],"parents":["C-0114"],"predictions":["On the validated archive, the lower leave-one-round-out advantage over the strongest equal-count rival is at least 10 percentage points of available gain overall, over rounds 100–200 pooled, and over rounds 100–200 at each of 5.155 and 5.762 GiB."],"falsified_by":"On a valid and informative replay, the upper leave-one-round-out bound on the pooled recovery advantage of cap-feasible allocation coverage over the strongest equal-count rival is at most zero percentage points.","if_true":"Teams running batched joint compression searches under hard memory caps would have grounds to test feasibility-aware coverage prospectively when it recovers substantially more late-stage calibration gain than a selector trained on prior full scores.","source":"A"}
```

```refs-jsonl
{"id":"arXiv:1505.08052","title":"Batch Bayesian Optimization via Local Penalization"}
{"id":"arXiv:1611.04088","title":"Batched Gaussian Process Bandit Optimization via Determinantal Point Processes"}
{"id":"arXiv:1708.00489","title":"Active Learning for Convolutional Neural Networks: A Core-Set Approach"}
{"id":"arXiv:2410.14649","title":"EvoPress: Accurate Dynamic Model Compression via Evolutionary Search"}
```

```searches-jsonl
{"query":"https://arxiv.org/abs/1611.04088","where":"arXiv","purpose":"Verify the batch diversity precedent cited by the reviewer.","found":[{"id":"arXiv:1611.04088","title":"Batched Gaussian Process Bandit Optimization via Determinantal Point Processes","relevance":"high","note":"Models diversity in Bayesian optimization batches and derives regret bounds for its sampling policy."}],"conclusion":"Batch diversity has direct prior art. The paper does not validate the proposed cap-feasible allocation distance."}
{"query":"https://arxiv.org/abs/1505.08052","where":"arXiv","purpose":"Verify the closest Lipschitz-based precedent.","found":[{"id":"arXiv:1505.08052","title":"Batch Bayesian Optimization via Local Penalization","relevance":"high","note":"Uses a Lipschitz-based estimate to penalize acquisition near selected points."}],"conclusion":"The geometric redundancy argument has a direct batch optimization precedent."}
{"query":"https://arxiv.org/abs/1708.00489","where":"arXiv","purpose":"Verify the draft's geometric selection precedent.","found":[{"id":"arXiv:1708.00489","title":"Active Learning for Convolutional Neural Networks: A Core-Set Approach","relevance":"partial","note":"Uses geometric coverage for active learning batch selection."}],"conclusion":"Core-set coverage provides a geometric precedent in a different objective and setting."}
{"query":"https://arxiv.org/abs/2410.14649","where":"arXiv","purpose":"Verify the draft's whole-configuration compression precedent and title.","found":[{"id":"arXiv:2410.14649","title":"EvoPress: Accurate Dynamic Model Compression via Evolutionary Search","relevance":"partial","note":"Reports interactions in allocation decisions and searches jointly over compression configurations."}],"conclusion":"EvoPress supports considering intact configurations and leaves the replay's score-geometry question open."}
```

~~~prereg
# Preregistration — Recovering feasible batch improvements at half cost

**In plain words.** Give each policy the same 50 logged proposals per round and charge it for 25 complete evaluations. Advance allocation coverage only if it recovers more of the available improvement than the strongest rival overall and where the target-budget records arrived late.

- Type: discriminative
- Target claims: C-0120 (feasible allocation coverage improves batch yield), under C-0114 (multi-budget compression-search efficiency).
- Code change: small
- Depends on: none
- Size: A census of one search trajectory, comprising 520 seed evaluations, 200 sequential batches of 50 proposals and ten nested memory caps. The sole independent search unit is the trajectory. Conditional replay has zero Monte Carlo noise because the random rival is integrated exactly. Between-search noise is unknown. Within-trace sensitivity is measured by deleting one whole round at a time. The minimum actionable advantage is 10 percentage points of available gain.
- Inputs: Under `/login2-data/leesangjun/SJ/actquant/search/`, use `save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats`, `save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_history.json`, `save/awq_table/2611231600_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_s0le/archs.csv`, `config/qwen3.json`, `tests/analysis/pick_convergence.py` and `utils/func.py`. The job wrapper is `/login2-data/leesangjun/sbatch/actquant/cpu_job.sh`. Paths were checked. The final-minima CSV is for cap values and verification.
- Start from: Reuse the memory accounting and round-boundary logic of `tests/analysis/pick_convergence.py` in `tests/rloop/feasible_cover_replay.py`. The executor creates the runner before the smoke test.
- One-item command: `bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "cd /login2-data/leesangjun/SJ/actquant/search && python3 -u tests/rloop/feasible_cover_replay.py --round 1"`
- Expected fields: Round, exact cap, entering score, full-batch best score, policy, selected row identifiers, evaluation count, feasible best score, normalized recovered gain, distance diagnostics and sanity status. For uniform selection, report the expected gain and omit selected identifiers.
- Question: Does feasible allocation coverage recover materially more of the attainable calibration improvement than every equal-count rival?

## Machine-readable predictions

All metrics below are percentage-point advantages over the highest-recovery rival on the corresponding slice or deletion. Emit one scalar per metric in the `allocation_cover` group. `lower` is the minimum over the full slice and all whole-round deletions. `upper` is the maximum over those values. Apply inclusive thresholds on unrounded values.

```predictions
- claim: C-0120
  role: win
  metric: overall_advantage_lower_pp
  group: allocation_cover
  direction: above
  threshold: 10
  why: "A ten-point minimum advantage establishes a material pooled improvement on the archive."
- claim: C-0120
  role: win
  metric: late_advantage_lower_pp
  group: allocation_cover
  direction: above
  threshold: 10
  why: "A ten-point minimum advantage in rounds 100–200 rules out a win confined to early rounds."
- claim: C-0120
  role: win
  metric: late_5155_advantage_lower_pp
  group: allocation_cover
  direction: above
  threshold: 10
  why: "A ten-point minimum advantage at the 5.155 GiB cap makes the late result relevant at the first target."
- claim: C-0120
  role: win
  metric: late_5762_advantage_lower_pp
  group: allocation_cover
  direction: above
  threshold: 10
  why: "A ten-point minimum advantage at the 5.762 GiB cap makes the late result relevant at the second target."
- claim: C-0120
  role: kill
  metric: overall_advantage_upper_pp
  group: allocation_cover
  direction: below
  threshold: 0
  why: "A zero or negative advantage even after removing the most unfavorable round defeats the registered pooled claim."
```

## Hypotheses under test and predictions

| Explanation | Expected result |
|---|---|
| C-0120 (feasible allocation coverage improves batch yield) | The four registered advantages clear 10 percentage points. |
| Memory feasibility or exploitation explains the advantage | At least one equal-count rival closes the gap. |
| Proposal scarcity dominates | Most full batches offer no new record. Sparse late target-cap records can leave the replay unable to decide. |

## Design

- **Manipulated variable.** Which 25 of the 50 rows receive complete evaluations. For coverage, use normalized Hamming distance over per-linear weight bits, per-layer key and value cache `(bits, group size)` settings and per-layer pruning settings for each stream. Seed each cap with its historical best feasible allocation. Repeatedly select the proposal with the largest distance to its nearest feasible representative for any cap it satisfies. Add it as a representative at every cap it satisfies. Break ties by the hash of canonical allocation JSON and then by row identifier for duplicate allocations. Fill any slots left after feasible proposals are exhausted by hash order. Each selected row costs one evaluation.
- **Strongest simple baseline.** Compare separately with the archived first 25 rows, the same coverage rule using absolute GiB distance, and the exact expected gain from a uniform subset. Include a score-aware nearest-neighbor policy. For each current proposal fitting at least one cap, use the mean \(J\) of all previously evaluated allocations tied for its nearest Hamming distance. Rank by increasing predicted \(J\), with the same allocation hash tie-break, and take 25. Fill unused slots from infeasible rows by hash order. Use the highest recovery among these rivals for each metric slice. An exact uniform expectation uses rank \(k\) with probability \(\binom{50-k}{24}/\binom{50}{25}\) after replacing infeasible or worse-than-incumbent scores with the incumbent.
- **Controlled variables and data.** Use one Qwen3-8B trace at 16,384 tokens. Hold memory accounting, proposals, entering incumbents and complete scores fixed. Give the policies only permitted inputs before selection. Advance the common historical state with all 50 archived scores after each round. Give the historical predictor the 520 seed rows and only completed earlier batches.
- **Sanity tests.** Reproduce the historical final minimum at all exact caps and verify append boundaries, positive feasible entering scores and 50 rows per round. A planted pool with one feasible improvement among 50 must give 50% expected recovery under uniform selection. A closer over-cap allocation must never represent a tighter-cap proposal. Permuting hidden current scores must leave every selection unchanged. Permuting current rows must preserve the selected allocation multiset for the geometric and score-based policies.

## Metrics

- **Primary.** With entering score \(I\) and best selected feasible score \(J_s\), use gain \((I-\min(I,J_s))/I\), with zero gain for an empty feasible selection. Recovery is 100 times summed selected gain divided by summed full-batch gain within each registered slice. A proposal may serve multiple caps, so pooled recovery measures gain across deployment budgets. All deletion calculations remove the whole round together and retain the archived state entering other rounds.
- **Secondary.** Report every cap and rival, raw score changes, productive-round counts, full and selected coverage radii, within-batch pairwise distance spread, nearest-neighbor distance versus absolute \(J\) gap, and within-batch Spearman correlation of archived position with \(J\). At each target cap, report when the final minimum was first reached and how much of that round's available gain each policy recovered. These are descriptive where correlations or recovery denominators are undefined.

## Decision rule

| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| All four lower advantages are at least 10 points | Coverage merits a live equal-evaluation search trial. | Seek audited support for the finite-trace claim. | A, then P for the live test. |
| Overall upper advantage is at most zero on valid, informative data | A simple rival explains as much recoverable gain on the registered pooled metric. | Seek audited refutation of the archive claim. | A. |
| Other valid result, fewer than five productive late rounds at either target cap, or undefined scoring denominator | The archive is inconclusive for promotion. | Keep hypothesized. Suppress machine scoring when the information gate fails. | A. |
| Integrity or sanity check fails | Replay is invalid. | Keep hypothesized and suppress machine scoring. | D after diagnosis. |

## Budget

- Max GPU-hours: 0.
- Max wall-clock: 2 hours for one CPU job, following the one-round smoke test.

## Pseudocode

```text
validate archive boundaries, memory accounting, final minima and planted checks
initialize the shared history with the seed rows
for each batch in chronological order:
    reconstruct entering incumbents and freeze prior scores
    lock coverage, memory-only, archived-prefix and historical-ranker selections
    reveal current scores and calculate gains including exact uniform expectation
    append all current rows to the shared history
report pooled, late and target-cap recoveries and first attainment of final minima
if valid and informative, calculate whole-round deletion bounds and emit verdict metrics
```
~~~

~~~brief
**What changed.** The replay now requires an advantage late in the search and at both target memory caps, even against a policy that predicts scores from earlier evaluations.

**Question.** C-0114 (multi-budget compression-search efficiency) asks whether the search can recover more of the available calibration improvement with fewer evaluations. In one Qwen3-8B run, 162 of 200 full batches improved no budget.

**Result.** C-0120 (feasible allocation coverage improves batch yield) tests whether evaluating 25 of 50 proposals chosen to represent distinct feasible allocations recovers at least 10 percentage points more available improvement than the best equal-cost rival. The threshold applies overall, late and late at both 5.155 and 5.762 gibibytes.

**Why we think so.** Verified papers establish diversity-based batch selection in other settings. We do not know yet whether nearby allocations have similar scores in this search. That mechanism is reasoning only. The cheapest check is the archived replay.

**What would prove it wrong.** The best rival matches or beats coverage on the pooled result even after removing the round most unfavorable to coverage.

**Disagreements.** The original proposal treated a pooled gain as enough to advance. The review showed how early gains could conceal a late tie. The revised test requires both.

**Next.** Replay one trajectory in up to two hours of central processing unit time, with zero graphics processing unit hours. A pass would justify a live search trial. Benchmark adoption requires fresh evaluation against knapsack and grid.
~~~

~~~research-md
# Finding useful compression allocations with fewer evaluations

## Problem

C-0114 (multi-budget compression-search efficiency) asks whether an expensive search over weight precision, key and value cache precision and pruning can find useful allocations with fewer evaluations. In one Qwen3-8B run, the historical project record reports that 162 of 200 batches improved no memory budget and that final picks at the target budgets arrived in rounds 149–174. Two possibilities are that the generator rarely supplies an improvement and that the evaluation order can recover the improvements that are available with less work.

## What is established

Verified research on batch Bayesian optimization uses local penalization or diversity sampling to reduce redundant evaluations. Verified research on evolutionary compression search reports that compression choices can interact. No audited experiment in this thread has established that nearby allocations have similar calibration scores or that coverage improves evaluation efficiency.

## Current hypotheses

C-0120 (feasible allocation coverage improves batch yield) is hypothesized. The proposal evaluates 25 of 50 candidates per archived batch and chooses representatives that fit the memory caps they serve. Its rivals are archived order, random selection, memory-only coverage and a score predictor trained on earlier rounds. To justify a live trial, coverage must recover at least 10 percentage points more available calibration improvement than the best rival overall, over rounds 100–200, and in those late rounds at each target cap of 5.155 and 5.762 gibibytes. The result must withstand removing any one round.

## Tried and dropped

G-0093 (four-axis surrogate proposal generation) already produced the archived search and its calibration minima. G-0124 (crossed weight and cache configurations) recovered winners on a small archived grid without a benchmark verdict. The proposed replay evaluates intact proposals already present in the trace.

## Open questions and next step

We do not know yet whether allocation distance can compete with score-aware ordering. The cheapest check reuses one archive and takes up to two hours on a central processing unit. One trajectory measures the ordering effect on its logged batches. A live search would test the effect of changing what feedback the generator receives. Fresh benchmark items would then judge locked picks at equal memory against knapsack and grid.
~~~

The registered replay is the cheapest available test of whether the ordering effect persists late and at the two target caps. Analyze its results after the experiment is queued and run. [INFER]

```vote
next: A
focus: [C-0120]
reason: "Analyze C-0120, the feasible allocation coverage hypothesis, after replaying the logged compression search against equal-cost rivals at both target memory caps."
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
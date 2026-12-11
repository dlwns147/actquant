The draft asked whether the same memory-feasible pool contains allocations that excel on different tasks, even when its best common allocation falls short. The revised test chooses the task-specific and common allocations on one half of the questions and compares them on the other half. It can establish whether the observed advantage transfers to held-out questions for those choices. The first-panel outputs are still pending, so the size of that advantage is unknown. [OBS:draft.md] [OBS:review.md] [INFER]

```response
- id: I1
  issue: "A single uncertainty envelope across 280 score cells makes both decision thresholds difficult to reach and leaves the observed maxima optimistic."
  decision: alternative
  reason: "Use one locked stratified split and estimate the paired held-out contrast conditional on the selected allocations. Repeated splits reuse the same clusters, and independently permuting draw labels by task destroys the cross-task alignment that defines the common-allocation rival."
  changed: "C-0096 now concerns the transfer of the locked selection procedure. The preregistration replaces the 280-cell envelope with a paired held-out interval and uses its endpoints for the win and kill flags."
- id: I2
  issue: "The two-cap conjunction confounds a task-specific advantage with absolute competitiveness against knapsack."
  decision: alternative
  reason: "Use 5.762 GiB for the primary gap decision because archived paired variance is lower there. Report both held-out knapsack contrasts at each cap as separate quantities. A negative task-specific estimate cannot bound the best attainable score in the pool."
  changed: "C-0096 and the predictions block now use a single primary cap and a two-percentage-point gap threshold. The decision table separates the gap, common-choice competitiveness, and task-specific competitiveness."
- id: I3
  issue: "The draft leaves stable calibration misordering untested and defers all calibration work behind a positive common-allocation result."
  decision: alternative
  reason: "A pool-wide rank correlation can miss a bad top choice, and one calibration panel cannot distinguish stable misordering from sampling noise. If reusable calibration scores exist, compare the locked calibration pick with the locked common choice on held-out questions, then use disjoint full calibration panels to check repeatability."
  changed: "The Open questions and Ranked shortlist sections specify a decision-level calibration check with a repeatability requirement. The preregistration uses only the existing downstream panel."
- id: I4
  issue: "The command invokes a new runner, uses a different path root, and relies on first-panel outputs that are still pending."
  decision: accept
  reason: "The new runner needs a self-generated known-answer fixture and a real row-alignment smoke test using files already present. Production must wait for audited upstream outputs."
  changed: "Set Code change to new, standardized on the wrapper-mounted host path, listed the verified smoke inputs, and added the E-0022 dependency and production completeness gate."
- id: I5
  issue: "A reserve count for one task is being treated as a general trial shortfall."
  decision: accept
  reason: "The equal-count calculation was conditional on a particular prospective design and does not size this reused-panel diagnostic."
  changed: "Removed the 174-cluster shortfall from Open questions and the ranked shortlist. The research overview retains the conditional sizing result and the unresolved fresh-item inventory."
```

## Analysis

### C-0094 — What limits fixed-cost joint compression search

At a hard memory cap, an allocation trades off weight precision, precision and grouping in the key-value cache, and channel pruning. Lookup and classification can depend on different output decisions. One allocation may therefore preserve exact copying while another preserves the correct label. The archived comparison at 4.548 gibibytes (GiB) shows such task differences between intact allocations, but it uses a different cap and pool. It motivates the hypothesis without predicting its magnitude. [OBS:CHARTER.md] [INFER]

E-0022 (the running trial of band-uniform memory-feasible allocations) freezes 20 knapsack-independent draws per cap at 5.155 and 5.762 GiB and plans to score all of them on its first panel. Its second panel scores nominees. Use the complete first panel for the comparison, with one greedy run per allocation on 100 matched question clusters per task across six tasks. The first panel is a labelled diagnosis. Choices from it have no role in deployment or in benchmark-free calibration. [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0022/prereg.md] [INFER]

For each cap, select the best common allocation on 50 clusters per task using the equally weighted six-task mean. On those same clusters, select the best allocation separately for each task. Freeze both sets of choices and score them on the remaining 50 clusters per task. Write \(F\) for the held-out advantage of the common choice over intact knapsack and \(T\) for the corresponding advantage of the task-specific choices. Their paired difference \(G=T-F\) measures how much the task-specific choices gain on unseen questions. \(F\) and \(T\) are conditional on the choices made from 50 clusters per task. They estimate the performance of those choices, and \(G\) can be negative when the apparent specialists fail to transfer. [INFER]

| Explanation | Distinguishing result | Evidence and cheapest check |
|---|---|---|
| Task tradeoffs transfer to new questions | The held-out advantage \(G\) reaches two percentage points at 5.762 GiB. | Task-level reversals in the archive motivate the prediction. Compare the locked choices on the same held-out clusters. [OBS:CHARTER.md] [SPEC] |
| Noisy questions create apparent specialists | The selection-half advantage shrinks on held-out questions, with an upper bound for \(G\) below two points. | Archived paired variability makes selection noise plausible. The held-out contrast bounds the advantage of the actual choices. A small gap can also arise from genuinely similar task rankings. [OBS:experiment/results/per_task_sd.csv] [INFER] |
| The proposal distribution seldom reaches competitive common allocations | The common choice falls short of knapsack, and the upstream prevalence study finds few competitive draws. | A positive held-out lower bound for \(F\) gives a sampled counterexample. A negative estimate for \(F\) alone cannot establish that all 20 draws are weak. [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0022/prereg.md] [INFER] |
| Calibration choices vary or favor the wrong allocation reproducibly | Disjoint calibration panels either change the selected allocation materially or repeatedly choose an allocation that loses to a held-out common-choice rival. | C-0032 (calibration draw changes paired advantage) owns the repeatability question. The downstream split alone leaves both calibration explanations open. [OBS:knowledge/INDEX.md] [INFER] |

C-0096 (task-specific allocation gains transfer) is a narrowly scoped hypothesis about the fixed pool. A transferable gap with positive \(T\) and no demonstrated positive \(F\) gives compression-search designers a reason to spend their next fixed-budget experiment on candidate generation that can combine task gains. A positive held-out \(F\) instead establishes sampled headroom against knapsack and makes benchmark-free selection worth testing. Neither result supplies a deployable method or a charter win against both comparators. [INFER]

*ASlib: A Benchmark Library for Algorithm Selection* gives the closest precedent for choosing separately versus choosing once. The distinction is a known algorithm-selection diagnostic. Here the unit of specialization is a task, the choices are intact compression allocations, and the score comes from disjoint question clusters. [FACT:arXiv:1506.02465] [INFER] [ASlib](https://arxiv.org/abs/1506.02465)

*EvoPress: Accurate Dynamic Model Compression via Evolutionary Search* studies interacting compression choices. *NAS-Bench-101: Towards Reproducible Neural Architecture Search* illustrates how precomputed evaluations of a defined pool can support controlled comparisons. The proposed diagnostic measures a task-specific performance gap within the current pool; it makes no novelty claim for the comparison statistic. [FACT:arXiv:2410.14649] [FACT:arXiv:1902.09635] [INFER] [EvoPress](https://arxiv.org/abs/2410.14649), [NAS-Bench-101](https://arxiv.org/abs/1902.09635)

### C-0089 — Inventory upgrade-compatible allocation pairs

No new result. The supporting inventory still needs verified byte counts, configuration hashes and a componentwise upgrade criterion across 5.155 and 5.762 GiB. The present comparison operates within each cap. [OBS:knowledge/claims.jsonl] [INFER]

### C-0090 — Classify stored answer failures

No new result. Reuse stored outputs to count correct-prefix failures, failures before a correct prefix, wrong valid labels and other outputs by task and cap, with eligible denominators. The independent archive-wide inventory is unnecessary for the primary score contrast. [OBS:knowledge/claims.jsonl] [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0022/prereg.md] [INFER]

## Open questions

Will the fixed split resolve a two-point effect? E-0024 (audited sample-size planning) implies approximate standard errors of 1.08 points at 5.762 GiB and 1.50 points at 5.155 GiB on 50 clusters per task **if** the new contrasts have the archived grid-versus-knapsack variance. The selected allocations may have different paired variances. The cheaper cap in statistical terms is the primary analysis, and effects near two points can still produce HOLD. [OBS:experiment/results/sizing.json] [INFER]

Could the legacy calibration score \(J\), the mean token-level Jensen–Shannon divergence from the half-precision reference on 16 `gov_report` documents, miss a useful common allocation? The cheapest decision-level check uses existing \(J\) scores if they can be joined to the frozen draws. Compare the minimum-\(J\) draw with the common choice selected on the first half, using the held-out half to judge the difference. A reproducible loss also requires fresh, disjoint full calibration panels. A global rank test alone could miss a wrong top choice, so no new graphics processing unit (GPU) pass is queued for that test. [OBS:CHARTER.md] [OBS:review.md] [INFER]

## Dropped

The common 280-cell uncertainty envelope and the joint gate requiring all conditions to pass at both caps are replaced by the held-out test. The within-task permutation null is dropped because relabelling independently by task alters the common-choice rival. The nearest archived attempts are G-0091 (archive witnesses and extrapolation of attainable headroom) and G-0062 (task-average and worst-group objectives). This experiment uses the frozen uniform draws and makes a paired score comparison without extrapolating to the search space or fitting a new objective. [OBS:review.md] [OBS:knowledge/graveyard.jsonl] [INFER]

## Ranked shortlist

1. **Measure held-out task specialization on the complete first panel.** It uses the strongest common choice selected from the same pool at the same scoring cost and requires zero additional GPU-hours. [INFER]
2. **Check the decision made by the existing calibration objective if reusable scores are available.** Measure the downstream difference between locked choices and require separate calibration panels before attributing a loss to stable misordering. [INFER]

## Knowledge updates

```claims-jsonl
{"op":"add","id":"C-0096","kind":"hypothesis","title":"Task-specific allocation gains transfer","statement":"At 5.762 GiB on Qwen3-8B at 16,384 tokens, selecting one of 20 frozen band-uniform allocations separately for each of six tasks on 50 question clusters per task yields at least two equally weighted six-task percentage points of expected held-out advantage over selecting the best common allocation on the same question clusters.","status":"hypothesized","evidence":[],"parents":["C-0094"],"predictions":["On the disjoint 50-cluster holdout per task at 5.762 GiB, the paired six-task advantage of the locked task-specific choices over the locked common choice has a 95% lower confidence bound of at least two percentage points if the effect is sufficiently above the practical threshold."],"falsified_by":"A valid 95% upper confidence bound below two percentage points for the held-out six-task advantage of the locked task-specific choices over the locked common choice at 5.762 GiB refutes the practical transfer claim for those choices.","if_true":"Designers of fixed-memory compression searches would test candidate generators that produce common allocations combining transferable task gains before paying for more precise ranking of the same pool when the diagnostic task-specific choices are competitive and the common choice has no demonstrated lead.","source":"both"}
```

```refs-jsonl
{"id":"arXiv:1506.02465","title":"ASlib: A Benchmark Library for Algorithm Selection"}
{"id":"arXiv:2410.14649","title":"EvoPress: Accurate Dynamic Model Compression via Evolutionary Search"}
{"id":"arXiv:1902.09635","title":"NAS-Bench-101: Towards Reproducible Neural Architecture Search"}
```

```searches-jsonl
{"query":"https://arxiv.org/abs/1506.02465","where":"arXiv","purpose":"Verify the algorithm-selection precedent identified in review.","found":[{"id":"arXiv:1506.02465","title":"ASlib: A Benchmark Library for Algorithm Selection","relevance":"high","note":"The abstract frames selection among alternatives with varying performance across instances."}],"conclusion":"Choosing separately versus choosing once is established algorithm-selection framing."}
{"query":"https://arxiv.org/abs/2410.14649","where":"arXiv","purpose":"Verify the draft's compression-search precedent.","found":[{"id":"arXiv:2410.14649","title":"EvoPress: Accurate Dynamic Model Compression via Evolutionary Search","relevance":"partial","note":"The abstract describes evolutionary search over interacting compression choices."}],"conclusion":"The precedent motivates joint search but does not report this held-out task-specialization contrast."}
{"query":"https://arxiv.org/abs/1902.09635","where":"arXiv","purpose":"Verify the draft's fixed-pool search evaluation precedent.","found":[{"id":"arXiv:1902.09635","title":"NAS-Bench-101: Towards Reproducible Neural Architecture Search","relevance":"partial","note":"The abstract describes repeated precomputed evaluations in a defined architecture space."}],"conclusion":"The paper provides fixed-pool evaluation context in a different application."}
```

```matrix-csv
arXiv:1506.02465,"ASlib: A Benchmark Library for Algorithm Selection","Algorithm selection","Relative solver performance varies across instances","Instance-dependent choice can exploit performance variation","Benchmark library and examples","Choice must generalize to unseen instances","Closest framing for task-specific versus common choices"
arXiv:2410.14649,"EvoPress: Accurate Dynamic Model Compression via Evolutionary Search","Language model compression","Compression choices can interact under a global budget","Evolutionary search over joint compression profiles","Model compression experiments","Held-out task-specialization transfer remains unmeasured in the cited abstract","Joint search precedent"
arXiv:1902.09635,"NAS-Bench-101: Towards Reproducible Neural Architecture Search","Convolutional architecture search","Repeated evaluations in a defined space","Precomputed measurements support controlled search comparisons","Architecture benchmark","Different model class and search space","Fixed-pool evaluation precedent"
```

~~~prereg
# Preregistration — Do task-specific allocation gains transfer?

Select a common allocation and a separate allocation per task on half the questions. Compare the locked choices on the other half to see whether task-specific gains persist. Use the scheduled uniform trial's stored outputs, with intact knapsack as a reference for absolute competitiveness.

- Type: discriminative
- Target claims: C-0096 (task-specific allocation gains transfer), under C-0094 (what limits fixed-cost joint compression search).
- Code change: new
- Depends on: E-0022 (band-uniform allocation trial). Require the audited complete first panel regardless of the upstream prevalence verdict.
- Size: One frozen pool of 20 draws per cap, one greedy run per allocation, six tasks and 100 paired clusters per task. Use 50 clusters per task to select and 50 to judge. The archived grid-versus-knapsack paired standard deviations range from 0 to 30.13 percentage points per cluster. At 50 clusters per task, the archived variance implies approximately 1.08 points of standard error for a six-task contrast at 5.762 GiB and 1.50 points at 5.155 GiB. The primary threshold is two points. With a 1.08-point standard error the approximate 95% half-width is 2.1 points, so a held-out gap above roughly 4.1 points or below roughly −0.1 points could decide. Use observed contrast variance for the actual decision. [OBS:experiment/results/per_task_sd.csv] [OBS:experiment/results/sizing.json] [INFER]
- Inputs: Under `/login2-data/leesangjun/SJ/actquant/rloop/experiments`, verified `E-0022/results/draws/draws_band_5.155.json`, `E-0022/results/draws/draws_band_5.762.json`, `E-0023/code/analyze.py` as a scoring reference, and `E-0023/results/runs/grid344/grid344.jsonl` and `E-0023/results/runs/knap7/knap7.jsonl` as smoke inputs. The dependency must supply its passing audit, `E-0022/results/panel/panel_items.jsonl`, and the `E-0022/results/p1` score files for all 40 manifest draws and `knap7` and `knap13`. The first-panel directory and manifest were absent at registration. [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0022/results/draws]
- Start from: none. Implement a standalone CPU reader in `tests/rloop/task_tradeoff_split.py`, following the verified paired scoring convention in `E-0023/code/analyze.py`.
- One-item command: `bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "python3 -u tests/rloop/task_tradeoff_split.py --selftest --smoke-pair /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0023/results/runs/grid344/grid344.jsonl /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0023/results/runs/knap7/knap7.jsonl --task json_kv --limit 1"`
- Expected fields: `fixture_pass`, `task`, `cluster`, `input_sha256`, both configuration names, original scores, paired difference in percentage points, generated-token counts and first-step top token IDs.
- Question: At 5.762 GiB, does selecting a separate allocation per task yield a held-out six-task advantage of at least two percentage points over selecting a common allocation from the same pool?

## Machine-readable predictions

```predictions
- claim: C-0096
  role: win
  metric: win_flag
  group: heldout_5.762
  direction: above
  threshold: 0.5
  why: "The valid primary lower bound reaches two percentage points over the locked common-allocation rival."
- claim: C-0096
  role: kill
  metric: kill_flag
  group: heldout_5.762
  direction: above
  threshold: 0.5
  why: "The valid primary upper bound falls below two percentage points over the locked common-allocation rival."
```

## Hypotheses under test and predictions

| Hypothesis | Predicted outcome | Discriminator |
|---|---|---|
| C-0096 (task-specific allocation gains transfer) | The held-out gap is practically positive at 5.762 GiB. | The primary lower bound reaches two percentage points. |
| Apparent specialization arises from noisy ranking or offers little practical advantage | The held-out gap is small or reverses. | The primary upper bound falls below two percentage points. |
| The available choices lack competitive quality | Either choice can score below knapsack irrespective of the gap. | Report separate absolute contrasts with knapsack and use the upstream prevalence result for coverage. |

## Design

- Manipulated variable: Selection of one intact allocation per task or one intact allocation for all six tasks.
- Controlled variables: Use identical frozen draws, hard caps, questions, prompts, scorers, hardware class, greedy decoding and equal task weights. Use only the complete first panel.
- Strongest simple baseline: Select the best six-task common allocation from all 20 draws on the selection half, then score it on exactly the same held-out clusters as the task-specific choices. Use intact knapsack only as a measured comparator.
- Model and data: Qwen3-8B at 16,384 tokens. Use `json_kv`, `kilt_nq`, `kilt_triviaqa`, `kilt_hotpotqa`, `icl_banking77`, and `icl_clinic150` at 5.155 and 5.762 GiB.
- Seeds and units: Preserve the upstream scorer seed. Sort canonical task/cluster keys by SHA-256 of a fixed `T13-73` salt and the key, assign the first 50 per task to selection and the remaining 50 to evaluation, and use identical assignments across arms and caps. Break score ties by frozen manifest order. Verify disjoint clusters across tasks before using task-stratified variance. One frozen pool and one greedy run per allocation give no estimate of between-pool or between-run variation.
- Known-answer and sanity tests: Build an in-memory fixture with the same score structure on both halves, with two tasks and two draws scoring paired advantages `(6,−2)` and `(−2,6)` points. Recover \(F=2\), \(T=6\), and \(G=4\). Test identical draws for a zero gap and a reversal confined to the held-out half for a negative gap. Exercise win, kill and hold with independent interval fixtures. Reject missing rows, duplicate keys, inconsistent prompt or gold hashes, unexpected arm identities, mismatched scoring and over-cap draws. The real smoke pair tests alignment only.

## Metrics and statistical criterion

Primary: the equally weighted mean of the six held-out, paired task-specific-minus-common differences in percentage points at 5.762 GiB. With selections fixed, estimate variance as \(\sum_t s_t^2/(36n_t)\), where \(s_t^2\) is the paired cluster-level variance and \(n_t=50\). Use an approximate two-sided 95% Welch–Satterthwaite interval. An invalid or zero total estimated variance yields HOLD for the primary contrast, with the observed estimate still reported when valid. Record observed standard errors and group identities. [INFER]

Secondary: report the same gap at 5.155 GiB and the separate task-specific and common contrasts versus intact knapsack at both caps, with labelled pointwise intervals. Report all draws' per-task and per-cap scores, selected identities and ties, plus the selection-half gap for comparison. Retain generated token IDs, official parsed scores and first-step top-token IDs and logits for discordant outputs. Report the failure counts and denominators needed to distinguish partial copies and wrong valid labels. Invalidate an affected comparison when alignment or decoding checks fail. Mark the eight other caps unmeasured. [INFER]

## Decision rule

| Outcome | Interpretation | Claim status after audit | Next stage |
|---|---|---|---|
| Primary lower bound is at least +2 points | Task-specific choices transfer a practical advantage over the common rule at 5.762 GiB. | Support C-0096 for the locked choices. | P. If the task-specific choice also has a positive knapsack lower bound and the common choice does not, prioritize a proposal-generation method. |
| Primary upper bound is below +2 points | The locked choices fail the practical transfer prediction. | Refute C-0096 for the locked choices. | P. Prioritize a benchmark-free selector if a common choice has demonstrated headroom; otherwise use upstream prevalence to prioritize coverage. |
| Interval includes the threshold, or the required audit or alignment fails | Practical transfer remains unresolved. | Retain hypothesized status and set both flags to zero. | A for interpretation; D if a specific recoverable defect blocked the comparison. |

A positive pointwise lower bound for common-minus-knapsack provides evidence of sampled headroom at its cap. A low task-specific estimate does not rule out stronger choices in the same pool. Evidence from one cap does not establish a result at the other cap. [INFER]

## Budget

- Max GPU-hours: 0 additional.
- Max wall-clock: 2 CPU-hours after the upstream audit and complete first panel are available.

## Pseudocode

```text
verify upstream audit, manifest identities, byte caps and first-panel completeness
run synthetic fixtures and the archived one-item alignment check
join all first-panel rows by task, cluster and prompt hash
partition clusters by the fixed salted hash before reading their scores
select common and task-specific draws using only the selection half
calculate paired contrasts and intervals on the held-out half
write primary flags, per-task results and token/logit references
```
~~~

~~~brief
**What changed.** The proposed test now checks whether task-specific allocation gains persist on held-out questions.

**Question.** Does one memory-feasible allocation have to give up gains that different allocations can deliver on individual tasks?

**Result.** C-0096 (task-specific allocation gains transfer) predicts that the task-specific choices will beat the common choice by at least two percentage points on the six-task average at 5.762 gibibytes. Both choices come from the same 20 allocations and use the same first half of the questions. The second half judges them, with intact knapsack providing a separate reference.

**Why we think so.** Earlier comparisons recorded different winners on different tasks. That observation motivates the proposal. We do not know yet whether the gains transfer in this pool. The cheapest check uses the complete first panel from E-0022 (the running uniform-allocation trial).

**What would prove it wrong.** A valid upper confidence bound below two percentage points would rule out a practical advantage for the locked task-specific choices at the primary cap.

**Disagreements.** Both models favored held-out scoring. One proposed repeated splits, a permutation comparison and a separate calibration ranking test. The final design uses one fixed split and leaves calibration repeatability open.

**Next.** Run the diagnostic after the uniform trial delivers audited results. It uses zero additional graphics processing unit hours and up to two central processing unit hours.
~~~

~~~research-md
# Fixed-cost joint compression search

## Problem

C-0094 (what limits fixed-cost joint compression search) asks whether a fixed number of complete calibration evaluations misses useful allocations because candidate generation lacks coverage, calibration choices vary with the documents, or a reproducible calibration preference chooses a worse allocation. The search jointly chooses weight precision, key and value cache precision and grouping, and channel pruning. The goal is a benchmark-free procedure that beats intact grid and knapsack under the same hard memory cap.

## What is established

E-0021 (audited hard-cap grid replay) identified the winners of one 520-configuration Qwen3-8B grid at 16,384 tokens. The runner-ups use 46,661,632 fewer bytes at 5.155 gibibytes and 16,850,848 fewer bytes at 5.762 gibibytes than the respective winners. Their downstream scores remain unknown.

E-0023 (audited intact-baseline comparison) supports C-0088 (unresolved grid-versus-knapsack ordering). With 100 paired question clusters per task across six tasks and one greedy run per allocation, grid minus knapsack averaged −0.33 percentage points at 5.155 gibibytes and +0.50 points at 5.762 gibibytes. Both intervals included zero.

E-0024 (audited sample-size planning) supports C-0095 (conditional trial size from archived variance). A design with equal counts per task needs 423 and 221 independent clusters per task at the two caps, respectively, to detect a true two-percentage-point lead over both baselines with at least 80% planned joint power. At twice the archived paired variance the counts rise to 846 and 442. The calculation conditions on fixed allocations and assumes a normal approximation for the six-task average.

## Current hypotheses

C-0096 (task-specific allocation gains transfer) is proposed as hypothesized. A pool can contain allocations that preserve different output decisions. The test uses the complete first panel from E-0022 (the running uniform-allocation trial), with one greedy run per allocation and 100 question clusters per task. It selects a single common allocation and six task-specific choices on 50 clusters per task, then compares them on 50 held-out clusters per task. The prediction is a gain of at least two equally weighted six-task percentage points over the common choice at 5.762 gibibytes. Wider intervals can leave the prediction unresolved. Results at 5.155 gibibytes provide secondary evidence.

C-0032 (calibration draw changes paired advantage) remains hypothesized in another thread. The uniform trial addresses proposal coverage. Establishing stable calibration misordering would require the same losing preference to recur across disjoint full calibration panels and lose to a locked rival on held-out downstream questions.

## Tried and dropped

Earlier work closed uncertainty-band tiebreaking and a held-out calibration winner’s-curse test. The two-runner-up proposal was withdrawn because two pairs could show a reversal without identifying its cause. The cross-cap compatibility inventory and counts of stored answer failure types remain supporting tasks.

## Open questions and next step

We do not know yet whether task-specific gains transfer or whether the common choice can beat intact knapsack. The cheapest check is the zero-additional-GPU-hour analysis after the first panel passes audit. The fresh-question inventory for a future locked comparison against both baselines remains unverified.
~~~

The experiment produces a paired decision about transfer while the upstream trial retains responsibility for estimating competitive-draw prevalence. The primary cap was chosen using archived baseline variance, and the archived smoke files were verified. The new runner and the upstream production files are still pending. [OBS:experiment/results/sizing.json] [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0023/results/runs] [INFER]

```vote
next: A
focus: [C-0096, C-0094]
reason: "Use the queued held-out comparison to test C-0096 (task-specific allocation gains transfer) and inform C-0094 (what limits fixed-cost joint compression search) without scoring additional questions."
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
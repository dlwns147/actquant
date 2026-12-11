The cheapest way to learn what limits joint compression search is to ask whether the search already evaluated a materially better allocation and passed it over. I found two comparisons where the winner and runner-up are identifiable from calibration scores alone, both fit the same hard memory cap, and neither uses a knapsack-derived allocation. A fresh six-task comparison can establish a lower bound on quality lost **after** proposal, although it takes a separate calibration draw to distinguish an unstable ranking from a reproducibly wrong one. [OBS:experiments/E-0021/results/grid_rows.json] [INFER]

## Analysis

### C-0094 — What limits fixed-cost joint compression search?

For a fixed set \(S\) of evaluated, feasible allocations, let \(g\) minimize the existing calibration score \(J\), the mean Jensen–Shannon divergence from the reference model on 16 government reports. Let \(r\) be the distinct allocation with the second-lowest \(J\), and let \(V\) denote expected downstream score. Then

\[
\max_{a\in S}V(a)-V(g)\ \geq\ V(r)-V(g).
\]

A positive lower confidence bound on the right gives a lower bound on the quality lost when choosing among **already evaluated** allocations. This requires neither a downstream oracle over the archive nor an assumption about the configurations the search never visited. A negative result is asymmetric: it eliminates this witness but says little about the rest of \(S\). [INFER]

The audited hard-cap grid replay, E-0021, makes the comparison concrete. The following are the two lowest distinct stored scores at each cap in one 520-row Qwen3-8B grid search. Lower \(J\) is better. Each row represents a complete allocation of weight precision, key/value cache precision and channel pruning. [OBS:experiments/E-0021/results/grid_rows.json]

| Cap at 16,384 tokens | Grid winner, row and \(J\) | Runner-up, row and \(J\) | Runner-up minus winner, bytes |
|---|---:|---:|---:|
| 5.155 GiB | 344 · 0.044205 | 328 · 0.047218 | −46,661,632 |
| 5.762 GiB | 89 · 0.017532 | 494 · 0.017765 | −16,850,848 |

The runner-up uses **less memory at both caps**. If it wins downstream, overspending cannot explain the result. Both positions come from the same search, with identical proposal cost, calibration data and tuning opportunities. Runner-up rank is fixed before reading benchmark outputs. I chose it as a benchmark-blind witness, not as a proposed deployment rule. [OBS:experiments/E-0021/results/grid_rows.json] [INFER]

#### Competing explanations and discriminating measurements

| Explanation | Mechanism and prior plausibility | Fresh runner-up minus grid score | Independent full-document calibration | Equal-cost change of proposal distribution |
|---|---|---|---|---|
| **An evaluated alternative was overlooked.** C-0095, the proposed within-grid regret witness, predicts a downstream advantage exceeding 2 percentage points at one or both caps. | Prose prediction and benchmark decisions weight output errors differently. Plausibility is moderate because prose-error rankings have disagreed with benchmark rankings, but the earlier observation concerned different arms. [OBS:knowledge/claims.jsonl] [INFER] | A simultaneous lower bound above +2 points identifies a concrete missed alternative. Upper bounds below +2 at both caps refute this pair-specific prediction. | A reproducible preference for the grid winner would implicate the objective. A reversal would instead implicate the original calibration draw. | Broader proposals are unnecessary to realize the measured pairwise gain. They could yield additional gains. |
| **The calibration sample changes which contender wins.** | A finite document draw estimates a mean difference with noise. This is plausible at 5.762 GiB, where the stored gap is 0.000233 in \(J\) units. Its magnitude relative to paired document noise is unknown. A previous held-out comparison often retained the incumbent, which weakens a general instability explanation. [OBS:experiments/E-0021/results/grid_rows.json] [OBS:knowledge/graveyard.jsonl] [INFER] | Either sign is possible. Instability matters for deployment only if the competing picks have different downstream value. | The distinguishing prediction is a change of winner across disjoint document draws **and** a material fresh-score difference between those winners. Precise replication of the original ordering defeats this explanation for the pair. | Changing proposals alone need not stabilize comparisons. |
| **Proposal coverage dominates.** | The evaluated set may lack good configurations. The historical five-arm oracle lost to the intact knapsack at both target budgets, making coverage plausible. Those five arms do not exhaust the grid. [OBS:CHARTER.md] [INFER] | A material runner-up win rejects coverage as a sufficient explanation for that much loss. A tie leaves coverage open. | Stable calibration ranks can coexist with inadequate coverage. | The distinctive prediction is a gain from changing the proposal distribution at the same full-document evaluation cost while holding selection fixed. A precise exclusion of meaningful gains would weaken the particular proposal intervention tested. |
| **The finalists are practically tied.** | Small differences in generated answers can cancel across tasks, and question sampling can move a macro average. This is a credible mundane rival because a separate grid-versus-knapsack comparison had intervals spanning zero at both caps. [OBS:experiments/E-0023/results/per_unit.jsonl] [INFER] | Both simultaneous intervals inside ±2 points support a practical tie on the tested population. A lower bound above +2 or an upper bound below −2 at either cap refutes it there. | Calibration rankings may be stable or variable without a practical consequence. | A useful coverage intervention would have to find a better contender than either finalist. |

**Highest information per GPU-hour:** measure the paired downstream difference between the runner-up and grid winner on fresh questions. A calibration repeat alone can show a rank change but cannot establish that the choice matters. Another search seed changes both the candidate set and the comparison, making attribution harder. [INFER]

The closest project attempts are the closed uncertainty-band tiebreak, the held-out optimizer’s-curse test and the archive-wide proxy-curvature fit. The proposed test fits no tiebreak, uses no benchmark labels to choose a contender and estimates no correlation or curvature. The nearest ongoing experiment, E-0022, samples configurations uniformly within a memory band and compares them with the intact knapsack. Its result addresses how often an alternative proposal finds a winner. The paired grid test addresses whether a specific alternative was **already available at zero additional proposal cost**. [OBS:knowledge/graveyard.jsonl] [OBS:experiments/E-0022/prereg.md] [INFER]

*EvoPress: Accurate Dynamic Model Compression via Evolutionary Search* demonstrates evolutionary search over nonuniform compression profiles. *NAS-Bench-101: Towards Reproducible Neural Architecture Search* evaluates architectures repeatedly in an enumerated space, making comparisons among search procedures possible. Neither paper supplies downstream outcomes for these paired long-context allocations. The contribution being tested here is the empirical lower bound for joint compression, not a new search algorithm or a new regret inequality. [FACT:arXiv:2410.14649] [FACT:arXiv:1902.09635] [EvoPress](https://arxiv.org/abs/2410.14649) · [NAS-Bench-101](https://proceedings.mlr.press/v97/ying19a.html)

### C-0089 — Inventory upgrade-compatible allocation pairs

I verified one scored, independent cross-cap pair. Moving from grid row 344 to row 89 reduces no weight or cache bit width and increases no pruning count. However, the key-cache group becomes larger at seven layers and the value-cache group becomes larger at one layer. Under the componentwise definition requiring no larger quantization groups, this pair is **incompatible**. A bits-only inventory would misclassify it. Both configurations have scores on the same 600 question clusters in one diagnostic run per arm. Coverage of compatible pairs across the other independent arms remains unknown. [OBS:experiments/E-0023/results/prep/cfg_grid344.json] [OBS:experiments/E-0023/results/prep/cfg_grid89.json] [OBS:experiments/E-0023/results/runs]

### C-0090 — Classify stored answer failures

I checked that all 600 `(task, cluster)` keys in the two grid runs had matching prompt hashes and gold answers. As a reproducible first cut, a prefix match means that the stripped, parsed answer starts with the first character of the gold payload. That definition captures a first-digit match on numeric class labels, which can occur by chance. It does not establish that a classification decision was initially correct. [OBS:experiments/E-0023/results/runs] [INFER]

| Task, 100 questions per arm | 5.155 GiB · wrong with prefix / wrong without | 5.762 GiB · wrong with prefix / wrong without |
|---|---:|---:|
| `json_kv` | 0 / 0 | 0 / 0 |
| `icl_banking77` | 1 / 17 | 0 / 15 |
| `icl_clinic150` | 3 / 8 | 0 / 5 |

The two grid arms provide no failed lookup examples from which to estimate a suffix-failure rate. The classification counts are descriptive results from one greedy run per arm. The remaining inventory should retain the full common-prefix length and gold length so that a shared first digit and a nearly complete copied value remain distinguishable. [OBS:experiments/E-0023/results/runs] [INFER]

## Open questions

- **Does the runner-up recover meaningful downstream quality?** This is unknown. The registered comparison answers it for two fixed pairs and one question population. [INFER]
- **If a runner-up wins, was the original calibration preference reproducible?** The cheapest subsequent check is paired rescoring of those same two configurations on disjoint complete government reports using the original \(J\) protocol. A downstream reversal alone cannot establish stable objective misordering. [INFER]
- **How often does the result occur across searches?** One archived grid supplies no estimate of that frequency. Replication would require independently generated pools and benchmark-blind pair selection. [INFER]

## Ranked shortlist

1. **Test the within-grid regret witness.** A positive result establishes that a better allocation was already evaluated and quantifies the loss on the project’s downstream metric. [INFER]
2. **Retain calibration instability as a conditional rival.** The existing calibration-draw thread owns that mechanism. Repeating calibration becomes informative for these finalists if their downstream difference matters. [OBS:knowledge/threads.json] [INFER]
3. **Use the ongoing band-uniform experiment for coverage evidence.** A second independent-pool ticket would duplicate work before there is evidence that a different proposal distribution is needed. [OBS:experiments/E-0022/prereg.md] [INFER]

## Knowledge updates

```claims-jsonl
{"op":"add","id":"C-0095","kind":"hypothesis","title":"Grid finalists contain missed downstream quality","statement":"For the frozen Qwen3-8B grid at 16,384 tokens, the distinct feasible allocation ranked second by full-document calibration divergence exceeds the grid winner by more than two percentage points in expected equal-weight six-task score at 5.155 or 5.762 GiB.","status":"hypothesized","evidence":[],"parents":["C-0094"],"predictions":["A simultaneous lower confidence bound for the fresh runner-up-minus-grid score exceeds +2 percentage points at one or both target caps."],"falsified_by":"Simultaneous upper confidence bounds below +2 percentage points at both target caps exclude the predicted advantage for both registered allocation pairs.","if_true":"Compression-search researchers would quantify quality lost among already evaluated finalists before allocating more evaluations to expanding the proposal pool.","source":"A"}
```

```refs-jsonl
{"id":"arXiv:2410.14649","title":"EvoPress: Accurate Dynamic Model Compression via Evolutionary Search"}
{"id":"arXiv:1902.09635","title":"NAS-Bench-101: Towards Reproducible Neural Architecture Search"}
```

```searches-jsonl
{"query":"https://arxiv.org/abs/2410.14649","where":"web","purpose":"Verify the compression-search comparator for C-0094.","found":[{"id":"arXiv:2410.14649","title":"EvoPress: Accurate Dynamic Model Compression via Evolutionary Search","relevance":"high","note":"The paper evaluates evolutionary search for nonuniform compression profiles."}],"conclusion":"Evolutionary compression search is established prior work, but the paper does not resolve fresh downstream regret for the registered joint-allocation grid finalists."}
{"query":"https://proceedings.mlr.press/v97/ying19a.html","where":"web","purpose":"Verify the precedent for separating evaluated search support from evaluation variability.","found":[{"id":"arXiv:1902.09635","title":"NAS-Bench-101: Towards Reproducible Neural Architecture Search","relevance":"partial","note":"The benchmark repeatedly evaluates architectures throughout a defined convolutional search space."}],"conclusion":"The paper provides a methodological precedent for repeated architecture comparisons in a known space."}
{"query":"https://huggingface.co/api/datasets/launch/gov_report/parquet/plain_text/test","where":"web","purpose":"Check availability of an independent calibration input for a possible repeatability test.","found":[],"conclusion":"The endpoint was inaccessible in this session. The registered downstream experiment does not require this dataset."}
```

```matrix-csv
arXiv:2410.14649,"EvoPress: Accurate Dynamic Model Compression via Evolutionary Search","Nonuniform language model compression","Candidate compression profiles can be evaluated during evolutionary search","Search jointly over compression choices","Empirical compression experiments","Does not establish downstream regret for the registered long-context pairs","Closest compression search comparator"
arXiv:1902.09635,"NAS-Bench-101: Towards Reproducible Neural Architecture Search","Convolutional architectures on CIFAR-10","Repeated evaluations are available across a defined search space","Reuse evaluations to compare search procedures","Repeated training and evaluation","Different architectures, data and objective","Precedent for distinguishing evaluated support from evaluation noise"
```

~~~prereg
# Preregistration — Does the grid already contain a better finalist?

Measure the fresh downstream scores of the two highest-ranked feasible grid allocations at each cap. A better runner-up gives a quantitative lower bound on the quality lost after the search had already evaluated both options.

- Type: discriminative
- Target claims: C-0095 (a grid runner-up beats the winner by more than two downstream percentage points at either cap).
- Code change: small
- Depends on: none
- Size: One locked grid search, two fixed pairs, one greedy run per architecture. Target 24 fresh lookup clusters and 100 fresh clusters for each of the five other tasks, paired across all four architectures. The frozen diagnostic split has only 24 unused lookup positions beyond its first 100. In a separate 100-cluster-per-task grid-versus-knapsack run, paired task standard deviations ranged from 0 to 30.2 percentage points. Plugging the 5.155 GiB task deviations into the planned stratified mean gives a standard error of about 1.1 points. A simultaneous lower bound above +2 therefore generally needs an observed gap around +4.5 points. Smaller effects may produce HOLD. These are planning estimates for different arms.
- Inputs: Relative paths below are from `/login2-data/leesangjun/SJ/actquant/search`. The listed artifacts or containing data/code directories were found in this session.
  - `save/awq_table/rescored/Qwen3-8B_seed_grid512_gjsdlogkeep_reg/iter_0.stats`, `../rloop/experiments/E-0021/results/{grid_rows.json,selections.csv}` and `../rloop/experiments/E-0023/results/prep/cfg_grid344.json` supply the grid architectures, exact byte recounts, ranks and real-item smoke configuration.
  - `../rloop/experiments/E-0013/results/fresh/fresh_keys.json`, `../rloop/experiments/E-0013/results/panel/{split.json,panel_items.jsonl}` and the running uniform-sampling experiment's `../rloop/experiments/E-0022/results/` supply the split, previously used question keys and panel manifests to check for overlap. Read identifiers only from other experiments. Freeze the exclusion manifest before scoring.
  - `tests/rloop/{e0013_prep.py,e0013_score2.py,e0013_frame.py}`, `config/qwen3.json`, `evaluator.py`, the repository model and utility modules, `save/awq_cache/`, `save/awq_table/Qwen3-8B_w234_g128_pileval128x512_asym_bf16/`, the model/tokenizer directory `/data-store1/leesangjun/SSD/huggingface/Qwen/Qwen3-8B/`, local dataset cache `/data-store1/leesangjun/SSD/hf_home/datasets/`, and `/login2-data/leesangjun/SJ/HELMET/` supply scoring code, quantization assets, templates and source items.
  - The job wrapper is `/login2-data/leesangjun/sbatch/actquant/cpu_job.sh`. The two wheels named in the smoke command exist under `/login2-data/leesangjun/SJ/wheels/` on the host.
- Start from: Use `e0013_prep.py` to reconstruct eligible questions and `e0013_score2.py` unchanged for inference. Add a CPU preparation and analysis script for rank verification, freshness, paired intervals and the decision. The smoke item is archived and is excluded from the verdict.
- One-item command: `bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/e0013_score2.py --w_method awq --seed 0 --cfgs ../rloop/experiments/E-0023/results/prep/cfg_grid344.json --panel ../rloop/experiments/E-0013/results/panel/panel_items.jsonl --tasks json_kv --m 1 --out /tmp/t13_grid344_smoke"`
- Expected fields: One row with `cfg`, `task`, `cluster`, `score`, `answer`, `parsed_output`, `gen_ids`, `input_sha256`, `top20_ids`, `top20_logits` and `memory_bytes=5533326336`.
- Question: Does either runner-up beat its measured hard-cap grid winner by more than two percentage points on the fresh six-task score?

## Machine-readable predictions

The metrics are percentages on a 0–100 scale. Take the maximum over the two cap-specific lower bounds for promotion, and the maximum over the two upper bounds for rejection. Both metrics refer to runner-up minus measured grid winner. Emit them only after all validity checks pass.

```predictions
- claim: C-0095
  role: win
  metric: max_simultaneous_lower_pp
  group: runner_up_minus_hard_cap_grid
  direction: above
  threshold: 2
  why: "At least one already evaluated feasible runner-up has a practically better downstream score than its grid winner."
- claim: C-0095
  role: kill
  metric: max_simultaneous_upper_pp
  group: runner_up_minus_hard_cap_grid
  direction: below
  threshold: 2
  why: "Both registered pairs exclude the hypothesized two-point downstream advantage."
```

## Hypotheses and predictions

A missed alternative predicts a positive lower bound above +2 at one or both caps. A practical tie predicts intervals contained in [−2,+2]. A useful calibration preference predicts a negative score difference for the runner-up. A stable but misaligned objective and an unstable calibration draw can both produce a downstream reversal. A positive result triggers their discrimination with the same pair on disjoint calibration documents.

## Design

- Manipulate only intact allocation identity within cap. Use rows 328 versus 344 at 5.155 GiB and 494 versus 89 at 5.762 GiB. Verify canonical hashes, distinctness, exact repository bytes and stored rank before loading any new verdict labels. Charge both arms the same 520 full calibration evaluations, with zero additional tuning.
- Strongest simple baseline for the within-grid question is the actual hard-cap grid winner. No knapsack architecture is used. The knapsack remains a required comparator for a future method claim.
- Use Qwen3-8B, 16,384 tokens, seed 0, identical online activation-aware weight quantization, greedy decoding, native task scoring and A100-80GB hardware throughout. Use `json_kv`, `kilt_nq`, `kilt_triviaqa`, `kilt_hotpotqa`, `icl_banking77` and `icl_clinic150`.
- Take never-used, nonreserved clusters in the existing hash order, starting after the first 100 positions. Check exclusions against previously used and committed diagnostic panels, including the concurrently running sample. Lock the list before inference. If counts or freshness cannot be certified, return HOLD before spending on the verdict. Preserve the reserved final panel.
- Known-answer checks: identical arms give zero in every replicate. Raising one score from zero to one among 100 items in one task adds 1/6 percentage point to the macro. A cap-plus-one-byte architecture and a deliberately changed prompt hash must both be rejected.

## Metrics

The primary metric is the equal-weight mean of the six task-level paired score differences in percentage points. Use 10,000 paired question-cluster bootstrap draws, seed 0, with the same resampled clusters across arms and caps. Preserve shared underlying questions across tasks if present. Use the 1.25th and 98.75th percentiles per cap for Bonferroni simultaneous 95% coverage across the two caps. Report all six task scores, denominators and paired differences at each tested cap.

Keep generated token IDs, parsed answers, output types and first-step top-20 logits for every row. Verify first generated tokens against the greedy first-step logits, accounting for ties and the actual generation processor. An unexplained mismatch, missing logits, changed prompt/gold hash, or arm-specific denominator invalidates the affected comparison and forces HOLD for the joint call. Report other budgets as untested.

## Decision rule

| Outcome | Interpretation | Claim status proposed at analysis | Next stage |
|---|---|---|---|
| Maximum lower bound > +2 points | An evaluated runner-up witnesses downstream regret at a named cap. | Support only the registered pair-specific claim after audit. | P, to distinguish repeatability from objective mismatch. |
| Maximum upper bound < +2 points | Neither runner-up clears the practical threshold. | Refute the registered witness after audit. | P, using independent proposal-coverage evidence. |
| Otherwise, or failed validity gate | Precision or provenance does not decide the claim. | Keep hypothesized. | A for interpretation, or D for a recoverable design failure. |

## Budget

Maximum 8 A100 GPU-hours including smoke and setup, with a four-hour execution wall-clock limit excluding queue time. An earlier four-configuration pilot measured roughly 445–463 seconds per model build and 150–157 seconds per 60 verdict items. At that rate four arms × 524 items take about two GPU-hours including builds, before startup and task-mix overhead. Stop without a verdict if the cap is reached.

## Pseudocode

```text
verify ranked architecture hashes and byte caps
lock both pairs and the fresh, nonreserved cluster manifest
run the real-item smoke and the planted CPU checks
score all four locked architectures on exactly the same questions
validate hashes, byte counts, native scores, generated tokens and logits
bootstrap paired question clusters and publish task-by-cap tables
apply the registered simultaneous-bound rules
```
~~~

~~~brief
**What changed.** Two already evaluated grid finalists now provide a direct test of how much downstream quality the search may have discarded after generating its candidates.

**Question.** Did the grid already evaluate a better allocation at either of the two target memory caps?

**Result.** At 5.155 and 5.762 GiB, the second-ranked allocation uses less memory than the winner. We propose comparing each pair on the same fresh questions across six tasks. If either runner-up wins by more than two percentage points with a simultaneous confidence bound, the experiment will establish a lower bound on the quality lost during selection.

**Why we think so.** An audited archive replay establishes the grid rankings and byte counts. The lower-bound argument is mathematical. The predicted downstream advantage remains untested.

**What would prove it wrong.** If both upper bounds fall below two percentage points, these two runner-ups cannot supply the proposed advantage. Other evaluated configurations could still be better.

**Disagreements.** None recorded at this solo stage. We do not know whether a downstream reversal would come from calibration noise or a reproducibly misleading objective.

**Next.** Lock the four allocations and fresh question identifiers, then run the paired comparison. The estimate is about two A100 GPU-hours before overhead, with an eight-GPU-hour ceiling.
~~~

~~~research-md
# Where fixed-cost compression search loses downstream quality

## Problem

C-0094 (what limits fixed-cost joint compression search) asks whether a long-context model loses quality because the search misses useful allocations, because a finite calibration sample changes which one it chooses, or because a reproducible calibration preference points toward a worse model. Each explanation calls for a different investment: change candidate generation, improve comparison repeatability, or change the objective.

## What is established

E-0021 (audited hard-cap grid replay) identifies the feasible grid winners for Qwen3-8B at 16,384 tokens. In one grid search of 520 configurations, rows 344 and 89 had the lowest calibration divergence at 5.155 and 5.762 GiB. Rows 328 and 494 ranked second and consumed less memory than their respective winners.

C-0088 (unresolved grid-versus-knapsack ordering), supported by E-0023 (audited comparison of the two intact baselines), found grid-minus-knapsack differences of −0.33 and +0.50 percentage points at those caps on 100 paired questions per task across six tasks. Both intervals included zero. Those results give an estimate of paired question variability. They do not establish how either runner-up performs.

## Current hypotheses

C-0095 (grid finalists contain missed downstream quality) proposes that at least one of the two runner-ups exceeds its grid winner by more than two percentage points on fresh six-task quality. Its status is hypothesized. The test uses configurations chosen solely by their archived calibration rank.

A positive result has a direct interpretation. The grid had already paid to evaluate the better allocation. The observed advantage gives a lower bound on quality lost when choosing among evaluated options. Whether the original calibration draw was unlucky would remain unknown. The cheapest follow-up would repeat the original calibration comparison on disjoint complete documents.

An upper bound below two percentage points at both caps would rule out these two witnesses. The separate band-uniform sampling experiment addresses whether a different proposal distribution can find better alternatives.

## Tried and dropped

The project previously tested tiebreaks inside a calibration uncertainty band, held-out degradation of a selected incumbent, and curvature of the relationship between calibration score and downstream quality. None provides the registered paired downstream result. The present comparison introduces no new deployment tiebreak or calibration metric.

## Open questions and next step

Lock the two allocation pairs and fresh nonreserved question clusters. Score all four arms on the same questions, retain generated answers and first-step logits, and report every task at each cap. An eight-A100-GPU-hour limit covers the planned run. Even a positive result would apply to a specific grid and model. Generalization across searches and superiority to both the grid and knapsack would require a prospective method trial.
~~~

```threads
threads:
  - problem: C-0094
    key_hypothesis: C-0095
    key_solution: null
    why: "A fresh comparison of two already evaluated finalists can put a lower bound on downstream quality lost during selection."
  - problem: C-0089
    key_hypothesis: null
    key_solution: null
    why: "The allocation-pair inventory has one verified incompatible pair and still lacks complete coverage."
  - problem: C-0090
    key_hypothesis: null
    key_solution: null
    why: "Stored output counts describe failure types but do not yet identify a search mechanism."
```

The next decision depends on fresh paired scores. The registered experiment uses a measured grid rival, while the running uniform-sampling experiment independently addresses proposal coverage. [INFER]

```vote
next: A
focus: [C-0095]
reason: "Analyze whether either already evaluated grid runner-up beats its hard-cap winner by more than two percentage points on fresh six-task quality."
est_cost_gpu_h: 8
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
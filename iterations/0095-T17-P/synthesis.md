I revised the passage-order experiment for C-0115, the search-metric gap about ranking intact compression allocations by downstream decision quality. The revised test compares the passage-order score with measured prose divergence on eligible archived configurations, exercises the long-context cache path, and checks whether any ranking gain extends to the tasks that motivated it. The archive can reject the proposal or justify a fresh-pool trial. No inference run was performed for this gate response. [OBS:draft.md] [OBS:review.md] [INFER]

```response
- id: I1
  issue: "The proposed claim ID is occupied, and the draft does not distinguish its observable prediction from the failed crossed-context assignment score."
  decision: alternative
  reason: "The full-precision reference and the historical failure signature belong in the test. A compressed model can genuinely improve a calibration decision, so a score above full precision is grounds for rejection only when it accompanies the downstream deterioration the metric is supposed to detect."
  changed: "Renumbered the claim and all references to C-0121. Added paired full-precision comparisons and a joint calibration-improvement and downstream-deterioration kill row."
- id: I2
  issue: "The original five-configuration strata have coarse resolution, and short prompts leave the cache and pruning mechanisms largely untested."
  decision: alternative
  reason: "The 40-row panel includes comparator or comparator-derived entries and rows without finite measured J. Pooling the 25 verified eligible rows improves fixed-panel resolution, and extending the same passage pairs with held-out distractors isolates the effect of a longer cache without introducing a second order task."
  changed: "Replaced the five-arm primary with a four-stratum comparison, added paired short and long prompts and a 32-document readability check, and required a measured cost projection before the full run."
- id: I3
  issue: "Bias cancellation alone does not connect order recognition to the observed benchmark failures."
  decision: alternative
  reason: "The decisive bridge is whether loss of context-dependent evidence tracks poorer span copying or question answering. Per-task rankings test that association, while the stored output types show whether the relevant disagreements involve suffix corruption or abstention. A ranking driven solely by classification is insufficient to advance this mechanism."
  changed: "Added the perturbation-to-decision model, a task-specific bridge win and narrow-skill kill, and output-type and logit checks on discordant configurations."
```

## Analysis

### C-0115 · Ranking compression allocations by decision quality

The existing search score \(J\) is Jensen–Shannon divergence from the 16-bit floating-point reference, FP16, on prose. Lower \(J\) measures greater fidelity. The charter reports a Qwen3-8B comparison at 5.762 GiB in which both configurations had the same reported first-token top-1 reading of 1.000, yet the benchmark disagreements were 38 correct answers in one direction and five in the other. The project also records failures where `json_kv`, an exact key-value recall task, begins with the right value and corrupts its suffix. Those observations motivate a score with an externally known correct decision and a separate check on downstream copying. [OBS:CHARTER.md] [OBS:process/directives.md]

Take adjacent passages \(u,v\) from one document. Ask whether they appear in their original order under both presentations and both mappings of “yes” and “no” to answer tokens. For each map, orient the logit gap \(d_c(x)\) toward “yes” and compute \(s_c=[d_c(u,v)-d_c(v,u)]/2\) for allocation \(c\). Score a positive contrast as one, a zero contrast as half, and a negative contrast as zero. Average the two map scores within each document to get the document contribution to \(M_c\). A constant token preference cancels exactly. Input-dependent token preference can survive, so the two maps also serve as separate controls. [INFER]

Write the compressed contrast as \(s_c=s_{\mathrm{FP16}}+(\epsilon_c(u,v)-\epsilon_c(v,u))/2\), where \(\epsilon_c\) is the perturbation in the answer logit gap. Compression reverses a correctly signed contrast when the differential perturbation crosses its margin. A related failure can arise during copying when the next correct token loses its lead to a competitor after a correct prefix, or during question answering when evidence for an answer falls below the tendency to abstain. Shared sensitivity to losing context-dependent evidence is the proposed link. Passage order does not itself measure suffix generation, so transfer must be tested against stored task verdicts and output types. [INFER] [SPEC]

The closest verified papers establish the calibration task precedent. *ALBERT: A Lite BERT for Self-supervised Learning of Language Representations* used sentence order as a training signal, and *Local and Global Context-Based Pairwise Models for Sentence Ordering* studied relative-order prediction. The open question here is whether a counterbalanced decision from a frozen model ranks joint compression allocations. [ALBERT](https://arxiv.org/abs/1909.11942) [Pairwise sentence ordering](https://arxiv.org/abs/2110.04291) [FACT:arXiv:1909.11942] [FACT:arXiv:2110.04291]

### Convergent

- Passage reversal changes the correct answer while preserving the two source passages, and label counterbalancing controls a constant answer-token preference. The draft and review both identify this as a useful property of the measurement. [OBS:draft.md] [OBS:review.md] [INFER]
- Historical results bound the practical upside. Within the original five eligible configurations per target budget, a perfect selector could gain 0.27 macro-score points over the current search pick at 5.155 GiB and 0.15 points at 5.762 GiB, using one archived verdict run per configuration. The best eligible configurations still trailed the knapsack baseline by 1.01 and 0.92 points, respectively. An archive win earns a prospective test. [OBS:/login2-data/leesangjun/out/actquant/cpu/ptrust_1686457.out] [OBS:process/directives.md]

### Divergent

| Explanation | Discriminating prediction | What counts against it |
|---|---|---|
| **Transferable directional evidence** (draft, revised after review). Compression alters context-dependent margins used in several kinds of decisions. | Long-context \(M\) beats measured \(J\) on archived within-budget ranks under both label maps. It also tracks copying or question-answering utility. | The score falls short of the required pooled improvement or the downstream bridge fails. [INFER] |
| **Answer-token artifact** (draft). Compression changes input-dependent response-token preference. | A single presentation or one label map shows an advantage that disappears under the other map or counterbalancing. | The gain is positive under both maps on the same documents and configurations. [INFER] |
| **Narrow discourse skill** (draft and review). Order recognition survives while downstream copying or answering degrades. | The calibration ranking is reproducible, but copying and question-answering rankings fail to improve over \(J\). Classification may still correlate with \(M\). | The registered bridge improves over \(J\), with supporting output diagnostics on discordant configurations. [INFER] |

### Conflicts

The reviewer proposed killing the metric whenever any compressed model significantly exceeds FP16 on the order score. The nearest prior attempt, G-0082 (crossed-context continuation assignment), had 0.462 same-budget concordance versus 0.561 for \(J\), across the reported 40 configurations. Compressed scores could exceed FP16 while own-span likelihood deteriorated. The new prediction differs on that named failure signature: a reliable order-score increase over FP16 should not accompany degraded verdict utility relative to the same-budget \(J\) pick. The cheapest check is one FP16 calibration pass plus the archived verdict comparison, both included in the ticket. The earlier continuation objective remains closed. [OBS:knowledge/graveyard.jsonl] [INFER]

The review sought all 40 panel rows. The archive contains 25 rows with the eligible selector provenance, a finite positive \(J\), and the listed verdict directories. The other rows include knapsack, grid, knapsack-derived candidates, or candidates lacking \(J\). Pooling eligible within-budget pairs retains the measured comparison and improves resolution from ten pairs per target stratum to 69 pairs across four strata before any byte-cap or duplicate exclusions. These pairs share configurations and are dependent. [OBS:/login2-data/leesangjun/SJ/actquant/search/save/rule/panel_rows.json] [OBS:/login2-data/leesangjun/SJ/actquant/search/save/tail/Qwen3-8B_verdict.jsonl] [INFER]

### Dropped

- The short-only five-arm primary and its two simultaneous target-budget interval requirements are replaced. Their coarse scores and limited cache exposure made an inconclusive result too likely. [OBS:review.md] [INFER]
- Answer-preserving shuffle agreement and crossed-context continuation assignment remain closed. A constant affirmative gap scores one half in the revised task, and the task measures evidence for a truth-changing order decision. [OBS:knowledge/graveyard.jsonl] [INFER]

## Open questions

The main unknowns are whether the task is readable in long prompts and whether its configuration rankings survive document sampling. The 32-document check answers the first cheaply. Shared document and verdict-question resampling on the fixed panel addresses the second. A fresh pool would still be required to measure transfer to new configurations, lengths, or models. [INFER]

## Ranked shortlist

1. **Run the long-context passage-order screen against measured \(J\).** It jointly tests ranking, answer-map sensitivity, and the downstream bridge using stored verdicts. The short arm and FP16 provide controls in the same ticket. [INFER]

## Knowledge updates

```claims-jsonl
{"op":"add","id":"C-0121","kind":"hypothesis","title":"Passage-order evidence predicts allocation rank","statement":"Among intact memory-feasible Qwen3-8B allocations in the historical four-budget panel, a counterbalanced passage-order score under long-context cache use ranks benchmark decisions better than prose Jensen–Shannon divergence from FP16 and improves ranking on copying and question-answering tasks.","status":"hypothesized","evidence":[],"parents":["C-0115"],"predictions":["The pooled within-budget concordance gain over measured J exceeds five percentage points, its one-sided 95% lower bound is positive, and the gains at 5.155 and 5.762 GiB are positive.","The mean concordance gain over measured J on json_kv and qasper is positive, and the pooled macro gain is positive under both answer-label maps."],"falsified_by":"On a valid fixed-panel run, the hypothesis fails if the pooled gain's one-sided 95% upper bound is below five percentage points, the copying and question-answering gain has an upper bound below zero, or a configuration reliably exceeds FP16 calibration performance while losing downstream bridge utility to the same-budget measured-J pick.","if_true":"Compression researchers could use a document-derived decision score to rank mixed-precision candidates before paying for downstream evaluation.","source":"A"}
```

```refs-jsonl
{"id":"arXiv:1909.11942","title":"ALBERT: A Lite BERT for Self-supervised Learning of Language Representations"}
{"id":"arXiv:2110.04291","title":"Local and Global Context-Based Pairwise Models for Sentence Ordering"}
```

```searches-jsonl
{"query":"https://arxiv.org/abs/1909.11942","where":"arXiv","purpose":"Verify the draft's coherence-training precedent.","found":[{"id":"arXiv:1909.11942","title":"ALBERT: A Lite BERT for Self-supervised Learning of Language Representations","relevance":"partial","note":"The paper reports an inter-sentence coherence pretraining objective. It does not compare compression allocation ranks."}],"conclusion":"The paper verifies the order-task precedent."}
{"query":"https://arxiv.org/abs/2110.04291","where":"arXiv","purpose":"Verify the draft's pairwise ordering precedent.","found":[{"id":"arXiv:2110.04291","title":"Local and Global Context-Based Pairwise Models for Sentence Ordering","relevance":"partial","note":"The paper studies pairwise ordering with contextual encoders. It does not test frozen compressed allocations."}],"conclusion":"Pairwise order prediction is established. Its proposed role in joint compression ranking remains an empirical question."}
```

~~~prereg
# Preregistration — Long-context passage-order ranking against measured prose divergence

**In plain words.** Ask compressed models which presentation of two passages preserves their original order. Test whether the resulting scores rank fixed-memory configurations better than the current search metric and whether they track exact copying and document question answering.

- Type: discriminative
- Target claims: C-0121
- Code change: small
- Depends on: none
- Size: Up to 25 eligible archived configurations across cap indices 0, 3, 4, and 6, with 5, 8, 5, and 7 listed candidates respectively and one archived verdict run per candidate. There are up to 69 dependent within-budget pairs. One full pair changes pooled concordance by about 1.45 percentage points at that count. Use 128 independently assembled document bundles, with one order pair and disjoint distractor conversations per bundle, two label maps, two lengths, and deterministic inference. Use seed 95 for manifest and resampling. The worst-case standard error of a single mean for a bounded document score is 4.42 percentage points at 128 documents. Paired score differences and rank uncertainty depend on the observed shared-document variation. The experiment can reject gains smaller than the five-point target when the upper bound separates them, or return HOLD if it cannot resolve them.
- Inputs: Relative to `/login2-data/leesangjun/SJ/actquant/search`, use `data_local/ultrachat/test_sft.parquet`, `config/qwen3.json`, `save/rule/panel_rows.json`, `save/tail/Qwen3-8B_verdict.jsonl`, the `archs.csv`, `m_helmet50_a100/`, and `m_lb16k_a100/` paths for eligible rows listed in `panel_rows.json`, `save/awq_table/2611050500_Qwen3-8B_axis_impact/archs.csv` for the FP16 architecture, and `save/awq_table/Qwen3-8B_w234_g128_pileval128x512_asym_bf16/`. Use the repository evaluator, model, utilities, scorer sources named below, checkpoint and tokenizer at `/data-store1/leesangjun/SSD/huggingface/Qwen/Qwen3-8B/`, wrapper `/login2-data/leesangjun/sbatch/actquant/cpu_job.sh`, and the two named wheels under `/login2-data/leesangjun/SJ/wheels/`. The gate verified these top-level inputs and eligible verdict directories. Verify item coverage, architecture identity, and exact byte feasibility before GPU work.
- Start from: `tests/rloop/e0011_proj_v3.py` for model construction and real prefill plus cached decode. Reuse the FP16 architecture branch and bypass default calibration-data initialization. Use `tests/analysis/verdict_len.py` and `tests/analysis/panel_trust.py` for stored verdict ingestion and weights. Implement `tests/rloop/t17_passage_order.py` as a new entry point.
- One-item command: `bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/t17_passage_order.py --one-item --arm s0le --budget 5.155 --seed 95"`
- Expected fields: `document_hash`, `distractor_hashes`, `source_offsets`, `architecture_hash`, `cap_bytes`, `memory_bytes`, `label_map`, `presentation`, `prompt_hash`, `context_tokens`, `answer_token_ids`, `answer_logits`, `generated_token`, `signed_contrast`, `paired_score`, `elapsed_seconds`, and `peak_memory_bytes`. One-item mode evaluates one real bundle at both lengths and both orders under both maps.
- Question: Does long-context passage-order evidence improve ranking over measured \(J\) and carry information about copying and question answering?

## Machine-readable predictions

```predictions
- claim: C-0121
  role: win
  metric: pooled_concordance_gain
  group: passage_order
  vs: measured_J
  direction: above
  threshold: 0.05
  why: "The fixed-panel gain must exceed five concordance percentage points."
- claim: C-0121
  role: win
  metric: pooled_lower95
  group: passage_order
  vs: measured_J
  direction: above
  threshold: 0
  why: "The pooled improvement must survive shared document and verdict-question uncertainty."
- claim: C-0121
  role: win
  metric: minimum_target_or_map_gain
  group: passage_order
  vs: measured_J
  direction: above
  threshold: 0
  why: "Both target budgets and both pooled label maps must show positive point gains."
- claim: C-0121
  role: win
  metric: bridge_gain
  group: passage_order
  vs: measured_J
  direction: above
  threshold: 0
  why: "The mean of the copying and question-answering concordance gains must be positive."
- claim: C-0121
  role: kill
  metric: pooled_upper95
  group: passage_order
  vs: measured_J
  direction: below
  threshold: 0.05
  why: "The data rule out the minimum worthwhile fixed-panel improvement."
- claim: C-0121
  role: kill
  metric: bridge_upper95
  group: passage_order
  vs: measured_J
  direction: below
  threshold: 0
  why: "The proposed mechanism fails on its registered copying and question-answering bridge."
- claim: C-0121
  role: kill
  metric: fp16_reversal_detected
  group: passage_order
  direction: above
  threshold: 0.5
  why: "A compressed candidate reliably improves on FP16 in calibration while the same-budget J pick reliably beats it on bridge utility."
```

## Hypotheses under test and design

Directional evidence predicts a gain under both maps and a positive downstream bridge. Token preference predicts map dependence or apparent success confined to the unpaired reading. Narrow discourse skill predicts a repeatable order ranking with little or negative gain on the bridge tasks.

- **Manipulated variables.** Intact allocation, order, answer-token map, and context length. Hold weights and cache/pruning settings together as archived for each configuration. Hold prompt wording, source bundles, tokenizer, cache implementation, and device type fixed across configurations.
- **Strongest simple baseline.** Lower measured \(J\) on the identical arm set, with zero additional fitting for either metric. Exclude `knapsack`, `grid`, and `knapJ` from metric selection and rows without finite positive \(J\). Freeze the manifest using architecture and exact cap checks, deduplicate identical allocations within budget, and record exclusions before scoring. Retain the five original arms at each target as a nested reporting subset when feasible.
- **Data and prompt.** Hash-deduplicate UltraChat text and order it by a salted hash with seed 95. Select the first two nonempty paragraphs of the first eligible assistant turn in each anchor conversation. Freeze 128 anchors with disjoint distractor conversations drawn from the same non-verdict corpus. Place the passages in marked slots and ask “Are these two passages in their original order?” Swap only slot contents. In the long arm, append identical distractor text between the marked passages and query, targeting 12,000–14,000 tokens total in both presentations. Enforce a 16,384-token limit. The short arm uses the same anchor and no distractors. Report source offsets, document hashes, and lengths. Use fp16 reference precision independently of candidate eligibility and log the actual reference dtype.
- **Readability and cost check.** After the one-item pass, use the first 32 frozen bundles on FP16 and `s0le` at indices 0, 3, and 6. Stop as HOLD if long-arm FP16 \(M\) is below 0.55 or above 0.97. Otherwise use the fixed 128 bundles, reusing pilot measurements from the same configuration and prompts. Never stop an individual candidate based on its score.
- **Known answers.** Constant logit gap gives 0.5 for either map. A correctly oriented oracle gives 1, and reversing its recorded labels gives 0. Check answer-token IDs at the exact prompt boundary, cache use on decode, consent of both presentations to the token cap, scorer alignment, and architecture and byte accounting. Abort on a failed integrity check.

## Metrics

- **Primary.** Compute the archived eight-family macro with equal family weights and archived within-family task weights. Per budget and task use the item intersection across eligible arms. Concordance gives half credit for a tie in either ranking. Pool within-budget pairs at equal pair weight, and subtract concordance under \(J\). Recompute the two original target-stratum \(J\) values on their common-item intersections and show differences from the draft’s archival 7/10 and 5/10 readings.
- **Uncertainty.** Run 10,000 paired bootstrap draws with seed 95. Resample document bundles jointly across configurations, lengths and maps. Separately resample underlying verdict-question clusters jointly wherever questions repeat across arms, tasks or budgets, preserving task and family weights. Recompute rankings each draw. Keep the eligible configuration panel fixed. Report one-sided 95% bounds for the registered pooled gain and bridge gain, raw pair counts and map-specific results. Report baseline zero for the baseline-centered prediction fields.
- **Bridge.** Compute per-task within-budget concordance and average the gains over \(J\) for `json_kv` exact copying and `qasper` document question answering with equal task weights. Report those tasks individually alongside TREC coarse question classification and Banking77 intent classification. Also report every archived task at each tested budget. For discordant downstream pairs, report generated lengths, exact-copy suffix errors after correct prefixes, and bare abstentions using stored outputs. Report available verdict logits and their coverage, without treating first-token logits as measurements of suffix margins. Publish the actual calibration logits and both map contrasts.
- **FP16 failure signature.** Compare long-arm \(M\) with FP16 by a paired document bootstrap for every eligible candidate. Compare each candidate's two-task average verdict utility with the same-budget \(J\) pick by a paired verdict bootstrap. Set `fp16_reversal_detected` to 1 only if a candidate is above FP16 on \(M\) and below the \(J\) pick on bridge utility, with one-sided lower bounds for both differences after Bonferroni correction across the two tests per candidate. Set it to 0 otherwise on a valid completed run. FP16 serves as a calibration control. The archived compressed arms supply the downstream comparison.
- **Secondary.** Report short-arm concordance, label-map and unpaired single-presentation scores, ties, selected-arm macro differences, candidate-set oracle ceilings relative to the \(J\) pick, and remaining gaps to the external baselines where comparable. Report all other budgets as unmeasured.

## Decision rule

| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| All win rows pass and no kill row passes | The fixed-panel ordering and bridge justify prospective evaluation. | Record the audited result when available. Keep transfer hypothesized. | A, then P for a fresh-pool test |
| Any kill row passes on a valid run | The scoped ranking threshold or mechanism prediction failed. | Propose refuted for the historical-panel claim after audit. | A |
| Readability gate fails, or neither decision is reached | The score lacks resolution on these prompts, or the panel cannot separate the predictions. | Retain hypothesized and report the limiting measurement. | A |
| An input, scorer join, integrity check, or cost projection fails | The planned comparison is infeasible as registered. | No status change. | D |

## Budget

- Max GPU-hours: 16 L40S GPU-hours, including model loading, the one-item run, and the readability check. This is a cap, with no measured runtime yet. Extrapolate short and long prompt rates and per-configuration loading overhead from the pilot. Return for redesign if the full registered run would exceed the cap.
- Max wall-clock: 16 active hours on one GPU, plus scheduling delay. Verdict joins and resampling run on CPU.

## Pseudocode

```text
verify archive inputs, freeze eligible architectures, and compute historical oracle ceilings
build and hash the fixed short and long prompt manifest
check one real bundle and synthetic sign controls
score the 32-bundle pilot on the reference and three compressed arms
if the readability gate fails, record HOLD
if projected cost exceeds the cap, return for redesign
score all frozen bundles and lock document-level results
join the common archived verdict items and measured J
compute concordance, bridge, reference diagnostics, and uncertainty
write prediction metrics, per-task outcomes, output types, and cost
```
~~~

~~~brief
**What changed.** The gate review expanded the passage-order proposal into a long-context test with a direct check on the copying and question-answering failures it aims to predict.

**Question.** Can judgments about the original order of ordinary passages help select a compressed model under a hard memory cap?

**Result.** Ask the model about both passage orders and exchange the answer labels. Compare that score with the existing prose-divergence metric on up to 25 eligible archived configurations. The longer prompts put distractors between the passages and the question so the model must retain the evidence.

**Why we think so.** Verified papers show that sentence order is a usable learning and prediction task. The link to compression quality is reasoning only. Earlier project results show that a related continuation score ranked configurations poorly, so the test explicitly checks for that failure pattern.

**What would prove it wrong.** Reject the proposal if the archival data rule out a five-percentage-point gain in correctly ordered configuration pairs, or if the score reliably ranks the copying and question-answering tasks worse than the existing metric.

**Disagreements.** The review proposed rejecting any compressed model score above the 16-bit reference. The final design requires a concurrent downstream loss before treating that pattern as a failure.

**Next.** Run the readability and timing check, then the complete archival test within 16 graphics-processing-unit hours. We do not know yet whether a successful result would transfer to fresh configurations.
~~~

~~~research-md
# Can passage-order decisions rank compressed models?

## Problem

C-0115 (finding a benchmark-free measure of decision quality) asks how to select weight precision, key and value cache precision, and pruning under a hard memory cap. The existing metric measures how closely compressed models reproduce predictions from a 16-bit floating-point reference on prose. The selection goal is to choose the allocation that gives more correct answers on downstream tasks.

## What is established

The verified ALBERT paper reports a benefit from training on inter-sentence coherence. A verified pairwise sentence-ordering paper shows that models can learn to predict the relative order of sentences. Neither evaluates the proposed use in compression search.

E-0023 (the memory-corrected grid comparison) is the project’s audited comparator evidence. The corrected grid and knapsack tied at the two target caps of 5.155 and 5.762 gibibytes. A future adoption trial needs to beat those baselines under the same caps.

## Current hypotheses

C-0121 (passage-order evidence predicts allocation rank) is hypothesized. Ask whether two passages appear in their original order. Compare the strength of the affirmative answer between presentations and exchange the answer labels. A constant answer preference cancels. The proposed mechanism is that compression can also erase context-dependent evidence needed to copy an exact answer or answer a question about a document. That link has yet to be tested.

The archived test compares the order score with the existing prose-divergence metric. A positive result requires a better pooled ranking, positive gains at both target caps and under both answer-label maps, and a gain on exact copying and document question answering. The main rivals are input-dependent answer preferences and a real order-recognition ability that has little bearing on downstream decisions.

## Tried and dropped

G-0082 (crossed-context continuation assignment) ranked the historical configurations worse than the existing metric. Some compressed models also scored above the 16-bit reference while assigning lower probability to the correct continuation. The new experiment checks for the analogous failure of a higher order score accompanying worse downstream utility. Earlier tests of answer agreement under answer-preserving shuffles also failed to supply the required ranking.

## Open questions and next step

We do not know whether the order question is readable after a long distractor passage. The cheapest check uses 32 bundles on the reference and three compressed configurations. A readable result proceeds to 128 bundles and up to 25 archived configurations within a 16 graphics-processing-unit-hour cap. An archival win would justify testing fresh configurations and fresh benchmark questions. It would leave deployment gains and transfer across models and lengths open.
~~~

The next stage should analyze the queued comparison before advancing the metric to a fresh pool. The readout can reject an insufficient archival gain or show which part of the proposed downstream link needs revision. [INFER]

```vote
next: A
focus: [C-0121]
reason: "Analyze C-0121, the passage-order ranking hypothesis, against measured prose divergence and the archived copying and document question-answering results."
est_cost_gpu_h: 16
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
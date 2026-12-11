For C-0115 (whether a benchmark-free measure can rank compressed models by the decisions they get right), I propose testing whether a model can distinguish the original order of two passages from their reversal. The two prompts contain exactly the same words, but reversing the passages changes the correct answer. This gives us a calibration target independent of both benchmark labels and the 16-bit reference model. [INFER]

I would fund a small rejection test. Among the five eligible historical configurations, even a selector given the benchmark answers could improve on the existing search pick by only **0.27 macro points at 5.155 GiB and 0.15 at 5.762 GiB**. The archive can expose a bad ranking, but a successful ranking there would justify only a fresh-pool trial. [OBS:/login2-data/leesangjun/out/actquant/cpu/ptrust_1686457.out]

## Analysis

The existing metric \(J\) averages Jensen–Shannon divergence from the 16-bit model on prose. It measures how much compression changes a prediction, including changes that lead to a correct answer. In the project’s archived Qwen3-8B comparison at 5.762 GiB, both configurations achieved first-token top-1 accuracy of 1.000 on the reported in-context-learning reading, yet one answered 38 items correctly that the other missed, and the reverse occurred on five items. That discrepancy motivates testing an observable with a known **direction** of correctness. It does not identify passage order as the right observable. [OBS:CHARTER.md]

**Proposed mechanism.** Take two successive passages \(u,v\) from an ordinary document. Ask whether the passages are in their original order, once with \(u,v\) and once with \(v,u\). Let \(d_c(x)\) be the logit for “yes” minus the logit for “no” under intact compression configuration \(c\). Define

\[
s_c(u,v)=\tfrac12[d_c(u,v)-d_c(v,u)],\qquad
M_c=\Pr(s_c>0)+\tfrac12\Pr(s_c=0).
\]

If \(d_c(u,v)=b_c+e_c(u,v)\), any constant preference \(b_c\) for answering “yes” cancels exactly. Compression of weights, keys, values or retained channels can still change the sign of the order-dependent evidence. The research hypothesis is that configurations preserving that sign more often also preserve useful distinctions on independently scored tasks. Cancellation is algebraic. Transfer to benchmark decisions is speculative. [INFER] [SPEC]

| Ranked explanation | Distinguishing prediction | What would count against it | Prior assessment |
|---|---|---|---|
| **1. Compression damages directional evidence.** The paired order score measures a transferable decision error. | Its ranking beats \(J\) within **both** target budgets, including after exchanging the output labels. | It reproducibly orders configurations worse than \(J\) at either target, or exchanging the output labels reverses the apparent advantage. | Low to moderate. The target has an external answer and a bias-cancelling contrast, but many previously tested, mathematically plausible readings failed. [INFER] |
| **2. Answer-token preference creates the apparent signal.** Compression changes willingness to emit a particular answer token. | A fixed-label, single-presentation score appears informative, but the advantage disappears when answer labels and presentation order are counterbalanced. | The advantage survives both label maps and is visible in paired logit signs. | Plausible for an explicit yes/no prompt. A constant offset cancels by construction, while input-dependent label preferences can survive. [INFER] |
| **3. Passage order is measurable but too narrow.** Allocations can preserve discourse coherence while damaging exact copying, classification or generation. | Calibration rank replicates across source documents and label maps, yet fails against \(J\) on benchmark ordering. | A locked rank improves on \(J\) at both budgets on the historical screen and subsequently improves fresh six-task decisions in a new pool. | Substantial. The project has already observed trade-offs between recall, question answering and code generation at fixed memory. [OBS:CHARTER.md] |

The **highest-information measurement per GPU-hour** is the difference in correct within-budget pair orderings between \(M\) and measured \(J\), using the same intact configurations and stored benchmark outputs. There are ten configuration pairs per target budget. From the archived table, \(J\) gets seven right at 5.155 GiB and five at 5.762 GiB. Thus a better rank is observable even though little historical top-pick gain is available. The ten pairs share five models and must never be counted as ten independent replicates. [OBS:/login2-data/leesangjun/out/actquant/cpu/ptrust_1686457.out] [INFER]

**Closest prior work and project attempts.** *ALBERT: A Lite BERT for Self-supervised Learning of Language Representations* used inter-sentence coherence as a self-supervised training signal. *Local and Global Context-Based Pairwise Models for Sentence Ordering* studied prediction of relative sentence order. Neither paper establishes that the change in a frozen model’s answer under reversal ranks joint weight, cache and pruning allocations. The proposed contribution is that specific prediction and its test against \(J\). [FACT:arXiv:1909.11942] [FACT:arXiv:2110.04291] [ALBERT](https://arxiv.org/abs/1909.11942) · [Pairwise sentence ordering](https://arxiv.org/abs/2110.04291)

The nearest internal attempts are the rejected shuffle-agreement metric and the rejected crossed-context continuation score. Shuffle agreement rewards returning the same answer after an answer-preserving change. Here a constant answer earns exactly one half, and the intervention changes the truth of the question. Crossed-context assignment scored continuation compatibility. Here both presentations use the same two passages and the measured output is an explicit binary order decision. Neither failed objective is being revived. The strongest objection survives both distinctions: discourse-order recognition could transfer poorly even when measured perfectly. [OBS:knowledge/graveyard.jsonl] [INFER]

## Open questions

- **Can the score resolve configurations near the search frontier?** A reproducible calibration tie is informative. The cheapest check is to collect both label maps in the same calibration run and retain ties, with no fitted margins. [INFER]
- **Does a better ranking change the selected model?** The historical oracle still trails the unchanged knapsack by 1.01 and 0.92 macro points at the two target budgets. A rank win earns a prospective test on a fresh structured pool. E-0023 (the memory-corrected grid comparison) supplies the appropriate grid comparator for that later test. [OBS:CHARTER.md] [OBS:process/directives.md]
- **How much does item sampling affect the ranking?** The shortlist has one stored verdict run per configuration. Resampling questions can measure item uncertainty conditional on those configurations. It cannot establish transfer across candidate pools, models or context lengths. [INFER]

## Ranked shortlist

1. **Test the paired passage-order metric against \(J\).** It has an independently known direction, a zero-parameter score, an explicit label-bias control and an inexpensive historical falsifier. [INFER]
2. **Keep answer-token preference and task specificity as rivals in the same test.** They predict different combinations of calibration reproducibility and benchmark ordering. Neither warrants a separate search method or GPU ticket. [INFER]

## Knowledge updates

```claims-jsonl
{"op":"add","id":"C-0118","kind":"hypothesis","title":"Directional discourse evidence predicts allocation rank","statement":"Among intact, memory-feasible Qwen3-8B allocations, the fraction of ordinary passage pairs for which the original order elicits stronger affirmative evidence than the reversal ranks configurations by benchmark utility better than prose divergence from the 16-bit model at both target budgets.","status":"hypothesized","evidence":[],"parents":["C-0115"],"predictions":["On five eligible allocations per budget, the counterbalanced passage-order score gains at least one correctly ordered pair out of ten over measured J at both 5.155 and 5.762 GiB, with positive simultaneous lower bounds on the gains."],"falsified_by":"A simultaneous upper bound below zero for the passage-order score's concordance gain over measured J at either target budget refutes the two-budget ranking prediction on the registered pool.","if_true":"Compression researchers could screen mixed-precision candidates by a reference-free test with document-derived answers before committing to costly downstream evaluations.","source":"A"}
```

```refs-jsonl
{"id":"arXiv:1909.11942","title":"ALBERT: A Lite BERT for Self-supervised Learning of Language Representations"}
{"id":"arXiv:2110.04291","title":"Local and Global Context-Based Pairwise Models for Sentence Ordering"}
```

```searches-jsonl
{"query":"site:arxiv.org sentence ordering coherence discriminating original order swapped sentences ALBERT sentence order prediction","where":"web","purpose":"Find prior work on the order decision and distinguish the prior task from its proposed use in compression search.","found":[{"id":"arXiv:2110.04291","title":"Local and Global Context-Based Pairwise Models for Sentence Ordering","relevance":"high","note":"Studies pairwise order prediction using contextual encoders and decoding strategies."},{"id":"arXiv:2109.02247","title":"STaCK: Sentence Ordering with Temporal Commonsense Knowledge","relevance":"partial","note":"Studies restoration of sentence order using temporal commonsense."},{"id":"arXiv:2104.07064","title":"Is Everything in Order? A Simple Way to Order Sentences","relevance":"partial","note":"Uses sentence markers for generation of a predicted order."},{"id":"arXiv:2108.10986","title":"Using BERT Encoding and Sentence-Level Language Model for Sentence Ordering","relevance":"partial","note":"Studies sentence ordering rather than evaluation of mixed-precision allocations."}],"conclusion":"Passage ordering is an established task. This search supplied no evidence that its paired decision score ranks joint compression allocations."}
{"query":"https://arxiv.org/abs/1909.11942","where":"arXiv","purpose":"Verify the title and scope of the inter-sentence coherence pretraining precedent.","found":[{"id":"arXiv:1909.11942","title":"ALBERT: A Lite BERT for Self-supervised Learning of Language Representations","relevance":"high","note":"Reports a self-supervised inter-sentence coherence objective for pretraining."}],"conclusion":"The source supports the calibration-task precedent and supplies no compression-ranking result."}
```

~~~prereg
# Preregistration — Can passage-order decisions reject a worse compression allocation?

**In plain words.** Ask ten already-benchmarked compressed models which of two passage presentations is in the original order. Freeze their rankings before joining benchmark scores. A consistent loss to the existing search metric ends this candidate cheaply. A win qualifies the metric for a new-pool trial.

- Type: discriminative
- Target claims: C-0118
- Code change: small
- Depends on: none
- Size: Five intact configurations in each of two fixed budget strata, one stored verdict run per configuration, ten dependent pairs per stratum. Use 256 distinct calibration conversations, one passage pair per conversation, one deterministic manifest, two presentations and two label maps. For a bounded document score in [0,1], the worst-case standard error of one model mean is 3.125 percentage points. The paired error between models must be estimated from shared documents. One additional correctly ordered pair changes fixed-panel concordance by ten percentage points. There is no empirical calibration-noise estimate for this new observable. The design can reject a pronounced failure and can return HOLD for a one-pair difference.
- Inputs: Under `/login2-data/leesangjun/SJ/actquant/search`, use `data_local/ultrachat/test_sft.parquet`, `config/qwen3.json`, `save/rule/panel_rows.json`, `save/tail/Qwen3-8B_verdict.jsonl`, `save/awq_table/Qwen3-8B_w234_g128_pileval128x512_asym_bf16/`, and the repository model/evaluator, quantization and utility code. The five directories in `panel_rows.json` named `s0le`, `rjsd`, `sgap`, `genome`, `cpf` each contain `archs.csv`, `m_helmet50_a100/`, and `m_lb16k_a100/`. Use indices 3 and 6 only. The model and tokenizer are in `/data-store1/leesangjun/SSD/huggingface/Qwen/Qwen3-8B/`. The wrapper is `/login2-data/leesangjun/sbatch/actquant/cpu_job.sh`. The two wheels in the command below exist under the host directory `/login2-data/leesangjun/SJ/wheels/`. Use the container mounts for the model and wheels. These host inputs were listed during design.
- Start from: `tests/rloop/e0011_proj_v3.py` for table-backed model construction and the genuine cache prefill/decode path. Supply the calibration text directly, disable its unrelated default dataset initialization, and remove its FP16, knapsack and synthetic-manifest branches. Reuse the task definitions and item-score reader in `tests/analysis/verdict_len.py`. Implement the new entry point at `tests/rloop/t17_passage_order.py`.
- One-item command: `bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/t17_passage_order.py --one-item --arm s0le --budget 5.155 --seed 95"`
- Expected fields: `document_hash`, `source_offsets`, `arch_hash`, `budget_bytes`, `memory_bytes`, `label_map`, `presentation`, `prompt_hash`, `context_tokens`, `label_token_ids`, `label_logits`, `generated_token`, `signed_contrast`, `paired_score`. One-item mode builds its manifest from the parquet file and exercises all four presentations on one real conversation.
- Question: Does the paired passage-order metric improve within-budget decision concordance over measured J at both Qwen3-8B target budgets?

## Machine-readable predictions

```predictions
- claim: C-0118
  role: win
  metric: min_concordance_gain
  group: passage_order
  vs: measured_J
  direction: above
  threshold: 0.099
  why: "At least one additional pair out of ten must be correctly ordered at each budget."
- claim: C-0118
  role: win
  metric: min_simultaneous_lower_gain
  group: passage_order
  vs: measured_J
  direction: above
  threshold: 0
  why: "The gain must survive joint uncertainty from calibration conversations and verdict questions."
- claim: C-0118
  role: kill
  metric: min_simultaneous_upper_gain
  group: passage_order
  vs: measured_J
  direction: below
  threshold: 0
  why: "A reproducible loss to J at either budget falsifies the two-budget prediction."
```

## Hypotheses under test and design

Directional evidence predicts improved paired concordance under both label maps. A response-token artifact predicts a gain concentrated in one map or one presentation. A narrow discourse skill predicts reproducible calibration ordering with little or negative benchmark benefit.

Manipulate only the intact allocation, passage order and answer map. Use the same documents, tokenizer, prompts, cache path, model, device type and context limit for every arm. Both metrics rank precisely the same configurations. Neither receives tuning trials or verdict labels. J uses its existing measurement on every candidate. Report the marginal cost of the new metric separately.

Deduplicate UltraChat conversations by text hash. Take the first assistant turn with at least two nonempty paragraphs separated by a blank line. Use its first two paragraphs in full. Exclude pairs that are identical or exceed the 16,384-token limit in any presentation. Order eligible conversation hashes by SHA-256 of seed 95 concatenated with the hash and take the first 256. Publish all exclusions, passage lengths and hashes before inference. These natural passages may be short. Deployment-length transfer is outside this screen.

Use the fixed question “Are these two passages in their original order?” with answer instructions first mapping yes/no to A/B, then B/A. Validate the exact single-token answer IDs at the common answer prefix. For each map, orient the two logits toward “yes,” compute the signed contrast and score its sign, with half credit for ties. Average the two map scores within each conversation, then average conversations equally. Never remove ambiguous or wrongly answered items after inference. Freeze scores, ties, memory accounting and manifest hashes before the verdict join.

Known answers: a predictor emitting a constant logit gap must score exactly 0.5 under arbitrarily large label bias. An oracle assigning the larger affirmative gap to the original presentation must score 1 under either map. Reversing the recorded truth must give 0. Verify exact byte-cap feasibility and matching architecture hashes. A failed check invalidates the result.

## Metrics and inference

Primary: concordance with the archived eight-family benchmark macro over all ten unordered pairs per budget. Half credit for a tied prediction or tied verdict. Compare with lower measured J. Compute each task on the common item intersection across all five arms, then reproduce the archived task-within-family and equal-family weighting. Report any change from the archival 7/10 and 5/10 J readings caused by using the common intersection.

Bootstrap 10,000 times with seed 95. Resample calibration conversations jointly across all arms and maps. Independently resample verdict question clusters jointly across arms and budgets, preserving shared questions across tasks and task weights. Recompute both complete rankings on each draw. Use two-sided 97.5% marginal percentile intervals per budget for a Bonferroni simultaneous 95% pair of intervals. Report the exact finite-panel ranks and bootstrap sign frequencies because ties make the uncertainty discrete. In `metrics.json`, report the minimum across budgets of the point gain, lower endpoint and upper endpoint. Use zero for `measured_J` on these three baseline-centered metrics.

Secondary: actual selected-arm macro difference from the J pick, every task score at each tested budget, generated lengths and output types on discordant items, raw label logits, fraction of ties, both label-map rankings and the unpaired single-presentation control. Publish the common-item counts. If a label map reverses the sign of the concordance advantage at either target, flag the directional interpretation as unresolved even if the numerical screen passes. Mark the other eight charter budgets unmeasured.

## Decision rule

| Outcome | Interpretation | Claim status proposed at review | Next stage |
|---|---|---|---|
| Both win rows pass, sanity checks pass and both maps retain the direction | The metric merits a prospective selection trial | Retain as hypothesized for transfer, record the fixed-panel observation | A, then P for fresh-pool evaluation |
| Kill row passes with valid inputs | The stated two-budget ranking prediction failed on its first pool | Propose refuted for the scoped claim | A |
| Otherwise, including map disagreement | The screen cannot discriminate transfer from noise or token preference | Retain as hypothesized without promotion | A |
| A sanity check, common-item join or architecture check fails | The comparison cannot answer the question | No status change | D |

## Budget

Max GPU-hours: 8 L40S GPU-hours total, including the one-item check. Max active wall-clock: 8 hours plus queue delay. Record warm-up, model loading, number of forward passes and elapsed GPU time. Project full cost from the smoke run before submission. If it exceeds the cap, return for redesign without dropping documents or candidates. Stored verdict processing uses CPU only.

## Pseudocode

```text
verify inputs, single-token labels, synthetic controls and exact memory
freeze five architectures per budget and one shared conversation manifest
for each intact architecture:
    run both passage orders under both label maps for every conversation
    freeze the metric score and its document-level contributions
join archived item scores and measured J after the calibration lock
compute paired concordance, selected-arm utility and clustered intervals
write predictions, per-task results, output diagnostics and resource use
```
~~~

~~~brief
**What changed.** We identified a benchmark-free decision with a known answer and calculated how much a better metric could gain on the available models.

**Question.** Can a compressed model’s ability to recognize the original order of two passages predict which memory allocation will perform better?

**Result.** The proposed test presents both passage orders and exchanges the answer labels. A model that always favors the same answer gets half credit. The test compares five intact configurations at each of 5.155 and 5.762 GiB against the existing prose-divergence metric.

**Why we think so.** A verified paper established passage order as a learning signal. Its use in ranking compressed models is reasoning only. On historical benchmark items, even a perfect selector among these five models could gain only 0.27 and 0.15 macro points over the current pick. The archive is more informative for rejecting bad rankings than for demonstrating a deployment gain.

**What would prove it wrong.** A reproducibly worse ranking than the existing metric at either budget would refute the proposed two-budget advantage.

**Disagreements.** None recorded. Independent gate review is pending.

**Next.** Run the rejection test on 256 calibration conversations for at most 8 graphics-processing-unit hours. We do not know yet whether a successful ranking would transfer to fresh candidates.
~~~

~~~research-md
# Can passage-order decisions rank compressed models?

## Problem

C-0115 (finding a benchmark-free measure of decision quality) asks how to choose weight precision, key/value cache precision and pruning jointly under a hard memory cap. The current search measures how closely a compressed model reproduces a 16-bit model’s predictions on prose. The quantity a user cares about is whether the chosen model gives the right answer.

## What is established

The verified ALBERT paper reports that learning inter-sentence coherence helped on downstream tasks with multiple sentences. That gives us a precedent for deriving a calibration answer from ordinary text. It supplies no evidence that passage-order recognition can select a compression allocation.

On the project’s historical five-configuration panel, a selector given the benchmark answers could improve on the existing search pick by at most 0.27 macro points at 5.155 GiB and 0.15 at 5.762 GiB. These are descriptive ceilings from stored outcomes for one model and candidate pool. The project’s measured knapsack comparator exceeds even those best eligible configurations. E-0023 (the comparison after correcting grid memory use) also found that the corrected grid and knapsack tied at the two target budgets. An eventual adoption trial must compare against both.

## Current hypotheses

C-0118 (directional discourse evidence predicts allocation rank) is hypothesized. Take two successive passages and ask whether they appear in their original order. Run the question on both orders and exchange the answer labels. Score whether the original presentation produces stronger affirmative evidence. A constant preference for one output token cancels. We do not know whether compression that preserves this distinction also preserves decisions in retrieval, classification or generation.

Two outcomes would explain a misleading result. If the apparent gain reverses when the answer labels are exchanged, token preference remains a plausible explanation. If the ranking replicates across labels and documents but loses on benchmark questions, the calibration task measures a skill too narrow for selection.

## Tried and dropped

Earlier experiments measured agreement after answer-preserving shuffles, error projected onto likely answer directions, and continuation compatibility under exchanged contexts. None supplied the required allocation ranking. The new test asks a question whose correct answer changes under reversal. Its unresolved weakness is transfer from that particular decision to the tasks users score.

## Open questions and next step

The first test compares five configurations per budget on 256 ordinary conversations. A reproducibly worse ordering than the existing metric at either budget would end the hypothesis. A better ordering at both budgets would justify a prospective trial with fresh configurations and fresh six-task verdict items. Even a successful historical test would leave open whether the method beats corrected grid and knapsack, works at other budgets, or transfers to another model or context length.
~~~

```threads
threads:
  - problem: C-0115
    key_hypothesis: C-0118
    key_solution: null
    why: "Passage reversal supplies a benchmark-independent correct decision and lets one inexpensive test distinguish a ranking gain from answer-token preference."
```

The fixed-panel ranking has measurable headroom, while the historical top-pick gain is too small to justify an adoption trial. Analyze the registered comparison before generating another metric. [INFER]

```vote
next: A
focus: [C-0118]
reason: "Test C-0118, the passage-order ranking hypothesis, against measured prose divergence at both memory caps before spending on fresh configurations."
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
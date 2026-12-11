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

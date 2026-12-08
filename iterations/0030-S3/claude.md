Status: I've read the charter, directives, focus claims and graveyard; now writing the S3 answer.

# S3: Competing hypotheses for C-0037 (memory miscounting) and C-0043 (compressed keys collide in retrieval)

## Summary
The focus asks why the knapsack baseline beats `s0le` (the project's prose-fidelity J-search pick) at 5.155 and 5.762 GiB on Qwen3-8B 16K. It asks two specific questions: whether memory accounting is part of the gap (C-0037), and whether retrieval failures come from keys becoming indistinguishable (C-0043). I propose six mechanistically distinct hypotheses. Two are "boring": a byte-accounting error, and json_kv (the synthetic key–value retrieval task) not mattering at the target budgets. Four are retrieval-failure mechanisms that predict different *types* of wrong answer. The best measurement per GPU-hour is a 0-GPU classification of the stored json_kv wrong answers at all four budgets by error type, run alongside a 0-GPU byte recount. One uncertainty matters most: the archived per-task tests found no significant json_kv effect at either target. The only Holm-surviving effects there were TREC fine at 5.155, and TREC coarse, samsum and multi_news at 5.762 [OBS:context/LEDGER.md]. Retrieval mechanisms may therefore explain the 4.548 trade (json_kv +19 for the knapsack) better than the target-budget wins [INFER]. I did no literature search this session, so I give no citations.

## Hypotheses

### H1 — Memory miscounting (boring; this is C-0037)
1. **Mechanism.** The reported bytes for some configurations differ from the true deployed bytes. Possible causes are omitted scales/zero points, group-size overhead in the KV cache, or ThinK-pruning masks and channel indices that are not counted. An arm that "fits" may then really overspend, and the equal-memory comparison is unfair.
2. **Unique prediction.** An independent byte recount moves at least one compared configuration by more than 0.5 % of the budget. Either it crosses `memory ≤ b`, or the memory ordering of knapsack vs `s0le` flips. No other hypothesis predicts any change in bytes.
3. **Falsifier.** Every archived configuration at both targets recounts within 0.5 % and no eligibility status changes.
4. **Evidence.** For: the historical picker allowed 0.5 % overspend before the Nov 23 rule [OBS:context/LEDGER.md]. An attention hybrid overspent by 0.020 GiB at 4.548 [OBS:knowledge/graveyard.jsonl G-0143]. Every historical 128K pick overspent [OBS:CHARTER.md §6]. So accounting slips have happened before. Against: the stage-1 memory model fits with R² = 0.99998 [OBS:knowledge/graveyard.jsonl G-0118]. That shows internal consistency, not agreement with an independent formula [INFER].
5. **Prior: low–medium.** Past overspends show the risk is real. But it would take a large, systematic error to explain a gap of about +1 macro point.
6. **If true:** comparisons need a single audited cost model. This is a fix to the evaluation, not a new metric.

### H2 — Key collision / addressing failure (C-0043)
1. **Mechanism.** W, K-cache or pruning error shrinks the query–key margin between the queried key and a similar distractor key. Attention then reads the wrong *record*, i.e. the key occurrence at a fixed position.
2. **Unique prediction.** In wrong answers, the model returns the payload of *another existing record*. The error rate rises as the edit distance between the two keys falls. When payloads are exchanged, the error follows the physical record, not the payload string or the position.
3. **Falsifier.** After payload exchange with counterbalanced positions, errors follow the payload or the position. Or the excess other-record rate for the worse arm has an upper bound near zero.
4. **Evidence.** For: the knapsack gains 19 points on json_kv at 4.548 [OBS:context/LEDGER.md]. Against/complicating: earlier synthetic key–value retrieval *metrics* (KVR, AFR, EVR) failed as selectors [OBS:knowledge/graveyard.jsonl G-0065, G-0073, G-0083]. That limits how useful collision is as a metric, not whether it is a valid mechanism [INFER]. The observed json_kv failure type is "suffix copy errors" [OBS:CHARTER.md §6]. That fits H4 better than H2 [INFER].
5. **Prior: low–medium.** The documented failure type points elsewhere.
6. **If true:** opens metrics based on key-margin geometry, i.e. the query–key separation of near-duplicate keys under compression.

### H3 — Obsolete-value / recency failure (related to parked-adjacent C-0044)
1. **Mechanism.** Addressing works, but compression weakens the positional/recency signal. The model can no longer choose the latest of several occurrences of the *same* key.
2. **Unique prediction.** Errors return the *superseded* value of the queried key. Reversing the update order moves the error to the other payload. Keys that are never updated stay correct.
3. **Falsifier.** A fixed payload preference across both orders, or unchanged keys failing at the same rate.
4. **Evidence.** No direct evidence. The json_kv generator may not contain duplicated keys at all; whether it does is unknown. The cheapest check is to grep the stored prompts [SPEC].
5. **Prior: low.** It needs a feature that the verdict task may lack.
6. **If true:** opens metrics based on the order sensitivity of attention.

### H4 — Value-readout / copy corruption
1. **Mechanism.** The right record is attended, but V-cache or MLP error corrupts the *copy* of a long payload token by token. The output is a near-miss of the gold payload, such as a wrong suffix.
2. **Unique prediction.** Wrong answers share a correct prefix with the gold payload and diverge later. Their edit distance to gold is much smaller than to any other record's payload. Teacher-forced gold-span log-prob degrades mainly at late span positions.
3. **Falsifier.** Wrong answers are no closer to gold than to other records' payloads, or the per-position degradation of gold-span log-prob is flat.
4. **Evidence.** For: "json_kv suffix copy errors" [OBS:CHARTER.md §6]. At 4.548, 69/178 json_kv items had the correct first token as top-1 and still failed [OBS:context/LEDGER.md]. The swap data put V-only at −5.92 and MLP at −8.74 gold-span log-prob vs `s0le` −6.06 [OBS:knowledge/graveyard.jsonl G-0143]. That data is forbidden for new ablations but usable as historical context.
5. **Prior: medium–high** for json_kv, given the documented failure type.
6. **If true:** opens metrics based on span-level copy fidelity, measured by the model's own copy consistency on non-verdict text.

### H5 — Position-dependent attenuation
1. **Mechanism.** KV quantization and especially ThinK channel pruning remove low-frequency RoPE channels that long-range attention relies on. Retrieval then degrades with *distance* from the query, whatever the key similarity.
2. **Unique prediction.** Under counterbalanced positions, error rate is a function of record–query distance. Errors follow the position after payload exchange. Errors may be "unanswerable" or the nearest record rather than the most similar key.
3. **Falsifier.** Error rate is flat in distance within paired CI.
4. **Evidence.** Qwen3 shows recall losses at 32K and Llama's lead grows from 16K to 64K, so length effects exist [OBS:CHARTER.md §6]. Length-law proposals were closed with mixed results [OBS:knowledge/graveyard.jsonl G-0128]. The knapsack's 60/178 bare "unanswerable" outputs on qasper are a possibly related abstention signature [SPEC].
5. **Prior: medium.**
6. **If true:** opens metrics based on per-distance attention-mass retention.

### H6 — Retrieval is irrelevant at the targets (boring: task contribution / variance)
1. **Mechanism.** At 5.155 and 5.762 the json_kv contrast is inside paired noise. The target-budget gap is carried by TREC and summarization families, so no retrieval mechanism explains it.
2. **Unique prediction.** The paired 95 % CI of the knapsack-minus-`s0le` json_kv contribution covers zero at both targets. Error-type counts in the two arms are statistically indistinguishable there.
3. **Falsifier.** A resolved positive json_kv contribution at either target.
4. **Evidence.** For: the Holm survivors at the targets did not include json_kv [OBS:context/LEDGER.md G-0141 row].
5. **Prior: medium–high.**
6. **If true:** retrieval mechanisms are scoped to 4.548. Work at the targets should go to the classification-decision threads (T01, T02, T09, T10).

## Discrimination table

The measurements are:
- **M1:** independent byte recount (0 GPU, CPU only).
- **M2:** error-type classification of the stored json_kv generations at all four budgets: other-record payload, near-miss of gold, superseded value, "unanswerable", plus per-item record–query distance (0 GPU).
- **M3:** paired json_kv contribution CI at the targets (0 GPU).
- **M4:** synthetic two-key probe with payload exchange, key-similarity sweep and position counterbalance (about 3–5 L40S GPU-h, unmeasured).
- **M5:** teacher-forced gold-span log-prob by span position (about 2 L40S GPU-h, or 0 if the stored logit passes cover it).

| Hypothesis | M1 recount | M2 archived error types | M3 target json_kv CI | M4 synthetic probe | M5 per-position log-prob |
|---|---|---|---|---|---|
| H1 miscount | >0.5 % shift / eligibility change | no prediction | no prediction | no prediction | no prediction |
| H2 collision | no change | other-record payloads dominate excess errors | positive at ≥1 target | errors follow the record; rise with key similarity | flat or early drop |
| H3 obsolete value | no change | superseded values (needs duplicate keys) | positive | errors follow update order | no prediction |
| H4 copy corruption | no change | near-miss of gold, correct prefix | positive | errors are not another payload; independent of similarity and position | late-position decay |
| H5 positional | no change | error rate rises with distance; abstentions | positive | errors follow position | uniform drop growing with distance |
| H6 irrelevant at targets | no change | arms indistinguishable at targets | covers zero at both | no target-budget prediction | no prediction |

**Highest discriminative power per GPU-hour: M2**, run with M3 from the same files. It costs 0 GPU-h, reads stored generations that already exist, and separates H2, H3, H4, H5 and H6 in one pass. M1 is the only test of H1, also at 0 GPU-h, so it should run in parallel. M4 is worth its GPU cost only if M2 shows that other-record or position-following errors make up a resolved share of the knapsack-vs-`s0le` difference.

## Notes for other threads
- If H6 holds, the target-budget explanation belongs to T09/T10 (C-0041 FP16-reference errors; C-0039 answer-direction error), not to retrieval. M3 should be reported to those threads.
- C-0039's subspace error (T10) and H4's late-span copy decay can be measured on the same teacher-forced passes. T10 should reuse M5's outputs rather than rerun them.

## Parking lot
- A ThinK-channel-specific variant of H5 that splits RoPE frequency bands. Defer until M2 shows any position dependence.
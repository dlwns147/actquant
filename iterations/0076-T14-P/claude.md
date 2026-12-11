I have the bundle read, the inputs checked, and two literature searches run. Writing the proposal now.

# T14 — Stage P (Propose): redundant evidence and allocation ranking

## Summary
Problem C-0098 asks whether adding a second passage that independently answers the question can reverse the ranking of two memory-matched compressed allocations. I propose three competing explanations, two of them "boring," and one experiment that separates all three for about 20 GPU-hours.

The main hypothesis, C-0099, says how errors are correlated across copies of the evidence:
- **KV-cache quantization error** is roughly independent from one token position to the next, so two copies of the evidence average it out.
- **Weight-quantization error** gives nearly the same distortion to both copies, so a second copy does not average it out. Key-channel pruning error is expected to behave the same way.

If that holds, single-source retrieval tests overstate the cost of cache bits relative to weight bits on workloads with redundant evidence. A search metric could then use that directly. Confidence is moderate: the mechanism follows from standard noise-averaging arithmetic, but nothing on this model has measured it yet.

The other two targets get one short section each. C-0093 is a bookkeeping task and I propose parking it. C-0090 has nothing new and needs no experiment from this thread.

---

## Target 1 — C-0098 (redundant evidence and allocation ranking)

### Analysis

**Starting observations**
- Most lookup failures under compression are corrupted copies of the right value, not retrievals of the wrong record. In E-0013's pilot, 9 of 13 failed json_kv outputs from random allocations reproduced the start of the correct value before going wrong (C-0079) [OBS:E-0013].
- At 5.155 GiB the knapsack's archived lead over s0le depends on the RAG, ICL and single-document-QA families. Dropping any one of them removes the positive lower bound (C-0081) [OBS:E-0004]. (s0le is the project's own pick from a search that minimizes average next-token divergence from FP16 on prose.)
- RAG items in KILT often carry the answer in more than one retrieved passage [SPEC]. So how an allocation handles redundant evidence could matter for exactly the families that decide the target-budget gap [INFER].

**Theory behind C-0099**
1. With two copies of the evidence, attention reads the value through roughly two equal shares. Suppose the cache error at each copy is independent noise with variance σ². The read-out noise variance then falls to about σ²/2. Expected log-probability loss is about quadratic in a small read-out perturbation, so the cache-noise part of the damage roughly halves [INFER].
2. Under KIVI, keys are quantized per channel over token groups and values per token. Copies at different positions sit in different groups and get different RoPE rotations. Their rounding errors are therefore roughly independent [FACT:arXiv:2402.02750][INFER]. One transform-coding analysis uses exactly this white-noise model for per-token KV error, while noting that neighbouring tokens are correlated, so independence is only an approximation [FACT:arXiv:2608.14191].
3. Weight error ΔW·x applied to the same text at two positions gives nearly the same perturbation, because the inputs x are nearly identical. So weight error is shared across the copies and does not average out [INFER].
4. ThinK key-channel pruning uses one channel mask per head for every token, so I expect its error to be shared as well [INFER]. I am less sure here, because the mask may be applied after RoPE.
5. A second copy also widens the full-precision (FP16) model's own answer margin, and that helps every allocation. That general effect is the rival hypothesis C-0100, not C-0099.

**What I checked before proposing**
- *Graveyard.* G-0088, the direct-path error energy plus QK-noise score, was withdrawn because it ignored correlations. It was a per-configuration price table, not a prediction about evidence multiplicity. C-0099's prediction (a different rescue fraction for cache-lean and weight-lean allocations) differs from that row on a named observation, so the revival condition is met. "Needle / key-token / recall objectives" are in the ledger as failed metrics. C-0099 is a mechanism hypothesis, not one of those objectives.
- *Literature.* No paper I found compares the error correlation of KV quantization and weight quantization, or tests duplicate evidence under compression. Multi-needle tests under 2-bit cache compression show sharp losses [FACT:arXiv:2608.07915], but there the needles are different facts, not redundant ones. Earlier searches in this project (iteration 75) found redundant-evidence masking only in visual documents [FACT:arXiv:2610.26401] and document-count control without compression [FACT:arXiv:2503.04388].
- *Charter.* All prompts are fresh synthetic text, not verdict data. The knapsack and s0le are used unchanged and only as secondary diagnostic arms. Nothing is built from the knapsack's allocation. No J variant is involved: the damage measure is a diagnostic, not a search metric.

### Competing hypotheses

**C-0099 — Independent cache noise is averaged by redundancy** (main idea)
- *Mechanism:* cache-quantization error is independent across copies, while weight and pruning error is shared. A second sufficient copy therefore removes a larger share of a cache-lean allocation's damage than of a weight-lean allocation's damage.
- *Unique prediction:* the rescue fraction ρ is at least 0.15 higher for the cache-lean arm than for the weight-lean arm. In the positive control on the FP16 model, planted independent cache noise is rescued more than a planted shared weight perturbation.
  - The rescue fraction ρ is defined under the preregistration below. In words: the share of an arm's gold-answer log-probability damage that disappears when a second copy is added, relative to the single-copy conditions.
- *Falsified by:* a difference below 0.05, or a 95% interval entirely below 0.15, with the positive control working.
- *Prior:* about 35%. The arithmetic is standard, but cross-layer mixing may correlate cache errors.

**C-0100 — Uniform margin rescue, with ranking flips only at the ceiling** (boring)
- *Mechanism:* the second copy widens the FP16 margin. Every allocation's damage shrinks by the same fraction, so any change in accuracy ranking comes from the accuracy ceiling.
- *Unique prediction:* ρ is equal across the cache-lean, weight-lean and prune-lean arms (all pairwise differences within ±0.05). Any exact-match reversal disappears on the log-probability scale.
- *Falsified by:* a resolved ρ difference between arms.
- *Prior:* about 45%.

**C-0101 — Nearest-copy recency artifact** (boring)
- *Mechanism:* the apparent benefit of redundancy is only the effect of having a copy closer to the query.
- *Unique prediction:* damage with two copies equals the damage with the better of the two single-copy placements. So ρ_best is no higher than 0.05 in every arm.
  - ρ_best is the rescue measured against the better single placement instead of the average of the two.
- *Falsified by:* ρ_best is above 0.10, with an interval excluding zero, in any compressed arm.
- *Prior:* about 20%.

**Dropped before proposing** (each is folded into the design as a secondary readout, not a claim):
- An "attention capture by a favoured slot" variant. It overlaps with C-0054 (position-dependent access) and is absorbed by counterbalancing the positions.
- A paraphrase-copy variant. Under C-0099 the weight-lean arm should gain more from a paraphrased copy than from an identical one. It is a good second test only after the first result.

### Discrimination table

| Hypothesis | ρ(KVq-lean) − ρ(W-lean) | ρ_best in compressed arms | Positive control: ρ_iid − ρ_shared | Exact-match reversal, single vs redundant |
|---|---|---|---|---|
| C-0099 cache-noise averaging | ≥ +0.15 | > 0 for KVq-lean | > 0 | possible, and present on the log-probability scale too |
| C-0100 uniform margin rescue | ≈ 0 | > 0 for all arms, equally | ≈ 0 | only at the ceiling, absent on the log-probability scale |
| C-0101 recency artifact | ≈ 0 | ≈ 0 for all arms | ≈ 0 | follows copy position |

A single run measures all of these, and the decisive column is the ρ difference between the cache-lean and weight-lean arms: one experiment of about 20 GPU-hours with 300 items.

### Open questions
- Does ThinK pruning act like shared error? The P-lean arm measures this but it is not decision-bearing. If ρ(P) ≈ ρ(KVq), that suggests the mask is applied after RoPE; the cheapest check is to read the repository's ThinK code.
- Does the effect carry over to the real verdict families? We don't know yet. The cheapest step after a win is to count how many KILT items have two or more gold-bearing passages in the stored prompts (no GPU).

---

## Target 2 — C-0093 (reconcile the shuffle-experiment audit status)
No decision depends on it. C-0042 (shuffle agreement as a metric) is treated as refuted by both its passing and failing readings, and the PI directive of 2026-12-03 says to move away from variants of it. I propose parking it. If formal credit is ever needed, a scoped audit of E-0012's locked comparison costs 0 GPU-h.

## Target 3 — C-0090 (classify stored answer failures)
Nothing new from this thread. It is a zero-GPU recount task that belongs to the observational line (C-0055, C-0079). The experiment below adds a similar correct-prefix classification of its own synthetic failures as a secondary output, so no separate prereg is needed here.

---

## Ranked shortlist
1. **C-0099 (cache-noise averaging):** the only candidate that leads to a method. If true, it gives a derivable correction to how single-source retrieval misprices cache bits against weight bits.
2. **C-0100 (uniform margin rescue):** the most likely boring outcome. If true, problem C-0098 is closed as a scoring artifact.
3. **C-0101 (recency):** cheap to rule out, and it is measured in the same run.

## Knowledge updates

```claims-jsonl
{"op":"add","id":"C-0099","kind":"hypothesis","title":"Redundancy averages independent cache-quantization noise","statement":"On Qwen3-8B at 16K tokens and a 5.762 GiB cap, adding a second identical copy of the gold record removes a larger fraction of the gold-answer log-probability damage for an allocation that spends its compression on 2-bit KV cache than for a memory-matched allocation that spends it on weight bits, because cache-quantization error is approximately independent across token positions while weight-quantization error is shared by identical content.","status":"hypothesized","evidence":[{"type":"citation","ref":"arXiv:2608.14191"},{"type":"citation","ref":"arXiv:2402.02750"},{"type":"experiment","ref":"E-0013"}],"parents":["C-0098"],"predictions":["The rescue fraction (one minus the ratio of summed FP16-referenced gold-span log-probability damage with two copies to the mean summed damage of the two single-copy placements) is at least 0.15 higher for the cache-lean arm than for the weight-lean arm, with a paired item-bootstrap 95% lower bound above zero.","On the FP16 model, planted independent per-token cache noise shows a higher rescue fraction than a planted shared key/value projection perturbation calibrated to equal single-copy damage."],"falsified_by":"With the planted positive control working, the cache-lean minus weight-lean rescue-fraction difference is below 0.05, or its paired 95% interval lies entirely below 0.15.","if_true":"Designers of mixed-precision weight and KV-cache allocators and authors of long-context compression benchmarks would stop pricing cache bits with single-copy needle retrieval for workloads with redundant evidence, and could build search metrics that weight only error components shared across repeated content.","source":"A"}
{"op":"add","id":"C-0100","kind":"hypothesis","title":"Redundancy rescues all allocations equally","statement":"On Qwen3-8B at 16K tokens and 5.762 GiB, a second identical copy of the gold record shrinks every compressed allocation's FP16-referenced gold-answer log-probability damage by the same fraction, regardless of whether the allocation spends its compression on weights, KV-cache bits or key-channel pruning, so any accuracy-ranking change under redundancy is an exact-match ceiling artifact.","status":"hypothesized","evidence":[],"parents":["C-0098"],"predictions":["The rescue fractions of the weight-lean, cache-lean and prune-lean arms differ pairwise by less than 0.05, and any exact-match ranking reversal between single-copy and two-copy conditions is absent on the gold-span log-probability scale."],"falsified_by":"A paired 95% interval of the rescue-fraction difference between any two of the weight-lean, cache-lean and prune-lean arms lies entirely outside plus or minus 0.05.","if_true":"Benchmark designers comparing compressed long-context models could ignore evidence redundancy when ranking allocations and report gold log-probability margins instead of exact match to remove the ceiling artifact.","source":"A"}
{"op":"add","id":"C-0101","kind":"hypothesis","title":"Apparent redundancy gain is nearest-copy recency","statement":"On Qwen3-8B at 16K tokens and 5.762 GiB, the lower gold-answer damage of compressed allocations when the gold record appears twice equals the damage with the gold record only at the more favourable of the two positions, so redundancy gains under compression are positional recency effects rather than evidence aggregation.","status":"hypothesized","evidence":[{"type":"citation","ref":"arXiv:2503.04388"}],"parents":["C-0098"],"predictions":["For every compressed arm, the rescue fraction measured against the better single-copy placement is at most 0.05."],"falsified_by":"In any compressed arm, the rescue fraction against the better single-copy placement is above 0.10 with a paired item-bootstrap 95% interval excluding zero.","if_true":"Authors of multi-needle and multi-document compression evaluations would have to control the distance from the query to the nearest evidence copy, because redundancy benefits would otherwise be misattributed to aggregation.","source":"A"}
{"op":"update","id":"C-0093","status":"parked","notes":"Iteration 76 (T14 P): parked because no downstream decision depends on it; C-0042 is treated as refuted under both audit readings. Revive only if formal credit for E-0012 is needed, via a 0 GPU-h audit scoped to its locked comparison."}
```

```refs-jsonl
{"id":"arXiv:2608.14191","title":"KV Cache Compression Through the Lens of Transform Coding"}
{"id":"arXiv:2402.02750","title":"KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache"}
{"id":"arXiv:2608.07915","title":"SPECTRA: Pushing the KV Cache Beyond the 2-Bit Cliff via Spectral Transform Coding"}
{"id":"arXiv:2503.04388","title":"More Documents, Same Length: Isolating the Challenge of Multiple Documents in RAG"}
{"id":"arXiv:2610.26401","title":"One Fact, Many Places: Redundant Evidence in Long Visual Documents Breaks Single-Gold Evaluation of Retrieval, Citation and Attribution"}
```

```searches-jsonl
{"query":"KV cache quantization error independent across tokens averaging attention versus weight quantization correlated error","where":"web","purpose":"novelty of C-0099","found":[{"id":"arXiv:2608.14191","title":"KV Cache Compression Through the Lens of Transform Coding","relevance":"partial","note":"Uses an independent per-token white-noise model for KV error and notes it is an idealization because neighbouring tokens correlate."},{"id":"arXiv:2402.02750","title":"KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache","relevance":"partial","note":"Per-channel key and per-token value quantization; attention output is a weighted sum of per-token values."},{"id":"arXiv:2506.19505","title":"AnTKV: Anchor Token-Aware Sub-Bit Vector Quantization for KV Cache in Large Language Models","relevance":"partial","note":"Per-token output error varies widely across tokens (anchor tokens)."}],"conclusion":"No located work compares the cross-position correlation of KV-cache versus weight quantization error or tests its effect under duplicated evidence."}
{"query":"multi-needle repeated evidence KV cache compression quantization robustness duplicate needle accuracy","where":"web","purpose":"novelty of C-0099 / C-0101","found":[{"id":"arXiv:2608.07915","title":"SPECTRA: Pushing the KV Cache Beyond the 2-Bit Cliff via Spectral Transform Coding","relevance":"partial","note":"Multi-needle retrieval under 2-bit cache compression, with distinct facts rather than redundant copies."},{"id":"arXiv:2505.23416","title":"KVzip","relevance":"none","note":"Multi-query eviction setting, not redundancy or quantization error structure (title not verified in full)."}],"conclusion":"No duplicate-evidence test under quantization at matched memory was found."}
```

```matrix-csv
arXiv:2608.14191,"KV Cache Compression Through the Lens of Transform Coding","KV cache compression","per-token KV errors modelled as independent white noise (acknowledged idealization)","transform coding reduces KV distortion","analysis + benchmarks","neighbouring-token correlation","supports C-0099's independence premise; does not test redundancy or weight error"
arXiv:2402.02750,"KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache","2-bit KV quantization","per-channel keys, per-token values","error structure by quantization axis","benchmarks","outlier channels","the cache quantizer used by every arm; basis of C-0099's per-position error argument"
arXiv:2608.07915,"SPECTRA: Pushing the KV Cache Beyond the 2-Bit Cliff via Spectral Transform Coding","multi-needle retrieval under KV compression","distinct needles","2-bit baselines degrade sharply","benchmarks","long contexts","nearest compression evaluation with several needles; distinct facts, not redundant copies"
```

---

~~~prereg
# Preregistration — Redundant-copy rescue across weight-, cache- and prune-lean allocations

**In plain words:** We give Qwen3-8B a 16K-token list of key–value records and ask for one value. The gold record appears either once (early or late, with a same-length distractor record in the other slot) or twice (early and late). We measure how much of each compressed configuration's damage to the gold answer disappears when the second copy is added. If cache-quantization noise is independent across positions, a cache-lean configuration should be rescued more than a weight-lean one at the same memory. That would mean single-source retrieval tests misprice cache bits against weight bits. If every configuration is rescued equally, redundancy is irrelevant to ranking allocations. If the rescue only tracks the nearer copy, it is a recency artifact.

- Type: discriminative
- Target claims: C-0099, C-0100, C-0101 (problem C-0098)
- Code change: small (new probe `tests/rloop/t14_redund.py` adapted from `tests/rloop/e0012_shuffle.py`: new prompt generator, teacher-forced gold-span log-probability, greedy complete decode, arch construction with `tests/rloop/e0013_frame.py` `memory()`, and two planted-noise FP16 arms)
- Depends on: none
- Size: 300 base items, each in 3 conditions (S_early, S_late, R) per arm, with 8 arms. The unit is the base item, paired across arms.
  - The decisive effect is a rescue-fraction difference of 0.15 between the KVq-lean and W-lean arms.
  - If per-item rescue has a coefficient of variation of about 1 relative to mean single-copy damage, each arm's ρ has a standard error of about 1/√300 ≈ 0.06. The paired difference then has a standard error of about 0.06–0.08, enough to separate +0.15 from +0.05 at roughly 80% power. This is a planning guess.
  - The one-item run reports per-condition damage; if the 30-item pilot gives a coefficient of variation above 2, the executor reports this before the full run instead of enlarging it.
- Inputs (all checked to exist on 12-04):
  - `/SSD/huggingface/Qwen/Qwen3-8B` (used by the existing e0012 probe)
  - `save/awq_table/Qwen3-8B_w234_g128_pileval128x512_asym_bf16/`
  - `config/qwen3.json`
  - `tests/rloop/e0012_shuffle.py`
  - `tests/rloop/e0013_frame.py`
  - `save/awq_table/2611101700_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_finals/archs.csv` (knapsack idx 13 at 5.762)
  - `save/awq_table/2611231600_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_s0le/archs.csv` (s0le idx 6 at 5.762)
- Start from: `tests/rloop/e0012_shuffle.py`, which provides evaluator setup, `ev.sample(arch)`, and the cache-path forward with `torch.no_grad`. Make these changes:
  - Replace `gen_prompt` with the UUID record generator.
  - Replace `answer()` with (a) the teacher-forced gold-span log-probability after the prompt, prefilling the prompt through the cache path, and (b) greedy decoding of at most 48 new tokens.
  - Add `--arm` values `fp16`, `W_lean`, `KVq_lean`, `P_lean`, `knap:5.762`, `s0le:5.762`, `plant_iid`, `plant_shared`.
- One-item command: `bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/t14_redund.py --arm KVq_lean --n 1 --smoke --out /data-store1/leesangjun/SSD/SJ/actquant_rloop/T14/smoke_KVq.jsonl"`
- Expected fields: per item and condition: `cond`, `n_tok` (16,000–16,384), `gold_lp_span`, `gold_lp_first`, `pred_text`, `exact`, `prefix_correct_chars`, `arch_mem_bytes`, `arch_hash`.
- Question: at matched 5.762 GiB memory, does a second identical gold copy remove a larger share of gold-answer damage for a cache-lean allocation than for a weight-lean one?

## Machine-readable predictions
```predictions
- claim: C-0099
  role: win
  metric: rescue_fraction
  group: KVq_lean
  vs: W_lean
  direction: above
  threshold: 0.15
  why: "Cache-lean damage is rescued by redundancy at least 0.15 more than weight-lean damage, as independent-noise averaging predicts."
- claim: C-0099
  role: kill
  metric: rescue_fraction
  group: KVq_lean
  vs: W_lean
  direction: below
  threshold: 0.05
  why: "No practically relevant difference in rescue between cache-lean and weight-lean allocations: the noise-averaging mechanism does not reach the answer."
- claim: C-0099
  metric: rescue_fraction
  group: plant_iid
  vs: plant_shared
  direction: above
  threshold: 0.10
  why: "Positive control: planted independent cache noise must be rescued more than planted shared projection error, or the setting cannot test the mechanism."
- claim: C-0101
  metric: rescue_fraction_best_single
  group: KVq_lean
  direction: below
  threshold: 0.05
  why: "If met in every compressed arm, the redundancy gain is only nearest-copy recency."
```

## Hypotheses under test & predictions
| Hypothesis | Predicted if true | Predicted if false |
|---|---|---|
| C-0099 cache-noise averaging | ρ(KVq) − ρ(W) ≥ 0.15, lower bound > 0; positive-control gap > 0.10 | ρ(KVq) − ρ(W) < 0.05 |
| C-0100 uniform margin rescue | ρ(W), ρ(KVq), ρ(P) pairwise within ±0.05; exact-match reversals vanish on the log-probability scale | a resolved ρ difference between arms |
| C-0101 recency | ρ_best ≤ 0.05 in every compressed arm | ρ_best > 0.10, interval excluding 0, in any compressed arm |

## Design
- **Manipulated variables:**
  - *Evidence condition:* S_early (gold at about 25% depth, distractor record of matched token length at about 75%), S_late (positions swapped), or R (gold at both).
  - *Compression arm.*
- **Prompts:** fresh synthetic, seeded (`t14|seed|j`), with no verdict data. About 16K tokens of records of the form `Key: <uuid4>  Value: <uuid4>`, with unique keys and unique values in each prompt. The query asks for the value of one key. The distractor record has a different, unqueried key and a unique value. All other records are identical across the three conditions, which differ only in the two slots. Gold invariance and uniqueness are asserted on every rendered prompt.
- **Arms** (all except the planted arms within [cap − 0.05 GiB, cap] at cap = 5.762 GiB, by `e0013_frame.memory()`):
  - *W_lean:* K and V at (4 bits, group 128), no pruning in any layer.
  - *KVq_lean:* K and V at (2 bits, group 128), no pruning.
  - *P_lean:* K at (4, 128) with 64 of 128 key channels pruned (ThinK), V at (4, 128) with no pruning.
  - *Weight rule shared by the three lean arms:* every linear starts at 3 bits; whole layers (all 7 linears) are raised to 4 bits at evenly spaced layer indices (`np.linspace`), as many as fit under the cap. If 3 bits everywhere does not fit, the same rule is used with 2 and 3 bits.
  - *Intact arms:* knapsack idx 13 and s0le idx 6 at 5.762, unchanged. They are secondary and answer C-0098's literal ranking question.
  - *fp16* reference.
  - *Planted controls on the FP16 model:*
    - `plant_iid` adds i.i.d. Gaussian noise to every cached K and V entry, independently per token.
    - `plant_shared` adds one fixed Gaussian matrix to W_K and W_V in every layer.
    - Each σ is set on 5 separate calibration items so that S_early damage equals the median S_early damage of the three lean arms. The calibration items are excluded from the 300.
- **Controlled variables:** prompt text outside the two slots, token length (matched distractor), greedy decoding, same GPU type (L40S) for all arms, cache path identical to e0012.
- **Strongest simple baseline / rival:** C-0100, equal rescue fraction across arms. It is measured in the same run by the same metric.
- **Seeds / items:** 300 base items over 3 generator seeds; one deterministic run per arm.
- **Known-answer / sanity tests:**
  - (a) FP16 S_early exact match ≥ 0.90. If not, the task is too hard and the result is outcome I.
  - (b) Recomputing the gold from the rendered text matches on 100% of prompts.
  - (c) Every lean arm's memory is within band, and their weight-bit averages are reported.
  - (d) The positive-control gap ρ(plant_iid) − ρ(plant_shared) > 0.10. If not, the result is outcome I.
  - (e) Running the fp16 arm on 5 items twice gives identical log-probabilities.

## Metrics
- **Damage:** D_arm,i(c) = lp_fp16,i(c) − lp_arm,i(c), using the teacher-forced gold-span log-probability (summed over the value tokens).
- **Primary:** ρ_arm = 1 − Σ_i D_i(R) / Σ_i ½[D_i(S_early) + D_i(S_late)]. The paired item bootstrap uses 10,000 draws, with arms paired on items.
- **Secondary:**
  - ρ_best_arm = 1 − Σ D(R) / min(Σ D(S_early), Σ D(S_late)).
  - Exact match per arm and condition.
  - The KVq−W and knapsack−s0le exact-match gaps under S and R, with reversal flags (C-0098).
  - Failure classes (correct-prefix-then-wrong vs wrong from the first character) per arm and condition (C-0090 style).
  - Per-arm single-copy damage levels.
- Tokens, logits and generated text are stored per item.

## Decision rule
| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| Sanity (a), (b), (c) or (d) fails | The setting cannot test the mechanism | none; outcome I | D (redesign) |
| ρ(KVq) − ρ(W) ≥ 0.15, bootstrap lower bound > 0, ρ_best(KVq) > 0.10 | Redundancy averages independent cache noise | C-0099 proposed supported; C-0100 and C-0101 proposed refuted | P: derive a search metric from it, for example decision damage from only the error shared across repeated content, plus a check of evidence multiplicity in KILT |
| ρ(KVq) − ρ(W) < 0.05, ρ difference between arms within ±0.05, ρ_best > 0.10 | Uniform rescue | C-0099 proposed refuted, C-0100 supported | STOP this thread; C-0098 closed as a scoring artifact |
| ρ_best ≤ 0.05 in every compressed arm | Recency artifact | C-0101 supported, C-0099 refuted | STOP thread |
| Anything else (difference between 0.05 and 0.15, or wide intervals) | Unresolved | none | A: report sizes; enlarge only if the effect interval excludes 0 |

## Budget
- **GPU-hours:** about 300 items × 3 conditions × (16K prefill about 5 s + decode about 1.5 s) ≈ 1.6 GPU-h per arm, × 8 arms ≈ 13 GPU-h, plus model loads and σ calibration. **Cap: 20 GPU-h** (L40S, QOS normal; arms run as separate jobs in parallel).
- **Wall-clock:** queue-dependent, about 3 h of run time once the jobs start.

## Pseudocode
```
items = [gen(seed, j) for seed in 0..2 for j in 0..99]          # unique uuids, 16K tokens, slots at 25% / 75%
for arm in ARMS (one job each):
    model = build(arm)                                          # lean archs via frame rule + memory(); plants on fp16
    for it in items:
        for c in [S_early, S_late, R]:
            ids = render(it, c); prefill through the cache path (no_grad)
            lp_span = teacher-forced sum log p(gold value tokens)
            pred = greedy(<= 48 tokens); exact = parse_uuid(pred) == gold
            write(arm, it.id, c, lp_span, lp_first, pred, exact, prefix_chars, n_tok, mem, hash)
analysis: D = lp_fp16 - lp_arm; rho, rho_best per arm; paired bootstrap over items;
          metrics.json groups: W_lean, KVq_lean, P_lean, knap, s0le, plant_iid, plant_shared
```
~~~

~~~concept
flowchart LR
  P["16K records: gold once (early or late) or twice (changed)"] --> M[Qwen3-8B]
  A["Allocation at 5.762 GiB: W-lean / KVq-lean / P-lean (changed)"] --> M
  M --> L[gold-span log-prob]
  F[FP16 reference] --> L
  L --> D[damage per condition]
  D --> R["rescue fraction ρ per allocation"]
  R --> C["ρ(KVq) − ρ(W)"]
~~~

~~~brief
**What changed.** The open question about redundant evidence now has three testable explanations and one experiment that separates them.
**Question.** When a second passage that independently answers the question is added, does the ranking of two compressed configurations of Qwen3-8B with the same memory change, and why?
**Result.** The main hypothesis is that cache-quantization error is roughly independent at each token position, so two copies of the evidence average it out. Weight-quantization error gives both copies the same distortion, so it does not average out. If so, a cache-lean configuration should recover much more of its damage than a weight-lean one when the answer appears twice. The two rival explanations are that every configuration recovers by the same fraction (ranking changes would then be an exact-match ceiling effect), and that the gain only reflects a copy sitting closer to the question.
**Why we think so.** Reasoning only, from standard noise-averaging arithmetic and the published design of the cache quantizer. No paper we found tests this.
**What would prove it wrong.** The cache-lean and weight-lean configurations recover nearly the same share of damage (difference below 0.05), while a planted-noise control shows the test can detect the effect.
**Disagreements.** None yet; the other model reviews this at the gate.
**Next.** One synthetic-lookup experiment on 300 fresh 16K-token prompts with 8 configurations at 5.762 GiB, about 20 GPU-hours. The shuffle audit-status item is parked because no decision depends on it.
~~~

~~~research-md
# actquant T14 — redundant evidence and allocation ranking — research overview
## Problem
The project looks for search metrics and methods that pick weight-bit, KV-cache-bit and key-pruning allocations for Qwen3-8B at 16K context, beating knapsack and grid allocation at equal memory. The knapsack's lead at 5.155 GiB rests on the retrieval-augmented, in-context-learning and single-document-QA task families. Retrieval prompts often contain the answer in more than one passage. Problem C-0098 asks whether a second, independently sufficient passage can reverse which of two memory-matched allocations answers better. If it can, a metric scored on single-source retrieval would misrank allocations for real workloads.
## What is established
Nothing in this thread yet. Relevant results from elsewhere:
- In an audited pilot (E-0013, random allocations), most lookup failures were corrupted copies of the correct value rather than wrong records (C-0079).
- An audited archive re-analysis (E-0004) showed that the 5.155 GiB knapsack lead depends on the retrieval, in-context-learning and single-document-QA families (C-0081).
- A verified paper reports that per-token KV-cache errors are often modelled as independent noise, with that independence only approximate.
## Current hypotheses
- **C-0099, redundancy averages independent cache noise** (hypothesized, reasoning only). Cache-quantization error is roughly independent across positions, while weight error is shared by identical content, so a cache-lean allocation recovers more of its damage when the answer appears twice. Test: rescue fraction of a cache-lean vs a weight-lean allocation at 5.762 GiB on 300 fresh synthetic 16K lookup prompts, with a planted-noise positive control.
- **C-0100, uniform rescue** (hypothesized). Every allocation recovers the same fraction; ranking flips are an exact-match ceiling artifact. Tested by the same experiment.
- **C-0101, recency artifact** (hypothesized). The gain only reflects having a copy closer to the question. Tested by comparing against the better single position.
## Tried and dropped
- A paraphrased-copy variant is deferred until the first result.
- A favoured-slot capture variant overlaps with C-0054 (position-dependent access) and is controlled by counterbalanced positions.
- C-0093 (shuffle audit bookkeeping) is parked because no decision depends on it.
## Open questions and next step
Run the redundancy experiment (about 20 GPU-hours). If C-0099 holds, derive a search metric that counts only the error shared across repeated content, and count how often verdict-family prompts contain redundant gold passages (no GPU). Whether ThinK pruning behaves like shared error is unknown; the prune-lean arm reports it.
~~~

```threads
threads:
  - problem: C-0098
    key_hypothesis: C-0099
    key_solution: null
    why: "If cache noise averages out over redundant evidence, single-source retrieval scores misprice cache bits, which points directly to a new search metric."
```

## Vote
This answer queues one experiment covering all three new hypotheses, so the thread should move to A (analyze) and wait for the result. That keeps this thread at the three-untested-claims limit. C-0093 has no decision value, so I vote to park it. Priority stays normal: a positive result would open a metric line, but the prior is only moderate.

```vote
next: A
focus: [C-0099, C-0100, C-0101]
reason: "Analyze the redundancy experiment, which tests whether a second copy of the evidence rescues a cache-lean allocation more than a weight-lean one at 5.762 GiB (about 20 GPU-hours)."
est_cost_gpu_h: 20
unresolved_fatal: []
kill: []
park: [C-0093]
kill_direction: false
exploration_exception: false
calibration_passed: null
split: []
priority: normal
escalate: false
escalate_reason: ""
```

Sources:
- [KV Cache Compression Through the Lens of Transform Coding](https://arxiv.org/pdf/2608.14191)
- [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache](https://arxiv.org/pdf/2402.02750)
- [AnTKV](https://arxiv.org/html/2506.19505v1)
- [SPECTRA](https://arxiv.org/pdf/2608.07915)
- [KVzip](https://arxiv.org/pdf/2505.23416v1.pdf)
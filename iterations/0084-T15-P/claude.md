# Stage P — thread T15 (shared key scales and allocation ranking), iteration 84

## Summary

I looked at the open problem C-0108: whether an irrelevant span that shares a key-cache quantization scale with fixed evidence can reverse the ranking of two equal-memory allocations. I also looked at the two archive-recount tasks C-0110 (wrong-record suffixes in lookup outputs) and C-0111 (a correct answer produced before a response-cap hit).

I derived the mechanism from how KIVI-style per-channel key quantization works and propose three competing hypotheses:
- **H1, shared-range exposure (C-0112):** an outlier span in the same key group makes the evidence keys coarser.
- **H2, no material exposure (C-0113):** in Qwen3's real layouts no non-sink tokens are extreme enough to matter (the boring hypothesis).
- **H3, weight/value dominance (C-0114):** the key damage exists but is too small next to weight and value damage to move the result.

I preregistered one cheap L40S probe that separates all three: about 10 GPU-hours, two equal-memory allocations plus two controls, and 100 fresh synthetic lookup prompts in which only co-membership changes. I also preregistered one zero-GPU recount of the stored E-0022 outputs that settles C-0110 and C-0111.

Confidence: the mechanism is textbook arithmetic and is reported in a verified paper. Whether it matters at Qwen3's target budgets is unknown, and the prior for a full ranking reversal is modest (about 25%).

**Access caveat.** This session could not list `/login2-data/leesangjun/SJ/actquant/...` because the sandbox blocks it. The code paths and input paths below come from the project record and are **not verified** by me. The engine's input check must confirm them.

---

## Analysis

### Theory: how key co-membership reaches a scored decision

**How keys are quantized.** KIVI quantizes keys per channel, in groups of G consecutive tokens. Each channel c in each group g gets one zero-point and one step size, Δ_{g,c} = range_{g,c} / (2^b − 1) [FACT:arXiv:2402.02750]. The paper uses G = 32 with a full-precision residual of R = 128 recent tokens [FACT:arXiv:2402.02750]. This repository's arm names (`g128r128_sk8`) suggest G = 128, R = 128 and 8 full-precision sink tokens. I have not verified that in the code [SPEC].

**Error on the evidence logit.** With rounding error roughly uniform within ±Δ/2, the error on the attention logit of evidence token i is δ_i = q·e_i / √d. Its variance is

  Var(δ_i) ≈ Σ_c q_c² Δ_{g(i),c}² / (12 d)   [INFER].

One co-member token with a large |k_c| sets range_{g,c} for every token in its group. The evidence logit's noise therefore scales with the square of the largest co-member, not the typical one [INFER]. A verified paper reports that a small set of unusual tokens deviates from the normal channel pattern and hurts quantization accuracy, and excludes those tokens from quantization [FACT:arXiv:2505.10938].

**Why this is an allocation-ranking question.** At equal memory:
- the key bit width scales Δ by 1/(2^b − 1);
- the group size trades exposure against scale/zero overhead, roughly b + 32/G bits per element (two 16-bit numbers per group) [INFER];
- weights and values absorb the remainder.

Under H1, a key-lean allocation (2-bit keys, more weight bits) gets a step 7/3 ≈ 2.3× coarser than a key-rich one (4-bit keys) for the same group range. An outlier in the evidence's group therefore multiplies the key-lean arm's logit noise variance by (range_O / range_N)², while the key-rich arm starts from a 5.4× smaller variance [INFER].

So H1 predicts that the key-lean minus key-rich damage gap grows when the outlier joins the evidence's group, and can change sign [INFER]. A separate verified paper finds that key-favoured bit splits beat value-favoured ones at fixed memory [FACT:arXiv:2502.15075]. That is consistent with keys being the sensitive side, but it says nothing about layout.

**Link to the observed failures.** In E-0022 (40 random full-budget allocations scored on fresh six-task items), 70% of failed json_kv outputs copy the first 8 characters of the gold value correctly and then go wrong, and only 6% return another record's value [OBS:E-0022, C-0106]. Copying a value token by token needs induction attention to the next position in the record. Key noise on adjacent value tokens that share a group could make the copy skip or repeat a token, without jumping to another record [SPEC]. That is a specific path from co-membership to the dominant observed error, and it differs from "key collision", which the PI notes is not what the outputs show.

### Competing hypotheses for C-0108

| | Mechanism | Unique prediction | Falsified by | Prior |
|---|---|---|---|---|
| **H1 Shared-range exposure (C-0112)** | An outlier co-member inflates the per-channel key step for the evidence tokens. Allocations with fewer key bits are hurt more, so the ranking depends on layout. | The double difference of gold-span damage, (key-lean O−N) − (key-rich O−N), is ≥ +1.0 nat. The control with 16-bit keys shows no O−N shift. | Exposure verified (range ratio ≥ 2) but the double difference is < 0.25 nat. | ~0.30: the arithmetic is sound [INFER], but G-0004 shows key-token objectives failed to transfer before. |
| **H2 No material exposure (C-0113)**, boring | Sink tokens are already kept full-precision (`sk8`), and possibly rotated (`kv_rotation.py` exists). No other natural span is extreme enough to raise the evidence group's range materially. | Measured on the actual packed keys, the O/N group-range ratio at the gold value tokens is < 1.5. Every O−N shift is ≈ 0. | The best frozen span reaches a ratio ≥ 2 in the key-quantized layers. | ~0.35 [SPEC]: rotation or sink handling may remove the outliers. |
| **H3 Weight/value dominance (C-0114)**, boring | Exposure is real, but at 5.762 GiB the gold-span damage is set by weight and value error. Key noise on the evidence is a small extra term, so the arm with more weight bits wins in both layouts. | Exposure ≥ 2, double difference < 0.25 nat, and the key-lean minus key-rich damage has the same sign in O and N. | Double difference ≥ 1.0 nat. | ~0.35 [INFER from C-0056, "retrieval contributes little at target budgets", hypothesized]. |

**A position-only (recency) hypothesis is not a separate claim.** The design holds the gold record's absolute position fixed. The only positional change is the irrelevant span moving by one record length (about 40 tokens), and both the 16-bit-key control and the FP16 reference absorb that shift.

### Discrimination table (rows = hypotheses, columns = measurements)

| Hypothesis | Exposure ratio on packed keys | Key-lean O−N shift | Key-rich O−N shift | 16-bit-key control O−N shift | Exact-match gap sign, N vs O |
|---|---|---|---|---|---|
| H1 | ≥ 2 | large (≥ 1 nat) | small | ≈ 0 | may flip |
| H2 | < 1.5 | ≈ 0 | ≈ 0 | ≈ 0 | same |
| H3 | ≥ 2 | small (< 0.25 nat over key-rich) | small | ≈ 0 | same |

**Most discriminative measurement per GPU-hour:** the exposure ratio plus the gold-span damage double difference, from teacher-forced prefill passes. All three hypotheses predict different combinations, and no expensive A100 benchmark run is needed. Its first stage, an FP16 key-range pass, costs well under 1 GPU-hour and already decides H2.

### Relation to the charter: moving toward a method

None of these is a metric yet. The thread may hold at most 3 untested hypotheses, so I do not add a solution claim now. If C-0112 is supported, the next P stage proposes a benchmark-free **exposure-tail key cost**: for each allocation, the expected evidence-logit noise under the empirical distribution of group co-member ranges, measured once in FP16 on non-verdict text and evaluated in closed form per config. It would act on the tail of the co-membership distribution, not on mean attention error [SPEC].

That distinction is what a revival of G-0030, G-0069 (propagated and late attention error) and G-0083 (EVR, expected retrieval flips) requires: a new prediction on a named observation, namely that failures concentrate in outlier-exposed groups. If H2 or H3 wins, the key-scale route to a metric is closed cheaply.

**Weakness of the parent framing.** C-0108's own prediction requires a reversal in 2 of 3 disjoint allocation pairs, scored by complete-answer exact match. That costs three times as much, and exact match has floor and ceiling problems (C-0103). My counter-proposal is one pair first, with a continuous gold-span log-probability endpoint; gold-span log-probability separated json_kv successes with AUROC 0.952 in C-0006. Only a win triggers the 3-pair exact-match replication.

### C-0110 and C-0111 (archive tasks)

Both are zero-GPU recounts over stored E-0022 outputs:
- **C-0110 (splices).** A splice is a failed output that keeps a marker unique to the target record and ends in a suffix unique to another record. It would be the output trace of a key-pointer jump. Many splices would point to key-side error; no splices would point to corruption at emission time. That makes it a weak, free side-reading for H1 versus H3.
- **C-0111 (correct answer before a cap hit).** This asks whether a wrong output that hit the response cap had already produced a correct answer earlier. If so, it is a stopping failure, not a retrieval failure. It concerns termination, not key scales. It gets the cheap recount and nothing more.

I combined both in one CPU diagnostic.

## Open questions

- **Does the repository group keys along tokens, with G = 128 counted from where, and is the residual the last 128 tokens?** Unknown. Cheapest check: the probe's known-answer step plants a spike in a synthetic key tensor and confirms the error rises only inside its block.
- **Does `kv_rotation.py` rotate keys before quantization?** A channel rotation does not remove token outliers but changes their size. The FP16-versus-packed exposure measurement covers this directly.
- **Which key group sizes does the search space allow?** Unknown. The group-size version of H1 (finer groups win under exposure) is deferred until this is read from the config schema.

## Ranked shortlist

1. **E-T15a (co-membership double-difference probe)**: separates H1, H2 and H3 in one run of about 10 GPU-hours on L40S, and its first stage alone decides H2.
2. **E-T15b (archive splice and early-answer recount)**: zero GPU, settles C-0110 and C-0111 and gives a weak side-reading on key-pointer error.
3. **3-pair exact-match replication of C-0108**: only after E-T15a is promoted.

## Dropped

- The position-only (recency) hypothesis became a design control instead of a claim, because the gold position is held fixed and the 16-bit-key control absorbs the small shift.
- The exposure-tail metric is deferred because of the 3-hypothesis cap and because no mechanism is supported yet.

---

## Knowledge updates

```claims-jsonl
{"op":"add","id":"C-0112","kind":"hypothesis","title":"Outlier co-member inflates evidence key step","statement":"On Qwen3-8B at 16K tokens and 5.762 GiB, placing a frozen high-key-range span inside the same key quantization group as a lookup record's gold value (versus the adjacent group, gold position fixed) increases the FP16-referenced gold-span log-probability damage of a 2-bit-key allocation by at least 1.0 nat more than that of an equal-memory 4-bit-key allocation, because the shared per-channel range sets the key rounding step for every token in the group.","status":"hypothesized","evidence":[{"type":"citation","ref":"arXiv:2402.02750"},{"type":"citation","ref":"arXiv:2505.10938"}],"parents":["C-0108"],"predictions":["Exposure ratio (O/N mean per-channel key range of the gold value tokens' groups, key-quantized layers, measured on the actual quantizer) is at least 2, and the mean double difference (key-lean O-minus-N damage) minus (key-rich O-minus-N damage) over 100 items is at least +1.0 nat with a 95% item-bootstrap lower bound above 0.","The control with key-lean weights and 16-bit keys shows a mean O-minus-N damage shift within plus or minus 0.25 nat."],"falsified_by":"With exposure ratio at least 2, a mean double difference below 0.25 nat (or a 95% upper bound below 0.5 nat) over 100 items refutes the claim in the tested pair and budget.","source":"A","if_true":"Designers of mixed-precision KV-cache allocators and search metrics would score key precision by the tail of co-member key ranges rather than by mean attention error, and would stop judging key group size and key bits on a single evidence layout."}
{"op":"add","id":"C-0113","kind":"hypothesis","title":"No material key-range outliers beyond sinks","statement":"On Qwen3-8B at 16K tokens with the repository's key quantizer (sink tokens kept in full precision), no 8-token natural-text span selected from FP16 key statistics raises the per-channel key range of a lookup record's gold-value group by a factor of 1.5 or more in the key-quantized layers, so key-scale co-membership cannot move allocation rankings there.","status":"hypothesized","evidence":[],"parents":["C-0108"],"predictions":["The frozen maximal span gives an O/N exposure ratio below 1.5 averaged over 100 synthetic lookup prompts, and every arm's mean O-minus-N damage shift lies within plus or minus 0.25 nat."],"falsified_by":"An O/N exposure ratio of at least 2 measured on the actual packed keys for the frozen span.","source":"A","if_true":"Authors of outlier-token KV quantization methods would know that sink protection already removes the shared-scale problem for this model class, and compression searches could ignore layout when choosing key group sizes."}
{"op":"add","id":"C-0114","kind":"hypothesis","title":"Weight and value error swamp key-scale exposure","statement":"On Qwen3-8B at 16K tokens and 5.762 GiB, even when an outlier co-member at least doubles the key range of the gold value's group, the gold-span log-probability damage gap between an equal-memory 2-bit-key and 4-bit-key allocation keeps the same sign and changes by less than 0.25 nat, because weight and value quantization error dominate lookup damage at that budget.","status":"hypothesized","evidence":[],"parents":["C-0108","C-0056"],"predictions":["Exposure ratio at least 2, mean double difference below 0.25 nat, and the key-lean minus key-rich damage gap has the same sign in both co-membership conditions."],"falsified_by":"A mean double difference of at least 1.0 nat with exposure ratio at least 2.","source":"A","if_true":"Search-method designers would spend the key-versus-weight memory trade on weights at mid budgets and treat key-cache layout effects as negligible when ranking joint allocations."}
{"op":"update","id":"C-0108","status":"open","notes":"Iteration 84 (T15 P): three competing hypotheses C-0112 (shared-range exposure), C-0113 (no material exposure) and C-0114 (weight/value dominance) are tested first by one equal-memory pair with a gold-span log-probability double difference; the original three-pair exact-match reversal test runs only if C-0112 is promoted."}
{"op":"update","id":"C-0110","status":"open","notes":"Iteration 84: zero-GPU recount of the stored E-0022 json_kv failures preregistered (E-T15b), together with C-0111."}
{"op":"update","id":"C-0111","status":"open","notes":"Iteration 84: zero-GPU recount of the stored E-0022 KILT draw-only cap hits at frozen earlier boundaries preregistered (E-T15b)."}
```

```refs-jsonl
{"id":"arXiv:2402.02750","title":"KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache"}
{"id":"arXiv:2505.10938","title":"Accurate KV Cache Quantization with Outlier Tokens Tracing"}
{"id":"arXiv:2502.15075","title":"Quantize What Counts: More for Keys, Less for Values"}
```

```searches-jsonl
{"query":"KV cache quantization key group size versus bit width trade-off equal memory per-channel token group outlier tokens","where":"web","purpose":"novelty and baseline for C-0112 (group exposure vs key bits at equal memory)","found":[{"id":"arXiv:2502.15075","title":"Quantize What Counts: More for Keys, Less for Values","relevance":"partial","note":"Key-favoured bit splits beat value-favoured ones at fixed memory; no layout or co-membership manipulation."},{"id":"arXiv:2402.02750","title":"KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache","relevance":"partial","note":"Defines per-channel key quantization in groups of G tokens with a 128-token full-precision residual."}],"conclusion":"No located work fixes memory and tests whether moving an outlier span into or out of the evidence's key group changes the ordering of two allocations."}
{"query":"https://arxiv.org/html/2402.02750v2 (key grouping axis, G, R)","where":"arXiv","purpose":"verify quantizer facts used in the C-0112 derivation","found":[{"id":"arXiv:2402.02750","title":"KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache","relevance":"high","note":"Key cache grouped every G tokens and quantized per channel; G = 32 and R = 128 in the paper's experiments."}],"conclusion":"Shared per-channel statistics over G consecutive tokens confirmed in the source method; the repository's G = 128 remains to be checked in code."}
{"query":"https://arxiv.org/abs/2505.10938","where":"arXiv","purpose":"closest work for shared-scale outlier mechanism","found":[{"id":"arXiv:2505.10938","title":"Accurate KV Cache Quantization with Outlier Tokens Tracing","relevance":"high","note":"A small set of unusual tokens hurt channel-wise key quantization; the method excludes them from quantization. No cross-allocation ranking test."}],"conclusion":"The mechanism is known; its effect on equal-memory allocation ordering is not tested there."}
{"query":"long-context KV cache quantization retrieval copy error key quantization group boundary token position layout sensitivity same group neighbors","where":"web","purpose":"novelty of layout-dependent ranking (C-0108/C-0112)","found":[],"conclusion":"No located work measures group-boundary or same-group-neighbor effects on retrieval or copy accuracy; the results covered length cliffs, rotations and channel outliers only."}
```

```matrix-csv
arXiv:2402.02750,"KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache","LLM KV cache quantization","keys channel-structured, values token-structured","per-channel key groups over G tokens with FP16 residual","benchmarks","not stated for outlier co-members","defines the quantizer whose shared ranges C-0112 manipulates"
arXiv:2505.10938,"Accurate KV Cache Quantization with Outlier Tokens Tracing","LLM KV cache quantization","few tokens deviate from channel pattern","outlier tokens distort shared quantization; exclude them","benchmarks","not tested on allocation ordering","closest mechanism to C-0112; we test ranking under equal memory"
arXiv:2502.15075,"Quantize What Counts: More for Keys, Less for Values","LLM KV cache bit allocation","fixed memory budget","keys need more bits than values","theory + benchmarks","no layout manipulation","prior for key-rich vs key-lean arms in E-T15a"
```

---

~~~prereg
# Preregistration — E-T15a: Key-group co-membership double difference

**In plain words:** We place the same irrelevant text span either inside or just outside the key-cache quantization group that holds a lookup record's answer, keeping everything else fixed. We measure how much this changes the answer's log-probability for two equal-memory allocations (one with 2-bit keys, one with 4-bit keys) and two controls. If the 2-bit-key allocation is hurt far more, key-scale sharing is a real, layout-dependent ranking factor and a candidate basis for a search metric. If not, the key-scale route is closed cheaply.

- Type: discriminative
- Target claims: C-0112, C-0113, C-0114 (problem C-0108)
- Code change: new (probe script under `tests/rloop/`; it reuses the repository's quantized model loader, its key quantizer and `memory()`)
- Depends on: none
- Size: 100 fresh synthetic json_kv-style prompts at 16,384 tokens, each scored in both conditions, so 100 independent paired items. No stored per-item SD exists for this contrast. For reference, on archived json_kv at 4.548 GiB the s0le and knapsack gold-span log-probabilities differ by about 4 nats (G-0143). Assuming a per-item SD of the double difference of at most 2 nats, the SE at n = 100 is about 0.2 nat, so the win threshold (1.0 nat, about 5 SE) and the kill threshold (0.25 nat) are separable. Pre-stated extension: if the SD over the first 10 items exceeds 3.5 nats, run 200 items instead (same rule).
- Inputs (NOT verified by listing; the session sandbox could not read the repository):
  - Qwen3-8B checkpoint and the AWQ table used by the arms under `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/` (any arm's `archs.csv` loader);
  - `search/model/KIVICache.py`, `search/model/kivi_utils.py`, `search/quant/kivi_utils/new_pack.py`, `search/model/kv_rotation.py`;
  - the json_kv prompt generator in `search/utils/helmet.py` (new seed, disjoint from all verdict manifests).
  - No archived results are read.
- Start from: the repository's quantized-model build path for an `archs.csv` row, its `memory()` function, and the KIVI cache. New code: prompt builder with controlled record order, teacher-forced gold-span scoring, and exposure measurement.
- One-item command: none (new code; the executor smoke-tests on one item and writes the exact line into the exec report)
- Expected fields: per item × arm × condition: `gold_span_lp`, `em`, `gen_tokens`, `exposure_ratio_by_layer`; plus per-arm `memory_gib`.
- Question: Does moving a frozen high-key-range span into the gold value's key group raise the gold-span damage of a 2-bit-key allocation by at least 1 nat more than that of an equal-memory 4-bit-key allocation?

## Machine-readable predictions
```predictions
- claim: C-0112
  role: win
  metric: damage_shift_nats
  group: key_lean
  vs: key_rich
  direction: above
  threshold: 1.0
  why: "Co-membership with the outlier span costs the 2-bit-key allocation at least 1 nat more gold-span log-probability than the 4-bit-key allocation, so layout changes their gap materially."
- claim: C-0112
  role: kill
  metric: damage_shift_nats
  group: key_lean
  vs: key_rich
  direction: below
  threshold: 0.25
  why: "A double difference under 0.25 nat means key-scale sharing does not change the ordering of these allocations (H2 or H3)."
- claim: C-0112
  role: kill
  metric: exposure_ratio
  group: key_lean
  direction: below
  threshold: 1.5
  why: "If no frozen span raises the gold group's packed key range by 1.5x, the mechanism has no material in this model (H2)."
```

## Hypotheses under test & predictions
| Hypothesis | Predicted if true | Predicted if false |
|---|---|---|
| C-0112 shared-range exposure | exposure ≥ 2; double difference ≥ 1.0 nat; 16-bit-key control shift within ±0.25 | double difference < 0.25 |
| C-0113 no material exposure | exposure < 1.5; all shifts ≈ 0 | exposure ≥ 2 |
| C-0114 weight/value dominance | exposure ≥ 2; double difference < 0.25; key-lean minus key-rich gap has the same sign in O and N | double difference ≥ 1.0 |

## Design
- **Manipulated variable:** co-membership. Each prompt contains the gold record G at a fixed absolute position (about 50% depth, well before the 128-token full-precision residual) and two irrelevant records of equal token length placed before G: R_s (contains the frozen span S) and R_p (plain).
  - Condition O orders them R_p, R_s, G, with alignment chosen so that S and G's value tokens fall in the same key group.
  - Condition N orders them R_s, R_p, G, so S falls in the previous group.
  - Token content and G's position are identical between conditions.
- **Span selection (benchmark-free, frozen before scoring):** on 20 synthetic prompts with a separate seed, run FP16 prefill and pick the 8-token span (excluding sink positions) with the largest mean per-channel key-range inflation across the key-quantized layers. Freeze it and its hash.
- **Arms** (5.762 GiB cap, ThinK pruning off, all ≤ cap by `memory()`):
  - FP16 (reference);
  - key_rich: W 3-bit all linears, K 4-bit, V 4-bit;
  - key_lean: W 3-bit base, K 2-bit, V 4-bit, with whole layers raised to W 4-bit in ascending layer index until memory is within 0.02 GiB of key_rich;
  - ctrl_k16: key_lean's weights and values with 16-bit keys (isolates the key path).
  - The memory figures are from the repository formula (C-0102 gives W3 with K/V 4-bit at 5.568 GiB). If key_rich exceeds the cap, use V 3-bit in both and report it.
  - Neither arm uses knapsack configs or allocations.
- **Controlled variables:** prompts, gold position, span content, AWQ calibration, group size and residual (repository defaults), greedy decoding, L40S for every arm.
- **Strongest simple baseline:** the no-co-membership condition N for the same arm, and the 16-bit-key control for the content-order effect.
- **Model / data:** Qwen3-8B at 16K; 100 fresh synthetic json_kv prompts (new generator seed; deduplicated against verdict manifests by value hash).
- **Seeds / items:** 100 items, one generation seed (greedy); see Size.
- **Known-answer / sanity tests:**
  1. Plant a spike of 20× the median magnitude at position p in a synthetic key tensor, run the repository quantizer, and check that the rounding error rises only for tokens in p's group. This also fixes the real group boundaries, sink offset and residual.
  2. FP16 must reach exact match ≥ 0.9 in both conditions.
  3. In a one-layer injection test, set key_lean's K to 2-bit only in layers where the exposure ratio is ≥ 2; its O−N shift must be ≥ 0, otherwise the pipeline is suspect.

## Metrics
- **Primary:**
  - `damage_shift_nats` per arm = mean over items of [damage_O − damage_N], where damage = FP16 gold-span log-probability (summed over gold value tokens, teacher-forced) minus the arm's, in the same condition. The win and kill rows compare key_lean against key_rich, which is the double difference.
  - `exposure_ratio` = mean over key-quantized layers and gold value tokens of (packed-key per-channel range in O) / (in N), measured on the actual quantizer.
- **Secondary:**
  - greedy exact match per arm and condition, and the sign of key_lean − key_rich exact-match gap in O and in N, with paired 95% bootstrap intervals;
  - per-item failure type (near-miss, other record, degenerate);
  - all generated tokens stored.

## Decision rule (outcome → next action)
| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| exposure ≥ 2, double difference ≥ 1.0 nat with lower bound > 0, ctrl_k16 within ±0.25 | Shared-range exposure moves the ranking | C-0112 → supported (on review); C-0113 and C-0114 → refuted | P: propose the exposure-tail key-cost metric plus the 3-pair exact-match replication of C-0108 |
| exposure < 1.5 | No material outliers beyond sinks | C-0113 → supported; C-0112 → refuted | A, then close T15 (key-scale route dead) |
| exposure ≥ 2, double difference < 0.25 | Exposure exists but does not matter | C-0114 → supported; C-0112 → refuted | A, then close T15 |
| double difference between 0.25 and 1.0, or ctrl_k16 shift > 0.25 | Small or confounded effect | none (HOLD) | A: decide whether 200 items is worth it |
| any sanity test fails | pipeline invalid | none | D (redesign) |

## Budget
- Max GPU-hours: 10. Breakdown: 20 FP16 span-selection prefills, plus 100 items × 2 conditions × 4 arms teacher-forced prefills at 16K, plus greedy generation of ≤ 64 tokens, about 15 s each on L40S, plus model builds.
- Max wall-clock: 24 h including queue.

## Pseudocode
```
S = select_span(fp16, synthetic_prompts(seed=SEL), exclude_sinks=True)          # frozen + hashed
check_group_boundaries(quantizer)                                               # known-answer 1
arms = build(fp16, key_rich, key_lean_matched(memory), ctrl_k16); assert all mem<=5.762
for item in synthetic_jsonkv(seed=NEW, n=100):
    for cond in [O, N]:
        prompt = layout(item, S, cond)                                          # gold position fixed
        for arm in arms:
            lp = teacher_forced_gold_lp(arm, prompt); out = greedy(arm, prompt, 64)
            exp = packed_key_range_ratio(arm, prompt, gold_value_tokens) if arm quantizes K
            save(item, cond, arm, lp, out, exp)
damage = lp_fp16 - lp_arm (per cond); shift = damage_O - damage_N
report mean shift per arm, double difference key_lean vs key_rich (bootstrap 95%), exposure_ratio, EM gaps per cond
```
~~~

~~~prereg
# Preregistration — E-T15b: Archive recount of lookup splices and early correct answers

**In plain words:** Using only stored E-0022 outputs (no GPU), we count (a) failed key-value lookup answers that start from the right record but end with another record's text, which would mark a key-pointer jump, and (b) wrong answers that hit the response cap after already stating a correct answer, which would mark a stopping failure. The counts settle two bookkeeping questions and give a weak side-reading on whether lookup errors come from key-side pointing or from emission.

- Type: diagnostic
- Target claims: C-0110, C-0111
- Code change: small (new CPU script under `tests/rloop/`; frozen task parsers reused)
- Depends on: none
- Size: all eligible archived units. These are the 1,602 failed json_kv outputs over 40 draws (C-0106), and the draw-only KILT cap hits (250 and 136 net-loss items at 5.155 and 5.762 GiB per the C-0107 recount). A census, not a sample; existence claims need only one verified case.
- Inputs (path from the project record; NOT verified by listing in this session): E-0022 results directory `/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0022/results/` (per-item generated outputs, prompts or prompt hashes), and the frozen HELMET scorers in `search/utils/helmet.py`.
- Start from: the C-0107 prompt-aligned recount script of E-0022, if present in `tests/rloop/`; otherwise new.
- One-item command: none
- Expected fields:
  - per json_kv failure: `target_marker_found`, `foreign_suffix_record_id` or null, `tokenization_unambiguous`;
  - per cap hit: `boundary` ∈ {first newline, first sentence end, first 32 tokens}, `correct_at_boundary`.
- Question: How many eligible failures are wrong-record splices, and how many cap-hit failures were already correct at a pre-specified earlier boundary?

## Machine-readable predictions
```predictions
- claim: C-0110
  metric: splice_count
  group: draws
  direction: above
  threshold: 0
  why: "Any verified splice shows identifiable wrong-source copying in lookup failures."
- claim: C-0111
  metric: early_correct_count
  group: draws
  direction: above
  threshold: 0
  why: "Any verified case shows a correct-then-overlong output in the scored archive."
```

## Hypotheses under test & predictions
| Claim | If true | If false |
|---|---|---|
| C-0110 splices exist | ≥ 1 verified splice; share reported per budget | zero splices among eligible failures |
| C-0111 early correct answers exist | ≥ 1 cap hit correct at an earlier frozen boundary | zero |

## Design
- Manipulated variable: none (archive census).
- Controlled variables: the frozen parsers; boundaries fixed before reading outputs; a suffix is unique to a record only if it occurs in exactly one record of the same prompt; a marker is the gold value's first 8 characters (C-0106 definition).
- Strongest simple baseline: the knapsack rows of the same items, counted identically.
- Model / data: stored E-0022 outputs only.
- Seeds / items: census.
- Known-answer test: insert 5 synthetic splices and 5 synthetic early-correct cap hits into a copy of the files; all 10 must be detected, and none in 5 clean controls.

## Metrics
- Primary: `splice_count` and share per budget; `early_correct_count` and share per budget and task.
- Secondary: the splice share among near-miss failures, read beside E-T15a's H1/H3 result.

## Decision rule (outcome → next action)
| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| splices ≥ 1 | wrong-source copying exists | C-0110 resolved (observation added) | A |
| splices = 0 | no identifiable splices | C-0110 closed | A |
| early correct ≥ 1 | some cap hits are stopping failures | C-0111 resolved (observation with share) | A |
| early correct = 0 | cap hits are wrong throughout | C-0111 closed | A |
| known-answer test fails | parser invalid | none | D |

## Budget
- Max GPU-hours: 0 (CPU partition `cpu-max10`, QOS `nogpu`).
- Max wall-clock: 6 h.

## Pseudocode
```
for row in E0022 json_kv failures: tok-check; marker=gold[:8] in out; suf=longest out suffix matching a unique other-record substring (>=8 chars)
for row in KILT draw-only cap hits: for b in [newline, sentence_end, 32 tok]: correct_at_b = frozen_scorer(out[:b], refs)
report counts/shares per budget, task; knapsack rows counted the same way
```
~~~

```concept
flowchart LR
  P["synthetic lookup prompt (gold fixed)"] --> L["record order: span in gold's key group O vs adjacent N (changed)"]
  L --> KQ["key quantizer: shared per-channel range per G-token group"]
  KQ --> A1["key_rich: K4 / W3"]
  KQ --> A2["key_lean: K2 / W3+4 matched memory"]
  KQ --> C["ctrl: key_lean weights, K16"]
  A1 --> D["gold-span log-prob damage vs FP16"]
  A2 --> D
  C --> D
  D --> X["double difference (O−N)"]
```

```threads
threads:
  - problem: C-0108
    key_hypothesis: C-0112
    key_solution: null
    why: "C-0112 is the only hypothesis that would turn key-scale sharing into a derived search metric; one 10 GPU-hour probe confirms or closes it."
  - problem: C-0110
    key_hypothesis: null
    key_solution: null
    why: "A free archive count that tells whether lookup failures ever copy from the wrong record."
  - problem: C-0111
    key_hypothesis: null
    key_solution: null
    why: "A free archive count that tells whether some token-limit failures had already answered correctly."
```

~~~brief
**What changed.** The open question about shared key-cache scales now has three competing explanations and one cheap experiment that separates them; two archive bookkeeping questions have a zero-GPU recount queued.
**Question.** Can an irrelevant text span that shares a key-cache quantization scale with the evidence flip which of two equal-memory compression allocations answers a lookup better?
**Result.** Key quantization uses one range per channel for each block of consecutive tokens, so one extreme token coarsens every key in its block, and allocations with fewer key bits should suffer more. The competing explanations are that such extreme tokens barely exist once the first few tokens are protected, or that weight and value error swamp the key effect. We proposed a probe: the same span placed inside or just outside the answer's block, with a 2-bit-key and a 4-bit-key allocation at 5.762 GiB plus controls, on 100 new synthetic lookup prompts.
**Why we think so.** The arithmetic and the outlier-token effect are reported in verified papers; that it matters for allocation ranking is reasoning only.
**What would prove it wrong.** The extreme-span effect on the 2-bit-key allocation exceeding the 4-bit one's by less than 0.25 nats of answer log-probability, or no span raising the block's key range by 1.5 times.
**Disagreements.** None yet; the other model reviews at this gate.
**Next.** Run the probe (about 10 GPU-hours on L40S) and the archive recount (0 GPU-hours, CPU only); if the effect holds, propose a key-cost search metric built on the tail of block ranges.
~~~

~~~research-md
# Shared key scales and allocation ranking — research overview
## Problem
Mixed-precision search for Qwen3-8B at 16K tokens must split memory between weight bits, key/value cache bits and group sizes, and ThinK key-channel pruning. Key-cache quantization uses one range per channel for each block of consecutive tokens, so the precision the evidence receives depends on which other tokens share its block. If that layout effect is large, a search that judges key settings on one layout can misrank allocations, and a search metric could be built from it. The thread also carries two free archive counts on lookup failures (wrong-record splices) and on response-cap hits (correct before running on).
## What is established
Nothing in this thread is established by an audited experiment yet. Reported in verified papers: KIVI quantizes keys per channel over groups of consecutive tokens with a full-precision recent window, and a small set of unusual tokens hurts channel-wise key quantization. Project context: random full-budget allocations fail key-value lookups mostly by near-miss copies after a correct start, rarely by returning another record's value (experiment E-0022, 40 random allocations on fresh six-task items).
## Current hypotheses
- C-0112 (shared-range exposure, not tested yet): an extreme span in the answer's key block hurts a 2-bit-key allocation at least 1 nat of answer log-probability more than an equal-memory 4-bit-key allocation.
- C-0113 (no material exposure, not tested yet): with the first tokens protected, no natural span raises the block's key range by 1.5 times.
- C-0114 (weight and value error dominate, not tested yet): the exposure exists but changes the allocation gap by under 0.25 nat.
All three are decided by one probe (about 10 GPU-hours on L40S): 100 new synthetic lookup prompts, the span inside versus outside the answer's block, the answer position fixed, two equal-memory allocations and a 16-bit-key control. A separate CPU recount of the stored E-0022 outputs answers the splice and early-correct questions.
## Tried and dropped
A position-only (recency) explanation is handled as a control rather than a hypothesis, because the answer's position is held fixed. The original test of the problem (reversals in two of three allocation pairs scored by exact match) is deferred until the single-pair probe shows an effect, because it costs about three times as much and exact match saturates at low budgets. Earlier attention-error and retrieval-flip metrics failed (project graveyard); a key-cost metric from this thread would be proposed only if it predicts failures concentrated in exposed blocks, which those metrics did not.
## Open questions and next step
We don't know yet whether the repository groups keys in 128-token blocks counted from the start, or whether it rotates keys first. The probe's planted-spike check settles both. Next: run both experiments and analyze; if C-0112 holds, propose the exposure-tail key-cost metric and the three-pair replication.
~~~

## Vote

Both experiments are designed and ready for the queue. The probe decides C-0113 in its first, very cheap stage and separates C-0112 from C-0114 in the rest, for about 10 GPU-hours. The recount costs nothing. C-0110 and C-0111 stay in this thread, because their recount runs over the same archive and gives a side-reading for C-0112. Nothing else in this thread is worth designing until results arrive, so the next stage is A.

```vote
next: A
focus: [C-0112, C-0113, C-0114, C-0110, C-0111]
reason: "Two experiments are queued: a 10 GPU-hour probe testing whether an extreme text span sharing the answer's key-quantization block changes which equal-memory allocation wins (C-0112 versus the no-exposure and weight-dominance explanations), and a zero-GPU recount of stored lookup and token-limit failures; analyze when they return."
est_cost_gpu_h: 10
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

Sources:
- [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache (arXiv:2402.02750)](https://arxiv.org/html/2402.02750v2)
- [Accurate KV Cache Quantization with Outlier Tokens Tracing (arXiv:2505.10938)](https://arxiv.org/abs/2505.10938)
- [Quantize What Counts: More for Keys, Less for Values (arXiv:2502.15075)](https://arxiv.org/abs/2502.15075)
- Other results from the second search, not used: [KVLinC (arXiv:2510.05373)](https://arxiv.org/pdf/2510.05373), [WUSH-KV (arXiv:2609.38121)](https://arxiv.org/pdf/2609.38121), [KVQuant (arXiv:2401.18079)](https://arxiv.org/pdf/2401.18079v4), [MixKVQ (arXiv:2512.19206)](https://arxiv.org/pdf/2512.19206), [Length, Not Bit Width (NeurIPS 2026)](https://neurips.cc/virtual/2026/173781)
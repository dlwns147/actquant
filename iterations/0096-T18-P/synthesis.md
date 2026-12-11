## Summary of the gate response

The reviewer's three major issues are valid, and I adopt their counter-proposals. Two points differ from their version:

- I keep the same-query oracle mask only as an ungated ceiling.
- A double miss closes the two proposed effects at the tested settings. It no longer "supports" independence.

I could not open the s0le `archs.csv` from this shell, because the file access was denied. The two pruning counts therefore still conflict, and the final text states both:

- My draft counted maximum pruning at 4.548 GiB, in 26 of 36 layers.
- The reviewer counted it at the target budgets 5.155 and 5.762 GiB. There it is 18 and 9 of 36 layers, with only 5 and 2 of those using 2-bit keys.
- The two counts are for different budgets, so they do not contradict each other. The reviewer's counts matter more, because the charter's win test is at 5.155 and 5.762.
- The 2-bit result is therefore tied to a regime the target budgets use less. I added the 3-bit relevance check the reviewer asked for.

The final text also renumbers the claims. The draft used C-0118 and C-0119, but the next free ID in Run info is C-0123, so the new claims are C-0123, C-0124 and C-0125.

```response
- id: I1
  issue: "The 2-bit-only win gate could promote a gain that also appears at 4 bits or that survives removal of the final mask, and a double miss cannot establish independence."
  decision: accept
  reason: "Freezing one depth per layer across bit widths and switching the final mask off on the same dequantized keys turns the noise-substitution story into a direct intervention at almost no extra cost. A double miss only shows that the two effects are absent at the tested settings."
  changed: "Prereg predictions: C-0123 win row now uses n_layers_strict (2-bit gain of at least 10%, no 4-bit gain, gain lost with the final mask off), with the 12 / 3 thresholds kept. Added a 'mask_off' variant and a paired document bootstrap. C-0125 (formerly the null) is restated as 'no coupling at the tested settings' and cannot reach supported on a double miss."
- id: I2
  issue: "The single-shot hook is a different path from the fake-cache prefill (mask fitting window, sink rounding, residual tail), so mask equality against quant_kv_output does not validate the mechanism."
  decision: accept
  reason: "The mechanism claim is about the KIVIFakeCache path, so the emulator must match it. A parity check on one real prefix is cheap and failure correctly gives outcome I."
  changed: "Prereg sanity test (b) now compares the emulator's keep mask, stored keys and post-o_proj output against Qwen3Attention plus KIVIFakeCache on one real prefix and the first decode query. The one-item command gets a --parity flag. Replay uses causal attention over the available prefix, including the current token and the recent full-precision keys."
- id: I3
  issue: "The prompt-tail versus same-query oracle comparison gives the challenger the evaluation queries, and the 16-bit gate cannot show a change in low-bit allocation."
  decision: alternative
  reason: "I adopt the transferred-statistics mask as the gated challenger, since only that mask can be built before decoding. I keep the same-query oracle as a non-gated ceiling, because it costs nothing extra and shows how much any mask could gain. I take the reviewer's point on option ordering, but only as a secondary readout, since the ordering matters only if the gain is real."
  changed: "C-0124 and its prediction rows now use mask_gain_ratio (prompt-tail error divided by transferred-moment error) on 2-bit and 4-bit arms, with the moments pooled from calibration documents 0-7. The oracle-dominance sanity check and the 16-bit staleness gate are removed. Added a secondary readout: Kendall tau of the ordering of (bits, prune) options under a shared byte cap, for the two masks."
```

## Analysis (final)

### What the code does
- **Mask source.** `_think_key_pruner_query_driven` scores channel d by mean(q_d²) × mean(k_d²) over the last 32 prompt queries. It prunes the p lowest-scoring channels, using unquantized post-RoPE keys. [OBS:/login2-data/leesangjun/SJ/actquant/search/model/KIVICache.py:25-68]
- **Order of operations in the fake-cache prefill.** The mask is applied, then the key is Hadamard-rotated, quantized per channel and un-rotated, then masked again. The second mask deletes the quantization noise that lands on pruned channels. [OBS:model/KIVICache.py:1016-1023] [OBS:model/kv_rotation.py:97]
- **Reviewer's check on mask fitting.** The review reports that the real path fits the mask on the prefix without the last 128 tokens and rounds the 8-token sink up to one 128-group after masking. At an 8,192-token prefix the key tail is empty. I could not check this from my shell, so the one-item parity test now decides it. [OBS:review.md]
- **Pruning counts for s0le, our own search pick.**
  - 26 of 36 layers use maximum pruning (64 of 128 channels) at 4.548 GiB. This is my draft's count and is mostly 2-bit keys.
  - At 5.155 and 5.762 GiB the reviewer counts 18 and 9 layers with maximum pruning, of which 5 and 2 use 2-bit keys. [OBS:save/awq_table/2611231600_…_s0le/archs.csv, as counted by the reviewer]

### Derivation (per head, query q, key k, rotated quantization noise ε with per-coordinate variance σ²_b)
After mask, rotate, quantize, un-rotate and mask, the logit error is Δs = −Σ_{pruned} q_d k_d + Σ_{kept} q_d ε_d. Pruning channel d therefore changes the expected squared logit error by about q_d²(k_d² − σ²_b). It helps when the channel's key energy is below the rotated noise floor. Under a ±3 standard deviation range, σ²_b is about a third of mean channel energy at 2 bits and about 1/75 at 4 bits (rough constants). [INFER]

The benefit is capped by the share of query energy sitting on the pruned channels, which may be small. That is the main risk to C-0123.

### Prior evidence and literature
- **Rotation × pruning sign flip.** The repository's own notes report that rotation × ThinK improves 2-bit JSD at prune ≤ 32 (+0.036 → +0.043) and harms it at prune 64 (−0.032). These notes are not audited by this loop. [OBS:search/docs/tests_findings.md:48-52]
- **The knapsack comparator already prices the within-layer interaction.** Dropping the (bits, group) × prune product cost +0.023 JSD below 3 effective KV bits. A bits-conditioned move would therefore at best match what the knapsack does locally. That is why a search-relevant win needs the mask-transfer effect or a change in option ordering. [OBS:search/docs/tests_findings.md:233-242]
- **ThinK and LeanK** show channel pruning stacking with quantization and give no interaction model. [FACT:arXiv:2407.21018] [FACT:arXiv:2508.02215]
- **Dual-QK** is the closest precedent. It studies how rotation hurts channel separation and uses current decode queries to pick channels to read from an already quantized 2-bit cache. It does not study noise deleted by the final mask or transfer of query statistics. [FACT:arXiv:2610.09827]
- **Expected Attention** forecasts future-query statistics for token eviction. This is the precedent for C-0124, but it applies to tokens, not channels. [FACT:arXiv:2510.00636]
- **Query-visibility audit.** Access to the question changes the rankings of eviction methods. [FACT:arXiv:2607.11942]
- **Others.** [FACT:arXiv:2412.12706] (token count against precision, not channels), [FACT:arXiv:2603.18426] (compression order, no KV channel model) and [FACT:arXiv:2106.01335] (pruning attention values, a different tensor).

No paper I found models noise deleted by the final mask as a function of key bits. The novelty claim holds only for these searches.

### Nearest previous attempts
- **G-0011** (channel pricing as metric terms on prose) is closed with a `revive_if` asking for a new mechanism with a prediction on a named observation. C-0123 and C-0124 are mechanism tests that predict a bit-dependent sign and a held-out-query mask gap, which G-0011 never predicted.
- **G-0004** (needle, recall and key-token objectives) failed before. A win on a teacher-forced copy probe therefore stays a diagnostic and does not advance a search metric.
- **The December 1 rate-distortion model** assumed pruning is an additive cost. C-0123 contradicts that assumption.
- **C-0109** (weight-dependent mask turnover, owned by main) is a separate coupling and is not duplicated.

### Hypotheses
| | C-0123 noise-floor substitution | C-0124 transferred-query mask beats prompt-tail mask | C-0125 no coupling at tested settings |
|---|---|---|---|
| Mechanism | The final mask deletes rotated 2-bit noise on pruned channels, so at 2-bit keys moderate pruning lowers error, and the best p falls with bits. | Query statistics pooled from other documents predict later queries better than the 32 prompt-tail queries. | Pruning bias and quantization noise act independently, and the prompt-tail mask is already good enough. |
| Unique prediction | At least 12 of 36 layers gain ≥ 10% at 2 bits, with no 4-bit gain and no gain when the final mask is off. | The transferred mask lowers held-out error by ≥ 15% in the median layer at p = 64. | At most 3 layers show the strict gain, and the mask gain ratio is ≤ 1.03. |
| Falsifier | ≤ 3 strict layers. | Pooled ratio ≤ 1.03. | At least 12 strict layers, or a pooled ratio ≥ 1.15. |
| Prior | Moderate-low (capped by query energy on pruned channels). | Moderate for continuation, lower for copy. | Moderate. |

Solutions are held back until the probe reports, because of the cap of three untested claims. They are a bits-conditioned prune projection if C-0123 holds, and held-out-query pricing of prune depth if C-0124 holds. If either holds, the first test must change the ordering of options under a shared byte cap, and then face a fresh-item comparison against knapsack and grid.

### Open questions and parking lot
- Is maximum pruning in s0le over-pruning for tasks? The first test would be a fresh-six-task comparison of s0le against s0le with prune capped.
- Value-cache pruning coupling, 16K context (T19's scope) and weight-induced mask turnover (C-0109) are parked.

## Ranked shortlist
1. **The single probe below**, about 1–3 GPU-h, separating all three claims.
2. **C-0124**, the most decision-relevant, since neither baseline's prose pricing sees query-distribution mismatch.
3. **C-0123**, clean mechanistically, but possibly small and already priced locally by the knapsack.
4. **C-0125**, the null; it closes the thread if it wins.

## Knowledge updates

```claims-jsonl
{"op":"add","id":"C-0123","kind":"hypothesis","title":"Pruning deletes rotated K-quantization noise","statement":"In the deployed ThinK+KIVI fake-quant path (mask, Hadamard-rotate, per-channel quantize, un-rotate, mask), the second mask deletes the rotated quantization noise on pruned key channels, so at 2-bit keys a frozen moderate prune depth lowers decode-time attention-output error, while at 4-bit keys it does not and with the final mask disabled the 2-bit gain disappears.","status":"hypothesized","evidence":[{"type":"log","ref":"/login2-data/leesangjun/SJ/actquant/search/docs/tests_findings.md:48-52"}],"parents":["C-0116"],"predictions":["With FP V and s0le-5.155 weights on 16 gov_report documents at 8K context, one prune depth per layer chosen at 2 bits on documents 0-7 gives, on documents 8-15, at least 12 of 36 layers with 2-bit error at most 0.90 times the p=0 error, no improvement at 4 bits, and no 10% improvement when the final mask is disabled."],"falsified_by":"Three or fewer of 36 layers meet the strict criterion (2-bit gain of at least 10%, no 4-bit gain, gain lost with the final mask off).","if_true":"Practitioners stacking channel pruning on rotated low-bit keys (ThinK or LeanK with KIVI or RotateKV) would set prune depth from key bit width instead of tuning them independently, and joint searches could drop prune depth as a free per-layer variable.","source":"A"}
{"op":"add","id":"C-0124","kind":"hypothesis","title":"Transferred query moments beat prompt-tail mask","statement":"A ThinK channel mask built from per-layer query second moments pooled on other documents (combined with the new document's key moments) gives lower held-out decode-time attention-output error than the mask fitted on the last 32 prompt queries at the same prune depth, so prompt-tail pricing used by J and the knapsack's sensitivities hides a pruning cost.","status":"hypothesized","evidence":[],"parents":["C-0116"],"predictions":["On 16 gov_report documents at 8K context, with moments pooled from documents 0-7, the median over 36 layers of (prompt-tail mask error) / (transferred mask error) at prune 64 and 2-bit keys is at least 1.15 on documents 8-15, and at least 1.08 on continuation queries alone."],"falsified_by":"The pooled median ratio is 1.03 or lower on documents 8-15.","if_true":"Users of query-driven channel pruning would build the mask from pooled or forecast query statistics, and compression searches would price pruning with transferred rather than prompt-tail queries.","source":"A"}
{"op":"add","id":"C-0125","kind":"hypothesis","title":"No pruning-quantization coupling at tested settings","statement":"In the deployed ThinK+KIVI path on Qwen3-8B at 8K context with 2-4 bit keys, key-channel pruning and K quantization contribute independent attention-output error and the prompt-tail mask is near-optimal for later queries, so no coupling-aware search metric or move would change which equal-memory configurations win.","status":"hypothesized","evidence":[],"parents":["C-0116"],"predictions":["At most 3 of 36 layers meet the strict criterion, and the pooled mask gain ratio at prune 64 is at most 1.03."],"falsified_by":"At least 12 layers meet the strict criterion, or the pooled mask gain ratio is at least 1.15.","if_true":"Joint searches could price the pruning and key-quantization axes separately at attention level.","source":"A"}
{"op":"update","id":"C-0116","status":"open","notes":"Iter 96 (T18 P, after gate): the fake-quant path masks pruned K channels before and after rotated quantization, so pruning also deletes quantization noise. Three hypotheses added (C-0123, C-0124, C-0125); one probe preregistered with strict layer criterion and a transferred-moments mask."}
```

```refs-jsonl
{"id":"arXiv:2407.21018","title":"ThinK: Thinner Key Cache by Query-Driven Pruning"}
{"id":"arXiv:2610.09827","title":"Dual-QK: Sharp Queries and Flat Keys for Prunable 2-bit KV Caches"}
{"id":"arXiv:2412.12706","title":"More Tokens, Lower Precision: Towards the Optimal Token-Precision Trade-off in KV Cache Compression"}
{"id":"arXiv:2603.18426","title":"Prune-then-Quantize or Quantize-then-Prune? Understanding the Impact of Compression Order in Joint Model Compression"}
{"id":"arXiv:2508.02215","title":"LeanK: Learnable K Cache Channel Pruning for Efficient Decoding"}
{"id":"arXiv:2106.01335","title":"On the Distribution, Sparsity, and Inference-time Quantization of Attention Values in Transformers"}
{"id":"arXiv:2510.00636","title":"Expected Attention: KV Cache Compression by Estimating Attention from Future Queries Distribution"}
{"id":"arXiv:2607.11942","title":"How Query Visibility Changes KV-Cache Compression Rankings: A Matched-Budget Audit"}
```

```searches-jsonl
{"query":"KV cache channel pruning combined with quantization interaction key cache ThinK KIVI joint","where":"web","purpose":"closest work for C-0123/C-0125 (pruning x quantization coupling)","found":[{"id":"arXiv:2407.21018","title":"ThinK: Thinner Key Cache by Query-Driven Pruning","relevance":"high","note":"Treats channel pruning as orthogonal to KIVI quantization; no interaction model."},{"id":"arXiv:2508.02215","title":"LeanK: Learnable K Cache Channel Pruning for Efficient Decoding","relevance":"partial","note":"Static learned channel pruning stacked with KIVI; no interaction model."},{"id":"arXiv:2412.12706","title":"More Tokens, Lower Precision: Towards the Optimal Token-Precision Trade-off in KV Cache Compression","relevance":"partial","note":"Token-count vs precision, not channels."}],"conclusion":"Published work treats channel pruning and KV quantization as stackable; no bit-dependent interaction model found."}
{"query":"Hadamard rotation quantization noise pruned channels masking denoising key cache low-bit","where":"web","purpose":"novelty of C-0123 (post-mask noise removal under rotation)","found":[],"conclusion":"Only rotation-for-quantization papers surfaced; none on masking away rotated noise in pruned channels."}
{"query":"Dual-QK Sharp Queries and Flat Keys for Prunable 2-bit KV Caches (abstract fetch)","where":"arXiv","purpose":"closest work: rotation vs channel pruning","found":[{"id":"arXiv:2610.09827","title":"Dual-QK: Sharp Queries and Flat Keys for Prunable 2-bit KV Caches","relevance":"high","note":"Rotation disperses query energy and hurts channel separation; uses current decode queries to select channels to read; does not address noise deletion by the final mask or transfer of query statistics."}],"conclusion":"Closest mechanism is mask quality under rotated queries, distinct from C-0123 and C-0124."}
{"query":"KV cache feature dimension eviction channel selection query covariate shift future queries decode ThinK LeanK","where":"web","purpose":"novelty of C-0124 (future or transferred query statistics for channel masks)","found":[{"id":"arXiv:2510.00636","title":"Expected Attention: KV Cache Compression by Estimating Attention from Future Queries Distribution","relevance":"high","note":"Forecasts future query statistics for token eviction, not channels."},{"id":"arXiv:2607.11942","title":"How Query Visibility Changes KV-Cache Compression Rankings: A Matched-Budget Audit","relevance":"high","note":"Question visibility changes eviction-method rankings."}],"conclusion":"Future-query mismatch is established for token eviction; transfer of query statistics for channel masks under low-bit keys is not found."}
{"query":"quantize-then-prune channel pruning low-bit quantization error removal theory attention keys","where":"web","purpose":"theory precedent for pruning x quantization error interaction","found":[{"id":"arXiv:2603.18426","title":"Prune-then-Quantize or Quantize-then-Prune? Understanding the Impact of Compression Order in Joint Model Compression","relevance":"partial","note":"Order theory for models; no KV channel-mask model."},{"id":"arXiv:2106.01335","title":"On the Distribution, Sparsity, and Inference-time Quantization of Attention Values in Transformers","relevance":"partial","note":"Pruning attention values narrows quantization range; different tensor and mechanism."}],"conclusion":"No prior theory of bit-dependent optimal channel-prune depth."}
```

```matrix-csv
arXiv:2610.09827,"Dual-QK: Sharp Queries and Flat Keys for Prunable 2-bit KV Caches","2-bit KV with dynamic channel pruning","Rotation applied to both Q and K","Rotation disperses query energy and weakens prune selection","Method paper","Does not model noise deletion by the final mask or mask transfer","Closest precedent for C-0123/C-0124"
arXiv:2510.00636,"Expected Attention: KV Cache Compression by Estimating Attention from Future Queries Distribution","Token eviction","Future queries follow a predictable distribution","Forecast query statistics to score cached tokens","Method paper","Tokens, not channels","Precedent for C-0124"
arXiv:2508.02215,"LeanK: Learnable K Cache Channel Pruning for Efficient Decoding","Static K channel pruning","Learned static mask","Stacks with KIVI","Method paper","No interaction model","Orthogonal view (C-0125)"
```


```concept
flowchart LR
  D[gov_report doc 8K] --> M[Qwen3-8B, s0le 5.155 weights]
  M --> K[post-RoPE keys, one layer]
  K --> P["ThinK mask: prompt-tail vs transferred moments (changed)"]
  P --> R["rotate, quantize K at 2/3/4 bits (changed)"]
  R --> P2["final mask on / off (changed)"]
  P2 --> A[attention for later queries]
  A --> E[post-o_proj error vs FP16 cache]
```

~~~brief
**What changed.** The pruning-axis gap now has three concrete, competing explanations. After review, the test also checks that a gain really comes from the mask step and not from something else.
**Question.** How do ThinK key-channel pruning and key-cache quantization combine layer by layer, and could that change which configurations win at equal memory?
**Result.** Three hypotheses:
- Pruning also deletes some of the quantization noise on the pruned channels, so at 2-bit keys moderate pruning lowers attention error and the best prune depth should depend on key bits.
- A mask built from query statistics pooled on other documents beats the mask fitted on the last 32 prompt tokens, which would be a cost our J search and the knapsack's tables cannot see.
- The two effects are independent at the tested settings.

One probe on 16 prose documents (about 1–3 GPU-hours) separates them. Our search pick prunes keys to the maximum in 26 of 36 layers at 4.548 GiB, but only in 18 and 9 layers at 5.155 and 5.762 GiB, with few of those at 2-bit keys, so the effect may matter less where the charter's test is.
**Why we think so.** The pipeline order comes from reading the code, and the reviewer's code reading adds details that the test will confirm. The mechanisms are reasoning only. An unaudited repository note shows a sign flip of the rotation-times-pruning effect at deep pruning. No paper found models either effect.
**What would prove it wrong.** Three or fewer of 36 layers show the 2-bit, mask-dependent gain, and the transferred mask is within 3% of the prompt-tail mask.
**Disagreements.** The reviewer wanted a stricter test and a mask that can be built before decoding. We adopted both. We kept one extra ungated comparison as a ceiling.
**Next.** Run the probe, then decide between a bit-conditioned prune rule and transferred-query pricing, each tested on fresh items against the knapsack and grid.
~~~

~~~research-md
# Pruning-axis coupling (ThinK × K/V quantization) — research overview
## Problem
The project's search space includes ThinK key-channel pruning, but no thread had studied how it interacts with key quantization. Our own search pick (s0le, the lowest-J configuration at each memory budget) prunes keys by the maximum 64 of 128 channels in 26 of 36 layers at 4.548 GiB, and in 18 and 9 layers at the target budgets 5.155 and 5.762 GiB, with only 5 and 2 of those using 2-bit keys. If the axes interact, a search metric or move respecting that could change which equal-memory configurations beat the knapsack and grid baselines.
## What is established
- **Cache pipeline order (read from the code, not an experiment).** The mask is chosen from the last 32 prompt queries on unquantized keys. The cache then masks, Hadamard-rotates, quantizes, un-rotates and masks again, so the second mask deletes quantization noise on pruned channels.
- **Literature (verified papers).** ThinK and LeanK treat pruning as stackable with quantization. Dual-QK studies rotation versus channel selection. Expected Attention forecasts future-query statistics for token eviction. No paper found models noise deleted by the second mask or transfer of query statistics for channel masks.
- Nothing in this thread is backed by an audited experiment yet.
## Current hypotheses
- **C-0123, noise deletion (hypothesized; reasoning only).** At 2-bit keys a frozen moderate prune depth lowers error only through the final mask, and not at 4 bits.
- **C-0124, transferred-query mask (hypothesized; reasoning only).** A mask from pooled query statistics beats the prompt-tail mask on later queries.
- **C-0125, no coupling at tested settings (hypothesized).**

One preregistered probe decides: 16 prose documents, 8K context, s0le 5.155 GiB weights, values in FP16.
- C-0123 wins at ≥ 12 of 36 strict layers and is killed at ≤ 3.
- C-0124 wins if the median prompt-tail to transferred error ratio at prune 64 is ≥ 1.15 (continuation ≥ 1.08), and is killed at ≤ 1.03.
## Tried and dropped
- Earlier channel "prices" (local write prices, value-channel energy, pruner-channel scores) failed as metric terms (graveyard G-0011). The new claims are mechanism tests with predictions those attempts did not make.
- The December 1 rate-distortion model treated pruning as a fixed additive cost; C-0123 contradicts that assumption.
## Open questions and next step
- Run the probe (about 1.5 GPU-hours on L40S).
- If C-0123 holds, test a bit-conditioned prune rule as a search move. If C-0124 holds and changes option ordering under a byte cap, test transferred-query pricing of prune depth on the fresh six-task verdict with locked picks. If both fail, close the thread.
- Parked: value-cache pruning coupling, 16K context (T19) and weight-induced mask turnover (C-0109, main).
~~~

## Vote

The probe is the only useful next action for this thread, and it is cheap. The experiment queue will run it and the thread then moves to analysis. I do not split, because one experiment separates all three claims. Priority stays normal, since the benchmark relevance comes only after the follow-up. If C-0124 holds, it affects how T17 (decision-level metric) and T16 (search efficiency) price pruning.

```vote
next: A
focus: [C-0123, C-0124, C-0125]
reason: "Analyze the layer-by-layer probe that decides whether key pruning substitutes for key bits through the final mask (C-0123), whether a transferred-query mask beats ThinK's prompt-tail mask (C-0124), or neither (C-0125)."
est_cost_gpu_h: 2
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
# Preregistration — ThinK x K-quantization coupling probe (noise deletion vs transferred-query mask vs no coupling)

**In plain words:** We emulate, layer by layer, how Qwen3-8B's cached keys are pruned (ThinK) and quantized (rotated KIVI) and measure attention-output error for queries that come after the prompt. We test two things. First, does pruning lower error at 2-bit keys only when the final mask is applied, which would make pruning depth and key bits substitutes? Second, does a mask built from query statistics pooled on other documents beat the mask fitted on the last 32 prompt queries? If neither holds, the two axes behave independently at these settings and the thread closes.

- Type: discriminative
- Target claims: C-0123, C-0124, C-0125
- Code change: small (new probe adapted from an existing one)
- Depends on: none
- Size: 16 gov_report documents (8,192-token context) × 36 layers × 8 KV heads; 64 continuation and 64 copy query positions per document. The probe is split 8 / 8: depths and query moments come from documents 0-7, evaluation is on documents 8-15. Noise is estimated by a paired document bootstrap (expected a few percent per ratio [SPEC]), so the 10% layer threshold is about 2 SE. The layer-count thresholds (≥ 12 win, ≤ 3 kill of 36) are far apart. Win 1.15 and kill 1.03 on the mask ratio are separated by about 3 SE.
- Inputs:
  - `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/2611231600_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_s0le/archs.csv` (s0le arch at 5.155, used for weights only)
  - `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/Qwen3-8B_w234_g128_pileval128x512_asym_bf16/` (AWQ table)
  - `/login2-data/leesangjun/SJ/actquant/search/config/qwen3.json`
  - container-local `/SSD/huggingface/Qwen/Qwen3-8B` (the path `tests/rot_layer_probe.py` uses; availability confirmed at the smoke test)
  - HF dataset `launch/gov_report` test split, as in `tests/rot_layer_probe.py`
- Start from: `tests/rot_layer_probe.py` (evaluator setup, rotation enable, post-o_proj error). New file `tests/rloop/thinkq_probe.py` that:
  1. loads the 5.155 s0le arch (budget_idx 3);
  2. builds `doc[:8192] + doc[8192:8256]` (continuation) and `doc[:8192] + doc[2048:2112]` (copy);
  3. emulates K exactly as `KIVIFakeCache._update_prefill` (mask, rotated `fake_quant` with sink alignment and tail as in the code, mask again) and V in FP16;
  4. adds a `mask_off` variant (reuse the dequantized keys, skip the final mask);
  5. builds the transferred mask from per-layer per-KV-head query second moments pooled on documents 0-7 (positions 8192-8256 of both sequences), combined with the new document's key second moments;
  6. evaluates attention causally over the available prefix for positions 8192-8256;
  7. also records a same-query oracle mask as an ungated ceiling.
- One-item command: `bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/thinkq_probe.py --n_doc 1 --layers 0 17 35 --parity --out save/rloop/T18_thinkq_onecheck.npz"`
- Expected fields: per (doc, layer, query_set ∈ {cont, copy}, kbits ∈ {2, 3, 4, 16}, p ∈ {0, 16, 32, 48, 64}, mask ∈ {window, transferred, oracle}, final_mask ∈ {on, off}): `err` (squared post-o_proj output error vs unpruned FP16 K/V), `sig` (reference output energy); plus sanity scalars `sanity_fp_p0_err` and `parity_mask_match`, `parity_key_maxabs`, `parity_out_relerr`.
- Question: Does pruning lower 2-bit key attention error through the final mask, and does a transferred-query mask beat the prompt-tail mask?

## Machine-readable predictions
```predictions
- claim: C-0123
  role: win
  metric: n_layers_strict
  group: k2_g128
  direction: above
  threshold: 11.5
  why: "At least 12 of 36 layers gain at least 10% at 2 bits from a frozen prune depth, with no 4-bit gain and no gain when the final mask is off, so noise deletion is a real bits-dependent coupling."
- claim: C-0123
  role: kill
  metric: n_layers_strict
  group: k2_g128
  direction: below
  threshold: 3.5
  why: "Three or fewer layers show the strict effect, so noise deletion is too small to matter."
- claim: C-0124
  role: win
  metric: mask_gain_ratio_p64_pooled
  group: transferred_vs_window
  direction: above
  threshold: 1.15
  why: "The prompt-tail mask costs at least 15% more held-out error than a mask built from transferred query statistics."
- claim: C-0124
  role: win
  metric: mask_gain_ratio_p64_cont
  group: transferred_vs_window
  direction: above
  threshold: 1.08
  why: "The gain is not confined to teacher-forced copying (a gain only on copying is a diagnostic, given G-0004)."
- claim: C-0124
  role: kill
  metric: mask_gain_ratio_p64_pooled
  group: transferred_vs_window
  direction: below
  threshold: 1.03
  why: "The prompt-tail mask is already as good as a transferred mask, so mask transfer is not a hidden pruning cost."
- claim: C-0125
  role: win
  metric: n_layers_strict
  group: k2_g128
  direction: below
  threshold: 3.5
  why: "No strict bits-dependent pruning benefit."
- claim: C-0125
  role: kill
  metric: mask_gain_ratio_p64_pooled
  group: transferred_vs_window
  direction: above
  threshold: 1.15
  why: "A large mask-transfer gap is a coupling the independence view denies."
- claim: C-0123
  metric: n_layers_prune_helps_k3
  group: k3_g128
  direction: above
  threshold: 0
  why: "Shown, not used for the verdict: the 3-bit count is the relevance check, because s0le uses mostly 3-4 bit keys at the target budgets."
```

## Hypotheses under test & predictions
| Hypothesis (claim id) | Predicted outcome if true | Predicted outcome if false |
|---|---|---|
| C-0123 noise deletion | ≥ 12 strict layers at K2 | ≤ 3 strict layers |
| C-0124 transferred mask | pooled ratio ≥ 1.15 and continuation ratio ≥ 1.08 | pooled ratio ≤ 1.03 |
| C-0125 no coupling | ≤ 3 strict layers and ratio ≤ 1.03 | either of the above |

## Design
- **Manipulated variable:** per layer, K bits {2, 3, 4, 16} (group 128) × prune depth {0, 16, 32, 48, 64} × mask source {prompt-tail window, transferred moments, oracle (ungated)} × final mask {on, off}.
- **Controlled variables:** upstream stream fixed to the s0le 5.155 arch; V in FP16; Hadamard rotation on; sink 8 (rounded to one group after masking, as the code does); bf16 model with float32 error math; the same FP16 reference for all arms.
- **Depth selection:** one nonzero depth per layer, chosen at 2 bits on documents 0-7 as argmin of pooled continuation and copy error, then frozen and applied at 4 bits and with the final mask off.
- **Strongest simple baseline:** the same layer and bits at p = 0 (for C-0123), and the prompt-tail mask at the same depth and bits (for C-0124).
- **Strict layer:** the 2-bit error at the frozen depth is ≤ 0.90 of the p = 0 error; the 4-bit error is not below the p = 0 error; and the 2-bit error with the final mask off is above 0.90 of the p = 0 error.
- **Model / data:** Qwen3-8B, 16 gov_report test documents with at least 8,256 tokens (shuffle seed 1). No verdict items are used.
- **Seeds / independent items:** 16 documents (8 calibration, 8 evaluation); no other randomness; 1,000 paired document bootstrap resamples for stability of the counts.
- **Known-answer / sanity tests:**
  - (a) kbits = 16, p = 0 gives err ≤ 1e-6 × sig.
  - (b) Parity on one real prefix against `Qwen3Attention` + `KIVIFakeCache`: identical keep mask, stored key max-abs difference ≤ 1e-3, first-decode-query post-o_proj relative error ≤ 1e-3.
  - (c) A planted check: adding synthetic noise only on pruned channels leaves the final-mask-on error unchanged and changes the mask-off error.
  - Any failure gives outcome I (inconclusive).

## Metrics
- **Primary:** `n_layers_strict` per K bits group; `mask_gain_ratio_p64_pooled` and `mask_gain_ratio_p64_cont`, defined as the median over layers of err(window mask) / err(transferred mask) at p = 64 and 2-bit keys on documents 8-15.
- **Secondary:** the same ratios at 4 bits; the ratio for copy queries alone; the oracle ceiling ratio; Kendall tau between the orderings of the (bits, prune) options under a shared byte cap for the two masks; the analytic noise-floor count versus the measured best p (Spearman); the 3-bit strict count.

## Decision rule (outcome → next action)
| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| C-0123 win, C-0124 kill | Bits and prune are substitutes through the final mask; the prompt-tail mask is fine | C-0123 supported (at the gate), C-0125 refuted | P: bit-conditioned prune projection, first tested against knapsack and grid on fresh items |
| C-0124 win (either C-0123 outcome) with option ordering changed under the byte cap | Prompt-tail pricing hides a pruning cost | C-0124 supported (at the gate), C-0125 refuted | P: transferred-query pricing of prune depth, first PoC on the fresh six-task verdict with locked picks |
| C-0124 win with no ordering change | Attention-level gain only | none (stay hypothesized) | P: decide whether a search move is worth testing |
| Both kills | No coupling at the tested settings | C-0123, C-0124 refuted; C-0125 stays hypothesized | STOP this thread; tell main that prune can be priced separately at attention level |
| Between thresholds, or a sanity failure | Inconclusive | none | D: redesign (16K context, more documents) |

## Budget
- Max GPU-hours: 3 (L40S, QOS normal; expected about 1.5, as the final-mask-off variant reuses dequantized keys)
- Max wall-clock: 6 h including queue

## Pseudocode
```
ev = LlamaEvaluator(... as rot_layer_probe ...); KR.enable_kv_rotation('kv')
mod = ev.sample(s0le_arch[budget=5.155]); mod.config.use_cache=False
parity_check(one real prefix vs Qwen3Attention+KIVIFakeCache)      # sanity (b)
pass 1 (docs 0-7): collect per-layer per-KV-head query second moments M_q from positions 8192-8256
for doc in docs(16, len>=8256, seed=1):
  for qset, seq in [('cont', doc[:8192]+doc[8192:8256]), ('copy', doc[:8192]+doc[2048:2112])]:
    hook(layer l, q, k, v):
      K, V = k[:,:,:8192], v[:,:,:8192]; Qh = q[:,:,8192:8256]; Qw = q[:,:,8160:8192]
      Oref = attn_causal(Qh, K, V)
      for b in [2,3,4,16]; for p in [0,16,32,48,64]:
        for src in ['window','transferred','oracle']:
          m = think_mask(K, scores(src), p)
          Kd = fake_quant_rot(m*K, g=128, bits=b, sink=8)
          for fm in ['on','off']:
            Kq = m*Kd if fm=='on' else Kd
            err[...] = ||o_proj(attn_causal(Qh,Kq,V)) - o_proj(Oref)||^2
compute n_layers_strict (depth from docs 0-7), mask_gain ratios (docs 8-15), bootstrap, sanity (a)-(c)
```
~~~

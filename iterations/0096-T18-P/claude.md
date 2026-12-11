# T18 — Proposal: how ThinK channel pruning and K/V quantization compound (Stage P, iteration 96)

## Summary
I read this repository's ThinK and KIVI cache code to see how the two operations combine in practice. In the deployed fake-quant path, the pruned K channels are zeroed. The key is then Hadamard-rotated, quantized per channel, un-rotated, and masked again. The second mask throws away whatever quantization noise falls on the pruned channels. So pruning is not an independent error source: it also removes noise, in a way that depends on the bit width.

From this I derive three competing hypotheses:
- **C-0118:** at 2-bit keys, pruning low-energy channels lowers the attention error.
- **C-0119:** ThinK's mask, fitted on the last 32 prompt queries, fails later answer-time queries. Prose-based pricing used by both J and the knapsack's sensitivity tables cannot see this.
- **C-0120, the null:** the two errors are orthogonal, as the ThinK and LeanK papers assume.

One preregistered L40S probe (about 1–3 GPU-h, code change small) separates all three. Confidence is moderate: the code facts are certain, but whether the denoising beats the pruning bias is unknown.

## Analysis

### What the code actually does (verified this session)
- **Where the mask comes from.** `_think_key_pruner_query_driven` in `model/KIVICache.py:25-68` scores channel d by mean(q_d²) × mean(k_d²). It uses the last 32 queries of the prompt and prunes the p lowest-scoring channels. The mask is computed from the unquantized post-RoPE keys, so K/V quantization never changes the mask; weight quantization can (that is C-0109's territory) [OBS:/login2-data/leesangjun/SJ/actquant/search/model/qwen3_kivi.py:65-103].
- **Order of operations.** `KIVIFakeCache._update_prefill` (`KIVICache.py:1016-1023`) applies mask → `fake_quant` (excluding the 8 sink tokens) → mask again. With rotation on, `fake_quant` is `unrot(quant(rot(x)))` (`model/kv_rotation.py:97`). The quantization noise is therefore spread across all 128 coordinates, and the second mask deletes the part that lands on pruned channels [OBS:model/KIVICache.py, model/kv_rotation.py].
- **Prefill vs decode.** Prefill attention uses full Q and K. Only decode-time queries see the pruned and quantized cache (`qwen3_kivi.py:66-67`). The newest 32 tokens (ThinK residual) and the newest 128 tokens (KIVI residual) stay full precision [OBS:utils/func.py:280-340].
- **The axis is heavily used.** Our own search pick s0le at 4.548 GiB prunes K by 64 of 128 channels (the maximum option) in 26 of 36 layers, mostly with 2-bit keys [OBS:save/awq_table/2611231600_…_s0le/archs.csv row 0]. I did not count the 5.155 / 5.762 rows. Cheapest check: the same CSV, one line of Python.

### Derivation (per head, decode query q, key k, rotated quantization noise ε with per-coordinate variance σ²_b)
After mask–rotate–quantize–unrotate–mask, the logit error is

  Δs = −Σ_{d∈pruned} q_d k_d + Σ_{d∈kept} q_d ε_d.

The first term is the pruning bias. The second is the quantization noise restricted to the kept channels, with variance σ²_b Σ_kept q_d².

Pruning channel d therefore changes the expected squared logit error by about q_d²(k_d² − σ²_b). Pruning helps whenever the channel's key energy is below the rotated quantization noise floor, k_d² < σ²_b [INFER].

For uniform b-bit quantization with a range of about ±3 standard deviations:
- at 2 bits, σ²_b is roughly a third of the mean channel energy;
- at 4 bits, it is roughly 1/75 [INFER; constants are a rough approximation].

So at 2 bits, channels whose energy is below about a third of the mean are cheaper pruned than kept. At 4 bits almost none are. The optimal prune dimension should fall as K bits rise. This is a non-additive coupling, and the December 1 rate-distortion precondition explicitly assumed the opposite (pruning as "a constant per dropped fraction") [OBS:context/INDEX.md, LEDGER 12-01 RDG entry].

The size of the benefit is limited by how much query energy sits on the pruned channels. ThinK keeps high-q²k² channels, so the removed noise share is the query-energy share of the pruned channels, not p/128. That share may be small. This is the main risk to C-0118 [INFER].

### Prior evidence in the repository (the PI's own docs, not audited by this loop)
- **Rotation × pruning sign flip.** Rotation × ThinK was beneficial at prune ≤ 32 (2-bit JSD gain +0.036 → +0.043) but turned harmful at prune = 64 (−0.032) [OBS:search/docs/tests_findings.md:48-52]. So the coupling exists at the J level and changes sign with p. That weighs against C-0120 at the fidelity level, but says nothing about decode-time queries.
- **The knapsack already prices the within-layer coupling.** Its per-layer options are the measured (bits, group) × prune product. Dropping that interaction cost +0.023 JSD at effective KV bits below 3 [OBS:search/docs/tests_findings.md:233-242]. This describes the comparator's design only; none of its configs are used.
  - **Consequence:** a C-0118-derived move would at best give our search what the knapsack already does locally. The part neither baseline sees is C-0119. Both J and the knapsack's sensitivities measure pruning with prose queries drawn from the same distribution as ThinK's observation window [INFER].

### Literature (searched this session)
- **ThinK** treats channel pruning as orthogonal to quantization and reports ThinK + KIVI as stackable; it says nothing about pruning removing quantization noise [FACT:arXiv:2407.21018].
- **LeanK** (static learned channel pruning) also composes with KIVI without an interaction model [FACT:arXiv:2508.02215].
- **Dual-QK** identifies the conflict that rotation for quantization disperses query energy and weakens channel separation for pruning. That is about mask quality under query rotation, not the post-mask denoising in this code path [FACT:arXiv:2610.09827].
- **More Tokens, Lower Precision** studies the token-count × precision trade-off, not channels [FACT:arXiv:2412.12706].
- **Prune-then-Quantize or Quantize-then-Prune?** studies the effect of compression order on weights and models in general; the abstract gives no KV or channel-mask model [FACT:arXiv:2603.18426].
- **Attention-value pruning before quantization** narrows the quantization range, a different mechanism on a different tensor [FACT:arXiv:2106.01335].

No paper I found models pruned-channel noise removal under rotate-then-mask, or ThinK window-to-decode mask mismatch, as a function of K bits. The novelty of both mechanisms holds for these searches only.

### Nearest previous attempts and the graveyard
- **G-0011** (local write prices, value-channel energy, pruner-channel scores B and T) priced channels as metric terms on prose. It is closed with `revive_if`: "a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation". C-0118 and C-0119 are mechanism tests, not prices, and they predict a bits-dependent sign of the pruning effect (C-0118) and a held-out-query mask gap (C-0119). G-0011 predicted neither.
- **G-0128** (length laws, pruning position) concerned length, not bits × prune.
- **The 12-01 RDG model** assumed additive pruning cost; C-0118 directly contradicts it.
- **C-0109** (weight-dependent mask turnover, owned by main) is a separate coupling. I do not duplicate it.

### Hypotheses

| | C-0118 noise-floor substitution | C-0119 window-to-decode mask mismatch | C-0120 orthogonal / inert (boring null) |
|---|---|---|---|
| Mechanism | The second mask removes rotated K-quantization noise on pruned channels, so at low K bits pruning low-energy channels reduces attention error; the optimal p falls with bits | The mask is fitted to the 32 prompt-tail queries; later queries (continuation, long-range copy) load on pruned channels, so held-out pruning error far exceeds what a mask fitted on those queries would give | Pruning bias and quantization noise act independently: error is monotone in p at every bit width and the window mask is near-optimal for later queries |
| Unique prediction | At 2-bit K, the error vs p curve dips below p=0 in many layers; at 4-bit it does not | Window-mask error / oracle-mask error at p=64 on copy queries ≫ 1, independent of bits | Neither the dip nor the gap |
| Falsifier | ≤ 3 of 36 layers show a held-out ≥ 10 % error reduction from any p>0 at 2-bit K | Median ratio ≤ 1.15 | Either of the other two winning |
| Existing evidence | J-level sign flip of rotation × prune [OBS:docs/tests_findings.md:48-52]; derivation [INFER] | ThinK fixes one observation window [FACT:arXiv:2407.21018]; s0le prunes to the max in 26/36 layers [OBS:s0le archs.csv] | ThinK / LeanK "orthogonal" claims [FACT:arXiv:2407.21018][FACT:arXiv:2508.02215] |
| Prior | Moderate-low: the benefit is capped by the query-energy share of the pruned channels | Moderate: prose continuation is close to the window, copy queries are not | Moderate at attention level |

**Discrimination table** (columns = measurements from the one probe):

| | 2-bit error dip vs p (held-out half) | 4-bit error dip | Window / oracle mask ratio (copy queries) |
|---|---|---|---|
| C-0118 | ≥ 12 layers | ≤ 4 layers | any |
| C-0119 | any | any | ≥ 1.5 |
| C-0120 | ≤ 3 layers | ≤ 3 layers | ≤ 1.15 |

All three columns come from one forward-hook probe, under 3 GPU-h. That is the highest discriminative power per GPU-hour available.

**Solutions held back until the probe reports** (kept out of the ledger because of the 3-untested-claims cap):
- **If C-0118 holds:** a bit-conditioned prune projection. Each layer's prune dimension is set from its K bits by the noise-floor rule k_d² < σ²_b, computed from FP16 statistics. This removes 36 free dimensions from the search (a search-METHOD gain, relevant to T16).
- **If C-0119 holds:** price pruning with benchmark-free held-out queries (continuation plus copied spans), and test whether that re-ranks equal-memory configs that differ mainly in prune depth.

## Open questions
- **Is s0le's maximal pruning over-pruning for tasks?** Not testable from prose alone. Cheapest step after this probe: a fresh-six-task comparison of s0le vs s0le with prune capped by the derived rule.
- **V pruning coupling.** Per-token groups that include zeroed channels, and the same rotate-then-mask path, are untested. Parked until K is settled.
- **Length dependence.** The probe uses 8K context (enough gov_report docs). The 16K check belongs to T19's scope if it matters.

## Ranked shortlist
1. **The prereg below:** one probe separates all three hypotheses for ≤ 3 GPU-h.
2. **C-0119:** the most decision-relevant, because neither baseline's prose pricing sees it.
3. **C-0118:** mechanistically clean but possibly small, and the knapsack already prices the coupling locally.
4. **C-0120:** the null; it closes the thread if it wins.

## Parking lot
- V-pruning coupling.
- Weight → mask turnover (C-0109, main thread).

## Knowledge updates

```claims-jsonl
{"op":"add","id":"C-0118","kind":"hypothesis","title":"Pruning removes rotated K-quantization noise","statement":"In the deployed ThinK+KIVI fake-quant path (mask, Hadamard-rotate, per-channel quantize, un-rotate, mask), pruning a key channel removes the rotated quantization noise on that channel, so at 2-bit keys pruning channels whose key energy is below the quantization noise floor lowers decode-time attention-output error, while at 4-bit keys it does not; the error-minimizing prune dimension therefore falls as K bits rise.","status":"hypothesized","evidence":[{"type":"log","ref":"/login2-data/leesangjun/SJ/actquant/search/docs/tests_findings.md:48-52"}],"parents":["C-0116"],"predictions":["With FP V and s0le-5.155 weights on 16 gov_report docs at 8K context, choosing p* on docs 0-7 and evaluating on docs 8-15, at least 12 of 36 layers have attention-output error at (K2,g128,p*) at most 0.90 times the error at (K2,g128,p=0) on held-out continuation and copy queries, and at most 4 layers do so at K4."],"falsified_by":"3 or fewer of 36 layers show a held-out error reduction of at least 10% from any prune dimension greater than zero at 2-bit keys.","if_true":"KV-compression practitioners who stack channel pruning on rotated low-bit keys (ThinK/LeanK with KIVI/RotateKV) would set prune depth from the key bit width instead of tuning the two independently, and joint compression searches could drop prune depth as a free per-layer variable.","source":"A"}
{"op":"add","id":"C-0119","kind":"hypothesis","title":"ThinK window mask fails later queries","statement":"ThinK's key-channel mask, fitted to the last 32 prompt queries, serves later decode-time queries poorly: on held-out long-range copy queries the pure-pruning attention-output error at prune 64 is much larger than with a mask fitted on those queries themselves, independently of key bits, so prose-window-based pricing (J and per-layer prose sensitivities) under-prices pruning for answer-time queries.","status":"hypothesized","evidence":[],"parents":["C-0116"],"predictions":["Median over 36 layers of (pure-prune error at p=64 with the window mask) / (pure-prune error at p=64 with an oracle mask fitted on the same held-out copy queries) is at least 1.5 on 16 gov_report docs at 8K context."],"falsified_by":"The median window-mask to oracle-mask error ratio on held-out copy queries at prune 64 is 1.15 or lower.","if_true":"Users of query-driven channel pruning (ThinK and successors) would refit or widen the mask's observation window at answer time, and compression searches would price pruning with held-out queries rather than prompt-tail prose.","source":"A"}
{"op":"add","id":"C-0120","kind":"hypothesis","title":"Pruning and K-quantization act independently","statement":"In the deployed ThinK+KIVI path, key-channel pruning and K quantization contribute independent attention-output error: error is non-decreasing in prune dimension at every key bit width, and ThinK's prompt-tail mask is near-optimal for later queries, so no coupling-aware search metric or move would change which equal-memory configurations win.","status":"hypothesized","evidence":[],"parents":["C-0116"],"predictions":["At most 3 of 36 layers show a held-out 10% error reduction from pruning at 2-bit keys, and the median window-mask to oracle-mask error ratio on copy queries at prune 64 is at most 1.15."],"falsified_by":"At least 12 layers show the 2-bit pruning dip, or the window-to-oracle mask ratio is at least 1.5.","if_true":"KV-compression papers' treatment of channel pruning and quantization as orthogonal would be confirmed for rotated low-bit keys, and joint searches could price the two axes separately.","source":"A"}
{"op":"update","id":"C-0116","status":"open","notes":"Iter 96 (T18 P): code read shows the fake-quant path masks pruned K channels before and after rotated quantization, so pruning also deletes quantization noise; three competing hypotheses added (C-0118 noise-floor substitution, C-0119 window-to-decode mask mismatch, C-0120 orthogonal null), one probe preregistered."}
```

```refs-jsonl
{"id":"arXiv:2407.21018","title":"ThinK: Thinner Key Cache by Query-Driven Pruning"}
{"id":"arXiv:2610.09827","title":"Dual-QK: Sharp Queries and Flat Keys for Prunable 2-bit KV Caches"}
{"id":"arXiv:2412.12706","title":"More Tokens, Lower Precision: Towards the Optimal Token-Precision Trade-off in KV Cache Compression"}
{"id":"arXiv:2603.18426","title":"Prune-then-Quantize or Quantize-then-Prune? Understanding the Impact of Compression Order in Joint Model Compression"}
{"id":"arXiv:2508.02215","title":"LeanK: Learnable K Cache Channel Pruning for Efficient Decoding"}
{"id":"arXiv:2106.01335","title":"On the Distribution, Sparsity, and Inference-time Quantization of Attention Values in Transformers"}
```

```searches-jsonl
{"query":"KV cache channel pruning combined with quantization interaction key cache ThinK KIVI joint","where":"web","purpose":"closest work for C-0118/C-0120 (pruning x quantization coupling)","found":[{"id":"arXiv:2407.21018","title":"ThinK: Thinner Key Cache by Query-Driven Pruning","relevance":"high","note":"Treats channel pruning as orthogonal to KIVI quantization; no interaction model."},{"id":"arXiv:2508.02215","title":"LeanK: Learnable K Cache Channel Pruning for Efficient Decoding","relevance":"partial","note":"Static learned channel pruning stacked with KIVI; no interaction model."},{"id":"arXiv:2412.12706","title":"More Tokens, Lower Precision: Towards the Optimal Token-Precision Trade-off in KV Cache Compression","relevance":"partial","note":"Token-count vs precision trade-off, not channels."},{"id":"arXiv:2610.12338","title":"VFold: Symmetry-Aware Cross-Layer Value Cache Compression","relevance":"partial","note":"Reports ThinK combined with value merging is worse than either alone; snippet only."}],"conclusion":"Published work treats channel pruning and KV quantization as stackable; no bit-dependent interaction model found."}
{"query":"Hadamard rotation quantization noise pruned channels masking denoising key cache low-bit","where":"web","purpose":"novelty of C-0118 (post-mask noise removal under rotation)","found":[],"conclusion":"Only rotation-for-quantization papers (OSCAR, RotateKV, FlagRot) surfaced; none on masking away rotated noise in pruned channels."}
{"query":"arXiv 2610.09827 Dual-QK Sharp Queries and Flat Keys Prunable 2-bit KV Caches (plus abstract fetch)","where":"arXiv","purpose":"closest work: rotation vs channel pruning","found":[{"id":"arXiv:2610.09827","title":"Dual-QK: Sharp Queries and Flat Keys for Prunable 2-bit KV Caches","relevance":"high","note":"Rotation disperses query energy and hurts channel separation; does not address noise removal or mask staleness."}],"conclusion":"Closest mechanism is mask quality under rotated queries, distinct from C-0118 and C-0119."}
{"query":"quantize-then-prune channel pruning low-bit quantization error removal pruning reduces quantization error attention keys theory (plus fetch of arXiv:2603.18426 abstract)","where":"web","purpose":"theory precedent for pruning x quantization error interaction","found":[{"id":"arXiv:2603.18426","title":"Prune-then-Quantize or Quantize-then-Prune? Understanding the Impact of Compression Order in Joint Model Compression","relevance":"partial","note":"Compression-order theory for models; abstract gives no KV/channel-mask model."},{"id":"arXiv:2106.01335","title":"On the Distribution, Sparsity, and Inference-time Quantization of Attention Values in Transformers","relevance":"partial","note":"Pruning attention values narrows quantization range; different tensor and mechanism."}],"conclusion":"No prior theory of bit-dependent optimal channel-prune depth or of ThinK window-to-decode mask mismatch."}
```

```matrix-csv
arXiv:2610.09827,"Dual-QK: Sharp Queries and Flat Keys for Prunable 2-bit KV Caches","2-bit KV with dynamic channel pruning","Rotation applied to both Q and K","Rotation disperses query energy and weakens prune selection","Method paper","Does not model noise removal by masking or mask staleness","Closest precedent for C-0118/C-0119; different mechanism"
arXiv:2603.18426,"Prune-then-Quantize or Quantize-then-Prune? Understanding the Impact of Compression Order in Joint Model Compression","Joint pruning+quantization of models","Weaker perturbation first","Order changes interaction error","Theory + experiments","No KV channel-mask setting","General order theory; does not cover rotate-then-mask KV caches"
arXiv:2508.02215,"LeanK: Learnable K Cache Channel Pruning for Efficient Decoding","Static K channel pruning","Learned static mask","Stacks with KIVI","Method paper","No interaction model","Treats axes as orthogonal (C-0120 view)"
```

~~~prereg
# Preregistration — ThinK x K-quantization coupling probe (noise-floor vs mask staleness vs orthogonal)

**In plain words:** We emulate, layer by layer, how Qwen3-8B's cached keys are pruned (ThinK) and quantized (rotated KIVI), and measure attention-output error for queries that come after the prompt: a natural continuation and a verbatim copy of an earlier passage. Three outcomes are possible. If pruning lowers error at 2-bit keys, pruning and bit width are substitutes. If the prompt-tail mask is far worse than one fitted on the later queries, existing prose-based pricing misses the real cost of pruning. If neither happens, the two axes are independent and the thread closes.

- Type: discriminative
- Target claims: C-0118, C-0119, C-0120
- Code change: small (new probe adapted from an existing one)
- Depends on: none
- Size: 16 gov_report test documents (8,192-token context) × 36 layers × 32 query heads; query sets are 64 continuation and 64 copy positions per document.
  - C-0118 is decided per layer by a paired ratio: p* is chosen on docs 0–7 and the ratio is evaluated on docs 8–15. The paired ratio's document-bootstrap SE is expected at a few percent [SPEC], so the 10 % threshold is at least about 2 SE.
  - The layer-count thresholds (≥ 12 win, ≤ 3 kill, out of 36) are far apart.
  - The C-0119 ratio is a median over 36 layers of paired ratios: win 1.5 vs kill 1.15.
- Inputs:
  - `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/2611231600_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_s0le/archs.csv` (s0le arch at 5.155, used for weights only)
  - `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/Qwen3-8B_w234_g128_pileval128x512_asym_bf16/` (AWQ table)
  - `/login2-data/leesangjun/SJ/actquant/search/config/qwen3.json`
  - Container-local `/SSD/huggingface/Qwen/Qwen3-8B` (the same path `tests/rot_layer_probe.py` uses; not visible from the login node)
  - HF dataset `launch/gov_report` (test split, as in `tests/rot_layer_probe.py`)
- Start from: `tests/rot_layer_probe.py`. Keep its evaluator setup, rotation enable, `quant_kv_output` hook and post-o_proj error. Write a new file `tests/rloop/thinkq_probe.py` that:
  1. loads only the 5.155 s0le arch (budget_idx 3);
  2. builds two sequences per doc: `doc[:8192] + doc[8192:8256]` (continuation) and `doc[:8192] + doc[2048:2112]` (copy);
  3. in the hook, computes its own mask from context keys [0, 8192) and window queries [8160, 8192) with `_think_key_pruner_query_driven`;
  4. emulates K exactly as `KIVIFakeCache._update_prefill`: mask → `KU.fake_quant` (rotated, channel axis, group 128, sink 8 FP, tail of 8192 mod 128 FP) → mask;
  5. sets V to FP16 in all variants;
  6. evaluates attention for query positions [8192, 8256) over context keys only;
  7. adds an oracle mask fitted on the held-out queries themselves.
- One-item command: `bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/thinkq_probe.py --n_doc 1 --layers 0 17 35 --out save/rloop/T18_thinkq_onecheck.npz"`
- Expected fields: per (doc, layer, query_set ∈ {win, cont, copy}, kbits ∈ {2, 3, 4, 16}, p ∈ {0, 16, 32, 48, 64}, mask ∈ {window, oracle}): `err` (squared post-o_proj attention-output error vs unpruned, unquantized K/V) and `sig` (reference output energy); plus the sanity scalars `sanity_fp_p0_err` and `mask_match`.
- Question: Does key-channel pruning reduce 2-bit attention error (substitution), fail later queries because of a stale window mask, or do neither?

## Machine-readable predictions
```predictions
- claim: C-0118
  role: win
  metric: n_layers_prune_helps
  group: k2_g128
  direction: above
  threshold: 11.5
  why: "At least 12 of 36 layers lower held-out 2-bit error by 10% or more through pruning, so prune depth and key bits are substitutes."
- claim: C-0118
  role: kill
  metric: n_layers_prune_helps
  group: k2_g128
  direction: below
  threshold: 3.5
  why: "Three or fewer layers benefit, so post-mask noise removal is too small to matter."
- claim: C-0119
  role: win
  metric: mask_staleness_ratio_p64
  group: copy_queries
  direction: above
  threshold: 1.5
  why: "The prompt-tail mask costs at least 50% more pure-pruning error than a query-fitted mask on long-range copy queries."
- claim: C-0119
  role: kill
  metric: mask_staleness_ratio_p64
  group: copy_queries
  direction: below
  threshold: 1.15
  why: "The window mask is near-optimal for later queries, so mask staleness is not a hidden pruning cost."
- claim: C-0120
  role: win
  metric: n_layers_prune_helps
  group: k2_g128
  direction: below
  threshold: 3.5
  why: "No bit-dependent pruning benefit, as the orthogonality view predicts."
- claim: C-0120
  role: kill
  metric: mask_staleness_ratio_p64
  group: copy_queries
  direction: above
  threshold: 1.5
  why: "A large mask-staleness gap is a coupling the orthogonal view denies."
- claim: C-0118
  metric: n_layers_prune_helps
  group: k4_g128
  direction: below
  threshold: 4.5
  why: "Shown, not used for the verdict: the substitution should vanish at 4-bit keys."
```

## Hypotheses under test & predictions
| Hypothesis (claim id) | Predicted outcome if true | Predicted outcome if false |
|---|---|---|
| C-0118 noise-floor substitution | ≥ 12 layers dip at K2, ≤ 4 at K4 | ≤ 3 layers dip at K2 |
| C-0119 window-to-decode mask mismatch | median staleness ratio (copy, p=64) ≥ 1.5, similar on all K-bit rows | ≤ 1.15 |
| C-0120 orthogonal null | ≤ 3 dips and ratio ≤ 1.15 | either of the above |

## Design
- **Manipulated variable:** per layer, K bits {2, 3, 4, 16} (group 128) × K prune dimension {0, 16, 32, 48, 64} × mask source {prompt-tail window, oracle fitted on held-out queries}.
- **Controlled variables:**
  - Upstream stream fixed to the s0le 5.155 GiB arch (real weights and its own KV), as in `rot_layer_probe`.
  - V kept FP16 in every emulated variant.
  - Hadamard rotation on (the deployed default).
  - Sink 8; KIVI residual tail as in the code; bf16 model, float32 error math.
- **Strongest simple baseline:** the orthogonal model C-0120, i.e. the same layer at the same bits with p = 0, and the window mask itself (for C-0119). No benchmark comparison: this is a mechanism discriminator. Its follow-up, if positive, is a fresh-six-task PoC against knapsack and grid.
- **Model / data:** Qwen3-8B, 16 gov_report test docs of at least 8,256 tokens (shuffle seed 1). The verdict is never touched.
- **Seeds / independent items:** 16 documents, split 8 / 8 for selecting and testing p*; no randomness otherwise.
- **Known-answer / sanity tests:**
  - (a) kbits = 16, p = 0 must give err ≤ 1e-6 × sig.
  - (b) The probe's window mask must equal the mask that `quant_kv_output` computes when the sequence ends at 8,192 (`mask_match` = 1.0 on the one-item doc).
  - (c) The oracle mask must give pure-prune error ≤ the window mask on every layer (by construction; a violation means a bug).
  - Any failure means outcome I (inconclusive).

## Metrics
- **Primary:**
  - `n_layers_prune_helps` per group k{2,3,4}_g128: the count of layers where, with p* chosen on docs 0–7 as argmin over p > 0 of the pooled cont + copy error, err(p*) / err(p=0) ≤ 0.90 on docs 8–15.
  - `mask_staleness_ratio_p64` per query set {cont, copy}: the median over layers of err(kbits 16, p 64, window mask) / err(kbits 16, p 64, oracle mask), summed over all 16 docs.
- **Secondary:**
  - The per-layer analytic noise-floor prediction (the number of channels with mean k_d² below the rotated 2-bit noise variance) and its Spearman correlation with the measured best p;
  - copy-query top-1 attended-position agreement with FP16 per head (a retrieval-geometry readout);
  - all per-layer curves.

## Decision rule (outcome → next action)
| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| C-0118 win, C-0119 kill | Bits and prune are substitutes; the window mask is fine | C-0118 → supported (at gate), C-0119 → refuted | P: bit-conditioned prune projection as a search move, first tested against knapsack and grid on fresh items |
| C-0119 win (either C-0118 outcome) | Prompt-tail pricing hides a pruning cost at answer-like queries | C-0119 → supported (at gate), C-0120 → refuted | P: held-out-query pricing of prune depth; first PoC re-ranks equal-memory configs that differ in prune depth on the fresh six-task verdict |
| Both kills (C-0120 win) | The axes are independent at attention level | C-0118, C-0119 → refuted; C-0120 → supported (at gate) | STOP this thread; report to main that prune can be priced separately |
| Between thresholds or a sanity failure | Inconclusive | none | D: redesign (e.g. 16K context, more docs) |

## Budget
- Max GPU-hours: 3 (L40S, QOS normal; expected about 1 GPU-h: two 8K forwards per doc plus 30–40 variants per layer on 64-query attention)
- Max wall-clock: 6 h including queue

## Pseudocode
```
ev = LlamaEvaluator(... as rot_layer_probe ...); KR.enable_kv_rotation('kv')
mod = ev.sample(s0le_arch[budget=5.155]); mod.config.use_cache=False
for doc in docs(16, len>=8256, seed=1):
  for qset, seq in [('cont', doc[:8192]+doc[8192:8256]), ('copy', doc[:8192]+doc[2048:2112])]:
    hook(layer l, q, k, v):            # post-RoPE, pre-cache
      K, V = k[:,:,:8192], v[:,:,:8192]; Qh = q[:,:,8192:8256]; Qw = q[:,:,8160:8192]
      Oref = attn(Qh, K, V)            # context keys only, then o_proj
      for b in [2,3,4,16]:
        for p in [0,16,32,48,64]:
          for src, Qm in [('window', Qw), ('oracle', Qh)]:
            m = think_mask(K, Qm, p)                       # repo function
            Kq = m * fake_quant_rot(m*K, g=128, bits=b, sink=8, fp_tail=8192%128) if b<16 else m*K
            err[doc,qset,l,b,p,src] = ||o_proj(attn(Qh,Kq,V)) - o_proj(Oref)||^2
      also record err for qset 'win' (Qh := Qw)
compute n_layers_prune_helps (select p* on docs 0-7, test on 8-15), mask_staleness_ratio_p64; sanity (a)-(c)
```
~~~

```concept
flowchart LR
  D[gov_report doc 8K] --> M[Qwen3-8B, s0le 5.155 weights]
  M --> K[post-RoPE keys, one layer]
  K --> P["ThinK mask: window vs oracle (changed)"]
  P --> R["rotate, quantize K at 2/3/4 bits (changed)"]
  R --> P2[mask again]
  P2 --> A[attention for held-out queries]
  A --> E[post-o_proj error vs FP16 cache]
```

~~~brief
**What changed.** The pruning-axis gap now has three concrete, competing explanations instead of none. The code shows pruning also deletes key-quantization noise, so the two errors are not independent by construction.
**Question.** How do ThinK key-channel pruning and K-cache quantization compound per layer, and could respecting that coupling change which configurations win at equal memory?
**Result.** There are three hypotheses:
- At 2-bit keys, pruning low-energy channels lowers attention error, so prune depth should follow key bits.
- The ThinK mask, chosen from the last 32 prompt tokens, fails the later answer-time queries. That would be a cost invisible to prose-based pricing, which both our J search and the knapsack's sensitivity tables use.
- The two effects are independent, which is what ThinK and similar papers assume.

Our own search pick prunes keys to the maximum (64 of 128 channels) in 26 of 36 layers at the lowest budget, so this axis matters.
**Why we think so.** The pipeline order comes from reading the code. The mechanisms are reasoning only. An unaudited note in the repository shows that the rotation-times-pruning effect on J flips sign at deep pruning. No paper found in this session models either coupling.
**What would prove it wrong.** Three or fewer of 36 layers benefit from pruning at 2-bit keys, and the prompt-tail mask is within 15 % of a mask fitted on the later queries.
**Disagreements.** None yet; the other model reviews at the gate.
**Next.** One layer-by-layer probe on 16 prose documents, about 1–3 GPU-hours on L40S, decides between the three.
~~~

~~~research-md
# Pruning-axis coupling (ThinK × K/V quantization) — research overview
## Problem
The project's search space has three axes: per-linear weight bits, per-layer K/V cache bits and group sizes, and ThinK key/value channel pruning. No thread had studied how pruning and quantization interact, although our own search pick (s0le, the lowest-J configuration under each memory budget) prunes keys by the maximum 64 of 128 channels in 26 of 36 layers at 4.548 GiB, mostly at 2-bit keys. If the two axes interact, a search metric or move that respects the interaction could change which equal-memory configurations win against the knapsack and grid baselines.
## What is established
- **The cache pipeline order (read from the code, not an experiment).** ThinK picks the channels to prune from the last 32 prompt queries using the unquantized keys. The cache then zeroes those channels, Hadamard-rotates, quantizes per channel, un-rotates and zeroes them again. Only queries generated after the prompt see the pruned, quantized keys.
- **Literature (verified papers).** ThinK and LeanK treat channel pruning as orthogonal to quantization. Dual-QK reports that rotation spreads query energy and makes channels harder to prune. No paper found in this session models noise removal by the second mask, or staleness of the prompt-tail mask.
- Nothing in this thread is yet backed by an audited experiment.
## Current hypotheses
- **C-0118, noise-floor substitution (hypothesized; reasoning only).** Because the second mask deletes the quantization noise on pruned channels, pruning a channel whose key energy is below the quantization noise floor lowers attention error at 2-bit keys but not at 4-bit, so prune depth should follow key bits. Unaudited repository notes show the J-level effect of rotation times pruning flips sign at deep pruning, which fits a coupling.
- **C-0119, stale observation-window mask (hypothesized; reasoning only).** The mask fitted to the last 32 prompt queries serves later answer-time queries (continuation, long-range copying) much worse than a mask fitted on those queries. Prose-based pricing, used by both J and the knapsack's sensitivity tables, cannot see that cost.
- **C-0120, orthogonal null (hypothesized).** The errors are independent and the window mask is near-optimal.

One preregistered probe decides between them. It emulates the cache pipeline layer by layer on 16 prose documents (8K context, s0le 5.155 GiB weights, value cache in FP16) and measures attention-output error for continuation and copied-span queries over key bits {2, 3, 4} and prune depths {0, 16, 32, 48, 64}, with window and oracle masks.
- **C-0118 wins** if at least 12 layers lower held-out error by 10 % or more through pruning at 2-bit keys; it is killed at 3 or fewer.
- **C-0119 wins** if the median window-to-oracle error ratio at prune 64 on copy queries is at least 1.5; it is killed at 1.15 or lower.
## Tried and dropped
- Earlier channel "prices" (local write prices, value-channel energy, pruner-channel scores) failed as metric terms (graveyard G-0011). The new hypotheses are mechanism tests with predictions those attempts did not make.
- The December 1 rate-distortion precondition modelled pruning as a fixed additive cost and was closed for other reasons. C-0118 directly contradicts that assumption.
## Open questions and next step
- **Next:** run the probe (about 1–3 GPU-hours on L40S).
  - If C-0119 holds, test held-out-query pricing of prune depth on the fresh six-task verdict against knapsack and grid.
  - If C-0118 holds, test a bit-conditioned prune rule as a search move.
  - If both fail, close the thread and tell the main thread that pruning can be priced separately.
- **Parked:** value-cache pruning coupling, 16K context, and weight-induced mask turnover (C-0109, main thread).
~~~

## Vote
The thread now has three hypotheses (C-0118, C-0119, C-0120) and one probe (about 1–3 GPU-h on L40S) that separates them. Nothing else in this thread is worth doing before that result. The engine pauses idea work while this thread's experiment is queued, so the next stage is A (analyze) once the probe is queued. Three caveats: no split, because one experiment discriminates all three; normal priority, because the probe is cheap but its benchmark relevance comes only later; and I flag that C-0119, if supported, bears on how T17 (decision-level metric) and T16 (search efficiency) price pruning.

```vote
next: A
focus: [C-0118, C-0119, C-0120]
reason: "Analyze the layer-by-layer probe that decides whether key pruning substitutes for key bits (C-0118), whether ThinK's prompt-tail mask fails later queries (C-0119), or neither (C-0120)."
est_cost_gpu_h: 3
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
- [ThinK (arXiv:2407.21018)](https://arxiv.org/abs/2407.21018)
- [Dual-QK (arXiv:2610.09827)](https://arxiv.org/abs/2610.09827)
- [More Tokens, Lower Precision (arXiv:2412.12706)](https://arxiv.org/abs/2412.12706)
- [Prune-then-Quantize or Quantize-then-Prune? (arXiv:2603.18426)](https://arxiv.org/abs/2603.18426)
- [LeanK (arXiv:2508.02215)](https://arxiv.org/html/2508.02215v1)
- [Attention values quantization (arXiv:2106.01335)](https://arxiv.org/pdf/2106.01335)
- [VFold (arXiv:2610.12338)](https://arxiv.org/pdf/2610.12338)
- [OSCAR (arXiv:2605.17757)](https://arxiv.org/html/2605.17757)
- [LeanK, EMNLP 2025](https://aclanthology.org/2025.emnlp-main.1584.pdf)
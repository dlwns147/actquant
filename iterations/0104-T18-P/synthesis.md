I'm writing the final gate response and the revised preregistrations now. I haven't re-run anything, and the input paths are still unchecked from this shell.

## Summary

The draft split the broken combined preregistration into two probes. One covers the final-mask noise deletion (C-0123) and one covers the transferred-query mask (C-0124). The reviewer found three real design problems, and I accept all three in modified form. Both probes now replay the real decode history. C-0123 is tested as a frozen common-cap allocation choice, not a layer count that crosses a threshold. C-0124 is compared against the same document's full-prompt mask. Nothing in this thread is backed by an audited experiment. Both mechanisms are reasoning only, and the effect sizes are unknown. The cheapest decisive check is the revised pair of probes, about 1.5 GPU-h each.

## Analysis

**Gate answers.**
- **I1 (fixed-prefix replay).** The reviewer is right that the real cache appends the current token and keeps recent keys and values in full precision. It also computes key moments over the old-key region only. I replay that history and require parity at the first and final scored positions.
- **I2 (layer count versus allocation).** A layer that crosses 0.90 with the mask off does not show a better equal-memory choice. I now freeze a joint bit-and-depth choice and a simple policy under the same per-layer byte cap. The simple policy takes its depth from 4-bit calibration, then chooses precision. I keep the layer count as a secondary readout and keep the mask-off ablation as the mechanism test.
- **I3 (comparator and oracle gate).** The full-prompt mask becomes the promotion comparator, because the transfer idea is only worth pursuing if it beats it. I replace the oracle sanity gate with a tiny planted case whose best mask is found by enumeration. I rebut one part of the counter-proposal: I keep the leave-one-document-out calibration. I only drop the evaluated-query arm.

**Why this still matters.** Dual-QK (arXiv:2610.09827) keeps the full transformed key and does not study clearing pruned coordinates after dequantization. [FACT:arXiv:2610.09827] LeanK (doi:10.18653/2025.emnlp-main.1584) shows offline static masks are established. So only a transfer gain over the same document's own full-prompt moments, and a changed allocation, would be new. [FACT:doi:10.18653/2025.emnlp-main.1584] [INFER]

**Relevance caveat.** The archived search pick uses 3-bit keys in 26 of 36 layers. A 2-bit-only effect would rarely change a real allocation, so the 3-bit cells are reported. [OBS:knowledge/claims.jsonl]

## Open questions

- **Input paths.** None of the `/login2-data/leesangjun/...` paths could be opened from this shell. The one-item run lists every input first, and any miss means the outcome is inconclusive.
- **Byte accounting.** The modeled per-layer byte cost comes from the repository's cache-size function. The runner must import it, not re-derive it.
- **Deployed bit widths.** We don't know yet whether the effect exists at 3 and 4 bits, where the search mostly lands.

## Ranked shortlist

1. **C-0123 final-mask test (first in the queue).** It is the reviewer's first pick, and it has a direct intervention (mask on versus off).
2. **C-0124 transfer test.** It is about 1 GPU-h and carries a direct rival.
3. **C-0125 null.** It carries no gate rows. Both probes missing closes the two follow-ups only, not the broad independence claim.

## Knowledge updates

```response
- id: I1
  issue: "Both probes evaluate a fixed prefix with the prompt keys and values, not the real decode cache (old-key moment slice, recent full-precision keys and values, per-query causal access), and parity is checked only at the first query."
  decision: accept
  reason: "The cache code appends and accumulates recent keys and values, so a fixed-prefix error does not measure the stated decode mechanism."
  changed: "Both preregs: pseudocode replays the old-key slice, sink alignment and full-precision recent keys and values with per-query causality; parity is checked at the first and final scored positions; a parity failure gives outcome I."
- id: I2
  issue: "The strict-layer count can call a threshold crossing under mask-off a coupling effect without any change in allocation, yet the draft promotes a search move on it."
  decision: accept
  reason: "A crossing at 0.90 neither shows lost pruning advantage nor a better equal-memory choice, so promotion needs a frozen common-cap policy comparison."
  changed: "C-0123 prereg: win and kill rows now use joint_gain_mask_on and joint_gain_mask_off (joint choice versus depth-from-4-bit policy, common per-layer byte cap, frozen on documents 0-7, scored on 8-15); n_layers_strict is secondary; C-0125 note no longer concludes independence from a double miss."
- id: I3
  issue: "The transfer probe can promote on a win over the prompt tail even when the same document's full-prompt mask wins, and its oracle sanity gate can fail a correct run."
  decision: accept
  reason: "Full-prompt moments are free at decode start, so beating only the 32-query tail would not justify a cross-document method."
  changed: "C-0124 prereg: win and kill rows use transfer_vs_full_ratio_cont (at least 1.08, below 1.03) and switch_gain; the oracle arm and its gate are replaced by an enumerated planted case; leave-one-document-out transferred moments are used for calibration."
```

```claims-jsonl
{"op":"update","id":"C-0123","notes":"Iter 104 (T18 P, after gate): re-preregistered as a frozen common-byte-cap comparison of a joint bit-and-depth choice against a depth-from-4-bit policy, with the final mask on versus off as the mechanism test; the strict-layer count is secondary. Reasoning only."}
{"op":"update","id":"C-0124","predictions":["On 16 gov_report documents at 8K context, with query moments pooled from other documents, the median over 36 layers of (same-document full-prompt mask error) / (transferred mask error) on continuation queries at prune 64 and 2-bit keys is at least 1.08 on documents 8-15, and the transferred source selects a different option that lowers held-out error under the common byte cap by at least 5%."],"notes":"Iter 104 (T18 P, after gate): the same document's full-prompt mask is now the promotion comparator; the prompt-tail ratio is context only."}
{"op":"update","id":"C-0125","notes":"Iter 104 (T18 P, after gate): the null carries no gate rows. Both probes missing closes these two follow-ups only and leaves broad independence unresolved, because coupling could exist without reversing an allocation."}
```

```refs-jsonl
{"id":"arXiv:2407.21018","title":"ThinK: Thinner Key Cache by Query-Driven Pruning"}
{"id":"arXiv:2610.09827","title":"Dual-QK: Sharp Queries and Flat Keys for Prunable 2-bit KV Caches"}
{"id":"arXiv:2608.04074","title":"Spend Bits Where Queries Look: KV Cache Vector Quantization with Attention-Preserving Transforms"}
{"id":"doi:10.18653/2025.emnlp-main.1584","title":"LeanK: Learnable K Cache Channel Pruning for Efficient Decoding"}
```

```searches-jsonl
{"query":"LLM key cache static shared channel mask offline calibration LeanK query statistics channel pruning quantization","where":"web","purpose":"Novelty of C-0124 under static-mask terminology","found":[{"id":"doi:10.18653/2025.emnlp-main.1584","title":"LeanK: Learnable K Cache Channel Pruning for Efficient Decoding","relevance":"high","note":"Static learned masks, combined with KIVI; offline cross-input salience is established."}],"conclusion":"Only a gain over same-document full-prompt moments plus an allocation change would be new."}
{"query":"Dual-QK Sharp Queries and Flat Keys for Prunable 2-bit KV Caches","where":"web","purpose":"Closest joint precedent for C-0123","found":[{"id":"arXiv:2610.09827","title":"Dual-QK: Sharp Queries and Flat Keys for Prunable 2-bit KV Caches","relevance":"high","note":"Keeps the full transformed key; no post-dequantization write mask study."}],"conclusion":"Post-dequantization clearing of pruned coordinates is not studied there."}
```

```matrix-csv
arXiv:2407.21018,"ThinK: Thinner Key Cache by Query-Driven Pruning","Key channel pruning with KIVI","Mask from last observation-window queries","Prune low query-key score channels","Method paper","No quantization-noise model","Deployed pruner; prompt-tail mask is context for C-0124"
arXiv:2610.09827,"Dual-QK: Sharp Queries and Flat Keys for Prunable 2-bit KV Caches","2-bit KV with dynamic pruning","Calibrated query and key transforms","Balance key scales, concentrate query energy","Method paper","Full key stored","Closest precedent for C-0123"
doi:10.18653/2025.emnlp-main.1584,"LeanK: Learnable K Cache Channel Pruning for Efficient Decoding","Static key channel pruning","Offline learned mask","Learned channel mask with KIVI","Method paper","No transfer-versus-full-prompt test","Precedent for C-0124"
```

```concept
flowchart LR
  D[gov_report doc 8K] --> K[post-RoPE keys, one layer]
  K --> P["mask source: full prompt / transferred (changed in B)"]
  P --> R["rotate + quantize K at 2/3/4 bits"]
  R --> F["final mask on / off (changed in A)"]
  F --> C["decode replay: old keys + FP recent"]
  C --> E[post-o_proj error vs FP16]
```

~~~brief
**What changed.** The pruning-axis tests were redesigned so they can return a verdict and now judge a real allocation choice, not a layer count.
**Question.** Does key-channel pruning (ThinK) remove some of the noise from low-bit key quantization, and does a mask built from other documents' queries beat the document's own full-prompt mask?
**Result.** We run two separate tests of about 1.5 GPU-hours each. Both replay the real decode cache. The first freezes a joint choice of key bit width and prune depth, and compares it with a simple policy under the same per-layer memory cap, with the final mask switched on and off. The second compares a transferred-query mask with the mask from the document's own full prompt, and checks whether it changes which option wins under the cap.
**Why we think so.** Reasoning only, from reading the cache code. No paper we verified studies either effect.
**What would prove it wrong.** The joint choice gains under 3% over the simple policy, and the transferred mask is within 3% of the full-prompt mask.
**Disagreements.** The reviewing model wanted the oracle and layer-count rules replaced. We accepted that, and kept leave-one-document-out calibration.
**Next.** Run both probes, then test any surviving rule on fresh items against knapsack and grid. We don't know yet whether the effect exists at the 3-bit keys the search usually picks.
~~~

~~~research-md
# Pruning-axis coupling (ThinK × K/V quantization) — research overview
## Problem
The search space includes ThinK key-channel pruning, but no thread had studied how it interacts with key quantization. If the axes interact, a search metric or move that respects it could change which equal-memory configurations beat knapsack and grid.
## What is established
- Read from the code, not an experiment: the cache masks, rotates, quantizes, un-rotates and masks again, so the second mask deletes quantization noise on pruned channels.
- Verified papers: ThinK treats pruning as stackable with quantization (arXiv:2407.21018). Dual-QK studies 2-bit pruning with the full key stored (arXiv:2610.09827). LeanK uses static learned masks with KIVI (doi:10.18653/2025.emnlp-main.1584). None tests post-dequantization clearing or transfer against full-prompt moments.
- Nothing here is backed by an audited experiment.
## Current hypotheses
- C-0123 (noise deletion, reasoning only): a joint bit-and-depth choice beats a depth-from-4-bit policy under a common cap, and loses the advantage with the final mask off.
- C-0124 (transferred mask, reasoning only): transferred moments beat the same document's full-prompt moments and change the chosen option.
- C-0125 (no coupling): read from both probes; a double miss closes only these two follow-ups.
## Tried and dropped
- Channel prices as metric terms (graveyard G-0011). The combined first preregistration, withdrawn because its win and kill rows contradicted each other.
## Open questions and next step
Run both probes. A surviving rule goes to a fresh-item comparison against knapsack and grid. We don't know yet whether the effect exists at 3-bit keys.
~~~

```vote
next: A
focus: [C-0123, C-0124, C-0125]
reason: "Two revised probes (final-mask noise deletion under a common memory cap, and transferred-query mask against the full-prompt mask) are queued, so the thread should analyze their results next."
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

~~~prereg
# Preregistration — Final-mask noise deletion as an allocation choice (C-0123)

**In plain words:** We replay Qwen3-8B's real decode cache (pruned, rotated, quantized keys, plus recent full-precision keys) and measure attention-output error. We freeze, per layer, the best joint choice of key bits and prune depth under a per-layer byte cap on documents 0-7. We compare it with a simple policy that takes depth from 4-bit calibration. We then score both on documents 8-15, with the final mask on and off.

- Type: discriminative
- Target claims: C-0123
- Code change: new (adapted from `tests/rot_layer_probe.py`)
- Depends on: none
- Size: 16 gov_report documents (at least 8,256 tokens, shuffle seed 1), 36 layers, 64 continuation queries each, scored one by one with causal access. Choices are frozen on 8 documents and scored on 8. Per-layer error noise is expected at a few percent [SPEC], so the 10% win and 3% kill thresholds are separated by roughly 2 SE of a pooled cell. A 1,000-resample paired document bootstrap gives the interval.
- Inputs (existence NOT verified from this shell; the one-item run lists each first, and a miss means outcome I):
  - `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/2611231600_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_s0le/archs.csv`
  - `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/Qwen3-8B_w234_g128_pileval128x512_asym_bf16/`
  - `/login2-data/leesangjun/SJ/actquant/search/config/qwen3.json`
  - container-local `/SSD/huggingface/Qwen/Qwen3-8B`
  - HF dataset `launch/gov_report`, test split
  - the repository's modeled cache-byte function in `model/KIVICache.py`
- Start from: `tests/rot_layer_probe.py`; new file `tests/rloop/thinkq_noise_probe.py`. It replays `KIVIFakeCache` (old-key slice for moments, sink alignment, full-precision recent keys and values, per-query causal access).
- One-item command: `bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/thinkq_noise_probe.py --n_doc 1 --layers 0 17 35 --parity --out save/rloop/T18_noise_onecheck.npz"`
- Expected fields: per (doc, layer, kbits ∈ {2,3,4,16}, p ∈ {0,16,32,48,64}, final_mask ∈ {on, off}): `err`, `sig`, `bytes`; plus `sanity_fp_p0_err`, `parity_mask_match`, `parity_key_maxabs`, `parity_out_relerr` at the first and final scored positions.
- Question (one sentence): Does a frozen joint bit-and-depth choice beat a depth-from-4-bit policy at the same byte cap, and lose that advantage when the final mask is off?

## Machine-readable predictions
```predictions
- claim: C-0123
  role: win
  metric: joint_gain_mask_on
  group: joint_vs_simple
  direction: above
  threshold: 0.10
  why: "The joint choice lowers held-out error by at least 10% against the depth-from-4-bit policy at the same byte cap."
- claim: C-0123
  role: win
  metric: joint_gain_mask_off
  group: joint_vs_simple
  direction: below
  threshold: 0.05
  why: "With the final mask off for both choices the advantage largely disappears, which ties the gain to noise deletion."
- claim: C-0123
  role: kill
  metric: joint_gain_mask_on
  group: joint_vs_simple
  direction: below
  threshold: 0.03
  why: "The joint choice gains under 3%, so noise deletion does not change the equal-memory allocation."
```

## Hypotheses under test & predictions
| Hypothesis | Predicted outcome if true | Predicted outcome if false |
|---|---|---|
| C-0123 noise deletion | joint gain at least 10% with mask on, under 5% with mask off | joint gain under 3% with mask on |

## Design
- Manipulated: key bits {2,3,4,16} × depth {0,16,32,48,64} × final mask {on, off}.
- Controlled: s0le 5.155 weights, FP16 V, Hadamard rotation, sink 8, the ThinK last-32-query mask, one FP16 reference, per-layer byte cap declared before any error is measured (the bytes of the 3-bit, depth-0 option).
- Baseline: the simple policy (depth ranked on 4-bit calibration, then best feasible precision at that depth). Both choices are frozen on documents 0-7.
- Sanity tests (any failure gives outcome I): (a) 16-bit, p = 0 gives err ≤ 1e-6 × sig; (b) parity against the real cache at first and final scored positions (identical mask, key max-abs ≤ 1e-3, output relative error ≤ 1e-3); (c) planted noise on pruned channels only leaves mask-on error unchanged and changes mask-off error.

## Metrics
- Primary: `joint_gain_mask_on`, `joint_gain_mask_off` (fractional error reduction, pooled over layers on documents 8-15).
- Secondary: the strict-layer count at 2, 3 and 4 bits (2-bit gain of at least 10%, no 4-bit gain, gain lost with mask off), reported as secondary.

## Decision rule
| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| Mask-on gain ≥ 0.10 and mask-off gain < 0.05 | Noise deletion drives a better allocation | C-0123 supported (at the gate) | P: bit-conditioned prune rule versus knapsack and grid on fresh items |
| Mask-on gain ≥ 0.10 and mask-off gain ≥ 0.05 | Real gain, different mechanism | none | P: new mechanism hypothesis |
| Mask-on gain < 0.03 | No allocation effect | C-0123 refuted | Read with the other probe; if both miss, close these follow-ups |
| Between, or a sanity failure | Inconclusive | none | D: more documents or 16K context |

## Budget
- Max GPU-hours: 3 (L40S; expected about 1.5). Max wall-clock: 6 h including queue.

## Pseudocode
```
ev = LlamaEvaluator(... as rot_layer_probe ...); enable KV rotation
mod = ev.sample(s0le_arch[budget=5.155])
parity_check(first and final scored positions vs Qwen3Attention+KIVIFakeCache)
for doc in docs(16, len>=8256, seed=1):
  for each layer hook(q, k, v):
    for b, p, fm: replay cache = masked+rotated-quantized old keys + FP recent keys/values
      for t in 8192..8255: err[...] += ||o_proj(attn_t(cache)) - o_proj(attn_t(FP16))||^2
fit joint and simple choices on docs 0-7 under the common cap; freeze
score on docs 8-15 with mask on and off; bootstrap; sanity (a)-(c)
```
~~~

~~~prereg
# Preregistration — Transferred query moments versus the same document's full-prompt mask (C-0124)

**In plain words:** ThinK picks pruned key channels from the last 32 prompt queries. A mask from all the document's own prompt queries costs nothing extra at decode start. We test whether a mask built from other documents' query statistics beats that full-prompt mask on later queries, and whether it changes which bit-and-depth option wins under a common byte cap.

- Type: discriminative
- Target claims: C-0124
- Code change: new (own file; independent of the other T18 probe)
- Depends on: none
- Size: 16 gov_report documents (at least 8,256 tokens, shuffle seed 1), 36 layers, 64 continuation queries per document. Transferred moments for documents 8-15 come from documents 0-7. For calibration documents they come from the other seven (leave-one-out). The statistic is a median over 36 layers; per-layer ratio noise is expected at a few percent [SPEC], so the 1.08 and 1.03 thresholds are separated by about 2 SE of that median. A 1,000-resample paired document bootstrap gives the interval.
- Inputs (existence NOT verified from this shell; the one-item run lists each first, and a miss means outcome I): the same five paths and the modeled byte function as the other probe.
- Start from: `tests/rot_layer_probe.py`; new file `tests/rloop/thinkq_mask_probe.py` with the same decode replay as the other probe.
- One-item command: `bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/thinkq_mask_probe.py --n_doc 1 --layers 0 17 35 --parity --out save/rloop/T18_mask_onecheck.npz"`
- Expected fields: per (doc, layer, kbits ∈ {2,3,4}, p ∈ {16,32,48,64}, source ∈ {window, transferred, full}): `err`, `sig`, `bytes`; plus the sanity and parity fields, and the planted-case result.
- Question (one sentence): Does a mask from transferred query statistics lower held-out continuation error and change the chosen option, against the same document's full-prompt mask?

## Machine-readable predictions
```predictions
- claim: C-0124
  role: win
  metric: transfer_vs_full_ratio_cont
  group: p64_k2
  direction: above
  threshold: 1.08
  why: "The full-prompt mask costs at least 8% more continuation error than the transferred mask, so transfer helps beyond using more queries."
- claim: C-0124
  role: win
  metric: switch_gain
  group: transfer_vs_full_cap
  direction: above
  threshold: 0.05
  why: "The transferred source picks a different option that lowers held-out error by at least 5% under the common byte cap."
- claim: C-0124
  role: kill
  metric: transfer_vs_full_ratio_cont
  group: p64_k2
  direction: below
  threshold: 1.03
  why: "The full-prompt mask is as good as the transferred mask, so cross-document transfer adds nothing."
```

## Hypotheses under test & predictions
| Hypothesis | Predicted outcome if true | Predicted outcome if false |
|---|---|---|
| C-0124 transfer | ratio at least 1.08 and switch gain at least 5% | ratio at most 1.03 |

## Design
- Manipulated: mask moment source {window, transferred, full} × bits {2,3,4} × depth {16,32,48,64}.
- Controlled: s0le 5.155 weights, FP16 V, rotation, final mask on, sink 8, same key moments and reference.
- Baseline: the full-prompt mask (strongest simple rival, free at decode start). The window ratio is context, since it is what ThinK does.
- Sanity tests (any failure gives outcome I): (a) 16-bit, p = 0 gives err ≤ 1e-6 × sig; (b) parity as in the other probe; (c) a planted case with 8 channels and 2-of-8 pruning, where the best mask is found by enumerating all admissible masks and the scorer must choose it.

## Metrics
- Primary: `transfer_vs_full_ratio_cont` (median over layers at p = 64, 2 bits) and `switch_gain`.
- Secondary: window-to-transferred and window-to-full ratios, the ratios at 3 and 4 bits, and the copy-query ratio (graveyard G-0004 says copy-only gains do not transfer).

## Decision rule
| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| Ratio ≥ 1.08 and switch gain ≥ 0.05 | Transfer changes a decision beyond window length | C-0124 supported (at the gate) | P: transferred-query pricing on fresh items against knapsack and grid |
| Ratio ≥ 1.08, switch gain < 0.05 | Attention-level gain with no allocation change | none | P: decide whether a search move is worth testing |
| Ratio ≤ 1.03 | Full-prompt moments suffice | C-0124 refuted | Read with the other probe; if both miss, close these follow-ups |
| Between, or a sanity failure | Inconclusive | none | D: more documents or 16K context |

## Budget
- Max GPU-hours: 3 (L40S; expected about 1.5). Max wall-clock: 6 h including queue.

## Pseudocode
```
ev, mod, parity as in the other probe
pass 1: per-layer per-KV-head query second moments Mq[doc] over decode-position queries
for doc in docs(16, len>=8256, seed=1):
  Mq_t = pool(Mq[other docs in the calibration or evaluation split]); Mq_f = mean(q[:8192]**2); Mq_w = mean(q[8160:8192]**2)
  for src, b, p: m = think_mask(K_old, Mq_src, p); replay cache; err over t in 8192..8255
freeze the best feasible option per source on docs 0-7 (leave-one-out moments); score on docs 8-15
ratios, switch_gain, bootstrap, sanity (a)-(c)
```
~~~
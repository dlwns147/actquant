## Summary

I fixed the T18 design from iteration 96, which was never queued. The earlier preregistration put three claims' win and kill rows in one block. Two of its rows were unsatisfiable. The win rows for C-0123 and C-0125 were both on `n_layers_strict` for `k2_g128`, one requiring above 11.5 and the other below 3.5. C-0125's kill row (`mask_gain_ratio_p64_pooled` above 1.15) also covered every value that satisfied C-0124's win row.

I now split the work into two independent preregistrations, one per claim. C-0125 is the null, so it gets no win or kill rows of its own. It is read from the two outcomes together. C-0123 is the noise-deletion hypothesis and C-0124 is the transferred-query-mask hypothesis. I also added the cheapest rival to transfer: the same document's own full-prompt queries. No claims are added, so the thread stays at exactly 3 untested hypotheses.

Nothing in this thread is backed by an audited experiment yet. Both mechanisms are reasoning only. I could not open the `/login2-data/leesangjun/...` input paths from this shell, so their existence is unverified (see Open questions).

## Analysis

**Why the old design could not return a verdict.** The engine calls PROMOTE only if every win row is met and no kill row is met, and KILL if any kill row is met. Under that rule:
- C-0123's win row (`n_layers_strict` above 11.5) and C-0125's win row (below 3.5) cannot both hold.
- Any ratio above 1.15 meets both C-0124's win row and C-0125's kill row, so PROMOTE was unreachable.
- Bundling claims in one block also meant a kill of one claim would have killed the whole experiment.

**What each probe tests.** Both probes use Qwen3-8B at 8K context, the weights of the s0le 5.155 GiB arch, FP16 values, and 16 gov_report documents. Hadamard rotation is on, and the emulator replays the `KIVIFakeCache` path (mask, rotate, quantize, un-rotate, mask). [OBS:prev/synthesis.md, code reading from iter 96]

- **Per-channel logit error.** With rotated noise ε of per-coordinate variance σ²_b, pruning channel d changes the expected squared logit error by about q_d²(k_d² − σ²_b). Pruning helps only when a channel's key energy is below the noise floor. The benefit is capped by the share of query energy on the pruned channels. [INFER]
- **Both extremes are possible.** Qwen3 applies per-head RMSNorm to q and k, which spreads energy and could shrink the effect. If query energy is concentrated, deleting half the channels also halves the rotated noise in the logits, which could be large at 2 bits. I put prior plausibility for C-0123 at moderate-low. [SPEC]
- **Which comparator matters.** The rival for C-0124 is the mask built from the last 32 prompt queries, which is what ThinK does. [FACT:arXiv:2407.21018]

**Rival to transfer: more queries, not transfer.** A transferred mask pools queries from 8 other documents, so it could win simply because 32 queries is a noisy estimate. The strongest simple rival is a mask from all 8,192 of the document's own prompt queries. It is available before decoding and needs no other documents. The probe now includes it as an informational arm:
- If it matches the transferred mask, the finding is "ThinK's window is too short", not "transfer helps".
- A search metric would then price pruning with a longer window, and C-0124's `if_true` would shrink.

**Headroom bound.** Prereg B also records the same-query oracle mask. If the oracle gains at most 3% over the prompt-tail mask at p=64, no mask source can matter. That kills C-0124's premise in a way that needs no argument.

**Nearest previous attempts.** None of these closes the new tests:
- **G-0011** (local write prices, pruner-channel scores) failed as metric terms. These probes predict a bit-dependent sign and a held-out-query mask gap, which G-0011 never predicted. Its `revive_if` asks for a new mechanism with a prediction on a named observation, and these provide one.
- **G-0004** (needle, recall and key-token objectives) shows that a win on a teacher-forced copy probe does not transfer. C-0124 therefore needs the continuation-only ratio (≥ 1.08) as well as the pooled ratio.
- **The December 1 rate-distortion model** treated pruning as an additive cost, and is outside charter scope as an analysis. These probes do not rely on it.

**Literature.** I re-verified three papers this session. The earlier verification of the others is recorded in `knowledge/literature/searches.jsonl`.
- ThinK is query-driven channel pruning, described as orthogonal to quantization and used with KIVI. [FACT:arXiv:2407.21018]
- Dual-QK pairs query and key transforms to balance key scales for INT2 and concentrate query energy for dynamic channel pruning. It does not treat noise deleted by the final mask or transfer of query statistics. [FACT:arXiv:2610.09827]
- Expected Attention scores cached KV pairs by the distribution of future queries, for token eviction rather than channels. [FACT:arXiv:2510.00636]

The novelty claim holds only for the searches recorded in iteration 96 and this one.

**If C-0123 or C-0124 holds, this becomes a search method, not a diagnostic.**
- If C-0123 holds, the prune depth becomes a derived function of key bits. That removes one free axis from the search space, which is directly relevant to T16 (search efficiency).
- If C-0124 holds, pruning is priced with transferred or full-prompt queries instead of the prompt tail. That is a search-metric term derived from a stated model.

Neither is proposed as a claim yet, because of the cap on untested hypotheses. Their first test would be a fresh-six-task comparison of the changed configurations against knapsack and grid.

## Open questions

- **Input paths.** Whether the paths under `/login2-data/leesangjun/SJ/actquant/search/` exist is unverified from this shell. The one-item run (the executor's first step) must list the s0le `archs.csv` and the AWQ table before anything else. If one is missing, the outcome is inconclusive.
- **s0le pruning counts.** The two counts conflict because they refer to different budgets: 26 of 36 layers at maximum pruning at 4.548 GiB, against 18 and 9 layers at the target budgets 5.155 and 5.762 GiB. Only 5 and 2 of those layers use 2-bit keys at the target budgets. The 3-bit strict count is recorded as the relevance check.
- **Effect at deployed bit widths.** The effect may be real at 2 bits and irrelevant where the search picks its configurations. The cheapest check is the 3-bit count in prereg A.

## Ranked shortlist

1. **Mask-transfer probe (C-0124).** It is the cheapest decisive test (about 1 GPU-h), it has a bounded-headroom kill, and it separates transfer from window length.
2. **Noise-deletion probe (C-0123).** It is clean mechanistically and tests a direct intervention (final mask on versus off). It is possibly small and already priced locally.
3. **C-0125, the null.** It is settled by both probes together, and closes the thread if both kill.

## Knowledge updates

```claims-jsonl
{"op":"update","id":"C-0123","notes":"Iter 104 (T18 P): re-preregistered as its own probe so that its win and kill rows no longer conflict with the other two claims. Strict layer = 2-bit gain of at least 10% from a frozen depth, no 4-bit gain, and the gain lost with the final mask off."}
{"op":"update","id":"C-0124","predictions":["On 16 gov_report documents at 8K context, with query moments pooled from documents 0-7, the median over 36 layers of (prompt-tail mask error) / (transferred mask error) at prune 64 and 2-bit keys is at least 1.15 on documents 8-15, and at least 1.08 on continuation queries alone; the ratio of a mask built from all of the same document's own prompt queries is recorded to show whether the gain comes from transfer or from using more queries."],"notes":"Iter 104 (T18 P): re-preregistered as its own probe, with a same-document full-prompt-query mask as the strongest simple rival and a same-query oracle ceiling as the headroom bound."}
{"op":"update","id":"C-0125","notes":"Iter 104 (T18 P): the null carries no win or kill rows of its own, because its rows contradicted the other two claims' rows. It is read from both probes: at most 3 strict layers in the noise-deletion probe and a pooled mask ratio of at most 1.03 in the mask-transfer probe."}
```

```refs-jsonl
{"id":"arXiv:2407.21018","title":"ThinK: Thinner Key Cache by Query-Driven Pruning"}
{"id":"arXiv:2610.09827","title":"Dual-QK: Sharp Queries and Flat Keys for Prunable 2-bit KV Caches"}
{"id":"arXiv:2510.00636","title":"Expected Attention: KV Cache Compression by Estimating Attention from Future Queries Distribution"}
```

```searches-jsonl
{"query":"ThinK: Thinner Key Cache by Query-Driven Pruning arXiv 2407.21018","where":"web","purpose":"Re-verify the exact title and the orthogonality-to-quantization claim for C-0123/C-0125 in this session","found":[{"id":"arXiv:2407.21018","title":"ThinK: Thinner Key Cache by Query-Driven Pruning","relevance":"high","note":"Query-driven channel pruning of the key cache, described as orthogonal to eviction and quantization and combined with KIVI; no model of how pruning interacts with quantization noise."}],"conclusion":"Confirms the paper and the stackability claim; nothing on noise deleted by the final mask."}
{"query":"Dual-QK: Sharp Queries and Flat Keys for Prunable 2-bit KV Caches arXiv 2610.09827","where":"web","purpose":"Re-verify the closest precedent for rotation versus channel pruning (C-0123, C-0124)","found":[{"id":"arXiv:2610.09827","title":"Dual-QK: Sharp Queries and Flat Keys for Prunable 2-bit KV Caches","relevance":"high","note":"Pairs non-orthogonal query and key transforms (partial key whitening plus a query-aligned basis, calibrated from query and key statistics) to balance key scales for INT2 and concentrate query energy for dynamic channel pruning; no study of noise deleted by the final mask or of transferring query statistics."}],"conclusion":"Closest mechanism is mask quality and key scale under transforms, distinct from the noise-deletion and query-transfer tests."}
{"query":"Expected Attention: KV Cache Compression by Estimating Attention from Future Queries Distribution arXiv 2510.00636","where":"web","purpose":"Re-verify the precedent for transferring or forecasting query statistics (C-0124)","found":[{"id":"arXiv:2510.00636","title":"Expected Attention: KV Cache Compression by Estimating Attention from Future Queries Distribution","relevance":"high","note":"Scores cached KV pairs with a closed-form expected attention under Gaussian-like future query statistics; tokens, not channels."}],"conclusion":"Future-query statistics are established for token eviction; use for channel masks under low-bit keys not found."}
```

```matrix-csv
arXiv:2407.21018,"ThinK: Thinner Key Cache by Query-Driven Pruning","Key-cache channel pruning, LLaMA-style models, combined with KIVI","Mask fitted on a final observation window of prompt queries","Prune least important key channels by query-key score","Method paper","No interaction model with quantization noise","The pruner we deploy; the prompt-tail mask is the rival in C-0124"
arXiv:2610.09827,"Dual-QK: Sharp Queries and Flat Keys for Prunable 2-bit KV Caches","2-bit KV with dynamic channel pruning","Non-orthogonal query and key transforms calibrated from statistics","Balance key scales for INT2 and concentrate query energy for pruning","Method paper","No noise-deletion or query-transfer analysis","Closest precedent for C-0123 and C-0124"
arXiv:2510.00636,"Expected Attention: KV Cache Compression by Estimating Attention from Future Queries Distribution","Token eviction in prefill and decode","Future queries are approximately Gaussian","Score KV pairs by closed-form expected attention","Method paper","Tokens, not channels","Precedent for C-0124"
```

```concept
flowchart LR
  D[gov_report doc 8K] --> M[Qwen3-8B, s0le 5.155 weights]
  M --> K[post-RoPE keys, one layer]
  K --> P["mask source: prompt tail / transferred / full prompt / oracle (changed in B)"]
  P --> R["rotate + quantize K at 2 / 3 / 4 bits"]
  R --> F["final mask on / off (changed in A)"]
  F --> A[attention for later queries]
  A --> E[post-o_proj error vs FP16 cache]
```

~~~brief
**What changed.** The pruning-axis plan from the last round could not return a verdict, because its win and kill rules contradicted each other. It is now two separate, runnable tests.
**Question.** Does key-channel pruning (ThinK) also remove some of the noise from low-bit key quantization, and does a pruning mask built from other documents' queries work better than ThinK's own mask?
**Result.** We split the test in two, about 1 GPU-hour each. The first checks whether, at 2-bit keys, pruning to a fixed depth lowers attention error only because the second mask deletes quantization noise. It counts the layers (out of 36) where this happens. The second compares ThinK's mask, built from the last 32 prompt queries, with a mask built from query statistics pooled over other documents. It also compares a mask from the document's own full prompt, to separate "transfer helps" from "more queries help". An oracle mask bounds the gain any mask could give. We drew no conclusion about independence from a double miss alone.
**Why we think so.** Reasoning only, from reading the cache code, plus one unaudited repository note showing a sign flip of the rotation-times-pruning effect at deep pruning. No paper we checked models either effect.
**What would prove it wrong.** Three or fewer of 36 layers show the 2-bit, mask-dependent gain, and the transferred mask is within 3% of ThinK's mask.
**Disagreements.** None yet; the other model has not seen this revision.
**Next.** Run both probes, then decide between a bit-dependent prune rule and transferred-query pricing, each tested on fresh items against knapsack and grid. We don't know yet whether the effect exists at the 3- and 4-bit keys our search mostly picks; the 3-bit count in the first test is the cheapest check.
~~~

~~~research-md
# Pruning-axis coupling (ThinK × K/V quantization) — research overview
## Problem
The project's search space includes ThinK key-channel pruning, but no thread had studied how it interacts with key quantization. Our own search pick (s0le, the lowest-J configuration at each memory budget) prunes keys by the maximum 64 of 128 channels in 26 of 36 layers at 4.548 GiB, and in 18 and 9 layers at the target budgets 5.155 and 5.762 GiB, with only 5 and 2 of those using 2-bit keys. If the axes interact, a search metric or move that respects it could change which equal-memory configurations beat the knapsack and grid baselines.
## What is established
- **Cache pipeline order (read from the code, not an experiment).** The mask is chosen from the last 32 prompt queries on unquantized keys. The cache then masks, Hadamard-rotates, quantizes, un-rotates and masks again, so the second mask deletes quantization noise on pruned channels.
- **Literature (verified papers).** ThinK treats pruning as stackable with quantization. Dual-QK studies key-scale balancing and query-energy concentration for 2-bit pruning. Expected Attention forecasts future-query statistics for token eviction. None models noise deleted by the second mask or transfer of query statistics for channel masks.
- Nothing in this thread is backed by an audited experiment yet.
## Current hypotheses
- **C-0123, noise deletion (hypothesized; reasoning only).** At 2-bit keys a frozen moderate prune depth lowers error only through the final mask, and not at 4 bits.
- **C-0124, transferred-query mask (hypothesized; reasoning only).** A mask from pooled query statistics beats the prompt-tail mask on later queries. A mask from the document's own full prompt is the rival explanation.
- **C-0125, no coupling at tested settings (hypothesized).** Read from both probes; it cannot be supported by a double miss alone.

Two preregistered probes (16 prose documents, 8K context, s0le 5.155 weights, FP16 values, about 1 GPU-hour each) decide:
- C-0123 wins at 12 or more strict layers of 36 and is killed at 3 or fewer.
- C-0124 wins if the median prompt-tail to transferred error ratio at prune 64 is at least 1.15 (continuation at least 1.08), and is killed at 1.03 or lower.
## Tried and dropped
- Earlier channel "prices" (local write prices, value-channel energy, pruner-channel scores) failed as metric terms (graveyard G-0011). The new claims are mechanism tests with predictions those attempts did not make.
- The December 1 rate-distortion model treated pruning as a fixed additive cost; C-0123 contradicts that assumption.
- The first combined preregistration was withdrawn because its win and kill rows contradicted each other.
## Open questions and next step
- Run both probes. If C-0123 holds, test a bit-conditioned prune rule as a search move. If C-0124 holds and changes option ordering under a byte cap, test transferred-query pricing of prune depth on the fresh six-task verdict with locked picks. If both fail, close the thread.
- Parked: value-cache pruning coupling, 16K context (T19) and weight-induced mask turnover (C-0109, main).
~~~

```vote
next: A
focus: [C-0123, C-0124, C-0125]
reason: "Two re-preregistered probes (key-noise deletion by the final mask, and a transferred-query mask against ThinK's prompt-tail mask) are queued, so the thread should analyze their results next."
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
# Preregistration — Key-noise deletion by the final mask (C-0123)

**In plain words:** We emulate, layer by layer, how Qwen3-8B's cached keys are pruned (ThinK) and quantized (rotated KIVI), and measure attention-output error for queries that come after the prompt. We ask whether, at 2-bit keys, pruning lowers error only because the second mask deletes quantization noise on the pruned channels. If it does, the best prune depth depends on key bits and a joint search could set it from the bit width. If it does not, pruning is a separate cost at these settings.

- Type: discriminative
- Target claims: C-0123
- Code change: new (probe adapted from an existing one)
- Depends on: none
- Size: 16 gov_report documents (at least 8,256 tokens, shuffle seed 1) × 36 layers × 8 KV heads; 64 continuation and 64 copy query positions per document. Depth is chosen on documents 0-7 and counts are taken on documents 8-15. The strict criterion needs a 10% error gain from a frozen depth. A per-layer error ratio is a paired sum over 8 documents × 2 query sets; I expect its noise to be a few percent [SPEC], so 10% is about 2 SE. The win count (at least 12 of 36) and kill count (at most 3) are far apart, and a 1,000-resample paired document bootstrap reports the count's stability.
- Inputs (existence NOT verified from this shell; the one-item run must list each before anything else, and the outcome is inconclusive if one is missing):
  - `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/2611231600_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_s0le/archs.csv` (s0le arch at 5.155, weights only)
  - `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/Qwen3-8B_w234_g128_pileval128x512_asym_bf16/` (AWQ table)
  - `/login2-data/leesangjun/SJ/actquant/search/config/qwen3.json`
  - container-local `/SSD/huggingface/Qwen/Qwen3-8B`
  - HF dataset `launch/gov_report`, test split
- Start from: `tests/rot_layer_probe.py` (evaluator setup, rotation enable, post-o_proj error). New file `tests/rloop/thinkq_noise_probe.py`:
  1. load the s0le 5.155 arch (budget_idx 3);
  2. build `doc[:8192] + doc[8192:8256]` (continuation) and `doc[:8192] + doc[2048:2112]` (copy);
  3. emulate K as in `KIVIFakeCache._update_prefill` (mask, rotated `fake_quant` with sink alignment and tail, mask again) with V in FP16, and add a `final_mask=off` variant that reuses the dequantized keys;
  4. use the ThinK prompt-tail mask (last 32 prompt queries) at every depth;
  5. attend causally over the available prefix for positions 8192-8256.
- One-item command: `bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/thinkq_noise_probe.py --n_doc 1 --layers 0 17 35 --parity --out save/rloop/T18_noise_onecheck.npz"`
- Expected fields: per (doc, layer, query_set ∈ {cont, copy}, kbits ∈ {2, 3, 4, 16}, p ∈ {0, 16, 32, 48, 64}, final_mask ∈ {on, off}): `err` (squared post-o_proj error vs unpruned FP16 K/V) and `sig` (reference output energy); plus `sanity_fp_p0_err`, `parity_mask_match`, `parity_key_maxabs` and `parity_out_relerr`.
- Question (one sentence): At 2-bit keys, does a frozen moderate prune depth lower attention error through the final mask, and not at 4-bit keys?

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
  why: "Three or fewer layers show the strict effect, so noise deletion is too small to matter at these settings."
- claim: C-0123
  metric: n_layers_strict
  group: k3_g128
  direction: above
  threshold: 0
  why: "Shown, not used for the verdict: the 3-bit count is the relevance check, because s0le uses mostly 3-4 bit keys at the target budgets."
```

## Hypotheses under test & predictions
| Hypothesis (claim id) | Predicted outcome if true | Predicted outcome if false |
|---|---|---|
| C-0123 noise deletion | at least 12 strict layers at 2-bit keys | at most 3 strict layers |
| C-0125 no coupling (read, not gated) | — | at most 3 strict layers is consistent with it |

## Design
- Manipulated variable: per layer, K bits {2, 3, 4, 16} (group 128) × prune depth {0, 16, 32, 48, 64} × final mask {on, off}.
- Controlled variables: upstream stream fixed to the s0le 5.155 arch; V in FP16; Hadamard rotation on; sink 8 (rounded to one group after masking, as the code does); bf16 model with float32 error math; the same FP16 reference for all arms; the prompt-tail mask at all depths.
- Depth selection: one nonzero depth per layer, chosen at 2 bits on documents 0-7 as the argmin of pooled continuation and copy error, then frozen and applied at 4 bits, 3 bits and with the final mask off.
- Strongest simple baseline: the same layer and bits at p = 0.
- Strict layer: on documents 8-15 the 2-bit error at the frozen depth is at most 0.90 of the p = 0 error; the 4-bit error is not below the p = 0 error; and the 2-bit error with the final mask off is above 0.90 of the p = 0 error.
- Known-answer / sanity tests (any failure gives outcome I):
  - (a) kbits = 16, p = 0 gives err ≤ 1e-6 × sig.
  - (b) Parity on one real prefix against `Qwen3Attention` plus `KIVIFakeCache`: identical keep mask, stored key max-abs difference ≤ 1e-3, first-decode-query post-o_proj relative error ≤ 1e-3.
  - (c) Planted check: adding synthetic noise only on pruned channels leaves the final-mask-on error unchanged and changes the final-mask-off error.

## Metrics
- Primary: `n_layers_strict` for each K-bit group (k2_g128, k3_g128, k4_g128).
- Secondary: the analytic noise-floor count versus the measured best p (Spearman); the same count for continuation and copy queries separately; the number of layers whose frozen depth is zero or 16; per-layer table of error ratios.

## Decision rule (outcome → next action)
| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| At least 12 strict layers (k2) | Bits and prune are substitutes through the final mask | C-0123 supported (at the gate), C-0125 refuted | P: bit-conditioned prune projection, first tested against knapsack and grid on fresh items |
| At most 3 strict layers | No noise-deletion coupling at 2-bit keys | C-0123 refuted | Read together with the mask-transfer probe; if its ratio is also ≤ 1.03, close the thread |
| 4 to 11 strict layers, or a sanity failure | Inconclusive | none | D: redesign (16K context, more documents) |

## Budget
- Max GPU-hours: 3 (L40S, QOS normal; expected about 1.5)
- Max wall-clock: 6 h including queue

## Pseudocode
```
ev = LlamaEvaluator(... as rot_layer_probe ...); KR.enable_kv_rotation('kv')
mod = ev.sample(s0le_arch[budget=5.155]); mod.config.use_cache=False
parity_check(one real prefix vs Qwen3Attention+KIVIFakeCache)
for doc in docs(16, len>=8256, seed=1):
  for qset, seq in [('cont', doc[:8192]+doc[8192:8256]), ('copy', doc[:8192]+doc[2048:2112])]:
    hook(layer l, q, k, v):
      K, V = k[:,:,:8192], v[:,:,:8192]; Qh = q[:,:,8192:8256]; Qw = q[:,:,8160:8192]
      Oref = attn_causal(Qh, K, V)
      for b in [2,3,4,16]; for p in [0,16,32,48,64]:
        m = think_mask(K, Qw, p)
        Kd = fake_quant_rot(m*K, g=128, bits=b, sink=8)
        for fm in ['on','off']:
          Kq = m*Kd if fm=='on' else Kd
          err[...] = ||o_proj(attn_causal(Qh,Kq,V)) - o_proj(Oref)||^2
depth from docs 0-7 at b=2; n_layers_strict on docs 8-15; bootstrap; sanity (a)-(c)
```
~~~

~~~prereg
# Preregistration — Transferred-query mask versus ThinK's prompt-tail mask (C-0124)

**In plain words:** ThinK chooses which key channels to prune from the last 32 prompt queries. Later queries can differ. We test whether a mask built from query statistics pooled over other documents gives lower attention error on later queries than ThinK's mask, at the same prune depth. We also test a mask built from all of the same document's prompt queries, to tell whether any gain comes from transfer or just from using more queries. A same-query oracle mask bounds how much any mask could gain.

- Type: discriminative
- Target claims: C-0124
- Code change: new (probe adapted from an existing one; independent of the other T18 probe, with its own file)
- Depends on: none
- Size: 16 gov_report documents (at least 8,256 tokens, shuffle seed 1) × 36 layers × 8 KV heads; 64 continuation and 64 copy query positions per document. Query moments are pooled on documents 0-7 and errors evaluated on documents 8-15. The statistic is the median over layers of err(prompt-tail) / err(transferred) at p = 64 and 2-bit keys. Per-layer ratio noise is expected at a few percent per layer [SPEC] and the median over 36 layers is tighter; the win threshold 1.15 and the kill threshold 1.03 are separated by roughly 3 SE of the median [SPEC]. A 1,000-resample paired document bootstrap gives the interval.
- Inputs (existence NOT verified from this shell; the one-item run must list each before anything else, and the outcome is inconclusive if one is missing):
  - `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/2611231600_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_s0le/archs.csv` (s0le arch at 5.155, weights only)
  - `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/Qwen3-8B_w234_g128_pileval128x512_asym_bf16/` (AWQ table)
  - `/login2-data/leesangjun/SJ/actquant/search/config/qwen3.json`
  - container-local `/SSD/huggingface/Qwen/Qwen3-8B`
  - HF dataset `launch/gov_report`, test split
- Start from: `tests/rot_layer_probe.py` (evaluator setup, rotation enable, post-o_proj error). New file `tests/rloop/thinkq_mask_probe.py`:
  1. load the s0le 5.155 arch (budget_idx 3);
  2. build the continuation and copy sequences as in the other probe;
  3. emulate K as `KIVIFakeCache._update_prefill` with the final mask on, V in FP16;
  4. score each key channel by mean(q_d²) × mean(k_d²) with the document's own key moments and a query moment from one of four sources: `window` (last 32 prompt queries, ThinK), `transferred` (positions 8192-8256 of both sequences, pooled over documents 0-7), `full` (all 8,192 prompt queries of the same document), and `oracle` (the evaluated queries themselves, ungated ceiling);
  5. attend causally over the available prefix for positions 8192-8256.
- One-item command: `bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/thinkq_mask_probe.py --n_doc 1 --layers 0 17 35 --parity --out save/rloop/T18_mask_onecheck.npz"`
- Expected fields: per (doc, layer, query_set ∈ {cont, copy}, kbits ∈ {2, 4}, p ∈ {16, 32, 48, 64}, mask ∈ {window, transferred, full, oracle}): `err`, `sig`; plus `sanity_fp_p0_err`, `parity_mask_match`, `parity_key_maxabs`, `parity_out_relerr`, and the pooled per-layer query moments (saved as a pointer file if over 50 MB).
- Question (one sentence): Does a mask built from transferred query statistics give lower held-out attention error than ThinK's prompt-tail mask at the same prune depth?

## Machine-readable predictions
```predictions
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
  why: "The gain is not confined to teacher-forced copying (a gain only on copying is a diagnostic, given graveyard G-0004)."
- claim: C-0124
  role: kill
  metric: mask_gain_ratio_p64_pooled
  group: transferred_vs_window
  direction: below
  threshold: 1.03
  why: "The prompt-tail mask is already as good as a transferred mask, so mask transfer is not a hidden pruning cost."
- claim: C-0124
  metric: mask_gain_ratio_p64_pooled
  group: oracle_vs_window
  direction: above
  threshold: 1.03
  why: "Shown, not used for the verdict: headroom bound. At 1.03 or lower no mask source could matter, so a transferred-mask kill reflects absent headroom."
- claim: C-0124
  metric: mask_gain_ratio_p64_pooled
  group: full_vs_window
  direction: above
  threshold: 1.15
  why: "Shown, not used for the verdict: if the same document's full prompt queries gain as much as transferred ones, the gain is from using more queries, not from transfer."
```

## Hypotheses under test & predictions
| Hypothesis (claim id) | Predicted outcome if true | Predicted outcome if false |
|---|---|---|
| C-0124 transferred mask | pooled ratio at least 1.15 and continuation ratio at least 1.08 | pooled ratio at most 1.03 |
| C-0125 no coupling (read, not gated) | — | a pooled ratio at most 1.03 is consistent with it |

## Design
- Manipulated variable: query-moment source for the mask {window, transferred, full, oracle} × K bits {2, 4} × prune depth {16, 32, 48, 64}.
- Controlled variables: upstream stream fixed to the s0le 5.155 arch; V in FP16; Hadamard rotation on; final mask on; sink 8; the same key moments and the same FP16 reference for all arms.
- Strongest simple baseline: ThinK's prompt-tail mask at the same depth and bits; the strongest simple rival to transfer is the full-prompt mask of the same document.
- Model / data: Qwen3-8B, 16 gov_report test documents; no verdict items are used.
- Seeds / independent items: 16 documents (8 for moments, 8 for evaluation); no other randomness.
- Known-answer / sanity tests (any failure gives outcome I):
  - (a) kbits = 16, p = 0 gives err ≤ 1e-6 × sig.
  - (b) Parity on one real prefix against `Qwen3Attention` plus `KIVIFakeCache` (identical keep mask, key max-abs difference ≤ 1e-3, post-o_proj relative error ≤ 1e-3).
  - (c) Planted check: a mask that uses the true evaluated-query moments (oracle) is never worse than the prompt-tail mask in the median layer by more than 1%.

## Metrics
- Primary: `mask_gain_ratio_p64_pooled` and `mask_gain_ratio_p64_cont`, the median over layers of err(window) / err(transferred) at p = 64 and 2-bit keys on documents 8-15.
- Secondary: the same ratios at 4-bit keys and at p = 32; the copy-only ratio; the oracle and full-prompt ratios; Kendall tau between the orderings of (bits, prune) options under a shared byte cap for the window and transferred masks.

## Decision rule (outcome → next action)
| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| Pooled ratio at least 1.15, continuation ratio at least 1.08, and the full-prompt ratio clearly below the transferred one | Transfer helps beyond using more queries | C-0124 supported (at the gate), C-0125 refuted | P: transferred-query pricing of prune depth, first PoC on the fresh six-task verdict with locked picks |
| Same win, but the full-prompt ratio matches the transferred ratio | ThinK's 32-query window is too short; gain is from more queries, not transfer | C-0124 supported only in this narrower form (at the gate) | P: price pruning with a longer window, first PoC against knapsack and grid |
| Win with the option ordering unchanged under the byte cap | Attention-level gain only | none (stay hypothesized) | P: decide whether a search move is worth testing |
| Pooled ratio at most 1.03 | The prompt-tail mask is as good as a transferred mask | C-0124 refuted; if the other probe also has at most 3 strict layers, C-0125 stays hypothesized and the thread closes | STOP this thread; tell main that prune can be priced separately at attention level |
| Between thresholds, or a sanity failure | Inconclusive | none | D: redesign (16K context, more documents) |

## Budget
- Max GPU-hours: 3 (L40S, QOS normal; expected about 1)
- Max wall-clock: 6 h including queue

## Pseudocode
```
ev = LlamaEvaluator(... as rot_layer_probe ...); KR.enable_kv_rotation('kv')
mod = ev.sample(s0le_arch[budget=5.155]); mod.config.use_cache=False
parity_check(one real prefix vs Qwen3Attention+KIVIFakeCache)
pass 1 (docs 0-7): collect per-layer per-KV-head query second moments Mq_pool from positions 8192-8256 of both sequences
for doc in docs(16, len>=8256, seed=1):
  for qset, seq in [('cont', ...), ('copy', ...)]:
    hook(layer l, q, k, v):
      K, V = k[:,:,:8192], v[:,:,:8192]; Qh = q[:,:,8192:8256]
      Mq = {'window': mean(q[:,:,8160:8192]**2), 'transferred': Mq_pool[l],
            'full': mean(q[:,:,:8192]**2), 'oracle': mean(Qh**2)}
      Oref = attn_causal(Qh, K, V)
      for src, b in product(Mq, [2,4]); for p in [16,32,48,64]:
        m = think_mask(K, Mq[src], p)
        Kq = m * fake_quant_rot(m*K, g=128, bits=b, sink=8)
        err[...] = ||o_proj(attn_causal(Qh,Kq,V)) - o_proj(Oref)||^2
ratios on docs 8-15, bootstrap, sanity (a)-(c)
```
~~~

Sources:
- [ThinK: Thinner Key Cache by Query-Driven Pruning (arXiv)](https://arxiv.org/abs/2407.21018)
- [Dual-QK: Sharp Queries and Flat Keys for Prunable 2-bit KV Caches (arXiv)](https://arxiv.org/pdf/2610.09827)
- [Expected Attention: KV Cache Compression by Estimating Attention from Future Queries Distribution (arXiv)](https://arxiv.org/abs/2510.00636v1)
I've analyzed E-0037. It refutes C-0124, I'm voting to kill it, and the thread should now wait for its other probe, E-0036.

## Summary
E-0037 tested whether a ThinK key mask built from other documents' query statistics beats a mask built from the same document's own full prompt. It does not. On 8 held-out documents, the median-over-36-layers error ratio (full-prompt mask error divided by transferred mask error, 2-bit keys, 64 pruned channels) is 0.998, with a 95 % interval of 0.983–1.015. The preregistered kill row is ratio ≤ 1.03, so it fires, and the whole interval lies below the threshold. The engine's call (KILL of C-0124) matches my reading of the raw per-layer table and the audit, which passed. I am confident in this result for the tested setting: 8K context, 64 continuation queries, one domain (gov_report).

## Analysis

### 1. Preregistered predictions, decision rule and engine call
- **Win (C-0124):** the median-over-layers continuation-error ratio, same-document full-prompt mask over transferred mask, at p = 64 pruned channels and 2-bit keys, is ≥ 1.08. In addition, `switch_gain` (the relative error reduction under the common byte cap when options are chosen with transferred moments instead of full-prompt moments) is ≥ 0.05.
- **Kill:** that ratio is ≤ 1.03.
- **Engine call** (`verdict.json`): KILL, ratio = 0.9976 < 1.03. My reading agrees.

### 2. What the raw data shows (recomputed where possible)
- **Per-layer rows** (`results/per_layer.csv`, rows with kbits = 2 and p = 64; evaluation documents 8–15 pooled):
  - The 36 full-over-transferred ratios run from 0.863 (layer 21) to 1.100 (layer 32) [OBS:E-0037].
  - The two middle sorted values are 0.996758 (layer 0) and 0.998363 (layer 29). Their mean is 0.99756, which is the reported statistic. The auditor recomputed the same two values from the raw npz [OBS:E-0037].
  - Only 2 of 36 layers reach 1.08 (layer 24: 1.090; layer 32: 1.100). About as many layers fall below 0.95 in the opposite direction (layers 11, 19, 21, 22, 28, 30). So the per-layer spread of about ±5 % is symmetric noise around 1, not a hidden subgroup effect [INFER].
- **Per document** (`per_unit.jsonl`, 8 documents, deterministic run, no seeds): ratios are 1.017, 0.975, 1.003, 0.963, 1.015, 1.012, 1.036, 0.980. The median over documents is about 1.007 and the maximum is 1.036. No document reaches 1.08 [OBS:E-0037].
- **Switch gain:** 0.0059, 95 % CI −0.016 to 0.028. 0 of 36 layers chose a different bit-and-depth option between the transferred and full-prompt sources [OBS:E-0037].
- **The ledger's original comparator** (last-32-query window): the window-over-transferred ratio at p64/k2 is 0.987, so the transferred mask does not beat ThinK's own window mask either. C-0124 fails under both its ledger wording and its preregistered wording [OBS:E-0037].
- **Mask overlap without an error difference:** the transferred and full-prompt masks share only 75–90 % of their pruned channels (median Jaccard 0.75 / 0.82 / 0.86 / 0.90 at p = 16 / 32 / 48 / 64). Their errors still agree to within about 2 % at every bit width and depth: the full-over-transferred medians range from 0.986 to 1.017 [OBS:E-0037].
- **Options chosen under the cap:** the cap is the bytes of the 3-bit, unpruned option. Every layer picks k3p16 (3-bit keys, 16 pruned channels) or k4p32 (4-bit keys, 32 pruned channels) under every mask source. No layer picks a 2-bit option, even though every 2-bit option is well under the cap [OBS:E-0037].
- **Sanity checks:**
  - 16-bit, unpruned: error 0.0.
  - Parity at layers 0, 17 and 35: masks match, key difference 0.0, maximum output relative error 2.2e-4 against a 1e-3 limit.
  - Planted 2-of-8 case: the scorer finds the enumeration optimum, channels (3, 6). All three pass [OBS:E-0037].

The executor's report agrees with the raw numbers everywhere I checked.

### 3. Decision rule as written
The ratio is ≤ 1.03, which maps to "Full-prompt moments suffice → C-0124 refuted → read with the other probe." I see no reason to call the rule wrong. The 1.03 threshold sits more than 1 SE above the observed upper bound.

### 4. Deviations from the preregistration and their impact
- **Byte cap was unspecified in the preregistration.** The executor used the 3-bit unpruned bytes, as in the sibling E-0036. This affects only `switch_gain` and option choice, not the primary ratio.
- **Upstream layers run with clean KV** (quantized weights only). This makes inputs identical across arms, which favours detecting a mask effect. It also means the test does not include compounding errors from earlier layers.
- **The window arm uses a bf16 scorer**, while the full and transferred arms use fp32. This affects the context ratio only, not the primary one.
- **The first attempt failed parity** because V is round-tripped through rotated 16-bit quantization outside the residual window. The rerun fixed the V replay and supersedes it; the raw-V numbers are kept for reference only.
- **The one-item check was submitted together with the full run**, against the smoke-test rule. It passed, so there is no impact.
- **`switch_gain` mixes mask gain with option switching** (auditor's note). With 0 switches it measures pure mask gain.

None of these deviations can turn a ratio of 0.998 (CI upper bound 1.015) into ≥ 1.08 [INFER].

### 5. Alternative explanations

| Alternative | Strength | Reasoning |
|---|---|---|
| Bug that makes the masks identical | Weak | The masks demonstrably differ (Jaccard 0.75–0.90), parity passed, and the planted case passed. |
| Too little variance to resolve 8 % | Weak | The CI half-width is about 1.6 %, well under the 8 % effect. |
| Continuation too short (64 tokens right after the prompt), so the full prompt is near-ideal by construction | Moderate, for the scope limit only | Query drift over thousands of decode tokens, or at 16K–128K, is untested [SPEC]. This is the natural `revive_if`. |
| Single domain (gov_report donors and targets) | Moderate, for scope | Same-domain donors should help transfer, so the null is if anything conservative for transfer's benefit [INFER]. Cross-task transfer is untested. |

### 6. Claim status changes
- **C-0124** (transferred query moments beat the prompt-derived mask) → killed, on audited evidence from E-0037.
- **C-0125** (no pruning–quantization coupling): its transfer half matches E-0037. It stays `hypothesized` until E-0036 (the noise-deletion probe for C-0123) reports.
- **C-0123:** unchanged, but see the new observation C-0128 below.

### 7. New observations
- **C-0127 (mask choice is flat near its optimum):** pruned-channel sets that differ by 10–25 % give attention-output error within about 2 % at 2–4-bit keys. In this regime, which marginal channels are pruned barely matters. A search metric that refines the mask source has little room to change decisions here [INFER].
- **C-0128 (2-bit keys never chosen under the 3-bit-unpruned cap):** this bears directly on C-0123. Even if pruning deletes 2-bit quantization noise, the 2-bit options must beat k3p16 and k4p32 at equal bytes to change an allocation. Here they never did with the final mask on.
- Neither observation is surprising beyond this thread.

### 8. Next stage
Stay in A to analyze E-0036, which is still running and is this thread's last pending experiment. No queued experiment becomes pointless: E-0036 tests a different mechanism (noise deletion) and is running, so it cannot be cancelled. No queue-ops are needed.

## Open questions
- **Does C-0123 change an allocation at all, given C-0128?** We don't know yet. The cheapest check is E-0036's own result, which is already running at 0 extra cost.
- **Does transfer matter at long decode horizons or longer contexts?** Unknown. The cheapest check is rerunning the probe with queries 1K–4K tokens past the prompt (about 1 GPU-h on L40S), but only if a later thread needs it. It is not proposed now.

## Ranked shortlist
1. **Analyze E-0036 (C-0123, noise deletion under the common cap).** It is the only remaining live hypothesis in this thread, and it decides whether T18 closes.
2. **Close T18 if E-0036 also misses.** C-0125's preregistered "double miss" then closes these follow-ups.

## Knowledge updates

```claims-jsonl
{"op":"update","id":"C-0124","status":"killed","evidence":[{"type":"experiment","ref":"E-0037"}],"notes":"Iter 115 (T18 A): E-0037 (audited, pass) measured the median over 36 layers of full-prompt-mask error over transferred-mask error at 64 pruned channels and 2-bit keys on gov_report documents 8-15 as 0.998 (95% doc-bootstrap CI 0.983-1.015), below the 1.03 kill threshold; switch gain 0.006 (CI -0.016 to 0.028) with 0 of 36 layers changing option; the transferred mask also did not beat the last-32-query window mask (window over transferred 0.987)."}
{"op":"update","id":"C-0125","status":"hypothesized","evidence":[{"type":"experiment","ref":"E-0037"}],"notes":"Iter 115 (T18 A): the transfer half of the null matched E-0037 (pooled ratio 0.998, at most 1.03); the coupling half awaits E-0036."}
{"op":"add","id":"C-0127","kind":"observation","title":"ThinK mask error flat across channel choices","statement":"In the ThinK plus rotated KIVI key cache of Qwen3-8B (s0le 5.155 weights, 8K gov_report prompts, 64 continuation queries), key-channel masks whose pruned sets overlap by only 75-90 percent (median Jaccard) give continuation attention-output errors within about 2 percent of each other (median-over-layers ratios 0.986-1.017 at 2-4 bit keys and 16-64 pruned channels), so the choice of marginal pruned channels barely affects error.","status":"observed","evidence":[{"type":"experiment","ref":"E-0037"}],"parents":["C-0124"],"predictions":["A mask built from any reasonable query-moment source (window, full prompt, pooled other documents) stays within 3 percent median-over-layers continuation error of the others at 8K context."],"falsified_by":"Any two of these mask sources differing by at least 5 percent in median-over-layers continuation error at the same depth and bits on held-out documents.","source":"A"}
{"op":"add","id":"C-0128","kind":"observation","title":"2-bit keys never chosen under 3-bit cap","statement":"When per-layer key bit width (2, 3 or 4) and ThinK prune depth (16-64 channels) are chosen per layer on gov_report documents 0-7 to minimise continuation attention-output error under a cap equal to the bytes of the 3-bit unpruned key cache, all 36 layers of Qwen3-8B choose 3-bit keys with 16 pruned channels or 4-bit keys with 32 pruned channels, and no layer chooses a 2-bit option, for every mask source.","status":"observed","evidence":[{"type":"experiment","ref":"E-0037"}],"parents":["C-0124"],"predictions":["E-0036, which uses the same cap, also selects no 2-bit option in most layers with the final mask on."],"falsified_by":"Under the same cap, at least 6 of 36 layers choose a 2-bit option in E-0036 or a repeat on fresh documents.","source":"A"}
```

```graveyard-jsonl
{"claim_ids":["C-0124"],"summary":"Building the ThinK key-channel mask from query second moments pooled on other documents, instead of the same document's own prompt queries, to lower decode-time attention-output error and change per-layer bit-and-depth choices.","reason":"E-0037 (audited) found the same-document full-prompt mask error over transferred-mask error at 64 pruned channels and 2-bit keys to be 0.998 (95% CI 0.983-1.015) on 8 held-out gov_report documents at 8K context, below the 1.03 kill threshold, with no layer changing its chosen option under the common byte cap and no advantage over the last-32-query window mask either.","revive_if":"A measurement at long decode horizons (queries at least 1,000 tokens past the prompt), at 32K-128K context, or with cross-task prompts shows the full-prompt-over-transferred error ratio at least 1.08 on held-out documents."}
```

```threads
threads:
  - problem: C-0116
    key_hypothesis: C-0123
    key_solution: null
    why: "Transferred query statistics were ruled out by E-0037; whether pruning deletes 2-bit key quantization noise (tested by the running E-0036) now decides whether this thread has anything left."
```

~~~brief
**What changed.** The idea that a pruning mask built from other documents' query statistics prices ThinK pruning better was refuted by an audited experiment, leaving one live hypothesis in the pruning–quantization thread.
**Question.** Does a ThinK key-channel mask built from query statistics pooled on other documents give lower attention-output error on later tokens than a mask built from the same document's full prompt, and does it change which bit-and-depth option wins under a fixed byte budget?
**Result.** No. E-0037 (transferred-versus-full-prompt mask probe) compared the two masks on 8 held-out long gov_report documents. Full-prompt error divided by transferred error was 0.998 (median over 36 layers, 2-bit keys, 64 pruned channels; 95 % interval 0.983–1.015). The win needed 1.08 and the kill fired at 1.03. No layer changed its chosen option. Two side findings: masks that prune quite different channels give almost the same error, and under a cap equal to the 3-bit unpruned cache, no layer ever chose 2-bit keys.
**Why we think so.** Tested by an audited experiment (one deterministic run, 8 documents × 64 queries; every sanity check passed).
**What would prove it wrong.** A ratio of at least 1.08 at much longer decode distances, longer contexts or across tasks. None of these was tested.
**Disagreements.** None yet; the other model reviews at the gate.
**Next.** Analyze E-0036 (does pruning delete 2-bit key quantization noise), which is already running at no extra cost. If it also misses, close this thread.
~~~

~~~research-md
# Pruning-axis coupling (ThinK × K/V quantization) — research overview
## Problem
The search space includes ThinK key-channel pruning, but no thread had studied how it interacts with key quantization. If the two axes interact, a search metric or move that respects the interaction could change which equal-memory configurations beat knapsack and grid. This is problem C-0116 (pruning-axis coupling gap).
## What is established
- From reading the code, not an experiment: the cache masks, rotates, quantizes, un-rotates and masks again, so the second mask deletes quantization noise on pruned channels.
- Verified papers: ThinK treats pruning as stackable with quantization (arXiv:2407.21018). Dual-QK studies 2-bit pruning with the full key stored (arXiv:2610.09827). LeanK uses static learned masks with KIVI (doi:10.18653/2025.emnlp-main.1584). None tests post-dequantization clearing or transfer against full-prompt moments.
- Tested by an audited experiment, E-0037 (transferred-versus-full-prompt mask probe; Qwen3-8B, s0le 5.155 weights, 16 gov_report documents at 8K context, 64 continuation queries):
  - A mask from other documents' query statistics is no better than the same document's full-prompt mask. The error ratio is 0.998 (95 % interval 0.983–1.015) against a 1.08 win threshold. It is also no better than ThinK's own last-32-query mask (ratio 0.987).
  - Masks whose pruned channels overlap by only 75–90 % give errors within about 2 % (C-0127, mask error flat across channel choices).
  - Under a cap equal to the 3-bit unpruned key cache, every layer chose 3-bit keys with 16 pruned channels or 4-bit keys with 32 pruned channels. No layer chose 2-bit keys (C-0128).
## Current hypotheses
- C-0123 (pruning deletes rotated 2-bit key quantization noise; reasoning only): a joint bit-and-depth choice beats a depth-from-4-bit policy under a common cap, and loses the advantage with the final mask off. Tested by E-0036, still running. C-0128 is a warning sign: if 2-bit options never win under the cap, the noise deletion may be real yet change no allocation.
- C-0125 (no coupling at the tested settings): its transfer half now matches the data. Its coupling half waits for E-0036. If E-0036 also misses, only these follow-ups close; broad independence stays unresolved.
## Tried and dropped
- Channel prices as metric terms (graveyard G-0011).
- The combined first preregistration, withdrawn because its win and kill rows contradicted each other.
- C-0124 (transferred query moments for the ThinK mask): killed by E-0037. It may be revived only if a ratio of at least 1.08 appears at long decode distances, at 32K–128K context, or across tasks.
## Open questions and next step
Analyze E-0036 when it lands. If it misses, close this thread. If it passes, check whether its advantage survives a fresh-item comparison against knapsack and grid. We don't know yet whether any of this holds beyond 8K context and 64 decode tokens; the cheapest check is the same probe at a longer decode distance (about 1 GPU-hour on an L40S), and it is worth running only if another thread needs it.
~~~

## Vote
E-0037 settled C-0124 (KILL, audited, CI clear of the threshold). The only open question in this thread is C-0123, which E-0036 is already testing at no further cost. C-0128 makes a pass there less likely to matter for allocation, which E-0036's analysis must address. No new hypothesis is worth proposing before that result: the mask-source axis turned out flat (C-0127). Priority goes down to low, because neither remaining question is likely to change other threads' work.

```vote
next: A
focus: [C-0123, C-0125]
reason: "E-0037 refuted the transferred-query-mask idea (C-0124); wait for the running E-0036 noise-deletion probe (C-0123), then close this pruning-coupling thread if it also misses."
est_cost_gpu_h: 0
unresolved_fatal: []
kill: [C-0124]
park: []
kill_direction: false
exploration_exception: false
calibration_passed: null
split: []
priority: low
escalate: false
escalate_reason: ""
```
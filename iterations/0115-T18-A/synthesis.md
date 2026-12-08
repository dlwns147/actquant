I analyzed E-0037 (the ThinK mask-transfer probe), answered the review, and finalized the stage. The engine's KILL of C-0124 holds. The review led to three corrections to my draft. The draft reused an existing claim ID, overstated a secondary comparison against ThinK's own mask, and set a status the reviewer had not endorsed. I recomputed every number below from the raw files (`summary.json`, `per_layer.csv`, `per_unit.jsonl`, `analyze_stdout.txt`). I am confident in the refutation for the tested setting: Qwen3-8B, 8K-token context, 64 continuation queries, gov_report only.

## Response to the review

The review raised one minor issue, called I1 here. It has two parts:
- **The comparator in C-0124's text.** C-0124's ledger statement compares against ThinK's last-32-query "window" mask. The locked decision rule compares against the same document's full-prompt mask.
- **The switch gain.** It mixes mask-only gains with option changes, and no layer changed its option.

The counter-proposal was to:
- record the full-prompt refutation;
- keep the window comparison as secondary evidence;
- if E-0036 finds an allocation effect, score both frozen allocations under each mask source on fresh documents at a byte cap fixed in advance.

**Accepted.** The review also exposed an error in my draft. The draft said the transferred mask "does not beat the window mask either". That holds only at the preregistered point: 2-bit keys and 64 pruned channels, where window error / transferred error = 0.987. At the options the layers actually chose under the byte cap, the transferred mask had 4.6 % lower capped error than the window mask (`exec_report.md`; the "gain under the cap" is the relative reduction in summed error at the chosen options). The window mask is also 4.0 % worse than the full-prompt mask at 3-bit keys with 16 pruned channels. But the window arm uses a bf16 scorer while the other two arms use fp32, so the comparison is confounded. I now record this as its own observation, C-0131, instead of claiming a double refutation.

I also checked the reviewer's option counts in `summary.json → choices`. They are correct: 13 layers chose 3-bit keys with 16 pruned channels (k3p16), and 23 layers chose 4-bit keys with 32 pruned channels (k4p32). Layers 17–34 all chose k4p32.

The reviewer endorsed **refuted** for C-0124, not killed. So the claim update now sets `refuted`, and the graveyard entry and the `kill` vote stay because the engine's kill row fired.

Separate fix: C-0127 already exists in the ledger (a UUID exact-match scorer observation). My new observations are renumbered C-0129, C-0130 and C-0131.

```response
- id: I1
  issue: "C-0124's ledger statement names the last-32-query window mask as comparator while the locked rule uses the same document's full-prompt mask; the switch gain mixes mask-only improvement with option changes and all 36 layers kept the same option."
  decision: accept
  reason: "The full-prompt refutation governs the verdict, and the window contrast is secondary; checking it showed the draft overstated it, because at the cap-chosen shallow options the transferred mask beats the window mask by 4.6 percent capped error (bf16-vs-fp32 scorer confound). The conditional fresh-document rescoring adds no cost now and becomes the follow-up if E-0036 finds an allocation effect."
  changed: "C-0124 update now status refuted (was killed) with notes separating the full-prompt refutation from the secondary window contrast; draft sentence 'does not beat the window mask either' removed; new observation C-0131 (window mask about 4 percent worse at shallow cap-chosen options, scorer-precision confound); draft observations C-0127/C-0129 renumbered C-0129/C-0130 because C-0127 already exists; Open questions and research-md now name the frozen-allocation fresh-document rescoring as the follow-up if E-0036 passes."
```

## Analysis

### 1. Preregistered predictions, decision rule and engine call

C-0124 (transferred query moments beat a prompt-derived ThinK mask) has two win conditions:
1. The median over 36 layers of the error ratio, full-prompt mask error / transferred mask error, must be ≥ 1.08. The ratio is measured on continuation queries, at 64 pruned channels and 2-bit keys.
2. `switch_gain` must be ≥ 0.05. This is the relative error reduction under a common byte cap when options are chosen with transferred moments instead of full-prompt moments.

The kill row is a ratio ≤ 1.03. The engine called KILL (`verdict.json`: ratio 0.9976 < 1.03), and my reading agrees [OBS:E-0037].

### 2. What the raw data shows

**Design.** One deterministic run of Qwen3-8B with s0le 5.155 weights. Documents 0–7 of gov_report supplied the donor statistics and the option choices. Held-out documents 8–15 each supplied 64 continuation queries after an 8,192-token prompt. A ratio above 1 favours transfer [OBS:E-0037].

**Primary statistic.**
- Pooled ratio: 0.9976, with a 95 % interval of 0.9834–1.0148 (1,000 paired document resamples).
- Per-layer ratios run from 0.863 to 1.100. Only 2 of 36 layers reach 1.08 (layer 24: 1.090; layer 32: 1.100).
- Six layers fall below 0.95 in the opposite direction. The layer spread is roughly symmetric noise around 1 [OBS:E-0037] [INFER].

**Per document.** The ratios for documents 8–15 are 1.017, 0.975, 1.003, 0.963, 1.015, 1.012, 1.036 and 0.980, with mean 1.000 ± 0.025 (SD). No document reaches 1.08. Leaving any one document out gives a pooled ratio between 0.992 and 1.002 (reviewer's recomputation) [OBS:E-0037].

**Switch gain.** 0.0059, with a 95 % interval of −0.016 to 0.028. No layer changed its option. With every mask source, layers 17–34 chose k4p32, and 13 layers (mostly 1–16, plus 35) chose k3p16. So the 0.6 % is pure mask gain at fixed options [OBS:E-0037].

**Window mask (secondary, mixed scorer precision).**

| Comparison | At 2-bit keys, 64 pruned channels | At the shallow options the layers chose |
|---|---|---|
| Window / full-prompt error | 0.989 | 1.040 at k3p16; 1.040 at k4p16; 1.025 at k4p32 |
| Window / transferred error | 0.987 (window slightly better) | — |
| Capped error, transferred versus window | — | 4.6 % lower with transferred |
| Capped error, window versus full-prompt | — | 4.3 % higher with window |

The window mask is slightly better at the deep preregistered point and about 4 % worse at the shallow depths the layers actually chose [OBS:E-0037].

**Mask overlap.** The transferred and full-prompt masks share only part of their pruned channels: median Jaccard 0.75 / 0.82 / 0.86 / 0.90 at 16 / 32 / 48 / 64 pruned channels. Yet their error ratios stay between 0.986 and 1.017 at every bit width and depth [OBS:E-0037].

**Sanity checks (all passed).**
- 16-bit keys, nothing pruned: error 0.0.
- Parity at layers 0, 17 and 35: masks match, key difference 0.0, maximum output relative error 2.2e-4 against a 1e-3 limit.
- Planted 2-of-8 case: the scorer finds the enumeration optimum, channels (3, 6).

The reviewer also recomputed the ratio from the raw-V archive and got 0.9975, so the fix to the V replay did not drive the result [OBS:E-0037].

The executor's report agrees with the raw numbers everywhere I checked.

### 3. Decision rule as written
The ratio is ≤ 1.03, so the rule reads: "full-prompt moments suffice → C-0124 refuted". The upper end of the interval (1.015) is below the kill threshold. I see no reason to call the rule wrong.

### 4. Deviations from the preregistration and their impact
- **The byte cap was unspecified.** The executor used the bytes of the 3-bit unpruned key cache, as in E-0036. This affects only `switch_gain` and the option choices.
- **Upstream layers run with clean KV.** This makes inputs identical across arms, but compounding error from earlier layers is not tested.
- **The window arm uses a bf16 scorer**, while the other two arms use fp32. This confounds the secondary window contrast only.
- **The first attempt failed parity** because V was replayed raw. The rerun replays V as the cache serves it (rotated 16-bit round-trip outside the residual window) and supersedes the first attempt.
- **The one-item check was submitted together with the full run.** It passed, so there is no impact.

None of these can move a ratio of 0.998 to ≥ 1.08 [INFER].

### 5. Alternative explanations

| Alternative | Strength | Reasoning |
|---|---|---|
| A bug makes the masks identical | Weak | The masks differ (Jaccard 0.75–0.90), and parity and the planted check passed. |
| Too little resolution to see an 8 % effect | Weak | The interval half-width is about 1.6 %. |
| Continuation too short or context too short, so the full prompt is near-ideal by construction | Moderate, as a scope limit | Untested [SPEC]. This is the `revive_if`. |
| Single domain | Moderate, as a scope limit | Same-domain donors should, if anything, favour transfer [INFER]. |
| One donor split | Weak to moderate | Leave-one-out stays at or below 1.002. Other donor splits are untested. |

### 6. Claim status changes
- **C-0124** → refuted (endorsed), graveyarded because the kill row fired.
- **C-0125** (no pruning–quantization coupling) stays hypothesized. Its transfer-ratio prediction (≤ 1.03) matched. But C-0131 is weak counter-evidence to its phrase "the prompt-tail mask is near-optimal", and its coupling half waits on E-0036.
- **C-0123** is unchanged. C-0130 is a warning for it.

### 7. New observations (none surprising beyond this thread)
- **C-0129:** the full-prompt and transferred masks give continuation errors within about 2 % despite 10–25 % different pruned sets.
- **C-0130:** no layer chose a 2-bit option under the 3-bit-unpruned cap.
- **C-0131:** at the shallow options that win under the cap, the last-32-query window mask is about 4 % worse than both full-prompt-based masks. This is confounded by the bf16-versus-fp32 scorer.

### 8. Next
Analyze E-0036 (C-0123, noise deletion), which is running at no extra cost. No queued experiment becomes pointless, and E-0036 cannot be cancelled while it runs. No queue-ops are needed.

## Open questions
- **Does C-0123 change any allocation, given C-0130?** Unknown. The cheapest check is E-0036 itself. If it passes, the follow-up is the counter-proposal from the review: freeze both allocations, fix the byte cap in advance, and score each allocation under each mask source on fresh documents, so mask gain and allocation gain are separated.
- **Is the window mask's ~4 % deficit at shallow depths real, or a bf16 artefact?** Unknown. The cheapest check is rerunning only the window arm with the fp32 scorer, well under E-0037's 0.72 GPU-h. It is worth running only if a search metric would use the window mask to price pruning.
- **Does transfer matter beyond 64 decode tokens or 8K context?** Unknown, and not proposed now.

## Ranked shortlist
1. **Analyze E-0036.** It is the last live test in this thread.
2. **Run the frozen-allocation, fresh-document rescoring**, only if E-0036 passes.
3. **Rerun the window arm with the fp32 scorer**, only if another thread needs window-mask pricing.

## Knowledge updates

```claims-jsonl
{"op":"update","id":"C-0124","status":"refuted","evidence":[{"type":"experiment","ref":"E-0037"}],"notes":"Iter 115 (T18 A, after gate): E-0037 (audited, pass) measured the median over 36 layers of same-document full-prompt-mask error over transferred-mask error at 64 pruned channels and 2-bit keys on gov_report documents 8-15 as 0.998 (95% doc-bootstrap CI 0.983-1.015), below the 1.03 kill threshold; switch gain 0.006 (CI -0.016 to 0.028) with 0 of 36 layers changing option (13 chose k3p16, 23 chose k4p32 under every mask source). Secondary, against the last-32-query window mask named in the statement text: the window mask is slightly better at 2-bit/64 pruned (window over transferred 0.987) but the transferred mask has 4.6 percent lower capped error at the chosen shallow options; the window arm used a bf16 scorer, so that contrast is confounded (see C-0131). The refutation is of the preregistered full-prompt comparison."}
{"op":"update","id":"C-0125","status":"hypothesized","evidence":[{"type":"experiment","ref":"E-0037"}],"notes":"Iter 115 (T18 A): the transfer-ratio prediction (at most 1.03) matched E-0037 (0.998); its phrase that the prompt-tail window mask is near-optimal is weakly contradicted by C-0131 (window mask about 4 percent worse than full-prompt at shallow depths, scorer-precision confound); the coupling half awaits E-0036."}
{"op":"add","id":"C-0129","kind":"observation","title":"Full-prompt and transferred ThinK masks equally accurate","statement":"In the ThinK plus rotated KIVI key cache of Qwen3-8B (s0le 5.155 weights, 8K gov_report prompts, 64 continuation queries), key-channel masks built from the same document's full-prompt queries and from other documents' pooled queries overlap in only 75-90 percent of pruned channels (median Jaccard) yet give continuation attention-output errors within about 2 percent of each other (median-over-layers ratios 0.986-1.017 at 2-4 bit keys and 16-64 pruned channels).","status":"observed","evidence":[{"type":"experiment","ref":"E-0037"}],"parents":["C-0124"],"predictions":["On fresh gov_report documents at 8K context, full-prompt and transferred fp32-scored masks stay within 3 percent median-over-layers continuation error at every bit width and depth from 16 to 64 pruned channels."],"falsified_by":"The full-prompt and transferred fp32-scored masks differ by at least 5 percent in median-over-layers continuation error at the same depth and bit width on held-out documents.","source":"A"}
{"op":"add","id":"C-0130","kind":"observation","title":"2-bit keys never chosen under 3-bit cap","statement":"When per-layer key bit width (2, 3 or 4) and ThinK prune depth (16-64 channels) are chosen per layer on gov_report documents 0-7 to minimise continuation attention-output error under a cap equal to the bytes of the 3-bit unpruned key cache, Qwen3-8B chooses 3-bit keys with 16 pruned channels in 13 layers and 4-bit keys with 32 pruned channels in 23 layers (all of layers 17-34), and no layer chooses a 2-bit option, for every mask source.","status":"observed","evidence":[{"type":"experiment","ref":"E-0037"}],"parents":["C-0124"],"predictions":["E-0036, which uses the same cap, selects a 2-bit option in fewer than 6 of 36 layers with the final mask on."],"falsified_by":"Under the same cap, at least 6 of 36 layers choose a 2-bit option in E-0036 or in a repeat on fresh documents.","source":"A"}
{"op":"add","id":"C-0131","kind":"observation","title":"Window ThinK mask worse at shallow depths","statement":"In E-0037 on Qwen3-8B at 8K gov_report context, the ThinK mask fitted on the last 32 prompt queries gives about 4 percent higher continuation attention-output error than masks from the full prompt or from transferred query moments at shallow prune depths (window over full 1.040 at 3-bit keys with 16 pruned channels and 4-bit keys with 16 pruned channels; 4.3 percent higher capped error at the chosen options), but not at 64 pruned channels (0.967-0.989), with the window arm scored in bf16 and the others in fp32.","status":"observed","evidence":[{"type":"experiment","ref":"E-0037"}],"parents":["C-0124"],"predictions":["Rescoring the window arm with the fp32 scorer keeps the window-over-full median ratio at 3-bit keys and 16 pruned channels at or above 1.03 on the same documents."],"falsified_by":"With the fp32 scorer the window-over-full median ratio at 3-bit keys and 16 pruned channels falls below 1.015 on the same documents.","source":"A"}
```

```graveyard-jsonl
{"claim_ids":["C-0124"],"summary":"Building the ThinK key-channel mask from query second moments pooled on other documents, instead of the same document's own full-prompt queries, to lower decode-time attention-output error and change per-layer key bit-width and prune-depth choices under a byte cap.","reason":"E-0037 (audited) found the same-document full-prompt mask error over transferred-mask error at 64 pruned channels and 2-bit keys to be 0.998 (95% CI 0.983-1.015) on 8 held-out gov_report documents at 8K context with 64 continuation queries, below the 1.03 kill threshold, and no layer changed its chosen option under the common byte cap.","revive_if":"A measurement at long decode horizons (queries at least 1,000 tokens past the prompt), at 32K-128K context, or with cross-task donor prompts shows the full-prompt-over-transferred error ratio at least 1.08 on held-out documents."}
```

```threads
threads:
  - problem: C-0116
    key_hypothesis: C-0123
    key_solution: null
    why: "Transferred query statistics were ruled out by E-0037; whether pruning deletes 2-bit key quantization noise and changes an allocation (the running E-0036) now decides whether this thread has anything left."
```

~~~brief
**What changed.** An audited experiment refuted the idea that a pruning mask built from other documents' query statistics prices ThinK channel pruning better than the document's own prompt. One hypothesis remains live in the pruning–quantization thread.
**Question.** Does a ThinK key-channel mask built from query statistics pooled on other documents give lower attention-output error on later tokens than a mask built from the same document's full prompt? And does it change which key bit width and prune depth win under a fixed byte budget?
**Result.** No. E-0037 (transferred-versus-full-prompt mask probe; Qwen3-8B, 8 held-out long gov_report documents) measured full-prompt error divided by transferred error at 0.998, with a 95 % interval of 0.983–1.015. This is the median over 36 layers, at 2-bit keys and 64 pruned channels. The win needed 1.08, and the kill line was 1.03. No layer changed its chosen option. Side findings:
- The two masks prune quite different channels but give almost the same error.
- Under a cap equal to the 3-bit unpruned cache, no layer ever chose 2-bit keys.
- ThinK's own last-32-query mask looked about 4 % worse at shallow depths, but it was scored at lower numeric precision, so this is unconfirmed.
**Why we think so.** Tested by an audited experiment (one deterministic run, 8 documents × 64 queries; all sanity checks passed; both models recomputed the numbers).
**What would prove it wrong.** A ratio of at least 1.08 at much longer decode distances, longer contexts or across tasks. None of these was tested.
**Disagreements.** None. Both models read the result as a refutation and keep ThinK's own mask comparison as secondary.
**Next.** Analyze E-0036 (does pruning delete 2-bit key quantization noise), already running at no extra cost. Close this thread if it also misses.
~~~

~~~research-md
# Pruning-axis coupling (ThinK × K/V quantization) — research overview
## Problem
The search space includes ThinK key-channel pruning, but no thread had studied how it interacts with key quantization. If the two axes interact, a search metric or move that respects the interaction could change which equal-memory configurations beat knapsack and grid. This is problem C-0116 (pruning-axis coupling gap).
## What is established
- From reading the code, not an experiment: the cache masks, rotates, quantizes, un-rotates and masks again, so the second mask deletes quantization noise on pruned channels.
- Verified papers (located in earlier iterations): ThinK treats pruning as stackable with quantization (arXiv:2407.21018). Dual-QK studies 2-bit pruning with the full key stored (arXiv:2610.09827). LeanK uses static learned masks with KIVI (doi:10.18653/2025.emnlp-main.1584). None tests post-dequantization clearing, or transfer against full-prompt query statistics.
- Tested by an audited experiment, E-0037 (transferred-versus-full-prompt mask probe; Qwen3-8B, s0le 5.155 weights, 16 gov_report documents at 8K context, 64 continuation queries, one deterministic run):
  - C-0124 (transferred query statistics beat the prompt-derived mask) is refuted. The error ratio was 0.998 (95 % interval 0.983–1.015) against a 1.08 win line and a 1.03 kill line. No layer changed its chosen option under the byte cap.
  - C-0129: masks from the full prompt and from other documents prune 10–25 % different channels but give errors within about 2 %.
  - C-0130: under a cap equal to the 3-bit unpruned key cache, 13 layers chose 3-bit keys with 16 pruned channels and 23 chose 4-bit keys with 32 pruned channels. No layer chose 2-bit keys.
  - C-0131, unconfirmed because of a precision confound: ThinK's own last-32-query mask was about 4 % worse than the full-prompt mask at shallow depths. It was scored in bf16 while the other masks were scored in fp32.
## Current hypotheses
- C-0123 (pruning deletes rotated 2-bit key quantization noise; reasoning only): a joint bit-and-depth choice beats a depth-from-4-bit policy under a common cap, and the advantage disappears with the final mask off. It is being tested by E-0036, still running. C-0130 is a warning sign: the noise deletion may be real yet change no allocation.
- C-0125 (no coupling at the tested settings): its transfer prediction matched. C-0131 weakly questions its claim that the prompt-tail mask is near-optimal. Its coupling half waits for E-0036.
## Tried and dropped
- Channel prices as metric terms (graveyard G-0011).
- The combined first preregistration, withdrawn because its win and kill rows contradicted each other.
- C-0124 (transferred query statistics for the ThinK mask), refuted by E-0037. It may be revived only if a ratio of at least 1.08 appears at long decode distances, at 32K–128K context, or across tasks.
## Open questions and next step
Analyze E-0036 when it lands. If it misses, close this thread. If it finds an allocation effect, freeze both allocations, fix the byte cap in advance, and score each allocation under each mask source on fresh documents, so mask gain and allocation gain are measured separately. We don't know yet whether the window mask's shallow-depth deficit is real. The cheapest check is rescoring only that arm in fp32, under one GPU-hour, and it is worth doing only if a search metric would price pruning with the window mask.
~~~

## Vote
- E-0037 settled C-0124 (refuted, audited, interval clear of the kill line).
- The only live test in this thread is E-0036 (C-0123, noise deletion), which is already running at no extra cost.
- C-0130 makes a pass there less likely to matter for allocation, and E-0036's analysis must address that.
- The mask-source axis turned out flat (C-0129). The only open side question, C-0131, is a cheap rescore that is not needed now.
- Priority goes to low, because neither remaining question is likely to change other threads' work.

```vote
next: A
focus: [C-0123, C-0125]
reason: "E-0037 refuted the transferred-query-mask idea (C-0124); wait for the running E-0036 probe of whether ThinK pruning deletes 2-bit key quantization noise (C-0123), then close this pruning-coupling thread if it also misses."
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
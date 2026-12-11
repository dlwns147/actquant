# Stage P, thread T15 (shared key scales and allocation ranking), iteration 84: final version after the gate

## Summary

This thread works on C-0108, the question of whether an irrelevant span that shares a key-cache quantization scale with fixed evidence can reverse the ranking of two memory-matched allocations. It also carries two archive recounts, C-0110 (wrong-record suffixes in lookup outputs) and C-0111 (a correct answer produced before a response-cap hit).

The reviewer found one fatal flaw in my draft. Swapping record order changes the model input, so any allocation-specific order effect would be confused with shared-key rounding. I accept the fix: keep the tokenized prompt fixed and change only which tokens share a key quantization block. I also accept that a log-probability interaction alone cannot promote the claim, because the same allocation can win on complete answers in both layouts. The first test now asks about the decision the project cares about, a complete-answer reversal between two byte-matched allocations. I accept the archive-recount fixes too.

I could not verify the repository paths, the exact key block size, or the recount numbers myself, so the engine's input check must confirm them. The mechanism is reasoning from published per-channel key quantization. A complete-answer reversal at Qwen3's budgets is unknown. My prior for it is about 20%, and the cheapest check is the probe below at at most 10 GPU-hours.

## Convergent points (draft and review)

- Per-channel key quantization shares one range across a block of consecutive tokens, so one extreme token coarsens every key in its block [FACT:arXiv:2402.02750] [INFER]. Outlier tokens are known to hurt channel-wise key quantization [FACT:arXiv:2505.10938].
- The open part is whether this reverses the order of two equal-memory intact allocations on the same lookup items. Neither the draft's searches nor the reviewer's found such a test [INFER].
- Both archive tasks deserve one zero-GPU census.

## Divergent points, and my answers

**I1 (major, accept in part).** The promotion criterion becomes a complete-answer reversal. Let D_apart and D_together be the 2-bit-key allocation's exact-match accuracy minus the 4-bit-key allocation's, in percentage points, with the evidence apart from or together with the outlier span. Define S = min(D_apart, −D_together). S is positive only if the 2-bit-key arm wins in one layout and loses in the other. I keep gold-span log-probability as a secondary continuous diagnostic, because it separated json_kv successes with AUROC 0.952 in C-0006. It cannot promote on its own.

I do not keep three mechanism claims. C-0113 (no material exposure) and C-0114 (weight and value dominance) become outcomes of one decision table instead of separate claims. The exposure gate covers the first, and the same-sign gap in both layouts covers the second. This also keeps the thread under the three-untested-claims cap.

I rebut one reading of the reviewer's 10-point margin. A 10-point lower bound at n = 100 needs a true S of about 15–20 points. Any smaller reversal would be too small to change a search decision, so the margin is deliberate. A HOLD result at n = 100 is expected to be common. The pre-stated extension to 200 items covers it.

**I2 (fatal, accept).** The packing swap replaces the record-order manipulation. The prompt, positions, values and answer stay identical. Only the grouping of key slots into quantization blocks changes. The rounded keys are returned to their original token indices before attention.

**I3 (major, accept).** Both recounts run as one CPU census. It joins the panel manifest to the output rows and reconstructs each prompt. The token hash is verified before records are extracted. Splice provenance uses exact unique-record matching on the reconstructed prompt. The cap-hit cohort comes from row flags and scores, not from net losses. The census also replays the original scorer on the full output and checks whether the scorer is monotone under shortening.

## Conflicts

None remain unresolved. The one open disagreement is the size of the margin. The reviewer proposed 10 points, and I keep it (see I1). Cheapest resolution: the first 10 items give the paired spread at no extra cost.

## Dropped

- **Record-order manipulation:** fatal confound (I2).
- **Gold-span log-probability promotion criterion:** a log-probability interaction can coexist with the same allocation winning in both layouts (I1).
- **Separate claims C-0113 and C-0114:** now outcomes of one decision table.
- **Net-loss cap-hit denominators (250 and 136):** the reviewer counted zero-score draw cap hits where the knapsack did not hit the cap, at 821 (5.155 GiB) and 524 (5.762 GiB). I have not verified those numbers. The census recomputes the cohort from row flags.
- **Position-only (recency) hypothesis:** the swap keeps every token position fixed.
- **Exposure-tail key-cost metric:** deferred until a reversal is shown. It must also meet the revival bar for G-0004 and G-0083, which means a new prediction that failures concentrate in exposed blocks.

## Ranked shortlist

1. **E-T15a, packing-swap reversal screen of one allocation pair.** At most 10 GPU-hours on L40S. It decides whether key-scale sharing can reorder allocations at all.
2. **E-T15b, archive census.** No GPU. It settles C-0110 and C-0111.
3. **Three-pair replication of C-0108.** It runs only after E-T15a promotes.

```response
- id: I1
  issue: "Promotion on a one-nat gold-span log-probability interaction can occur while the same allocation wins on complete answers in both layouts; C-0113 and C-0114 over-reach."
  decision: accept
  reason: "A ranking question needs a ranking endpoint; log-probability stays as a diagnostic. I keep the 10-point margin because a smaller reversal would not change a search decision."
  changed: "E-T15a predictions block now has win/kill rows on reversal_S_lower95 and reversal_S_upper95 with a 10-point margin; C-0113 statement rewritten as a complete-answer reversal; C-0113 and C-0114 not added as claims."
- id: I2
  issue: "Swapping record order changes the model input and confounds allocation-specific order effects with shared key rounding."
  decision: accept
  reason: "Correct and fatal: the prompt must stay fixed. Permuting only the key-to-block assignment isolates sharing."
  changed: "E-T15a Design now freezes the prompt and swaps equal-length key slots between blocks before fitting scales, then restores indices; added native-layout parity, within-block no-op, and byte-match checks; removed the 16-bit-key full-cohort control."
- id: I3
  issue: "Archive recount used net losses as the cap-hit cohort and read string matches as internal mechanisms."
  decision: accept
  reason: "A net-loss count is not the eligible cohort, and an output splice does not identify an attention mechanism."
  changed: "E-T15b Design and Inputs: cohort built from row flags and scores, token-hash-verified prompt reconstruction, scorer replay and monotonicity check; claims C-0110 and C-0111 now report observation counts only, with no mechanism verdicts."
```

## Knowledge updates

```claims-jsonl
{"op":"add","id":"C-0113","kind":"hypothesis","title":"Key packing reverses allocation order","statement":"On Qwen3-8B at 16K tokens and 5.762 GiB, with the tokenized prompt held fixed, moving an extreme-key-range span into the same key quantization block as a lookup record's answer reverses the complete-answer exact-match ordering of a byte-matched 2-bit-key allocation and a 4-bit-key allocation by at least 10 percentage points on each side, because the shared per-channel range coarsens the evidence keys.","status":"hypothesized","evidence":[{"type":"citation","ref":"arXiv:2402.02750"},{"type":"citation","ref":"arXiv:2505.10938"}],"parents":["C-0108"],"predictions":["With verified exposure (packed-key range ratio at least 2 at the answer tokens), the simultaneous paired 95% lower bound on S = min(2-bit-key minus 4-bit-key accuracy when apart, 4-bit-key minus 2-bit-key accuracy when together) exceeds 10 percentage points over at most 100 fresh prompts."],"falsified_by":"With verified exposure and passing parity checks, a simultaneous paired 95% upper bound on S below 10 percentage points means no material reversal for this pair; the same allocation winning in both layouts retires the tested pair.","source":"both","if_true":"Designers of mixed-precision KV-cache allocators would stop ranking key settings on a single evidence layout and would keep competing allocations alive through calibration across cache layouts.","notes":"Boring alternatives are decided by the same run: exposure ratio below 1.5 means no material outliers beyond sinks; exposure at least 2 with the same allocation winning in both layouts means weight and value error dominate."}
{"op":"update","id":"C-0108","status":"open","notes":"Iteration 84 (T15 P): first test is one byte-matched pair under a packing swap with the prompt fixed, scored on complete answers; the three-pair replication runs only if C-0113 is promoted."}
{"op":"update","id":"C-0110","status":"open","notes":"Iteration 84: census preregistered (E-T15b) on the verified E-0022 panel manifest and draw files; reports identifiable output splices, no mechanism verdict."}
{"op":"update","id":"C-0111","status":"open","notes":"Iteration 84: census preregistered (E-T15b) with a row-flag cap-hit cohort, full-output scorer replay and a scorer monotonicity check."}
```

```refs-jsonl
{"id":"arXiv:2402.02750","title":"KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache"}
{"id":"arXiv:2505.10938","title":"Accurate KV Cache Quantization with Outlier Tokens Tracing"}
```

Two further papers named in the review (arXiv:2612.03029 on local affine KV quantization and arXiv:2612.04275 on token regrouping for shared scales) are unverified recollection on my side. I did not locate them myself, so they are left out of the refs block.

```searches-jsonl
{"query":"KV cache quantization key group size versus bit width trade-off equal memory per-channel token group outlier tokens","where":"web","purpose":"novelty and baseline for C-0113","found":[{"id":"arXiv:2402.02750","title":"KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache","relevance":"high","note":"Key cache is grouped over consecutive tokens and quantized per channel."},{"id":"arXiv:2505.10938","title":"Accurate KV Cache Quantization with Outlier Tokens Tracing","relevance":"high","note":"A few unusual tokens hurt channel-wise key quantization; no allocation-ordering test."}],"conclusion":"The mechanism is known. Neither the draft's searches nor the reviewer's found an equal-memory complete-answer ordering test."}
```

```matrix-csv
arXiv:2402.02750,"KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache","LLM KV cache quantization","keys channel-structured","per-channel key groups over G tokens with full-precision residual","benchmarks","outlier co-members not tested","defines the quantizer whose shared ranges C-0113 manipulates"
arXiv:2505.10938,"Accurate KV Cache Quantization with Outlier Tokens Tracing","LLM KV cache quantization","few tokens deviate from channel pattern","outlier tokens distort shared ranges; excluded from quantization","benchmarks","no allocation-ordering test","closest mechanism to C-0113"
```

```graveyard-jsonl
```

```concept
flowchart LR
  P["fixed lookup prompt (tokens and positions frozen)"] --> K["fp16 keys"]
  K --> S["swap key slots between blocks (changed): outlier span with answer block or away"]
  S --> Q["per-block key quantizer, then restore token order"]
  Q --> A1["2-bit-key allocation"]
  Q --> A2["4-bit-key allocation, byte-matched"]
  A1 --> E["exact match per layout"]
  A2 --> E
  E --> R["reversal S"]
```

~~~prereg
# Preregistration — E-T15a: Packing-swap reversal screen for one allocation pair

**In plain words:** We take lookup prompts whose text never changes. We then change only which keys share a quantization block, putting an extreme-range span either with the answer's block or away from it. We compare a 2-bit-key and a 4-bit-key allocation at the same memory and count complete answers. If the better allocation flips, key-scale sharing can reorder allocations and is worth a search-metric idea. If it does not flip, this route is closed for the tested pair.

- Type: poc
- Target claims: C-0113 (problem C-0108)
- Code change: new (probe under `tests/rloop/`; it reuses the repository's quantized loader, KIVI cache and byte calculator)
- Depends on: none
- Size: up to 100 fresh synthetic json_kv prompts at 16,384 tokens, each scored for both allocations in both layouts, so 100 paired items. S needs two gaps of about 10 points each. The paired spread of an exact-match difference is unknown, so the first 10 items record it. Hold if the simultaneous interval stays wide after 100; extend to 200 items only if the first-10 spread predicts a decisive bound (pre-stated).
- Inputs (not verified by listing; the engine must check): the Qwen3-8B checkpoint and AWQ table under `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/`; `search/model/KIVICache.py`; `search/quant/kivi_utils/new_pack.py`; the json_kv generator in `search/utils/helmet.py` (new seed, disjoint from verdict manifests by value hash); `search/tests/rloop/t14_redund.py` as the runner pattern.
- Start from: `search/tests/rloop/t14_redund.py` (it scores complete lookup answers with the cache populated and the last prompt token held back); add the key-slot swap before the quantizer and restore afterwards.
- One-item command: none (new code); the executor smoke-tests one item and writes the exact wrapped line into the exec report
- Expected fields: per item × allocation × layout: `em`, `gen_tokens`, `gold_span_lp`, `first_wrong_token_logit_gap`, `exposure_ratio`; per allocation: `memory_gib`, config hash
- Question: With the prompt fixed, does moving an extreme-key-range span into the answer's quantization block reverse the exact-match order of two byte-matched allocations by at least 10 points on each side?

```predictions
- claim: C-0113
  role: win
  metric: reversal_S_lower95
  group: key_lean
  vs: key_rich
  direction: above
  threshold: 10
  why: "The simultaneous paired lower bound on the smaller of the two oriented gaps exceeds 10 points, so the ordering of the two allocations reverses materially with layout."
- claim: C-0113
  role: win
  metric: exposure_ratio
  group: key_lean
  direction: above
  threshold: 2
  why: "The swap must actually raise the packed key range at the answer tokens by 2x or more, otherwise the test is void."
- claim: C-0113
  role: kill
  metric: reversal_S_upper95_if_exposed
  group: key_lean
  vs: key_rich
  direction: below
  threshold: 10
  why: "With verified exposure, an upper bound below 10 points means no material reversal for this pair."
```

## Hypotheses under test & predictions
| Hypothesis | Predicted outcome if true | Predicted outcome if false |
|---|---|---|
| C-0113 packing reverses order | exposure ≥ 2; lower bound on S > 10 | upper bound on S < 10 with exposure ≥ 2 |
| Boring: no material exposure (decided by this run, no claim) | exposure < 1.5; gaps unchanged | exposure ≥ 2 |
| Boring: weight and value error dominate (decided by this run, no claim) | exposure ≥ 2; same allocation wins in both layouts | sign flips |

## Design
- **Manipulated variable:** key-to-block assignment only. For each item, the 8 non-sink prompt tokens outside the answer record with the largest FP16 per-channel key range are selected per layer. This uses no verdict labels. "Together": their key slots are swapped with 8 non-answer filler slots inside the answer value's block. "Apart": swapped with filler slots in a block at least two blocks away. Scales are fitted on the swapped layout and the reconstructed keys are written back to their original token indices before attention.
- **Controlled variables:** the tokenized prompt, positions, values, answer, ThinK pruning off, greedy decoding, the same L40S for every arm, and value precision.
- **Arms** (both ≤ 5.762 GiB and within 0.02 GiB of each other by the repository byte calculator): key_rich (K 4-bit) and key_lean (K 2-bit, with deterministically spaced per-linear weight upgrades to match bytes). Neither uses knapsack configs or allocations. Config hashes and actual bytes are logged.
- **Strongest simple baseline:** the native layout of the same two arms (no swap), which gives their ordinary gap.
- **Known-answer and sanity tests:**
  1. Plant a 20× key spike at position p. The rounding error must rise only for tokens in p's block, which also fixes the true block size and offsets.
  2. A within-block permutation must be an exact no-op after restoration.
  3. Native layout must match the repository's own cache on one real item.
  4. Both arms must meet the byte match.
  5. FP16 exact match must be ≥ 0.9.
  Any failure sends the design to redesign (stage D).

## Metrics
- **Primary:** S = min(D_apart, −D_together) in exact-match percentage points, with simultaneous paired 95% bounds from item resampling on all four outcomes together; `exposure_ratio`, the packed-key range ratio at the answer tokens, together over apart.
- **Secondary:** gold-span log-probability damage per arm and layout, the first-wrong-token logit gap, all generated tokens, per-item failure type.

## Decision rule (outcome → next action)
| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| exposure ≥ 2 and lower bound on S > 10 | Packing reverses this pair's order materially | C-0113 → supported (on review) | P: three-pair replication, then a tail-of-block-range key cost |
| exposure ≥ 2 and upper bound on S < 10, different allocation wins per layout but small | Real but immaterial | C-0113 → refuted for this pair | A, then close T15 |
| exposure ≥ 2 and the same allocation wins in both layouts | Weight and value error dominate | C-0113 → refuted | A, then close T15 |
| exposure < 1.5 | No material outliers beyond sinks | C-0113 → refuted | A, then close T15 |
| exposure between 1.5 and 2, or the interval is wide | Weak or unresolved | none (HOLD) | A: extend to 200 items or stop |
| any sanity test fails | Pipeline invalid | none | D |

## Budget
- Max GPU-hours: 10 (L40S). About 100 items × 2 layouts × 2 arms of 16K teacher-forced and greedy passes of ≤ 64 tokens, plus model builds.
- Max wall-clock: 24 h including queue.

## Pseudocode
```
check_blocks(quantizer); check_parity(); check_noop(); check_bytes(key_rich, key_lean)
for item in synthetic_jsonkv(seed=NEW, n=100):
    for layout in [apart, together]:
        K = fp16_keys(prompt); slots = pick_outlier_and_filler(K, layout)   # prompt fixed
        for arm in [key_rich, key_lean]:
            Kq = restore(quantize(swap(K, slots)), slots)
            save(item, layout, arm, em, lp, gap, exposure)
report D_apart, D_together, S with simultaneous paired 95% bounds
```
~~~

~~~prereg
# Preregistration — E-T15b: Archive census of lookup splices and early-correct cap hits

**In plain words:** Using only stored E-0022 outputs (no GPU), we count failed lookup answers that start with the target record's marker and end with another record's unique text, and wrong answers that hit the response cap although an earlier boundary already scored correct. The counts settle two bookkeeping questions about what the failures look like. They do not identify any internal mechanism.

- Type: diagnostic
- Target claims: C-0110, C-0111
- Code change: small (new CPU script under `tests/rloop/`; frozen task parsers reused)
- Depends on: none
- Size: all eligible archived units, as a census over the forty E-0022 draw files and the panel manifest. A single verified case settles an existence claim, and a zero is bounded to eligible rows only.
- Inputs (paths from the project record, not verified here): `/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0022/results/panel/panel_items.jsonl`, the draw files under `/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0022/results/p1`, `/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0022/audit.json`, `search/tests/rloop/e0013_score2.py`, `search/utils/helmet.py`.
- Start from: the existing E-0022 prompt-aligned recount script and `e0013_score2.py` for scorer replay, if present; otherwise new.
- One-item command: none
- Expected fields: per json_kv failure `target_marker_found`, `foreign_suffix_record_id` or null, `tokenization_verified`; per cap hit `boundary` in {first newline, first sentence end, first 32 tokens}, `correct_at_boundary`, `scorer_replay_matches`, plus the scorer's monotonicity result
- Question: How many eligible failures are identifiable wrong-record splices, and how many cap hits were already correct at a frozen earlier boundary?

```predictions
- claim: C-0110
  metric: verified_splice_count
  group: draws
  direction: above
  threshold: 0
  why: "Any token-hash-verified splice shows an output that matches parts of two source records."
- claim: C-0111
  metric: verified_early_correct_count
  group: draws
  direction: above
  threshold: 0
  why: "Any verified case shows a correct answer earlier in an output that then hit the cap."
```

## Hypotheses under test & predictions
| Claim | If true | If false |
|---|---|---|
| C-0110 splices exist | at least one verified splice, share reported per budget | zero among eligible rows |
| C-0111 early-correct cap hits exist | at least one cap hit scores correct at an earlier boundary after full-output replay | zero, or the scorer is monotone and cannot expose the event |

## Design
- **Manipulated variable:** none (archive census).
- **Controlled variables:** the frozen parsers; boundaries fixed before outputs are read; the target marker is the gold value's first 8 characters (the C-0106 definition) and must be unique among visible records; the terminal suffix is at least 8 characters and unique to a different visible record; prompts are reconstructed with the original tokenizer path and the token hash verified, and ambiguous, truncated and unreconstructable rows are reported separately. The cap-hit cohort is built from row cap flags and scores, and the genuine-stop-token check is applied on the final step.
- **Strongest simple baseline:** the knapsack rows of the same items, counted identically.
- **Known-answer test:** insert 5 synthetic splices and 5 synthetic early-correct cap hits into a copy of the files. All 10 must be detected and none of 5 clean controls.

## Metrics
- **Primary:** verified splice count and share per budget; verified early-correct count and eligible denominator per budget and task.
- **Secondary:** counts of ambiguous, truncated and unreconstructable rows; whether the scorer's postprocessor can turn a zero into a one under shortening (if not, record that this scorer cannot expose the event).

## Decision rule (outcome → next action)
| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| splices ≥ 1 | Identifiable wrong-source splices exist | C-0110 resolved with counts | A |
| splices = 0 | None among eligible rows | C-0110 closed, bounded to eligible rows | A |
| early correct ≥ 1 | Some cap hits had already answered | C-0111 resolved with share | A |
| early correct = 0 or scorer monotone | None, or not detectable | C-0111 closed | A |
| known-answer test fails | Parser invalid | none | D |

## Budget
- Max GPU-hours: 0 (CPU partition `cpu-max10`, QOS `nogpu`).
- Max wall-clock: 6 h.

## Pseudocode
```
for row in E0022 json_kv failures: verify token hash; marker=gold[:8]; suf=unique other-record suffix >=8 chars
for row in cap-hit rows: replay scorer on full output; for b in frozen boundaries: correct_at_b = scorer(out[:b])
report counts, shares and denominators per budget and task; knapsack rows counted the same way
```
~~~

```threads
threads:
  - problem: C-0108
    key_hypothesis: C-0113
    key_solution: null
    why: "C-0113 is the only candidate that could turn key-scale sharing into a search metric, and one 10 GPU-hour screen decides whether it matters."
  - problem: C-0110
    key_hypothesis: null
    key_solution: null
    why: "A free census that shows whether lookup failures ever splice two records."
  - problem: C-0111
    key_hypothesis: null
    key_solution: null
    why: "A free census that shows whether some cap-hit failures had already answered correctly."
```

~~~brief
**What changed.** The reviewer showed that our first design for the shared key-scale question was confounded, so the test now changes only which keys share a quantization block and asks about complete answers.
**Question.** Can an irrelevant span that shares a key-cache quantization scale with the evidence flip which of two memory-matched compression allocations answers a lookup better?
**Result.** Key quantization uses one range per channel for each block of consecutive tokens, so one extreme token coarsens every key in its block, and allocations with fewer key bits should suffer more. The new test keeps each prompt unchanged and only moves an extreme-range span into or out of the answer's block. It compares a 2-bit-key and a 4-bit-key allocation at 5.762 GiB on up to 100 fresh synthetic lookup prompts. A separate CPU census of stored outputs counts wrong-record splices and cap hits that had already answered correctly.
**Why we think so.** The block-sharing arithmetic and the outlier-token effect are reported in verified papers. That the effect reverses an allocation ordering is reasoning only, and my prior is about 20%.
**What would prove it wrong.** With the keys' range verified to rise at least twofold, the reversal being below 10 percentage points on one side, or the same allocation winning in both layouts.
**Disagreements.** None open; the reviewer's fixes were adopted, and I kept its 10-point margin.
**Next.** Run the screen (at most 10 GPU-hours on L40S) and the census (no GPU), then analyze. If it reverses, replicate on three pairs.
~~~

~~~research-md
# Shared key scales and allocation ranking — research overview
## Problem
Mixed-precision search for Qwen3-8B at 16K tokens must split memory between weight bits, key and value cache bits and group sizes, and key-channel pruning. Key-cache quantization uses one range per channel for each block of consecutive tokens, so the precision the evidence receives depends on which other tokens share its block. If that layout effect is large, a search that judges key settings on one layout can misrank allocations, and a search metric could be built from it. The thread also carries two archive counts: wrong-record splices in lookup failures and correct answers before response-cap hits.
## What is established
Nothing in this thread is established by an audited experiment yet. Reported in verified papers: KIVI quantizes keys per channel over groups of consecutive tokens with a full-precision recent window, and a small set of unusual tokens hurts channel-wise key quantization. Project context: random full-budget allocations (E-0022, 40 random allocations on fresh six-task items) fail key-value lookups mostly by near-miss copies after a correct start, and rarely by returning another record's value.
## Current hypotheses
C-0113 (packing reverses allocation order, not tested yet): with the prompt fixed, moving an extreme-key-range span into the answer's quantization block reverses the exact-match order of a 2-bit-key and a 4-bit-key allocation by at least 10 points on each side. The screen is one byte-matched pair at 5.762 GiB on up to 100 fresh prompts, at most 10 GPU-hours. Two boring outcomes are read from the same run: no material exposure, or weight and value error dominating.
## Tried and dropped
The record-order version of the test was dropped because it changes the input and confounds order effects with key rounding. Promotion on a log-probability interaction was dropped because it can occur while the same allocation wins in both layouts. A key-cost metric from the tail of block ranges is deferred until a reversal is shown; earlier attention-error and retrieval-flip metrics failed (project graveyard).
## Open questions and next step
We don't know yet the repository's key block size and offsets, or whether keys are rotated first. The planted-spike and parity checks settle both. Next: run the screen and the census, then analyze; if C-0113 is supported, run the three-pair replication.
~~~

## Vote

Both experiments are designed and ready for the queue. The screen decides whether shared key scales can reorder two byte-matched allocations at all, and the census costs nothing. Nothing else in this thread is worth designing before results arrive, so the next stage is A.

```vote
next: A
focus: [C-0113, C-0110, C-0111]
reason: "Two experiments are queued: a screen of at most 10 GPU-hours testing whether moving an extreme-key span into the answer's key-quantization block reverses which of two memory-matched allocations answers lookups better, with the prompt held fixed, and a zero-GPU census of stored lookup and cap-hit outputs; analyze when they return."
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
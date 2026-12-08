I merged the two hypothesis proposals and their reviews into the synthesis below. Its four new claims are untested reasoning. Before ranking it, I checked two disputed facts. The memory-fit figure (R² = 0.99998) is in graveyard row G-0118, and the *Lost in the Middle* paper (arXiv:2307.03172) exists with that exact title.

# Phase C synthesis — S3, iteration 30: why the knapsack beats `s0le` at the target budgets (C-0037, C-0043)

## Summary
Both candidates proposed competing explanations for one comparison on Qwen3-8B at 16K context. The comparison is between the archived sensitivity-based knapsack baseline and `s0le`, the project's configuration chosen by prose-fidelity search. The questions are whether the knapsack's lead at the 5.155 and 5.762 GiB memory budgets comes from memory miscounting (C-0037), and why compressed models return the wrong value on the key–value retrieval task `json_kv` (C-0043, compressed keys collide).

The candidates agree on four mechanisms: memory miscounting, record collision, position-dependent access, and payload-copy corruption. Candidate B adds two: an obsolete-value mechanism, and a "boring" hypothesis that retrieval does not matter at the target budgets. Candidate A adds the best mechanism test: a synthetic probe that exchanges payloads and positions independently and compares the logits of the target and rival records.

The main conflict is which measurement comes first. B wants a zero-GPU classification of stored answers, and A wants the crossed synthetic probe. The reviewers agree on how to split the work: the stored-answer tally is descriptive only, and the crossed probe is the causal test. Everything here is reasoning only. No audited experiment bears on these hypotheses yet.

---

## 1. Convergent (both candidates)

1. **Memory miscounting is the boring accounting hypothesis, and the byte recount tests it at zero GPU cost.** The mechanism: the reported bytes for some configurations may leave out storage for quantization scales, zero points, group-size overhead, or ThinK pruning masks and channel indices. A configuration that looks eligible could then really exceed its budget. [SPEC] Both use the registered prediction: the recount moves at least one compared configuration by more than 0.5% of the budget and changes either eligibility or which arm uses more memory. [OBS:knowledge/claims.jsonl]
   - Both give a low prior for this explaining a gap of about 1 macro point; B says low to medium. The reason is that past overspends happened at other budgets and context lengths. Every historical 128K pick overspent, and an attention hybrid overspent by 0.020 GiB at 4.548 GiB. [OBS:CHARTER.md] [OBS:knowledge/graveyard.jsonl]
   - The recount is E-0010, the archive byte recount combined with a re-score of the panel. Its state is **running**, not queued as A wrote. It has no analyzed result yet. [OBS:STATE.yaml]
2. **Record collision (C-0043).** Compression reduces the separation between the queried key and a similar distractor key, so the model reads the payload of another record. [SPEC]
   - Both predict that wrong answers return another existing record's complete payload, and that after the payloads are exchanged the error follows the key rather than the payload string or the slot. [INFER]
   - Both note that the documented failure type for `json_kv` is "suffix copy errors". [OBS:CHARTER.md]
3. **Position-dependent access.** Compression weakens access to some context locations, so whatever record sits in a favored slot, or at a given distance from the query, captures the answer. [SPEC]
   - Both predict that the error follows the slot when records are moved. [INFER]
   - Position sensitivity of key–value retrieval in long contexts is reported in *Lost in the Middle: How Language Models Use Long Contexts*. [FACT:arXiv:2307.03172] Both give a medium prior.
4. **Payload-copy corruption** (A calls it "payload continuation failure", B "value-readout / copy corruption"). The model selects the right record but corrupts the multi-token copy of its value after the early tokens, which produces a correct prefix with a wrong suffix. [SPEC]
   - Both predict that the error follows the payload when payloads are exchanged, and that the logit for the correct suffix drops even after a correct prefix. [INFER]
   - The archived `json_kv` suffix-copy errors at 4.548 GiB are the nearest observation. [OBS:CHARTER.md] Priors: medium (A), medium to high (B).
5. **What needs explaining is a 4.548 GiB task trade, not a target-budget win.** The knapsack's +19.0-point `json_kv` gain over `s0le` is at 4.548 GiB, where the knapsack loses 1.31 macro points overall. At 5.155 and 5.762 GiB it leads by 0.87 and 1.06 macro points (paired 95% intervals [+0.11, +1.60] and [+0.38, +1.75]; archived paired comparisons, independent seed count not given). [OBS:context/LEDGER.md] [OBS:knowledge/claims.jsonl C-0001] Both candidates note that a retrieval mechanism found on `json_kv` may leave most of the target-budget advantage unexplained. A states this in prose; B makes it a hypothesis (§2). [INFER]

## 2. Divergent (one candidate, survived review)

**From A:**
- **The crossed payload × position probe.** It uses fresh synthetic two-record prompts, queries both keys in every arrangement, and exchanges payloads and record positions independently. The payloads share a prefix, then differ at a distinct identifying token, then carry distinct multi-token suffixes. [INFER] Each answer is scored as exact target, exact rival, identifiable but corrupted target, or other. Two logit quantities are recorded:
  - the target-minus-rival logit at the first token that distinguishes the two values;
  - after the correct identifying token, the correct suffix token's logit relative to the strongest alternative, with both arms given the same correct prefix. [INFER]

  Both reviewers singled this out as the cleanest separator of collision from copy failure.
- **The shared-prefix ambiguity.** If two values share their first tokens, an answer copied from the wrong record looks exactly like a late copy error. The diagnostic token is therefore the first one that identifies the record, not the first token of the answer. [INFER]
- **Inference rule.** The unit of uncertainty is the independently drawn base record pair. The two queries and the rearrangements of one pair are repeated measures and must not inflate the sample size. [INFER]
- **Reporting rule.** Report the archived `json_kv` difference and its weighted contribution to the macro separately at each budget, so that a clear synthetic signature is not mistaken for an explanation of the aggregate gap. [INFER]
- **Collision counting rule (added by review R1).** For each base pair and arrangement, record whether both queries return the same record's complete payload; one of the two answers is correct by construction. Then compare how often this joint event occurs in each configuration. [INFER]

**From B:**
- **H6: retrieval does not matter at the targets (boring: task contribution or variance).** At 5.155 and 5.762 GiB the knapsack-minus-`s0le` `json_kv` contrast is too small to explain much of the macro gap. [SPEC]
  - The only tasks that survived Holm correction across tasks were `trec_fine` (+7.9) at 5.155, and `trec_coarse` (+9.7), `samsum` (+1.9) and `multi_news` (+0.8) at 5.762. `json_kv` did not survive at either target. [OBS:context/LEDGER.md]
  - Prior: medium to high. If true, the target-budget explanation belongs to the classification threads: T01/T02 (TREC coarse preference and ordering), T09 (compression correcting 16-bit reference errors, C-0041) and T10 (error in answer-separating directions, C-0039). [INFER]
  - As restated after review: H6 is tested by bounding the weighted `json_kv` contribution at each target against a stated practical-importance threshold, not by an interval covering zero (§4).
- **Obsolete-value mechanism (existing claim C-0044).** Addressing is intact, but the model returns a superseded value of a key that was updated later in the context. [SPEC]
  - It predicts that the error follows whichever payload is obsolete when the update order is reversed. Prior: low, because the `json_kv` generator may contain no repeated keys. [INFER]
  - The cheapest check is to grep the stored prompts for duplicate keys (zero GPU). Both reviewers say C-0044 should not be tested until that check confirms duplicates exist.
- **Descriptive archive tally (B's M2, rescoped by review).** On stored `json_kv` generations at all four budgets, count:
  - exact distractor payloads;
  - corrupted target payloads;
  - "unanswerable" outputs;
  - other outputs;
  - each item's record-to-query distance, on the same items for both arms. [INFER]

  It costs zero GPU-hours. It shows how often each kind of error occurs, but cannot assign causes (§4).
- **The 69-of-178 observation.** At 4.548 GiB, 69 of the 178 `json_kv` items whose gold first token was top-1 still failed generation. [OBS:context/LEDGER.md] B reads this as favoring copy corruption over collision. Review R1 adds that this holds only if the first token tells the records apart, which ties it to A's shared-prefix point. Review R2 accepts B's reading at 4.548.
- **Cross-thread reuse.** If T10 runs teacher-forced passes, the per-position gold-span log-probabilities that copy corruption predicts can be read from the same passes. [INFER]
- **Variant of the position hypothesis.** B proposed that KV quantization and ThinK pruning remove low-frequency rotary-position (RoPE) channels that long-range attention needs. Review R2 asked for this to be tagged as speculation, and it is now tagged `[SPEC]`. Because graveyard row G-0128 closed "RoPE/YaRN checks" and "pruning position", it stays in the parking lot (§7) and is not proposed here.

## 3. Conflicts (not resolved here)

| # | Conflict | Position A | Position B | Cheapest resolving action and cost |
|---|---|---|---|---|
| 1 | Which measurement has the most discriminative power per GPU-hour | The crossed payload × position probe. Its GPU cost is unknown until one prompt is timed. | Classifying the archived `json_kv` errors, run with the per-budget contribution. Zero GPU. Review R2 agrees; review R1 calls B's causal claim for it fatal. | Inspect the stored `json_kv` prompts (CPU, about 1 hour) to see whether key similarity and record position already vary independently across items. If they do, the archive tally can separate key from position preference; if not, only the crossed probe can. Separately, time one crossed prompt per arm (well under 0.1 GPU-hour). |
| 2 | Prior for record collision | Medium | Low to medium, because the documented failure type is suffix copying | Check in stored prompts whether different records' payloads share their first tokens (CPU, under 1 hour). If they do, a suffix error may be a wrong-record copy, and B's ground for the lower prior weakens. |
| 3 | Whether a retrieval mechanism is relevant at the target budgets | Treated as open; flagged in prose only | Medium-to-high prior that it is not relevant | Compute the knapsack-minus-`s0le` `json_kv` difference and its weighted macro contribution, with paired bounds, at each of the four budgets from stored outputs (zero GPU, CPU minutes). Compare the upper bound with a practical-importance threshold set in the preregistration. |
| 4 | Whether the miscount prior is "low" or "low to medium" | Low | Low to medium | E-0010 (already running, zero GPU). |

## 4. Dropped or corrected

| Item (source) | Reason (review) |
|---|---|
| B's claim that classifying archived errors separates five hypotheses causally | R1 marked this fatal. If the same distractor sits in the favored slot throughout, returning its payload is equally consistent with key confusion and position preference. **Kept as a descriptive tally only** (§2). |
| B's use of "a confidence interval covering zero" as evidence that retrieval is irrelevant at the targets | R1 marked this fatal. A wide interval can cover both zero and an important contribution, and a precisely estimated positive contribution can still be too small to matter. **Replaced** by bounding the weighted contribution against a stated threshold (C-0051 below). |
| B's reading of the G-0143 part-swap numbers as support for copy corruption | R2: misleading. In the 4.548 GiB `json_kv` part swap (gold-span log-probability: `s0le` −6.06, knapsack −2.23), the value-only swap gives −5.92, close to `s0le`. The attention hybrid gives −1.74, close to the knapsack, which fits attention-side addressing at least as well. G-0143 is also a forbidden why-ablation (the PI rule treats the knapsack as a baseline only). Removed as evidence for any hypothesis. |
| B's table entries predicting that every retrieval mechanism yields a positive target-budget contribution | R1: both arms could show a mechanism equally often at a target even if it explains a difference elsewhere. Removed from the discrimination table. |
| B's use of past overspends as evidence of byte discrepancy | R1: an eligibility violation under an earlier tolerance is not a discrepancy between reported and independently recounted bytes. Kept only as evidence that accounting slips have happened. |
| A's statement that E-0010 is queued | Factual correction: E-0010 is running and not yet analyzed. [OBS:STATE.yaml] |
| R2's doubt about the R² = 0.99998 memory fit | Checked: graveyard row G-0118 records "Calibration R²=.992 for ln J and .99998 for memory". The value stands. As B said, it shows that the memory model is internally consistent, not that it agrees with an independent recount. [OBS:knowledge/graveyard.jsonl G-0118] |

No fabrication was suspected by either review. The one citation, arXiv:2307.03172, was re-verified in this session.

**Graveyard check.** The retrieval *metrics* KVR, AFR and EVR (G-0065, G-0073, G-0083) were closed as selectors. The hypotheses here are mechanisms for one observed contrast, not selectors, so they are not re-proposals. [INFER] For position-dependent access and G-0128 (length laws, RoPE/YaRN checks, retrieval-head moves, pruning position), G-0128's revive_if condition is "a new mechanism with a stated prediction that differs on a named observation". The prediction here is that under an exchange of whole records the favored slot stays fixed while the favored key changes. No G-0128 study measured that observation. [INFER] The RoPE-channel variant is not covered by this argument and stays parked.

## 5. Ranked shortlist

**Measurements (all zero GPU before any GPU spend):**
1. **E-0010 byte recount** (running). It is the only test of memory miscounting, and if positive it invalidates the equal-memory comparison itself.
2. **Weighted `json_kv` contribution at each of the four budgets**, with paired bounds over independent items against a preregistered importance threshold. This is the most direct test of C-0051. If C-0051 holds, it scopes every retrieval hypothesis to the 4.548 GiB trade.
3. **Prompt-structure checks on stored `json_kv` items.** Check for duplicate keys (decides whether C-0044 is testable), payloads that share first tokens (decides how to read the 69-of-178 observation), and whether position and key similarity vary independently (decides whether the archive tally can be causal).
4. **Descriptive archive tally** of error types per arm and budget. It gives the frequency of each kind of error, not its cause.
5. **A's crossed payload × position probe with logits on a common correct prefix.** This is the only causal separator of collision, position and copy corruption. Time one prompt first. Run it if measurement 2 shows a meaningful retrieval share at a target, or to explain the 4.548 GiB trade.

**Hypotheses by current plausibility:**
1. C-0051 (retrieval does not matter at the targets): medium to high.
2. C-0050 (payload-copy corruption): medium to high for `json_kv` at 4.548 GiB, given the documented suffix errors.
3. C-0049 (position-dependent access): medium.
4. C-0043 (record collision): low to medium, contested (Conflict 2).
5. C-0037 (memory miscounting): low as an explanation of the gap. It is still the first to resolve because it costs nothing and is already running.
6. C-0044 (obsolete value): low. Do not test until duplicate keys are confirmed.

## 6. Discrimination table

The cells give predictions for each mechanism acting alone; several may coexist. "Contribution" means the paired, weighted `json_kv` contribution to the macro difference at a budget.

| Hypothesis | Byte recount (E-0010) | Contribution per budget | Archive tally (descriptive) | Crossed exchange: payloads swapped | Crossed exchange: whole records moved | Logits on common correct prefix |
|---|---|---|---|---|---|---|
| C-0037 miscount | Shift >0.5% of budget that changes eligibility or ordering | — | — | — | — | — |
| C-0043 collision | No change | — | Excess exact-rival payloads in the worse arm | Both queries follow one key to its new value | Favored key travels with its record | Rival wins at the first record-identifying token |
| C-0049 position | No change | — | Error rate varies with record–query distance | Both queries favor the value in one slot | Favored key changes when another record fills the slot | Identifying-token preference reverses with the move |
| C-0050 copy corruption | No change | — | Corrupted target with correct prefix dominates excess | Malformed suffix follows the payload | Suffix error travels with the payload | Correct identifying token, then suffix logit deficit |
| C-0044 obsolete value | No change | — | Superseded values (needs duplicate keys) | Error follows whichever payload is obsolete | — | — |
| C-0051 irrelevant at targets | No change | Upper bound of target contribution below threshold at both targets | Arms similar at targets | No target-budget prediction | — | — |

**Most discriminative per GPU-hour.** This is contested (Conflict 1). The resolution both reviews support is to run the zero-GPU items first (byte recount, contribution, prompt checks). Among GPU measurements, A's crossed probe is the only one that separates the three retrieval mechanisms causally.

## 7. Parking lot
- A ThinK-channel-specific position variant that splits RoPE frequency bands (B). Defer until the tally or probe shows position dependence, and state which G-0128 revive_if condition is met before reopening it.

## 8. Knowledge updates

```claims-jsonl
{"op":"add","id":"C-0049","kind":"hypothesis","title":"Position-dependent retrieval access under compression","statement":"On Qwen3-8B 16K json_kv-style retrieval, compression weakens access to particular context locations so that the record occupying a favored slot captures queries for either key, independent of which key or payload sits there.","status":"hypothesized","evidence":[{"type":"citation","ref":"arXiv:2307.03172"}],"parents":["C-0011"],"predictions":["In synthetic two-record prompts with independently crossed payload and position exchanges, the worse arm's excess wrong answers return whichever value occupies one slot, the favored key changes when whole records are moved, and the between-arm slot preference recurs on fresh base record pairs."],"falsified_by":"Under whole-record moves the favored key stays the same, and the paired between-arm position effect has a confidence interval excluding any effect large enough to account for the excess errors.","source":"both"}
{"op":"add","id":"C-0050","kind":"hypothesis","title":"Payload-copy corruption after correct record selection","statement":"On Qwen3-8B 16K json_kv-style retrieval, compression lets the model select the correct record and emit its record-identifying token but then corrupts the multi-token copy of the value, producing a correct prefix with a wrong suffix.","status":"hypothesized","evidence":[{"type":"log","ref":"CHARTER.md"},{"type":"log","ref":"context/LEDGER.md"}],"parents":["C-0011"],"predictions":["In crossed synthetic probes, the worse arm's excess failures follow the difficult payload across keys and positions, the answer contains the correct identifying token followed by a wrong suffix, and with both arms teacher-forced on the same correct prefix the correct suffix token has lower logit margin over its strongest alternative in the worse arm."],"falsified_by":"The worse arm's excess failures are complete copies of the rival record's value with the first error at the record-identifying token, and no conditional suffix-logit deficit is found after a correct identifying token.","source":"both"}
{"op":"add","id":"C-0051","kind":"hypothesis","title":"Retrieval irrelevant at target budgets","statement":"At 5.155 and 5.762 GiB on Qwen3-8B 16K, the knapsack-minus-s0le json_kv difference contributes too little to the eight-family macro difference to explain a meaningful part of the knapsack's archived advantage, which is instead carried by TREC and summarization tasks.","status":"hypothesized","evidence":[{"type":"log","ref":"context/LEDGER.md"}],"parents":["C-0011"],"predictions":["From stored archived outputs, the upper paired bound of json_kv's weighted contribution to the macro difference lies below a preregistered practical-importance threshold (a stated fraction of the macro gap) at both 5.155 and 5.762 GiB."],"falsified_by":"At either 5.155 or 5.762 GiB the lower paired bound of json_kv's weighted contribution to the knapsack-minus-s0le macro difference exceeds the preregistered practical-importance threshold.","source":"B"}
{"op":"update","id":"C-0037","status":"hypothesized","notes":"Iteration 30 S3: tested by E-0010 (archive byte recount and panel re-score), which is running with no analyzed result. The registered prediction and falsifier both include whether the knapsack-versus-s0le memory ordering is preserved. A recount that reverses the ordering while both arms stay eligible would establish an accounting discrepancy without establishing its effect on scores. Past overspends (all 128K picks; an attention hybrid at 4.548 GiB by 0.020 GiB) show that eligibility slips happen, not that reported and recomputed bytes disagree. The memory model's R2 of 0.99998 (graveyard G-0118) shows internal consistency only."}
{"op":"update","id":"C-0043","status":"hypothesized","notes":"Iteration 30 S3: 'record' means the key string together with its assigned payload; the occupied slot is a separate variable. Collision counting rule: per base record pair and arrangement, record whether both queries return the same record's complete payload, and compare that joint-event rate between arms. Uncertainty is computed over independently drawn base record pairs, with queries and rearrangements as repeated measures. Payloads should share a prefix and differ at a known first record-identifying token, because a shared prefix makes a wrong-record copy look like a late copy error. Archived error tallies cannot separate collision from position preference unless key and slot vary independently in the stored items."}
{"op":"update","id":"C-0044","status":"hypothesized","notes":"Iteration 30 S3: testable on archived json_kv only if stored prompts contain repeated keys with a latest-entry-wins rule; grep the stored prompts first (zero GPU) and park this claim if none exist."}
```

```refs-jsonl
{"id":"arXiv:2307.03172","title":"Lost in the Middle: How Language Models Use Long Contexts"}
```

```matrix-csv
arXiv:2307.03172,"Lost in the Middle: How Language Models Use Long Contexts","Multi-document QA and synthetic key-value retrieval with uncompressed LLMs","Relevant information position can be varied while content is fixed","Retrieval accuracy depends on where relevant information sits in a long context","Controlled position-sweep experiments","Does not address compression or differences between compressed configurations","Motivates the position control and position-dependent-access hypothesis (C-0049) in the crossed retrieval probe"
```

```threads
threads:
  - problem: C-0011
    key_hypothesis: C-0037
    key_solution: null
    why: "Memory miscounting is the only explanation that would invalidate the equal-memory comparison itself, and its zero-GPU byte recount (E-0010) is already running."
```

~~~brief
**What changed.** The knapsack's retrieval advantage now has four separable candidate mechanisms (wrong record, wrong position, corrupted copy, obsolete value) plus two boring alternatives: memory miscounting, and retrieval simply not mattering at the target budgets.
**Question.** Why does the knapsack baseline beat s0le (the search-selected configuration) at 5.155 and 5.762 GiB on Qwen3-8B at 16K context? Does memory accounting or retrieval failure on json_kv (a key-to-value lookup task) explain it?
**Result.** The knapsack's 19-point json_kv gain is at 4.548 GiB, where it loses overall. At the two target budgets, json_kv showed no task difference that survived correction for multiple comparisons; only TREC and summarization tasks did. So retrieval may explain the 4.548 GiB trade rather than the target wins. A synthetic test that swaps payloads and positions independently can tell the retrieval mechanisms apart.
**Why we think so.** Reasoning only, built on archived task tables. One verified paper shows that retrieval accuracy depends on where information sits in a long context. No audited experiment tests any of these hypotheses yet.
**What would prove it wrong.** Retrieval would matter after all if json_kv's weighted share of the target-budget gap is clearly above a preset importance threshold. Miscounting dies if the byte recount agrees within 0.5% of budget everywhere.
**Disagreements.** One model would run the GPU probe first; the other would first classify stored answers at no GPU cost. Reviewers agree the stored-answer tally is descriptive only. The models also disagree on how likely wrong-record collision is.
**Next.** Wait for the running byte recount, then compute json_kv's share of the gap per budget and check prompt structure (all CPU, a few hours). After that, time one synthetic probe prompt (well under 0.1 GPU-hour) before deciding on the full probe.
~~~

~~~research-md
# Mixed-precision search for long-context models — research overview
## Problem
We want one benchmark-free procedure that allocates weight precision, key/value cache precision and pruning under a hard memory limit. Its locked choices must beat both a sensitivity-based knapsack and a preset grid on fresh items.

On Qwen3-8B at 16K context, archived records show the knapsack beating the original search pick (s0le) by 0.87 macro points at 5.155 GiB and 1.06 at 5.762 GiB. At 4.548 GiB it loses by 1.31 points, despite a 19-point gain on json_kv, a key-to-value lookup task. Even the best of five archived independent configurations fell short of the knapsack by about 1 point at the targets (C-0003). Whether a different independent pool contains a winner (C-0011) is open.

The verdict uses a "fresh six-task" panel: json_kv, three KILT question-answering tasks, banking77 and clinic150. Success requires positive lower bounds at both targets and no significant loss on the historical panel.

## What is established
These are reported in verified papers:
- HELMET categories correlate weakly with one another (arXiv:2410.02694).
- LongBench covers distinct capabilities (arXiv:2308.14508).
- Key-value retrieval accuracy in long contexts depends on where the relevant information sits (arXiv:2307.03172).

No audited experiment has established a project mechanism. E-0001 (the fresh-item and baseline-output audit) was inconclusive. The archived task tables are records, not re-audited experiments. They show that at 5.155 GiB only TREC fine survived correction across tasks, and at 5.762 GiB only TREC coarse, samsum and multi_news did. json_kv did not survive at either target.

## Current hypotheses
All of the following are reasoning only.
- **C-0037 (memory miscounting).** Reported bytes may omit scales, zero points or pruning masks. Tested by E-0010, a zero-GPU byte recount that is running.
- **C-0051 (retrieval irrelevant at the targets).** json_kv contributes too little to the target-budget gap to matter. Tested by computing json_kv's weighted share of the gap per budget from stored outputs, against a preset importance threshold.
- **Retrieval mechanisms for json_kv**, mainly relevant to the 4.548 GiB trade. Each is separated by a crossed synthetic probe that swaps payloads and moves whole records independently, with logits read on a common correct prefix.
  - C-0043 (two keys collide, so both queries return one record);
  - C-0049 (one context position is favored);
  - C-0050 (correct record, corrupted multi-token copy);
  - C-0044 (obsolete value; testable only if the stored prompts contain repeated keys).
- **C-0038 (small pool plus noise hides winners).** In thread T07, tested by E-0013.
- **C-0039 (error in answer-separating directions)** and its competitor **C-0042 (answer stability under shuffling).** In threads T10/T11, tested by E-0011 and E-0012.
- **C-0040 (module precision thresholds).** Thread T08, tested by E-0009.
- **C-0041 (compression correcting 16-bit reference errors).** Thread T09, tested by E-0014.
- **C-0036 (six-task re-weighting of the knapsack contrast).** Tested by E-0010.
- **Other threads:**
  - C-0031 (repeated queries narrow intervals);
  - C-0032 (calibration draw);
  - C-0033 (seed near-ties);
  - C-0034 (key precision predicts retrieval loss);
  - C-0024 to C-0026 (the TREC coarse mechanism).
- **C-0023 (variance-limited power).** Unresolved. An exploratory estimate puts the margin needed at about 1.7 macro points.
- **C-0045 (early stopping after a correct prefix).** Parked until stored stop decisions are counted.

## Tried and dropped
These failed or were closed:
- reweightings of prose fidelity;
- margin and spectral readings;
- synthetic key/value retrieval scores used as selectors (KVR, AFR, EVR);
- FP16-referenced context-response scores;
- format-failure explanations;
- length laws and RoPE or pruning-position checks.

The part-swap ablation on json_kv is forbidden as a why-ablation and is not used as evidence. The archive witness test was not run because of its cost: about 300 A100-hours for a forecast winner prevalence of about 1%.

## Open questions and next step
1. **Zero-GPU checks first.** These are the E-0010 byte recount and json_kv's share of the gap at each budget. They also include checks on the stored json_kv prompts: repeated keys, payloads sharing first tokens, and whether key and position vary independently.
2. **Synthetic probe decision.** Time one crossed-probe prompt (well under 0.1 GPU-hour). Run the full probe only if json_kv's share is meaningful at a target, or to explain the 4.548 GiB trade.
3. **Open disagreement.** Whether stored-answer classification can stand in for the probe is still contested between the two models.

The minimum detectable advantage and the deferred exposure audit remain open.
~~~
# S2 problem discovery, final (main thread, iteration 48)

## Summary

This final version replaces the draft after answering the reviewer's five issues. The reviewer was right on most points. Four things changed:

- I withdraw my headline problem, "the fidelity ordering depends on the input distribution". The saved synthetic probe shows the reversal comes from the lookup family alone, and the classification family points the same way as prose.
- The grid-memory problem is now recorded as an observation with a likely cause and a concrete fix.
- The strongest new problem is a readout gap. Almost all of the knapsack's first-token edge on the synthetic lookup prompts is the knapsack emitting the answer directly while `s0le` emits a preamble. The saved outputs stop after one token, so we do not know whether the preamble answers recover.
- Retrieval mechanisms are deprioritised using the audited contribution estimate that already exists.

Confidence: high that the grid overspend and the readout gap are real problems. Medium on how large the readout gap is, because I could not re-tally the preamble pairs myself. I tried to run the tally script, but the sandbox required approval and none was given.

What I could and could not check in this session:

- **Checked by arithmetic.** The reviewer's family-level hidden-state means reproduce the pooled E-0011 figures in C-0064 (see I2). The reviewer's net gains of 63 and 50 correct first tokens match the E-0012 `summary.json` accuracies (see I3).
- **Not re-derived.** The "62 of 63" and "47 of 50" preamble pairs, the "95 of 99" repeated gold values, the grid overspend, and the E-0010 and E-0019 numbers. I could not open the files behind them. They are carried as reviewer-reported.
- **Missing reference.** The reviewer cites a file called `your_own_scan.md`, which does not exist in this directory. I treat its 0.5 to 1.5 GPU-hour estimate as unsupported.

## Responses to the review

**I1 — accept, with a likely cause added.**
- *What changes.* The grid overspend becomes a recorded observation, and the prospective trial must use a cap-feasible grid comparator.
- *Why.* The reported overspends of 0.024679 and 0.024124 GiB are 0.479% and 0.419% of their caps. The ledger records that the search picker tolerated a 0.5% memory overspend before Nov 23 (C-0037's notes). So the grid is probably over cap because of that old tolerance, not because of a formula bug. [INFER]
- *Check this implies.* The same tolerance could affect any other arm picked before the change. E-0010 covers the knapsack and `s0le`.
- *Cost.* Re-selecting from the original grid candidate set under the exact byte cap and freezing the picks is CPU-only. No grid verdict exists at any budget anyway (PI directive of 12-03), so no completed verdict is invalidated.
- *Open dependency.* Whether the original grid candidate set is still stored is unknown. If it is not, regeneration is needed.

**I2 — accept.**
- *What changes.* C-0074 as I drafted it (the fidelity flip) is dropped. The per-family hidden-state results are recorded as a descriptive observation, and the length-control run is cancelled.
- *Why.* The reviewer's E-0011 family means are knapsack minus `s0le`: classification +2,529 and +29, lookup −4,370 and −94, at 5.155 and 5.762 GiB. Pooling them (102 classification and 99 lookup prompts) gives −869 and −31.6. That reproduces the pooled values already in C-0064, which supports the numbers. [OBS:experiment/results/per_prompt.csv]
- *Effect on my draft.* My own falsifier ("the flip appears only in the record-lookup family") is therefore met.
- *Added point.* The classification family has the same sign as the prose results the reviewer reports from E-0019 (+116.8 and +37.9). The lookup family is the odd one out, and its readout is a preamble token (C-0068, in the claim ledger). So the "reversal" is more simply a readout-position artifact than an input-distribution effect. [INFER]
- *Caveat on E-0019.* E-0019 is not in the current queue or inbox, so its numbers are unaudited. My draft's statement that it was "queued" was stale.

**I3 — accept, with one added condition.**
- *What changes.* I promote the complete-answer replay to the top research gap.
- *Why.* The reviewer's net gains of 63 and 50 correct first tokens for the knapsack match `summary.json`. On the 99 lookup prompts with four orders each (396 prompt-orders), knapsack accuracy minus `s0le` accuracy is 0.2172 − 0.0581 = 0.159 at 5.155 GiB (about 63 prompt-orders) and 0.2096 − 0.0833 = 0.126 at 5.762 GiB (about 50). Absolute lookup accuracy is low for both arms: 0.05 to 0.22. [OBS:experiment/results/summary.json]
- *Why it matters.* The first-token sign agreement in C-0069 (3 of 4 budgets) comes almost entirely from this lookup behaviour. If the preamble answers recover on full decoding, that agreement is empty.
- *Condition I add.* The replay is a readout-validity diagnostic, not a revival of the shuffle-agreement metric C-0042. That metric is in the graveyard as G-0147, which requires a parsed-answer-span measure provably not maximised by a constant output. I do not claim that condition is met.
- *Design.*
  - Replay the E-0012 lookup prompts and orders on the four intact budgets (4.548, 5.155, 5.357, 5.762 GiB) for both arms, plus FP16 as a reference.
  - Freeze the response boundary and the parser before running.
  - Record generated tokens and the gold-versus-best-alternative value logit gap at the value position.
  - Report paired intervals over the 99 base prompts.
- *Cost.* I estimate 2 to 4 GPU-hours on L40S, to be confirmed by a one-prompt continuation timing check. The reviewer's 0.5 to 1.5 is unsupported.
- *Support.* The first-token versus text mismatch is reported in a verified paper for multiple-choice tasks. [FACT:arXiv:2402.14499]

**I4 — alternative.**
- *What the reviewer proposes.* A 4.548 GiB GPU probe that crosses both queries, payload exchange and record position.
- *Why I do not adopt it now.*
  - It is a GPU run on claims C-0043, C-0054 and C-0055 (key collision, position capture, payload-copy corruption) that I am gating.
  - 4.548 GiB is not a target budget.
  - The audited retrieval contribution at the targets is tiny (see I5).
- *What I adopt instead.*
  - Identifiable records become a binding design rule for any future lookup probe.
  - The replay in I3 reports accuracy separately for prompts whose gold value is unique and prompts where it repeats.
  - The saved manifest lists only 72 distinct values for 240 records, so repeats are guaranteed by pigeonhole. That the gold value repeats on 95 of 99 prompts is reviewer-reported. [INFER]
- *Effect.* This is a zero-extra-GPU control and answers the concern. The crossed 4.548 GiB probe stays gated behind the replay and the saved-output inspection in I5.
- *Literature.* Lost in the Middle studies key-value retrieval and varies the position of the relevant item. Its abstract does not say whether keys and values are unique, so I do not cite it for that. [FACT:arXiv:2307.03172]

**I5 — accept, keeping the claim status open.**
- *What changes.* The "run the zero-GPU C-0056 gate first" recommendation is dropped, because E-0010 already ran it.
- *Why.* E-0010 reports json_kv's contribution to the knapsack-minus-`s0le` macro as −0.125 and −0.0625 points at 5.155 and 5.762 GiB. Each has a paired upper bound of +0.125, against macro gaps of +0.87 and +1.06. At 4.548 GiB it is +2.375, which equals 19 json_kv points divided by 8 families. [OBS:E-0010 contributions, reviewer-reported] [INFER]
- *Status.* C-0056's prediction requires a threshold fixed before the outputs were read, and none was. I therefore keep it `hypothesized`. The numbers set diagnostic priority only.
- *Next step.* For the 4.548 GiB hypotheses, inspect saved generations and logits (zero GPU) before any new inference. For C-0055, separate complete rival values from failures after a correct prefix.
- *Park decision.* I no longer park C-0043, C-0054 and C-0055. They stay `hypothesized`, with the notes above.

```response
- id: I1
  issue: "The draft treated the grid memory overspend as unverified, although the repository formula puts all ten archived grid configurations over their caps."
  decision: accept
  reason: "Recorded as an observation. The overspends are about 0.48% and 0.42% of the caps, just under the 0.5% picker tolerance in use before Nov 23, so I add that likely cause. The grid is re-selected from its original candidate set under an exact byte cap and frozen before fresh items open."
- id: I2
  issue: "The draft proposed rerunning completed work and used a pooled synthetic reversal, although the classification family goes the opposite way from the lookup family."
  decision: accept
  reason: "The reviewer's family means reproduce the pooled E-0011 values in C-0064 (-869 and -31.6), so the reversal comes from lookup, which meets my own falsifier. The input-distribution claim is withdrawn and the length-control run is cancelled."
- id: I3
  issue: "The draft omitted the complete-answer readout gap, although correct-token versus preamble pairs account for nearly all of the synthetic first-token edge."
  decision: accept
  reason: "The 63 and 50 net first-token gains match the E-0012 summary accuracies. I add the condition that the replay is a readout-validity diagnostic and does not revive the graveyard shuffle-agreement metric, and I put its cost at 2-4 GPU-h pending a timing check."
- id: I4
  issue: "Repeated target values make output identity insufficient to identify the retrieved record on nearly all saved lookup prompts."
  decision: alternative
  reason: "The reviewer's 4.548 GiB crossed-exchange GPU probe targets a non-target budget on claims whose retrieval contribution is tiny at the targets. Instead, identifiable records become a design rule and the replay is stratified by unique versus repeated gold value, at no extra GPU cost."
- id: I5
  issue: "The draft gated retrieval work on an estimate that the audited panel reweighting already provides."
  decision: accept
  reason: "E-0010 already gives the signed contributions and intervals, so the gate recommendation is dropped. C-0056 stays hypothesized because no practical-importance threshold was preregistered, and saved 4.548 GiB outputs are inspected before any new inference."
```

## Candidate problems (ranked, most promising first)

### 1. Complete-answer readout of the synthetic lookup contrast (C-0074)

- **Problem (question).** Does the knapsack's first-token accuracy edge on the 99 synthetic lookup prompts survive when answers are decoded to completion and the value is parsed?
- **Evidence.**
  - The edge in net correct first tokens is about 63 (5.155 GiB) and 50 (5.762 GiB), out of 396 prompt-orders. [OBS:experiment/results/summary.json]
  - Both arms emit the format token ' The' first on 87 to 99 of 99 prompts (C-0068). [OBS:knowledge/claims.jsonl]
  - The reviewer reports that the gain is almost entirely a correct first token for the knapsack against ' The' for `s0le` (62 of 63 and 47 of 50). I did not re-derive this.
  - The saved outputs contain only the first token, so recovery cannot be assessed.
- **Why it matters.** It decides whether synthetic lookup prompts can serve as the base of any benchmark-free metric, and whether C-0069's sign agreement means anything.
- **Fundamental or engineering.** Mostly measurement validity. If the answers do not recover, it points to a real, directness-related failure mode (a candidate answer to C-0019, the question of what mix of placeholders, repeats and other failures drives the gap). That would be fundamental.
- **Closest existing work.** The first-token versus text-answer mismatch is documented for multiple-choice tasks. [FACT:arXiv:2402.14499] Nearest previous attempts are the graveyard first-token SQ scores (G-0044) and the closed shuffle-agreement metric (G-0147). Neither decodes complete answers on intact configurations. I found no paper that does this for fixed joint allocations. [INFER]
- **What would make it a non-problem.** The preamble answers recover on full decoding and the paired accuracy difference on complete answers matches the first-token difference.
- **Cheapest experiment.** The replay in I3: 2 to 4 GPU-hours on L40S, with a one-prompt timing check first.

### 2. Grid comparator exceeds the memory cap (C-0073)

- **Problem.** The charter's test is "beat both baselines at equal memory", but the archived grid configurations use more than their caps at all ten budgets. At the two targets they use 5.179679 and 5.786124 GiB, which is 0.024679 and 0.024124 GiB over 5.155 and 5.762. This is reviewer-reproduced and not re-derived by me. [OBS:R13 review; reviewer's recomputation]
- **Likely cause.** The pre-Nov-23 0.5% picker tolerance. [INFER]
- **Why it matters.** An over-cap comparator makes "equal memory" ill-defined for the success test.
- **Fundamental or engineering.** Engineering, with high stakes for the verdict.
- **Closest existing work.** C-0037 (memory miscounting) and the 0.020 GiB hybrid overspend in the ledger. Neither covers the grid at all ten budgets.
- **What would make it a non-problem.** A different accounting convention (residual, sink, group size) was used at selection time and the grid is within cap under it.
- **Cheapest experiment.** CPU only, under 0.1 CPU-hours: recompute the grid memory, re-select under the exact cap, and freeze hashes. It needs no research thread.

### 3. Record identifiability in lookup probes (C-0076)

- **Problem (question).** In the synthetic lookup prompts, a repeated gold value lets a complete answer be scored correct without retrieving the queried record. How much of lookup accuracy comes from prompts with a unique gold value?
- **Evidence.** The manifest has 72 distinct values for 240 records, so repeats are certain. [INFER] The 95 of 99 figure is reviewer-reported.
- **Why it matters.** It limits what any lookup-based metric can claim. It is a control, not a thread.
- **Cheapest experiment.** A zero-GPU count from the manifest, and stratification inside the replay.

### Withdrawn

- **Fidelity ordering depends on the input distribution** (my draft's C-0074). Not recorded as a claim. The per-family result is recorded as observation C-0075.
- **Zero-GPU C-0056 gate.** Already run as E-0010, so it is no longer a recommendation.

## Ranking

I rank (significance × probability real) / cost to verify.

1. **Readout gap (C-0074).** It is the one new problem that can change how every synthetic-prompt result is read. Its cost is a few GPU-hours, and it has a concrete decisive outcome either way.
2. **Grid cap (C-0073).** It is nearly free and necessary for the verdict. Its probability of being real is high given the tolerance explanation. It ranks second only because it is a baseline fix and not a scientific gap.
3. **Identifiability (C-0076).** It is a free control that folds into the replay.

I still propose no search method. A new metric needs the replay result first. If complete answers do not recover, "answers directly rather than with a preamble" becomes a candidate decision-level quantity to derive from.

## Open questions

- Is the original grid candidate set still stored, so that exact-cap re-selection is possible?
- Do preamble answers recover on full decoding (C-0074)?
- Are E-0019's prose numbers confirmed by an audit?
- E-0013, the uniform-sample prevalence test, is still running and decides whether any permitted configuration beats the knapsack at all.

## Knowledge updates

```claims-jsonl
{"op":"add","id":"C-0073","kind":"problem","title":"Grid comparator exceeds memory cap","statement":"Under the repository's memory formula at 16K context (group size 128, residual length 128, 8-token sink), every archived Qwen3-8B grid configuration uses more memory than its nominal budget, including 5.179679 and 5.786124 GiB at the 5.155 and 5.762 GiB targets (0.024679 and 0.024124 GiB over, about 0.48% and 0.42% of the caps), so the charter's equal-memory comparison against grid is not cap-feasible as archived.","status":"open","evidence":[{"type":"log","ref":"context/codex_rounds/R13_review_by_codex.md"}],"parents":["C-0037","C-0011"],"predictions":["Re-selecting from the original grid candidate set under an exact byte cap with the original grid selection rule yields picks whose recomputed memory is at or below each budget, and for most of the ten budgets the pick differs from the archived one."],"falsified_by":"Recomputation with the accounting used at selection time (or the audited byte recount in E-0010) shows the archived grid configurations within their caps at the 5.155 and 5.762 GiB targets.","source":"both","notes":"The overspends are just under the 0.5% picker tolerance in use before Nov 23 (see C-0037), which is the likely cause. Reproduced by a reviewer; not re-derived by the author in this session."}
{"op":"add","id":"C-0074","kind":"question","title":"Complete-answer readout of lookup edge","statement":"On the 99 synthetic lookup prompts with four orders each, does the Qwen3-8B knapsack's first-token accuracy edge over s0le at 5.155 and 5.762 GiB (about 63 and 50 net correct prompt-orders of 396) persist when answers are decoded to completion and the asserted value is parsed, or do the preamble answers of s0le recover?","status":"open","evidence":[{"type":"experiment","ref":"E-0012"}],"parents":["C-0068","C-0069","C-0019"],"predictions":["With a frozen response boundary and parser, the paired knapsack-minus-s0le difference in complete-answer accuracy over base prompts is at most half of the first-token difference at both targets, or its 95% interval includes zero."],"falsified_by":"The paired complete-answer accuracy difference stays at least 0.10 at both 5.155 and 5.762 GiB with the 95% interval excluding zero, so the first-token edge reflects real answer quality and not only the preamble.","source":"both"}
{"op":"add","id":"C-0075","kind":"observation","title":"Hidden-state reversal is lookup-only","statement":"In E-0011's synthetic prompts, the knapsack-minus-s0le total squared hidden-state error at 5.155 and 5.762 GiB was about +2,529 and +29 on the 102 classification prompts and -4,370 and -94 on the 99 lookup prompts; the family means reproduce the pooled -869 and -31 of C-0064, so the pooled reversal comes from the lookup family, whose readout position is a preamble token.","status":"observed","evidence":[{"type":"log","ref":"experiment/results/summary.json"}],"parents":["C-0064","C-0068"],"predictions":[],"falsified_by":"","source":"B","notes":"Family means were computed by the reviewer from E-0011's per-prompt file and checked here only by pooling arithmetic against C-0064. The author's draft claim that the fidelity ordering depends on input distribution is withdrawn."}
{"op":"add","id":"C-0076","kind":"question","title":"Lookup answers lack identifiable records","statement":"Because the synthetic lookup prompts use 72 distinct values for 240 records, the gold value repeats under other keys on most prompts (reported as 95 of 99), so a correct complete answer does not show that the queried record was retrieved; how much of lookup accuracy comes from prompts with a unique gold value?","status":"open","evidence":[{"type":"log","ref":"experiment/results/manifest.json"}],"parents":["C-0074","C-0043","C-0054"],"predictions":["On prompts whose gold value is unique, complete-answer accuracy differs from accuracy on prompts with a repeated gold value by more than 0.05 for at least one arm."],"falsified_by":"Accuracy on unique-gold and repeated-gold prompts differs by less than 0.05 for both arms at every budget.","source":"B"}
{"op":"update","id":"C-0056","status":"hypothesized","notes":"Iter-48: E-0010's audited reweighting gives json_kv contributions of -0.125 and -0.0625 macro points at 5.155 and 5.762 GiB (paired upper bound +0.125 each) against macro gaps of +0.87 and +1.06, and +2.375 at 4.548 GiB. Used for priority only: no practical-importance threshold was preregistered, so the claim cannot be marked supported."}
{"op":"update","id":"C-0043","status":"hypothesized","notes":"Iter-48: inspect saved 4.548 GiB generations and logits (zero GPU) before any new inference; target-budget relevance is low given C-0056's contribution estimate."}
{"op":"update","id":"C-0055","status":"hypothesized","notes":"Iter-48: first separate complete rival values from failures after a correct prefix using saved generations and logits; no new inference until then."}
```

```refs-jsonl
{"id":"arXiv:2402.14499","title":"\"My Answer is C\": First-Token Probabilities Do Not Match Text Answers in Instruction-Tuned Language Models"}
{"id":"arXiv:2307.03172","title":"Lost in the Middle: How Language Models Use Long Contexts"}
{"id":"arXiv:2502.04420","title":"KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference"}
{"id":"arXiv:2607.23047","title":"MixQuant: Adaptive Mixed-Precision Quantization for Large Language Models"}
{"id":"arXiv:2607.00908","title":"Beyond Activation Alignment: The Alignment-Diversity Tradeoff in Task-Aware LLM Quantization"}
{"id":"arXiv:2605.18475","title":"GAMMA: Global Bit Allocation for Mixed-Precision Models under Arbitrary Budgets"}
{"id":"arXiv:2609.24322","title":"The Undetected Damage of Quantization on Retrieval and How to Fix It"}
{"id":"arXiv:2512.07419","title":"Towards Training-free Automatic Proxy Discovery via Large Language Models for Mixed Precision Quantization"}
```

```searches-jsonl
{"query":"quantized LLM outperforms full precision in-context classification label bias shift quantization improves calibration","where":"web","purpose":"novelty and context for the knapsack beating FP16 on TREC coarse (C-0008, C-0024)","found":[{"id":"arXiv:2405.02743","title":"Beyond Performance: Quantifying and Mitigating Label Bias in LLMs","relevance":"partial","note":"Documents label bias in LLMs generally; says nothing about quantization changing it."}],"conclusion":"No paper was found showing a compressed model beating FP16 on in-context classification through a label-prior shift. No new claim was added from it."}
{"query":"mixed-precision weight quantization LLM search proxy perplexity does not predict downstream task ranking allocation arXiv","where":"web","purpose":"whether the failure of perplexity-style sensitivity on downstream tasks is known","found":[{"id":"arXiv:2607.00908","title":"Beyond Activation Alignment: The Alignment-Diversity Tradeoff in Task-Aware LLM Quantization","relevance":"high","note":"Reports a perplexity illusion; its remedy uses task data, which the charter forbids."},{"id":"arXiv:2605.18475","title":"GAMMA: Global Bit Allocation for Mixed-Precision Models under Arbitrary Budgets","relevance":"partial","note":"Lagrangian analysis of the loss; out of scope."},{"id":"arXiv:2512.07419","title":"Towards Training-free Automatic Proxy Discovery via Large Language Models for Mixed Precision Quantization","relevance":"partial","note":"LLM-evolved proxies; abstract does not say how they rank against downstream benchmarks."}],"conclusion":"The failure of perplexity-style sensitivity is reported by others; no benchmark-free, task-data-free fix was found."}
{"query":"quantization sensitivity ranking depends on calibration input distribution long-context versus short text mixed-precision layer sensitivity","where":"web","purpose":"novelty of the withdrawn input-distribution claim","found":[{"id":"arXiv:2502.04420","title":"KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference","relevance":"partial","note":"Reports KV sensitivity as input-independent."},{"id":"arXiv:2607.23047","title":"MixQuant: Adaptive Mixed-Precision Quantization for Large Language Models","relevance":"partial","note":"Sensitivity depends on upstream bit widths; not on input type."},{"id":"arXiv:2609.24322","title":"The Undetected Damage of Quantization on Retrieval and How to Fix It","relevance":"partial","note":"Retrieval top-1 changes while classification accuracy holds; margin-crossing idea already closed in our graveyard."}],"conclusion":"Nothing tests input-dependent ordering of fixed allocations. The claim is withdrawn on our own data, not on literature."}
{"query":"fetch arXiv:2402.14499 abstract","where":"arXiv","purpose":"verify the first-token versus text-answer precedent for C-0074","found":[{"id":"arXiv:2402.14499","title":"\"My Answer is C\": First-Token Probabilities Do Not Match Text Answers in Instruction-Tuned Language Models","relevance":"high","note":"Multiple-choice first-token scoring often disagrees with the text the model writes."}],"conclusion":"Precedent exists for multiple-choice only. Complete-answer scoring of intact joint allocations on lookup prompts is untested."}
{"query":"fetch arXiv:2307.03172 abstract","where":"arXiv","purpose":"check whether the key-value retrieval design is a precedent for identifiable records","found":[{"id":"arXiv:2307.03172","title":"Lost in the Middle: How Language Models Use Long Contexts","relevance":"partial","note":"Uses key-value retrieval and varies the position of relevant information; the abstract does not state whether keys and values are unique."}],"conclusion":"Not cited for key uniqueness."}
```

```matrix-csv
arXiv:2402.14499,"\"My Answer is C\": First-Token Probabilities Do Not Match Text Answers in Instruction-Tuned Language Models","multiple-choice evaluation of instruction-tuned LLMs","first-token probability stands in for the answer the model writes","mismatch with text answers, strongest for chat or safety tuned models","reported results (paper)","persists even when the prompt forces a template","precedent for the readout gap in C-0074, shown only for multiple choice"
arXiv:2307.03172,"Lost in the Middle: How Language Models Use Long Contexts","multi-document QA and key-value retrieval","relevant information can sit anywhere in the context","accuracy depends on the position of the relevant item","reported results (paper)","not specified in the abstract","precedent for varying record position in lookup probes"
arXiv:2607.00908,"Beyond Activation Alignment: The Alignment-Diversity Tradeoff in Task-Aware LLM Quantization","LLaMA-3-8B and Qwen2.5-7B mixed-precision, reasoning tasks","uses task data and a gradient-trace alignment criterion","perplexity-based sensitivity has tau near 0 with reasoning influence","reported results (paper)","target-only calibration hurts","confirms our failure is general; remedy needs task data, which the charter forbids"
arXiv:2607.23047,"MixQuant: Adaptive Mixed-Precision Quantization for Large Language Models","Llama-3.2-3B, Llama-2-7B, Mistral-7B under AWQ and GPTQ","layer error depends on upstream bit widths","isolated FP16-referenced sensitivity misprices","reported results (paper)","not specified in the abstract","contradicts our finding that an isolated-sensitivity allocation (the knapsack) beats joint search"
arXiv:2609.24322,"The Undetected Damage of Quantization on Retrieval and How to Fix It","quantized classification and retrieval models","top-1 survives only if gap exceeds twice the largest rounding error","margin between top two scores governs retrieval damage","reported results (paper)","models not named on the page","margin-crossing idea; closed in our graveyard, not re-proposed"
```

```brief
**What changed.** We replaced our main new problem. Instead of "error ordering depends on the input type", the top problem is now whether the knapsack's lead on synthetic lookup prompts is real or just a difference in how the answer begins.
**Question.** After two metric tests missed their predictions, which new gaps deserve a thread, and what can the existing results already answer?
**Result.** Three items. First, on 99 synthetic lookup prompts (4 orders each), nearly all of the knapsack's first-token accuracy lead at the two target budgets (about 63 and 50 more correct first tokens out of 396) is the knapsack giving the answer directly while the J-search pick `s0le` opens with the word "The". We only saved the first token, so we do not know whether those answers recover. Second, the grid baseline exceeds its memory cap at all ten budgets, at the two targets by about 0.025 GiB (0.4 to 0.5 percent). That is probably the old 0.5 percent tolerance, so the grid must be re-picked under an exact cap before the final test. Third, the earlier "fidelity ordering flips with input type" idea is withdrawn, because the flip appears only in the lookup half of the synthetic prompts.
**Why we think so.** The readout gap rests on a saved audited run (E-0012, the shuffle-agreement probe), and I verified the net counts by arithmetic. The preamble split and the grid recount are reviewer-reported and I could not re-run them. The first-token versus written-answer mismatch is reported in a verified paper for multiple-choice tasks only.
**What would prove it wrong.** If complete answers recover, the paired difference shrinks to under half the first-token difference, or its interval includes zero. If the grid is within cap under the selection-time accounting, the cap problem disappears.
**Disagreements.** The reviewer wanted a new GPU probe at 4.548 GiB on retrieval mechanisms. I declined it because that budget is not a target and the audited retrieval contribution at the targets is tiny.
**Next.** Replay the lookup prompts with full decoding, about 2 to 4 GPU-hours, and recompute the grid under an exact cap on CPU.
```

## Vote

The replay of the E-0012 lookup prompts is the cheapest decisive step. It gets its own thread so it does not wait for E-0013. The grid fix is CPU-only and needs no thread, but the PI should know the comparator is over cap, so I flag a non-blocking escalation.

```vote
next: P
focus: [C-0074, C-0073]
reason: "The knapsack's first-token lead on the synthetic lookup prompts is almost all a direct answer versus a preamble (C-0074), so a full-decoding replay of those prompts (about 2-4 GPU-hours) decides whether any synthetic-prompt result is usable; separately, the grid baseline is over its memory cap at all ten budgets (C-0073) and must be re-picked under an exact cap before the final test."
est_cost_gpu_h: 4
unresolved_fatal: []
kill: []
park: []
kill_direction: false
exploration_exception: false
calibration_passed: null
split: [C-0074]
priority: normal
escalate: true
escalate_reason: "The grid comparator used 5.1797 and 5.7861 GiB at the 5.155 and 5.762 GiB targets, about 0.4-0.5 percent over the caps and probably because of the old 0.5 percent picker tolerance; the grid needs to be re-picked under an exact cap before the success test, so the equal-memory comparison against grid is not yet valid."
```
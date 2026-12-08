# S2 problem discovery (main thread, iteration 48)

## Summary

I looked at what changed since the last scan: audited and inbox results E-0011 (decision-subspace probe), E-0012 (shuffle agreement), E-0010 (byte recount, not readable here), the running E-0013 (uniform sample) and the queued E-0019 (prose rerun of the E-0011 measurement). I also read the graveyard (147 entries), the ledger and the literature record, and ran five new searches. The project's metric space is heavily mined, so most candidate gaps were duplicates of existing claims or graveyard entries, and I dropped them. Two genuinely new problems survive, plus one gating recommendation for the four focus claims. I am moderately sure of the first and the gate. I am less sure of the second, which may be a non-problem. No search lens was given in Run info; I used contradiction mining and evaluation-gap mining.

## What I checked and did not carry forward

- **Fidelity-to-FP16 and margin-based scores** (J variants, TR, margin erosion, tail attention) are graveyard items with no met `revive_if`. The 2609.24322 gap bound ("top-1 survives only if the gap exceeds twice the largest rounding error") is a margin-crossing idea, already closed as "margin crossing C, Bayes risk". I do not re-propose it.
- **Compression correcting FP16 errors** (C-0041, C-0047, C-0048) and the TREC class-offset questions (C-0024 to C-0026) already have threads, so I add nothing.
- **A response-mode share question** (what fraction of the verdict gap is preamble, abstention or restarts versus ordinary wrong answers) is the existing open question C-0019. I do not duplicate it.
- **Literature on the central failure** (reported in the papers, not verified by our experiments):
  - TASA (arXiv:2607.00908) reports a "Perplexity Illusion": perplexity-based layer sensitivity has Kendall tau near 0 with reasoning-relevant sensitivity, so our failure is not project-specific. [FACT:arXiv:2607.00908]
  - Its remedy uses task data, which the charter forbids. It also reports that calibrating on target-task data alone can hurt. [FACT:arXiv:2607.00908]
  - GAMMA (arXiv:2605.18475) uses a hidden-state reconstruction objective under an augmented Lagrangian plus integer programming. That is a Lagrangian analysis of the loss, so it is out of scope. [FACT:arXiv:2605.18475]
  - TAP (arXiv:2512.07419) is a proxy search by an LLM. I have not seen how its proxies relate to downstream rank. [FACT:arXiv:2512.07419]
  - MixQuant (arXiv:2607.23047) argues that sensitivities measured with other layers at FP16, which is the knapsack's reference, misprice allocations. Yet that kind of allocation beats our jointly measured search at the targets. [FACT:arXiv:2607.23047]
  - This is a contradiction between the literature and our data, and an instance of the project's central question C-0011. It is not a new claim.

## Candidate problems (ranked, most promising first)

### 1. The fidelity ordering of two fixed allocations may depend on the input distribution (C-0074)

**Problem (kind: problem).** For the same two Qwen3-8B allocations (knapsack and `s0le`, the J-search pick), the ordering by FP16 fidelity differs between short prose and long in-context decision prompts. If so, the J-family failure is partly about *where error is measured*, not only about which divergence is used.

**Evidence.**
- On the last 512 tokens of 16 gov_report documents, the squared change in the FP16 top-1 minus top-2 logit gap is larger for the knapsack. It is 3.758 versus 3.226 at 5.155 GiB and 1.734 versus 1.506 at 5.762 GiB, with no intervals, and in-sample for `s0le`. [OBS:C-0065]
- J, TR (total centred-logit squared error), D (branch-intervention) and others also rank the knapsack worse on prose at both targets. [OBS:C-0002]
- On E-0011's 201 synthetic decision prompts (classification and record lookup), the knapsack had lower pooled total hidden-state error. The paired differences were −869 [−1396, −321] at 5.155 GiB and −31 [−57, −4] at 5.762 GiB. [OBS:C-0064]
- Caveat: in C-0064's classification family alone, point estimates without intervals had the knapsack higher on both total and projected error at both targets. So the flip may come only from the record-lookup family, whose first token is mostly a format token (' The', 87 to 99 of 99 prompts). [OBS:C-0068]
- The E-0011 audit also returned pass false for missing provenance records. [OBS:C-0064]

**Why it matters.** Every benchmark-free score assumes error measured on the calibration distribution transfers to decisions on long task prompts. A same-quantity, two-distribution contrast tests that directly. It would also say whether an input-matched measurement is a derivable principle or only a retrofit.

**Fundamental or engineering.** I argue fundamental, because the error operator acts through attention over many keys, and its effect depends on how much context the decision reads. [INFER] Against this, KVTuner reports that KV-cache sensitivity is a model property independent of input prompts. [FACT:arXiv:2502.04420]

**Closest existing work.**
- Nearest previous attempts are graveyard "corpus or document selection", "deployment-length loss", "needle/recall objectives", the synthetic key/value retrieval score KVR, and synthetic many-shot aggregation. All of them changed the score or the pool, not the measured quantity for fixed arms.
- Searched: no published study directly measures whether the fidelity ordering of two allocations flips between prose and long in-context inputs. MixQuant averages over sampled upstream contexts, and 2609.24322 shows the at-risk inputs differ by task type, but neither tests this. [FACT:arXiv:2607.23047] [FACT:arXiv:2609.24322]

**What would make it a non-problem.**
- On the same hidden-state quantity, prose also gives lower total error for the knapsack.
- Or the flip appears only in the record-lookup family, where the first token is a format token.

**Cheapest experiment.**
- E-0019, already queued at about 5 GPU-h, gives prose total and projected error with the same code as E-0011.
- The comparison with E-0011 per family and per budget then costs about 0 extra GPU-h.
- One control would separate in-context load from length: synthetic prompts at 4K tokens with and without in-context content, about 3 GPU-h on L40S.
- Rerun the E-0011 provenance fix first, so its numbers can be cited.

### 2. The grid comparator may exceed the memory cap at the two targets (C-0073)

**Problem (kind: problem).** The charter's success test is "beat both knapsack and grid at equal memory". A reviewer recomputed memory with the repository function and found the grid arms using 5.17968 and 5.78612 GiB, which is 0.025 and 0.024 GiB (about 0.5% and 0.4%) over the nominal caps of 5.155 and 5.762. [OBS:context/codex_rounds/R13_review_by_codex.md]

**Evidence and limits.**
- This is a single reviewer's claim.
- C-0037 asks the same question about the knapsack and `s0le`. E-0010, the byte recount, is in the inbox, and I could not read its result. If it already covers the grid, this problem is settled.

**Why it matters.** An over-cap comparator makes "equal memory" ill-defined and could inflate or deflate every win over grid. It is an evaluation-integrity gap in the success criterion.

**Fundamental or engineering.** Engineering, with high stakes for the verdict.

**Closest existing work.** C-0037 (knapsack and `s0le` only) and the 0.020 GiB hybrid overspend recorded in the ledger. Neither covers the grid at the targets.

**What would make it a non-problem.** E-0010 reports the grid within the cap, or the reviewer used a different accounting (for example, a different residual or sink setting).

**Cheapest experiment.** CPU recompute of the 10 grid and 10 knapsack budgets with `compute_memory`, 0 GPU-h and under 0.1 CPU-h. If the grid is over cap, a cap-feasible grid must be regenerated before any prospective trial.

### 3. Gate for the focus claims on retrieval mechanisms (C-0043, C-0054, C-0055, C-0056)

These four are existing claims, not new problems, so I add no new claim for them.

- C-0043 is key collision, C-0054 is position-dependent access and C-0055 is value-copy corruption. All three explain json_kv errors.
- C-0056 says json_kv's weighted contribution at 5.155 and 5.762 GiB is too small to explain the target-budget wins.
- The task-wise table in the ledger shows significant differences at the targets only for trec_fine at 5.155, and for trec_coarse, samsum and multi_news at 5.762. The json_kv gap of +19 is at 4.548 GiB. [OBS:context/LEDGER.md]
- So the three mechanisms are plausibly irrelevant to the target budgets. [INFER]

**Recommendation.** Run the 0-GPU C-0056 gate first. It uses stored verdict outputs and is cheap. Park C-0043, C-0054 and C-0055 until that gate returns. Do not spend GPU on them before then.

## Ranking

The ranking follows (significance × probability real) / cost to verify.

1. **C-0074** is first because it explains why the J family fails, it reuses queued and stored runs, and it can seed a theory-derived measurement principle.
2. **C-0073** is second. It has the cheapest check, but it matters only if the recount does not already cover it, and it needs no thread.
3. The C-0056 gate is cheap but concerns a past trade, not a path to a new metric.
4. I found no other problem I would defend as new and not already closed. The ranking for the claims block is therefore C-0074, then C-0073.

The directive asks for at least three competing metrics or methods. A pure S2 answer does not propose methods, and I found only one new problem with a clear metric path (C-0074). I do not pad this to three. I defer method design to P, where the directive can be met with competing hypotheses derived from C-0074 and from whatever E-0013 and E-0019 return.

## Open questions

- Does E-0010 already cover the grid and cap question (C-0073)? The cheapest way to find out is to read its output.
- Does the prose-versus-synthetic flip survive per family and with intervals (C-0074)? The cheapest way is E-0019 against E-0011.
- E-0013 (the uniform-sample prevalence test) decides whether any permitted configuration beats the knapsack at all. I cannot settle that here.

## Knowledge updates

```claims-jsonl
{"op":"add","id":"C-0073","kind":"problem","title":"Grid comparator may exceed memory cap","statement":"Under the repository's memory accounting at 16K context, the archived grid arms at the two target budgets use 5.17968 and 5.78612 GiB, which is about 0.025 and 0.024 GiB above the nominal caps of 5.155 and 5.762 GiB, so the charter's 'equal memory' comparison against grid is not currently cap-feasible.","status":"open","evidence":[{"type":"log","ref":"context/codex_rounds/R13_review_by_codex.md"}],"parents":["C-0037","C-0011"],"predictions":["Recomputing memory for all ten grid and ten knapsack allocations with the repository's compute_memory function gives grid memory above its cap by more than 0.01 GiB at 5.155 and 5.762 GiB, and the knapsack and the J-search pick s0le within their caps."],"falsified_by":"Recomputation (or the byte recount in E-0010) shows the grid arms within their caps at both target budgets, or shows that the reviewer's accounting used different residual or sink settings.","source":"A"}
{"op":"add","id":"C-0074","kind":"problem","title":"Fidelity ordering depends on input distribution","statement":"For the same two Qwen3-8B allocations (the knapsack and s0le, the J-search pick) at 5.155 and 5.762 GiB, the ordering by hidden-state error relative to FP16 differs between 4K-token gov_report prose and long in-context decision prompts, so FP16-fidelity scores measured on prose may mis-order allocations on the prompts where decisions are scored.","status":"open","evidence":[{"type":"log","ref":"context/LEDGER.md"},{"type":"experiment","ref":"E-0011"}],"parents":["C-0065","C-0064","C-0002"],"predictions":["With the same total post-normalization hidden-state error code on prose (E-0019) and on E-0011's synthetic prompts, the knapsack-minus-s0le total error difference is positive (knapsack higher) on prose and negative on the synthetic prompts at both targets, with paired 95% intervals excluding zero in the in-context classification family alone as well as pooled."],"falsified_by":"The knapsack-minus-s0le total error difference has the same sign on prose and on the synthetic prompts at both targets, or the sign flip appears only in the record-lookup family whose first answer token is mostly the format token ' The'.","source":"A"}
{"op":"update","id":"C-0056","status":"hypothesized","notes":"Iter-48 S2 recommendation: run this zero-GPU gate on stored verdict outputs before any GPU work on C-0043, C-0054 or C-0055, because the archived task-wise table shows significant target-budget differences only in trec_fine (5.155) and trec_coarse, samsum, multi_news (5.762), while the json_kv +19 is at 4.548 GiB."}
{"op":"update","id":"C-0043","status":"hypothesized","notes":"Iter-48 S2: gated by C-0056; do not spend GPU until the C-0056 zero-GPU contribution estimate shows json_kv matters at 5.155 or 5.762 GiB."}
```

```refs-jsonl
{"id":"arXiv:2607.00908","title":"Beyond Activation Alignment: The Alignment-Diversity Tradeoff in Task-Aware LLM Quantization"}
{"id":"arXiv:2512.07419","title":"Towards Training-free Automatic Proxy Discovery via Large Language Models for Mixed Precision Quantization"}
{"id":"arXiv:2512.19206","title":"MixKVQ: Query-Aware Mixed-Precision KV Cache Quantization for Long-Context Reasoning"}
{"id":"arXiv:2605.18475","title":"GAMMA: Global Bit Allocation for Mixed-Precision Models under Arbitrary Budgets"}
{"id":"arXiv:2609.24322","title":"The Undetected Damage of Quantization on Retrieval and How to Fix It"}
{"id":"arXiv:2607.23047","title":"MixQuant: Adaptive Mixed-Precision Quantization for Large Language Models"}
```

```searches-jsonl
{"query":"quantized LLM outperforms full precision in-context classification label bias shift quantization improves calibration","where":"web","purpose":"novelty and context for the knapsack beating FP16 on TREC coarse (C-0008, C-0024)","found":[{"id":"arXiv:2405.02743","title":"Beyond Performance: Quantifying and Mitigating Label Bias in LLMs","relevance":"partial","note":"Documents label bias and calibration in LLMs in general; says nothing about quantization changing it."},{"id":"arXiv:2505.23783","title":"Boosting In-Context Learning in LLMs Through the Lens of Classical Supervised Learning","relevance":"partial","note":"Argues label-marginal calibration only shifts the decision boundary; not about quantization."}],"conclusion":"No paper was found showing a compressed model beating FP16 on in-context classification through a label-prior shift. This is neither established nor ruled out, and I add no new claim from it."}
{"query":"mixed-precision KV cache quantization layer-wise bit allocation search long-context benchmark arXiv","where":"web","purpose":"related search metrics and methods for the KV axis","found":[{"id":"arXiv:2512.19206","title":"MixKVQ: Query-Aware Mixed-Precision KV Cache Quantization for Long-Context Reasoning","relevance":"partial","note":"Allocates per key channel by quantization difficulty and query relevance; a channel-level method, not a full W+KV+pruning search metric."},{"id":"arXiv:2502.04420","title":"KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference","relevance":"high","note":"Already in the ledger; claims KV sensitivity is an input-independent model property, the main counterpoint to C-0074."}],"conclusion":"KV-only methods allocate by sensitivity or channel statistics; none validated a benchmark-free score against verdicts across W, KV and pruning. KVmix (arXiv:2506.08018) also appeared in the results but I did not open it."}
{"query":"zero-cost proxies fail to beat parameter count rank correlation neural architecture search proxy","where":"web","purpose":"whether simple-cost controls beating proxies (memory-order control beating TR) has precedent","found":[{"id":"arXiv:2503.18646","title":"unverified recollection (title not read; ZeroLM-style zero-cost proxy paper)","relevance":"partial","note":"Result snippets say zero-cost proxies lose to parameter count on Transformer search spaces; not opened."}],"conclusion":"Snippets only; not used as support and not in the refs block."}
{"query":"mixed-precision weight quantization LLM search proxy perplexity does not predict downstream task ranking allocation arXiv","where":"web","purpose":"whether the failure of perplexity-style sensitivity on downstream tasks is known and what is proposed","found":[{"id":"arXiv:2607.00908","title":"Beyond Activation Alignment: The Alignment-Diversity Tradeoff in Task-Aware LLM Quantization","relevance":"high","note":"Reports a Perplexity Illusion (Kendall tau near 0 between perplexity-sensitive and reasoning-relevant layers); remedy uses task data, which the charter forbids."},{"id":"arXiv:2605.18475","title":"GAMMA: Global Bit Allocation for Mixed-Precision Models under Arbitrary Budgets","relevance":"partial","note":"Hidden-state reconstruction plus augmented Lagrangian and integer programming; out of scope (Lagrangian analysis)."},{"id":"arXiv:2512.07419","title":"Towards Training-free Automatic Proxy Discovery via Large Language Models for Mixed Precision Quantization","relevance":"partial","note":"LLM-evolved training-free proxies; abstract does not say how they rank against downstream benchmarks."}],"conclusion":"The failure of perplexity-style sensitivity on downstream decisions is reported by others, so it is not project-specific; no benchmark-free, task-data-free fix was found."}
{"query":"quantization sensitivity ranking depends on calibration input distribution long-context versus short text mixed-precision layer sensitivity changes with context length","where":"web","purpose":"novelty of C-0074 (input-distribution dependence of fidelity ordering)","found":[{"id":"arXiv:2502.04420","title":"KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference","relevance":"high","note":"States KV sensitivity is independent of input prompts; evidence against C-0074 for KV-only sensitivity."},{"id":"arXiv:2607.23047","title":"MixQuant: Adaptive Mixed-Precision Quantization for Large Language Models","relevance":"partial","note":"Shows isolated-layer sensitivity misprices allocations because sensitivity depends on upstream bit widths; averages over sampled upstream configurations, not over input types."},{"id":"arXiv:2609.24322","title":"The Undetected Damage of Quantization on Retrieval and How to Fix It","relevance":"partial","note":"Reports retrieval top-1 changes in 14 to 46% of queries while classification accuracy holds; ties it to the top-two score gap. Shows which inputs are at risk depends on task type."}],"conclusion":"No published study directly tests whether the fidelity ordering of two allocations flips between prose and long in-context inputs; KVTuner's input-independence claim is the main counter-evidence."}
```

```matrix-csv
arXiv:2607.00908,"Beyond Activation Alignment: The Alignment-Diversity Tradeoff in Task-Aware LLM Quantization","LLaMA-3-8B and Qwen2.5-7B mixed-precision, reasoning tasks","uses task data and a gradient-trace alignment criterion","perplexity-based sensitivity has tau near 0 with reasoning influence","reported results (paper)","target-only calibration hurts","confirms our failure is general; remedy needs task data, which the charter forbids"
arXiv:2607.23047,"MixQuant: Adaptive Mixed-Precision Quantization for Large Language Models","Llama-3.2-3B, Llama-2-7B, Mistral-7B under AWQ and GPTQ","layer error depends on upstream bit widths","isolated FP16-referenced sensitivity misprices","reported results (paper)","not specified in the abstract","contradicts our finding that an isolated-sensitivity allocation (the knapsack) beats joint search"
arXiv:2609.24322,"The Undetected Damage of Quantization on Retrieval and How to Fix It","quantized classification and retrieval models","top-1 survives only if gap exceeds twice the largest rounding error","margin between top two scores governs retrieval damage","reported results (paper)","models not named on the page","margin-crossing idea; closed in our graveyard, not re-proposed"
```

## Brief

```brief
**What changed.** We narrowed the problem list to two new problems and one gate, because most candidate gaps were already tested or closed.
**Question.** After the last two metric tests failed, which new gaps are worth a thread, and which running work can answer them cheaply?
**Result.** Two new problems. First, the same two compressed configurations (the knapsack and the J-search pick) may rank in opposite order by 16-bit fidelity depending on whether error is measured on prose or on long task-style prompts (C-0074). Second, the grid baseline may exceed the memory cap at the two target budgets by about 0.025 GiB (C-0073), which would make "equal memory" ill-defined. We also recommend a zero-GPU check (C-0056, whether the retrieval task json_kv matters at the target budgets) before spending GPU time on the three retrieval-mechanism hypotheses C-0043, C-0054 and C-0055.
**Why we think so.** C-0074 rests on two earlier measurements and reasoning, with a counter-claim from a verified paper (KVTuner) that sensitivity does not depend on the input. C-0073 rests on a single reviewer's recomputation. The C-0056 gate rests on the archived per-task table.
**What would prove it wrong.** For C-0074, prose and the synthetic prompts giving the same ordering, or the flip appearing only in the record-lookup family. For C-0073, the byte recount E-0010 showing the grid within its cap.
**Disagreements.** None; this thread ran alone.
**Next.** Design the minimal test for C-0074 (the queued prose run E-0019 plus a 3 GPU-hour length control) and run the 0-GPU grid memory recount. A new metric or method needs one more result first. Roughly 3 to 5 GPU-hours.
```

## Vote

I vote for P (propose hypotheses and designs) next. C-0074 is the one new problem that can lead to a derived metric, and its main test is already queued as E-0019. The grid memory check needs no GPU and no thread, and the retrieval hypotheses stay gated behind C-0056. I split C-0074 into its own thread so it does not wait for E-0013. I leave priority at normal because its result would change only my own thread's next step.

```vote
next: P
focus: [C-0073, C-0056]
reason: "Two new problems were found: the same two allocations may rank in opposite order by 16-bit fidelity on prose versus long in-context prompts (C-0074, which gets its own thread), and the grid baseline may exceed its memory cap (C-0073, a zero-GPU recount). Retrieval-mechanism hypotheses stay gated behind the zero-GPU json_kv contribution check C-0056."
est_cost_gpu_h: 5
unresolved_fatal: []
kill: []
park: [C-0043, C-0054, C-0055]
kill_direction: false
exploration_exception: false
calibration_passed: null
split: [C-0074]
priority: normal
escalate: false
escalate_reason: ""
```
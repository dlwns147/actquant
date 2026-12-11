I would revise the proposal before designing a GPU experiment. The source code I inspected prices value-cache settings by layer and measures complete candidates through the model, so the draft has yet to identify an active screen that drops cross-head terms. The proposed proof of concept also has a mathematical counterexample: fully diffuse attention can produce the same coherence ratio as a shared sharp read. The remaining question is whether a real independent-head screen discards an equal-memory allocation that gives better complete answers. [OBS:draft.md] [OBS:search_mckp.py] [OBS:baseline_search.py] [OBS:second_search_new.py] [INFER]

## C-0136 — Shared value errors and allocation ranking

**Closest prior work.** *Who Should Share a Scale? Correction-Aware Token Regrouping for Multimodal KV Cache Quantization* already scores quantization layouts by output error after combining the projected contributions of query heads that share a key-value cache. Its variable is key-block membership, with cached values held fixed. *Tailoring the Quantization Space for 1-Bit KV Cache Compression* gives the independent-head projected value-error criterion in Appendix C. Together they define a direct comparison: can a screen that retains shared-value alignment preserve a better complete-answer allocation than an independent-head screen at the same memory and evaluation cost? The located papers leave that comparison open. [FACT:arXiv:2612.04275] [FACT:arXiv:2610.03027] [INFER] [Token regrouping paper](https://arxiv.org/pdf/2612.04275) · [Value quantization analysis](https://arxiv.org/html/2610.03027v1#A3)

1. **Find the decision that can change.** The knapsack code changes value options by layer, and its marginal measurement sends the resulting architecture through the evaluator. The stage-two code screens candidates with a surrogate trained on measured architectures. Whole-model evaluation preserves the combined head response on the inputs it scores. The remaining uncertainty is whether an upstream filter in the actual run used independent-head value sensitivity to exclude an otherwise admissible option. Check the run manifest and trace value-option admission through the filter. Record the scoring expression and one affected option, or close the current-pipeline explanation. The code read establishes the granularity of the checked paths. Historical invocation details and any earlier filter remain unverified. This is a supporting task and requires no inspection of knapsack allocations. [OBS:search_mckp.py] [OBS:second_search_new.py] [OBS:CHARTER.md] [INFER] [Knapsack evaluator](/login2-data/leesangjun/SJ/actquant/search/search_mckp.py:293) · [Stage-two surrogate](/login2-data/leesangjun/SJ/actquant/search/second_search_new.py:881)

2. **Test a screen disagreement on complete answers.** If sibling heads have identical uniform attention, their pairwise attention overlap and their self-overlap are both \(1/n\) for \(n\) visible tokens. With identical output projections and a nonzero shared error, the coherence ratio is the number of sibling heads for *any* common attention row. Sharpness alone therefore supplies no kill threshold. Replace the diffuse-prose versus sharp-copy replay with a conditional test of **matched-memory screen disagreement**. Freeze two independently generated, byte-matched pairs before seeing answer scores, using only non-verdict calibration to identify pairs on which the independent-head and joint projected-error screens choose opposite members. Use the same calibration inputs, candidate pool and evaluation count for both screens. Verify that the affected cached values are read on the common answer prefix. On fresh lookup prompts, compare paired complete-answer exact match and the signed gold-versus-rival logit margin before the first divergent token. Use an equal-per-head-norm alignment control on that prefix to test attribution. The rival predicts that the independent-head choice performs as well or better and that changing alignment at fixed per-head norms adds no directional margin effect. Size the test from paired item discordance and the smallest complete-answer gain that would justify changing the screen. If no eligible pair switches choice, the screen has no demonstrated decision value in that pool. [OBS:draft.md] [OBS:knowledge/claims.jsonl] [INFER]

3. **Drop the overlap-weighted metric as drafted.** G-0069 (propagated attention-output error and related variants) already records correct ordering at both target caps alongside worse overall agreement than the existing search score. Repeating those two directions therefore fails to distinguish the proposal from the nearest failed attempt. The attended-token candidate is useful as a rival within the paired test: evaluate its signed readout on the same prefixes, including successful copies. A regression restricted to failed copies can locate divergence among failures, while leaving complete-answer success and allocation choice unresolved. The matched-memory test above gives an external allocator a concrete decision about whether to replace an independent-head screen, without reviving the old metric. [OBS:knowledge/graveyard.jsonl] [OBS:draft.md] [INFER]

The conditional screen comparison rates **3**, level with the two live portfolio ideas. Its value comes from a decision that a mixed-precision allocator could change. The code trace is a supporting task, and the remaining draft candidates fall below the portfolio as standalone experiments. [INFER]

## C-0094 — What limits fixed-cost joint compression search

No new search candidate. A verified upstream rejection would bear on candidate reach. A stable preference reversal between two candidates that already reached full evaluation would bear on the calibration objective. The proposed coherence ratio alone distinguishes neither branch. [OBS:knowledge/claims.jsonl] [INFER]

## C-0137 — Verify simulated and packed operand parity

No new research candidate. The existing trace remains a prerequisite for attributing a scored key-layout reversal to arithmetic: compare encoded and reconstructed operands on the same prefix, then locate any first divergent greedy token. [OBS:knowledge/claims.jsonl]

```verdict
pass: false
rank:
  - matched-memory-screen-disagreement
  - layer-granular-pricing-already-coherent
  - coherent-value-error-at-sharp-reads
  - attended-token-value-fidelity
  - overlap-weighted-value-error-metric
value:
  matched-memory-screen-disagreement: 3
  layer-granular-pricing-already-coherent: 1
  coherent-value-error-at-sharp-reads: 2
  attended-token-value-fidelity: 2
  overlap-weighted-value-error-metric: 1
retry_ok: []
issues:
  - id: I1
    issue: "The inspected evaluator paths already combine sibling-head responses, and the draft has identified no independent-head rejection in the current search. Inspecting the knapsack allocations would also exceed comparator-only use."
    counter_proposal: "Treat the second-ranked entry as a zero-GPU supporting task. Trace value-option admission in the actual non-knapsack run manifest and code, and record the screening expression and an affected rejected option. Close the current-pipeline explanation if the trace establishes that no such screen is active. If the manifest is unavailable, record the premise as unverified."
    severity: major
    changes: "The trace determines whether the conditional allocation comparison addresses a real screening decision and warrants design."
    replaces: "The standalone layer-pricing hypothesis and the proposed knapsack allocation tabulation."
  - id: I2
    issue: "The result could not be interpreted as an allocation-ranking test. Identical diffuse attention can yield maximal coherence, and a ratio-only replay cannot decide whether an independent-head screen discards the better configuration."
    counter_proposal: "Design matched-memory-screen-disagreement only if an applicable screen is established. Lock two independent byte-matched pairs on opposing calls from the two screens using non-verdict calibration, then compare paired complete-answer exact match and signed common-prefix logit margins on fresh lookup items. Use an equal-per-head-norm alignment intervention for attribution and the attended-token readout as the rival on the same items. Size the comparison from paired discordance and the smallest gain that would justify switching screens."
    severity: fatal
    changes: "A material paired advantage plus the predicted alignment effect warrants retaining joint screening. A precise null under verified exposure retires the proposed mechanism for the tested pairs."
    replaces: "The sharp-versus-diffuse coherence thresholds and the failed-copies-only regression. This costs more than a norm replay because a norm replay cannot observe the choice or its downstream consequence."
  - id: I3
    issue: "The proposed metric's retrospective success criterion repeats the two target directions already obtained by the retired propagated attention-output error metric."
    counter_proposal: "Drop the overlap-weighted metric from design. Use the fixed-pool screen comparison for the first decision, and require a prospective equal-cost selection test before claiming a deployable metric."
    severity: major
    changes: "A repeat of the two historical comparator directions cannot advance the metric."
    replaces: "The historical knapsack-versus-s0le promotion criterion and its proposed GPU run."
endorse: []
```

```searches-jsonl
{"query":"KV cache grouped query attention shared value distortion output aware quantization angular projected error cross head interference FLAT LLM attention weighted value projection 2604.11501 2610.03027","where":"web","purpose":"Search for the same mechanism under projected distortion and cross-head interference.","found":[{"id":"arXiv:2612.04275","title":"Who Should Share a Scale? Correction-Aware Token Regrouping for Multimodal KV Cache Quantization","relevance":"high","note":"Section 4 combines projected query-head outputs before scoring quantized key regroupings, with quantized values fixed across trials."},{"id":"arXiv:2610.03027","title":"Tailoring the Quantization Space for 1-Bit KV Cache Compression","relevance":"high","note":"Appendix C derives a per-head projected value-error criterion and evaluates a value-side transform ablation."},{"id":"arXiv:2604.11501","title":"Attention-Weighted Value Projection for KV-Cache Compression","relevance":"high","note":"The grouped-query rank-reduction objective sums individual query-head Gram matrices and explicitly distinguishes that operation from forming the Gram matrix of mean attention."}],"conclusion":"Joint projected distortion already informs quantized layout selection in neighboring work. The papers located leave open whether a head-independent screen discards a better intact equal-memory allocation on complete answers."}
{"query":"grouped query attention KV quantization output projection grouped value compression joint least squares layerwise sensitivity KVTuner","where":"web","purpose":"Check the strongest simple layer-wise allocator precedent under sensitivity and joint reconstruction terminology.","found":[{"id":"arXiv:2502.04420","title":"KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference","relevance":"high","note":"Searches layer-wise key-value precision pairs with intra-layer precision-pair pruning and inter-layer clustering."}],"conclusion":"Layer-wise selection is established. A head-independent failure needs a specific screening rule that can change which feasible allocation survives."}
```
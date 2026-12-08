```first_pass
first_pass:
  - question: "Under a hard memory cap, when is it worth spending bits on the Q/K weights that decide which key channels ThinK retains? Weight rounding can change the order of two channel scores. If they straddle the pruning cutoff, that one change removes a different channel from every affected cached key. This predicts a downstream benefit from weight precision that should disappear when both allocations use the same mask."
    source: "arXiv:2407.21018, abstract, makes channel retention depend on the query. arXiv:2610.09827, abstract, shows that even a transform preserving dense QK dot products can make channels harder to prune. arXiv:2607.08734, abstract, reports greater sensitivity of Q/K projection weights than V/O weights. The three results leave open how much of the Q/K precision benefit travels through the discrete pruning decision."
    rival: "Dual-QK and ReadKV give the strongest competing explanations. Channel separability determines pruning quality, and the query that eventually reads a key can require different channels from the query available when the key is stored. Under those accounts, increasing Q/K weight precision can improve dense attention or sharpen the current query while leaving a poor choice for future reads. At the same retained bytes, the higher-precision mask need not improve answer accuracy when transplanted into the lower-precision reader."
    test: "Start with one independently constructed, equal-byte pair of Qwen3-8B 16K allocations. One funds higher Q/K weight precision from cache precision, the other reverses that exchange. Keep pruning cardinalities and channel coordinates identical. On complete 16K calibration documents, place two distinguishable facts, then randomly disclose after prefill which fact to answer about. The generator supplies the exact answer. Record both prefill masks. Cross each mask with each reader, retaining that reader's own weights, K/V values, group sizes and decoding. The unit is a document–query pair. Score exact generated answer identity in all four cells and retain the decision logits. If the higher-precision mask improves both readers and the native allocation ordering reverses when the masks are exchanged, the mask mediates an allocation-relevant gain. If the same reader wins with either mask, prioritize numerical precision in the reader. If neither mask transfers across the delayed queries, reject mask preservation as a selection principle. For a positive probe, search fresh joint W/K/V/group-size/ThinK configurations by proposing equal-byte exchanges toward Q/K precision where the mask transplant rescued answers. Select on intact calibration generations, then lock picks before fresh HELMET and LongBench items. Compare against a search with the same proposal count and unconditional exchanges, plus unchanged grid, knapsack and s0le at equal resident bytes. Require simultaneous positive lower bounds against grid and knapsack at 5.155 and 5.762 GiB and no significant loss at the other budgets. Report per-task tokens and logits. The four-cell probe is the first experiment, subject to the 64 GPU-hour cap."
```

```searches
searches:
  - query: "LLM joint mixed precision weight KV cache pruning architecture search asymmetric K V projection outlier ThinK KVTuner interaction weight cache"
    where: "Web search, arXiv primary records"
    hits: ["arXiv:2407.21018 ThinK", "arXiv:2502.04420 KVTuner"]
    open: "Layerwise KV sensitivity and query-driven pruning are established. Neither result isolates the effect of weight precision on which channels survive."
  - query: "2026 arXiv quantization long context retrieval attention routing QK quantization correlated error key cache October November 2026 LLM quantization allocation"
    where: "Web search, arXiv primary records"
    hits: ["arXiv:2610.09827 Dual-QK", "arXiv:2610.11245 Read What Matters"]
    open: "Dual-QK establishes a conflict between quantization and pruning geometry. ReadKV establishes a benefit at matched read bandwidth. Neither tests a mask transplant at matched resident bytes."
  - query: "LLM quantization decision metric benchmark free downstream quantization evaluation reasoning 2026 intervention in context learning functional evaluation quantized weights KV cache"
    where: "Web search, followed by direct arXiv lookup"
    hits: ["arXiv:2607.08734 The Illusion of Equivalency", "arXiv:2606.09864 Alignment Collapse Under KV Cache Quantization"]
    open: "Correctness agreement requires labels. The causal mitigation evidence for low-dimensional decision features concerns refusal behavior. Neither establishes a general benchmark-free allocation metric."
  - query: "KV cache pruning quantized query changes selected indices quantization before eviction selection policy quantization noise importance ranking KV pruning clean queries joint compression indices"
    where: "Web search, arXiv and conference proceedings"
    hits: ["arXiv:2608.05326 QEvict", "AAAI 2026 Judge Q: Trainable Queries for Optimized Information Retention in KV Cache Eviction"]
    open: "Future-query drift is a credible rival. These hits address which token windows to retain or recover. The proposed intervention holds each reader fixed and exchanges channel indices."
  - query: "ThinK key channel pruning quantized weight mask ranking quantization induced selection errors joint quantization pruning KV cache selection order KVPruner ZipCache MiKV"
    where: "Web search, arXiv and OpenReview"
    hits: ["arXiv:2407.21018 ThinK"]
    open: "No direct test of the reciprocal mask intervention surfaced in this search."
  - query: "mixed precision weight KV cache pruning ThinK joint allocation search ACTQUANT AMAQ compression NSGA weight cache pruning LLM joint search 2026"
    where: "Web search, arXiv and ACL Anthology"
    hits: ["arXiv:2606.07819 Joint Structural Pruning and Mixed-Precision Quantization for LLM Compression", "ACL:2025.emnlp-main.1799 AMQ"]
    open: "The closest search results optimize structural pruning or weight-only precision. Neither hit establishes how a weight-induced change in a cache mask affects a generated answer."

refs:
  - {id: "arXiv:2407.21018", title: "ThinK: Thinner Key Cache by Query-Driven Pruning", url: "https://arxiv.org/abs/2407.21018", checked: "2026-12-07"}
  - {id: "arXiv:2610.09827", title: "Dual-QK: Sharp Queries and Flat Keys for Prunable 2-bit KV Caches", url: "https://arxiv.org/abs/2610.09827", checked: "2026-12-07"}
  - {id: "arXiv:2610.11245", title: "Read What Matters: Query-Adaptive Quantization for KV Caches", url: "https://arxiv.org/abs/2610.11245", checked: "2026-12-07"}
  - {id: "arXiv:2607.08734", title: "The Illusion of Equivalency: Statistical Characterization of Quantization Effects in LLMs", url: "https://arxiv.org/abs/2607.08734", checked: "2026-12-07"}
  - {id: "arXiv:2606.09864", title: "Alignment Collapse Under KV Cache Quantization: Diagnosis and Mitigation", url: "https://arxiv.org/abs/2606.09864v3", checked: "2026-12-07"}

papers:
  - id: "arXiv:2407.21018"
    title: "ThinK: Thinner Key Cache by Query-Driven Pruning"
    date: "2024-07"
    result: "Reports over 20% lower KV-cache memory than the evaluated eviction and quantization baselines while maintaining or improving accuracy."
    assumption: "Observed query and key magnitudes identify channels that later reads can afford to lose."
    endpoint: "KV-cache memory and long-sequence accuracy on LLaMA and Mistral models."
    open: "Does limited projection-weight precision change which channels the method discards, and does the change alter answer identity?"
    contradicts: ""
  - id: "arXiv:2610.09827"
    title: "Dual-QK: Sharp Queries and Flat Keys for Prunable 2-bit KV Caches"
    date: "2026-10"
    result: "At 40% query-channel sparsity, Dual-QK beats OSCAR on most evaluated tasks. At 128K it reports 6.8× cache compression and an estimated 8.3× reduction in cache reads versus unpruned BF16."
    assumption: "Calibrated paired transforms can flatten key scales while concentrating enough query energy for dynamic pruning."
    endpoint: "Generative benchmark accuracy and long-context retrieval across four models, with separate storage and read-volume measurements."
    open: "Dynamic read-time pruning can revisit the channel choice. A persistent ThinK mask commits storage before later queries arrive."
    contradicts: ""
  - id: "arXiv:2610.11245"
    title: "Read What Matters: Query-Adaptive Quantization for KV Caches"
    date: "2026-10"
    result: "Across six base models, fetching four bits on average from an eight-bit cache raises C4 perplexity by at most 0.66%. It beats storing and reading four bits at the same payload-read budget."
    assumption: "The deployed cache can retain refinement bits that a given query need not fetch."
    endpoint: "C4 perplexity at specified retained and fetched bits, plus long-context QA and retrieval on two instruction-tuned models."
    open: "The four-bit comparison has unequal resident capacity. It cannot decide whether a storage-constrained model should spend bytes on selector weights or cached values."
    contradicts: ""
  - id: "arXiv:2607.08734"
    title: "The Illusion of Equivalency: Statistical Characterization of Quantization Effects in LLMs"
    date: "2026-07"
    result: "Across 8- to 2-bit settings, correct-item identity changes even when aggregate accuracy and perplexity are preserved. Q/K projections show greater sensitivity than V/O projections."
    assumption: "Agreement on individual correct predictions captures behavioral changes that aggregate scores conceal."
    endpoint: "Overlap of correct predictions on labeled items and statistical changes in attention projections."
    open: "Projection sensitivity alone cannot tell whether a Q/K precision gain reaches the answer through attention arithmetic or pruning decisions."
    contradicts: ""
  - id: "arXiv:2606.09864"
    title: "Alignment Collapse Under KV Cache Quantization: Diagnosis and Mitigation"
    date: "2026-06"
    result: "The November revision reports 15.2% lost refusals on Mistral-7B at 1.03× perplexity. A 20-prompt diagnostic predicted the mitigation direction on nine primary models and one held-out model."
    assumption: "Calibration prompts expose the activation channels carrying the refusal decision."
    endpoint: "Refusal behavior across 1,894 prompts and eleven instruction-tuned models, with recovery measured after mitigation."
    open: "Whether a similarly identifiable decision subspace transfers across retrieval, classification, generation and reranking remains unresolved."
    contradicts: ""
```
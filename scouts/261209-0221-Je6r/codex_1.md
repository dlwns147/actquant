```first_pass
first_pass:
  - question: "Can a KV precision pair that loses on attention-output error win on exact answer identity at the same retained bytes? If so, when is it safe for an allocator to discard that pair before searching?"
    source: "KVTuner (arXiv:2502.04420, §5.3 and Table 4) removes layerwise K/V pairs dominated on precision and attention-output error. Quantize What Counts (ACL 2026, Table 3) gives a strong reason to favor keys: on Llama-3.1-8B, K4V2 beats K2V4 by 20.5 points on one-shot GSM8K. Yet its Table 10 reports CoQA F1 of 78.10 for K2V4 and 77.93 for K4V2 with key-only rotation. That small reversal motivates a test. Its magnitude alone cannot establish a value-precision advantage."
    rival: "The strongest static account is KVTuner’s layer- and quantizer-specific frontier. It already allows different layers to prefer different pairs. Its operational prediction is that restoring a locally dominated pair buys too little held-out accuracy to justify the search evaluations it consumes. The rival mechanism predicts a specific exception: when two records compete for attention, key precision protects the choice of record. When attention reliably selects the correct record but two payloads imply different next tokens, value precision can protect answer identity even while increasing mean attention-output error."
    test: "Start with Qwen3-8B at 16K and one independent, cap-feasible W/pruning configuration. On calibration data, identify one layer group where KVTuner discards the value-favored member of an equal-retained-byte K/V exchange, counting scales and padding. Freeze the group and both intact configurations. Generate paired record-lookup documents crossing address competition (similar versus distinct distractor keys) with payload competition (values sharing a prefix versus values distinct from the first token), holding lengths, positions and answer frequencies fixed. Score exact generated answers per document. On the same answer prefixes, replay a shared reference attention distribution in the exchanged group while keeping each arm’s own values. The predicted signature is a key-favored gain under address competition that disappears on replay, and a value-favored gain on payload discrimination that survives replay. Require a paired reversal on fresh, unpatched items before changing search. If it holds, retain pairs that are nondominated on the frozen per-task decision scores and compare against KVTuner pruning with the same outer search, full-document evaluation count and GPU-hour ceiling, charging frontier construction to each arm. Lock one pick per cap before fresh verdicts. Compare per-task results and eight-family macro against unchanged knapsack and grid at 5.155 and 5.762 GiB. A replay-only effect, a null reversal, or no matched-cost selection gain leaves the existing pruning rule in place."
```

```searches
searches:
  - query: "LLM mixed precision quantization task specific conflicting allocations tasks Pareto layer bit allocation search 2026 weight KV cache mixed precision Bayesian optimization"
    where: "Web search across arXiv and ACL Anthology"
    hits: ["ACL 2026.eacl-industry.9 KV Pareto: Systems-Level Optimization of KV Cache and Model Compression for Long Context Inference"]
    open: "The study validates selected memory–accuracy frontiers across benchmarks. It leaves open whether a locally discarded precision pair could improve a particular decoded answer."
  - query: "mixed precision LLM quantization evolution layer interactions surrogate search multiobjective NSGA quantization NIPQ NSGAQuant 2026 layer swap"
    where: "Web search and arXiv full text"
    hits: ["arXiv:2608.30564 Q-Strata: Hierarchical Bit Allocation for Mixed-Precision Quantization of Mixture-of-Experts LLMs"]
    open: "Section 4.3 directly challenges the concern that local pruning loses useful candidates. Its pruning-free comparator scores individual cells for a one-shot ILP. The experiment measures JSD and perplexity."
  - query: "2026 September October November mixed precision LLM quantization task-aware allocation evolutionary mixed precision KV weight budget search arxiv"
    where: "Web search and arXiv, including December revisions"
    hits: ["arXiv:2607.23047 MixQuant: Adaptive Mixed-Precision Quantization for Large Language Models"]
    open: "The December revision includes a budget-fill-only control. Cap proximity alone is already an inadequate explanation on its weight-only test."
  - query: "KVtuner layer groups task dependent retrieval heads key quantization search space pruning Pareto attention score precision pairs KVtuner full text"
    where: "arXiv and ICML proceedings"
    hits: ["arXiv:2502.04420 KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference"]
    open: "The paper establishes the relevant pruning comparator. It leaves open the downstream value of a pair discarded by its own local error criterion."
  - query: "quantization weight query key cache error cancellation attention routing joint precision configuration Q K matched quantization long context task retrieval arxiv 2026"
    where: "Web search and arXiv"
    hits: ["arXiv:2610.11245 Read What Matters: Query-Adaptive Quantization for KV Caches"]
    open: "ReadKV accounts for query-dependent demand by varying fetched bits. Its equal-read comparison permits more retained bits, a distinct resource from the charter’s storage cap."
  - query: "KV quantization keys values retrieval position already known value precision payload copying task-dependent key versus value quantization ablation retrieval exact match cache LLM"
    where: "Web search, followed by ACL Anthology"
    hits: ["ACL 2026.findings-acl.1314 Quantize What Counts: More for Keys, Less for Values"]
    open: "The reported accuracy advantage for keys is large on reasoning. The paper also reports near-ties and small reversals on QA without intervening on which record receives attention."
  - query: '"Quantize What Counts: More for Keys, Less for Values" arxiv theorem experiments KV'
    where: "ACL Anthology full text, Tables 3 and 10"
    hits: ["ACL 2026.findings-acl.1314 Quantize What Counts: More for Keys, Less for Values"]
    open: "The tables permit a same-model comparison. They do not establish whether any reversal survives paired uncertainty or follows from payload discrimination."

refs:
  - {id: "arXiv:2502.04420", title: "KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference", url: "https://arxiv.org/abs/2502.04420", checked: "2026-12-09"}
  - {id: "ACL:2026.findings-acl.1314", title: "Quantize What Counts: More for Keys, Less for Values", url: "https://aclanthology.org/2026.findings-acl.1314.pdf", checked: "2026-12-09"}
  - {id: "arXiv:2610.11245", title: "Read What Matters: Query-Adaptive Quantization for KV Caches", url: "https://arxiv.org/abs/2610.11245", checked: "2026-12-09"}
  - {id: "arXiv:2608.30564", title: "Q-Strata: Hierarchical Bit Allocation for Mixed-Precision Quantization of Mixture-of-Experts LLMs", url: "https://arxiv.org/html/2608.30564v1", checked: "2026-12-09"}
  - {id: "arXiv:2607.23047", title: "MixQuant: Adaptive Mixed-Precision Quantization for Large Language Models", url: "https://arxiv.org/html/2607.23047v2", checked: "2026-12-09"}
  - {id: "ACL:2026.eacl-industry.9", title: "KV Pareto: Systems-Level Optimization of KV Cache and Model Compression for Long Context Inference", url: "https://aclanthology.org/2026.eacl-industry.9.pdf", checked: "2026-12-09"}

papers:
  - id: "arXiv:2502.04420"
    title: "KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference"
    date: "2025-02"
    result: "Reports nearly lossless mathematical reasoning at 3.25 average KV bits on Llama-3.1-8B-Instruct and 4.0 on Qwen2.5-7B-Instruct."
    assumption: "Layerwise attention-output error and precision provide a useful frontier for pruning before offline search."
    endpoint: "Layerwise relative attention-output error for pruning, downstream reasoning accuracy for selected whole-model configurations."
    open: "Whether restoring an equal-byte pair discarded by local pruning improves exact answer identity at matched search cost."
    contradicts: []
  - id: "ACL:2026.findings-acl.1314"
    title: "Quantize What Counts: More for Keys, Less for Values"
    date: "2026-07"
    result: "On Llama-3.1-8B, one-shot GSM8K accuracy was 75.2% for K4V2 and 54.7% for K2V4. With key-only rotation, CoQA F1 was 77.93 and 78.10 respectively."
    assumption: "The larger key norms and quantization-error advantage derived under the paper’s assumptions motivate prioritizing keys for downstream accuracy."
    endpoint: "GSM8K answer accuracy and CoQA F1 for whole-model cache configurations. The two reported comparisons use different quantization setups."
    open: "Whether the small QA reversal is reproducible and attributable to preserving the selected record’s content."
    contradicts: []
  - id: "arXiv:2610.11245"
    title: "Read What Matters: Query-Adaptive Quantization for KV Caches"
    date: "2026-10"
    result: "Across six base models, fetching four bits on average from an eight-bit cache increased C4 perplexity by at most 0.66% over the reference."
    assumption: "Progressive codes allow retained capacity and per-query reads to be budgeted separately."
    endpoint: "C4 perplexity at specified retained and fetched payload bits, with additional long-context QA and retrieval evaluations."
    open: "Whether static allocation can preserve the decisive payload under a hard retained-byte cap that also covers weights."
    contradicts: []
  - id: "arXiv:2608.30564"
    title: "Q-Strata: Hierarchical Bit Allocation for Mixed-Precision Quantization of Mixture-of-Experts LLMs"
    date: "2026-08"
    result: "On DeepSeek-V2-Lite, a pruning-free cellwise ILP required about 15,400 model evaluations. Its JSD stayed within about 4% of the frontier-pruned one-shot ILP. At 1.75 bits, iterative descent reached 364 on the reported JSD scale versus 410–419 for the one-shot solvers."
    assumption: "Block reconstruction frontiers preserve useful weight allocations well enough for whole-model descent."
    endpoint: "Calibration JSD and WikiText2 perplexity per model and weight budget."
    open: "Whether comparable pruning preserves individual task decisions when K and V precision can also trade bytes."
    contradicts: []
  - id: "arXiv:2607.23047"
    title: "MixQuant: Adaptive Mixed-Precision Quantization for Large Language Models"
    date: "2026-07"
    result: "In the December revision’s Table 5, at 1.25 GB on Llama-3.2-3B with AWQ, the budget-fill-only allocator scored 49.0 average accuracy, MixQuant 55.2, and its scored ILP comparator 55.6."
    assumption: "Calibration across quantized upstream contexts yields transferable information about which weight upgrades are valuable."
    endpoint: "Average downstream accuracy and WikiText perplexity per weight budget and quantization technique."
    open: "Budget filling alone loses here. The comparison leaves open which precision exchanges matter for individual long-context decisions."
    contradicts: []
  - id: "ACL:2026.eacl-industry.9"
    title: "KV Pareto: Systems-Level Optimization of KV Cache and Model Compression for Long Context Inference"
    date: "2026-03"
    result: "Reports 68–78% total memory reduction with 1–3% long-context accuracy degradation for selected configurations."
    assumption: "A frontier selected on LongBench provides useful deployment candidates for other tasks and context lengths."
    endpoint: "Total memory and task performance per model and system configuration, with transfer checks on retrieval, GSM8K and MMLU."
    open: "Whether local layerwise pruning removes candidates that would survive a frontier built from per-task decisions."
    contradicts: []
```
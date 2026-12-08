```first_pass
first_pass:
  - question: "When a compressed model says a document is unanswerable, has it lost the evidence needed to distinguish the answers, or has compression changed when it will report an answer it can still distinguish? The distinction determines what a mixed-precision search should preserve on document QA."
    source: "arXiv:2608.29934, matched-length deletion experiment. Replacing answer-bearing tokens drove abstention up even at fixed retention. The experiment establishes that evidence content matters, but it removes the evidence and measures the reporting decision in the same intervention. arXiv:2608.01631, fixed-trace replay, independently shows that answer recovery and evidential support can separate."
    rival: "The evidence-loss account predicts that restoring the option to answer cannot recover sensitivity to a fact that compression made inaccessible. The competing account predicts a specific reversal: a configuration that abstains more often can still track changes in the source fact more reliably than one that answers more often. The published abstention study tested a learned adapter under eviction. This prediction concerns intact W/KV/ThinK configurations without adapter training."
    test: "Generate 16K research abstracts in triples. In two versions, exchange which of two named treatments achieved an outcome. In the third, omit the assignment. Keep both treatment names, their frequencies, the question, and the evidence position fixed. Counterbalance name order. On Qwen3-8B, use the same cached prompt for two decodes: the ordinary answer and a diagnostic decode restricted to the two names. Supply neither a gold prefix nor an extra hint. The unit is a document triple × configuration. Count fact recovery only when the restricted answer switches correctly in both directions. Count false abstentions on those same recoverable pairs and correct abstentions on the omitted version. Use FP16 to verify the manipulation. If ordinary refusals conceal correct switches and configuration ordering reverses between decodes, test a proxy that credits a triple only when free generation follows both swaps and abstains on omission. If the restricted decode also loses the switches, test paired fact recovery alone. If neither account orders configurations reproducibly, advance neither proxy. For the prospective test, freeze the proxy and equal search-compute allowance, rank fresh knapsack-independent configurations within 5.155 and 5.762 GiB, then unlock fresh Qasper items. Report within-budget Kendall rank agreement with Qasper F1, GPU-seconds per configuration, and paired F1 differences for the locked pick against unchanged grid and knapsack. Keep the causal probe and prospective trial within the charter's separate 64 GPU-hour experiment caps."
```

```searches
searches:
  - {query: "KV cache compression evidence absent abstention forced choice evidence recoverable answerable causal answer refusal quantization after:2026-08-01", where: "arXiv and ACL Anthology via web search", hits: ["arXiv:2608.29934 Compression-Aware Abstention: Teaching LLMs to Refuse When KV-Compression Masks Remove Answer Evidence", "arXiv:2608.01631 Does Accuracy Equal Evidence? Reasoning Faithfulness under KV Cache Compression"], open: "Neither study tests whether a joint W/KV/pruning configuration that freely refuses can still follow counterfactual changes to the answer on the identical cached prompt."}
  - {query: "KV eviction answer token removed information survives subsequent tokens contextualized KV cache information diffusion causal eviction before prefill after evidence", where: "Web search across paper indexes", hits: ["What Survives Eviction? Information Recall Locality in Transformer KV Caches", "arXiv:2608.01247 RestoreKV: Recovering Full-Cache Behavior Under Aggressive Query-Agnostic KV Cache Eviction"], open: "Later contextualized states can retain information from an evicted span. This makes physical span survival an inadequate control for functional answer recovery and motivates the paired fact swap."}
refs:
  - {id: "arXiv:2608.29934", title: "Compression-Aware Abstention: Teaching LLMs to Refuse When KV-Compression Masks Remove Answer Evidence", url: "https://aclanthology.org/2026.groundlm-1.42/", checked: "2026-12-08"}
  - {id: "arXiv:2608.01631", title: "Does Accuracy Equal Evidence? Reasoning Faithfulness under KV Cache Compression", url: "https://aclanthology.org/2026.findings-emnlp.350/", checked: "2026-12-08"}
papers:
  - id: "arXiv:2608.29934"
    title: "Compression-Aware Abstention: Teaching LLMs to Refuse When KV-Compression Masks Remove Answer Evidence"
    date: "2026-10"
    result: "A 10.1M-parameter adapter trained on about 2,600 MuSiQue examples reduced hallucinations by 97% under prompt-style truncation. Under actual compressed-cache decoding, the authors report a 6–22× relative lift over the base model on evidence-retaining examples."
    assumption: "Training labels use survival of annotated answer-bearing spans to specify when the model should answer."
    endpoint: "Generated answer correctness and abstention per two-hop QA item under a specified compression mask."
    open: "On an item that elicits refusal, would changing the underlying fact still change which answer the compressed model selects?"
    contradicts: ""
  - id: "arXiv:2608.01631"
    title: "Does Accuracy Equal Evidence? Reasoning Faithfulness under KV Cache Compression"
    date: "2026-10"
    result: "Across 3 models and 11 compression methods, eviction could preserve final answers while degrading supporting reasoning. The single coverage-preserving quantization control showed less separation."
    assumption: "Replaying a fixed reasoning trace isolates the usability of cached evidence after that trace has been produced."
    endpoint: "Final-answer accuracy, answer-chain consistency, and response to misleading intermediate claims per replayed question and reasoning trace."
    open: "The replay establishes that a correct answer can survive damage to supporting reasoning. It leaves open the converse case relevant to abstention: recoverable evidence behind a refusal."
    contradicts: ""
```
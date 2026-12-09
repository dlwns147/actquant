```first_pass
first_pass:
  - question: "Can a hybrid model’s recurrent state supply the identity of an answer when low-bit KV loses it, often enough to reverse which memory deserves the next byte?"
    source: "arXiv:2611.38968 reports that retrieval is KV-limited and that the two memories can be allocated almost independently. arXiv:2609.32942 finds that changing a fact in recurrent memory multiplies the odds of the inserted answer by 1.3–2.7 in four of seven hybrids. The unresolved step is whether that recurrent read can change the generated answer when KV precision falls. An odds shift with intact KV does not establish a replacement for the lost information."
    rival: "The joint-quantization paper supplies the strongest allocation rival. Its account predicts that spending bytes on KV wins exact retrieval even when recurrent precision affects answer odds. A second explanation is that recurrence helps construct a query that finds a surviving copy in KV. That route can rescue an answer, but it cannot recover a randomly assigned value absent from every attention layer’s prefix cache."
    test: "On Qwen3.5-2B, build paired 16K two-hop records with the same bridge key, positions and question. Counterbalance two single-token answers A and B. Prefill a third version with an unrelated answer C. Give the decoder the complete prefix KV and convolution cache from C in both arms, then switch only the recurrent matrices between A and B. Record the generated token and paired change in log odds of A versus B. A bidirectional answer switch demonstrates that recurrent state supplies answer identity even when the prefix KV is identical and contains neither assignment. A same-answer donor provides a sham swap. Then test ordinary, unswapped prefixes with two equal-byte allocations, one buying recurrent precision and the other buying KV precision. Hold calibrated weights fixed, use the published error-feedback state comparator, and count packed weights, KV, state, scales and feedback at batch 1 and 16K. On development items, select between the allocations by the fraction of paired queries on which the extra state precision preserves the donor-specific generated answer. Lock that selection before scoring fresh Qwen3.5-4B items by exact match against the best equal-byte published joint-cache configuration. A donor switch plus a prospective state-favoring win supports conditioning allocation on this read. A switch confined to log odds, or a switch without an equal-byte accuracy win, leaves the KV-first retrieval policy in place."
```

```searches
searches:
  - query: "hybrid language model recurrent memory substitutes for evicted KV tokens conditional marginal value redundancy GateSight recurrence eviction late read hybrid cache December 2026"
    where: "Web search, followed by primary arXiv abstracts and GateSight Appendix G, Table 13"
    hits: ["arXiv:2610.14754v2 GateSight", "arXiv:2611.38968 Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs", "arXiv:2609.04434 What Attention Recalls and Recurrence Controls in Hybrid Language Models"]
    open: "Recurrent features can score KV entries, and isolated KV can retain exact values. Neither result establishes that an intact model can use its recurrent memory to replace a value lost to KV quantization."
  - query: "hybrid recurrent state conditioned KV eviction redundant facts recoverable from native recurrent state hybrid language models conditional attention marginal eviction quantization cross-memory redundancy GateSight Joint KV Cache state 2026 December 9 before:2026-12-10"
    where: "Web search and arXiv full text, including IndexMem++ Table 6 and the Key Handoff primary report"
    hits: ["arXiv:2611.07605 The Gating Mechanism of KV Cache Eviction", "arXiv:2609.32942 The Key Handoff: Retrieval in Hybrid Language Models", "arXiv:2611.38968 Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs"]
    open: "IndexMem++ recovers information from retained KV and centroid slots. A late recurrent read can steer an answer in some hybrids. Neither establishes an equal-byte allocation reversal on generated answers."
  - query: "joint weight KV quantization compensate weight induced key query error cache calibration quantized weights coupled attention asymmetric calibration joint W KV 2026 hybrid"
    where: "Web search and ACL Anthology"
    hits: ["2026.eacl-industry.9 KV Pareto: Systems-Level Optimization of KV Cache and Model Compression for Long Context Inference"]
    open: "Joint W/KV optimization already has a measured memory–accuracy frontier. That result alone gives no distinct mechanism for a hybrid W/KV proposal."
  - query: "recurrent state quantization Gated DeltaNet overwrite stale old value repeated updates rounding fixed point hysteresis revised facts lost updates low bit overwrite old association experiment"
    where: "Web search and arXiv"
    hits: ["arXiv:2610.15709 Preserving Updates in Low-Bit Recurrent State Quantization", "arXiv:2605.22791v2 Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention"]
    open: "Loss of small updates already has direct rounding interventions. A stale-answer endpoint alone would not distinguish lost updates from retrieval of an older KV entry."

refs:
  - {id: "arXiv:2611.38968", title: "Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs", url: "https://arxiv.org/abs/2611.38968", checked: "2026-12-09"}
  - {id: "arXiv:2609.32942", title: "The Key Handoff: Retrieval in Hybrid Language Models", url: "https://arxiv.org/abs/2609.32942", checked: "2026-12-09"}
  - {id: "arXiv:2609.04434", title: "What Attention Recalls and Recurrence Controls in Hybrid Language Models", url: "https://arxiv.org/abs/2609.04434", checked: "2026-12-09"}
  - {id: "arXiv:2610.14754v2", title: "GateSight: Recurrent Memory Anticipates Attention Memory for Query-Agnostic KV Eviction in Hybrid LLMs", url: "https://arxiv.org/html/2610.14754v2", checked: "2026-12-09"}
  - {id: "arXiv:2611.07605", title: "The Gating Mechanism of KV Cache Eviction", url: "https://arxiv.org/html/2611.07605v1", checked: "2026-12-09"}
  - {id: "2026.eacl-industry.9", title: "KV Pareto: Systems-Level Optimization of KV Cache and Model Compression for Long Context Inference", url: "https://aclanthology.org/2026.eacl-industry.9/", checked: "2026-12-09"}
  - {id: "arXiv:2610.15709", title: "Preserving Updates in Low-Bit Recurrent State Quantization", url: "https://arxiv.org/abs/2610.15709", checked: "2026-12-09"}
  - {id: "arXiv:2605.22791v2", title: "Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention", url: "https://arxiv.org/abs/2605.22791", checked: "2026-12-09"}

papers:
  - id: "arXiv:2611.07605"
    title: "The Gating Mechanism of KV Cache Eviction"
    date: "2026-11"
    result: "At 8K and 75% KV compression, IndexMem++ scored 83.89 on Qwen3-4B and 90.14 on Qwen3-8B. Full KV scored 92.41 and 93.86. The entry budgets include protected regions and centroid slots."
    assumption: "The retained entries and centroid slots share an attention softmax, allowing a query to assign mass to the summary of discarded entries."
    endpoint: "Table 6, macro score over 13 RULER tasks on each dense model, with task-level retrieval scores."
    open: "In a hybrid, native recurrent state may already carry a particular discarded fact. The dense-model comparison cannot measure that route."
    contradicts: ""
  - id: "2026.eacl-industry.9"
    title: "KV Pareto: Systems-Level Optimization of KV Cache and Model Compression for Long Context Inference"
    date: "2026-03"
    result: "The authors report 68–78% lower total memory with 1–3% accuracy degradation at model-specific operating points across Qwen, Llama and Mistral."
    assumption: "The deployment frontier is selected over measured combinations of AWQ weights, KV formats and prefill chunking."
    endpoint: "Total memory and long-context task accuracy per configuration, with additional checks up to 128K."
    open: "The frontier does not price a native recurrent state or establish which memory supplied the identity of a recovered answer."
    contradicts: ""
```
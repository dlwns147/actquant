```gaps
gaps: []
```

**I withdraw the first-pass proposal to restore K/V precision pairs that KVTuner prunes.** Its distinctive prediction was that extra value precision would preserve the suffix of a retrieved record after the model had located it. The stage 2 evidence breaks the inference from a correct prefix to a correctly located record throughout decoding.

E-0029 found 143 failures that joined the target’s first eight characters to a suffix unique to another record. That pattern gives a concrete rival explanation: the model can start copying the right record and switch records later. E-0044 tested that explanation on Qwen3-8B at 16K. Among splice events, restoring the query and key projection weights recovered 64%, restoring the full key cache recovered 49%, and targeted key restores recovered 14%. A wrong suffix is therefore compatible with a routing error even after eight correct characters. The audit reports no value-only restoration arm. Its FP16 recoveries also do not estimate the return from spending the same bytes on weights, keys, or values. [Stage 2 observations](stage2/observations.md)

The proposed attention replay would answer whether values can carry the correct payload **when routing is supplied**. Both accounts allow that result. The deployment question requires a stricter observation: under ordinary decoding and the deployed quantizer, an equal-byte pair that KVTuner actually discards must beat its retained competitor on fresh exact answers. I could verify neither such a pair nor a paired uncertainty estimate for the 0.17-point CoQA reversal cited in stage 1. Moreover, an October submission already reports that the K/V sensitivity ordering can reverse with the cache-scaling protocol. A reversal by itself would establish little about payload copying or search. These findings leave the general safety of local pruning open, but they remove the basis for this particular proposal. [KVTuner](https://arxiv.org/abs/2502.04420) · [CoQA comparison, Table 10](https://aclanthology.org/2026.findings-acl.1314.pdf) · [Per-head precision submission and reviews](https://acceptodds.com/papers/iclr2027-54049)

The search observations also fall short of a replacement gap. E-0034’s result that the least-slack proposals recovered all 39 productive cap-rounds failed its unit-count audit. E-0030 establishes that certain precision profiles are rare under uniform placement, but gives no intervention showing that their rarity explains better answers. E-0039’s compound byte-balanced exchanges had a macro improvement upper bound of zero against repair. Together these results offer no grounded prediction for when another structured move would beat the existing search at matched cost. [Stage 2 observations](stage2/observations.md)

```searches
searches:
  - query: "LLM long context key value retrieval common prefix generation suffix switches to distractor record copying attention retrieval heads prefix collision associative recall multi token values quantization keys values routing"
    where: "Web search across arXiv and ACL Anthology"
    hits: ["arXiv:2610.11245 Read What Matters: Query-Adaptive Quantization for KV Caches"]
    open: "Query-dependent access gives a reason for routing to change across decoding steps. The paper does not identify the source of a generated wrong-record suffix under a fixed retained-byte cap."
  - query: "mixed precision quantization query key projection weights versus KV cache key precision joint allocation retrieval exact match attention map restoration quantized Q K long context retrieval bits 2026"
    where: "Web search and arXiv abstract"
    hits: ["arXiv:2609.04263 Quality Recovery for Quantized KV Caches via Low-Rank Attention Adaptation"]
    open: "Changing attention projections while holding the cache format fixed can recover perplexity and still leave associative retrieval impaired. The intervention learns adapters rather than exchanging precision at equal bytes."
  - query: "LLM quantization precision allocation KV pair ranking flips weight quantization query key projection weight precision value bits interaction hard memory cap K4V2 K2V4 joint W KV retrieval"
    where: "Web search across arXiv, ACL Anthology and OpenReview-indexed submissions"
    hits: ["arXiv:2612.02036 SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference", "OpenReview:Ha1JYBbjAn When Per-Head KV Precision Helps: Interactions, Allocation, and Scale Timing"]
    open: "Both identify quantizer details that affect the value of a bit. Neither verified result identifies a KVTuner-discarded pair that improves held-out record identity under the project’s joint cap."
  - query: '"When Per-Head KV Precision Helps" OpenReview scale timing value key precision reverse arxiv'
    where: "Indexed submission abstract and public reviews. The primary OpenReview forum and PDF returned a browser challenge."
    hits: ["OpenReview:Ha1JYBbjAn When Per-Head KV Precision Helps: Interactions, Allocation, and Scale Timing"]
    open: "The reported reversal depends on the scale protocol. Timing, scale contents and granularity were not independently isolated."

refs:
  - {id: "arXiv:2609.04263", title: "Quality Recovery for Quantized KV Caches via Low-Rank Attention Adaptation", url: "https://arxiv.org/abs/2609.04263", checked: "2026-12-09"}
  - {id: "arXiv:2612.02036", title: "SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference", url: "https://arxiv.org/abs/2612.02036", checked: "2026-12-09"}
  - {id: "OpenReview:Ha1JYBbjAn", title: "When Per-Head KV Precision Helps: Interactions, Allocation, and Scale Timing", url: "https://acceptodds.com/papers/iclr2027-54049", checked: "2026-12-09"}

papers:
  - id: "arXiv:2609.04263"
    title: "Quality Recovery for Quantized KV Caches via Low-Rank Attention Adaptation"
    date: "2026-09"
    result: "On TinyLlama, adaptation reduced two-bit perplexity from 576.10 to 11.40, with a floating reference of 10.40, but restored only 11–12 of 180 associative retrieval cases."
    assumption: "A fixed packed cache permits projection adaptation to be evaluated independently of cache format."
    endpoint: "Held-out perplexity and associative retrieval cases per adapted model."
    open: "Which equal-byte precision exchange preserves generated record identity."
    contradicts: []
  - id: "arXiv:2612.02036"
    title: "SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference"
    date: "2026-12"
    result: "Subtracting a per-channel offset shared within a sealed token block improved three existing quantizers by up to 32 points on GPT-OSS-120B retrieval."
    assumption: "A completed token block exposes a shared offset that the quantizer can remove before coding."
    endpoint: "Retrieval performance by model and cache quantizer, with separate storage and throughput measurements."
    open: "Whether a precision pair discarded under one fixed deployed quantizer improves exact record retrieval at equal bytes."
    contradicts: []
  - id: "OpenReview:Ha1JYBbjAn"
    title: "When Per-Head KV Precision Helps: Interactions, Allocation, and Scale Timing"
    date: "2026-10"
    result: "The submission reports that the K/V sensitivity ordering reversed on both Qwen models across scale protocols. In a serially filled Mistral-7B cache, K2V4 improved teacher-forced loss by 0.16 nats over uniform three bits at equal modeled cost."
    assumption: "The rule for calculating quantization scales is part of the mixed-precision comparison."
    endpoint: "Paired teacher-forced loss on book-derived samples. The 0.16-nat comparator is K3V3."
    open: "Whether the ordering reverses for free-running exact answers with scale granularity, cache implementation and retained bytes fixed. The abstract and reviews were available through a mirror."
    contradicts: []
```
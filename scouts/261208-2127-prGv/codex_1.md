```first_pass
first_pass:
  - question: "Can changing only the origin of rotary position IDs reveal which joint weight, KV and ThinK allocations will lose answer accuracy at ordinary, unshifted positions?"
    source: "arXiv:2612.03029 §§6, 9 finds that cache rounding converts persistent key coordinates into position-varying attention errors. Local attention fidelity can improve while prediction worsens. arXiv:2602.02599v4 identifies a second mechanism: removing one coordinate of a rotary pair breaks its rotation. Together these suggest a benchmark-free intervention on an intact allocation. With a fixed RoPE frequency table, shifting every position by the same amount preserves exact attention. A post-RoPE cache operator C can break that symmetry when C(Rk) differs from R C(k)."
    rival: "Wang et al., arXiv:2411.13476 §2.2, already found origin sensitivity with an uncompressed BF16 cache. Most of their measured attention discrepancy came from the first token. Applied to the same documents and answer endpoint, that account predicts that accurate rotation arithmetic and restoring the first token's attention logits should remove most origin-induced answer flips. The cache mechanism predicts residual flips under both controls, with recovery when the ordinary tokens' compressed keys are made to rotate consistently. These answer-level predictions are extrapolations from the papers."
    test: "Start with Qwen3-8B at 16K. On complete, non-verdict documents with independently generated retrieval questions and known answer identities, run each intact candidate at origin zero and at a preregistered common offset drawn uniformly from the valid range. Keep tokens, relative distances, masks, frequency table and decoding fixed. Use a fresh byte-matched pair of allocations that exchange K precision or ThinK retention for weight precision. Cross two diagnostic repairs: restore the unshifted first-token attention logit at each query, and replace the other shifted keys by the unshifted compressed keys rotated through the common offset. Replay identical prefixes in FP32 rotary arithmetic, then confirm rescue by free generation. The paired unit is the document. Measure both answer-identity flips and correctness, with a full-cache control for each weight allocation. A first-token-only rescue favors Wang's account. Additional rescue from ordinary keys supports the cache mechanism. If supported, rank fresh configurations by their probability of changing answer identity across origins. Lock selections before scoring ordinary-origin HELMET and LongBench items. Compare against unchanged grid, knapsack and s0le at matched realized GiB, charging both origin passes to search cost. Require simultaneous positive macro bounds at 5.155 and 5.762 GiB and no significant loss elsewhere. Stable wrong answers count against the selector in this verdict. If the repair succeeds but the unshifted verdict fails, retain the causal finding and reject the metric. Apply the same rule to Llama-3.1-8B and longer contexts without refitting."
```

```searches
searches:
  - query: "long context KV cache quantization RoPE channel pruning relative position rotation ThinK pair channel frequency failure key dimension pruning"
    where: "Web search, followed to arXiv and the revised papers"
    hits: ["arXiv:2602.02599 RAP: KV-Cache Compression via RoPE-Aligned Pruning", "arXiv:2604.11501 Attention-Weighted Value Projection for KV-Cache Compression"]
    open: "RAP establishes a structural reason to retain rotary pairs. Salfati's September revision withdraws the original equal-storage interpretation. Neither establishes whether a broken symmetry identifies a bad whole-model allocation."
  - query: "LLM quantization equivariance RoPE position shift invariance KV cache accuracy absolute offset quantized keys cause"
    where: "Web search, followed to arXiv full text"
    hits: ["arXiv:2612.03029 Local Affine Quantization for KV Caches: From Shared Ranges to Prediction Error"]
    open: "The paper intervenes on reconstructed key coordinates. It leaves open whether changing the position origin of an otherwise identical input identifies errors that affect answer identity."
  - query: "BFloat16 breaks RoPE shift invariance first token AnchorAttention relative position shift"
    where: "arXiv and TMLR via OpenReview"
    hits: ["arXiv:2411.13476 When Precision Meets Position: BFloat16 Breaks Down RoPE in Long-Context Training"]
    open: "An origin shift alone cannot attribute an error to compression. The published first-token result supplies a competing mechanism and a targeted rescue."
  - query: "2026 KV cache quantization channel pruning query distribution changes long context future query failure after:2026-03-01"
    where: "Web search, followed to arXiv"
    hits: ["arXiv:2610.11245 Read What Matters: Query-Adaptive Quantization for KV Caches"]
    open: "ReadKV establishes the value of query-dependent reads when extra retained bits are available. Its four-bit read result uses eight stored bits, so it cannot settle a four-bit resident-memory comparison."
  - query: "after:2026-08-01 arxiv mixed precision allocation weights KV cache joint search calibrated mixed precision inference allocator integer optimization LLM mixed bit evolution weight cache budget"
    where: "Web search of recent arXiv records"
    hits: ["arXiv:2610.15629 The Price of Precision: A Calibrated Cost Model for Mixed-Precision LLM Serving", "arXiv:2610.15640 Context-Aware Precision Scheduling for Small Language Models", "arXiv:2610.18642 MultiAlloc: Budget-Aware Precision Allocation for KV Cache Quantization", "arXiv:2611.10096 Coordinated Mixed-Precision KV Cache Quantization for Efficient LLM-based Multi-agent Systems"]
    open: "The retrieved allocators target serving time, context scheduling, cache-only policies or shared multi-agent memory. This search yielded no independent reason to propose changing the optimizer for the charter's fixed-byte answer-quality endpoint."

refs:
  - {id: "arXiv:2612.03029", title: "Local Affine Quantization for KV Caches: From Shared Ranges to Prediction Error", url: "https://arxiv.org/html/2612.03029v1", checked: "2026-12-08"}
  - {id: "arXiv:2411.13476", title: "When Precision Meets Position: BFloat16 Breaks Down RoPE in Long-Context Training", url: "https://openreview.net/pdf?id=gwXfZ3xkUq", checked: "2026-12-08"}
  - {id: "arXiv:2602.02599v4", title: "RAP: KV-Cache Compression via RoPE-Aligned Pruning", url: "https://arxiv.org/abs/2602.02599v4", checked: "2026-12-08"}
  - {id: "arXiv:2604.11501v2", title: "Attention-Weighted Value Projection for KV-Cache Compression", url: "https://arxiv.org/abs/2604.11501v2", checked: "2026-12-08"}
  - {id: "arXiv:2610.11245", title: "Read What Matters: Query-Adaptive Quantization for KV Caches", url: "https://arxiv.org/abs/2610.11245", checked: "2026-12-08"}

papers:
  - id: "arXiv:2612.03029"
    title: "Local Affine Quantization for KV Caches: From Shared Ranges to Prediction Error"
    date: "2026-12"
    result: "Across eight models, four-bit value penalties were small while key penalties varied. In Qwen2.5, replacing reconstructed outputs on the shifted coordinates recovered almost all of the four-bit repair. At two bits, replacing neighboring coordinates also affected prediction."
    assumption: "The interventions fit complete quantization grids before substituting selected outputs. The projection-bias explanation requires a biased linear projection without intervening nonlinear key normalization."
    endpoint: "Continuation prediction loss and generation, including 150 generation examples per Qwen checkpoint."
    open: "Qwen3 has persistent offsets outside the demonstrated bias mechanism. A local improvement in attention divergence can accompany worse prediction."
    contradicts: ""
  - id: "arXiv:2411.13476"
    title: "When Precision Meets Position: BFloat16 Breaks Down RoPE in Long-Context Training"
    date: "2024-11"
    result: "On pretrained LLaMA-2-7B, excluding the first token largely removed the observed BF16 attention discrepancy under a common position shift. The authors evaluated their shared-anchor training method across three model families."
    assumption: "A common position shift preserves relative rotary phases in exact arithmetic."
    endpoint: "Shift-induced attention differences on identical tokens, followed by downstream long-context performance after training."
    open: "Does the first token still explain answer changes when ordinary cached keys undergo low-bit rounding or channel pruning?"
    contradicts: ""
  - id: "arXiv:2602.02599v4"
    title: "RAP: KV-Cache Compression via RoPE-Aligned Pruning"
    date: "2026-07"
    result: "The July revision reports preserved accuracy at 30% KV compression across tested Llama, Mistral and Qwen models spanning 3B–14B parameters."
    assumption: "Structured projection pruning retains or removes both dimensions of each selected rotary pair."
    endpoint: "Downstream model accuracy at a specified KV retention ratio."
    open: "The pair-preservation result concerns structured projection pruning. Its magnitude for dynamic ThinK masks and grouped low-bit caches requires a separate intervention."
    contradicts: ""
  - id: "arXiv:2604.11501v2"
    title: "Attention-Weighted Value Projection for KV-Cache Compression"
    date: "2026-09"
    result: "The revision proves the exact optimal rank-r value projection at fixed attention and reports zero new model evaluations. It corrects the earlier cache-storage comparison."
    assumption: "Attention weights stay fixed during value projection."
    endpoint: "Squared reconstruction error of attention outputs for a specified rank."
    open: "Equal-storage activation-level quantization versus projection, and downstream effects when compressed keys alter attention."
    contradicts: "arXiv:2604.11501v1, specifically its equal-cache-storage interpretation"
  - id: "arXiv:2610.11245"
    title: "Read What Matters: Query-Adaptive Quantization for KV Caches"
    date: "2026-10"
    result: "Across six base models, fetching four bits on average from an eight-bit cache raised C4 perplexity by at most 0.66% relative to the reference."
    assumption: "The cache can retain more bits than a query fetches. Progressive codes permit different query-specific reconstruction precisions."
    endpoint: "C4 perplexity at matched logical read payload, with separate long-context QA and retrieval evaluations on two instruction-tuned models."
    open: "Whether the advantage survives when weights and retained cache bytes compete under one resident-memory cap."
    contradicts: ""
```
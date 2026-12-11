```first_pass
first_pass: []
```

The strongest candidate concerned which low-attention entries deserve scarce KV memory during long reasoning. AvoKV-E already tests whether protecting a recently written entry, or retaining one with a large value vector, improves generated answers. DropKV already derives how removing an entry changes attention output after the remaining weights renormalize. Their results are compatible. Neither gives a directional prediction for when moving bytes from protected tokens to higher KV precision would beat MultiAlloc or PM-KVQ at equal measured runtime peak. That missing prediction keeps this candidate out of the first pass. [AvoKV-E, §§4–5](https://arxiv.org/html/2610.03007v1) · [DropKV, revised December 1](https://arxiv.org/abs/2610.22130) · [MultiAlloc, Table 1](https://arxiv.org/html/2610.18642v1)

```searches
searches:
  - query: "RoPE position translation, pre-RoPE key quantization, and future-query rotation during long reasoning"
    where: "Web search of arXiv and proceedings, including a post-2026-12-09 query"
    hits: ["arXiv:2401.18079 KVQuant", "arXiv:2604.04921 TriAttention", "arXiv:2611.26857 CarrierKV"]
    open: "The papers distinguish distortion when storing a rotated key from error when forecasting which key a future query will read. I found no post-refresh result showing that either effect reverses a matched-peak precision allocation."
  - query: "Value-aware KV eviction, cancellation among redundant values, and attention-output distortion during long reasoning"
    where: "Web search of arXiv and proceedings, including 2026-12-10 through 2026-12-12"
    hits: ["arXiv:2610.03007 AvoKV-E", "arXiv:2606.03928 Value-Aware Stochastic KV Cache Eviction for Reasoning Models"]
    open: "AvoKV-E holds retained entries at full precision. Its results leave open the cost of protecting an entry when that decision reduces the precision available to others."
  - query: "Centered values, exact single-token removal, and renormalized attention output in KV eviction"
    where: "Web search and arXiv primary papers"
    hits: ["arXiv:2610.22130 DropKV", "arXiv:2611.40486 A Shared Future-Attention Direction in Key Space for KV Cache Eviction"]
    open: "The distinction between a token's direct contribution and the output change caused by deleting it is already published. DropKV's approximation guarantee concerns attention output under a residual-alignment condition. Its transfer to final-answer accuracy over a generated trace remains open."

refs:
  - {id: "arXiv:2610.03007", title: "AvoKV-E: Payload-Aware KV Cache Eviction for Long Reasoning", url: "https://arxiv.org/html/2610.03007v1", checked: "2026-12-12"}
  - {id: "arXiv:2610.22130", title: "DropKV: Decoupling Residual-Output Perturbation for Near-Optimal KV-Cache Eviction", url: "https://arxiv.org/abs/2610.22130", checked: "2026-12-12"}
  - {id: "arXiv:2604.04921", title: "TriAttention: Efficient Long Reasoning with Trigonometric KV Compression", url: "https://arxiv.org/abs/2604.04921", checked: "2026-12-12"}

papers:
  - id: "arXiv:2610.03007"
    title: "AvoKV-E: Payload-Aware KV Cache Eviction for Long Reasoning"
    date: "2026-10"
    result: "At matched active-entry budgets, the authors report their largest reasoning gains at the tightest budgets. An eight-step counterfactual replay measures the effect of removing one entry on subsequent token distributions."
    assumption: "Recent entries need time to attract a read. Among older entries, value norm can identify costly deletions even when recent attention is low."
    endpoint: "Generated reasoning accuracy per problem. The separate deletion diagnostic measures mean next-token KL per candidate entry."
    open: "All retained entries use full precision and allocation is uniform across layers and heads. The experiment does not price retention against precision."
    contradicts: []
  - id: "arXiv:2610.22130"
    title: "DropKV: Decoupling Residual-Output Perturbation for Near-Optimal KV-Cache Eviction"
    date: "2026-10 (revised 2026-12)"
    result: "The authors verify their residual-alignment condition on three long-context models and report better RULER and LongBench scores at equal cache budgets. Scoring ran 19.8× faster, yielding up to 9.9% faster matched-batch prefill."
    assumption: "The residual vectors of jointly removed entries satisfy the alignment condition needed to approximate joint deletion damage with individual scores."
    endpoint: "Attention-output perturbation for a deletion set, downstream benchmark scores, and prefill latency."
    open: "The bound does not predict how many generated answers a given attention-output perturbation will change."
    contradicts: []
  - id: "arXiv:2604.04921"
    title: "TriAttention: Efficient Long Reasoning with Trigonometric KV Compression"
    date: "2026-04"
    result: "On AIME25 with a 32K generation limit, the authors report full-attention reasoning accuracy at 10.7× lower KV memory or 2.5× higher throughput."
    assumption: "Accounting for future query rotation makes retained-key selection more reliable than relying on recent post-RoPE queries."
    endpoint: "Final-answer accuracy per AIME25 problem, KV memory, and throughput."
    open: "The result tests eviction. It leaves open whether rotation-aware selection changes the return from assigning extra precision to retained entries."
    contradicts: []
```
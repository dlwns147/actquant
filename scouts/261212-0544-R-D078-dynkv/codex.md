```gaps
gaps: []
```

**Withdrawn first-pass entry — lowering one request’s KV precision can cost a neighboring request its answer.** The proposed test can establish that page occupancy caused the neighbor’s loss. Its win rule also fires under the strongest existing account. ThinKV §5.3 reports that aggressive quantization increased generated length by up to 5.1× on R1-Llama-8B. Suppose a demoted request stays active after its higher-precision counterpart has finished. An ordinary pressure-aware scheduler can then demote a neighbor, which can lose its answer. Replaying the earlier page release removes that loss, exactly as my test predicted. I incorrectly attributed a prediction about the neighbor’s accuracy to ElasticKV. Its capacity result gives no such guarantee when request lifetimes change. [ThinKV, §5.3 and Fig. 9(d)](https://arxiv.org/html/2510.01290v1) · [ElasticKV, §§4.2–4.4](https://arxiv.org/html/2609.33536v1)

**What remains unverified.** The decision that could change practice is *which of two requests should surrender the same number of physical pages* to maximize correct answers across the batch. E-0091 gives aggregate cap rates for unequal-byte KV2 and KV4 arms. It does not identify a pair for which the preferred demotion reverses once both requests’ answers count. BreadthKV also found that spending bytes on more low-precision tokens could **reduce** cap hits, from 91% to 40% in its tightest Qwen3-8B AIME comparison. I could not verify a prospective equal-peak decision where the proposed allocator and a rival accounting for precision-dependent length choose opposite requests. That leaves a lead, but no qualifying gap. [BreadthKV](https://arxiv.org/abs/2610.05685)

```searches
searches:
  - query: "ThinKV length reasoning quantization increases output length eviction BreadthKV arxiv ThinKV quantization length math"
    where: "arXiv and OpenReview"
    hits: ["arXiv:2510.01290 ThinKV", "arXiv:2610.05685 BreadthKV"]
    open: "ThinKV establishes length inflation under aggressive quantization. BreadthKV shows the direction can reverse when lower precision preserves more tokens. Neither comparison selects which concurrent request should give up pages."
  - query: "KV cache serving adaptive compression across requests sensitivity output length quality allocation per request long reasoning schedule joint KV budget accuracy LLM"
    where: "arXiv"
    hits: ["arXiv:2607.16892 Robust KV Cache Management for LLM Serving under Output Token Length Uncertainty"]
    open: "The reservation study prices uncertain request lifetimes. Its trace evaluation leaves open how a choice of KV precision changes those lifetimes and the number of correct answers."

refs:
  - {id: "arXiv:2510.01290", title: "ThinKV: Thought-Adaptive KV Cache Compression for Efficient Reasoning Models", url: "https://arxiv.org/html/2510.01290v1", checked: "2026-12-12"}
  - {id: "arXiv:2607.16892", title: "Robust KV Cache Management for LLM Serving under Output Token Length Uncertainty", url: "https://arxiv.org/abs/2607.16892", checked: "2026-12-12"}

papers:
  - id: "arXiv:2510.01290"
    title: "ThinKV: Thought-Adaptive KV Cache Compression for Efficient Reasoning Models"
    date: "2025-10"
    result: "Fig. 9(d) reports up to 5.1× generation-length inflation on R1-Llama-8B. In a separate GPT-OSS-20B LiveCodeBench ablation, thought-based quantization at 3.5 average bits and FullKV both scored 77.8."
    assumption: "Realized cache cost depends on how many tokens the compressed model subsequently generates."
    endpoint: "Generated length per reasoning run and benchmark answer accuracy."
    open: "Which request should surrender pages when its precision can change the completion time and answer quality of other requests?"
    contradicts: []
  - id: "arXiv:2607.16892"
    title: "Robust KV Cache Management for LLM Serving under Output Token Length Uncertainty"
    date: "2026-07"
    result: "Across production-trace evaluations, the authors report up to 56% lower cost than fixed-quantile reservation."
    assumption: "Request-class output-length distributions can guide reservation under uncertainty and workload shift."
    endpoint: "Serving cost, P99 latency, goodput and service-level violations on BurstGPT, Azure and ShareGPT traces."
    open: "The trace comparison does not estimate how a precision intervention changes a request’s output length or a peer’s answer."
    contradicts: []
```
```first_pass
first_pass:
  - question: "Can lowering one request’s KV precision reduce the accuracy of another request in the same batch because the first request reasons longer and keeps pages occupied? Frontier row: dense Transformer joint W + KV + pruning, #5 PM-KVQ, the long-decode allocation comparison."
    source: "E-0091 gives a dense-model starting point. On the same 72 Qwen3-8B countdown items at fixed W4, reducing KV4 to KV2 raised cap hits from 62.5% to 79.2% and lowered accuracy from 33.3% to 5.6%. BreadthKV independently shows that cache policy changes when reasoning ends. Both results establish a possible first link. Neither measures harm to a neighboring request."
    rival: "ElasticKV’s capacity account predicts that smaller executable pages relieve pressure. Allotrope Table 4 supports that prediction on fixed 4K outputs. BreadthKV gives a stronger rival for free generation: retaining more history at lower precision can also shorten a request. Together these accounts predict that a neighboring request retains at least as much precision when the first request is compressed. The competing prediction is a reversal over time: pages are initially freed, but a request that would have finished continues growing, eventually forcing additional demotions in its neighbor."
    test: "Use paired Qwen3-8B countdown batches with fixed W4, arrivals, decoding, context cap and measured whole-GPU peak, including page metadata, rings and workspace. At the same decode step, randomize one designated request to a KV2 demotion or continued KV4. Give its neighbor the same pressure-driven allocation rule in both runs. The unit is a batch pair. Score the neighbor’s correct answer by the cap. Record the designated request’s finish step, its live pages at each step, and the neighbor’s demotions. For the cheapest causal check, replay only the designated request’s page allocation and release events against a freely decoding neighbor. Cross the recorded KV2 and KV4 lifetimes with both page sizes, preserving batch shape and per-row coordinates. A loss that appears at the longer lifetime and disappears when the KV4 release time is imposed identifies a cost that per-request calibration misses. Earlier page release or unchanged neighbor accuracy supports the capacity account at this budget. A loss that persists under identical page schedules points to a different cause."
```

```searches
searches:
  - {query: "BreadthKV ElasticKV progressive precision KV cache reasoning batch request length pressure PM-KVQ arxiv", where: "Web search and arXiv", hits: ["arXiv:2610.05685 BreadthKV", "arXiv:2505.18610 PM-KVQ"], open: "Both evaluate reasoning quality under compression. Neither reported comparison intervenes on one request and scores another."}
  - {query: "after:2026-12-01 KV cache quantization long reasoning batch elastic precision page quantization reasoning traces termination arxiv", where: "Web search and arXiv", hits: ["arXiv:2612.14202 Allotrope", "arXiv:2612.02036 SealKV"], open: "Allotrope is the closest December systems result. Its decode-heavy comparison specifies 4K output tokens per request, which fixes the quantity the proposed mechanism changes."}
  - {query: "ElasticKV dynamic KV cache pressure request precision ElasticKV arxiv reasoning batch", where: "Web search and arXiv", hits: ["arXiv:2609.33536 ElasticKV"], open: "ElasticKV measures exposure, quality and queueing. Its reported comparisons leave the effect of one request’s precision on a peer’s answer unresolved."}
  - {query: "arxiv KV cache quantization reasoning length inflation batch feedback memory pressure other requests cascading compression goodput elastic KV closed loop replay quality", where: "Web search and arXiv", hits: ["arXiv:2608.01631 Does Accuracy Equal Evidence? Reasoning Faithfulness under KV Cache Compression"], open: "The closest additional result concerns evidence retained within one reasoning trace. No direct cross-request intervention surfaced in this search."}

refs:
  - {id: "arXiv:2505.18610", title: "PM-KVQ: Progressive Mixed-precision KV Cache Quantization for Long-CoT LLMs", url: "https://arxiv.org/abs/2505.18610", checked: "2026-12-12"}
  - {id: "arXiv:2610.05685", title: "Spend Bytes on Breadth: Precision-Count Trade-offs for Decode-Time KV Compression in Long Chain-of-Thought Reasoning", url: "https://arxiv.org/abs/2610.05685", checked: "2026-12-12"}
  - {id: "arXiv:2609.33536", title: "Does Execution Require Target KV Fidelity? A Mixed-Fidelity KV Runtime for LLM Serving", url: "https://arxiv.org/html/2609.33536v1", checked: "2026-12-12"}
  - {id: "arXiv:2612.14202", title: "Unifying Mixed-Precision KV Cache Policies for LLM Serving with Allotrope", url: "https://arxiv.org/html/2612.14202v1", checked: "2026-12-12"}

papers:
  - id: "arXiv:2505.18610"
    title: "PM-KVQ: Progressive Mixed-precision KV Cache Quantization for Long-CoT LLMs"
    date: "2025-05"
    result: "At the 2-bit target budget, DeepSeek-R1-Distill-Llama-70B reached 64.79% AIME-2024 pass@1, against 51.88% for KIVI and 69.14% at full precision."
    assumption: "Length-dependent precision and block sensitivity can guide allocation during long decoding."
    endpoint: "AIME problem-level pass@1 at a target KV budget, including batch sizes 12 and 16."
    open: "The aggregate batch result does not identify whether changing one row’s allocation helps or harms another row."
    contradicts: []
  - id: "arXiv:2610.05685"
    title: "Spend Bytes on Breadth: Precision-Count Trade-offs for Decode-Time KV Compression in Long Chain-of-Thought Reasoning"
    date: "2026-10"
    result: "At its tightest Qwen3-8B budget, eviction sent 91% of AIME samples to the generation cap and BreadthKV sent 40%. BreadthKV beat eviction alone in 17 of 18 settings."
    assumption: "End-to-end calibration can identify the precision and retained-token count that preserve reasoning at a given budget."
    endpoint: "Per-problem answer quality, output length and cap hits across three reasoning models and four benchmarks."
    open: "The study accounts for KV memory over time. It leaves open who bears that cost when several live requests draw from one pool."
    contradicts: []
  - id: "arXiv:2609.33536"
    title: "Does Execution Require Target KV Fidelity? A Mixed-Fidelity KV Runtime for LLM Serving"
    date: "2026-09"
    result: "At concurrency 36 on Qwen3-8B, ElasticKV recorded zero preemptions against 579 for exact offload. On the 13 LongBench tasks per model reaching at least 18% compact-state exposure, average quality stayed within 0.1 points of FP16."
    assumption: "Temporary execution from an 8-bit compact representation can free enough physical pages to avoid preemption at acceptable quality."
    endpoint: "Request latency and preemptions under load, plus task quality under controlled compact-state exposure."
    open: "The result establishes capacity relief at 8 bits. It leaves the direction of the peer effect under aggressive low-bit reasoning compression open."
    contradicts: []
  - id: "arXiv:2612.14202"
    title: "Unifying Mixed-Precision KV Cache Policies for LLM Serving with Allotrope"
    date: "2026-12"
    result: "On Qwen3-32B-FP8 at concurrency 80, KVTuner on Allotrope served 1,261 tokens/s with zero preemptions. vLLM-FP8 served 743 tokens/s with 29 preemptions."
    assumption: "A fixed 4K-prompt, 4K-output workload isolates the serving benefit of page compression during decode."
    endpoint: "Output tokens/s, per-token latency, end-to-end latency and preemptions in Table 4."
    open: "Free generation can change the number of tokens required for a correct answer and the step at which other requests regain those pages."
    contradicts: []
```
```first_pass
first_pass:
  - question: "When low-precision KV derails a hybrid model’s long reasoning, does the damage persist because earlier attention reads have already changed the recurrent state? The answer determines whether a progressive KV allocator can safely spend precision late or must protect the writes that shape later state."
    source: "Hybrid W/KV/state frontier, joint-quantization account (arXiv:2611.38968, §§4.2 and 7), and dense long-decode allocation row 5 (PM-KVQ). In E-0087, Qwen3.5-4B MATH accuracy fell from 87.5% to 55.0% with KV2 while median output grew from 11.3K to 22.4K tokens. In E-0068, changing the state codec on top of W4/KV4 had little effect. These observations distinguish the component where the error starts, but leave open which memory carries it forward."
    rival: "The joint-quantization paper models attention as reading stored KV error and GDN as repeatedly rewriting state error. A direct-read explanation for E-0087 predicts that replacing damaged KV should recover most of the remaining answer accuracy on the same token prefix. The competing mechanism predicts that low-precision attention reads have written misleading information into downstream GDN states, even when those states were stored at full precision. Restoring KV alone would then leave a measurable deficit."
    test: "On Qwen3.5-2B development items, replay each identical reasoning prefix twice at fixed W and full-precision state, once with KV4 and once with KV2. At a predeclared decode position, cross the two KV histories with the two GDN matrix states. Hold the convolution cache common, include intact replay controls, and use KV4 for all subsequent writes. Pair continuations by item and sampling seed. Score correct final answers by the same token cap, with open-thinking caps secondary. The decisive contrast is the effect of state history after restoring KV4. A persistent accuracy deficit supports protecting early KV reads; recovery from the KV swap alone supports allocating on current read fidelity. Recovery only when both memories are restored calls for a coupled allocation. If intact controls do not separate at that checkpoint, the test is inconclusive. Only an allocation selected on development data advances to fresh 4B items against PM-KVQ and the published hybrid stack at matched measured peak, including prefill workspace and state buffers."
```

```searches
searches:
  - query: "KV cache quantization long reasoning repetition loops eviction generated tokens attention past mistakes reasoning PM-KVQ dynamic precision reasoning revisits cache quantization"
    where: "Web search, arXiv and ICLR proceedings"
    hits: ["arXiv:2505.18610 PM-KVQ", "arXiv:2610.05685 Spend Bytes on Breadth", "arXiv:2610.03007 AvoKV-E"]
    open: "BreadthKV already shows on Qwen3-8B that a cache policy can prevent capped, derailed runs. E-0091's repetition and unfinished traces alone therefore do not establish a second gap. Its KV2 and KV4 arms also use different bytes."
  - query: "hybrid recurrent state quantization PACE GGA rounding error feedback pivots Qwen reasoning clipping KV left padding quantization memory prefill"
    where: "Web search and arXiv"
    hits: ["arXiv:2610.29545 PACE", "arXiv:2610.39931 Low-Bit GDN Recurrent-State Quantization", "arXiv:2611.38968 Joint KV-Cache and Recurrent-State Quantization"]
    open: "These studies explain why state writeback precision, rounding frequency and residual storage matter. Their codec comparisons leave open whether a state stored accurately can carry an earlier KV error through long generation."
  - query: "hybrid Qwen3.5 KV quantization corrupted attention reads persistent recurrent state transplant cache replay reasoning GDN quantization GGA 4B after:2026-11-01"
    where: "Web search and arXiv"
    hits: ["arXiv:2611.38968 Joint KV-Cache and Recurrent-State Quantization", "arXiv:2612.08134 Locating Visual Information in Hybrid Linear-Attention Vision-Language Models"]
    open: "The December intervention separates KV, recurrent state and convolution cache after image ingestion. It supplies the convolution-cache control for the proposed test. Its endpoint is visual question answering."
  - query: "after:2026-12-08 before:2026-12-11 arxiv long reasoning KV cache precision quantization error propagation generated prefix feedback repetition"
    where: "Date-restricted web search"
    hits: []
    open: "No qualifying newer comparison surfaced in this search."

refs:
  - {id: "arXiv:2611.38968", title: "Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs", url: "https://arxiv.org/abs/2611.38968", checked: "2026-12-10"}
  - {id: "arXiv:2612.08134", title: "Locating Visual Information in Hybrid Linear-Attention Vision-Language Models: Training-Free Interventions on the KV Cache, Recurrent State and Convolution Cache", url: "https://arxiv.org/abs/2612.08134", checked: "2026-12-10"}
  - {id: "arXiv:2610.05685", title: "Spend Bytes on Breadth: Precision-Count Trade-offs for Decode-Time KV Compression in Long Chain-of-Thought Reasoning", url: "https://arxiv.org/abs/2610.05685", checked: "2026-12-10"}
  - {id: "arXiv:2505.18610", title: "PM-KVQ: Progressive Mixed-precision KV Cache Quantization for Long-CoT LLMs", url: "https://arxiv.org/abs/2505.18610", checked: "2026-12-10"}
  - {id: "arXiv:2610.03007", title: "AvoKV-E: Payload-Aware KV Cache Eviction for Long Reasoning", url: "https://arxiv.org/abs/2610.03007", checked: "2026-12-10"}
  - {id: "arXiv:2610.29545", title: "PACE: Periodic and Channel-Aligned Encoding of Four-Bit Recurrent States", url: "https://arxiv.org/abs/2610.29545", checked: "2026-12-10"}
  - {id: "arXiv:2610.39931", title: "Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows", url: "https://arxiv.org/abs/2610.39931", checked: "2026-12-10"}

papers:
  - id: "arXiv:2611.38968"
    title: "Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs"
    date: "2026-11"
    result: "On Qwen3.5-4B GSM8K, BF16 scored .600, KV4 alone .595, and 8-bit state alone .345. State error feedback restored .600. The joint KV4 plus 8-bit feedback cell lacked a direct GSM8K measurement."
    assumption: "The propagation analysis distinguishes read error in attention from repeated rounding during recurrent writeback."
    endpoint: "Generated-answer exact match on GSM8K, alongside retrieval and teacher-forced language modelling."
    open: "Which memory carries a prior attention error after both arms resume high-precision writes on an identical reasoning prefix?"
    contradicts: []
  - id: "arXiv:2612.08134"
    title: "Locating Visual Information in Hybrid Linear-Attention Vision-Language Models: Training-Free Interventions on the KV Cache, Recurrent State and Convolution Cache"
    date: "2026-12"
    result: "In a 100-sample Qwen3.5-4B check, removing visual KV left at most 6% of the image-derived reading gain. Clearing recurrent state while retaining convolution cache preserved the gain."
    assumption: "A one-time intervention after image ingestion can identify which stored memory supports the subsequent answer."
    endpoint: "Fraction of the image-derived task accuracy gain retained after intervention."
    open: "A memory that carries little visual evidence after ingestion could still carry harmful attention-read errors written during reasoning."
    contradicts: []
  - id: "arXiv:2610.05685"
    title: "Spend Bytes on Breadth: Precision-Count Trade-offs for Decode-Time KV Compression in Long Chain-of-Thought Reasoning"
    date: "2026-10"
    result: "BreadthKV beat eviction alone in 17 of 18 settings. At the tightest Qwen3-8B AIME budget, 40% of samples hit the cap with BreadthKV versus 91% with eviction."
    assumption: "A 60-problem end-to-end calibration can choose the precision versus retained-token-count trade-off for a model and budget."
    endpoint: "Generated-answer accuracy and cap incidence on math and science problems at fixed KV budgets."
    open: "The experiment changes which KV history survives. It does not isolate recurrent-state history in a hybrid."
    contradicts: []
```
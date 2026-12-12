```gaps
gaps: []

rejected:
- title: "Conditional key allocation through recurrent query construction"
  first_pass: "The single stage-1 proposal, against Hybrid frontier #1 and #2."
  evidence: "E-0108 finds at most 1.1 points of separation across the six joint cells on RULER-hard, while the reasoning deficit is predominantly non-termination. E-0100 reports 12.8 points of damage from GGA+PW at 32K versus 1.8 from KV4→KV3. E-0082 finds effectively no KV-carried state-error tail at GGA's deployed widths. E-0058 demonstrates a key-cache remedy on 2B W4 RTN synthetic retrieval, but does not establish the proposed query mechanism on 4B AWQ reasoning."
  counterexample: "Suppose two state allocations independently change reasoning duration and two key allocations independently perturb retrieval. With a hard generation cap, the first key allocation can win under one state allocation and lose under the other because different problems remain close enough to completion. A query transplant can also redirect the reader and its continuation, as arXiv:2611.01909 already establishes for retrieval. Both the proposed crossover and transplant clauses can therefore fire without establishing that recurrent rounding changes the key allocation through query construction. An unrelated-reader control does not exclude this outcome."
  precision: "The proposed one-point decision is also unresolved at Suite v1 scale. E-0108's KV4-versus-KV3 paired difference is +1.3 points with a 95% interval of [-2.2,+4.8]. At comparable discordance, shrinking the half-width from 3.5 to 1 point requires approximately 12.25 times as many independent items. A four-cell crossover introduces additional uncertainty. The eligible count for the hypothesized source-selection failures is unverified."
  decision: "Drop the causal claim and the derived allocator. The current evidence does not justify replacing independent GGA+PW and KV allocation with conditional reader selection."

leads:
- "A2, Hybrid #2 and Dense #5 — E-0078's progressive KV4→KV2 gain of 10.8 points [3.3,18.3] makes PM-KVQ with FP32 state a necessary competitor before attributing any benefit to moving bytes between state and KV. E-0108 does not establish residual damage against that competitor at the same packed peak."
- "A3, Hybrid #2 — E-0074 supports protecting slow heads, whereas E-0067 locates the PW buffer benefit in fast heads. A joint persistent-state and recent-update allocation is potentially consequential, but the observations do not establish that the released GGA+PW recipe leaves a repairable deficit relative to an equal-byte redistribution between those two representations."
- "A4 — E-0080 and E-0094 establish that prefill strategy and live buffers can change feasibility. Neither supplies a continuous-batching comparison of correct completions per GPU-hour under equal memory, so a deployment claim remains ungrounded."
```

```searches
searches:
- query: "site:arxiv.org GDN delayed state quantization active state switch full precision low precision decode midway StateTier Qwen3.5"
  where: "arXiv / web"
  hits: []
  open: "No relevant active-state precision-switching experiment was verified."
- query: "site:arxiv.org recurrent state quantization Qwen3.5 time varying decode precision switch delayed rounding early late GGA PW long reasoning"
  where: "arXiv"
  hits: ["arXiv:2610.39931 Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows", "arXiv:2611.01864 Quantizing Recurrent Language Models Is Easier Than You Think"]
  open: "The retrieved work supports horizon-dependent state sensitivity. No verified comparison exchanges state and KV bytes during generation against progressive KV with FP32 state."
- query: "site:arxiv.org hybrid recurrent KV quantization address routing query errors long generation termination Qwen3.5 2612"
  where: "arXiv"
  hits: []
  open: "No relevant December result established the proposed query-mediated termination mechanism."
- query: "\"Quantizing Recurrent Language Models Is Easier Than You Think\" state bits accuracy Qwen 4 bit 6 bit"
  where: "arXiv / web"
  hits: ["arXiv:2611.01864 Quantizing Recurrent Language Models Is Easier Than You Think"]
  open: "The abstract reports robust eight-bit state quantization and lower effective precision on shorter horizons. The matched-cost joint allocation comparison remains open."
refs:
- {id: "arXiv:2611.01864", title: "Quantizing Recurrent Language Models Is Easier Than You Think", url: "https://arxiv.org/abs/2611.01864", checked: "2026-12-13"}
- {id: "arXiv:2505.18610", title: "PM-KVQ: Progressive Mixed-Precision KV Cache Quantization for Long-CoT Inference", url: "https://arxiv.org/html/2505.18610v1", checked: "2026-12-13"}
papers:
- id: "arXiv:2611.01864"
  title: "Quantizing Recurrent Language Models Is Easier Than You Think"
  date: "2026-11"
  result: "LoReS supports eight-bit recurrent-state quantization across Qwen3.5-9B, Nemotron-H-8B and Kimi-Linear-48B-A3B, with lower effective precision on shorter decode horizons, according to the abstract."
  assumption: "Repeated recurrent-state updates and quantization of weights and activations outside the state require distinct treatment."
  endpoint: "Generative evaluation of recurrent and hybrid language models, including Qwen3.5 thinking mode."
  open: "Whether the useful state precision changes during a single generation sufficiently to justify exchanging runtime bytes with progressive attention KV."
  contradicts: ""
unverified:
- "LoReS per-task numerical accuracy and its equal-byte ranking against GGA+PW."
- "A faithful PM-KVQ plus FP32-state result on the project's fixed-W4 hybrid at Suite v1 packed memory caps."
- "The number of fresh reasoning items exhibiting a causal query-dependent key-selection failure."
- "The precise packed transition cost, throughput and GPU-hours for an active recurrent-state precision switch."
```
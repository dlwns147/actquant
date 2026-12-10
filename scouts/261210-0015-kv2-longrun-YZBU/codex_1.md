```first_pass
first_pass:
  - question: >-
      Can low-bit recurrent state make a hybrid model retrieve the wrong intact record by changing which record the attention query selects?
      This would change how precision is allocated for retrieval even when every answer value is stored faithfully in attention KV.
    source: >-
      Hybrid W/KV/recurrent-state frontier, row 1, arXiv:2611.38968. The joint study identifies KV as the retrieval bottleneck and reports perfect mean needle retrieval at 4K and 16K with KV4 and state6 plus feedback.
      In arXiv:2609.04434, a crossed-cache answer took its value from the KV donor and its language from the recurrent donor.
      Neither experiment made the remembered instruction determine which of two stored values was correct.
    rival: >-
      The strongest evidence for KV sufficiency is arXiv:2612.13272, Appendix B.2, Table 20.
      On Qwen3.5-2B, retaining only the difference between the two worlds’ attention caches preserved 20/20 paired retrieval successes in every tested cell and 91.8–95.6% of the intact logit contrast.
      Extending that account predicts that, when donors disagree, the selected record and its payload will both follow the KV donor.
      The competing prediction is specific: the payload will come from the KV donor, but the recurrent donor’s instruction will determine its address.
    test: >-
      On Qwen3.5-2B, prefill two equal-length 16K directories with identical record names, disjoint random payloads, and opposite instructions mapping a query label to a record. Reveal the label only after prefill. Counterbalance labels, record order and donor direction.
      Cross the attention KV and recurrent states at query onset, holding convolution history fixed across the crosses. Include intact-donor runs and a direct-address query for the same record.
      Score complete generated payloads per directory pair. Each payload identifies both the dictionary that supplied it and the record selected within that dictionary. Count malformed answers separately and retain all pairs.
      The decisive observation is the KV donor’s payload at the recurrent donor’s address in both swap directions. To test mediation, replay the direct-address attention query vectors against the same stored keys and values and check whether the correct payload returns.
      Then change only recurrent writeback precision on intact runs. A selective increase in valid wrong-record answers on instruction-dependent lookups, reversible by query replay, would justify scoring address selection when choosing a precision plan. If selection follows KV, or state compression leaves selection intact, retain KV-first allocation for this failure mode. Incoherent crossed outputs alone decide neither account.
      Only a positive diagnostic advances to a locked Qwen3.5-4B comparison against frontier row 1 and GGA + PW-S8, with calibrated weights fixed and the same batch, sequence length and measured total peak including feedback, queues and workspace.
```

```searches
searches:
  - query: "hybrid language models cache swap recurrent state selects which record attention retrieves query routing two present values rule selector conflict Qwen3.5 attention KV donor after prefill"
    where: "Web search, followed by arXiv primary sources"
    hits: ["arXiv:2609.04434 What Attention Recalls and Recurrence Controls in Hybrid Language Models", "arXiv:2611.38968 Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs", "arXiv:2612.08134 Locating Visual Information in Hybrid Linear-Attention Vision-Language Models: Training-Free Interventions on the KV Cache, Recurrent State and Convolution Cache"]
    open: "The text swap identifies the donor of a value. The visual study demonstrates why convolution history needs a separate control. Neither independently identifies the donor of the selected address."
  - query: "Gated DeltaNet quantized memory editable protected null space joint weight state key collisions post quantization exact nullspace spurious erasure edits interventions"
    where: "Web search and full-text check of arXiv:2612.13272, Appendix B.2"
    hits: ["arXiv:2612.13272 Why Edits Erase Untouched Facts: Capacity Separation in Delta-Rule Memory", "arXiv:2611.38968 Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs"]
    open: "The strongest hybrid control holds the lookup rule fixed while changing an untouched fact. It establishes query-time KV sufficiency on that task and leaves instruction-dependent address selection open."
  - query: "after:2026-12-09 before:2026-12-11 hybrid model cache swap attention recurrent state routing retrieved answer KV quantization"
    where: "Web search for work after the frontier refresh"
    hits: []
    open: "No newer primary study resolving the address-versus-payload test was located."
  - query: "site:arxiv.org quantization reasoning 2026 QWER first error recovery wrong answer prefixes quantized model switch precision counterfactual reasoning trajectory"
    where: "arXiv via web search and primary-source check"
    hits: ["arXiv:2610.29378 Right On Q: Recovering Reasoning under Quantization via Self-Generated Trajectories", "arXiv:2612.01177 QWER: Quantized Weights and Errors in Reasoning at Three Bits", "arXiv:2606.02011 Extreme Low-Bit Inference in Reasoning Models: Failure Modes and Targeted Recovery"]
    open: "No separate verbosity proposal. The December collapse study already compares continuations from identical prefixes, forces answers and extends truncated traces. A further length comparison would not decide a new mechanism."

refs:
  - {id: "arXiv:2611.38968", title: "Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs", url: "https://arxiv.org/abs/2611.38968", checked: "2026-12-10"}
  - {id: "arXiv:2609.04434", title: "What Attention Recalls and Recurrence Controls in Hybrid Language Models", url: "https://arxiv.org/abs/2609.04434", checked: "2026-12-10"}
  - {id: "arXiv:2612.13272", title: "Why Edits Erase Untouched Facts: Capacity Separation in Delta-Rule Memory", url: "https://arxiv.org/html/2612.13272v1", checked: "2026-12-10"}
  - {id: "arXiv:2610.39931", title: "Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows", url: "https://arxiv.org/html/2610.39931v1", checked: "2026-12-10"}
  - {id: "arXiv:2612.08134", title: "Locating Visual Information in Hybrid Linear-Attention Vision-Language Models: Training-Free Interventions on the KV Cache, Recurrent State and Convolution Cache", url: "https://arxiv.org/abs/2612.08134", checked: "2026-12-10"}
  - {id: "arXiv:2610.29378", title: "Right On Q: Recovering Reasoning under Quantization via Self-Generated Trajectories", url: "https://arxiv.org/abs/2610.29378", checked: "2026-12-10"}
  - {id: "arXiv:2612.01177", title: "QWER: Quantized Weights and Errors in Reasoning at Three Bits", url: "https://arxiv.org/abs/2612.01177", checked: "2026-12-10"}
  - {id: "arXiv:2612.11997", title: "How Compression Breaks Long Chain-of-Thought: Collapse, Dilation and Non-Termination", url: "https://arxiv.org/html/2612.11997v1", checked: "2026-12-10"}

papers:
  - id: "arXiv:2612.08134"
    title: "Locating Visual Information in Hybrid Linear-Attention Vision-Language Models: Training-Free Interventions on the KV Cache, Recurrent State and Convolution Cache"
    date: "2026-12"
    result: "On Qwen3.5-0.8B, removing recurrent state preserved 66–97% of the image-derived accuracy gain with convolution history retained, and 33–69% when convolution history was also cleared. Removing visual KV left at most 7% on the three reading tasks."
    assumption: "A one-time intervention immediately after the image isolates the memories available to the subsequent question."
    endpoint: "Fraction of the intact model’s accuracy gain over a no-image run, measured separately on four visual benchmarks."
    open: "The ablations identify carriers of image information. They leave open which carrier selects among intact records when an instruction determines the address."
    contradicts: ""
  - id: "arXiv:2610.29378"
    title: "Right On Q: Recovering Reasoning under Quantization via Self-Generated Trajectories"
    date: "2026-10"
    result: "On 2-bit Qwen3-8B, on-policy distillation with candidate-wise Dynamic KL improved the nine-benchmark average by 10.26 points over the strongest reported baseline."
    assumption: "Recovery training can use full-precision teacher predictions on prefixes generated by the quantized student."
    endpoint: "Reasoning benchmark scores, response lengths, truncations and repetitive errors on Qwen3 models at two and three bits."
    open: "The intervention changes the weights. Its gains do not identify which memory causes non-termination in a frozen hybrid."
    contradicts: ""
  - id: "arXiv:2612.01177"
    title: "QWER: Quantized Weights and Errors in Reasoning at Three Bits"
    date: "2026-12"
    result: "On AIME 2025, Qwen3-4B-Thinking fell from 77.5% to 55.0% under 3-bit GPTQ. Mean output length changed by +3.1%, with an interval containing zero."
    assumption: "One model and one benchmark, with four samples for each of 30 problems."
    endpoint: "Final-answer accuracy, generated tokens and token cost per correct answer."
    open: "Reweighting calibration reduced held-out divergence, but downstream answer recovery was untested."
    contradicts: ""
```
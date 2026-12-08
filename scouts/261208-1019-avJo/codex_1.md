```first_pass
first_pass:
  - question: >-
      Can a short-lived rounding error in a hybrid model’s first recurrent layer become a long-lived factual error because later attention layers write it into their KV cache? If so, the precision needed by a memory writer depends on what downstream layers retain, even after the writer’s own state has recovered.
    source: >-
      arXiv:2611.38968 §7.2 gives a particularly sharp case. On Qwen3.5-4B, quantizing layer 0 alone cost 0.394 nats per token despite a measured error half-life of 1.36 tokens. The next most sensitive layer cost 0.031. The authors suggest that layer 0 matters because of its position. Their §4 protocol rounds recurrent state only once at the end of prefill, then after every decode token. The proposed mechanism therefore concerns KV entries written during decode. arXiv:2611.06084 independently shows that shallow representations contain enough information to construct deep memory writes.
    rival: >-
      The strongest local account combines Jiang’s scale-state feedback and resolution loss (arXiv:2610.15139) with the network-depth explanation in arXiv:2611.38968. A small early-layer error can damage the current prediction through every layer above it. This explains a large average decode loss without requiring a persistent copy in attention. The distinguishing prediction is ours: after all recurrent and convolution states have been restored, KV entries written during a brief rounding intervention will still change which fact the model retrieves.
    test: >-
      Use Qwen3.5-4B and paired, independently generated documents containing distinct one-token facts, disjoint from verdict data. Prefill identically. Teacher-force the fact-bearing sentence one token at a time, rounding only layer 0 to INT4 in one run. At the sentence boundary, cross the two runs’ recurrent-plus-convolution states with their attention caches to obtain all four combinations. Use identical full-precision computation thereafter. Include a same-run cache swap as a null control. After an identical filler passage, ask for the fact. The unit is the document pair. Measure paired exact generated-answer accuracy and correct-versus-foil log odds. Also measure sentence decode loss in nats per token to verify that the pulse caused the published kind of immediate damage. If later errors follow the pulse-written KV even with clean recurrent state, and clean KV rescues the answer with pulse-exposed recurrent state, the cache carried the error. If errors follow recurrent state, retain recurrent-state protection as the search priority. If the pulse harms sentence loss but neither cache carries a later answer deficit, reject persistence as the explanation on this endpoint. If only the jointly exposed caches fail, neither single-carrier account suffices.
      A positive KV result motivates a specific change to joint allocation search: propose byte-neutral moves that jointly change a writer’s weight or state precision and its downstream reader’s KV precision, group size or ThinK pruning. Test against the identical search restricted to independent moves, the published early-layer protection rule, grid and unchanged knapsack. Use fresh knapsack-independent candidates, equal proposal-evaluation counts and equal total resident bytes including metadata and buffers. Lock picks before fresh 16K verdict items. Count a method gain only on generated task scores against both charter baselines. The cache-swap experiment is the cheaper first decision and can reject the proposed search change on its own.
```

```searches
searches:
  - query: "hybrid language model causal retrieval quantization address reader query transplantation errors jointly compressing attention circuit hybrid counterfactual 2026 November December"
    where: "Web search of arXiv"
    hits: ["arXiv:2611.01909 Who Asks, Who Answers: Linear Attention Builds the Query in Hybrid Language Models"]
    open: "A final-position query transplant establishes control of lookup. It leaves open whether an earlier rounding error survives in the stored record after the query-building state is restored."
  - query: "linear attention recurrent state quantization error amplification state propagation versus readout rounding looping reasoning termination December 2026 checkpoints"
    where: "Web search of arXiv, followed by primary-paper and cited-reference checks"
    hits: ["arXiv:2611.01864 Quantizing Recurrent Language Models Is Easier Than You Think", "arXiv:2610.15139 When Dynamic Scaling Fails: A Scale-State Feedback Governs Recurrent-State Quantization in Linear-Attention and SSM LLMs"]
    open: "Both papers supply mechanisms for damage inside a recurrent state. Jiang already tested oracle scales and early-layer protection, making either alone insufficient as a new proposal."
  - query: "hybrid language models recurrent state quantization corrupts downstream KV cache keys values prefill cache transplant historical writes hybrid quantization memory error attention cache repair December 2026 arxiv"
    where: "Web search of arXiv"
    hits: ["arXiv:2611.06084 Shallow Encoding Emits Deep Memories", "arXiv:2609.04434 What Attention Recalls and Recurrence Controls in Hybrid Language Models"]
    open: "Predicting deep writes from a shallow representation and swapping memories between different prompts both bear on the mechanism. Neither isolates where a same-prompt rounding error persists."
  - query: "Qwen hybrid linear attention recurrent memory encoded into KV cache during prefill causal transfer cache relay hybrid models retrieval recurrent reset attention keys values 2026"
    where: "Web search of arXiv"
    hits: ["arXiv:2610.14754 GateSight: Recurrent Memory Anticipates Attention Memory for Query-Agnostic KV Eviction in Hybrid LLMs"]
    open: "GateSight shows that recurrent signals predict which KV entries will matter. It leaves open whether perturbing a recurrent write changes the factual content carried by those entries."

refs:
  - {id: "arXiv:2611.38968", title: "Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs", url: "https://arxiv.org/html/2611.38968v1", checked: "2026-12-08"}
  - {id: "arXiv:2610.15139", title: "When Dynamic Scaling Fails: A Scale-State Feedback Governs Recurrent-State Quantization in Linear-Attention and SSM LLMs", url: "https://arxiv.org/abs/2610.15139v2", checked: "2026-12-08"}
  - {id: "arXiv:2611.01864", title: "Quantizing Recurrent Language Models Is Easier Than You Think", url: "https://arxiv.org/html/2611.01864v1", checked: "2026-12-08"}
  - {id: "arXiv:2611.06084", title: "Shallow Encoding Emits Deep Memories", url: "https://arxiv.org/abs/2611.06084", checked: "2026-12-08"}
  - {id: "arXiv:2610.14754", title: "GateSight: Recurrent Memory Anticipates Attention Memory for Query-Agnostic KV Eviction in Hybrid LLMs", url: "https://arxiv.org/abs/2610.14754", checked: "2026-12-08"}
  - {id: "arXiv:2611.01909", title: "Who Asks, Who Answers: Linear Attention Builds the Query in Hybrid Language Models", url: "https://arxiv.org/abs/2611.01909", checked: "2026-12-08"}
  - {id: "arXiv:2609.04434", title: "What Attention Recalls and Recurrence Controls in Hybrid Language Models", url: "https://arxiv.org/abs/2609.04434", checked: "2026-12-08"}

papers:
  - id: "arXiv:2610.15139"
    title: "When Dynamic Scaling Fails: A Scale-State Feedback Governs Recurrent-State Quantization in Linear-Attention and SSM LLMs"
    date: "2026-10"
    result: "Taking quantizer scales from a full-precision reference removed state-norm explosion but recovered only 1.8 of 5.4 lost nats. On article-disjoint splits, protecting the first few layers matched learned allocation."
    assumption: "A synchronized reference recurrence supplies scales for the causal intervention. The allocation comparison holds out whole articles."
    endpoint: "Decode loss in nats, state norm, and recall after recurrent write-back."
    open: "The scale intervention leaves a substantial functional deficit. It does not locate which cache carries that deficit forward."
    contradicts: ""
  - id: "arXiv:2611.01864"
    title: "Quantizing Recurrent Language Models Is Easier Than You Think"
    date: "2026-11"
    result: "Table 4 reports median cross-entropy increases under INT4 round-to-nearest. One scale per value row versus one per key column gave 0.825 versus 1.037 on Qwen-3.5 and 0.262 versus 0.056 on Kimi-Linear. The preferred grouping reversed."
    assumption: "The error-propagation derivation fixes keys, values and gates. The local readout approximation treats quantization errors as independent and uniform."
    endpoint: "Median decode cross-entropy increase for the same model, state width and rounding rule."
    open: "The fixed-operand analysis does not predict how a perturbed shallow layer changes downstream memory writes."
    contradicts: ""
  - id: "arXiv:2611.06084"
    title: "Shallow Encoding Emits Deep Memories"
    date: "2026-11"
    result: "Learned emitters produced deep prompt memories while most prompt tokens traversed as few as 63% of layers. The combined SEED system raised Qwen3.8-Flash-Next throughput by 1.2–1.4× on an agentic-coding trace."
    assumption: "Trained emitters read a shallower residual stream. The backbone stays frozen, the attention cache retains its precision, and generated tokens traverse all layers."
    endpoint: "Prefill layer count, exam scores across six checkpoints, and per-GPU serving throughput on GB300."
    open: "Emitter sufficiency does not establish that a shallow rounding error in the original model is copied into deep KV or later changes an answer."
    contradicts: ""
  - id: "arXiv:2610.14754"
    title: "GateSight: Recurrent Memory Anticipates Attention Memory for Query-Agnostic KV Eviction in Hybrid LLMs"
    date: "2026-10"
    result: "With 10% of attention KV retained, GateSight led KVzip by 9.5–47.2 score points across four model–benchmark pairs and ranked first among five query-agnostic methods on three pairs."
    assumption: "Future KV utility is defined by the change in attention output when an entry is removed over model-generated continuations. Recurrent prefill signals are available before the query."
    endpoint: "SCBench and RULER-4096 scores on two Qwen3.8 models at fixed KV retention."
    open: "Predicting an entry’s future utility leaves unresolved whether corruption originating in recurrence travels through that entry."
    contradicts: ""
```
```gaps
gaps: []
```

I withdraw the stage-1 proposal that a short-lived rounding error in the first recurrent layer warrants jointly allocating precision to that layer and its downstream attention cache. The cache-swap experiment could identify where an error persists. It would leave the allocation decision unresolved.

- **The rival allows the same swap result.** An early-layer perturbation changes the hidden representation from which later layers write keys and values. The published depth explanation therefore allows a later answer to follow the perturbed KV cache even after a clean recurrent state is restored. The reported 0.394 nats/token measures the cost of repeatedly rounding layer 0 during decode. It supplies no prediction for the delayed factual effect of rounding a single sentence. The same study found 0.96 and 1.00 needle accuracy at 4K and 16K with four-bit state, but those needles entered during prefill. Those measurements neither establish nor rule out the proposed decode-time effect. [Joint quantization, §§4.3, 6.6 and 7.2](https://arxiv.org/html/2611.38968v1)
- **The project’s closest observation weakens the attribution.** In E-0029, 143 of 1,586 failed replies joined the target record’s first eight characters to another record’s unique suffix. That occurred on Qwen3-8B, which has no Gated DeltaNet state. The observation establishes that this particular error signature can arise without a recurrent write. It gives no estimate of how often that route contributes in a hybrid.
- **Finding the carrier would still leave the direction of the precision trade unknown.** A higher-precision reader can faithfully store an already incorrect write. A clean-KV transplant replaces the content outright, so its rescue cannot tell us whether spending the next byte on the writer, reader, or elsewhere improves generated answers. E-0036 establishes a joint effect of key precision and ThinK pruning on attention-output error. E-0039 found no macro gain for the tested compound byte-balanced search over its repaired comparator. Neither result establishes a writer–reader allocation advantage at equal total memory.

I could verify the published decode protocol and the cross-model cache intervention below. I could not verify a same-checkpoint estimate connecting a transient recurrent write to a **reversal in the ranking of equal-memory allocations**. That reversal would change what the allocator does and was the missing prediction in the first pass. I used the project observations at their stated audit status.

```searches
searches:
  - query: "arxiv hybrid DeltaNet state quantization perturbation transfer KV cache decode layer 0 KV repair intervention cross memory quantization Jiang December 2026"
    where: "Web search of arXiv, followed by primary-source checks"
    hits:
      - "arXiv:2611.38968 Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs"
      - "arXiv:2609.25053 LatentPort: Beyond KV Cache - Cross-Model Transfer of Recurrent Memory in Hybrid Language Models: A 4B-to-9B Hybrid-State Handoff Without Target Prefix Replay"
    open: "The joint-quantization paper measures repeated decode rounding. LatentPort independently varies transferred memory components across models. Neither comparison prices protection of a writer against protection of its reader after a same-model rounding intervention."
  - query: "arxiv retrieval copy suffix wrong record multi-token retrieval attention heads copying previous answer prefix induction heads copy past key value record autoregressive retrieval error attention knockout"
    where: "Web search of arXiv and conference proceedings"
    hits:
      - "arXiv:2404.15574 Retrieval Head Mechanistically Explains Long-Context Factuality"
    open: "Token-copy measurements admit an attention-based explanation for E-0029. The returned evidence did not trace a quantization-induced switch to a specific donor record, so I did not use it to assign a cause."

refs:
  - {id: "arXiv:2611.38968", title: "Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs", url: "https://arxiv.org/html/2611.38968v1", checked: "2026-12-08"}
  - {id: "arXiv:2609.25053", title: "LatentPort: Beyond KV Cache - Cross-Model Transfer of Recurrent Memory in Hybrid Language Models: A 4B-to-9B Hybrid-State Handoff Without Target Prefix Replay", url: "https://arxiv.org/abs/2609.25053", checked: "2026-12-08"}

papers:
  - id: "arXiv:2609.25053"
    title: "LatentPort: Beyond KV Cache - Cross-Model Transfer of Recurrent Memory in Hybrid Language Models: A 4B-to-9B Hybrid-State Handoff Without Target Prefix Replay"
    date: "2026-09"
    result: "Adding recurrent and convolution state to translated attention KV reduced continuation loss by 0.747 nats/token on 64 PG19 documents. The paired 95% interval was [0.6921, 0.8047], with improvement on every document."
    assumption: "One geometry-matched Qwen3.5 4B-to-9B Base-model pair permits direct reuse of recurrent and convolution state alongside translated KV."
    endpoint: "Paired document-level teacher-forced continuation loss at 4K, in nats/token."
    open: "Cross-model handoff establishes a functional contribution of the transferred state. The experiment leaves same-model rounding, generated-answer identity, and allocation at matched resident bytes unresolved."
    contradicts: ""
```
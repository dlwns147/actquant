```gaps
gaps: []
```

The first-pass entry on reinstating a K/V pair discarded by KVTuner fails the counterexample test. Suppose immediate prefill changes the prompt’s final logits enough to select a different first answer token. That token can change an entire generated record list. The discarded pair could then win under immediate prefill and lose under delayed prefill even if both runs produce equally useful deeper-layer cache entries. Freezing masks, group boundaries and decoding settings leaves this path open. The stage-two scale-protocol result adds a second ambiguity: identical group boundaries can yield different scales when the quantizer sees different entries at write time. [Scale-protocol study, mirrored abstract](https://acceptodds.com/papers/iclr2027-54049)

There is a concrete allocation decision worth preserving. On Llama-3.1-8B-Instruct with per-channel keys and per-token values, KVTuner’s Table 4 retains K2V4 at layer 0 and K4V2 at layer 1. Swapping those assignments preserves the count of each format across two equal-shaped layers. It gives a direct comparison once packed peak is checked. The published local screen already predicts the original assignment. E-0080 measures peak memory on a hybrid 4B model, and the stage-two Mistral result compares K2V4 with K3V3 on teacher-forced loss. Neither gives a prospective reason to select the swap. The first-pass rule effectively selected whichever pair won a second calibration search. Even a fresh verdict win over grid and knapsack could therefore coexist with a false account of deeper cache writes. [KVTuner, Table 4](https://arxiv.org/html/2502.04420v5) · [Scale-protocol comparison](https://acceptodds.com/papers/iclr2027-54049)

The evidence that would reopen this entry is specific: with the same answer prefix, originating-layer cache and decode codec, exchanging **only the deeper-layer cache entries written by later prompt chunks** must transfer the advantage in complete-answer accuracy. A calibration intervention would then need to name which equal-peak assignment to lock before fresh verdicts. I found no verified result establishing that direction on either dense target. The available evidence supports the diagnostic, but does not yet support a goal-2 search proposal.

```searches
searches:
  - query: '"When Per-Head KV Precision Helps" prefill global serial scale K2V4 0.16 Pareto cache'
    where: "OpenReview and indexed abstract mirror"
    hits: ["OpenReview:Ha1JYBbjAn When Per-Head KV Precision Helps: Interactions, Allocation, and Scale Timing"]
    open: "Changing scale protocols can reverse K/V sensitivity. The serial-cache comparison does not isolate propagation through later prompt writes."
  - query: "KVTuner Table 4, K2V4, per-channel-asym, Llama-3.1-8B-Instruct"
    where: "arXiv full text, §5 and Table 4"
    hits: ["arXiv:2502.04420 KVTuner"]
    open: "The table identifies a specific two-layer swap but supplies no free-generation result favoring it under chunked prefill."
refs:
  - {id: "OpenReview:Ha1JYBbjAn", title: "When Per-Head KV Precision Helps: Interactions, Allocation, and Scale Timing", url: "https://openreview.net/forum?id=Ha1JYBbjAn", checked: "2026-12-10"}
  - {id: "arXiv:2502.04420", title: "KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference", url: "https://arxiv.org/html/2502.04420v5", checked: "2026-12-10"}
papers:
  - id: "OpenReview:Ha1JYBbjAn"
    title: "When Per-Head KV Precision Helps: Interactions, Allocation, and Scale Timing"
    date: "2026-10"
    result: "The reported K/V sensitivity ordering reversed on both Qwen models across scale protocols. In a serial Mistral-7B cache, K2V4 improved teacher-forced loss by 0.16 nats over K3V3 at equal modeled cost."
    assumption: "The entries available for estimating a scale are part of the quantization protocol."
    endpoint: "Paired teacher-forced loss on book text at modeled payload-plus-residual cost."
    open: "Free-running answer accuracy, matched measured peak, and a controlled exchange of later-written cache entries."
    contradicts: ""
  - id: "arXiv:2502.04420"
    title: "KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference"
    date: "2025-02"
    result: "Table 4 retains K2V4 at layer 0 and K4V2 at layers 1, 2, 3, 7, 29 and 31 of Llama-3.1-8B-Instruct under per-channel key quantization and per-token value quantization."
    assumption: "Intra-layer attention-output error can prune precision pairs before whole-model search."
    endpoint: "Layer-specific Pareto membership, followed by whole-model accuracy evaluation."
    open: "Whether a two-layer swap excluded by that screen improves locked long-input, long-output accuracy at equal peak."
    contradicts: ""
```

I verified KVTuner’s layer assignments in the primary text. OpenReview returned a browser challenge, so I could verify the scale-protocol numbers only against the mirrored abstract. I could not verify an equal-peak dense swap, its direction of benefit, or a runtime for the proposed cache intervention.
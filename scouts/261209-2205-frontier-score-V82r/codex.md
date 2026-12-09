```gaps
gaps: []
```

**Withdrawn: using mid-copy donor switches to rank allocations.** The first-pass test moves a shared fragment from record A to record B and asks whether the model follows it. Both mechanisms can produce that result. The model could use the fragment to locate a new source. It could also retain evidence for the target while the matching donor’s successor becomes its strongest competitor. Quantization can then flip a close decision. Once the model emits that first wrong token, ordinary continuation can reproduce the donor’s remaining suffix. Observing the whole splice under free generation still leaves the decisive step ambiguous. CopyGen documents close within-span token competitions on Qwen3-8B, and ZenMargin supplies a quantization-specific route by which a near-tied key can win. [CopyGen, §5.2](https://arxiv.org/html/2610.28393v1) · [ZenMargin](https://arxiv.org/abs/2611.39144)

The project evidence leaves the same ambiguity. E-0029 identifies a unique suffix donor in 143 of 1,586 failures. It does not report how often the tokens immediately *before* divergence also matched that donor. E-0056 measures a margin averaged over selected heads. An individual head can change its winning key while that average keeps its sign. The proposed probe could therefore induce its predicted effect even if a different mechanism produced the observed errors. There is insufficient evidence to advance it against either per-benchmark frontier row 1, MINCE’s full-response subset, or row 2, the decision-margin predictor. [Decision-margin study](https://arxiv.org/abs/2608.06564)

**Verification limits.** The supplied observations contain no token-aligned donor histories or event-level key rankings. OpenReview’s verification page also blocked independent inspection of *Compress Locally, Predict Globally*. Its map-reported accuracy figures did not enter the decision. The closest occurrence-copying proposal explicitly describes planned experiments, so it supplies prior art for the question but no empirical verdict. [OpenReview record](https://openreview.net/forum?id=34VlQmtqkM) · [Occurrence-copying proposal](https://lacuna.tiptreesystems.com/hypothesis/pointing-at-occurrences-not-tokens-atomic-phrase-copying-under-lookalike-00002fc4f3ced20e)

```searches
searches:
- query: "LLM quantization copy splice distractor shared substring associative recall match prefix donor attention margin quantization causal copying error competing records after:2026-10-01 before:2026-12-10"
  where: "Web search, followed by primary-paper checks on arXiv"
  hits: ["arXiv:2610.28393 When Copying Is Hard: Copy-Constrained Decoding for Exact Span Reproduction", "arXiv:2611.07778 The Intrusion Pathway: How Non-Evidential Context Degrades Language Model Performance", "Pointing at Occurrences, Not Tokens: Atomic Phrase Copying Under Lookalike Distractors (research proposal)"]
  open: "CopyGen measures competition at the exact continuation token. The intrusion study shows how distractors can gain output support even while relevant evidence is still read. Neither determines which event caused the observed JSON splices."
- query: "Direct checks of the stage-two map's retrieval-margin and uncertain-decoding rivals"
  where: "arXiv abstracts and OpenReview forum/PDF"
  hits: ["arXiv:2611.39144 ZenMargin", "arXiv:2611.14418 Precision on Demand", "OpenReview:34VlQmtqkM Compress Locally, Predict Globally (access blocked)"]
  open: "An attention-key flip and an output-token flip are distinct events. Neither is resolved by the sign of an across-head mean."
refs:
- {id: "arXiv:2611.39144", title: "ZenMargin: Margin-Refined Two-Limb FP4 Attention for Long-Context Language Models", url: "https://arxiv.org/abs/2611.39144", checked: "2026-12-09"}
- {id: "arXiv:2610.28393", title: "When Copying Is Hard: Copy-Constrained Decoding for Exact Span Reproduction", url: "https://arxiv.org/html/2610.28393v1", checked: "2026-12-09"}
- {id: "arXiv:2611.07778", title: "The Intrusion Pathway: How Non-Evidential Context Degrades Language Model Performance", url: "https://arxiv.org/abs/2611.07778", checked: "2026-12-09"}
- {id: "arXiv:2611.14418", title: "Precision on Demand: Escalating Weight Bits at Uncertain Decoding Steps in a Small Local Model", url: "https://arxiv.org/abs/2611.14418", checked: "2026-12-09"}
papers:
- id: "arXiv:2611.07778"
  title: "The Intrusion Pathway: How Non-Evidential Context Degrades Language Model Performance"
  date: "2026-11"
  result: "Across four downstream tasks, restoring the clean last-token residual recovered 97.6% of the distractor-induced performance drop on average. Masking about ten implicated heads recovered 57%."
  assumption: "Paired clean and corrupted prompts isolate the effect of added non-evidential context."
  endpoint: "Fraction of the task-performance drop recovered by intervention, with a separate analysis of how head outputs support distractor tokens."
  open: "The experiments establish a route for distractor influence while relevant information is still read. They do not identify the source of a multi-token donor splice under joint W/KV quantization."
  contradicts: ""
```
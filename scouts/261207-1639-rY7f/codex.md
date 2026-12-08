```gaps
gaps:
  - title: "Does Q/K weight precision preserve a document-specific pruning decision?"
    root_question: "Under a hard memory cap, can more precise Q/K weights improve a generated answer because they preserve the key channels needed by this particular document?"
    contribution: "A positive result would give mixed-precision search a reason to fund Q/K weights even when the reader’s arithmetic is already adequate. The benefit would come from the one-time decision about which channels every subsequent read can access."
    source_type: "bridge (our observation x a paper's account)"
    source: "E-0037 reports that layerwise K-bit and pruning-depth choices transferred at 0.998 of full-information error, although same-document and other-document masks shared only 75–90% of channels. Removing it removes the reason to cross mask-donor document with weight precision. E-0036 reports joint-choice gains of 0.545 and 0.538 with the score mask on and off. Removing it weakens the reason to demand generated answers as the endpoint, since the measured attention-output gain survives both settings. LeanK (arXiv:2508.02215, §2.2 and Table 9) shows that a static mask can match dynamic selection and that per-head channel counts alone explain a large share of recovery. Removing it removes the strongest static-channel rival and the need to fix every head’s retained count."
    first_pass: "The original reciprocal transplant cannot distinguish better identification of globally important channels from better identification of channels specific to the current document. Either can make a higher-precision mask rescue both readers. Stage 2 replaces that test with a four-arm donor experiment in one fixed reader. The original evidence for immediately proposing Q/K precision exchanges does not survive."
    thesis: "Joint W/KV/pruning search. The decision is whether the Q/K precision used to choose a ThinK mask deserves a document-dependent benefit in allocation search."
    hypothesis: "Q/K rounding changes which channels cross ThinK’s cutoff. Some displaced channels carry evidence specific to the document that produced the mask. Raising precision only in mask construction should therefore improve exact-answer accuracy more for a same-document mask than for a mask from an independent, length-matched document. The predicted interaction is positive."
    rival: "LeanK’s stable-channel account allows higher precision to identify a better mask and allows document masks to disagree. If the useful correction mostly recovers the same globally important channels, the accuracy gain should transfer with a foreign mask. Its predicted interaction is approximately zero, even if the high-precision donor wins both comparisons. The transfer prediction is an inference from LeanK, not a result the paper measured."
    estimand: "Difference in paired accuracy gains, in percentage points: (higher minus lower donor precision on the target document) minus (higher minus lower donor precision on the foreign document). Score the same target answer in every arm."
    poc: "At 5.155 GiB, freeze one new knapsack-independent Qwen3-8B reader before generating data. Use 256 independent pairs of complete 16K synthetic documents. Each contains two independently assigned facts, with the requested fact disclosed only after prefill. One document is the target and one is the mask donor. Include all 256 pairs regardless of baseline correctness or mask overlap. For each document compute both ThinK masks from identical saved layer inputs, varying only the Q/K projection weight precision used to score channels. Freeze rotation, per-head counts, reader weights, KV bits, group sizes and decoding. Run the target reader with all four masks. The scorer compares the complete greedy answer to the generator’s answer and retains tokens and logits. Estimate a paired interval across the 256 independent pairs. Its approximate 95% half-width is 1.96 times the observed SD of the four-arm contrast divided by 16, or 4.9 pp if SD is 0.40. Planning allowance is 32–64 L40S GPU-hours, including one-item smoke timing. If projected cost exceeds 64 hours, report that projection for PI approval."
    win_kill: "Advance only if the paired 95% lower bound on the interaction exceeds zero and higher donor precision improves same-document accuracy. The second condition rules out an apparent win caused solely by damage from a foreign mask. A nonpositive upper bound kills the document-specific precision hypothesis for this setting. An interval spanning zero leaves it unresolved and gives no basis to change search. A positive probe licenses a prospective allocation trial: compare search guided by same-document rescue against the identical search using foreign-donor gains, with equal search compute and resident bytes. Lock intact picks before comparison with unchanged knapsack, memory-corrected grid and s0le on fresh verdict items. Charter success still requires simultaneous gains over knapsack and grid at 5.155 and 5.762 GiB and no significant loss at the other budgets."
```

```searches
searches:
  - query: "ThinK pruning key cache channel overlap static channels across prompts dynamic channel masks same accuracy key channel pruning offline static KV cache dimensions calibration query overlap static mask comparison Qwen long context"
    where: "ACL Anthology and arXiv via web search"
    hits: ["arXiv:2508.02215 LeanK: Learnable K Cache Channel Pruning for Efficient Decoding"]
    open: "LeanK directly tests static versus dynamic channel masks. It leaves open whether the benefit of increasing only the mask scorer’s weight precision transfers between documents."
  - query: "quantized weights QK projection channel mask selection ThinK KV cache pruning mask transplant quantization static dynamic channel selection accuracy comparison mask across samples key cache Squeezed Attention"
    where: "Web search, checked against the ACL Anthology paper"
    hits: ["arXiv:2508.02215 LeanK: Learnable K Cache Channel Pruning for Efficient Decoding", "arXiv:2407.21018 ThinK: Thinner Key Cache by Query-Driven Pruning"]
    open: "No direct donor-document by donor-precision intervention surfaced."
refs:
  - {id: "arXiv:2508.02215", title: "LeanK: Learnable K Cache Channel Pruning for Efficient Decoding", url: "https://aclanthology.org/2025.emnlp-main.1584.pdf", checked: "2026-12-07"}
papers:
  - id: "arXiv:2508.02215"
    title: "LeanK: Learnable K Cache Channel Pruning for Efficient Decoding"
    date: "2025-08"
    result: "On Llama-3.1-8B-Instruct at 60% pruning, a static norm mask scored 81.57 versus 80.56 for ThinK. At 70% pruning, ThinK scored 35.29, giving its dynamic selector LeanK’s per-head budgets raised it to 76.59, and the learned static mask reached 84.10."
    assumption: "Cross-document regularity in key-channel importance can support an offline choice of channels."
    endpoint: "RULER 64K accuracy at fixed pruning ratios, with per-head retained counts also matched in the 76.59 versus 84.10 comparison."
    open: "The study does not cross Q/K projection-weight precision in mask construction with mask-donor identity while keeping the reader fixed."
    contradicts: ""
```

I verified the static-mask and per-head-budget comparisons in [LeanK, Tables 1 and 9](https://aclanthology.org/2025.emnlp-main.1584.pdf). E-0036 and E-0037 were available as PI summaries. They provide neither uncertainty on the 0.545 versus 0.538 difference nor a generated-answer comparison for the masks with 75–90% overlap. The proposed sample precision and GPU-hours are planning estimates.
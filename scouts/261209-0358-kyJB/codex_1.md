```first_pass
first_pass:
  - question: >-
      When a weight-quantized hybrid retrieves a convincing answer from the wrong
      record, did quantization change which record the recurrent layers asked for?
      If so, can the ability to switch the reader between two requested records
      predict where an extra byte of weight precision improves retrieval and
      evidence-grounded QA?
    source: >-
      E-0047 found whole wrong records on Qwen3.5-4B across 200 synthetic lookups.
      The error rate was 0.050 with 2-bit attention KV and 0.030 with 4-bit
      recurrent-state writeback. This was an unaudited feasibility run that varied
      memory precision. It establishes neither a weight ranking nor an equal-byte
      comparison. The causal lead comes from arXiv:2611.01909, abstract and
      query-transplant experiment. Changing the final-position representation
      supplied to a softmax reader redirected retrieval in 97–99% of cases.
      The open question is whether ordinary weight rounding damages that computation
      enough to determine the best allocation.
    rival: >-
      HybridQ predicts that protecting directions to which the next operator is
      sensitive should preserve downstream behavior. WarpQuant gives a concrete
      byte-priced alternative on Qwen3.5-4B using activation energy, the actual
      weight residual and output Fisher sensitivity. Give both accounts the same
      task-format calibration prompts. Where the rankings disagree, their
      operational prediction is that the allocation they favor will answer more
      fresh queries correctly. The query-construction account makes an additional
      prediction on those same items: substituting the clean query at the reader
      should remove the accuracy difference even with the candidate's keys,
      values and readout still in use.
    test: >-
      Develop on Qwen3.5-2B. Construct paired prompts with identical records and
      two different requested keys. Use distinct single-token values so that the
      first answer token identifies the retrieved record. Localize the reader or
      readers by clean cross-query transplantation on separate calibration pairs.
      Score an intact allocation by the fraction of pairs for which swapping only
      the reader queries redirects both answers to the donor's record. This costs
      two prefills and two patched answer-position evaluations per pair, with no
      long decode or backward pass. Independently construct a small panel of
      actual packs that exchange equal stored bytes among GDN input q/k/v rows,
      gates, conv1d and out_proj, attention projections, and MLP weights, respecting
      fused formats. Freeze activations, KV and recurrent-state precision. Include
      scales, indices, padding and recovery weights in the cap. Rank the panel
      against output Fisher, activation-outlier magnitude, the unpatched answer
      margin and HybridQ successor sensitivity. Include an intact WarpQuant
      allocation at the same accounted bytes. Lock predictions before verdicts.
      On fresh 4B items, report paired exact match for retrieval, answer F1 for
      long-context QA and final-answer accuracy for math separately, alongside
      rank agreement and GPU-seconds per candidate. On retrieval disagreements,
      cross clean versus quantized reader queries with clean versus quantized
      record keys at fixed values and readout; use a same-query sham. A query-only
      rescue that closes the paired accuracy gap, together with a better locked
      pick, supports allocating by query construction. A key-only rescue favors
      protecting record encoding. Rescue only when both are clean supports joint
      calibration. If the patch redirects answers but the locked pick fails to
      improve accuracy, retain the published allocator. Judge transfer to QA and
      math independently.
```

```searches
searches:
  - query: "Qwen3.5 hybrid attention Gated DeltaNet retrieval activation patching attention retrieval heads reasoning associative recall relay hybrid circuits"
    where: "Web search, verified on arXiv"
    hits: ["arXiv:2611.01909 Who Asks, Who Answers: Linear Attention Builds the Query in Hybrid Language Models", "arXiv:2611.38968 Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs"]
    open: "These results reconcile recurrent query construction with KV-limited retrieval. Neither measures which packed weights cause wrong-record answers."
  - query: "mixed precision quantization Qwen3.5 hybrid weight quantization benchmark task specific Fisher sensitivity HAWQ output margins quantization arxiv 2026"
    where: "Web search, arXiv and author's technical report"
    hits: ["Choi:WarpQuant WarpQuant: Dual-Domain LLM Quantization via Hadamard Rotation and Output-Fisher Sensitivity", "arXiv:2611.23388 QDA: Closed-Loop LLM Quantization Design with Agents", "arXiv:2604.13440 A KL Lens on Quantization: Fast, Forward-Only Sensitivity for Mixed-Precision SSM-Transformer Models"]
    open: "Strong weight-only and reasoning comparators exist. Their reported endpoints do not establish allocation rank agreement on wrong-record retrieval."
  - query: "HybridQ Transition-Aware Qwen3.5 quantization numbers hybrid layers transition sensitivity"
    where: "OpenReview submission PDF"
    hits: ["OpenReview:aqq2yGKhmU HybridQ: Transition-Aware Post-Training Quantization for Hybrid-Architecture Large Language Models"]
    open: "Successor-specific sensitivity is a direct rival. Its perturbation experiment measures relative layer-output error."
  - query: "Quamba2 MambaQuant rotation W4A16 hybrid benchmarks exact result ICML Quamba2 weight only outliers MMLU"
    where: "ICML proceedings and arXiv"
    hits: ["PMLR:chiang25a Quamba2: A Robust and Scalable Post-training Quantization Framework for Selective State Space Models", "arXiv:2501.13484 MambaQuant: Quantizing the Mamba Family with Variance Aligned Rotation Methods"]
    open: "These establish rotation and projection-quantization controls. Quamba2's headline mixed-precision search varies activation precision while holding weights at four bits."

refs:
  - {id: "arXiv:2611.01909", title: "Who Asks, Who Answers: Linear Attention Builds the Query in Hybrid Language Models", url: "https://arxiv.org/abs/2611.01909", checked: "2026-12-09"}
  - {id: "arXiv:2611.38968", title: "Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs", url: "https://arxiv.org/abs/2611.38968", checked: "2026-12-09"}
  - {id: "OpenReview:aqq2yGKhmU", title: "HybridQ: Transition-Aware Post-Training Quantization for Hybrid-Architecture Large Language Models", url: "https://openreview.net/attachment?id=aqq2yGKhmU&name=pdf", checked: "2026-12-09"}
  - {id: "Choi:WarpQuant", title: "WarpQuant: Dual-Domain LLM Quantization via Hadamard Rotation and Output-Fisher Sensitivity", url: "https://huggingface.co/blog/HarimxChoi/warpquant", checked: "2026-12-09"}
  - {id: "arXiv:2611.23388", title: "QDA: Closed-Loop LLM Quantization Design with Agents", url: "https://arxiv.org/abs/2611.23388", checked: "2026-12-09"}
  - {id: "arXiv:2604.13440", title: "A KL Lens on Quantization: Fast, Forward-Only Sensitivity for Mixed-Precision SSM-Transformer Models", url: "https://arxiv.org/abs/2604.13440", checked: "2026-12-09"}
  - {id: "PMLR:chiang25a", title: "Quamba2: A Robust and Scalable Post-training Quantization Framework for Selective State Space Models", url: "https://proceedings.mlr.press/v267/chiang25a.html", checked: "2026-12-09"}
  - {id: "arXiv:2501.13484", title: "MambaQuant: Quantizing the Mamba Family with Variance Aligned Rotation Methods", url: "https://arxiv.org/abs/2501.13484", checked: "2026-12-09"}

papers:
  - {id: "arXiv:2611.01909", title: "Who Asks, Who Answers: Linear Attention Builds the Query in Hybrid Language Models", date: "2026-11", result: "A representation transplant redirected 97–99% of lookups. Replacing Granite's address block with Qwen's restored accuracy to 92–94%.", assumption: "Paired queries isolate the representation of the requested key.", endpoint: "Retrieved identity on paired lookup prompts.", open: "A causal role in clean inference does not quantify vulnerability to weight rounding.", contradicts: ""}
  - {id: "arXiv:2611.38968", title: "Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs", date: "2026-11", result: "On Qwen3.5-4B, 4-bit KV plus 6-bit state with error feedback used 32% of BF16 cache bytes and achieved 0.555 GSM8K accuracy. Retrieval was KV-limited.", assumption: "Memory precision can be intervened on while keeping weights fixed.", endpoint: "Memory bytes, language-model loss, retrieval and reasoning accuracy.", open: "Which weight errors change the query sent to a faithfully stored cache?", contradicts: ""}
  - {id: "OpenReview:aqq2yGKhmU", title: "HybridQ: Transition-Aware Post-Training Quantization for Hybrid-Architecture Large Language Models", date: null, result: "Figure 1 applies perturbations of 2% relative input norm. Attention output error spans 0.27–8.31% across perturbation directions.", assumption: "The next operator's sensitivity identifies consequential upstream perturbations.", endpoint: "Relative successor-output error under controlled perturbations.", open: "Whether successor-output error ranks equal-byte packs on retrieved identity. Submission month unverified.", contradicts: ""}
  - {id: "Choi:WarpQuant", title: "WarpQuant: Dual-Domain LLM Quantization via Hadamard Rotation and Output-Fisher Sensitivity", date: "2026-08", result: "On Qwen3.5-4B, 3.6514 bits per text weight gave ARC 46.15 and MMLU 38.13, versus 42.81 and 37.41 for IQ3_M at 4.09 bits.", assumption: "Diagonal output Fisher, activation energy and weight residual identify columns worth recovering per byte.", endpoint: "ARC-299, MMLU and packed-equivalent text payload. Released weights materialize quantized values.", open: "The author's comparison has unequal bytes and does not evaluate long-context retrieval rankings.", contradicts: ""}
  - {id: "arXiv:2611.23388", title: "QDA: Closed-Loop LLM Quantization Design with Agents", date: "2026-11", result: "Across four reasoning models, mean gains over the strongest public recipes were 0.9 points at W4A16 and 2.2 at W3A16, using 64 GPU-hours per search.", assumption: "Reasoning-trace fidelity plus long-generation checks can guide recipe selection.", endpoint: "Downstream reasoning-model accuracy at fixed nominal formats.", open: "Its success makes a general failure of fidelity-based selection an untenable premise. Retrieval-specific gains still require a direct test.", contradicts: ""}
  - {id: "arXiv:2604.13440", title: "A KL Lens on Quantization: Fast, Forward-Only Sensitivity for Mixed-Precision SSM-Transformer Models", date: "2026-04", result: "KL-guided mixed precision approached FP16 perplexity with size and throughput competitive with uniform INT4 on Intel Lunar Lake.", assumption: "Forward distribution shifts identify components that matter to language-model loss.", endpoint: "Perplexity, size and device throughput on SSM and hybrid experiments.", open: "Perplexity preservation leaves exact-record selection unresolved.", contradicts: ""}
  - {id: "PMLR:chiang25a", title: "Quamba2: A Robust and Scalable Post-training Quantization Framework for Selective State Space Models", date: "2025-07", result: "Searching 8- versus 16-bit block activations at W4 improved MMLU by a reported 2.9% with about 10% more prefill latency.", assumption: "Selective activation precision and outlier handling can protect sensitive SSM blocks.", endpoint: "Mamba2-8B five-shot MMLU and prefill latency.", open: "No equal-byte per-projection weight ranking on a Gated DeltaNet hybrid.", contradicts: ""}
  - {id: "arXiv:2501.13484", title: "MambaQuant: Quantizing the Mamba Family with Variance Aligned Rotation Methods", date: "2025-01", result: "Reports under 1% accuracy loss at W8A8 across Mamba vision and language tasks and identifies four-bit weights as a limitation.", assumption: "Residual channel-variance imbalance after Hadamard rotation materially affects quantization.", endpoint: "Task accuracy under joint weight and activation quantization.", open: "Whether the remaining four-bit errors disrupt record addressing, value readout or another computation.", contradicts: ""}
```
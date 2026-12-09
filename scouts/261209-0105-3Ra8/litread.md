I found **14 new papers and working drafts** relevant to T-4. The closest Qwen3.5 evidence varies attention KV and recurrent state together. The closest three-component deployment evidence comes from Nemotron 3 Super, which combines mixed-precision weights, FP8 KV, and an FP16 Mamba state. **I could not verify a study that exchanges bytes among all three components at equal total resident memory and measures downstream accuracy at multiple context lengths.** [Qwen3.5 joint study, §§4–6](https://arxiv.org/html/2611.38968v1) · [Nemotron 3 Super, §4](https://arxiv.org/html/2604.12374v1)

Three findings materially affect how to read the published allocations.

- **On Qwen3.5-4B, the advertised 32% cache footprint becomes about 92.5% during active decoding.** At 512 tokens, 4-bit KV plus a 6-bit state occupies 13.6 MB of payload against 41.9 MB for BF16. The error feedback used to obtain the reported accuracy requires another 25.2 MB per active request. That gives about 38.8 MB before group metadata, the convolution cache, or allocator padding. The 4-bit KV plus 8-bit state configuration similarly reaches about 42.0 MB with feedback. Its joint GSM8K accuracy was never measured. These are calculations from the authors’ buffer specification and model geometry. [Joint study, §§4.3, 6.3, 8 and Appendix B](https://arxiv.org/html/2611.38968v1) · [Released implementation](https://github.com/skytinstone/hybridquant)
- **Context length changes the byte cost, while task and write frequency change the accuracy cost.** At equal precision, KV and one live GDN state contain equally many elements at 768 tokens on both Qwen3.5-2B and 4B. The joint paper’s 4K and 32K frontiers reuse the loss measured at 512 tokens. Its actual retrieval tests at 4K and 16K show that 4-bit KV preserves 4B needle accuracy at 100%, while 2-bit KV gives 94% and 92%. On 200 GSM8K problems, 8-bit recurrent state without feedback lowers accuracy from 60.0% to 34.5%. Prefix caching changes the byte calculation again because a server can keep many recurrent checkpoints per active sequence. [Joint study, §§4.4, 6.3–6.6](https://arxiv.org/html/2611.38968v1) · [LeapQuant, §4.3](https://arxiv.org/html/2609.38166v3)
- **The cleanest matched-byte quality comparisons are within components.** At exactly 5.03 resident bits per state value, PACE-4 scores 79.6 against 75.2 for its Q-Mamba DSQ implementation on Qwen3.5-4B. On the weight side, a Qwen3.5-derived decision model scores 0.7859 against 0.7193 on 766 transfer items with backbone files of 1.678 and 1.679 GB. The first comparison includes the decode buffer. The second measures serialized weights and also changes the adapter recipe. Neither comparison prices a byte transferred from weights to KV or state. [PACE, Table 1](https://arxiv.org/html/2610.29545v1) · [Kev-4B release measurements](https://huggingface.co/Jakevin/kev-4b-ternary-mlx)

```searches
searches:
  - {query: "Qwen3.5 hybrid recurrent state KV cache compression quantization memory joint precision", where: "arXiv, full texts and linked GitHub repositories", hits: ["arXiv:2612.01267", "arXiv:2612.08134", "arXiv:2611.38968", "arXiv:2611.36893"], open: "The two-cache studies hold weights fixed. Their memory denominators differ."}
  - {query: "GGA STEPQuant PACE DAMP recurrent-state quantization resident bits Qwen3.5", where: "arXiv, paper tables, appendices and StateQuant implementation index", hits: ["arXiv:2610.39931", "arXiv:2610.29545", "arXiv:2609.38166", "arXiv:2608.27513"], open: "Buffer contents, rounding frequency, thinking mode and generation caps differ across papers."}
  - {query: "hybrid long-context KV residency state checkpoints SinkState prefix caching physical memory", where: "arXiv and citation chains from the joint-cache papers", hits: ["arXiv:2611.14246", "arXiv:2609.02029", "arXiv:2611.36893"], open: "Peak device memory, recoverable checkpoint bytes and live recurrent-state bytes are different endpoints."}
  - {query: "Qwen3.5 mixed precision weights recurrent attention quantization sensitivity allocation sub-3-bit matched bytes", where: "arXiv, OpenReview search, Hugging Face working paper and model release", hits: ["HF:Jakevin/kev-d3-paper-v9.1", "arXiv:2609.33923", "arXiv:2607.04244"], open: "The closest weight comparisons match file sizes or preserve the weight format. KV and state are outside those budgets."}
  - {query: "Nemotron hybrid Mamba weights KV state quantization NVFP4 storage accuracy", where: "arXiv and NVIDIA release recipe", hits: ["arXiv:2604.12374"], open: "The report gives deployed formats and state-rounding ablations. A three-way equal-resident-byte comparison was unverified."}
  - {query: "Q-Mamba post-training quantization states weights; KIVI residual cache; split prefill hybrid exact retrieval", where: "ACL Anthology, OpenReview, arXiv and references of the main papers", hits: ["ACL:2025.findings-acl.551", "arXiv:2402.02750", "arXiv:2609.04434"], open: "Citation controls. Q-Mamba uses pure Mamba, original KIVI uses Transformers, and split-prefill removes whole memories."}

refs:
  - {id: "arXiv:2612.01267", title: &ruiz "How Do Recurrent and Attention Layers Divide Labor in Hybrid Language Models?", url: "https://arxiv.org/html/2612.01267v2", checked: "2026-12-09"}
  - {id: "arXiv:2612.08134", title: &visual "Locating Visual Information in Hybrid Linear-Attention Vision-Language Models: Training-Free Interventions on the KV Cache, Recurrent State and Convolution Cache", url: "https://arxiv.org/html/2612.08134v1", checked: "2026-12-09"}
  - {id: "arXiv:2611.38968", title: &joint "Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs", url: "https://arxiv.org/html/2611.38968v1", checked: "2026-12-09"}
  - {id: "arXiv:2611.36893", title: &weave "WEAVE: Compressing State Changes Along Native Evolution in Linear Attention LLMs", url: "https://arxiv.org/html/2611.36893v1", checked: "2026-12-09"}
  - {id: "arXiv:2611.14246", title: &sink "SinkState: On-the-Fly SVD of Recurrent States for Efficient Hybrid LLM Serving", url: "https://arxiv.org/html/2611.14246v1", checked: "2026-12-09"}
  - {id: "arXiv:2610.39931", title: &gga "Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows", url: "https://arxiv.org/html/2610.39931v1", checked: "2026-12-09"}
  - {id: "arXiv:2610.29545", title: &pace "PACE: Periodic and Channel-Aligned Encoding of Four-Bit Recurrent States", url: "https://arxiv.org/html/2610.29545v1", checked: "2026-12-09"}
  - {id: "HF:Jakevin/kev-d3-paper-v9.1", title: &kev "Where Can Qwen3.5 Decision Models Afford Low Precision? A Sub-3-Bit Sensitivity Map, Runtime-Priced Byte Accounting, and an Equal-Size Check of Hand Recipes", url: "https://huggingface.co/Jakevin/kev-d3-paper", checked: "2026-12-09"}
  - {id: "arXiv:2609.38166", title: &leap "LeapQuant: Efficient Linear Attention with Accurate Recurrent State Quantization", url: "https://arxiv.org/html/2609.38166v3", checked: "2026-12-09"}
  - {id: "arXiv:2609.33923", title: &ram "Quantization Error Is Spectrally Flat: A Single Random Probe Is a Calibrated, Data-Free Sensitivity Estimator, with Application to Budget-Targeted Mixed-Precision Quantization", url: "https://arxiv.org/html/2609.33923", checked: "2026-12-09"}
  - {id: "arXiv:2609.02029", title: &head "HeadWiseKV: Budgeted Per-Head Cache Residency for Hybrid Long-Context Language Models", url: "https://arxiv.org/html/2609.02029v1", checked: "2026-12-09"}
  - {id: "arXiv:2608.27513", title: &damp "DAMP: Decay-Aware Mixed-Precision Recurrent-State Quantization", url: "https://arxiv.org/html/2608.27513v2", checked: "2026-12-09"}
  - {id: "arXiv:2607.04244", title: &target "Quantize the Target, Quantize the Drafter: Efficient Inference with Qwen3.5-4B", url: "https://arxiv.org/html/2607.04244v2", checked: "2026-12-09"}
  - {id: "arXiv:2604.12374", title: &nemo "Nemotron 3 Super: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning", url: "https://arxiv.org/html/2604.12374v1", checked: "2026-12-09"}

papers:
  - id: "arXiv:2612.01267"
    title: *ruiz
    date: "2026-12"
    result: "Table 3. On Qwen3.5-4B/9B, dense FP32 state plus BF16 KV costs 112.0 MiB at 2K tokens. An 8-bit Ruiz-scaled state plus 4-bit Ruiz KV costs 30.6 MiB and retains 97.89%/98.13% top-1 agreement. With 2-bit KV, 22.6 MiB retains 92.48%/93.27%."
    assumption: "Fixed weights, 64-token windows, causal running-mean subtraction and bilateral scaling. Dense state accounts for 48 MiB and dense KV for 64 MiB at this length."
    endpoint: "Joint payload in MiB per 2K-token unit and macro next-token agreement on fixed inputs from five domains."
    open: "The paired joint-codec table does not establish free-generation task accuracy or total GPU residency. The high state-only agreement in the abstract is a different configuration."
    contradicts: "At nearly equal payload, the paper's KIVI comparator reaches 90.55%/92.05% at 22.4 MiB with 2-bit KV. This is a hybrid comparison with the same recurrent codec, not a refutation of KIVI's original Transformer results."

  - id: "arXiv:2612.08134"
    title: *visual
    date: "2026-12"
    result: "On Qwen3.5-0.8B, 4-bit visual KV plus 6-bit state retains 96–101% of the image-derived score gain at 4.6–5.0× smaller simulated cache. At equal payload per visual token, 4-bit KV for every token retains 98–100% of reading-task gain versus 31–48% when one quarter of tokens survive at 16 bits."
    assumption: "Primary intervention occurs once after the image is read. Retention is normalized between blind and unaltered runs."
    endpoint: "Fraction of image contribution retained on DocVQA, ChartQA, TextVQA and POPE. Values above 100% are possible. Section 4.4 gives the byte formula."
    open: "Accounting omits convolution storage and roughly 0.25 bits/element for scales and zero points. It charges text rows at the low deployment precision although the one-shot experiment leaves them at 16 bits."
    contradicts: "Uniform or random visual-token deletion loses to retaining all rows at lower precision in these reading tasks. The small feedback effect is compatible with arXiv:2611.38968 because image ingestion has at most five feedback stores."

  - id: "arXiv:2611.38968"
    title: *joint
    date: "2026-11"
    result: "Sections 6.3–6.6. With round-to-nearest, isolated 4-bit state raises WikiText-2 loss by 1.808/0.825 nats per token on Qwen3.5-2B/4B. Isolated 4-bit KV raises it by 0.011/0.001. On 4B, joint KV4/state6 with feedback costs 0.044 nats and scores 55.5% GSM8K versus 60.0% BF16."
    assumption: "BF16 weights, asymmetric groups of 128, fake quantization on cache writes. The main loss experiment has 256 prefill and 256 teacher-forced decode tokens."
    endpoint: "Paired decode NLL, GSM8K exact match on 200 problems, and needle retrieval at 4K/16K. Reported payload and active feedback bytes must be combined for residency."
    open: "The 32K frontier extrapolates bytes at fixed 512-token loss. The 2B sensitivity anomaly is unexplained. The joint KV4/state8 cell lacks a GSM8K result."
    contradicts: "A layer sweep finds sensitivity concentrated in the first layer. This limits transfer of DAMP/STEPQuant decay rankings to layer selection. Their head/channel-level claims use different units of analysis. Falcon-H1 also shows much smaller 4-bit state NLL damage than GDN."

  - id: "arXiv:2611.36893"
    title: *weave
    date: "2026-11"
    result: "Table 1. On Kimi-Linear-48B, WEAVE scores 27.98 on SWE-bench Verified at 4.12× checkpoint compression. Dense scores 28.66, INT8 scores 25.40 at 1.85×, and INT4 scores 15.12 at 3.26×. On Qwen3.5-35B-A3B, WEAVE reaches 4.26×."
    assumption: "Multiple reusable checkpoints share an anchor. The model resumes generation from restored checkpoints and can create new checkpoints afterward."
    endpoint: "SWE-bench resolution score and physical recoverable checkpoint bytes. Section 4.1 charges amortized anchors, residual factors, metadata, convolution states and repair payloads."
    open: "Restoration uses a native live state buffer. The compression ratio applies to stored checkpoints. Benefits depend on prefix reuse and eviction pressure."
    contradicts: "WEAVE beats the tested per-column INT8 and INT4 checkpoint baselines on all six downstream tasks. INT8 still gives lower native-query readout error on both models."

  - id: "arXiv:2611.14246"
    title: *sink
    date: "2026-11"
    result: "Section 5, Figures 8 and 10. Across four Mamba-2/GDN hybrids, adaptive low rank reduces peak recurrent-state memory 1.6–2.6× and averages 1.25× decode speedup. Across 24 task/model pairs the score change ranges from −1.6 to +2.6 points. On four 16K RULER needle subsets, the largest reported drop is 0.1%."
    assumption: "Active state admits a low-rank approximation with a variable rank. Buffered updates and asynchronous CPU consolidation maintain it."
    endpoint: "Peak recurrent-state memory, throughput and downstream score differences versus native Mamba-SSM/FLA."
    open: "A matched budget including host-side consolidation, weights and attention KV was unverified. The 32K reasoning test refers to generated tokens, while the retrieval test uses 16K input contexts."
    contradicts: "Provides a low-rank alternative to dense state quantization. I found no equal-byte comparison against PACE or GGA establishing a conflicting quality ranking."

  - id: "arXiv:2610.39931"
    title: *gga
    date: "2026-10"
    result: "Table 7. On Qwen3.5-4B, GGA@4 plus eight recent writes scores 69.83% at 5.784 bits/value versus 67.23% at 5.678 for GGA@5. Mean output falls from 32.27K to 29.07K tokens. On 9B the corresponding scores are 78.63% versus 78.22% at 5.780 versus 5.679 bits/value."
    assumption: "Gradient-weighted head allocation calibrated on 32 WikiText-2 segments of 2,048 tokens. The queue keeps recent writes as FP8 vector pairs."
    endpoint: "Seven-task macro score and equally task-weighted generation length. Appendix B.5 charges codes, scales, 32 FP16 pivot heads and the queue."
    open: "The windowed arms use about 0.1 extra bit/value. The comparison is close in storage, not exact. Section 6 reports that dedicated inference kernels and end-to-end latency measurements are outstanding."
    contradicts: "Against STEPQuant at nominal four bits, allocation alone gains 19.48/29.84 points on 4B/9B. The smaller Table 7 gains isolate the more relevant choice between greater historical-state precision and a recent-write queue."

  - id: "arXiv:2610.29545"
    title: *pace
    date: "2026-10"
    result: "Table 1. At 5.03 resident bits/value on Qwen3.5-4B, PACE-4 scores 79.6 versus 75.2 for Q-Mamba DSQ. At 6.44 bits/value, PACE-4/8 with an INT8 buffer scores 80.8 versus 79.9 for adapted DAMP INT4. The more expensive 6.82-bit PACE buffer scores 79.1."
    assumption: "Periodic rounding, channel-aligned scales and buffered recent updates. The mixed scheme promotes selected heads to eight bits. Thinking is disabled."
    endpoint: "Five-task mean covering GSM8K, MMLU-Pro, IFEval, 32K RULER variable tracking and MATH-500. Table 1 includes buffer and scale storage."
    open: "GSM8K and MATH-500 generation is capped at 1,024 tokens. The preferred buffer changes with model size. Table 6 uses a different accounting convention and excludes the buffer."
    contradicts: "Beats the authors' DSQ implementation at equal resident bits on all four backbones. DSQ omits original Q-Mamba fine-tuning. The default mixed buffer helps on the three larger models and loses on 4B."

  - id: "HF:Jakevin/kev-d3-paper-v9.1"
    title: *kev
    date: "2026-10"
    result: "On the Qwen3.5-derived Kev-4B, the measured allocation scores 0.7859 on 766 non-MMLU transfer items versus 0.7193 for the hand allocation and 0.8316 for the reference. Backbone sizes are 1.678 and 1.679 GB for the two compressed releases."
    assumption: "A decision-model workload, binary through four-bit GPTQ candidates, option-distribution sensitivity and byte prices for the target runtime format."
    endpoint: "Transfer score, 94.5% versus 86.5% reference-score retention, and serialized model.safetensors GB."
    open: "Non-peer-reviewed working draft. I verified the numbers against the release table. The draft PDF was inaccessible. The hand recipe includes a rank-16 adapter, and backbone file size does not measure runtime cache or adapter residency."
    contradicts: "Outscores the preceding hand recipe at nearly identical backbone size. The release comparison does not isolate allocation from the adapter change."

  - id: "arXiv:2609.38166"
    title: *leap
    date: "2026-09"
    result: "Table 2, v3. On Qwen3.5-9B, per-step INT8 gives 7.1% AIME 2026 and 9.2% LiveCodeBench v6. Windowing alone restores 82.4%/60.6%. Adding compensator tokens and smoothing gives 87.9%/64.1%, matching the FP32 row."
    assumption: "Quantize once per 16-token window, retain high-precision update records, and represent state outliers with four compensator tokens."
    endpoint: "Task accuracy. Section 4.3 charges 1.19 bytes per boundary-state element including smoothing scales and compensators, plus about 8 KiB per head per layer per active request for buffered updates."
    open: "The reported 41% total-memory saving on Qwen3.5-9B assumes a checkpoint per 1K cached tokens. Boundary storage and the once-per-active-request buffer scale differently."
    contradicts: "Per-window INT8 substantially outperforms per-step BF16 on both reported tasks. ReplaySSM is the cited kernel rival and also buffers updates. Its separate high-precision checkpoint changes the resident-byte comparison."

  - id: "arXiv:2609.33923"
    title: *ram
    date: "2026-09"
    result: "Table 6. On Qwen3.8-27B, block cosine × isolated CKA gives WikiText-2 perplexity 5.991 at 12.79 GB versus 6.087 at 12.80 GB for the real-activation oracle and 6.336 at 12.58 GB for llama.cpp IQ3_M."
    assumption: "One weight type per tensor, a shared importance matrix for quantization, and a common allocator for the sensitivity signals."
    endpoint: "Serialized model GB and perplexity on 40 chunks of 2,048 tokens. The oracle comparison differs by 0.01 GB. The IQ3_M comparison differs by 0.21 GB."
    open: "Weight files exclude live cache storage. Perplexity and MMLU can rank allocation signals differently. On Qwen3.5-35B-A3B, isolated and propagated signals tie on perplexity while the isolated signal leads MMLU by 1.1 points."
    contradicts: "The real-activation oracle loses to the block-output signal on 35 of 40 chunks. The paper finds a tie against HAWQ-V2 on Qwen3-8B, so the superiority claim depends on the comparator and model."

  - id: "arXiv:2609.02029"
    title: *head
    date: "2026-09"
    result: "On Qwen3.6-27B, sampled peak device memory drops 8.59% at 112K. Full KV succeeds at 114K and runs out of memory at 115K. HeadWiseKV succeeds at 161K and runs out at 162K. At 68.95% KV retention, RULER falls 0.35 points and LoCoMo is unchanged."
    assumption: "Q4_K_M weights in the cross-model quality comparison. Static history windows are calibrated per physical attention KV head, with earlier layers' chosen windows in place. Recurrent paths stay native."
    endpoint: "Actual grouped-cache residency, sampled peak device memory, maximum successful input tokens, RULER and LoCoMo. See §§4.2–4.3."
    open: "The paper explicitly reports separate campaigns for some quality and systems controls. Those rows cannot be combined into a single matched quality–memory–speed point."
    contradicts: "Provides physical residency evidence against treating a mask over full KV as a memory saving. Comparisons with cited adaptive eviction methods do not establish a three-component ranking."

  - id: "arXiv:2608.27513"
    title: *damp
    date: "2026-08"
    result: "Table 1, v2. On Qwen3.6-35B-A3B, DAMP scores 83.82% AIME 2026 and 85.67% LiveCodeBench v6 at 9.9 bits/value. Uniform INT8 scores 18.48%/32.23% at 9.0 bits/value. FP32 scores 85.46%/86.95%."
    assumption: "An offline estimate of quantization error and decay-based persistence selects key channels to retain in FP16. The remaining channels use INT8."
    endpoint: "Task accuracy and effective state bits including scales and zero points. The v2 SGLang evaluation reports up to 19.0% lower full-model time per output token."
    open: "The uniform INT8 comparison spends 0.9 fewer bits/value. Published models are larger than Qwen3.5-2B/4B. Its peak kernel and full-model improvements are separate endpoints."
    contradicts: "Shows a large failure of uniform INT8 on long generation. PACE later matches or exceeds adapted DAMP at lower widths on some backbones and tasks under a different generation protocol."

  - id: "arXiv:2607.04244"
    title: *target
    date: "2026-07"
    result: "Table 3. At the same Qwen3.5-4B AWQ weight grid, distillation changes MMLU-Pro from 0.6557 to 0.6610, IFEval from 0.8046 to 0.8285, and GPQA-Diamond from 0.6536 to 0.6626. The BF16 scores are 0.6804, 0.8249 and 0.6798."
    assumption: "W4A16 deployment. The student trains against the original teacher while the symmetric per-group AWQ scales remain frozen. Updated weights are packed back onto the same grid."
    endpoint: "Benchmark score fractions at fixed weight representation. Table 2 separately reports target-only speedups of 2.26× at 64/128 input/output tokens and 1.98× at 8,192/256."
    open: "The reported competition speedup includes speculative decoding. The paper's local timing uses RTX 5000 Ada. Neither timing isolates the accuracy value of moving bytes into weights from KV or state."
    contradicts: "The original AWQ checkpoint misses the IFEval quality gate and its fixed-grid distilled version passes. This is a controlled weight-optimization comparison against AWQ initialization."

  - id: "arXiv:2604.12374"
    title: *nemo
    date: "2026-04"
    result: "Tables 8–9. The BF16/FP8/NVFP4 deployment variants score 91.64/91.43/91.60 on 1M-token RULER. On an early checkpoint at W8A8, changing FP16 state writeback from ordinary to stochastic rounding reduces mean LiveCodeBench completion length from 30,536 to 22,159 tokens. Pass@1 changes from 73.13% to 72.63%."
    assumption: "120B-total/12B-active Mamba-attention MoE. The low-precision deployment combines selected low-bit GEMMs, FP8 KV and FP16 recurrent storage. State arithmetic runs in FP32."
    endpoint: "RULER score, averaged pass@1 and generated completion tokens. Section 4.3 also tests INT16 state with one FP32 scale per 128 values, adding 0.25 bits/value."
    open: "Final-checkpoint RULER and early-checkpoint rounding ablations are different experiments. The report gives no matched-total-byte sweep across its weight, KV and state formats."
    contradicts: "Ordinary FP16 state storage increases verbosity by up to 40% in this experiment. Stochastic rounding largely recovers completion length at the same state width. This qualifies attempts to generalize Falcon-H1's short-NLL robustness result to long Mamba generation."
```

One implementation result sets a practical limit on all payload-based comparisons. The vLLM issue cited by the joint study reports that switching attention KV to FP8 gave **1.00× capacity at short context and 1.84× at 32K** in the tested hybrid configuration. The shared page size was pinned by the higher-precision Mamba state. This is version-specific serving evidence. It explains how identical nominal bits can yield different usable capacity even after quantizer buffers have been counted. [vLLM issue and capacity measurements](https://github.com/vllm-project/vllm/issues/55196)

The main rival checks used the original Q-Mamba publication, the original KIVI residual-cache description, ReplaySSM’s dual-checkpoint design, and the split-prefill retrieval study accepted to Findings of EMNLP 2026. I checked public paper tables, limitations, and available implementation descriptions. I did not independently reproduce the experiments. [Q-Mamba](https://aclanthology.org/2025.findings-acl.551/) · [KIVI](https://arxiv.org/abs/2402.02750) · [ReplaySSM](https://arxiv.org/abs/2610.13778) · [Split-prefill study](https://arxiv.org/abs/2609.04434) · [HybridGDN-FLA codecs](https://github.com/ckpassenger/hybrid-gdn-fla) · [NVIDIA deployment recipe](https://github.com/NVIDIA-NeMo/Nemotron/blob/main/docs/nemotron/super3/quantization.md)
**Twelve new papers met the survey criteria.** The closest joint weight-and-KV study selected configurations using memory and task scores at 10K tokens. Its 128K experiment measured peak memory, and the authors explicitly left 128K task accuracy open. The clearest length-dependent pruning comparison came from LeanK. At 70% key-channel pruning on Llama-3.1-8B, LeanK and ThinK scored 88.8 and 37.5 on RULER at 16K, then 73.2 and 40.0 at 128K. On Qwen2.5, LeanK trained separate masks on either side of the 32K YaRN boundary. [KV Pareto, §§6.1–6.3 and Limitations](https://arxiv.org/html/2512.01953) · [LeanK, §4.1 and Table 3](https://arxiv.org/html/2508.02215)

**The closest evidence on axis coupling comes from controlled comparisons.** At 2.5 average cache bits on Qwen3-8B, RateQuant’s calibrated allocator scored 73.12 perplexity with a joint K/V distortion model and 14.9 when it modeled K and V separately. On the weight side, CASA’s cross-layer refinement improved both perplexity and zero-shot accuracy at 2.75 bits per weight, but at 3 bits the two endpoints moved in opposite directions. I found no verified study that jointly searched per-linear weight bits, per-layer KV bits and group sizes, and ThinK pruning, then compared against both grid and knapsack at matched total bytes across 16K–128K. [RateQuant, Tables 6–7](https://arxiv.org/html/2605.06675) · [CASA, Table 2](https://arxiv.org/html/2609.25916)

```searches
searches:
  - query: "mixed precision quantization LLM bit allocation Bayesian evolutionary integer programming zeroth order"
    where: "arXiv, ACL Anthology, ICML proceedings"
    hits: ["arXiv:2607.23047 MixQuant", "arXiv:2605.18475 GAMMA", "arXiv:2602.22268 AutoQRA", "arXiv:2509.12019 AMQ"]
    open: "AutoQRA searches weight bits and adapter ranks. AMQ, GAMMA and MixQuant allocate weight precision. Their budgets and evaluation costs differ."
  - query: "LLM mixed precision weight KV cache joint bit allocation Fisher Hessian rate distortion"
    where: "arXiv and cited comparisons"
    hits: ["arXiv:2611.35589 Closed-Form Fisher-Guided Compression-Rate Allocation", "arXiv:2609.25916 Beyond Scalar Sensitivity", "arXiv:2605.06675 RateQuant", "arXiv:2512.01953 KV Pareto"]
    open: "The Fisher and Hessian studies quantify weight sensitivity. RateQuant quantifies cache sensitivity. KV Pareto varies both resources but does not estimate their joint curvature."
  - query: "per layer KV cache bit allocation context length mixed precision KVTuner KVmix long context"
    where: "arXiv, OpenReview, ICLR proceedings, AAAI"
    hits: ["arXiv:2611.10096 CoMixKV", "OpenReview:yjr2jX41qO ChanMix", "arXiv:2605.06675 RateQuant"]
    open: "A length sweep can measure task accuracy, memory capacity, or calibration transfer. Only the first directly measures task-quality transfer, and even that does not identify the optimal bit map at each length."
  - query: "KV cache channel pruning key dimensions long context ThinK comparison"
    where: "arXiv, EMNLP, AAAI, authors' repositories"
    hits: ["arXiv:2508.15212 SparK", "arXiv:2508.02215 LeanK"]
    open: "Both compare directly with ThinK. Equal key-channel pruning ratios do not alone establish equal total resident bytes."
  - query: '"bandit" OR "zeroth-order" LLM bit-width allocation mixed precision'
    where: "Web search of arXiv and venue records, with separate searches for each term"
    hits: []
    open: "No verified in-window bandit or zeroth-order optimizer for the joint allocation. A retrieved in-vehicle LLM paper uses greedy bit allocation and zeroth-order fine-tuning."
  - query: "after:2026-11-26 before:2026-12-09 mixed precision allocation KV cache length joint quantization pruning layer bit-width"
    where: "Web search of arXiv and venue records"
    hits: []
    open: "No additional verified first release in this interval. MixQuant revised its July preprint on December 1."

refs:
  - {id: "arXiv:2611.35589", title: &fisher "Closed-Form Fisher-Guided Compression-Rate Allocation for Large Language Models", url: "https://arxiv.org/html/2611.35589", checked: "2026-12-08"}
  - {id: "arXiv:2611.10096", title: &comix "Coordinated Mixed-Precision KV Cache Quantization for Efficient LLM-based Multi-agent Systems", url: "https://arxiv.org/html/2611.10096", checked: "2026-12-08"}
  - {id: "arXiv:2609.25916", title: &casa "Beyond Scalar Sensitivity: Activation-Aware Mixed-Precision LLM Quantization with Cross-Layer Refinement", url: "https://arxiv.org/html/2609.25916", checked: "2026-12-08"}
  - {id: "arXiv:2607.23047", title: &mix "MixQuant: Adaptive Mixed-Precision Quantization for Large Language Models", url: "https://arxiv.org/html/2607.23047", checked: "2026-12-08"}
  - {id: "arXiv:2605.18475", title: &gamma "GAMMA: Global Bit Allocation for Mixed-Precision Models under Arbitrary Budgets", url: "https://arxiv.org/html/2605.18475", checked: "2026-12-08"}
  - {id: "OpenReview:yjr2jX41qO", title: &chan "Channel-Aware Mixed-Precision Quantization for Efficient Long-Context Inference", url: "https://openreview.net/pdf?id=yjr2jX41qO", checked: "2026-12-08"}
  - {id: "arXiv:2605.06675", title: &rate "RateQuant: Optimal Mixed-Precision KV Cache Quantization via Rate-Distortion Theory", url: "https://arxiv.org/html/2605.06675", checked: "2026-12-08"}
  - {id: "arXiv:2602.22268", title: &auto "AutoQRA: Joint Optimization of Mixed-Precision Quantization and Low-rank Adapters for Efficient LLM Fine-Tuning", url: "https://arxiv.org/html/2602.22268", checked: "2026-12-08"}
  - {id: "arXiv:2512.01953", title: &pareto "KV Pareto: Systems-Level Optimization of KV Cache and Model Compression for Long Context Inference", url: "https://arxiv.org/html/2512.01953", checked: "2026-12-08"}
  - {id: "arXiv:2509.12019", title: &amq "AMQ: Enabling AutoML for Mixed-precision Weight-Only Quantization of Large Language Models", url: "https://arxiv.org/html/2509.12019", checked: "2026-12-08"}
  - {id: "arXiv:2508.15212", title: &spark "SparK: Query-Aware Unstructured Sparsity with Recoverable KV Cache Channel Pruning", url: "https://arxiv.org/html/2508.15212", checked: "2026-12-08"}
  - {id: "arXiv:2508.02215", title: &lean "LeanK: Learnable K Cache Channel Pruning for Efficient Decoding", url: "https://arxiv.org/html/2508.02215", checked: "2026-12-08"}

papers:
  - id: "arXiv:2611.35589"
    title: *fisher
    date: "2026-11"
    result: "Table 3. On LLaMA-3-8B at 3 average weight bits, uniform GPTQ scored 402 PPL. The HAWQ-style knapsack using Fisher trace times measured layer quantization error scored 19.34 ± 0.38 PPL and gained 10.8 zero-shot accuracy points."
    assumption: "A local second-order loss approximation and a block-diagonal Fisher treat cross-layer terms as negligible. The headline quantization result uses measured quantization error as well as Fisher sensitivity."
    endpoint: "WikiText-2 perplexity and seven-task zero-shot accuracy at a specified average weight precision."
    open: "Every tested 2-bit allocation failed. On LLaMA-2, integer rounding produced identical bit maps for several rules. There is no KV allocation in Table 3."
    contradicts: "The measured-error knapsack beats the smoother Fisher rules for GPTQ. Bolaco is a cited Bayesian rival for low-rank allocation. Its search-cost comparison does not establish superiority over Bayesian search for KV bits."

  - id: "arXiv:2611.10096"
    title: *comix
    date: "2026-11"
    result: "At a 3-bit average cache target on Gemma-4-31B-it, CoMixKV scored 68.35% across four benchmarks versus 67.76% for TurboQuant, a 0.59-point gain. On Qwen3-32B the authors report 32.08% lower peak cache memory and 1.38× speed relative to FullKV."
    assumption: "Several agent caches reside in memory simultaneously. Recent Q/K/V observations score future blocks. Paired low/high-width exchanges preserve the byte envelope, including scales, offsets, and native-precision recent states."
    endpoint: "Mean task accuracy in percent. The memory and speed measurements use a different backbone and comparator."
    open: "Section 4 states that the error bound holds for the observed window. Earlier sealed blocks keep their original width. Transfer of the score to future blocks is an assumption. The reproducibility statement promises code upon acceptance."
    contradicts: "Beats TurboQuant in the named Gemma comparison. This comparison does not isolate how much of the gain comes from coordinating agents versus adapting layer widths."

  - id: "arXiv:2609.25916"
    title: *casa
    date: "2026-09"
    result: "Table 2. On Qwen3-8B at 2.75 bits per weight, Q-Palette scored 13.89 PPL and 38.5% zero-shot accuracy. CASA without cross-layer refinement scored 10.60 and 51.7%. Full CASA scored 10.29 and 54.5%."
    assumption: "Stage 1 uses a Kronecker-factored Hessian approximation. Stage 2 ranks cross-layer edits and evaluates candidate updates using end-to-end loss."
    endpoint: "Perplexity and mean zero-shot accuracy, at matched average weight bits."
    open: "At 3.0 bits on the same model, refinement moved PPL from 9.41 to 9.46 while accuracy rose from 60.2% to 61.5%. The authors also report that inserting cross-terms directly into one knapsack objective failed to improve meaningfully."
    contradicts: "Directly challenges the adequacy of Q-Palette's scalar sensitivity in the low-bit regime. The large improvement over Q-Palette includes both the better within-module estimate and the subsequent local search."

  - id: "arXiv:2607.23047"
    title: *mix
    date: "2026-07"
    result: "On Llama-3.2-3B at the paper's 1.25 GB weight budget, MixQuant reached 55.6% mean accuracy versus 48.5% for the best AWQ baseline. PPL fell from 12.43 to 10.70. With GPTQ the corresponding accuracy scores were 54.0% and 46.0%."
    assumption: "Scores average each layer's distortion over sampled upstream weight precisions. The method also calibrates quantizer parameters on selected plans and penalizes assignments concentrated at the minimum width."
    endpoint: "Task-average accuracy, PPL, and weight-storage budget in GB. Here 'context' means upstream bit assignments."
    open: "The headline gain combines three changes. Table 5 finds comparable results for greedy and integer allocation on the authors' scores. The experiments do not measure token-length transfer."
    contradicts: "The measured upstream dependence challenges layer rankings obtained only with full-precision inputs. LIM and CoopQ were weaker than several full-precision-input baselines in the expanded 3–8-bit choice set."

  - id: "arXiv:2605.18475"
    title: *gamma
    date: "2026-05"
    result: "Table 1. GAMMA beat AMQ by 7.00 mean accuracy points at 3.0 average weight bits and 4.66 points at 2.5 bits on Qwen3-8B. On Llama-3.1-8B-Instruct at 3 bits the scores were 78.31% and 76.68%."
    assumption: "Teacher-forced hidden-state reconstruction learns module preferences with an augmented Lagrangian. An integer program projects those preferences to a discrete budget. The preferences are reused across budgets."
    endpoint: "Six-task mean zero-shot accuracy at a target average weight bit width."
    open: "Figure 4 reports 0.9755 cosine similarity between allocations at 2.5 and 3.0 bits. Stability across those weight budgets leaves stability across prompt lengths and changing cache footprints unverified."
    contradicts: "Directly beats the search-based AMQ comparator on the reported budgets. The study does not attribute that difference solely to integer programming because the two methods also use different scoring procedures."

  - id: "OpenReview:yjr2jX41qO"
    title: *chan
    date: "2026-04"
    result: "Table 5. On Llama-3.1, the 2-bit base scored 75.40 on RULER using 15.78% of vanilla KV size. Outlier handling alone reached 81.13 at the same size. Adding retrieval-channel protection reached 82.16 at 19.45% of vanilla KV size. Vanilla scored 84.47."
    assumption: "Retrieval-sensitive and outlier channels can be identified and treated separately. The implementation uses custom Triton kernels. Date is the ICLR proceedings month."
    endpoint: "RULER score and relative cache size. Figure 5 separately measures the maximum context that fits at batch size one."
    open: "On Llama-3.1 GSM8K, ChanMix scored 73.54 versus 74.75 for KIVI. The authors flag possible long-prefill issues in the KIVI implementation used for the systems comparison."
    contradicts: "The same-size outlier ablation shows a gain without increasing average cache storage. The full retrieval-channel comparison spends more bytes, limiting what it establishes about allocation alone."

  - id: "arXiv:2605.06675"
    title: *rate
    date: "2026-04"
    result: "Tables 6–7. Qwen3-8B, KIVI, 2.5 average cache bits: uniform baseline 49.32 PPL, transferred TurboQuant distortion curve about 87.0, calibrated joint K/V model 73.12, separate calibrated K/V allocation 14.9. The final average split was 2.85 key bits and 2.15 value bits."
    assumption: "A quantizer-specific exponential distortion curve and gradient-based head sensitivity support reverse waterfilling. Sensitivity calibration used 16 sequences of 512 tokens. Date follows the April 22 v1 submission record."
    endpoint: "WikiText-2 perplexity at matched nominal cache bits. Sensitivity calibration took about 1.6 seconds on one H200."
    open: "Calibration alone still lost to the uniform baseline in this ablation. I could not verify matched-total-byte downstream accuracy through 128K for the reported K/V split."
    contradicts: "Table 7 reports 35.73 PPL for KVTuner and 38.41 for KVmix. Both are the authors' matched-bit reimplementations on KIVI. Table 33 also qualifies a universal key-heavy split: at 2.5 bits, QuaRot's fitted split was nearly even at 2.52/2.48."

  - id: "arXiv:2602.22268"
    title: *auto
    date: "2026-02"
    result: "Table 1. On Qwen2.5-7B, the ≤4-bit AutoQRA run reached 71.35% mean accuracy at 3.71 average weight bits and 11.95 GB. AMQ+LoRA reached 70.71% at 14.90 GB. FP16 LoRA reached 71.33% at 20.20 GB."
    assumption: "Layer weight bits and LoRA ranks are co-selected during fine-tuning. Multi-fidelity evolutionary search precedes local trust-region Bayesian optimization. The released implementation specifies a Matérn-5/2 Gaussian process and expected improvement."
    endpoint: "Post-fine-tuning task-average accuracy and reported memory footprint in GB."
    open: "These runs have different realized memory footprints. The measurements include adaptation through training, and the main comparison combines evolutionary and Bayesian stages."
    contradicts: "Outperforms the sequential AMQ+LoRA and AMQ+AdaLoRA pipelines on this backbone. It supplies no head-to-head between Bayesian and evolutionary search for inference-only KV allocation."

  - id: "arXiv:2512.01953"
    title: *pareto
    date: "2025-12"
    result: "Figure 2 measures total memory at 10K context. The selected configurations saved 68–78% of memory with a reported 1–3% drop on the two selection tasks. With 4-bit AWQ weights, Qwen2.5-3B selected K4/V4 and Qwen2.5-7B selected K8/V8."
    assumption: "Search covers a finite grid of weight and cache formats, cache granularities, and chunked prefill. Peak memory depends on prefill chunking and attention implementation. Task scores inform frontier selection."
    endpoint: "Peak total inference memory and long-context QA scores at selection. Figure 4 measures peak memory at 10K and 128K."
    open: "Section 6 explicitly leaves task degradation at 128K and beyond for future work. Table 1 also shows a transfer cost: Qwen2.5-7B GSM8K fell from 77.48 to 71.72 for its selected configuration."
    contradicts: "Qualifies a model-independent K/V choice and a monotonic reading of bit width: §6.1 reports an AWQ case where K4/V4 beat K8/V4 on HotpotQA. The proposed K-smoothing explanation for a Qasper improvement remains untested."

  - id: "arXiv:2509.12019"
    title: *amq
    date: "2025-09"
    result: "Table 10. On Llama-2-7B at 2.5 average bits, 100, 200 and 400 search iterations took 2, 5 and 21 hours and yielded C4 validation PPL of 12.34, 12.37 and 12.32. At 3 bits the corresponding PPLs were 9.10, 9.03 and 9.06."
    assumption: "AMQ prunes the search space using prior knowledge, uses a quantization proxy and a learned quality predictor, and runs NSGA-II over weight allocations."
    endpoint: "Reported search hours and C4 validation perplexity. Separately, Table 1 reports that the 3.5-bit 70B model retained 99.18% of FP16 mean zero-shot performance."
    open: "More iterations did not monotonically improve validation PPL. Iteration counts and elapsed time do not give an equal-full-document-evaluation comparison."
    contradicts: "AMQ reports better results than BitStack across the tested settings. GAMMA subsequently beat AMQ at matched nominal weight-bit budgets on Qwen3-8B."

  - id: "arXiv:2508.15212"
    title: *spark
    date: "2025-08"
    result: "Table 6. On Llama-3-8B-Instruct with SnapKV, LongBench averaged 43.21. Adding 80% key-channel pruning gave 42.09 with SparK and 13.99 with ThinK. At 50% pruning the corresponding scores were 43.13 and 40.06."
    assumption: "SparK uses query-aware unstructured channel pruning and reconstructs contributions during attention. The comparison fixes the eviction method and nominal key-channel pruning ratio."
    endpoint: "Mean LongBench task score in points. The pruning percentage applies to key channels."
    open: "The relative advantage grows sharply with the pruning ratio. Those rows do not establish equal packed bytes or equal reconstruction latency. The repository exposes both recovery and grouping settings."
    contradicts: "Directly beats ThinK at both reported ratios. The 80% result identifies a failure regime for ThinK with SnapKV. It is outside the narrower operating conditions of ThinK's original headline result."

  - id: "arXiv:2508.02215"
    title: *lean
    date: "2025-08"
    result: "Table 3. On Llama-3.1-8B at 70% K pruning, RULER scores at 16K/64K/128K were 88.8/84.1/73.2 for LeanK, 37.5/35.3/40.0 for ThinK, and 90.2/84.4/73.5 for the original model."
    assumption: "Two-stage training learns a static, hardware-aligned mask. Llama mask training sampled 16K–96K tokens. Qwen2.5 used separate masks at ≤32K and >32K because the longer regime uses YaRN."
    endpoint: "RULER task-score points at specified input lengths. The reported 1.3× speedup is for the attention computation."
    open: "The Llama result demonstrates transfer of one learned mask to 128K. The Qwen design cannot separate the effect of context length from the change in positional encoding. Neither model jointly varies weight and KV precision."
    contradicts: "Directly challenges the need for a query-specific channel mask on the tested Llama model. Table 2 also shows the task dependence: across LongBench at 70%, LeanK and ThinK scored 52.2 and 49.4, a much smaller gap than on RULER."
```

Two citation checks qualify the interpretation of these results.

- **Calibration length and deployment length.** PM-KVQ’s Table 5 found that scaling positions by four on 2,048 calibration tokens improved AIME pass@1 by 1.66 points and approached calibration on 8,192 tokens. Scaling by sixteen could hurt. This measures calibration transfer for long generated reasoning. It does not report which individual layers should change bits between 16K and 128K input prompts. [PM-KVQ, §4.4 and Table 5](https://arxiv.org/html/2505.18610)
- **Which side of the cache gets more bits.** *Quantize What Counts* argues for higher key precision. A subsequent ICLR submission reports a counterexample: on Mistral-7B with scales computed as the cache fills, K2/V4 beat uniform 3-bit by 0.16 nats at equal modeled cost. The submission also reports that changing when scales become available can reverse the sensitivity ordering. I verified the mirrored abstract and the OpenReview identifier. Browser verification prevented checking the primary PDF, so this result is outside the twelve-paper count. [ACL Findings paper](https://aclanthology.org/2026.findings-acl.1314/) · [Submission abstract and reviews](https://acceptodds.com/papers/iclr2027-54049) · [OpenReview record](https://openreview.net/forum?id=Ha1JYBbjAn)

The code check was read-only. SparK exposes separate ThinK and SparK comparison paths, ChanMix provides RULER evaluation instructions, and AutoQRA documents its evolutionary and Bayesian stages. All numerical results above are author-reported. [SparK repository](https://github.com/Xnhyacinth/SparK) · [ChanMix repository](https://github.com/cxiliao/ChanMix) · [AutoQRA repository](https://github.com/harrysyz99/autoqra/blob/main/README.md)
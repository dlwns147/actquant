**16 papers are new to the map.** Three findings matter for interpreting their results.

- **The cost of recurrent quantization depends on how often the model writes the rounded state back.** ReplaySSM found that a shared NVFP4 checkpoint stayed within 0.3 points of FP32 on RULER at 128K input tokens across four hybrids. On long *outputs*, the same design lost up to 28.2 points on GPQA-Diamond in the longest reference-generation quartile of Nemotron-3-Super. Separating read precision from recurrent-update precision brought 41 of 48 model/task/length bins within the FP32 interval. [ReplaySSM, Appendix E.4, Table 13 and Figure 14](https://arxiv.org/html/2610.13778)
- **A direct joint KV/state study exists, with an important memory-accounting qualification.** On Qwen3.5-4B, KV4 plus a 6-bit state and error feedback used 13.6 MB of paged cache versus 41.9 MB BF16 at 512 tokens. The active request also held a 16-bit residual per state element. The authors measured GSM8K for this configuration. Their stronger 8-bit-state configuration reached 100% single-needle retrieval at 4K and 16K, but its joint GSM8K cell was unmeasured. [Joint KV-Cache and Recurrent-State Quantization, §§6.3, 8](https://arxiv.org/html/2611.38968)
- **Hybrid retrieval has at least three experimentally distinguishable operations.** An attention cache can supply the exact value, a recurrent block can determine which key the attention reader queries, and some hybrids can still consult recurrent memory after their last attention layer. The evidence comes from three different interventions: resetting a cache, transplanting the representation that constructs the query, and writing a counterfactual fact into late recurrent memory. This explains why the papers’ strongest claims appear to disagree. [Cache resets and swaps](https://aclanthology.org/2026.findings-emnlp.2061/) · [Query transplants, Table 5](https://arxiv.org/html/2611.01909) · [Post-attention memory writes](https://arxiv.org/html/2609.32942)

The records below use first arXiv posting month, or proceedings month for the two July 2025 papers. Results are author-reported. I checked primary papers and the linked code repositories where indicated, without executing code. I found no verified trial in this set comparing joint **weight bits, KV bits/groups, recurrent-state bits and key-channel pruning** against both grid and knapsack at equal total resident memory.

```searches
searches:
  - query: "2026 linear attention recurrent state quantization Gated DeltaNet Qwen3-Next state quantization mixed precision arxiv"
    where: "Web search, followed by arXiv full text and author code"
    hits: ["arXiv:2612.02307 Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual", "arXiv:2611.38968 Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs", "arXiv:2609.38166 LeapQuant", "arXiv:2609.38169 STEPQuant", "arXiv:2608.27513 DAMP"]
    open: "Papers count different objects: persistent state, active-request buffers, paged cache or total serving memory. Their compression factors cannot be directly ranked."

  - query: "December 2026 StateQuant recurrent state quantization across families arxiv PACE ReplaySSM mixed precision weights hybrid Falcon-H1 Nemotron-H quantization"
    where: "Author repository, arXiv and NVIDIA research"
    hits: ["arXiv:2610.13778 ReplaySSM", "arXiv:2610.29545 PACE"]
    open: "Framework support for a model family does not establish that a paper evaluated that family. Only measured model results are recorded below."

  - query: "PACE low bit recurrent state quantization PACE DeltaNet arxiv cache precision"
    where: "arXiv, including PACE Table 2 and cited state-quantization competitors"
    hits: ["arXiv:2610.29545 PACE", "arXiv:2610.15709 Preserving Updates in Low-Bit Recurrent State Quantization"]
    open: "The relative ranking of head and channel allocation changes with checkpoint and endpoint."

  - query: "site:arxiv.org hybrid recurrent state quantization December 2026 December 1 2 3 4 7 state GDN quantization drift"
    where: "arXiv, followed through the direct STEPQuant comparison"
    hits: ["arXiv:2610.39931 Low-Bit GDN Recurrent-State Quantization"]
    open: "The global allocation is solved by dynamic programming. The additional recent-write buffer has a separate storage cost."

  - query: "hybrid linear attention retrieval full attention layers Qwen3-Next retrieval heads ablation 2026 arxiv long context"
    where: "arXiv, ACL Anthology and OpenReview, followed through the retrieval papers' citations"
    hits: ["arXiv:2611.01909 Who Asks, Who Answers", "arXiv:2609.32942 The Key Handoff", "arXiv:2609.04434 What Attention Recalls and Recurrence Controls in Hybrid Language Models"]
    open: "The causal retrieval papers predominantly use controlled prompts. A 128K benchmark score alone cannot localize the reader or the query-building block."

  - query: "hybrid long context retrieval failure Qwen3-Next Kimi Linear 128K multi needle collisions retrieval benchmark distractors hybrid arxiv"
    where: "Web search, then Kimi Linear primary report, Table 5"
    hits: ["arXiv:2510.26692 Kimi Linear"]
    open: "The matched-training comparison measures whole architectures. It does not attribute a retrieval failure to state rounding."

  - query: "arxiv 2026 weight quantization hybrid language models Mamba Nemotron Qwen GPTQ AWQ weight quantization hybrid layers selective NVFP4 sensitivity Mamba mixed precision PTQ hybrid architecture"
    where: "NVIDIA technical reports, arXiv and official model releases"
    hits: ["arXiv:2606.15007 Nemotron 3 Ultra"]
    open: "The published weight-scale ablation fixes the SSM cache at FP32. I did not verify a matched weight-allocation trial for Qwen3-Next, Jamba, Zamba or RecurrentGemma."

  - query: "Mamba 2 hybrid Mamba quantization recurrent state mixed precision 2025 2026 arxiv Quamba"
    where: "ICML proceedings, ACL Findings and downstream comparisons in STEPQuant and PACE"
    hits: ["pmlr:v267/chiang25a Quamba2", "doi:10.18653/v1/2025.findings-acl.551 Q-Mamba"]
    open: "The original papers use different model sizes and evaluation protocols. Later state-only comparisons hold different tensors fixed."

refs:
  - {id: "arXiv:2612.02307", title: &t01 "Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual", url: "https://arxiv.org/html/2612.02307", checked: "2026-12-08"}
  - {id: "arXiv:2611.38968", title: &t02 "Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs", url: "https://arxiv.org/html/2611.38968", checked: "2026-12-08", code: "https://github.com/skytinstone/hybridquant"}
  - {id: "arXiv:2611.01909", title: &t03 "Who Asks, Who Answers: Linear Attention Builds the Query in Hybrid Language Models", url: "https://arxiv.org/html/2611.01909", checked: "2026-12-08", code: "https://github.com/yuang-chen/LinearQuery"}
  - {id: "arXiv:2610.39931", title: &t04 "Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows", url: "https://arxiv.org/html/2610.39931", checked: "2026-12-08"}
  - {id: "arXiv:2610.29545", title: &t05 "PACE: Periodic and Channel-Aligned Encoding of Four-Bit Recurrent States", url: "https://arxiv.org/html/2610.29545", checked: "2026-12-08"}
  - {id: "arXiv:2610.15709", title: &t06 "Preserving Updates in Low-Bit Recurrent State Quantization", url: "https://arxiv.org/html/2610.15709", checked: "2026-12-08"}
  - {id: "arXiv:2610.13778", title: &t07 "ReplaySSM: Cache SSM Inputs, Not State", url: "https://arxiv.org/html/2610.13778", checked: "2026-12-08", code: "https://github.com/Johnny-Liou/ReplaySSM"}
  - {id: "arXiv:2609.38169", title: &t08 "STEPQuant: When and Where Errors Matter in Delta-Rule Recurrent State Quantization", url: "https://arxiv.org/html/2609.38169", checked: "2026-12-08"}
  - {id: "arXiv:2609.38166", title: &t09 "LeapQuant: Efficient Linear Attention with Accurate Recurrent State Quantization", url: "https://arxiv.org/html/2609.38166", checked: "2026-12-08", code: "https://github.com/leapquant/LeapQuant"}
  - {id: "arXiv:2609.32942", title: &t10 "The Key Handoff: Retrieval in Hybrid Language Models", url: "https://arxiv.org/html/2609.32942", checked: "2026-12-08"}
  - {id: "arXiv:2609.04434", title: &t11 "What Attention Recalls and Recurrence Controls in Hybrid Language Models", url: "https://aclanthology.org/2026.findings-emnlp.2061/", checked: "2026-12-08"}
  - {id: "arXiv:2608.27513", title: &t12 "DAMP: Decay-Aware Mixed-Precision Recurrent-State Quantization", url: "https://arxiv.org/html/2608.27513", checked: "2026-12-08"}
  - {id: "arXiv:2606.15007", title: &t13 "Nemotron 3 Ultra: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning", url: "https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Ultra-Technical-Report.pdf", checked: "2026-12-08"}
  - {id: "arXiv:2510.26692", title: &t14 "Kimi Linear: An Expressive, Efficient Attention Architecture", url: "https://arxiv.org/html/2510.26692", checked: "2026-12-08"}
  - {id: "doi:10.18653/v1/2025.findings-acl.551", title: &t15 "Q-Mamba: Towards more efficient Mamba models via post-training quantization", url: "https://aclanthology.org/2025.findings-acl.551/", checked: "2026-12-08"}
  - {id: "pmlr:v267/chiang25a", title: &t16 "Quamba2: A Robust and Scalable Post-training Quantization Framework for Selective State Space Models", url: "https://proceedings.mlr.press/v267/chiang25a.html", checked: "2026-12-08"}

papers:
  - id: "arXiv:2612.02307"
    title: *t01
    date: "2026-12"
    result: "On Qwen3.5-2B at batch 8, INT8 coefficients gave 9.17× persistent-state compression versus dense FP32, counting bases and scales. At 4K, Spectral and Plane trailed dense RULER by 0.09 and 0.26 points. When the compressed recurrence also processed the question, their first answer token changed on 478/4,000 and 1,107/4,000 prompts respectively."
    assumption: "A value basis fitted on separate FineWeb documents can be shared across layers and requests. A request-specific low-rank residual handles new directions."
    endpoint: "Persistent recurrent bytes, RULER and LongBench score points, and paired first-token identity. See §5 and §5.1."
    open: "Only two Qwen checkpoints, 4K prompts and predominantly short outputs. At batch 64, Plane saved 9.49× in persistent state but 5.72× when workspaces and graph buffers entered the recurrent-memory upper bound."
    contradicts: "No established quality win over PACE-4 or STEPQuant. The PACE footprint was estimated, and the STEPQuant comparison covered 130 RULER prompts. A fully adaptive control also scored slightly higher on RULER."

  - id: "arXiv:2611.38968"
    title: *t02
    date: "2026-11"
    result: "On Qwen3.5-4B, quantizing only KV to 4 bits cost 0.001 nats per token, versus 0.825 for a 4-bit recurrent state. Yet 4-bit state retained needle accuracy of 0.96/1.00 at 4K/16K. On 0.8B, 2-bit KV cut those retrieval scores to 0.32/0.54 from 1.00/1.00. On 4B, KV4/S6 with error feedback scored 0.555 versus BF16 0.600 on GSM8K; it lost 35 previously correct items and gained 26."
    assumption: "Simulated uniform asymmetric group quantization at store time, with a per-request residual when error feedback is enabled. Four Qwen3.5 sizes and one Falcon-H1 control."
    endpoint: "Decode negative log-likelihood in nats per token, six-character needle recovery at five depths, 200 GSM8K problems, and paged-cache MB. Table 1 and §§6.3–6.5, 7–8."
    open: "GSM8K used one sampling seed. Its joint KV4/S8 cell was unmeasured. Most language-model loss runs covered 256 decode tokens. The unusually fragile 2B checkpoint and the concentration of sensitivity in the first GDN layer remain unexplained."
    contradicts: "Qualifies a layer-level extrapolation from DAMP. Decay half-life did not rank layers by sensitivity here; DAMP measures channel risk using both error and retention. The Falcon-H1 control also prevents treating the observed 4-bit GDN penalty as universal to Mamba-2."

  - id: "arXiv:2611.01909"
    title: *t03
    date: "2026-11"
    result: "Transplanting the final-position representation built by a recurrent Address block redirected retrieval to the donor value in 0.97–0.99 of cases in the headline experiments. Replacing Granite's Address computation with Qwen's restored 0.92–0.94 retrieval accuracy without weight updates. Table 5 gives model- and template-specific results."
    assumption: "Paired prompts have distinct queried keys and a known donor answer. Interventions can isolate the block output at the final prompt position."
    endpoint: "Fraction of donor answers, fraction correct after removal or transplant, and attention mass on the donor entry. Table 5 and Appendix D."
    open: "Necessity varied by model. Removing the designated Address block from Qwen3.5-9B left accuracy at 1.00 on two templates even though transplanting it redirected the answer. Larger models distributed query construction across successive blocks."
    contradicts: "Qualifies the broad reading of What Attention Recalls that recurrence only conditions generation. A recurrent block causally selects the lookup target. Both papers support a softmax reader for exact lookup on their respective tasks."

  - id: "arXiv:2610.39931"
    title: *t04
    date: "2026-10"
    result: "At nominal 4 bits, global head-bit allocation alone beat STEPQuant by 19.48 points on Qwen3.5-4B and 29.84 on 9B across seven evaluations. Adding an eight-write buffer raised the gains to 38.39 and 41.21 points. On 4B, the fraction hitting the 100K output cap fell from 36.66% with STEPQuant to 4.61% with allocation plus buffer."
    assumption: "Candidate head residuals and gradients of future prediction loss can be estimated on calibration trajectories. Dynamic programming allocates head precisions under a model-wide recurrent-state budget."
    endpoint: "Seven-task macro accuracy in percentage points, generated tokens, termination cause and state storage. §§5.2–5.3 and Appendices B and D."
    open: "The buffer adds FP8 vector pairs. The allocation-only comparison isolates the search result; §5.3 separately compares buffer spending with raising state precision at similar storage. Dedicated serving kernels and the cause of repetitive output remain open."
    contradicts: "Directly beats the paper's STEPQuant implementation on these two checkpoints. This is evidence about the state sensitivity score and allocation granularity. The allocator itself uses dynamic programming and supplies no result against knapsack on joint weights, KV and pruning."

  - id: "arXiv:2610.29545"
    title: *t05
    date: "2026-10"
    result: "At 6.44 resident bits per state value, PACE head allocation with key-axis groups scored 81.52 on Qwen3.5-4B IFEval versus 79.48 for DAMP INT4 channel protection. On 27B the ordering reversed, 78.00 versus 79.85. On 4B, 32K WikiText-103 perplexity was 7.687 versus 8.003. Across the first 512 tokens, increasing the rounding period reduced median relative state error at every measured position."
    assumption: "Updates between rounds fit in a decode buffer. Scale groups lie within value columns; selected long-retention heads receive eight bits."
    endpoint: "Resident bits including the buffer, IFEval score, 32K perplexity, and median relative Frobenius state error versus token position. Table 2 and §§7.3–7.5."
    open: "The accuracy intervals overlap in the cited IFEval comparison. The drift trace covers 512 tokens; the 32K figure measures perplexity. The timed kernel uses a uniform INT4 state."
    contradicts: "PACE-4 beat the Q-Mamba DSQ adaptation on all four backbones at equal resident bits. DAMP channel protection still had the higher 27B IFEval point estimate."

  - id: "arXiv:2610.15709"
    title: *t06
    date: "2026-10"
    result: "Across Gated DeltaNet, GLA, Mamba2 and RetNet, a low-rank buffer for small writes plus bounded directional rounding reduced state memory 4.7–5.3× and accelerated decoding by up to 1.9× versus FP32. Correcting a rounded update that moved opposite its intended direction could improve quality while increasing that step's rounding error."
    assumption: "Repeated small writes can round away coherently. Their outer-product structure supports a compact buffer; refitting the quantization grid can reverse individual update directions."
    endpoint: "State bytes, decode speed relative to FP32 and model quality under interventions on lost and reversed updates. §§2.2, 4–6."
    open: "The authors kept weights and activations at original precision and explicitly left softmax/recurrent hybrids outside the evaluated model set."
    contradicts: "Its rounding intervention is a counterexample to ranking methods solely by one-step state error. Q-Mamba's separate scales and DAMP's protected channels are cited rivals; no equal-total-memory hybrid comparison with either was verified."

  - id: "arXiv:2610.13778"
    title: *t07
    date: "2026-10"
    result: "At batch 256, replaying buffered inputs accelerated standard decoding 1.20–1.47× over tuned vLLM across four Nemotron-3 and Qwen3.5 hybrids. Shared NVFP4 with stochastic rounding changed RULER-128K by −0.3 to +0.1 points. The longest FP32-length quartile on Nemotron-3-Super GPQA-Diamond lost up to 28.2 points with that shared checkpoint."
    assumption: "Periodic checkpoints permit replay. A low-precision copy can answer reads while a separate, higher-precision checkpoint propagates the recurrence. Generation-length bins are defined by an independent FP32 run."
    endpoint: "Serving throughput at fixed batch, RULER score at 128K input, reasoning accuracy by reference output-length quartile, and truncation. Appendix E.4.6–E.4.7, Table 13 and Figure 14."
    open: "Separate checkpoints and the replay ring consume storage. Benchmark difficulty also rises across output-length bins; the within-bin gap to FP32 is the relevant comparison."
    contradicts: "The direct rival is a shared low-precision checkpoint with the same replay scheme. Its near-perfect 128K retrieval result failed to predict long-generation accuracy. LeapQuant also buffers writes, but uses a different boundary-state representation."

  - id: "arXiv:2609.38169"
    title: *t08
    date: "2026-09"
    result: "On Mamba2-2.7B WikiText-2, FP32 perplexity was 9.062. STEPQuant reached 9.072 at 6.42 bits/value and 9.266 at 4.60. Q-Mamba reached 9.526 at 6.375 and 14.82 at 4.375; uniform INT4 reached 272.7 at 4.125. On three shared KDA reasoning/code tasks, STEPQuant retained 100.51% of its FP32 mean at 6.30 bits and 92.91% at 4.30."
    assumption: "Memory lifetime and error magnitude identify sensitive state components. Joint key-row/value-column scaling can account for differences in how row errors reach the output."
    endpoint: "WikiText-2 perplexity, effective bits including metadata, and task accuracy normalized to each study's FP32 baseline. Tables G15 and H16, Appendix I."
    open: "The cited DAMP result of 100.99% retention at 9.9 bits comes from another evaluation protocol. Four-bit gaps persist on difficult long reasoning, especially sparse MoEs."
    contradicts: "The Mamba2 rerun directly outperforms Q-Mamba's state quantizer at nearby effective widths. GGA later outperforms STEPQuant on Qwen3.5-4B/9B. Neither comparison establishes an architecture-independent ordering."

  - id: "arXiv:2609.38166"
    title: *t09
    date: "2026-09"
    result: "Across 12 model/task pairs, LeapQuant averaged 84.4% at both nominal 8 and 6 bits versus 84.0% for FP32; at 4 bits it averaged 78.3%. On Qwen3.5-9B, the INT8 ablation recovered AIME from 7.1% to 82.4% by rounding once per window, to 86.6% after protecting outliers, and to 87.9% after smoothing."
    assumption: "High-precision buffered updates supply exact within-window contributions relative to the boundary checkpoint. A few compensator tokens represent extreme rows and columns."
    endpoint: "Generated-answer benchmark accuracy, recurrent kernel speed and decode throughput. §§4.2–4.4, Tables 1–3, Appendix B.1."
    open: "The INT8 boundary state uses 1.19 bytes/element plus an active-request update buffer. Some GPU timing runs use eight layers of the larger models. The 4-bit losses are greater on GLM-5.3-Flash and Qwen3.8-Flash-Next."
    contradicts: "Directly beats adapted TurboQuant at nominal 6 bits, 84.4% versus 60.1%, and at 4 bits, 78.3% versus 45.0%. These are comparisons at named state widths; buffered methods carry additional bytes."

  - id: "arXiv:2609.32942"
    title: *t10
    date: "2026-09"
    result: "Across 12 dense and hybrid models, an attention layer converted an intermediate entity key into answer evidence. In four of seven hybrids, overwriting recurrent memory after the final attention layer still redirected the answer toward the inserted fact, multiplying its odds by 1.3–2.7."
    assumption: "Paired two-hop stories make the answer reached through the bridge entity differ from the answer suggested by fact position. The competing routes can then be distinguished by intervention."
    endpoint: "Counterfactual answer odds, usable effect of the transferred key across depth, and number of hybrids with a detectable late recurrent read. Main experiments and reproducibility statement."
    open: "The effect occurred in four hybrids. Architecture and training did not settle which four. The study does not measure how often the same mechanism determines a long-document generated answer."
    contradicts: "Directly qualifies a universal interpretation of What Attention Recalls: an intact hybrid can make a key-addressed recurrent read after its last attention layer. The earlier paper's cache-reset result on exact list retrieval still stands."

  - id: "arXiv:2609.04434"
    title: *t11
    date: "2026-09"
    result: "On Falcon-H1-3B, exact KV retrieval accuracy was 1.00 with both memories, 0.00 with recurrent memory alone, and 0.64 with attention KV alone. On Falcon-H1-7B the corresponding scores were 1.00, 0.00 and 0.99. For language following on 3B, recurrence alone retained 0.79 versus 0.01 with KV alone."
    assumption: "Split-prefill resets one channel before answering. Swapping channels from two valid source prompts provides a second test with nondegenerate cache contents."
    endpoint: "Per-answer exact retrieval and instruction-following proportions with confidence intervals. Split-prefill results, state-swap demonstration and Limitations."
    open: "Resetting a jointly updated cache creates an unusual model state. The intervention establishes what the surviving channel can drive under that condition; it cannot identify every computation it contributes in the intact model."
    contradicts: "The Key Handoff and Who Asks, Who Answers delimit the task and intervention for which attention-only retrieval holds. They identify late recurrent lookup and recurrent query construction respectively."

  - id: "arXiv:2608.27513"
    title: *t12
    date: "2026-08"
    result: "At 9.9 bits per state value, the matched-budget GDN ablation scored 83.82 on AIME 2026 using decay-weighted error, 82.19 using state energy and 66.59 with random channel protection. The corresponding LiveCodeBench-v6 scores were 85.67, 85.17 and 66.88. DAMP reduced recurrent-state storage 69.1% versus FP32."
    assumption: "Calibration identifies slow-decay heads or key channels that recur across tasks. Selected channels retain FP16, with the rest stored in INT8. For GDN, decay is shared within a head, so local error supplies within-head discrimination."
    endpoint: "Matched-budget task scores, retained state bytes and SGLang serving measurements. Revised paper, Table 8 and Appendices C–F."
    open: "The gain over state energy is much smaller than the gain over random assignment. INT4 and NVFP4 variants failed to recover FP32 accuracy. Evaluation covers three released GDN/KDA checkpoints."
    contradicts: "PACE reports mixed results against a DAMP INT4 adaptation at matched bytes. The joint KV/state paper finds weak layer-level prediction from decay alone. Neither result overturns DAMP's measured channel-selector ablation."

  - id: "arXiv:2606.15007"
    title: *t13
    date: "2026-06"
    result: "On a fixed intermediate Nemotron-3-Ultra checkpoint, increasing effective weight precision from 4.85 to 5.03 bits/element raised AA-LCR from 62.25 to 64.69, while GPQA-Diamond went from 84.66 to 84.33. In the scale-selection ablation, Four-Over-Six recovered 98.50% of BF16 median accuracy at 5.03 bits/element but only 84.71% at 4.85, versus 98.32% for max scaling at 4.85."
    assumption: "A mixed per-layer recipe informed by Nemotron-3-Super sensitivity analysis transfers to Ultra. The 4.85-bit recipe extends NVFP4 to Mamba layers. The weight-scale comparison fixes activation calibration and keeps SSM cache FP32."
    endpoint: "Effective bits per weight element, repeated pass@1 task scores, and median accuracy recovery over six tasks. §4.1, Tables 13–14."
    open: "Several tensor classes change between recipes. The aggregate sweep cannot identify the causal contribution of one Mamba projection. The authors flag near-floor CritPt scores as noise-dominated."
    contradicts: "Within Table 14 the ordering of Four-Over-Six and max scaling reverses across precision recipes. The report establishes no direct contradiction with a joint state/weight method."

  - id: "arXiv:2510.26692"
    title: *t14
    date: "2025-10"
    result: "In the matched 1.4T-training-token comparison at 128K context, Kimi Linear scored 84.3 on RULER versus 81.3 for full MLA and 80.5 for GDN-H. On MRCR the scores were 29.6, 22.6 and 23.9. Kimi Linear trailed MLA on LongBench v2, 35.0 versus 36.1, and FRAMES, 58.8 versus 60.5."
    assumption: "The models share the controlled training-token budget. Kimi Linear combines Kimi Delta Attention with occasional full-attention layers. The RoPE variant is a separate architectural control."
    endpoint: "128K benchmark scores by task. Figure 1 and Table 5. These numbers belong to the controlled comparison, separate from the later 5.7T-token checkpoint."
    open: "Whole-model rankings vary across tasks. Neither recurrent-state bit width nor an individual full-attention reader is manipulated in Table 5."
    contradicts: "The matched MLA rival loses on RULER and MRCR but wins on two other tasks. A general full-attention advantage, or a general hybrid advantage, would each misstate these results."

  - id: "doi:10.18653/v1/2025.findings-acl.551"
    title: *t15
    date: "2025-07"
    result: "On Mamba2-2.7B, W8A8H4, meaning 8-bit weights, 8-bit activations and a 4-bit state cache, reduced reported memory consumption by 50% with a 2.13% average zero-shot accuracy degradation in the authors' units."
    assumption: "Separate scales along state and channel dimensions mitigate outliers. Blockwise selectivity reconstruction calibrates the quantized recurrence using a parallel-scan simulation."
    endpoint: "Model-level memory consumption and mean zero-shot accuracy. ACL Findings paper, abstract and Mamba2-2.7B W8A8H4 experiment."
    open: "The aggregate result combines three compressed tensors. It does not isolate 4-bit recurrent write-back over a long generation. I could not verify an equal-resident-byte hybrid retrieval result from this paper."
    contradicts: "STEPQuant Table H16 reports a substantial improvement over a Q-Mamba state-only adaptation on WikiText-2. That later test uses a different endpoint and does not invalidate the original joint W8A8H4 result."

  - id: "pmlr:v267/chiang25a"
    title: *t16
    date: "2025-07"
    result: "Quamba2-8B reports 1.3× prefill speed, 3× generation speed and 4× memory reduction with a 1.6% average accuracy drop in the authors' units. The framework supports W8A8, W4A8 and W4A16 on Mamba and Mamba2."
    assumption: "Offline clustering of the recurrence input and grouped treatment of B and C reduce quantization error. Weight permutations preserve the unquantized computation."
    endpoint: "Prefill and decode speed ratios, memory ratio and mean task accuracy. ICML proceedings abstract and linked software."
    open: "The published aggregate does not give an equal-memory allocation ranking over hybrid attention KV and recurrent state. I did not verify a generated-answer comparison at 16K or longer for this result."
    contradicts: "Q-Mamba is the closest contemporaneous weight/activation/state rival in this set. Its highlighted result uses 2.7B and a different precision configuration; the two headline figures do not establish a winner."
```
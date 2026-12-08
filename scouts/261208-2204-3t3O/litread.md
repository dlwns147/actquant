I found **13 papers and research reports** absent from the map. Three results bear directly on T‑4.

- **Weight precision changes the measured cost of KV precision.** On Qwen3.8-27B, uncalibrated FP8 KV added **0.13 perplexity at 32K** with BF16 weights and **0.41** with W4A4 projections. Calibrating the 32 KV scale tensors reduced the W4A4 penalty to **0.07**. Retrieval was already at ceiling at 64K. This is direct evidence of an interaction, although the paper leaves the proposed explanation about projection error untested. [Minima, §§7 and 9](https://arxiv.org/html/2609.04098v1#S7)
- **Long prompts and long generated answers expose different state failures.** ReplaySSM’s low-precision configurations finished within **0.3 percentage points** of FP32 on RULER-128K, where each answer required at most five state flushes. On Nemotron-3-Super, a shared NVFP4 state lost **28.2 points** on GPQA-Diamond in the longest FP32-answer quartile. The authors used reference-answer length to form the bins, so a quantized model that rambled could not move itself into a longer bin. [ReplaySSM, Appendix E.4.6–7](https://arxiv.org/html/2610.13778v1#A5.SS4)
- **The few full-attention layers support substantial compression, with different limits for stored prefixes and live decoding.** On Qwen3.5-2B at 32K, DCKV reduced stored request state from **387.2 to 18.2 MiB**, but peak GPU memory rose from **7,213 to 7,394 MiB** because decoding restored BF16 KV. For live KV on Qwen3.5-4B, question-guided mixed precision used **74% of uniform K4V4 resident bytes** and passed a three-point noninferiority test on the LongBench average. It missed that margin on fresh retrieval QA. [DCKV, Tables 11–12](https://arxiv.org/html/2610.36950v1#A6) · [Question-guided pages, §§5–6](https://rstation.ai/problems/kv_cache_pareto_frontier/papers/1)

The records below use first arXiv submission month, proceedings month for Q-Mamba, and the displayed report date for rStation. The two rStation reports come from the same author and benchmark project. I checked papers, tables, and available implementation documentation. All measurements are author-reported.

```searches
searches:
  - query: "Qwen3.5 hybrid KV cache quantization long context full attention layers weights mixed precision"
    where: "arXiv and rStation, followed through DCKV, KVTC, question-guided pages, and the fresh-item rerun"
    hits: ["arXiv:2610.36950 DCKV", "rStation:kv_cache_pareto_frontier/1 Question-guided 4-bit pages", "rStation:kv_cache_pareto_frontier/8 Rerunning the supplied Qwen3.5-4B KV baselines"]
    open: "Stored prefix bytes, resident decoding bytes, and peak GPU memory give different rankings. The direct hybrid tests cover different tasks and lengths."
  - query: "Qwen3.5 recurrent state quantization PACE STEPQuant ReplaySSM StateQuant; DAMP state quantization linear attention"
    where: "arXiv full text, author repositories, and StateQuant method documentation"
    hits: ["arXiv:2612.07603 Run Exact, Rest Compressed", "arXiv:2610.29545 PACE", "arXiv:2610.13778 ReplaySSM", "arXiv:2609.38169 STEPQuant", "arXiv:2609.38166 LeapQuant", "arXiv:2608.27513 DAMP"]
    open: "The experiments vary the number of writebacks, the precision of the running copy, and which buffers count toward the budget. A nominal four-bit state can have several different resident costs."
  - query: "Qwen3-Next hybrid quantization weights PTQ; Qwen3.5 Gated DeltaNet projection quantization; PACE cited work on NVFP4 W4A4"
    where: "arXiv, PACE references, and Hugging Face checkpoint documentation"
    hits: ["arXiv:2609.04098 Why Gated DeltaNet Survives 4-Bit Quantization"]
    open: "The controlled W4A4 × FP8-KV ablation is on Qwen3.8-27B. The official Qwen3-Next FP8 card attributes its benchmark numbers to the original BF16 model."
  - query: "Nemotron hybrid NVFP4 weight quantization Mamba 2; Nemotron 3 Ultra quantization ablation long context"
    where: "arXiv and NVIDIA technical reports, including the weight-budget and cache-format tables"
    hits: ["arXiv:2606.15007 Nemotron 3 Ultra", "arXiv:2601.20088 Quantization-Aware Distillation"]
    open: "Deployed recipes specify weights, KV, and SSM state together. Their reported comparisons do not vary all three independently at matched total resident bytes."
  - query: "Q-Mamba ACL 2025 Findings W4A8H4 Mamba2; Jamba 1.5 weight KV quantization long context; Quamba2 ICML"
    where: "ACL Anthology, ICML proceedings, ICLR proceedings, and arXiv"
    hits: ["ACL:2025.findings-acl.551 Q-Mamba", "arXiv:2503.22879 Quamba2 (ICML 2025 comparator)", "arXiv:2408.12570 Jamba-1.5 (older comparator)"]
    open: "I did not verify an in-window Jamba paper that isolates full-attention KV precision at long context. The Jamba-1.5 result concerns expert weights."

refs:
  - {id: "rStation:kv_cache_pareto_frontier/8", title: &fresh "Rerunning the supplied Qwen3.5-4B KV baselines on fresh items: a frontier with explicit cost premises", url: "https://rstation.ai/problems/kv_cache_pareto_frontier/papers/8", checked: "2026-12-08"}
  - {id: "arXiv:2612.07603", title: &tier "Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving", url: "https://arxiv.org/html/2612.07603v1", checked: "2026-12-08"}
  - {id: "rStation:kv_cache_pareto_frontier/1", title: &pages "Question-guided 4-bit pages over a 2-bit KV cache: a pre-registered noninferiority test on a hybrid and a dense model", url: "https://rstation.ai/problems/kv_cache_pareto_frontier/papers/1", checked: "2026-12-08"}
  - {id: "arXiv:2610.36950", title: &dckv "DCKV: Learned Transform Coding of the Prompt KV Cache in Hybrid Language Models", url: "https://arxiv.org/html/2610.36950v1", checked: "2026-12-08"}
  - {id: "arXiv:2610.29545", title: &pace "PACE: Periodic and Channel-Aligned Encoding of Four-Bit Recurrent States", url: "https://arxiv.org/html/2610.29545v1", checked: "2026-12-08"}
  - {id: "arXiv:2610.13778", title: &replay "ReplaySSM: Cache SSM Inputs, Not State", url: "https://arxiv.org/html/2610.13778v1", checked: "2026-12-08"}
  - {id: "arXiv:2609.38169", title: &step "STEPQuant: When and Where Errors Matter in Delta-Rule Recurrent State Quantization", url: "https://arxiv.org/html/2609.38169v1", checked: "2026-12-08"}
  - {id: "arXiv:2609.38166", title: &leap "LeapQuant: Efficient Linear Attention with Accurate Recurrent State Quantization", url: "https://arxiv.org/html/2609.38166v1", checked: "2026-12-08"}
  - {id: "arXiv:2609.04098", title: &minima "Why Gated DeltaNet Survives 4-Bit Quantization: NVFP4 W4A4 for the Recurrent Half of a Hybrid 27B LLM", url: "https://arxiv.org/html/2609.04098v1", checked: "2026-12-08"}
  - {id: "arXiv:2608.27513", title: &damp "DAMP: Decay-Aware Mixed-Precision Recurrent-State Quantization", url: "https://arxiv.org/abs/2608.27513v2", checked: "2026-12-08"}
  - {id: "arXiv:2606.15007", title: &ultra "Nemotron 3 Ultra: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning", url: "https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Ultra-Technical-Report.pdf", checked: "2026-12-08"}
  - {id: "arXiv:2601.20088", title: &qad "Quantization-Aware Distillation for NVFP4 Inference Accuracy Recovery", url: "https://arxiv.org/html/2601.20088v1", checked: "2026-12-08"}
  - {id: "ACL:2025.findings-acl.551", title: &qmamba "Q-Mamba: Towards more efficient Mamba models via post-training quantization", url: "https://aclanthology.org/2025.findings-acl.551/", checked: "2026-12-08"}

papers:
  - id: "rStation:kv_cache_pareto_frontier/8"
    title: *fresh
    date: "2026-12"
    result: "On fresh Qwen3.5-4B items, packed four-bit KV with 20% sparse reads scored −0.98 points versus xKV-512 on 512 SQuAD items, interval [−2.54, +0.39], and −1.30 on 384 variable-tracking items [−2.86, 0.00]. Relative to SGLang FP8 at 16K and 32K, the authors report 40–42% fewer resident bytes and 1.73× and 2.12× synthetic decode throughput."
    assumption: "The comparison matches BF16 recurrent state. The four-bit arm uses an in-place recurrent update and selects pages at every decode step. Throughput uses different synthetic timing procedures across stacks."
    endpoint: "Generated short-answer task scores, allocated resident bytes, and decode tokens/s at 4K–32K. See abstract and fresh-item comparisons in v2."
    open: "At 4K, the throughput ratio fell to 0.98×. Reading 20% covered too few pages there. Dense reads and a 51-page budget recovered the full-cache score. Long-answer reasoning and end-to-end latency were unmeasured."
    contradicts: "Qualifies a blanket throughput advantage over xKV-512. The claimed joint advantage depends on serialized execution of the comparator. Its overlap bound crosses the measured result."

  - id: "arXiv:2612.07603"
    title: *tier
    date: "2026-12"
    result: "Keeping one FP32 running state per request and storing resting checkpoints in INT8 stayed within 0.7 MATH-500 points of FP32 in all six tested settings. Rewriting Qwen3.5-9B's running state in BF16 cost about 11 points on zero-shot MATH-500. Peak serving gain was 2.2× over the best exact SGLang configuration."
    assumption: "A restored checkpoint introduces one rounding event. During generation the running state stays FP32. The restore-heavy test shared a roughly 6K-token prefix and allowed up to 16K generated tokens."
    endpoint: "Paired accuracy differences on 500 math problems, two samples/problem, and single-GPU serving throughput. Table 1 and §§5.1–5.5."
    open: "On GPQA-Diamond the estimate was −2.2 ± 1.0 points, comparable to the difference between two FP32 runs. Exact running states still incur FP32 traffic at every decode step. The implementation tested GPU-resident checkpoints."
    contradicts: "The apparent conflict with STEPQuant concerns which copy gets compressed. StateTier tests its released code on Qwen3.5-9B, but STEPQuant's headline results use different checkpoints. The paper supplies a direct within-model control for repeated versus one-time rounding."

  - id: "rStation:kv_cache_pareto_frontier/1"
    title: *pages
    date: "2026-11"
    result: "On Qwen3.5-4B's eight full-attention layers, upgrading 10% of 16-token pages over a K2V2 base gave −0.1 LongBench points versus K4V4, interval [−1.7, +1.5], at 0.74× resident bytes. On fresh SQuAD retrieval the deficit shrank from 7.8 to 0.8 points, but the uncertainty interval missed the preregistered margin."
    assumption: "The question arrives after the document. Each layer and KV head selects pages once from resident two-bit keys. A four-bit host copy remains available until selection. The noninferiority margin was three points."
    endpoint: "Held-out 10-task LongBench mean, retrieval QA scores, measured GPU allocation, and 16K request admission. Abstract and §§5.2–6, v4."
    open: "Quality used simulated quantization. The page fraction needed calibration per model. Both K4V4 and guided pages lost roughly seven code-completion points against the uncompressed control. The packed-kernel quality evidence comes from later work."
    contradicts: "Guidance beat equal-byte random pages in every tested cell, but beat question-free saliency significantly in only one of four. Cocktail's dense retriever was unavailable, so there is no head-to-head result against the closest published method."

  - id: "arXiv:2610.36950"
    title: *dckv
    date: "2026-10"
    result: "On Qwen3.5-2B at RULER-32K, DCKV used 18.2 MiB/request and beat KVTC-32× by 6.49 score points at 19.4 MiB/request. Across three benchmarks, the reported >55× compressed-token payload reduction cost at most 1.8 points."
    assumption: "A learned transform codes the prompt K and V jointly across the six attention layers. The frozen model supplies the training signal. The 9.84 MiB recurrent state stays resident. Decode restores BF16 KV."
    endpoint: "Stored bytes per compressed token, complete stored request MiB, benchmark score points, and peak GPU MiB. §5.3 and Appendix F, Tables 11–12."
    open: "DCKV adds 176.1 MiB of codec weights. At 32K, peak GPU memory rose from 7,213 to 7,394 MiB. Evidence is from one 2B checkpoint. One timing run per method on a shared node limits latency conclusions."
    contradicts: "Beats KVTC-32× at comparable stored request bytes. KVTC-16× scores 1.44 points higher on LongBench while using 32.4% more request memory. The ordering depends on the storage budget."

  - id: "arXiv:2610.29545"
    title: *pace
    date: "2026-10"
    result: "At 6.44 resident bits/state value on Qwen3.5-4B, key-axis scale groups plus head allocation gave 7.687 WikiText-103 perplexity at 32,768 tokens versus 8.003 for the adapted DAMP-INT4 control. IFEval scores were 81.52 versus 79.48 on 4B, but 78.00 versus 79.85 on 27B."
    assumption: "The reported operating point flushes every eight decoded tokens, counts the INT8 decode buffer, shares a scale within a value column, and promotes selected persistent heads to eight bits."
    endpoint: "Resident bits/value, 32K perplexity, and strict prompt-level IFEval accuracy. Table 2. Figure 5 separately measures median relative state error against token position."
    open: "The direct state-drift plot covers only 512 tokens in the main text. The 32K number is perplexity. The greedy GSM8K and MATH-500 generations were capped at 1,024 tokens."
    contradicts: "Directly improves on adapted DAMP-INT4 at equal resident bits for 4B perplexity. The 27B IFEval ordering reverses. Its Q-Mamba comparator omits Q-Mamba's reconstruction training."

  - id: "arXiv:2610.13778"
    title: *replay
    date: "2026-10"
    result: "With full-precision prefill, every tested state format stayed within 0.3 points of FP32 on four models at RULER-128K. Shared NVFP4 plus stochastic rounding lost up to 28.2 points in the longest reference-generation quartile on Nemotron-3-Super GPQA-Diamond. Separate NVFP4 reads and FP8 recurrent checkpoints with stochastic rounding stayed within the FP32 interval in 41/48 length bins."
    assumption: "Recent SSM inputs can be replayed between checkpoints. Separate copies give the output read and the next recurrent update different precision. Accuracy bins use a separate FP32 run to define reference length."
    endpoint: "RULER score and reasoning accuracy differences in percentage points by FP32-answer-length quartile, plus output length and truncation. Appendix E.4, Table 13 and Figure 14."
    open: "RULER needed at most five flushes after prefill. Reasoning needed hundreds to nearly two thousand. Longer reference answers also mark harder questions, and the degraded arms truncate more often."
    contradicts: "Within the same model, short-answer RULER gives essentially the same ranking for all formats while long reasoning separates them. The shared-checkpoint control provides a closer comparison than a cross-paper ranking against LeapQuant."

  - id: "arXiv:2609.38169"
    title: *step
    date: "2026-09"
    result: "With AWQ four-bit weights, nominal six-bit state gave seven-task means of 79.27% on Qwen3.8-27B and 58.62% on Kimi-Linear-48B, versus 79.32% and 58.95% with the same weights and FP32 state. At nominal four-bit state the means were 78.98% and 56.66%."
    assumption: "Calibration estimates retention and reconstruction error. The method assigns mixed widths, protects selected pivots in FP16, and fits separate state axes. Weight precision stays fixed within each Table 3 comparison."
    endpoint: "Generated-answer accuracy averaged over seven long-generation tasks. Table 3. Table 4 separately tests spatial fitting, temporal allocation, and pivots on three tasks."
    open: "Nominal width excludes some scales and pivot overhead. Appendix D accounts for storage separately. The W4 experiment does not identify the best split between weight bytes, state bytes, and attention KV bytes."
    contradicts: "On the three-task Qwen BF16-weight ablation, nominal four-bit STEPQuant scored 84.72% versus 7.64% for adapted Q-Mamba DSQ and 73.95% for spatial fitting alone. This tests transferring DSQ to GDN, while the original Q-Mamba claim was on Mamba."

  - id: "arXiv:2609.38166"
    title: *leap
    date: "2026-09"
    result: "On Qwen3.5-9B AIME, FP32 and eight-bit LeapQuant both scored 87.9%, versus 72.1% for per-step BF16 state and 14.6% for per-step FP8. Across the tested model/task pairs, six-bit LeapQuant averaged 72.4% and four-bit 60.4%, against 75.5% for FP32."
    assumption: "Within a window, the method reads a low-bit base plus buffered high-precision updates. It requantizes at the window boundary and retains a few high-precision compensator tokens for outliers."
    endpoint: "Generated-answer accuracy, plus separately timed decode steps. Table 1 and §§4.2–4.4. At 4K context and batch 512 on B200, the measured decode throughput gain was 1.22–1.37×."
    open: "Four-bit results vary by architecture. Kimi-Linear stayed within 1.1 points of FP32 on each reported task, while the cross-model mean fell 15.1 points. The nominal base width omits buffered updates."
    contradicts: "At six bits the adapted per-step TurboQuant baseline averaged 31.9%, versus 72.4% for LeapQuant. Rounding frequency, outlier handling, and buffering all differ in that comparison. The ablations are needed to attribute the gap."

  - id: "arXiv:2609.04098"
    title: *minima
    date: "2026-09"
    result: "NVFP4 W4A4 on all 496 linear projections of Qwen3.8-27B used 17.5 GiB and scored 0.52 points below BF16 on the five-task average. With those weights fixed, calibrating FP8 KV scales reduced 32K perplexity from 10.84 to 10.50. RULER remained at 100 at 32K and 64K."
    assumption: "The 16 full-attention layers use 32 static per-tensor KV scales. The recipe corrects scale mismatches in fused GEMMs. The four-bit treatment covers GDN projections, including its gates."
    endpoint: "Weight footprint in GiB, 32K perplexity, task score points, and RULER retrieval. §§5, 7, and 9 distinguish projection perturbations from recurrent-state writeback."
    open: "One model and one W4A4 format. The proposed explanation for the larger uncalibrated KV penalty under W4A4 is untested. PPL, RULER, and throughput were rerun with calibrated scales. Other task scores for that variant were inherited. Behavior beyond 64K is extrapolated."
    contradicts: "Challenges recipes that exempt GDN projections from four-bit quantization. QUASAR also quantizes all projections using distillation, but was not run in the same harness. Neither result establishes tolerance to a four-bit running state."

  - id: "arXiv:2608.27513"
    title: *damp
    date: "2026-08"
    result: "At 9.9 bits/state value, v2 reports average accuracy close to FP32 across reasoning and code on Qwen3.6-35B, Kimi-Linear-48B, and Kimi-K3. In SGLang, recurrent-state storage fell 69.1%, the state-update kernel sped up by as much as 2.59×, and full-model time/output token fell by as much as 19.0%."
    assumption: "A calibration set identifies key channels with both large quantization error and slow decay. Protected channels stay FP16 and the remainder use INT8. Risk rankings are sufficiently stable across tasks."
    endpoint: "Effective state bits/value, recurrent storage, kernel time, full-model time/output token, and six reasoning/code benchmarks. See v2 abstract and PACE §6 for the reproduced format."
    open: "The 69.1% denominator is recurrent-state storage. Device-wide memory and end-to-end speedup depend on weights, attention KV, and batch. Cross-task rank stability does not establish a horizon-independent optimal allocation."
    contradicts: "PACE's equal-byte ablation favors head allocation for 4B perplexity but channel protection for 27B IFEval. PACE's four-bit DAMP adaptation and DAMP's published 9.9-bit format are distinct comparisons."

  - id: "arXiv:2606.15007"
    title: *ultra
    date: "2026-06"
    result: "On a fixed intermediate Nemotron 3 Ultra checkpoint, AA-LCR increased from 62.25 to 64.69 when the mixed recipe moved from 4.85 to 5.03 effective bits/element. At 5.25, 5.43, and 7.19 BPE it scored 64.19, 64.94, and 65.00. The deployed recipe uses NVFP4 routed experts, FP8 Mamba mixer linears, BF16 attention linears, FP8 KV, and FP16 SSM state with stochastic rounding."
    assumption: "The authors selected the operating point by scoring recipes on a seven-benchmark suite. Increasing BPE changes which operators or experts receive protection. Table 12 gives the deployed recipe and Table 13 the intermediate-checkpoint sweep."
    endpoint: "AA-LCR judge-correct pass@1 averaged over 16 runs, versus effective model bits/element. Figure 14 separately shows FP32 Mamba cache exceeding FP8 KV size through 64K at batch one."
    open: "Weight BPE excludes sequence-dependent cache cost. Operator assignments covary in the sweep, and AA-LCR participates in selection. The eight-bit Mamba-cache experiment in §4.5 uses Nemotron 3 Super."
    contradicts: "The 5.03-to-7.19 BPE increase added only 0.31 observed AA-LCR points. The report attributes differences in this range to run variation. It supplies no same-byte trial against Minima's all-W4A4 recipe on Ultra."

  - id: "arXiv:2601.20088"
    title: *qad
    date: "2026-01"
    result: "On hybrid Nemotron 3 Nano, AA-LCR scored 35.9 with BF16, 31.3 with NVFP4 PTQ, 24.8 with ordinary quantization-aware training, and 34.3 with quantization-aware distillation. LiveCodeBench-v5 stayed at 68.9 for both PTQ and distillation, below BF16's 72.1."
    assumption: "A full-precision teacher is available. All six attention layers and their preceding Mamba-2 layers stay BF16. The remaining network uses NVFP4 and the attention KV cache uses FP8."
    endpoint: "Benchmark score points for a matched selective-precision recipe under different recovery methods. Table 3(a) and §3.4."
    open: "The experiment holds protected layers and KV format fixed. Their individual contributions and their value at matched bytes are unresolved. The authors flag differences between their evaluation settings and the model card."
    contradicts: "Directly beats the paper's ordinary QAT and PTQ controls on AA-LCR. The identical PTQ and distillation scores on LiveCodeBench-v5 limit any claim of recovery across all tasks."

  - id: "ACL:2025.findings-acl.551"
    title: *qmamba
    date: "2025-07"
    result: "On Mamba2-2.7B with eight-bit weights and activations and four-bit state, Table 2 gives 56.52% mean accuracy versus 55.30% for the quantized baseline and 58.63% for full precision. The abstract reports a 50% reduction in memory consumption."
    assumption: "Separate state- and channel-dimension scales handle outliers. Block-wise reconstruction preserves selective behavior. This is a pure Mamba-2 model."
    endpoint: "Six-task zero-shot mean accuracy in Table 2. The printed cells imply a 2.11-point loss at 2.7B. The abstract says 2.13%, which instead matches the 1.3B table-row difference."
    open: "The six-task average includes no long-context retrieval or long reasoning decode. The paper cannot establish a full-attention KV allocation because this model has no such layers."
    contradicts: "Later STEPQuant and PACE controls expose weaknesses when DSQ is transferred to GDN. PACE explicitly omits reconstruction training. Those controls do not overturn the original Mamba-2 table."
```

Two source limits matter for interpreting the map. The Qwen3-Next FP8 release explicitly says its published evaluations used the original BF16 model. The in-window Jamba search led back to ExpertsInt8, which measures expert-weight compression while serving 256K contexts. I could not verify a controlled KV-bit sweep on either checkpoint from those sources. [Official Qwen3-Next FP8 card](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Thinking-FP8) · [Jamba-1.5 paper](https://arxiv.org/abs/2408.12570)

The implementation sources also clarify which comparisons are reproducible in principle. ReplaySSM publishes a vLLM fork and separate precision kernels. LeapQuant publishes its implementation. StateQuant documents each format’s allocation, rounding schedule, and buffer accounting. For the two KV comparisons, KVTC is the published storage rival re-evaluated by DCKV, while Cocktail is the closest cited page-selection rival that the rStation authors could not run. [ReplaySSM code](https://github.com/Johnny-Liou/ReplaySSM) · [LeapQuant code](https://github.com/leapquant/LeapQuant) · [StateQuant method definitions](https://github.com/HallerPatrick/StateQuant/blob/main/docs/methods.md) · [KVTC, ICLR 2026](https://openreview.net/pdf?id=aNVKROYpLB) · [Cocktail](https://arxiv.org/abs/2503.23294)
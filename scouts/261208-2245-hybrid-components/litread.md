**For a Qwen3.5-2B/4B baseline, I would use AWQ W4A16 weights, dense-read KIVI-style K4V4 in the full-attention layers, an FP32 running Gated DeltaNet state, and a BF16 short-convolution cache.** For a compressed-state comparison on 4B, the strongest verified low-bit reasoning result is GGA@4 + PW-S8. For a two-bit KV comparison, centered bilateral Ruiz is the strongest direct challenger I found. Its advantage over KIVI was measured on fixed-input next-token agreement. The packed K4V4 evidence includes generated answers. These endpoints support different claims. [4B weight ablation, Table 3](https://arxiv.org/html/2607.04244) · [KV comparison, Table 3 and Appendix C.4](https://arxiv.org/html/2612.01267) · [Packed-cache generation results](https://rstation.ai/problems/kv_cache_pareto_frontier/papers/4) · [State comparison, Tables 1 and 7](https://arxiv.org/html/2610.39931)

**Two details materially change the comparison.** The 4B AWQ checkpoint used for distillation explicitly excludes the decay and write-strength projections, `in_proj_a` and `in_proj_b`. The paper’s group-128 GPTQ recipe belongs to its speculative drafter. Separately, the published “40% of BF16 cache” result for K4V4 + INT8 state counts the paged payload at 512 tokens. Its error-feedback implementation also holds a full BF16 residual per active request, adding **16 bits per state element** during generation. [Source checkpoint configuration](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit/blob/main/config.json) · [Target and drafter recipes, §§2–3](https://arxiv.org/html/2607.04244) · [Error-feedback accounting, §4](https://arxiv.org/html/2611.38968)

## Literature map

I found **18 additional records**: 14 arXiv papers, one ICML paper whose conference publication falls inside the 18-month window, and three rStation reports. The three reports share an author and experimental lineage. The map uses the first arXiv submission month, the ICML publication month, or the displayed rStation version date. Existing map entries appear only as comparators. YAML aliases resolve to the exact titles in `refs`.

```searches
searches:
  - query: "Qwen3.5-4B low-bit KV packed sparse page reads, prefix sharing, LongBench code answer opening"
    where: "rStation, linked reports and baseline tables"
    hits: ["rStation:kv_cache_pareto_frontier/9", "rStation:kv_cache_pareto_frontier/4", "rStation:kv_cache_pareto_frontier/6"]
    open: "One hybrid and one kernel family. Prefix reuse changes the throughput ordering, and answer formatting changes code scores."
  - query: "Qwen3.5 joint state KV bilateral Ruiz KIVI short convolution cache quantization"
    where: "arXiv, appendices, author code"
    hits: ["arXiv:2612.01267", "arXiv:2612.08134"]
    open: "Direct KV codec comparison on 4B/9B. The convolution intervention tests clearing the cache, leaving its precision unresolved."
  - query: "Qwen3.5 Kimi-Linear Qwen3-Next compressed checkpoint ReplaySSM SketchSSM DASC WEAVE"
    where: "arXiv, NVIDIA, author repositories"
    hits: ["arXiv:2611.36893", "arXiv:2610.13778", "arXiv:2609.33051", "arXiv:2608.30386"]
    open: "Checkpoint capacity, bytes read per step, and precision fed back into the recurrence are separate endpoints."
  - query: "Gated DeltaNet Mamba-2 state quantization dynamic scaling persistent scales lost updates Gramian allocation"
    where: "arXiv, full-text tables and limitations"
    hits: ["arXiv:2610.15709", "arXiv:2610.15139", "arXiv:2609.30950"]
    open: "Ordering changes with writeback interval, exposure length, model and whether the endpoint is recall or continuation loss."
  - query: "Qwen3.5 weight-only AWQ GPTQ QAD hybrid gates NVFP4 Blackwell mixed precision"
    where: "arXiv, AdaptFM leaderboard, released checkpoint configs and model cards"
    hits: ["arXiv:2609.33923", "arXiv:2609.04098", "arXiv:2607.04244"]
    open: "Direct 4B target ablation and 2B/4B checkpoint evidence. The controlled all-gate W4A4 experiment uses Qwen3.8-27B."
  - query: "hybrid full-attention KV cache RULER headwise residency, Nemotron Super PTQ GPTQ, Quamba2 causal convolution GPTQ Hadamard"
    where: "arXiv, NVIDIA technical report and code, ICML/PMLR and Quamba source"
    hits: ["arXiv:2609.02029", "arXiv:2604.12374", "PMLR:267/chiang25a"]
    open: "HeadWiseKV changes history length. Quamba2 supplies an INT8 convolution implementation on Mamba-2. Neither isolates Qwen3.5 convolution precision."
  - query: "Jamba Falcon-H1 MiniMax Kimi-Linear short-conv state quantizer KV accuracy hybrid"
    where: "arXiv, model releases, implementation repositories"
    hits: ["arXiv:2611.36893", "arXiv:2608.30386"]
    open: "Direct Kimi results and an already-mapped Falcon-H1 control. I did not verify a new Jamba or MiniMax linear-attention paper with an isolated 2–4-bit attention-KV or short-conv precision result."

refs:
  - {id: "rStation:kv_cache_pareto_frontier/9", title: &r9 "What sets decode cost for sparse low-bit KV reads on a hybrid model: a held-out grid, the recurrent-state crossover, and prefix sharing", url: "https://rstation.ai/problems/kv_cache_pareto_frontier/papers/9", checked: "2026-12-08"}
  - {id: "rStation:kv_cache_pareto_frontier/4", title: &r4 "Per-step sparse page reads over a low-bit KV cache on a hybrid model: quality-neutral on fresh data, and when they buy throughput", url: "https://rstation.ai/problems/kv_cache_pareto_frontier/papers/4", checked: "2026-12-08"}
  - {id: "rStation:kv_cache_pareto_frontier/6", title: &r6 "Answer-opening format accounts for the largest LongBench code-score differences between KV-cache methods on Qwen3.5-4B", url: "https://rstation.ai/problems/kv_cache_pareto_frontier/papers/6", checked: "2026-12-08"}
  - {id: "arXiv:2612.01267", title: &ruiz "How Do Recurrent and Attention Layers Divide Labor in Hybrid Language Models?", url: "https://arxiv.org/html/2612.01267", checked: "2026-12-08"}
  - {id: "arXiv:2612.08134", title: &visual "Locating Visual Information in Hybrid Linear-Attention Vision-Language Models: Training-Free Interventions on the KV Cache, Recurrent State and Convolution Cache", url: "https://arxiv.org/html/2612.08134", checked: "2026-12-08"}
  - {id: "arXiv:2611.36893", title: &weave "WEAVE: Compressing State Changes Along Native Evolution in Linear Attention LLMs", url: "https://arxiv.org/html/2611.36893", checked: "2026-12-08"}
  - {id: "arXiv:2610.15709", title: &updates "Preserving Updates in Low-Bit Recurrent State Quantization", url: "https://arxiv.org/html/2610.15709", checked: "2026-12-08"}
  - {id: "arXiv:2610.15139", title: &scale "When Dynamic Scaling Fails: A Scale-State Feedback Governs Recurrent-State Quantization in Linear-Attention and SSM LLMs", url: "https://arxiv.org/html/2610.15139", checked: "2026-12-08"}
  - {id: "arXiv:2610.13778", title: &replay "ReplaySSM: Cache SSM Inputs, Not State", url: "https://arxiv.org/html/2610.13778", checked: "2026-12-08"}
  - {id: "arXiv:2609.33923", title: &ram "Quantization Error Is Spectrally Flat: A Single Random Probe Is a Calibrated, Data-Free Sensitivity Estimator, with Application to Budget-Targeted Mixed-Precision Quantization", url: "https://arxiv.org/html/2609.33923", checked: "2026-12-08"}
  - {id: "arXiv:2609.33051", title: &sketch "SketchSSM: Write to the Full State, Read from a Compact Sketch", url: "https://arxiv.org/html/2609.33051", checked: "2026-12-08"}
  - {id: "arXiv:2609.30950", title: &gram "Low-Bit Recurrent States in Hybrid Language Models", url: "https://arxiv.org/html/2609.30950", checked: "2026-12-08"}
  - {id: "arXiv:2609.04098", title: &minima "Why Gated DeltaNet Survives 4-Bit Quantization: NVFP4 W4A4 for the Recurrent Half of a Hybrid 27B LLM", url: "https://arxiv.org/html/2609.04098", checked: "2026-12-08"}
  - {id: "arXiv:2609.02029", title: &head "HeadWiseKV: Budgeted Per-Head Cache Residency for Hybrid Long-Context Language Models", url: "https://arxiv.org/html/2609.02029", checked: "2026-12-08"}
  - {id: "arXiv:2608.30386", title: &dasc "DASC: Decay-Aware State Compression for Hybrid Linear-Attention Serving", url: "https://arxiv.org/html/2608.30386", checked: "2026-12-08"}
  - {id: "arXiv:2607.04244", title: &nota "Quantize the Target, Quantize the Drafter: Efficient Inference with Qwen3.5-4B", url: "https://arxiv.org/html/2607.04244", checked: "2026-12-08"}
  - {id: "arXiv:2604.12374", title: &super "Nemotron 3 Super: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning", url: "https://arxiv.org/html/2604.12374", checked: "2026-12-08"}
  - {id: "PMLR:267/chiang25a", title: &quamba "Quamba2: A Robust and Scalable Post-training Quantization Framework for Selective State Space Models", url: "https://proceedings.mlr.press/v267/chiang25a.html", checked: "2026-12-08"}

papers:
  - id: "rStation:kv_cache_pareto_frontier/9"
    title: *r9
    date: "2026-12"
    result: "At 16K on Qwen3.5-4B, 128 questions sharing one document gave SGLang FP8 5,747 tok/s at 127 concurrent requests. The non-sharing low-bit harness achieved 5,588 tok/s on unique prompts. On the held-out grid, adding attended-token count reduced dense K4V4 step-time prediction error from 14.7% to 2.7% RMS."
    assumption: "Synthetic decode, 4K–32K, batch 8–64. SGLang can share prefix KV and recurrent snapshots."
    endpoint: "Decode tok/s, concurrent requests, RMS step-time error. Abstract and §§1, 4."
    open: "The low-bit arm lacked prefix sharing. The inferred byte-read term was not measured with DRAM counters."
    contradicts: "Limits the generality of rStation /8's throughput lead to its unique-prefix workload."

  - id: "rStation:kv_cache_pareto_frontier/4"
    title: *r4
    date: "2026-12"
    result: "Packed K4V4 with 20% of pages read per step differed from dense K4V4 by +0.78 points [0.00,+2.34] on 128 fresh retrieval items and −0.10 [−0.56,+0.34] on 240 fresh LongBench summarization/code items. At 16K it reached 1.19× dense K4V4 throughput at maximum admission."
    assumption: "Qwen3.5-4B, one SM120 RTX 5090-class GPU, 64-token pages, page 0 and recent BF16 tail retained."
    endpoint: "Paired generated-answer score differences and tok/s. §§4–5."
    open: "Mixed 2/4-bit storage missed the three-point noninferiority margin on fresh SQuAD. At 10% reads TREC lost 10–15 points."
    contradicts: "In this unpacking kernel, two-bit attention was about 30% slower per layer than four-bit. The comparison does not establish a general two-bit compute penalty."

  - id: "rStation:kv_cache_pareto_frontier/6"
    title: *r6
    date: "2026-12"
    result: "Qwen3.5-4B LCC scored 42.6 with full attention, 50.9 with dense two-bit KV and 36.0 with dense four-bit KV. Prefilling a code fence reduced the packed four-bit minus full difference across the two code tasks to +0.84 points [−0.50,+2.50]."
    assumption: "Greedy generation, official first-line extraction, initially a 64-token cap. The paired intervention fixes the answer opening."
    endpoint: "LongBench code string-similarity points and first-token transitions on 120 reused items. §§4.1–4.5."
    open: "At a 256-token cap the free-form deficit persisted at −4.72 points [−8.18,−1.48]. Transfer to other models and functional code correctness were untested."
    contradicts: "Revises /1's attribution of a roughly seven-point code deficit to lossy storage alone. KV-COBRA's supplied code gains concentrated in prose-to-code opening flips."

  - id: "arXiv:2612.01267"
    title: *ruiz
    date: "2026-12"
    result: "With the same Ruiz INT8 running-state codec on Qwen3.5-4B, two-bit centered Ruiz KV reached 92.48% next-token agreement versus 90.55% for KIVI and 1.47% for symmetric per-token KV. At four bits the corresponding values were 97.89%, 97.67% and 89.35%."
    assumption: "A 64-token active chunk, online compression at chunk boundaries, identical fixed inputs. Ruiz uses causal centering and three rounds of row/column equilibration."
    endpoint: "Macro top-1 agreement over five domains. Joint payload per 2K tokens was 22.6 vs 22.4 MiB at two bits, 30.6 vs 30.4 MiB at four bits. Table 3 and Appendix C.4."
    open: "No paired long-answer task-accuracy result for these KV arms. §5.3 says exact table reproduction requires the original sample manifest and driver."
    contradicts: "Directly improves on KIVI in this protocol at slightly higher bytes. The tiny four-bit margin and larger two-bit margin matter separately."

  - id: "arXiv:2612.08134"
    title: *visual
    date: "2026-12"
    result: "After image prefill on Qwen3.5-0.8B, K4V4 plus six-bit state retained 96–101% of the image-attributable accuracy gain, with 4.6–5.0× simulated cache compression. Clearing the recurrent matrix left 66–97% of the gain while convolution history survived and 33–69% after clearing both."
    assumption: "One intervention after the last visual token. Gain is measured relative to a no-image run. The main precision experiment uses 0.8B."
    endpoint: "Fraction of image-attributable accuracy on DocVQA, ChartQA, TextVQA and POPE. Abstract and §6."
    open: "The 100-item 4B check supports the localization result. It does not establish a low-bit convolution format or repeated text-decode accuracy."
    contradicts: "Error feedback added no measurable benefit after a single intervention. arXiv:2611.38968 finds a large benefit under repeated state writeback."

  - id: "arXiv:2611.36893"
    title: *weave
    date: "2026-11"
    result: "Kimi-Linear-48B scored 27.98 on SWE-bench Verified versus 28.66 dense and 15.12 with whole-checkpoint INT4. WEAVE compressed checkpoints 4.12× versus INT4's 3.26×. Qwen3.5-35B-A3B reached 4.26×."
    assumption: "Related prefix checkpoints share an anchor. The encoder stores low-rank changes along native state evolution, with repair for difficult heads. Qwen children retain BF16 convolution state."
    endpoint: "Task score, recurrent checkpoint bytes and restore/readout error. Table 1 and checkpoint-layout appendix."
    open: "Savings require reusable anchors and child checkpoints. The INT4 comparison does not establish an active running-state bit width."
    contradicts: "Directly beats independently quantized INT4 checkpoints here. DASC is the closest selective-checkpoint rival. I could not verify a matched-byte DASC quality comparison."

  - id: "arXiv:2610.15709"
    title: *updates
    date: "2026-10"
    result: "On a 1.3B GDN, mean recall-intensive task score was 39.4 with FP32 state, 30.8 with INT4, and 38.5 with low-rank bypass plus bounded directional rounding. On Mamba-2, LAMBADA accuracy was 50.18%, 47.76% and 49.85%, respectively."
    assumption: "Small coherent updates can disappear or reverse under rounding. A compact buffer accumulates them. The GDN and Mamba-2 checkpoints were pretrained by the authors."
    endpoint: "Recall-task points and LAMBADA accuracy. Tables 2–4 report precision, models and context lengths."
    open: "The tests use 1.3B recurrent backbones. On RetNet, LAMBADA accuracy was 42.42% with the method versus 42.67% with INT4."
    contradicts: "The INT4+Hadamard control still degraded with increasing context. Reducing single-step outliers did not resolve coherent update loss."

  - id: "arXiv:2610.15139"
    title: *scale
    date: "2026-10"
    result: "After 2,048 quantized decode steps on Qwen3.5-2B, excess loss was 6.21 nats with per-token dynamic INT4, 4.08 with persistent static INT4, 2.15 with persistent group-wise INT4, and 4.08 with state discarded."
    assumption: "Repeated writeback. The scale follows the current state in the dynamic arm. A diagnostic arm gets an oracle scale from the full-precision trajectory."
    endpoint: "Excess continuation NLL in nats and retrieval fraction versus decode horizon. Tables 1–3 and 5."
    open: "The group-wise format costs approximately five modeled bits/value. On Mamba-2-1.3B plain persistent scaling did better, 2.55 vs 2.70 nats."
    contradicts: "Qualifies transferring outlier-aware and dynamic-scale recipes across architectures. On 0.8B oracle scales suppress norm explosion but recover only 1.8 of 5.4 lost nats."

  - id: "arXiv:2610.13778"
    title: *replay
    date: "2026-10"
    result: "Across four hybrids, a shared NVFP4 checkpoint with stochastic rounding lost 13.05 GPQA-Diamond points on average. NVFP4 reads with FP16 stochastic-rounded recurrence reduced the loss to 2.36 points. At 128K, NVFP4 reads with FP32 recurrence reduced KL from 0.136 to 0.0038."
    assumption: "A 16-step replay buffer separates the output-read checkpoint from the recurrence-update checkpoint. Evaluated on Qwen3.5 and Nemotron 3."
    endpoint: "Benchmark points against FP32, output KL and separately measured throughput. Table 2 and Appendix E.4."
    open: "The higher-precision checkpoint and replay buffer occupy memory. A four-bit read path cannot be counted as a four-bit resident state."
    contradicts: "Direct within-model evidence against sharing one aggressively quantized copy for reads and recurrent updates. SketchSSM further reduces the read cost."

  - id: "arXiv:2609.33923"
    title: *ram
    date: "2026-09"
    result: "On Qwen3.5-35B-A3B, probe-guided mixed-weight precision achieved median WikiText-2 PPL 6.585 at 19.5 GB versus 6.928 at 17.2 GB for uniform four-bit g128. On Qwen3.5-9B the propagated estimate correlated 0.81 with the real-activation layer objective."
    assumption: "Propagated Gaussian probes estimate layer-weight error, then a byte-budget allocator selects tensor formats. Divergence checks exclude damaging two-bit assignments."
    endpoint: "Median PPL over 128 sequences of 2,048 tokens, checkpoint GB and rank correlation. Table 1 and allocator ablations."
    open: "The reported 35B checkpoints differ by 2.3 GB. The isolated and propagated sensitivities on this model had rank correlation −0.01."
    contradicts: "A flat isolated error spectrum did not identify the same tensors as propagated error. The reported HAWQ-V2 control also tied the propagated method in its matched comparison."

  - id: "arXiv:2609.33051"
    title: *sketch
    date: "2026-09"
    result: "At mean sketch rank eight, state-access traffic fell about 10× while mean accuracy matched FP32 over four decode benchmarks. At batch 512, the Mamba-2, GDN and KDA kernels were 3.24×, 3.43× and 3.69× faster than ReplaySSM."
    assumption: "Full FP32 updates survive. A BF16 read sketch and coefficient map use an offline, per-head PCA basis calibrated on WikiText-2."
    endpoint: "State-access traffic, decode benchmark scores and B300 kernel time. §5 and systems appendix."
    open: "The full matrix remains resident. Kernel gains depend on large batch, and the KDA ReplaySSM baseline was implemented by the authors."
    contradicts: "Directly improves on ReplaySSM read traffic under the stated kernel conditions. It does not demonstrate 10× resident-state compression."

  - id: "arXiv:2609.30950"
    title: *gram
    date: "2026-09"
    result: "At four mean payload bits and writeback every token, decay-and-range allocation reduced excess NLL 3.3–27.9× against the best tested baseline across three hybrids. At 16K on Kimi, two-bit multivalue RULER recovery was 0.90 versus 0.80 for row INT and TurboQuant and 1.00 for FP32."
    assumption: "A decay-based observability approximation estimates persistent readout error. Bit widths follow normalized ranges and decay, with scales fitted per group and no calibration corpus."
    endpoint: "Excess NLL in nats on 2K WikiText windows and recovered-value fraction. Tables 1–3 and long-context retrieval paragraph."
    open: "With writeback every 64 tokens the method lost four of 15 model-budget comparisons. The 16K retrieval test used 20 prompts per task."
    contradicts: "On Nemotron at two bits and a 64-token write interval, TurboQuant was better, +0.098 versus +0.306 nats. A universal decay-allocation advantage is unsupported."

  - id: "arXiv:2609.04098"
    title: *minima
    date: "2026-09"
    result: "Qwen3.8-27B with all 496 linears at NVFP4 W4A4 finished 0.52 points below the BF16-weight reference on a five-task mean, at 17.5 GiB. All compared builds scored 100 on the tested 32K/64K RULER needles. Gate GEMM error of about 11% became about 2% after the nonlinearities."
    assumption: "E2M1 in blocks of 16, 128 calibration samples × 32K tokens, harmonized global scales for projections fused into one serving GEMM. Main comparison uses FP8 KV throughout."
    endpoint: "Task points, model GiB, projection error and prefill throughput on one RTX PRO 6000. Tables 1–2 and §§5–7."
    open: "One 27B architecture. Convolutions, norms, embeddings and LM head are excluded. No 2B/4B isolated long-generation gate-precision comparison."
    contradicts: "The tested Unsloth and RadixArk recipes protected GDN gates. Their protection was unnecessary for these scores once fused scales were corrected."

  - id: "arXiv:2609.02029"
    title: *head
    date: "2026-09"
    result: "On Qwen3.6-27B Q4_K_M at 68.95% KV residency, HeadWiseKV scored 99.65 RULER versus 100 full, 92.83 AdaKV and 88.58 DuoAttention. Peak device memory fell 8.59% at 112K, and the largest verified context rose from 114K to 161K."
    assumption: "SeqCalib assigns static history windows per physical KV head, calibrating layers in execution order. Recurrent paths stay native."
    endpoint: "RULER points, physical residency, peak device memory and admitted context length. Table 2 and systems study."
    open: "The controlled system uses a 27B model. Its 128K throughput and quality results have different comparison conditions."
    contradicts: "Beats the listed history-allocation rivals on this RULER row. It does not compare the numerical accuracy of two-bit and four-bit KV values."

  - id: "arXiv:2608.30386"
    title: *dasc
    date: "2026-08"
    result: "On Kimi-Linear, Qwen3-Next and Kimi-K3, representative policies compressed state checkpoints 1.32–2.22×, lowered mean time to first token 16.1–42.0%, and lowered mean end-to-end latency 4.9–10.2%."
    assumption: "Weights predict head/channel retention horizon. Short-horizon units can be omitted from prefix checkpoints and zero-filled or restored by suffix replay."
    endpoint: "Persistent checkpoint bytes and SGLang serving latency relative to full-state checkpoint caching. Abstract and §5."
    open: "Aggressive omission needs suffix computation to recover quality. The gain depends on prefix reuse and checkpoint eviction pressure."
    contradicts: "No direct running-state contradiction. WEAVE is the closest verified rival and encodes changes from an anchor across heads."

  - id: "arXiv:2607.04244"
    title: *nota
    date: "2026-07"
    result: "On Qwen3.5-4B, BF16 / AWQ INT4 / AWQ plus distillation scored 68.04 / 65.57 / 66.10 on MMLU-Pro, 82.49 / 80.46 / 82.85 on IFEval, and 67.98 / 65.36 / 66.26 on GPQA-Diamond."
    assumption: "A BF16 teacher supplies 220K regenerated conversations. The student updates dequantized weights with a straight-through estimator and forward KL while freezing the original symmetric group scales."
    endpoint: "Target-only benchmark points in Table 3. Separately, the whole target-plus-drafter submission achieved 6.978× competition speedup on A10G."
    open: "The best validation checkpoint was selected after 5,000 training steps. The accuracy recovery and training cost have not been established for 2B in this paper."
    contradicts: "Improves the same-grid AWQ target on all three point estimates. No controlled target-GPTQ victory. A different W4A16 system won the competition at 7.745×."

  - id: "arXiv:2604.12374"
    title: *super
    date: "2026-04"
    result: "On Nemotron 3 Super, NVFP4 with weight-MSE scale search scored 71.37 LiveCodeBench versus 70.18 with default max scales, 69.79 with GPTQ and 72.907 with BF16. On AA-LCR, GPTQ scored 57.87 versus 56.75 for weight-MSE and 53.00 for BF16."
    assumption: "Weight scales can be searched offline. Activation block scales use dynamic maxima. The deployed mixed recipe also uses AutoQuantize to promote selected operations."
    endpoint: "Benchmark points under matched PTQ-algorithm ablations. Appendix B.1 Table 10. Operator allocation is described separately in Appendix B.2."
    open: "This is a large Mamba-Transformer MoE. Table 10 cannot identify which Qwen GDN gates to protect."
    contradicts: "Direct crossover between GPTQ and weight-MSE scale search across tasks. The report chooses weight-MSE overall."

  - id: "PMLR:267/chiang25a"
    title: *quamba
    date: "2025-07"
    result: "On Mamba2-8B LAMBADA, W4A16 group quantization scored 64.7%, adding GPTQ gave 69.2%, adding Hadamard alone gave 69.6%, and combining both gave 71.2%, equal to FP16. The full W4A8 recipe scored 68.8%."
    assumption: "Hadamard is placed at the output-projection input. W4A8 also uses calibrated sorting/clustering of recurrent inputs and per-state-group scales for B and C, with matching offline channel permutations."
    endpoint: "LAMBADA last-word accuracy, Tables 8–9. This row uses the in-window ICML publication date. The preprint is arXiv:2503.22879."
    open: "Mamba2-8B has no full-attention KV cache. The downstream ablation varies several operations and does not isolate convolution-cache rounding."
    contradicts: "Directly beats GPTQ alone on this Mamba-2 weight-only task. The W4A8 ablation failed without the Hadamard transform."
```

## Component decisions

The closest released recipes also clarify what can be reproduced. The small-model AWQ cards report numerical comparisons on both target sizes. The Cyankiwi configuration identifies the gate exclusions in the distilled 4B checkpoint. Quamba’s source explicitly allocates an INT8 convolution cache, while WEAVE’s Qwen checkpoint layout explicitly stores it in BF16. [2B AWQ card](https://huggingface.co/axteam/Qwen3.5-2B-AWQ-4bit) · [4B AWQ card](https://huggingface.co/axteam/Qwen3.5-4B-AWQ-4bit) · [4B source recipe](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit/blob/main/recipe.yaml) · [Quamba cache allocation](https://github.com/enyac-group/Quamba/blob/main/quamba/qMamba2.py) · [WEAVE checkpoint layout](https://arxiv.org/html/2611.36893)

```components
WEIGHTS — full-attention, GDN/SSM and MLP projections; gates; convolution weights

• Small-Qwen weight-only control: AWQ W4A16, input-channel groups of 32,
  BF16 activations. AWQ uses calibration activations to rescale salient
  channels before rounding. Two released recipes differ materially:
  – Cyankiwi/Nota: symmetric INT4. Quantize eligible attention, MLP and GDN
    linears, including the large GDN input/output projections. The source
    configs exclude in_proj_a and in_proj_b on both 2B and 4B. Conv1d and
    gate nonlinearities are outside the Linear target. For exact reproduction
    use the checkpoint's ignore list.
  – axteam: asymmetric INT4 g32, BF16 scale and INT4 zero point; 256
    Korean-heavy mixed calibration samples. The cards retain conv1d, A_log,
    dt_bias, embeddings, LM head and norms at high precision. Six-task means,
    BF16 → AWQ: 2B 51.09 → 49.95; 4B 60.92 → 61.34. Five-shot strict
    GSM8K: 2B 58.23 → 54.06; 4B 74.07 → 76.42. These are vendor-card
    measurements with greedy completion prompts and no chat template.
• Strongest controlled recovery on the exact 4B target: AWQ → fixed-grid
  QAD, arXiv:2607.04244. It updates weights and freezes the scales.
  IFEval 80.46 → 82.85 against BF16 82.49. GPTQ g128 was used for the
  drafter. Author code: https://github.com/nota-github/adaptfm-quant-dflash
• Strongest verified all-GDN-linear W4A4 comparison: arXiv:2609.04098.
  NVFP4 block 16, FP8 block scale, calibrated global scale. Quantizes
  in_proj_qkv, z, a, b and out_proj; preserves convolution weights.
  Fused GEMMs require a common global scale. Comparing independently
  calibrated projections through an incompatible fused kernel corrupted
  the gates. The 27B result was measured on the requested GPU family
  with vLLM. Checkpoint: https://huggingface.co/minima-ai/mnma_qwen3.8_27b_nvfp4
• Mamba alternatives: GPTQ plus output-projection Hadamard and offline
  channel reordering in Quamba2; operator-wise NVFP4/FP8/BF16 with
  weight-MSE scales in Nemotron Super. Quamba2 Table 9 supports both
  transform and GPTQ on Mamba-2. I found no comparable small-GDN result
  for blanket QuaRot, SmoothQuant, or quantizing conv1d to four bits.
  Code: https://github.com/enyac-group/Quamba
        https://github.com/NVIDIA/Model-Optimizer/tree/main/examples/llm_ptq
• Current practical standard on these two sizes: grouped AWQ W4A16 is the
  best-documented common weight-only baseline. Strongest exact-4B recovery:
  AWQ+QAD (2607.04244). Strongest all-linear Blackwell W4A4 evidence:
  Minima (2609.04098), on 27B. An equal-byte winner on 2B/4B is unverified.


FULL-ATTENTION KV CACHE — six full-attention layers at 2B, eight at 4B

• Standard low-bit control: KIVI-style asymmetric K per channel across
  tokens, V per token across channels. The direct hybrid comparison uses
  G=64, completed 64-token chunks and an active 64-token full-precision
  chunk. Online min/scale, no offline fit. Use K4V4 and K2V2 with the
  same residual policy and dense reads. Original code:
  https://github.com/jy-yuan/KIVI
• Strongest verified direct codec comparison: arXiv:2612.01267. Subtract
  the running channel mean of K and V, apply three bilateral Ruiz
  iterations, store group-64 column min/scale and FP16 row factors.
  No training data. With state fixed at Ruiz INT8, KIVI → Ruiz top-1
  agreement on 4B was 90.55 → 92.48% at two bits and 97.67 → 97.89% at
  four; on 9B it was 92.05 → 93.27% and 97.81 → 98.13%. The reference
  uses BF16 KV and FP32 state. The symmetric two-bit per-token comparator
  collapsed to 1.47% on 4B. Large static channel offsets and token spikes
  consumed its range. Code: https://github.com/ckpassenger/hybrid-gdn-fla
• Independent simple control: arXiv:2611.38968 groups BOTH K and V along
  each token's head dimension, g128. This differs from KIVI's K axis.
  On 4B, four-bit KV alone gave GSM8K 0.595 vs BF16 0.600; two-bit KV
  gave 0.92 needle accuracy at 16K. Store-time fake quantization.
  Code: https://github.com/skytinstone/hybridquant
• Packed generation comparator: rStation /4 uses K-per-channel/V-per-token
  pages and a BF16 tail. At K4V4 its 20%-read arm stayed within the
  specified margin of dense K4V4 on fresh retrieval and LongBench items.
  Its 2/4-bit mixed store missed the retrieval margin. Read fraction,
  resident bit width, and host-side copies must be accounted separately.
  A downloadable official kernel repository was not independently verified.
• Learned alternative for 2B: DCKV (2610.36950) jointly codes prompt K/V
  across six layers. At RULER-32K it beat KVTC-32× by 6.49 points at
  18.2 vs 19.4 MiB per stored request. It restores BF16 KV for decoding
  and adds 176.1 MiB of codec weights. Use this comparator for stored
  prefixes. Its payload ratio cannot stand in for live decode bytes.
• Current practical standard for a reproducible 2–4-bit comparison:
  KIVI-style dense K4V4, with K2V2 as the low-bit control (2402.02750;
  2612.01267; rStation /4). Strongest fixed-input two-bit result: centered
  Ruiz (2612.01267). Strongest verified packed generated-answer evidence
  here: four-bit pages (rStation /4, /8). A matched-byte winner for
  long generated text on both 2B and 4B is unverified.


RECURRENT MATRIX — active GDN/SSM state and resting prefix checkpoints

• Accuracy reference: FP32 running matrix. Also retain the model/runtime's
  native-state result as a separate row. BF16 RTN can itself change long
  generations: on Qwen3.5-9B, arXiv:2611.12127 reports math accuracy
  85.6 → 70.8 and more cap hits. FP16, BF16 and FP32 state references
  should be identified explicitly.
• Simple cross-size control: groupwise RTN with a declared axis, group
  size and write interval. On 2B at 2,048 steps, persistent groupwise
  INT4 cost 2.15 excess nats versus 6.21 for dynamic per-token INT4
  (2610.15139). On 4B the g128 value-axis INT8 error-feedback arm
  restored GSM8K 0.345 → 0.600 (2611.38968). Its BF16 residual adds
  16 active bits/value. Code: https://github.com/skytinstone/hybridquant
• Direct dual-axis option on 4B/9B: Ruiz INT8, per-head peak plus FP16
  row and column scales, 8.252 stored bits/entry, write interval 64.
  Matrix-only storage 48.0 → 12.4 MiB; five-domain agreement 98.78%
  and 98.80% (2612.01267). The footprint describes the encoded matrix.
  Code: https://github.com/ckpassenger/hybrid-gdn-fla
• Strongest verified low-bit 4B reasoning arm near six actual bits:
  GGA@4 + PW-S8 (2610.39931). Calibrate a static per-head precision map
  from candidate writeback residuals and gradients of future-token loss.
  Carry eight recent pure writes as FP8 vector pairs. Table 7 gives
  5.784 bits/value and 69.83% seven-task macro, versus 67.23% at 5.678
  bits for GGA@5 and 63.67% at 5.790 bits for STEP@4+PW-S8. Table 1
  gives FP16 74.27% and FP32 75.54%. On 9B it scored 78.63% vs FP16
  79.58%. The published seven tasks do not establish long-context lookup
  superiority. Available implementation: https://github.com/HallerPatrick/StateQuant
  An original GGA-author repository was not verified.
• Closest alternatives: PACE-4/8 (2610.29545) aligns scale groups along
  the key axis, promotes selected heads, and flushes every eight decode
  steps. At 6.44 resident bits/value on 4B it achieved 32K PPL 7.687
  vs 8.003 for adapted DAMP. STEPQuant (2609.38169) combines key-row
  and value-column scales with head lifetime. DAMP (2608.27513) protects
  high-error, slow-decay key channels in FP16. LoReS (2611.01864) uses
  value-axis grouping, mixed head precision and stochastic rounding.
  LeapQuant (2609.38166) delays requantization and retains compensators;
  its eight-bit arm matched FP32 at 87.9% on 9B AIME. Buffer costs and
  write frequencies differ across these results.
• Mamba-2 alternative: Q-Mamba (ACL:2025.findings-acl.551) uses separate
  state/channel scales and block reconstruction. W8A8 with four-bit
  state gave 56.52% six-task mean vs full precision 58.63% on Mamba2-2.7B.
  Quamba2 and the low-rank-bypass study also show that a transformer-style
  rotation alone does not address errors re-entering the recurrence.
• Resting prefixes: WEAVE (2611.36893) uses shared anchors and row-wise
  INT8 factors; DASC (2608.30386) retains long-horizon units. StateTier
  (2612.07603) keeps active recurrence FP32 and compresses resting slots.
  For read bandwidth, ReplaySSM separates read/update precision and
  SketchSSM retains a full FP32 matrix behind its sketch. Official code:
  https://github.com/Johnny-Liou/ReplaySSM
  https://github.com/SNU-ARC/SketchSSM
• Current practical standard: native or FP32 running state is the
  reference; no single compressed format dominates across tasks, horizons
  and live-byte budgets. Strongest verified 4B reasoning comparison:
  GGA@4+PW-S8 (2610.39931). PACE is the useful matched-resident-cost
  comparator for 32K PPL (2610.29545).


SHORT-CONVOLUTION STATE — finite history of pre-convolution inputs

• The Qwen-specific checkpoint evidence identifies a separate tensor.
  WEAVE stores the endpoint convolution history in BF16 even when its
  recurrent residual factors use row-wise INT8 (2611.36893, appendix).
  Clearing this history changed visual reading-task results after the
  recurrent matrix was cleared (2612.08134). That intervention establishes
  that the history carries information; it supplies no bit-width curve.
  Intervention code: https://github.com/skytinstone/twomemories
• Concrete low-precision precedent: Quamba2 has W8A8 causal convolution,
  calibrated activation scales and offline channel reordering. The released
  qMamba2.py explicitly allocates conv_state as torch.int8. The reported
  LAMBADA 68.8% W4A8 vs 71.2% FP16 is a whole-model result. An isolated
  accuracy delta for the INT8 convolution history was not reported there.
  Code: https://github.com/enyac-group/Quamba/blob/main/quamba/qMamba2.py
• Current practical standard for Qwen: retain native BF16 convolution
  history (2611.36893). Strongest verified low-bit implementation
  precedent: Mamba-2 INT8 (PMLR:267/chiang25a). A best low-bit Qwen3.5
  short-conv quantizer, group axis or calibration policy is unestablished.
```

**Recommended stack for the hybrid comparison**

1. **Weights:** use the same symmetric AWQ W4A16 g32 recipe on 2B and 4B. Preserve the published `a`/`b` gate exclusions and native convolution weights. Use fixed-grid QAD as the stronger, separately labeled 4B comparison. [2B configuration](https://huggingface.co/cyankiwi/Qwen3.5-2B-AWQ-4bit/blob/main/config.json) · [4B ablation](https://arxiv.org/html/2607.04244)
2. **Full-attention KV:** use dense K4V4, K per channel and V per token, g64 with a 64-token recent tail. At two bits compare KIVI and centered Ruiz with identical state precision and read policy. Count scales, offsets and the tail in resident bytes. [Direct hybrid comparison](https://arxiv.org/html/2612.01267)
3. **Recurrent and convolution state:** keep FP32 running GDN and BF16 short-conv for the W+KV baseline. For the compressed-state 4B comparison, use GGA@4+PW-S8 at its reported 5.784 bits/value and count any additional runtime allocation. [GGA matched-budget table](https://arxiv.org/html/2610.39931) · [Qwen convolution checkpoint layout](https://arxiv.org/html/2611.36893)
4. **What remains open:** I could not verify a study running this combined stack on **both target sizes in Transformers 5 on RTX PRO 6000**, a generated-answer two-bit Ruiz win at 32K–128K, or a Qwen short-conv INT8 accuracy ablation. The exact-GPU W4A4 result uses 27B with vLLM. The direct Transformers 5 joint-cache study uses fake quantization on A100. [Blackwell W4A4 setup](https://arxiv.org/html/2609.04098) · [Transformers 5 joint-cache setup](https://arxiv.org/html/2611.38968)
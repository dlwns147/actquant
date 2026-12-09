**Sub-4-bit recurrent-state quantization has been tested.** The clearest positive result is a **2-bit mean state payload** on Kimi-Linear-REAP-35B-A3B. Including scales and width metadata, it costs **2.148 bits per state value**. Quantizing every 64 prompt tokens adds **0.003 nats/token** on WikiText. On 16K RULER, with quantization at every answer token, multi-key retrieval remains perfect, but multi-value recovery falls from **1.00 to 0.90**. On Qwen3.6-35B-A3B, uniform 2-bit block quantization costs **2.5 bits/value** and adds **0.057 nats/token** under the 64-token writeback schedule. These are simulated quantizers with no retained full-precision residual. [Chen and He, §§3–5, Tables 1–3](https://arxiv.org/html/2609.30950v1)

**For Qwen3.5-2B, the strongest positive result uses a different representation.** INT8 low-rank coefficients plus an adaptive FP32 basis use **3.49 persistent bits per original dense entry at batch eight**. Plane loses **0.26 points on RULER 4K** and **0.062 points on LongBench 4K**. Including its resident recurrent workspaces and diagnostics raises the cost to **4.29 bits per original entry**, calculated from 19.29 MiB versus 144 MiB of dense FP32 state. At batch one, persistent storage alone is **4.44 bits/entry**. On Qwen3.5-4B at batch one, Plane also uses 4.44 persistent bits/entry. [Krivorotov et al., Table 1 and §4](https://arxiv.org/html/2612.02307v1)

**Writeback frequency changes the conclusion.** Uniform INT3 on a GDN-0.8B recall probe scores **12/12 before quantized decoding and 0/12 after 1,024 quantized steps**. Mamba-2-1.3B goes from **11/12 to 1/12**, while its unquantized control is still 12/12 at 1,024. I found evidence for 1-bit **rows or heads inside a mixed allocation**, and for 2-bit heads during long Qwen3.5 reasoning. I could not verify a uniform 1-bit pretrained hybrid state, or a below-4-bit **whole-state average** preserving long free-running reasoning on Qwen3.5-2B or 4B. [Horizon sweep, Table 5](https://arxiv.org/html/2610.15139v1) · [One-bit allocation ablation](https://arxiv.org/html/2609.30950v1) · [Qwen3.5 head counts and reasoning results](https://arxiv.org/html/2610.39931v1)

## Search record

I found 16 papers outside the five IDs already in `literature.md`. Dates below are first-submission months. Results use the linked version, including the substantially revised SPARE v3. Code checks were read-only. StateQuant documents a Gramian allocation preset and reference support for RWKV-6/7, but I could not verify a paper reporting a sub-4-bit RWKV recurrent-state task score. Its support matrix distinguishes reference execution from packed kernels. [StateQuant methods and model support](https://github.com/HallerPatrick/StateQuant) · [Official structured-pruning repository](https://github.com/camail-official/LinearAttentionPruning) · [Joint-quantization repository](https://github.com/skytinstone/hybridquant)

```yaml
searches:
  - query: '"Low-Bit Recurrent States in Hybrid Language Models" DASC GGA arxiv 2 bits'
    where: "arXiv full text, tables, limitations, and cited comparators"
    hits: ["2609.30950 Low-Bit Recurrent States in Hybrid Language Models", "2608.30386 DASC", "2610.39931 Low-Bit GDN Recurrent-State Quantization"]
    open: "Long generated reasoning at a metadata-inclusive mean below four bits."
  - query: '"INT3" "recurrent state" quantization language model GDN Mamba DeltaNet "INT2"'
    where: "arXiv, including appendices and allocation tables"
    hits: ["2610.15139 When Dynamic Scaling Fails", "2609.38169 STEPQuant", "2611.38968 Joint KV-Cache and Recurrent-State Quantization"]
    open: "An end-task score for a uniform two-bit state on Qwen3.5-2B or 4B."
  - query: "SPARE low rank state compression Mamba arxiv state pruning head dropping linear attention recurrent state low rank 2026"
    where: "arXiv, cited pruning papers, implementation repositories"
    hits: ["2612.02307 Compressing Gated DeltaNet States", "2611.14246 SinkState", "2611.07552 SPARE", "2610.36617 Balanced State Subspaces", "2602.04852 The Key to State Reduction", "2602.02195 State Rank Dynamics"]
    open: "Matched total resident bytes across scalar codes, low-rank factors and head dropping."
  - query: "Gated DeltaNet state quantization 2-bit 3-bit recurrent state PACE STEPQuant Minima Qwen3.5"
    where: "arXiv, primary-paper citation links, StateQuant implementation index"
    hits: ["2610.29545 PACE", "2610.15709 Preserving Updates", "2609.38166 LeapQuant", "2608.27513 DAMP", "2612.07603 Run Exact, Rest Compressed"]
    open: "Sub-four-bit live-state results for sparse residuals, periodic high-precision refresh, or error feedback with all auxiliary bytes counted."
  - query: '"recurrent state" "1-bit" linear attention RWKV binary state recurrent storage language model'
    where: "arXiv, ACL Anthology, GitHub"
    hits: ["2609.30950 mixed one-bit units", "2612.01664 BitState (discrete recurrent architecture)", "2505.03803 RWKVQuant (weight codebooks)"]
    open: "Uniform binary writeback of a pretrained RWKV, Mamba or GDN language model with a matched full-precision endpoint."
```

## References

```yaml
refs:
  - {id: "arXiv:2612.07603", title: "Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving", url: "https://arxiv.org/html/2612.07603v1", checked: "2026-12-09"}
  - {id: "arXiv:2612.02307", title: "Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual", url: "https://arxiv.org/html/2612.02307v1", checked: "2026-12-09"}
  - {id: "arXiv:2611.38968", title: "Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs", url: "https://arxiv.org/html/2611.38968v1", checked: "2026-12-09"}
  - {id: "arXiv:2611.14246", title: "SinkState: On-the-Fly SVD of Recurrent States for Efficient Hybrid LLM Serving", url: "https://arxiv.org/html/2611.14246v1", checked: "2026-12-09"}
  - {id: "arXiv:2611.07552", title: "SPARE: State-Aware Recurrent Memory Compression for Efficient Hybrid Language Models", url: "https://arxiv.org/html/2611.07552v3", checked: "2026-12-09"}
  - {id: "arXiv:2610.39931", title: "Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows", url: "https://arxiv.org/html/2610.39931v1", checked: "2026-12-09"}
  - {id: "arXiv:2610.36617", title: "Balanced State Subspaces for Mamba-2 State Compression", url: "https://arxiv.org/html/2610.36617v2", checked: "2026-12-09"}
  - {id: "arXiv:2610.29545", title: "PACE: Periodic and Channel-Aligned Encoding of Four-Bit Recurrent States", url: "https://arxiv.org/html/2610.29545v1", checked: "2026-12-09"}
  - {id: "arXiv:2610.15709", title: "Preserving Updates in Low-Bit Recurrent State Quantization", url: "https://arxiv.org/html/2610.15709v1", checked: "2026-12-09"}
  - {id: "arXiv:2610.15139", title: "When Dynamic Scaling Fails: A Scale-State Feedback Governs Recurrent-State Quantization in Linear-Attention and SSM LLMs", url: "https://arxiv.org/html/2610.15139v1", checked: "2026-12-09"}
  - {id: "arXiv:2609.38169", title: "STEPQuant: When and Where Errors Matter in Delta-Rule Recurrent State Quantization", url: "https://arxiv.org/html/2609.38169v2", checked: "2026-12-09"}
  - {id: "arXiv:2609.38166", title: "LeapQuant: Efficient Linear Attention with Accurate Recurrent State Quantization", url: "https://arxiv.org/html/2609.38166v1", checked: "2026-12-09"}
  - {id: "arXiv:2609.30950", title: "Low-Bit Recurrent States in Hybrid Language Models", url: "https://arxiv.org/html/2609.30950v1", checked: "2026-12-09"}
  - {id: "arXiv:2608.30386", title: "DASC: Decay-Aware State Compression for Hybrid Linear-Attention Serving", url: "https://arxiv.org/html/2608.30386v1", checked: "2026-12-09"}
  - {id: "arXiv:2608.27513", title: "DAMP: Decay-Aware Mixed-Precision Recurrent-State Quantization", url: "https://arxiv.org/html/2608.27513v2", checked: "2026-12-09"}
  - {id: "arXiv:2602.04852", title: "The Key to State Reduction in Linear Attention: A Rank-based Perspective", url: "https://arxiv.org/html/2602.04852v1", checked: "2026-12-09"}
  - {id: "arXiv:2602.02195", title: "State Rank Dynamics in Linear Attention LLMs", url: "https://arxiv.org/html/2602.02195v1", checked: "2026-12-09"}
```

The reference list contains **17** new IDs. The additional reference beyond the 16 initially counted is DASC, whose appendix also reports an INT8-plus-pruning checkpoint experiment.

## Paper evidence, newest first

```yaml
papers:
  - id: "arXiv:2612.07603"
    title: "Run Exact, Rest Compressed"
    date: "2026-12"
    result: "Qwen3.5-9B MATH-500 changes by +0.2 ± 0.8 points under restore-heavy serving with INT8 checkpoints. On zero-shot generation, STEPQuant 6-bit running state loses 7.3 points and uniform INT8 loses 43.8."
    assumption: "One FP32 running state per request. An INT8 snapshot is rounded once, with a scale per value channel, and restored to FP32."
    endpoint: "MATH-500 percentage-point change, paired over 500 problems, ±1 standard error. Fig. 2b and Table 1."
    open: "The active request still requires a full FP32 slot. On 9B the actual checkpoint is 13.5 MiB versus 49.1 MiB for a running slot."
    contradicts: "STEPQuant's near-FP32 six-bit result does not reproduce on this 9B zero-shot protocol. The checkpoint and rollout settings differ from STEPQuant's 27B experiment."

  - id: "arXiv:2612.02307"
    title: "Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual"
    date: "2026-12"
    result: "On Qwen3.5-2B at batch eight, Spectral and Plane each occupy 15.700 MiB versus 144.000 MiB dense. Their RULER losses are 0.09 and 0.26 points. At equal batch-one FP32 factor storage, a fixed basis alone scores 50.42 on RULER versus 93.70 for Plane and 94.16 for fully adaptive factors."
    assumption: "13 shared value directions plus eight adaptive directions, INT8 coefficients, FP32 bases, fixed model weights, 4K prompt budget and greedy generation."
    endpoint: "RULER and LongBench macro points, persistent MiB, resident memory and decode tokens/s. Tables 1–2 and §4."
    open: "208 rank-development prompts reappear in the full 6,500-example RULER evaluation. The 3.37-bit batch-64 measurement has no separate full quality run. At batch eight, 60.24% of LongBench output sequences change despite the small macro loss."
    contradicts: "The fully adaptive control wins RULER at equal batch-one storage. On 4B, PACE-4 leads Plane by 0.14 RULER and 0.69 LongBench points while using more estimated persistent bytes."

  - id: "arXiv:2611.38968"
    title: "Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs"
    date: "2026-11"
    result: "Qwen3.5-4B GSM8K falls from 60.0% to 4.5% at S4 round-to-nearest and recovers to 34.5% with error feedback. At S8 the corresponding scores are 34.5% and 60.0%. At S6 without feedback, 99.5% of outputs hit 4,096 tokens versus 48.5% in BF16."
    assumption: "200 thinking-mode GSM8K items. The state sweep stops at four bits. The two- and three-bit arms belong to the attention KV cache. Published paged-cache footprints exclude the live error-feedback residual."
    endpoint: "Exact-answer accuracy, cap-hit fraction, NLL in nats/token and single-needle recovery. §§5–6, Fig. 4."
    open: "S4 with feedback still loops. At 16K, S4 single-needle recovery remains 100% despite the reasoning loss. The BF16 reference and 256-token NLL decode differ from an FP32 long-generation test."
    contradicts: "Falcon-H1-1.5B S4 costs only +0.004 NLL within a 95% interval of −0.010 to +0.018. The cross-model difference supports architecture dependence but does not isolate the delta rule."

  - id: "arXiv:2611.14246"
    title: "SinkState"
    date: "2026-11"
    result: "Online SVD reduces peak recurrent memory by 1.6–2.6×. Across 24 model-task pairs the mean accuracy change is +0.3 points, with a range of −1.6 to +2.6. Four-subtask 16K RULER loses at most 0.1 point."
    assumption: "FP32 recurrent arithmetic, buffered writes, rank-adaptive SVD and CPU consolidation. Four Qwen/Nemotron hybrids from 4B to 120B."
    endpoint: "Peak state bytes, end-to-end speed, accuracy and 32K generation-cap incidence. §5, Figs. 8–11."
    open: "Peak savings are smallest on Qwen3-Next-80B. That instruct model was omitted from the 32K thinking-mode accuracy comparison."
    contradicts: "Dense FLA/Mamba-SSM are the measured rivals. A matched-byte comparison with SPARE or a sub-four-bit state codec was unverified."

  - id: "arXiv:2611.07552"
    title: "SPARE"
    date: "2026-11"
    result: "At 12.656 MiB/request on OLMo Hybrid 7B, heterogeneous state-PCA scores 61.55% across six retrieval tasks, uniform rank 60.02%, and DRRQR pruning 45.71%. Dense scores 60.10% at 50.625 MiB."
    assumption: "v3 hybrid experiment uses FP32 reduced states, offline PCA, packed head-specific ranks, BF16 weights and no recovery fine-tuning."
    endpoint: "Six-task accuracy and actual per-request state MiB. v3 Table 1. Granite H-Small goes from 61.20% to 63.59% at 144 to 36 MiB."
    open: "Uniform ranks give higher peak throughput. The performance run uses a 128-token prefix and 64 decode steps."
    contradicts: "At equal recurrent bytes SPARE-H beats coordinate pruning on OLMo, although both score 97.66% or higher on the synthetic associative task. The DRRQR paper also evaluates recovery fine-tuning."

  - id: "arXiv:2610.39931"
    title: "Low-Bit GDN Recurrent-State Quantization"
    date: "2026-10"
    result: "GGA@4 assigns INT2 to 369/768 heads on Qwen3.5-4B and 361/768 on 9B. Adding an eight-write FP8 window brings seven-task scores to 69.83% and 78.63%, versus 75.54% and 79.95% with FP32 states."
    assumption: "Gradient sensitivity to future prediction loss, dual-axis fitted codes, 32 FP16 pivot heads, BF16 weights and convolutions. The FP8 window adds storage to the historical state."
    endpoint: "Seven-task macro accuracy and generated tokens. Table 1 and appendix allocation table. On 9B AIME, mean length falls from 93.51K for STEP@4 to 43.23K for GGA@4 plus window."
    open: "A 2-bit head count does not establish a below-four-bit whole-state budget. The paper does not isolate the task-score contribution of its INT2 heads."
    contradicts: "Same-paper Qwen3.5-4B comparison gives 31.44% for STEP@4, 50.92% for GGA@4, 63.67% for STEP@4 plus window, and 69.83% for GGA@4 plus window."

  - id: "arXiv:2610.36617"
    title: "Balanced State Subspaces for Mamba-2 State Compression"
    date: "2026-10"
    result: "On Mamba-2-1.3B at a four-bit-equivalent payload, dense INT4 gives WikiText-2 PPL 34.36 and 64 retained INT8 modes give 13.40. At a two-bit-equivalent payload, layer-allocated rank averaging 32 with INT8 gives 14.77 versus dense FP32 12.39."
    assumption: "128 original modes. Same token-by-token loop. Table 23 counts retained modes times scalar width. Per-mode absmax scales are recomputed each step."
    endpoint: "WikiText-2 perplexity at 256 or 512 payload bits per original 128-mode slice. Appendix Table 23."
    open: "The matched payload excludes scale and shared-basis bytes. Dense INT2 was not a reported comparator at the two-bit-equivalent budget."
    contradicts: "At four-bit-equivalent payload, uniform-rank BASS beats layer-allocated SPAR-R on 1.3B, 13.40 versus 14.04. At two-bit-equivalent payload the ordering reverses, 15.38 versus 14.77."

  - id: "arXiv:2610.29545"
    title: "PACE"
    date: "2026-10"
    result: "On Qwen3.5-4B, PACE-4 scores 79.6% versus 80.8% FP32 and 75.2% Q-Mamba DSQ at the same 5.03 resident bits/value."
    assumption: "Column-aligned scales and an eight-token decode period. Mixed 4/8-bit heads and the decode buffer are charged separately in the paper's resident-bit model."
    endpoint: "Five-task macro accuracy, including RULER-32K. Table 1."
    open: "The all-four-bit recipe loses 9.2 points on Qwen3.6-35B-A3B, versus 1.2 points on Qwen3.5-4B."
    contradicts: "PACE-4 beats Q-Mamba DSQ at equal resident bytes on all four backbones. The strongest mixed recipe on 4B depends on buffer precision."

  - id: "arXiv:2610.15709"
    title: "Preserving Updates in Low-Bit Recurrent State Quantization"
    date: "2026-10"
    result: "A low-rank bypass retains small updates and bounded directional rounding preserves their direction. On 1.3B GDN the recall-task average rises from 30.8% for ordinary INT4 to 38.5%, against 39.4% FP32. On Mamba-2 the corresponding scores are 29.0%, 33.1%, and 37.9%."
    assumption: "Training-free, 4-bit main state plus an extra low-rank buffer. State compression is 5.3× for GDN and 4.7× for Mamba-2 relative to FP32."
    endpoint: "Recall-task accuracy, WikiText-103 PPL, state bytes and decoding throughput. Tables 2 and 4, Fig. 5."
    open: "Exact copying is already fragile at 512–1,024 tokens. The residual gap is larger on Mamba-2 and RetNet."
    contradicts: "Hadamard rotation lowers per-step error yet leaves poor long-context PPL. Direction-preserving rounding can improve the task endpoint while increasing single-step rounding error."

  - id: "arXiv:2610.15139"
    title: "When Dynamic Scaling Fails"
    date: "2026-10"
    result: "At 2,048 quantized steps, first-three-layer INT8 with the remaining layers INT2 costs +1.58/+2.00 nats on GDN-0.8B/2B. Uniform group-wise INT3 at the same modeled 4.0 bits costs +2.35/+2.52. Dynamic INT3 gives zero GDN-0.8B needle recall at 1,024 steps."
    assumption: "Matched target tokens, held-out articles, 18 test articles for layer allocation and 12 seeds for needle recall. Scale overhead is included in the matched 4.0-bit comparison."
    endpoint: "Excess NLL in nats/token and retrieval fraction by quantized decode horizon. Tables 3–5."
    open: "An all-INT2 baseline is used during selection. I could not verify its standalone held-out task score. Mamba-2's unquantized needle probe itself expires at 8,192 steps."
    contradicts: "The first three layers tie the optimized allocation exactly. Stochastic rounding adds 6.71 nats over scale-yoked INT4 on the tested GDN protocol, qualifying favorable stochastic-rounding results at other formats and horizons."

  - id: "arXiv:2609.38169"
    title: "STEPQuant"
    date: "2026-09"
    result: "At nominal @4, seven-task long-generation accuracy is 80.51% versus 80.60% FP32 on Qwen3.8-27B and 58.52% versus 61.52% on Kimi-Linear-48B. Uniform INT4 scores 12.73% and 21.63%."
    assumption: "v2 uses lifetime-weighted allocation, key-row impact, dual-axis scales and FP16 pivots. The @4 candidate widths are 2/4/6/8. Reported effective averages are 4.62 and 4.30 bits/value."
    endpoint: "Seven-task macro accuracy with BF16 weights. v2 Table 2 and Appendix C."
    open: "The two-bit units share a model with higher-precision units. Their isolated generated-answer accuracy and an average below four bits were unverified."
    contradicts: "The controlled comparison beats uniform INT8 and the paper's DAMP comparison. The much weaker Qwen3.5 results in GGA demonstrate model and protocol dependence."

  - id: "arXiv:2609.38166"
    title: "LeapQuant"
    date: "2026-09"
    result: "At four bits, mean accuracy across 12 model-task pairs is 60.4%, versus 75.5% FP32 and 22.9% for the per-step TurboQuant comparator. At eight bits LeapQuant reaches 75.5%."
    assumption: "Writeback every 16 tokens, eight FP16 compensator tokens at four bits, FP32 smoothing scales, and a buffer for recent real-token updates."
    endpoint: "Accuracy across AIME, GPQA, LiveCodeBench and MMLU on two Qwen hybrids and Kimi. Table 1 and §4."
    open: "At four bits every Kimi task stays within 1.1 points of FP32, while the cross-model average loses 15.1. A four-bit residual understates the complete state cost."
    contradicts: "Windowed writeback with compensators substantially beats per-step MXFP4 and TurboQuant. The comparison changes both the representation and writeback interval."

  - id: "arXiv:2609.30950"
    title: "Low-Bit Recurrent States in Hybrid Language Models"
    date: "2026-09"
    result: "At two-bit mean payload and a 64-token writeback interval, Kimi costs +0.003 nats/token at 2.148 total bits and Qwen3.6 costs +0.057 at 2.5 total bits. At three-bit payload the losses are +0.002 and +0.012. Kimi 16K multi-value recovery is 0.90 versus 1.00 FP32."
    assumption: "Row-wise KDA permits one-bit sign codes. GDN normally enforces a two-bit floor per head, making its two-bit-mean result uniform block quantization. No unquantized residual survives writeback. Most NLL windows contain 2K tokens."
    endpoint: "WikiText excess NLL and RULER value recovery; §§3–5, Tables 1–3. The retrieval test writes every 64 prompt tokens and every answer token."
    open: "The main per-token NLL comparison starts at four-bit mean. Eight windows overlap rule-selection data there. The paper reports simulated formats and no packed-kernel timing."
    contradicts: "At two bits on Nemotron, TurboQuant gives +0.098 nats versus +0.306 for the proposed allocation. On Qwen3.6, permitting one-bit heads at two-bit mean raises loss to +0.219 with decay weighting or +1.42 with raw-range allocation. Kimi's fitted block rival recovers 0.76 of multi-value answers."

  - id: "arXiv:2608.30386"
    title: "DASC"
    date: "2026-08"
    result: "Decay-based selection yields 2.63× checkpoint capacity on Kimi-KDA. Combining selection with INT8 checkpoint values gives 8.11× capacity; AIME is 62.19% versus 60.73% dense."
    assumption: "Cached prefix checkpoints omit short-horizon channels or heads. The restored active temporal state is FP32. Capacity includes scales, convolution state and allocator slots."
    endpoint: "Matched-HBM checkpoint capacity, time to first token and generated-task accuracy. Tables 3–4 and Appendix E."
    open: "Refreshing an omitted suffix costs time. At a fixed 899 slots, replaying 16 tokens costs 67 ms per hit, rising to 426 ms for the most aggressive tested threshold."
    contradicts: "INT8 storage alone gives 3.88× capacity. The 8.11× result measures checkpoint pruning plus quantization and cannot be transferred to live writeback."

  - id: "arXiv:2608.27513"
    title: "DAMP"
    date: "2026-08"
    result: "On Qwen3.6-35B-A3B, AIME 2026 is 85.46% FP32, 0.03% NVFP4, 0.07% uniform INT4, and 83.82% with DAMP INT8/FP16 at 9.9 effective bits."
    assumption: "Offline selection of high-risk channels uses expected error and slow decay. Effective storage includes scales and zero points. In this paper SR in Table 1 denotes scaling and reordering."
    endpoint: "Generated reasoning and code accuracy, effective bits/value and decoding time per output token. v2 Table 1."
    open: "AIME nearly collapses under four-bit per-step storage even though some other tasks retain measurable accuracy. The strongest recipe averages 9.9 bits."
    contradicts: "Chen and He's small two-bit Qwen3.6 WikiText loss uses 64-token writeback. The two papers measure different horizons and endpoints."

  - id: "arXiv:2602.04852"
    title: "The Key to State Reduction in Linear Attention"
    date: "2026-02"
    result: "After removing 75% of the GDN-1.3B state dimensions and recovery fine-tuning, gradient pruning scores 26.9% retrieval and DRRQR 26.1%, against 40.3% dense. Zero-shot averages are 56.8%, 56.2%, and 59.4%."
    assumption: "Structured query/key dimension removal, with LoRA recovery for Table 1. State scalar precision is not the experimental variable."
    endpoint: "Retrieval and zero-shot accuracy plus WikiText and LAMBADA PPL. Tables 1–2."
    open: "At high compression retrieval loses much more than the general zero-shot average. Comparisons depend on whether recovery training is allowed."
    contradicts: "Rank-optimal DRRQR loses to gradient pruning on retrieval at 75% removal. SPARE's matched-byte comparison independently favors a learned subspace over unrecovered coordinate pruning."

  - id: "arXiv:2602.02195"
    title: "State Rank Dynamics in Linear Attention LLMs"
    date: "2026-02"
    result: "On Qwen3-Next-Instruct, pruning high-rank heads changes NIAH from 93.8% to 90.6% and GSM8K from 100.0% to 96.9%. Pruning low-rank heads gives 46.9% NIAH. The paper reports 38.9% KV-state memory reduction for joint rank-norm pruning."
    assumption: "Training-free head selection using rank and norm structure. Retained heads keep their native representation."
    endpoint: "Head-removal accuracy ablations, Table 1 and §5.3."
    open: "The saturation-based explanation is a hypothesis. Repetitive synthetic inputs disturb the observed rank stratification. Equal resident bytes versus a scalar codec were unverified."
    contradicts: "Direct head removal reverses the simple ranking by effective rank: the low-rank heads are more costly to remove. This does not conflict with compressing dimensions within a retained head."
```

## Lowest reported width and loss against the paper’s reference

Score changes are compressed minus reference in **percentage points**. Positive excess NLL and PPL indicate worse language modeling. “Effective” uses the denominator specified in each row. In particular, a bit per retained coefficient, a bit per original dense entry, and a byte of peak resident memory measure different quantities.

| Paper | Lowest state width or storage setting verified | Model | Endpoint at that setting | Change from reference |
|---|---|---|---|---|
| [StateTier](https://arxiv.org/pdf/2612.07603) | 6-bit running comparator. Own recipe uses INT8 resting / FP32 running | Qwen3.5-9B | MATH-500 | Running STEPQuant-6 **−7.3**. Own recipe **−0.6 ± 0.9** zero-shot, **+0.2 ± 0.8** restore-heavy |
| [Shared basis + adaptive residual](https://arxiv.org/html/2612.02307v1) | INT8 coefficients. **3.37** persistent bits/original entry at B64, **3.49** at B8 | Qwen3.5-2B | Plane, RULER 4K / LongBench 4K | At B8 **−0.26 / −0.062**. B64 quality delta unverified. At B64, throughput is 2,141 versus 2,114 tokens/s dense |
| [Joint KV/state](https://arxiv.org/html/2611.38968v1) | 4-bit whole state | Qwen3.5-4B / Falcon-H1-1.5B | GSM8K and WikiText NLL | Qwen GSM8K **−55.5** ordinary, **−25.5** with feedback. Ordinary S4 NLL **+0.825 / +0.004** versus BF16 |
| [SinkState](https://arxiv.org/html/2611.14246v1) | FP32 reduced factors, peak memory 0.38–0.63 of dense | Qwen 9B/80B, Nemotron 4B/120B | Six-task accuracy | **+0.3** mean, range **−1.6 to +2.6**. Worst 16K RULER change **−0.1** |
| [SPARE](https://arxiv.org/html/2611.07552v3) | FP32 retained values. v3 hybrid comparison at 4× state reduction | OLMo Hybrid 7B / Granite H-Small | Six-task retrieval mean | SPARE-H **+1.45 / +2.39**. Earlier [v1 Table 1](https://arxiv.org/html/2611.07552v1) also tests 8× on pure GDN-1.3B, with associative retrieval **−13.67** |
| [GGA + PW](https://arxiv.org/html/2610.39931v1) | **2-bit heads** inside nominal @4, with FP16 pivots and optional FP8 window | Qwen3.5-4B / 9B | Seven-task macro | GGA@4 **−24.62 / −12.69**. With PW-S8 **−5.71 / −1.32** |
| [Balanced State Subspaces](https://arxiv.org/html/2610.36617v2) | **2 payload bits/original mode**, using 32 of 128 modes at INT8. Lowest dense arm INT4 | Mamba-2-130M / 370M / 1.3B | WikiText-2 PPL | SPAR-R+INT8 **+9.28 / +2.82 / +2.38 PPL**. Dense INT4 on 1.3B **+21.97 PPL** |
| [PACE](https://arxiv.org/html/2610.29545v1) | 4-bit codes, **5.03 resident bits/value** | Qwen3.5-4B / 9B / 27B and Qwen3.6-35B | Five-task macro | **−1.2 / −4.5 / −3.3 / −9.2** |
| [Preserving Updates](https://arxiv.org/html/2610.15709v1) | 4-bit main state plus low-rank bypass | 1.3B GDN / GLA / Mamba-2 / RetNet | Table 4 recall-task mean | **−0.9 / −1.0 / −4.8 / −4.1** |
| [Dynamic Scaling](https://arxiv.org/html/2610.15139v1) | INT2 baseline and mixed INT2/8. Uniform INT3 directly scored | GDN-0.8B / 2B, Mamba-2-1.3B | NLL at 2,048 steps and NIAH at 1,024 | Mixed INT2/8 **+1.58 / +2.00 nats**. Uniform INT3 NIAH **−100** on 0.8B, **about −92** on Mamba. Standalone INT2 delta unverified |
| [STEPQuant](https://arxiv.org/html/2609.38169v2) | 2-bit allocation candidates, nominal @4, **4.62 / 4.30 effective** | Qwen3.8-27B / Kimi-Linear-48B | Seven long-generation tasks | **−0.09 / −3.00** |
| [LeapQuant](https://arxiv.org/html/2609.38166v1) | 4-bit residual plus FP16 compensators, scales and recent updates | Qwen3.5-9B / 35B-A3B, Kimi-Linear-48B | 12 model-task mean | **−15.1** overall. Every Kimi task is within **1.1** points |
| [Low-Bit Recurrent States](https://arxiv.org/html/2609.30950v1) | **1-bit units, 2-bit mean**. Kimi **2.148** and Qwen **2.5** bits/value including metadata | Kimi-Linear-REAP-35B / Qwen3.6-35B | WikiText NLL at 64-token writeback. Kimi RULER 16K | **+0.003 / +0.057 nats**. Kimi multi-key **0**, multi-value **−10** points. Qwen one-bit-head-floor ablation **+0.219 nats** |
| [DASC](https://arxiv.org/html/2608.30386v1) | INT8 retained checkpoint channels, FP32 active state. **8.11×** complete checkpoint capacity | Kimi-Linear | AIME with checkpoint reuse | **+1.46** observed, 62.19% versus 60.73% |
| [DAMP](https://arxiv.org/html/2608.27513v2) | 4-bit comparator: NVFP4 **4.5 effective**, INT4 **6.0 effective** | Qwen3.6-35B-A3B | AIME 2026 | NVFP4 **−85.43**, INT4 **−85.39**. DAMP at 9.9 effective bits **−1.64** |
| [Rank-based state reduction](https://arxiv.org/html/2602.04852v1) | 75% of dimensions removed, native retained values | Gated DeltaNet-1.3B | Post-recovery retrieval average | Gradient pruning **−13.4**, DRRQR **−14.2** |
| [State Rank Dynamics](https://arxiv.org/html/2602.02195v1) | Entire heads dropped, native retained values | Qwen3-Next-Instruct | NIAH | High-rank-head removal **−3.2**, low-rank-head removal **−46.9** |
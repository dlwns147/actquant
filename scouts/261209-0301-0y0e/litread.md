**On Qwen3.5-2B and 4B, the evidence distinguishes three ways retrieval can fail.** Rounding the stored attention KV can damage the record being looked up. Rounding the recurrent state over many decode steps can damage retrieval even with the attention cache intact. A Gated DeltaNet block can also change *which record a later attention layer queries*. On 2B, transplanting the relevant recurrent block redirected 100% of tested prompts to the donor’s target. On 4B it redirected 70%, and removing the block still left 94% retrieval accuracy. This difference matters for transferring a precision ranking from 2B to 4B. [Address-block interventions, Table 3](https://arxiv.org/html/2611.01909v1) · [Decode-horizon experiment, Table 5](https://arxiv.org/html/2610.15139v2) · [HybridQuant, §6.6](https://arxiv.org/html/2611.38968v1)

**For reasoning, the strongest direct 4B evidence concerns recurrent writeback.** With weights held fixed, HybridQuant’s eight-bit state lowered GSM8K from 60.0% to 34.5%. Error feedback restored it to 60.0%. ReplaySSM independently held the low-precision read format fixed and changed the precision used for future updates. At 128K tokens, that reduced output KL from 0.136 to 0.0038. Neither experiment identifies an attention or GDN key-producing weight whose protection buys greater accuracy at the same total resident bytes. I found 14 new papers, but no verified 2B/4B comparison that makes that exchange against HybridQuant, GGA, PACE, and STEPQuant. [HybridQuant, Table 1 and limitations](https://arxiv.org/html/2611.38968v1) · [ReplaySSM, §7.4](https://arxiv.org/html/2610.13778v1)

### Which weights produce each key

| Path | What the checkpoint and forward pass do | What the intervention would change |
|---|---|---|
| Full-attention key | `self_attn.k_proj` produces K from the incoming hidden state, followed by per-head `k_norm` and rotary position embedding before the cache update. `v_proj` separately produces V. | Rounding `k_proj.weight` changes every key it produces. Rounding stored K acts after normalization and rotation. A joint K/V experiment cannot attribute its loss to K alone. |
| Full-attention query | `self_attn.q_proj` produces both the query and a sigmoid output-gate input, split **within each head**. The query undergoes `q_norm` and rotary embedding. | Rounding the entire `q_proj.weight` perturbs both lookup scores and output gating. Only the query rows isolate the query projection. |
| GDN query, key, and value | `linear_attn.in_proj_qkv` has distinct Q, K, and V row ranges. Its output passes through a width-four **depthwise** causal `conv1d` and SiLU. The recurrent kernel L2-normalizes Q and K. K reads the decayed state to compute the value correction and sets the direction of the write. Q reads the updated state. | The K rows and their convolution filters both produce the recurrent key. The Q rows affect readout. Rounding the fused matrix perturbs all three paths. The persistent matrix stores their accumulated writes rather than a list of historical keys. |
| GDN gates and convolution history | `in_proj_a`, `A_log`, and `dt_bias` determine decay. `in_proj_b` determines write strength. `in_proj_z` gates the normalized output. The short convolution history and the recurrent matrix are distinct request-local tensors. | Gate rounding changes retention, update strength, or output amplitude. Clearing convolution history changes the recent inputs available to the filters. That intervention cannot establish the effect of rounding `conv1d.weight`. |

The 2B checkpoint has **18 GDN and 6 full-attention layers**, 2 attention KV heads, and 16 GDN key and value heads. The 4B checkpoint has **24 GDN and 8 full-attention layers**, 4 attention KV heads, and 16 GDN key heads shared across 32 value heads. Both use 256-dimensional full-attention heads and 128-dimensional recurrent keys and values. [Transformers forward pass](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py) · [Official 2B configuration](https://huggingface.co/Qwen/Qwen3.5-2B/blob/main/config.json) · [Official 4B configuration](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json)

### What the published byte comparisons establish

| Comparator | Published accounting | Consequence for the comparison |
|---|---|---|
| **HybridQuant** | At 512 tokens on 4B, KV4/state6 occupies 13.6 MB of nominal payload against 41.9 MB for BF16 caches. Error feedback needs a further 16 bits per state element per active request. | From the paper’s geometry, the live residual is **24 MiB**. Adding it gives about **38.8 MB, or 92.5%** of the BF16 cache payload during active decode. KV4/state8 with feedback similarly reaches **100%** at this length. These are derived payload figures before scales, convolution history, weights, and allocator overhead. The reported 32% and 40% describe the payload without the live residual. The joint KV4/state8 GSM8K cell was never scored. [§§4.3, 6.3 and 8](https://arxiv.org/html/2611.38968v1) · [Authors’ code and results](https://github.com/skytinstone/hybridquant) |
| **GGA** | On 4B, GGA@4 costs **4.753 bits/state value**, rising to **5.784** with the eight-step pure-write queue. STEP@4 in the same implementation costs **4.758** or **5.790** respectively. The layout charges scales, FP16 pivots, and reserved queues, including queues reserved for pivot heads. | This is a close state-byte comparison between allocation methods. It provides no measured exchange rate between a state bit and a bit in `k_proj` or `in_proj_qkv`. [GGA, Appendix B, Table 3](https://arxiv.org/html/2610.39931v1) |
| **PACE** | At **6.44 resident bits/state value** on 4B, key-axis head allocation scored **81.52 IFEval / 7.687 perplexity**. DAMP-style channel protection scored **79.48 / 8.003**. At the same budget on 27B, IFEval favored channel protection, **79.85 vs 78.00**. | PACE counts its decode buffer. Its matched-state-byte ranking changes with checkpoint and endpoint. The equal-byte result on 4B does not include a competing weight allocation. [PACE, Tables 2–3](https://arxiv.org/html/2610.29545v1) |
| **STEPQuant** | Its published six-bit Qwen implementation uses **29,999,104 packed bytes per request**, or **28.609 MiB**, against **144 MiB** of FP32 recurrent pages. The packed figure includes codes, scales, and pivots. | This is a concrete packed-page measurement for the reported serving configuration. The 144 MiB denominator cannot be transferred to 2B or 4B: their configurations imply **18 MiB and 48 MiB** of FP32 recurrent matrices respectively, before convolution history. [STEPQuant serving appendix](https://arxiv.org/html/2609.38169v1) · [2B configuration](https://huggingface.co/Qwen/Qwen3.5-2B/blob/main/config.json) · [4B configuration](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json) |

### Search and paper records

Dates below use the first arXiv submission month. In particular, NCA has a December identifier and a November 30 submission. The records distinguish a published comparison from an apparent disagreement caused by a different intervention. Code links identify released artifacts inspected through the web. No experiments were run.

```yaml
searches:
  - query: "Qwen3.5 hybrid attention recurrent quantization reasoning retrieval weight KV quantization Qwen3.5 4B arxiv precision ablation"
    where: "arXiv, author repositories, primary-paper references"
    hits: ["arXiv:2611.38968 HybridQuant", "arXiv:2609.04434 split-prefill", "arXiv:2610.13778 ReplaySSM", "arXiv:2608.27513 DAMP"]
    open: "Which key-producing weight pays for itself in downstream accuracy when charged against live inference memory?"
  - query: "Qwen3.5 2B 4B modeling_qwen3_5 in_proj_qkv conv1d k_proj config transformers"
    where: "Hugging Face Transformers source and official Qwen checkpoints"
    hits: ["Qwen3_5Attention.forward", "Qwen3_5GatedDeltaNet.forward", "Qwen/Qwen3.5-2B and Qwen/Qwen3.5-4B config.json"]
    open: "The code establishes tensor identity and order of operations. It supplies no accuracy ranking."
  - query: "Gated DeltaNet hybrid W4A4 quantization NVFP4 impulse arxiv Qwen3.5 projections"
    where: "arXiv, full-text tables and appendices"
    hits: ["arXiv:2609.04098 Minima", "arXiv:2606.06034 quantized GDN inversion"]
    open: "The strongest projection replay groups GDN Q/K/V and preserves the convolution weights."
  - query: "HybridQuant references on scale-state feedback, preserving updates, LoReS, LeapQuant, and Qwen3.5-4B target quantization"
    where: "Citation follow-up from arXiv:2611.38968, references 10, 13, 16, 22, 23"
    hits: ["arXiv:2610.15139", "arXiv:2607.04244", "arXiv:2610.15709", "arXiv:2611.01864", "arXiv:2609.38166"]
    open: "Protocols vary in decode horizon, write frequency, residual precision, and whether checkpoints persist for prefix reuse."
  - query: "Qwen3.5 hybrid retrieval query construction, convolution cache intervention, non-uniform KV compression"
    where: "arXiv and full-text retrieval, ablation, and limitations tables"
    hits: ["arXiv:2611.01909 Who Asks, Who Answers", "arXiv:2612.08134 Locating Visual Information", "arXiv:2612.00550 Native Compressed Attention"]
    open: "Removal, transplantation, visual-token quantization, and learned compression answer different causal questions."

refs:
  - {id: "arXiv:2612.08134", title: &visual "Locating Visual Information in Hybrid Linear-Attention Vision-Language Models: Training-Free Interventions on the KV Cache, Recurrent State and Convolution Cache", url: "https://arxiv.org/html/2612.08134v1", checked: "2026-12-09"}
  - {id: "arXiv:2612.00550", title: &nca "Native Compressed Attention: Trainable Attention with Non-Uniform KV Compression", url: "https://arxiv.org/html/2612.00550v1", checked: "2026-12-09"}
  - {id: "arXiv:2611.38968", title: &joint "Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs", url: "https://arxiv.org/html/2611.38968v1", code: "https://github.com/skytinstone/hybridquant", checked: "2026-12-09"}
  - {id: "arXiv:2611.01909", title: &address "Who Asks, Who Answers: Linear Attention Builds the Query in Hybrid Language Models", url: "https://arxiv.org/html/2611.01909v1", checked: "2026-12-09"}
  - {id: "arXiv:2611.01864", title: &lores "Quantizing Recurrent Language Models Is Easier Than You Think", url: "https://arxiv.org/html/2611.01864v1", checked: "2026-12-09"}
  - {id: "arXiv:2610.15709", title: &updates "Preserving Updates in Low-Bit Recurrent State Quantization", url: "https://arxiv.org/html/2610.15709v1", checked: "2026-12-09"}
  - {id: "arXiv:2610.15139", title: &scales "When Dynamic Scaling Fails: A Scale-State Feedback Governs Recurrent-State Quantization in Linear-Attention and SSM LLMs", url: "https://arxiv.org/html/2610.15139v2", checked: "2026-12-09"}
  - {id: "arXiv:2610.13778", title: &replay "ReplaySSM: Cache SSM Inputs, Not State", url: "https://arxiv.org/html/2610.13778v1", code: "https://github.com/Johnny-Liou/ReplaySSM", checked: "2026-12-09"}
  - {id: "arXiv:2609.38166", title: &leap "LeapQuant: Efficient Linear Attention with Accurate Recurrent State Quantization", url: "https://arxiv.org/html/2609.38166", checked: "2026-12-09"}
  - {id: "arXiv:2609.04434", title: &split "What Attention Recalls and Recurrence Controls in Hybrid Language Models", url: "https://arxiv.org/html/2609.04434v1", code: "https://github.com/kirillTerra/split-prefill", checked: "2026-12-09"}
  - {id: "arXiv:2609.04098", title: &minima "Why Gated DeltaNet Survives 4-Bit Quantization: NVFP4 W4A4 for the Recurrent Half of a Hybrid 27B LLM", url: "https://arxiv.org/html/2609.04098v1", checked: "2026-12-09"}
  - {id: "arXiv:2608.27513", title: &damp "DAMP: Decay-Aware Mixed-Precision Recurrent-State Quantization", url: "https://arxiv.org/abs/2608.27513", checked: "2026-12-09"}
  - {id: "arXiv:2607.04244", title: &target "Quantize the Target, Quantize the Drafter: Efficient Inference with Qwen3.5-4B", url: "https://arxiv.org/html/2607.04244v2", code: "https://github.com/nota-github/adaptfm-quant-dflash", checked: "2026-12-09"}
  - {id: "arXiv:2606.06034", title: &inverse "When Good Enough Is Optimal: Multiplication-Only Matrix Inversion Approximation for Quantized Gated DeltaNet", url: "https://arxiv.org/html/2606.06034v1", checked: "2026-12-09"}

papers:
  - id: "arXiv:2612.08134"
    title: *visual
    date: "2026-12"
    result: "On 0.8B reading tasks, storing every visual token at four bits retained 98–100% of the image-derived accuracy gain. Keeping one quarter of tokens at 16 bits retained 31–48% at equal nominal cost. On 4B, removing visual KV left at most 6% of the reading gain."
    assumption: "One intervention after the final image token. The question and generated answer then read the altered memories."
    endpoint: "Fraction of image-derived accuracy gain relative to no-image and intact runs. The 4B check used 100 samples per task. Table 4 and §7."
    open: "The separate state/convolution intervention was run on 0.8B only. Clearing convolution history confounds loss of visual content with disruption of the filter input. Storage was simulated."
    contradicts: "Directly beats equal-cost visual-token dropping on these reading tasks. The benefit of error feedback seen in HybridQuant's long reasoning decode did not appear after this one-time visual intervention."

  - id: "arXiv:2612.00550"
    title: *nca
    date: "2026-11"
    result: "At 4× KV compression on Qwen3.5-4B, 128K RULER scored 95.01 vs 94.87 dense, while 128K HELMET scored 48.37 vs 52.83. At 256K, RULER fell to 89.26 vs 94.33."
    assumption: "Learned token retention and summaries, per-head budgets, 2,000 training steps, and 12.4M additional parameters on 4B. The Table 2 model trained at 64K."
    endpoint: "Benchmark score points at fixed context and KV compression ratio. Tables 1–2 and §4.2."
    open: "Hard multi-key retrieval and QA account for much of the 256K loss. Added weights and training distinguish this from post-training cache rounding."
    contradicts: "At 4×, long-reasoning scores averaged over two hybrids were 72.4 for NCA vs 67.1 for the strongest listed baseline, Random Attention. This comparison fixes the cache ratio, not total resident bytes."

  - id: "arXiv:2611.38968"
    title: *joint
    date: "2026-11"
    result: "State-only four-bit rounding raised loss by 1.808 nats/token on 2B and 0.825 on 4B. KV-only four-bit rounding raised it by 0.011 and 0.001 respectively. On 4B, state8 lowered GSM8K from 0.600 to 0.345. KV4/state6 with feedback scored 0.555, losing 35 previously correct problems and gaining 26."
    assumption: "BF16 weights, asymmetric group-128 fake quantization, full-precision chunked prefill, one boundary-state write, then state rounding every decode token. K and V share the selected bit width."
    endpoint: "Teacher-forced excess NLL, 200-problem thinking-mode GSM8K exact match, and 50 retrieval prompts per length at 4K and 16K. Table 1 and §§6.3–6.6."
    open: "One GSM8K seed. Joint KV4/state8 with feedback was untested on GSM8K. The 32K frontier extrapolates memory while holding the 512-token loss fixed. The unusually high state4 loss at 2B remains unexplained."
    contradicts: "Four-bit state left 4B retrieval at 0.96/1.00 at 4K/16K, whereas Jiang finds retrieval collapse under prolonged quantized decode. Prompt length and repeated state writes differ. HybridQuant did not run GGA, PACE, or STEPQuant inside its joint allocation."

  - id: "arXiv:2611.01909"
    title: *address
    date: "2026-11"
    result: "At 2B, removing recurrent block G3 left retrieval accuracy 0.41 and transplanting its output redirected 1.00 of prompts. At 4B, the corresponding G4 results were 0.94 and 0.70. On 4B the guided attention readers were layers 19, 23, and 27."
    assumption: "Controlled associative retrieval. The donor and receiver prompts request different entries. The transplant acts on the final-position block output."
    endpoint: "Removal accuracy and donor-target redirection fraction, Table 3. These have different denominators and interpretations."
    open: "Block intervention does not identify the responsible Q/K row, convolution coefficient, or gate. Later readers can compensate for removal on 4B."
    contradicts: "Qualifies an attention-only interpretation of split-prefill. Attention can store the answer while a recurrent block constructs the query that selects it. The two interventions are compatible."

  - id: "arXiv:2611.01864"
    title: *lores
    date: "2026-11"
    result: "On Qwen3.5-9B at batch 64, switching FP32 to INT8 state reduced time per output token from 9.60 to 8.67 ms with BF16 weights and from 9.57 to 8.59 ms with rotated INT4 weights. At batch one under INT4 weights the change was 5.70 to 5.67 ms."
    assumption: "H100 vLLM, BF16 activations, group-128 weight-only GPTQ for W4, and stochastic state rounding with value-axis grouping. The timing sweep used short prompts."
    endpoint: "Median milliseconds per output token, seven repetitions. Appendix timing protocol and Table 24. The controlled weight/activation outlier study used separate 1.3B models."
    open: "The crossed weight/state timing table gives no matched-byte retrieval or reasoning comparison on 2B/4B."
    contradicts: "PACE's 4B ablation favored key-axis groups over value-axis groups at equal width. LoReS uses a different rounding rule, model, and decode protocol. A common-protocol reversal was unverified."

  - id: "arXiv:2610.15709"
    title: *updates
    date: "2026-10"
    result: "At 8K on the tested GDN, PG-19 perplexity was 220.36 for INT4, 137.94 with Hadamard, 72.28 with low-rank bypass and bounded directional rounding, and 66.84 for FP32."
    assumption: "A low-rank buffer accumulates small updates. The rounding rule corrects selected reversals in update direction and can increase instantaneous rounding error."
    endpoint: "PG-19 perplexity, §4 comparison table. Effective state rates were 4.50 bits/value for both INT4 controls and 5.25 for the proposed method."
    open: "Part of the gain comes with additional storage. The GDN result does not establish a generated-answer ranking on Qwen3.5-2B/4B."
    contradicts: "Its rounding ablation shows that larger one-step rounding error can improve model behavior. Its main PG-19 comparison does not establish a win over an equal-byte GGA or PACE configuration."

  - id: "arXiv:2610.15139"
    title: *scales
    date: "2026-10"
    result: "On Qwen3.5-2B, dynamic INT4 state yielded needle recall 1.00, 0.17, 0.00, and 0.00 after 0, 1,024, 2,048, and 4,096 quantized decode steps. INT8 yielded 1.00 at all four horizons."
    assumption: "Per-step symmetric state fake quantization, unchanged weights, 12 paired seeds, and an FP32-state reference. The oracle-scale diagnostic uses a full-precision trajectory."
    endpoint: "Fraction of needles recovered, Appendix Table 5. In a separate loss diagnostic, oracle scales removed norm explosion but recovered only 1.8 of 5.4 lost nats."
    open: "No 2B result at 8,192 decode steps. Reference-derived scales are diagnostic. Most of the functional loss survived removal of the norm instability."
    contradicts: "Shows a failure case for extrapolating HybridQuant's short-answer retrieval result to prolonged state writeback. It also limits explanations based solely on outliers or scale explosion."

  - id: "arXiv:2610.13778"
    title: *replay
    date: "2026-10"
    result: "On 4B at 128K, keeping NVFP4 reads and using FP32 for the recurrence reduced output KL from 0.136 to 0.0038. On GPQA-Diamond, shared NVFP4 with stochastic rounding was 3.2 points below FP32 on 4B. NVFP4 reads with a separate FP16 recurrence were 0.7 points above FP32."
    assumption: "Full-precision prefill, a 16-token replay window, and separate read/update checkpoints in the split configuration. Qwen3.5-4B weights stay BF16."
    endpoint: "Teacher-forced output KL and generated-answer accuracy difference in percentage points. §7.4 and Table 2."
    open: "The second checkpoint and replay ring consume live bytes. The positive 0.7-point estimate alone does not establish superiority to FP32."
    contradicts: "The shared-checkpoint control directly establishes a cost from feeding low-precision reads back into updates. This addresses a mechanism that Minima's single-impulse experiment leaves open."

  - id: "arXiv:2609.38166"
    title: *leap
    date: "2026-09"
    result: "On Qwen3.5-9B, AIME accuracy was 87.9% for FP32, 72.1% for BF16 state rewritten each step, below 4% for per-step FP8 or INT8, and 87.9% for eight-bit LeapQuant."
    assumption: "Window-boundary quantization, high-precision buffered updates, high-precision compensator tokens, and smoothing. Published accuracy includes their combined effect."
    endpoint: "AIME accuracy, Tables 1–2. Boundary storage is 1.19 bytes/element including compensators and scales. A 16-token active update buffer adds roughly 8 KiB/head/layer."
    open: "The 3.4× figure applies to boundary checkpoints. Active requests also carry a buffer, and prefix-cache reuse changes the serving savings. Direct 2B/4B verification was absent."
    contradicts: "Per-step eight-bit baselines fail badly on this reasoning task. The best listed six-bit baseline, TurboQuant, averaged 60.1% against 84.4% for LeapQuant across the reported model–task pairs. Nominal bit width does not equal resident cost."

  - id: "arXiv:2609.04434"
    title: *split
    date: "2026-09"
    result: "On 4B, full/recurrence-only/KV-only accuracy was 1.00/0.00/0.89 for dictionary lookup and 1.00/0.00/0.98 for list indexing. For language following it was 0.97/0.70/0.01. In crossed-cache trials, retrieved value followed the KV donor and output language followed the recurrent donor in both directions."
    assumption: "Context prefill is complete before removing or swapping memories. Subsequent question and answer tokens still run through the model."
    endpoint: "Task accuracy and donor-following fraction. Table 1 and appendix state-swap table. Accepted to Findings of EMNLP 2026."
    open: "A cache deletion is a large intervention. It does not give a low-bit precision threshold or identify the projection that encoded the queried record."
    contradicts: "The later Address-block result qualifies a broad reading that recurrence is dispensable for retrieval. One experiment localizes stored answer content, the other the computation that directs a reader to it."

  - id: "arXiv:2609.04098"
    title: *minima
    date: "2026-09"
    result: "On Qwen3.8-27B, quantizing one GDN projection at a time gave median layer-output errors of 10.4% for fused QKV, 9.9% for z, 12.7% for out, 2.1% for decay projection a, and 2.6% for write-strength projection b. W4A16 gave more output error than W16A4 for every projection."
    assumption: "NVFP4 with 16-element blocks. The replay used 96 layer/sequence cases of 8K tokens. The deployed model quantized 496 linear tensors while retaining BF16 conv1d, norms, A_log, and dt_bias."
    endpoint: "Relative layer-output error in Table 3. On the complete model the five-task average was 0.52 points below BF16, with a 17.5 GiB checkpoint."
    open: "The Q/K/V rows were perturbed together. Convolution weights were preserved. The replay endpoint is layer-output error on 27B, leaving isolated 2B/4B key-weight effects unverified."
    contradicts: "Challenges the Unsloth and RadixArk recipes' protection of a/b on this model. The result coexists with DAMP and STEPQuant because those methods round stored state repeatedly."

  - id: "arXiv:2608.27513"
    title: *damp
    date: "2026-08"
    result: "On Qwen3.6-35B at a fixed mean of 16 protected key channels per head, changing fast/slow-head allocation from 16/16 to 4/28 reduced state relative RMSE from 0.008748 to 0.007979, while AIME accuracy fell from 83.65% to 81.46%."
    assumption: "Offline channel selection, FP16 protected state channels, INT8 remainder. The default layout uses 9.875 bits/state value. These key channels are coordinates of the stored matrix."
    endpoint: "Held-out trajectory relative RMSE and AIME 2026 accuracy, v1 Appendix Table 7. The averages charge the same count of protected channels."
    open: "In GDN, persistence is shared within a head, so multiplying by persistence cannot change the within-head channel ranking. Transfer of this ablation to 2B/4B was unverified."
    contradicts: "Its matched-budget ablation reverses the ranking obtained from state RMSE. PACE later found that 4B head allocation beat its adapted INT4 DAMP control, with a different result on 27B IFEval."

  - id: "arXiv:2607.04244"
    title: *target
    date: "2026-07"
    result: "On Qwen3.5-4B, BF16/AWQ-INT4/distilled-INT4 scored 68.04/65.57/66.10% on MMLU-Pro, 82.49/80.46/82.85% on IFEval, and 67.98/65.36/66.26% on GPQA-Diamond."
    assumption: "The distilled target retains the original AWQ quantization grid. Training used about 440M teacher-generated tokens. Drafter training and quantization are separate interventions."
    endpoint: "Target-model task accuracy, Table 3. GPQA reports five runs. IFEval's competition threshold was 81.4%."
    open: "The target-model comparison shows an effect of weight quantization and recovery on the same grid. It does not localize that effect to attention keys, GDN keys, gates, or convolution."
    contradicts: "The original AWQ target missed the IFEval threshold and the distilled target passed. The paper's headline 6.978× competition speedup includes speculative decoding and cannot be attributed to target-weight rounding."

  - id: "arXiv:2606.06034"
    title: *inverse
    date: "2026-06"
    result: "On 4B, standard Flash Linear Attention at full precision scored 8.89 WikiText-2 perplexity and 74.77% RealWorldQA. Under W4A16 these became 9.66 and 73.33%. Substituting the proposed inverse at W4A16 yielded 9.67 and 72.81%."
    assumption: "W4A16 language decoder, W8A16 visual decoder, thinking disabled. The intervention changes the chunkwise triangular inverse. The floating-point 2B comparison gave 11.07 perplexity for both kernels."
    endpoint: "Validation perplexity and task accuracy, Tables 2–3. The quantized table includes 0.8B and 4B."
    open: "The quantized table provides no 2B weight result and no persistent-state or KV-byte sweep. The kernel comparison cannot isolate upstream key rounding."
    contradicts: "Table 3 qualifies the prose claim about RealWorldQA. The proposed inverse improves 0.8B from 56.08% to 60.39%, but the 4B result moves from 73.33% to 72.81% against the same W4A16 FLA control."
```
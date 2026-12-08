**The strongest three-method comparator set for Qwen3.5-2B/4B is Minima for weights and activations, HybridQuant for the joint KV/state split, and GGA with PW-S8 for mixed-precision recurrent state.** HybridQuant has the closest published experiment to the project’s target and released Transformers 5 code for both sizes. Its headline 32% cache figure needs one correction for active decoding: error feedback also requires a 16-bit residual per recurrent-state value. GGA has the strongest direct state-allocation result I verified on 4B. Minima supplies the weight-and-KV recipe, with transfer from Qwen3.8-27B to the two smaller checkpoints still unverified. I found no published comparison that jointly allocates all three objects on the target models and matches total resident decoding memory. [HybridQuant, Table 1 and §4](https://arxiv.org/html/2611.38968v1) · [GGA, §5](https://arxiv.org/html/2610.39931v1) · [Minima, Tables 1 and 5](https://arxiv.org/html/2609.04098v1)

**One correction to the existing map changes the KV baseline interpretation.** The December 6 revision of the Qwen3.5-4B rerun supersedes its variable-tracking interval. Packed four-bit KV with 20% sparse reads scored 1.30 points below xKV-512 on 384 items. The corrected 95% Tango interval is **[−3.14, +0.07]**, crossing the preregistered −3-point margin. The 512-item SQuAD comparison still passes. At 16K the measured resident costs were 169 and 175 MiB per request, respectively, a difference of only 3.2%. This revision is excluded from the new-paper count. [Rerun v3, correction and §4.6](https://rstation.ai/problems/kv_cache_pareto_frontier/papers/8)

```searches
searches:
  - query: "Qwen3.5 hybrid KV cache quantization packed sparse pages, fresh retrieval, answer opening, xKV, KV-COBRA"
    where: "rStation papers, revisions, supplements and cited arXiv papers"
    hits: ["rStation:kv_cache_pareto_frontier/4", "rStation:kv_cache_pareto_frontier/6", "arXiv:2609.24298"]
    open: "The hybrid reruns cover short answers, tracking, summarization and code. The original KV-COBRA paper evaluates three Transformer backbones."
  - query: "Gated DeltaNet recurrent state quantization STEPQuant DAMP ReplaySSM state rounding low rank bypass decay allocation"
    where: "arXiv full texts, OpenReview search, authors' repositories, StateQuant implementation documentation"
    hits: ["arXiv:2610.15709", "arXiv:2610.15139", "arXiv:2610.13778", "arXiv:2609.38169", "arXiv:2609.30950", "arXiv:2608.27513"]
    open: "Per-token writeback, periodic checkpointing and a separate read copy expose the model to different errors. Their state-bit figures have different denominators."
  - query: "Qwen3.5 Qwen3-Next hybrid weights mixed precision allocation GPTQ NVFP4 W4A4 W4A16 Gated DeltaNet"
    where: "arXiv, OpenReview, Hugging Face author checkpoints and code links"
    hits: ["arXiv:2609.36654", "arXiv:2609.33923", "arXiv:2609.04098", "arXiv:2606.06034"]
    open: "The strongest weight-allocation result uses a larger hybrid and approximately matched GGUF file bytes. The direct 4B W4A16 study changes the recurrent computation kernel."
  - query: "joint KV recurrent state quantization Qwen3.5 visual tokens error feedback convolution cache"
    where: "arXiv, linked methods and limitations"
    hits: ["arXiv:2612.08134"]
    open: "The visual study quantizes once after reading an image. The text-reasoning study repeatedly writes the state during generation."
  - query: "Qwen3-Next Kimi-Linear Nemotron-H Falcon-H1 Jamba post-training quantization weights KV cache recurrent state mixed precision"
    where: "arXiv, OpenReview, ACL Anthology and citation follow-up"
    hits: ["arXiv:2610.13778", "arXiv:2609.38169", "arXiv:2608.27513"]
    open: "I verified Kimi and Nemotron-family experiments and a Falcon-H1 control in the existing joint paper. I did not verify a new Jamba or Qwen3-Next result jointly allocating W, KV and state at matched resident bytes."

refs:
  - {id: "rStation:kv_cache_pareto_frontier/4", title: "Per-step sparse page reads over a low-bit KV cache on a hybrid model: quality-neutral on fresh data, and when they buy throughput", url: "https://rstation.ai/problems/kv_cache_pareto_frontier/papers/4", checked: "2026-12-08"}
  - {id: "rStation:kv_cache_pareto_frontier/6", title: "Answer-opening format accounts for the largest LongBench code-score differences between KV-cache methods on Qwen3.5-4B", url: "https://rstation.ai/problems/kv_cache_pareto_frontier/papers/6", checked: "2026-12-08"}
  - {id: "arXiv:2612.08134", title: "Locating Visual Information in Hybrid Linear-Attention Vision-Language Models: Training-Free Interventions on the KV Cache, Recurrent State and Convolution Cache", url: "https://arxiv.org/abs/2612.08134", checked: "2026-12-08"}
  - {id: "arXiv:2610.15709", title: "Preserving Updates in Low-Bit Recurrent State Quantization", url: "https://arxiv.org/html/2610.15709v1", checked: "2026-12-08"}
  - {id: "arXiv:2610.15139", title: "When Dynamic Scaling Fails: A Scale-State Feedback Governs Recurrent-State Quantization in Linear-Attention and SSM LLMs", url: "https://arxiv.org/html/2610.15139v2", checked: "2026-12-08"}
  - {id: "arXiv:2610.13778", title: "ReplaySSM: Cache SSM Inputs, Not State", url: "https://arxiv.org/html/2610.13778v1", checked: "2026-12-08"}
  - {id: "arXiv:2609.38169", title: "STEPQuant: When and Where Errors Matter in Delta-Rule Recurrent State Quantization", url: "https://arxiv.org/html/2609.38169v2", checked: "2026-12-08"}
  - {id: "arXiv:2609.36654", title: "Replay the Curvature: Accurate and Scalable NVFP4 Quantization for Large Language Model Inference", url: "https://arxiv.org/html/2609.36654v1", checked: "2026-12-08"}
  - {id: "arXiv:2609.33923", title: "Quantization Error Is Spectrally Flat: A Single Random Probe Is a Calibrated, Data-Free Sensitivity Estimator, with Application to Budget-Targeted Mixed-Precision Quantization", url: "https://arxiv.org/html/2609.33923", checked: "2026-12-08"}
  - {id: "arXiv:2609.30950", title: "Low-Bit Recurrent States in Hybrid Language Models", url: "https://arxiv.org/html/2609.30950v1", checked: "2026-12-08"}
  - {id: "arXiv:2609.24298", title: "KV-COBRA: KV Cache Compression via Co-Optimized Bit-Rank Allocation", url: "https://arxiv.org/html/2609.24298v1", checked: "2026-12-08"}
  - {id: "arXiv:2609.04098", title: "Why Gated DeltaNet Survives 4-Bit Quantization: NVFP4 W4A4 for the Recurrent Half of a Hybrid 27B LLM", url: "https://arxiv.org/html/2609.04098v1", checked: "2026-12-08"}
  - {id: "arXiv:2608.27513", title: "DAMP: Decay-Aware Mixed-Precision Recurrent-State Quantization", url: "https://arxiv.org/abs/2608.27513", checked: "2026-12-08"}
  - {id: "arXiv:2606.06034", title: "When Good Enough Is Optimal: Multiplication-Only Matrix Inversion Approximation for Quantized Gated DeltaNet", url: "https://arxiv.org/html/2606.06034v1", checked: "2026-12-08"}

papers:
  - id: "rStation:kv_cache_pareto_frontier/4"
    title: "Per-step sparse page reads over a low-bit KV cache on a hybrid model: quality-neutral on fresh data, and when they buy throughput"
    date: "2026-12"
    result: "On Qwen3.5-4B, reading 20% of packed four-bit pages each step scored +0.8 points versus dense four-bit reads on 128 fresh SQuAD items, interval [0.0,+2.3], and −0.1 [−0.6,+0.3] on 240 held-out LongBench summarization/code items."
    assumption: "Both arms retain four-bit storage. Page selection changes the bytes read each step. The strongest throughput result uses each arm's maximum admitted batch."
    endpoint: "Generated-answer score points and decode tokens/s at 16K. Abstract, §§3–6, v4."
    open: "One GPU type and one hybrid. The authors' eager harness trails SGLang at equal batch. A reviewer could not verify the original launcher dependencies."
    contradicts: "Dense four-bit reads give similar quality on these items. The 16K throughput advantage is 1.19× against dense four-bit, versus 1.58× against dense two-bit."

  - id: "rStation:kv_cache_pareto_frontier/6"
    title: "Answer-opening format accounts for the largest LongBench code-score differences between KV-cache methods on Qwen3.5-4B"
    date: "2026-12"
    result: "On lcc, dense two-bit KV scored 50.9, full precision 42.6 and four-bit 36.0. Prefilling the same code fence reduced the packed four-bit versus full-precision difference to +0.84 points [−0.50,+2.50] across the two code tasks."
    assumption: "The chat model can begin in prose or code. Prefilling the fence intervenes on that choice. The original scorer and a format-robust extractor are both evaluated."
    endpoint: "Paired lcc and repobench-p score points. Abstract, controlled fence experiment and 256-token-cap test, v2."
    open: "Two-bit equivalence was unresolved. Raising the cap to 256 tokens left a four-bit deficit of −4.72 [−8.18,−1.48] in free generation."
    contradicts: "Revises the authors' earlier attribution of roughly 6.6 code points to four-bit storage alone. KV-COBRA's apparent code gain was concentrated in items whose opening switched from prose to code."

  - id: "arXiv:2612.08134"
    title: "Locating Visual Information in Hybrid Linear-Attention Vision-Language Models: Training-Free Interventions on the KV Cache, Recurrent State and Convolution Cache"
    date: "2026-12"
    result: "On Qwen3.5-0.8B, KV4/state6 retained 96–101% of the image-dependent accuracy gain at 4.6–5.0× simulated cache compression. At equal cost per visual token, four-bit KV for every token retained 98–100% versus 31–48% for one quarter of tokens at 16 bits on reading tasks."
    assumption: "The intervention occurs once after the last image token. Gain is normalized between no-image and intact-image runs. The convolution cache can carry recent visual information."
    endpoint: "Fraction of image-dependent task accuracy on DocVQA, ChartQA, TextVQA and POPE. Abstract and post-image intervention comparisons."
    open: "The main precision result is simulated and from 0.8B. The 4B check is smaller. Repeated low-bit writeback throughout long reasoning was outside this intervention."
    contradicts: "Error feedback added no measurable benefit here. HybridQuant found a large benefit on GSM8K during repeated state writeback. The interventions differ."

  - id: "arXiv:2610.15709"
    title: "Preserving Updates in Low-Bit Recurrent State Quantization"
    date: "2026-10"
    result: "Low-Rank Bypass plus Bounded Directional Rounding improved on plain INT4 across four recurrent architectures. On RetNet at 8K, adding directional rounding to the bypass lowered perplexity from 31.18 to 28.80, against 24.30 for FP32. The authors report up to 5.3× state compression and 1.9× decode speed versus FP32."
    assumption: "Small writes can disappear or reverse under rounding. A low-rank buffer carries pending writes, and a directional rule corrects reversals."
    endpoint: "2K/8K perplexity, state-memory ratio and decode-speed ratio on Gated DeltaNet, GLA, Mamba2 and RetNet. Table 7 and systems experiments."
    open: "Directional rounding alone failed to improve GLA at 8K. The combined method still had a material RetNet gap. A joint W/KV allocation was untested."
    contradicts: "Its directional ablation improves downstream perplexity while increasing instantaneous rounding error. This is direct evidence against choosing a state quantizer solely by one-step reconstruction error."

  - id: "arXiv:2610.15139"
    title: "When Dynamic Scaling Fails: A Scale-State Feedback Governs Recurrent-State Quantization in Linear-Attention and SSM LLMs"
    date: "2026-10"
    result: "Yoking the quantizer scale to the full-precision trajectory removed state-norm explosion but recovered only 1.8 of 5.4 lost nats. At 32K, group-wise INT4 supplied no more useful state than discarding it in the reported long-decode test."
    assumption: "The quantizer recomputes its scale inside the token-by-token recurrence. The yoked-scale control has access to an oracle full-precision trajectory."
    endpoint: "Excess negative log-likelihood in nats, norm growth and synthetic recall by decode horizon. Qwen3.5-0.8B/2B and a Mamba-2-1.3B comparison. Abstract and v2 cross-architecture experiment."
    open: "A learned layer allocation reduced to protecting early layers under article-disjoint splits. Preventing instability recovered only part of the functional loss."
    contradicts: "The tested outlier-aware rules lost to persistent scaling in this per-step regime. This qualifies extrapolation from DAMP and from short recall tests to 32K decode."

  - id: "arXiv:2610.13778"
    title: "ReplaySSM: Cache SSM Inputs, Not State"
    date: "2026-10"
    result: "At batch 256, ReplaySSM achieved 1.20–1.47× tuned vLLM standard-decode throughput across Qwen3.5-4B/122B-A10B and Nemotron-3-Nano-4B/Super-120B-A12B. Two 120B-class models reached about 1.8× the conventional speculative-decoding throughput."
    assumption: "A window of inputs can reconstruct recent updates. A separate higher-precision checkpoint carries the recurrence while a low-precision copy serves reads."
    endpoint: "End-to-end throughput relative to tuned vLLM. Output KL and downstream accuracy are reported separately for the precision experiment. Abstract and Tables 7–9."
    open: "Batch-one standard decoding could slow down. Both checkpoint copies and the replay ring consume memory. The main speed ratio does not isolate quantization."
    contradicts: "The direct shared-versus-separate checkpoint control shows that low-precision reads can be viable even when feeding that same precision back into recurrence damages quality."

  - id: "arXiv:2609.38169"
    title: "STEPQuant: When and Where Errors Matter in Delta-Rule Recurrent State Quantization"
    date: "2026-09"
    result: "On Kimi-Linear-48B-A3B, the nominal four-bit ablation mean was 58.87 for STEPQuant versus 30.35 for adapted Q-Mamba with the same allocation and FP16 pivots. At six bits it was 63.67 versus 60.87. Six-bit state compression reached 5.03× on Qwen3.8-27B and 5.08× on Kimi."
    assumption: "Head lifetime and error magnitude determine bit allocation. Key-row impact informs a two-axis scale fit. Prompt chunking and sparse full-precision pivots are part of the recipe."
    endpoint: "Within-paper ablation score, Table E7. Seven long-generation and six short-generation tasks in the main evaluation. State and reserved serving memory are measured separately."
    open: "The reported total-memory savings depend on concurrency and weight precision. The original quality experiments use larger models than Qwen3.5-2B/4B."
    contradicts: "Beats adapted Q-Mamba with matched pivots and allocation. Later GGA substantially improves STEPQuant@4 on Qwen3.5-4B/9B, especially on long math generation."

  - id: "arXiv:2609.36654"
    title: "Replay the Curvature: Accurate and Scalable NVFP4 Quantization for Large Language Model Inference"
    date: "2026-09"
    result: "On Qwen3.5-397B-A17B, Schur Replay attained 99.35% of BF16 question-weighted accuracy versus 97.28% for ScaleSweep. Against the stronger SOAR comparator, the paired advantage was 0.750 accuracy points [0.220,1.281]."
    assumption: "The quantizer replays GPTQ error compensation for candidate NVFP4 block scales. The reported W4A4 comparison shares an evaluation protocol across methods."
    endpoint: "Seven-benchmark question-weighted recovery and paired item accuracy. Tables 1–2 and the paired-bootstrap appendix. Per-layer quantization time is a separate systems endpoint."
    open: "The 15.17× time advantage over ModelOpt is measured per layer. Full-model build times are projected. Transfer to small dense Qwen3.5 and long-context retrieval was unverified."
    contradicts: "The weighted ranking and task-macro ranking differ on Llama-3.3-70B. ARCQuant scores 68.79 macro versus 68.57 for Schur Replay."

  - id: "arXiv:2609.33923"
    title: "Quantization Error Is Spectrally Flat: A Single Random Probe Is a Calibrated, Data-Free Sensitivity Estimator, with Application to Budget-Targeted Mixed-Precision Quantization"
    date: "2026-09"
    result: "On Qwen3.8-27B, block-output cosine combined with centered kernel alignment gave WikiText-2 perplexity 5.991 at 12.79 GB, versus 6.336 at 12.58 GB for vendor IQ3_M and 6.087 at 12.80 GB for the real-activation oracle. A byte-exact IQ3_M-size reconstruction scored 6.018."
    assumption: "Signals feed the same per-tensor GGUF type allocator. The probe can be data-free while the final builds share a text-derived importance matrix."
    endpoint: "Weight-file GB and perplexity on 40 chunks of 2,048 tokens. §4.5, Table 6 and the corrected tensor-name check."
    open: "The headline build defaulted 192 DeltaNet input projections because of a naming gap. On Qwen3.5-35B-A3B the propagated and isolated allocations tied on perplexity, and the isolated allocation led MMLU by 1.1 points."
    contradicts: "A closer approximation to the GPTQ layer objective produced worse downstream perplexity than the block-output signal on the 27B model. On Qwen3-8B the propagated probe tied HAWQ-V2."

  - id: "arXiv:2609.30950"
    title: "Low-Bit Recurrent States in Hybrid Language Models"
    date: "2026-09"
    result: "At four mean payload bits with per-token writeback, decay/range allocation reduced excess NLL by 3.3–27.9× against the best of seven tested baselines across three hybrids. At six bits, excess NLL was under 0.005 nats."
    assumption: "Decay-weighted observability and normalized ranges approximate the downstream cost of a state error. Token-wise tests used eight 2K WikiText windows on Kimi, Qwen3.8-27B and Qwen3.6-35B-A3B."
    endpoint: "Excess NLL in nats/token. Token-wise and 64-token writeback results are separate. Protocol, Tables 1–3 and allocation-floor ablation."
    open: "Some evaluation windows overlapped rule selection. Metadata costs differ. With a two-bit mean and one-bit floor on Qwen3.6, decay allocation lost to a uniform block quantizer, 0.219 versus 0.057 excess NLL."
    contradicts: "HybridQuant found first-layer sensitivity more predictive than a decay-only ordering on its checkpoints. This paper's advantage also diminished with less frequent writeback. Neither result establishes a universal head ordering."

  - id: "arXiv:2609.24298"
    title: "KV-COBRA: KV Cache Compression via Co-Optimized Bit-Rank Allocation"
    date: "2026-09"
    result: "Across three dense 7–8B backbones, the attention-KL variant attained the best within-budget WikiText-2 perplexity in 7 of 9 model/budget blocks. In the 4K RULER split sweep, starving keys at one bit per dimension cost 15–30 points."
    assumption: "Offline SVD bases, rotations and head budgets transfer from 32 WikiText-2 calibration samples. K and V can receive different rank and bit budgets."
    endpoint: "Bits/dimension, WikiText-2 perplexity, LongBench F1 and RULER-4K accuracy. Tables 4–5 and A11. Timings at 32K–128K measure an attention primitive."
    open: "The original paper used Llama-3.1-8B, Mistral-7B-v0.3 and Qwen2.5-7B-Instruct. Qwen3.5-4B evidence comes from the independent rStation adapter and rerun."
    contradicts: "The V-heavy split favored by perplexity reverses on exact retrieval. At two bits for V, Llama and Mistral perplexity exceeded 150 in the reported joint sweep, including comparator KQ-SVD."

  - id: "arXiv:2609.04098"
    title: "Why Gated DeltaNet Survives 4-Bit Quantization: NVFP4 W4A4 for the Recurrent Half of a Hybrid 27B LLM"
    date: "2026-09"
    result: "On Qwen3.8-27B, Minima scored 85.10 on the five-task mean with 17.53 GiB of resident weights, versus 85.34 at 20.23 GiB for Unsloth, 84.80 at 18.83 GiB for RadixArk and 85.62 for BF16. All four reached 100 on the reported 32K/64K RULER retrieval tests."
    assumption: "All 496 GDN, attention and MLP linear projections use NVFP4 W4A4. Embeddings, head, norms and convolutions are excluded. Table 1 uses FP8 KV across all arms. Fused projections require harmonized scales."
    endpoint: "Five-task mean score, GiB of resident weights, 4K/32K perplexity and 32K time to first token. Table 1, scale-repair experiment and §9."
    open: "One 27B checkpoint. Minima's 32K perplexity was 10.84 versus 9.91 for Unsloth. The retrieval benchmark saturated. The stored GDN state was outside the four-bit intervention."
    contradicts: "The Unsloth and RadixArk recipes preserve GDN projections at higher precision. Minima shows that their protection was dispensable for the measured task average on this model."

  - id: "arXiv:2608.27513"
    title: "DAMP: Decay-Aware Mixed-Precision Recurrent-State Quantization"
    date: "2026-08"
    result: "At 9.9 bits per state value, DAMP reported average accuracy close to FP32 on six reasoning/code tasks. SGLang state storage fell 69.1%, its state-update kernel ran up to 2.59× faster and full-model time per output token fell by up to 19.0%."
    assumption: "Offline calibration identifies persistently slow-decaying, high-error key channels across tasks. The headline recipe preserves those channels in FP16 and stores the rest in INT8."
    endpoint: "State bits/value, task accuracy, kernel speed and time per output token. v2 abstract and SGLang evaluation on Qwen3.6-35B, Kimi-Linear-48B and Kimi-K3."
    open: "Uniform INT4/NVFP4 nearly collapsed complex reasoning. The strongest headline is near ten resident bits. Its throughput and accuracy margins at four resident bits were unverified."
    contradicts: "PACE later beat an adapted INT4 DAMP control on 4B, equal resident bits, while the 27B IFEval ordering reversed. Those adaptations use a different budget from DAMP's headline recipe."

  - id: "arXiv:2606.06034"
    title: "When Good Enough Is Optimal: Multiplication-Only Matrix Inversion Approximation for Quantized Gated DeltaNet"
    date: "2026-06"
    result: "In the W4A16 comparison, RealWorldQA rose from 56.08 to 60.39 on Qwen3.5-0.8B, but fell from 73.33 to 72.81 on Qwen3.5-4B. At 4B, WikiText perplexity was 9.67 versus 9.66 for FLA-W4A16."
    assumption: "The chunkwise GDN inverse can be approximated using masked matrix products and residual correction. The published speedup depends on the hardware and chunk geometry."
    endpoint: "RealWorldQA percentage score and perplexity, Table 3. The up-to-5× figure is kernel-level. The reported decode-layer overhead reduction is 20%."
    open: "The 4B rows show no quality advantage over FLA-W4A16. The comparison changes the inverse computation within one weight format and provides no allocation across memories."
    contradicts: "Table 3 qualifies the paper's broad claim of improved low-precision preservation. The RealWorldQA advantage is confined to the smaller of the two reported W4A16 models."
```

The baseline ranking below prioritizes direct evidence on the target architecture, then the strength of the comparison and whether its memory budget can be reproduced. Porting estimates come from the published code and documentation. None was execution-tested for this read-only survey. [HybridQuant repository](https://github.com/skytinstone/hybridquant) · [StateQuant model support](https://github.com/HallerPatrick/StateQuant/blob/main/docs/models.md) · [StateQuant method implementations](https://github.com/HallerPatrick/StateQuant/blob/main/docs/methods.md)

```baselines
1. arXiv:2611.38968 — Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs
   Scope: Chooses separate widths for attention KV and recurrent state. Uniform grouped quantization within each memory. Headline KV4/S6 and KV4/S8 use state error feedback. Weights and activations retain the reference precision.
   Models: Qwen3.5-0.8B, 2B, 4B and 9B Gated DeltaNet hybrids. Falcon-H1-1.5B-Instruct is the Mamba-2 control.
   Evidence: WikiText-2/C4, 200 GSM8K problems on 4B, needle retrieval at 4K and 16K. At S8, GSM8K rose from 0.345 without feedback to 0.600 with it, matching the reference. KV4/S6 with feedback scored 0.555. Table 1 lists 32% and 40% of BF16 cache for KV4/S6 and KV4/S8 at 512 tokens.
   Memory/failure: §4 adds a 16-bit residual per state value during active generation. On 4B this is about 25.2 MB per active request from the paper's state dimensions. The 32% and 40% numbers alone undercount active decode. Long-length footprint projections hold the 512-token loss fixed. The study uses simulated quantization.
   Code/port: https://github.com/skytinstone/hybridquant — MIT, PyTorch, Transformers 5.19.0.dev0 at commit 66e0f4a. Low effort for the published accuracy path on both target sizes. Packed resident-memory measurement requires a separate implementation.

2. arXiv:2610.39931 — Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows
   Scope: Mixed-precision per-head recurrent state at nominal four- and six-bit budgets. PW-S8 adds eight recent writes as FP8 vector pairs. W, activations and attention KV retain the comparator settings.
   Models: Qwen3.5-4B and 9B, both Gated DeltaNet hybrids.
   Evidence: AIME 2026, HMMT, GPQA Diamond, HumanEval+, MATH500, IFBench and LiveCodeBench v6. Context cap 131,072, output cap 100,000. On 4B, the seven-task macro was 31.44% for STEPQuant@4, 50.92% for GGA@4 and 69.83% for GGA@4+PW-S8. On 9B the corresponding figures were 37.42%, 67.26% and 78.63%.
   Memory/failure: The GGA-only comparison holds the candidate quantizers and nominal budget fixed. PW adds storage. The large PW advantage cannot be booked at the bare @4 cost. Short-answer retrieval and 2B transfer were unverified.
   Code/port: Paper used SGLang 0.5.12. Author code URL/license unverified. Independent implementation https://github.com/HallerPatrick/StateQuant — Apache-2.0, PyTorch/Triton, Transformers >=5. Moderate effort for numerical evaluation: fit each model's head map and reproduce its prefill schedule. Packed GGA+PW parity on 2B/4B unverified.

3. arXiv:2609.04098 — Why Gated DeltaNet Survives 4-Bit Quantization: NVFP4 W4A4 for the Recurrent Half of a Hybrid 27B LLM
   Scope: Minima uses NVFP4 weights and activations on all 496 linear projections, including GDN gate projections, plus calibrated FP8 attention KV. Fixed precision by tensor class. Recurrent state is a separate object.
   Models: Qwen3.8-27B, 48 GDN and 16 full-attention layers. Direct GDN evidence. Qwen3.5-2B/4B transfer unverified.
   Evidence: MMLU-Pro, GSM8K, AIME'25, GPQA-Diamond, LiveCodeBench v6, 4K/32K perplexity and RULER through 64K. Strongest task-mean rival Unsloth scored 85.34 at 20.23 GiB of weights versus Minima's 85.10 at 17.53 GiB. Minima's 32K first-token latency was 4.03 s versus 4.49 s. RadixArk decoded faster at concurrency 32, 1,174 versus 1,154 tokens/s.
   Memory/failure: These GiB figures measure weights. GDN scale mismatches under fused serving required repair. The RULER tests saturated, and Unsloth had better perplexity.
   Code/port: Official checkpoint https://huggingface.co/minima-ai/mnma_qwen3.8_27b_nvfp4 — Apache-2.0 model card. llm-compressor calibration and vLLM 0.27.1 serving. Standalone author code/license unverified. Moderate-to-high effort: recalibrate both target models, map their fused projections and verify the runtime's actual activation and KV formats. Native Transformers 5 parity unverified.

4. arXiv:2610.29545 — PACE: Periodic and Channel-Aligned Encoding of Four-Bit Recurrent States
   Scope: PACE-4 uses grouped four-bit state and periodic flushes. PACE-4/8 promotes selected heads to eight bits. The 6.44-resident-bit configuration includes an INT8 decode buffer. W, activations and attention KV retain reference settings.
   Models: Qwen3.5-4B/9B/27B and Qwen3.6-35B-A3B in the reported task table. Direct GDN hybrid evidence.
   Evidence: GSM8K, MMLU-Pro, strict IFEval, RULER-32K, MATH-500 and WikiText-103. At 6.44 resident bits/value, 4B perplexity at 32K was 7.687 versus 8.003 for adapted DAMP-INT4. Strict IFEval was 81.52 versus 79.48 on 4B and 78.00 versus 79.85 on 27B.
   Memory/failure: The 27B reversal prevents a general quality ranking. The 32K perplexity endpoint and the paper's short capped math generations do not establish long reasoning quality.
   Code/port: https://github.com/HallerPatrick/StateQuant — official, Apache-2.0, PyTorch/Triton, Transformers >=5. Lower porting effort for the reference backend. Verify the exact 4/8-head, INT8-buffer implementation before attributing packed timings to this operating point.

5. arXiv:2609.24298 — KV-COBRA: KV Cache Compression via Co-Optimized Bit-Rank Allocation
   Scope: Offline mixed rank and bit allocation across KV heads, with separate K/V budgets. Original experiments span 0.5–4 bits/dimension. W, activations and recurrent state are outside the allocator.
   Models: Original paper evaluated Llama-3.1-8B, Mistral-7B-v0.3 and Qwen2.5-7B-Instruct. Independent rStation rerun evaluated KV-COBRA-4/-8 on Qwen3.5-4B's eight attention layers.
   Evidence: Original WikiText-2, zero-shot, LongBench and RULER-4K. Primitive timing through 128K. On the hybrid rerun's first 128 SQuAD items at 16K, Full scored 85.9, xKV-512 85.9, KV-COBRA-4 85.2 and KV-COBRA-8 86.7. The paired intervals did not separate these arms. Additional retrieval cases cover 4K and 32K.
   Memory/failure: Very low K budgets harmed retrieval. The preferred K/V split reversed between PPL and RULER. Hybrid code-task gains were sensitive to answer format. Per-head primitive timing does not establish end-to-end decode throughput.
   Code/port: Advertised author URL https://github.com/postech-ai/kv-cobra was inaccessible to the browser. License and official framework version unverified. The hybrid rerun used a supplied adapter and stored calibration. Moderate-to-high porting effort without that adapter. A 2B calibration and Transformers 5 implementation were unverified.

6. arXiv:2609.33923 — Quantization Error Is Spectrally Flat: A Single Random Probe Is a Calibrated, Data-Free Sensitivity Estimator, with Application to Budget-Targeted Mixed-Precision Quantization
   Scope: RAM assigns one weight type per tensor, from Q2_K to Q8_0 in the GGUF experiment. It supplies a published mixed-W comparison. KV and recurrent state are outside its budget.
   Models: Qwen3.8-27B, Qwen3.5-35B-A3B and dense Qwen3-8B among the reported allocation comparisons. Direct larger-GDN evidence.
   Evidence: WikiText-2, 40 × 2,048-token chunks in the 27B comparison, plus MMLU in other arms. Best block signal 5.991 PPL at 12.79 GB versus real-activation oracle 6.087 at 12.80 GB and vendor IQ3_M 6.336 at 12.58 GB. Exact vendor-byte reconstruction 6.018. No verified 16K–128K quality result.
   Memory/failure: The main table is approximately file-byte matched. A naming gap defaulted 192 GDN input projections. On the Qwen3.5 MoE the isolated signal led the propagated one on MMLU. Its published build procedure internally uses a greedy knapsack, which makes it unsuitable as the project's primary hybrid allocator baseline.
   Code/port: Advertised code https://github.com/baa-ai/RAM and models https://huggingface.co/baa-ai. Code license unverified. MLX/PyTorch probing and llama.cpp GGUF builds. High effort to preserve the exact tensor formats, packed byte count and kernel behavior in Transformers 5.
```

**Matched-memory comparator set**

- **Minima + HybridQuant** gives a fixed W4A4 weight recipe and published KV/state operating points. Compare at the same batch and context length, charging weights once and KV, recurrent state, scales and the error-feedback residual per active request. The combined scores on 2B/4B are unmeasured. [Minima](https://arxiv.org/html/2609.04098v1) · [HybridQuant](https://arxiv.org/html/2611.38968v1)
- **Minima + HybridQuant KV + GGA/PW-S8 state** supplies the stronger allocation rival. Holding the W and attention-KV implementations common makes the gain from head allocation interpretable. Count pivots, scales and the eight-write buffer in the same resident-byte ceiling. The published GGA-only arm distinguishes the gain from allocation from the gain purchased by the buffer. [GGA, Table 1](https://arxiv.org/html/2610.39931v1)
- **Report the comparison separately at 16K, 32K and each longer tested length.** Weight bytes are shared, recurrent bytes scale with active requests, and KV bytes scale with both requests and tokens. Report peak workspace separately. For retrieval, the corrected hybrid rerun shows why a 1-point score difference and a 6 MiB/request saving both matter at the frontier. [HybridQuant memory model](https://arxiv.org/html/2611.38968v1) · [Qwen3.5-4B rerun v3](https://rstation.ai/problems/kv_cache_pareto_frontier/papers/8)
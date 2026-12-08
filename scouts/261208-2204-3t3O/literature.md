# Literature map: hybrid and linear-attention models (Gated DeltaNet, Mamba-2 / SSM, Qwen3.5, Qwen3-Next, Nemotron-H, Jamba): weight, KV-cache and recurrent-state quantization and bit allocation; state error propagation over long decode; KV precision of the few full-attention layers at long context (thesis T-4)

7 papers (newest 2026-12); showing 7. Ids listed here need not be searched again.

- arXiv:2612.02307 (2026-12) Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual
  - result: On Qwen3.5-2B at batch 8, INT8 coefficients gave 9.17× persistent-state compression versus dense FP32, counting bases and scales. At 4K, Spectral and Plane trailed dense RULER by 0.09 and 0.26 points. When the compressed recurrence also processed the question, their first answer token changed on 478/4,000 and 1,107/4,000 prompts respectively.
  - assumption: A value basis fitted on separate FineWeb documents can be shared across layers and requests. A request-specific low-rank residual handles new directions.
  - endpoint: Persistent recurrent bytes, RULER and LongBench score points, and paired first-token identity. See §5 and §5.1.
  - open: Only two Qwen checkpoints, 4K prompts and predominantly short outputs. At batch 64, Plane saved 9.49× in persistent state but 5.72× when workspaces and graph buffers entered the recurrent-memory upper bound.
  - contradicts: No established quality win over PACE-4 or STEPQuant. The PACE footprint was estimated, and the STEPQuant comparison covered 130 RULER prompts. A fully adaptive control also scored slightly higher on RULER.
- arXiv:2611.38968 (2026-11) Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs
  - result: 4-bit KV costs <=0.03 nats, 4-bit GDN state about 1 nat (Mamba-2 tolerant); errors weakly super-additive; retrieval is bounded by KV, reasoning by state; Qwen3.5-4B 4-bit KV + 6-bit state + error feedback: 0.04 nats, GSM8K 0.555
  - assumption: KV and state can be budgeted independently
  - endpoint: nats, GSM8K, Qwen3.5 0.8-9B, Falcon-H1
  - open: why sensitivity concentrates in layer 1 and ignores decay half-life
  - contradicts: arXiv:2609.30950
- arXiv:2611.01909 (2026-11) Who Asks, Who Answers: Linear Attention Builds the Query in Hybrid Language Models
  - result: Transplanting the final-position representation built by a recurrent Address block redirected retrieval to the donor value in 0.97–0.99 of cases in the headline experiments. Replacing Granite's Address computation with Qwen's restored 0.92–0.94 retrieval accuracy without weight updates. Table 5 gives model- and template-specific results.
  - assumption: Paired prompts have distinct queried keys and a known donor answer. Interventions can isolate the block output at the final prompt position.
  - endpoint: Fraction of donor answers, fraction correct after removal or transplant, and attention mass on the donor entry. Table 5 and Appendix D.
  - open: Necessity varied by model. Removing the designated Address block from Qwen3.5-9B left accuracy at 1.00 on two templates even though transplanting it redirected the answer. Larger models distributed query construction across successive blocks.
  - contradicts: Qualifies the broad reading of What Attention Recalls that recurrence only conditions generation. A recurrent block causally selects the lookup target. Both papers support a softmax reader for exact lookup on their respective tasks.
- arXiv:2611.01864 (2026-11) Quantizing Recurrent Language Models Is Easier Than You Think
  - result: LoReS: value-axis scale grouping + decay-based mixed precision + stochastic rounding; promoting the slowest-decay half of heads to INT6 (INT5 mean) closes ~95-100% of the INT4->INT6 gap (Qwen3.5 delta-loss 0.825 -> 0.006); error from step tau decays as alpha^(t-tau) (Prop. 2); larger losses on long-response tasks (AIME, GPQA)
  - assumption: decay rate sets static per-head precision
  - endpoint: delta-loss; GSM8K, MMLU-Pro, GPQA, AIME, RULER-32K on Qwen3.5-9B, Nemotron-H-8B, Kimi-Linear-48B
  - open: no uniform INT5 baseline at equal bits; no per-position loss; allocation not indexed by horizon
  - contradicts: arXiv:2611.38968
- arXiv:2610.39931 (2026-10) Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows
  - result: GGA (candidate residual x future-loss gradient sensitivity, per-head bits under a model-wide budget) beats STEPQuant@4 by +19.48 / +29.84 pp seven-task macro on Qwen3.5-4B / 9B; with an FP8 pure-write window, 69.83% / 78.63%; output length -32% / -37%
  - assumption: one static per-head allocation is optimal for all positions and tasks
  - endpoint: seven-task macro accuracy and generation length, Qwen3.5-4B/9B
  - open: no analysis by decode position; no lookup / retrieval tasks; no comparison with uniform at equal bytes on short horizons
  - contradicts: NeurIPS2026-LCFM-173810
- arXiv:2610.15139 (2026-10) When Dynamic Scaling Fails: A Scale-State Feedback Governs Recurrent-State Quantization in Linear-Attention and SSM LLMs
  - result: Qwen3.5-0.8B/2B + Mamba-2-1.3B. At H=2048, first-3-layers = knapsack = extreme allocation: excess NLL 1.58 / 2.00 vs uniform INT3 2.35 / 2.52 at 4.0 bits; first GDN layer = 63-78% of single-layer damage; margin over INT4 shrinks with scale (t -10.3 -> -2.2). Group-wise INT4 gains 1.28 nats of excess NLL from H=2048 to 32768 and equals a zeroed state at 32K
  - assumption: allocation selected by marginal rescue from all-INT2 on disjoint articles
  - endpoint: excess NLL vs decode horizon, models below 3B
  - open: allocation never measured beyond H=2048
  - contradicts: arXiv:2610.39931 (size of allocation gain)
- arXiv:2609.25053 (2026-09) LatentPort: Beyond KV Cache - Cross-Model Transfer of Recurrent Memory in Hybrid Language Models: A 4B-to-9B Hybrid-State Handoff Without Target Prefix Replay
  - result: Adding recurrent and convolution state to translated attention KV reduced continuation loss by 0.747 nats/token on 64 PG19 documents. The paired 95% interval was [0.6921, 0.8047], with improvement on every document.
  - assumption: One geometry-matched Qwen3.5 4B-to-9B Base-model pair permits direct reuse of recurrent and convolution state alongside translated KV.
  - endpoint: Paired document-level teacher-forced continuation loss at 4K, in nats/token.
  - open: Cross-model handoff establishes a functional contribution of the transferred state. The experiment leaves same-model rounding, generated-answer identity, and allocation at matched resident bytes unresolved.

## Searches already made

- 2026 linear attention recurrent state quantization Gated DeltaNet Qwen3-Next state quantization mixed precision arxiv -> Papers count different objects: persistent state, active-request buffers, paged cache or total serving memory. Their compression factors cannot be directly ranked.
- December 2026 StateQuant recurrent state quantization across families arxiv PACE ReplaySSM mixed precision weights hybrid Falcon-H1 Nemotron-H quantization -> Framework support for a model family does not establish that a paper evaluated that family. Only measured model results are recorded below.
- hybrid linear attention retrieval full attention layers Qwen3-Next retrieval heads ablation 2026 arxiv long context -> The causal retrieval papers predominantly use controlled prompts. A 128K benchmark score alone cannot localize the reader or the query-building block.
- hybrid long context retrieval failure Qwen3-Next Kimi Linear 128K multi needle collisions retrieval benchmark distractors hybrid arxiv -> The matched-training comparison measures whole architectures. It does not attribute a retrieval failure to state rounding.
- Gated DeltaNet quantization state low-bit Qwen3-Next Kimi Linear quantization -> delta rule as damping vs fragility, untested in isolation
- joint mixed-precision search weights KV cache recurrent state hybrid model layer-wise bit allocation Nemotron-H Jamba -> no joint W+KV+state allocation search for hybrids found

# Literature map: sub-4-bit recurrent-state quantization (1, 2 and 3 bits per value, or mixed with an average below 4) in linear-attention / SSM / Gated-DeltaNet / Mamba / RWKV / hybrid models: which papers go below 4 bits, which fixes make it work (error feedback, stochastic rounding, low-rank or sparse residuals, rotation / Hadamard, vector or codebook quantization, decay- or lifetime-aware precision, periodic refresh to higher precision, outlier channels), what breaks first (long decode horizon, reasoning length, retrieval), and state-compression alternatives at equal bytes (low-rank state, state pruning, head dropping)

5 papers (newest 2026-11); showing 5. Ids listed here need not be searched again.

- arXiv:2611.01864 (2026-11) Quantizing Recurrent Language Models Is Easier Than You Think
  - result: LoReS: value-axis grouping, decay-based mixed precision and stochastic rounding. Robust at 8-bit state; lower precision only for shorter decode horizons (Qwen3.5-9B, Nemotron-H 8B, Kimi-Linear).
  - assumption: Stochastic rounding limits accumulation
  - endpoint: Task accuracy, vLLM decode speed
  - open: Horizon-dependent allocation is not formalized.
  - contradicts: PACE's 4B ablation favored key-axis groups over value-axis groups at equal width. LoReS uses a different rounding rule, model, and decode protocol. A common-protocol reversal was unverified.
- arXiv:2610.13778 (2026-10) ReplaySSM: Cache SSM Inputs, Not State
  - result: On 4B at 128K, keeping NVFP4 reads and using FP32 for the recurrence reduced output KL from 0.136 to 0.0038. On GPQA-Diamond, shared NVFP4 with stochastic rounding was 3.2 points below FP32 on 4B. NVFP4 reads with a separate FP16 recurrence were 0.7 points above FP32.
  - assumption: Full-precision prefill, a 16-token replay window, and separate read/update checkpoints in the split configuration. Qwen3.5-4B weights stay BF16.
  - endpoint: Teacher-forced output KL and generated-answer accuracy difference in percentage points. §7.4 and Table 2.
  - open: The second checkpoint and replay ring consume live bytes. The positive 0.7-point estimate alone does not establish superiority to FP32.
  - contradicts: The shared-checkpoint control directly establishes a cost from feeding low-precision reads back into updates. This addresses a mechanism that Minima's single-impulse experiment leaves open.
- arXiv:2606.15007 (2026-06) Nemotron 3 Ultra: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning
  - result: On a fixed intermediate Nemotron 3 Ultra checkpoint, AA-LCR increased from 62.25 to 64.69 when the mixed recipe moved from 4.85 to 5.03 effective bits/element. At 5.25, 5.43, and 7.19 BPE it scored 64.19, 64.94, and 65.00. The deployed recipe uses NVFP4 routed experts, FP8 Mamba mixer linears, BF16 attention linears, FP8 KV, and FP16 SSM state with stochastic rounding.
  - assumption: The authors selected the operating point by scoring recipes on a seven-benchmark suite. Increasing BPE changes which operators or experts receive protection. Table 12 gives the deployed recipe and Table 13 the intermediate-checkpoint sweep.
  - endpoint: AA-LCR judge-correct pass@1 averaged over 16 runs, versus effective model bits/element. Figure 14 separately shows FP32 Mamba cache exceeding FP8 KV size through 64K at batch one.
  - open: Weight BPE excludes sequence-dependent cache cost. Operator assignments covary in the sweep, and AA-LCR participates in selection. The eight-bit Mamba-cache experiment in §4.5 uses Nemotron 3 Super.
  - contradicts: The 5.03-to-7.19 BPE increase added only 0.31 observed AA-LCR points. The report attributes differences in this range to run variation. It supplies no same-byte trial against Minima's all-W4A4 recipe on Ultra.
- arXiv:2606.25519 (2026-06) Quantization Inflates Reasoning: Token Inflation as a Hidden Cost of Low-Bit Reasoning Models
  - result: Qwen3-4B took 292 s at INT4 versus 285 s at BF16 on BBH. In the MBPP control, telling the INT4 model not to restate reduced mean reasoning length from 5,380 to 3,767 tokens while accuracy fell from 90% to 81%. A different instruction reduced length to 4,496 tokens and held accuracy at 90%.
  - assumption: Autoregressive reasoning models evaluated with fixed prompting/decoding conditions within each comparison. Kernel throughput and complete benchmark runtime were measured separately.
  - endpoint: Reasoning tokens per response, final-answer accuracy, and elapsed seconds. See §§4–7, Table 4, and the correctness-conditioned appendix.
  - open: Length alone cannot distinguish useful additional steps, repetition, and missed termination. The paper did not establish a corresponding EOS or restart mechanism for LongBench code.
  - contradicts: The MBPP interventions give different accuracy outcomes when both shorten reasoning. This qualifies a simple explanation that token inflation itself causes every accuracy loss.
- arXiv:2604.12374 (2026-04) Nemotron 3 Super: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning
  - result: Tables 8–9. The BF16/FP8/NVFP4 deployment variants score 91.64/91.43/91.60 on 1M-token RULER. On an early checkpoint at W8A8, changing FP16 state writeback from ordinary to stochastic rounding reduces mean LiveCodeBench completion length from 30,536 to 22,159 tokens. Pass@1 changes from 73.13% to 72.63%.
  - assumption: 120B-total/12B-active Mamba-attention MoE. The low-precision deployment combines selected low-bit GEMMs, FP8 KV and FP16 recurrent storage. State arithmetic runs in FP32.
  - endpoint: RULER score, averaged pass@1 and generated completion tokens. Section 4.3 also tests INT16 state with one FP32 scale per 128 values, adding 0.25 bits/value.
  - open: Final-checkpoint RULER and early-checkpoint rounding ablations are different experiments. The report gives no matched-total-byte sweep across its weight, KV and state formats.
  - contradicts: Ordinary FP16 state storage increases verbosity by up to 40% in this experiment. Stochastic rounding largely recovers completion length at the same state width. This qualifies attempts to generalize Falcon-H1's short-NLL robustness result to long Mamba generation.

## Searches already made

- recurrent state requantization stochastic rounding update below quantization step swamping linear attention decode -> whether rounding bias, rather than decay, sets per-layer sensitivity; allocation under unbiased rounding
- Gated DeltaNet state quantization temporal correlation rounding errors cancellation systematic bias stochastic rounding sign across writebacks LoReS STEPQuant grid locking -> The papers establish coherent rounding error, endogenous scale feedback, and horizon dependence. I could not verify a published explanation of the sign of E-0047's GGA-minus-uniform answer-NLL gap.
- recurrent state quantization error accumulation decode horizon stochastic rounding linear attention 2026 arXiv -> Disagreement on SR (helps: 2611.01864, 2611.12127; does not: 2609.38166, 2610.15139); no equal-MSE bias-vs-noise test
- deterministic rounding bias quantization increases generation length EOS termination stochastic rounding LLM -> rounding-bias-to-length shown only for recurrent state; untested for Transformer weight/KV RTN and for abstention
- error feedback vs stochastic rounding recurrent state quantization equal memory -> No comparison of EF and SR at equal bytes. No model of where SR beats RTN.

# Literature map: weight-precision allocation in hybrid Gated-DeltaNet + attention models (Qwen3.5-2B) under a byte cap, judged per benchmark (thesis T-4 with T-1): which layer types (GDN in_proj q/k/v, gates, out_proj, conv1d, attention projections, MLP) set accuracy on retrieval vs reasoning vs long-context QA, cheap per-benchmark sensitivity scores for hybrid weights (output-level margins, Fisher / Hessian traces, activation-outlier statistics) and whether they rank allocations the way the benchmarks do, against published hybrid / Mamba weight quantizers (Quamba, QuaRot-style rotation on SSMs, MambaQuant, hybrid PTQ)

4 papers (newest 2026-10); showing 4. Ids listed here need not be searched again.

- arXiv:2610.14754 (2026-10) GateSight: Recurrent Memory Anticipates Attention Memory for Query-Agnostic KV Eviction in Hybrid LLMs
  - result: GDN write/decay/value-norm signals predict future KV utility; 98.8% of full-cache accuracy at a 10% cache budget; +6.7-21.8 over reconstruction baselines; 5.2-12.2x decode throughput at 260K
  - assumption: small position-free MLPs trained once on generic text transfer
  - endpoint: multi-turn QA, AIME, 262K prefill, Qwen3.8 27B/125B
  - open: used for eviction only, not precision; no other hybrid families
- arXiv:2605.22791 (2026-05) Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention
  - result: At 1.3B parameters and 100B training tokens, the architecture with separate erase and write gates had the strongest overall results among the tested recurrent variants.
  - assumption: Learning separate control over subtraction and insertion can improve memory editing.
  - endpoint: Language modeling, commonsense reasoning and retrieval after training.
  - open: Which operation in a pretrained original GDN fails when its shared key projection is rounded.
- arXiv:2601.07891 (2026-01) KVzap: Fast, Adaptive, and Faithful KV Cache Pruning
  - result: TREC drove much of Expected Attention's apparent aggregate advantage across 21 LongBench subsets. On Llama-3.1-8B, the linear surrogate also beat the MLP on RULER despite a weaker fit to its teacher.
  - assumption: Removing excessive examples could explain why pruning helps TREC.
  - endpoint: Generated task scores and pruning-surrogate fit.
  - open: The TREC analysis leaves direct competition and cross-demonstration encoding entangled.
  - contradicts: On Llama, better fit to the KVzip+ teacher ranks the two surrogates in the opposite order from RULER. On Qwen3-8B LCC, keeping a 128-token local window raises the reported score from 28.37 to 62.51, exposing a position dependence the hidden-state score missed.
- NeurIPS2026-151104 () Disentangling the Good From the Bad: Quantization-Induced Flips Are Not Random
  - result: good and bad flips are structured (implicit regularization, low-pass, spectral bias); disagreement between low-rank and high-rank representations separates them; post-hoc gates keep good flips
  - assumption: the sign of a flip is set by spectral smoothing
  - endpoint: per-item flips; vision, language, multimodal; PTQ to QAT
  - open: task-decision alignment; config ranking; long context
  - contradicts: arXiv:2607.27275 (on whether quantization creates new outcomes)

## Searches already made

- Qwen3.5 weight-only AWQ GPTQ QAD hybrid gates NVFP4 Blackwell mixed precision -> Direct 4B target ablation and 2B/4B checkpoint evidence. The controlled all-gate W4A4 experiment uses Qwen3.8-27B.
- Qwen3.5 2B 4B modeling_qwen3_5 in_proj_qkv conv1d k_proj config transformers -> The code establishes tensor identity and order of operations. It supplies no accuracy ranking.
- Qwen3.5 in_proj_qkv conv1d query_states gate k_proj -> GDN q/k/v pass through a depthwise causal convolution before splitting, and the kernel normalizes q/k. Only the state matrix persists as recurrent memory alongside the short convolution history. Full attention caches normalized, rotary-transformed K and projected V. Restoring all of q_proj would also restore the attention output gate.
- NVFP4 Table 3 fused qkv versus individual gates; follow 4B weight-quantization reference in HybridQuant -> The 27B replay isolates projections but pools q/k/v. The 4B competition result measures a distilled target and speculative decoding system.

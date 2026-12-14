# Literature map: joint KV x recurrent-state memory allocation on hybrid linear-attention models: length-adaptive / online / per-request allocation, when joint beats static

7 papers (newest 2026-12); showing 7. Ids listed here need not be searched again.

- NeurIPS2026-LCFM-173810 (2026-12) When Dynamic Scaling Fails: A Scale–State Feedback Governs Recurrent-State Quantization in Linear-Attention and SSM LLMs
  - result: scale-state feedback causes norm explosion; scale yoking recovers 1.8 of 5.4 nats; plain persistent group-wise INT4 wins at matched rate; learned per-layer allocation collapses to protecting the first layers under article-disjoint splits; to 32K decode the policy is worth no more than dropping the state
  - assumption: the remaining loss is a resolution problem
  - endpoint: nats, synthetic recall vs decode horizon
  - open: what recovers the remaining 3.6 nats; whether allocation helps at any specific horizon
  - contradicts: arXiv:2610.39931, arXiv:2609.30950
- arXiv:2611.23388 (2026-11) QDA: Closed-Loop LLM Quantization Design with Agents
  - result: agent-designed PTQ beats the best public recipe by +0.9/+1.4/+2.2 pp (W4A16/W4A8/W3A16), 64 GPU-h per search; layer-wise error ranked GPTQ above AWQ on Qwen3.5-9B although AWQ was +5.1 pts
  - assumption: whole-model KL plus long-generation checks select recipes
  - endpoint: reasoning accuracy
  - open: no KV/state allocation
- arXiv:2610.15139 (2026-10) When Dynamic Scaling Fails: A Scale-State Feedback Governs Recurrent-State Quantization in Linear-Attention and SSM LLMs
  - result: under RN, scaling policies differ by 2.0-5.9 nats across 2K-32K horizons (persistent static vs groupwise 2.76 at 32K, t 9.3); under SR all within 9.7-11.2 nats, gap 0.54 (t 1.6)
  - assumption: scale-state feedback drives RN differences (snippets only)
  - endpoint: NLL by horizon
  - open: generation accuracy; SR at 16-bit widths; joint KV budget
  - contradicts: arXiv:2611.12127 (SR fixes bf16) is about width, not a direct contradiction
- arXiv:2610.02815 (2026-10) iS-KV
  - result: Online low-rank KV: Qwen3-8B 89.2% at 5.64x; R1-Llama-8B 82.6% vs 83.6% at 4.06x; beats matched-memory eviction (R-KV 68.8% per search snippet)
  - assumption: older KV lies in a low-rank subspace
  - endpoint: reasoning accuracy, dense 8B
  - open: Hybrids; joint with state
- arXiv:2608.04074 (2026-08) NOVA-KV: Spend Bits Where Queries Look
  - result: closed-form M_q^{1/2} key transform plus 2-bit VQ; RULER-NIAH 128K: Qwen3-8B 75.4 vs OSCAR 25.3 vs BF16 83.4; Llama-3.1-8B 63.3 vs 36.7
  - assumption: exact queries and projection weights; static calibration query covariance; high-resolution Gaussian theory
  - endpoint: NIAH 8-128K, reasoning / code accuracy
  - open: joint K+V coding; weight quantization changes both q and k
- arXiv:2605.19218 (2026-05) Rotation-Aligned Key Channel Pruning for Efficient Vision-Language Model Inference
  - result: online PCA rotation aligns token-dependent key-channel importance so that head-wise masks work; beats prior key-channel pruning (no numbers in abstract)
  - assumption: after rotation, importance lies in a shared low-dimensional subspace
  - endpoint: VLM accuracy and decoding latency
  - open: LLM long context; joint use with K quantization
  - contradicts: arXiv:2407.21018 (need for query-driven masks)
- 2025.emnlp-main.1584 (2025-11) LeanK: Learnable K Cache Channel Pruning for Efficient Decoding
  - result: At 60% pruning, Figure 1 reports 81.57 accuracy for static norm selection, 80.56 for dynamic ThinK and 84.38 for the original Llama-3.1-8B-Instruct.
  - assumption: Some key channels retain their relative importance across inputs and context lengths.
  - endpoint: Long-context task accuracy at fixed pruning ratio.
  - open: Whether channels on which masks disagree mediate answer errors under joint weight and KV quantization.

## Searches already made

- after:2026-12-01 before:2026-12-10 hybrid Qwen3.5 joint KV state weights allocation state latest retrieval reasoning memory quantization December 8 -> No three-way peak-matched result located.
- joint KV cache and recurrent state memory budget allocation hybrid model decoding arXiv 2026 -> No online policy over output length; the per-memory split is claimed from near-additivity at 512 tokens
- Qwen3.5 Gated DeltaNet recurrent state quantization; hybrid recurrent-state KV memory budget; state precision allocation 2026 -> The strongest state-specific hits were already named by ID or title in the map or dated search notes. No additional verified dynamic KV plus live recurrent-state result entered the paper list.

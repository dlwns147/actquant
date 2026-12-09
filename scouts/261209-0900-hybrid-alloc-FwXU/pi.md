## PI-1
- title: Does weight-quantization error in GatedDeltaNet layers grow with context length through the recurrent state, so that a hybrid's optimal W bit allocation depends on the target length while attention-layer W error does not?
- root_question: In a delta-rule hybrid (Qwen3.5-2B: 18 GDN + 6 attention layers), is the task-level cost of quantizing one layer's weights length-dependent for GDN layers (error written into the state is carried and re-read at every later step) and length-flat for attention layers, and is the difference large enough to reorder a per-layer W allocation between 4K and 32K?
- contribution: If yes, a hybrid W allocation cannot be searched once at short length and reused (the practice of every Transformer mixed-precision search and of the hybrid quantization papers, which calibrate at 2-4K); the allocation must be indexed by target length, and the mechanism gives a closed-form predictor (per-layer state-error growth rate). If no, per-layer W sensitivity in hybrids can be measured at short length, which makes hybrid W/KV allocation as cheap as the Transformer case.
- source_type: pi (E-0057: sub-4-bit state writeback breaks the model; E-0059: early GDN layers 0-3 carry most RTN damage at 32K; E-0054: joint KV4/S8EF 2B 0.320 vs 4B 0.615)
- thesis: T-4 (and T-3 length transfer)
- hypothesis: For GDN layers the per-layer output-KL and task loss of W3 (AWQ+GPTQ g128, gates BF16) on that layer alone grow with context length (slope over 2K/8K/32K positions > 0), while for attention layers they are flat; the per-layer ranking by damage changes between 4K and 32K (Kendall tau < 0.6 between the two rankings).
- rival: Damage is set by the layer's activation outliers, which do not depend on length; GDN decay gates (kept BF16) forget the injected error within a fixed horizon, so per-layer damage is length-flat for both layer types (tau > 0.85).
- estimand: Per-layer, per-position-bin KL(FP || single-layer-W3) on the next-token distribution over long documents, and per-layer task loss on MK-NIAH 4K vs 32K; Kendall tau of the per-layer damage ranking between 4K and 32K.
- poc: Qwen3.5-2B, the E-0061 r2 W3 weights (no new quantization), 24 single-layer swaps x 3 lengths x 40 documents (KL by position bin) on 1 GPU (~1 h), then MK-NIAH 4K/32K on the 6 layers with the largest and the 6 with the smallest change.
- win_kill: Win: median GDN KL slope (32K bin vs 2K bin) >= 2x the attention median, and tau(4K,32K) < 0.6. Kill: GDN and attention slopes within 1.2x and tau > 0.85.
- cost: ~2 GPU-h.

## PI-2
- title: Under a fixed memory budget, which regime (batch x context) makes attention-KV bits worth more than GDN weight bits in a hybrid, and does an allocation that prices each component at the regime's exchange rate beat the published uniform recipes?
- root_question: Hybrid memory = W (fixed) + KV (grows with batch x seqlen, 6 attention layers only) + state (grows with batch, not seqlen). The best split of a byte budget between W bits and KV bits therefore moves with the regime. Is the quality-per-byte of each component measurably different enough that a regime-priced allocation beats uniform W4/KV4 (and W4/KV-FP8) at equal bytes in at least one realistic regime, and loses to it in none?
- contribution: The first allocation method for hybrids that is a function of the deployment regime; published hybrid quantization (HybridQuant, Quamba, the standard W4A16 releases) picks one recipe per model. Uses the measured memory model (scouts/261209-0520-lowbit-state-uOgL/memory_model.md) and E-0061's W x KV matrix as the per-component quality curves.
- source_type: pi (E-0061 W{16,4,3,2} x KV{16,4,3,2} matrix with S8EF; memory_model.md: at batch 1 x 8K W dominates, at batch 32 x 32K KV dominates)
- thesis: T-4
- hypothesis: The quality loss per saved byte is lower for KV than for W at large batch x seqlen and the reverse at batch 1; a knapsack over {W bits per layer type, KV bits per attention layer} priced at the regime's byte counts picks configs that beat uniform W4/KV4 at equal bytes by >= 3 points on MK-NIAH 16K / GSM8K in the long-batch regime.
- rival: Quality curves are so flat at 4 bits (both components) that every equal-byte allocation ties uniform W4/KV4 within noise; the regime changes bytes, not quality.
- estimand: Paired accuracy difference (regime-priced vs uniform) at equal total bytes, per regime (batch 1 x 8K, 8 x 32K, 32 x 32K) and per task.
- poc: First the E-0061 matrix itself (already measured): compute the equal-byte frontier per regime from its 16 cells; a new run only if the frontier points to a non-uniform cell not in the matrix (per-layer-type split: GDN W vs attention W).
- win_kill: Win: regime-priced beats uniform by >= 3 points (lower 95% bound > 0) in >= 1 regime and loses in none. Kill: all regimes within +-1 point.
- cost: 0 GPU-h for the frontier; <= 4 GPU-h for the split cells.

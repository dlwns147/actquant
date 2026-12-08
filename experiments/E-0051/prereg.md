# E-0051 — Engineering: packed (E-0048) vs fake quant on the evaluation metrics (D-036)

- Id: E-0051
- Type: engineering. Decides whether packed decode (E-0048's new kernel) may replace fake quant in experiments without
  changing what they conclude: the per-token parity is at the bf16 floor (E-0048), but metric level is unchecked.
- Code change: new (experiments/E-0051/code; search_tf5 unchanged).
- Models / configurations: Qwen3-8B with 8 W + KV (+ThinK) allocations: s0le row 6 and knapsack row 7 of
  save/awq_table/2611101700_Qwen3-8B_..._finals/archs.csv, and six E-0022 band-uniform draws (3 per cap, 5.155 / 5.762);
  Llama-3.1-8B-Instruct with KIVI settings K/V 2, 3 and 4 bit x group 32 and 128, each with and without ThinK
  K-channel pruning (32 of 128 dims; V pruning too where the packed path supports it) = 12 settings (D-037).
  3-bit: packed as E-0048's path supports it (e.g. 3-bit codes in 4-bit storage); if packed 3-bit is unsupported,
  the executor implements it in a new file (kernel and packing, no edit of E-0048's files) or records it as missing.
  The Qwen3 allocations keep their own per-layer bits (2 / 3 / 4) and ThinK settings. Each configuration runs in both
  modes, fake and packed, same image (tf5), same GPU type (gs15 RTXPro6000), same backend policy, same inputs.
- Metrics (the project's own): J = JSD to FP16 on gov_report (16 docs, 8K, last 512 tokens, stride 128, prefill
  prompt) and wikitext2 (32 windows, 2K); json_kv 16K exact match (200 fresh prompts, value-extracting parser) with
  generated outputs; NIAH-style single-needle retrieval at 32K (100 prompts).
- Recorded: per item and mode: metric value, generated text, first divergence step; per configuration: both modes'
  metrics; seconds and peak memory.
- Breakdown: model, configuration, metric, context length.
- Acceptance (each model): (1) ranking of configurations by J identical or Kendall tau >= 0.9 between modes, on both
  corpora; (2) |J_packed - J_fake| / J_fake <= 2% for every configuration; (3) paired exact-match difference per
  configuration within [-1.5, +1.5] pp with its 95% interval including 0, and the ranking of configurations by
  exact match identical between modes where fake separates them by more than its own CI; (4) no error / NaN.
  Failing one is not a stop: the report says which metric and configuration differ and by how much; the PI decides
  whether packed may be used for that metric.
- Revision 1 (12-09, before any data, D-037): 2 / 3 / 4 bits and ThinK pruning added.
- Budget: <= 20 GPU-h on gs15 free GPUs; executor Opus <= $15.
- Where: gs15 (tools/gs15, actquant:tf5-gs15).
